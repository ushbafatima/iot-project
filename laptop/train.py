"""QUICK CHECK TOOL. Trains the models, learns the 2 rules (t and u), writes the firmware headers.

Its numbers are NOT used in the report: the report uses the Phase 1-4 code in ml/.
Use it to check that a set of recordings works end to end, and to get models onto the board.

Run:  python train.py --data "data/sim_*.csv"      simulated fans
      python train.py --data "data/rec_*.csv"      real recordings from record.py
      python train.py --lam 2000                    how much one wrong answer "costs", in mJ

What it does:
  1. Splits the data: a FIT part trains the models, a separate CALIBRATION part learns t and u.
     (With 3 or more files, whole files go to calibration, so it sees fans the models never saw.)
  2. Trains tree 1 (vibration, 12 numbers) and tree 2 (vibration + mic, 16 numbers) for the edge,
     and Random Forests rf12 / rf16 for the laptop.
  3. Learns t and u by grid search on the calibration part: the pair with the lowest
         energy per window (mJ) + lam x error rate
     for the full ladder (v5). v3 and v4 keep the fixed 0.80.
  4. Prints v1..v5 on the calibration part: accuracy, macro F1, where windows were decided, energy.
  5. Writes model_step1.h, model_step2.h and thresholds.h into the firmware folder,
     and tree1, tree2, rf12, rf16 and thresholds.json into models/.
"""
import argparse
import glob
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

import energy_model as E
from common import ACC_FEATURES, FEATURES, FIRMWARE_DIR, LABELS
from ladder import FIXED_T, FIXED_U, VERSIONS, laptop_n, route, step_of, tree_out_batch

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/*.csv", help="which CSV files to train on")
ap.add_argument("--lam", type=float, default=1500.0, help="cost of one wrong answer, in mJ")
args = ap.parse_args()

files = sorted(glob.glob(args.data))
if not files:
    raise SystemExit(f"No CSV files match {args.data}. Run generate_data.py (software) or record.py (hardware) first.")
df = pd.concat([pd.read_csv(p).assign(file=p) for p in files], ignore_index=True).dropna()
print(f"{len(df)} windows from {len(files)} file(s)")
print(df["label"].map(lambda i: LABELS[i]).value_counts().to_string(), "\n")

# ---------- 1. split ----------
if len(files) >= 3:
    calib_files = files[-max(1, len(files) // 3):]
    is_calib = df["file"].isin(calib_files)
    print(f"Calibration files (never seen by the models): {', '.join(os.path.basename(f) for f in calib_files)}")
else:
    pos = df.groupby(["file", "label"]).cumcount()
    n = df.groupby(["file", "label"])["label"].transform("size")
    is_calib = pos >= n * 0.6
    print("Calibration: the last 40% of each recording")
fit, cal = df[~is_calib], df[is_calib]
Xf12, Xf16, yf = fit[ACC_FEATURES].values, fit[FEATURES].values, fit["label"].values
Xc12, Xc16, yc = cal[ACC_FEATURES].values, cal[FEATURES].values, cal["label"].values

# ---------- 2. models ----------
tree1 = DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, random_state=0).fit(Xf12, yf)
tree2 = DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, random_state=0).fit(Xf16, yf)
rf12 = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=0).fit(Xf12, yf)
rf16 = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=0).fit(Xf16, yf)

c1, conf1 = tree_out_batch(tree1, Xc12)
c2, conf2 = tree_out_batch(tree2, Xc16)
laptop_pred = {12: rf12.predict(Xc12), 16: rf16.predict(Xc16)}
print("\nAccuracy on the calibration part:")
print(f"  tree 1 (edge, vibration)       {(c1 == yc).mean():.1%}")
print(f"  tree 2 (edge, vibration + mic) {(c2 == yc).mean():.1%}")
print(f"  rf12   (laptop, vibration)     {(laptop_pred[12] == yc).mean():.1%}")
print(f"  rf16   (laptop, all 16)        {(laptop_pred[16] == yc).mean():.1%}")

# energy of each path, from the energy model (mJ), without alerts and summaries
ENERGY = {(mic, lap): E.window_charge(mic, lap)[0] * E.VOLTS for mic in (False, True) for lap in (False, True)}


def outcome(version, t, u):
    """Predictions, energy per window and the step of every calibration window."""
    mic, lap = route(version, conf1, conf2, t, u)
    pred = np.where(lap, laptop_pred[laptop_n(version)], np.where(mic, c2, c1))
    energy = np.where(lap, np.where(mic, ENERGY[True, True], ENERGY[False, True]),
                      np.where(mic, ENERGY[True, False], ENERGY[False, False]))
    return pred, energy, step_of(mic, lap)


# ---------- 3. learn t and u (grid search) ----------
grid = np.round(np.arange(0.0, 1.0001, 0.01), 2)
best = None
for t in grid:
    for u in grid:
        pred, energy, _ = outcome(5, t, u)
        cost = energy.mean() + args.lam * (pred != yc).mean()
        if best is None or cost < best[0] - 1e-9:
            best = (cost, t, u)
_, learned_t, learned_u = best
print(f"\nLearned rules (lam = {args.lam:.0f} mJ per mistake): t = {learned_t:.2f}, u = {learned_u:.2f}")

# ---------- 4. v1..v5 on the calibration part ----------
print("\nCalibration results (models never trained on these windows):")
print("        t     u    accuracy  macro F1  vibration   mic   laptop   mJ/window")
for v in VERSIONS:
    t, u = (learned_t, learned_u) if v == 5 else (FIXED_T, FIXED_U)
    pred, energy, step = outcome(v, t, u)
    f1 = f1_score(yc, pred, average="macro", labels=sorted(set(yc)), zero_division=0)
    tt = f"{t:.2f}" if v in (3, 4, 5) else "  -  "
    uu = f"{u:.2f}" if v in (4, 5) else "  -  "
    print(f"  v{v}  {tt} {uu}   {(pred == yc).mean():6.1%}   {f1:6.3f}    {(step == 1).mean():6.1%}  "
          f"{(step == 2).mean():6.1%}  {(step == 3).mean():6.1%}   {energy.mean():7.0f}")

# Final laptop forests use all the data (the laptop's model isn't what t and u were tuned on)
rf12 = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=0).fit(df[ACC_FEATURES].values, df["label"].values)
rf16 = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=0).fit(df[FEATURES].values, df["label"].values)


# ---------- 5. export ----------
def cfloat(v):
    return f"{float(v):.8e}f"


def export_tree(clf, path, fn, ready_macro):
    t = clf.tree_
    lines = []

    def rec(node, depth):
        sp = "  " * depth
        if t.children_left[node] == -1:
            v = t.value[node][0]
            p = v / v.sum()
            k = int(np.argmax(p))
            lines.append(f"{sp}*conf = {p[k]:.4f}f; return {int(clf.classes_[k])};")
        else:
            lines.append(f"{sp}if (x[{t.feature[node]}] <= {cfloat(t.threshold[node])}) {{")
            rec(t.children_left[node], depth + 1)
            lines.append(f"{sp}}} else {{")
            rec(t.children_right[node], depth + 1)
            lines.append(f"{sp}}}")

    rec(0, 1)
    with open(path, "w") as fh:
        fh.write(f"#pragma once\n// Made by train.py. Do not edit by hand.\n#define {ready_macro} 1\n"
                 f"static int {fn}(const float *x, float *conf) {{\n" + "\n".join(lines) + "\n}\n")


export_tree(tree1, os.path.join(FIRMWARE_DIR, "model_step1.h"), "model1_predict", "MODEL1_READY")
export_tree(tree2, os.path.join(FIRMWARE_DIR, "model_step2.h"), "model2_predict", "MODEL2_READY")

with open(os.path.join(FIRMWARE_DIR, "thresholds.h"), "w") as fh:
    fh.write(f"""#pragma once
// The 2 learned rules for version 5. Written by train.py (quick check) or by the ml/ code.
// Do not edit by hand. Learned by train.py with lam = {args.lam:.0f} mJ per mistake.
#define LEARNED_T {learned_t:.2f}f   // rule 1: listen (mic) if tree 1 confidence < LEARNED_T
#define LEARNED_U {learned_u:.2f}f   // rule 2: ask the laptop if tree 2 confidence < LEARNED_U
""")

os.makedirs("models", exist_ok=True)
joblib.dump(tree1, "models/tree1.joblib")
joblib.dump(tree2, "models/tree2.joblib")
joblib.dump(rf12, "models/rf12.joblib")
joblib.dump(rf16, "models/rf16.joblib")
with open("models/thresholds.json", "w") as fh:
    json.dump({"t": float(learned_t), "u": float(learned_u)}, fh)
if os.path.exists("models/policy.joblib"):
    os.remove("models/policy.joblib")                      # left over from the old learned gates
print("\nSaved models/ (tree1, tree2, rf12, rf16, thresholds.json)")
print("Wrote model_step1.h, model_step2.h and thresholds.h into the firmware folder.")
