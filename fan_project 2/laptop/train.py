"""Trains every model and LEARNS THE OFFLOAD POLICY.

Run:  python train.py --data "data/sim_*.csv"      software phase (simulated fans)
      python train.py --data "data/rec_*.csv"      hardware phase (real recordings)
      python train.py --lam 2000                    how much one wrong answer "costs", in mJ

What it does:
  1. Splits the data: a FIT part trains the models, a separate CALIBRATION part teaches the policy.
     (With 3 or more files, whole files go to calibration, so it sees fans the trees never saw.)
  2. Trains tree 1 (vibration, 12 numbers) and tree 2 (vibration + mic, 16 numbers) for the edge,
     and Random Forests rf12 / rf16 for the laptop.
  3. Learns the offload policy on the calibration part:
       - gate 1 and gate 2 (tiny logistic models) learn to predict when tree 1 / tree 2 is WRONG
       - the cutoffs are chosen to minimise   energy + lam x mistakes
  4. Compares the learned policy with the fixed 80% rule and saves models/policy_tradeoff.png
  5. Writes the edge models into the firmware (model_step1.h, model_step2.h, policy.h)
     and everything into models/ for fog_server.py and sim_device.py.
"""
import argparse
import glob
import math
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import energy_model as E
from common import ACC_FEATURES, FEATURES, FIRMWARE_DIR, LABELS
from ladder import gate1_inputs, gate2_inputs, p_wrong, tree_out_batch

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
    print(f"Calibration files (never seen by the trees): {', '.join(os.path.basename(f) for f in calib_files)}")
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

c1, conf1, m1 = tree_out_batch(tree1, Xc12)
c2, conf2, m2 = tree_out_batch(tree2, Xc16)
c3 = rf16.predict(Xc16)
r1, r2, r3 = c1 == yc, c2 == yc, c3 == yc
print("\nAccuracy on the calibration part:")
print(f"  tree 1 (edge, vibration)       {r1.mean():.1%}")
print(f"  tree 2 (edge, vibration + mic) {r2.mean():.1%}")
print(f"  rf16   (laptop)                {r3.mean():.1%}")

# ---------- 3. learn the policy ----------
def fit_gate(X, wrong):
    """Logistic model for P(wrong). Scaling is folded into the weights so the edge needs no scaler."""
    if wrong.all() or not wrong.any():                    # nothing to learn: always / never wrong
        return (np.zeros(X.shape[1]), 10.0 if wrong.all() else -10.0), np.full(len(X), float(wrong.all()))
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=2000)
    cv = min(5, int(wrong.sum()), int((~wrong).sum()))
    p_cv = cross_val_predict(lr, sc.transform(X), wrong, cv=max(2, cv), method="predict_proba")[:, 1]
    lr.fit(sc.transform(X), wrong)
    w = lr.coef_[0] / sc.scale_
    b = lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_)
    return (w, b), p_cv

G1 = gate1_inputs(conf1, m1, Xc16)
G2 = gate2_inputs(conf2, m2, conf1, Xc16)
gate1, pw1 = fit_gate(G1, ~r1)
gate2, pw2 = fit_gate(G2, ~r2)

# energy of each path, from the energy model (mJ)
e1 = E.window_charge(False, False)[0] * E.VOLTS
e2 = E.window_charge(True, False)[0] * E.VOLTS
e3 = E.window_charge(True, True)[0] * E.VOLTS


def outcome(climb1, climb2):
    """Accuracy, energy per window and share sent to the laptop for given climb decisions."""
    step = np.where(~climb1, 1, np.where(~climb2, 2, 3))
    right = np.where(step == 1, r1, np.where(step == 2, r2, r3))
    energy = np.where(step == 1, e1, np.where(step == 2, e2, e3))
    return right.mean(), energy.mean(), (step == 3).mean(), (step == 2).mean()


grid = np.linspace(0, 1, 51)


def best_cutoffs(lam):
    best = None
    for a in grid:
        for b in grid:
            acc, en, off, _ = outcome(pw1 > a, pw2 > b)
            cost = en + lam * (1 - acc)
            if best is None or cost < best[0]:
                best = (cost, a, b)
    return best[1], best[2]


cut1, cut2 = best_cutoffs(args.lam)
acc_l, en_l, off_l, s2_l = outcome(pw1 > cut1, pw2 > cut2)
acc_f, en_f, off_f, s2_f = outcome(conf1 < 0.8, conf2 < 0.8)
print(f"\nLearned policy (lam = {args.lam:.0f} mJ per mistake): cutoffs {cut1:.2f} / {cut2:.2f}")
print("                    accuracy  energy/window  stop at mic  sent to laptop")
print(f"  fixed 80% rule      {acc_f:6.1%}    {en_f:7.0f} mJ     {s2_f:6.1%}      {off_f:6.1%}")
print(f"  learned policy      {acc_l:6.1%}    {en_l:7.0f} mJ     {s2_l:6.1%}      {off_l:6.1%}")
print(f"  (edge only: {r1.mean():.1%} at {e1:.0f} mJ, everything to laptop: {r3.mean():.1%} at {e3:.0f} mJ with mic)")

# trade off curve: how accuracy and energy move as each rule gets stricter
pts_f = [outcome(conf1 < t, conf2 < t)[:2] for t in np.linspace(0.3, 1.0, 36)]
pts_l = [outcome(pw1 > a, pw2 > b)[:2] for a, b in (best_cutoffs(l) for l in
         [0, 100, 250, 500, 1000, 1500, 2500, 4000, 8000, 20000])]
pts_f.sort(key=lambda p: p[1])
pts_l.sort(key=lambda p: p[1])
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot([p[1] for p in pts_f], [100 * p[0] for p in pts_f], "o-", color="#ff9f0a", label="fixed confidence rule")
ax.plot([p[1] for p in pts_l], [100 * p[0] for p in pts_l], "s-", color="#2997ff", label="learned policy")
ax.scatter([en_l], [100 * acc_l], s=140, facecolors="none", edgecolors="k", label=f"chosen (lam {args.lam:.0f})")
ax.set_xlabel("energy per window (mJ, estimated)")
ax.set_ylabel("accuracy (%)")
ax.set_title("Offload policy: accuracy vs energy (calibration data)")
ax.legend()
ax.grid(alpha=.3)
os.makedirs("models", exist_ok=True)
fig.tight_layout()
fig.savefig("models/policy_tradeoff.png", dpi=150)

# Final laptop forests use all the data (the laptop isn't part of the policy's calibration)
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
            order = np.argsort(p)[::-1]
            second = p[order[1]] if len(p) > 1 else 0.0
            lines.append(f"{sp}*conf = {p[order[0]]:.4f}f; *second = {second:.4f}f; "
                         f"return {int(clf.classes_[order[0]])};")
        else:
            lines.append(f"{sp}if (x[{t.feature[node]}] <= {cfloat(t.threshold[node])}) {{")
            rec(t.children_left[node], depth + 1)
            lines.append(f"{sp}}} else {{")
            rec(t.children_right[node], depth + 1)
            lines.append(f"{sp}}}")

    rec(0, 1)
    with open(path, "w") as fh:
        fh.write(f"#pragma once\n// Made by train.py. Do not edit by hand.\n#define {ready_macro} 1\n"
                 f"static int {fn}(const float *x, float *conf, float *second) {{\n" + "\n".join(lines) + "\n}\n")


export_tree(tree1, os.path.join(FIRMWARE_DIR, "model_step1.h"), "model1_predict", "MODEL1_READY")
export_tree(tree2, os.path.join(FIRMWARE_DIR, "model_step2.h"), "model2_predict", "MODEL2_READY")

w1, b1 = gate1
w2, b2 = gate2
with open(os.path.join(FIRMWARE_DIR, "policy.h"), "w") as fh:
    fh.write(f"""#pragma once
// Learned offload policy. Made by train.py (lam = {args.lam:.0f} mJ per mistake). Do not edit by hand.
// Gate 1 inputs: tree 1 confidence, margin, feat[9], feat[10], feat[11]
// Gate 2 inputs: tree 2 confidence, margin, tree 1 confidence, feat[12], feat[13]
#include <math.h>
#define POLICY_READY 1
static const float GATE1_W[5] = {{{', '.join(cfloat(v) for v in w1)}}};
static const float GATE1_B = {cfloat(b1)};
static const float GATE2_W[5] = {{{', '.join(cfloat(v) for v in w2)}}};
static const float GATE2_B = {cfloat(b2)};
static const float CUT1 = {cfloat(cut1)};
static const float CUT2 = {cfloat(cut2)};

static float sigmoidf(float z) {{ return 1.0f / (1.0f + expf(-z)); }}

// Chance that tree 1's answer is wrong. Climb to the mic if it's above CUT1.
static float gate1_pwrong(float conf, float margin, const float *f) {{
  const float in[5] = {{conf, margin, f[9], f[10], f[11]}};
  float z = GATE1_B;
  for (int i = 0; i < 5; i++) z += GATE1_W[i] * in[i];
  return sigmoidf(z);
}}

// Chance that tree 2's answer is wrong. Ask the laptop if it's above CUT2.
static float gate2_pwrong(float conf, float margin, float conf1, const float *f) {{
  const float in[5] = {{conf, margin, conf1, f[12], f[13]}};
  float z = GATE2_B;
  for (int i = 0; i < 5; i++) z += GATE2_W[i] * in[i];
  return sigmoidf(z);
}}
""")

joblib.dump(tree1, "models/tree1.joblib")
joblib.dump(tree2, "models/tree2.joblib")
joblib.dump(rf12, "models/rf12.joblib")
joblib.dump(rf16, "models/rf16.joblib")
joblib.dump({"gate1": (np.asarray(w1), float(b1)), "gate2": (np.asarray(w2), float(b2)),
             "cut1": float(cut1), "cut2": float(cut2), "lam": args.lam}, "models/policy.joblib")
print("\nSaved models/ (tree1, tree2, rf12, rf16, policy) and models/policy_tradeoff.png")
print("Wrote model_step1.h, model_step2.h and policy.h into the firmware folder.")
