"""QUICK CHECK TOOL. Trains the models, learns the 2 rules (t and u), writes the firmware headers.

Its numbers are NOT used in the report: the report uses the Phase 1-4 code in ml/.
Use it to check that a set of recordings works end to end, and to get models onto the board.

Run:  python train.py --data "data/sim_*.csv"      simulated fans
      python train.py --data "data/rec_*.csv"      real recordings from record.py
      python train.py --lam 2000                    how much one wrong answer "costs", in mJ
      python train.py --replay ../data/windows/mafaulda_windows.npz --models models/mafaulda
                                                    replay mode: models for sim_device.py --replay.
                                                    Trains on every test group but --test-group (4),
                                                    which is kept for the replay. Writes only into
                                                    --models (with labels.json), never the firmware.

What it does:
  1. Splits the data: a FIT part trains the models, a separate CALIBRATION part learns t and u.
     (With 3 or more files, whole files go to calibration, so it sees fans the models never saw.)
  2. Trains tree 1 (vibration, 12 numbers) and tree 2 (vibration + mic, 16 numbers) for the edge,
     and Random Forests rf12 / rf16 for the laptop.
  3. Learns t and u by grid search on the calibration part: the pair with the lowest
         energy per window (mJ) + lam x error rate
     for the full ladder (v5). v3 and v4 keep the fixed 0.80.
  4. Prints v1..v5 on the calibration part: accuracy, macro F1, where windows were decided, energy.
  5. Writes model_step1.h, model_step2.h and thresholds.h into the firmware folder (device_export.py),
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
from common import ACC_FEATURES, FEATURES, LABELS
from device_export import export_device, write_thresholds_json
from ladder import FIXED_T, FIXED_U, VERSIONS, laptop_n, route, step_of, tree_out_batch

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/*.csv", help="which CSV files to train on")
ap.add_argument("--lam", type=float, default=1500.0, help="cost of one wrong answer, in mJ")
ap.add_argument("--replay", default=None, help="replay mode: a raw windows .npz instead of --data")
ap.add_argument("--test-group", type=int, default=4, help="replay mode: the group kept out for the replay")
ap.add_argument("--models", default="models", help="where the models go (replay mode: e.g. models/mafaulda)")
args = ap.parse_args()
if args.replay and args.models == "models":
    raise SystemExit("Replay mode needs its own --models folder (e.g. models/mafaulda), so the fan models stay.")

if args.replay:
    from replay_data import Windows
    W = Windows(args.replay)
    names = W.names
    train_groups = sorted(set(W.group.tolist()) - {args.test_group})
    idx = W.indices(train_groups)
    df = pd.DataFrame(W.features(idx), columns=FEATURES)
    df["label"] = W.label[idx]
    df["file"] = [f"group{g}" for g in W.group[idx]]          # whole groups act like recording files
    files = [f"group{g}" for g in train_groups]
    print(f"Replay data {args.replay}: training on groups {train_groups}, group {args.test_group} kept for the replay")
else:
    names = LABELS
    files = sorted(glob.glob(args.data))
    if not files:
        raise SystemExit(f"No CSV files match {args.data}. Run generate_data.py (software) or record.py (hardware) first.")
    df = pd.concat([pd.read_csv(p).assign(file=p) for p in files], ignore_index=True).dropna()
print(f"{len(df)} windows from {len(files)} file(s)")
print(df["label"].map(lambda i: names[i]).value_counts().to_string(), "\n")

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
tree1 = DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, class_weight="balanced", random_state=0).fit(Xf12, yf)
tree2 = DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, class_weight="balanced", random_state=0).fit(Xf16, yf)
rf12 = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight="balanced", random_state=0).fit(Xf12, yf)
rf16 = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight="balanced", random_state=0).fit(Xf16, yf)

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
rf12 = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight="balanced", random_state=0).fit(df[ACC_FEATURES].values, df["label"].values)
rf16 = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight="balanced", random_state=0).fit(df[FEATURES].values, df["label"].values)


# ---------- 5. export ----------
M = args.models
os.makedirs(M, exist_ok=True)
if args.replay:                                            # replay models never go onto the board
    write_thresholds_json(learned_t, learned_u, os.path.join(M, "thresholds.json"))
    with open(os.path.join(M, "labels.json"), "w") as fh:
        json.dump(names, fh)
else:
    export_device(tree1, tree2, learned_t, learned_u, models_dir=M,
                  note=f"Learned by train.py with lam = {args.lam:.0f} mJ per mistake.")
joblib.dump(tree1, os.path.join(M, "tree1.joblib"))
joblib.dump(tree2, os.path.join(M, "tree2.joblib"))
joblib.dump(rf12, os.path.join(M, "rf12.joblib"))
joblib.dump(rf16, os.path.join(M, "rf16.joblib"))
if os.path.exists(os.path.join(M, "policy.joblib")):
    os.remove(os.path.join(M, "policy.joblib"))            # left over from the old learned gates
print(f"\nSaved {M}/ (tree1, tree2, rf12, rf16, thresholds.json{', labels.json' if args.replay else ''})")
if not args.replay:
    print("Wrote model_step1.h, model_step2.h and thresholds.h into the firmware folder.")
