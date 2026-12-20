"""Phase 3: run the ladder in software on MaFaulDa, for V1, V2, V3 and No-mic.

For every test group (train on the other 4, test on this one):
  - train tree 1, tree 2 and the two laptop forests (rf12 = vibration only, rf16 = + mic)
    with the same settings as laptop/train.py, plus class_weight="balanced"
  - run each version on every test window and write down which step decided, the
    answer, and the energy (from laptop/energy_model.py)

Versions (the same as the firmware, fan_monitor.ino):
  V1     tree 1 only
  V2     every window to the laptop (rf12, no mic)
  NOMIC  tree 1, then the laptop (rf12) if tree 1's confidence < threshold
  V3     tree 1, then mic + tree 2 if confidence < threshold, then the laptop (rf16)
         if tree 2's confidence < threshold
  V2MIC  reference only (not a firmware version): always listen, send all 16 numbers to
         the laptop (rf16). The best accuracy possible here, and what it costs.
V4 (the learned policy) is Phase 4.

Run:  python ml/run_ladder.py                  threshold 0.80 (the firmware default)
      python ml/run_ladder.py --threshold 0.7

Output in data/results/:
  phase3_main.csv, phase3_hard.csv      results tables (the format score_results.py reads)
  phase3_main/, phase3_hard/            scores and charts from score_results.py
  phase3_threshold_sweep.csv            V3 and No-mic at thresholds 0.30 ... 1.00 (main test),
                                        the "fixed rule" line for Phase 4's main graph
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "results"
sys.path.insert(0, str(ROOT / "laptop"))
sys.path.insert(0, str(ROOT / "ml"))

import energy_model as E  # noqa: E402
from common import ACC_FEATURES, FEATURES  # noqa: E402
from ladder import tree_out_batch  # noqa: E402
import check_unsure  # noqa: E402
import score_results  # noqa: E402

TESTS = check_unsure.TESTS          # main -> "group", hard -> "speed_band"

# Energy per path in mJ, from Danish's energy model (status reports not counted:
# they are the same for every version).
E_VIB = E.window_charge(False, False)[0] * E.VOLTS          # step 1 only
E_MIC = E.window_charge(True, False)[0] * E.VOLTS           # step 1 + mic
E_VIB_LAPTOP = E.window_charge(False, True)[0] * E.VOLTS    # step 1 + laptop (V2, No-mic)
E_ALL = E.window_charge(True, True)[0] * E.VOLTS            # step 1 + mic + laptop (V3)


def models(seed=0, rf12=True):
    """tree1, tree2, rf16 from check_unsure (same settings as laptop/train.py), plus rf12."""
    m = check_unsure.models(seed)
    rf16, _ = m.pop("laptop")
    m["rf16"] = (rf16, FEATURES)
    if rf12:
        m["rf12"] = (RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight="balanced",
                                            random_state=seed, n_jobs=-1), ACC_FEATURES)
    return m


def predict_folds(df, col, seed=0, rf12=True):
    """Every model's answer, confidence and margin on every window of df, out of fold
    (each window is predicted by models trained on the other values of df[col])."""
    out = []
    for g in sorted(df[col].unique()):
        train, test = df[df[col] != g], df[df[col] == g]
        res = test[["id", "label"]].copy()
        res["group"] = g
        for name, (clf, cols) in models(seed, rf12).items():
            clf.fit(train[cols].values, train["label"].values)
            cls, conf, margin = tree_out_batch(clf, test[cols].values)
            res[name] = cls
            res[f"{name}_conf"] = conf
            res[f"{name}_margin"] = margin
        out.append(res)
    return pd.concat(out, ignore_index=True)


def versions(p, t):
    """Turn the predictions into results tables (one per version) at threshold t."""
    n = len(p)
    climb1 = p["tree1_conf"].to_numpy() < t
    climb2 = p["tree2_conf"].to_numpy() < t
    base = {"id": p["id"].to_numpy(), "true": p["label"].to_numpy(), "group": p["group"].to_numpy()}
    rows = []

    rows.append(pd.DataFrame({**base, "version": "V1", "step": 1, "pred": p["tree1"], "mJ": E_VIB}))
    rows.append(pd.DataFrame({**base, "version": "V2", "step": 3, "pred": p["rf12"], "mJ": E_VIB_LAPTOP}))
    # reference only: always listen, always send the 16 numbers
    rows.append(pd.DataFrame({**base, "version": "V2MIC", "step": 3, "pred": p["rf16"], "mJ": E_ALL}))

    step = np.where(climb1, 3, 1)
    rows.append(pd.DataFrame({**base, "version": "NOMIC", "step": step,
                              "pred": np.where(climb1, p["rf12"], p["tree1"]),
                              "mJ": np.where(climb1, E_VIB_LAPTOP, E_VIB)}))

    step = np.where(~climb1, 1, np.where(~climb2, 2, 3))
    pred = np.select([step == 1, step == 2], [p["tree1"], p["tree2"]], p["rf16"])
    mj = np.select([step == 1, step == 2], [E_VIB, E_MIC], E_ALL)
    rows.append(pd.DataFrame({**base, "version": "V3", "step": step, "pred": pred, "mJ": mj}))

    r = pd.concat(rows, ignore_index=True)
    assert len(r) == 5 * n
    return r


def sweep(p):
    """V3 and No-mic at many thresholds: the fixed rule's accuracy-energy line."""
    labels = sorted(p["label"].unique())
    rows = []
    for t in np.round(np.linspace(0.30, 1.00, 15), 2):
        r = versions(p, t)
        for v in ("NOMIC", "V3"):
            d = r[r["version"] == v]
            rows.append({"version": v, "threshold": t,
                         "macro_f1": score_results.macro_f1(d, labels),
                         "mJ_per_window": d["mJ"].mean(),
                         "pct_laptop": 100 * (d["step"] == 3).mean()})
    return pd.DataFrame(rows)


def score_and_save(r, name, title):
    out = OUT_DIR / f"phase3_{name}"
    out.mkdir(parents=True, exist_ok=True)
    r.drop(columns="id").to_csv(OUT_DIR / f"phase3_{name}.csv", index=False)
    s = score_results.score(r)
    print("=" * 78)
    print(title)
    print(s.round({"macro_f1": 3, "accuracy": 3, "mJ_per_window": 1, "pct_vibration": 1,
                   "pct_mic": 1, "pct_laptop": 1, "msgs_per_100": 1}).to_string())
    g = score_results.score_by_group(r)
    print(f"\nMacro F1 per test {'group' if name == 'main' else 'speed band'}"
          f" (spread = how much it changes between groups):")
    g["spread"] = g.max(axis=1) - g.min(axis=1)
    print(g.round(3).to_string())
    s.to_csv(out / "scores.csv")
    g.to_csv(out / "scores_by_group.csv")
    score_results.plot(s, str(out))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.80, help="fixed rule threshold for V3 and No-mic")
    args = ap.parse_args()

    df = check_unsure.load()
    print(f"Energy per window (mJ): vibration {E_VIB:.0f}, + mic {E_MIC:.2f}, "
          f"vibration + laptop {E_VIB_LAPTOP:.0f}, vibration + mic + laptop {E_ALL:.2f}")
    print(f"Threshold for V3 and No-mic: {args.threshold:.2f}\n")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores = {}
    for name, col in TESTS.items():
        p = predict_folds(df, col)
        r = versions(p, args.threshold)
        title = ("MAIN TEST: groups cover the whole speed range, recordings never seen" if name == "main"
                 else "HARD TEST: test on a speed band the models never came near (reported, not judged)")
        scores[name] = score_and_save(r, name, title)
        if name == "main":
            sw = sweep(p)
            sw.to_csv(OUT_DIR / "phase3_threshold_sweep.csv", index=False)
        print()

    s = scores["main"]
    f1, mj = s["macro_f1"], s["mJ_per_window"]
    print("=" * 78)
    print("Phase 3 sanity checks (main test). Results 'make sense' if:")
    sane = [
        ("V1 is the cheapest", mj.idxmin() == "V1"),
        ("V2 costs the most of V1, V2, No-mic", mj["V2"] >= max(mj["V1"], mj["NOMIC"])),
        ("Asking the laptop beats tree 1 alone (V2 > V1)", f1["V2"] > f1["V1"]),
        ("No-mic sits between V1 and V2 in energy", mj["V1"] < mj["NOMIC"] < mj["V2"]),
        ("The ladder (V3) is more accurate than V1", f1["V3"] > f1["V1"]),
    ]
    for claim, ok in sane:
        print(f"  [{'OK' if ok else 'CHECK'}] {claim}")
    print("\nHow V3 compares with the goal (Phase 4 must beat these with V4):")
    print(f"  V3 F1 {f1['V3']:.3f} vs V2 {f1['V2']:.3f}  (gap {f1['V2'] - f1['V3']:+.3f}; goal: within 0.02)")
    print(f"  V3 {mj['V3']:.0f} mJ vs V2 {mj['V2']:.0f} mJ per window "
          f"({100 * (1 - mj['V3'] / mj['V2']):.0f}% less)")
    print(f"\nSaved results tables, scores, charts and the threshold sweep to {OUT_DIR}")


if __name__ == "__main__":
    main()
