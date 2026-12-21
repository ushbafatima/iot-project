"""Phase 3: run the ladder in software for every fixed version (V1-V4).
Works on MaFaulDa or fan recordings (--dataset, see ml/datasets.py).

For every test group (train on the others, test on this one):
  - train tree 1, tree 2 and the two laptop forests (rf12 = vibration only, rf16 = + mic),
    see ml/models.py
  - send every test window down each version's path, with Danish's routing
    (laptop/ladder.py: route), and write down which step decided, the answer and the
    energy (laptop/energy_model.py)

Versions (the same as the firmware, fan_monitor.ino; t = when to listen, u = when to ask):
  V1     tree 1 only
  V2     every window to the laptop (rf12, 12 numbers, no mic)
  V3     tree 1, then the laptop (rf12) if tree 1's confidence < t. No mic
  V4     full ladder: tree 1; if conf1 < t: mic + tree 2; if conf2 < u: laptop (rf16)
  V5     same as V4 with LEARNED t and u (Phase 4, learn_policy.py)
  V2MIC  reference only (not a firmware version): always listen, send all 16 numbers to
         the laptop (rf16). The best accuracy possible, and what it costs.

Run:  python ml/run_ladder.py                    fixed t = u = 0.80 (the firmware default)
      python ml/run_ladder.py --t 0.7 --u 0.7
      python ml/run_ladder.py --dataset fan

Output in data/results/<dataset>/ (the hard test only exists for MaFaulDa):
  phase3_main.csv, phase3_hard.csv      results tables (the format score_results.py reads)
  phase3_main/, phase3_hard/            scores and charts from score_results.py
  phase3_threshold_sweep.csv            V3 and V4 with t = u from 0.30 to 1.00 (main test):
                                        the "fixed rule" line for Phase 4's main graph
"""
import argparse

import numpy as np
import pandas as pd

import paths  # (also sets up access to laptop/)
import energy_model as E
from ladder import FIXED_T, FIXED_U, laptop_n, route, step_of, tree_out_batch
import datasets
import models
import score_results

# Energy of each path in mJ, from Danish's energy model (alerts and summaries not
# counted: they are the same for every version). Key: (used the mic, asked the laptop).
ENERGY = {(mic, lap): E.window_charge(mic, lap)[0] * E.VOLTS for mic in (False, True) for lap in (False, True)}
E_VIB, E_MIC = ENERGY[False, False], ENERGY[True, False]
E_VIB_LAPTOP, E_ALL = ENERGY[False, True], ENERGY[True, True]
# Time each path takes, in seconds (1 s of vibration, + 0.30 s mic, + send and wait).
TIME = {(mic, lap): E.window_charge(mic, lap)[1] for mic in (False, True) for lap in (False, True)}

FIXED_VERSIONS = (1, 2, 3, 4)
SWEEP = np.round(np.linspace(0.30, 1.00, 15), 2)


def predict_folds(df: pd.DataFrame, col: str, seed: int = 0, rf12: bool = True,
                  setup: models.Setup = models.TODAY) -> pd.DataFrame:
    """Every model's answer (and the trees' confidence) on every window of df, out of
    fold: each window is predicted by models trained on the other values of df[col].
    setup: which numbers and models (default: today's, see models.py)."""
    out = []
    for g in sorted(df[col].unique()):
        train, test = df[df[col] != g], df[df[col] == g]
        res = test[["id", "label"]].copy()
        res["group"] = g
        for name, (clf, cols) in models.ladder_models(seed, rf12, setup).items():
            clf.fit(train[cols].values, train["label"].values)
            cls, conf = tree_out_batch(clf, test[cols].values)
            res[name] = cls
            res[f"{name}_conf"] = conf
        out.append(res)
    return pd.concat(out, ignore_index=True)


def run_version(p: pd.DataFrame, version: int, t: float, u: float) -> pd.DataFrame:
    """One version's results table: which step decided each window, the answer, the energy."""
    mic, lap = route(version, p["tree1_conf"].to_numpy(), p["tree2_conf"].to_numpy(), t, u)
    laptop = p["rf12"] if laptop_n(version) == 12 else p["rf16"]
    pred = np.where(lap, laptop, np.where(mic, p["tree2"], p["tree1"]))
    mj = np.where(lap, np.where(mic, E_ALL, E_VIB_LAPTOP), np.where(mic, E_MIC, E_VIB))
    s = np.where(lap, np.where(mic, TIME[True, True], TIME[False, True]),
                 np.where(mic, TIME[True, False], TIME[False, False]))
    return pd.DataFrame({"id": p["id"].to_numpy(), "true": p["label"].to_numpy(),
                         "group": p["group"].to_numpy(), "version": f"V{version}",
                         "step": step_of(mic, lap), "pred": pred, "mJ": mj, "s": s})


def versions(p: pd.DataFrame, t: float = FIXED_T, u: float = FIXED_U) -> pd.DataFrame:
    """V1-V4 (with fixed t and u) and the V2MIC reference: one row per window and version."""
    rows = [run_version(p, v, t, u) for v in FIXED_VERSIONS]
    rows.append(pd.DataFrame({"id": p["id"].to_numpy(), "true": p["label"].to_numpy(),
                              "group": p["group"].to_numpy(), "version": "V2MIC", "step": 3,
                              "pred": p["rf16"].to_numpy(), "mJ": E_ALL,
                              "s": TIME[True, True]}))
    return pd.concat(rows, ignore_index=True)


def sweep(p: pd.DataFrame) -> pd.DataFrame:
    """V3 and V4 with t = u at many values: the fixed rule's accuracy-energy line."""
    labels = sorted(p["label"].unique())
    rows = []
    for t in SWEEP:
        for v in (3, 4):
            d = run_version(p, v, t, t)
            rows.append({"version": f"V{v}", "threshold": t,
                         "macro_f1": score_results.macro_f1(d, labels),
                         "mJ_per_window": d["mJ"].mean(),
                         "pct_laptop": 100 * (d["step"] == 3).mean()})
    return pd.DataFrame(rows)


def score_and_save(r, name, title, out_dir):
    out = out_dir / f"phase3_{name}"
    out.mkdir(parents=True, exist_ok=True)
    r.drop(columns="id").to_csv(out_dir / f"phase3_{name}.csv", index=False)
    s = score_results.score(r)
    print("=" * 78)
    print(title)
    print(s.round({"macro_f1": 3, "accuracy": 3, "mJ_per_window": 1, "pct_vibration": 1,
                   "pct_mic": 1, "pct_laptop": 1, "msgs_per_100": 1}).to_string())
    g = score_results.score_by_group(r)
    print("\nMacro F1 per test group (spread = how much it changes between groups):")
    g["spread"] = g.max(axis=1) - g.min(axis=1)
    print(g.round(3).to_string())
    s.to_csv(out / "scores.csv")
    g.to_csv(out / "scores_by_group.csv")
    score_results.plot(s, str(out))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=float, default=FIXED_T, help="rule 1, when to listen (V3, V4)")
    ap.add_argument("--u", type=float, default=FIXED_U, help="rule 2, when to ask the laptop (V4)")
    datasets.add_args(ap)
    args = ap.parse_args()
    ds = datasets.from_args(args)

    df = ds.load()
    print(f"Energy per window (mJ): vibration {E_VIB:.0f}, + mic {E_MIC:.2f}, "
          f"vibration + laptop {E_VIB_LAPTOP:.0f}, vibration + mic + laptop {E_ALL:.2f}")
    print(f"Fixed rules: t = {args.t:.2f}, u = {args.u:.2f}\n")

    out_dir = paths.results_dir(ds.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    for name, (col, _) in ds.tests.items():
        p = predict_folds(df, col)
        r = versions(p, args.t, args.u)
        scores[name] = score_and_save(r, name, f"{name.upper()} TEST: {ds.test_text[name]}", out_dir)
        if name == "main":
            sweep(p).to_csv(out_dir / "phase3_threshold_sweep.csv", index=False)
        print()

    s = scores["main"]
    f1, mj = s["macro_f1"], s["mJ_per_window"]
    print("=" * 78)
    print("Phase 3 sanity checks (main test). Results 'make sense' if:")
    sane = [
        ("V1 is the cheapest", mj.idxmin() == "V1"),
        ("V2 costs the most of V1, V2, V3", mj["V2"] >= max(mj["V1"], mj["V3"])),
        ("Asking the laptop beats tree 1 alone (V2 > V1)", f1["V2"] > f1["V1"]),
        ("V3 sits between V1 and V2 in energy", mj["V1"] < mj["V3"] < mj["V2"]),
        ("The full ladder (V4) is more accurate than V1", f1["V4"] > f1["V1"]),
    ]
    for claim, ok in sane:
        print(f"  [{'OK' if ok else 'CHECK'}] {claim}")
    print("\nHow the fixed ladder (V4) compares with the goal (V5 must do better in Phase 4):")
    print(f"  V4 F1 {f1['V4']:.3f} vs V2 {f1['V2']:.3f}  (gap {f1['V2'] - f1['V4']:+.3f}; goal: within 0.02)")
    print(f"  V4 {mj['V4']:.0f} mJ vs V2 {mj['V2']:.0f} mJ per window "
          f"({100 * (1 - mj['V4'] / mj['V2']):.0f}% less)")
    print(f"\nSaved results tables, scores, charts and the threshold sweep to {out_dir}")


if __name__ == "__main__":
    main()
