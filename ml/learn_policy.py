"""Phase 4: learn the 2 rules of V5 (t and u) and compare V5 with every other version.

The method is Danish's (laptop/train.py):
  t = rule 1: listen (mic) if tree 1's confidence < t
  u = rule 2: ask the laptop if tree 2's confidence < u
  t and u are picked from a grid (0.00, 0.01, ... 1.00) to minimise
      energy per window + lam x error rate        (lam = how many mJ one mistake "costs")

The fair way to test it (nothing is learned from the test windows):
  for every test group g:
    1. inside the training groups only, train the models on all but one group and
       predict that one, so every training window gets an honest answer and confidence
    2. learn t and u from those answers
    3. apply the models (trained on all training groups) with the learned t and u to g

Run:  python ml/learn_policy.py                 lam = 1500 mJ (train.py's default)
      python ml/learn_policy.py --lam 2500
      python ml/learn_policy.py --dataset fan

Output in data/results/<dataset>/ (the hard test only exists for MaFaulDa):
  phase4_main.csv, phase4_hard.csv   results tables: V1, V2, V2MIC, V3, V4 (fixed) and V5
  phase4_main/, phase4_hard/         scores, success checks, charts, the learned t and u
  phase4_main_graph.png              THE main graph: accuracy vs energy, fixed rule (V4 with
                                     t = u at every value) vs learned rules (V5 at every lam)
  phase4_curves.csv                  the numbers behind the main graph
"""
import argparse
import sys

import numpy as np
import pandas as pd

import paths  # (also sets up access to laptop/)
from ladder import FIXED_T, FIXED_U
import datasets
import models
import report
import run_ladder as R
import score_results as S

LAMS = [0, 100, 250, 500, 1000, 1500, 2500, 4000, 8000, 20000]
GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)     # same grid as train.py


def learn_tu(p: pd.DataFrame, lam: float, with_cost: bool = False) -> tuple:
    """The (t, u) with the lowest energy + lam x error rate on the windows in p
    (train.py's grid search, same order and tie-breaking; the costs are computed with
    arrays, one row of u at a time, so it runs fast). with_cost: also return that cost
    (mJ per window), the training-only score ml/model_study.py chooses a setup by."""
    y = p["label"].to_numpy()
    c1, c2, lap_pred = p["tree1"].to_numpy(), p["tree2"].to_numpy(), p["rf16"].to_numpy()
    conf1, conf2 = p["tree1_conf"].to_numpy(), p["tree2_conf"].to_numpy()
    below_u = conf2[None, :] < GRID[:, None]                   # one row per u
    best = None
    for t in GRID:
        mic = (conf1 < t)[None, :]
        lap = mic & below_u                                     # V5 routing: ladder.route(5, ...)
        pred = np.where(lap, lap_pred, np.where(mic, c2, c1))
        energy = np.where(lap, np.where(mic, R.E_ALL, R.E_VIB_LAPTOP), np.where(mic, R.E_MIC, R.E_VIB))
        cost = energy.mean(1) + lam * (pred != y).mean(1)
        for u, c in zip(GRID, cost):
            if best is None or c < best[0] - 1e-9:
                best = (c, t, u)
    if with_cost:
        return float(best[1]), float(best[2]), float(best[0])
    return float(best[1]), float(best[2])


def learn_and_apply(df: pd.DataFrame, col: str, outer: pd.DataFrame,
                    seed: int = 0, setup: models.Setup = models.TODAY) -> tuple[dict, pd.DataFrame]:
    """V5 results for every lam: {lam: results table}, plus the learned t and u per group
    (and inner_cost: the cost they reach on the training groups' honest answers)."""
    v5 = {lam: [] for lam in LAMS}
    learned = []
    for g in sorted(df[col].unique()):
        inner = R.predict_folds(df[df[col] != g], col, seed, rf12=False, setup=setup)   # 1. honest answers
        test = outer[outer["group"] == g]
        for lam in LAMS:
            t, u, cost = learn_tu(inner, lam, with_cost=True)                          # 2. learn t and u
            learned.append({"test_group": g, "lam": lam, "t": t, "u": u, "inner_cost": cost})
            v5[lam].append(R.run_version(test, 5, t, u))                    # 3. apply
    return {lam: pd.concat(t, ignore_index=True) for lam, t in v5.items()}, pd.DataFrame(learned)


def curves(outer: pd.DataFrame, v5: dict) -> pd.DataFrame:
    """The main graph's two lines: V4 with t = u at every value, and V5 at every lam."""
    labels = sorted(outer["label"].unique())
    sw = R.sweep(outer)
    v4 = sw[sw["version"] == "V4"][["threshold", "macro_f1", "mJ_per_window", "pct_laptop"]]
    v4 = v4.rename(columns={"threshold": "setting"}).assign(rule="fixed (V4, t = u)")
    rows = [{"rule": "learned (V5, lam)", "setting": lam, "macro_f1": S.macro_f1(t, labels),
             "mJ_per_window": t["mJ"].mean(), "pct_laptop": 100 * (t["step"] == 3).mean()}
            for lam, t in v5.items()]
    return pd.concat([v4, pd.DataFrame(rows)], ignore_index=True)


def fixed_part(c: pd.DataFrame) -> pd.DataFrame:
    """The fixed rule's line (V4 with t = u at every value) from curves()."""
    return c[c["rule"].str.startswith("fixed")]


def beaten_by_fixed(c: pd.DataFrame) -> list:
    """For each V5 point: is there a fixed setting that is at least as accurate AND at
    least as cheap? If not, no fixed rule beats it. Returns (lam, F1, mJ, not beaten)."""
    fixed = fixed_part(c)
    out = []
    for _, r in c[c["rule"].str.startswith("learned")].iterrows():
        better = fixed[(fixed["macro_f1"] >= r["macro_f1"]) & (fixed["mJ_per_window"] <= r["mJ_per_window"])]
        out.append((r["setting"], r["macro_f1"], r["mJ_per_window"], len(better) == 0))
    return out


def run_once(df: pd.DataFrame, col: str, lam: float, seed: int = 0,
             setup: models.Setup = models.TODAY) -> dict:
    """One full Phase 4 run on one split. Returns the results table (V5 at lam), the
    scores, the per-group F1, the curves and the learned t and u.
    setup: which numbers and models (default: today's, see models.py)."""
    outer = R.predict_folds(df, col, seed, setup=setup)
    v5, learned = learn_and_apply(df, col, outer, seed, setup)
    r = pd.concat([R.versions(outer), v5[lam]], ignore_index=True)
    return {"results": r, "scores": S.score(r), "by_group": S.score_by_group(r),
            "curves": curves(outer, v5), "learned": learned}


def export_for_device(df: pd.DataFrame, col: str, lam: float, out_dir, note: str = "") -> tuple[float, float]:
    """Train tree 1 and tree 2 on ALL the data, learn t and u (honest answers from the
    test groups), and write everything the board and the laptop run into out_dir:
      model_step1.h, model_step2.h  the boosted trees for the chip (laptop/device_export.py; the same
                                    model1_predict / model2_predict the firmware calls)
      thresholds.h                  t and u for the chip
      tree1, tree2, rf12, rf16 .joblib and thresholds.json
                                    the same models for fog_server.py and sim_device.py (--models)"""
    import joblib

    from common import ACC_FEATURES, FEATURES
    from device_export import export_device

    t, u = learn_tu(R.predict_folds(df, col, rf12=False), lam)
    X12, X16, y = df[ACC_FEATURES].values, df[FEATURES].values, df["label"].values
    tree1, tree2 = models.tree1().fit(X12, y), models.tree2().fit(X16, y)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_device(tree1, tree2, t, u, firmware_dir=str(out_dir), models_dir=str(out_dir),
                  note=note or f"Learned by ml/ with lam = {lam:.0f} mJ per mistake.")
    for name, m in (("tree1", tree1), ("tree2", tree2),
                    ("rf12", models.forest().fit(X12, y)), ("rf16", models.forest().fit(X16, y))):
        joblib.dump(m, out_dir / f"{name}.joblib")
    return t, u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=1500.0, help="cost of one mistake in mJ (must be in LAMS)")
    datasets.add_args(ap)
    args = ap.parse_args()
    if args.lam not in LAMS:
        sys.exit(f"--lam must be one of {LAMS}")
    ds = datasets.from_args(args)

    df = ds.load()
    out_dir = paths.results_dir(ds.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (col, judged) in ds.tests.items():
        print("=" * 78)
        print(f"{name.upper()} TEST ({'judged' if judged else 'reported, not judged'}): {ds.test_text[name]}")
        print("Learning t and u inside each training split...", flush=True)
        run = run_once(df, col, args.lam)
        r, s, g, learned = run["results"], run["scores"], run["by_group"], run["learned"]
        r.drop(columns="id").to_csv(out_dir / f"phase4_{name}.csv", index=False)

        out = out_dir / f"phase4_{name}"
        out.mkdir(exist_ok=True)
        g["spread"] = g.max(axis=1) - g.min(axis=1)
        s.to_csv(out / "scores.csv")
        g.to_csv(out / "scores_by_group.csv")
        S.plot(s, str(out))
        learned.to_csv(out / "learned_t_u.csv", index=False)

        print(f"\nScores (V4 fixed t = {FIXED_T:.2f}, u = {FIXED_U:.2f}; V5 learned, lam {args.lam:.0f}):")
        print(s.round({"macro_f1": 3, "accuracy": 3, "mJ_per_window": 1, "pct_vibration": 1,
                       "pct_mic": 1, "pct_laptop": 1, "msgs_per_100": 1}).to_string())
        print("\nMacro F1 per test group:")
        print(g.round(3).to_string())
        tu = learned[learned["lam"] == args.lam]
        print(f"\nLearned t / u per test group (lam {args.lam:.0f}): "
              + ", ".join(f"{int(r.test_group)}: {r.t:.2f}/{r.u:.2f}" for r in tu.itertuples()))

        print("\nSuccess checks (PROJECT_PLAN.md section 5):")
        for claim, result, why in S.checks(s, fixed_part(run["curves"])):
            print(f"  [{result}] {claim}: {why}")

        if name == "main":
            c = run["curves"]
            c.to_csv(out_dir / "phase4_curves.csv", index=False)
            report.main_graph(c, report.summarize(s.reset_index()), args.lam,
                              out_dir / "phase4_main_graph.png")
            print("\nDoes any fixed setting beat V5? (at least as accurate AND at least as cheap)")
            for lam, f1, mj, ok in beaten_by_fixed(c):
                print(f"  lam {lam:>6.0f}: F1 {f1:.3f} at {mj:5.1f} mJ -> "
                      f"{'no fixed setting beats it' if ok else 'a fixed setting beats it'}")
        print()
    print(f"Saved everything to {out_dir}")


if __name__ == "__main__":
    main()
