"""The model study: do the speed-aware numbers (Stage A) or a different chip model
(Stage B) make the CHIP right more often, without asking the laptop more?

Every setup runs the whole existing pipeline (learn_policy.run_once): the same test
groups, the same learned t and u, the same alert scoring (alert_score.py).

How a winner is chosen (fixed before running, see the plan in ml/README.md):
  - by the project's own cost, energy + lam x mistakes, reached with the learned t and u
    on the TRAINING groups' honest answers ("inner cost"). The test windows never pick.
  - the winner is then kept only if, on the test, against the setup before the study:
      V5 F1 at least +0.01, % asked the laptop not higher, false alarms not higher,
      hard test F1 not lower, and it fits the chip
  - every setup is reported, winners and losers (the ablation table)

Run (several setups at once, one per process):
    python ml/model_study.py --stage a                  speed-aware numbers, 3 repeats
    python ml/model_study.py --stage b --features speed chip models on those numbers
    python ml/model_study.py --stage final --repeats 10       stage b's pick, every part on its own

Output in data/results/mafaulda/: study_<stage>_runs.csv, study_<stage>_alerts.csv,
study_<stage>_hard.csv, study_<stage>_chip.csv, and a summary printed at the end.
"""
import argparse
import os
import time
from functools import partial
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

import paths
import alert_score as A
import datasets
import learn_policy as L
import models
import score_results as S
import speed_features as F
from common import ACC_FEATURES, FEATURES

LAM = 1500.0
SPEED_CACHE = paths.DATA_DIR / "features" / "mafaulda_speed.csv"
FEATURE_SETS = {"none": (), "speed": tuple(F.SPEED_FEATURES), "ratios": ("ratio21", "harm")}


# ---------- chip model candidates (tree 1, tree 2). Module level so processes can use them.
def deeper_tree(depth, seed=0):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=8,
                                  class_weight=models.CLASS_WEIGHT, random_state=seed)


def small_forest(seed=0):
    return RandomForestClassifier(n_estimators=5, max_depth=6, min_samples_leaf=8,
                                  class_weight=models.CLASS_WEIGHT, random_state=seed, n_jobs=1)


def small_boost(seed=0):
    return models.boosted(seed)     # the same settings: the study's pick became the project's model


tree_d6, tree_d7, tree_d8, tree_d9 = (partial(deeper_tree, d) for d in (6, 7, 8, 9))
CHIP = {  # name -> (tree 1, tree 2)
    "tree": (models.single_tree1, models.single_tree2),   # before the study: depth 4 and 5
    "tree_d6": (tree_d6, tree_d7),
    "tree_d8": (tree_d8, tree_d9),
    "forest5": (small_forest, small_forest),
    "boost": (small_boost, small_boost),
}


def setup_for(features: str, chip: str) -> models.Setup:
    t1, t2 = CHIP[chip]
    name = "before" if (features, chip) == ("none", "tree") else f"{features}+{chip}"
    return models.Setup(name=name, extra=FEATURE_SETS[features], tree1=t1, tree2=t2)


STAGES = {
    "a": lambda feats: [setup_for(f, "tree") for f in ("none", "speed", "ratios")],
    "b": lambda feats: [setup_for("none", "tree")] + [setup_for(feats, c) for c in CHIP],
    # the final check of stage b's pick, with what each part adds on its own
    "final": lambda feats: [setup_for("none", "tree"), setup_for(feats, "tree"),
                            setup_for("none", "boost"), setup_for(feats, "boost")],
}
THREADS_PER_RUN = "2"   # several runs at once: without a limit each one grabs every core and they crawl


# ---------- data
def speed_table() -> pd.DataFrame:
    """The 5 speed-aware numbers of every MaFaulDa window (computed once, then cached)."""
    if SPEED_CACHE.exists():
        return pd.read_csv(SPEED_CACHE)
    z = np.load(paths.DATA_DIR / "windows" / "mafaulda_windows.npz")
    t = F.table(z["vib"])
    t.to_csv(SPEED_CACHE, index=False)
    return t


def load(seed: int) -> pd.DataFrame:
    df = datasets.get("mafaulda").load(seed)
    return df.merge(speed_table(), on="id", how="left", validate="one_to_one")


# ---------- one run (in its own process)
def run_one(task):
    setup, seed, test = task
    t0 = time.time()
    df = load(seed)
    col = {"main": "group", "hard": "speed_band"}[test]
    run = L.run_once(df, col, LAM, seed, setup)
    r, s = run["results"], run["scores"]
    labels = sorted(r["true"].unique())
    pf = S.per_fault_f1(r, labels)
    scores = s.reset_index()[["version", "macro_f1", "mJ_per_window", "pct_laptop"]].assign(
        normal_f1=lambda d: d["version"].map(pf[0]))
    inner = run["learned"].query("lam == @LAM")["inner_cost"].mean()
    out = {"setup": setup.name, "repeat": seed, "test": test, "inner_cost": inner,
           "scores": scores, "secs": time.time() - t0}
    if test == "main":
        out["alerts"] = A.score(r, df, seed)
    return out


# ---------- size of a chip model
def chip_size(clf) -> dict:
    """Nodes, bytes (10 per node: feature, threshold, two children, as laptop/device_export.py
    stores them in flash) and the most comparisons one decision can take."""
    if hasattr(clf, "tree_"):
        trees = [clf.tree_]
    elif hasattr(clf, "estimators_"):
        trees = [e.tree_ for e in clf.estimators_]
    else:                                  # HistGradientBoosting: one tree per class per round
        trees = [p for it in clf._predictors for p in it]
    if hasattr(trees[0], "node_count"):
        nodes = sum(t.node_count for t in trees)
        depth = sum(t.max_depth for t in trees)
    else:
        nodes = sum(len(p.nodes) for p in trees)
        depth = sum(int(p.nodes["depth"].max()) for p in trees)
    return {"trees": len(trees), "nodes": nodes, "bytes": 10 * nodes, "comparisons": depth}


def chip_table(setups) -> pd.DataFrame:
    df = load(0)
    rows = []
    for s in setups:
        for step, cols in (("tree 1", ACC_FEATURES + list(s.extra)), ("tree 2", FEATURES + list(s.extra))):
            clf = (s.tree1 if step == "tree 1" else s.tree2)(0).fit(df[cols].values, df["label"].values)
            rows.append({"setup": s.name, "step": step, "numbers": len(cols), **chip_size(clf)})
    return pd.DataFrame(rows)


# ---------- summary
def summarize(results) -> pd.DataFrame:
    main = [x for x in results if x["test"] == "main"]
    sc = pd.concat([x["scores"].assign(setup=x["setup"], repeat=x["repeat"]) for x in main])
    al = pd.concat([x["alerts"].assign(setup=x["setup"], repeat=x["repeat"]) for x in main])
    inner = pd.DataFrame([{"setup": x["setup"], "repeat": x["repeat"], "inner_cost": x["inner_cost"]}
                          for x in main])
    hard = pd.concat([x["scores"].assign(setup=x["setup"]) for x in results if x["test"] == "hard"])
    v5 = sc[sc["version"] == "V5"].groupby("setup")
    out = pd.DataFrame({
        "inner_cost": inner.groupby("setup")["inner_cost"].mean(),
        "V5_f1": v5["macro_f1"].mean(), "V5_f1_sd": v5["macro_f1"].std(),
        "V5_normal_f1": v5["normal_f1"].mean(),
        "V5_mJ": v5["mJ_per_window"].mean(), "V5_pct_laptop": v5["pct_laptop"].mean(),
        "V1_f1": sc[sc["version"] == "V1"].groupby("setup")["macro_f1"].mean(),
        "V5_false_alarms": al[al["version"] == "V5"].groupby("setup")["false_alarms"].mean(),
        "V5_hard_f1": hard[hard["version"] == "V5"].set_index("setup")["macro_f1"],
    })
    return out.sort_values("inner_cost"), sc, al, hard


def passes(row, base) -> list:
    """The keep rules (fixed in advance), as (rule, ok) pairs, against the setup before the study."""
    return [("V5 F1 at least +0.01", row["V5_f1"] >= base["V5_f1"] + 0.01),
            ("laptop not asked more", row["V5_pct_laptop"] <= base["V5_pct_laptop"] + 1e-9),
            ("false alarms not higher", row["V5_false_alarms"] <= base["V5_false_alarms"] + 1e-9),
            ("hard test not worse", row["V5_hard_f1"] >= base["V5_hard_f1"] - 1e-9)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES), default="a")
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="speed",
                    help="stage b: which numbers the chip models get")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = THREADS_PER_RUN          # the worker processes inherit this
    setups = STAGES[args.stage](args.features)
    speed_table()                                   # build the cache once, before the processes
    tasks = [(s, seed, "main") for s in setups for seed in range(args.repeats)]
    tasks += [(s, 0, "hard") for s in setups]
    t0 = time.time()
    print(f"Stage {args.stage}: {len(setups)} setups x {args.repeats} repeats + hard test "
          f"= {len(tasks)} runs on {args.workers} processes...", flush=True)
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for k, res in enumerate(pool.map(run_one, tasks), 1):
            results.append(res)
            print(f"  [{k}/{len(tasks)}] {res['setup']} {res['test']} repeat {res['repeat']} "
                  f"({res['secs']:.0f} s)", flush=True)

    summary, sc, al, hard = summarize(results)
    chip = chip_table(setups)
    out = paths.results_dir("mafaulda")
    out.mkdir(parents=True, exist_ok=True)
    tag = f"study_{args.stage}"
    summary.to_csv(out / f"{tag}_summary.csv")
    sc.to_csv(out / f"{tag}_runs.csv", index=False)
    al.to_csv(out / f"{tag}_alerts.csv", index=False)
    hard.to_csv(out / f"{tag}_hard.csv", index=False)
    chip.to_csv(out / f"{tag}_chip.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Sorted by inner cost (training groups only: "
          "this is what picks the winner):")
    print(summary.round(3).to_string())
    print("\nChip size:")
    print(chip.to_string(index=False))
    base = summary.loc["before"]
    best = summary.index[0]
    print(f"\nChosen by inner cost: {best}")
    if best != "before":
        for rule, ok in passes(summary.loc[best], base):
            print(f"  [{'PASS' if ok else 'FAIL'}] {rule}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
