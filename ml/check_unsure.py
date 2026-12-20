"""Phase 2 check: can the help ladder work on this data at all?

The ladder only makes sense if:
  1. tree 1 (vibration only, small enough for the ESP32) is SOMETIMES unsure,
  2. it is wrong MORE OFTEN when it is unsure than when it is sure, and
  3. the helpers (tree 2 with the mic, and the laptop model) get those unsure
     windows right more often than tree 1 does.

Every test trains on all groups but one, tests on that one, and repeats so every group
is tested once. Which tests there are depends on the dataset (ml/datasets.py):
  MaFaulDa  main test (groups dealt out across the speed range, judged) and
            hard test (speed bands, reported, not judged)
  fan       main test: the group is the recording day (or file)

Models use the same settings as laptop/train.py, plus class_weight="balanced" so a
small class is not ignored (agreed change, see docs/PROJECT_PLAN.md).

Output: printed check (PASS / FAIL), and in data/results/<dataset>/:
    phase2_predictions.csv   every test window: what each model said, how sure tree 1 was
    phase2_sure_vs_wrong.png how sure tree 1 is vs how often it is wrong (main test)

Run:  python ml/check_unsure.py                                   MaFaulDa
      python ml/check_unsure.py --dataset fan                     fan, laptop/data/rec_*.csv by day
      python ml/check_unsure.py --dataset fan --files "x/*.csv" --group-by file
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import paths
import datasets
import models

# "Unsure" = tree 1's confidence is below this. 0.80 is the fixed rule in the
# firmware, so this is the same line the fixed ladder would draw.
UNSURE_BELOW = 0.80

# Pass rules.
MIN_UNSURE = 0.05      # at least 5% of windows are unsure (otherwise nothing to ask about)
MAX_UNSURE = 0.60      # at most 60% (otherwise tree 1 is useless and V2 always wins)
WRONG_RATIO = 2.0      # unsure windows are wrong at least 2x as often as sure ones


def out_dir(ds) -> Path:
    return paths.results_dir(ds.name)


def run_folds(df: pd.DataFrame, col: str, seed: int = 0) -> pd.DataFrame:
    """Tree 1, tree 2 and the laptop model (rf16) on every window, out of fold: each test
    group is predicted by models trained on all the other groups. Adds whether tree 1
    is unsure and whether each model was right."""
    keep = [c for c in ("id", "recording", "speed_hz", "label") if c in df.columns]
    out = []
    for g in sorted(df[col].unique()):
        train, test = df[df[col] != g], df[df[col] == g]
        res = test[keep].copy()
        res["test_group"] = g
        for name, (clf, cols) in models.ladder_models(seed, rf12=False).items():
            name = "laptop" if name == "rf16" else name
            clf.fit(train[cols].values, train["label"].values)
            proba = clf.predict_proba(test[cols].values)
            res[name] = clf.classes_[proba.argmax(1)]
            if name == "tree1":
                res["tree1_conf"] = proba.max(1)
        out.append(res)
    r = pd.concat(out, ignore_index=True)
    r["unsure"] = r["tree1_conf"] < UNSURE_BELOW
    for m in ("tree1", "tree2", "laptop"):
        r[f"{m}_ok"] = r[m] == r["label"]
    return r


def f1(y, p, labels) -> float:
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)


def per_group_table(r: pd.DataFrame, labels: list) -> pd.DataFrame:
    rows = []
    for g, d in list(r.groupby("test_group")) + [("all", r)]:
        sure, uns = d[~d["unsure"]], d[d["unsure"]]
        row = {"test group": g}
        if "speed_hz" in d.columns:
            row["speeds (Hz)"] = f"{d['speed_hz'].min():.0f}-{d['speed_hz'].max():.0f}"
        row.update({
            "windows": len(d),
            "F1 tree1": f1(d["label"], d["tree1"], labels),
            "F1 tree2": f1(d["label"], d["tree2"], labels),
            "F1 laptop": f1(d["label"], d["laptop"], labels),
            "% unsure": 100 * d["unsure"].mean(),
            "% wrong when sure": 100 * (1 - sure["tree1_ok"].mean()) if len(sure) else np.nan,
            "% wrong when unsure": 100 * (1 - uns["tree1_ok"].mean()) if len(uns) else np.nan,
        })
        rows.append(row)
    t = pd.DataFrame(rows).set_index("test group")
    return t.round({"F1 tree1": 3, "F1 tree2": 3, "F1 laptop": 3, "% unsure": 1,
                    "% wrong when sure": 1, "% wrong when unsure": 1})


def report_main(r: pd.DataFrame, ds) -> list:
    """Prints the main test and returns the 3 checks as (claim, ok, explanation)."""
    names = ds.labels
    labels = sorted(r["label"].unique())
    print("=" * 70)
    print(f"MAIN TEST: {ds.test_text['main']}")
    print(f"{len(r)} test windows. 'Unsure' = tree 1's confidence below {UNSURE_BELOW:.2f}.\n")
    print(per_group_table(r, labels).to_string())

    print("\nPer true label:")
    by = r.groupby("label").agg(windows=("unsure", "size"),
                                pct_unsure=("unsure", "mean"),
                                tree1_right=("tree1_ok", "mean"))
    by.index = [names.get(i, i) for i in by.index]
    by[["pct_unsure", "tree1_right"]] *= 100
    print(by.rename(columns={"pct_unsure": "% unsure", "tree1_right": "% tree 1 right"}).round(1).to_string())

    uns = r[r["unsure"]]
    print(f"\nOn the {len(uns)} unsure windows, % right:")
    for m, what in (("tree1", "tree 1 (vibration only)"), ("tree2", "tree 2 (+ mic)"),
                    ("laptop", "laptop model")):
        print(f"  {what:26s} {100 * uns[f'{m}_ok'].mean():5.1f}%" if len(uns) else f"  {what}: n/a")

    print("\nTree 1 mistakes (rows = true, columns = what tree 1 said):")
    order = [names.get(i, i) for i in labels]
    cm = pd.crosstab(r["label"].map(lambda i: names.get(i, i)), r["tree1"].map(lambda i: names.get(i, i)))
    print(cm.reindex(index=order, columns=order, fill_value=0).to_string())

    share = r["unsure"].mean()
    sure_wrong = 1 - r.loc[~r["unsure"], "tree1_ok"].mean()
    uns_wrong = 1 - uns["tree1_ok"].mean() if len(uns) else 0.0
    ratio = uns_wrong / sure_wrong if sure_wrong > 0 else np.inf
    t1 = uns["tree1_ok"].mean() if len(uns) else np.nan
    t2 = uns["tree2_ok"].mean() if len(uns) else np.nan
    lp = uns["laptop_ok"].mean() if len(uns) else np.nan
    checks = [
        ("Tree 1 is sometimes unsure",
         MIN_UNSURE <= share <= MAX_UNSURE,
         f"{100 * share:.1f}% unsure (need {100 * MIN_UNSURE:.0f}% to {100 * MAX_UNSURE:.0f}%)"),
        ("Tree 1 is wrong more often when unsure",
         ratio >= WRONG_RATIO,
         f"wrong {100 * uns_wrong:.1f}% when unsure vs {100 * sure_wrong:.1f}% when sure "
         f"({ratio:.1f}x, need {WRONG_RATIO:.0f}x)"),
        ("Asking for help fixes unsure windows",
         len(uns) > 0 and max(t2, lp) > t1,
         f"right on unsure windows: tree 1 {100 * t1:.1f}%, tree 2 {100 * t2:.1f}%, laptop {100 * lp:.1f}%"),
    ]
    print("\nPhase 2 check (main test)")
    for claim, ok, why in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {claim}: {why}")
    passed = all(ok for _, ok, _ in checks)
    print("\nResult:", "PASS, the ladder has something to do on this data." if passed
          else "FAIL, see docs/PROJECT_PLAN.md Phase 2: make the task harder before going on.")
    return checks


def report_other(name, r, ds):
    print("\n" + "=" * 70)
    print(f"{name.upper()} TEST: {ds.test_text[name]}\n")
    print(per_group_table(r, sorted(r["label"].unique())).to_string())


def plot(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    edges = np.array([0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001])
    r = r.assign(bin=pd.cut(r["tree1_conf"], edges, right=False))
    b = r.groupby("bin", observed=False).agg(n=("tree1_ok", "size"), right=("tree1_ok", "mean"))
    labels = [f"{lo:.2f}–{min(hi, 1):.2f}" for lo, hi in zip(edges[:-1], edges[1:])]
    wrong = 100 * (1 - b["right"].to_numpy())

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(labels))
    colors = ["#c0504d" if lo < UNSURE_BELOW else "#3b6ea5" for lo in edges[:-1]]
    ax.bar(x, np.nan_to_num(wrong), color=colors)
    for i, (w, n) in enumerate(zip(wrong, b["n"])):
        ax.text(i, (0 if np.isnan(w) else w) + 1, f"n={n}", ha="center", fontsize=8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_xlabel("How sure tree 1 is (its confidence)")
    ax.set_ylabel("% of windows tree 1 gets wrong")
    ax.set_title(f"Tree 1 on recordings it never saw (red = unsure, below {UNSURE_BELOW:.2f})")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(ds=None) -> list:
    """Run the Phase 2 check. Called with no dataset, reads it from the command line."""
    if ds is None:
        ap = argparse.ArgumentParser()
        add_dataset_args(ap)
        ds = dataset_from_args(ap.parse_args())
    df = ds.load()
    results = {name: run_folds(df, col) for name, (col, _) in ds.tests.items()}
    checks = report_main(results["main"], ds)
    for name in results:
        if name != "main":
            report_other(name, results[name], ds)
    out = out_dir(ds)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([r.assign(test=name) for name, r in results.items()], ignore_index=True) \
        .to_csv(out / "phase2_predictions.csv", index=False)
    plot(results["main"], out / "phase2_sure_vs_wrong.png")
    print(f"\nSaved predictions and chart to {out}")
    return checks


def add_dataset_args(ap: argparse.ArgumentParser) -> None:
    """The --dataset, --files and --group-by options, shared by every script."""
    ap.add_argument("--dataset", choices=["mafaulda", "fan"], default="mafaulda")
    ap.add_argument("--files", help='fan only: which CSV files (default "laptop/data/rec_*.csv")')
    ap.add_argument("--group-by", choices=["day", "file"], default="day",
                    help="fan only: test on a day never seen (default) or a file never seen")


def dataset_from_args(args: argparse.Namespace):
    return datasets.get(args.dataset, args.files, args.group_by)


if __name__ == "__main__":
    main()
