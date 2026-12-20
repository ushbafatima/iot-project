"""Phase 2 check: can the help ladder work on this data at all?

The ladder only makes sense if:
  1. tree 1 (vibration only, small enough for the ESP32) is SOMETIMES unsure,
  2. it is wrong MORE OFTEN when it is unsure than when it is sure, and
  3. the helpers (tree 2 with the mic, and the laptop model) get those unsure
     windows right more often than tree 1 does.

Fair test: train on 4 speed groups, test on the 5th, and repeat so every group
is tested once. The models use the same settings as laptop/train.py.

Input:  data/features/mafaulda_group0.csv ... group4.csv  (from prepare_mafaulda.py)
Output: printed check (PASS / FAIL), and in data/results/:
    phase2_predictions.csv   every test window: what each model said and how sure tree 1 was
    phase2_sure_vs_wrong.png how sure tree 1 is vs how often it is wrong

Run:  python ml/check_unsure.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
FEAT_DIR = ROOT / "data" / "features"
OUT_DIR = ROOT / "data" / "results"

sys.path.insert(0, str(ROOT / "laptop"))
from common import ACC_FEATURES, FEATURES  # noqa: E402

NAMES = {0: "normal", 1: "imbalance", 2: "misalignment"}

# "Unsure" = tree 1's confidence is below this. 0.80 is the fixed rule in the
# firmware (DEFAULT_THRESHOLD), so this is the same line V3 would draw.
UNSURE_BELOW = 0.80

# Pass rules.
MIN_UNSURE = 0.05      # at least 5% of windows are unsure (otherwise nothing to ask about)
MAX_UNSURE = 0.60      # at most 60% (otherwise tree 1 is useless and V2 always wins)
WRONG_RATIO = 2.0      # unsure windows are wrong at least 2x as often as sure ones


def models():
    """Same settings as laptop/train.py."""
    return {
        "tree1": (DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, random_state=0), ACC_FEATURES),
        "tree2": (DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, random_state=0), FEATURES),
        "laptop": (RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=0, n_jobs=-1), FEATURES),
    }


def load():
    files = sorted(FEAT_DIR.glob("mafaulda_group*.csv"))
    if len(files) != 5:
        sys.exit(f"expected 5 files in {FEAT_DIR}, found {len(files)}. Run ml/prepare_mafaulda.py first")
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["group"] = int(f.stem.replace("mafaulda_group", ""))
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def run_folds(df):
    out = []
    for g in sorted(df["group"].unique()):
        train, test = df[df["group"] != g], df[df["group"] == g]
        res = test[["group", "label"]].copy()
        for name, (clf, cols) in models().items():
            clf.fit(train[cols].values, train["label"].values)
            proba = clf.predict_proba(test[cols].values)
            res[name] = clf.classes_[proba.argmax(1)]
            if name == "tree1":
                res["tree1_conf"] = proba.max(1)
        out.append(res)
    return pd.concat(out, ignore_index=True)


def f1(y, p):
    return f1_score(y, p, labels=sorted(NAMES), average="macro", zero_division=0)


def report(r):
    labels_all = sorted(NAMES)
    r["unsure"] = r["tree1_conf"] < UNSURE_BELOW
    for m in ("tree1", "tree2", "laptop"):
        r[f"{m}_ok"] = r[m] == r["label"]

    print(f"Fair test: train on 4 speed groups, test on the 5th. {len(r)} test windows.")
    print(f"'Unsure' means tree 1's confidence is below {UNSURE_BELOW:.2f}.\n")

    rows = []
    for g, d in list(r.groupby("group")) + [("all", r)]:
        sure, uns = d[~d["unsure"]], d[d["unsure"]]
        rows.append({
            "test group": g,
            "F1 tree1": f1(d["label"], d["tree1"]),
            "F1 tree2": f1(d["label"], d["tree2"]),
            "F1 laptop": f1(d["label"], d["laptop"]),
            "% unsure": 100 * d["unsure"].mean(),
            "% wrong when sure": 100 * (1 - sure["tree1_ok"].mean()) if len(sure) else np.nan,
            "% wrong when unsure": 100 * (1 - uns["tree1_ok"].mean()) if len(uns) else np.nan,
        })
    t = pd.DataFrame(rows).set_index("test group")
    print(t.round({"F1 tree1": 3, "F1 tree2": 3, "F1 laptop": 3, "% unsure": 1,
                   "% wrong when sure": 1, "% wrong when unsure": 1}).to_string())

    # Which faults are tree 1 unsure about?
    print("\nPer true label (all groups together):")
    by = r.groupby("label").agg(windows=("unsure", "size"),
                                pct_unsure=("unsure", "mean"),
                                tree1_right=("tree1_ok", "mean"))
    by.index = [NAMES[i] for i in by.index]
    by["pct_unsure"] *= 100
    by["tree1_right"] *= 100
    print(by.rename(columns={"pct_unsure": "% unsure", "tree1_right": "% tree 1 right"}).round(1).to_string())

    # Do the helpers fix the unsure windows?
    uns = r[r["unsure"]]
    print(f"\nOn the {len(uns)} unsure windows, % right:")
    for m, what in (("tree1", "tree 1 (vibration only)"), ("tree2", "tree 2 (+ mic)"),
                    ("laptop", "laptop model")):
        print(f"  {what:26s} {100 * uns[f'{m}_ok'].mean():5.1f}%" if len(uns) else f"  {what}: n/a")

    print("\nTree 1 mistakes (rows = true, columns = what tree 1 said):")
    cm = pd.crosstab(r["label"].map(NAMES), r["tree1"].map(NAMES))
    print(cm.reindex(index=[NAMES[i] for i in labels_all], columns=[NAMES[i] for i in labels_all],
                     fill_value=0).to_string())

    # The checks.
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
    print("\nPhase 2 check")
    for claim, ok, why in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {claim}: {why}")
    passed = all(ok for _, ok, _ in checks)
    print("\nResult:", "PASS, the ladder has something to do on this data." if passed
          else "FAIL, see docs/PROJECT_PLAN.md Phase 2: make the task harder before going on.")
    return t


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
    ax.set_xticks(x, labels, rotation=0, fontsize=8)
    ax.set_xlabel("How sure tree 1 is (its confidence)")
    ax.set_ylabel("% of windows tree 1 gets wrong")
    ax.set_title(f"Tree 1 on unseen speeds (red = unsure, below {UNSURE_BELOW:.2f})")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df = load()
    r = run_folds(df)
    report(r)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT_DIR / "phase2_predictions.csv", index=False)
    plot(r, OUT_DIR / "phase2_sure_vs_wrong.png")
    print(f"\nSaved predictions and chart to {OUT_DIR}")


if __name__ == "__main__":
    main()
