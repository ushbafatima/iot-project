"""Step 1: is there room for the help ladder?

The ladder only helps if the small vibration model (tree 1) is sometimes
unsure, is more often wrong when unsure, and the later steps (sound, laptop)
fix some of those mistakes. This script checks exactly that.

Fair test: we train on some rotation speeds and test on speeds the models
never saw (5 speed bands, each one takes a turn as the test band).

Run from the project folder (after build_features.py):
    python ml/check_room.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from esp_sim import ALL_FEATURES, VIB_FEATURES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "features" / "mafaulda.csv"
RESULTS = ROOT / "ml" / "results"

N_BANDS = 5
TREE_DEPTH = 6          # at most 127 nodes: small enough for the ESP32
MIN_LEAF = 10           # leaves need several windows, so "how sure" means something
SEED = 0


def small_tree() -> DecisionTreeClassifier:
    return DecisionTreeClassifier(max_depth=TREE_DEPTH, min_samples_leaf=MIN_LEAF,
                                  class_weight="balanced", random_state=SEED)


def big_model() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  n_jobs=-1, random_state=SEED)


def speed_bands(df: pd.DataFrame) -> pd.Series:
    """Give every recording a speed band 0..N_BANDS-1 (equal numbers of recordings)."""
    per_rec = df.groupby("recording")["speed_hz"].first()
    bands = pd.qcut(per_rec.rank(method="first"), N_BANDS, labels=False)
    return df["recording"].map(bands)


def run_folds(df: pd.DataFrame) -> pd.DataFrame:
    """Train on 4 speed bands, predict the 5th. Returns one row per window."""
    df = df.copy()
    df["band"] = speed_bands(df)
    classes = sorted(df.label.unique())
    out = []
    for band in range(N_BANDS):
        train, test = df[df.band != band], df[df.band == band]
        t1 = small_tree().fit(train[VIB_FEATURES], train.label)
        t2 = small_tree().fit(train[ALL_FEATURES], train.label)
        rf = big_model().fit(train[ALL_FEATURES], train.label)
        p1 = t1.predict_proba(test[VIB_FEATURES])
        p2 = t2.predict_proba(test[ALL_FEATURES])
        p3 = rf.predict_proba(test[ALL_FEATURES])
        res = test[["recording", "label", "speed_hz", "band"]].copy()
        for name, p, m in [("t1", p1, t1), ("t2", p2, t2), ("rf", p3, rf)]:
            res[f"{name}_pred"] = np.array(m.classes_)[p.argmax(1)]
            res[f"{name}_conf"] = p.max(1)
        res["t1_nodes"] = t1.tree_.node_count
        res["t2_nodes"] = t2.tree_.node_count
        out.append(res)
    res = pd.concat(out)
    assert sorted(res.label.unique()) == classes
    return res


def ladder(res: pd.DataFrame, th1: float, th2: float) -> dict:
    """Simulate the 3-step ladder and the 2-step version at fixed thresholds."""
    sure1 = res.t1_conf >= th1
    sure2 = res.t2_conf >= th2
    lad = np.where(sure1, res.t1_pred, np.where(sure2, res.t2_pred, res.rf_pred))
    two = np.where(sure1, res.t1_pred, res.rf_pred)
    f1 = lambda p: f1_score(res.label, p, average="macro")  # noqa: E731
    return {
        "two_step_f1": f1(two), "two_step_offload": float((~sure1).mean()),
        "ladder_f1": f1(lad), "ladder_listen": float((~sure1).mean()),
        "ladder_offload": float((~sure1 & ~sure2).mean()),
    }


def main() -> None:
    df = pd.read_csv(FEATURES)
    print(f"{len(df)} windows, {df.recording.nunique()} recordings")
    print(df.groupby("label").recording.nunique().rename("recordings").to_string(), "\n")

    res = run_folds(df)
    f1 = lambda col: f1_score(res.label, res[col], average="macro")  # noqa: E731
    correct1 = res.t1_pred == res.label

    print("=== How good is each model on unseen speeds? (macro F1, 1.0 = perfect) ===")
    print(f"  tree 1 (vibration only, on ESP32):   {f1('t1_pred'):.3f}")
    print(f"  tree 2 (vibration + sound, on ESP32): {f1('t2_pred'):.3f}")
    print(f"  big model (laptop):                  {f1('rf_pred'):.3f}")
    print(f"  tree sizes: tree 1 up to {res.t1_nodes.max()} nodes, "
          f"tree 2 up to {res.t2_nodes.max()} nodes\n")

    print("=== Is tree 1 sometimes unsure, and more wrong when unsure? ===")
    for th in (0.7, 0.8, 0.9):
        unsure = res.t1_conf < th
        acc_sure = correct1[~unsure].mean() if (~unsure).any() else float("nan")
        acc_unsure = correct1[unsure].mean() if unsure.any() else float("nan")
        print(f"  sureness < {th}: {unsure.mean():6.1%} of windows unsure | "
              f"right when sure {acc_sure:6.1%} | right when unsure {acc_unsure:6.1%}")
    print()

    print("=== On the windows where tree 1 is unsure (< 0.8), who fixes them? ===")
    u = res[res.t1_conf < 0.8]
    if len(u):
        for name, col in [("tree 1", "t1_pred"), ("tree 2 (+sound)", "t2_pred"),
                          ("big model", "rf_pred")]:
            print(f"  {name:16s} right on {(u[col] == u.label).mean():6.1%} of them")
    print()

    print("=== Quick ladder check (thresholds 0.8 / 0.8) ===")
    r = ladder(res, 0.8, 0.8)
    print(f"  two-step: F1 {r['two_step_f1']:.3f}, asks laptop {r['two_step_offload']:.1%}")
    print(f"  ladder:   F1 {r['ladder_f1']:.3f}, listens {r['ladder_listen']:.1%}, "
          f"asks laptop {r['ladder_offload']:.1%}")
    print()

    # Picture: how sure tree 1 is when right vs wrong.
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 21)
    ax.hist(res.t1_conf[correct1], bins=bins, alpha=0.7, label="tree 1 right", color="tab:green")
    ax.hist(res.t1_conf[~correct1], bins=bins, alpha=0.7, label="tree 1 wrong", color="tab:red")
    ax.set_xlabel("How sure tree 1 was")
    ax.set_ylabel("Number of windows")
    ax.set_title("Tree 1 (vibration only) on unseen speeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "step1_confidence.png", dpi=120)
    res.to_csv(RESULTS / "step1_predictions.csv", index=False)
    print(f"Saved {RESULTS / 'step1_confidence.png'}")


if __name__ == "__main__":
    main()
