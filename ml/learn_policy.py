"""Phase 4: learn the offload policy (V4) and compare it with every other version.

The policy is Danish's method (laptop/train.py + laptop/ladder.py):
  gate 1 and gate 2 are tiny logistic models that estimate "is the tree's answer wrong?"
  The edge climbs when that chance is above a cutoff. The cutoffs are chosen to minimise
      energy + lam x mistakes          (lam = how many mJ one wrong answer "costs")

The fair way to test it (nothing is learned from the test windows):
  for every test group g:
    1. inside the training groups only, train the trees on all but one and predict that
       one, so every training window gets an honest "was the tree right?" answer
    2. learn the gates and the cutoffs from those answers
    3. apply the trees (trained on all training groups) and the policy to the test group g

Run:  python ml/learn_policy.py               lam = 1500 mJ (train.py's default)
      python ml/learn_policy.py --lam 2500
      python ml/learn_policy.py --dataset fan   fan recordings (see ml/datasets.py)

Output in data/results/<dataset>/ (the hard test only exists for MaFaulDa):
  phase4_main.csv, phase4_hard.csv   results tables: V1, V2, V2MIC, NOMIC, V3 (0.80) and V4
  phase4_main/, phase4_hard/         scores, success checks and charts (score_results.py)
  phase4_main_graph.png              THE main graph: accuracy vs energy, fixed rule (V3 at
                                     every threshold) vs learned policy (V4 at every lam)
  phase4_curves.csv                  the numbers behind the main graph
"""
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

import paths  # noqa: F401  (sets up access to laptop/)
from common import FEATURES
from ladder import gate1_inputs, gate2_inputs, p_wrong
import check_unsure
import run_ladder as R
import score_results as S

LAMS = [0, 100, 250, 500, 1000, 1500, 2500, 4000, 8000, 20000]   # same list as train.py's chart
GRID = np.linspace(0, 1, 51)                                     # same cutoff grid as train.py
V3_THRESHOLD = 0.80


# ---- copied from laptop/train.py (it is a script, so it can't be imported) ----
def fit_gate(X, wrong):
    """Logistic model for P(wrong). Scaling is folded into the weights so the edge needs no scaler."""
    if wrong.all() or not wrong.any():
        return (np.zeros(X.shape[1]), 10.0 if wrong.all() else -10.0), np.full(len(X), float(wrong.all()))
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=2000)
    cv = min(5, int(wrong.sum()), int((~wrong).sum()))
    p_cv = cross_val_predict(lr, sc.transform(X), wrong, cv=max(2, cv), method="predict_proba")[:, 1]
    lr.fit(sc.transform(X), wrong)
    w = lr.coef_[0] / sc.scale_
    b = lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_)
    return (w, b), p_cv


def best_cutoffs(pw1: np.ndarray, pw2: np.ndarray, r1: np.ndarray, r2: np.ndarray,
                 r3: np.ndarray, lam: float) -> tuple[float, float]:
    """Cutoffs that minimise energy + lam x mistakes (train.py's grid search).
    Same search and same tie-breaking as train.py; the inner loop over b is done
    with arrays so it runs faster."""
    best = None
    c2 = pw2[None, :] > GRID[:, None]                     # one row per b
    for a in GRID:
        c1 = (pw1 > a)[None, :]
        step = np.where(~c1, 1, np.where(~c2, 2, 3))
        right = np.where(step == 1, r1, np.where(step == 2, r2, r3))
        energy = np.where(step == 1, R.E_VIB, np.where(step == 2, R.E_MIC, R.E_ALL))
        cost = energy.mean(1) + lam * (1 - right.mean(1))
        k = int(np.argmin(cost))
        if best is None or cost[k] < best[0]:
            best = (cost[k], a, GRID[k])
    return best[1], best[2]
# -------------------------------------------------------------------------------


def gate_inputs(p, F):
    g1 = gate1_inputs(p["tree1_conf"].to_numpy(), p["tree1_margin"].to_numpy(), F)
    g2 = gate2_inputs(p["tree2_conf"].to_numpy(), p["tree2_margin"].to_numpy(),
                      p["tree1_conf"].to_numpy(), F)
    return g1, g2


def learn_and_apply(df: pd.DataFrame, col: str, outer: pd.DataFrame,
                    seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """V4 results for every lam: {lam: results table}, plus the learned cutoffs."""
    feats = df.set_index("id")[FEATURES]
    v4 = {lam: [] for lam in LAMS}
    learned = []
    for g in sorted(df[col].unique()):
        train = df[df[col] != g]
        # 1. honest answers on the training windows (inner folds, training groups only)
        inner = R.predict_folds(train, col, seed, rf12=False)
        F_in = feats.loc[inner["id"]].to_numpy()
        lab = inner["label"].to_numpy()
        r1, r2, r3 = (inner["tree1"].to_numpy() == lab, inner["tree2"].to_numpy() == lab,
                      inner["rf16"].to_numpy() == lab)
        # 2. learn the gates and the cutoffs
        G1, G2 = gate_inputs(inner, F_in)
        gate1, pw1 = fit_gate(G1, ~r1)
        gate2, pw2 = fit_gate(G2, ~r2)
        # 3. apply to the test group
        test = outer[outer["group"] == g]
        F_t = feats.loc[test["id"]].to_numpy()
        T1, T2 = gate_inputs(test, F_t)
        q1, q2 = p_wrong(gate1, T1), p_wrong(gate2, T2)
        for lam in LAMS:
            cut1, cut2 = best_cutoffs(pw1, pw2, r1, r2, r3, lam)
            learned.append({"test_group": g, "lam": lam, "cut1": cut1, "cut2": cut2})
            c1, c2 = q1 > cut1, q2 > cut2
            step = np.where(~c1, 1, np.where(~c2, 2, 3))
            pred = np.select([step == 1, step == 2], [test["tree1"], test["tree2"]], test["rf16"])
            mj = np.select([step == 1, step == 2], [R.E_VIB, R.E_MIC], R.E_ALL)
            v4[lam].append(pd.DataFrame({"id": test["id"].to_numpy(), "true": test["label"].to_numpy(),
                                         "group": g, "version": "V4", "step": step,
                                         "pred": pred, "mJ": mj}))
    return {lam: pd.concat(t, ignore_index=True) for lam, t in v4.items()}, pd.DataFrame(learned)


def curves(outer: pd.DataFrame, v4: dict) -> pd.DataFrame:
    """The main graph's two lines: V3 at every threshold and V4 at every lam."""
    labels = sorted(outer["label"].unique())
    sw = R.sweep(outer)
    v3 = sw[sw["version"] == "V3"][["threshold", "macro_f1", "mJ_per_window", "pct_laptop"]]
    v3 = v3.rename(columns={"threshold": "setting"}).assign(rule="fixed (V3 threshold)")
    rows = [{"rule": "learned (V4 lam)", "setting": lam, "macro_f1": S.macro_f1(t, labels),
             "mJ_per_window": t["mJ"].mean(), "pct_laptop": 100 * (t["step"] == 3).mean()}
            for lam, t in v4.items()]
    return pd.concat([v3, pd.DataFrame(rows)], ignore_index=True)


def fixed_part(c: pd.DataFrame) -> pd.DataFrame:
    """The fixed rule's line (V3 at every threshold) from curves()."""
    return c[c["rule"].str.startswith("fixed")]


def beaten_by_fixed(c: pd.DataFrame) -> list:
    """For each V4 point: is there a fixed threshold that is at least as accurate AND at
    least as cheap? If not, no fixed rule beats it."""
    v3 = c[c["rule"].str.startswith("fixed")]
    out = []
    for _, r in c[c["rule"].str.startswith("learned")].iterrows():
        better = v3[(v3["macro_f1"] >= r["macro_f1"]) & (v3["mJ_per_window"] <= r["mJ_per_window"])]
        out.append((r["setting"], r["macro_f1"], r["mJ_per_window"], len(better) == 0))
    return out


def main_graph(c, s, lam, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    v3 = c[c["rule"].str.startswith("fixed")].sort_values("mJ_per_window")
    v4 = c[c["rule"].str.startswith("learned")].sort_values("mJ_per_window")
    ax.plot(v3["mJ_per_window"], v3["macro_f1"], "o-", color="#e0a030", ms=4,
            label="fixed rule (V3), every threshold")
    ax.plot(v4["mJ_per_window"], v4["macro_f1"], "s-", color="#3b6ea5", ms=5,
            label="learned policy (V4), every lam")
    for v, marker in (("V1", "v"), ("V2", "D"), ("V2MIC", "*"), ("NOMIC", "^")):
        if v in s.index:
            ax.scatter(s.loc[v, "mJ_per_window"], s.loc[v, "macro_f1"], marker=marker, s=70,
                       color="#555555", zorder=3)
            ax.annotate(S.show(v), (s.loc[v, "mJ_per_window"], s.loc[v, "macro_f1"]),
                        xytext=(6, -12), textcoords="offset points", fontsize=9)
    for v, txt in (("V3", f"V3 at {V3_THRESHOLD:.2f}"), ("V4", f"V4 (lam {lam:.0f})")):
        ax.scatter(s.loc[v, "mJ_per_window"], s.loc[v, "macro_f1"], s=160, facecolors="none",
                   edgecolors="k", zorder=4)
        ax.annotate(txt, (s.loc[v, "mJ_per_window"], s.loc[v, "macro_f1"]),
                    xytext=(8, 6), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Energy per window (mJ, from the part specs)")
    ax.set_ylabel("Macro F1 on recordings never seen")
    ax.set_title("Learned vs fixed offload policy (better = up and left)")
    ax.margins(x=0.08, y=0.08)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_once(df: pd.DataFrame, col: str, lam: float, seed: int = 0) -> dict:
    """One full Phase 4 run on one split. Returns the results table (V4 at lam), the
    scores, the per-group F1, the curves (V3 thresholds, V4 lams) and the learned cutoffs."""
    outer = R.predict_folds(df, col, seed)
    others = R.versions(outer, V3_THRESHOLD)
    v4, learned = learn_and_apply(df, col, outer, seed)
    r = pd.concat([others, v4[lam]], ignore_index=True)
    return {"results": r, "scores": S.score(r), "by_group": S.score_by_group(r),
            "curves": curves(outer, v4), "learned": learned}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=1500.0, help="cost of one mistake in mJ (must be in LAMS)")
    check_unsure.add_dataset_args(ap)
    args = ap.parse_args()
    if args.lam not in LAMS:
        sys.exit(f"--lam must be one of {LAMS}")
    ds = check_unsure.dataset_from_args(args)

    df = ds.load()
    out_dir = check_unsure.out_dir(ds)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (col, judged) in ds.tests.items():
        print("=" * 78)
        print(f"{name.upper()} TEST ({'judged' if judged else 'reported, not judged'}): {ds.test_text[name]}")
        print("Learning the policy inside each training split...", flush=True)
        run = run_once(df, col, args.lam)
        r, s, g, learned = run["results"], run["scores"], run["by_group"], run["learned"]
        r.drop(columns="id").to_csv(out_dir / f"phase4_{name}.csv", index=False)

        out = out_dir / f"phase4_{name}"
        out.mkdir(exist_ok=True)
        g["spread"] = g.max(axis=1) - g.min(axis=1)
        s.to_csv(out / "scores.csv")
        g.to_csv(out / "scores_by_group.csv")
        S.plot(s, str(out))
        learned.to_csv(out / "learned_cutoffs.csv", index=False)

        print(f"\nScores (V3 at threshold {V3_THRESHOLD:.2f}, V4 at lam {args.lam:.0f}):")
        print(s.round({"macro_f1": 3, "accuracy": 3, "mJ_per_window": 1, "pct_vibration": 1,
                       "pct_mic": 1, "pct_laptop": 1, "msgs_per_100": 1}).to_string())
        print("\nMacro F1 per test group:")
        print(g.round(3).to_string())
        cut = learned[learned["lam"] == args.lam]
        print(f"\nLearned cutoffs per test group (lam {args.lam:.0f}): "
              + ", ".join(f"{int(r.test_group)}: {r.cut1:.2f}/{r.cut2:.2f}" for r in cut.itertuples()))

        print("\nSuccess checks (PROJECT_PLAN.md section 5):")
        for claim, result, why in S.checks(s, fixed_part(run["curves"])):
            print(f"  [{result}] {claim}: {why}")

        if name == "main":
            c = run["curves"]
            c.to_csv(out_dir / "phase4_curves.csv", index=False)
            main_graph(c, s, args.lam, out_dir / "phase4_main_graph.png")
            print("\nDoes any fixed threshold beat V4? (at least as accurate AND at least as cheap)")
            for lam, f1, mj, ok in beaten_by_fixed(c):
                print(f"  lam {lam:>6.0f}: F1 {f1:.3f} at {mj:5.1f} mJ -> "
                      f"{'no fixed threshold beats it' if ok else 'a fixed threshold beats it'}")
        print()
    print(f"Saved everything to {out_dir}")


if __name__ == "__main__":
    main()
