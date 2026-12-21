"""Phase 4 scoring: turn results tables into the numbers and charts for the report.

Input: one or more results CSV files (the "results table" from docs/PROJECT_PLAN.md
section 7). One row per test window. Columns:

    version   V1, V2, V3, V4, V5, or V2MIC (reference only) (case does not matter)
    true      true label (int)
    step      which step decided: 1 vibration, 2 mic, 3 laptop
    pred      predicted label (int)
    mJ        energy used by the device for this window, in millijoules
    s         optional: how long the window took, in seconds (for the extra wait)
    group     optional: speed group the window came from (for the per-group table)

Output (in --out, default data/results/):
    scores.csv                one row per version
    scores_by_group.csv       macro F1 per version and group (only if "group" is given)
    accuracy_vs_energy.png    one dot per version
    steps.png                 who decided, per version
and the success checks from PROJECT_PLAN.md section 5, printed as PASS / FAIL.

Run:
    python ml/score_results.py data/results/results_*.csv
    python ml/score_results.py --demo        # made-up table, to check the script itself
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ORDER = ["V1", "V2", "V2MIC", "V3", "V4", "V5"]
# V2MIC = everything to the laptop WITH sound: software-only reference (best possible
# accuracy and what it costs). Shown in the tables and charts, not used in the checks.
DISPLAY = {"V3": "V3 (no mic)", "V2MIC": "V2 + mic (ref)"}


def show(v):
    return DISPLAY.get(v, v)
STEP_NAMES = {1: "vibration", 2: "mic", 3: "laptop"}
LABELS = {
    "mafaulda": {0: "normal", 1: "imbalance", 2: "misalignment"},
    "fan": {0: "normal", 1: "imbalance", 2: "obstruction", 3: "blocked", 4: "off"},
}

# Success rules (PROJECT_PLAN.md section 5).
F1_CLOSE = 0.02   # "within 2%": V5 may be at most 2 points of F1 below V2
SAME_F1 = 0.01    # "about the same accuracy": within 1 point of F1
SAME_MJ = 0.05    # "about the same energy": within 5%

REQUIRED = ["version", "true", "step", "pred", "mJ"]

# Battery life, to make the energy concrete: how many checks (windows) one charge of a
# common 2,000 mAh Li-ion cell at 3.7 V pays for. Converter losses and sleep between checks
# are ignored, so it's an upper bound; the ratios between versions are what matter.
BATTERY_MAH = 2000
BATTERY_V = 3.7
BATTERY_MJ = BATTERY_MAH * 3.6 * BATTERY_V * 1000     # mAh -> C (x 3.6), x V -> J, -> mJ


def load(paths):
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            sys.exit(f"{p}: missing columns {missing}. Needed: {REQUIRED} (+ optional 'group')")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["version"] = df["version"].astype(str).str.upper().str.replace("-", "").str.strip()
    bad = sorted(set(df["version"]) - set(ORDER))
    if bad:
        sys.exit(f"unknown version names {bad}. Use {ORDER}")
    bad_steps = sorted(set(df["step"]) - set(STEP_NAMES))
    if bad_steps:
        sys.exit(f"unknown step values {bad_steps}. Use 1, 2 or 3")
    if df["mJ"].isna().any():
        sys.exit("some rows have no energy (mJ is empty)")
    return df


def macro_f1(d, labels):
    return f1_score(d["true"], d["pred"], labels=labels, average="macro", zero_division=0)


def score(df):
    labels = sorted(df["true"].unique())   # every true label counts equally
    rows = []
    for v in [v for v in ORDER if v in set(df["version"])]:
        d = df[df["version"] == v]
        n = len(d)
        row = {
            "version": v,
            "windows": n,
            "macro_f1": macro_f1(d, labels),
            "accuracy": (d["true"] == d["pred"]).mean(),
            "mJ_per_window": d["mJ"].mean(),
        }
        for s, name in STEP_NAMES.items():
            row[f"pct_{name}"] = 100 * (d["step"] == s).mean()
        # One Wi-Fi message per window sent to the laptop (step 3).
        row["msgs_per_100"] = 100 * (d["step"] == 3).sum() / n
        row["checks_per_charge"] = BATTERY_MJ / row["mJ_per_window"]
        if "s" in d.columns:
            row["extra_ms"] = 1000 * (d["s"].mean() - 1.0)     # wait after the 1 s of vibration
        rows.append(row)
    return pd.DataFrame(rows).set_index("version")


def per_fault_f1(df, labels):
    """F1 for each fault (rows: versions, columns: labels): which faults each version finds."""
    out = {}
    for v in [v for v in ORDER if v in set(df["version"])]:
        d = df[df["version"] == v]
        out[v] = f1_score(d["true"], d["pred"], labels=labels, average=None, zero_division=0)
    return pd.DataFrame(out, index=labels).T


def confusion(df, version, labels):
    """Share (%) of each true fault (rows) given each answer (columns), for one version."""
    d = df[df["version"] == version]
    t = pd.crosstab(d["true"], d["pred"]).reindex(index=labels, columns=labels, fill_value=0)
    return 100 * t.div(t.sum(axis=1).replace(0, 1), axis=0)


def score_by_group(df):
    labels = sorted(df["true"].unique())
    out = {}
    for (v, g), d in df.groupby(["version", "group"]):
        out.setdefault(v, {})[g] = macro_f1(d, labels)
    t = pd.DataFrame(out).T
    return t.loc[[v for v in ORDER if v in t.index]]


def learning_helps(f4, e4, fixed):
    """Compare V5 (learned t, u) with the fixed rule (V4, t = u) at the SAME energy and at
    the SAME accuracy, as the plan says. `fixed` = V4 at many t = u values (columns macro_f1, mJ_per_window).
    Returns (ok, explanation, F1 gained at the same energy, share of energy saved at the
    same accuracy)."""
    by_e = fixed.sort_values("mJ_per_window")
    by_f = fixed.sort_values("macro_f1")
    f3 = float(np.interp(e4, by_e["mJ_per_window"], by_e["macro_f1"]))   # fixed-rule accuracy at V5's energy
    e3 = float(np.interp(f4, by_f["macro_f1"], by_f["mJ_per_window"]))   # fixed-rule energy at V5's accuracy
    more_acc = f4 - f3 >= SAME_F1
    less_energy = (e3 - e4) / e3 >= SAME_MJ
    why = (f"at V5's energy ({e4:.0f} mJ) the fixed rule reaches F1 {f3:.3f} vs V5 {f4:.3f} "
           f"({f4 - f3:+.3f}, need +{SAME_F1}); to reach V5's F1 it needs {e3:.0f} mJ vs V5 {e4:.0f} "
           f"({100 * (e3 - e4) / e3:+.1f}% saved, need {100 * SAME_MJ:.0f}%)")
    return more_acc or less_energy, why, f4 - f3, (e3 - e4) / e3


def checks(s, fixed_curve=None):
    """Return a list of (claim, result, explanation). result is PASS, FAIL or SKIP.
    fixed_curve: V4 at many t = u values (from learn_policy.py), needed for "Learning helps"."""
    have = set(s.index)
    f1 = s["macro_f1"]
    mj = s["mJ_per_window"]
    out = []

    def skip(claim, need):
        out.append((claim, "SKIP", f"needs {' and '.join(need)}"))

    claim = "V5 is accurate enough"
    if {"V2", "V5"} <= have:
        gap = f1["V2"] - f1["V5"]
        ok = gap <= F1_CLOSE
        out.append((claim, "PASS" if ok else "FAIL",
                    f"V5 F1 {f1['V5']:.3f} vs V2 {f1['V2']:.3f} (gap {gap:+.3f}, allowed {F1_CLOSE})"))
    else:
        skip(claim, ["V2", "V5"])

    claim = "V5 saves energy"
    if {"V2", "V5"} <= have:
        ok = mj["V5"] < mj["V2"]
        out.append((claim, "PASS" if ok else "FAIL",
                    f"V5 {mj['V5']:.1f} mJ vs V2 {mj['V2']:.1f} mJ per window "
                    f"({100 * (1 - mj['V5'] / mj['V2']):.0f}% less)"))
    else:
        skip(claim, ["V2", "V5"])

    claim = "The sound step helps"
    if {"V3", "V4"} <= have:
        ok = mj["V4"] < mj["V3"] and f1["V4"] >= f1["V3"] - SAME_F1
        out.append((claim, "PASS" if ok else "FAIL",
                    f"V4 (with mic) {mj['V4']:.1f} mJ, F1 {f1['V4']:.3f} vs V3 (no mic) "
                    f"{mj['V3']:.1f} mJ, F1 {f1['V3']:.3f}"))
    else:
        skip(claim, ["V3", "V4"])

    claim = "Learning helps"
    if "V5" in have and fixed_curve is not None and len(fixed_curve) >= 2:
        ok, why, _, _ = learning_helps(f1["V5"], mj["V5"], fixed_curve)
        out.append((claim, "PASS" if ok else "FAIL", why))
    else:
        skip(claim, ["V5", "V4 at several t = u (run learn_policy.py or run_all.py)"])
    return out


def plot(s, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Accuracy vs energy: one dot per version. Better = up and to the left.
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(s["mJ_per_window"], s["macro_f1"], s=60, color="#3b6ea5", zorder=3)
    for v, r in s.iterrows():
        ax.annotate(show(v), (r["mJ_per_window"], r["macro_f1"]),
                    xytext=(6, 4), textcoords="offset points")
    ax.margins(x=0.12, y=0.08)
    ax.set_xlabel("Energy per window (mJ)")
    ax.set_ylabel("Macro F1")
    ax.set_title("Accuracy vs energy (better = up and left)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "accuracy_vs_energy.png"), dpi=150)
    plt.close(fig)

    # Who decided: stacked bars, one per version.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = [show(v) for v in s.index]
    bottom = np.zeros(len(s))
    colors = {"vibration": "#3b6ea5", "mic": "#e0a030", "laptop": "#c0504d"}
    for name in STEP_NAMES.values():
        vals = s[f"pct_{name}"].to_numpy()
        ax.bar(names, vals, bottom=bottom, label=name, color=colors[name])
        bottom += vals
    ax.set_ylabel("% of windows")
    ax.set_ylim(0, 100)
    ax.set_title("Which step decided")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "steps.png"), dpi=150)
    plt.close(fig)


def demo_table():
    """Made-up results where the right answers are known. Used by --demo."""
    rng = np.random.default_rng(0)
    n = 300
    true = np.repeat([0, 1, 2], n // 3)
    group = np.tile(np.arange(5), n // 5)
    # Energy per window from laptop/energy_model.py (5 V): step1 225 mJ,
    # +mic 68.25 mJ, +laptop 150 mJ (send 75 + wait 75).
    E = {1: 225.0, 2: 225.0 + 68.25, 3: 225.0 + 150.0}
    E_both = 225.0 + 68.25 + 150.0   # used the mic and then the laptop

    def make(version, steps, wrong_share):
        pred = true.copy()
        wrong = rng.random(n) < wrong_share
        pred[wrong] = (true[wrong] + 1) % 3
        mj = np.array([E[s] for s in steps])
        if version in ("V4", "V5"):
            mj[steps == 3] = E_both
        return pd.DataFrame({"version": version, "true": true, "step": steps,
                             "pred": pred, "mJ": mj, "group": group})

    def steps_with(p1, p2):
        r = rng.random(n)
        return np.where(r < p1, 1, np.where(r < p1 + p2, 2, 3))

    return pd.concat([
        make("V1", np.ones(n, int), 0.20),
        make("V2", np.full(n, 3), 0.03),
        make("V3", np.where(rng.random(n) < 0.70, 1, 3), 0.05),
        make("V4", steps_with(0.70, 0.20), 0.05),
        make("V5", steps_with(0.80, 0.15), 0.04),
    ], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="results CSV files (wildcards ok)")
    ap.add_argument("--out", default="data/results", help="folder for scores and charts")
    ap.add_argument("--labels", choices=list(LABELS), default="mafaulda",
                    help="label names, for the printout only")
    ap.add_argument("--demo", action="store_true", help="score a made-up table instead")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.demo:
        df = demo_table()
        path = os.path.join(args.out, "demo_results.csv")
        df.to_csv(path, index=False)
        print(f"made-up table saved to {path}\n")
    else:
        paths = sorted({p for f in args.files for p in glob.glob(f)})
        if not paths:
            sys.exit("no results files given (or none matched). Try --demo")
        df = load(paths)

    names = LABELS[args.labels]
    counts = df.groupby("version")["true"].value_counts().unstack(fill_value=0)
    counts = counts.rename(columns=lambda k: names.get(k, k)).loc[[v for v in ORDER if v in counts.index]]
    print("Windows per true label, per version")
    print(counts.to_string())
    if counts.nunique().max() > 1:
        print("WARNING: versions were tested on different windows, so the comparison is not fair")

    s = score(df)
    pd.set_option("display.width", 120)
    print("\nScores per version")
    print(s.round({"macro_f1": 3, "accuracy": 3, "mJ_per_window": 1,
                   "pct_vibration": 1, "pct_mic": 1, "pct_laptop": 1, "msgs_per_100": 1}).to_string())
    s.to_csv(os.path.join(args.out, "scores.csv"))

    if "group" in df.columns:
        g = score_by_group(df)
        print("\nMacro F1 per speed group")
        print(g.round(3).to_string())
        g.to_csv(os.path.join(args.out, "scores_by_group.csv"))

    print("\nSuccess checks (PROJECT_PLAN.md section 5)")
    for claim, result, why in checks(s):
        print(f"  [{result}] {claim}: {why}")

    plot(s, args.out)
    print(f"\nSaved scores and charts to {args.out}/")


if __name__ == "__main__":
    main()
