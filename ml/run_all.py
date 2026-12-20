"""One command for the whole software proof on MaFaulDa (Part 1, Phases 1-4).

    python ml/run_all.py                 10 repeats (about 5 minutes)
    python ml/run_all.py --repeats 2     quicker
    python ml/run_all.py --prepare       rebuild the windows and features first

What it does:
  1. Phase 1  builds the windows and the 16 numbers, only if they are missing (or --prepare)
  2. Phase 2  the "can the ladder work" check
  3. Phase 4  every version (V1, V2, V2MIC, NOMIC, V3, V4) on the main test, repeated with
              different splits and model randomness, so every number has an error bar.
              The hard test is run once.
  4. Writes   results/mafaulda/RESULTS.md  with every table, check and graph (kept in git,
              so the group can read the results without downloading the dataset)

What changes between repeats: which recordings are tested together (still covering the
whole speed range) and the models' randomness. What stays fixed: the windows themselves,
including the sensor noise added in Phase 1.
"""
import argparse
import datetime
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_RES = ROOT / "data" / "results"
REPORT = ROOT / "results" / "mafaulda"
sys.path.insert(0, str(ROOT / "laptop"))
sys.path.insert(0, str(ROOT / "ml"))

import check_unsure as C  # noqa: E402
import learn_policy as L  # noqa: E402
import score_results as S  # noqa: E402

LAM = 1500.0
METRICS = ["macro_f1", "accuracy", "mJ_per_window", "pct_vibration", "pct_mic", "pct_laptop", "msgs_per_100"]


def data_ready():
    idx = ROOT / "data" / "windows" / "mafaulda_index.csv"
    feats = list((ROOT / "data" / "features").glob("mafaulda_group*.csv"))
    return idx.exists() and len(feats) == 5 and "speed_band" in pd.read_csv(idx, nrows=1).columns


def phase1(force):
    if force or not data_ready():
        print("Phase 1: building windows and features...", flush=True)
        subprocess.run([sys.executable, str(ROOT / "ml" / "prepare_mafaulda.py")], check=True)
    else:
        print("Phase 1: windows and features already there (use --prepare to rebuild)")
    return json.loads((ROOT / "data" / "windows" / "mafaulda_meta.json").read_text())


def phase4_repeats(n):
    scores, curves, checks, beaten = [], [], [], []
    first = None
    for seed in range(n):
        t0 = time.time()
        print(f"\nPhase 4, main test, repeat {seed + 1}/{n}...", flush=True)
        run = L.run_once(C.load(seed), "group", LAM, seed)
        if seed == 0:
            first = run
        scores.append(run["scores"].reset_index().assign(repeat=seed))
        curves.append(run["curves"].assign(repeat=seed))
        for claim, result, why in S.checks(run["scores"], L.fixed_part(run["curves"])):
            checks.append({"repeat": seed, "claim": claim, "result": result, "why": why})
        v4 = [b for b in L.beaten_by_fixed(run["curves"]) if b[0] == LAM][0]
        s = run["scores"]
        _, _, gain, saved = S.learning_helps(s.loc["V4", "macro_f1"], s.loc["V4", "mJ_per_window"],
                                             L.fixed_part(run["curves"]))
        beaten.append({"not_beaten": v4[3], "f1_gain": gain, "energy_saved": saved})
        print(f"  V3 F1 {s.loc['V3', 'macro_f1']:.3f} at {s.loc['V3', 'mJ_per_window']:.0f} mJ, "
              f"V4 F1 {s.loc['V4', 'macro_f1']:.3f} at {s.loc['V4', 'mJ_per_window']:.0f} mJ "
              f"({time.time() - t0:.0f} s)", flush=True)
    return (pd.concat(scores, ignore_index=True), pd.concat(curves, ignore_index=True),
            pd.DataFrame(checks), pd.DataFrame(beaten), first)


def main_graph(curves, summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for rule, color, marker, label in (
            ("fixed", "#e0a030", "o", "fixed rule (V3), every threshold"),
            ("learned", "#3b6ea5", "s", "learned policy (V4), every lam")):
        c = curves[curves["rule"].str.startswith(rule)]
        m = c.groupby("setting")[["macro_f1", "mJ_per_window"]].agg(["mean", "std"])
        m = m.sort_values(("mJ_per_window", "mean"))
        x, y, e = m[("mJ_per_window", "mean")], m[("macro_f1", "mean")], m[("macro_f1", "std")].fillna(0)
        ax.plot(x, y, marker=marker, color=color, ms=4, label=label)
        ax.fill_between(x, y - e, y + e, color=color, alpha=0.18, linewidth=0)
    for v, marker in (("V1", "v"), ("V2", "D"), ("V2MIC", "*"), ("NOMIC", "^")):
        r = summary.loc[v]
        ax.errorbar(r[("mJ_per_window", "mean")], r[("macro_f1", "mean")], yerr=r[("macro_f1", "std")],
                    fmt=marker, color="#555555", ms=7, capsize=3, zorder=3)
        ax.annotate(S.show(v), (r[("mJ_per_window", "mean")], r[("macro_f1", "mean")]),
                    xytext=(7, -12), textcoords="offset points", fontsize=9)
    for v, txt in (("V3", f"V3 at {L.V3_THRESHOLD:.2f}"), ("V4", f"V4 (lam {LAM:.0f})")):
        r = summary.loc[v]
        ax.scatter(r[("mJ_per_window", "mean")], r[("macro_f1", "mean")], s=160, facecolors="none",
                   edgecolors="k", zorder=4)
        ax.annotate(txt, (r[("mJ_per_window", "mean")], r[("macro_f1", "mean")]),
                    xytext=(8, 6), textcoords="offset points", fontsize=9)
    n = curves["repeat"].nunique()
    ax.set_xlabel("Energy per window (mJ, from the part specs)")
    ax.set_ylabel("Macro F1 on recordings never seen")
    ax.set_title(f"Learned vs fixed offload policy ({n} repeats; band = ±1 std)")
    ax.margins(x=0.08, y=0.08)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pm(mean, std, nd=3):
    return f"{mean:.{nd}f} ± {std:.{nd}f}"


def write_report(meta, p2_checks, summary, checks, beaten, hard, n, minutes):
    REPORT.mkdir(parents=True, exist_ok=True)
    order = [v for v in S.ORDER if v in summary.index]
    lines = [
        "# Software proof on MaFaulDa: results",
        "",
        f"Made by `python ml/run_all.py` on {datetime.date.today()} ({minutes:.0f} min). "
        "Don't edit by hand: run it again instead.",
        "",
        f"- **Main test:** train on 4 groups, test on the 5th, every group once. Repeated **{n} times** "
        "with different splits and model randomness. Numbers are **mean ± standard deviation** over the repeats.",
        "- **Fixed between repeats:** the windows, including the sensor noise added in Phase 1.",
        "- **Energy:** estimated from the part specs (`laptop/energy_model.py`), not measured.",
        f"- **Settings:** V3 threshold {L.V3_THRESHOLD:.2f}; V4 lam {LAM:.0f} mJ per mistake.",
        "- **`V2 + mic (ref)`:** software-only reference (always listen, always send). "
        "It shows the best accuracy possible; it isn't a firmware version and isn't in the checks.",
        "",
        "## Phase 1: data",
        "",
        f"- {meta['recordings']} recordings → {meta['windows']} windows of 1 s "
        f"(vibration 1,000 × 3 at 1 kHz, sound {meta.get('mic_s', 1.0)} s at 4 kHz)",
        f"- Clipped readings: vibration {100 * meta['clipped_share']['vibration']:.3f}%, "
        f"sound {100 * meta['clipped_share']['sound']:.3f}%",
        "",
        "## Phase 2: can the ladder work? (split 0)",
        "",
    ]
    lines += [f"- **{'PASS' if ok else 'FAIL'}**: {claim}. {why}" for claim, ok, why in p2_checks]
    lines += ["", "![Phase 2](phase2_sure_vs_wrong.png)", "",
              "## Phase 4: every version (main test)", ""]
    rows = []
    for v in order:
        r = summary.loc[v]
        rows.append([S.show(v), pm(r[("macro_f1", "mean")], r[("macro_f1", "std")]),
                     f"{r[('mJ_per_window', 'mean')]:.0f} ± {r[('mJ_per_window', 'std')]:.0f}",
                     f"{r[('pct_vibration', 'mean')]:.0f} / {r[('pct_mic', 'mean')]:.0f} / "
                     f"{r[('pct_laptop', 'mean')]:.0f}",
                     f"{r[('msgs_per_100', 'mean')]:.1f}"])
    lines.append(md_table(["Version", "Macro F1", "mJ per window", "% decided by vibration / mic / laptop",
                           "Wi-Fi messages per 100 windows"], rows))
    lines += ["", "![Main graph](main_graph.png)", "", "![Which step decided](steps.png)", "",
              "## Success checks (docs/PROJECT_PLAN.md section 5)", ""]
    rows = []
    for claim, d in checks.groupby("claim", sort=False):
        k = (d["result"] == "PASS").sum()
        rows.append([claim, f"{k} of {len(d)} repeats"])
    lines.append(md_table(["Claim", "PASS in"], rows))
    b = beaten
    lines += ["",
              "**Learning helps, in detail.** V4 is compared with the fixed rule's line (V3 at every "
              "threshold) at the same energy and at the same accuracy. PASS needs at least "
              f"+{S.SAME_F1} F1 at the same energy, or at least {100 * S.SAME_MJ:.0f}% less energy at "
              "the same accuracy.",
              "",
              f"- F1 gained at the same energy: {pm(b['f1_gain'].mean(), b['f1_gain'].std())}",
              f"- Energy saved at the same accuracy: {100 * b['energy_saved'].mean():.1f}% ± "
              f"{100 * b['energy_saved'].std():.1f}%",
              f"- No fixed threshold is both at least as accurate and at least as cheap as V4 in "
              f"{int(b['not_beaten'].sum())} of {len(b)} repeats (a weaker claim: \"not beaten\", "
              "not \"clearly better\").",
              "", "## Hard test (speed bands, run once, reported, not judged)", "",
              "Test on a fifth of the speeds the models never came near.", ""]
    rows = [[S.show(v), f"{hard.loc[v, 'macro_f1']:.3f}", f"{hard.loc[v, 'mJ_per_window']:.0f}",
             f"{hard.loc[v, 'pct_laptop']:.0f}"] for v in order if v in hard.index]
    lines.append(md_table(["Version", "Macro F1", "mJ per window", "% to laptop"], rows))
    lines.append("")
    (REPORT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--prepare", action="store_true", help="rebuild windows and features first")
    args = ap.parse_args()
    t0 = time.time()

    meta = phase1(args.prepare)

    print("\n" + "#" * 78 + "\nPhase 2\n" + "#" * 78)
    p2_checks = C.main()

    print("\n" + "#" * 78 + "\nPhase 4\n" + "#" * 78)
    scores, curves, checks, beaten, first = phase4_repeats(args.repeats)
    summary = scores.groupby("version")[METRICS].agg(["mean", "std"]).fillna(0)
    summary = summary.loc[[v for v in S.ORDER if v in summary.index]]

    print("\nPhase 4, hard test (once)...", flush=True)
    hard = L.run_once(C.load(0), "speed_band", LAM, 0)

    DATA_RES.mkdir(parents=True, exist_ok=True)
    scores.to_csv(DATA_RES / "repeats_scores.csv", index=False)
    curves.to_csv(DATA_RES / "repeats_curves.csv", index=False)
    checks.to_csv(DATA_RES / "repeats_checks.csv", index=False)
    first["results"].drop(columns="id").to_csv(DATA_RES / "phase4_main.csv", index=False)
    hard["results"].drop(columns="id").to_csv(DATA_RES / "phase4_hard.csv", index=False)

    REPORT.mkdir(parents=True, exist_ok=True)
    main_graph(curves, summary, REPORT / "main_graph.png")
    S.plot(first["scores"], str(DATA_RES))
    shutil.copy(DATA_RES / "steps.png", REPORT / "steps.png")
    shutil.copy(DATA_RES / "phase2_sure_vs_wrong.png", REPORT / "phase2_sure_vs_wrong.png")
    minutes = (time.time() - t0) / 60
    write_report(meta, p2_checks, summary, checks, beaten, hard["scores"], args.repeats, minutes)

    print("\n" + "#" * 78)
    print(f"Done in {minutes:.0f} min. Mean and std over {args.repeats} repeats (main test):")
    show = summary[[("macro_f1", "mean"), ("macro_f1", "std"), ("mJ_per_window", "mean"),
                    ("pct_laptop", "mean")]].round(3)
    show.columns = ["F1 mean", "F1 std", "mJ", "% laptop"]
    print(show.to_string())
    print("\nChecks passed:")
    for claim, d in checks.groupby("claim", sort=False):
        print(f"  {claim}: {(d['result'] == 'PASS').sum()} of {len(d)}")
    print(f"V4 vs the fixed rule's line: F1 gained at the same energy "
          f"{beaten['f1_gain'].mean():+.3f} (std {beaten['f1_gain'].std():.3f}), energy saved at the "
          f"same accuracy {100 * beaten['energy_saved'].mean():+.1f}% (std {100 * beaten['energy_saved'].std():.1f}%)")
    print(f"No fixed threshold beats V4 in {int(beaten['not_beaten'].sum())} of {len(beaten)} repeats")
    print(f"\nReport: {REPORT / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
