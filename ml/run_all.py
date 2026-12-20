"""One command for the whole software proof: Phases 1-4 on MaFaulDa, or Phases 2-4 on
fan recordings (Phase 5c). The same code runs on both; ml/datasets.py holds the differences.

    python ml/run_all.py                         MaFaulDa, 10 repeats (about 5 minutes)
    python ml/run_all.py --repeats 2             quicker
    python ml/run_all.py --prepare               rebuild the MaFaulDa windows and features first
    python ml/run_all.py --dataset fan           fan recordings, laptop/data/rec_*.csv, test day by day
    python ml/run_all.py --dataset fan --files "x/*.csv" --group-by file

What it does:
  1. Phase 1  MaFaulDa only: builds the windows and the 16 numbers if missing (or --prepare).
              (The fan's 16 numbers come straight from the board through record.py.)
  2. Phase 2  the "can the ladder work" check
  3. Phase 4  every version (V1-V5, plus the V2MIC reference) on the main test, repeated so
              every number has an error bar. Other tests (MaFaulDa's hard test) run once.
  4. Writes   results/<dataset>/RESULTS.md  with every table, check and graph (kept in git,
              so the group can read the results without the data)
  5. Exports  the device files (tree 1, tree 2, learned t and u) trained on ALL the data, with
              Danish's laptop/device_export.py, into ml/device_files/<dataset>/ (not in git;
              firmware/ is never touched)

What changes between repeats:
  MaFaulDa  which recordings are tested together (still covering the whole speed range)
            and the models' randomness. The windows (and their sensor noise) stay fixed.
  fan       only the models' randomness: the days are what they are.
"""
import argparse
import datetime
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from paths import ML_DIR, ROOT, report_dir
from ladder import FIXED_T, FIXED_U
import check_unsure as C
import learn_policy as L
import score_results as S

LAM = 1500.0
METRICS = ["macro_f1", "accuracy", "mJ_per_window", "pct_vibration", "pct_mic", "pct_laptop", "msgs_per_100"]


def phase1(ds, force):
    """MaFaulDa: build the data if needed. Returns lines describing the data for the report."""
    if ds.name == "mafaulda":
        if force or not ds.ready():
            print("Phase 1: building windows and features...", flush=True)
            subprocess.run([sys.executable, str(ROOT / "ml" / "prepare_mafaulda.py")], check=True)
        else:
            print("Phase 1: windows and features already there (use --prepare to rebuild)")
        meta = json.loads(ds.meta.read_text())
        return [f"- {meta['recordings']} recordings → {meta['windows']} windows of 1 s "
                f"(vibration 1,000 × 3 at 1 kHz, sound {meta.get('mic_s', 1.0)} s at 4 kHz)",
                f"- Clipped readings: vibration {100 * meta['clipped_share']['vibration']:.3f}%, "
                f"sound {100 * meta['clipped_share']['sound']:.3f}%"]
    df = ds.load()
    counts = df["label"].value_counts().sort_index()
    key = "day" if "day" in df.columns else "recording"
    per_group = df.groupby("group").agg(name=(key, "first"), windows=("label", "size"))
    return [f"- {df['recording'].nunique()} recording files → {len(df)} windows, "
            f"{len(per_group)} test groups ({'days' if key == 'day' else 'files'})",
            "- Windows per label: " + ", ".join(f"{ds.labels.get(k, k)} {v}" for k, v in counts.items()),
            "- Windows per test group: " + ", ".join(f"{r.name} {r.windows}" for r in per_group.itertuples())]


def phase4_repeats(ds, n):
    scores, curves, checks, beaten, learned = [], [], [], [], []
    first = None
    for seed in range(n):
        t0 = time.time()
        print(f"\nPhase 4, main test, repeat {seed + 1}/{n}...", flush=True)
        run = L.run_once(ds.load(seed), ds.tests["main"][0], LAM, seed)
        if seed == 0:
            first = run
        scores.append(run["scores"].reset_index().assign(repeat=seed))
        curves.append(run["curves"].assign(repeat=seed))
        learned.append(run["learned"].query("lam == @LAM").assign(repeat=seed))
        for claim, result, why in S.checks(run["scores"], L.fixed_part(run["curves"])):
            checks.append({"repeat": seed, "claim": claim, "result": result, "why": why})
        v5 = [b for b in L.beaten_by_fixed(run["curves"]) if b[0] == LAM][0]
        s = run["scores"]
        _, _, gain, saved = S.learning_helps(s.loc["V5", "macro_f1"], s.loc["V5", "mJ_per_window"],
                                             L.fixed_part(run["curves"]))
        beaten.append({"not_beaten": v5[3], "f1_gain": gain, "energy_saved": saved})
        print(f"  V4 F1 {s.loc['V4', 'macro_f1']:.3f} at {s.loc['V4', 'mJ_per_window']:.0f} mJ, "
              f"V5 F1 {s.loc['V5', 'macro_f1']:.3f} at {s.loc['V5', 'mJ_per_window']:.0f} mJ "
              f"({time.time() - t0:.0f} s)", flush=True)
    return (pd.concat(scores, ignore_index=True), pd.concat(curves, ignore_index=True),
            pd.DataFrame(checks), pd.DataFrame(beaten), pd.concat(learned, ignore_index=True), first)


def main_graph(curves, summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for rule, color, marker, label in (
            ("fixed", "#e0a030", "o", "fixed rule (V4), t = u at every value"),
            ("learned", "#3b6ea5", "s", "learned t and u (V5), every lam")):
        c = curves[curves["rule"].str.startswith(rule)]
        m = c.groupby("setting")[["macro_f1", "mJ_per_window"]].agg(["mean", "std"])
        m = m.sort_values(("mJ_per_window", "mean"))
        x, y, e = m[("mJ_per_window", "mean")], m[("macro_f1", "mean")], m[("macro_f1", "std")].fillna(0)
        ax.plot(x, y, marker=marker, color=color, ms=4, label=label)
        ax.fill_between(x, y - e, y + e, color=color, alpha=0.18, linewidth=0)
    for v, marker in (("V1", "v"), ("V2", "D"), ("V2MIC", "*"), ("V3", "^")):
        r = summary.loc[v]
        ax.errorbar(r[("mJ_per_window", "mean")], r[("macro_f1", "mean")], yerr=r[("macro_f1", "std")],
                    fmt=marker, color="#555555", ms=7, capsize=3, zorder=3)
        ax.annotate(S.show(v), (r[("mJ_per_window", "mean")], r[("macro_f1", "mean")]),
                    xytext=(7, -12), textcoords="offset points", fontsize=9)
    for v, txt in (("V4", f"V4 (fixed {FIXED_T:.2f}/{FIXED_U:.2f})"), ("V5", f"V5 (lam {LAM:.0f})")):
        r = summary.loc[v]
        ax.scatter(r[("mJ_per_window", "mean")], r[("macro_f1", "mean")], s=160, facecolors="none",
                   edgecolors="k", zorder=4)
        ax.annotate(txt, (r[("mJ_per_window", "mean")], r[("macro_f1", "mean")]),
                    xytext=(8, 6), textcoords="offset points", fontsize=9)
    n = curves["repeat"].nunique()
    ax.set_xlabel("Energy per window (mJ, from the part specs)")
    ax.set_ylabel("Macro F1 on recordings never seen")
    ax.set_title(f"Learned vs fixed t and u ({n} repeats; band = ±1 std)")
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


TITLES = {"mafaulda": "Software proof on MaFaulDa", "fan": "The same software on our fan (Phase 5c)"}


def write_report(ds, cmd, report, data_lines, p2_checks, summary, checks, beaten, learned, device,
                 others, n, minutes):
    report.mkdir(parents=True, exist_ok=True)
    order = [v for v in S.ORDER if v in summary.index]
    changes = ("different splits and model randomness" if ds.repeats_change_split
               else "different model randomness (the test groups stay the same)")
    lines = [
        f"# {TITLES.get(ds.name, ds.name)}: results",
        "",
        f"Made by `{cmd}` on {datetime.date.today()} ({minutes:.0f} min). "
        "Don't edit by hand: run it again instead.",
        "",
        f"- **Main test:** {ds.test_text['main']}. Train on all test groups but one, test on that one, "
        f"every group once. Repeated **{n} times** with {changes}. "
        "Numbers are **mean ± standard deviation** over the repeats.",
        "- **Energy:** estimated from the part specs (`laptop/energy_model.py`), not measured.",
        f"- **Versions:** V1 tree 1 only; V2 everything to the laptop (12 vibration numbers); "
        f"V3 tree 1, laptop if unsure (no mic); V4 the full ladder with fixed t = u = {FIXED_T:.2f}; "
        f"V5 the full ladder with t and u learned at lam {LAM:.0f} mJ per mistake "
        "(Danish's `laptop/ladder.py` decides the route for every version).",
        "- **`V2 + mic (ref)`:** software-only reference (always listen, always send). "
        "It shows the best accuracy possible; it isn't a firmware version and isn't in the checks.",
        "",
        "## Data",
        "",
        *data_lines,
        "",
        "## Phase 2: can the ladder work? (repeat 0)",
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
              "**Learning helps, in detail.** V5 is compared with the fixed rule's line (V4 with "
              "t = u at every value) at the same energy and at the same accuracy. PASS needs at least "
              f"+{S.SAME_F1} F1 at the same energy, or at least {100 * S.SAME_MJ:.0f}% less energy at "
              "the same accuracy.",
              "",
              f"- F1 gained at the same energy: {pm(b['f1_gain'].mean(), b['f1_gain'].std())}",
              f"- Energy saved at the same accuracy: {100 * b['energy_saved'].mean():.1f}% ± "
              f"{100 * b['energy_saved'].std():.1f}%",
              f"- No fixed setting is both at least as accurate and at least as cheap as V5 in "
              f"{int(b['not_beaten'].sum())} of {len(b)} repeats (a weaker claim: \"not beaten\", "
              "not \"clearly better\").",
              "",
              f"**The learned t and u (lam {LAM:.0f}).** Learned again for every test group of every "
              f"repeat ({len(learned)} times), only from the training groups:",
              "",
              f"- t (listen if tree 1's confidence is below t): {pm(learned['t'].mean(), learned['t'].std(), 2)}"
              f" (from {learned['t'].min():.2f} to {learned['t'].max():.2f})",
              f"- u (ask the laptop if tree 2's confidence is below u): {pm(learned['u'].mean(), learned['u'].std(), 2)}"
              f" (from {learned['u'].min():.2f} to {learned['u'].max():.2f})",
              "",
              "## Device files",
              "",
              f"Tree 1, tree 2 and t = {device[0]:.2f}, u = {device[1]:.2f}, learned on all the data and "
              "written by Danish's `laptop/device_export.py` into "
              f"`{device[2]}` (not in git: run this command to make them)."]
    for name, s in others.items():
        lines += ["", f"## {name.capitalize()} test (run once, reported, not judged)", "",
                  ds.test_text[name][0].upper() + ds.test_text[name][1:] + ".", ""]
        rows = [[S.show(v), f"{s.loc[v, 'macro_f1']:.3f}", f"{s.loc[v, 'mJ_per_window']:.0f}",
                 f"{s.loc[v, 'pct_laptop']:.0f}"] for v in order if v in s.index]
        lines.append(md_table(["Version", "Macro F1", "mJ per window", "% to laptop"], rows))
    lines.append("")
    (report / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--prepare", action="store_true", help="MaFaulDa only: rebuild windows and features first")
    ap.add_argument("--report", help="folder for RESULTS.md and the graphs (default results/<dataset>)")
    C.add_dataset_args(ap)
    args = ap.parse_args()
    ds = C.dataset_from_args(args)
    t0 = time.time()
    cmd = "python " + " ".join(["ml/run_all.py"] + [a if " " not in a else f'"{a}"' for a in sys.argv[1:]])

    data_lines = phase1(ds, args.prepare)

    print("\n" + "#" * 78 + "\nPhase 2\n" + "#" * 78)
    p2_checks = C.main(ds)

    print("\n" + "#" * 78 + "\nPhase 4\n" + "#" * 78)
    scores, curves, checks, beaten, learned, first = phase4_repeats(ds, args.repeats)
    summary = scores.groupby("version")[METRICS].agg(["mean", "std"]).fillna(0)
    summary = summary.loc[[v for v in S.ORDER if v in summary.index]]

    data_res = C.out_dir(ds)
    data_res.mkdir(parents=True, exist_ok=True)
    others = {}
    for name, (col, _) in ds.tests.items():
        if name == "main":
            continue
        print(f"\nPhase 4, {name} test (once)...", flush=True)
        run = L.run_once(ds.load(0), col, LAM, 0)
        others[name] = run["scores"]
        run["results"].drop(columns="id").to_csv(data_res / f"phase4_{name}.csv", index=False)

    scores.to_csv(data_res / "repeats_scores.csv", index=False)
    curves.to_csv(data_res / "repeats_curves.csv", index=False)
    checks.to_csv(data_res / "repeats_checks.csv", index=False)
    learned.to_csv(data_res / "repeats_learned_t_u.csv", index=False)

    dev_dir = ML_DIR / "device_files" / ds.name
    print(f"\nDevice files: training on all the data and writing to {dev_dir}...", flush=True)
    t, u = L.export_for_device(ds.load(0), ds.tests["main"][0], LAM, dev_dir,
                               note=f"{ds.name}, lam {LAM:.0f}, made by ml/run_all.py.")
    device = (t, u, dev_dir.relative_to(ROOT).as_posix() + "/")
    first["results"].drop(columns="id").to_csv(data_res / "phase4_main.csv", index=False)

    report = Path(args.report) if args.report else report_dir(ds.name)
    report.mkdir(parents=True, exist_ok=True)
    main_graph(curves, summary, report / "main_graph.png")
    S.plot(first["scores"], str(data_res))
    shutil.copy(data_res / "steps.png", report / "steps.png")
    shutil.copy(data_res / "phase2_sure_vs_wrong.png", report / "phase2_sure_vs_wrong.png")
    minutes = (time.time() - t0) / 60
    write_report(ds, cmd, report, data_lines, p2_checks, summary, checks, beaten, learned, device,
                 others, args.repeats, minutes)

    print("\n" + "#" * 78)
    print(f"Done in {minutes:.0f} min. Mean and std over {args.repeats} repeats (main test):")
    show = summary[[("macro_f1", "mean"), ("macro_f1", "std"), ("mJ_per_window", "mean"),
                    ("pct_laptop", "mean")]].round(3)
    show.columns = ["F1 mean", "F1 std", "mJ", "% laptop"]
    print(show.to_string())
    print("\nChecks passed:")
    for claim, d in checks.groupby("claim", sort=False):
        print(f"  {claim}: {(d['result'] == 'PASS').sum()} of {len(d)}")
    print(f"V5 vs the fixed rule's line: F1 gained at the same energy "
          f"{beaten['f1_gain'].mean():+.3f} (std {beaten['f1_gain'].std():.3f}), energy saved at the "
          f"same accuracy {100 * beaten['energy_saved'].mean():+.1f}% (std {100 * beaten['energy_saved'].std():.1f}%)")
    print(f"Learned t {learned['t'].mean():.2f} (std {learned['t'].std():.2f}), "
          f"u {learned['u'].mean():.2f} (std {learned['u'].std():.2f}); device files: t {t:.2f}, u {u:.2f}")
    print(f"No fixed setting beats V5 in {int(beaten['not_beaten'].sum())} of {len(beaten)} repeats")
    print(f"\nReport: {report / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
