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
              Also scored as the alerts a person sees (the chip's own 3-in-a-row rule, on
              long streams of the test recordings; ml/alert_score.py)
  4. Writes   results/<dataset>/RESULTS.md  with every table, check and graph (kept in git,
              so the group can read the results without the data)
  5. Exports  the device files (tree 1, tree 2, learned t and u) trained on ALL the data, with
              Danish's laptop/device_export.py, into ml/esp32_export/<dataset>/ (not in git;
              firmware/ is never touched)

What changes between repeats:
  MaFaulDa  which recordings are tested together (still covering the whole speed range)
            and the models' randomness. The windows (and their sensor noise) stay fixed.
  fan       only the models' randomness: the days are what they are.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from paths import ML_DIR, ROOT, report_dir, results_dir
import alert_score as A
import check_unsure as C
import datasets
import learn_policy as L
import report as Rep
import score_results as S

LAM = 1500.0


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
    """The main test, n times. Returns a dict of tables, one row per repeat (or per window)."""
    scores, curves, checks, beaten, learned, per_fault, mistakes, alerts = [], [], [], [], [], [], [], []
    first = None
    for seed in range(n):
        t0 = time.time()
        print(f"\nPhase 4, main test, repeat {seed + 1}/{n}...", flush=True)
        df = ds.load(seed)
        run = L.run_once(df, ds.tests["main"][0], LAM, seed)
        if seed == 0:
            first = run
        scores.append(run["scores"].reset_index().assign(repeat=seed))
        curves.append(run["curves"].assign(repeat=seed))
        learned.append(run["learned"].query("lam == @LAM").assign(repeat=seed))
        r = run["results"]
        labels = sorted(r["true"].unique())
        per_fault.append(S.per_fault_f1(r, labels).rename_axis("version").reset_index()
                         .melt(id_vars="version", var_name="label", value_name="f1").assign(repeat=seed))
        mistakes.append(r[r["version"].isin(Rep.CONFUSION_VERSIONS)][["version", "true", "pred"]])
        alerts.append(A.score(r, df, seed).assign(repeat=seed))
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
    return {"scores": pd.concat(scores, ignore_index=True), "curves": pd.concat(curves, ignore_index=True),
            "checks": pd.DataFrame(checks), "beaten": pd.DataFrame(beaten),
            "learned": pd.concat(learned, ignore_index=True),
            "per_fault": pd.concat(per_fault, ignore_index=True),
            "mistakes": pd.concat(mistakes, ignore_index=True),
            "alerts": pd.concat(alerts, ignore_index=True), "first": first}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--prepare", action="store_true", help="MaFaulDa only: rebuild windows and features first")
    ap.add_argument("--report", help="folder for RESULTS.md and the graphs (default results/<dataset>)")
    datasets.add_args(ap)
    args = ap.parse_args()
    ds = datasets.from_args(args)
    t0 = time.time()
    cmd = "python " + " ".join(["ml/run_all.py"] + [a if " " not in a else f'"{a}"' for a in sys.argv[1:]])

    data_lines = phase1(ds, args.prepare)

    print("\n" + "#" * 78 + "\nPhase 2\n" + "#" * 78)
    p2_checks = C.main(ds)

    print("\n" + "#" * 78 + "\nPhase 4\n" + "#" * 78)
    rep = phase4_repeats(ds, args.repeats)
    scores, curves, checks, beaten, learned, first = (rep[k] for k in ("scores", "curves", "checks", "beaten",
                                                                       "learned", "first"))
    summary = Rep.summarize(scores)

    data_res = results_dir(ds.name)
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
    rep["per_fault"].to_csv(data_res / "repeats_per_fault_f1.csv", index=False)
    rep["alerts"].to_csv(data_res / "repeats_alerts.csv", index=False)

    dev_dir = ML_DIR / "esp32_export" / ds.name
    print(f"\nDevice files: training on all the data and writing to {dev_dir}...", flush=True)
    t, u = L.export_for_device(ds.load(0), ds.tests["main"][0], LAM, dev_dir,
                               note=f"{ds.name}, lam {LAM:.0f}, made by ml/run_all.py.")
    device = (t, u, dev_dir.relative_to(ROOT).as_posix() + "/")
    first["results"].drop(columns="id").to_csv(data_res / "phase4_main.csv", index=False)

    report = Path(args.report) if args.report else report_dir(ds.name)
    report.mkdir(parents=True, exist_ok=True)
    Rep.main_graph(curves, summary, LAM, report / "main_graph.png")
    S.plot(first["scores"], str(data_res))
    shutil.copy(data_res / "steps.png", report / "steps.png")
    shutil.copy(data_res / "phase2_sure_vs_wrong.png", report / "phase2_sure_vs_wrong.png")
    Rep.confusion_graph(ds, rep["mistakes"], report / "confusion.png")
    minutes = (time.time() - t0) / 60
    Rep.write_report(ds, cmd, report, data_lines, p2_checks, summary, rep, LAM, device, others,
                     args.repeats, minutes)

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
