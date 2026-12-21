"""One command for the full-system simulation: the virtual ESP32 (laptop/sim_device.py, the
same ladder, alerts and summaries as the firmware) replays real recorded windows over MQTT to
the real laptop side (laptop/fog_server.py). Everything is scored from the device's own logs.

    python ml/run_sim.py                       all 3 runs (about 45 minutes, mostly "offline")
    python ml/run_sim.py --runs online story   skip the slow offline run
    python ml/run_sim.py --report-only         rebuild SIMULATION.md from the saved results
    python ml/run_sim.py --train               train the replay models again first

The 3 runs:
  online    every window of --test-group once per version (V1-V5), the laptop answering
  offline   the same, with the laptop gone (Wi-Fi up, nobody answers): what each version does
            without it. Every offload waits the full 2 s for nothing, like the real board.
  story     a fault story (--scenario) on EACH of the 5 test groups, each with models that never
            saw it: time to detect each fault, missed faults and false alarms, with the
            device's own alert logic (3 windows in a row must agree)

Needs: Mosquitto running on this computer (port 1883) and data/windows/ from
ml/prepare_mafaulda.py. Replay models come from ml/replay_models.py: the project's own models
(ml/models.py), trained like the main test (made here if missing). Nothing in firmware/ or laptop/models/ (the fan's models) is touched.

Writes results/mafaulda/SIMULATION.md and the tables behind it (simulation_<run>.csv). The
report is built from every saved run, so running one run again keeps the others.
Logs stay in laptop/logs/simulation/ (not in git): laptop_online/, laptop_offline/ and
fault_story/test_group<k>/. Replay models go to laptop/models/replay_mafaulda/test_group<k>/.
"""
import argparse
import datetime
import socket
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from paths import DATA_DIR, LAPTOP_DIR, ROOT, report_dir, results_dir
import replay_models
import report
import score_results as S
import score_sim

RUNS = ("online", "offline", "story")
GROUPS = (0, 1, 2, 3, 4)
# 45 normal windows: group 4 has only 45, and windows are never repeated.
SCENARIO = "normal:15,imbalance:40,normal:15,misalignment:40,normal:15"
OUT = report_dir("mafaulda")
LOGS = LAPTOP_DIR / "logs" / "simulation"


# ---------- running the system ----------

def broker_up(host: str, port: int = 1883) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


def laptop(*args) -> list[str]:
    """A command line for a laptop/ script, run with this Python."""
    return [sys.executable, "-u", *map(str, args)]


def models_for(args, group: int) -> Path:
    """The replay models that never saw `group` (trained here if missing or --train)."""
    folder = args.models / f"test_group{group}"
    if args.train or not (folder / "tree1.joblib").exists():
        print(f"Training replay models without group {group} into {folder} ...", flush=True)
        t, u = replay_models.train_replay(group, folder)
        print(f"  t = {t:.2f}, u = {u:.2f}", flush=True)
    return folder


def start_fog(models: Path, logs: Path, host: str) -> subprocess.Popen:
    """Start fog_server.py (its printout goes to logs/fog_server.txt) and wait until it's ready."""
    logs.mkdir(parents=True, exist_ok=True)
    out = logs / "fog_server.txt"
    with open(out, "w") as fh:
        p = subprocess.Popen(laptop("fog_server.py", "--models", models, "--logs", logs, "--host", host, "--quiet"),
                             cwd=LAPTOP_DIR, stdout=fh, stderr=subprocess.STDOUT)
    deadline = time.time() + 30
    while time.time() < deadline:
        if p.poll() is not None:
            raise SystemExit(f"fog_server.py stopped:\n{out.read_text()}")
        if "ready" in out.read_text():
            return p
        time.sleep(0.3)
    p.terminate()
    raise SystemExit("fog_server.py didn't get ready in 30 s")


def run_device(args, models: Path, logs: Path, group: int, online: bool, extra=()) -> pd.DataFrame:
    """Run the virtual ESP32 once (with the laptop side running if online); return its logs."""
    logs.mkdir(parents=True, exist_ok=True)
    for old in logs.glob("device_v*.csv"):
        old.unlink()
    fog = start_fog(models, logs, args.host) if online else None
    try:
        subprocess.run(laptop("sim_device.py", "--replay", args.npz, "--models", models, "--test-group", group,
                              "--logs", logs, "--host", args.host, *extra), cwd=LAPTOP_DIR, check=True)
    finally:
        if fog:
            fog.terminate()
            fog.wait(timeout=10)
    df, _ = score_sim.load_logs(logs)
    check_run("online" if online else "offline", df)
    return df


def check_run(name: str, df: pd.DataFrame) -> None:
    """Refuse results that can't be right: every offload answered online, none offline."""
    if name == "online" and df["fail"].sum() > 0:
        raise SystemExit(f"online run: {int(df['fail'].sum())} offloads got no answer. Is the laptop slow? "
                         "Check fog_server.txt in the run's log folder")
    answered = (df["step"] == 3) & (df["fail"] == 0)
    if name == "offline" and answered.any():
        raise SystemExit("offline run: some offloads WERE answered, so another fog_server.py is running. "
                         "Stop it and run again.")


def banner(text: str) -> None:
    print(f"\n{'#' * 78}\n{text}\n{'#' * 78}", flush=True)


def run_online_or_offline(name: str, args) -> None:
    banner(f"Simulation, laptop {name.upper()} (test group {args.test_group})")
    df = run_device(args, models_for(args, args.test_group), LOGS / f"laptop_{name}",
                    args.test_group, online=(name == "online"), extra=("--experiment",))
    score_sim.score_logs(df).round(3).to_csv(OUT / f"simulation_{name}.csv")
    if name == "online":
        match = ml_same_windows(args.test_group, df)
        if match is not None:
            match.round(3).to_csv(OUT / "simulation_match.csv")


def run_story(args) -> None:
    logs = []
    for g in GROUPS:
        banner(f"Simulation, fault story on test group {g}")
        df = run_device(args, models_for(args, g), LOGS / "fault_story" / f"test_group{g}", g,
                        online=True, extra=("--scenario", args.scenario))
        logs.append(df.assign(run=g))
    score_sim.score_story(pd.concat(logs, ignore_index=True)).round(3).to_csv(OUT / "simulation_story.csv")
    (OUT / "simulation_story_scenario.txt").write_text(args.scenario + "\n", encoding="utf-8")


def ml_same_windows(group: int, sim: pd.DataFrame) -> pd.DataFrame | None:
    """The simulation vs ml/ (repeat 0 of run_all.py) on the same test windows."""
    path = results_dir("mafaulda") / "phase4_main.csv"
    if not path.exists():
        return None
    r = pd.read_csv(path)
    r = r[(r["group"] == group) & r["version"].isin([f"V{v}" for v in score_sim.VERSIONS])]
    labels = sorted(r["true"].unique())
    sim_scores = score_sim.score_logs(sim)
    rows = []
    for v, d in r.groupby("version"):
        s = sim[sim["version"] == int(v[1:])]
        rows.append({"version": v, "f1_sim": sim_scores.loc[v, "macro_f1"], "f1_ml": S.macro_f1(d, labels),
                     "pct_laptop_sim": 100 * (s["step"] == 3).mean(), "pct_laptop_ml": 100 * (d["step"] == 3).mean()})
    return pd.DataFrame(rows).set_index("version")


# ---------- the report ----------

def saved(name: str) -> pd.DataFrame | None:
    path = OUT / f"simulation_{name}.csv"
    return pd.read_csv(path, index_col="version") if path.exists() else None


def write_report(cmd: str, minutes: float, args) -> Path:
    """SIMULATION.md from every saved run (results/mafaulda/simulation_*.csv)."""
    md = report.md_table
    on, off, match, story = saved("online"), saved("offline"), saved("match"), saved("story")
    lines = [
        "# Full-system simulation on MaFaulDa: results", "",
        f"Last made by `{cmd}` on {datetime.date.today()} ({minutes:.0f} min). Don't edit by hand: run it "
        "again instead.", "",
        "**What runs.** The virtual ESP32 (`laptop/sim_device.py`, the same ladder, alerts and summaries as "
        "the firmware) replays **real MaFaulDa windows** and talks over **real MQTT** (Mosquitto) to the "
        "real laptop side (`laptop/fog_server.py`). Scores come from the device's own per window logs.", "",
        "- **Models:** the project's own (`ml/models.py`: boosted trees on the chip, forests on the laptop), "
        "trained without the test group, with t and u learned only on the other groups "
        "(`ml/replay_models.py`). The windows played were never seen by the models.",
        "- **Energy:** the same estimates as the software proof (`laptop/energy_model.py`), plus alerts, "
        "summaries and a realistic random Wi-Fi delay. A failed offload costs the full 2 s the radio waits.",
        "- **What this is:** a check that the **system** works, not a new accuracy result. The accuracy "
        "numbers to quote are the software proof's (`RESULTS.md`, 10 repeats).", "",
    ]
    if on is not None:
        lines += [f"## Laptop online: the system works end to end (test group {args.test_group})", "",
                  md(["Version", "Macro F1", "mJ per window", "ms per window", "Radio messages per 100 windows"],
                     [[v, f"{r.macro_f1:.3f}", f"{r.mJ_per_window:.0f}", f"{r.ms_per_window:.0f}",
                       f"{r.msgs_per_100:.1f}"] for v, r in on.iterrows()]), "",
                  "Radio messages include alerts and summaries, so they're a little above the share of "
                  "windows sent to the laptop.", ""]
    if match is not None:
        lines += ["**Does the system match the software proof?** The same windows, scored both ways "
                  "(`ml/`: repeat 0 of `run_all.py`):", "",
                  md(["Version", "F1, simulation", "F1, ml/", "Asked the laptop, simulation", "Asked the laptop, ml/"],
                     [[v, f"{r.f1_sim:.3f}", f"{r.f1_ml:.3f}", f"{r.pct_laptop_sim:.0f}%", f"{r.pct_laptop_ml:.0f}%"]
                      for v, r in match.iterrows()]), "",
                  "Both use the same models and the same learned t and u, so differences come only from "
                  "the system: the real MQTT round trips, the alert and summary messages, and the device's "
                  "own float32 arithmetic.", ""]
    if off is not None:
        rows = [[v, f"{on.loc[v, 'macro_f1']:.3f}" if on is not None else "–", f"{r.macro_f1:.3f}",
                 f"{r.pct_no_answer:.0f}%", f"{r.pct_failed_offloads:.0f}%",
                 f"{on.loc[v, 'mJ_per_window']:.0f}" if on is not None else "–", f"{r.mJ_per_window:.0f}"]
                for v, r in off.iterrows()]
        lines += ["## Laptop offline: what each version does without it", "",
                  "Wi-Fi and MQTT still work, but nobody answers. Each offload waits the full 2 s (radio on), "
                  "then the device keeps its own answer. A window with no answer at all counts as wrong.", "",
                  md(["Version", "F1 online", "F1 offline", "No answer at all", "Offloads that failed",
                      "mJ online", "mJ offline"], rows), ""]
    if story is not None:
        sc_file = OUT / "simulation_story_scenario.txt"
        sc = sc_file.read_text(encoding="utf-8").strip() if sc_file.exists() else "?"
        normal_n = int(story["normal_windows"].iloc[0])
        rows = [[v, f"{int(r.detected)} of {int(r.parts)}", f"{r.detect_s_mean:.1f}", f"{r.detect_s_max:.1f}",
                 str(int(r.false_alarms)), str(int(r.wrong_alerts))] for v, r in story.iterrows()]
        lines += ["## Fault story: time to detect and false alarms", "",
                  f"Every test group plays the story `{sc}` (windows of about 1 s), with models that never saw "
                  f"that group: {len(GROUPS)} stories per version, {normal_n} healthy windows (about "
                  f"{normal_n / 60:.0f} minutes of healthy running) in all, the same windows for every version. Alerts use the device's own rule (3 windows in a row must agree), so the fastest possible "
                  "detection is about 3 s. The first part of each story counts the start-up: the device starts "
                  "knowing nothing.", "",
                  md(["Version", "Faults detected", "Mean time to detect (s)", "Slowest (s)",
                      f"False alarms (in {normal_n} healthy windows)", "Wrong fault named"], rows), "",
                  "- **False alarm:** an alert naming a fault while the fan is really normal.",
                  "- **Wrong fault named:** an alert naming the wrong fault while the fan really has one.",
                  "- Only a few minutes of healthy running exist (normal is the rarest class), so the false "
                  "alarm counts are small numbers: they compare versions, not a rate to quote per day.", ""]
    path = OUT / "SIMULATION.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    ap.add_argument("--report-only", action="store_true", help="only rebuild SIMULATION.md from saved results")
    ap.add_argument("--npz", type=Path, default=DATA_DIR / "windows" / "mafaulda_windows.npz")
    ap.add_argument("--models", type=Path, default=LAPTOP_DIR / "models" / "replay_mafaulda",
                    help="folder for the replay models: one test_group<k>/ inside per test group")
    ap.add_argument("--test-group", type=int, default=4, help="online and offline runs")
    ap.add_argument("--scenario", default=SCENARIO, help="the fault story (story run)")
    ap.add_argument("--train", action="store_true", help="train the replay models again first")
    ap.add_argument("--host", default="localhost")
    args = ap.parse_args()
    t0 = time.time()
    cmd = "python " + " ".join(["ml/run_sim.py", *[a if " " not in a else f'"{a}"' for a in sys.argv[1:]]])
    OUT.mkdir(parents=True, exist_ok=True)

    if not args.report_only:
        if not args.npz.exists():
            raise SystemExit(f"No {args.npz}. Run ml/prepare_mafaulda.py first.")
        if not broker_up(args.host):
            raise SystemExit(f"No MQTT broker on {args.host}:1883. Start Mosquitto first "
                             '(for example: & "C:\\Program Files\\mosquitto\\mosquitto.exe" -c dashboard/mosquitto.conf).')
        for name in [r for r in RUNS if r in args.runs]:
            if name == "story":
                run_story(args)
            else:
                run_online_or_offline(name, args)

    minutes = (time.time() - t0) / 60
    path = write_report(cmd, minutes, args)
    print(f"\nDone in {minutes:.0f} min. Report: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
