"""One command for the full-system simulation: the virtual ESP32 (laptop/sim_device.py, the
same ladder as the firmware) replays real recorded windows over MQTT to the real laptop side
(laptop/fog_server.py), then everything is scored from the device's own logs.

    python ml/run_sim.py                     both runs (online about 5 min, offline about 30 min)
    python ml/run_sim.py --runs online       only with the laptop online
    python ml/run_sim.py --train             train the replay models again first

The 2 runs (every window of --test-group once per version, V1-V5):
  online    the laptop answers, as normal
  offline   the laptop is gone (Wi-Fi up, nobody answers): what each version does without it.
            Every offload waits the full 2 s for nothing, like the real board, so this is slow.

Needs: Mosquitto running on this computer (port 1883) and data/windows/ from
ml/prepare_mafaulda.py. The replay models come from laptop/train.py --replay (made here
if missing). Nothing in firmware/ or laptop/models/ (the fan's models) is touched.

Writes results/<dataset>/SIMULATION.md and the tables behind it (simulation_<run>.csv).
Logs stay in laptop/logs/sim_<run>/ (not in git).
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
import report
import score_results as S
import score_sim

RUNS = ("online", "offline")


def broker_up(host: str, port: int = 1883) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


def laptop(*args) -> list[str]:
    """A command line for a laptop/ script, run with this Python."""
    return [sys.executable, "-u", *map(str, args)]


def train_models(npz: Path, models: Path) -> None:
    print(f"Training the replay models into {models} ...", flush=True)
    subprocess.run(laptop("train.py", "--replay", npz, "--models", models), cwd=LAPTOP_DIR, check=True)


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


def run_device(npz: Path, models: Path, logs: Path, group: int, host: str) -> None:
    for old in logs.glob("device_v*.csv"):
        old.unlink()
    subprocess.run(laptop("sim_device.py", "--replay", npz, "--models", models, "--test-group", group,
                          "--experiment", "--logs", logs, "--host", host), cwd=LAPTOP_DIR, check=True)


def run_one(name: str, args) -> Path:
    logs = LAPTOP_DIR / "logs" / f"sim_{name}"
    print(f"\n{'#' * 78}\nSimulation, laptop {name.upper()}\n{'#' * 78}", flush=True)
    fog = start_fog(args.models, logs, args.host) if name == "online" else None
    try:
        run_device(args.npz, args.models, logs, args.test_group, args.host)
    finally:
        if fog:
            fog.terminate()
            fog.wait(timeout=10)
    return logs


def check_run(name: str, df: pd.DataFrame) -> None:
    """Refuse results that can't be right: every offload answered online, none offline."""
    if name == "online" and df["fail"].sum() > 0:
        raise SystemExit(f"online run: {int(df['fail'].sum())} offloads got no answer. Is the laptop slow? "
                         "Check laptop/logs/sim_online/fog_server.txt")
    answered = (df["step"] == 3) & (df["fail"] == 0)
    if name == "offline" and answered.any():
        raise SystemExit("offline run: some offloads WERE answered, so another fog_server.py is running. "
                         "Stop it and run again.")


def ml_same_windows(group: int) -> pd.DataFrame | None:
    """ml/'s answers on the same test group (repeat 0 of run_all.py), to check the system matches."""
    path = results_dir("mafaulda") / "phase4_main.csv"
    if not path.exists():
        return None
    r = pd.read_csv(path)
    r = r[(r["group"] == group) & r["version"].isin([f"V{v}" for v in score_sim.VERSIONS])]
    labels = sorted(r["true"].unique())
    return pd.DataFrame([{"version": v, "macro_f1": S.macro_f1(d, labels),
                          "pct_laptop": 100 * (d["step"] == 3).mean(), "mJ_per_window": d["mJ"].mean()}
                         for v, d in r.groupby("version")]).set_index("version")


def write_report(path: Path, cmd: str, minutes: float, args, scores: dict, logs: dict, ml: pd.DataFrame | None):
    md = report.md_table
    n = next(iter(logs.values()))
    windows = int(n[n["version"] == n["version"].min()].shape[0])
    lines = [
        "# Full-system simulation on MaFaulDa: results", "",
        f"Made by `{cmd}` on {datetime.date.today()} ({minutes:.0f} min). Don't edit by hand: run it again instead.", "",
        "**What runs.** The virtual ESP32 (`laptop/sim_device.py`, the same ladder, alerts and summaries as "
        "the firmware) replays **real MaFaulDa windows** and talks over **real MQTT** (Mosquitto) to the "
        "real laptop side (`laptop/fog_server.py`). Scores come from the device's own per window logs.", "",
        f"- **Windows:** all {windows} windows of test group {args.test_group}, which the models never saw, "
        "once per version.",
        "- **Models:** `laptop/train.py --replay` (trained on the other groups, t and u learned on one of them).",
        "- **Energy:** the same estimates as the software proof (`laptop/energy_model.py`), plus alerts, "
        "summaries and a realistic random Wi-Fi delay. A failed offload costs the full 2 s the radio waits.",
        "- **What this is:** a check that the **system** works, not a new accuracy result. One group, one run: "
        "the accuracy numbers to quote are the software proof's (`RESULTS.md`, 10 repeats).", "",
    ]
    if "online" in scores:
        s = scores["online"]
        lines += ["## Laptop online: the system works end to end", "",
                  md(["Version", "Macro F1", "mJ per window", "ms per window", "Radio messages per 100 windows"],
                     [[v, f"{r.macro_f1:.3f}", f"{r.mJ_per_window:.0f}", f"{r.ms_per_window:.0f}",
                       f"{r.msgs_per_100:.1f}"] for v, r in s.iterrows()]), "",
                  "Radio messages include alerts and summaries, so they're a little above the share of "
                  "windows sent to the laptop.", ""]
        if ml is not None:
            on = logs["online"]
            rows = []
            for v in ml.index:
                d = on[on["version"] == int(v[1:])]
                rows.append([v, f"{s.loc[v, 'macro_f1']:.3f}", f"{ml.loc[v, 'macro_f1']:.3f}",
                             f"{100 * (d['step'] == 3).mean():.0f}%", f"{ml.loc[v, 'pct_laptop']:.0f}%"])
            lines += ["**Does the system match the software proof?** The same windows, scored both ways "
                      "(`ml/`: repeat 0 of `run_all.py`):", "",
                      md(["Version", "F1, simulation", "F1, ml/", "Asked the laptop, simulation",
                          "Asked the laptop, ml/"], rows), "",
                      "The two use different model sets (`train.py` trains its trees on fewer groups), so "
                      "small differences are expected. A fixed rule (V3, V4) can move a lot when the trees "
                      "change; V5 learns t and u for whatever trees it has.", ""]
    if "offline" in scores:
        off = scores["offline"]
        rows = []
        for v, r in off.iterrows():
            on = scores.get("online")
            rows.append([v,
                         f"{on.loc[v, 'macro_f1']:.3f}" if on is not None else "–", f"{r.macro_f1:.3f}",
                         f"{r.pct_no_answer:.0f}%", f"{r.pct_failed_offloads:.0f}%",
                         f"{on.loc[v, 'mJ_per_window']:.0f}" if on is not None else "–", f"{r.mJ_per_window:.0f}"])
        lines += ["## Laptop offline: what each version does without it", "",
                  "Wi-Fi and MQTT still work, but nobody answers. Each offload waits the full 2 s "
                  "(radio on), then the device keeps its own answer. A window with no answer at all "
                  "counts as wrong.", "",
                  md(["Version", "F1 online", "F1 offline", "No answer at all", "Offloads that failed",
                      "mJ online", "mJ offline"], rows), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    ap.add_argument("--npz", type=Path, default=DATA_DIR / "windows" / "mafaulda_windows.npz")
    ap.add_argument("--models", type=Path, default=LAPTOP_DIR / "models" / "mafaulda")
    ap.add_argument("--test-group", type=int, default=4)
    ap.add_argument("--train", action="store_true", help="train the replay models again first")
    ap.add_argument("--host", default="localhost")
    args = ap.parse_args()
    t0 = time.time()
    cmd = "python " + " ".join(["ml/run_sim.py", *sys.argv[1:]])

    if not args.npz.exists():
        raise SystemExit(f"No {args.npz}. Run ml/prepare_mafaulda.py first.")
    if not broker_up(args.host):
        raise SystemExit(f"No MQTT broker on {args.host}:1883. Start Mosquitto first "
                         '(for example: & "C:\\Program Files\\mosquitto\\mosquitto.exe" -c laptop/mosquitto.conf).')
    if args.train or not (args.models / "tree1.joblib").exists():
        train_models(args.npz, args.models)

    scores, logs = {}, {}
    for name in [r for r in RUNS if r in args.runs]:
        folder = run_one(name, args)
        df, _ = score_sim.load_logs(folder)
        check_run(name, df)
        logs[name], scores[name] = df, score_sim.score_logs(df)

    out = report_dir("mafaulda")
    out.mkdir(parents=True, exist_ok=True)
    for name, s in scores.items():
        s.round(3).to_csv(out / f"simulation_{name}.csv")
    minutes = (time.time() - t0) / 60
    write_report(out / "SIMULATION.md", cmd, minutes, args, scores, logs, ml_same_windows(args.test_group))
    print(f"\nDone in {minutes:.0f} min.")
    if len(scores) > 1:
        print(score_sim.compare(scores).round(3).to_string())
    print(f"Report: {(out / 'SIMULATION.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
