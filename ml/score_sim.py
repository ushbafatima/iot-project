"""Scores the full-system simulation (laptop/sim_device.py --replay) from the virtual
ESP32's own per window logs, and compares runs: for example laptop online vs offline.

The device writes one log per version (device_v1.csv ... device_v5.csv) with, per window:
id, version, step, cls, conf, t, u, mJ, ms, msgs, fail, truth. A window with no answer at
all (cls = -1: V2 when the laptop doesn't reply) counts as WRONG, never as skipped.

Run (from the project folder):
    python ml/score_sim.py laptop/logs/replay_online laptop/logs/replay_offline --names online offline

Writes results/<dataset>/simulation_<name>.csv per run and prints the comparison.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

import paths

VERSIONS = [1, 2, 3, 4, 5]


def load_logs(folder: Path) -> tuple[pd.DataFrame, list[str]]:
    """All device_v*.csv in folder as one table, and the label names (labels.json)."""
    files = sorted(folder.glob("device_v*.csv"))
    if not files:
        raise SystemExit(f"No device_v*.csv in {folder}. Run sim_device.py --experiment first.")
    names_file = folder / "labels.json"
    names = json.loads(names_file.read_text()) if names_file.exists() else None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df, names


def score_logs(df: pd.DataFrame) -> pd.DataFrame:
    """One row per version: what the device decided and what it cost."""
    labels = sorted(df["truth"].unique())
    rows = []
    for v in [v for v in VERSIONS if v in set(df["version"])]:
        d = df[df["version"] == v]
        rows.append({
            "version": f"V{v}",
            "windows": len(d),
            "macro_f1": f1_score(d["truth"], d["cls"], labels=labels, average="macro", zero_division=0),
            "pct_no_answer": 100 * (d["cls"] < 0).mean(),
            "pct_failed_offloads": 100 * d["fail"].mean(),
            "mJ_per_window": d["mJ"].mean(),
            "ms_per_window": d["ms"].mean(),
            "msgs_per_100": 100 * d["msgs"].mean(),
        })
    return pd.DataFrame(rows).set_index("version")


def story_parts(d: pd.DataFrame) -> pd.DataFrame:
    """The parts of a fault story in one version's log (windows in order): a new part starts
    whenever the true fault changes. One row per part: fault, first and last row position."""
    change = d["truth"].ne(d["truth"].shift()).cumsum().to_numpy()
    rows = []
    for k in pd.unique(change):
        pos = (change == k).nonzero()[0]
        rows.append({"fault": int(d["truth"].iloc[pos[0]]), "start": pos[0], "end": pos[-1]})
    return pd.DataFrame(rows)


def score_story(df: pd.DataFrame, normal: int = 0) -> pd.DataFrame:
    """Time to detect and false alarms from fault-story logs (sim_device.py --scenario).
    df may hold several runs (a "run" column, e.g. one per test group); each run and version
    is scored on its own windows in order, then added up.

    - detected: the first alert naming the part's true fault, inside that part. Time to detect
      = the time from the part's first window to the end of that alert's window.
    - missed: a part with no such alert.
    - false alarm: an alert naming a fault while the fan is really normal.
    - wrong alert: an alert naming the wrong fault while the fan really has a fault."""
    if "alert" not in df.columns:
        raise SystemExit("These logs have no alert column: run sim_device.py --scenario (new version).")
    runs = df["run"] if "run" in df.columns else pd.Series(0, index=df.index)
    out = []
    for v in [v for v in VERSIONS if v in set(df["version"])]:
        delays, missed, parts, false_alarms, wrong, seconds, normal_s = [], 0, 0, 0, 0, 0.0, 0.0
        for _, d in df[df["version"] == v].groupby(runs[df["version"] == v]):
            d = d.sort_values("id").reset_index(drop=True)
            t_end = d["ms"].cumsum() / 1000                       # s from the start to each window's end
            for p in story_parts(d).itertuples():
                parts += 1
                seg = d.iloc[p.start:p.end + 1]
                hit = seg.index[seg["alert"] == p.fault]
                if len(hit):
                    t0 = t_end[p.start] - d["ms"].iloc[p.start] / 1000
                    delays.append(t_end[hit[0]] - t0)
                else:
                    missed += 1
            alerts = d[d["alert"] >= 0]
            false_alarms += int(((alerts["truth"] == normal) & (alerts["alert"] != normal)).sum())
            wrong += int(((alerts["truth"] != normal) & (alerts["alert"] != alerts["truth"])).sum())
            seconds += d["ms"].sum() / 1000
            normal_s += d.loc[d["truth"] == normal, "ms"].sum() / 1000
        out.append({"version": f"V{v}", "parts": parts, "detected": parts - missed, "missed": missed,
                    "detect_s_mean": float(pd.Series(delays).mean()) if delays else float("nan"),
                    "detect_s_max": float(max(delays)) if delays else float("nan"),
                    "false_alarms": false_alarms, "normal_minutes": normal_s / 60,
                    "wrong_alerts": wrong, "minutes": seconds / 60})
    return pd.DataFrame(out).set_index("version")


def compare(scores: dict[str, pd.DataFrame], cols=("macro_f1", "pct_no_answer", "mJ_per_window")) -> pd.DataFrame:
    """Side by side: one column per (metric, run)."""
    return pd.concat({name: s[list(cols)] for name, s in scores.items()}, axis=1).swaplevel(axis=1) \
        .sort_index(axis=1, level=0, sort_remaining=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="log folders from sim_device.py --experiment")
    ap.add_argument("--names", nargs="+", help="a short name per folder (default: the folder names)")
    ap.add_argument("--dataset", default="mafaulda", help="where to save: results/<dataset>/")
    args = ap.parse_args()
    folders = [Path(f) for f in args.folders]
    names = args.names or [f.name for f in folders]
    if len(names) != len(folders):
        raise SystemExit("give one --names entry per folder")

    out = paths.report_dir(args.dataset)
    out.mkdir(parents=True, exist_ok=True)
    scores = {}
    for name, folder in zip(names, folders):
        df, labels = load_logs(folder)
        scores[name] = score_logs(df)
        scores[name].round(3).to_csv(out / f"simulation_{name}.csv")
        print(f"\n{name} ({folder}, labels {labels}):")
        print(scores[name].round(3).to_string())
    if len(scores) > 1:
        print("\nSide by side:")
        print(compare(scores).round(3).to_string())
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
