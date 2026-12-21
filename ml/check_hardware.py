"""Success claim 5: does the real board match what the software predicted?

The board sends a summary every block of windows (fog_server.py saves them in summaries.csv,
with the true fault typed in while it ran). From those this script gets, per version:
  - macro F1           (rebuilt from the per fault counts; a window with no answer is wrong)
  - % sent to the laptop (step3 / n)
  - energy per window  (measured by the INA219: avg_mA x 5 V x avg_ms / 1000)
and compares V5 with the software's prediction: the mean over the repeats in
data/results/<dataset>/repeats_scores.csv (from ml/run_all.py).

The pass bands are fixed HERE, before any hardware data is seen (see TOLERANCE).

Blocks that can't be trusted are left out, and the report says how many:
  - no truth typed
  - the first block after the truth changed (the fan was switched during it, so it may mix faults)

Run (from the project folder):
    python ml/check_hardware.py --logs laptop/logs/hw --dataset fan
    python ml/check_hardware.py --from-sim laptop/logs/simulation/laptop_online --dataset mafaulda
        rehearsal: turns the simulation's per window logs into board-style summaries
        (one fault at a time, like a real session) and runs the same check on them.

Writes results/<dataset>/HARDWARE.md and hardware_check.csv (kept in git).
A rehearsal writes to data/results/<dataset>/hardware_rehearsal/ instead (not in git), so it is
never mistaken for the real result.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import paths
from score_sim import score_logs

VOLTS = 5.0
BLOCK = 60                      # windows per summary, as the firmware sends them
N_SLOTS = 5                     # count slots in a summary, right after step3

# Pass bands for V5, board vs software. Fixed before the hardware data exists.
#   kind "abs": |board - software| <= limit      kind "rel": |board - software| <= limit x software
TOLERANCE = {
    "macro_f1":      ("abs", 0.10, "macro F1"),
    "pct_laptop":    ("abs", 10.0, "% sent to the laptop"),
    "mJ_per_window": ("rel", 0.25, "energy per window (mJ)"),
}


# ---------- reading the board's summaries ----------

def count_columns(s: pd.DataFrame) -> list[str]:
    """The 5 per fault count columns: they sit right after step3, whatever their names."""
    first = list(s.columns).index("step3") + 1
    return list(s.columns[first:first + N_SLOTS])


def clean_summaries(s: pd.DataFrame, settle: bool = True) -> tuple[pd.DataFrame, dict]:
    """Keeps the blocks that can be trusted. Returns them and how many were dropped, and why.

    fog_server.py stamps each summary with the truth typed when it ARRIVES, so the first block
    after a new truth still holds windows from before the switch: it is left out (settle=True).
    The very first block of each version is left out too: nothing shows the fan was already
    in that state when the block started."""
    s = s.sort_values("time").reset_index(drop=True)
    has_truth = s["truth"].notna() & (s["truth"].astype(str).str.strip() != "")
    truth = pd.to_numeric(s["truth"].where(has_truth), errors="coerce")
    # the block before, in the same version (a version switch starts a new stream of blocks)
    before = truth.groupby(s["version"]).shift()
    settling = has_truth & (before != truth) & settle
    keep = has_truth & ~settling
    dropped = {"no truth typed": int((~has_truth).sum()), "fan switched during the block": int(settling.sum())}
    out = s[keep].copy()
    out["truth"] = truth[keep].astype(int)
    return out, dropped


def windows_from_summaries(s: pd.DataFrame) -> pd.DataFrame:
    """One row per window, rebuilt from the counts, in the same form as the simulation's logs,
    so the same scoring code (score_sim.score_logs) scores both. Block averages (energy, time,
    radio, fails) are spread evenly over the block's windows: the means stay exact."""
    cols = count_columns(s)
    parts = []
    for _, r in s.iterrows():
        n = int(r["n"])
        counts = [int(r[c]) for c in cols]
        if sum(counts) > n:
            raise SystemExit(f"Summary {int(r['first'])}-{int(r['last'])}: counts add up to more than n.")
        cls = np.repeat(np.arange(N_SLOTS + 1) - 1, [n - sum(counts), *counts])   # -1 = no answer
        parts.append(pd.DataFrame({
            "version": int(r["version"]), "truth": int(r["truth"]), "cls": cls,
            "mJ": r["avg_mA"] * VOLTS * r["avg_ms"] / 1000, "ms": r["avg_ms"],
            "msgs": r["msgs"] / n, "fail": r["fails"] / n, "laptop": r["step3"] / n,
        }))
    return pd.concat(parts, ignore_index=True)


def score_board(s: pd.DataFrame) -> pd.DataFrame:
    """Per version: macro F1, % to the laptop, energy, radio, from clean summaries."""
    w = windows_from_summaries(s)
    scores = score_logs(w)
    scores["pct_laptop"] = 100 * w.groupby("version")["laptop"].mean().rename(lambda v: f"V{v}")
    return scores


# ---------- the software's prediction ----------

def predicted(results_csv: Path) -> pd.DataFrame:
    """Mean per version over the repeats of ml/run_all.py."""
    if not results_csv.exists():
        raise SystemExit(f"No {results_csv}. Run python ml/run_all.py for this dataset first.")
    r = pd.read_csv(results_csv)
    return r.groupby("version")[list(TOLERANCE)].mean()


# ---------- the comparison ----------

def compare(board: pd.DataFrame, soft: pd.DataFrame, version: str = "V5") -> pd.DataFrame:
    """One row per number checked: board, software, difference, allowed, pass."""
    if version not in board.index:
        raise SystemExit(f"No {version} blocks with a truth label in the board's logs.")
    rows = []
    for key, (kind, limit, name) in TOLERANCE.items():
        b, sw = float(board.loc[version, key]), float(soft.loc[version, key])
        allowed = limit if kind == "abs" else limit * sw
        if np.isnan(b):
            ok = None                                  # e.g. energy without the INA219
        else:
            ok = bool(abs(b - sw) <= allowed + 1e-9)
        rows.append({"number": name, "key": key, "board": b, "software": sw, "difference": b - sw,
                     "allowed": allowed, "pass": ok})
    return pd.DataFrame(rows)


def verdict(table: pd.DataFrame) -> str:
    if table["pass"].isna().any():
        return "NOT CHECKED (a number is missing, see the table)"
    return "PASS" if table["pass"].all() else "FAIL"


# ---------- rehearsal on the simulation ----------

def summaries_from_device_logs(folder: Path, block: int = BLOCK) -> pd.DataFrame:
    """Board-style summaries from the simulation's per window logs: each version's windows are
    split by true fault (one fault at a time, like a real session) and cut into blocks of
    `block` windows (the last block of a fault may be shorter). No block mixes two faults, so
    there is no switch-over block to leave out (see clean_summaries(settle=False))."""
    from score_sim import load_logs
    df, _ = load_logs(folder)
    rows, clock = [], 0.0
    for (v, truth), d in df.sort_values("id").groupby(["version", "truth"]):
        for start in range(0, len(d), block):
            b = d.iloc[start:start + block]
            clock += 1
            rows.append({
                "time": clock, "first": int(b["id"].iloc[0]), "last": int(b["id"].iloc[-1]),
                "version": int(v), "n": len(b),
                "step1": int((b["step"] == 1).sum()), "step2": int((b["step"] == 2).sum()),
                "step3": int((b["step"] == 3).sum()),
                **{f"n_slot{k}": int((b["cls"] == k).sum()) for k in range(N_SLOTS)},
                "fails": int(b["fail"].sum()), "msgs": int(b["msgs"].sum()),
                "avg_mA": (b["mJ"] * 1000 / VOLTS).sum() / b["ms"].sum(),   # time weighted, mA
                "avg_ms": b["ms"].mean(), "truth": int(truth),
            })
    return pd.DataFrame(rows)


# ---------- report ----------

def write_report(path: Path, source: str, table: pd.DataFrame, board: pd.DataFrame,
                 soft: pd.DataFrame, dropped: dict, kept: int):
    def fmt(key, x):
        return "–" if pd.isna(x) else (f"{x:.3f}" if key == "macro_f1" else f"{x:.1f}")

    lines = [
        "# Does the hardware match the software?",
        "",
        f"Source: `{source}`",
        "",
        f"## Result for V5: **{verdict(table)}**",
        "",
        "| Number | Board | Software | Difference | Allowed | Pass |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in table.iterrows():
        ok = "–" if r["pass"] is None else ("✅" if r["pass"] else "❌")
        lines.append(f"| {r['number']} | {fmt(r['key'], r['board'])} | {fmt(r['key'], r['software'])} | "
                     f"{fmt(r['key'], r['difference'])} | ±{fmt(r['key'], r['allowed'])} | {ok} |")
    lines += [
        "",
        "The allowed bands were fixed before any hardware data existed (`TOLERANCE` in "
        "`ml/check_hardware.py`): macro F1 within 0.10, laptop share within 10 points, "
        "energy within 25%.",
        "",
        "## All versions",
        "",
        "| Version | Windows | Board F1 | Software F1 | Board % laptop | Software % laptop | "
        "Board mJ | Software mJ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v in board.index:
        sw = soft.loc[v] if v in soft.index else pd.Series(dtype=float)
        lines.append(
            f"| {v} | {int(board.loc[v, 'windows'])} | {fmt('macro_f1', board.loc[v, 'macro_f1'])} | "
            f"{fmt('macro_f1', sw.get('macro_f1'))} | {fmt('', board.loc[v, 'pct_laptop'])} | "
            f"{fmt('', sw.get('pct_laptop'))} | {fmt('', board.loc[v, 'mJ_per_window'])} | "
            f"{fmt('', sw.get('mJ_per_window'))} |")
    lines += [
        "",
        f"Blocks used: {kept}. Left out: " + ", ".join(f"{n} ({why})" for why, n in dropped.items()) + ".",
        "",
        "Only V5 is checked. The other versions are shown so a big gap there can be spotted too.",
        "Software numbers are the mean over the repeats in `repeats_scores.csv`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--logs", type=Path, help="folder with the board's summaries.csv (fog_server.py --logs)")
    src.add_argument("--from-sim", type=Path, help="rehearsal: a simulation logs folder (device_v*.csv)")
    ap.add_argument("--dataset", required=True, help="which software results to compare with (fan, mafaulda)")
    ap.add_argument("--out", type=Path, default=None,
                    help="where HARDWARE.md goes (default results/<dataset>, rehearsal: data/results/<dataset>/hardware_rehearsal)")
    args = ap.parse_args()

    if args.logs:
        path = args.logs / "summaries.csv"
        if not path.exists():
            raise SystemExit(f"No {path}. Run fog_server.py --logs {args.logs} while the board runs.")
        raw, source = pd.read_csv(path), str(path)
    else:
        raw, source = summaries_from_device_logs(args.from_sim), f"{args.from_sim} (rehearsal on the simulation)"

    s, dropped = clean_summaries(raw, settle=bool(args.logs))
    if s.empty:
        raise SystemExit("No blocks left with a truth label. Type the true fault in fog_server.py while it runs.")
    board = score_board(s)
    soft = predicted(paths.results_dir(args.dataset) / "repeats_scores.csv")
    table = compare(board, soft)

    out = args.out or (paths.report_dir(args.dataset) if args.logs
                       else paths.results_dir(args.dataset) / "hardware_rehearsal")
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "hardware_check.csv", index=False)
    write_report(out / "HARDWARE.md", source, table, board, soft, dropped, len(s))

    pd.set_option("display.width", 200)
    print(table.drop(columns="key").round(3).to_string(index=False))
    print(f"\nBlocks used {len(s)}, left out {dropped}")
    print(f"V5 matches the software: {verdict(table)}")
    print(f"Saved {out / 'HARDWARE.md'}")


if __name__ == "__main__":
    main()
