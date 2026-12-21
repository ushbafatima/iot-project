"""What a person actually sees: the chip's alerts, not each second on its own.

The main test scores every 1 s answer on its own, like a classifier. The chip does more:
it sends an alert only when ALERT_AGREE answers IN A ROW agree on a new state
(firmware/fan_monitor/fan_monitor.ino, checkAlert; laptop/sim_device.py copies it).
This file scores that rule, with the same models and the same answers. Nothing is
learned here and nothing is retrained.

A real fan runs for a long time and changes state now and then, but a MaFaulDa recording
is only 5 s of one state. So each test group is replayed as one long stream:

    healthy 10 s -> fault 20 s -> healthy 10 s -> fault 20 s -> ...      (MaFaulDa)

  - the unit is a "piece": a stretch of one state inside one recording (a MaFaulDa
    recording is one piece; our fan's recordings can switch state and give several)
  - every fault piece of the group is used exactly once; a fault part is
    FAULT_RECS pieces of the same fault, in order of severity and speed, so the fan
    changes slowly, like a real one
  - healthy parts are NORMAL_RECS healthy pieces, taken in turn. There are far fewer
    healthy recordings than fault ones, so they are reused (false alarms are counted
    per 100 healthy seconds, so reuse doesn't make that number look better)
  - the order of the fault parts is shuffled with the repeat's seed
  - the chip's memory carries over from one part to the next, so the lag when the
    state changes counts against the score

Scores per version (V1-V5 run the same alert rule):
  caught        % of fault parts where the alert named the right fault
  seconds       mean seconds from the start of a fault part to the right alert
                (ALERT_AGREE is the fastest possible)
  wrong fault   % of fault parts where an alert named a different fault
  false alarms  fault alerts sent during healthy parts, per 100 healthy seconds
  per second    for comparison: healthy seconds whose own answer was a fault, per 100
                (what the false alarms would be if every second raised an alert)

Not scored: "% of seconds where the shown state is right". The stream changes state every
10-20 s, far more often than a real fan, and each change costs a few seconds of lag, so
that number would measure how often the test switches, not how good the chip is.
"""
import re

import numpy as np
import pandas as pd

from paths import ROOT

FAULT_RECS = 4      # recordings per fault part (MaFaulDa: 4 x 5 s = 20 s)
NORMAL_RECS = 2     # recordings per healthy part (10 s)
NORMAL = 0          # label of a healthy fan (MaFaulDa and our fan)
FIRMWARE_CONFIG = ROOT / "firmware" / "fan_monitor" / "fan_config.h"


def firmware_agree() -> int:
    """ALERT_AGREE from the firmware, so this test always uses the chip's real setting."""
    m = re.search(r"#define\s+ALERT_AGREE\s+(\d+)", FIRMWARE_CONFIG.read_text())
    if not m:
        raise SystemExit(f"ALERT_AGREE not found in {FIRMWARE_CONFIG}")
    return int(m.group(1))


def alert_states(pred, agree: int) -> tuple[np.ndarray, np.ndarray]:
    """The chip's checkAlert over answers in time order. Returns, for every second, the
    state shown to the user (-1 = nothing decided yet) and whether an alert went out."""
    shown, sent = np.empty(len(pred), dtype=int), np.zeros(len(pred), dtype=bool)
    published, candidate, count = -1, -1, 0
    for i, c in enumerate(pred):
        if c == candidate:
            count += 1
        else:
            candidate, count = c, 1
        if count >= agree and c != published:
            published, sent[i] = c, True
        shown[i] = published
    return shown, sent


class NoHealthy(ValueError):
    """A test group without healthy windows: no stream can be built for it."""


def pieces(windows: pd.DataFrame) -> pd.Series:
    """The piece each window belongs to: a stretch of ONE state inside one recording, in
    time order. A MaFaulDa recording is one piece; a recording of our fan (record.py) can
    switch label in the middle, and then it is cut into several pieces."""
    w = windows.sort_values("id")
    new = (w["recording"] != w["recording"].shift()) | (w["label"] != w["label"].shift())
    run = new.groupby(w["recording"]).cumsum() - 1
    return (w["recording"] + "#" + run.astype(str)).reindex(windows.index)


def _order(recs: pd.DataFrame) -> pd.DataFrame:
    """Pieces in the order a slowly changing fan would pass through them."""
    if "speed_hz" in recs.columns:     # MaFaulDa: fault/severity/speed -> by severity, then speed
        recs = recs.assign(_kind=recs.index.str.rsplit("/", n=1).str[0])
        return recs.sort_values(["_kind", "speed_hz"]).drop(columns="_kind")
    return recs.sort_values("first_id")  # our fan: in recording order


def build_stream(windows: pd.DataFrame, seed: int) -> list[tuple[int, list]]:
    """One test group's windows (id, label, recording[, speed_hz]) as a list of parts:
    (label, window ids in time order), healthy and fault parts taking turns."""
    windows = windows.assign(piece=pieces(windows))
    agg = {"label": ("label", "first"), "first_id": ("id", "min")}
    if "speed_hz" in windows.columns:
        agg["speed_hz"] = ("speed_hz", "first")
    recs = _order(windows.groupby("piece").agg(**agg))
    ids = windows.sort_values("id").groupby("piece")["id"].apply(list)
    healthy = recs.index[recs["label"] == NORMAL].to_list()
    if not healthy:
        raise NoHealthy("a test group has no healthy windows: no stream can be built")
    faults = []
    for label, d in recs[recs["label"] != NORMAL].groupby("label"):
        r = d.index.to_list()
        faults += [(label, r[i:i + FAULT_RECS]) for i in range(0, len(r), FAULT_RECS)]
    order = np.random.default_rng(seed).permutation(len(faults))
    parts, h = [], 0
    for k in order:
        take = [healthy[(h + j) % len(healthy)] for j in range(NORMAL_RECS)]
        h += NORMAL_RECS
        parts.append((NORMAL, [i for r in take for i in ids[r]]))
        label, r = faults[k]
        parts.append((label, [i for rec in r for i in ids[rec]]))
    take = [healthy[(h + j) % len(healthy)] for j in range(NORMAL_RECS)]
    parts.append((NORMAL, [i for r in take for i in ids[r]]))   # end healthy: recovery counts too
    return parts


def score_stream(parts, answer: pd.Series, agree: int) -> dict:
    """The alert scores of one version on one stream. answer: the version's answer per id."""
    part_no = np.concatenate([[n] * len(i) for n, (_, i) in enumerate(parts)])
    pred = answer.loc[[i for _, ids in parts for i in ids]].to_numpy()
    shown, sent = alert_states(pred, agree)
    caught, seconds, wrong = [], [], []
    false_alarms = healthy_s = 0
    for n, (label, _) in enumerate(parts):
        here = part_no == n
        s, a = shown[here], sent[here]
        if label == NORMAL:
            false_alarms += int((a & (s != NORMAL)).sum())
            healthy_s += int(here.sum())
            continue
        hit = np.flatnonzero(s == label)
        caught.append(len(hit) > 0)
        if len(hit):
            seconds.append(hit[0] + 1)
        wrong.append(bool((a & (s != label) & (s != NORMAL)).any()))
    return {"parts": len(caught), "caught": 100 * np.mean(caught) if caught else float("nan"),
            "seconds": float(np.mean(seconds)) if seconds else float("nan"),
            "wrong_fault": 100 * np.mean(wrong) if wrong else float("nan"),
            "false_alarms": 100 * false_alarms / healthy_s, "_false": false_alarms,
            "_healthy_s": healthy_s, "_caught_n": int(np.sum(caught)), "_seconds_sum": float(np.sum(seconds)),
            "_wrong_n": int(np.sum(wrong))}


def score(results: pd.DataFrame, windows: pd.DataFrame, seed: int, agree: int | None = None) -> pd.DataFrame:
    """Alert scores per version for one repeat: every test group as its own stream (its own
    fresh chip), then added up over the groups. results: one row per window and version
    (id, version, group, pred), as learn_policy.run_once makes it. windows: the dataset
    (id, label, recording[, speed_hz]). A group with no healthy windows (possible on our
    fan, e.g. a day of fault recordings only) is left out and counted in "groups_skipped"."""
    agree = agree or firmware_agree()
    w = windows.set_index("id", drop=False).rename_axis(None)
    rows = []
    for v, r in results.groupby("version"):
        tot = {"parts": 0, "_false": 0, "_healthy_s": 0, "_caught_n": 0, "_seconds_sum": 0.0,
               "_wrong_n": 0}
        skipped = 0
        for g, d in r.groupby("group"):
            try:
                parts = build_stream(w.loc[d["id"]], seed * 100 + int(g))
            except NoHealthy:
                skipped += 1
                continue
            one = score_stream(parts, d.set_index("id")["pred"], agree)
            for k in tot:
                tot[k] += one[k]
        nan = float("nan")
        n, h = tot["parts"], tot["_healthy_s"]
        rows.append({"version": v, "parts": n, "groups_skipped": skipped,
                     "caught": 100 * tot["_caught_n"] / n if n else nan,
                     "seconds": tot["_seconds_sum"] / tot["_caught_n"] if tot["_caught_n"] else nan,
                     "wrong_fault": 100 * tot["_wrong_n"] / n if n else nan,
                     "false_alarms": 100 * tot["_false"] / h if h else nan,
                     "per_second": 100 * (r.loc[r["true"] == NORMAL, "pred"] != NORMAL).mean()})
    return pd.DataFrame(rows)
