"""check_hardware.py: the board's summaries are scored right, and the pass/fail is right."""
import numpy as np
import pandas as pd
import pytest

import check_hardware as H
from score_sim import score_logs

COLS = ["time", "first", "last", "version", "n", "step1", "step2", "step3",
        "n_normal", "n_imbalance", "n_misalignment", "n_unused3", "n_unused4",
        "fails", "msgs", "avg_mA", "avg_ms", "truth"]


def summary(time, version, n, counts, truth, step3=0, mA=50.0, ms=1000.0, fails=0, msgs=0):
    return dict(zip(COLS, [time, 1, n, version, n, n - step3, 0, step3,
                           *counts, 0, 0, fails, msgs, mA, ms, truth]))


def test_scores_from_counts_match_hand_calculation():
    # V5, 3 blocks: truth 0 -> 8 right, 2 said 1;  truth 1 -> 10 right;  truth 2 -> 9 right, 1 no answer
    # per class F1: 0: P 8/8, R 8/10 -> 0.889; 1: P 10/12, R 1 -> 0.909; 2: P 1, R 0.9 -> 0.947
    s = pd.DataFrame([summary(1, 5, 10, [8, 2, 0], 0, step3=2, mA=60, ms=1000),
                      summary(2, 5, 10, [0, 10, 0], 1, step3=0, mA=45, ms=1000),
                      summary(3, 5, 10, [0, 0, 9], 2, step3=4, mA=60, ms=1500)])
    s["truth"] = s["truth"].astype(int)
    b = H.score_board(s)
    assert b.loc["V5", "macro_f1"] == pytest.approx((16 / 18 + 20 / 22 + 18 / 19) / 3)
    assert b.loc["V5", "pct_laptop"] == pytest.approx(20.0)
    # energy per window: 60*5*1 = 300, 45*5*1 = 225, 60*5*1.5 = 450 -> mean 325 mJ
    assert b.loc["V5", "mJ_per_window"] == pytest.approx(325.0)


def test_no_answer_counts_as_wrong():
    s = pd.DataFrame([summary(1, 2, 10, [5, 0, 0], 0), summary(2, 2, 10, [0, 10, 0], 1)])
    s["truth"] = s["truth"].astype(int)
    w = H.windows_from_summaries(s)
    assert (w["cls"] == -1).sum() == 5
    assert H.score_board(s).loc["V2", "macro_f1"] < 1.0


def test_counts_above_n_are_refused():
    s = pd.DataFrame([summary(1, 5, 10, [8, 5, 0], 0)])
    with pytest.raises(SystemExit):
        H.windows_from_summaries(s)


def test_cleaning_drops_untrusted_blocks():
    s = pd.DataFrame([
        summary(1, 5, 60, [60, 0, 0], ""),      # no truth typed           -> out
        summary(2, 5, 60, [60, 0, 0], 0),       # truth just typed         -> out (switch-over)
        summary(3, 5, 60, [60, 0, 0], 0),       # same truth as before     -> kept
        summary(4, 5, 60, [30, 30, 0], 1),      # fan switched to 1        -> out
        summary(5, 5, 60, [0, 60, 0], 1),       #                          -> kept
        summary(6, 4, 60, [0, 60, 0], 1),       # first block of V4        -> out
        summary(7, 4, 60, [0, 60, 0], 1),       #                          -> kept
    ])
    kept, dropped = H.clean_summaries(s)
    assert list(kept["time"]) == [3, 5, 7]
    assert dropped == {"no truth typed": 1, "fan switched during the block": 3}
    kept, dropped = H.clean_summaries(s, settle=False)
    assert len(kept) == 6 and dropped["fan switched during the block"] == 0


def soft(f1=0.90, lap=20.0, mJ=280.0):
    return pd.DataFrame({"macro_f1": [f1], "pct_laptop": [lap], "mJ_per_window": [mJ]}, index=["V5"])


def test_pass_and_fail_at_the_edges():
    inside = soft(0.85, 25.0, 280 * 1.25)            # every number exactly on the edge
    assert H.verdict(H.compare(inside, soft())) == "PASS"
    outside = soft(0.79, 20.0, 280.0)                # F1 0.11 below
    t = H.compare(outside, soft())
    assert H.verdict(t) == "FAIL"
    assert list(t["pass"]) == [False, True, True]


def test_missing_energy_is_not_a_pass():
    no_ina = soft(0.90, 20.0, np.nan)                # board ran without the INA219
    assert H.verdict(H.compare(no_ina, soft())).startswith("NOT CHECKED")


def test_rehearsal_loses_nothing(tmp_path):
    # a tiny simulation log: rebuilding it through board-style summaries gives the same scores
    rng = np.random.default_rng(0)
    n = 150
    truth = rng.integers(0, 3, n)
    cls = np.where(rng.random(n) < 0.8, truth, (truth + 1) % 3)
    cls[:3] = -1
    step = rng.integers(1, 4, n)
    log = pd.DataFrame({"id": np.arange(n), "version": 5, "step": step, "cls": cls,
                        "conf": 0.9, "t": 0.9, "u": 0.9, "mJ": np.where(step == 3, 443.25, 225.0),
                        "ms": np.where(step == 3, 1150.0, 1000.0), "msgs": (step == 3).astype(int),
                        "fail": 0, "truth": truth})
    log.to_csv(tmp_path / "device_v5.csv", index=False)
    s, dropped = H.clean_summaries(H.summaries_from_device_logs(tmp_path), settle=False)
    board = H.score_board(s)
    direct = score_logs(log)
    for key in ("macro_f1", "mJ_per_window", "msgs_per_100"):
        assert board.loc["V5", key] == pytest.approx(direct.loc["V5", key])
    assert board.loc["V5", "pct_laptop"] == pytest.approx(100 * (step == 3).mean())
