"""score_results.py: the numbers in the report are computed correctly."""
import pandas as pd
import pytest

import score_results as S


def tiny_table():
    # Worked out by hand: macro F1 = (2/3 + 2/3 + 1) / 3 = 0.778 for both versions,
    # V5 energy = (225 + 225 + 293.25 + 443.25) / 4 = 296.625 mJ
    return pd.DataFrame({
        "version": ["V2"] * 4 + ["V5"] * 4,
        "true":    [0, 1, 1, 2, 0, 1, 1, 2],
        "step":    [3, 3, 3, 3, 1, 1, 2, 3],
        "pred":    [0, 1, 0, 2, 0, 1, 0, 2],
        "mJ":      [375] * 4 + [225, 225, 293.25, 443.25],
    })


def test_scores_match_hand_calculation():
    s = S.score(tiny_table())
    assert s.loc["V2", "macro_f1"] == pytest.approx(7 / 9)
    assert s.loc["V5", "macro_f1"] == pytest.approx(7 / 9)
    assert s.loc["V5", "mJ_per_window"] == pytest.approx(296.625)
    assert s.loc["V5", "pct_vibration"] == 50
    assert s.loc["V5", "pct_mic"] == 25
    assert s.loc["V5", "msgs_per_100"] == 25
    assert s.loc["V2", "msgs_per_100"] == 100


def test_versions_come_out_in_report_order():
    t = tiny_table()
    t["version"] = t["version"].replace({"V2": "V5", "V5": "V2"})
    assert list(S.score(t).index) == ["V2", "V5"]


def fixed_line():
    # A straight fixed-rule line: F1 0.80 at 200 mJ up to 0.90 at 300 mJ
    return pd.DataFrame({"mJ_per_window": [200.0, 250.0, 300.0], "macro_f1": [0.80, 0.85, 0.90]})


def test_learning_helps_passes_when_clearly_above_the_line():
    ok, _, gain, _ = S.learning_helps(0.87, 250.0, fixed_line())     # line gives 0.85 at 250 mJ
    assert ok and gain == pytest.approx(0.02)


def test_learning_helps_passes_when_clearly_cheaper():
    ok, _, _, saved = S.learning_helps(0.90, 270.0, fixed_line())    # line needs 300 mJ for 0.90
    assert ok and saved == pytest.approx(0.10)


def test_learning_helps_fails_on_the_line():
    ok, _, gain, saved = S.learning_helps(0.85, 250.0, fixed_line())
    assert not ok
    assert gain == pytest.approx(0) and saved == pytest.approx(0)


def test_learning_helps_is_skipped_without_the_line():
    s = S.score(tiny_table())
    result = {c: r for c, r, _ in S.checks(s)}
    assert result["Learning helps"] == "SKIP"


def test_per_fault_f1_and_confusion_match_hand_calculation():
    t = tiny_table()
    pf = S.per_fault_f1(t, [0, 1, 2])
    # V2: normal found once and once wrongly given to an imbalance window -> 2/3; imbalance 2/3; the third 1
    assert list(pf.loc["V2"]) == pytest.approx([2 / 3, 2 / 3, 1.0])
    c = S.confusion(t, "V2", [0, 1, 2])
    assert c.loc[1, 0] == pytest.approx(50) and c.loc[1, 1] == pytest.approx(50)
    assert c.loc[0, 0] == pytest.approx(100) and c.loc[2, 2] == pytest.approx(100)


def test_checks_per_charge_and_extra_wait_match_hand_calculation():
    t = pd.DataFrame({"version": "V1", "true": [0, 1], "step": 1, "pred": [0, 1],
                      "mJ": [225.0, 225.0], "s": [1.0, 1.6]})
    s = S.score(t).loc["V1"]
    battery_mj = 2000 * 3.6 * 3.7 * 1000          # 2,000 mAh at 3.7 V = 26.64 kJ
    assert s["checks_per_charge"] == pytest.approx(battery_mj / 225)        # 118,400 checks
    assert s["extra_ms"] == pytest.approx(300)                              # mean 1.3 s - 1 s


def test_extra_wait_needs_the_time_column():
    s = S.score(tiny_table())
    assert "extra_ms" not in s.columns and "checks_per_charge" in s.columns


def test_simulation_logs_count_no_answer_as_wrong():
    import score_sim
    logs = pd.DataFrame({"id": [1, 2, 3, 4], "version": 2, "step": 3, "cls": [0, -1, 1, -1],
                         "conf": 0.9, "t": 0.8, "u": 0.8, "mJ": [375.0, 1300.0, 375.0, 1300.0],
                         "ms": [1200, 3050, 1200, 3050], "msgs": 1, "fail": [0, 1, 0, 1],
                         "truth": [0, 0, 1, 1]})
    s = score_sim.score_logs(logs).loc["V2"]
    # each class: 1 right, 1 "no answer" -> recall 1/2, precision 1 -> F1 2/3
    assert s["macro_f1"] == pytest.approx(2 / 3)
    assert s["pct_no_answer"] == 50 and s["pct_failed_offloads"] == 50
    assert s["mJ_per_window"] == pytest.approx(837.5)


def sim_log(step, fail):
    """A tiny virtual ESP32 log: one row per window with the given step and fail flags."""
    n = len(step)
    return pd.DataFrame({"id": range(n), "version": 5, "step": step, "cls": 0, "conf": 0.9, "t": 0.9,
                         "u": 0.9, "mJ": 300.0, "ms": 1200, "msgs": 0, "fail": fail, "truth": 0})


def test_simulation_refuses_an_offline_run_where_the_laptop_answered():
    import run_sim
    run_sim.check_run("offline", sim_log([1, 2, 2], [0, 1, 1]))           # no answers: fine
    with pytest.raises(SystemExit, match="another fog_server"):
        run_sim.check_run("offline", sim_log([1, 3, 2], [0, 0, 1]))       # window 2 got an answer


def test_simulation_refuses_an_online_run_with_failed_offloads():
    import run_sim
    run_sim.check_run("online", sim_log([1, 3, 2], [0, 0, 0]))            # every offload answered: fine
    with pytest.raises(SystemExit, match="got no answer"):
        run_sim.check_run("online", sim_log([1, 2, 3], [0, 1, 0]))


def test_fault_story_scoring_matches_hand_calculation():
    import score_sim
    # 12 windows of 1 s: normal 4, imbalance 5, normal 3
    truth = [0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0]
    alert = [-1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 2, -1]   # normal found, imbalance found, then a false alarm
    logs = pd.DataFrame({"id": range(12), "version": 5, "step": 1, "cls": 0, "conf": 0.9, "t": 0.9, "u": 0.9,
                         "mJ": 225.0, "ms": 1000, "msgs": 0, "fail": 0, "truth": truth, "alert": alert})
    s = score_sim.score_story(logs).loc["V5"]
    assert s["parts"] == 3 and s["detected"] == 2 and s["missed"] == 1       # the last normal part: no alert
    assert s["detect_s_mean"] == pytest.approx(3.0)                         # both found on their 3rd window
    assert s["false_alarms"] == 1 and s["wrong_alerts"] == 0
    assert s["normal_minutes"] == pytest.approx(7 / 60) and s["minutes"] == pytest.approx(12 / 60)
