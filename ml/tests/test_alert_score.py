"""alert_score.py: the chip's alert rule and the stream test are computed correctly."""
import numpy as np
import pandas as pd
import pytest

import alert_score as A


def test_alert_rule_matches_the_firmware_by_hand():
    # checkAlert: an alert goes out when 3 answers in a row agree on a NEW state
    pred = [0, 0, 0, 1, 1, 2, 1, 1, 1, 1, 0]
    shown, sent = A.alert_states(pred, 3)
    assert shown.tolist() == [-1, -1, 0, 0, 0, 0, 0, 0, 1, 1, 1]
    assert np.flatnonzero(sent).tolist() == [2, 8]       # no second alert for the same state


def test_uses_the_firmware_setting():
    assert A.firmware_agree() == 3


def windows(n_normal=3, n_fault=5):
    """Recordings of 5 windows: n_normal healthy, n_fault of fault 1 and of fault 2."""
    rows, wid = [], 0
    for label, n in ((0, n_normal), (1, n_fault), (2, n_fault)):
        for r in range(n):
            for _ in range(5):
                rows.append({"id": wid, "label": label, "recording": f"k{label}/s/{10 + r}",
                             "speed_hz": 10.0 + r})
                wid += 1
    return pd.DataFrame(rows)


def test_stream_uses_every_fault_window_once_and_takes_turns():
    w = windows()
    parts = A.build_stream(w, seed=0)
    labels = [p[0] for p in parts]
    assert labels[0] == 0 and labels[-1] == 0
    assert all(labels[i] == 0 for i in range(0, len(labels), 2))        # healthy, fault, healthy...
    fault_ids = [i for label, ids in parts if label != 0 for i in ids]
    assert sorted(fault_ids) == w.loc[w["label"] != 0, "id"].tolist()
    for label, ids in parts:                                            # one fault per part
        assert set(w.set_index("id").loc[ids, "label"]) == {label}
    assert all(len(ids) == A.NORMAL_RECS * 5 for label, ids in parts if label == 0)


def test_perfect_answers_catch_every_fault_at_the_fastest_time():
    w = windows()
    parts = A.build_stream(w, seed=1)
    s = A.score_stream(parts, w.set_index("id")["label"], 3)
    assert s["caught"] == 100 and s["seconds"] == 3
    assert s["false_alarms"] == 0 and s["wrong_fault"] == 0


def test_one_wrong_second_is_no_alarm_but_three_are():
    w = windows(n_normal=10)                  # enough healthy recordings that none is reused
    parts = A.build_stream(w, seed=2)
    healthy_ids = [i for label, ids in parts if label == 0 for i in ids]
    assert len(healthy_ids) == len(set(healthy_ids))
    healthy = parts[2][1]                     # a healthy part after a fault: the chip shows a fault now
    answer = w.set_index("id")["label"].copy()
    s = A.score_stream(parts, answer, 3)
    assert s["false_alarms"] == 0             # going back to healthy is not a false alarm
    answer.loc[healthy[5]] = 2                # one wrong second in the middle
    assert A.score_stream(parts, answer, 3)["_false"] == 0
    answer.loc[healthy[5:8]] = 2              # three in a row: the chip raises a false alarm
    assert A.score_stream(parts, answer, 3)["_false"] == 1


def test_score_adds_up_the_groups():
    w = windows()
    w2 = w.assign(id=w["id"] + 1000, recording="g1/" + w["recording"])
    both = pd.concat([w, w2], ignore_index=True)
    res = pd.DataFrame({"id": both["id"], "version": "V5", "true": both["label"],
                        "pred": both["label"], "group": [0] * len(w) + [1] * len(w2)})
    s = A.score(res, both, seed=0, agree=3).set_index("version")
    assert s.loc["V5", "parts"] == 2 * (len(A.build_stream(w, 0)) // 2)   # fault parts in both groups
    assert s.loc["V5", "caught"] == pytest.approx(100)
    assert s.loc["V5", "per_second"] == 0


def test_a_recording_that_switches_state_is_cut_into_pieces():
    # our fan's record.py: one file, normal then imbalance then normal again
    w = pd.DataFrame({"id": range(9), "recording": "rec_20261222_1", "label": [0, 0, 0, 1, 1, 1, 0, 0, 0]})
    assert A.pieces(w).tolist() == ["rec_20261222_1#0"] * 3 + ["rec_20261222_1#1"] * 3 + ["rec_20261222_1#2"] * 3
    parts = A.build_stream(w, seed=0)
    assert [label for label, _ in parts] == [0, 1, 0]
    assert parts[1][1] == [3, 4, 5]


def test_a_group_without_healthy_windows_is_skipped_not_a_crash():
    w = windows()
    sick = w[w["label"] != 0].assign(id=lambda d: d["id"] + 1000, recording=lambda d: "g1/" + d["recording"])
    both = pd.concat([w, sick], ignore_index=True)
    res = pd.DataFrame({"id": both["id"], "version": "V5", "true": both["label"],
                        "pred": both["label"], "group": [0] * len(w) + [1] * len(sick)})
    s = A.score(res, both, seed=0, agree=3).set_index("version")
    assert s.loc["V5", "groups_skipped"] == 1
    assert s.loc["V5", "caught"] == 100
