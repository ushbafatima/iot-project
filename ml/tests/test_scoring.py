"""score_results.py: the numbers in the report are computed correctly."""
import numpy as np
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
