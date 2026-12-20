"""datasets.py: fair test groups, and fan recordings are read the way record.py writes them."""
import numpy as np
import pandas as pd
import pytest

import check_unsure as C
import datasets
import learn_policy as L
from common import FEATURES


# ---------- MaFaulDa test groups ----------

def fake_index():
    """12 imbalance recordings at one severity, and 7 normal ones, at different speeds."""
    rows = [{"recording": f"imb/{i}", "label": 1, "severity": "6g", "speed_hz": 10.0 + i} for i in range(12)]
    rows += [{"recording": f"nor/{i}", "label": 0, "severity": "none", "speed_hz": 12.5 + 3 * i} for i in range(7)]
    return pd.DataFrame(rows)


def test_split_0_deals_recordings_out_like_cards():
    g = datasets.MaFaulDa.deal_groups(fake_index(), 0)
    assert [g[f"imb/{i}"] for i in range(12)] == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1]


@pytest.mark.parametrize("seed", [1, 2, 7])
def test_other_splits_still_cover_every_speed_range(seed):
    g = datasets.MaFaulDa.deal_groups(fake_index(), seed)
    # every block of 5 neighbouring speeds uses 5 different groups
    for start in (0, 5):
        assert sorted(g[f"imb/{i}"] for i in range(start, start + 5)) == [0, 1, 2, 3, 4]
    assert g.index.nunique() == 19


def test_different_seeds_give_different_splits():
    a = datasets.MaFaulDa.deal_groups(fake_index(), 1)
    b = datasets.MaFaulDa.deal_groups(fake_index(), 2)
    assert not a.equals(b)


# ---------- fan recordings ----------

def write_recording(folder, name, label_rows, seed=0):
    """A CSV in record.py's format: time, label, then the 16 numbers."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(label_rows)), label_rows)
    df = pd.DataFrame(rng.normal(size=(len(labels), len(FEATURES))) + labels[:, None], columns=FEATURES)
    df.insert(0, "label", labels)
    df.insert(0, "time", np.arange(len(labels)) * 2.0)
    df.to_csv(folder / name, index=False)


def test_fan_groups_are_days(tmp_path):
    for i, day in enumerate(["20270110", "20270110", "20270111", "20270112"]):
        write_recording(tmp_path, f"rec_{day}_1{i}0000.csv", [10, 10, 10], seed=i)
    df = datasets.Fan(str(tmp_path / "rec_*.csv"), "day").load()
    assert df["group"].nunique() == 3
    assert df.groupby("day")["group"].nunique().eq(1).all()     # a day never splits
    assert df["id"].is_unique and len(df) == 120


def test_fan_can_group_by_file(tmp_path):
    for i in range(3):
        write_recording(tmp_path, f"sim_fan{i}.csv", [5, 5], seed=i)
    df = datasets.Fan(str(tmp_path / "*.csv"), "file").load()
    assert df["group"].nunique() == 3


def test_fan_needs_three_days(tmp_path):
    write_recording(tmp_path, "rec_20270110_100000.csv", [5, 5])
    write_recording(tmp_path, "rec_20270111_100000.csv", [5, 5])
    with pytest.raises(SystemExit, match="at least 3"):
        datasets.Fan(str(tmp_path / "rec_*.csv"), "day").load()


def test_fan_file_without_a_date_is_refused(tmp_path):
    write_recording(tmp_path, "my_recording.csv", [5, 5])
    with pytest.raises(SystemExit, match="no date"):
        datasets.Fan(str(tmp_path / "*.csv"), "day").load()


def test_fan_file_with_missing_numbers_is_refused(tmp_path):
    pd.DataFrame({"time": [0], "label": [0], "sd_x": [0.1]}).to_csv(tmp_path / "rec_20270110_100000.csv", index=False)
    with pytest.raises(SystemExit, match="missing columns"):
        datasets.Fan(str(tmp_path / "rec_*.csv"), "day").load()


# ---------- the whole Phase 4 run on a small fan dataset ----------

def test_phase4_runs_end_to_end_on_fan_data(tmp_path):
    for i, day in enumerate(["20270110", "20270111", "20270112"]):
        write_recording(tmp_path, f"rec_{day}_100000.csv", [20] * 5, seed=i)
    ds = datasets.Fan(str(tmp_path / "rec_*.csv"), "day")
    run = L.run_once(ds.load(), "group", 1500.0, seed=0)
    s = run["scores"]
    assert set(s.index) == {"V1", "V2", "V2MIC", "NOMIC", "V3", "V4"}
    assert (s["windows"] == 300).all()
    # every window was tested exactly once per version
    r = run["results"]
    assert r.groupby("version")["id"].apply(lambda x: x.is_unique and len(x) == 300).all()


def test_phase2_tests_each_window_once_in_its_own_group(tmp_path):
    for i, day in enumerate(["20270110", "20270111", "20270112"]):
        write_recording(tmp_path, f"rec_{day}_100000.csv", [10] * 5, seed=i)
    df = datasets.Fan(str(tmp_path / "rec_*.csv"), "day").load()
    r = C.run_folds(df, "group")
    assert r["id"].is_unique and len(r) == len(df)
    assert (r.set_index("id")["test_group"] == df.set_index("id")["group"]).all()
