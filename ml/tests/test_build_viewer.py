"""build_viewer.py: each log row is matched to the window the simulator really played."""
import numpy as np
import pandas as pd
import pytest

import build_viewer as B


class FakeWindows:
    """Just what play_order needs: labels, groups and names, like replay_data.Windows."""
    def __init__(self):
        self.names = ["normal", "imbalance"]
        self.label = np.array([0, 1, 0, 1, 1, 0, 0])
        self.group = np.array([4, 4, 0, 4, 4, 4, 4])

    def indices(self, groups):
        return np.flatnonzero(np.isin(self.group, list(groups)))


def test_play_order_walks_each_fault_in_file_order():
    # group 4: normal windows 0, 5, 6; imbalance windows 1, 3, 4
    order = B.play_order(FakeWindows(), 4, [(0, 2), (1, 2), (0, 1)])
    assert order.tolist() == [0, 5, 1, 3, 6]


def test_play_order_wraps_like_the_simulator():
    order = B.play_order(FakeWindows(), 4, [(1, 4)])
    assert order.tolist() == [1, 3, 4, 1]


def test_parse_plan():
    assert B.parse_plan("normal:15, imbalance:40", ["normal", "imbalance"]) == [(0, 15), (1, 40)]


def outs(n):
    return {"t1c": np.full(n, 0.9), "t1k": np.zeros(n, int), "l12k": np.ones(n, int), "l16k": np.ones(n, int)}


def log(step, cls, conf, fail=None):
    n = len(step)
    return pd.DataFrame({"step": step, "cls": cls, "conf": conf, "fail": fail or [0] * n, "truth": [0] * n})


def test_check_match_accepts_a_matching_log():
    B.check_match("x", 5, log([1, 3], [0, 1], [0.9, 0.7]), np.array([0, 0]), outs(2))


@pytest.mark.parametrize("bad", [
    log([1, 3], [0, 1], [0.5, 0.7]),        # tree 1 confidence differs
    log([1, 3], [0, 0], [0.9, 0.7]),        # laptop answer differs
    log([1], [0], [0.9]),                   # one row missing
])
def test_check_match_refuses_a_mismatch(bad):
    with pytest.raises(SystemExit):
        B.check_match("x", 5, bad, np.array([0, 0]), outs(2))
