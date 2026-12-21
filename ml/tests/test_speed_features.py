"""speed_features.py and the model study's setups: the numbers mean what they say."""
import numpy as np
import pandas as pd
import pytest

import models
import speed_features as F
from common import ACC_FEATURES, FEATURES

T = np.arange(1000) / 1000


def window(parts, axis=0, noise=0.0, seed=0):
    """int16 (1000, 3) raw counts: sum of (amplitude g, frequency Hz) sines on one axis."""
    x = sum(a * np.sin(2 * np.pi * f * T) for a, f in parts)
    x = x + np.random.default_rng(seed).normal(0, noise, len(T))
    acc = np.zeros((len(T), 3))
    acc[:, axis] = x
    return np.round(acc * 8192).astype(np.int16)


def test_a_known_sine_gives_its_speed_and_strength():
    spd, amp1, amp2, ratio, harm = F.window_features(window([(0.5, 23.4), (0.1, 46.8)]))
    assert spd == pytest.approx(23.4, abs=0.5)
    assert amp1 == pytest.approx(0.5, rel=0.05)
    assert amp2 == pytest.approx(0.1, rel=0.05)
    assert ratio == pytest.approx(0.2, rel=0.05)
    assert harm > 0.95                       # nearly all power sits in the peaks


def test_a_strong_2x_peak_does_not_fool_the_speed():
    # misalignment-like: 2x stronger than 1x, but 3x present -> the speed is still 1x
    spd = F.window_features(window([(0.1, 20.0), (0.3, 40.0), (0.08, 60.0)]))[0]
    assert spd == pytest.approx(20.0, abs=0.5)


def test_any_axis_counts_and_noise_lowers_the_peak_share():
    clean = F.window_features(window([(0.4, 30.0)], axis=2))
    noisy = F.window_features(window([(0.4, 30.0)], axis=2, noise=0.3))
    assert clean[0] == pytest.approx(30.0, abs=0.5)
    assert noisy[4] < clean[4]


def test_check_speed_counts_right_and_doubled_estimates():
    feats = pd.DataFrame({"id": [0, 1, 2, 3], "spd_hz": [20.0, 30.4, 50.0, 7.0]})
    index = pd.DataFrame({"id": [0, 1, 2, 3], "speed_hz": [20.5, 30.0, 25.0, 30.0]})
    c = F.check_speed(feats, index)
    assert c["within_tol"] == 0.5 and c["double"] == 0.25 and c["half"] == 0


def test_the_default_setup_is_todays_ladder():
    m = models.ladder_models(0)
    assert m["tree1"][1] == ACC_FEATURES and m["tree2"][1] == FEATURES
    assert m["rf16"][1] == FEATURES and m["rf12"][1] == ACC_FEATURES
    assert m["tree1"][0].get_params() == models.tree1(0).get_params()


def test_extra_numbers_go_to_every_model():
    s = models.Setup(name="x", extra=("ratio21", "harm"))
    m = models.ladder_models(0, setup=s)
    for name in ("tree1", "tree2", "rf16", "rf12"):
        assert m[name][1][-2:] == ["ratio21", "harm"]
