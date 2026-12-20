"""run_ladder.py and learn_policy.py: windows go down the right path (Danish's ladder.route),
cost the right energy, and t and u are learned exactly as laptop/train.py learns them."""
import numpy as np
import pandas as pd

import learn_policy as L
import run_ladder as R
from ladder import route


def predictions():
    """4 windows with chosen confidences. Labels: tree1 says 0, tree2 says 1, rf16 says 2, rf12 says 3."""
    return pd.DataFrame({
        "id": [0, 1, 2, 3], "label": [0, 1, 2, 3], "group": 0,
        "tree1": 0, "tree1_conf": [0.95, 0.50, 0.50, 0.81],
        "tree2": 1, "tree2_conf": [0.10, 0.90, 0.30, 0.10],
        "rf16": 2, "rf12": 3,
    })


def test_every_version_takes_the_right_path_and_energy():
    r = R.versions(predictions(), t=0.80, u=0.80).set_index(["version", "id"])
    # V1: always tree 1, step 1
    assert (r.loc["V1", "step"] == 1).all() and (r.loc["V1", "mJ"] == R.E_VIB).all()
    # V2: always the laptop without the mic (rf12)
    assert (r.loc["V2", "pred"] == 3).all() and (r.loc["V2", "mJ"] == R.E_VIB_LAPTOP).all()
    # V2MIC: always listen and send (rf16)
    assert (r.loc["V2MIC", "pred"] == 2).all() and (r.loc["V2MIC", "mJ"] == R.E_ALL).all()
    # V3 (no mic): sure (0.95, 0.81) -> tree 1; unsure (0.50) -> rf12
    v3 = r.loc["V3"]
    assert list(v3["step"]) == [1, 3, 3, 1]
    assert list(v3["pred"]) == [0, 3, 3, 0]
    assert list(v3["mJ"]) == [R.E_VIB, R.E_VIB_LAPTOP, R.E_VIB_LAPTOP, R.E_VIB]
    # V4: window 1 is unsure, tree 2 is sure -> stops at the mic; window 2: both unsure -> rf16
    v4 = r.loc["V4"]
    assert list(v4["step"]) == [1, 2, 3, 1]
    assert list(v4["pred"]) == [0, 1, 2, 0]
    assert list(v4["mJ"]) == [R.E_VIB, R.E_MIC, R.E_ALL, R.E_VIB]


def test_run_version_follows_ladder_route_on_random_windows():
    """For every version and many t, u: the step matches Danish's route() exactly."""
    rng = np.random.default_rng(0)
    n = 200
    p = pd.DataFrame({"id": np.arange(n), "label": rng.integers(0, 3, n), "group": 0,
                      "tree1": 0, "tree1_conf": rng.random(n), "tree2": 1, "tree2_conf": rng.random(n),
                      "rf16": 2, "rf12": 3})
    for version in (1, 2, 3, 4, 5):
        for t, u in ((0.0, 0.0), (0.5, 0.7), (0.8, 0.8), (1.0, 0.3), (1.0, 1.0)):
            r = R.run_version(p, version, t, u)
            mic, lap = route(version, p["tree1_conf"].to_numpy(), p["tree2_conf"].to_numpy(), t, u)
            want = np.where(lap, 3, np.where(mic, 2, 1))
            assert (r["step"].to_numpy() == want).all(), (version, t, u)
            want_mj = np.where(lap, np.where(mic, R.E_ALL, R.E_VIB_LAPTOP), np.where(mic, R.E_MIC, R.E_VIB))
            assert np.allclose(r["mJ"].to_numpy(), want_mj)


def test_energy_paths_are_ordered():
    assert R.E_VIB < R.E_MIC < R.E_ALL
    assert R.E_VIB < R.E_VIB_LAPTOP < R.E_ALL


def slow_learn_tu(p, lam):
    """laptop/train.py's double loop over t and u, kept here as the reference."""
    y = p["label"].to_numpy()
    best, best_t, best_u = None, None, None
    for t in L.GRID:
        for u in L.GRID:
            mic, lap = route(5, p["tree1_conf"].to_numpy(), p["tree2_conf"].to_numpy(), t, u)
            pred = np.where(lap, p["rf16"], np.where(mic, p["tree2"], p["tree1"]))
            energy = np.where(lap, np.where(mic, R.E_ALL, R.E_VIB_LAPTOP), np.where(mic, R.E_MIC, R.E_VIB))
            cost = energy.mean() + lam * (pred != y).mean()
            if best is None or cost < best - 1e-9:
                best, best_t, best_u = cost, t, u
    return float(best_t), float(best_u)


def test_fast_t_u_search_matches_train_py():
    rng = np.random.default_rng(1)
    for _ in range(2):
        n = 300
        y = rng.integers(0, 3, n)
        right = lambda q: np.where(rng.random(n) < q, y, (y + 1) % 3)   # noqa: E731
        p = pd.DataFrame({"label": y, "tree1": right(0.7), "tree2": right(0.8), "rf16": right(0.95),
                          "tree1_conf": rng.random(n).round(3), "tree2_conf": rng.random(n).round(3)})
        for lam in (0, 500, 1500, 20000):
            assert L.learn_tu(p, lam) == slow_learn_tu(p, lam), lam
