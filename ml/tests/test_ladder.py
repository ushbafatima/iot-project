"""run_ladder.py and learn_policy.py: windows go down the right path and cost the right energy."""
import numpy as np
import pandas as pd

import learn_policy as L
import run_ladder as R


def predictions():
    """4 windows with chosen confidences. Labels: tree1 says 0, tree2 says 1, rf16 says 2, rf12 says 3."""
    return pd.DataFrame({
        "id": [0, 1, 2, 3], "label": [0, 1, 2, 3], "group": 0,
        "tree1": 0, "tree1_conf": [0.95, 0.50, 0.50, 0.81],
        "tree2": 1, "tree2_conf": [0.10, 0.90, 0.30, 0.10],
        "rf16": 2, "rf12": 3,
    })


def test_every_version_takes_the_right_path_and_energy():
    r = R.versions(predictions(), 0.80).set_index(["version", "id"])
    # V1: always tree 1, step 1
    assert (r.loc["V1", "step"] == 1).all() and (r.loc["V1", "mJ"] == R.E_VIB).all()
    # V2: always the laptop without the mic (rf12)
    assert (r.loc["V2", "pred"] == 3).all() and (r.loc["V2", "mJ"] == R.E_VIB_LAPTOP).all()
    # V2MIC: always listen and send (rf16)
    assert (r.loc["V2MIC", "pred"] == 2).all() and (r.loc["V2MIC", "mJ"] == R.E_ALL).all()
    # No-mic: sure (0.95, 0.81) -> tree 1; unsure (0.50) -> rf12
    nomic = r.loc["NOMIC"]
    assert list(nomic["step"]) == [1, 3, 3, 1]
    assert list(nomic["pred"]) == [0, 3, 3, 0]
    # V3: window 1 is unsure, tree 2 is sure -> stops at the mic; window 2: both unsure -> laptop
    v3 = r.loc["V3"]
    assert list(v3["step"]) == [1, 2, 3, 1]
    assert list(v3["pred"]) == [0, 1, 2, 0]
    assert list(v3["mJ"]) == [R.E_VIB, R.E_MIC, R.E_ALL, R.E_VIB]


def test_energy_paths_are_ordered():
    assert R.E_VIB < R.E_MIC < R.E_ALL
    assert R.E_VIB < R.E_VIB_LAPTOP < R.E_ALL


def slow_best_cutoffs(pw1, pw2, r1, r2, r3, lam):
    """laptop/train.py's original double loop, kept here as the reference."""
    best = None
    for a in L.GRID:
        for b in L.GRID:
            c1, c2 = pw1 > a, pw2 > b
            step = np.where(~c1, 1, np.where(~c2, 2, 3))
            right = np.where(step == 1, r1, np.where(step == 2, r2, r3))
            energy = np.where(step == 1, R.E_VIB, np.where(step == 2, R.E_MIC, R.E_ALL))
            cost = energy.mean() + lam * (1 - right.mean())
            if best is None or cost < best[0]:
                best = (cost, a, b)
    return best[1], best[2]


def test_fast_cutoff_search_matches_train_py():
    rng = np.random.default_rng(1)
    for _ in range(3):
        n = 300
        pw1, pw2 = rng.random(n), rng.random(n)
        r1, r2, r3 = (rng.random(n) < q for q in (0.7, 0.8, 0.95))
        for lam in (0, 500, 1500, 20000):
            assert L.best_cutoffs(pw1, pw2, r1, r2, r3, lam) == slow_best_cutoffs(pw1, pw2, r1, r2, r3, lam)
