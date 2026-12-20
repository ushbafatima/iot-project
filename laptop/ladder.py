"""The help ladder, shared by train.py and sim_device.py.
The firmware does the same thing in C (runWindow in fan_monitor.ino).

A window climbs: 1 vibration (tree 1) -> 2 mic, 0.25 s (tree 2) -> 3 laptop (Random Forest).

  v1  vibration only, never climbs
  v2  every window's 12 vibration numbers go to the laptop (rf12)
  v3  vibration, then the laptop (12 numbers, rf12) if tree 1 conf < t. No mic
  v4  full ladder: tree 1; if conf1 < t -> mic + tree 2; if conf2 < u -> laptop (16 numbers, rf16)
  v5  same as v4, with the 2 LEARNED numbers t and u (thresholds.h / models/thresholds.json)

t is rule 1 ("when is it worth listening?"), u is rule 2 ("when is it worth asking the laptop?").
"""
import json
import os

import numpy as np

VERSIONS = (1, 2, 3, 4, 5)
FIXED_T = 0.80
FIXED_U = 0.80
THRESHOLDS_JSON = "models/thresholds.json"


def laptop_n(version):
    """How many numbers an offload sends: 12 (v2, v3, rf12) or 16 (v4, v5, rf16)."""
    return 12 if version in (2, 3) else 16


def rules(version, t, u, learned):
    """The (t, u) a version uses: v5 the learned pair, v3 and v4 the fixed ones it was given."""
    return (learned["t"], learned["u"]) if version == 5 else (t, u)


def load_learned(path=THRESHOLDS_JSON):
    """The learned t and u from train.py or ml/. Falls back to the fixed 0.80 / 0.80."""
    if os.path.exists(path):
        with open(path) as fh:
            d = json.load(fh)
        return {"t": float(d["t"]), "u": float(d["u"])}
    return {"t": FIXED_T, "u": FIXED_U}


def route(version, conf1, conf2, t, u):
    """Where each window goes. Works on single numbers or arrays.

    Returns (mic, laptop) as bool arrays. conf2 only matters where mic is True,
    so a caller can pass nan first, and tree 2's confidence once the mic was used.
    """
    conf1 = np.atleast_1d(np.asarray(conf1, dtype=float))
    conf2 = np.broadcast_to(np.atleast_1d(np.asarray(conf2, dtype=float)), conf1.shape)
    no = np.zeros(conf1.shape, dtype=bool)
    if version == 1:
        return no, no.copy()
    if version == 2:
        return no, ~no
    if version == 3:
        return no, conf1 < t
    mic = conf1 < t
    return mic, mic & (conf2 < u)


def step_of(mic, laptop):
    """1 vibration, 2 mic, 3 laptop."""
    return np.where(laptop, 3, np.where(mic, 2, 1))


def tree_out(model, x):
    """Returns (class, confidence) for one window."""
    p = model.predict_proba(np.asarray(x).reshape(1, -1))[0]
    k = int(p.argmax())
    return int(model.classes_[k]), float(p[k])


def tree_out_batch(model, X):
    P = model.predict_proba(X)
    return model.classes_[P.argmax(1)], P.max(1)
