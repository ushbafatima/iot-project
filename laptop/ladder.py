"""The help ladder and the learned offload policy, shared by train.py and sim_device.py.
The firmware does the same thing in C (fan_monitor.ino + policy.h).

A window climbs: 1 vibration (tree 1) -> 2 mic (tree 2) -> 3 laptop (Random Forest).

How the edge decides whether to climb:
  v3 "fixed rule":     climb if the tree's confidence is below a fixed threshold (e.g. 0.80).
  v4 "learned policy": a tiny model (a "gate") looks at the tree's answer and a few cheap
                        numbers and estimates the chance that the answer is WRONG.
                        Climb only if that chance is above a cutoff learned in training,
                        where the cutoff balances energy against mistakes.
"""
import numpy as np

# What each gate looks at (all available on the edge for free at that point)
#   gate 1: tree 1 confidence, its margin over the 2nd best, overall shake strength, peak, roughness
#   gate 2: tree 2 confidence, its margin, tree 1 confidence, mic loudness, mic peak to peak
GATE1_FEATS = [9, 10, 11]
GATE2_FEATS = [12, 13]


def tree_out(model, x):
    """Returns (class, confidence, margin) for one window."""
    p = model.predict_proba(np.asarray(x).reshape(1, -1))[0]
    order = np.argsort(p)[::-1]
    top = p[order[0]]
    second = p[order[1]] if len(p) > 1 else 0.0
    return int(model.classes_[order[0]]), float(top), float(top - second)


def tree_out_batch(model, X):
    P = model.predict_proba(X)
    s = np.sort(P, axis=1)[:, ::-1]
    cls = model.classes_[P.argmax(1)]
    second = s[:, 1] if P.shape[1] > 1 else np.zeros(len(P))
    return cls, s[:, 0], s[:, 0] - second


def gate1_inputs(conf1, margin1, f):
    f = np.atleast_2d(f)
    return np.column_stack([np.atleast_1d(conf1), np.atleast_1d(margin1), f[:, GATE1_FEATS]])


def gate2_inputs(conf2, margin2, conf1, f):
    f = np.atleast_2d(f)
    return np.column_stack([np.atleast_1d(conf2), np.atleast_1d(margin2), np.atleast_1d(conf1), f[:, GATE2_FEATS]])


def p_wrong(gate, inputs):
    """gate = (weights, bias), already in raw units, so the C code is one dot product."""
    w, b = gate
    z = np.atleast_2d(inputs) @ np.asarray(w) + b
    return 1.0 / (1.0 + np.exp(-z))
