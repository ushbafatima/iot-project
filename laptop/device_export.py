"""Writes trained models and learned rules for the board. Importable: nothing runs on import.

The ONE exporter: used by train.py (quick check) and by ml/ (the report's code), so both
write exactly the same kind of files:

  model_step1.h          static int model1_predict(const float *x, float *conf)   tree 1, 12 vibration numbers
  model_step2.h          static int model2_predict(const float *x, float *conf)   tree 2, all 16 numbers
  thresholds.h           #define LEARNED_T / LEARNED_U                            the 2 learned rules for v5
  models/thresholds.json {"t": .., "u": ..}                                       the same 2 rules, for sim_device.py

The function names are the ones fan_monitor.ino calls, so new files are a drop-in: copy them
into firmware/fan_monitor/, no firmware change.

The chip's models are boosted trees (model_settings.py: sklearn HistGradientBoostingClassifier),
trained on the features in the order of common.py (FEATURES: tree 1 on the first 12, tree 2 on
all 16). How the chip computes the answer (the same as sklearn's predict_proba):
    raw[c] = base[c] + the leaf value of every tree that belongs to class c
    probabilities = softmax(raw)   (2 classes: one tree per round and a sigmoid)
Every tree is stored as flat arrays in flash (feature, threshold or leaf value, left, right):
10 bytes per node, about 13 KB per model, and one decision walks about 270 comparisons.

tables() builds the arrays, predict_tables() runs the exact C loop in Python (float32, as on
the chip) so the tests can check it against sklearn, write_header() writes the C file,
read_header() reads the numbers back.
"""
import json
import os
import re
from pathlib import Path

import numpy as np

LAPTOP_DIR = os.path.dirname(os.path.abspath(__file__))
FIRMWARE_DIR = os.path.normpath(os.path.join(LAPTOP_DIR, "..", "firmware", "fan_monitor"))
MODELS_DIR = os.path.join(LAPTOP_DIR, "models")


def tables(clf) -> dict:
    """The model as flat arrays: one entry per node of every tree, trees in sklearn's order
    (round by round, class by class)."""
    if not hasattr(clf, "_predictors"):
        raise TypeError(f"Expected boosted trees (model_settings.tree1 / tree2), got {type(clf).__name__}.")
    feat, thr, left, right, roots, tree_class = [], [], [], [], [], []
    per_round = len(clf._predictors[0])
    for rnd in clf._predictors:
        for c, pred in enumerate(rnd):
            start = len(feat)
            roots.append(start)
            tree_class.append(c)
            for n in pred.nodes:
                if n["is_leaf"]:
                    feat.append(-1)
                    thr.append(float(n["value"]))
                    left.append(-1)
                    right.append(-1)
                else:
                    feat.append(int(n["feature_idx"]))
                    thr.append(float(n["num_threshold"]))
                    left.append(start + int(n["left"]))
                    right.append(start + int(n["right"]))
    return {"feat": np.array(feat, dtype=np.int16), "thr": np.array(thr, dtype=np.float32),
            "left": np.array(left, dtype=np.int16), "right": np.array(right, dtype=np.int16),
            "roots": np.array(roots, dtype=np.int16), "tree_class": np.array(tree_class, dtype=np.int16),
            "base": np.asarray(clf._baseline_prediction, dtype=np.float32).ravel(),
            "per_round": per_round, "classes": np.asarray(clf.classes_, dtype=int),
            "n_features": int(clf.n_features_in_)}


def flash_bytes(t: dict) -> int:
    """Bytes the arrays take in flash: 10 per node (int16 feature, float threshold, two int16
    children), 4 per tree (int16 root and class), and 8 per class (float base, int class)."""
    return 10 * len(t["feat"]) + 4 * len(t["roots"]) + 8 * len(t["base"])


def predict_tables(t: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The C loop, in Python, with float32 like the chip. Returns (class, confidence)."""
    X = np.asarray(X, dtype=np.float32)
    out_cls, out_conf = np.empty(len(X), dtype=int), np.empty(len(X), dtype=np.float32)
    for i, x in enumerate(X):
        raw = t["base"].copy()
        for root, c in zip(t["roots"], t["tree_class"]):
            n = int(root)
            while t["feat"][n] >= 0:
                n = int(t["left"][n]) if x[t["feat"][n]] <= t["thr"][n] else int(t["right"][n])
            raw[c] += t["thr"][n]
        if t["per_round"] == 1:                      # 2 classes: sigmoid of one score
            p1 = np.float32(1.0) / (np.float32(1.0) + np.exp(-raw[0]))
            p = np.array([1 - p1, p1], dtype=np.float32)
        else:
            e = np.exp(raw - raw.max())
            p = e / e.sum()
        k = int(np.argmax(p))
        out_cls[i], out_conf[i] = t["classes"][k], p[k]
    return out_cls, out_conf


def _c_array(ctype, name, values, fmt):
    body = ", ".join(fmt(v) for v in values)
    return f"static const {ctype} {name}[{len(values)}] = {{{body}}};"


def write_header(clf, path, fn_name: str, ready_macro: str, prefix: str, note: str = "") -> dict:
    """Writes the C header for one chip model. prefix keeps the arrays of model 1 and
    model 2 apart (both headers go into the same sketch). Returns the tables."""
    t = tables(clf)
    nc = len(t["classes"])
    f32 = lambda v: f"{float(v):.9e}f"           # always a valid C float, e.g. 0.000000000e+00f  # noqa: E731
    i = lambda v: str(int(v))                                              # noqa: E731
    p = prefix
    if t["per_round"] == 1:
        to_prob = ("  float p1 = 1.0f / (1.0f + expf(-raw[0]));\n"
                   "  float p[2] = {1.0f - p1, p1};\n")
    else:
        to_prob = (f"  float top = raw[0];\n"
                   f"  for (int c = 1; c < {nc}; c++) if (raw[c] > top) top = raw[c];\n"
                   f"  float p[{nc}], sum = 0.0f;\n"
                   f"  for (int c = 0; c < {nc}; c++) {{ p[c] = expf(raw[c] - top); sum += p[c]; }}\n"
                   f"  for (int c = 0; c < {nc}; c++) p[c] /= sum;\n")
    text = f"""#pragma once
// Boosted trees for the chip: {len(t['roots'])} trees, {len(t['feat'])} nodes, {t['n_features']} numbers in, about {flash_bytes(t):,} bytes of flash.
// Made by laptop/device_export.py (train.py or ml/run_all.py). Do not edit by hand.{(' ' + note) if note else ''}
#include <math.h>
#include <stdint.h>
#define {ready_macro} 1

{_c_array('int16_t', p + '_feat', t['feat'], i)}   // -1 = leaf
{_c_array('float', p + '_thr', t['thr'], f32)}   // threshold, or the leaf's value
{_c_array('int16_t', p + '_left', t['left'], i)}
{_c_array('int16_t', p + '_right', t['right'], i)}
{_c_array('int16_t', p + '_root', t['roots'], i)}
{_c_array('int16_t', p + '_tree_class', t['tree_class'], i)}
{_c_array('float', p + '_base', t['base'], f32)}
{_c_array('int', p + '_classes', t['classes'], i)}

static int {fn_name}(const float *x, float *conf) {{
  float raw[{len(t['base'])}];
  for (int c = 0; c < {len(t['base'])}; c++) raw[c] = {p}_base[c];
  for (int k = 0; k < {len(t['roots'])}; k++) {{
    int n = {p}_root[k];
    while ({p}_feat[n] >= 0) n = (x[{p}_feat[n]] <= {p}_thr[n]) ? {p}_left[n] : {p}_right[n];
    raw[{p}_tree_class[k]] += {p}_thr[n];
  }}
{to_prob}  int best = 0;
  for (int c = 1; c < {nc}; c++) if (p[c] > p[best]) best = c;
  *conf = p[best];
  return {p}_classes[best];
}}
"""
    Path(path).write_text(text)
    return t


def read_header(path, prefix: str) -> dict:
    """The arrays as written in a header (to check the file holds exactly the model)."""
    text = Path(path).read_text()
    out = {}
    for name in ("feat", "thr", "left", "right", "root", "tree_class", "base", "classes"):
        m = re.search(rf"{prefix}_{name}\[\d+\] = \{{([^}}]*)\}}", text)
        vals = [v.strip().rstrip("f") for v in m.group(1).split(",")]
        out[name] = np.array(vals, dtype=np.float32 if name in ("thr", "base") else np.int64)
    return out


def write_thresholds(t, u, path, note=""):
    """Writes thresholds.h with the 2 learned rules for v5 (LEARNED_T, LEARNED_U)."""
    with open(path, "w") as fh:
        fh.write(f"""#pragma once
// The 2 learned rules for version 5. Made by laptop/device_export.py (train.py or ml/run_all.py).
// Do not edit by hand.{(' ' + note) if note else ''}
#define LEARNED_T {float(t):.2f}f   // rule 1: listen (mic) if tree 1 confidence < LEARNED_T
#define LEARNED_U {float(u):.2f}f   // rule 2: ask the laptop if tree 2 confidence < LEARNED_U
""")


def write_thresholds_json(t, u, path):
    """Writes models/thresholds.json, which sim_device.py reads for v5."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"t": float(t), "u": float(u)}, fh)


def export_device(tree1, tree2, t, u, firmware_dir=FIRMWARE_DIR, models_dir=MODELS_DIR, note=""):
    """Writes model_step1.h, model_step2.h, thresholds.h (firmware_dir, default: the sketch
    folder) and thresholds.json (models_dir)."""
    os.makedirs(firmware_dir, exist_ok=True)
    write_header(tree1, os.path.join(firmware_dir, "model_step1.h"), "model1_predict", "MODEL1_READY", "m1", note)
    write_header(tree2, os.path.join(firmware_dir, "model_step2.h"), "model2_predict", "MODEL2_READY", "m2", note)
    write_thresholds(t, u, os.path.join(firmware_dir, "thresholds.h"), note)
    write_thresholds_json(t, u, os.path.join(models_dir, "thresholds.json"))
