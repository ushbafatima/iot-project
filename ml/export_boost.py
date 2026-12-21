"""Writes a boosted-trees chip model (sklearn HistGradientBoostingClassifier) as a C header
with the SAME function the firmware already calls, so it is a drop-in for model_step1.h /
model_step2.h:

    static int model1_predict(const float *x, float *conf)   returns the class, conf = its probability

How the chip computes it (the same as sklearn's predict_proba):
    raw[c] = base[c] + the leaf value of every tree that belongs to class c
    probabilities = softmax(raw)  (2 classes: one tree per round and a sigmoid)
Every tree is stored as flat arrays in flash (feature, threshold or leaf value, left, right):
a 30-round, depth-3 model is about 15 KB, and one decision walks about 270 comparisons
(microseconds on the ESP32-S3).

tables() builds the arrays, predict_tables() runs the exact C loop in Python (float32, as
on the chip) so tests can check it against sklearn, write_header() writes the C file,
read_header() reads the numbers back.
"""
import re
from pathlib import Path

import numpy as np

import paths  # noqa: F401  (sets up access to laptop/)
from device_export import write_thresholds, write_thresholds_json


def tables(clf) -> dict:
    """The model as flat arrays: one entry per node of every tree, trees in sklearn's order
    (round by round, class by class)."""
    feat, thr, left, right, roots, tree_class = [], [], [], [], [], []
    per_round = len(clf._predictors[0])
    for rnd in clf._predictors:
        for c, pred in enumerate(rnd):
            nodes, start = pred.nodes, len(feat)
            roots.append(start)
            tree_class.append(c)
            for n in nodes:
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
// Boosted trees for the chip: {len(t['roots'])} trees, {len(t['feat'])} nodes, {t['n_features']} numbers in.
// Made by ml/export_boost.py. Do not edit by hand.{(' ' + note) if note else ''}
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


def export_device(tree1, tree2, t, u, firmware_dir, models_dir, note=""):
    """The same files as laptop/device_export.py's export_device, for boosted chip models:
    model_step1.h, model_step2.h, thresholds.h (firmware_dir) and thresholds.json (models_dir)."""
    firmware_dir, models_dir = Path(firmware_dir), Path(models_dir)
    firmware_dir.mkdir(parents=True, exist_ok=True)
    write_header(tree1, firmware_dir / "model_step1.h", "model1_predict", "MODEL1_READY", "m1", note)
    write_header(tree2, firmware_dir / "model_step2.h", "model2_predict", "MODEL2_READY", "m2", note)
    write_thresholds(t, u, str(firmware_dir / "thresholds.h"), note)
    write_thresholds_json(t, u, str(models_dir / "thresholds.json"))
