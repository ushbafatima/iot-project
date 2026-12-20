"""Writes trained models and learned rules for the device. Importable: nothing runs on import.

Used by train.py (quick check) and by ml/ (the report's Phase 1-4 code), so both write
exactly the same files:

  model_step1.h          int model1_predict(const float *x, float *conf)   tree 1, 12 vibration numbers
  model_step2.h          int model2_predict(const float *x, float *conf)   tree 2, all 16 numbers
  thresholds.h           #define LEARNED_T / LEARNED_U                     the 2 learned rules for v5
  models/thresholds.json {"t": .., "u": ..}                                the same 2 rules, for sim_device.py

HOW ml/ USES IT (ml/ and laptop/ are next to each other in the repo):
  import os, sys
  sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "laptop"))
  from device_export import export_device
  export_device(tree1, tree2, t, u)          # default folders: the sketch folder and laptop/models

The trees must be sklearn DecisionTreeClassifier, trained on the features in the order of
laptop/common.py (FEATURES: tree 1 on the first 12, tree 2 on all 16), with labels 0..4 as in LABELS.
"""
import json
import os

import numpy as np

LAPTOP_DIR = os.path.dirname(os.path.abspath(__file__))
FIRMWARE_DIR = os.path.normpath(os.path.join(LAPTOP_DIR, "..", "firmware", "fan_monitor"))
MODELS_DIR = os.path.join(LAPTOP_DIR, "models")


def cfloat(v):
    return f"{float(v):.8e}f"


def export_tree(clf, path, fn_name, ready_macro):
    """Writes one sklearn decision tree as a C function: int fn_name(const float *x, float *conf)."""
    t = clf.tree_
    lines = []

    def rec(node, depth):
        sp = "  " * depth
        if t.children_left[node] == -1:
            v = t.value[node][0]
            p = v / v.sum()
            k = int(np.argmax(p))
            lines.append(f"{sp}*conf = {p[k]:.4f}f; return {int(clf.classes_[k])};")
        else:
            lines.append(f"{sp}if (x[{t.feature[node]}] <= {cfloat(t.threshold[node])}) {{")
            rec(t.children_left[node], depth + 1)
            lines.append(f"{sp}}} else {{")
            rec(t.children_right[node], depth + 1)
            lines.append(f"{sp}}}")

    rec(0, 1)
    with open(path, "w") as fh:
        fh.write(f"#pragma once\n// Made by train.py or ml/ (laptop/device_export.py). Do not edit by hand.\n"
                 f"#define {ready_macro} 1\n"
                 f"static int {fn_name}(const float *x, float *conf) {{\n" + "\n".join(lines) + "\n}\n")


def write_thresholds(t, u, path, note=""):
    """Writes thresholds.h with the 2 learned rules for v5 (LEARNED_T, LEARNED_U)."""
    with open(path, "w") as fh:
        fh.write(f"""#pragma once
// The 2 learned rules for version 5. Written by train.py (quick check) or by the ml/ code.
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
    """Writes model_step1.h, model_step2.h, thresholds.h (sketch folder) and thresholds.json (models)."""
    export_tree(tree1, os.path.join(firmware_dir, "model_step1.h"), "model1_predict", "MODEL1_READY")
    export_tree(tree2, os.path.join(firmware_dir, "model_step2.h"), "model2_predict", "MODEL2_READY")
    write_thresholds(t, u, os.path.join(firmware_dir, "thresholds.h"), note)
    write_thresholds_json(t, u, os.path.join(models_dir, "thresholds.json"))
