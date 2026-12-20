"""Trains the two small trees (for the S3) and two Random Forests (for the laptop).

Run:  python train.py
It reads every CSV in data/, tests on the last 25% of each recording,
prints the results, then writes:
  ../firmware/fan_monitor/model_step1.h   tree 1, vibration only
  ../firmware/fan_monitor/model_step2.h   tree 2, vibration + sound
  models/rf12.joblib  models/rf16.joblib  Random Forests for fog_server.py
After this, upload the sketch again so the S3 gets the new trees.
"""
import glob
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier

from common import ACC_FEATURES, FEATURES, FIRMWARE_DIR, LABELS

THRESHOLD = 0.80

files = sorted(glob.glob("data/*.csv"))
if not files:
    raise SystemExit("No recordings in data/. Run record.py first.")
df = pd.concat([pd.read_csv(p).assign(file=p) for p in files], ignore_index=True)
df = df.dropna()
print(f"{len(df)} windows from {len(files)} file(s)")
print(df["label"].map(lambda i: LABELS[i]).value_counts().to_string(), "\n")

# Split by time: the last 25% of each fault in each file is the test set,
# so test windows were never next to a training window.
df["pos"] = df.groupby(["file", "label"]).cumcount()
df["n"] = df.groupby(["file", "label"])["label"].transform("size")
test_mask = df["pos"] >= df["n"] * 0.75
train, test = df[~test_mask], df[test_mask]

def make_models():
    return {
        "tree1": (DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, random_state=0), ACC_FEATURES),
        "tree2": (DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, random_state=0), FEATURES),
        "rf12": (RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=0), ACC_FEATURES),
        "rf16": (RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=0), FEATURES),
    }

models = make_models()
ytr, yte = train["label"].values, test["label"].values
present = sorted(df["label"].unique())
for name, (m, cols) in models.items():
    m.fit(train[cols].values, ytr)
    acc = accuracy_score(yte, m.predict(test[cols].values))
    print(f"{name:6s} test accuracy {acc:.1%}")

# Simulate the four versions on the test set
def proba(m, X):
    p = m.predict_proba(X)
    k = p.argmax(1)
    return m.classes_[k], p[np.arange(len(p)), k]

c1, p1 = proba(models["tree1"][0], test[ACC_FEATURES].values)
c2, p2 = proba(models["tree2"][0], test[FEATURES].values)
c12, _ = proba(models["rf12"][0], test[ACC_FEATURES].values)
c16, _ = proba(models["rf16"][0], test[FEATURES].values)

print("\nThreshold sweep (test set):")
print("thr   v1 acc  v2 acc  v3 acc  v3 offload  v4 acc  v4 step2  v4 offload")
for thr in [0.6, 0.7, 0.8, 0.9, 0.95]:
    v3 = np.where(p1 >= thr, c1, c12)
    v4 = np.where(p1 >= thr, c1, np.where(p2 >= thr, c2, c16))
    s2 = (p1 < thr) & (p2 >= thr)
    off4 = (p1 < thr) & (p2 < thr)
    print(f"{thr:.2f}  {np.mean(c1 == yte):6.1%}  {np.mean(c12 == yte):6.1%}  {np.mean(v3 == yte):6.1%}"
          f"  {np.mean(p1 < thr):9.1%}  {np.mean(v4 == yte):6.1%}  {np.mean(s2):7.1%}  {np.mean(off4):9.1%}")

print("\nTree 1 confusion matrix (rows = true, columns = predicted):")
cm = confusion_matrix(yte, c1, labels=present)
names = [LABELS[i][:9] for i in present]
print("           " + " ".join(f"{n:>9}" for n in names))
for n, row in zip(names, cm):
    print(f"{n:>10} " + " ".join(f"{v:9d}" for v in row))

# Final models use all the data
models = make_models()
for name, (m, cols) in models.items():
    m.fit(df[cols].values, df["label"].values)


def export_tree(clf, path, fn, ready_macro):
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
            lines.append(f"{sp}if (x[{t.feature[node]}] <= {t.threshold[node]:.8e}f) {{")
            rec(t.children_left[node], depth + 1)
            lines.append(f"{sp}}} else {{")
            rec(t.children_right[node], depth + 1)
            lines.append(f"{sp}}}")

    rec(0, 1)
    body = "\n".join(lines)
    with open(path, "w") as fh:
        fh.write(f"#pragma once\n// Made by train.py. Do not edit by hand.\n#define {ready_macro} 1\n"
                 f"static int {fn}(const float *x, float *conf) {{\n{body}\n}}\n")


export_tree(models["tree1"][0], os.path.join(FIRMWARE_DIR, "model_step1.h"), "model1_predict", "MODEL1_READY")
export_tree(models["tree2"][0], os.path.join(FIRMWARE_DIR, "model_step2.h"), "model2_predict", "MODEL2_READY")
os.makedirs("models", exist_ok=True)
joblib.dump(models["rf12"][0], "models/rf12.joblib")
joblib.dump(models["rf16"][0], "models/rf16.joblib")
print("\nWrote model_step1.h, model_step2.h and models/rf12.joblib, rf16.joblib")
print("Now upload the sketch again in Arduino IDE.")
