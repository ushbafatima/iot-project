"""Compares the five versions: accuracy, macro F1, where windows were decided, radio use, energy.

Software phase:  python evaluate.py --logs logs/sim
  Uses the device's own per window logs (device_v1.csv ... device_v5.csv).
Replay mode:     python evaluate.py --logs logs/replay
  Same as the software phase, on real recorded windows. The label names come from
  labels.json in the logs folder (sim_device.py writes it).
Hardware phase:  python evaluate.py --logs logs/hw
  The real board doesn't send every window, so this uses the summaries fog_server.py saved.
  Accuracy and macro F1 come from the per fault counts in each summary plus the truth typed
  into fog_server.py while it ran. Energy per window = avg_mA x 5 V x avg_ms / 1000.

Macro F1 counts every fault equally, so a rare fault that's always missed pulls it down.
A window with no answer (the laptop didn't reply in v2) counts as wrong.

Saves results.png in the same folder.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import N_SLOTS, load_labels

ap = argparse.ArgumentParser()
ap.add_argument("--logs", default="logs/sim")
args = ap.parse_args()
LABELS = load_labels(args.logs)          # labels.json from sim_device.py, else the fan's 5

NAMES = {1: "v1 Vibration only", 2: "v2 Laptop only", 3: "v3 Vibration, then laptop (fixed t)",
         4: "v4 Full ladder (fixed t, u)", 5: "v5 Full ladder (learned t, u)"}
NO_ANSWER = -1


def macro_f1(y_true, y_pred):
    """sklearn macro F1 over the faults that appear (as truth or as an answer)."""
    labels = sorted((set(y_true) | set(y_pred)) - {NO_ANSWER})
    return f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)


rows, per_fault = [], {}

device_logs = sorted(glob.glob(os.path.join(args.logs, "device_v*.csv")))
if device_logs:
    for path in device_logs:
        d = pd.read_csv(path)
        v = int(d["version"].iloc[0])
        d["right"] = d["cls"] == d["truth"]
        rows.append({
            "version": NAMES[v], "windows": len(d),
            "accuracy %": 100 * d["right"].mean(),
            "macro F1": macro_f1(d["truth"].tolist(), d["cls"].tolist()),
            "edge: vibration %": 100 * (d["step"] == 1).mean(),
            "edge: mic %": 100 * (d["step"] == 2).mean(),
            "laptop %": 100 * (d["step"] == 3).mean(),
            "radio msgs per 100 windows": 100 * d["msgs"].sum() / len(d),
            "energy mJ/window": d["mJ"].mean(),
        })
        per_fault[NAMES[v]] = d.groupby("truth")["right"].mean().mul(100).rename(index=lambda i: LABELS[i])
else:
    path = os.path.join(args.logs, "summaries.csv")
    if not os.path.exists(path):
        raise SystemExit(f"No logs in {args.logs}/. Run the simulator experiment first (or fog_server.py with the board).")
    s = pd.read_csv(path)
    s = s[s["truth"].notna() & (s["truth"].astype(str) != "")]
    if s.empty:
        raise SystemExit("No summaries with a truth label. Type the true fault number in fog_server.py while it runs.")
    s["truth"] = s["truth"].astype(float).astype(int)
    # the 5 count slots sit right after step3, whatever their header names are
    first = list(s.columns).index("step3") + 1
    count_cols = list(s.columns[first:first + N_SLOTS])
    s["right"] = [r[count_cols[int(r["truth"])]] for _, r in s.iterrows()]
    s["mJ"] = s["avg_mA"] * 5 * s["avg_ms"] / 1000 * s["n"]          # total energy of the block
    for v, d in s.groupby("version"):
        n = d["n"].sum()
        # rebuild one (truth, answer) pair per window from the counts in each summary
        y_true, y_pred = [], []
        for _, r in d.iterrows():
            truth, answered = int(r["truth"]), 0
            for k, col in enumerate(count_cols):
                y_true += [truth] * int(r[col])
                y_pred += [k] * int(r[col])
                answered += int(r[col])
            y_true += [truth] * (int(r["n"]) - answered)
            y_pred += [NO_ANSWER] * (int(r["n"]) - answered)
        rows.append({
            "version": NAMES[int(v)], "windows": n,
            "accuracy %": 100 * d["right"].sum() / n,
            "macro F1": macro_f1(y_true, y_pred),
            "edge: vibration %": 100 * d["step1"].sum() / n,
            "edge: mic %": 100 * d["step2"].sum() / n,
            "laptop %": 100 * d["step3"].sum() / n,
            "radio msgs per 100 windows": 100 * d["msgs"].sum() / n,
            "energy mJ/window": d["mJ"].sum() / n if d["mJ"].notna().all() else np.nan,
        })
        per_fault[NAMES[int(v)]] = d.groupby("truth").apply(
            lambda g: 100 * g["right"].sum() / g["n"].sum()).rename(index=lambda i: LABELS[i])

r = pd.DataFrame(rows).set_index("version")
pd.set_option("display.width", 240)
print(r.round({"accuracy %": 1, "macro F1": 3, "edge: vibration %": 1, "edge: mic %": 1, "laptop %": 1,
               "radio msgs per 100 windows": 1, "energy mJ/window": 1}).to_string())
if per_fault:
    print("\nAccuracy % by fault:")
    print(pd.DataFrame(per_fault).round(0).to_string())

fig, ax = plt.subplots(1, 4, figsize=(20, 5))
pd.DataFrame({"accuracy": r["accuracy %"] / 100, "macro F1": r["macro F1"]}).plot.bar(
    ax=ax[0], color=["#30d158", "#2997ff"], title="Accuracy and macro F1", ylim=(0, 1.05))
r[["edge: vibration %", "edge: mic %", "laptop %"]].plot.bar(
    ax=ax[1], stacked=True, color=["#30d158", "#ff9f0a", "#2997ff"], title="Where each window was decided (%)")
r["radio msgs per 100 windows"].plot.bar(ax=ax[2], color="#ff453a", title="Radio messages per 100 windows")
r["energy mJ/window"].plot.bar(ax=ax[3], color="#bf5af2", title="Energy per window (mJ)")
ax[0].legend(fontsize=8)
ax[1].legend(["edge: vibration", "edge: mic", "laptop"], fontsize=8)
for a in ax:
    a.set_xlabel("")
    a.tick_params(axis="x", rotation=30)
    plt.setp(a.get_xticklabels(), ha="right")
fig.tight_layout()
out = os.path.join(args.logs, "results.png")
fig.savefig(out, dpi=150)
print(f"\nSaved {out}")
