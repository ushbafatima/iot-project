"""Compares the four versions.

Software phase:  python evaluate.py --logs logs/sim
  Uses the device's own per window logs (device_v1.csv ... device_v4.csv).
Hardware phase:  python evaluate.py --logs logs/hw
  The real board doesn't send every window, so this uses the summaries fog_server.py saved
  (accuracy needs the true fault typed into fog_server.py while it ran).

Saves results.png in the same folder.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import LABELS

ap = argparse.ArgumentParser()
ap.add_argument("--logs", default="logs/sim")
args = ap.parse_args()

NAMES = {1: "v1 Edge only (vibration)", 2: "v2 Laptop only", 3: "v3 Ladder, fixed 80% rule", 4: "v4 Ladder, learned policy"}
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
    s["truth"] = s["truth"].astype(int)
    s["right"] = [r[f"n_{LABELS[r['truth']]}"] for _, r in s.iterrows()]
    for v, d in s.groupby("version"):
        n = d["n"].sum()
        rows.append({
            "version": NAMES[int(v)], "windows": n,
            "accuracy %": 100 * d["right"].sum() / n,
            "edge: vibration %": 100 * d["step1"].sum() / n,
            "edge: mic %": 100 * d["step2"].sum() / n,
            "laptop %": 100 * d["step3"].sum() / n,
            "radio msgs per 100 windows": 100 * d["msgs"].sum() / n,
            "energy mJ/window": d["mJ"].sum() / n,
        })

r = pd.DataFrame(rows).set_index("version")
pd.set_option("display.width", 220)
print(r.round(1).to_string())
if per_fault:
    print("\nAccuracy % by fault:")
    print(pd.DataFrame(per_fault).round(0).to_string())

fig, ax = plt.subplots(1, 4, figsize=(19, 4.8))
r["accuracy %"].plot.bar(ax=ax[0], color="#30d158", title="Accuracy (%)")
r[["edge: vibration %", "edge: mic %", "laptop %"]].plot.bar(
    ax=ax[1], stacked=True, color=["#30d158", "#ff9f0a", "#2997ff"], title="Where each window was decided (%)")
r["radio msgs per 100 windows"].plot.bar(ax=ax[2], color="#ff453a", title="Radio messages per 100 windows")
r["energy mJ/window"].plot.bar(ax=ax[3], color="#bf5af2", title="Energy per window (mJ)")
ax[1].legend(["edge: vibration", "edge: mic", "laptop"], fontsize=8)
for a in ax:
    a.set_xlabel("")
    a.tick_params(axis="x", rotation=25)
fig.tight_layout()
out = os.path.join(args.logs, "results.png")
fig.savefig(out, dpi=150)
print(f"\nSaved {out}")
