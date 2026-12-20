"""Compares the four versions from the fog_server logs.

Run:  python evaluate.py
Uses only windows that had a truth label. Saves results.png.
"""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAMES = {1: "1 Edge only", 2: "2 Cloud only", 3: "3 Tree 1 + laptop", 4: "4 Full ladder"}
rows = []
for path in sorted(glob.glob("logs/run_v*.csv")):
    d = pd.read_csv(path)
    d = d[d["truth"].notna() & (d["truth"].astype(str) != "")]
    if d.empty:
        continue
    v = int(d["version"].iloc[0])
    energy = d["mA"] * 5.0 * d["ms"] / 1000.0      # mJ per window at 5 V
    rows.append({
        "version": NAMES[v],
        "windows": len(d),
        "accuracy": (d["cls"] == d["truth"].astype(int)).mean(),
        "offload rate": (d["step"] == 3).mean(),
        "decided at step 2": (d["step"] == 2).mean(),
        "avg current mA": d["mA"].mean(),
        "avg time ms": d["ms"].mean(),
        "energy mJ/window": energy.mean(),
    })

if not rows:
    raise SystemExit("No labelled runs yet. Run fog_server.py and type the true fault number while it runs.")

r = pd.DataFrame(rows).set_index("version")
pd.set_option("display.width", 160)
print(r.round(3).to_string())

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
r["accuracy"].mul(100).plot.bar(ax=ax[0], color="#30d158", title="Accuracy (%)")
r["offload rate"].mul(100).plot.bar(ax=ax[1], color="#2997ff", title="Offload rate (%)")
r["energy mJ/window"].plot.bar(ax=ax[2], color="#ff9f0a", title="Energy per window (mJ)")
for a in ax:
    a.set_xlabel("")
    a.tick_params(axis="x", rotation=20)
fig.tight_layout()
fig.savefig("results.png", dpi=150)
print("\nSaved results.png")
