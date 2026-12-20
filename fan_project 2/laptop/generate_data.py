"""Makes simulated training data, in the same CSV format that record.py saves from the real S3.

Run:  python generate_data.py
Writes data/sim_fan1.csv ... sim_fan9.csv: nine simulated fans, each with its own speed and
mounting, so the models learn the faults and not one particular fan.
Then train with:  python train.py --data "data/sim_*.csv"
"""
import argparse
import csv
import os
import time

import numpy as np

from common import FEATURES, LABELS
from sim_features import accel_features, mic_features
from sim_signals import Fan

ap = argparse.ArgumentParser()
ap.add_argument("--windows", type=int, default=80, help="windows per fault per fan")
ap.add_argument("--fans", type=int, default=9, help="how many different fans")
args = ap.parse_args()

os.makedirs("data", exist_ok=True)
for fan_no in range(1, args.fans + 1):
    seed = 100 + fan_no
    fan = Fan(seed)
    path = f"data/sim_fan{fan_no}.csv"
    t0 = time.time()
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "label"] + FEATURES)
        for label in range(len(LABELS)):
            for i in range(args.windows):
                acc, mic = fan.window(label)
                feats = np.concatenate([accel_features(acc), mic_features(mic)])
                w.writerow([f"{t0 + i * 2:.2f}", label] + [f"{v:.6g}" for v in feats])
    print(f"Wrote {path}: {args.windows} windows x {len(LABELS)} faults")
