"""The fog node (laptop). Answers the edge's offloads, and logs the few messages the edge sends.

Run (with Mosquitto already running):
  python fog_server.py                    logs to logs/sim
  python fog_server.py --logs logs/hw     real board runs (hardware phase)
  python fog_server.py --models models/mafaulda --logs logs/replay     replay mode (sim_device.py --replay)

The edge only talks to the laptop when it has to:
  fan/features  id,n,f1..fn       -> answered with fan/verdict id,cls,conf (rf12 for n=12, rf16 for n=16)
  fan/alert     id,cls,conf,step  -> the decided state changed. Saved in alerts.csv
  fan/summary   first,last,version,n,step1,step2,step3,n_normal,n_imbalance,n_obstruction,n_blocked,n_off,
                fails,msgs,avg_mA,avg_ms  -> saved in summaries.csv, with the typed truth

While it runs, type and press Enter:
  0..4    the fault the REAL fan has right now (hardware phase: accuracy and macro F1 need it)
  n       no truth label
  v1..v5  switch the device's version
  t0.80   rule 1 for v3 and v4 (when to listen)
  u0.80   rule 2 for v4 (when to ask the laptop)
  s60     summary every 60 windows
  x, r    run mode, record mode
  m       measure mode (4 step measurements, printed on the board's Serial)
  ?       the board prints its status on Serial
  q       quit
"""
import argparse
import csv
import math
import os
import sys
import time

import joblib
import numpy as np
import paho.mqtt.client as mqtt

from common import N_SLOTS, count_columns, load_labels

ap = argparse.ArgumentParser()
ap.add_argument("--logs", default="logs/sim")
ap.add_argument("--host", default="localhost")
ap.add_argument("--quiet", action="store_true", help="don't print every offload")
ap.add_argument("--models", default="models", help="models folder from train.py (replay: e.g. models/mafaulda)")
args = ap.parse_args()

try:
    rf = {12: joblib.load(os.path.join(args.models, "rf12.joblib")),
          16: joblib.load(os.path.join(args.models, "rf16.joblib"))}
except FileNotFoundError:
    raise SystemExit(f"No rf12.joblib or rf16.joblib in {args.models}/. Run train.py first.")
LABELS = load_labels(args.models)                         # the fan's 5, or the replay data's own names
print(f"Models from {args.models}/, labels: {', '.join(LABELS)}")
typed_truth = None
offloads = 0
N_SUMMARY = 7 + N_SLOTS + 4                               # 16 fields, whatever the labels
SUMMARY_FIELDS = ["first", "last", "version", "n", "step1", "step2", "step3",
                  *count_columns(LABELS), "fails", "msgs", "avg_mA", "avg_ms"]
SUMMARY_HEADER = ["time", *SUMMARY_FIELDS, "truth"]
ALERT_HEADER = ["time", "id", "cls", "conf", "step", "truth"]


def append(name, header, row):
    os.makedirs(args.logs, exist_ok=True)
    path = os.path.join(args.logs, name)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        w.writerow(row)


def truth_cell():
    return "" if typed_truth is None else typed_truth


def handle(client, msg):
    global offloads
    text = msg.payload.decode()
    p = text.strip().split(",")
    now = time.strftime("%H:%M:%S")

    if msg.topic == "fan/features":
        wid, n = int(p[0]), int(p[1])
        if n not in rf or len(p) != 2 + n:
            raise ValueError(f"expected 12 or 16 numbers, got n={n} with {len(p) - 2} values")
        x = np.array([float(v) for v in p[2:]]).reshape(1, -1)
        if not np.isfinite(x).all():
            raise ValueError("a feature is nan or inf")
        model = rf[n]
        prob = model.predict_proba(x)[0]
        k = int(prob.argmax())
        cls = int(model.classes_[k])
        client.publish("fan/verdict", f"{wid},{cls},{prob[k]:.3f}")
        offloads += 1
        if not args.quiet:
            print(f"{now}  OFFLOAD  window {wid} ({n} numbers, rf{n}): laptop says {LABELS[cls]} ({prob[k]:.0%})")

    elif msg.topic == "fan/alert":
        if len(p) != 4:
            raise ValueError(f"alert needs 4 fields (id,cls,conf,step), got {len(p)}")
        wid, cls, conf, step = int(p[0]), int(p[1]), float(p[2]), int(p[3])
        if not 0 <= cls < len(LABELS):
            raise ValueError(f"unknown class {cls}")
        append("alerts.csv", ALERT_HEADER, [f"{time.time():.2f}", wid, cls, f"{conf:.3f}", step, truth_cell()])
        print(f"{now}  ALERT    window {wid}: fan is now {LABELS[cls].upper()} ({conf:.0%} sure, step {step})")

    elif msg.topic == "fan/summary":
        if len(p) != N_SUMMARY:
            raise ValueError(f"summary needs {N_SUMMARY} fields, got {len(p)}")
        ints = [int(v) for v in p[:N_SUMMARY - 2]]
        avg_mA, avg_ms = float(p[-2]), float(p[-1])
        first, last, ver, n = ints[:4]
        steps = ints[4:7]
        counts = ints[7:7 + N_SLOTS]
        fails, msgs = ints[7 + N_SLOTS:]
        if n <= 0:
            raise ValueError("summary with n = 0")
        append("summaries.csv", SUMMARY_HEADER,
               [f"{time.time():.2f}", *ints, f"{avg_mA:.2f}", f"{avg_ms:.0f}", truth_cell()])
        mJ = avg_mA * 5 * avg_ms / 1000
        energy = "n/a" if math.isnan(mJ) else f"{mJ:.0f} mJ"
        right = f" | {counts[typed_truth] / n:.0%} right" if typed_truth is not None else ""
        print(f"{now}  SUMMARY  windows {first}-{last} (v{ver}): vibration {steps[0]}, mic {steps[1]}, "
              f"laptop {steps[2]}, fails {fails} | {energy} per window ({avg_mA:.1f} mA, {avg_ms:.0f} ms) | "
              f"{msgs} radio messages{right}")


def on_message(client, userdata, msg):
    try:
        handle(client, msg)
    except Exception as e:                              # never let one bad message stop the server
        print(f"Skipped a bad message on {msg.topic}: {e}")


def on_connect(client, userdata, flags, reason, props):
    client.subscribe([("fan/features", 0), ("fan/alert", 0), ("fan/summary", 0)])
    print(f"Fog server ready (logs in {args.logs}/). Waiting for the edge...\n")


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message
client.connect(args.host, 1883)
client.loop_start()

try:
    for line in sys.stdin:
        cmd = line.strip()
        if cmd == "q":
            break
        if cmd.isdigit() and int(cmd) < len(LABELS):
            typed_truth = int(cmd)
            print(f"--- truth is now: {LABELS[typed_truth]} ---")
        elif cmd == "n":
            typed_truth = None
            print("--- no truth label ---")
        elif cmd[:1] in ("v", "t", "u", "s", "x", "r", "m", "?"):
            client.publish("fan/cmd", cmd)
            print(f"--- sent {cmd} to the edge ---")
        elif cmd:
            print(f"Unknown: {cmd}. Type 0..4, n, v1..v5, t0.80, u0.80, s60, x, r, m, ? or q")
    else:
        while True:            # no keyboard (running in the background): keep serving
            time.sleep(1)
except KeyboardInterrupt:
    pass
client.loop_stop()
