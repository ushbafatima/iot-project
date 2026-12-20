"""The fog node (laptop). Answers the edge's offloads, and logs the few messages the edge sends.

Run (with Mosquitto already running):
  python fog_server.py                    logs to logs/sim
  python fog_server.py --logs logs/hw     real board runs (hardware phase)

The edge only talks to the laptop when it has to:
  fan/features -> answered here with fan/verdict (Random Forest)
  fan/alert    -> the fan's state changed
  fan/summary  -> counts and energy for the last block of windows

While it runs, type and press Enter:
  0..4    the fault the REAL fan has right now (hardware phase, for accuracy in summaries)
  n       no truth label
  v1..v4  switch the device's version
  t0.75   change the v3 fixed threshold
  s10     summary every 10 windows (s60 is the default)
  q       quit
"""
import argparse
import csv
import os
import sys
import time

import joblib
import numpy as np
import paho.mqtt.client as mqtt

from common import LABELS

ap = argparse.ArgumentParser()
ap.add_argument("--logs", default="logs/sim")
ap.add_argument("--quiet", action="store_true", help="don't print every offload")
args = ap.parse_args()

rf = {12: joblib.load("models/rf12.joblib"), 16: joblib.load("models/rf16.joblib")}
typed_truth = None
offloads = 0
SUMMARY_HEADER = ["time", "first", "last", "version", "n", "step1", "step2", "step3",
                  *[f"n_{l}" for l in LABELS], "mJ", "fails", "msgs", "truth"]


def append(name, header, row):
    os.makedirs(args.logs, exist_ok=True)
    path = os.path.join(args.logs, name)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        w.writerow(row)


def handle(client, msg):
    global offloads
    text = msg.payload.decode()
    p = text.split(",")
    now = time.strftime("%H:%M:%S")

    if msg.topic == "fan/features":
        wid, n = int(p[0]), int(p[1])
        x = np.array([float(v) for v in p[2:2 + n]]).reshape(1, -1)
        model = rf[n]
        prob = model.predict_proba(x)[0]
        k = int(prob.argmax())
        cls = int(model.classes_[k])
        client.publish("fan/verdict", f"{wid},{cls},{prob[k]:.3f}")
        offloads += 1
        if not args.quiet:
            print(f"{now}  OFFLOAD  window {wid}: edge unsure, laptop says {LABELS[cls]} ({prob[k]:.0%})")

    elif msg.topic == "fan/alert":
        wid, cls, conf = int(p[0]), int(p[1]), float(p[2])
        append("alerts.csv", ["time", "id", "cls", "conf"], [f"{time.time():.2f}", wid, cls, conf])
        print(f"{now}  ALERT    window {wid}: fan is now {LABELS[cls].upper()} ({conf:.0%} sure)")

    elif msg.topic == "fan/summary":
        first, last, ver, n = int(p[0]), int(p[1]), int(p[2]), int(p[3])
        steps = [int(v) for v in p[4:7]]
        counts = [int(v) for v in p[7:7 + len(LABELS)]]
        mJ, fails, msgs = p[7 + len(LABELS):10 + len(LABELS)]
        append("summaries.csv", SUMMARY_HEADER,
               [f"{time.time():.2f}", first, last, ver, n, *steps, *counts, mJ, fails, msgs,
                "" if typed_truth is None else typed_truth])
        acc = f", {counts[typed_truth] / n:.0%} right" if typed_truth is not None else ""
        print(f"{now}  SUMMARY  windows {first}-{last} (v{ver}): vibration {steps[0]}, mic {steps[1]}, "
              f"laptop {steps[2]} | {float(mJ) / n:.0f} mJ per window | {msgs} radio messages{acc}")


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
client.connect("localhost", 1883)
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
        elif cmd[:1] in ("v", "t", "s", "x", "r"):
            client.publish("fan/cmd", cmd)
            print(f"--- sent {cmd} to the edge ---")
    else:
        while True:            # no keyboard (running in the background): keep serving
            time.sleep(1)
except KeyboardInterrupt:
    pass
client.loop_stop()
