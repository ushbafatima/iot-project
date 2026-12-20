"""The fog node: answers the S3's offloads and logs every window.

Run (with Mosquitto already running):  python fog_server.py
While it runs, type and press Enter:
  0..4    the fault the fan really has right now (logged as the truth for accuracy)
  n       no truth label (stops logging truth)
  v1..v4  switch the S3 to that version
  t0.75   change the S3's threshold
  q       quit
Logs go to logs/run_v1.csv ... run_v4.csv for evaluate.py.
"""
import csv
import os
import sys
import threading
import time

import joblib
import numpy as np
import paho.mqtt.client as mqtt

from common import LABELS

rf = {12: joblib.load("models/rf12.joblib"), 16: joblib.load("models/rf16.joblib")}
truth = None
stats = {"n": 0, "off": 0, "ok": 0, "scored": 0}
os.makedirs("logs", exist_ok=True)
HEADER = ["time", "id", "version", "step", "cls", "conf", "mA", "ms", "fail", "truth"]


def log(row, version):
    path = f"logs/run_v{version}.csv"
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(HEADER)
        w.writerow(row)


def on_connect(client, userdata, flags, reason, props):
    client.subscribe([("fan/features", 0), ("fan/status", 0)])
    print("Fog server ready. Waiting for the S3...\n")


def on_message(client, userdata, msg):
    parts = msg.payload.decode().split(",")
    if msg.topic == "fan/features":
        wid, n = int(parts[0]), int(parts[1])
        x = np.array([float(v) for v in parts[2:2 + n]]).reshape(1, -1)
        model = rf[n]
        p = model.predict_proba(x)[0]
        k = int(p.argmax())
        client.publish("fan/verdict", f"{wid},{int(model.classes_[k])},{p[k]:.3f}")
        return
    # fan/status: id,version,step,cls,conf,mA,ms,fail
    wid, ver, step, cls, conf, mA, ms, fail = parts
    ver, step, cls, fail = int(ver), int(step), int(cls), int(fail)
    log([f"{time.time():.2f}", wid, ver, step, cls, conf, mA, ms, fail, "" if truth is None else truth], ver)
    stats["n"] += 1
    stats["off"] += step == 3
    mark = ""
    if truth is not None:
        stats["scored"] += 1
        good = cls == truth
        stats["ok"] += good
        mark = "  right" if good else f"  WRONG (really {LABELS[truth]})"
    who = {1: "board, vibration", 2: "board, + sound", 3: "LAPTOP"}[step]
    name = LABELS[cls] if 0 <= cls < len(LABELS) else "unknown"
    acc = f"{stats['ok'] / stats['scored']:.0%}" if stats["scored"] else "n/a"
    print(f"#{wid:>5} v{ver} {name:<11} conf {float(conf):.2f}  decided by {who:<16} {mA:>6} mA {ms:>5} ms"
          f"{'  (laptop missed)' if fail else ''}{mark}   | offload {stats['off'] / stats['n']:.0%} acc {acc}")


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message
client.connect("localhost", 1883)
client.loop_start()


def reset_stats():
    for k in stats:
        stats[k] = 0


for line in sys.stdin:
    cmd = line.strip()
    if cmd == "q":
        break
    if cmd.isdigit() and int(cmd) < len(LABELS):
        truth = int(cmd)
        reset_stats()
        print(f"--- truth is now: {LABELS[truth]} ---")
    elif cmd == "n":
        truth = None
        print("--- no truth label ---")
    elif cmd[:1] in ("v", "t", "x", "r"):
        client.publish("fan/cmd", cmd)
        reset_stats()
        print(f"--- sent {cmd} to the S3 ---")

client.loop_stop()
