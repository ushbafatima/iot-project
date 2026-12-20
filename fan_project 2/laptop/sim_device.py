"""The virtual ESP32 S3 (edge node). Does exactly what the firmware does, without hardware.

Each window:
  1. Vibration: 1 s of MPU6050 data -> 12 numbers -> tree 1.
  2. Mic, only if the edge decides to climb: 0.25 s of sound -> 4 more numbers -> tree 2.
  3. Laptop, only if the edge still decides to climb: the 16 numbers go over WiFi to fog_server.py.

How it decides to climb:
  v1  never (vibration only)                    v2  always send to the laptop
  v3  fixed rule: climb if confidence < 0.80    v4  LEARNED POLICY: climb if the gate's
                                                    "chance I'm wrong" is above its learned cutoff

The radio is used only for:
  fan/features   offloads (step 3)
  fan/alert      the fan's state changed (sent once, after 3 windows agree)
  fan/summary    a small summary every 60 windows (counts, energy, how many offloads)
Every window is logged on the device itself (logs/sim/device_v*.csv), like an SD card, not sent.

Interactive (real time, for the dashboard and demos):
  python sim_device.py
  then type 0..4 to change the fault on the simulated fan, v1..v4, t0.80, s10 (summary every 10), q to quit

Experiment (fast, all 4 versions on every fault, for evaluate.py):
  python sim_device.py --experiment

Needs: Mosquitto running, fog_server.py running, and models/ from train.py.
"""
import argparse
import csv
import os
import sys
import threading
import time

import joblib
import numpy as np
import paho.mqtt.client as mqtt

import energy_model as E
from common import LABELS
from ladder import gate1_inputs, gate2_inputs, p_wrong, tree_out
from sim_features import accel_features, mic_features
from sim_signals import Fan

ap = argparse.ArgumentParser()
ap.add_argument("--experiment", action="store_true", help="run all 4 versions on all faults, fast")
ap.add_argument("--windows", type=int, default=100, help="experiment: windows per fault per version")
ap.add_argument("--version", type=int, default=4, choices=[1, 2, 3, 4])
ap.add_argument("--threshold", type=float, default=0.80, help="v3 fixed rule threshold")
ap.add_argument("--summary", type=int, default=60, help="windows per summary message")
ap.add_argument("--fault", type=int, default=0, help="starting fault, 0..4")
ap.add_argument("--severity", type=float, default=None, help="0..1, default random each window")
ap.add_argument("--fan-seed", type=int, default=33, help="33 is a fan the models never saw")
ap.add_argument("--logs", default="logs/sim", help="where the device keeps its own per window log")
ap.add_argument("--host", default="localhost")
args = ap.parse_args()

tree1 = joblib.load("models/tree1.joblib")
tree2 = joblib.load("models/tree2.joblib")
policy = joblib.load("models/policy.joblib")
fan = Fan(args.fan_seed)
rng = np.random.default_rng(args.fan_seed + 1)
os.makedirs(args.logs, exist_ok=True)

state = {"version": args.version, "threshold": args.threshold, "summary": args.summary, "fault": args.fault}
verdicts = {}
verdict_ready = threading.Condition()
win_id = 0
alert = {"published": None, "candidate": None, "count": 0}
summ = {}


def reset_summary():
    summ.update({"first": win_id + 1, "n": 0, "steps": [0, 0, 0], "cls": [0] * len(LABELS), "mJ": 0.0, "fails": 0, "msgs": 0})


reset_summary()


def handle_command(cmd):
    cmd = cmd.strip()
    try:
        if cmd[:1] == "v" and int(cmd[1:]) in (1, 2, 3, 4):
            send_summary()
            state["version"] = int(cmd[1:])
        elif cmd[:1] == "t":
            state["threshold"] = float(cmd[1:])
        elif cmd[:1] == "s":
            state["summary"] = max(1, int(cmd[1:]))
        else:
            return
    except ValueError:
        return
    print(f"--- version {state['version']}, fixed threshold {state['threshold']:.2f}, summary every {state['summary']} ---")


def on_connect(c, u, flags, reason, props):
    c.subscribe([("fan/verdict", 0), ("fan/cmd", 0)])


def on_message(c, u, msg):
    text = msg.payload.decode()
    if msg.topic == "fan/cmd":
        handle_command(text)
        return
    wid, cls, conf = text.split(",")
    with verdict_ready:
        verdicts[int(wid)] = (int(cls), float(conf))
        verdict_ready.notify_all()


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message
client.connect(args.host, 1883)
client.loop_start()
time.sleep(0.3)


def offload(wid, feats):
    """Sends the numbers to the laptop. Returns (cls, conf, wait_s) or None if no answer in 2 s."""
    t0 = time.time()
    client.publish("fan/features", f"{wid},{len(feats)}," + ",".join(f"{v:.6g}" for v in feats))
    with verdict_ready:
        ok = verdict_ready.wait_for(lambda: wid in verdicts, timeout=2.0)
    if not ok:
        return None
    cls, conf = verdicts.pop(wid)
    # local MQTT is near instant, so add a realistic hotspot round trip for the energy model
    return cls, conf, (time.time() - t0) + E.T_WAIT * rng.uniform(0.6, 1.6)


def send_summary():
    """One small message: what happened since the last summary."""
    if summ["n"] == 0:
        return 0.0
    q, _ = E.report_charge()
    mJ = q * E.VOLTS
    summ["mJ"] += mJ
    s = summ
    client.publish("fan/summary", ",".join(str(v) for v in [
        s["first"], win_id, state["version"], s["n"], *s["steps"], *s["cls"], f"{s['mJ']:.0f}", s["fails"], s["msgs"] + 1]))
    reset_summary()
    return mJ


def check_alert(wid, cls, conf):
    """Sends fan/alert only when the fan's state really changed (3 windows in a row agree)."""
    if cls < 0:
        return 0.0
    if cls == alert["candidate"]:
        alert["count"] += 1
    else:
        alert["candidate"], alert["count"] = cls, 1
    if alert["count"] >= 3 and cls != alert["published"]:
        alert["published"] = cls
        client.publish("fan/alert", f"{wid},{cls},{conf:.3f}")
        return E.report_charge()[0] * E.VOLTS
    return 0.0


log_files = {}


def log_window(row):
    v = row[1]
    path = os.path.join(args.logs, f"device_v{v}.csv")
    if v not in log_files or not os.path.exists(path):
        new = not os.path.exists(path)
        log_files[v] = path
        if new:
            with open(path, "w", newline="") as fh:
                csv.writer(fh).writerow(["id", "version", "step", "cls", "conf", "pwrong1", "pwrong2",
                                         "mJ", "ms", "msgs", "fail", "truth"])
    with open(path, "a", newline="") as fh:
        csv.writer(fh).writerow(row)


def run_window():
    global win_id
    win_id += 1
    wid, version, truth = win_id, state["version"], state["fault"]
    start = time.time()

    acc, mic = fan.window(truth, args.severity)
    f12 = accel_features(acc)
    f16 = None
    used_mic = offloaded = False
    fail, wait, pw1, pw2 = 0, E.T_WAIT, float("nan"), float("nan")

    if version == 2:                                     # cloud only: vibration numbers to the laptop
        step, cls, conf = 3, -1, 0.0
        offloaded = True
        r = offload(wid, f12)
        if r:
            cls, conf, wait = r
        else:
            fail = 1
    else:
        cls, conf, m1 = tree_out(tree1, f12)
        step = 1
        if version == 3:
            climb1 = conf < state["threshold"]
        elif version == 4:
            pw1 = float(p_wrong(policy["gate1"], gate1_inputs(conf, m1, np.r_[f12, 0, 0, 0, 0]))[0])
            climb1 = pw1 > policy["cut1"]
        else:
            climb1 = False
        if climb1:
            used_mic = True
            f16 = np.concatenate([f12, mic_features(mic)])
            conf1 = conf
            c2, conf2, m2 = tree_out(tree2, f16)
            cls, conf, step = c2, conf2, 2
            if version == 3:
                climb2 = conf2 < state["threshold"]
            else:
                pw2 = float(p_wrong(policy["gate2"], gate2_inputs(conf2, m2, conf1, f16))[0])
                climb2 = pw2 > policy["cut2"]
            if climb2:
                offloaded = True
                r = offload(wid, f16)
                if r:
                    cls, conf, wait = r
                    step = 3
                else:
                    fail = 1

    q, t = E.window_charge(used_mic, offloaded, wait)
    mJ = q * E.VOLTS
    msgs = int(offloaded)
    extra = check_alert(wid, cls, conf)
    msgs += extra > 0
    mJ += extra

    summ["n"] += 1
    summ["steps"][step - 1] += 1
    if cls >= 0:
        summ["cls"][cls] += 1
    summ["fails"] += fail
    summ["msgs"] += msgs
    summ["mJ"] += mJ
    if summ["n"] >= state["summary"]:
        sm = send_summary()
        mJ += sm
        msgs += 1

    log_window([wid, version, step, cls, f"{conf:.3f}", f"{pw1:.3f}", f"{pw2:.3f}",
                f"{mJ:.1f}", f"{t * 1000:.0f}", msgs, fail, truth])

    if not args.experiment:
        time.sleep(max(0.0, t - (time.time() - start)))
    return step, cls, conf, mJ, msgs


def keyboard():
    for line in sys.stdin:
        cmd = line.strip()
        if cmd == "q":
            state["quit"] = True
            break
        if cmd.isdigit() and int(cmd) < len(LABELS):
            state["fault"] = int(cmd)
            print(f"--- the simulated fan now has: {LABELS[state['fault']]} ---")
        elif cmd:
            handle_command(cmd)


if args.experiment:
    print(f"Experiment: {args.windows} windows per fault, versions 1 to 4, summary every {state['summary']}\n")
    for v in (1, 2, 3, 4):
        state["version"] = v
        steps, right, energy, msgs = [], 0, 0.0, 0
        for fault in range(len(LABELS)):
            state["fault"] = fault
            for _ in range(args.windows):
                step, cls, conf, mJ, m = run_window()
                steps.append(step)
                right += cls == fault
                energy += mJ
                msgs += m
        energy += send_summary()
        n = len(steps)
        print(f"v{v}: accuracy {right / n:.1%}, mic {steps.count(2) / n:.0%}, laptop {steps.count(3) / n:.0%}, "
              f"{energy / n:.0f} mJ per window, {100 * msgs / n:.0f} radio messages per 100 windows")
        time.sleep(0.3)
    print(f"\nDone. Now run:  python evaluate.py --logs {args.logs}")
else:
    print(f"Virtual S3 running. Fault: {LABELS[state['fault']]}. "
          "Type 0-4 to change the fault, v1-v4, t0.80, s10, q to quit.\n")
    threading.Thread(target=keyboard, daemon=True).start()
    while not state.get("quit"):
        step, cls, conf, mJ, msgs = run_window()
        name = LABELS[cls] if cls >= 0 else "unknown"
        who = {1: "vibration", 2: "vibration + mic", 3: "LAPTOP"}[step]
        print(f"#{win_id:<5} v{state['version']} fan really: {LABELS[state['fault']]:<11} "
              f"decided: {name:<11} conf {conf:.2f} by {who:<16} {mJ:5.0f} mJ  "
              f"{'radio: ' + str(msgs) + ' msg' if msgs else 'no radio'}")
    send_summary()

time.sleep(0.5)
client.loop_stop()
