"""The virtual ESP32 S3 (edge node). Does exactly what the firmware does, without hardware.

Each window:
  1. Vibration: 1 s of MPU6050 data -> 12 numbers -> tree 1.
  2. Mic, only if the version climbs: 0.25 s of sound -> 4 more numbers -> tree 2.
  3. Laptop, only if it still climbs: the numbers go over WiFi to fog_server.py.

The versions:
  v1  vibration only, never climbs
  v2  every window's 12 vibration numbers go to the laptop (rf12)
  v3  vibration, then the laptop (12 numbers) if tree 1 conf < t. No mic
  v4  full ladder: tree 1; if conf < t -> mic + tree 2; if conf2 < u -> laptop (16 numbers)
  v5  same as v4, with the LEARNED t and u from models/thresholds.json (written by train.py or ml/)

The radio is used only for:
  fan/features   offloads (step 3)
  fan/alert      id,cls,conf,step  the decided state changed (sent once, after 3 windows agree)
  fan/summary    first,last,version,n,step1,step2,step3,n_normal,...,n_off,fails,msgs,avg_mA,avg_ms
                 every N windows (60 by default)
Every window is logged on the device itself (logs/sim/device_v*.csv), like an SD card, not sent.

Interactive (real time, for the dashboard and demos):
  python sim_device.py
  then type 0..4 to change the fault on the simulated fan, v1..v5, t0.80, u0.80, s10 (summary every 10), q to quit

Experiment (fast, all 5 versions on every fault, for evaluate.py):
  python sim_device.py --experiment

Needs: Mosquitto running, fog_server.py running, and models/ from train.py.
"""
import argparse
import csv
import glob
import os
import sys
import threading
import time

import joblib
import numpy as np
import paho.mqtt.client as mqtt
from sklearn.metrics import f1_score

import energy_model as E
from common import LABELS
from ladder import FIXED_T, FIXED_U, VERSIONS, laptop_n, load_learned, route, rules, tree_out
from sim_features import accel_features, mic_features
from sim_signals import Fan

ap = argparse.ArgumentParser()
ap.add_argument("--experiment", action="store_true", help="run all 5 versions on all faults, fast")
ap.add_argument("--windows", type=int, default=100, help="experiment: windows per fault per version")
ap.add_argument("--version", type=int, default=5, choices=list(VERSIONS))
ap.add_argument("--t", type=float, default=FIXED_T, help="rule 1, fixed (v3, v4): when to listen")
ap.add_argument("--u", type=float, default=FIXED_U, help="rule 2, fixed (v4): when to ask the laptop")
ap.add_argument("--summary", type=int, default=60, help="windows per summary message")
ap.add_argument("--fault", type=int, default=0, help="starting fault, 0..4")
ap.add_argument("--severity", type=float, default=None, help="0..1, default random each window")
ap.add_argument("--fan-seed", type=int, default=33, help="33 is a fan the models never saw")
ap.add_argument("--logs", default="logs/sim", help="where the device keeps its own per window log")
ap.add_argument("--host", default="localhost")
args = ap.parse_args()

tree1 = joblib.load("models/tree1.joblib")
tree2 = joblib.load("models/tree2.joblib")
learned = load_learned()
print(f"Learned rules for v5: t = {learned['t']:.2f}, u = {learned['u']:.2f}")
fan = Fan(args.fan_seed)
rng = np.random.default_rng(args.fan_seed + 1)
os.makedirs(args.logs, exist_ok=True)
if args.experiment:                                       # a fresh per window log for every experiment
    for old in glob.glob(os.path.join(args.logs, "device_v*.csv")):
        os.remove(old)

state = {"version": args.version, "t": args.t, "u": args.u, "summary": args.summary, "fault": args.fault}
verdicts = {}
verdict_ready = threading.Condition()
win_id = 0
alert = {"published": None, "candidate": None, "count": 0}
summ = {}


def reset_summary():
    summ.update({"first": win_id + 1, "n": 0, "steps": [0, 0, 0], "cls": [0] * len(LABELS),
                 "q": 0.0, "s": 0.0, "fails": 0, "msgs": 0})


reset_summary()


def handle_command(cmd):
    cmd = cmd.strip()
    try:
        if cmd[:1] == "v" and int(cmd[1:]) in VERSIONS:
            send_summary()
            state["version"] = int(cmd[1:])
        elif cmd[:1] == "t":
            state["t"] = float(cmd[1:])
        elif cmd[:1] == "u":
            state["u"] = float(cmd[1:])
        elif cmd[:1] == "s":
            send_summary()
            state["summary"] = max(1, int(cmd[1:]))
        else:
            return
    except ValueError:
        return
    print(f"--- version {state['version']}, fixed t {state['t']:.2f}, fixed u {state['u']:.2f}, "
          f"learned t {learned['t']:.2f}, learned u {learned['u']:.2f}, summary every {state['summary']} ---")


def on_connect(c, u, flags, reason, props):
    c.subscribe([("fan/verdict", 0), ("fan/cmd", 0)])


def on_message(c, u, msg):
    try:
        text = msg.payload.decode()
        if msg.topic == "fan/cmd":
            handle_command(text)
            return
        wid, cls, conf = text.split(",")
        with verdict_ready:
            verdicts[int(wid)] = (int(cls), float(conf))
            verdict_ready.notify_all()
    except (ValueError, UnicodeDecodeError):
        pass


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
    """One small message: what happened since the last summary. Returns its own (charge, time)."""
    if summ["n"] == 0:
        return 0.0, 0.0
    q, t = E.report_charge()
    summ["q"] += q
    summ["s"] += t
    s = summ
    avg_mA = s["q"] / s["s"]
    avg_ms = 1000 * s["s"] / s["n"]
    client.publish("fan/summary", ",".join(str(v) for v in [
        s["first"], win_id, state["version"], s["n"], *s["steps"], *s["cls"], s["fails"], s["msgs"] + 1,
        f"{avg_mA:.2f}", f"{avg_ms:.0f}"]))
    reset_summary()
    return q, t


def check_alert(wid, cls, conf, step):
    """Sends fan/alert only when the decided state really changed (3 windows in a row agree)."""
    if cls < 0:
        return False
    if cls == alert["candidate"]:
        alert["count"] += 1
    else:
        alert["candidate"], alert["count"] = cls, 1
    if alert["count"] >= 3 and cls != alert["published"]:
        alert["published"] = cls
        client.publish("fan/alert", f"{wid},{cls},{conf:.3f},{step}")
        return True
    return False


log_files = {}
LOG_HEADER = ["id", "version", "step", "cls", "conf", "t", "u", "mJ", "ms", "msgs", "fail", "truth"]


def log_window(row):
    v = row[1]
    path = os.path.join(args.logs, f"device_v{v}.csv")
    if not os.path.exists(path):
        with open(path, "w", newline="") as fh:
            csv.writer(fh).writerow(LOG_HEADER)
    with open(path, "a", newline="") as fh:
        csv.writer(fh).writerow(row)


def run_window():
    global win_id
    win_id += 1
    wid, version, truth = win_id, state["version"], state["fault"]
    t_rule, u_rule = rules(version, state["t"], state["u"], learned)
    start = time.time()

    acc, mic = fan.window(truth, args.severity)
    f12 = accel_features(acc)
    fail, wait = 0, E.T_WAIT

    if version == 2:
        cls, conf = -1, 0.0
    else:
        cls, conf = tree_out(tree1, f12)
    conf1 = conf
    used_mic, offloaded = (b[0] for b in route(version, conf1, float("nan"), t_rule, u_rule))
    step = 1
    feats = f12
    if used_mic:                                         # step 2: 0.25 s of sound, tree 2
        feats = np.concatenate([f12, mic_features(mic)])
        cls, conf = tree_out(tree2, feats)
        step = 2
        offloaded = bool(route(version, conf1, conf, t_rule, u_rule)[1][0])
    if offloaded:                                        # step 3: the laptop
        r = offload(wid, feats[:laptop_n(version)])
        if r:
            cls, conf, wait = r
            step = 3
        else:
            fail = 1
            if version == 2:
                step = 3

    q, t = E.window_charge(used_mic, offloaded, wait)
    msgs = int(offloaded)
    if check_alert(wid, cls, conf, step):
        aq, at = E.report_charge()
        q, t = q + aq, t + at
        msgs += 1

    summ["n"] += 1
    summ["steps"][step - 1] += 1
    if cls >= 0:
        summ["cls"][cls] += 1
    summ["fails"] += fail
    summ["msgs"] += msgs
    summ["q"] += q
    summ["s"] += t
    if summ["n"] >= state["summary"]:
        sq, st = send_summary()
        q, t = q + sq, t + st
        msgs += 1

    mJ = q * E.VOLTS
    log_window([wid, version, step, cls, f"{conf:.3f}", f"{t_rule:.2f}", f"{u_rule:.2f}",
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
    print(f"Experiment: {args.windows} windows per fault, versions 1 to 5, summary every {state['summary']}\n")
    for v in VERSIONS:
        state["version"] = v
        steps, truths, preds, energy, msgs = [], [], [], 0.0, 0
        for fault in range(len(LABELS)):
            state["fault"] = fault
            for _ in range(args.windows):
                step, cls, conf, mJ, m = run_window()
                steps.append(step)
                truths.append(fault)
                preds.append(cls)
                energy += mJ
                msgs += m
        sq, _ = send_summary()
        energy += sq * E.VOLTS
        n = len(steps)
        acc = np.mean(np.array(truths) == np.array(preds))
        f1 = f1_score(truths, preds, average="macro", labels=list(range(len(LABELS))), zero_division=0)
        print(f"v{v}: accuracy {acc:.1%}, macro F1 {f1:.3f}, mic {steps.count(2) / n:.0%}, "
              f"laptop {steps.count(3) / n:.0%}, {energy / n:.0f} mJ per window, "
              f"{100 * msgs / n:.0f} radio messages per 100 windows")
        time.sleep(0.3)
    print(f"\nDone. Now run:  python evaluate.py --logs {args.logs}")
else:
    print(f"Virtual S3 running. Fault: {LABELS[state['fault']]}. "
          "Type 0-4 to change the fault, v1-v5, t0.80, u0.80, s10, q to quit.\n")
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
