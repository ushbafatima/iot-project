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

Experiment (fast, all 5 versions on every fault, scored by ml/score_sim.py):
  python sim_device.py --experiment

Replay mode (real recorded windows instead of simulated ones, e.g. MaFaulDa):
  python train.py --replay ../data/windows/mafaulda_windows.npz --models models/mafaulda
  python fog_server.py --models models/mafaulda --logs logs/replay
  python sim_device.py --replay ../data/windows/mafaulda_windows.npz --models models/mafaulda --experiment
  python ../ml/score_sim.py logs/replay
  It plays only --test-group (4), the windows the models never saw. The experiment plays each of
  them once per version, grouped by fault, so every version sees exactly the same windows.
  The label names come from the models folder (labels.json), so 2 is "misalignment" here.
  Interactive replay works too: type 0..2 to switch the fault being played back.

Scenario (a "fault story", fast, all 5 versions, for time to detect and false alarms):
  python sim_device.py --replay ../data/windows/mafaulda_windows.npz --models models/mafaulda \
      --scenario "normal:15,imbalance:40,normal:15,misalignment:40,normal:15"
  Each part is fault:windows, played in order with the device's real alert logic. Every version
  plays exactly the same windows. With --replay, windows are never repeated: a scenario that
  needs more windows of a fault than the test group has is refused. The log's "alert" column
  is the class of the alert sent in that window (-1: none), for ml/score_sim.py.

Needs: Mosquitto running, fog_server.py running, and models/ from train.py.
"""
import argparse
import csv
import glob
import json
import os
import sys
import threading
import time

import joblib
import numpy as np
import paho.mqtt.client as mqtt
from sklearn.metrics import f1_score

import energy_model as E
from common import N_SLOTS, load_labels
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
ap.add_argument("--fault", type=int, default=0, help="starting fault, 0..4 (replay: 0..number of labels - 1)")
ap.add_argument("--severity", type=float, default=None, help="0..1, default random each window")
ap.add_argument("--fan-seed", type=int, default=33, help="33 is a fan the models never saw")
ap.add_argument("--logs", default=None, help="where the device keeps its own per window log "
                                            "(default logs/sim, or logs/replay in replay mode)")
ap.add_argument("--host", default="localhost")
ap.add_argument("--models", default="models", help="models folder from train.py (replay: e.g. models/mafaulda)")
ap.add_argument("--replay", default=None, help="play back real windows from this .npz instead of simulating")
ap.add_argument("--test-group", type=int, default=4, help="replay: the group the models never saw")
ap.add_argument("--scenario", default=None, help='a fault story, e.g. "normal:15,imbalance:40,normal:15" '
                                                 "(fast, all 5 versions)")
args = ap.parse_args()
FAST = args.experiment or bool(args.scenario)            # no real-time waiting between windows
if args.logs is None:
    args.logs = "logs/replay" if args.replay else "logs/sim"

try:
    tree1 = joblib.load(os.path.join(args.models, "tree1.joblib"))
    tree2 = joblib.load(os.path.join(args.models, "tree2.joblib"))
except FileNotFoundError:
    raise SystemExit(f"No tree1/tree2 in {args.models}/. Run train.py first.")
learned = load_learned(os.path.join(args.models, "thresholds.json"))
NAMES = load_labels(args.models)
print(f"Learned rules for v5: t = {learned['t']:.2f}, u = {learned['u']:.2f}   labels: {', '.join(NAMES)}")
rng = np.random.default_rng(args.fan_seed + 1)
if not 0 <= args.fault < len(NAMES):
    raise SystemExit(f"--fault must be 0..{len(NAMES) - 1} ({', '.join(NAMES)}).")

if args.replay:
    from replay_data import Windows
    W = Windows(args.replay)
    if W.names != NAMES:
        raise SystemExit(f"{args.replay} has labels {W.names} but {args.models}/labels.json has {NAMES}. "
                         "Train the replay models on the same file.")
    test_idx = W.indices([args.test_group])
    if len(test_idx) == 0:
        raise SystemExit(f"No windows in test group {args.test_group}.")
    POOL = {k: test_idx[W.label[test_idx] == k] for k in range(len(NAMES))}
    print(f"Replay: {len(test_idx)} windows from group {args.test_group} "
          f"({', '.join(f'{NAMES[k]} {len(v)}' for k, v in POOL.items())})")
    next_in_pool = {k: 0 for k in POOL}
else:
    fan = Fan(args.fan_seed)


def parse_scenario(text):
    """"normal:15,imbalance:40" -> [(0, 15), (1, 40)]. Fault names or numbers."""
    parts = []
    for item in text.split(","):
        try:
            name, n = item.strip().rsplit(":", 1)
            k = NAMES.index(name) if name in NAMES else int(name)
            n = int(n)
        except ValueError:
            raise SystemExit(f"--scenario: can't read {item!r}; use fault:windows, e.g. normal:15")
        if not 0 <= k < len(NAMES) or n < 1:
            raise SystemExit(f"--scenario: {item!r} needs a fault 0..{len(NAMES) - 1} and at least 1 window")
        if parts and parts[-1][0] == k:
            raise SystemExit(f"--scenario: two {NAMES[k]} parts in a row; join them into one")
        parts.append((k, n))
    if args.replay:
        for k in range(len(NAMES)):
            need = sum(n for kk, n in parts if kk == k)
            if need > len(POOL[k]):
                raise SystemExit(f"--scenario needs {need} {NAMES[k]} windows but group {args.test_group} "
                                 f"has {len(POOL[k])}; windows are never repeated")
    return parts


SCENARIO = parse_scenario(args.scenario) if args.scenario else None


def next_window(truth):
    """(accel counts (1000, 3), mic counts (1000,)) for the fault the device is looking at."""
    if not args.replay:
        return fan.window(truth, args.severity)
    pool = POOL[truth]
    if len(pool) == 0:
        raise SystemExit(f"Group {args.test_group} has no {NAMES[truth]} windows.")
    i = pool[next_in_pool[truth] % len(pool)]
    next_in_pool[truth] += 1
    return W.vib[i], W.mic[i]


os.makedirs(args.logs, exist_ok=True)
with open(os.path.join(args.logs, "labels.json"), "w") as fh:    # ml/score_sim.py reads the names from here
    json.dump(NAMES, fh)
if FAST:                                                  # a fresh per window log for every experiment
    for old in glob.glob(os.path.join(args.logs, "device_v*.csv")):
        os.remove(old)

state = {"version": args.version, "t": args.t, "u": args.u, "summary": args.summary, "fault": args.fault}
verdicts = {}
verdict_ready = threading.Condition()
win_id = 0
alert = {"published": None, "candidate": None, "count": 0}
summ = {}


def reset_summary():
    summ.update({"first": win_id + 1, "n": 0, "steps": [0, 0, 0], "cls": [0] * N_SLOTS,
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


OFFLOAD_TIMEOUT = 2.0      # s: like the firmware (net.h), the radio waits this long for an answer


def offload(wid, feats):
    """Sends the numbers to the laptop. Returns (cls, conf, wait_s) or None if no answer in 2 s."""
    t0 = time.time()
    client.publish("fan/features", f"{wid},{len(feats)}," + ",".join(f"{v:.6g}" for v in feats))
    with verdict_ready:
        ok = verdict_ready.wait_for(lambda: wid in verdicts, timeout=OFFLOAD_TIMEOUT)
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
LOG_HEADER = ["id", "version", "step", "cls", "conf", "t", "u", "mJ", "ms", "msgs", "fail", "truth", "alert"]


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

    acc, mic = next_window(truth)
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
            wait = OFFLOAD_TIMEOUT                       # the radio stayed on, waiting, the whole time
            if version == 2:
                step = 3

    q, t = E.window_charge(used_mic, offloaded, wait)
    msgs = int(offloaded)
    sent_alert = check_alert(wid, cls, conf, step)
    if sent_alert:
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
                f"{mJ:.1f}", f"{t * 1000:.0f}", msgs, fail, truth, cls if sent_alert else -1])

    if not FAST:
        time.sleep(max(0.0, t - (time.time() - start)))
    return step, cls, conf, mJ, msgs


def keyboard():
    for line in sys.stdin:
        cmd = line.strip()
        if cmd == "q":
            state["quit"] = True
            break
        if cmd.isdigit() and int(cmd) < len(NAMES):
            state["fault"] = int(cmd)
            print(f"--- the {'replayed recording' if args.replay else 'simulated fan'} now has: "
                  f"{NAMES[state['fault']]} ---")
        elif cmd:
            handle_command(cmd)


if SCENARIO:
    story = ", ".join(f"{NAMES[k]} {n}" for k, n in SCENARIO)
    print(f"Scenario: {story} (windows), versions 1 to 5, summary every {state['summary']}\n")
    for v in VERSIONS:
        state["version"] = v
        alert.update({"published": None, "candidate": None, "count": 0})   # a fresh device per version
        if args.replay:
            next_in_pool = {k: 0 for k in POOL}             # every version plays the same windows
        n_alerts = 0
        for fault, n in SCENARIO:
            state["fault"] = fault
            for _ in range(n):
                before = alert["published"]
                run_window()
                n_alerts += alert["published"] != before
        send_summary()
        print(f"v{v}: {sum(n for _, n in SCENARIO)} windows, {n_alerts} alerts")
        time.sleep(0.3)
    print(f"\nDone. Score it with:  python ml/score_sim.py {args.logs} --story")
elif args.experiment:
    if args.replay:
        print(f"Experiment: every group {args.test_group} window once per version, versions 1 to 5, "
              f"summary every {state['summary']}\n")
    else:
        print(f"Experiment: {args.windows} windows per fault, versions 1 to 5, summary every {state['summary']}\n")
    for v in VERSIONS:
        state["version"] = v
        if args.replay:
            next_in_pool = {k: 0 for k in POOL}             # every version plays the same windows
        steps, truths, preds, energy, msgs = [], [], [], 0.0, 0
        for fault in range(len(NAMES)):
            state["fault"] = fault
            for _ in range(len(POOL[fault]) if args.replay else args.windows):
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
        f1 = f1_score(truths, preds, average="macro", labels=list(range(len(NAMES))), zero_division=0)
        print(f"v{v}: accuracy {acc:.1%}, macro F1 {f1:.3f}, mic {steps.count(2) / n:.0%}, "
              f"laptop {steps.count(3) / n:.0%}, {energy / n:.0f} mJ per window, "
              f"{100 * msgs / n:.0f} radio messages per 100 windows")
        time.sleep(0.3)
    print(f"\nDone. Now run:  python ../ml/score_sim.py {args.logs}")
else:
    print(f"Virtual S3 running{' (replay)' if args.replay else ''}. Fault: {NAMES[state['fault']]}. "
          f"Type 0-{len(NAMES) - 1} to change the fault, v1-v5, t0.80, u0.80, s10, q to quit.\n")
    threading.Thread(target=keyboard, daemon=True).start()
    while not state.get("quit"):
        step, cls, conf, mJ, msgs = run_window()
        name = NAMES[cls] if 0 <= cls < len(NAMES) else "unknown"
        who = {1: "vibration", 2: "vibration + mic", 3: "LAPTOP"}[step]
        print(f"#{win_id:<5} v{state['version']} fan really: {NAMES[state['fault']]:<12} "
              f"decided: {name:<11} conf {conf:.2f} by {who:<16} {mJ:5.0f} mJ  "
              f"{'radio: ' + str(msgs) + ' msg' if msgs else 'no radio'}")
    send_summary()

time.sleep(0.5)
client.loop_stop()
