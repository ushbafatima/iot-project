"""Pretends to be the edge (and the laptop's answers), so the dashboard can be built
without hardware and without training any models.

Run (with Mosquitto running):
  python fake_s3.py              normal test: 5 windows a second, summary every 10 windows, version 5
  python fake_s3.py --nan        no power meter: avg_mA is nan, like the real board without the INA219
  python fake_s3.py --version 2  every window goes to the laptop

It sends exactly the messages the real edge sends:
  fan/alert     id,cls,conf,step             when the decided state changes (3 windows in a row agree)
  fan/summary   first,last,version,n,step1,step2,step3,n_normal,n_imbalance,n_obstruction,n_blocked,n_off,
                fails,msgs,avg_mA,avg_ms     every --summary windows
  fan/features  id,n,f1..fn                  an offload: 12 numbers in v2 and v3, 16 in v4 and v5
                                             (it also answers on fan/verdict like the laptop)
Energy per window (mJ) = avg_mA x 5 x avg_ms / 1000.
"""
import argparse
import random
import time

import paho.mqtt.client as mqtt

import energy_model as E

LABELS = ["normal", "imbalance", "obstruction", "blocked", "off"]

ap = argparse.ArgumentParser()
ap.add_argument("--nan", action="store_true", help="send nan for avg_mA")
ap.add_argument("--version", type=int, default=5, choices=[1, 2, 3, 4, 5])
ap.add_argument("--summary", type=int, default=10, help="windows per summary")
ap.add_argument("--rate", type=float, default=5, help="windows per second (the real one does about 1)")
ap.add_argument("--host", default="localhost")
args = ap.parse_args()

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.connect(args.host, 1883)
client.loop_start()

random.seed(1)
wid, published, candidate, agree = 0, None, None, 0
n_feats = 12 if args.version in (2, 3) else 16


def reset():
    return {"first": wid + 1, "n": 0, "steps": [0, 0, 0], "counts": [0] * 5, "q": 0.0, "s": 0.0,
            "fails": 0, "msgs": 0}


def pick_step():
    if args.version == 1:
        return 1
    if args.version == 2:
        return 3
    r = random.random()
    if args.version == 3:
        return 1 if r < 0.75 else 3                      # no mic in v3
    if args.version == 4:
        return 1 if r < 0.55 else (2 if r < 0.85 else 3)
    return 1 if r < 0.65 else (2 if r < 0.92 else 3)   # v5: learned rules, climbs less


s = reset()
print(f"Fake edge running (v{args.version}). Ctrl+C to stop.\n")
try:
    while True:
        wid += 1
        truth = (wid // 40) % len(LABELS)                     # the fault changes every 40 windows
        step = pick_step()
        cls = truth if random.random() < 0.93 else random.randrange(len(LABELS))
        conf = random.uniform(0.6, 0.99)
        q, t = E.window_charge(step == 2 or (step == 3 and args.version in (4, 5)), step == 3,
                               E.T_WAIT * random.uniform(0.6, 1.6))
        msgs, fail = 0, False

        if step == 3:
            client.publish("fan/features", f"{wid},{n_feats}," + ",".join(f"{random.random():.4f}" for _ in range(n_feats)))
            fail = random.random() < 0.05
            if not fail:
                time.sleep(0.02)
                client.publish("fan/verdict", f"{wid},{cls},{conf:.3f}")
            s["fails"] += fail
            msgs += 1
            print(f"window {wid}: OFFLOAD {n_feats} numbers{' (laptop missed)' if fail else ''}")
            if fail and args.version != 2:
                step = 2 if args.version in (4, 5) else 1          # the edge's own answer stands

        if cls == candidate:
            agree += 1
        else:
            candidate, agree = cls, 1
        if agree >= 3 and cls != published:
            published = cls
            client.publish("fan/alert", f"{wid},{cls},{conf:.3f},{step}")
            aq, at = E.report_charge()
            q, t = q + aq, t + at
            msgs += 1
            print(f"window {wid}: ALERT fan is now {LABELS[cls]} (step {step})")

        s["n"] += 1
        s["steps"][step - 1] += 1
        s["counts"][cls] += 1
        s["q"] += q
        s["s"] += t
        s["msgs"] += msgs
        if s["n"] >= args.summary:
            avg_mA = "nan" if args.nan else f"{s['q'] / s['s']:.2f}"
            avg_ms = 1000 * s["s"] / s["n"]
            msg = ",".join(str(v) for v in [s["first"], wid, args.version, s["n"], *s["steps"], *s["counts"],
                                            s["fails"], s["msgs"] + 1, avg_mA, f"{avg_ms:.0f}"])
            client.publish("fan/summary", msg)
            per_window = "n/a" if args.nan else "%.0f mJ" % (s["q"] * E.VOLTS / s["n"])
            print(f"window {wid}: SUMMARY {msg}   (laptop {s['steps'][2] / s['n']:.0%}, {per_window} per window)")
            s = reset()
        time.sleep(1 / args.rate)
except KeyboardInterrupt:
    pass
client.loop_stop()
