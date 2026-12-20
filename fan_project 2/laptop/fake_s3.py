"""Pretends to be the edge (and the laptop's answers), so the dashboard can be built
without hardware and without training any models.

Run (with Mosquitto running):
  python fake_s3.py              normal test: 5 windows a second, summary every 10 windows
  python fake_s3.py --nan        no power meter: energy is nan, like the real board without the INA219
  python fake_s3.py --version 2  every window goes to the laptop

It sends exactly the messages the real edge sends:
  fan/alert     id,cls,conf                       when the fan's state changes
  fan/summary   first,last,version,n,step1,step2,step3,n_normal,n_imbalance,n_obstruction,n_blocked,n_off,mJ,fails,msgs
  fan/features  id,n,f1..fn                       an offload (it also answers on fan/verdict like the laptop)
"""
import argparse
import random
import time

import paho.mqtt.client as mqtt

LABELS = ["normal", "imbalance", "obstruction", "blocked", "off"]

ap = argparse.ArgumentParser()
ap.add_argument("--nan", action="store_true", help="send nan for energy")
ap.add_argument("--version", type=int, default=4, choices=[1, 2, 3, 4])
ap.add_argument("--summary", type=int, default=10, help="windows per summary")
ap.add_argument("--rate", type=float, default=5, help="windows per second (the real one does about 1)")
ap.add_argument("--host", default="localhost")
args = ap.parse_args()

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.connect(args.host, 1883)
client.loop_start()

random.seed(1)
wid, published, candidate, agree = 0, None, None, 0
s = None


def reset():
    return {"first": wid + 1, "n": 0, "steps": [0, 0, 0], "counts": [0] * 5, "mJ": 0.0, "fails": 0, "msgs": 0}


s = reset()
print("Fake edge running. Ctrl+C to stop.\n")
try:
    while True:
        wid += 1
        truth = (wid // 40) % len(LABELS)                     # the fault changes every 40 windows
        if args.version == 1:
            step = 1
        elif args.version == 2:
            step = 3
        else:
            r = random.random()
            step = 1 if r < 0.65 else (2 if r < 0.9 else 3)
        cls = truth if random.random() < 0.93 else random.randrange(len(LABELS))
        conf = random.uniform(0.6, 0.99)
        mJ = {1: 228, 2: 296, 3: 400}[step] + random.uniform(-5, 5)
        msgs = 0

        if step == 3:
            client.publish("fan/features", f"{wid},16," + ",".join(f"{random.random():.4f}" for _ in range(16)))
            fail = random.random() < 0.05
            if not fail:
                time.sleep(0.02)
                client.publish("fan/verdict", f"{wid},{cls},{conf:.3f}")
            s["fails"] += fail
            msgs += 1
            print(f"window {wid}: OFFLOAD{' (laptop missed)' if fail else ''}")

        if cls == candidate:
            agree += 1
        else:
            candidate, agree = cls, 1
        if agree >= 3 and cls != published:
            published = cls
            client.publish("fan/alert", f"{wid},{cls},{conf:.3f}")
            msgs += 1
            print(f"window {wid}: ALERT fan is now {LABELS[cls]}")

        s["n"] += 1
        s["steps"][step - 1] += 1
        s["counts"][cls] += 1
        s["mJ"] += mJ
        s["msgs"] += msgs
        if s["n"] >= args.summary:
            energy = "nan" if args.nan else f"{s['mJ']:.0f}"
            msg = ",".join(str(v) for v in [s["first"], wid, args.version, s["n"], *s["steps"], *s["counts"],
                                            energy, s["fails"], s["msgs"] + 1])
            client.publish("fan/summary", msg)
            per_window = "n/a" if args.nan else "%.0f mJ" % (s["mJ"] / s["n"])
            print(f"window {wid}: SUMMARY {msg}   (laptop {s['steps'][2] / s['n']:.0%}, {per_window} per window)")
            s = reset()
        time.sleep(1 / args.rate)
except KeyboardInterrupt:
    pass
client.loop_stop()
