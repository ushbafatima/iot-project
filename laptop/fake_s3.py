"""Pretends to be the ESP32 S3, so the dashboard can be built without hardware.

Run (with Mosquitto running):
  python fake_s3.py           normal test
  python fake_s3.py --nan     no INA219: sends nan for current, like the real board without it

It publishes one fan/status message per second, in exactly the format the real S3 sends:
  id,version,step,cls,conf,mA,ms,fail
It also listens on fan/cmd, so typing v1..v4 in fog_server.py changes its version.
"""
import argparse
import random
import time

import paho.mqtt.client as mqtt

LABELS = ["normal", "imbalance", "obstruction", "blocked", "off"]

ap = argparse.ArgumentParser()
ap.add_argument("--nan", action="store_true", help="send nan for current")
ap.add_argument("--version", type=int, default=4, choices=[1, 2, 3, 4])
ap.add_argument("--host", default="localhost")
args = ap.parse_args()

version = args.version


def on_message(client, userdata, msg):
    global version
    cmd = msg.payload.decode().strip()
    if cmd[:1] == "v" and cmd[1:].isdigit() and 1 <= int(cmd[1:]) <= 4:
        version = int(cmd[1:])
        print(f"--- switched to version {version} ---")


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_message = on_message
client.connect(args.host, 1883)
client.subscribe("fan/cmd")
client.loop_start()

random.seed(1)
wid, offloads = 0, 0
print("Fake S3 running. Ctrl+C to stop.\n")
try:
    while True:
        wid += 1
        truth = (wid // 15) % len(LABELS)              # a new fault every 15 windows

        if version == 1:
            step = 1
        elif version == 2:
            step = 3
        else:
            r = random.random()
            step = 1 if r < 0.6 else (2 if r < 0.85 or version == 3 else 3)
            if version == 3 and step == 2:
                step = 3

        fail = 1 if step == 3 and random.random() < 0.05 else 0
        cls = truth if random.random() < 0.9 else random.randrange(len(LABELS))
        conf = random.uniform(0.85, 0.99) if step == 1 else random.uniform(0.55, 0.95)
        ms = {1: 1050, 2: 2150, 3: 1300 if version == 2 else 2300}[step] + random.randint(-40, 40)
        mA = "nan" if args.nan else f"{random.uniform(55, 70) + (45 if step == 3 else 0):.2f}"
        offloads += step == 3

        msg = f"{wid},{version},{step},{cls},{conf:.3f},{mA},{ms},{fail}"
        client.publish("fan/status", msg)
        print(f"sent {msg:<40} -> {LABELS[cls]:<11} step {step}  offload rate so far {offloads / wid:.0%}")
        time.sleep(1)
except KeyboardInterrupt:
    pass
client.loop_stop()
