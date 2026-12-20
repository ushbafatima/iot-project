"""Live dashboard for the fan monitor.   OWNER: Ushba

The edge only talks when it has to, so the dashboard shows those messages:
  fan/alert    the fan's state changed            -> the big status
  fan/summary  every N windows: counts and energy -> the numbers and the chart
  fan/features + fan/verdict: an offload and the laptop's answer -> the offload list
Silence is normal: it means the edge is deciding by itself.

Run (with Mosquitto running):  python dashboard.py
The MQTT part is done. Your job is draw() at the bottom. See README_USHBA.md.
"""
import math
import threading
import time
from collections import deque

import matplotlib.pyplot as plt
import paho.mqtt.client as mqtt

LABELS = ["normal", "imbalance", "obstruction", "blocked", "off"]

# Everything the dashboard knows. draw() gets a copy of this dict.
data = {
    # last alert: {"id": 122, "cls": 3, "conf": 0.97, "t": arrival time} or None
    "alert": None,
    # last 30 summaries, oldest first. Each one:
    # {"first": 61, "last": 120, "version": 4, "n": 60,
    #  "steps": [40, 15, 5]  (decided by vibration, mic, laptop),
    #  "counts": [50, 0, 10, 0, 0]  (windows per fault, same order as LABELS),
    #  "mJ": 15800.0 (total energy, may be nan), "fails": 0, "msgs": 7 (radio messages), "t": arrival time}
    "summaries": deque(maxlen=30),
    # last 10 offloads, oldest first: {"id": 117, "n": 16, "t": time, "cls": 2 or None, "conf": 0.88 or None}
    "offloads": deque(maxlen=10),
    # time of the last message of any kind, or None
    "last_heard": None,
}
lock = threading.Lock()


def on_connect(client, userdata, flags, reason, props):
    client.subscribe([("fan/alert", 0), ("fan/summary", 0), ("fan/features", 0), ("fan/verdict", 0)])
    print("Dashboard connected, waiting for the edge...")


def on_message(client, userdata, msg):
    now = time.time()
    try:
        p = msg.payload.decode().split(",")
        with lock:
            data["last_heard"] = now
            if msg.topic == "fan/alert":
                data["alert"] = {"id": int(p[0]), "cls": int(p[1]), "conf": float(p[2]), "t": now}
            elif msg.topic == "fan/summary":
                k = 7 + len(LABELS)
                data["summaries"].append({
                    "first": int(p[0]), "last": int(p[1]), "version": int(p[2]), "n": int(p[3]),
                    "steps": [int(v) for v in p[4:7]], "counts": [int(v) for v in p[7:k]],
                    "mJ": float(p[k]), "fails": int(p[k + 1]), "msgs": int(p[k + 2]), "t": now})
            elif msg.topic == "fan/features":
                data["offloads"].append({"id": int(p[0]), "n": int(p[1]), "t": now, "cls": None, "conf": None})
            elif msg.topic == "fan/verdict":
                for o in data["offloads"]:
                    if o["id"] == int(p[0]):
                        o["cls"], o["conf"] = int(p[1]), float(p[2])
    except (ValueError, IndexError):
        pass                                    # ignore a broken message


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message
client.connect("localhost", 1883)
client.loop_start()


def draw(fig, d):
    """Redraws the whole dashboard from d (a copy of `data`).

    TODO (Ushba): replace this with the real dashboard. Requirements are in README_USHBA.md.
    """
    fig.clf()
    ax = fig.add_subplot(111)
    ax.axis("off")
    if d["alert"] is None:
        ax.text(0.5, 0.5, "Waiting for the first alert", ha="center", va="center", fontsize=22)
        return
    a = d["alert"]
    ax.text(0.5, 0.5, f"Fan is {LABELS[a['cls']]} (since window {a['id']})", ha="center", va="center", fontsize=20)


fig = plt.figure("Fan monitor", figsize=(12, 7))
plt.ion()
plt.show()
try:
    while plt.fignum_exists(fig.number):
        with lock:
            snapshot = {"alert": dict(data["alert"]) if data["alert"] else None,
                        "summaries": [dict(s) for s in data["summaries"]],
                        "offloads": [dict(o) for o in data["offloads"]],
                        "last_heard": data["last_heard"]}
        draw(fig, snapshot)
        fig.canvas.draw_idle()
        plt.pause(0.5)
except KeyboardInterrupt:
    pass
client.loop_stop()
