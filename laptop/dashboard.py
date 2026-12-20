"""Live dashboard for the fan monitor.   OWNER: Ushba

Listens to fan/status over MQTT and shows what the S3 is doing.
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
STEP_NAMES = {1: "Board (vibration)", 2: "Board (+ sound)", 3: "Laptop"}

# The last 60 windows. Each one is a dict, newest at the end:
# {"id": 42, "version": 4, "step": 3, "cls": 1, "conf": 0.91,
#  "mA": 85.2 (or math.nan), "ms": 2150, "fail": 0, "t": arrival time}
windows = deque(maxlen=60)
lock = threading.Lock()


def on_connect(client, userdata, flags, reason, props):
    client.subscribe("fan/status")
    print("Dashboard connected, waiting for data...")


def on_message(client, userdata, msg):
    try:
        wid, ver, step, cls, conf, mA, ms, fail = msg.payload.decode().split(",")
        w = {"id": int(wid), "version": int(ver), "step": int(step), "cls": int(cls),
             "conf": float(conf), "mA": float(mA), "ms": int(ms), "fail": int(fail), "t": time.time()}
    except ValueError:
        return                                  # ignore a broken message
    with lock:
        windows.append(w)


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message
client.connect("localhost", 1883)
client.loop_start()


def draw(fig, data):
    """Redraws the whole dashboard. `data` is a list of window dicts, oldest first.

    TODO (Ushba): replace this with the real dashboard. Requirements are in README_USHBA.md.
    """
    fig.clf()
    ax = fig.add_subplot(111)
    ax.axis("off")
    if not data:
        ax.text(0.5, 0.5, "No data yet", ha="center", va="center", fontsize=24)
        return
    last = data[-1]
    ax.text(0.5, 0.5, f"Last window: #{last['id']}  {LABELS[last['cls']]}", ha="center", va="center", fontsize=20)


fig = plt.figure("Fan monitor", figsize=(11, 6))
plt.ion()
plt.show()
try:
    while plt.fignum_exists(fig.number):
        with lock:
            data = list(windows)
        draw(fig, data)
        fig.canvas.draw_idle()
        plt.pause(0.5)
except KeyboardInterrupt:
    pass
client.loop_stop()
