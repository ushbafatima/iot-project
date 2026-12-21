"""Live dashboard for the fan monitor.

The edge only talks when it has to, so the dashboard shows those messages:
  fan/alert    id,cls,conf,step                         the decided state changed -> the big status
  fan/summary  first,last,version,n,step1,step2,step3,n_normal,n_imbalance,n_obstruction,n_blocked,n_off,
               fails,msgs,avg_mA,avg_ms                 every N windows -> the numbers and the chart
  fan/features id,n,f1..fn  +  fan/verdict id,cls,conf  an offload and the laptop's answer -> the offload list
Silence is normal: it means the edge is deciding by itself.

Run (with Mosquitto running):
  python dashboard.py
  python dashboard.py --save dashboard.png     also saves a screenshot every time it redraws
  python dashboard.py --models models/mafaulda replay mode: label names from that folder's labels.json
Press s in the window to save dashboard.png.
"""
import argparse
import math
import threading
import time
from collections import deque

import matplotlib.pyplot as plt
import paho.mqtt.client as mqtt

from common import N_SLOTS, load_labels

STEP_NAMES = {1: "vibration", 2: "vibration + mic", 3: "the laptop"}
N_SUMMARY = 7 + N_SLOTS + 4              # 16 fields, whatever the labels
OFFLOAD_TIMEOUT = 2.5                    # s: the edge gives up after 2 s, so after this it's "no answer"

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="localhost")
ap.add_argument("--save", default=None, help="save a screenshot to this file on every redraw")
ap.add_argument("--models", default="models", help="where labels.json is (replay: e.g. models/mafaulda)")
args = ap.parse_args()
LABELS = load_labels(args.models)        # the fan's 5, or the replay data's own names

# Everything the dashboard knows. draw() gets a copy of this dict.
data = {
    # last alert: {"id": 122, "cls": 3, "conf": 0.97, "step": 1, "t": arrival time} or None
    "alert": None,
    # last 30 summaries, oldest first. Each one:
    # {"first": 61, "last": 120, "version": 5, "n": 60,
    #  "steps": [40, 15, 5]  (decided by vibration, mic, laptop),
    #  "counts": [50, 0, 10, 0, 0]  (windows per fault, same order as LABELS),
    #  "fails": 0, "msgs": 7 (radio messages), "avg_mA": 47.2 (may be nan), "avg_ms": 1310.0, "t": arrival time}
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


def parse_cls(v):
    c = int(v)
    if not 0 <= c < len(LABELS):
        raise ValueError(f"unknown class {c}")
    return c


def on_message(client, userdata, msg):
    now = time.time()
    try:
        p = msg.payload.decode().strip().split(",")
        if msg.topic == "fan/alert":
            if len(p) != 4:
                raise ValueError("alert needs id,cls,conf,step")
            item = {"id": int(p[0]), "cls": parse_cls(p[1]), "conf": float(p[2]), "step": int(p[3]), "t": now}
        elif msg.topic == "fan/summary":
            if len(p) != N_SUMMARY:
                raise ValueError(f"summary needs {N_SUMMARY} fields")
            k = 7 + N_SLOTS
            item = {"first": int(p[0]), "last": int(p[1]), "version": int(p[2]), "n": int(p[3]),
                    "steps": [int(v) for v in p[4:7]], "counts": [int(v) for v in p[7:k]],
                    "fails": int(p[k]), "msgs": int(p[k + 1]),
                    "avg_mA": float(p[k + 2]), "avg_ms": float(p[k + 3]), "t": now}
            if item["n"] <= 0:
                raise ValueError("summary with n = 0")
        elif msg.topic == "fan/features":
            item = {"id": int(p[0]), "n": int(p[1]), "t": now, "cls": None, "conf": None}
        elif msg.topic == "fan/verdict":
            item = (int(p[0]), parse_cls(p[1]), float(p[2]))
        else:
            return
        with lock:
            data["last_heard"] = now
            if msg.topic == "fan/alert":
                data["alert"] = item
            elif msg.topic == "fan/summary":
                s = data["summaries"]
                if s and item["first"] <= s[-1]["last"]:     # window ids went back: the edge restarted
                    s.clear()
                s.append(item)
            elif msg.topic == "fan/features":
                data["offloads"].append(item)
            else:
                wid, cls, conf = item
                for o in reversed(data["offloads"]):           # newest unanswered offload with this id
                    if o["id"] == wid and o["cls"] is None:
                        o["cls"], o["conf"] = cls, conf
                        break
    except Exception as e:                                    # never let a broken message stop the dashboard
        print(f"Ignored a bad message on {msg.topic}: {e}")


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message
client.connect(args.host, 1883)
client.loop_start()

GREEN, RED, GREY, BLUE, PURPLE = "#1e9e4a", "#d63a2f", "#8a8a8a", "#2f6fd6", "#8e44ad"


def energy_per_window(s):
    """mJ per window from a summary, or nan."""
    return s["avg_mA"] * 5 * s["avg_ms"] / 1000


def box(ax, title):
    ax.axis("off")
    ax.text(0, 1, title, transform=ax.transAxes, fontsize=11, color=GREY, va="top", fontweight="bold")


def draw(fig, d):
    """Redraws the whole dashboard from d (a copy of `data`)."""
    now = time.time()
    fig.clf()
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.15, 1.25], hspace=0.45, wspace=0.25)

    # ---------- 1. fan state, big ----------
    ax = fig.add_subplot(gs[0, :2])
    box(ax, "FAN STATE")
    a = d["alert"]
    if a is None:
        ax.text(0.5, 0.45, "Waiting for the first alert", transform=ax.transAxes,
                ha="center", va="center", fontsize=26, color=GREY)
    else:
        color = GREEN if a["cls"] == 0 else RED
        ax.text(0.5, 0.55, LABELS[a["cls"]].upper(), transform=ax.transAxes,
                ha="center", va="center", fontsize=44, fontweight="bold", color=color)
        ax.text(0.5, 0.12, f"since window {a['id']}   ({a['conf']:.0%} sure, decided by "
                f"{STEP_NAMES.get(a['step'], 'step ' + str(a['step']))})",
                transform=ax.transAxes, ha="center", va="center", fontsize=13)

    # ---------- 2. last heard ----------
    ax = fig.add_subplot(gs[0, 2])
    box(ax, "LAST HEARD")
    if d["last_heard"] is None:
        ax.text(0.5, 0.5, "no messages yet", transform=ax.transAxes, ha="center", va="center",
                fontsize=18, color=GREY)
    else:
        ago = now - d["last_heard"]
        ax.text(0.5, 0.55, f"{ago:.0f} s ago", transform=ax.transAxes, ha="center", va="center", fontsize=26)
    ax.text(0.5, 0.12, "Silence is normal: the ESP32 is deciding on its own",
            transform=ax.transAxes, ha="center", va="center", fontsize=9.5, color=GREY)

    # ---------- 3. latest summary ----------
    ax = fig.add_subplot(gs[1, :2])
    box(ax, "LATEST SUMMARY")
    if not d["summaries"]:
        ax.text(0.5, 0.45, "No summary yet", transform=ax.transAxes, ha="center", va="center",
                fontsize=16, color=GREY)
    else:
        s = d["summaries"][-1]
        n = s["n"]
        e = energy_per_window(s)
        energy = "n/a" if math.isnan(e) else f"{e:.0f} mJ"
        lines = [
            f"Version V{s['version']}     windows {s['first']}-{s['last']} ({n} windows)",
            f"Decided by   vibration {100 * s['steps'][0] / n:.0f}%    mic {100 * s['steps'][1] / n:.0f}%    "
            f"laptop {100 * s['steps'][2] / n:.0f}%",
            f"Energy per window   {energy}",
            f"Radio messages per 100 windows   {100 * s['msgs'] / n:.0f}"
            + (f"     (laptop didn't answer {s['fails']}x)" if s["fails"] else ""),
        ]
        for i, line in enumerate(lines):
            ax.text(0.02, 0.76 - 0.2 * i, line, transform=ax.transAxes, va="center", fontsize=13,
                    fontweight="bold" if i == 0 else "normal")

    # ---------- 4. recent offloads ----------
    ax = fig.add_subplot(gs[1, 2])
    box(ax, "RECENT OFFLOADS")
    offs = d["offloads"][-5:][::-1]                          # newest first
    if not offs:
        ax.text(0.5, 0.45, "none yet", transform=ax.transAxes, ha="center", va="center", fontsize=14, color=GREY)
    for i, o in enumerate(offs):
        if o["cls"] is not None:
            text, color = f"window {o['id']} \u2192 {LABELS[o['cls']]} ({o['conf']:.0%})", "black"
        elif now - o["t"] < OFFLOAD_TIMEOUT:
            text, color = f"window {o['id']} \u2192 waiting for laptop...", BLUE
        else:
            text, color = f"window {o['id']} \u2192 no answer", RED
        ax.text(0.02, 0.76 - 0.17 * i, text, transform=ax.transAxes, va="center", fontsize=12, color=color)

    # ---------- 5. chart over the summaries ----------
    ax = fig.add_subplot(gs[2, :])
    ax.set_title("Sent to the laptop, per summary", fontsize=11, loc="left", color=GREY, fontweight="bold")
    ax.set_xlabel("window number (last window of each summary)")
    ax.set_ylabel("% sent to the laptop", color=BLUE)
    ax.set_ylim(-5, 105)
    ax.grid(alpha=0.3)
    if not d["summaries"]:
        ax.text(0.5, 0.5, "The chart starts with the first summary", transform=ax.transAxes,
                ha="center", va="center", fontsize=12, color=GREY)
        return
    xs = [s["last"] for s in d["summaries"]]
    ax.plot(xs, [100 * s["steps"][2] / s["n"] for s in d["summaries"]], "o-", color=BLUE, label="% to laptop")
    energies = [energy_per_window(s) for s in d["summaries"]]
    ax2 = ax.twinx()
    ax2.set_ylabel("energy per window (mJ)", color=PURPLE)
    pts = [(x, e) for x, e in zip(xs, energies) if not math.isnan(e)]
    if pts:
        ax2.plot([p[0] for p in pts], [p[1] for p in pts], "s--", color=PURPLE, label="mJ per window")
        top = max(p[1] for p in pts)
        ax2.set_ylim(0, top * 1.15)
    else:
        ax2.set_yticks([])
        ax2.text(0.99, 0.92, "energy n/a (no power meter)", transform=ax.transAxes, ha="right",
                 fontsize=10, color=PURPLE)
    # mark where the version changed
    prev = None
    for s in d["summaries"]:
        if s["version"] != prev:
            ax.axvline(s["first"], color=GREY, ls=":", lw=1)
            ax.text(s["first"], 101, f" V{s['version']}", fontsize=9, color=GREY, va="bottom")
            prev = s["version"]
    ax.set_xlim(min(s["first"] for s in d["summaries"]) - 1, max(xs) + 1)


def on_key(event):
    if event.key == "s":
        fig.savefig("dashboard.png", dpi=110)
        print("Saved dashboard.png")


fig = plt.figure("Fan monitor", figsize=(13, 8))
fig.canvas.mpl_connect("key_press_event", on_key)
plt.ion()
plt.show()
try:
    while plt.fignum_exists(fig.number):
        with lock:
            snapshot = {"alert": dict(data["alert"]) if data["alert"] else None,
                        "summaries": [dict(s) for s in data["summaries"]],
                        "offloads": [dict(o) for o in data["offloads"]],
                        "last_heard": data["last_heard"]}
        try:
            draw(fig, snapshot)
        except Exception as e:                                # a drawing bug never closes the window
            print(f"Draw error: {e}")
        fig.canvas.draw_idle()
        if args.save:
            fig.savefig(args.save, dpi=110)
        plt.pause(0.5)
except KeyboardInterrupt:
    pass
client.loop_stop()
