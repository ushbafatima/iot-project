"""Records labelled training windows from the S3 over USB.

Guided (easiest):  python record.py --guide
  Walks through the 5 fan setups in order. For each: set up the fan, press Enter,
  it records --windows windows (default 60, about 80 s) and stops by itself.

By hand:  python record.py
Then type commands and press Enter:
  0..4   pick the fault you're about to record (0 normal, 1 imbalance, 2 obstruction, 3 blocked, 4 off)
  g      start / stop recording (or press button 1 on the breadboard)
  q      quit
Each window takes a bit over 1 second. Aim for at least 60 windows per fault.

Either way, a port can be given first, e.g.  python record.py COM5 --guide
"""
import csv
import os
import sys
import threading
import time
from collections import Counter

import serial

from common import FEATURES, LABELS, find_port

args = [a for a in sys.argv[1:] if not a.startswith("--")]
GUIDE = "--guide" in sys.argv
WINDOWS = 60
for a in sys.argv[1:]:
    if a.startswith("--windows="):
        WINDOWS = int(a.split("=", 1)[1])
port = args[0] if args else find_port()
ser = serial.Serial(port, 115200, timeout=1)
time.sleep(0.5)
ser.write(b"r\n")  # make sure the S3 is in record mode

os.makedirs("data", exist_ok=True)
path = time.strftime("data/rec_%Y%m%d_%H%M%S.csv")
f = open(path, "w", newline="")
w = csv.writer(f)
w.writerow(["time", "label"] + FEATURES)
counts = Counter()
running = True

print(f"Connected to {port}. Saving to {path}")
if not GUIDE:
    print("Type 0-4 to pick a fault, g to start or stop, q to quit.\n")


def keyboard():
    global running
    for line in sys.stdin:
        cmd = line.strip()
        if cmd == "q":
            running = False
            break
        if cmd.isdigit() and int(cmd) < len(LABELS):
            cmd = "l" + cmd
            print(f"Label set to {LABELS[int(cmd[1:])]}")
        if cmd:
            ser.write((cmd + "\n").encode())


# How to set the fan up for each label, in recording order.
SETUPS = [
    "NORMAL: fan running, nothing attached. Wait about 5 s after switching it on.",
    "IMBALANCE: fan OFF, stick a small piece of tape or Blu Tack on ONE blade, then fan on. Wait about 5 s.",
    "OBSTRUCTION: fan OFF, take the tape off, fix a paper strip so it lightly touches the blades, then fan on. Wait about 5 s.",
    "BLOCKED: fan OFF, remove the paper, put a card over half of the fan, then fan on. Wait about 5 s.",
    "OFF: remove the card and switch the fan off.",
]


def guide():
    global running
    line = "=" * 60
    print(f"\n{line}\nGUIDED RECORDING: {len(LABELS)} setups, {WINDOWS} windows each (about {WINDOWS * 1.3 / 60:.0f} min each)")
    print(f"While it records: red LED on, don't touch the fan, the sensor or the wires.\n{line}")
    for i, label in enumerate(LABELS):
        print(f"\n\n### STEP {i + 1} of {len(LABELS)}: {label.upper()} ###\n")
        print("  " + (SETUPS[i] if i < len(SETUPS) else f"Set the fan up as '{label}'."))
        input("\n  >>> Press Enter to START recording... ")
        ser.write(f"l{i}\n".encode())
        time.sleep(0.3)
        start = counts[i]
        ser.write(b"g\n")                                  # start: red LED on, 1 beep
        print(f"\n  RECORDING {label.upper()}. Hands off.")
        while running and counts[i] - start < WINDOWS:
            n = counts[i] - start
            bar = "#" * (n * 30 // WINDOWS)
            print(f"\r  [{bar:<30}] {n}/{WINDOWS} windows", end="", flush=True)
            time.sleep(0.5)
        ser.write(b"g\n")                                  # stop: 2 beeps
        time.sleep(1.5)
        print(f"\r  [{'#' * 30}] {counts[i] - start}/{WINDOWS} windows")
        print(f"  DONE: {label} recorded. You can touch the fan again.")
    print(f"\n{line}\nALL {len(LABELS)} SETUPS RECORDED.\n{line}")
    running = False


threading.Thread(target=guide if GUIDE else keyboard, daemon=True).start()

while running:
    line = ser.readline().decode(errors="ignore").strip()
    if not line:
        continue
    if not line.startswith("D,"):
        if not GUIDE:                                  # the guide prints its own messages
            print(line)
        continue
    parts = line.split(",")
    if len(parts) != 3 + len(FEATURES):
        continue
    rec, label = int(parts[1]), int(parts[2])
    if rec:
        w.writerow([f"{time.time():.2f}", label] + parts[3:])
        f.flush()
        counts[label] += 1
    summary = "  ".join(f"{LABELS[i]} {counts[i]}" for i in range(len(LABELS)))
    state = "RECORDING" if rec else "paused   "
    if not GUIDE:
        print(f"\r{state} [{LABELS[label]:<11}]  {summary}   ", end="", flush=True)

f.close()
print(f"\nSaved {sum(counts.values())} windows to {path}")
print("  " + "  ".join(f"{LABELS[i]} {counts[i]}" for i in range(len(LABELS))))
