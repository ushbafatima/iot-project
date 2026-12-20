"""Records labelled training windows from the S3 over USB.

Run:  python record.py
Then type commands and press Enter:
  0..4   pick the fault you're about to record (0 normal, 1 imbalance, 2 obstruction, 3 blocked, 4 off)
  g      start / stop recording (or press button 1 on the breadboard)
  q      quit
Each window takes about 2 seconds. Aim for at least 60 windows per fault.
"""
import csv
import os
import sys
import threading
import time
from collections import Counter

import serial

from common import FEATURES, LABELS, find_port

port = sys.argv[1] if len(sys.argv) > 1 else find_port()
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


threading.Thread(target=keyboard, daemon=True).start()

while running:
    line = ser.readline().decode(errors="ignore").strip()
    if not line:
        continue
    if not line.startswith("D,"):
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
    print(f"\r{state} [{LABELS[label]:<11}]  {summary}   ", end="", flush=True)

f.close()
print(f"\nSaved {sum(counts.values())} windows to {path}")
