# Learn to Offload: fan health monitor

CS-335 Internet of Things, BESE-14AB, Fall 2026.
Team: Danish Sohail, Ushba Fatima, Anoosheh Arshad, Ahmed Afzal.
Repo: https://github.com/ushbafatima/iot-project

## The idea

We split the work between an **edge node** (an ESP32 S3 on the fan) and a **fog node** (the laptop). The laptop is more powerful, but the edge has to send data to use it, and **WiFi transmission is what drains the battery most**. So:

- The edge makes the decision itself whenever it can.
- It only sends data to the laptop when it really can't decide.
- It doesn't report every window. It only sends an **alert** when the fan's state changes, and a small **summary** once in a while.
- **When to climb is learned, not fixed.** A tiny model on the edge learns when its own answer is likely to be wrong, and only then pays for the mic or the radio.

The edge names the fan's state: **normal, imbalance, obstruction, blocked or off**.

We build it in two phases:

1. **Software phase:** everything runs on the laptop. A virtual edge node makes realistic fan signals and runs the same logic as the firmware.
2. **Hardware phase:** the same models go onto the real ESP32 S3 and fan, as the proof of concept.

---

## How a window is decided: the help ladder

One **window** is one second of watching the fan.

| Step | Where | What happens | Cost |
|---|---|---|---|
| 1. Vibration | Edge | MPU6050 on the fan, 1,000 readings in 1 s. 12 summary numbers go into **tree 1**. | Lowest, always paid |
| 2. Mic | Edge | Only if the policy says climb. The MAX4466 mic turns on for 0.25 s and adds 4 sound numbers. **Tree 2** decides using all 16. | Small extra |
| 3. Laptop | Fog | Only if the policy says climb again. The 16 numbers go over WiFi (MQTT) and a **Random Forest** answers. | Highest: the radio |

### The learned offload policy

After each tree answers, a **gate** (a tiny logistic model, 5 inputs) estimates the **chance that answer is wrong**. It looks at:

- the tree's confidence,
- how far ahead the top answer is over the second best,
- a few cheap numbers the edge already has (shake strength, roughness, mic loudness).

The edge climbs only if that chance is above a **cutoff**.

`train.py` learns the gates on data the trees never saw. Then it picks the cutoffs that minimise:

> energy per window + λ × mistakes

λ ("lam") says how bad one wrong answer is, in mJ. The default is 1,500 mJ. A higher λ means more careful (climbs more); a lower λ means more frugal.

### What goes over WiFi

| Message | When | Why |
|---|---|---|
| `fan/features` | Only for an offload (step 3) | The laptop needs the numbers to decide |
| `fan/alert` | When the fan's state changes (after 3 windows agree) | Someone needs to know about a fault |
| `fan/summary` | Once every 60 windows (about a minute) | Counts, energy and offloads, for monitoring |

Nothing is sent per window. The edge keeps its own per window log: the simulator writes a file, and the real board prints on USB.

### The four versions we compare

| Version | What it does |
|---|---|
| v1 | Edge only: vibration, never climbs |
| v2 | Laptop only: every window's vibration numbers go to the laptop |
| v3 | Ladder with a fixed rule: climb if confidence < 80% |
| **v4** | **Ladder with the learned policy (our method)** |

### Results so far (software phase, simulated)

These are 500 windows on a simulated fan the models never saw, 100 per fault:

| Version | Accuracy | Decided on the edge | Sent to laptop | Radio messages per 100 windows | Energy per window |
|---|---|---|---|---|---|
| v1 Edge only | 85.0% | 100% | 0% | 4 | 228 mJ |
| v2 Laptop only | 95.2% | 0% | 100% | 103 | 388 mJ |
| v3 Fixed 80% rule | 95.8% | 93% | 6.8% | 9 | 263 mJ |
| **v4 Learned policy** | **96.2%** | **90%** | **9.6%** | **12** | **273 mJ** |

- **v4 vs v2:** v4 is as accurate as sending everything to the laptop, uses about 30% less energy, and sends about 88% fewer radio messages.
- **v4 vs v3 on this one fan:** about the same, slightly more accurate for slightly more energy.
- **On 12 unseen fans (3,600 windows),** the learned policy reached 94.1% while sending 8.8% to the laptop. The fixed rule gets about 92% at that energy, and needs 30% offloads to pass 94%.

`models/policy_tradeoff.png` shows the full accuracy vs energy curve for both rules.

**Be honest about these numbers in the report:**
- **Energy figures are estimates** from datasheet currents (`energy_model.py`). The hardware phase measures them with the INA219.
- **The fault signals are modelled** (`sim_signals.py`). The hardware phase checks the method on a real fan.

---

## What's in the repo

```
firmware/fan_monitor/       the real edge node (hardware phase)
  fan_monitor.ino             record mode, run mode, the ladder, alerts, summaries, LEDs, buttons
  fan_config.h                WiFi, laptop IP, pins, defaults
  sensors.h                   MPU6050, mic and INA219 reading
  fan_features.h              turns a window into 16 numbers
  net.h                       WiFi, MQTT, offloading
  model_step1.h, _step2.h     tree 1 and tree 2     (written by train.py)
  policy.h                    the learned gates and cutoffs (written by train.py)

laptop/
  sim_signals.py              realistic vibration and sound for each fault   (software phase)
  sim_features.py             Python copy of fan_features.h (checked: identical numbers)
  energy_model.py             estimated energy of each step
  generate_data.py            simulated training data from 9 fans
  sim_device.py               the virtual edge node
  ladder.py                   the ladder and policy logic, shared by train.py and sim_device.py
  record.py                   records real training data from the board     (hardware phase)
  train.py                    trains the trees, the forests and the OFFLOAD POLICY
  fog_server.py               the fog node: answers offloads, logs alerts and summaries
  evaluate.py                 compares the 4 versions, makes results.png
  dashboard.py                live dashboard (Ushba)
  fake_s3.py                  fake edge for building the dashboard without models
  common.py, mosquitto.conf, requirements.txt

README_USHBA.md             Ushba's dashboard task sheet
```

---

# Phase 1: software (no hardware)

## 1. Install (Mac, once)

**Homebrew.** Skip if `brew --version` already works:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

Run the two "Next steps" lines it prints.

**Python and Mosquitto, then the project's packages:**

```bash
brew install python mosquitto
cd path/to/iot-project/laptop
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Every new terminal needs `cd .../laptop` and `source .venv/bin/activate`. The Arduino IDE isn't needed in this phase.

## 2. Make data and train (about 1 minute)

```bash
python generate_data.py
python train.py --data "data/sim_*.csv"
```

`generate_data.py` simulates 9 fans, each with its own speed and mounting, 80 windows per fault.

`train.py`:
1. Trains the trees on 6 fans.
2. Learns the policy on the other 3.
3. Prints how the learned policy compares with the fixed rule.
4. Saves everything to `models/` and writes `model_step1.h`, `model_step2.h` and `policy.h` into the firmware folder.

Look at `models/policy_tradeoff.png`. To try a different λ: `python train.py --data "data/sim_*.csv" --lam 800`.

## 3. Run the experiment (3 terminals, all in `laptop/`)

**Terminal 1, the broker.** Leave it running.

```bash
$(brew --prefix)/sbin/mosquitto -c mosquitto.conf -v
```

**Terminal 2, the fog node:**

```bash
source .venv/bin/activate
python fog_server.py
```

**Terminal 3, the edge node, full experiment:**

```bash
source .venv/bin/activate
python sim_device.py --experiment
```

It runs all 4 versions on all 5 faults, 100 windows each, on a fan the models never saw. It takes under a minute. Then:

```bash
python evaluate.py --logs logs/sim
```

It prints the comparison table and accuracy by fault, and saves `logs/sim/results.png`.

To run it again from scratch, delete `logs/sim/` first.

## 4. Live demo (for the dashboard and the presentation)

Keep terminals 1 and 2 running. In terminal 3:

```bash
python sim_device.py --summary 10
```

It runs in real time, one window per second. Type and press Enter:

| Type | What it does |
|---|---|
| `0` to `4` | Puts that fault on the simulated fan (0 normal, 1 imbalance, 2 obstruction, 3 blocked, 4 off) |
| `v1` to `v4` | Switch version |
| `t0.70` | Change the v3 fixed threshold |
| `s10` / `s60` | Summary every 10 / 60 windows |
| `q` | Quit |

Watch terminal 2: it prints only when the edge talks (an OFFLOAD, an ALERT, a SUMMARY). Long quiet stretches are the edge doing its job.

**Terminal 4, the dashboard:**

```bash
source .venv/bin/activate
python dashboard.py
```

---

# Phase 2: hardware (proof of concept)

The same logic, on the real ESP32 S3 with the 40 mm 5V fan.

## 1. Arduino IDE

1. Download **Arduino IDE 2** from arduino.cc/en/software.
2. Open Settings. In "Additional boards manager URLs" add:
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
3. Open the Boards Manager and install **esp32 by Espressif Systems**.
4. Open Manage Libraries and install:
   - **Adafruit INA219** ("Install all")
   - **PubSubClient** by Nick O'Leary

## 2. WiFi

Use a phone hotspot at 2.4 GHz (iPhone: turn on "Maximize Compatibility"). University WiFi with a login page won't work.

Connect the Mac to it, run `ipconfig getifaddr en0`, and put the hotspot name, password and IP into `firmware/fan_monitor/fan_config.h`. Then keep the password out of Git:

```bash
git update-index --skip-worktree firmware/fan_monitor/fan_config.h
```

## 3. Wiring

Solder the MPU6050 and INA219 headers first. All S3 wires use the left pin row.

| Part | Pin | Goes to |
|---|---|---|
| S3 | 3V3 / GND (left row) | Red rail / black rail |
| MPU6050 | VCC, GND, SDA, SCL, AD0 | Red rail, black rail, GPIO 8, GPIO 9, black rail |
| INA219 | VCC, GND, SDA, SCL | Red rail, black rail, GPIO 8, GPIO 9 |
| MAX4466 mic | VCC, OUT, GND | GPIO 5, GPIO 4, black rail |
| Fan | Red, black | S3 5V pin, black rail |
| LEDs, long leg | Red, green, clear | GPIO 10, GPIO 11, GPIO 12 |
| LEDs, short leg | Each through a 220Ω resistor | Black rail |
| Buzzer | + leg (longer), other leg | GPIO 13, black rail |
| Button 1, button 2 | One side, other side | GPIO 15 / GPIO 16, black rail |

Tape the MPU6050 flat on the fan frame. Put the mic next to the fan, not touching it.

**For energy measurement** the INA219 goes in the power line:
- A USB A breakout plugged into the laptop: its 5V goes to VIN+, VIN− goes to the S3's 5V pin, and GND goes to GND.
- The fan's red wire moves to the breakout's 5V.
- The USB C cable is unplugged from the S3.

## 4. Upload

1. Open `firmware/fan_monitor/fan_monitor.ino` in the Arduino IDE.
2. Tools menu:
   - Board: **ESP32S3 Dev Module**
   - USB CDC On Boot: **Enabled**
   - Flash Size: **16MB**
   - PSRAM: **OPI PSRAM**
   - Port: `/dev/cu.usbmodem...`
3. Click Upload. If it hangs at "Connecting...", hold BOOT, tap RST, let go of BOOT and try again.
4. Open the Serial Monitor at 115200.

You should see:

```
STATUS mode=record version=4 ... mpu=1 ina=1 models=1/1 policy=1
```

The simulated models from phase 1 are already in the firmware, so the board can run the ladder straight away.

## 5. Record real data and retrain

Close the Serial Monitor first, then:

```bash
python record.py
```

1. Set up a fault and type its number (0 to 4).
2. Type `g` (or press button 1) to start recording.
3. After about 60 windows, type `g` again to stop.
4. Repeat for each fault, then `q`.

Record two or three sessions so the policy has calibration data. Then train on the real data:

```bash
python train.py --data "data/rec_*.csv"
```

Reopen the sketch in the Arduino IDE and upload again.

## 6. Run it

Terminal 1: Mosquitto. Terminal 2:

```bash
python fog_server.py --logs logs/hw
```

Type `x` to put the board in run mode (the setting is saved). Then in fog_server.py:
- Type the true fault number (0 to 4) whenever you change the fan. The board doesn't know the truth, so summaries are scored with what you type.
- Type `v1` to `v4` to switch versions, and `s10` for faster summaries during testing.

The LEDs show:
- **Green:** decided on the edge.
- **Clear:** asked the laptop.
- **Red plus a beep:** fault detected.

Then:

```bash
python evaluate.py --logs logs/hw
```

Put the INA219's measured currents into `energy_model.py`, retrain, and run the phase 1 experiment again, to compare the simulated and real energy.

---

## Message formats

Plain comma separated text.

| Topic | Direction | Format |
|---|---|---|
| `fan/features` | edge → fog | `id,n,f1,...,fn` (n = 12 for v2, 16 for the ladder) |
| `fan/verdict` | fog → edge | `id,cls,conf` |
| `fan/alert` | edge → fog | `id,cls,conf` |
| `fan/summary` | edge → fog | `first,last,version,n,step1,step2,step3,n_normal,n_imbalance,n_obstruction,n_blocked,n_off,mJ,fails,msgs` |
| `fan/cmd` | fog → edge | `v1`..`v4`, `t0.80`, `s60`, `x` (run), `r` (record) |

`cls` is 0 normal, 1 imbalance, 2 obstruction, 3 blocked, 4 off.

---

## Team

| Who | Part |
|---|---|
| Danish | Edge firmware, hardware, simulator, training, offload policy, fog server |
| Ushba | Live dashboard (`dashboard.py`), see README_USHBA.md |
| Anoosheh, Ahmed | To be assigned |

## Git

- `main` always works. Each person works on their own branch (`danish/hardware`, `ushba/dashboard`) and opens a Pull Request into `main`.
- Only change the files you own. Ask before changing a shared file.
- Don't commit `.venv/`, `data/`, `logs/` or `models/`. The `.gitignore` skips them, and anyone can recreate them with `generate_data.py` and `train.py`.

```bash
git checkout main && git pull
git checkout -b yourname/task
git add <files>
git commit -m "What you did"
git push -u origin yourname/task
```

## Fixes

- **`Connection refused`:** Mosquitto (terminal 1) isn't running.
- **`No such file: models/...`:** run `train.py` first.
- **Experiment numbers look doubled:** delete `logs/sim/` and run again.
- **`ModuleNotFoundError`:** run `source .venv/bin/activate` in that terminal.
- **Board: `MQTT: can't reach`:**
  - Mosquitto isn't running, or the IP in `fan_config.h` is out of date.
  - Or the Mac firewall blocked it: System Settings > Network > Firewall.
- **Board: `WiFi: not connected`:** the hotspot isn't 2.4 GHz, or there's a typo in the name or password.
- **record.py: "No S3 found":** close the Arduino Serial Monitor.
