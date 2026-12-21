# Learn to Offload: fan health monitor

CS-335 Internet of Things, BESE-14AB, Fall 2026.
Team: Danish Sohail, Ushba Fatima, Anoosheh Arshad, Ahmed Afzal.

## What it does

An ESP32 S3 watches a small 5V fan and names its state: normal, imbalance, obstruction, blocked or off. It climbs a "help ladder" only as far as it needs to:

1. **Vibration:** an MPU6050 taped to the fan, read 1,000 times a second. A small decision tree on the S3 decides. This is the cheapest step.
2. **Sound:** if tree 1 is unsure, the S3 powers up a MAX4466 mic for 0.25 seconds, and a second tree uses vibration plus sound.
3. **Laptop:** if it's still unsure, the S3 sends 16 summary numbers over WiFi (MQTT). A Random Forest on the laptop answers.

An INA219 measures the S3's current, so we can show how much energy each version uses.

The plan in `docs/PROJECT_PLAN.md` wins if anything here disagrees with it.

The five versions we compare:

| Version | How it decides |
|---|---|
| v1 | Vibration only. Tree 1 always decides, never climbs. |
| v2 | Every window's 12 vibration numbers go to the laptop (rf12). |
| v3 | Tree 1, then the laptop with 12 numbers (rf12) if tree 1's confidence < t. No mic. Fixed t = 0.80. |
| v4 | Full ladder: tree 1; if confidence < t, mic + tree 2; if tree 2's confidence < u, the laptop with 16 numbers (rf16). Fixed t = u = 0.80. |
| v5 | Same code as v4, with the 2 learned numbers `LEARNED_T` and `LEARNED_U` from `thresholds.h`. Our method. |

The 2 rules: **t** (rule 1) is "when is it worth listening?" and **u** (rule 2) is "when is it worth asking the laptop?". They're learned on the laptop from recorded data. The device only uses them.

## Files

| File | What it is | Owner |
|---|---|---|
| `firmware/fan_monitor/fan_monitor.ino` | Main sketch: record mode, run mode, measure mode, buttons, LEDs, the ladder | Danish |
| `firmware/fan_monitor/fan_config.h` | WiFi, laptop IP, pins, labels | Danish |
| `firmware/fan_monitor/sensors.h` | MPU6050, mic and INA219 reading | Danish |
| `firmware/fan_monitor/fan_features.h` | Turns a window into 16 summary numbers | Danish |
| `firmware/fan_monitor/net.h` | WiFi, MQTT, offloading | Danish |
| `firmware/fan_monitor/model_step1.h`, `model_step2.h` | The two trees: `int model1_predict(const float *x, float *conf)`, `int model2_predict(...)`. Don't edit by hand | made by train.py or ml/ |
| `firmware/fan_monitor/thresholds.h` | `LEARNED_T` and `LEARNED_U` for v5 (0.80 / 0.80 placeholders). Don't edit by hand | made by train.py or ml/ |
| `laptop/record.py` | Saves labelled training windows from the S3 over USB | Danish |
| `laptop/train.py` | Quick check only (numbers not used in the report): trains the trees and forests, learns t and u, writes the headers and `models/thresholds.json` | Danish |
| `laptop/ladder.py` | The v1 to v5 routing, shared by train.py and sim_device.py | Danish |
| `laptop/sim_device.py` | The virtual S3: runs v1 to v5 on simulated fans, or replays real recorded windows (`--replay`) | Danish |
| `laptop/replay_data.py` | Reads the raw windows file for replay mode (`data/windows/mafaulda_windows.npz`) | Danish |
| `laptop/energy_model.py` | Energy estimates from the part specs (mic step 0.30 s: 50 ms warm up + 0.25 s of sound) | Danish, Anoosheh |
| `laptop/fog_server.py` | Answers offloads, logs alerts and summaries, takes the typed truth | Danish |
| `laptop/evaluate.py` | Compares the 5 versions (accuracy, macro F1, energy), saves results.png | Danish |
| `laptop/dashboard.py` | Live dashboard window | Ushba |
| `laptop/fake_s3.py` | Pretends to be the S3, for testing without hardware | shared |
| `ml/` | Phase 1 to 4 software on the public datasets | Ushba |
| `laptop/common.py` | Labels and feature names shared by the scripts | shared |
| `laptop/mosquitto.conf` | Lets the S3 reach Mosquitto on the laptop | shared |
| `README_USHBA.md` | Ushba's step by step task sheet | Ushba |

## MQTT messages

All messages are plain comma separated text.

There is **no per window status message**. The S3 prints every window on USB Serial (its local log) and only uses the radio for these:

| Topic | From → to | When | Format | Example |
|---|---|---|---|---|
| `fan/features` | S3 → laptop | only at step 3 | `id,n,f1,...,fn` (n = 12 in v2 and v3, 16 in v4 and v5) | `42,16,0.012,...` |
| `fan/verdict` | laptop → S3 | answer to `fan/features` (rf12 or rf16) | `id,cls,conf` | `42,1,0.910` |
| `fan/alert` | S3 → laptop | only when the decided state changes (3 windows in a row agree) | `id,cls,conf,step` | `42,1,0.910,3` |
| `fan/summary` | S3 → laptop | every N windows (default 60, same N in all versions) | `first,last,version,n,step1,step2,step3,n_normal,n_imbalance,n_obstruction,n_blocked,n_off,fails,msgs,avg_mA,avg_ms` | `1,60,5,60,40,15,5,50,0,10,0,0,0,7,47.20,1310` |
| `fan/cmd` | laptop → S3 | when you type a command | see the commands table | `v3` |

In `fan/summary`: `step1..step3` count the windows decided by vibration, mic and laptop. `n_normal..n_off` count the answers. `fails` counts laptop answers that didn't arrive within 2 s. `msgs` counts radio messages, this summary included. `avg_mA` is the time weighted average current (`nan` without the INA219) and `avg_ms` the average window time, so **energy per window (mJ) = avg_mA × 5 × avg_ms / 1000**.

Fault numbers: 0 normal, 1 imbalance, 2 obstruction, 3 blocked, 4 off.

## Commands

Type them in the Arduino Serial Monitor, in `fog_server.py` (it forwards them on `fan/cmd`), or in `sim_device.py`.

| Command | What it does |
|---|---|
| `v1` .. `v5` | Pick the version (sends the open summary first, so a summary never mixes versions) |
| `t0.80` | Rule 1, fixed, for v3 and v4: listen (v3: ask the laptop) if tree 1's confidence < t |
| `u0.80` | Rule 2, fixed, for v4: ask the laptop if tree 2's confidence < u |
| `s60` | Summary every 60 windows |
| `x` | Run mode |
| `r` | Record mode (for record.py) |
| `m` | Measure mode: the 4 step measurements (step 8), then back to the last mode |
| `?` | Print the status line on Serial |
| `g`, `l0`..`l4` | Record mode only: start/stop recording, pick the fault label |

v5 ignores `t` and `u`: it always uses `LEARNED_T` and `LEARNED_U` from `thresholds.h`. To change them, train again and upload.

---

# Part A: build and run (Danish, with the hardware)

## 3 hour plan

| Time | What |
|---|---|
| 0:00 to 0:30 | Install everything (step 1). Solder headers while things download. |
| 0:30 to 1:00 | Wire the breadboard (step 2) |
| 1:00 to 1:15 | Upload the sketch, check the sensors (step 3) |
| 1:15 to 1:45 | Record training data (step 4) |
| 1:45 to 2:00 | Train, upload again (step 5) |
| 2:00 to 2:30 | Run mode with the laptop (step 6) |
| 2:30 to 3:00 | Run all 5 versions, make the graphs (step 7), measure mode (step 8) |

---

## Step 1: install (Mac)

**1. Arduino IDE 2.** Download it from arduino.cc/en/software, open the .dmg and drag it into Applications.

**2. ESP32 support.** In Arduino IDE:
- Open Arduino IDE > Settings. In "Additional boards manager URLs" paste:
  `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
- Open Tools > Board > Boards Manager, search **esp32**, and install **esp32 by Espressif Systems**.

**3. Libraries.** Open Tools > Manage Libraries and install:
- **Adafruit INA219** (click "Install all" so Adafruit BusIO comes too)
- **PubSubClient** by Nick O'Leary

**4. Homebrew, Python and Mosquitto.** Open the **Terminal** app and run:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

Follow the two "Next steps" lines it prints at the end (they add brew to your PATH). Then:

```bash
brew install python mosquitto
```

**5. Python packages.** In Terminal, go into the `laptop` folder. Type `cd `, drag the folder into Terminal, press Enter. Then:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Every new Terminal window needs `source .venv/bin/activate` again before running the scripts.

**6. WiFi.** University WiFi with a login page or eduroam won't work with the S3. Use your phone's hotspot for both the Mac and the S3:
- **iPhone:** turn on "Maximize Compatibility" (forces 2.4 GHz).
- **Android:** set the hotspot band to 2.4 GHz.

Connect the Mac to the hotspot, then get the Mac's IP:

```bash
ipconfig getifaddr en0
```

Put the hotspot name, password and this IP into `firmware/fan_monitor/fan_config.h`.

---

## Step 2: wiring

Solder the header pins on the MPU6050 and INA219 first. All S3 wires use the left pin row.

| Part | Pin | Goes to |
|---|---|---|
| S3 | 3V3 | Red rail |
| S3 | GND (left row, bottom) | Black rail |
| MPU6050 | VCC, GND | Red, black rail |
| MPU6050 | SDA, SCL | GPIO 8, GPIO 9 |
| MPU6050 | AD0 | Black rail |
| INA219 | VCC, GND | Red, black rail |
| INA219 | SDA, SCL | GPIO 8, GPIO 9 (same rows as the MPU6050) |
| MAX4466 | VCC | GPIO 5 |
| MAX4466 | OUT | GPIO 4 |
| MAX4466 | GND | Black rail |
| Fan | Red | S3 5V pin (for now) |
| Fan | Black | Black rail |
| Red LED | Long leg | GPIO 10 |
| Green LED | Long leg | GPIO 11 |
| Clear LED | Long leg | GPIO 12 |
| Each LED | Short leg | 220Ω resistor, then black rail |
| Buzzer | + leg (longer) | GPIO 13 |
| Buzzer | Other leg | Black rail |
| Button 1 | One side | GPIO 15, other side to black rail |
| Button 2 | One side | GPIO 16, other side to black rail |

Tape the MPU6050 flat on top of the fan frame. Put the mic next to the fan without touching it.

---

## Step 3: upload and check

1. Open `firmware/fan_monitor/fan_monitor.ino` in Arduino IDE. The other files open as tabs.
2. Plug the USB C cable into the S3 port labelled **USB**.
3. Tools menu settings:
   - Board: **ESP32S3 Dev Module**
   - USB CDC On Boot: **Enabled**
   - Flash Size: **16MB (128Mb)**
   - PSRAM: **OPI PSRAM**
   - Port: the one named `/dev/cu.usbmodem...`
4. Click Upload (the arrow).
   - If it fails to connect: hold **BOOT**, tap **RST**, let go of BOOT, and upload again. Press RST once it finishes.
   - If you use the port labelled **COM** instead, set USB CDC On Boot to **Disabled**.
5. Open the Serial Monitor (magnifier icon, top right) at **115200** baud.

You should see the lamp test (all LEDs light up, one beep), then:

```
STATUS mode=record version=5 t=0.80 u=0.80 learned_t=0.80 learned_u=0.80 ... mpu=1 ina=1 models=1/1
```

- `mpu=0`: the red LED blinks. Check the MPU6050's 4 wires and the solder.
- `ina=0`: fine for now. Current shows as `nan`.

**Close the Serial Monitor before the next step.** Only one app can use the port.

---

## Step 4: record training data

```bash
cd laptop
source .venv/bin/activate
python record.py
```

For each fault:

1. Set up the fault on the fan. Switch the fan off (pull its red wire) while you attach anything.
2. Type its number and press Enter:
   - 0 normal
   - 1 imbalance (tiny Blu Tack or tape on one blade)
   - 2 obstruction (paper strip lightly touching the blades)
   - 3 blocked (card over half the frame)
   - 4 off
3. Type `g` and press Enter (or press button 1) to start. The red LED is on while recording.
4. Wait for about **60 windows** (about 2 minutes), then press `g` again to stop.

You can also choose the fault with button 2 instead of typing (1 beep = normal, 2 = imbalance, and so on).

Type `q` to quit. The file is saved in `laptop/data/`. For a better test, record a second session later or the next day. `train.py` uses every file in `data/`.

---

## Step 5: train

```bash
python train.py
```

This is the quick check tool. It trains the trees and forests, learns t and u (the pair with the lowest energy + 1500 × error rate on a calibration split) and prints v1 to v5 on that split. It overwrites `model_step1.h`, `model_step2.h` and `thresholds.h` in the sketch folder, and writes `models/thresholds.json` for the simulator. Its numbers are not used in the report: the report uses the Phase 1 to 4 code in `ml/`. Then:

1. In Arduino IDE, close and reopen the sketch so the new tabs load.
2. Upload again.

The status line should show the new `learned_t` and `learned_u`.

If tree 1 is sure about everything (v4 and v5 never listen), the ladder has nothing to do. Record a more subtle fault, like a smaller piece of Blu Tack, and train again.

---

## Step 6: run mode with the laptop

**Terminal 1**, start the broker and leave it running:

```bash
cd laptop
$(brew --prefix)/sbin/mosquitto -c mosquitto.conf -v
```

If macOS asks whether mosquitto may accept incoming connections, click **Allow**.

**Terminal 2:**

```bash
cd laptop
source .venv/bin/activate
python fog_server.py
```

Switch the S3 to run mode. Either:
- type `x` in fog_server.py, or
- open the Arduino Serial Monitor, type `x` and press Enter, then close it.

The setting is saved, so it stays in run mode after a restart. Type `r` to go back to record mode.

The LEDs show:
- **Green:** the board decided by itself.
- **Clear:** it asked the laptop.
- **Red plus a beep:** fault detected.

fog_server.py prints each offload, each alert (`ALERT window 42: fan is now IMBALANCE`) and each summary (steps, energy per window, radio messages). Every single window is only on the S3's Serial output.

**Terminal 3 (optional), the live dashboard:**

```bash
cd laptop
source .venv/bin/activate
python dashboard.py
```

It works next to fog_server.py, because both only listen to the same messages.

---

## Step 7: compare the 5 versions

In fog_server.py:

1. Set up a fault on the fan and type its number (for example `1`). That's the "truth" used for accuracy.
2. Type `s30` so a summary comes every 30 windows, then `v1` and let it run at least one summary. Then `v2`, `v3`, `v4`, `v5`. Change the truth number only right after a summary, so each summary has one fault.
3. Repeat for every fault.

Then:

```bash
python evaluate.py --logs logs/hw
```

It prints accuracy, macro F1 (every fault counts equally), where windows were decided, radio messages and energy per window, and saves `results.png`. On the board, macro F1 is rebuilt from the per fault counts in each summary plus the truth you typed.

To change the fixed rules for v3 and v4, type for example `t0.7` or `u0.9`.

**Energy numbers** need the INA219 in the power line: USB breakout 5V → VIN+, VIN− → S3 5V, grounds shared, USB C cable unplugged. Without that, mA shows `nan` and only accuracy and offload rate are compared. **The fan must have its own power** for any energy run, otherwise the INA219 measures the fan too.

---

## Replay mode: the whole system on real recordings, no hardware

The virtual S3 plays back real MaFaulDa windows instead of simulated ones, through the real MQTT path (offloads, alerts, summaries, dashboard). It's a check before the hardware and a backup demo.

Put Ushba's `data/windows/` folder (with `mafaulda_windows.npz`, `mafaulda_index.csv`, `mafaulda_meta.json`) in the project root. It isn't in git. Then, in `laptop/` with Mosquitto running:

```bash
python train.py --replay ../data/windows/mafaulda_windows.npz --models models/mafaulda
python fog_server.py --models models/mafaulda --logs logs/replay        # its own terminal
python sim_device.py --replay ../data/windows/mafaulda_windows.npz --models models/mafaulda --experiment
python evaluate.py --logs logs/replay
python dashboard.py --models models/mafaulda                            # optional, its own terminal
```

- `train.py --replay` trains on test groups 0 to 3 and keeps group 4 for the replay. It writes only into `models/mafaulda/` (with `labels.json`), never the firmware headers or the fan models.
- The experiment plays every group 4 window once per version, so all 5 versions see the same windows.
- Label names come with the data: MaFaulDa has normal, imbalance, misalignment. Summaries keep their 5 count slots; the last 2 stay 0.
- Without `--experiment`, it runs in real time: type `0`, `1` or `2` to switch the fault being played back.
- "Radio messages per 100 windows" here counts offloads, alerts and summaries. Ushba's report counts offloads only, so compare it with the laptop %.

---

## Step 8: measure mode (the 4 step measurements)

These check the software's energy estimates in `laptop/energy_model.py`. Fan on its own power, INA219 in the line, fog_server.py running.

Type `m` (Serial Monitor or fog_server.py). The S3 turns WiFi on and runs:

| | What | How many |
|---|---|---|
| a | vibration only window (1 s capture, 12 numbers, tree 1) | 20 |
| b | mic step (50 ms warm up, 0.25 s of sound, tree 2) | 20 |
| c | laptop round trip (16 numbers, wait for the answer) | 20 |
| d | idle with WiFi on | 20 s |

It prints one line each on Serial, in this shape (your numbers go where the x's are):

```
MEASURE a vibration window       runs 20  avg xx.x mA  avg xxxx ms
MEASURE b mic step               runs 20  avg xx.x mA  avg xxxx ms
MEASURE c laptop round trip      runs 20  avg xx.x mA  avg xxx ms
MEASURE d idle, WiFi on          runs 1  avg xx.x mA  avg 20000 ms
```

If the laptop doesn't answer some round trips, line c ends with `(N no answer)`. Without MQTT, line c says `skipped`.

The current is time weighted. Then it goes back to the mode it was in. Copy the 4 lines into the report and give them to Anoosheh for `energy_model.py`.

---

---

# Part B: the dashboard (Ushba, no hardware)

About 30 minutes. The full task sheet with the checklist is in **README_USHBA.md**. In short:

1. Clone the repo and make a branch: `git checkout -b ushba/dashboard`.
2. Install Python and Mosquitto (Mac or Windows steps are in her sheet), then `pip install -r laptop/requirements.txt`.
3. Run three windows inside `laptop/`:
   - Mosquitto
   - `python fake_s3.py`
   - `python dashboard.py`
4. Finish the `draw()` function in `dashboard.py`. It must show:
   - the current fault (green for normal, red for a fault, grey "No data" after 5 s)
   - who decided, with confidence
   - the version
   - the offload rate
   - the average current (or "n/a")
   - a chart of the last 60 windows
5. Test it against `fake_s3.py`, `fake_s3.py --nan` and `fake_s3.py --version 2`, and check that stopping the fake board doesn't crash it.
6. Push the branch with a screenshot (`laptop/dashboard.png`) and open a Pull Request.

`fake_s3.py` sends exactly the same `fan/alert`, `fan/summary` and `fan/features` messages as the real S3, so a dashboard that passes these tests works with the real board with no changes.

---

# Git workflow

**Danish, once:**

1. Create an empty private repo on GitHub, then from the project folder:

```bash
git init
git add .
git commit -m "Fan monitor: firmware and laptop scripts"
git branch -M main
git remote add origin <repo-url>
git push -u origin main
```

2. On GitHub, open the repo's Settings > Collaborators and add Ushba (and the others).

**Everyone:**

- Work on your own branch: `git checkout -b <name>/<task>`.
- Push it and open a Pull Request into `main`. Danish reviews and merges.
- Only change the files you own (see the Files table). Ask before changing a shared file.

**Danish, when Ushba's Pull Request is in:**

```bash
git checkout main
git pull
cd laptop
python dashboard.py
```

**Don't commit** `.venv/`, `data/`, `logs/`, `models/` or `__pycache__/`. The `.gitignore` already skips them. Share recordings separately, for example on a shared drive, if someone else needs them.

---

## Fixes

- **`MQTT: can't reach`:**
  - Mosquitto isn't running, or MQTT_HOST in fan_config.h is wrong (run `ipconfig getifaddr en0` again; hotspot IPs can change).
  - Or the Mac firewall blocked it: System Settings > Network > Firewall.
- **`WiFi: not connected`:** the hotspot isn't 2.4 GHz, or the name or password has a typo.
- **record.py says "No S3 found":** close the Arduino Serial Monitor, check the cable carries data, then run `ls /dev/cu.*`.
- **Upload stuck at "Connecting...":** use the BOOT and RST trick from step 3.
- **Laptop missed:** the laptop took more than 2 s to answer. Check fog_server.py is running.
- **`Skipped a bad message` in fog_server.py:** a message didn't match the formats above. The server keeps running. Check the board and fake_s3.py are on the same version of the code.
