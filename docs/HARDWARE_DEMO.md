# Hardware demo: what we built, what we found, how to run it

The software proof (Phases 1 to 4, MaFaulDa) is the main result. This page is the **proof of concept on a real fan** (Phase 5): the setup that works, what we learned, and how to run the demo. Everything here was tested live on 2026-12-24.

---

## 1. The short version

- The board tells **3 states** of a small 5 V fan live: **normal**, **obstruction** (a paper strip scratching the blades) and **off**.
- It uses the same help ladder as the software: tree 1 (vibration) → tree 2 (vibration + 0.25 s of sound) → the laptop's Random Forest over MQTT.
- V1 to V5 all run on the board, and the dashboard can switch between them.
- Beep-paced demo run: **74 of 78 windows right, 4 of 4 alerts right, 0 wrong alerts**.
- An alert takes about **4 to 7 s** (3 windows in a row must agree, about 1.5 s per window when the mic is used).

---

## 2. Why 3 states and not 5

We tried imbalance and blocked too. They don't work on this fan, and we can say why:

- **Vibration drifts.** Right after switch-on the fan shakes about 0.008 to 0.010 (mag_sd). Over a few minutes this rises to 0.02 to 0.04, the same level as an obstruction. So vibration alone only separates **off** (about 0.002) from **running**.
- **The mic separates normal from obstruction.** Normal is quiet (mic rms ≤ 0.21). The strip scratching is loud (≥ 0.44, usually 0.55 to 1.4).
- **Imbalance and blocked** change the vibration less than the fan's own drift, and they make no clear sound. With our small fan and cheap sensors, they can't be told apart reliably.

**How to defend it:** the setup is small and the sensors are cheap, so we kept the states the sensors can really tell apart. The 5-state result is shown on the public dataset (the software proof).

This also explains why **the mic matters**: V1, V3 and V4 (vibration first, with a fixed rule) call a normal fan "obstruction" once it has warmed up. V5 listens and gets it right.

---

## 3. The setup that works

### Placement
- **Vibration sensor (MPU6050):** taped **firmly** on the fan frame, flat. Not hanging by its wires.
- **Mic (MAX4466):** at the side of the fan, **5 to 10 cm away**, not touching it, out of the airflow. Too close and it clips (peak-to-peak 3.3 V).
- **Obstruction:** a stiff paper strip, **taped** so it keeps scratching the blades loudly. A loose or soft strip scratches too lightly and reads as normal. The strip wears out over time, so check it before the demo.
- **Fan power:** from the Arduino's 5 V (fan red to 5 V, black to GND shared with the ESP32).

### Wiring changes from [firmware/README.md](../firmware/README.md) Step 2
| Part | Now |
|---|---|
| INA219 | **Removed.** Energy comes from the simulation (part specs), the board sends `nan` for current |
| Red / green / clear LED | GPIO **39 / 40 / 41** (each with a 220 Ω resistor to GND) |
| Buzzer | **Passive** buzzer on GPIO **42**, driven with a 2,700 Hz tone (a steady HIGH only clicks) |
| Mic VCC | **3V3 through a 100 to 220 Ω resistor**, with a **10 µF capacitor** from the mic's VCC to the ESP32's GND, right at the mic (long leg to VCC). `MIC_ALWAYS_ON 1` |

### The mic noise problem (and the fix)
- **What we saw:** with Wi-Fi connected, the mic heard 1.1 to 2.3 V of noise even with the fan off.
- **How we found it:** Wi-Fi off → clean. Wi-Fi on → noisy. Lower transmit power → still noisy. Radio kept awake → clean. So the noise comes from the radio **waking up** from its power-saving sleep.
- **The fix, in two parts:**
  1. Wiring: the resistor + capacitor on the mic's power (above) smooth the power line.
  2. Firmware: the radio is kept awake for the 0.25 s the mic listens, plus 200 ms to let the last wake-up pass (`radioAwake()` in `net.h`, `RADIO_SETTLE_MS`). It goes back to power saving straight after.
- **Record mode also starts Wi-Fi**, so the training recordings have the same conditions as the demo.

---

## 4. What the board shows

| Light / sound | Means |
|---|---|
| Red, solid | A fault is confirmed (obstruction or off) |
| Red, **blinking** | The board suspects a change and is checking (not 3 in a row yet) |
| Green | This window was decided on the board |
| Clear | This window was decided by the laptop |
| 3 beeps | Fault alert |
| 1 beep | Back to normal |

The red light changes **before** the beeps start, and the beeps are long (250 ms).

---

## 5. Data and training

The recordings are in `laptop/data/` (not in git, backup: `fan_backup_2026-12-24.zip`).

| File | What | Windows |
|---|---|---|
| `rec_20261224_005525.csv` | All 3 states. Blocked and off were swapped while recording and are fixed. 2 obstruction windows with a quiet mic (< 0.3) were removed. Its other states are dropped by `--states` | 453 |
| `rec_20261224_normal_after_switch_on.csv` | Normal right after switching on (low vibration) | 65 |
| `rec_20261224_normal_switch_on_x3.csv` | Normal, switched on 3 times | 137 |
| `rec_20261224_obstruction_strip.csv` | Taped strip, loud scratching | 62 |
| `rec_20261224_normal_on_off.csv` | Switching on and off (so spin-up and spin-down aren't called obstruction) | 48 |

Older setups are in `data/old_setup/` and `data/setup2/` and are **not** used.

**Train** (from `laptop/`):
```
python -W ignore train.py --data "data/rec_*.csv" --states normal,obstruction,off --overall-only
```
- `--states` keeps only these 3 states.
- `--overall-only` sets the per-axis numbers to 0, so the trees can only use the overall (magnitude) numbers. Per-axis numbers change when the sensor tilts a little, and the trees were learning that instead of the fan.

**Latest result** (583 windows): tree 1 70%, tree 2 100%, laptop rf12 73%, rf16 100%. V5 99.6%, listening in 64% of windows, about 269 mJ per window. Learned t = 0.98, u = 0.00.

These numbers come from `train.py`, which picks t and u on the same data it reports on, so they are **a bit optimistic**. For an honest number, record a new session (about 1 minute each of normal, strip and off) and test on it **without training on it**.

**Upload** (from `firmware/`, Windows):
```
"%LOCALAPPDATA%\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe" compile -b "esp32:esp32:esp32s3:CDCOnBoot=cdc,FlashSize=16M,PSRAM=opi" -p COM5 -u fan_monitor
```
Then **press RST** on the board (it doesn't restart by itself after an upload). Don't open the serial monitor while uploading, or the port is busy.

---

## 6. Running the demo

1. Phone hotspot on. Laptop and board on the same hotspot. `MQTT_HOST` in `fan_config.h` = the laptop's IP on the hotspot (`ipconfig`). **Never commit `fan_config.h` with the real Wi-Fi name and password**: the repo is public.
2. Start Mosquitto with the dashboard's config (port 1883 for the board, 9001 for the page):
   ```
   "C:\Program Files\mosquitto\mosquitto.exe" -c dashboard\mosquitto.conf
   ```
3. Start the laptop helper (from `laptop/`): `python fog_server.py --models models --logs logs/hw`
4. Power the board and press RST. Open `dashboard/index.html` (for example with VS Code Live Server).
5. Click **V5** on the dashboard.
6. Show the states: normal → strip (obstruction) → normal → off → normal. Wait for the beeps each time (4 to 7 s).

**For the demo, summaries every 20 windows** (about 30 s instead of about 90 s): send `s20` (dashboard's `fan/cmd`, or type it in `fog_server.py`). The board saves it, so it survives a restart. Send `s60` afterwards to go back to the default.

---

## 7. If something goes wrong

| Problem | Cause | Fix |
|---|---|---|
| Dashboard shows the state but the other panels show "–" | No summary yet since the board started | Wait for the first summary (about 30 s with `s20`). The last summary is kept on the broker, so refreshing the page fills it in at once afterwards |
| Dashboard stops updating | The board lost power or Wi-Fi | Check the USB cable, press RST |
| Fan off but it says normal, shaking jumps around (0.03 to 0.2) | Bad readings from the vibration sensor: loose wire | Push the MPU6050's 4 wires in, check it is taped down, press RST. The detailed printout (`d`) shows `failed reads`, which should be 0 |
| Strip on but it says normal | Strip scratching too lightly | Use a stiff strip, tape it so it hits the blades |
| Mic noisy with the fan off | Radio noise | Check the resistor + capacitor on the mic's power |
| Windows slow (about 3.6 s) with nothing reading the USB | The board waited for the laptop to read its printout | Fixed in firmware (`Serial.setTxTimeoutMs(0)`) |
| Upload fails: port busy | Something else has COM5 open | Close the serial monitor and scripts, upload again |
| Energy panel shows "–" | No INA219 | Expected. Energy comes from the simulation |

---

## 8. Firmware changes made for the hardware demo

- 3 states, retrained models, learned t and u (`model_step1.h`, `model_step2.h`, `thresholds.h`).
- `listenMic()`: radio awake while the mic listens (`net.h`, `RADIO_SETTLE_MS`).
- Wi-Fi on in record mode too.
- Red blink while the board suspects a change; red light before the beeps; 250 ms beeps.
- `fan/alert` and `fan/summary` are **retained**: a page opened later gets the last ones at once.
- No waiting on USB when nothing reads it (windows went from about 3.6 s to about 1.5 s).
- `failed reads` per window in the detailed printout.
- `ALERT_AGREE` stays 3, the same as the simulation and the report.

---

## 9. Still to do

- Tell Danish about these changes (his firmware and `laptop/` files).
- Update the wiring page (LED and buzzer pins, the mic filter, no INA219, fan from the Arduino).
- Put the hardware findings (section 2) in the report and slides.
- Optional: the honest unseen test session (section 5).
