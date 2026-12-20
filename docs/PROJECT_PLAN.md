# Project Plan: Learn to Offload (Fan Health Monitor)

This file is the **agreed plan**. If anything in other files disagrees with this one, this file wins. If you want to change something here, tell the group first.

---

## 1. What we're building

A small device (**ESP32-S3**) watches a **fan** and works out whether it's healthy or has a fault.

The device decides by itself as much as possible, and uses Wi-Fi as little as possible, because **Wi-Fi is what drains the battery**. It climbs a "help ladder" only as far as it needs to:

1. **Step 1: vibration.** The device feels the fan's vibration (MPU6050) and makes a guess with a small model (tree 1). If it's sure enough, it stops here.
2. **Step 2: sound.** If it's not sure, it switches the microphone on for 0.25 seconds (MAX4466) and guesses again with a second small model (tree 2). If it's now sure enough, it stops here.
3. **Step 3: laptop.** If it's still not sure, it sends 16 summary numbers to the laptop over Wi-Fi (MQTT). A bigger model on the laptop (Random Forest) answers.

## 2. What's new (our novelty)

- **The ladder:** vibration, then sound only when needed, then the laptop only when still needed.
- **Learned rules:** the device climbs with 2 rules: **listen** if tree 1's confidence is below **t**, and **ask the laptop** if tree 2's confidence is below **u**. Instead of guessing them (for example 0.80), t and u are **learned from data**: every pair from 0.00 to 1.00 is tried, and the pair with the lowest **energy + lam × mistakes** wins (lam = how many mJ one mistake "costs").

**Important:** the learning happens **on the laptop, in software, using recorded data** (`laptop/train.py`, and the `ml/` code for the report). The device does **not** learn while running. It only **uses** the 2 learned numbers, which `laptop/device_export.py` writes into `thresholds.h`.

## 3. The main rule of the plan

**Software first. Hardware second.**

- **Part 1 (software)** builds and proves the whole method on a public dataset. This is the main work.
- **Part 2 (hardware)** is a **proof of concept**: it shows the same method works on a real ESP32 and a real fan, and measures real energy.

What moves from software to hardware is **the method and the code**, not the trained models. The public dataset comes from a different machine, so in Part 2 the models and t and u are **trained again on fan recordings, using the same code**.

---

## 4. The versions we compare

These 5 versions exist both in software and on the device (`v1`..`v5` in the firmware). The route each window takes is decided by one shared function, `laptop/ladder.py` (`route`), used by the firmware's logic, the simulator and the `ml/` code.

| Version | How it decides | Why it's in the comparison |
|---|---|---|
| **V1** | Tree 1 only. Never listens, never asks the laptop | Cheapest, least accurate |
| **V2** | Sends every window to the laptop (12 vibration numbers) | Accurate without sound, most Wi-Fi |
| **V3** | Tree 1, then the laptop (12 numbers) if tree 1's confidence < t. **No sound step** | Shows whether the **sound step** helps |
| **V4** | Full ladder with **fixed** rules t = u = 0.80 | Shows whether **learning** helps |
| **V5** | Full ladder with **learned** t and u | **Our method** |

One extra version exists **only in software**, as a reference: **V2 + mic** (always listen, always send all 16 numbers). It shows the best accuracy possible and what it costs. It isn't in the checks.

## 5. What counts as success

| Claim | How we check it |
|---|---|
| V5 is accurate enough | Macro F1 at most **0.02** below V2 |
| V5 saves energy | V5 uses less energy per window than V2 |
| The sound step helps | The ladder with sound (V4) uses less energy than the ladder without it (V3) at about the same accuracy (within 0.01 F1) |
| Learning helps | V5 beats the fixed rules on data the models **never saw**. "Fixed rules" means V4 with t = u at every value from 0.30 to 1.00 (a line on the graph). V5 must give at least **+0.01 F1 at the same energy**, or use at least **5% less energy at the same accuracy** |
| The hardware matches the software | On the real device, V5's accuracy, how often it asks the laptop, and energy are close to what the software predicted |

Accuracy is reported as **macro F1** (it counts every fault type equally, so the rare ones aren't ignored).

---

## 6. Fixed definitions (don't change without telling the group)

### Fault labels on the fan

`0 normal, 1 imbalance, 2 obstruction, 3 blocked, 4 off`

The public dataset has different faults (for example misalignment). That's fine: the method is the same, and the models are trained separately for each dataset.

### The 16 numbers (features)

Calculated the same way in the firmware (`firmware/fan_monitor/fan_features.h`) and in Python (`laptop/sim_features.py`). Vibration uses 1 second at 1,000 readings per second. Sound uses 0.25 seconds at 4,000 readings per second (1,000 readings). Ushba tested this on MaFaulDa: tree 2 macro F1 0.870 at 0.25 s against 0.866 at 1 s, and the mic step costs about 68 mJ instead of 239 mJ. (1 s would cost more than asking the laptop, 150 mJ, which would break the ladder.)

| # | Name | Meaning |
|---|---|---|
| 0–2 | `sd_x, sd_y, sd_z` | spread of each vibration axis |
| 3–5 | `p2p_x, p2p_y, p2p_z` | peak to peak of each axis |
| 6–8 | `zcr_x, zcr_y, zcr_z` | how often each axis crosses its average |
| 9 | `mag_sd` | spread of the overall shake strength |
| 10 | `mag_p2p` | peak to peak of the overall shake strength |
| 11 | `mag_jerk` | how rough the overall shake is |
| 12 | `mic_rms` | loudness |
| 13 | `mic_p2p` | sound peak to peak |
| 14 | `mic_zcr` | sound crossing rate |
| 15 | `mic_diff` | how rough the sound is |

Numbers 0–11 are used by step 1. All 16 are used by step 2 and the laptop.

### Sensor settings the 16 numbers assume

- MPU6050: ±4 g range (8,192 counts per g), gravity on the z axis
- Microphone: 12-bit ADC readings, centred around 2,048

### Wi-Fi messages (MQTT)

The device does **not** send a status every window. Every window is printed on USB only.

| Topic | Direction | When | Content |
|---|---|---|---|
| `fan/features` | device → laptop | only when step 3 is reached | `id,n,f1,...,fn` |
| `fan/verdict` | laptop → device | answer to `fan/features` | `id,cls,conf` |
| `fan/alert` | device → laptop | only when the fan's state changes (several windows in a row must agree) | `id,cls,conf,step` |
| `fan/summary` | device → laptop | every N windows, **same N in all versions** | `first,last,version,n,step1,step2,step3,n_normal,n_imbalance,n_obstruction,n_blocked,n_off,fails,msgs,avg_mA,avg_ms` |
| `fan/cmd` | laptop → device | when we type a command | `v1`..`v5` (version), `t0.80` / `u0.80` (V3's and V4's fixed rules), `s60` (summary every 60 windows), `x` (run mode), `r` (record mode) |

---

## 7. How the work connects

The software has two owners. To work independently, they only share **two file formats**:

| Format | From → to | What's in it |
|---|---|---|
| **Raw windows** | Ushba → Danish's method code | Per window: 1,000 × 3 vibration readings (MPU6050 counts), the mic readings (ADC counts), the label, the test group (0–4) and the speed band (0–4, for the hard test) |
| **Results table** | Danish's method code → Ushba's evaluation | Per test window: true label, the step that decided (1, 2 or 3), predicted label, energy used |

Because of this, Danish can keep improving the method code, and Ushba's data and evaluation keep working.

---

## 8. Phases

Each phase ends with a check. **We don't start the next phase until the check passes.**

### Part 1: Software (main work)

| Phase | What happens | Done when |
|---|---|---|
| **1. Prepare the data** | Turn the public dataset recordings into raw windows that look like what the device's sensors would record (device sampling rates, sensor units, gravity on z) | Every recording is cut into windows, and the 16 numbers look sensible |
| **2. Check the idea can work** | Check that tree 1 is **sometimes unsure**, and more often wrong when unsure | There are unsure cases. If not, we make the task harder before going on |
| **3. Run the ladder in software** | Train tree 1, tree 2 and the laptop models with the method code, and test V1–V4 on recordings the models never saw (main test and hard test, see below). Energy comes from the part specs (`laptop/energy_model.py`) | All results make sense |
| **4. Learn t and u** | Learn t and u on training data only, then test V5 on recordings never seen and compare with the other versions. Every group is tested once | The main graph and table are done |

**Datasets:**
- **Main: MaFaulDa.** A lab machine that spins (a rotor on a shaft). Every recording has a 3-axis vibration sensor **and** a microphone, recorded together.
  - We use 3 parts, 579 recordings: **normal** (49), **imbalance** (333, from light to heavy) and **horizontal misalignment** (197).
  - Each recording is 5 seconds at 50,000 readings per second, at speeds from about 700 to 3,600 rpm.
  - **Main test (the pass/fail numbers):** the recordings are split into 5 groups by "dealing them out" by speed, within each fault type and severity. So every group covers the whole speed range. Train on 4 groups, test on the 5th, and repeat so every group is tested once. Test recordings are always new and at speeds never trained on, but inside the working range, like the fan on a new day.
  - **Hard test (reported, not judged):** the same, but the 5 groups are speed bands (slowest fifth, ..., fastest fifth). The models must guess at speeds far outside what they trained on. This shows the limits honestly.
  - **Training setting:** every model uses `class_weight="balanced"`, so the small "normal" class (8% of windows) isn't ignored. Without it, tree 1 got most normal windows wrong (Phase 2 check).
  - Downloaded from a Kaggle copy, because the official server is often down: `python ml/download_mafaulda.py`.
- **Second (optional): KAIST.** It has sound only for 5 recordings (normal and bearing faults, one load, 60 seconds each), so it's small and only allows a weaker test (train on the start of each recording, test on the end). Use only if there's time.

### Part 2: Hardware (proof of concept)

| Phase | What happens | Done when |
|---|---|---|
| **5a. Get the device ready** | Finish the firmware items still open in section 9, and give the fan its own power | Everything works with `fake_s3.py` and the real device |
| **5b. Record the fan** | Record every fault in record mode, on **at least 3 different days**, re-taping the sensor each day. Include subtle faults (tiny Blu Tack, light paper touch) | Recordings for every fault on every day |
| **5c. Run the same software on the fan data** | Run the Phase 1–4 code on the fan recordings: train on some days, test on a day never seen, and learn t and u | Fan models and the learned t and u |
| **5d. Live test** | Load the fan models and t and u on the device. Run V1–V5 live and measure real energy | Live results are compared with the software's predictions |

### Part 3: Finish

| Phase | What happens |
|---|---|
| **6. Report, slides, demo video** | Write up everything, including what didn't work |

---

## 9. The existing code

| File | Status |
|---|---|
| `firmware/fan_monitor/*` | **Done:** status every window removed, `fan/alert` and `fan/summary` added, V1–V5 with learned t and u (`thresholds.h`) used by V5, the mic listens 0.25 s (`MIC_N` 1000) |
| `laptop/train.py` | Trains the models and **learns t and u**. Its printed results use the same data it picked the cutoffs on, so they're a bit too optimistic: **quick checks only**. The report numbers come from the Phase 1–4 evaluation on unseen data. **Still open:** add `class_weight="balanced"` to tree 1, tree 2 and both forests |
| `laptop/ladder.py`, `laptop/energy_model.py`, `laptop/device_export.py` | The ladder logic (`route`), the energy estimates and the writer of the device files, shared by `train.py` and the `ml/` code |
| `laptop/sim_signals.py`, `sim_features.py`, `generate_data.py`, `sim_device.py` | Simulated fans, for testing the code without hardware. **Not** used for the report results |
| `laptop/record.py` | Records fan data in Phase 5b |
| `laptop/fog_server.py` | Answers the device in Phase 5d |
| `laptop/evaluate.py` | Compares the live runs in Phase 5d |
| `laptop/fake_s3.py` | Pretends to be the device (alerts, summaries, offloads) |
| `laptop/dashboard.py` | Live dashboard built from alerts, summaries and offloads (Ushba, see `README_USHBA.md`) |
| `ml/` | Public dataset download and preparation, and the evaluation on unseen data (Ushba) |

### Hardware setup rules for energy measurements

- The **fan gets its own power**, not from the ESP32. Otherwise the INA219 measures the fan too.
- The **same summary timing in every version**, so the comparison is fair.

---

## 10. Who does what

| Person | Work |
|---|---|
| **Ushba** | Public dataset (Phases 1–2), the evaluation on unseen data (Phases 3–4 results), Phase 5c, the dashboard |
| **Danish** | The method code (training, learned t and u, ladder), firmware, simulator, Phases 5a, 5b, 5d, and the 4 step measurements (below) |
| **Anoosheh** | Energy numbers from the part specs, related work in the report |
| **Ahmed** | Report and slides, the second dataset (KAIST) if there's time |

**Danish's 4 step measurements** (average current and time on the real device, fan on its own power): (a) a vibration-only window, (b) the sound step, (c) one ask-the-laptop round trip, (d) idle with Wi-Fi on. They replace the spec estimates in `laptop/energy_model.py` for the hardware results.

## 11. Rough timeline

Adjust to the real deadline.

| Week | Software (Ushba) | Hardware (Danish) | Report (Anoosheh, Ahmed) |
|---|---|---|---|
| 1 | Phases 1–2 | 5a: open firmware items, fan power | Energy numbers from specs, related work |
| 2 | Phase 3 | 5b: recordings, 4 step measurements | Method section, wiring diagram |
| 3 | Phase 4 | Help where needed | Start results, slides |
| 4 | 5c | 5d: live test | Results |
| 5 | Final graphs | Demo practice | Final report, slides, demo video |

## 12. Out of scope

Only if there's time left at the end:

- any public dataset beyond MaFaulDa and KAIST
- extra fan faults or extra sensors

## 13. Open questions

| Question | Who answers |
|---|---|
| N for `fan/summary` in the experiments | Danish + Ushba |
| Project deadline, to fix the timeline | Everyone |
