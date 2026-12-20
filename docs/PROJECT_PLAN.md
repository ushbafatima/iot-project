# Project Plan: Learn to Offload (Fan Health Monitor)

This file is the **agreed plan**. If anything in other files disagrees with this one, this file wins. If you want to change something here, tell the group first.

---

## 1. What we're building

A small device (**ESP32-S3**) watches a **fan** and works out whether it's healthy or has a fault.

The device decides by itself as much as possible, and uses Wi-Fi as little as possible, because **Wi-Fi is what drains the battery**. It climbs a "help ladder" only as far as it needs to:

1. **Step 1: vibration.** The device feels the fan's vibration (MPU6050) and makes a guess with a small model. If it's sure enough, it stops here.
2. **Step 2: sound.** If it's not sure, it switches the microphone on for 0.25 seconds (MAX4466) and guesses again with a second small model. If it's now sure enough, it stops here.
3. **Step 3: laptop.** If it's still not sure, it sends 16 summary numbers to the laptop over Wi-Fi (MQTT). A bigger model on the laptop answers.

## 2. What's new (our novelty)

- **The ladder:** vibration, then sound only when needed, then the laptop only when still needed.
- **Learned rules:** "when is it worth listening?" and "when is it worth asking the laptop?" are **learned from data**, instead of a fixed rule like "ask when less than 80% sure".

**Important:** the learning happens **on the laptop, in software, using recorded data.** The device does **not** learn while running. It only **uses** the 2 learned numbers.

## 3. The main rule of the plan

**Software first. Hardware second.**

- **Part 1 (software)** builds and proves the whole method on public datasets. This is the main work.
- **Part 2 (hardware)** is a **proof of concept**: it shows the same method works on a real ESP32 and a real fan, and measures real energy.

What moves from software to hardware is **the method and the code**, not the trained models. The public datasets come from different machines, so in Part 2 the models are **trained again on fan recordings, using the same code**.

---

## 4. The 5 versions we compare

| Version | How it decides | Why it's in the comparison |
|---|---|---|
| **V1** | Vibration model only. Never listens, never asks the laptop | Cheapest, least accurate |
| **V2** | Sends every window to the laptop | Most accurate, most Wi-Fi |
| **V3** | Vibration, then laptop if unsure. **Fixed** rule (0.80) | Shows whether the **sound step** helps |
| **V4** | Full ladder: vibration, then sound, then laptop. **Fixed** rules (0.80, 0.80) | Shows whether **learning** helps |
| **V5** | Full ladder with the **2 learned rules** | **Our method** |

On the device, V5 is the same code as V4, just with the 2 learned numbers loaded.

## 5. What counts as success

| Claim | How we check it |
|---|---|
| V5 is accurate enough | Accuracy within **2%** of V2 |
| V5 saves energy | V5 uses less energy than V2, V3 and V4 |
| Learning helps | V5 beats V4 on data the models **never saw** |
| The hardware matches the software | On the real device, V5's accuracy, how often it asks the laptop, and energy are close to what the software predicted |

Accuracy is reported as **macro F1** (it counts every fault type equally, so the rare ones aren't ignored).

---

## 6. Fixed definitions (don't change without telling the group)

### Fault labels on the fan

`0 normal, 1 imbalance, 2 obstruction, 3 blocked, 4 off`

The public datasets have different faults (for example misalignment). That's fine: the method is the same, and the models are trained separately for each dataset.

### The 16 numbers (features)

Calculated the same way in the firmware (`firmware/fan_monitor/fan_features.h`) and in Python. Vibration uses 1 second at 1,000 readings per second. Sound uses 0.25 seconds at 4,000 readings per second (1,000 readings). Ushba tested this on MaFaulDa: tree 2 macro F1 0.870 at 0.25 s against 0.866 at 1 s, and the mic step costs about 68 mJ instead of 239 mJ.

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

If a public dataset has only 2 vibration axes (KAIST has x and y), the z numbers are left out for that dataset only.

### Wi-Fi messages (MQTT)

The device does **not** send a status every window any more.

| Topic | Direction | When | Content |
|---|---|---|---|
| `fan/features` | device → laptop | only when step 3 is reached | `id,n,f1,...,fn` |
| `fan/verdict` | laptop → device | answer to `fan/features` | `id,cls,conf` |
| `fan/alert` | device → laptop | **only when the fan's state changes** | **to agree** (proposal: `id,cls,conf,step`) |
| `fan/summary` | device → laptop | **every N windows, same N in all versions** | **to agree** (proposal: `windows,step1,step2,step3,fails,avg_mA,cls`) |
| `fan/cmd` | laptop → device | when we type a command | `v1`..`v5`, `t0.80` (rule 1: listen), `u0.80` (rule 2: ask the laptop), `x`, `r` |

`fan/alert` and `fan/summary` must be agreed by Danish and Ushba **before** the dashboard is rebuilt.

---

## 7. Phases

Each phase ends with a check. **We don't start the next phase until the check passes.**

### Part 1: Software (main work)

| Phase | What happens | Done when |
|---|---|---|
| **1. Prepare the data** | Turn the public dataset recordings into the 16 numbers, the same way the firmware does | Every recording is a table of 16 numbers, and the numbers look sensible |
| **2. Check the idea can work** | Check the vibration model is **sometimes unsure**, and more often wrong when unsure | There are unsure cases. If not, we make the task harder before going on |
| **3. Build the ladder in software** | Train the 3 models (vibration, vibration + sound, laptop) and test V1–V4 on data the models never saw. Energy comes from the part specs | All results make sense |
| **4. Learn the rules** | The program picks the 2 rules from the training data, then V5 is tested on unseen data and compared with V1–V4 | The main graph and table are done |

**Datasets:**
- **Main:** KAIST (vibration + microphone, 3 loads). Train on 2 loads, test on the third.
- **Second:** MaFaulDa (vibration + microphone, many speeds), once its server works again.

### Part 2: Hardware (proof of concept)

| Phase | What happens | Done when |
|---|---|---|
| **5a. Get the device ready** | The firmware changes in section 8 | All changes work with `fake_s3.py` and the real device |
| **5b. Record the fan** | Record every fault in record mode, on **at least 3 different days**, re-taping the sensor each day. Include subtle faults (tiny Blu Tack, light paper touch) | Recordings for every fault on every day |
| **5c. Run the same software on the fan data** | Run the Phase 1–4 code on the fan recordings: train on some days, test on a day never seen, and learn the 2 rules | Fan models and the 2 learned numbers |
| **5d. Live test** | Load the fan models and rules on the device. Run V1–V5 live and measure real energy | Live results are compared with the software's predictions |

### Part 3: Finish

| Phase | What happens |
|---|---|
| **6. Report, slides, demo video** | Write up everything, including what didn't work |

---

## 8. What changes in the existing code

| File | What happens |
|---|---|
| `firmware/fan_monitor/*` | **Kept.** Changes: (1) remove the status message every window, (2) add `fan/alert` and `fan/summary`, (3) two separate rules `t` and `u` instead of one, (4) add V5 |
| `laptop/record.py` | **Kept.** Used in Phase 5b |
| `laptop/train.py` | **Kept for quick checks only.** It tests on the same session it trained on, so its numbers are **not** used in the report. The report uses the Phase 1–4 code |
| `laptop/fog_server.py` | **Kept.** Answers the device in Phase 5d |
| `laptop/evaluate.py` | **Kept.** Compares the live runs in Phase 5d |
| `laptop/fake_s3.py` | **Update** to send `fan/alert` and `fan/summary` once agreed |
| `laptop/dashboard.py` | **Update** to show alerts and summaries (Ushba) |
| `ml/` | **New.** The Phase 1–4 software (Ushba) |

### Hardware setup rules for energy measurements

- The **fan gets its own power**, not from the ESP32. Otherwise the INA219 measures the fan too.
- The **same summary timing in every version**, so the comparison is fair.

---

## 9. Who does what

| Person | Work |
|---|---|
| **Ushba** | Phases 1–4, Phase 5c, the dashboard |
| **Danish** | Phases 5a, 5b, 5d, and the 4 step measurements (below) |
| **Anoosheh** | Energy numbers from the part specs for Phase 3, related work in the report |
| **Ahmed** | Report and slides, the second dataset if there's time |

**Danish's 4 step measurements** (average current and time on the real device, fan on its own power): (a) a vibration-only window, (b) the sound step, (c) one ask-the-laptop round trip, (d) idle with Wi-Fi on. They are used to check the software's energy estimates.

## 10. Rough timeline

Adjust to the real deadline.

| Week | Software (Ushba) | Hardware (Danish) | Report (Anoosheh, Ahmed) |
|---|---|---|---|
| 1 | Phases 1–2 | 5a: firmware changes, fan power | Energy numbers from specs, related work |
| 2 | Phase 3 | 5b: recordings, 4 step measurements | Method section, wiring diagram |
| 3 | Phase 4 | Help where needed | Start results, slides |
| 4 | 5c | 5d: live test | Results |
| 5 | Final graphs | Demo practice | Final report, slides, demo video |

## 11. Out of scope

Only if there's time left at the end:

- a second public dataset beyond KAIST and MaFaulDa
- a model that predicts "is the device about to be wrong?"
- extra fan faults or extra sensors

## 12. Open questions

| Question | Who answers |
|---|---|
| Exact format of `fan/alert` and `fan/summary` | Danish + Ushba |
| N for `fan/summary` (how many windows between summaries) | Danish + Ushba |
| Project deadline, to fix the timeline | Everyone |
