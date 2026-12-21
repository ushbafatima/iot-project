# Software proof on MaFaulDa: results

Made by `python ml/run_all.py` on 2026-12-22 (21 min). Don't edit by hand: run it again instead.

- **Main test:** groups cover the whole speed range, recordings never seen. Train on all test groups but one, test on that one, every group once. Repeated **10 times** with different splits and model randomness. Numbers are **mean ± standard deviation** over the repeats.
- **Energy:** estimated from the part specs (`laptop/energy_model.py`), not measured.
- **Versions:** V1 tree 1 only; V2 everything to the laptop (12 vibration numbers); V3 tree 1, laptop if unsure (no mic); V4 the full ladder with fixed t = u = 0.80; V5 the full ladder with t and u learned at lam 1500 mJ per mistake (Danish's `laptop/ladder.py` decides the route for every version).
- **`V2 + mic (ref)`:** software-only reference (always listen, always send). It shows the best accuracy possible; it isn't a firmware version and isn't in the checks.

## Data

- 579 recordings → 2895 windows of 1 s (vibration 1,000 × 3 at 1 kHz, sound 0.25 s at 4 kHz)
- Clipped readings: vibration 0.000%, sound 0.072%

## Phase 2: can the ladder work? (repeat 0)

- **PASS**: Tree 1 is sometimes unsure. 16.8% unsure (need 5% to 60%)
- **PASS**: Tree 1 is wrong more often when unsure. wrong 32.7% when unsure vs 3.4% when sure (9.6x, need 2x)
- **PASS**: Asking for help fixes unsure windows. right on unsure windows: tree 1 67.3%, tree 2 90.9%, laptop 92.0%

![Phase 2](phase2_sure_vs_wrong.png)

## Phase 4: every version (main test)

| Version | Macro F1 | mJ per window | % decided by vibration / mic / laptop | Wi-Fi messages per 100 windows |
|---|---|---|---|---|
| V1 | 0.850 ± 0.006 | 225 ± 0 | 100 / 0 / 0 | 0.0 |
| V2 | 0.849 ± 0.008 | 375 ± 0 | 0 / 0 / 100 | 100.0 |
| V2 + mic (ref) | 0.957 ± 0.005 | 443 ± 0 | 0 / 0 / 100 | 100.0 |
| V3 (no mic) | 0.853 ± 0.008 | 247 ± 1 | 85 / 0 / 15 | 14.9 |
| V4 | 0.928 ± 0.006 | 238 ± 1 | 85 / 13 / 2 | 1.6 |
| V5 | 0.954 ± 0.007 | 247 ± 1 | 70 / 29 / 1 | 0.8 |

![Main graph](main_graph.png)

![Which step decided](steps.png)

## Per fault (main test)

F1 for each fault on its own: how well each version finds it.

| Version | normal | imbalance | misalignment |
|---|---|---|---|
| V1 | 0.699 ± 0.014 | 0.972 ± 0.002 | 0.881 ± 0.006 |
| V2 | 0.687 ± 0.015 | 0.967 ± 0.003 | 0.892 ± 0.007 |
| V2 + mic (ref) | 0.913 ± 0.013 | 0.983 ± 0.001 | 0.975 ± 0.004 |
| V3 (no mic) | 0.699 ± 0.018 | 0.969 ± 0.003 | 0.892 ± 0.006 |
| V4 | 0.854 ± 0.018 | 0.982 ± 0.002 | 0.948 ± 0.004 |
| V5 | 0.905 ± 0.016 | 0.986 ± 0.002 | 0.972 ± 0.005 |

![What each fault was called](confusion.png)

## Battery life and delay (from the energy estimates)

How many checks (1 s windows) one charge of a 2,000 mAh battery at 3.7 V pays for. Converter losses and sleep between checks are ignored, so these are upper bounds: the comparison between versions is what matters. Real hours depend on how often the fan is checked, which the live test (Phase 5d) measures. "Extra wait" is the average time after the 1 s of vibration before the answer is known (listening 0.30 s, asking the laptop about 0.20 s).

| Version | Extra wait per window (ms) | Checks per charge | vs V2 |
|---|---|---|---|
| V1 | 0 | 118k | +67% |
| V2 | 200 | 71k | +0% |
| V2 + mic (ref) | 500 | 60k | -15% |
| V3 (no mic) | 30 | 108k | +52% |
| V4 | 48 | 112k | +58% |
| V5 | 92 | 108k | +52% |

## What a person sees: the alerts (main test)

The table above judges every second on its own. The chip doesn't alarm on one second: it sends an alert only when **3 answers in a row** agree on a new state (`checkAlert` in the firmware, the same rule in the simulator). Here that rule is scored with the same models and answers: nothing is retrained.

Each test group is replayed as one long stream: a healthy part, a fault part, a healthy part, the next fault, and so on (on MaFaulDa, whose recordings are only 5 s each: healthy 10 s, fault 20 s). Every fault recording is used once (the same fault, in order of severity and speed, so the fan changes slowly); about 135 fault parts per repeat. Healthy recordings are fewer, so they are reused between faults. The chip's memory carries on from part to part, so the lag after every change counts.

| Version | Faults caught (%) | Seconds to the alert | Alerts naming the wrong fault (% of faults) | Healthy seconds called a fault (per 100) | False alarms (per 100 healthy seconds) |
|---|---|---|---|---|---|
| V1 | 100.0 | 3.3 | 9.2 ± 2.4 | 26.0 | 2.8 ± 0.7 |
| V2 | 100.0 | 3.1 | 10.8 ± 1.6 | 36.5 | 3.7 ± 0.3 |
| V2 + mic (ref) | 100.0 | 3.0 | 3.6 ± 0.9 | 9.1 | 1.3 ± 0.3 |
| V3 (no mic) | 100.0 | 3.1 | 10.7 ± 1.5 | 33.6 | 3.4 ± 0.4 |
| V4 | 100.0 | 3.1 | 4.9 ± 1.5 | 13.5 | 1.4 ± 0.5 |
| V5 | 100.0 | 3.1 | 2.6 ± 1.2 | 8.6 | 0.8 ± 0.4 |

- "Seconds to the alert": from the start of the fault; 3 is the fastest possible.
- The last two columns show what the rule does: one wrong second is no longer an alarm.
- Not scored: the share of seconds where the shown state is right. The stream changes far more often than a real fan, so that number would measure the test, not the chip.

## Model study: which model on the chip, and which numbers

Before this study the chip used two single decision trees (depth 4 and 5): on its own (V1) it was right only about 72% of the time, and "normal" was the weakest class. The study tried two ways to make the **chip** better, so the laptop is needed less: speed-aware numbers (the running speed, estimated from the vibration, and the strength at 1x and 2x that speed, from one FFT: `ml/speed_features.py`) and other chip models.

- **How a winner is picked:** by the project's own cost (energy + lam x mistakes) reached on the **training groups only**, never by test scores. Rules fixed in advance: keep a change only if V5 F1 goes up by at least 0.01, the laptop is not asked more, false alarms don't go up, the hard test doesn't get worse, and it fits the chip.
- **Model settings** (30 rounds of depth-3 boosted trees) were fixed before the first run and never tuned.

**Final check (10 repeats, main test; hard test once):**

| Chip setup | V5 F1 | V5 F1 normal | Chip alone (V1) F1 | % asked the laptop | mJ per window | False alarms (per 100 healthy s) | Hard test F1 | Training-only cost |
|---|---|---|---|---|---|---|---|---|
| single trees (before) | 0.924 ± 0.016 | 0.843 | 0.720 | 15.9 | 273 | 2.16 | 0.707 | 336 |
| single trees + speed numbers | 0.921 ± 0.016 | 0.842 | 0.721 | 10.5 | 265 | 1.96 | 0.690 | 335 |
| **boosted trees (chosen)** | 0.954 ± 0.007 | 0.905 | 0.850 | 0.8 | 247 | 0.84 | 0.823 | 288 |
| boosted trees + speed numbers | 0.955 ± 0.006 | 0.910 | 0.890 | 0.5 | 242 | 1.07 | 0.817 | 283 |

- **The boosted trees do almost all of the work.** The speed numbers on their own change little; on top of the boosted trees they add a little on the chip alone (V1) and ask the laptop a little less, but raise false alarms slightly and lower the hard test slightly.
- **The rule's pick and ours differ, and why.** The lowest training-only cost is boosted trees + speed numbers, by a hair (see the table). We chose **boosted trees without the speed numbers**: the results are a tie, and the speed numbers would need an FFT and 5 new numbers in the firmware, a new recording format for our fan and new recordings. That is a reason about the chip and the system, not about test scores; both rows are shown so the reader can judge.
- **What it means for the project.** The learned rules (V5) now ask the laptop for under 1% of windows instead of about 16%, at higher accuracy. The method adapts to how good the chip is: with a weak chip it offloads more, with a strong one it offloads almost nothing. On our own fan, with different faults, the laptop may be needed more (Phase 5c).

**Every chip model tried** (on the speed numbers, 3 repeats, sorted by training-only cost):

| Chip model | V5 F1 | Chip alone (V1) F1 | % asked the laptop | False alarms | Hard test F1 | Training-only cost |
|---|---|---|---|---|---|---|
| boosted trees + speed numbers | 0.951 | 0.890 | 0.8 | 0.93 | 0.817 | 284 |
| speed numbers, forest of 5 trees | 0.922 | 0.782 | 11.6 | 0.97 | 0.794 | 325 |
| speed numbers, tree depth 6/7 | 0.913 | 0.771 | 3.6 | 2.47 | 0.695 | 329 |
| single trees + speed numbers | 0.925 | 0.716 | 9.8 | 1.57 | 0.690 | 333 |
| speed numbers, tree depth 8/9 | 0.896 | 0.789 | 2.7 | 2.66 | 0.668 | 338 |

**Size on the chip** (trained on all the data; 10 bytes per node in flash, as `laptop/device_export.py` stores them. A real ESP32-S3 compile with both boosted models: 79% of the 1.25 MB app space, up from 77%. A few hundred comparisons take microseconds):

| Chip setup | Step | Numbers in | Trees | Nodes | Bytes | Comparisons per answer |
|---|---|---|---|---|---|---|
| single trees (before) | tree 1 | 12 | 1 | 21 | 210 | 4 |
| single trees (before) | tree 2 | 16 | 1 | 31 | 310 | 5 |
| boosted trees (chosen) | tree 1 | 12 | 90 | 1268 | 12,680 | 270 |
| boosted trees (chosen) | tree 2 | 16 | 90 | 1308 | 13,080 | 270 |

**The speed estimate** (only for the speed numbers): checked against MaFaulDa's speed sensor, which is never an input. Within 1 Hz for 60% of windows, within 2 Hz for 98%; it never took 2x for the speed (0%). One second of data gives 1 Hz steps, which limits it.

## Success checks (docs/PROJECT_PLAN.md section 5)

| Claim | PASS in |
|---|---|
| V5 is accurate enough | 10 of 10 repeats |
| V5 saves energy | 10 of 10 repeats |
| The sound step helps | 10 of 10 repeats |
| Learning helps | 7 of 10 repeats |

**Learning helps, in detail.** V5 is compared with the fixed rule's line (V4 with t = u at every value) at the same energy and at the same accuracy. PASS needs at least +0.01 F1 at the same energy, or at least 5% less energy at the same accuracy.

- F1 gained at the same energy: 0.007 ± 0.004
- Energy saved at the same accuracy: 26.4% ± 18.9%
- No fixed setting is both at least as accurate and at least as cheap as V5 in 10 of 10 repeats (a weaker claim: "not beaten", not "clearly better").

**The learned t and u (lam 1500).** Learned again for every test group of every repeat (50 times), only from the training groups:

- t (listen if tree 1's confidence is below t): 0.95 ± 0.02 (from 0.90 to 0.99)
- u (ask the laptop if tree 2's confidence is below u): 0.48 ± 0.27 (from 0.00 to 0.84)

## Device files

Tree 1, tree 2 and t = 0.94, u = 0.77, learned on all the data and written by `laptop/device_export.py` into `ml/esp32_export/mafaulda/` (not in git: run this command to make them).

## Hard test (run once, reported, not judged)

Test on a speed band the models never came near (reported, not judged).

| Version | Macro F1 | mJ per window | % to laptop |
|---|---|---|---|
| V1 | 0.711 | 225 | 0 |
| V2 | 0.669 | 375 | 100 |
| V2 + mic (ref) | 0.804 | 443 | 100 |
| V3 (no mic) | 0.682 | 253 | 19 |
| V4 | 0.787 | 246 | 5 |
| V5 | 0.823 | 250 | 1 |
