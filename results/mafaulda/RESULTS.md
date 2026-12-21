# Software proof on MaFaulDa: results

Made by `python ml/run_all.py` on 2026-12-22 (5 min). Don't edit by hand: run it again instead.

- **Main test:** groups cover the whole speed range, recordings never seen. Train on all test groups but one, test on that one, every group once. Repeated **10 times** with different splits and model randomness. Numbers are **mean ± standard deviation** over the repeats.
- **Energy:** estimated from the part specs (`laptop/energy_model.py`), not measured.
- **Versions:** V1 tree 1 only; V2 everything to the laptop (12 vibration numbers); V3 tree 1, laptop if unsure (no mic); V4 the full ladder with fixed t = u = 0.80; V5 the full ladder with t and u learned at lam 1500 mJ per mistake (Danish's `laptop/ladder.py` decides the route for every version).
- **`V2 + mic (ref)`:** software-only reference (always listen, always send). It shows the best accuracy possible; it isn't a firmware version and isn't in the checks.

## Data

- 579 recordings → 2895 windows of 1 s (vibration 1,000 × 3 at 1 kHz, sound 0.25 s at 4 kHz)
- Clipped readings: vibration 0.000%, sound 0.072%

## Phase 2: can the ladder work? (repeat 0)

- **PASS**: Tree 1 is sometimes unsure. 20.0% unsure (need 5% to 60%)
- **PASS**: Tree 1 is wrong more often when unsure. wrong 52.4% when unsure vs 8.8% when sure (6.0x, need 2x)
- **PASS**: Asking for help fixes unsure windows. right on unsure windows: tree 1 47.6%, tree 2 78.2%, laptop 91.5%

![Phase 2](phase2_sure_vs_wrong.png)

## Phase 4: every version (main test)

| Version | Macro F1 | mJ per window | % decided by vibration / mic / laptop | Wi-Fi messages per 100 windows |
|---|---|---|---|---|
| V1 | 0.720 ± 0.012 | 225 ± 0 | 100 / 0 / 0 | 0.0 |
| V2 | 0.849 ± 0.008 | 375 ± 0 | 0 / 0 / 100 | 100.0 |
| V2 + mic (ref) | 0.957 ± 0.005 | 443 ± 0 | 0 / 0 / 100 | 100.0 |
| V3 (no mic) | 0.793 ± 0.019 | 256 ± 4 | 79 / 0 / 21 | 20.8 |
| V4 | 0.823 ± 0.017 | 243 ± 2 | 79 / 18 / 3 | 2.7 |
| V5 | 0.924 ± 0.016 | 273 ± 5 | 65 / 19 / 16 | 15.9 |

![Main graph](main_graph.png)

![Which step decided](steps.png)

## Per fault (main test)

F1 for each fault on its own: how well each version finds it.

| Version | normal | imbalance | misalignment |
|---|---|---|---|
| V1 | 0.467 ± 0.025 | 0.921 ± 0.005 | 0.773 ± 0.013 |
| V2 | 0.687 ± 0.015 | 0.967 ± 0.003 | 0.892 ± 0.007 |
| V2 + mic (ref) | 0.913 ± 0.013 | 0.983 ± 0.001 | 0.975 ± 0.004 |
| V3 (no mic) | 0.572 ± 0.041 | 0.954 ± 0.009 | 0.852 ± 0.014 |
| V4 | 0.628 ± 0.035 | 0.956 ± 0.006 | 0.886 ± 0.016 |
| V5 | 0.843 ± 0.041 | 0.975 ± 0.005 | 0.953 ± 0.007 |

![What each fault was called](confusion.png)

## Battery life and delay (from the energy estimates)

How many checks (1 s windows) one charge of a 2,000 mAh battery at 3.7 V pays for. Converter losses and sleep between checks are ignored, so these are upper bounds: the comparison between versions is what matters. Real hours depend on how often the fan is checked, which the live test (Phase 5d) measures. "Extra wait" is the average time after the 1 s of vibration before the answer is known (listening 0.30 s, asking the laptop about 0.20 s).

| Version | Extra wait per window (ms) | Checks per charge | vs V2 |
|---|---|---|---|
| V1 | 0 | 118k | +67% |
| V2 | 200 | 71k | +0% |
| V2 + mic (ref) | 500 | 60k | -15% |
| V3 (no mic) | 42 | 104k | +46% |
| V4 | 68 | 110k | +54% |
| V5 | 136 | 98k | +38% |

## What a person sees: the alerts (main test)

The table above judges every second on its own. The chip doesn't alarm on one second: it sends an alert only when **3 answers in a row** agree on a new state (`checkAlert` in the firmware, the same rule in the simulator). Here that rule is scored with the same models and answers: nothing is retrained.

Each test group is replayed as one long stream: a healthy part, a fault part, a healthy part, the next fault, and so on (on MaFaulDa, whose recordings are only 5 s each: healthy 10 s, fault 20 s). Every fault recording is used once (the same fault, in order of severity and speed, so the fan changes slowly); about 135 fault parts per repeat. Healthy recordings are fewer, so they are reused between faults. The chip's memory carries on from part to part, so the lag after every change counts.

| Version | Faults caught (%) | Seconds to the alert | Alerts naming the wrong fault (% of faults) | Healthy seconds called a fault (per 100) | False alarms (per 100 healthy seconds) |
|---|---|---|---|---|---|
| V1 | 98.7 | 4.2 | 11.6 ± 2.9 | 24.6 | 2.8 ± 0.7 |
| V2 | 100.0 | 3.1 | 10.8 ± 1.6 | 36.5 | 3.7 ± 0.3 |
| V2 + mic (ref) | 100.0 | 3.0 | 3.6 ± 0.9 | 9.1 | 1.3 ± 0.3 |
| V3 (no mic) | 99.8 | 3.5 | 9.8 ± 2.0 | 30.4 | 3.1 ± 0.6 |
| V4 | 99.8 | 3.7 | 5.5 ± 2.1 | 15.8 | 1.7 ± 0.6 |
| V5 | 100.0 | 3.0 | 4.5 ± 1.5 | 16.9 | 2.2 ± 0.2 |

- "Seconds to the alert": from the start of the fault; 3 is the fastest possible.
- The last two columns show what the rule does: one wrong second is no longer an alarm.
- Not scored: the share of seconds where the shown state is right. The stream changes far more often than a real fan, so that number would measure the test, not the chip.

## Success checks (docs/PROJECT_PLAN.md section 5)

| Claim | PASS in |
|---|---|
| V5 is accurate enough | 10 of 10 repeats |
| V5 saves energy | 10 of 10 repeats |
| The sound step helps | 10 of 10 repeats |
| Learning helps | 7 of 10 repeats |

**Learning helps, in detail.** V5 is compared with the fixed rule's line (V4 with t = u at every value) at the same energy and at the same accuracy. PASS needs at least +0.01 F1 at the same energy, or at least 5% less energy at the same accuracy.

- F1 gained at the same energy: 0.012 ± 0.014
- Energy saved at the same accuracy: 5.1% ± 4.2%
- No fixed setting is both at least as accurate and at least as cheap as V5 in 9 of 10 repeats (a weaker claim: "not beaten", not "clearly better").

**The learned t and u (lam 1500).** Learned again for every test group of every repeat (50 times), only from the training groups:

- t (listen if tree 1's confidence is below t): 0.90 ± 0.05 (from 0.81 to 1.00)
- u (ask the laptop if tree 2's confidence is below u): 0.96 ± 0.04 (from 0.74 to 0.99)

## Device files

Tree 1, tree 2 and t = 0.90, u = 0.99, learned on all the data and written by Danish's `laptop/device_export.py` into `ml/esp32_export/mafaulda/` (not in git: run this command to make them).

## Hard test (run once, reported, not judged)

Test on a speed band the models never came near (reported, not judged).

| Version | Macro F1 | mJ per window | % to laptop |
|---|---|---|---|
| V1 | 0.626 | 225 | 0 |
| V2 | 0.669 | 375 | 100 |
| V2 + mic (ref) | 0.804 | 443 | 100 |
| V3 (no mic) | 0.658 | 250 | 16 |
| V4 | 0.701 | 240 | 2 |
| V5 | 0.707 | 249 | 5 |
