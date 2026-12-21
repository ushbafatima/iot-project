# ml/

The software proof on a public dataset (MaFaulDa, `docs/PROJECT_PLAN.md` Part 1), and the same code on our fan's recordings (Phase 5c).

**Picking this up? Start with [HANDOVER.md](HANDOVER.md)**: what's done and the next steps for the fan.

## One command

```powershell
python ml/run_all.py                    # MaFaulDa: Phases 1-4, 10 repeats, about 5 minutes
python ml/run_all.py --dataset fan      # fan: laptop/data/rec_*.csv, test on a day never seen
python ml/run_all.py --repeats 2        # quicker
```

It writes `results/<dataset>/RESULTS.md` with every table, check and graph, including F1 per fault, a confusion graph (V1 vs V5), the energy as checks per battery charge, and the alerts a person sees (the chip's 3-in-a-row rule). That folder is kept in git, so the group can read the results without the data. Every number comes with an error bar (mean ± std over the repeats).

It also writes the **board and laptop files** (trained on all the data, with the learned t and u) into `ml/esp32_export/<dataset>/`: `model_step1.h`, `model_step2.h`, `thresholds.h` for the board (boosted trees written as plain C by `laptop/device_export.py`, checked to give the same answers), and `tree1`, `tree2`, `rf12`, `rf16` `.joblib` with `thresholds.json` for `fog_server.py --models`. That folder isn't in git, and `firmware/` is never touched: copy the 3 `.h` files in when flashing (see [HANDOVER.md](HANDOVER.md)). `laptop/train.py` trains the same models (both use `laptop/model_settings.py`) but is a quick check: the live test uses this folder.

## The full-system simulation

```powershell
python ml/run_sim.py                          # all 3 runs (about 45 minutes, mostly "offline")
python ml/run_sim.py --runs online story      # skip the slow offline run (about 10 minutes)
python ml/run_sim.py --report-only            # rebuild SIMULATION.md from the saved results
```

Danish's virtual ESP32 (`laptop/sim_device.py --replay`) plays real MaFaulDa windows the models never saw, over real MQTT, to the real laptop side (`laptop/fog_server.py`). It needs Mosquitto running. It writes `results/mafaulda/SIMULATION.md`:
- **online:** the whole system works, and matches `ml/` on the same windows
- **offline:** the laptop is gone, so what does each version do without it?
- **story:** a fault story (normal → imbalance → normal → misalignment → normal) on each of the 5 test groups: time to detect each fault, missed faults and false alarms, with the board's own alert rule

It checks itself: if an offload gets an answer during the offline run, another fog server is running, and it stops with an error. It's a check of the **system**, not a new accuracy result: the numbers to quote stay in `RESULTS.md`.

### See it: the simulation viewer

```powershell
python ml/build_viewer.py          # after run_sim.py; takes about a minute
```

Writes `results/mafaulda/simulation_viewer.html`: one page that opens in any browser, with no internet needed (only the fonts come from the web). It's made only from files that already exist (the simulation logs, the real MaFaulDa windows and the replay models), so nothing is run again and nothing is made up. It's written for someone who has never seen the project:

- **A sentence for every second**, in plain words: what the fan really has, what the chip guessed and how sure it was, whether it listened or asked the laptop, right or wrong, and the battery it used.
- **The system diagram:** the virtual fan (the real recording, its fault and shaft speed), the two sensors, the chip's two steps with their "sure enough" lines, the Wi-Fi messages to the laptop and the alerts to the dashboard.
- **What the sensors recorded, the 16 numbers, the Wi-Fi messages** (the real MQTT messages) and the battery used that second.
- **Five ways to decide on the same recording:** a timeline of every second for V1–V5, with a live scoreboard and, at the end of a "faults appear" run, how fast each one noticed the faults.
- The report numbers stay in `RESULTS.md` and `SIMULATION.md`; this page is the simulation itself.
- A link can open a given moment, for a presentation: `simulation_viewer.html#run=story0&v=V5&w=16` (`run` is `story0`–`story4`, `online` or `offline`; `w` counts from 1).
- It checks itself: every log row is matched to the window it played, and tree 1's confidence and the laptop's answer are recomputed and compared with the logs. If anything disagrees, it stops.

## Does the hardware match the software? (success claim 5)

```powershell
python ml/check_hardware.py --logs laptop/logs/hw --dataset fan                               # the real check
python ml/check_hardware.py --from-sim laptop/logs/simulation/laptop_online --dataset mafaulda  # a rehearsal
```

- Reads the board's `summaries.csv` (saved by `fog_server.py`, with the true fault typed in) and gets, per version, macro F1, % sent to the laptop and the measured energy per window (INA219).
- Compares V5 with the software's prediction (the mean in `data/results/<dataset>/repeats_scores.csv`) and says **PASS** or **FAIL**.
- The allowed gaps are fixed **before** the hardware data exists (`TOLERANCE` in the file): macro F1 within 0.10, laptop share within 10 points, energy within 25%.
- Blocks it can't trust are left out, and the report says how many: blocks with no truth typed, and the first block after the truth changed (`fog_server.py` stamps the truth when a summary arrives, so that block still holds windows from before the switch).
- Without the INA219, the energy shows as missing and the result is **NOT CHECKED**, never PASS.
- Writes `results/<dataset>/HARDWARE.md`. A rehearsal writes to `data/results/<dataset>/hardware_rehearsal/` instead (not in git), so it's never mistaken for the real result.
- The rehearsal turns the simulation's per window logs into board-style summaries (one fault at a time) and runs the same check. On the online run it gives exactly the simulation's own V5 numbers (F1 0.977, 246 mJ), so rebuilding the scores from the counts loses nothing.

## The versions

The route each window takes comes from Danish's `laptop/ladder.py` (`route`), the same logic as the firmware.

| Version | How it decides |
|---|---|
| V1 | Tree 1 only |
| V2 | Every window to the laptop (12 vibration numbers) |
| V3 | Tree 1, then the laptop (12 numbers) if tree 1's confidence < t. No sound step |
| V4 | Full ladder, fixed t = u = 0.80 |
| V5 | Full ladder, t and u **learned** (our method) |
| V2 + mic (ref) | Software only: always listen and send all 16 numbers. Not in the checks |

**Fan recordings** must keep `record.py`'s names (`rec_YYYYMMDD_HHMMSS.csv`): the date in the name is the test group. At least 3 different days are needed. To test on whole files instead (for example Danish's simulated fans): `--files "path/*.csv" --group-by file`.

## Tests

```powershell
python -m pytest ml/tests -q            # 63 tests, about 30 seconds, needs no data
```

Run them after changing anything in `ml/`. They check the scoring against hand-worked numbers, that every version takes the same path as `ladder.route`, that the t and u search gives exactly what `train.py`'s search gives, the fair test groups, and reading fan recordings.

## Files

| File | Phase | What it does |
|---|---|---|
| `paths.py` | – | Project folders, and access to Danish's shared code in `laptop/` |
| `datasets.py` | – | Everything dataset-specific: MaFaulDa and fan recordings, their labels and test groups, and the `--dataset` options every script shares |
| `models.py` | – | The ladder's models for `ml/`. Their settings live in `laptop/model_settings.py` (shared with `train.py`): tree 1 and tree 2 are boosted trees (chosen by the model study), rf12 and rf16 random forests on the laptop. Also the single trees and setups the model study compares |
| `download_mafaulda.py` | 1 | Downloads the 3 parts we use (normal, imbalance, horizontal misalignment: 579 recordings, about 4 GB) from Kaggle. Needs a Kaggle API key. Safe to run again: it skips files already downloaded |
| `prepare_mafaulda.py` | 1 | Turns the recordings into what our device's sensors would record, cuts them into 1 second windows, and computes the 16 numbers with `laptop/sim_features.py` |
| `check_unsure.py` | 2 | Checks the ladder can work: is tree 1 sometimes unsure, more often wrong when unsure, and do the helpers fix those windows? Main test (pass/fail) and, for MaFaulDa, the hard test (reported). Saves `data/results/<dataset>/phase2_predictions.csv` and `phase2_sure_vs_wrong.png` |
| `run_ladder.py` | 3 | Trains the models per test group and runs V1–V4 on every test window, with energy from `laptop/energy_model.py`. Writes the results tables, scores them with `score_results.py`, and saves V3 and V4 with t = u from 0.30 to 1.00 (`phase3_threshold_sweep.csv`) |
| `learn_policy.py` | 4 | Learns t and u (the same grid search as `train.py`) **only on the training groups**, applies V5 to the test group, and compares V5 with everything else. Makes the main graph `phase4_main_graph.png`: V4 at every t = u vs V5 at every lam. Also writes the board and laptop files |
| `run_all.py` | 1–4, 5c | The one command: runs every phase with repeats, then hands the tables to `report.py` |
| `alert_score.py` | 4 | What a person sees: scores the chip's own alert rule (3 answers in a row, read from `firmware/fan_monitor/fan_config.h`) on long streams of the test recordings: faults caught, seconds to the alert, wrong fault named, false alarms. Same models and answers, nothing retrained |
| `model_study.py` | 4 | Which model on the chip, and which numbers: tries single trees, deeper trees, small forests and boosted trees, with and without speed numbers, picks by training-only cost and 4 rules fixed in advance. Writes `data/results/<dataset>/study_*.csv`; `report.py` adds the section to `RESULTS.md` |
| `speed_features.py` | 4 | The speed numbers tested in the model study (fan speed from the vibration, and its 1x/2x/3x strength). Tested, not adopted |
| `replay_models.py` | – | Trains the models the simulation uses: the same models as `ml/`, without the test group |
| `run_sim.py` | – | The full-system simulation in one command (see above): starts the laptop side, runs the virtual ESP32, writes `SIMULATION.md` |
| `score_sim.py` | – | Scores the virtual ESP32's own logs; a window with no answer counts as wrong |
| `build_viewer.py` | – | Builds `simulation_viewer.html` from the saved logs and results (page layout in `viewer/template.html`) |
| `check_hardware.py` | 5d | Success claim 5: scores the board's summaries and compares V5 with the software's prediction (PASS / FAIL), writes `HARDWARE.md` |
| `report.py` | 4 | Writes `results/<dataset>/RESULTS.md` and its graphs (main graph, confusion, battery table). Only writes; computes nothing new |
| `score_results.py` | 4 | Reads results tables and gives the scores, the success checks (PASS / FAIL) and 2 charts for the report |

## Running the steps one by one

From the project folder (each takes `--dataset fan` too, except the MaFaulDa download and prep):

```powershell
python ml/download_mafaulda.py
python ml/prepare_mafaulda.py
python ml/check_unsure.py
python ml/run_ladder.py
python ml/learn_policy.py
```

## Outputs (in `data/`, not uploaded to GitHub)

Results go to `data/results/<dataset>/`. The MaFaulDa windows and features:

| File | What's in it |
|---|---|
| `data/windows/mafaulda_windows.npz` | Raw windows: `vib` (1,000 × 3 MPU6050 counts), `mic` (1,000 ADC counts = 0.25 s), `label`, `group`, `speed_band` |
| `data/windows/mafaulda_index.csv` | One row per window: recording, label, severity, speed, speed group |
| `data/windows/mafaulda_meta.json` | Every setting and scale used, for the report |
| `data/features/mafaulda_group0.csv` … `group4.csv` | The 16 numbers per window, in the same CSV format as `laptop/record.py`, one file per speed group |

Labels: `0 normal, 1 imbalance, 2 misalignment`.

- **`group` (0–4), for the main test.** Recordings are dealt out by speed within each fault type and severity, so every group covers the whole speed range.
- **`speed_band` (0–4), for the hard test only.** `0` is the slowest fifth of recordings, `4` the fastest.

The feature files are split by `group`. Their `time` column is the window `id` in `mafaulda_index.csv`, so the speed band can be looked up there.

## Scoring (`score_results.py`)

```powershell
python ml/score_results.py --demo                       # made-up table, checks the script itself
python ml/score_results.py data/results/results_*.csv   # real results
```

**Results table format.** CSV, one row per test window:

| Column | What it is |
|---|---|
| `version` | `V1` … `V5`, or `V2MIC` |
| `true` | true label |
| `step` | which step decided: `1` vibration, `2` mic, `3` laptop |
| `pred` | predicted label |
| `mJ` | energy the device used for this window (from `laptop/energy_model.py`) |
| `s` | optional: how long the window took, in seconds (for the extra wait) |
| `group` | optional: the speed group, for the per-group table |

Every version must be tested on the **same** windows, or the comparison isn't fair (the script warns if they aren't).

**What it gives** (in `data/results/`):
- `scores.csv`: per version, the macro F1, accuracy, mJ per window, % decided by each step, Wi-Fi messages per 100 windows, checks per battery charge (2,000 mAh at 3.7 V) and the extra wait per window
- `scores_by_group.csv`: macro F1 per speed group
- `accuracy_vs_energy.png` and `steps.png`
- The success checks from `docs/PROJECT_PLAN.md` section 5, each printed as PASS, FAIL or SKIP:
  - "within 2%" = at most 0.02 F1 below
  - "about the same accuracy" = within 0.01 F1
  - "about the same energy" = within 5%
