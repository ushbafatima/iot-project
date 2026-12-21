# Handover: `ml/` → Danish

Where the software proof stands, and what to do next to run it on the fan.

## 1. What's done

- **Phases 1–4 on MaFaulDa are finished.** Every table, check and graph is in [`results/mafaulda/RESULTS.md`](../results/mafaulda/RESULTS.md) (10 repeats, mean ± std).
- **`ml/` uses your design:** V1–V5, with V5 = learned t and u.
  - Every version's route comes from your `laptop/ladder.py` (`route`).
  - Energy comes from `laptop/energy_model.py`.
  - The chip's models are now **small boosted trees** (see "New: the chip model" below). Their C files are written by `laptop/device_export.py` (now the one exporter, for `train.py` and `ml/`), with the **same functions your firmware already calls** (`model1_predict`, `model2_predict`). The model settings are in `laptop/model_settings.py`, used by both.
- **The same code runs on fan recordings** (Phase 5c). It was tried end to end on your simulated fans.
- **Tests:** `python -m pytest ml/tests -q` (63 tests, no data needed). Two of them check that `ml/` matches your code:
  - every version takes the same path as `ladder.route`
  - the t and u search gives exactly the same t and u as `train.py`'s search
- **The full-system simulation runs in one command:** `python ml/run_sim.py` (needs Mosquitto). It uses your replay mode: the virtual ESP32 plays unseen MaFaulDa windows over MQTT. Results in `results/mafaulda/SIMULATION.md`:
  - **online:** the system works, and matches `ml/` on the same windows exactly (V5 F1 0.977 in both: the same models)
  - **offline:** with no laptop, V5 still gets F1 0.977 (it almost never needs the laptop), while V2 drops to 0
  - **fault story:** on all 5 test groups, V5 caught 25 of 25 faults, in about 4 s on average, with the fewest false alarms

### New: the chip model (model study, `RESULTS.md` "Model study")

- **What changed:** tree 1 and tree 2 are now small boosted trees (30 rounds of depth-3 trees) instead of one decision tree each. Same 16 numbers, same ladder, same t and u search.
- **Why:** on MaFaulDa (10 repeats, unseen recordings) V5 goes from F1 0.924 to 0.954, the chip alone (V1) from 0.72 to 0.85, false alarms from 2.2 to 0.8 per 100 healthy seconds, and V5 asks the laptop for under 1% of windows instead of 16%.
- **What it costs on the board:** about 15 KB of flash per model (2 models) and about 270 comparisons per answer: microseconds on the S3. `#include <math.h>` for `expf`, already in the headers.
- **What you need to change in the firmware:** nothing in the code. The new `model_step1.h` and `model_step2.h` are drop-in replacements (checked: the C file holds exactly the trained model, a Python copy of the C loop gives the same answers on 100% of windows, and both headers compile together with `-Wall -Wextra -Werror`).
- **Speed-aware numbers** (an FFT, the running speed and the 1x / 2x peaks) were tested too and **not** adopted: almost no gain on top of the boosted trees, and they'd need new firmware code and a new recording format. The code stays in `ml/speed_features.py` if you ever want it.

### What changed in your `laptop/sim_device.py`

Nothing existing changed behaviour except one bug fix:

1. **Bug fix:** when the laptop doesn't answer, the simulation now charges the full 2 s the radio waits, like `net.h` does. Before, it charged the normal 0.15 s, so every failed offload was about 925 mJ too cheap, and an outage looked almost free.
2. **New option `--scenario`** (you OK'd it): plays a fault story, for example `--scenario "normal:15,imbalance:40,normal:15,misalignment:40,normal:15"`, through all 5 versions with your alert logic. With `--replay`, windows are never repeated: a story needing more windows than the test group has is refused.
3. **New log column `alert`** at the end of `device_v*.csv`: the class of the alert sent in that window, or -1. Everything reads columns by name, so nothing else changes.

### An idea for the firmware (your call)

Offline, every request to the laptop keeps the radio on for 2 s, so V5's energy goes from 291 to 476 mJ per window. If the board **stopped asking the laptop for a while after a few failed requests in a row** (and tried again later), it would keep most of that energy. A few lines in `net.h` / `fan_monitor.ino`.

## 2. What you need to do

### Who does what (one job per tool)

| Tool | Its job | Owner |
|---|---|---|
| `ml/run_all.py` | Makes **the report numbers** (every version tested on days never seen, 10 repeats, the checks) **and everything the board and laptop run**, trained on all the recordings, in `ml/esp32_export/<dataset>/` | Ushba |
| `laptop/train.py` | Your quick check right after recording. Same models (`laptop/model_settings.py`) and same exporter (`laptop/device_export.py`) as `ml/`, but t and u from a quick split, so the live test uses the `ml/run_all.py` files | Danish |

The board then runs exactly the models and the t and u that the report tested, with nothing copied between two trainings.

### Step 1: `class_weight="balanced"` in `train.py` ✅ done

All the models use `class_weight="balanced"` (now set once, in `laptop/model_settings.py`, for `train.py` and `ml/`). Without it, "normal" (the smallest class) gets mostly ignored. (Checked: with balanced weights, the confidence in the exported C code is exactly the confidence Python learns t and u from.)

### Step 2: record the fan (Phase 5b)

- Flash the current firmware first (mic 0.25 s, `MIC_N` 1000), so the 16 numbers match what the models expect.
- Record **every fault on at least 3 different days**, and re-tape the sensor each day.
- Include some subtle faults (tiny Blu Tack, a light paper touch). Without them, every version scores about 100% and the comparison shows nothing.
- **Keep `record.py`'s file names** (`rec_YYYYMMDD_HHMMSS.csv`) in `laptop/data/`. The date in the name is the test day.
- **Send the recordings to Ushba** (a zip on Drive or WhatsApp): `laptop/data/` isn't in git, so pushing doesn't share them.

### Step 3: the report numbers on the fan (Phase 5c, Ushba)

Ushba puts the recordings in `laptop/data/` and runs:

```powershell
python ml/run_all.py --dataset fan
```

- Trains on some days and tests on a day it never saw, every day once, and writes `results/fan/RESULTS.md` (tables, the 4 checks, graphs).
- Refuses to run with fewer than 3 days, or with files missing any of the 16 numbers.
- It also writes **the board and laptop files** into `ml/esp32_export/fan/` (not in git), trained on all the recordings: `model_step1.h`, `model_step2.h`, `thresholds.h`, and `tree1`, `tree2`, `rf12`, `rf16` `.joblib` with `thresholds.json`. Ushba sends you that folder (zip).

### Step 4: the board and laptop models for the live test (Phase 5d)

- Copy `model_step1.h`, `model_step2.h` and `thresholds.h` from that folder into `firmware/fan_monitor/`, **commit them** (so git holds exactly what the board runs), and flash. Nothing else in the firmware changes.
- Start the laptop side with the same folder, from `laptop/`: `python fog_server.py --models ../ml/esp32_export/fan --logs logs/hw`.
- Then run V1–V5 live (`v1` … `v5` on `fan/cmd`).
- If you run `train.py` after this, it overwrites those 3 files with its quick-check models: `git checkout firmware/fan_monitor/` brings the committed ones back.

### Step 5: the live test, and does it match? (Phase 5d)

- Do it on a **new day**, after re-taping the sensor, so it's a day the models never saw (like the report's test days).
- Start `fog_server.py` as in Step 4. Wire the INA219, or the energy can't be checked.
- For each version (V5 at least): run each fault for **at least 3 summaries** (3 minutes with `s60`).
- **Type the true fault in `fog_server.py` the moment you switch it.** The next summary mixes the old and new fault, and the check leaves it out by itself. The first summary of each version is left out too.
- Then, from the project folder:

```powershell
python ml/check_hardware.py --logs laptop/logs/hw --dataset fan
```

- It writes `results/fan/HARDWARE.md`: V5's macro F1, % to the laptop and energy, board vs software, with PASS or FAIL. The allowed gaps were fixed before any live data (F1 ±0.10, laptop ±10 points, energy ±25%).
- Send `laptop/logs/hw/` to Ushba too (logs aren't in git).

## 3. Where things are

| File | What it does |
|---|---|
| `ml/run_all.py` | The one command (all phases, repeats, device files) |
| `ml/report.py` | Writes `RESULTS.md` and its graphs |
| `ml/run_sim.py` | The full-system simulation (your replay mode, online and offline) in one command |
| `ml/score_sim.py` | Scores the virtual ESP32's logs |
| `ml/build_viewer.py` | The simulation viewer: `results/mafaulda/simulation_viewer.html` |
| `ml/check_hardware.py` | Success claim 5: board vs software, PASS / FAIL (`HARDWARE.md`) |
| `ml/datasets.py` | MaFaulDa and fan recordings: labels, test groups, file checks |
| `ml/models.py` | The model settings (tree 1, tree 2, both forests) |
| `ml/run_ladder.py` | V1–V4 on test windows, using `ladder.route` |
| `ml/learn_policy.py` | Learns t and u (V5) on training groups only, plus the device export |
| `ml/score_results.py` | Scores and the 4 success checks from `docs/PROJECT_PLAN.md` section 5 |
| `ml/alert_score.py` | Scores the alerts a person sees (your `checkAlert` rule, `ALERT_AGREE` read from `fan_config.h`) |
| `ml/README.md` | Full details: every file, output and option |

## 4. Open points

- **Energy is estimated from the part specs**, not measured. Your 4 step measurements in Phase 5d will show how close the estimate is, and the live test's INA219 numbers are checked against it by `check_hardware.py`.
- **LEDs and beep follow every single second** (`fan_monitor.ino`, `alert = cls > 0` in the loop): one wrong second makes the fan beep. They could follow the alert state instead, which already waits for `ALERT_AGREE` answers in a row. Your call, it's your firmware.
- **The MaFaulDa hard test** (testing at speeds far outside training) is reported, not judged. Every version drops there, which is expected, and the report says so.
- **Fan results can only be judged once the recordings exist.** Until then, everything in `results/` is MaFaulDa.
