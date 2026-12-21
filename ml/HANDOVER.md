# Handover: `ml/` → Danish

Where the software proof stands, and what to do next to run it on the fan.

## 1. What's done

- **Phases 1–4 on MaFaulDa are finished.** Every table, check and graph is in [`results/mafaulda/RESULTS.md`](../results/mafaulda/RESULTS.md) (10 repeats, mean ± std).
- **`ml/` uses your design:** V1–V5, with V5 = learned t and u.
  - Every version's route comes from your `laptop/ladder.py` (`route`).
  - Energy comes from `laptop/energy_model.py`.
  - The device files are written by your `laptop/device_export.py`.
- **The same code runs on fan recordings** (Phase 5c). It was tried end to end on your simulated fans.
- **Tests:** `python -m pytest ml/tests -q` (29 tests, no data needed). Two of them check that `ml/` matches your code:
  - every version takes the same path as `ladder.route`
  - the t and u search gives exactly the same t and u as `train.py`'s search
- **The full-system simulation runs in one command:** `python ml/run_sim.py` (needs Mosquitto). It uses your replay mode: the virtual ESP32 plays unseen MaFaulDa windows over MQTT. Results in `results/mafaulda/SIMULATION.md`:
  - **online:** the system works, and matches `ml/` on the same windows (V5 F1 0.960 vs 0.964)
  - **offline:** with no laptop, V5 still gets F1 0.878, while V2 drops to 0
  - **fault story:** on all 5 test groups, V5 caught 25 of 25 faults, in about 5 s on average

### What changed in your `laptop/sim_device.py`

Nothing existing changed behaviour except one bug fix:

1. **Bug fix:** when the laptop doesn't answer, the simulation now charges the full 2 s the radio waits, like `net.h` does. Before, it charged the normal 0.15 s, so every failed offload was about 925 mJ too cheap, and an outage looked almost free.
2. **New option `--scenario`** (you OK'd it): plays a fault story, for example `--scenario "normal:15,imbalance:40,normal:15,misalignment:40,normal:15"`, through all 5 versions with your alert logic. With `--replay`, windows are never repeated: a story needing more windows than the test group has is refused.
3. **New log column `alert`** at the end of `device_v*.csv`: the class of the alert sent in that window, or -1. `evaluate.py` reads columns by name, so it's unaffected.

### An idea for the firmware (your call)

Offline, every request to the laptop keeps the radio on for 2 s, so V5's energy goes from 291 to 476 mJ per window. If the board **stopped asking the laptop for a while after a few failed requests in a row** (and tried again later), it would keep most of that energy. A few lines in `net.h` / `fan_monitor.ino`.

## 2. What you need to do

### Who does what (one job per tool)

| Tool | Its job | Owner |
|---|---|---|
| `laptop/train.py` | Makes **everything the board and laptop run**: tree 1, tree 2, t and u (firmware headers), and the laptop forests (`models/`) | Danish |
| `ml/run_all.py` | Makes **the report numbers**: every version tested on days never seen, 10 repeats, the 4 checks | Ushba |

Both use the same models (`ladder.py`, the same tree and forest settings) and the same t and u search, so the board runs the same method that `ml/` tested on days it never saw. Nothing is copied by hand between them.

### Step 1: `class_weight="balanced"` in `train.py` ✅ done

All 6 models in `train.py` now use `class_weight="balanced"`, like `ml/models.py`, so both train exactly the same models. Without it, "normal" (the smallest class) gets mostly ignored. (Checked: with balanced weights, the confidence in the exported C code is exactly the confidence Python learns t and u from.)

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
- It also writes device files into `ml/esp32_export/fan/` (not in git). **Don't flash these**: they're only there to cross-check that `ml/` and `train.py` learn about the same t and u. The board's files come from Step 4.

### Step 4: the board and laptop models for the live test (Phase 5d)

From the `laptop/` folder:

```powershell
python train.py --data "data/rec_*.csv"
```

- Give `--data` explicitly: the default `data/*.csv` would also pick up simulated fans (`sim_*.csv`).
- It writes `model_step1.h`, `model_step2.h`, `thresholds.h` into `firmware/fan_monitor/`, and the forests and `thresholds.json` into `laptop/models/` (what `fog_server.py` and `sim_device.py` load).
- Then flash, start `fog_server.py`, and run V1–V5 live (`v1` … `v5` on `fan/cmd`).
- Compare: t and u printed by `train.py` vs the ones in `results/fan/RESULTS.md` should be close. If they're far apart, tell Ushba before the live test: it would mean one recording day is very different from the others.

### Step 5: the live test, and does it match? (Phase 5d)

- Do it on a **new day**, after re-taping the sensor, so it's a day the models never saw (like the report's test days).
- Start `python fog_server.py --logs logs/hw`. Wire the INA219, or the energy can't be checked.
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
