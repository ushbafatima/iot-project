# Handover: `ml/` → Danish

Where the software proof stands, and what to do next to run it on the fan.

## 1. What's done

- **Phases 1–4 on MaFaulDa are finished.** Every table, check and graph is in [`results/mafaulda/RESULTS.md`](../results/mafaulda/RESULTS.md) (10 repeats, mean ± std).
- **`ml/` uses your design:** V1–V5, with V5 = learned t and u.
  - Every version's route comes from your `laptop/ladder.py` (`route`).
  - Energy comes from `laptop/energy_model.py`.
  - The device files are written by your `laptop/device_export.py`.
- **The same code runs on fan recordings** (Phase 5c). It was tried end to end on your simulated fans.
- **Tests:** `python -m pytest ml/tests -q` (22 tests, no data needed). Two of them check that `ml/` matches your code:
  - every version takes the same path as `ladder.route`
  - the t and u search gives exactly the same t and u as `train.py`'s search

## 2. What you need to do

### Step 1: fix `train.py` (5 minutes)

Add `class_weight="balanced"` to tree 1, tree 2 and both forests. Without it, "normal" (the smallest class) gets ignored: on MaFaulDa, tree 1 got most normal windows wrong. `ml/models.py` already uses it.

### Step 2: record the fan (Phase 5b)

- Record **every fault on at least 3 different days**, and re-tape the sensor each day.
- Include some subtle faults (tiny Blu Tack, a light paper touch). Without them, every version scores about 100% and the comparison shows nothing.
- **Keep `record.py`'s file names** (`rec_YYYYMMDD_HHMMSS.csv`) in `laptop/data/`. The date in the name decides the test day: the code trains on some days and tests on a day it never saw.
- Flash the current firmware first (mic 0.25 s, `MIC_N` 1000), so the 16 numbers match what the models expect.

### Step 3: run the software on the fan (Phase 5c)

One command:

```powershell
python ml/run_all.py --dataset fan
```

It writes 2 things:

| What | Where | In git? |
|---|---|---|
| The fan's results report (tables, checks, graphs) | `results/fan/RESULTS.md` | yes |
| The fan's device files: tree 1, tree 2, learned t and u | `ml/device_files/fan/` | no (rebuilt by the command) |

It refuses to run with fewer than 3 days, or with files missing any of the 16 numbers.

### Step 4: load the fan models for the live test (Phase 5d)

The order matters, because `train.py` also writes the device files:

1. Run `python laptop/train.py` first, for the **laptop forests** (with Step 1's fix).
2. **Then** copy the files from `ml/device_files/fan/`, so they replace what `train.py` wrote:
   - `model_step1.h`, `model_step2.h`, `thresholds.h` → `firmware/fan_monitor/`
   - `thresholds.json` → `laptop/models/`
3. Flash, and run V1–V5 live.

**Why take t and u from `ml/` and not from `train.py`?** `train.py` learns t and u from the trees' answers on their **own training data**, where the trees look more confident than they really are. That gives a t and u that are too low: the board would listen and ask the laptop less often than it should, and miss more faults. `ml/` learns t and u from answers on data the trees **didn't** train on, so the confidences are honest. The trees themselves are the same method in both.

## 3. Where things are

| File | What it does |
|---|---|
| `ml/run_all.py` | The one command (all phases, repeats, report, device files) |
| `ml/datasets.py` | MaFaulDa and fan recordings: labels, test groups, file checks |
| `ml/models.py` | The model settings (tree 1, tree 2, both forests) |
| `ml/run_ladder.py` | V1–V4 on test windows, using `ladder.route` |
| `ml/learn_policy.py` | Learns t and u (V5) on training groups only, plus the device export |
| `ml/score_results.py` | Scores and the 4 success checks from `docs/PROJECT_PLAN.md` section 5 |
| `ml/README.md` | Full details: every file, output and option |

## 4. Open points

- **Energy is estimated from the part specs**, not measured. Your 4 step measurements in Phase 5d will show how close the estimate is.
- **The MaFaulDa hard test** (testing at speeds far outside training) is reported, not judged. Every version drops there, which is expected, and the report says so.
- **Fan results can only be judged once the recordings exist.** Until then, everything in `results/` is MaFaulDa.
