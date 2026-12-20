# ml/

The software proof on a public dataset (MaFaulDa, `docs/PROJECT_PLAN.md` Part 1), and the same code on our fan's recordings (Phase 5c).

## One command

```powershell
python ml/run_all.py                    # MaFaulDa: Phases 1-4, 10 repeats, about 5 minutes
python ml/run_all.py --dataset fan      # fan: laptop/data/rec_*.csv, test on a day never seen
python ml/run_all.py --repeats 2        # quicker
```

It writes `results/<dataset>/RESULTS.md` with every table, check and graph. That folder is kept in git, so the group can read the results without the data. Every number comes with an error bar (mean ± std over the repeats).

**Fan recordings** must keep `record.py`'s names (`rec_YYYYMMDD_HHMMSS.csv`): the date in the name is the test group. At least 3 different days are needed. To test on whole files instead (for example Danish's simulated fans): `--files "path/*.csv" --group-by file`.

## Tests

```powershell
python -m pytest ml/tests -q            # about 15 seconds, needs no data
```

Run them after changing anything in `ml/`. They check the scoring against hand-worked numbers, the path each window takes down the ladder, that the cutoff search matches `train.py`, the fair test groups, and reading fan recordings.

## Files

| File | Phase | What it does |
|---|---|---|
| `paths.py` | – | Project folders, and access to Danish's shared code in `laptop/` |
| `datasets.py` | – | Everything dataset-specific: MaFaulDa and fan recordings, their labels and test groups |
| `models.py` | – | The ladder's models (tree 1, tree 2, rf16, rf12) in one place |
| `download_mafaulda.py` | 1 | Downloads the 3 parts we use (normal, imbalance, horizontal misalignment: 579 recordings, about 4 GB) from Kaggle. Needs a Kaggle API key. Safe to run again: it skips files already downloaded |
| `prepare_mafaulda.py` | 1 | Turns the recordings into what our device's sensors would record, cuts them into 1 second windows, and computes the 16 numbers with `laptop/sim_features.py` |
| `check_unsure.py` | 2 | Checks the ladder can work: is tree 1 sometimes unsure, more often wrong when unsure, and do the helpers fix those windows? Main test (pass/fail) and, for MaFaulDa, the hard test (reported). Saves `data/results/<dataset>/phase2_predictions.csv` and `phase2_sure_vs_wrong.png` |
| `run_ladder.py` | 3 | Trains the models per test group and runs V1, V2, V3 and No-mic on every test window, with energy from `laptop/energy_model.py`. Writes the results tables, scores them with `score_results.py`, and saves V3 and No-mic at thresholds 0.30–1.00 (`phase3_threshold_sweep.csv`) |
| `learn_policy.py` | 4 | Learns the policy (Danish's gates and cutoffs) **only on the training groups**, applies it to the test group, and compares V4 with everything else. Makes the main graph `phase4_main_graph.png`: V3 at every threshold vs V4 at every lam |
| `run_all.py` | 1–4, 5c | The one command: runs everything with repeats and writes `results/<dataset>/RESULTS.md` |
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

`V2MIC` in the results is a software-only reference: always listen and send all 16 numbers to the laptop. It shows the best accuracy possible and what it costs. It is not a firmware version and is not used in the pass/fail checks.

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
| `version` | `V1`, `V2`, `V3`, `V4` or `NOMIC` |
| `true` | true label |
| `step` | which step decided: `1` vibration, `2` mic, `3` laptop |
| `pred` | predicted label |
| `mJ` | energy the device used for this window (from `laptop/energy_model.py`) |
| `group` | optional: the speed group, for the per-group table |

Every version must be tested on the **same** windows, or the comparison isn't fair (the script warns if they aren't).

**What it gives** (in `data/results/`):
- `scores.csv`: per version, the macro F1, accuracy, mJ per window, % decided by each step, and Wi-Fi messages per 100 windows
- `scores_by_group.csv`: macro F1 per speed group
- `accuracy_vs_energy.png` and `steps.png`
- The success checks from `docs/PROJECT_PLAN.md` section 5, each printed as PASS, FAIL or SKIP:
  - "within 2%" = at most 0.02 F1 below
  - "about the same accuracy" = within 0.01 F1
  - "about the same energy" = within 5%
