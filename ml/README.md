# ml/

The software proof on a public dataset (MaFaulDa). See `docs/PROJECT_PLAN.md`, Part 1.

## Files

| File | Phase | What it does |
|---|---|---|
| `download_mafaulda.py` | 1 | Downloads the 3 parts we use (normal, imbalance, horizontal misalignment: 579 recordings, about 4 GB) from Kaggle. Needs a Kaggle API key. Safe to run again: it skips files already downloaded |
| `prepare_mafaulda.py` | 1 | Turns the recordings into what our device's sensors would record, cuts them into 1 second windows, and computes the 16 numbers with `laptop/sim_features.py` |

## How to run

From the project folder:

```powershell
python ml/download_mafaulda.py
python ml/prepare_mafaulda.py
```

## Outputs (in `data/`, not uploaded to GitHub)

| File | What's in it |
|---|---|
| `data/windows/mafaulda_windows.npz` | Raw windows: `vib` (1,000 × 3 MPU6050 counts), `mic` (4,000 ADC counts), `label`, `group` |
| `data/windows/mafaulda_index.csv` | One row per window: recording, label, severity, speed, speed group |
| `data/windows/mafaulda_meta.json` | Every setting and scale used, for the report |
| `data/features/mafaulda_group0.csv` … `group4.csv` | The 16 numbers per window, in the same CSV format as `laptop/record.py`, one file per speed group |

Labels: `0 normal, 1 imbalance, 2 misalignment`. Speed groups: `0` slowest … `4` fastest.
