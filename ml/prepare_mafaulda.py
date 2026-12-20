"""Phase 1: turn MaFaulDa recordings into what OUR device's sensors would record.

Input:  data/raw/mafaulda/<part>/.../<speed>.csv.zip   (from ml/download_mafaulda.py)
Output: data/windows/mafaulda_windows.npz    raw windows (the agreed "raw windows" format)
        data/windows/mafaulda_index.csv      one row per window: label, speed, group, speed band, ...
        data/windows/mafaulda_meta.json      every setting and scale used (for the report)
        data/features/mafaulda_group<g>.csv  the 16 numbers per window, in the same CSV format
                                             as laptop/record.py, one file per test group
                                             ("time" = the window id in mafaulda_index.csv)

Run from the project folder:
    python ml/prepare_mafaulda.py

What happens to each recording (5 s at 50,000 readings per second):
  1. Vibration: the 3 axes of the sensor nearest the motor (underhang).
     Mapped like the MPU6050 taped on the fan: x = radial, y = tangential (the plane the
     rotor spins in), z = axial.
  2. Vibration is low-pass filtered at 184 Hz (the MPU6050 filter setting in sensors.h)
     and slowed down to 1,000 readings per second.
  3. Sound (microphone) is slowed down to 4,000 readings per second.
  4. Units: MaFaulDa doesn't state its units clearly, so we use ONE fixed scale for the
     whole dataset (not per recording, so the differences between faults stay intact):
       vibration -> MPU6050 counts (+-4 g, 8,192 per g); the strongest 0.1% of readings map
                    to 2.5 g, and 1 g of gravity is added on z, like the real sensor
       sound     -> 12-bit ADC counts centred at 2,048; the strongest 0.1% map to +-1,500
  5. A little sensor noise is added, like the cheap sensors would have (fixed random seed):
       MPU6050 about 5 mg, ADC about 4 counts.
  6. Cut into 1 second windows: 5 per recording, 1,000 x 3 vibration readings, plus the
     first 0.25 s of sound in that second (1,000 readings), because the mic only listens
     for 0.25 s when tree 1 is unsure.
  7. Each recording gets a test group (0 ... 4), so we can train on 4 groups and test on
     recordings never seen. Recordings are "dealt out like cards": within each fault type
     and severity, sorted by speed, 1st -> group 0, 2nd -> group 1, ... 6th -> group 0 again.
     So every group covers the whole speed range, with every fault type and severity, and
     a test recording is always at a speed the models never trained on.
  8. Each recording also gets a speed band (0 = slowest ... 4 = fastest, equal numbers of
     recordings). It is only for the extra "hard test": train on 4 bands, test on the 5th,
     so the models must guess at speeds far outside what they trained on.
"""
import io
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "mafaulda"
WIN_DIR = ROOT / "data" / "windows"
FEAT_DIR = ROOT / "data" / "features"

# Danish's feature code: same 16 numbers as the firmware
sys.path.insert(0, str(ROOT / "laptop"))
from common import FEATURES  # noqa: E402
from sim_features import accel_features, mic_features  # noqa: E402

LAB_HZ = 50_000
ACC_HZ, MIC_HZ = 1_000, 4_000           # device rates (fan_config.h)
WIN_S = 1.0
MIC_S = 0.25                            # the mic listens 0.25 s (agreed, PROJECT_PLAN.md)
ACC_N, MIC_N = int(ACC_HZ * WIN_S), int(MIC_HZ * MIC_S)
MIC_STEP = int(MIC_HZ * WIN_S)          # sound readings per 1 s window, before cutting
MPU_LPF_HZ = 184                        # sensors.h: accel low-pass 184 Hz
COUNTS_PER_G = 8192                     # +-4 g range
VIB_TOP_G = 2.5                         # strongest 0.1% of vibration -> 2.5 g
MIC_TOP_COUNTS = 1500                   # strongest 0.1% of sound -> +-1,500 around 2,048
NOISE_G = 0.005                         # MPU6050 noise, about 5 mg
NOISE_ADC = 4.0                         # ADC noise, counts
N_GROUPS = 5
SEED = 0

LABELS = {"normal": 0, "imbalance": 1, "horizontal-misalignment": 2}
LABEL_NAMES = ["normal", "imbalance", "misalignment"]

# MaFaulDa columns
TACHO, UH_AXIAL, UH_RADIAL, UH_TANGENTIAL, MIC = 0, 1, 2, 3, 7


def recording_info(path: Path) -> dict:
    rel = path.relative_to(RAW).as_posix()               # imbalance/6g/13.9264.csv.zip
    parts = rel.split("/")
    return {
        "recording": rel[: -len(".csv.zip")],
        "part": parts[0],
        "label": LABELS[parts[0]],
        "severity": parts[1] if len(parts) > 2 else "none",
        "speed_hz": float(parts[-1][: -len(".csv.zip")]),
    }


def read_and_slow_down(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns vibration (5000, 3) and sound (20000,) at device rates, still in lab units."""
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    d = pd.read_csv(io.BytesIO(raw), header=None).to_numpy(dtype=np.float64)
    vib = d[:, [UH_RADIAL, UH_TANGENTIAL, UH_AXIAL]]      # x, y, z
    vib = vib - vib.mean(axis=0)
    sos = signal.butter(4, MPU_LPF_HZ, fs=LAB_HZ, output="sos")
    vib = signal.sosfiltfilt(sos, vib, axis=0)
    vib = signal.resample_poly(vib, 1, LAB_HZ // ACC_HZ, axis=0)
    mic = d[:, MIC] - d[:, MIC].mean()
    mic = signal.resample_poly(mic, MIC_HZ // 2000, LAB_HZ // 2000)
    return vib.astype(np.float32), mic.astype(np.float32)


def main() -> None:
    paths = sorted(RAW.rglob("*.csv.zip"))
    if not paths:
        raise SystemExit("No recordings found. Run ml/download_mafaulda.py first.")
    infos = [recording_info(p) for p in paths]
    counts = pd.Series([i["part"] for i in infos]).value_counts()
    print(f"{len(paths)} recordings found:\n{counts.to_string()}\n", flush=True)

    print("Reading and slowing down to device rates...", flush=True)
    vibs, mics = [], []
    with ProcessPoolExecutor() as pool:
        for k, (v, m) in enumerate(pool.map(read_and_slow_down, [str(p) for p in paths], chunksize=4), 1):
            vibs.append(v)
            mics.append(m)
            if k % 50 == 0 or k == len(paths):
                print(f"  {k}/{len(paths)}", flush=True)

    # One fixed scale for the whole dataset
    vib_top = float(np.quantile(np.abs(np.concatenate(vibs)), 0.999))
    mic_top = float(np.quantile(np.abs(np.concatenate(mics)), 0.999))
    vib_to_counts = VIB_TOP_G * COUNTS_PER_G / vib_top
    mic_to_counts = MIC_TOP_COUNTS / mic_top

    rng = np.random.default_rng(SEED)
    win_vib, win_mic, rows = [], [], []
    clip_vib = clip_mic = total_vib = total_mic = 0
    for info, v, m in zip(infos, vibs, mics):
        n_win = min(len(v) // ACC_N, len(m) // MIC_STEP)
        for w in range(n_win):
            a = v[w * ACC_N:(w + 1) * ACC_N] * vib_to_counts
            a[:, 2] += COUNTS_PER_G                          # gravity on z
            a += rng.normal(0, NOISE_G * COUNTS_PER_G, a.shape)
            s = 2048 + m[w * MIC_STEP:w * MIC_STEP + MIC_N] * mic_to_counts   # first 0.25 s
            s += rng.normal(0, NOISE_ADC, s.shape)
            clip_vib += np.count_nonzero(np.abs(a) > 32767)
            clip_mic += np.count_nonzero((s < 0) | (s > 4095))
            total_vib += a.size
            total_mic += s.size
            win_vib.append(np.clip(np.round(a), -32768, 32767).astype(np.int16))
            win_mic.append(np.clip(np.round(s), 0, 4095).astype(np.uint16))
            rows.append({**info, "window": w})

    index = pd.DataFrame(rows)
    per_rec = index.groupby("recording")[["label", "severity", "speed_hz"]].first()
    # test groups: dealt out by speed within each fault type and severity
    rank = per_rec.groupby(["label", "severity"])["speed_hz"].rank(method="first").astype(int) - 1
    index["group"] = index["recording"].map(rank % N_GROUPS)
    # speed bands (hard test only): equal numbers of recordings, slowest to fastest
    bands = pd.qcut(per_rec["speed_hz"].rank(method="first"), N_GROUPS, labels=False).astype(int)
    index["speed_band"] = index["recording"].map(bands)
    index.insert(0, "id", np.arange(len(index)))
    index["label_name"] = index["label"].map(lambda i: LABEL_NAMES[i])

    vib_arr = np.stack(win_vib)
    mic_arr = np.stack(win_mic)
    WIN_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WIN_DIR / "mafaulda_windows.npz", vib=vib_arr, mic=mic_arr,
                        label=index["label"].to_numpy(), group=index["group"].to_numpy(),
                        speed_band=index["speed_band"].to_numpy())
    index.to_csv(WIN_DIR / "mafaulda_index.csv", index=False)

    group_speeds = index.groupby("group")["speed_hz"].agg(["min", "max"]).round(2)
    band_speeds = index.groupby("speed_band")["speed_hz"].agg(["min", "max"]).round(2)
    meta = {
        "dataset": "MaFaulDa (Kaggle copy josh101/machinery-fault-database-induction-motor-fault)",
        "labels": LABEL_NAMES,
        "vibration_sensor": "underhang accelerometer; x = radial, y = tangential, z = axial",
        "acc_hz": ACC_HZ, "mic_hz": MIC_HZ, "window_s": WIN_S, "mic_s": MIC_S,
        "mpu_lowpass_hz": MPU_LPF_HZ, "counts_per_g": COUNTS_PER_G, "gravity_axis": "z",
        "vib_scale": {"lab_value_at_99.9pct": vib_top, "maps_to_g": VIB_TOP_G,
                      "counts_per_lab_unit": vib_to_counts},
        "mic_scale": {"lab_value_at_99.9pct": mic_top, "maps_to_counts": MIC_TOP_COUNTS,
                      "counts_per_lab_unit": mic_to_counts, "centre": 2048},
        "noise": {"mpu_g": NOISE_G, "adc_counts": NOISE_ADC, "seed": SEED},
        "clipped_share": {"vibration": clip_vib / total_vib, "sound": clip_mic / total_mic},
        "groups": "dealt out by speed within each fault type and severity (rank % 5)",
        "group_speeds_hz": {int(g): [float(r["min"]), float(r["max"])] for g, r in group_speeds.iterrows()},
        "speed_bands_hz": {int(g): [float(r["min"]), float(r["max"])] for g, r in band_speeds.iterrows()},
        "recordings": int(index["recording"].nunique()), "windows": int(len(index)),
    }
    (WIN_DIR / "mafaulda_meta.json").write_text(json.dumps(meta, indent=2))

    # The 16 numbers, with Danish's feature code, in record.py's CSV format
    print("\nComputing the 16 numbers with laptop/sim_features.py...", flush=True)
    feats = np.array([np.concatenate([accel_features(a), mic_features(s)])
                      for a, s in zip(vib_arr, mic_arr)])
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    for old in FEAT_DIR.glob("mafaulda_group*.csv"):
        old.unlink()
    table = pd.DataFrame(feats, columns=FEATURES)
    table.insert(0, "label", index["label"])
    table.insert(0, "time", index["id"])
    for g in range(N_GROUPS):
        table[index["group"] == g].to_csv(FEAT_DIR / f"mafaulda_group{g}.csv", index=False)

    # ---------- Phase 1 check ----------
    print("\n=== Phase 1 check ===")
    print(f"{meta['recordings']} recordings -> {meta['windows']} windows")
    print("\nWindows per label and test group:")
    print(pd.crosstab(index["label_name"], index["group"], margins=True).to_string())
    print("\nTest groups (turns per second): each should cover the whole range")
    for g, (lo, hi) in meta["group_speeds_hz"].items():
        print(f"  group {g}: {lo:5.1f} to {hi:5.1f}")
    print("\nSpeed bands, for the hard test only (turns per second):")
    for g, (lo, hi) in meta["speed_bands_hz"].items():
        print(f"  band {g}: {lo:5.1f} to {hi:5.1f}")
    print(f"\nClipped readings: vibration {meta['clipped_share']['vibration']:.4%}, "
          f"sound {meta['clipped_share']['sound']:.4%}  (should be close to 0)")
    bad = ~np.isfinite(feats)
    print(f"Missing or broken numbers in the 16 features: {int(bad.sum())}  (should be 0)")
    print("\nAverage of each of the 16 numbers per label:")
    print(table.groupby(index["label_name"])[FEATURES].mean().T.round(4).to_string())
    print(f"\nSaved raw windows to {WIN_DIR} and feature tables to {FEAT_DIR}")


if __name__ == "__main__":
    main()
