"""Read MaFaulDa recordings straight from the zip files (unzipped they would
need 50+ GB) and save one table of features: one row per 1 second window.

Run from the project folder:
    python ml/build_features.py

Output: data/features/mafaulda.csv
"""
import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from esp_sim import ALL_FEATURES, speed_hz, windows_features  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "mafaulda"
OUT = ROOT / "data" / "features" / "mafaulda.csv"

# zip file -> class name used in our project
ZIPS = {
    "normal.zip": "normal",
    "imbalance.zip": "imbalance",
    "horizontal-misalignment.zip": "misalignment",
}

# MaFaulDa columns: 0 tachometer, 1-3 underhang accelerometer (axial, radial,
# tangential), 4-6 overhang accelerometer, 7 microphone.
TACHO, VIB_COLS, MIC = 0, [1, 2, 3], 7


def severity_of(member: str, cls: str) -> str:
    """'imbalance/6g/12.288.csv' -> '6g'. Normal has no severity."""
    parts = member.split("/")
    return parts[-2] if cls != "normal" and len(parts) >= 3 else "none"


def process(job: tuple[str, str, str]) -> list[dict]:
    zip_name, member, cls = job
    with zipfile.ZipFile(RAW / zip_name) as z:
        raw = z.read(member)
    data = pd.read_csv(io.BytesIO(raw), header=None).to_numpy(dtype=np.float64)
    feats = windows_features(data[:, VIB_COLS], data[:, MIC])
    spd = speed_hz(data[:, TACHO])
    rec = f"{cls}/{member}"
    rows = []
    for w, f in enumerate(feats):
        row = {"recording": rec, "window": w, "label": cls,
               "severity": severity_of(member, cls), "speed_hz": round(spd, 2)}
        row.update(dict(zip(ALL_FEATURES, f)))
        rows.append(row)
    return rows


def main() -> None:
    jobs = []
    for zip_name, cls in ZIPS.items():
        path = RAW / zip_name
        if not path.exists():
            print(f"missing {path}, skipping")
            continue
        with zipfile.ZipFile(path) as z:
            members = [m for m in z.namelist() if m.endswith(".csv")]
        print(f"{zip_name}: {len(members)} recordings")
        jobs += [(zip_name, m, cls) for m in members]

    rows = []
    with ProcessPoolExecutor() as pool:
        for i, r in enumerate(pool.map(process, jobs, chunksize=4), 1):
            rows += r
            if i % 100 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} recordings done")

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} windows from {df.recording.nunique()} recordings to {OUT}")
    print(df.groupby("label").agg(recordings=("recording", "nunique"), windows=("window", "size")))


if __name__ == "__main__":
    main()
