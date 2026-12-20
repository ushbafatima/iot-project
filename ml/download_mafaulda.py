"""Download the parts of MaFaulDa we use, from the Kaggle copy.

The official server (UFRJ, Brazil) is often down, so we use this Kaggle mirror,
which has the same 1,951 recordings with the same names and sizes:
  https://www.kaggle.com/datasets/josh101/machinery-fault-database-induction-motor-fault

We only need 3 parts (579 recordings, about 4 GB zipped):
  normal (49), imbalance (333), horizontal-misalignment (197)

Each recording: 5 seconds at 50,000 readings per second, 8 columns:
  tachometer, 3 underhang accelerometer axes, 3 overhang accelerometer axes, microphone

Needs a Kaggle API key set up (see Kaggle > Settings > API).

Run from the project folder:
    python ml/download_mafaulda.py

Safe to run again: files already downloaded are skipped.
Saves to data/raw/mafaulda/<part>/.../<speed>.csv.zip
"""
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

SLUG = "josh101/machinery-fault-database-induction-motor-fault"
PARTS = ("normal", "imbalance", "horizontal-misalignment")
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "mafaulda"
WORKERS = 8
RETRIES = 4

_local = threading.local()


def api() -> KaggleApi:
    """One Kaggle connection per download thread."""
    if not hasattr(_local, "api"):
        _local.api = KaggleApi()
        _local.api.authenticate()
    return _local.api


def list_page(token):
    """One page of the file list, retrying if Kaggle doesn't answer."""
    for attempt in range(RETRIES + 2):
        try:
            return api().dataset_list_files(SLUG, page_token=token, page_size=200)
        except Exception as e:  # network hiccup: wait and try again
            wait = 10 * (attempt + 1)
            print(f"  Kaggle didn't answer ({type(e).__name__}), retrying in {wait} s", flush=True)
            time.sleep(wait)
    raise SystemExit("Kaggle isn't answering. Check your internet and run this again later.")


def list_files() -> list[str]:
    names, token = [], None
    while True:
        r = list_page(token)
        names += [f.name for f in r.files]
        token = getattr(r, "next_page_token", None)
        if not token:
            break
    return [n for n in names if n.split("/")[0] in PARTS]


def local_path(name: str) -> Path:
    return OUT / (name + ".zip")


def is_good(p: Path) -> bool:
    """Downloaded and the zip opens."""
    try:
        with zipfile.ZipFile(p) as z:
            return len(z.namelist()) == 1
    except (zipfile.BadZipFile, FileNotFoundError):
        return False


def fetch(name: str) -> tuple[str, bool]:
    p = local_path(name)
    if is_good(p):
        return name, True
    for attempt in range(RETRIES):
        try:
            api().dataset_download_file(SLUG, name, path=str(OUT), quiet=True)
            if is_good(p):
                return name, True
        except Exception:  # network hiccup: wait a little and try again
            time.sleep(5 * (attempt + 1))
    return name, False


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = list_files()
    print(f"{len(names)} recordings to get", flush=True)
    failed = []
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(fetch, n) for n in names]
        for i, fut in enumerate(as_completed(futures), 1):
            name, ok = fut.result()
            if not ok:
                failed.append(name)
            if i % 25 == 0 or i == len(names):
                print(f"  {i}/{len(names)} done", flush=True)
    if failed:
        print(f"{len(failed)} failed (run again to retry):")
        for n in failed:
            print("  ", n)
    else:
        print("All recordings downloaded and checked.")


if __name__ == "__main__":
    main()
