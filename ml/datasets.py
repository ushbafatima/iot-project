"""The datasets the Phase 2-4 code can run on. Everything dataset-specific lives here.

  mafaulda   the public dataset (Part 1). Test groups are dealt out by speed; there is
             also a hard test on speed bands.
  fan        our fan, recorded with laptop/record.py (Phase 5c). Test group = the
             recording DAY (train on some days, test on a day never seen), or the file.

Scripts take the dataset from the command line with add_args(ap) and from_args(args).

Each dataset gives:
  name, label names, the tests (which column is the test group), and
  load(seed) -> one row per window: id, label, the 16 numbers, recording, plus the
                test group column(s). seed > 0 = a different split, where the dataset
                allows one (MaFaulDa); the fan's days are fixed, so only the models'
                randomness changes between repeats.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from paths import DATA_DIR, ROOT
from common import FEATURES, LABELS as FAN_LABELS


class MaFaulDa:
    name = "mafaulda"
    labels = {0: "normal", 1: "imbalance", 2: "misalignment"}
    # test name -> (column, judged?). The main test decides PASS / FAIL.
    tests = {"main": ("group", True), "hard": ("speed_band", False)}
    test_text = {
        "main": "groups cover the whole speed range, recordings never seen",
        "hard": "test on a speed band the models never came near (reported, not judged)",
    }
    feat_dir = DATA_DIR / "features"
    index = DATA_DIR / "windows" / "mafaulda_index.csv"
    meta = DATA_DIR / "windows" / "mafaulda_meta.json"
    repeats_change_split = True

    def ready(self) -> bool:
        files = list(self.feat_dir.glob("mafaulda_group*.csv"))
        return (self.index.exists() and len(files) == 5
                and "speed_band" in pd.read_csv(self.index, nrows=1).columns)

    def load(self, seed: int = 0) -> pd.DataFrame:
        if not self.ready():
            sys.exit("MaFaulDa features or index missing (or old). Run ml/prepare_mafaulda.py first")
        files = sorted(self.feat_dir.glob("mafaulda_group*.csv"))
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        index = pd.read_csv(self.index)
        # "time" in the feature files is the window id in the index
        df = df.merge(index[["id", "recording", "speed_hz", "group", "speed_band"]],
                      left_on="time", right_on="id", how="left")
        if df["group"].isna().any():
            sys.exit("feature files and index don't match. Run ml/prepare_mafaulda.py again")
        if seed:
            df["group"] = df["recording"].map(self.deal_groups(index, seed))
        return df

    @staticmethod
    def deal_groups(index: pd.DataFrame, seed: int) -> pd.Series:
        """Test group per recording for repeat `seed`.
        seed 0: the fixed dealing from prepare_mafaulda.py (1st -> 0, 2nd -> 1, ...).
        seed > 0: within each fault type and severity, sorted by speed, every block of 5
        neighbouring recordings gets groups 0-4 in a random order. Every group still covers
        the whole speed range, but which recordings are tested together changes."""
        per_rec = index.groupby("recording")[["label", "severity", "speed_hz"]].first()
        if seed == 0:
            rank = per_rec.groupby(["label", "severity"])["speed_hz"].rank(method="first").astype(int) - 1
            return rank % 5
        rng = np.random.default_rng(seed)
        groups = {}
        for _, d in per_rec.groupby(["label", "severity"]):
            recs = d.sort_values("speed_hz").index.to_list()
            for start in range(0, len(recs), 5):
                for rec, g in zip(recs[start:start + 5], rng.permutation(5)):
                    groups[rec] = int(g)
        return pd.Series(groups)


class Fan:
    """Recordings from laptop/record.py: CSV with time, label and the 16 numbers.
    record.py names files rec_YYYYMMDD_HHMMSS.csv, so the day comes from the name."""
    name = "fan"
    labels = dict(enumerate(FAN_LABELS))
    repeats_change_split = False
    DAY = re.compile(r"(\d{8})_\d{6}")

    def __init__(self, files: str = "laptop/data/rec_*.csv", group_by: str = "day"):
        if group_by not in ("day", "file"):
            raise ValueError("group_by must be 'day' or 'file'")
        self.pattern = files
        self.group_by = group_by
        what = "a day" if group_by == "day" else "a recording file"
        self.tests = {"main": ("group", True)}
        self.test_text = {"main": f"train on the other groups, test on {what} never seen"}

    def files(self) -> list:
        p = Path(self.pattern)
        base = p.parent if p.is_absolute() else ROOT / p.parent
        return sorted(base.glob(p.name))

    def ready(self) -> bool:
        return len(self.files()) > 0

    def load(self, seed: int = 0) -> pd.DataFrame:
        """seed is accepted for the same interface as MaFaulDa; the days don't change."""
        files = self.files()
        if not files:
            sys.exit(f"no fan recordings match {self.pattern}")
        frames = []
        for f in files:
            d = pd.read_csv(f)
            missing = [c for c in ["label"] + FEATURES if c not in d.columns]
            if missing:
                sys.exit(f"{f.name}: missing columns {missing} (expected record.py's format)")
            d["recording"] = f.stem
            if self.group_by == "day":
                m = self.DAY.search(f.stem)
                if not m:
                    sys.exit(f"{f.name}: no date in the name (expected rec_YYYYMMDD_HHMMSS.csv). "
                             "Use group_by='file' to test on whole files instead")
                d["day"] = m.group(1)
            frames.append(d)
        df = pd.concat(frames, ignore_index=True).dropna(subset=FEATURES + ["label"])
        df["label"] = df["label"].astype(int)
        key = "day" if self.group_by == "day" else "recording"
        order = sorted(df[key].unique())
        if len(order) < 3:
            sys.exit(f"need at least 3 different {'days' if key == 'day' else 'files'} for a fair test, "
                     f"found {len(order)}")
        df["group"] = df[key].map({k: i for i, k in enumerate(order)})
        df.insert(0, "id", np.arange(len(df)))
        return df


def get(name: str, files: str | None = None, group_by: str = "day"):
    """The dataset called `name` ("mafaulda" or "fan")."""
    if name == "mafaulda":
        return MaFaulDa()
    if name == "fan":
        return Fan(files or "laptop/data/rec_*.csv", group_by)
    raise SystemExit(f"unknown dataset {name!r}: use mafaulda or fan")


def add_args(ap: argparse.ArgumentParser) -> None:
    """The --dataset, --files and --group-by options, shared by every script."""
    ap.add_argument("--dataset", choices=["mafaulda", "fan"], default="mafaulda")
    ap.add_argument("--files", help='fan only: which CSV files (default "laptop/data/rec_*.csv")')
    ap.add_argument("--group-by", choices=["day", "file"], default="day",
                    help="fan only: test on a day never seen (default) or a file never seen")


def from_args(args: argparse.Namespace):
    """The dataset the command line asked for (see add_args)."""
    return get(args.dataset, args.files, args.group_by)
