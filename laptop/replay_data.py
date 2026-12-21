"""Real recorded windows for replay mode, shared by train.py and sim_device.py.

The file is the "raw windows" format from ml/prepare_mafaulda.py (data/windows/mafaulda_windows.npz):
  vib    int16  (N, 1000, 3)   MPU6050 counts, 1 s at 1,000 a second
  mic    uint16 (N, 1000)      ADC counts, 0.25 s at 4,000 a second
  label  int    (N,)           0..k-1
  group  int    (N,)           test group, 0..4 (whole recordings, dealt out by speed)
The label names come from the meta file next to it (mafaulda_meta.json: "labels").

Each window becomes the same 16 numbers as on the ESP32 (sim_features.py = fan_features.h).
"""
import json
import os

import numpy as np

from common import N_SLOTS
from sim_features import accel_features, mic_features

DEFAULT_NPZ = "../data/windows/mafaulda_windows.npz"


class Windows:
    def __init__(self, path=DEFAULT_NPZ):
        if not os.path.exists(path):
            raise SystemExit(f"No replay data at {path}. Put Ushba's data/windows/ folder in the project root.")
        d = np.load(path, allow_pickle=False)
        missing = {"vib", "mic", "label", "group"} - set(d.files)
        if missing:
            raise SystemExit(f"{path} is missing {', '.join(sorted(missing))}.")
        self.vib, self.mic = d["vib"], d["mic"]
        self.label, self.group = d["label"].astype(int), d["group"].astype(int)
        n = len(self.label)
        if self.vib.shape != (n, 1000, 3) or self.mic.shape != (n, 1000):
            raise SystemExit(f"{path}: expected vib (N, 1000, 3) and mic (N, 1000), "
                             f"got {self.vib.shape} and {self.mic.shape}. Was it made with MIC_N 1000?")
        self.names = self._names(path)
        if self.label.max() >= len(self.names):
            raise SystemExit(f"{path} has label {self.label.max()} but only {len(self.names)} names.")
        if len(self.names) > N_SLOTS:
            raise SystemExit(f"{path} has {len(self.names)} labels; summaries have room for {N_SLOTS}.")

    @staticmethod
    def _names(path):
        meta = path.replace("_windows.npz", "_meta.json")
        if os.path.exists(meta):
            with open(meta) as fh:
                names = json.load(fh).get("labels")
            if names:
                return [str(x) for x in names]
        raise SystemExit(f"No label names: expected {meta} with a \"labels\" list.")

    def features(self, idx):
        """The 16 numbers for each window in idx, shape (len(idx), 16)."""
        return np.array([np.concatenate([accel_features(self.vib[i]), mic_features(self.mic[i])]) for i in idx])

    def indices(self, groups):
        """Window indices in the given test groups, in file order (each recording's windows together)."""
        return np.flatnonzero(np.isin(self.group, list(groups)))
