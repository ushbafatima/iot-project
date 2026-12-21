"""The replay models for the simulation (ml/run_sim.py): the project's own models
(ml/models.py), trained exactly as in the main test, so the simulation runs the same models
the report scores.

For one test group g (the windows the simulation will play):
  - tree 1, tree 2 (the chip's boosted trees), rf12 and rf16 (the laptop's forests) are
    trained on every other group
  - t and u are learned only on the other groups' honest answers (learn_policy, lam 1500)
  - written in the folder format sim_device.py and fog_server.py read:
    tree1.joblib, tree2.joblib, rf12.joblib, rf16.joblib, thresholds.json, labels.json

    python ml/replay_models.py --test-group 4 --models laptop/models/replay_mafaulda/test_group4
"""
import argparse
import json
from pathlib import Path

import joblib

import paths  # (also sets up access to laptop/)
import datasets
import learn_policy as L
import run_ladder as R
from common import ACC_FEATURES, FEATURES
from device_export import write_thresholds_json
import models

LAM = 1500.0


def train_replay(group: int, folder: Path, seed: int = 0) -> tuple[float, float]:
    """Trains and saves the replay models that never saw `group`. Returns the learned t, u."""
    ds = datasets.get("mafaulda")
    df = ds.load(seed)
    train = df[df["group"] != group]
    if train.empty or (df["group"] == group).sum() == 0:
        raise SystemExit(f"test group {group} not found")
    t, u = L.learn_tu(R.predict_folds(train, "group", seed, rf12=False), LAM)
    X12, X16, y = train[ACC_FEATURES].values, train[FEATURES].values, train["label"].values
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(models.tree1(seed).fit(X12, y), folder / "tree1.joblib")
    joblib.dump(models.tree2(seed).fit(X16, y), folder / "tree2.joblib")
    joblib.dump(models.forest(seed).fit(X12, y), folder / "rf12.joblib")
    joblib.dump(models.forest(seed).fit(X16, y), folder / "rf16.joblib")
    write_thresholds_json(t, u, str(folder / "thresholds.json"))
    (folder / "labels.json").write_text(json.dumps([ds.labels[k] for k in sorted(ds.labels)]))
    return t, u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-group", type=int, required=True)
    ap.add_argument("--models", type=Path, required=True, help="the folder to write")
    args = ap.parse_args()
    t, u = train_replay(args.test_group, args.models)
    print(f"Saved {args.models} (tree1, tree2, rf12, rf16, thresholds.json, labels.json); t = {t:.2f}, u = {u:.2f}")


if __name__ == "__main__":
    main()
