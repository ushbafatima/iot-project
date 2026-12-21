"""The models of the ladder, in one place.

class_weight="balanced" everywhere, so a small class (like MaFaulDa's "normal") is not
ignored (agreed change, see docs/PROJECT_PLAN.md).

  tree1  edge, step 1: vibration only (12 numbers)
  tree2  edge, step 2: vibration + mic (16 numbers)
  rf16   laptop, for the full ladder (16 numbers)
  rf12   laptop, for V2 and V3 (12 numbers, no mic)

The chip's two models are small BOOSTED TREES (30 rounds of depth-3 trees, about 15 KB
each in flash, microseconds per decision; written for the firmware by ml/export_boost.py).
They replaced single decision trees (depth 4 and 5, the same as laptop/train.py) after the
model study (ml/model_study.py, results/mafaulda/RESULTS.md "Model study"): same Wi-Fi
rules, the chip is right far more often, so V5 asks the laptop much less. The single
trees stay here (single_tree1, single_tree2) for that comparison.

A Setup changes which numbers and which models the ladder uses (ml/model_study.py).
The default Setup() is exactly the list above.
"""
from dataclasses import dataclass
from typing import Callable

from paths import ROOT  # noqa: F401  (sets up access to laptop/)

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from common import ACC_FEATURES, FEATURES

CLASS_WEIGHT = "balanced"


def boosted(seed: int = 0) -> HistGradientBoostingClassifier:
    """The chip's model: 30 rounds of depth-3 trees (one tree per class per round).
    Settings fixed before the model study ran; never tuned on test results."""
    return HistGradientBoostingClassifier(max_iter=30, max_depth=3, learning_rate=0.2,
                                          class_weight=CLASS_WEIGHT, random_state=seed)


def tree1(seed: int = 0) -> HistGradientBoostingClassifier:
    """Chip, step 1 (vibration only)."""
    return boosted(seed)


def tree2(seed: int = 0) -> HistGradientBoostingClassifier:
    """Chip, step 2 (vibration + sound)."""
    return boosted(seed)


def single_tree1(seed: int = 0) -> DecisionTreeClassifier:
    """Before the model study: one decision tree (laptop/train.py's settings)."""
    return DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, class_weight=CLASS_WEIGHT,
                                  random_state=seed)


def single_tree2(seed: int = 0) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, class_weight=CLASS_WEIGHT,
                                  random_state=seed)


def forest(seed: int = 0) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight=CLASS_WEIGHT,
                                  random_state=seed, n_jobs=-1)


@dataclass(frozen=True)
class Setup:
    """Which numbers and models the ladder uses.
    extra: more vibration numbers (e.g. the speed-aware ones), given to every model.
    tree1 / tree2 / laptop: functions seed -> untrained model."""
    name: str = "today"
    extra: tuple = ()
    tree1: Callable = tree1
    tree2: Callable = tree2
    laptop: Callable = forest


TODAY = Setup()


def ladder_models(seed: int = 0, rf12: bool = True, setup: Setup = TODAY) -> dict:
    """name -> (untrained model, the feature columns it uses)."""
    vib, both = ACC_FEATURES + list(setup.extra), FEATURES + list(setup.extra)
    m = {"tree1": (setup.tree1(seed), vib),
         "tree2": (setup.tree2(seed), both),
         "rf16": (setup.laptop(seed), both)}
    if rf12:
        m["rf12"] = (setup.laptop(seed), vib)
    return m
