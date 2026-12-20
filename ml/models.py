"""The models of the ladder, in one place.

Same settings as laptop/train.py, plus class_weight="balanced" so a small class (like
MaFaulDa's "normal") is not ignored (agreed change, see docs/PROJECT_PLAN.md).

  tree1  edge, step 1: vibration only (12 numbers)
  tree2  edge, step 2: vibration + mic (16 numbers)
  rf16   laptop, for the full ladder (16 numbers)
  rf12   laptop, for V2 and No-mic (12 numbers, no mic)
"""
from paths import ROOT  # noqa: F401  (sets up access to laptop/)

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from common import ACC_FEATURES, FEATURES

CLASS_WEIGHT = "balanced"


def tree1(seed: int = 0) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, class_weight=CLASS_WEIGHT,
                                  random_state=seed)


def tree2(seed: int = 0) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, class_weight=CLASS_WEIGHT,
                                  random_state=seed)


def forest(seed: int = 0) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight=CLASS_WEIGHT,
                                  random_state=seed, n_jobs=-1)


def ladder_models(seed: int = 0, rf12: bool = True) -> dict:
    """name -> (untrained model, the feature columns it uses)."""
    m = {"tree1": (tree1(seed), ACC_FEATURES),
         "tree2": (tree2(seed), FEATURES),
         "rf16": (forest(seed), FEATURES)}
    if rf12:
        m["rf12"] = (forest(seed), ACC_FEATURES)
    return m
