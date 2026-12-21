"""The models of the ladder, for ml/: the settings themselves live in laptop/model_settings.py,
which laptop/train.py uses too, so both always train the same models.

  tree1  chip, step 1: vibration only (12 numbers), boosted trees
  tree2  chip, step 2: vibration + mic (16 numbers), boosted trees
  rf16   laptop, for the full ladder (16 numbers), random forest
  rf12   laptop, for V2 and V3 (12 numbers, no mic), random forest

Only for the model study (ml/model_study.py): the single decision trees the chip used before
(single_tree1, single_tree2), and a Setup, which changes which numbers and which models the
ladder uses. The default Setup() is exactly the list above.
"""
from dataclasses import dataclass
from typing import Callable

from paths import ROOT  # noqa: F401  (sets up access to laptop/)

from sklearn.tree import DecisionTreeClassifier

from common import ACC_FEATURES, FEATURES
from model_settings import CLASS_WEIGHT, boosted, forest, tree1, tree2  # noqa: F401  (used through models.*)


def single_tree1(seed: int = 0) -> DecisionTreeClassifier:
    """Before the model study: one decision tree, depth 4."""
    return DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, class_weight=CLASS_WEIGHT,
                                  random_state=seed)


def single_tree2(seed: int = 0) -> DecisionTreeClassifier:
    """Before the model study: one decision tree, depth 5."""
    return DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, class_weight=CLASS_WEIGHT,
                                  random_state=seed)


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
