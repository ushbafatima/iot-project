"""The settings of the 4 ladder models, in ONE place. Importable: nothing runs on import.

Used by train.py (quick check) and by ml/ (the report's code, through ml/models.py), so both
always train the same models:

  tree1   chip, step 1: vibration only (12 numbers)          boosted trees
  tree2   chip, step 2: vibration + mic (16 numbers)         boosted trees
  forest  laptop, step 3: rf12 (12 numbers) and rf16 (16)    random forest

The chip's models are small BOOSTED TREES: 30 rounds of depth-3 trees, about 15 KB each in
flash, about 270 comparisons per decision. device_export.py writes them as plain C for the
firmware. They replaced single decision trees (depth 4 and 5) after the model study
(ml/model_study.py, results/mafaulda/RESULTS.md "Model study"): the chip is right far more
often, so V5 asks the laptop much less. Settings fixed before the study ran, never tuned on
test results.

class_weight="balanced" everywhere, so a small class (like "normal") is not ignored.
"""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

CLASS_WEIGHT = "balanced"


def boosted(seed: int = 0) -> HistGradientBoostingClassifier:
    """The chip's model type: 30 rounds of depth-3 trees (one tree per class per round)."""
    return HistGradientBoostingClassifier(max_iter=30, max_depth=3, learning_rate=0.2,
                                          class_weight=CLASS_WEIGHT, random_state=seed)


def tree1(seed: int = 0) -> HistGradientBoostingClassifier:
    """Chip, step 1 (vibration only)."""
    return boosted(seed)


def tree2(seed: int = 0) -> HistGradientBoostingClassifier:
    """Chip, step 2 (vibration + sound)."""
    return boosted(seed)


def forest(seed: int = 0) -> RandomForestClassifier:
    """Laptop, step 3 (rf12 and rf16 are both this, on 12 or 16 numbers)."""
    return RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight=CLASS_WEIGHT,
                                  random_state=seed, n_jobs=-1)
