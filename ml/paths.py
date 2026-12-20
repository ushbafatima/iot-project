"""Project folders, and access to Danish's shared code in laptop/.

Import this before anything from laptop/ (common, ladder, energy_model, sim_features):

    from paths import ROOT, results_dir
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ML_DIR = ROOT / "ml"
LAPTOP_DIR = ROOT / "laptop"
DATA_DIR = ROOT / "data"

for _p in (LAPTOP_DIR, ML_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def results_dir(dataset_name: str) -> Path:
    """Big outputs (tables, predictions) for one dataset. Not kept in git."""
    return DATA_DIR / "results" / dataset_name


def report_dir(dataset_name: str) -> Path:
    """RESULTS.md and the graphs for one dataset. Kept in git."""
    return ROOT / "results" / dataset_name
