"""laptop/device_export.py: the C file the chip runs gives the same answers as the trained model."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import device_export as X
import models

AVR_GCC = next(iter(Path.home().glob(
    "AppData/Local/Arduino15/packages/arduino/tools/avr-gcc/*/bin/avr-gcc.exe")), None) or shutil.which("gcc")


def data(n_classes, seed=0):
    rng = np.random.default_rng(seed)
    X_ = rng.normal(size=(600, 6)).astype(np.float32)
    y = (X_[:, 0] > 0).astype(int) + (n_classes > 2) * (X_[:, 1] > 0.5).astype(int)
    return X_, y


@pytest.mark.parametrize("n_classes", [2, 3])
def test_the_chip_loop_gives_sklearns_answers(n_classes):
    X_, y = data(n_classes)
    clf = models.boosted(0).fit(X_, y)
    cls, conf = X.predict_tables(X.tables(clf), X_)
    p = clf.predict_proba(X_)
    assert (cls == clf.classes_[p.argmax(1)]).mean() >= 0.999     # float32 on the chip
    assert np.abs(conf - p.max(1)).max() < 1e-4


def test_the_file_holds_exactly_the_model(tmp_path):
    X_, y = data(3)
    clf = models.boosted(0).fit(X_, y)
    t = X.write_header(clf, tmp_path / "m.h", "model1_predict", "MODEL1_READY", "m1")
    back = X.read_header(tmp_path / "m.h", "m1")
    for name, key in [("feat", "feat"), ("thr", "thr"), ("left", "left"), ("right", "right"),
                      ("root", "roots"), ("tree_class", "tree_class"), ("base", "base"), ("classes", "classes")]:
        assert np.array_equal(back[name], np.asarray(t[key], dtype=back[name].dtype)), name


@pytest.mark.skipif(AVR_GCC is None, reason="no C compiler found")
def test_both_headers_compile_together(tmp_path):
    X_, y = data(3)
    clf = models.boosted(0).fit(X_, y)
    X.write_header(clf, tmp_path / "model_step1.h", "model1_predict", "MODEL1_READY", "m1")
    X.write_header(clf, tmp_path / "model_step2.h", "model2_predict", "MODEL2_READY", "m2")
    (tmp_path / "t.c").write_text('#include "model_step1.h"\n#include "model_step2.h"\n'
                                  "int main(void){float x[6]={0},c;"
                                  "return model1_predict(x,&c)+model2_predict(x,&c);}\n")
    r = subprocess.run([str(AVR_GCC), "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                        "-I", str(tmp_path), str(tmp_path / "t.c")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_ml_and_train_py_use_the_same_model_settings():
    """One source of truth: ml/ takes the ladder's models from laptop/model_settings.py, the
    file train.py uses, and train.py defines no models of its own."""
    import model_settings
    assert models.TODAY.tree1 is model_settings.tree1
    assert models.TODAY.tree2 is model_settings.tree2
    assert models.TODAY.laptop is model_settings.forest
    train_py = (Path(model_settings.__file__).parent / "train.py").read_text()
    assert "Classifier(" not in train_py


def test_single_trees_are_refused():
    """The firmware expects the boosted-tree arrays: an old single tree must not be written."""
    X_, y = data(3)
    with pytest.raises(TypeError):
        X.tables(models.single_tree1(0).fit(X_, y))
