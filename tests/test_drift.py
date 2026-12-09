import numpy as np
import pandas as pd

from beyond_the_notebook.drift import psi_categorical, psi_numeric


def test_psi_identical_is_zero():
    x = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert psi_numeric(x, x) < 1e-9


def test_psi_shift_is_large():
    rng = np.random.default_rng(0)
    assert psi_numeric(pd.Series(rng.normal(size=5000)), pd.Series(rng.normal(2, 1, 5000))) > 0.25


def test_psi_categorical_handles_new_category():
    assert psi_categorical(pd.Series(list("aabb")), pd.Series(list("aabc"))) > 0
