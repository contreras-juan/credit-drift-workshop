import numpy as np
import pandas as pd

from beyond_the_notebook.baseline import LGBM
from beyond_the_notebook.explain import shap_explanation


def test_shap_values_match_the_api_contributions():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=500), "c": rng.choice(["x", "y", "z"], 500)})
    model = LGBM(["a"], ["c"]).fit(df, (df.a + (df.c == "x") > 0.5).astype(int))
    ex = shap_explanation(model, df.head(20))
    expected = model.contributions(df.head(20))
    assert np.allclose(ex.values, expected[["a", "c"]])
    assert np.allclose(ex.base_values, expected["base"])
