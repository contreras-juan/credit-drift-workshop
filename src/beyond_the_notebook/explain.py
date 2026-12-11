"""SHAP explanations for the LightGBM wrapper (TreeSHAP, values in log-odds)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# Cosmetic noise students would otherwise see: no ipywidgets progress bar; shap's output-format notice.
warnings.filterwarnings("ignore", message="IProgress not found")
warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")
warnings.filterwarnings("ignore", message="All-NaN slice")  # blanked categoricals in beeswarm plots

import shap


def shap_explanation(model, frame: pd.DataFrame) -> shap.Explanation:
    """`model` is a fitted `baseline.LGBM`. Categorical values are blanked so plots draw them in grey."""
    x = model._x(frame)  # exactly the encoding used in training
    explainer = shap.TreeExplainer(model.model.booster_)
    values = explainer.shap_values(x)
    if isinstance(values, list):  # some shap versions return [class 0, class 1]
        values = values[1]
    base = np.ravel(explainer.expected_value)[-1]
    data = np.column_stack([x[c].to_numpy(float) if c in model.numeric else np.full(len(x), np.nan) for c in x.columns])
    return shap.Explanation(values=values, base_values=np.full(len(x), base), data=data, feature_names=list(x.columns))
