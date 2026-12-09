import numpy as np
import pandas as pd

from beyond_the_notebook.synthetic import inject


def _df(n=2000):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "period": pd.to_datetime(rng.choice(pd.date_range("2015-01-01", "2015-12-01", freq="MS"), n)),
        "revenue": 60000.0, "dti_n": 15.0, "fico_n": rng.normal(690, 30, n), "Default": 0.0,
    })


def test_no_drift_before_ramp_start():
    d = _df(); out = inject(d, fico_cut=700)
    early = out.period < "2015-04-01"
    assert (out.loc[early, "revenue"] == 60000).all() and (out.loc[early, "Default"] == 0).all()


def test_drift_only_flips_high_fico_and_is_deterministic():
    d = _df(); a, b = inject(d, 700), inject(d, 700)
    assert a.equals(b)
    assert (a.loc[a.Default == 1, "fico_n"] > 700).all()
    assert a.loc[a.period == "2015-12-01", "Default"].mean() > 0
