import numpy as np
import pandas as pd

from beyond_the_notebook.synthetic_protected import add_synthetic_protected


def _df(n=20000):
    rng = np.random.default_rng(1)
    return pd.DataFrame({"zip3": rng.choice([f"{i:03d}" for i in range(50)], n),
                         "revenue": rng.lognormal(11, 0.5, n),
                         "emp_length_yrs": rng.choice([0, 1, 3, 5, 10, np.nan], n)})


def test_deterministic_and_prefixed():
    a, b = add_synthetic_protected(_df()), add_synthetic_protected(_df())
    assert a.equals(b)
    assert {"synth_group", "synth_age", "synth_age_band"} <= set(a.columns)


def test_zip_is_a_proxy_and_age_tracks_tenure():
    a = add_synthetic_protected(_df())
    share = a.groupby("zip3").synth_group.apply(lambda s: (s == "G2").mean())
    assert share.std() > 0.1  # strongly clustered by ZIP
    assert a[a.emp_length_yrs == 10].synth_age.mean() > a[a.emp_length_yrs == 0].synth_age.mean() + 20
