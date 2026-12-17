import pickle

import numpy as np
import pandas as pd

from loadcast.common import ZONES
from loadcast.features import FEATURES
from loadcast.models import Blend, Neural, Trees
from loadcast.monitor import psi


def test_models_learn_survive_saving_and_handle_gaps():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(12000, len(FEATURES))), columns=FEATURES)
    x["hour"], x["dow"], x["ba"] = rng.integers(0, 24, 12000), rng.integers(0, 7, 12000), rng.choice(list(ZONES), 12000)
    x["target"] = 1 + 0.1 * np.tanh(x["temp"]) + 0.05 * np.sin(x["hour"] / 24 * 2 * np.pi)
    x.loc[x.index[::50], "sun"] = np.nan
    m = Blend([Trees(150), Neural(15, 1)]).fit(x[:10000])
    test = x[10000:]
    got = m.ratio(test)
    assert np.isfinite(got).all()
    assert np.abs(got - test["target"]).mean() < 0.6 * np.abs(test["target"] - x["target"][:10000].median()).mean()
    assert np.allclose(got, pickle.loads(pickle.dumps(m)).ratio(test))


def test_psi_notices_a_shift():
    rng = np.random.default_rng(0)
    edges = np.quantile(rng.normal(10, 5, 5000), np.linspace(0, 1, 11)).tolist()
    assert psi(rng.normal(10, 5, 1000), edges) < 0.1
    assert psi(rng.normal(20, 5, 1000), edges) > 0.25
