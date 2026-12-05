from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volrisk import backtests as bt
from volrisk.garch import GARCHModel, _garch_var

DATA = Path(__file__).resolve().parents[1] / "data" / "spx_vix.csv"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="run scripts/fetch_data.py first")


def spx_returns(start="2010-01-01", end="2019-12-31"):
    px = pd.read_csv(DATA, index_col=0, parse_dates=True)["SPX"]
    return (100 * np.log(px).diff().dropna()).loc[start:end].to_numpy()


def simulate_garch(n, omega, alpha, beta, seed=0):
    rng = np.random.default_rng(seed)
    r = np.empty(n)
    s2 = omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + alpha * r[t] ** 2 + beta * s2
    return r


def test_garch_recovers_simulated_parameters():
    r = simulate_garch(20000, 0.05, 0.08, 0.9, seed=1)
    fit = GARCHModel("garch", "normal").fit(r)
    for k, v in {"omega": 0.05, "alpha": 0.08, "beta": 0.9}.items():
        assert fit.params[k] == pytest.approx(v, abs=4 * fit.stderr[k])


@needs_data
@pytest.mark.parametrize("model, dist, vol, o", [("garch", "normal", "GARCH", 0), ("gjr", "t", "GARCH", 1)])
def test_matches_arch_package(model, dist, vol, o):
    arch = pytest.importorskip("arch")
    r = spx_returns()
    mine = GARCHModel(model, dist).fit(r)
    ref = arch.arch_model(r, mean="Constant", vol=vol, p=1, o=o, q=1, dist="t" if dist == "t" else "normal").fit(disp="off")
    names = {"mu": "mu", "omega": "omega", "alpha": "alpha[1]", "beta": "beta[1]", "gamma": "gamma[1]", "nu": "nu"}
    for k, v in mine.params.items():
        tol = max(3 * ref.std_err[names[k]], 0.02 * abs(ref.params[names[k]]))
        assert v == pytest.approx(ref.params[names[k]], abs=tol), k
    # different variance initialisation (sample variance vs backcast) -> tiny likelihood difference
    assert mine.loglik == pytest.approx(ref.loglikelihood, abs=3.0)


@needs_data
def test_gjr_leverage_effect_on_spx():
    fit = GARCHModel("gjr", "t").fit(spx_returns())
    assert fit.params["gamma"] > 3 * fit.stderr["gamma"]      # bad news raises volatility more than good news
    assert 3 < fit.params["nu"] < 15                           # fat tails


def test_variance_recursion():
    eps = np.array([1.0, -2.0, 0.5])
    s2 = _garch_var(eps, 0.1, 0.1, 0.2, 0.8, 1.0)
    assert s2[1] == pytest.approx(0.1 + 0.1 * 1 + 0.8 * 1.0)
    assert s2[2] == pytest.approx(0.1 + (0.1 + 0.2) * 4 + 0.8 * s2[1])


def test_kupiec_accepts_correct_rate_and_rejects_wrong_rate():
    rng = np.random.default_rng(2)
    good = rng.random(5000) < 0.01
    bad = rng.random(5000) < 0.03
    assert bt.kupiec_pof(good, 0.01)["p_value"] > 0.01
    assert bt.kupiec_pof(bad, 0.01)["p_value"] < 1e-6


def test_christoffersen_detects_clustered_exceptions():
    hits = np.zeros(5000, bool)
    hits[1000:1025] = True
    hits[3000:3025] = True        # 50 hits = 1% but all clustered
    res = bt.christoffersen(hits, 0.01)
    assert res["p_ind"] < 1e-6
    assert bt.kupiec_pof(hits, 0.01)["p_value"] > 0.5


def test_traffic_light_zones():
    hits = np.zeros(750, bool)
    hits[:3] = True           # year 1: green
    hits[250:256] = True      # year 2: yellow (6)
    hits[500:512] = True      # year 3: red (12)
    assert bt.traffic_light(hits) == {"green": 1, "yellow": 1, "red": 1, "max_exceptions_in_a_year": 12}


def test_diebold_mariano_sign():
    rng = np.random.default_rng(3)
    a = rng.normal(1.0, 0.5, 3000) ** 2
    b = a + 0.3 + rng.normal(0, 0.1, 3000)
    res = bt.diebold_mariano(a, b)
    assert res["dm"] < -5 and res["p_value"] < 1e-6


def test_t_expected_shortfall_matches_simulation():
    m = GARCHModel("garch", "t")

    class F:
        params = {"nu": 5.0}
    z = np.random.default_rng(4).standard_t(5, 2_000_000) * np.sqrt(3 / 5)
    q = m.quantile(F, 0.025)
    assert np.mean(z < q) == pytest.approx(0.025, rel=0.02)
    assert m.expected_shortfall_z(F, 0.025) == pytest.approx(z[z < q].mean(), rel=0.02)
