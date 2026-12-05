"""Value-at-Risk and Expected Shortfall backtests, and forecast-comparison tests.

* Kupiec (1995) proportion-of-failures likelihood-ratio test (unconditional coverage)
* Christoffersen (1998) independence and conditional-coverage tests
* Basel Committee traffic-light zones for 250-day windows at 99% VaR
* McNeil & Frey (2000) Expected Shortfall test on exceedance residuals (bootstrap p-value)
* Diebold & Mariano (1995) test of equal predictive accuracy with HAC variance
* QLIKE / MSE losses, robust to noise in the volatility proxy (Patton 2011)
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def kupiec_pof(hits: np.ndarray, p: float) -> dict:
    hits = np.asarray(hits, bool)
    n, x = len(hits), int(hits.sum())
    phat = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = (n - x) * np.log(1 - phat) + (x * np.log(phat) if x > 0 else 0.0) if phat < 1 else 0.0
    lr = -2 * (ll0 - ll1)
    return {"n": n, "exceptions": x, "expected": n * p, "rate": phat, "lr": float(lr), "p_value": float(stats.chi2.sf(lr, 1))}


def christoffersen(hits: np.ndarray, p: float) -> dict:
    h = np.asarray(hits, int)
    n00 = np.sum((h[:-1] == 0) & (h[1:] == 0)); n01 = np.sum((h[:-1] == 0) & (h[1:] == 1))
    n10 = np.sum((h[:-1] == 1) & (h[1:] == 0)); n11 = np.sum((h[:-1] == 1) & (h[1:] == 1))
    pi0 = n01 / max(n00 + n01, 1); pi1 = n11 / max(n10 + n11, 1); pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def ll(k0, k1, q):
        return (k0 * np.log(1 - q) if k0 else 0.0) + (k1 * np.log(q) if k1 and q > 0 else 0.0)

    lr_ind = -2 * (ll(n00 + n10, n01 + n11, pi) - ll(n00, n01, pi0) - ll(n10, n11, pi1))
    pof = kupiec_pof(hits, p)
    lr_cc = pof["lr"] + lr_ind
    return {"lr_ind": float(lr_ind), "p_ind": float(stats.chi2.sf(lr_ind, 1)), "lr_cc": float(lr_cc),
            "p_cc": float(stats.chi2.sf(lr_cc, 2)), "pi_after_no_hit": float(pi0), "pi_after_hit": float(pi1)}


def traffic_light(hits: np.ndarray, window: int = 250) -> dict:
    """Count 250-day windows (stepped by 250) in each Basel zone for a 99% VaR."""
    h = np.asarray(hits, int)
    zones = {"green": 0, "yellow": 0, "red": 0}
    worst = 0
    for s in range(0, len(h) - window + 1, window):
        k = int(h[s: s + window].sum())
        worst = max(worst, k)
        zones["green" if k <= 4 else "yellow" if k <= 9 else "red"] += 1
    return {**zones, "max_exceptions_in_a_year": worst}


def mcneil_frey_es(returns, var, es, sigma, n_boot: int = 5000, seed: int = 0) -> dict:
    """H0: on VaR exceptions, (r - ES)/sigma has mean zero. One-sided (ES underestimates risk if mean < 0)."""
    r, var, es, sigma = map(np.asarray, (returns, var, es, sigma))
    exc = r < var
    resid = (r[exc] - es[exc]) / sigma[exc]
    if len(resid) < 5:
        return {"n_exceptions": int(len(resid)), "mean_resid": float("nan"), "p_value": float("nan")}
    centred = resid - resid.mean()
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(centred, len(centred)).mean() for _ in range(n_boot)])
    return {"n_exceptions": int(len(resid)), "mean_resid": float(resid.mean()),
            "p_value": float(np.mean(boot <= resid.mean()))}


def qlike(realised_proxy, forecast):
    """QLIKE loss: proxy/forecast - log(proxy/forecast) - 1 (proxy floored to avoid log 0)."""
    rp = np.maximum(np.asarray(realised_proxy), 1e-8)
    f = np.asarray(forecast)
    return rp / f - np.log(rp / f) - 1


def mse(realised_proxy, forecast):
    return (np.asarray(realised_proxy) - np.asarray(forecast)) ** 2


def diebold_mariano(loss_a, loss_b, lags: int | None = None) -> dict:
    """DM statistic for H0: E[loss_a - loss_b] = 0 (negative statistic: model a is more accurate)."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    lags = lags if lags is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    dc = d - d.mean()
    gamma = [np.sum(dc[k:] * dc[: n - k]) / n for k in range(lags + 1)]
    lrv = gamma[0] + 2 * sum((1 - k / (lags + 1)) * gamma[k] for k in range(1, lags + 1))
    dm = d.mean() / np.sqrt(lrv / n)
    return {"dm": float(dm), "p_value": float(2 * stats.norm.sf(abs(dm))), "mean_loss_diff": float(d.mean())}
