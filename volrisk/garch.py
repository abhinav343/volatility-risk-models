"""GARCH-family volatility models estimated by maximum likelihood, written from scratch.

Returns r_t (in percent) = mu + eps_t,  eps_t = sigma_t z_t,  z_t ~ N(0,1) or standardised Student-t(nu).

  GARCH(1,1)       sigma_t^2 = omega + alpha eps_{t-1}^2 + beta sigma_{t-1}^2                    (Bollerslev 1986)
  GJR-GARCH(1,1)   sigma_t^2 = omega + (alpha + gamma 1[eps_{t-1}<0]) eps_{t-1}^2 + beta sigma_{t-1}^2  (Glosten et al. 1993)
  EGARCH(1,1)      ln sigma_t^2 = omega + alpha (|z_{t-1}| - E|z|) + gamma z_{t-1} + beta ln sigma_{t-1}^2   (Nelson 1991)
  EWMA (RiskMetrics) sigma_t^2 = lambda sigma_{t-1}^2 + (1 - lambda) eps_{t-1}^2, lambda = 0.94

Standard errors are the robust "sandwich" (Bollerslev & Wooldridge 1992) from numerical derivatives.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import optimize, special, stats


# --------------------------------------------------------------------------- variance recursions
@njit(cache=True)
def _garch_var(eps, omega, alpha, gamma, beta, var0):
    n = len(eps)
    s2 = np.empty(n)
    s2[0] = var0
    for t in range(1, n):
        e = eps[t - 1]
        lev = gamma * e * e if e < 0 else 0.0
        s2[t] = omega + alpha * e * e + lev + beta * s2[t - 1]
    return s2


@njit(cache=True)
def _egarch_var(eps, omega, alpha, gamma, beta, var0, e_abs_z):
    n = len(eps)
    ls2 = np.empty(n)
    ls2[0] = np.log(var0)
    for t in range(1, n):
        z = eps[t - 1] / np.sqrt(np.exp(ls2[t - 1]))
        ls2[t] = omega + alpha * (abs(z) - e_abs_z) + gamma * z + beta * ls2[t - 1]
    return np.exp(ls2)


@njit(cache=True)
def _ewma_var(eps, lam, var0):
    n = len(eps)
    s2 = np.empty(n)
    s2[0] = var0
    for t in range(1, n):
        s2[t] = lam * s2[t - 1] + (1 - lam) * eps[t - 1] ** 2
    return s2


def _std_t_logpdf(z, nu):
    """Log density of the unit-variance Student-t."""
    return (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
            - (nu + 1) / 2 * np.log1p(z**2 / (nu - 2)))


def e_abs_z(dist: str, nu: float | None) -> float:
    if dist == "normal":
        return float(np.sqrt(2 / np.pi))
    return float(np.sqrt(nu - 2) * special.gamma((nu - 1) / 2) / (np.sqrt(np.pi) * special.gamma(nu / 2)))


# --------------------------------------------------------------------------- model
@dataclass
class FitResult:
    model: str
    dist: str
    params: dict
    stderr: dict
    loglik: float
    aic: float
    bic: float
    sigma2: np.ndarray
    std_resid: np.ndarray
    converged: bool

    @property
    def persistence(self) -> float:
        p = self.params
        if self.model == "garch":
            return p["alpha"] + p["beta"]
        if self.model == "gjr":
            return p["alpha"] + 0.5 * p["gamma"] + p["beta"]
        if self.model == "egarch":
            return p["beta"]
        return p.get("lambda", float("nan"))

    @property
    def unconditional_vol_annual(self) -> float:
        p = self.params
        if self.model in ("garch", "gjr") and self.persistence < 1:
            return float(np.sqrt(252 * p["omega"] / (1 - self.persistence)))
        return float("nan")


class GARCHModel:
    """model in {'garch', 'gjr', 'egarch', 'ewma'}; dist in {'normal', 't'}."""

    def __init__(self, model: str = "garch", dist: str = "normal"):
        self.model, self.dist = model, dist

    def param_names(self):
        base = {"garch": ["mu", "omega", "alpha", "beta"], "gjr": ["mu", "omega", "alpha", "gamma", "beta"],
                "egarch": ["mu", "omega", "alpha", "gamma", "beta"], "ewma": ["mu"]}[self.model]
        return base + (["nu"] if self.dist == "t" else [])

    # ---- variance path for given parameters
    def variance(self, r, p: dict, var0: float | None = None):
        eps = np.asarray(r, float) - p["mu"]
        v0 = float(np.var(r)) if var0 is None else var0
        if self.model == "garch":
            return eps, _garch_var(eps, p["omega"], p["alpha"], 0.0, p["beta"], v0)
        if self.model == "gjr":
            return eps, _garch_var(eps, p["omega"], p["alpha"], p["gamma"], p["beta"], v0)
        if self.model == "egarch":
            return eps, _egarch_var(eps, p["omega"], p["alpha"], p["gamma"], p["beta"], v0, e_abs_z(self.dist, p.get("nu")))
        return eps, _ewma_var(eps, p.get("lambda", 0.94), v0)

    def loglik_terms(self, r, p: dict) -> np.ndarray:
        eps, s2 = self.variance(r, p)
        z = eps / np.sqrt(s2)
        if self.dist == "normal":
            return -0.5 * (np.log(2 * np.pi) + np.log(s2) + z**2)
        return _std_t_logpdf(z, p["nu"]) - 0.5 * np.log(s2)

    # ---- constrained parameterisation for the optimiser
    def _valid(self, p: dict) -> bool:
        if self.dist == "t" and not (2.05 < p["nu"] < 200):
            return False
        if self.model in ("garch", "gjr"):
            g = p.get("gamma", 0.0)
            return p["omega"] > 0 and p["alpha"] >= 0 and p["beta"] >= 0 and p["alpha"] + g >= 0 \
                and p["alpha"] + 0.5 * g + p["beta"] < 0.99999
        if self.model == "egarch":
            return abs(p["beta"]) < 0.99999
        return True

    def start(self, r):
        v = float(np.var(r))
        s = {"mu": float(np.mean(r))}
        if self.model == "garch":
            s.update(omega=0.05 * v, alpha=0.08, beta=0.9)
        elif self.model == "gjr":
            s.update(omega=0.05 * v, alpha=0.02, gamma=0.12, beta=0.9)
        elif self.model == "egarch":
            s.update(omega=0.02 * np.log(v), alpha=0.12, gamma=-0.1, beta=0.97)
        if self.dist == "t":
            s["nu"] = 8.0
        return s

    def fit(self, r, start: dict | None = None) -> FitResult:
        r = np.asarray(r, float)
        names = self.param_names()
        x0 = np.array([(start or self.start(r))[n] for n in names])

        def nll(x):
            p = dict(zip(names, x))
            if not self._valid(p):
                return 1e10
            ll = self.loglik_terms(r, p)
            return -float(np.sum(ll)) if np.all(np.isfinite(ll)) else 1e10

        res = optimize.minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 20000, "maxfev": 20000,
                                                                       "xatol": 1e-8, "fatol": 1e-8})
        res = optimize.minimize(nll, res.x, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-10})
        p = dict(zip(names, res.x))
        se = self._sandwich_se(r, res.x, names)
        eps, s2 = self.variance(r, p)
        ll = -res.fun
        k = len(names)
        return FitResult(self.model, self.dist, {n: float(v) for n, v in p.items()}, se, float(ll), float(2 * k - 2 * ll),
                         float(k * np.log(len(r)) - 2 * ll), s2, eps / np.sqrt(s2), bool(res.success))

    def _sandwich_se(self, r, x, names):
        def terms(xx):
            return self.loglik_terms(r, dict(zip(names, xx)))
        h = 1e-5 * np.maximum(np.abs(x), 1e-3)
        k = len(x)
        scores = np.empty((len(r), k))
        for i in range(k):
            xp, xm = x.copy(), x.copy()
            xp[i] += h[i]; xm[i] -= h[i]
            scores[:, i] = (terms(xp) - terms(xm)) / (2 * h[i])
        H = np.empty((k, k))
        for i in range(k):
            xp, xm = x.copy(), x.copy()
            xp[i] += h[i]; xm[i] -= h[i]
            H[i] = (scores_sum(terms, xp, h) - scores_sum(terms, xm, h)) / (2 * h[i])
        H = 0.5 * (H + H.T)
        try:
            Hinv = np.linalg.inv(H)
            cov = Hinv @ (scores.T @ scores) @ Hinv
            se = np.sqrt(np.abs(np.diag(cov)))
        except np.linalg.LinAlgError:
            se = np.full(k, np.nan)
        return dict(zip(names, map(float, se)))

    # ---- forecasting
    def forecast_variance(self, fit: FitResult, r, horizon: int = 1) -> np.ndarray:
        """h-step-ahead conditional variance forecasts from the end of the sample (GARCH/GJR analytic)."""
        p = fit.params
        eps, s2 = self.variance(r, p)
        e, v = eps[-1], s2[-1]
        if self.model == "ewma":
            nxt = p.get("lambda", 0.94) * v + (1 - p.get("lambda", 0.94)) * e**2
            return np.full(horizon, nxt)
        if self.model == "egarch":
            z = e / np.sqrt(v)
            ls = p["omega"] + p["alpha"] * (abs(z) - e_abs_z(self.dist, p.get("nu"))) + p["gamma"] * z + p["beta"] * np.log(v)
            out = [np.exp(ls)]
            for _ in range(horizon - 1):   # E[ln sigma^2] recursion (a common approximation)
                ls = p["omega"] + p["beta"] * ls
                out.append(np.exp(ls))
            return np.array(out)
        g = p.get("gamma", 0.0)
        nxt = p["omega"] + (p["alpha"] + (g if e < 0 else 0.0)) * e**2 + p["beta"] * v
        pers = p["alpha"] + 0.5 * g + p["beta"]
        lr = p["omega"] / (1 - pers)
        return np.array([lr + pers**h * (nxt - lr) for h in range(horizon)])

    def quantile(self, fit: FitResult, q: float) -> float:
        """Quantile of the standardised innovation distribution."""
        if self.dist == "normal":
            return float(stats.norm.ppf(q))
        nu = fit.params["nu"]
        return float(stats.t.ppf(q, nu) * np.sqrt((nu - 2) / nu))

    def expected_shortfall_z(self, fit: FitResult, q: float) -> float:
        """E[z | z < quantile] for the standardised innovation (a negative number)."""
        if self.dist == "normal":
            return float(-stats.norm.pdf(stats.norm.ppf(q)) / q)
        nu = fit.params["nu"]
        t = stats.t.ppf(q, nu)
        es_raw = -stats.t.pdf(t, nu) / q * (nu + t**2) / (nu - 1)
        return float(es_raw * np.sqrt((nu - 2) / nu))


def scores_sum(terms, x, h):
    """Gradient of the total log-likelihood (central differences)."""
    g = np.empty(len(x))
    for i in range(len(x)):
        xp, xm = x.copy(), x.copy()
        xp[i] += h[i]; xm[i] -= h[i]
        g[i] = (np.sum(terms(xp)) - np.sum(terms(xm))) / (2 * h[i])
    return g


def news_impact(model: str, p: dict, eps: np.ndarray, sigma2_bar: float) -> np.ndarray:
    """Next-period variance as a function of today's shock, holding sigma_t^2 at its unconditional level."""
    if model == "garch":
        return p["omega"] + p["alpha"] * eps**2 + p["beta"] * sigma2_bar
    if model == "gjr":
        return p["omega"] + (p["alpha"] + p["gamma"] * (eps < 0)) * eps**2 + p["beta"] * sigma2_bar
    z = eps / np.sqrt(sigma2_bar)
    return np.exp(p["omega"] + p["alpha"] * (np.abs(z) - np.sqrt(2 / np.pi)) + p["gamma"] * z + p["beta"] * np.log(sigma2_bar))
