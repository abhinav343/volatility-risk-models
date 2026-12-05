"""S&P 500 volatility modelling and market-risk backtesting, 2000-2025.

1. Full-sample estimation of GARCH, GJR-GARCH and EGARCH (normal and Student-t innovations) and EWMA
2. Out-of-sample 1-day forecasts from 2008: rolling 2000-day estimation window, refit every 21 trading days
3. 99% VaR and 97.5% Expected Shortfall from every model, plus historical simulation (HS) and
   filtered historical simulation (FHS)
4. Backtests: Kupiec, Christoffersen, Basel traffic light, McNeil-Frey ES test; QLIKE + Diebold-Mariano

Usage:  python scripts/run_analysis.py [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from volrisk import backtests as bt  # noqa: E402
from volrisk.garch import GARCHModel, news_impact  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
MODELS = [("ewma", "normal"), ("garch", "normal"), ("garch", "t"), ("gjr", "normal"), ("gjr", "t"),
          ("egarch", "normal"), ("egarch", "t")]
WINDOW, REFIT = 2000, 21   # out-of-sample forecasts start once a full 2000-day window exists (Jan 2008)
VAR_Q, ES_Q = 0.01, 0.025


def label(m, d):
    return "EWMA (λ=0.94)" if m == "ewma" else f"{ {'garch': 'GARCH', 'gjr': 'GJR-GARCH', 'egarch': 'EGARCH'}[m] }-{'t' if d == 't' else 'N'}"


def load_returns():
    d = pd.read_csv(ROOT / "data" / "spx_vix.csv", index_col=0, parse_dates=True)
    r = 100 * np.log(d["SPX"]).diff()
    return r.dropna(), d["VIX"].reindex(r.dropna().index)


def rolling_forecasts(args):
    """One model: refit every REFIT days on the last WINDOW returns; filter forward with fixed parameters."""
    model, dist, r_values, start_idx = args
    m = GARCHModel(model, dist)
    n = len(r_values)
    sig2, mu, q_var, q_es_level, es_z, resid_quant, resid_q_es, resid_es = (np.full(n, np.nan) for _ in range(8))
    prev = None
    for t0 in range(start_idx, n, REFIT):
        est = r_values[t0 - WINDOW: t0]
        fit = m.fit(est, start=prev.params if prev is not None else None) if model != "ewma" else m.fit(est)
        prev = fit
        t1 = min(t0 + REFIT, n)
        # variance path over estimation window + new block, using only returns before each forecast date
        eps, s2 = m.variance(r_values[t0 - WINDOW: t1], fit.params, var0=float(np.var(est)))
        # s2[k] is the forecast for day (t0 - WINDOW + k) made with information up to the previous day
        sig2[t0:t1] = s2[WINDOW: WINDOW + (t1 - t0)]
        mu[t0:t1] = fit.params["mu"]
        q_var[t0:t1] = m.quantile(fit, VAR_Q)                       # 99% VaR quantile
        q_es_level[t0:t1] = m.quantile(fit, ES_Q)                   # 97.5% VaR quantile (ES backtest)
        es_z[t0:t1] = m.expected_shortfall_z(fit, ES_Q)
        z_in = fit.std_resid                                        # filtered historical simulation
        resid_quant[t0:t1] = np.quantile(z_in, VAR_Q)
        resid_q_es[t0:t1] = np.quantile(z_in, ES_Q)
        resid_es[t0:t1] = z_in[z_in <= np.quantile(z_in, ES_Q)].mean()
    return model, dist, sig2, mu, q_var, q_es_level, es_z, resid_quant, resid_q_es, resid_es


def main(workers: int):
    t0 = time.time()
    r, vix = load_returns()
    rv = r.to_numpy()
    summary: dict = {"n_days": int(len(r)), "period": [str(r.index[0].date()), str(r.index[-1].date())]}

    # ---------------------------------------------------------------- 1. full-sample fits
    full = {}
    rows = []
    for m, d in MODELS:
        f = GARCHModel(m, d).fit(rv)
        full[(m, d)] = f
        hl = np.log(0.5) / np.log(f.persistence) if 0 < f.persistence < 1 else np.nan
        rows.append({"model": label(m, d), **{k: v for k, v in f.params.items()},
                     **{f"se_{k}": v for k, v in f.stderr.items()}, "loglik": f.loglik, "aic": f.aic, "bic": f.bic,
                     "persistence": f.persistence, "vol_half_life_days": hl,
                     "uncond_vol_annual_pct": f.unconditional_vol_annual})
    fits = pd.DataFrame(rows)
    fits.to_csv(RES / "full_sample_fits.csv", index=False, float_format="%.5g")
    summary["full_sample_best_by_bic"] = fits.sort_values("bic").iloc[0]["model"]
    print(fits[["model", "loglik", "aic", "bic", "persistence"]].to_string(), flush=True)

    # ---------------------------------------------------------------- 2. rolling forecasts
    start_idx = WINDOW
    with ProcessPoolExecutor(max_workers=workers) as ex:
        outs = list(ex.map(rolling_forecasts, [(m, d, rv, start_idx) for m, d in MODELS]))
    print(f"rolling forecasts done ({time.time() - t0:.0f}s)", flush=True)
    oos = r.index[start_idx:]
    ro = rv[start_idx:]
    var_pred, var975_pred, es_pred, sig_pred = {}, {}, {}, {}
    k0 = start_idx
    for m, d, s2, mu, q, q975, esz, rq, rq975, res_es in outs:
        name = label(m, d)
        s = np.sqrt(s2[k0:])
        sig_pred[name] = s
        var_pred[name] = mu[k0:] + s * q[k0:]
        var975_pred[name] = mu[k0:] + s * q975[k0:]
        es_pred[name] = mu[k0:] + s * esz[k0:]
        if (m, d) == ("gjr", "t"):
            fhs = "FHS (GJR-t residuals)"
            sig_pred[fhs] = s
            var_pred[fhs] = mu[k0:] + s * rq[k0:]
            var975_pred[fhs] = mu[k0:] + s * rq975[k0:]
            es_pred[fhs] = mu[k0:] + s * res_es[k0:]
    # plain historical simulation over the previous 250 days
    hs = "Historical simulation (250d)"
    past = [rv[t - 250: t] for t in range(start_idx, len(rv))]
    var_pred[hs] = np.array([np.quantile(w, VAR_Q) for w in past])
    var975_pred[hs] = np.array([np.quantile(w, ES_Q) for w in past])
    es_pred[hs] = np.array([w[w <= np.quantile(w, ES_Q)].mean() for w in past])
    sig_pred[hs] = np.array([w.std() for w in past])

    # ---------------------------------------------------------------- 3. backtests
    bt_rows = []
    for name in var_pred:
        hits = ro < var_pred[name]
        k = bt.kupiec_pof(hits, VAR_Q)
        c = bt.christoffersen(hits, VAR_Q)
        tl = bt.traffic_light(hits)
        es_test = bt.mcneil_frey_es(ro, var975_pred[name], es_pred[name], sig_pred[name])
        row = {"model": name, "exceptions_99": k["exceptions"], "expected_99": round(k["expected"], 1),
               "rate_99_pct": 100 * k["rate"], "kupiec_p": k["p_value"], "christoffersen_ind_p": c["p_ind"],
               "christoffersen_cc_p": c["p_cc"], "green_years": tl["green"], "yellow_years": tl["yellow"],
               "red_years": tl["red"], "max_exceptions_in_year": tl["max_exceptions_in_a_year"],
               "es_975_mean_resid": es_test["mean_resid"], "es_975_p": es_test["p_value"]}
        bt_rows.append(row)
    btab = pd.DataFrame(bt_rows)
    btab.to_csv(RES / "var_backtests.csv", index=False, float_format="%.4g")
    print(btab.to_string(), flush=True)

    # ---------------------------------------------------------------- 4. forecast accuracy (QLIKE vs r^2)
    proxy = (ro - np.mean(ro)) ** 2
    base = "GARCH-N"
    acc = []
    for name, s in sig_pred.items():
        if name.startswith("FHS"):
            continue
        ql = bt.qlike(proxy, s**2)
        dm = bt.diebold_mariano(ql, bt.qlike(proxy, sig_pred[base] ** 2)) if name != base else {"dm": 0.0, "p_value": 1.0}
        acc.append({"model": name, "mean_qlike": float(ql.mean()), "dm_vs_garch_n": dm["dm"], "dm_p": dm["p_value"]})
    acc = pd.DataFrame(acc).sort_values("mean_qlike")
    acc.to_csv(RES / "forecast_accuracy.csv", index=False, float_format="%.5g")
    print(acc.to_string(), flush=True)

    summary.update({
        "oos_period": [str(oos[0].date()), str(oos[-1].date())], "oos_days": int(len(oos)),
        "rolling_window_days": WINDOW, "refit_every_days": REFIT,
        "var_backtests": btab.to_dict(orient="records"), "forecast_accuracy": acc.to_dict(orient="records"),
        "full_sample_fits": fits.to_dict(orient="records"),
    })
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    # ---------------------------------------------------------------- figures
    plot_vol_vs_vix(r, vix, full)
    plot_news_impact(full)
    plot_qq(full)
    plot_var(oos, ro, var_pred)
    plot_backtest_table(btab)
    print(f"done in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- figures
def plot_vol_vs_vix(r, vix, full):
    f = full[("gjr", "t")]
    vol = np.sqrt(252 * f.sigma2)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    a1.plot(r.index, r, lw=0.4, color="0.3")
    a1.set_ylabel("daily log return [%]"); a1.set_title("S&P 500, 2000–2025")
    a2.plot(r.index, vol, color="#2b6cb0", lw=0.9, label="GJR-GARCH-t conditional volatility")
    a2.plot(vix.index, vix, color="#c05621", lw=0.7, alpha=0.8, label="VIX (implied, 30-day)")
    a2.set_ylabel("annualised volatility [%]"); a2.legend(loc="upper left")
    for d, txt in (("2008-10-15", "Lehman"), ("2020-03-16", "COVID"), ("2011-08-08", "US downgrade")):
        a2.annotate(txt, (pd.Timestamp(d), vol[r.index.get_indexer([pd.Timestamp(d)], method="nearest")[0]]),
                    xytext=(10, 5), textcoords="offset points", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "volatility_vs_vix.png"); plt.close(fig)


def plot_news_impact(full):
    eps = np.linspace(-6, 6, 400)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (m, d), col in ((("garch", "t"), "#718096"), (("gjr", "t"), "#2b6cb0"), (("egarch", "t"), "#c05621")):
        f = full[(m, d)]
        s2bar = float(np.mean(f.sigma2))
        ax.plot(eps, news_impact(m, f.params, eps, s2bar), color=col, lw=1.8, label=label(m, d))
    ax.set_xlabel(r"today's shock $\varepsilon_t$ [%]"); ax.set_ylabel(r"tomorrow's variance $\sigma^2_{t+1}$")
    ax.set_title("News impact curves: the leverage effect"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "news_impact.png"); plt.close(fig)


def plot_qq(full):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (m, d) in zip(axes, (("gjr", "normal"), ("gjr", "t"))):
        f = full[(m, d)]
        z = np.sort(f.std_resid)
        p = (np.arange(1, len(z) + 1) - 0.5) / len(z)
        if d == "normal":
            th = stats.norm.ppf(p)
        else:
            nu = f.params["nu"]
            th = stats.t.ppf(p, nu) * np.sqrt((nu - 2) / nu)
        ax.plot(th, z, ".", ms=2, color="#2b6cb0")
        lim = [min(th.min(), z.min()), max(th.max(), z.max())]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlabel("theoretical quantile"); ax.set_ylabel("standardised residual")
        ax.set_title(f"{label(m, d)}: Q–Q plot" + (fr" ($\nu$ = {f.params['nu']:.1f})" if d == "t" else ""))
    fig.tight_layout(); fig.savefig(FIG / "residual_qq.png"); plt.close(fig)


def plot_var(oos, ro, var_pred):
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.4))
    for ax, (a, b), ttl in zip(axes, (("2007-06-01", "2010-06-30"), ("2019-10-01", "2021-03-31")),
                               ("Global financial crisis", "COVID-19 crash")):
        sel = (oos >= a) & (oos <= b)
        ax.bar(oos[sel], ro[sel], width=1.0, color="0.6", label="daily return")
        for name, col in (("GJR-GARCH-t", "#2b6cb0"), ("Historical simulation (250d)", "#c05621"), ("EWMA (λ=0.94)", "#2f855a")):
            v = var_pred[name][sel]
            ax.plot(oos[sel], v, color=col, lw=1.2, label=f"99% VaR: {name}")
        exc = sel & (ro < var_pred["GJR-GARCH-t"])
        ax.plot(oos[exc], ro[exc], "v", color="#9b2c2c", ms=5, label="exception (GJR-t)")
        ax.set_ylabel("%"); ax.set_title(ttl); ax.legend(fontsize=7.5, ncol=2, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / "var_crises.png"); plt.close(fig)


def plot_backtest_table(btab):
    cols = ["kupiec_p", "christoffersen_ind_p", "christoffersen_cc_p", "es_975_p"]
    vals = btab[cols].to_numpy(float)
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(btab) + 1.6))
    im = ax.imshow(np.log10(np.clip(vals, 1e-6, 1)), cmap="RdYlGn", vmin=-3, vmax=0, aspect="auto")
    ax.set_xticks(range(len(cols)), ["Kupiec\ncoverage", "Christoffersen\nindependence", "Christoffersen\ncond. cov.", "McNeil–Frey\nES 97.5%"],
                  fontsize=8.5)
    ax.set_yticks(range(len(btab)), [f"{m}  [{e} exc.]" for m, e in zip(btab.model, btab.exceptions_99)])
    for (i, j), v in np.ndenumerate(vals):
        ax.text(j, i, f"{v:.3f}" if v >= 0.001 else "<0.001", ha="center", va="center", fontsize=8.5)
    ax.set_title(f"Backtest p-values, 99% VaR (expected {btab.expected_99.iloc[0]:.0f} exceptions); green = pass")
    fig.colorbar(im, ax=ax, label="log10 p-value", shrink=0.8)
    fig.tight_layout(); fig.savefig(FIG / "backtest_pvalues.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    main(ap.parse_args().workers)
