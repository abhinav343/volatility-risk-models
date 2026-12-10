# Volatility models and market-risk backtesting (S&P 500, 2000–2025)

![tests](https://github.com/abhinav343/volatility-risk-models/actions/workflows/tests.yml/badge.svg)

Which volatility model would a risk desk trust? This project estimates the GARCH family **directly
by maximum likelihood, without a GARCH library,** and turns each model into daily 99% Value-at-Risk and 97.5% Expected
Shortfall forecasts. It then puts every model through the backtests regulators use, on
**4,537 out-of-sample trading days**, including the 2008 crisis and the COVID crash.

![Volatility vs VIX](figures/volatility_vs_vix.png)

## Key results

**Only filtered historical simulation survives every backtest.** Every parametric model under-predicts
tail risk out of sample.

| Model | 99% VaR exceptions (expected 45) | Kupiec p | Christoffersen ind. p | Basel red years | ES (McNeil–Frey) p |
|---|---|---|---|---|---|
| EWMA (RiskMetrics, λ = 0.94) | 115 | <0.001 | 0.10 | 2 | <0.001 |
| GARCH, normal | 113 | <0.001 | 0.49 | 2 | <0.001 |
| GARCH, Student-t | 78 | <0.001 | 0.06 | 0 | 0.05 |
| GJR-GARCH, Student-t | 69 | 0.001 | 0.40 | 0 | 0.05 |
| EGARCH, Student-t | 75 | <0.001 | 0.82 | 0 | 0.01 |
| Historical simulation (250 days) | 77 | <0.001 | **<0.001** | 2 | 0.006 |
| **Filtered HS (GJR-t residuals)** | **58** | **0.07** | **0.77** | **0** | **0.23** |

What the table shows:

* **Normal innovations fail badly**, breaching the 99% VaR 2.2–2.5% of the time. Student-t innovations
  (ν ≈ 6–7) halve the excess.
* **Plain historical simulation fails differently.** Its exception count is close to the Student-t
  models, but the exceptions *cluster* (independence p < 0.001, 13 in its worst year), because a
  250-day window reacts to a crisis only after it has happened.
* **Filtered historical simulation combines the two strengths.** GJR-GARCH supplies a fast-reacting
  volatility, and the empirical distribution of standardised residuals supplies the tail shape. The pass is
  not comfortable: it has 28% more exceptions than expected (p = 0.07), and 4 of its 18 Basel years are yellow.
* **Leverage effect.** In GJR-GARCH-t the symmetric ARCH term is α = 0.000 while the bad-news term is
  γ = 0.21 ± 0.02. S&P 500 volatility reacts almost exclusively to *negative* shocks
  (`figures/news_impact.png`). EGARCH-t has the best in-sample BIC.
* **Forecast accuracy.** On QLIKE loss against squared returns, the asymmetric models rank best, but
  against plain GARCH-N the improvement is not statistically significant (Diebold–Mariano, best
  p = 0.08). GARCH-N itself is significantly more accurate than EWMA (p < 0.001) and historical
  simulation (p < 10⁻⁶).

| | |
|---|---|
| ![](figures/var_crises.png) | ![](figures/backtest_pvalues.png) |
| ![](figures/news_impact.png) | ![](figures/residual_qq.png) |

## Method

* **Models** (`volrisk/garch.py`): GARCH(1,1), GJR-GARCH(1,1) and EGARCH(1,1), each with normal or
  standardised Student-t innovations, plus EWMA. The variance recursions are numba-compiled. Parameters
  are estimated by Nelder–Mead on the exact log-likelihood with stationarity and positivity
  constraints, and standard errors are **robust sandwich (Bollerslev–Wooldridge)** errors from
  numerical scores and Hessians. Estimates agree with the `arch` package, which the tests check.
* **Forecasting protocol**: a rolling 2,000-day estimation window, refitted every 21 trading days and
  warm-started from the previous fit. Between refits the variance filter runs forward with fixed
  parameters, so every forecast uses only information available the day before.
* **Risk measures**: parametric VaR/ES from the innovation distribution (closed-form Student-t ES),
  250-day historical simulation, and filtered historical simulation.
* **Backtests** (`volrisk/backtests.py`): Kupiec unconditional coverage, Christoffersen independence
  and conditional coverage, Basel traffic-light zones per 250-day year, the McNeil–Frey
  exceedance-residual test for ES (bootstrap p-value), and Diebold–Mariano with a HAC variance for
  QLIKE losses.

## Reproduce

```bash
pip install -r requirements-dev.txt
python scripts/fetch_data.py          # S&P 500 and VIX from Yahoo Finance
pytest -q                             # incl. parameter recovery on simulated GARCH and agreement with `arch`
python scripts/run_analysis.py        # ~4 min on 3 cores
```

## Limitations

Squared returns are a noisy proxy for true volatility, so realised variance from intraday data would
sharpen the forecast comparison. The analysis is univariate: a portfolio VaR would need a
multivariate model (DCC-GARCH or copulas). The S&P 500 index has no transaction or liquidity effects.

## References

Bollerslev 1986, J. Econometrics 31, 307 · Glosten, Jagannathan & Runkle 1993, J. Finance 48, 1779 ·
Nelson 1991, Econometrica 59, 347 · Bollerslev & Wooldridge 1992, Econometric Rev. 11, 143 · J.P. Morgan
RiskMetrics (1996) · Kupiec 1995, J. Derivatives 3, 73 · Christoffersen 1998, Int. Econ. Rev. 39, 841 ·
McNeil & Frey 2000, J. Empirical Finance 7, 271 · Barone-Adesi, Giannopoulos & Vosper 1999, J. Futures Markets 19, 583 (FHS) ·
Diebold & Mariano 1995, JBES 13, 253 · Patton 2011, J. Econometrics 160, 246 · Basel Committee (1996),
*Supervisory framework for the use of backtesting*

---
Abhinav Gupta · MIT licence
