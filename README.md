# quant_risk_lib
### Quantitative Risk Analytics Library

A production-structured Python library for derivatives pricing,
risk analytics, and XVA computation.

---

## Structure

```
quant_risk_lib/
├── pricing/
│   ├── black_scholes.py    # BS pricing, implied vol, IV surface
│   ├── monte_carlo.py      # GBM simulation, European/Asian/Barrier
│   └── interest_rates.py   # IRS par rate, NPV, DV01, QuantLib
├── risk/
│   ├── greeks.py           # Analytical + numerical Greeks, Vanna, Volga
│   ├── pnl_attribution.py  # Full Reval vs Greek-based decomposition
│   ├── var.py              # Historical/Parametric/MC VaR, ES, Kupiec
│   └── stress_testing.py   # 13 standard scenarios, portfolio stress
├── xva/
│   └── cva.py              # CVA, DVA, bilateral CVA, EE profile
├── utils/
│   └── data.py             # yfinance, pandas-datareader/FRED, synthetic
├── tests/
│   ├── test_pricing.py     # 24 pricing tests
│   └── test_risk.py        # 32 risk tests
└── main.py                 # Full demo runner
```

---

## Installation

```bash
# Core dependencies (required)
pip install numpy pandas scipy matplotlib

# Market data (optional — synthetic fallback available)
pip install yfinance pandas-datareader

# Production-grade derivatives pricing (optional)
pip install QuantLib-Python
```

---

## Quick Start

```python
from quant_risk_lib.pricing.black_scholes import (
    black_scholes_price, implied_volatility)
from quant_risk_lib.risk.greeks import analytical_greeks
from quant_risk_lib.risk.var import historical_var, expected_shortfall
from quant_risk_lib.xva.cva import compute_cva

# Price a European call option
price = black_scholes_price(S=100, K=100, T=1.0,
                             r=0.05, sigma=0.20, option_type='call')
print(f"Call price: {price:.4f}")

# Extract implied volatility from market price
iv = implied_volatility(market_price=10.45, S=100, K=100,
                         T=1.0, r=0.05, option_type='call')
print(f"Implied vol: {iv:.4f}")

# Compute all Greeks
greeks = analytical_greeks(S=100, K=100, T=1.0,
                            r=0.05, sigma=0.20, option_type='call')
print(f"Delta: {greeks['delta']:.4f}")
print(f"Gamma: {greeks['gamma']:.4f}")
print(f"Vega:  {greeks['vega']:.4f}")
print(f"Theta: {greeks['theta']:.4f}")

# Compute CVA
cva = compute_cva(S0=100, K=100, T=1.0, r=0.05, sigma=0.20,
                   pd_annual=0.02, recovery_rate=0.40)
print(f"CVA: {cva['cva']:.4f} ({cva['cva_pct_of_mtm']:.2f}% of MtM)")
```

---

## Run Demo

```bash
# Full demo with all sections
python main.py

# Unit tests only
python main.py --test

# Quick demo (no test suite at end)
python main.py --quick
```

---

## Module Reference

### pricing/black_scholes.py

| Function | Description |
|---|---|
| `black_scholes_price(S, K, T, r, sigma, option_type)` | Vectorised BS price |
| `implied_volatility(market_price, S, K, T, r, option_type)` | Brent root-finding IV |
| `implied_volatility_surface(option_chain, S, T_values, r)` | Build IV surface from chain |
| `put_call_parity_check(call, put, S, K, T, r)` | Verify no-arbitrage condition |

### pricing/monte_carlo.py

| Function | Description |
|---|---|
| `simulate_gbm(S0, mu, sigma, T, dt, n_sims, antithetic)` | GBM path simulation |
| `mc_european_option(S0, K, T, r, sigma, option_type, n_sims)` | European MC pricing |
| `mc_asian_option(S0, K, T, r, sigma, n_sims, n_steps)` | Asian call (arithmetic avg) |
| `mc_barrier_option(S0, K, B, T, r, sigma, barrier_type, n_sims)` | Barrier option (4 types) |
| `mc_convergence(S0, K, T, r, sigma, n_min, n_max)` | Convergence diagnostic |

### pricing/interest_rates.py

| Function | Description |
|---|---|
| `irs_par_rate(tenor, zero_rates, payment_freq)` | Par swap rate |
| `irs_npv(notional, fixed_rate, tenor, zero_rates, position)` | IRS NPV |
| `dv01(notional, fixed_rate, tenor, zero_rates, position)` | Dollar DV01 |
| `key_rate_dv01(notional, fixed_rate, tenor, key_tenors)` | Key rate DV01 profile |
| `price_irs_quantlib(notional, fixed_rate, tenor)` | QuantLib pricing (with fallback) |

### risk/greeks.py

| Function | Description |
|---|---|
| `analytical_greeks(S, K, T, r, sigma, option_type)` | All Greeks + Vanna, Volga |
| `numerical_greeks(S, K, T, r, sigma, option_type, bump_pct)` | Bump-and-reprice Greeks |
| `greeks_profile(K, T, r, sigma, option_type, spot_range)` | Greeks across spot range |
| `compare_greeks(S, K, T, r, sigma, option_type)` | Analytical vs numerical table |

### risk/pnl_attribution.py

| Function | Description |
|---|---|
| `pnl_attribution(S_prev, S_curr, sig_prev, sig_curr, K, T_prev, T_curr, r)` | Single-day attribution |
| `pnl_attribution_report(S_path, sigma_path, K, T_start, r)` | Multi-day report DataFrame |
| `simulate_market_paths(S0, sigma0, n_days)` | Synthetic path generator |

### risk/var.py

| Function | Description |
|---|---|
| `historical_var(returns, confidence_level)` | Non-parametric VaR |
| `parametric_var(returns, confidence_level)` | Normal distribution VaR |
| `monte_carlo_var(returns, confidence_level, n_sims)` | MC simulation VaR |
| `expected_shortfall(returns, confidence_level)` | ES at given CL (FRTB: 97.5%) |
| `kupiec_backtest(returns, confidence_level)` | Basel traffic light backtest |
| `portfolio_var_es(S0_vec, weights, mu, sigma, corr_matrix)` | Correlated portfolio VaR/ES |
| `rolling_var(returns, window, confidence_level)` | Rolling historical VaR |

### risk/stress_testing.py

| Function | Description |
|---|---|
| `stress_test(S0, K, T, r, sigma, scenarios)` | Full scenario analysis |
| `portfolio_stress_test(positions, scenarios)` | Portfolio-level stress |
| `worst_case_scenario(S0, K, T, r, sigma)` | Identify worst scenario |
| `STANDARD_SCENARIOS` | 13 historical + hypothetical scenarios |

### xva/cva.py

| Function | Description |
|---|---|
| `compute_cva(S0, K, T, r, sigma, pd_annual, recovery)` | CVA with hazard rate model |
| `compute_dva(S0, K, T, r, sigma, own_pd, own_recovery)` | DVA computation |
| `bilateral_cva(S0, K, T, r, sigma, cpty_pd, own_pd)` | CVA - DVA |
| `expected_exposure_profile(S0, K, T, r, sigma)` | EE and PFE profile over time |

### utils/data.py

| Function | Description |
|---|---|
| `fetch_prices(tickers, period)` | yfinance prices (synthetic fallback) |
| `fetch_returns(tickers, period, log_returns)` | Log or simple returns |
| `fetch_risk_free_rate(series)` | FRED rate data |
| `fetch_fred_series(series_list, start, end)` | Multiple FRED series |
| `synthetic_prices(tickers, n_days)` | GBM synthetic prices |
| `compute_realised_vol(returns, window)` | Rolling realised vol |

---

## Key Concepts Implemented

**Jensen's Inequality** — Why Monte Carlo is necessary for non-linear
payoffs. E[f(X)] ≠ f(E[X]) for convex f. The max() payoff function
is convex — using mean parameters systematically underestimates
option values and CVA.

**Ito Correction (-½σ²)** — From Ito's Lemma applied to ln(S).
Without it, E[S_T] > S0*exp(μT) due to exponential convexity.

**Risk-Neutral Pricing** — Options priced with drift = r (not μ)
because perfect delta hedging eliminates directional risk.

**FRTB P&L Attribution Test** — Greek-based P&L must match Full
Revaluation P&L within bounds. Large residuals → desk loses IMA
approval → forced to Standardised Approach (higher capital).

**Cholesky Decomposition** — Produces correlated asset returns from
independent normals. L @ L.T = C ensures Cov(LZ) = C exactly.

**Hazard Rate Model** — PD(t-dt,t) = exp(-λ(t-dt)) - exp(-λt)
preserves memoryless survival probabilities. Linear division
(pd/n) is inconsistent and can violate probability bounds.

**CVA Positive Vega** — Higher vol → higher expected positive
exposure → higher CVA. CVA desks hedge both credit spreads (CS01)
and volatility (Vega) simultaneously.

---

## Running Tests

```bash
# All tests
python main.py --test

# Pricing tests only
python -m quant_risk_lib.tests.test_pricing

# Risk tests only
python -m quant_risk_lib.tests.test_risk
```

Expected output: 56 tests, all pass.

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| numpy | ≥1.20 | Array operations, linear algebra |
| pandas | ≥1.3 | DataFrames, time series |
| scipy | ≥1.7 | Statistics, root-finding (Brent) |
| matplotlib | ≥3.4 | Visualisation |
| yfinance | any | Live market data (optional) |
| pandas-datareader | any | FRED macro data (optional) |
| QuantLib-Python | any | Production IRS pricing (optional) |
