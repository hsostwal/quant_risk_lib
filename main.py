"""
main.py
=======
Complete demonstration of quant_risk_lib.

Runs all modules end-to-end and prints results.
Use this to verify the library is working correctly
after installation, or as a reference for how to
use each module.

Usage:
    python main.py           # full demo
    python main.py --test    # run unit tests only
    python main.py --quick   # abbreviated output
"""

import sys
import os
import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # non-interactive backend
import matplotlib.pyplot as plt

# Add the PARENT of quant_risk_lib/ to sys.path so that
# 'import quant_risk_lib' works when running main.py directly.
# This is the directory that CONTAINS the quant_risk_lib folder.
_THIS_FILE = os.path.abspath(__file__)
_LIB_DIR   = os.path.dirname(_THIS_FILE)          # .../quant_risk_lib/
_PARENT    = os.path.dirname(_LIB_DIR)             # .../  (parent)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

from quant_risk_lib.pricing.black_scholes import (
    black_scholes_price,
    implied_volatility,
    put_call_parity_check,
)
from quant_risk_lib.pricing.monte_carlo import (
    simulate_gbm,
    mc_european_option,
    mc_asian_option,
    mc_barrier_option,
    mc_convergence,
)
from quant_risk_lib.pricing.interest_rates import (
    irs_par_rate,
    irs_npv,
    dv01,
    price_irs_quantlib,
    key_rate_dv01,
)
from quant_risk_lib.risk.greeks import (
    analytical_greeks,
    numerical_greeks,
    greeks_profile,
    compare_greeks,
)
from quant_risk_lib.risk.pnl_attribution import (
    pnl_attribution,
    pnl_attribution_report,
    simulate_market_paths,
)
from quant_risk_lib.risk.var import (
    historical_var,
    parametric_var,
    monte_carlo_var,
    expected_shortfall,
    kupiec_backtest,
    portfolio_var_es,
)
from quant_risk_lib.risk.stress_testing import (
    stress_test,
    worst_case_scenario,
    STANDARD_SCENARIOS,
)
from quant_risk_lib.xva.cva import (
    compute_cva,
    compute_dva,
    bilateral_cva,
    expected_exposure_profile,
)
from quant_risk_lib.utils.data import (
    synthetic_prices,
    compute_realised_vol,
)


# ============================================================
# Shared parameters
# ============================================================
np.random.seed(42)

S0    = 100.0
K     = 100.0
T     = 1.0
r     = 0.05
sigma = 0.20
B     = 85.0
N     = 100_000


def section(title):
    print(f"\n{'=' * 60}")
    print(f" {title}")
    print('=' * 60)


def subsection(title):
    print(f"\n  --- {title} ---")


# ============================================================
# Section 1: Black-Scholes Pricing
# ============================================================

def demo_black_scholes():
    section("1. BLACK-SCHOLES PRICING")

    call = black_scholes_price(S0, K, T, r, sigma, 'call')
    put  = black_scholes_price(S0, K, T, r, sigma, 'put')

    print(f"\n  Parameters: S={S0}, K={K}, T={T}, "
          f"r={r}, σ={sigma}")
    print(f"\n  European Call:  {call:.4f}")
    print(f"  European Put:   {put:.4f}")

    pcp = put_call_parity_check(call, put, S0, K, T, r)
    print(f"\n  Put-Call Parity Check:")
    print(f"    C - P       = {pcp['lhs']:.4f}")
    print(f"    S - Ke^(-rT)= {pcp['rhs']:.4f}")
    print(f"    Difference  = {pcp['difference']:.6f}")
    print(f"    Result:       {'PASS' if pcp['passes'] else 'FAIL'}")

    subsection("Implied Volatility Roundtrip")
    for test_sigma in [0.10, 0.20, 0.30, 0.40]:
        mp = black_scholes_price(S0, K, T, r, test_sigma, 'call')
        iv = implied_volatility(mp, S0, K, T, r, 'call')
        match = abs(iv - test_sigma) < 1e-4 if not np.isnan(iv) else False
        print(f"    σ={test_sigma:.2f}: price={mp:.4f}, "
              f"IV={iv:.4f}, "
              f"{'PASS' if match else 'FAIL'}")

    subsection("Prices Across Strikes")
    strikes = [80, 90, 100, 110, 120]
    print(f"    {'Strike':>8} {'Call':>10} {'Put':>10} "
          f"{'IV(call)':>10}")
    for strike in strikes:
        c  = black_scholes_price(S0, strike, T, r, sigma, 'call')
        p  = black_scholes_price(S0, strike, T, r, sigma, 'put')
        iv = implied_volatility(c, S0, strike, T, r, 'call')
        print(f"    {strike:>8} {c:>10.4f} {p:>10.4f} "
              f"{iv:>10.4f}")


# ============================================================
# Section 2: Monte Carlo Pricing
# ============================================================

def demo_monte_carlo():
    section("2. MONTE CARLO PRICING")

    subsection("European Options: MC vs Black-Scholes")
    bs_call   = black_scholes_price(S0, K, T, r, sigma, 'call')
    mc_call   = mc_european_option(S0, K, T, r, sigma, 'call', N)
    bs_put    = black_scholes_price(S0, K, T, r, sigma, 'put')
    mc_put    = mc_european_option(S0, K, T, r, sigma, 'put', N)

    print(f"\n  {'':20} {'MC Price':>10} {'BS Price':>10} "
          f"{'Diff':>10} {'95% CI':>20}")
    for name, mc, bs in [('European Call', mc_call, bs_call),
                           ('European Put',  mc_put,  bs_put)]:
        ci = f"[{mc['ci_lower']:.4f}, {mc['ci_upper']:.4f}]"
        print(f"  {name:20} {mc['price']:>10.4f} {bs:>10.4f} "
              f"{abs(mc['price']-bs):>10.4f} {ci:>20}")

    subsection("Exotic Options")
    asian   = mc_asian_option(S0, K, T, r, sigma, N)
    barrier = mc_barrier_option(S0, K, B, T, r, sigma,
                                  'down-and-out', N)

    print(f"\n  Asian Call  (avg payoff):  {asian['price']:.4f} "
          f"  [{asian['ci_lower']:.4f}, {asian['ci_upper']:.4f}]")
    print(f"    Discount vs European:    "
          f"{asian['discount_vs_european']:.2%}")
    print(f"    Explanation: Averaging compresses distribution — "
          f"lower variance → lower convex payoff (Jensen)")

    print(f"\n  Barrier Call (B={B}, down-and-out): "
          f"{barrier['price']:.4f}")
    print(f"    Knockout Probability:    "
          f"{barrier['barrier_probability']:.2%}")
    print(f"    Discount vs European:    "
          f"{barrier['discount_vs_european']:.2%}")
    print(f"    Note: Discount < KO prob — many KO paths "
          f"would have expired worthless anyway")

    subsection("MC Convergence: Error ∝ 1/√N")
    conv = mc_convergence(S0, K, T, r, sigma, n_points=6)
    print(f"\n  {'N Sims':>10} {'MC Price':>10} "
          f"{'BS Price':>10} {'Error':>10}")
    for n, p, e in zip(conv['n_sims'],
                        conv['mc_prices'],
                        conv['errors']):
        print(f"  {n:>10,} {p:>10.4f} "
              f"{conv['bs_price']:>10.4f} {e:>10.6f}")


# ============================================================
# Section 3: Interest Rate Swaps
# ============================================================

def demo_interest_rates():
    section("3. INTEREST RATE SWAPS")

    subsection("Par Swap Rate (Flat Curve)")
    for tenor in [1, 2, 3, 5, 7, 10]:
        par = irs_par_rate(tenor, flat_rate=0.05)
        print(f"  {tenor}Y tenor: par rate = {par:.4f} "
              f"({par*100:.2f}%)")

    subsection("IRS NPV — Payer Swap")
    notional  = 1_000_000
    par_rate  = irs_par_rate(5.0, flat_rate=0.05)
    result    = irs_npv(notional, par_rate, 5.0,
                         flat_rate=0.05, position='payer')
    print(f"\n  Notional: {notional:,.0f}")
    print(f"  Fixed rate: {par_rate:.4f} ({par_rate*100:.2f}%)")
    print(f"  NPV (at par):     {result['npv']:>12.2f} "
          f"(should be ≈ 0)")
    print(f"  PV fixed leg:     {result['pv_fixed']:>12.2f}")
    print(f"  PV floating leg:  {result['pv_floating']:>12.2f}")

    # Off-market swap
    off_result = irs_npv(notional, par_rate + 0.01, 5.0,
                          flat_rate=0.05, position='payer')
    print(f"\n  Fixed rate +100bp ({(par_rate+0.01)*100:.2f}%):")
    print(f"  NPV (overpaying): {off_result['npv']:>12.2f}")

    subsection("DV01 and Key Rate DV01")
    d = dv01(notional, par_rate, 5.0, flat_rate=0.05,
              position='payer')
    print(f"\n  Parallel DV01 (payer): {d:>10.2f}")
    print(f"  Interpretation: swap gains {d:,.2f} per 1bp "
          f"rise in rates")

    kr_tenors = [1.0, 2.0, 3.0, 5.0]
    kr_dv01s  = key_rate_dv01(notional, par_rate, 5.0,
                                kr_tenors, base_rate=0.05)
    print(f"\n  Key Rate DV01 (sensitivity at each tenor):")
    for tenor, krd in kr_dv01s.items():
        print(f"    {tenor:.0f}Y: {krd:>10.2f}")

    subsection("QuantLib IRS Pricing")
    ql_result = price_irs_quantlib(notional, 0.05, 5, 0.05)
    print(f"\n  Source: {ql_result.get('source', 'QuantLib')}")
    npv_key = 'npv'
    print(f"  NPV (par swap):  {ql_result.get(npv_key, 0):>12.2f}")
    if 'fair_rate' in ql_result:
        print(f"  Fair rate:       "
              f"{ql_result['fair_rate']:.4f}")


# ============================================================
# Section 4: Greeks
# ============================================================

def demo_greeks():
    section("4. GREEKS COMPUTATION")

    subsection("Analytical vs Numerical — ATM Call")
    df = compare_greeks(S0, K, T, r, sigma, 'call')
    print(f"\n  {df.to_string()}")

    subsection("Greek Profiles Across Spot")
    spots = [80, 90, 100, 110, 120]
    print(f"\n  ATM Call Greeks across spot "
          f"(K={K}, T={T}, σ={sigma}):")
    print(f"  {'Spot':>6} {'Delta':>8} {'Gamma':>8} "
          f"{'Vega':>8} {'Theta':>8} {'Rho':>8}")
    for s in spots:
        g = analytical_greeks(s, K, T, r, sigma, 'call')
        print(f"  {s:>6} {g['delta']:>8.4f} "
              f"{g['gamma']:>8.4f} {g['vega']:>8.4f} "
              f"{g['theta']:>8.4f} {g['rho']:>8.4f}")

    subsection("Gamma-Theta Trade-off")
    print(f"\n  Long options: Long Gamma + Short Theta")
    print(f"  Near expiry — Gamma spikes, Theta bleeds fastest")
    for t in [2.0, 1.0, 0.5, 0.25, 0.1]:
        g = analytical_greeks(S0, K, t, r, sigma, 'call')
        print(f"    T={t:.2f}yr: Gamma={g['gamma']:.5f}, "
              f"Theta={g['theta']:.5f}")

    subsection("Vanna and Volga (Cross-Greeks)")
    g = analytical_greeks(S0, K, T, r, sigma, 'call')
    print(f"\n  Vanna (dDelta/dSigma): {g['vanna']:.6f}")
    print(f"  Volga (dVega/dSigma):  {g['volga']:.6f}")
    print(f"  Used for: FX barrier hedging, "
          f"structured product risk, volatility smile trading")


# ============================================================
# Section 5: PnL Attribution
# ============================================================

def demo_pnl_attribution():
    section("5. PnL ATTRIBUTION")

    S_path, sig_path = simulate_market_paths(
        S0=100, sigma0=0.20, n_days=20, seed=42)
    df = pnl_attribution_report(S_path, sig_path,
                                  K, T, r, 'call')

    print(f"\n  Daily P&L Attribution Report (first 10 days):")
    print(f"\n  {'Day':>4} {'FullReval':>10} {'Delta':>8} "
          f"{'Gamma':>8} {'Vega':>8} {'Theta':>8} "
          f"{'Resid':>8} {'Res%':>7} {'Flag':>6}")
    print(f"  {'-'*68}")
    for _, row in df.head(10).iterrows():
        flag = '  ⚠' if row['investigate'] else ''
        print(f"  {int(row['day']):>4} "
              f"{row['full_reval_pnl']:>10.4f} "
              f"{row['delta_pnl']:>8.4f} "
              f"{row['gamma_pnl']:>8.4f} "
              f"{row['vega_pnl']:>8.4f} "
              f"{row['theta_pnl']:>8.4f} "
              f"{row['residual']:>8.4f} "
              f"{row['residual_pct']:>6.2f}%{flag}")

    print(f"\n  Summary:")
    print(f"    Mean |residual|:   "
          f"{df['residual'].abs().mean():.6f}")
    print(f"    Mean residual %:   "
          f"{df['residual_pct'].abs().mean():.4f}%")
    print(f"    Investigation flags: "
          f"{df['investigate'].sum()} days")
    print(f"\n  FRTB P&L Attribution Test:")
    print(f"    Small residuals confirm Greek-based model "
          f"accurately explains Full Reval P&L.")
    print(f"    Large residuals would trigger PLAT failure "
          f"→ desk loses IMA → forced to SA (higher capital).")


# ============================================================
# Section 6: VaR and ES
# ============================================================

def demo_var_es():
    section("6. VAR AND EXPECTED SHORTFALL")

    # Generate synthetic returns from prices
    prices  = synthetic_prices(
        ['AAPL', 'MSFT', 'JPM'], n_days=504, seed=42)
    returns = np.log(prices / prices.shift(1)).dropna()

    subsection("Single Asset VaR (AAPL)")
    aapl_rets = returns['AAPL'].values
    h_var   = historical_var(aapl_rets, 0.99)
    p_var   = parametric_var(aapl_rets, 0.99)
    mc_var_ = monte_carlo_var(aapl_rets, 0.99)
    es      = expected_shortfall(aapl_rets, 0.975)

    print(f"\n  Based on {len(aapl_rets)} days of returns:")
    print(f"  Historical VaR  (99%): {h_var:.4f} "
          f"({h_var*100:.2f}%)")
    print(f"  Parametric VaR  (99%): {p_var:.4f} "
          f"({p_var*100:.2f}%)")
    print(f"  Monte Carlo VaR (99%): {mc_var_:.4f} "
          f"({mc_var_*100:.2f}%)")
    print(f"  Expected Shortfall (97.5%): {es:.4f} "
          f"({es*100:.2f}%)")
    print(f"  ES > VaR: {es > h_var} (required property)")

    subsection("Kupiec Backtest")
    bt = kupiec_backtest(aapl_rets, 0.99)
    print(f"\n  VaR (99%):         {bt['var']:.4f}")
    print(f"  Breaches:          {bt['n_breaches']} "
          f"(expected {bt['expected_breaches']})")
    print(f"  Breach rate:       {bt['breach_rate']:.4f} "
          f"(expected {0.01:.4f})")
    print(f"  LR statistic:      "
          f"{bt['lr_statistic']:.4f}"
          if bt['lr_statistic'] else "  LR statistic: N/A")
    print(f"  p-value:           "
          f"{bt['p_value']:.4f}"
          if bt['p_value'] else "  p-value: N/A")
    print(f"  Basel result:      {bt['result']}")

    subsection("Portfolio VaR with Cholesky Correlation")
    S0_vec     = np.array([100, 100, 100])
    w          = np.array([1/3, 1/3, 1/3])
    mu_vec     = np.array([0.08, 0.10, 0.06])
    sigma_vec  = np.array([0.20, 0.25, 0.15])
    corr_high  = np.array([[1.0, 0.7, 0.5],
                             [0.7, 1.0, 0.6],
                             [0.5, 0.6, 1.0]])
    corr_low   = np.array([[1.0, 0.1, 0.1],
                             [0.1, 1.0, 0.1],
                             [0.1, 0.1, 1.0]])

    r_high = portfolio_var_es(S0_vec, w, mu_vec, sigma_vec,
                               corr_high, n_simulations=50_000)
    r_low  = portfolio_var_es(S0_vec, w, mu_vec, sigma_vec,
                               corr_low, n_simulations=50_000)

    print(f"\n  High correlation (avg ρ=0.6):")
    print(f"    1-day VaR 99%:  {r_high['var']:.4f} "
          f"({r_high['var']*100:.2f}%)")
    print(f"    ES 97.5%:       {r_high['es']:.4f} "
          f"({r_high['es']*100:.2f}%)")
    print(f"    10-day VaR:     {r_high['var_10day']:.4f} "
          f"({r_high['var_10day']*100:.2f}%)")

    print(f"\n  Low correlation (avg ρ=0.1):")
    print(f"    1-day VaR 99%:  {r_low['var']:.4f} "
          f"({r_low['var']*100:.2f}%)")
    print(f"\n  High corr VaR > Low corr VaR: "
          f"{r_high['var'] > r_low['var']}")
    print(f"  Diversification reduces risk — "
          f"Cholesky captures this correctly.")


# ============================================================
# Section 7: Stress Testing
# ============================================================

def demo_stress_testing():
    section("7. STRESS TESTING")

    df = stress_test(S0, K, T, r, sigma, 'call',
                      include_greeks=True)
    bs_call = black_scholes_price(S0, K, T, r, sigma, 'call')

    print(f"\n  Base call value: {bs_call:.4f}")
    print(f"\n  {'Scenario':<22} {'P&L':>8} {'P&L%':>7} "
          f"{'GreekApp':>9} {'Residual':>9} {'BreaksGreeks':>13}")
    print(f"  {'-'*72}")
    for idx, row in df.iterrows():
        print(f"  {idx:<22} "
              f"{float(row['P&L']):>8.4f} "
              f"{float(row['P&L %']):>6.1f}% "
              f"{float(row['Greek P&L']):>9.4f} "
              f"{float(row['Residual']):>9.4f} "
              f"{'YES' if row['GreekBreaks'] else 'no':>13}")

    wc = worst_case_scenario(S0, K, T, r, sigma, 'call')
    print(f"\n  Worst case: {wc['scenario']}")
    print(f"    P&L: {wc['pnl']:.4f} ({wc['pnl_pct']:.1f}%)")
    print(f"\n  Note: 'GreekBreaks=YES' means Greek-based")
    print(f"  approximation error > 10% of Full Reval.")
    print(f"  Confirms Full Revaluation is required under")
    print(f"  FRTB for large/severe market moves.")


# ============================================================
# Section 8: CVA and DVA
# ============================================================

def demo_xva():
    section("8. CVA AND DVA (XVA FRAMEWORK)")

    pd_annual    = 0.02
    own_pd       = 0.01
    recovery     = 0.40

    subsection("CVA Computation")
    cva_result = compute_cva(
        S0, K, T, r, sigma, pd_annual, recovery,
        n_simulations=10_000, return_profile=True)

    print(f"\n  Counterparty: PD={pd_annual:.0%}, "
          f"Recovery={recovery:.0%}, "
          f"LGD={cva_result['lgd']:.0%}")
    print(f"  Hazard rate: {cva_result['hazard_rate']:.4f}")
    print(f"\n  Risk-free value:    {cva_result['risk_free_value']:.4f}")
    print(f"  CVA adjustment:     {cva_result['cva']:.4f}")
    print(f"  CVA-adjusted value: "
          f"{cva_result['cva_adjusted_value']:.4f}")
    print(f"  CVA as % of MtM:    "
          f"{cva_result['cva_pct_of_mtm']:.2f}%")

    print(f"\n  Expected Exposure Profile:")
    print(f"  {'Time':>6} {'EE':>8} {'MargPD':>10} "
          f"{'CVA Contrib':>12}")
    for _, row in cva_result['ee_profile'].iterrows():
        print(f"  {row['time']:>6.2f} "
              f"{row['ee']:>8.4f} "
              f"{row['marginal_pd']:>10.6f} "
              f"{row['cva_contrib']:>12.6f}")

    subsection("CVA Sensitivity (Vega Effect)")
    print(f"\n  CVA increases with volatility (positive Vega):")
    for vol in [0.10, 0.20, 0.30, 0.40]:
        r_ = compute_cva(S0, K, T, r, vol, pd_annual,
                          recovery, n_simulations=5000)
        print(f"    σ={vol:.0%}: CVA={r_['cva']:.4f} "
              f"({r_['cva_pct_of_mtm']:.2f}% of MtM)")

    subsection("DVA and Bilateral CVA")
    dva_result = compute_dva(
        S0, K, T, r, sigma, own_pd, recovery,
        n_simulations=10_000)
    bilateral  = bilateral_cva(
        S0, K, T, r, sigma,
        cpty_pd=pd_annual, own_pd=own_pd,
        n_simulations=10_000)

    print(f"\n  DVA (own default risk):")
    print(f"    Own PD: {own_pd:.0%}")
    print(f"    DVA:    {dva_result['dva']:.4f}")
    print(f"    {dva_result['note'][:60]}...")

    print(f"\n  Bilateral CVA = CVA - DVA:")
    print(f"    CVA:           {bilateral['cva']:.4f}")
    print(f"    DVA:           {bilateral['dva']:.4f}")
    print(f"    Bilateral CVA: {bilateral['bilateral_cva']:.4f}")
    print(f"    Adjusted value:{bilateral['adjusted_value']:.4f}")


# ============================================================
# Section 9: Market Data
# ============================================================

def demo_data():
    section("9. MARKET DATA UTILITIES")

    subsection("Synthetic Price Data")
    prices  = synthetic_prices(
        ['AAPL', 'MSFT', 'JPM', 'GS'],
        n_days=252, seed=42)
    returns = np.log(prices / prices.shift(1)).dropna()

    print(f"\n  Generated {len(prices)} days of synthetic prices")
    print(f"\n  Summary Statistics:")
    print(f"  {'Ticker':>6} {'Ret Mean':>10} "
          f"{'Ret Std':>10} {'Ann Vol':>10} "
          f"{'Last Price':>12}")
    for col in prices.columns:
        r     = returns[col]
        ann_v = r.std() * np.sqrt(252)
        print(f"  {col:>6} {r.mean():>10.4f} "
              f"{r.std():>10.4f} {ann_v:>10.4f} "
              f"{prices[col].iloc[-1]:>12.2f}")

    subsection("Realised Volatility")
    rv = compute_realised_vol(returns['AAPL'], window=21)
    print(f"\n  AAPL 21-day rolling realised vol:")
    print(f"    Latest:   {rv.iloc[-1]:.4f} "
          f"({rv.iloc[-1]*100:.1f}%)")
    print(f"    Mean:     {rv.mean():.4f} "
          f"({rv.mean()*100:.1f}%)")
    print(f"    Max:      {rv.max():.4f} "
          f"({rv.max()*100:.1f}%)")

    subsection("Live Data (requires yfinance)")
    print(f"\n  To fetch live market data:")
    print(f"    from quant_risk_lib.utils.data import "
          f"fetch_prices, fetch_returns")
    print(f"    prices  = fetch_prices(['AAPL','MSFT'], "
          f"period='1y')")
    print(f"    returns = fetch_returns(['AAPL','MSFT'], "
          f"period='1y')")
    print(f"\n  To fetch FRED macro data:")
    print(f"    from quant_risk_lib.utils.data import "
          f"fetch_risk_free_rate, fetch_fred_series")
    print(f"    r  = fetch_risk_free_rate('DGS3MO')")
    print(f"    df = fetch_fred_series(['DGS10','VIXCLS'])")


# ============================================================
# Run tests
# ============================================================

def run_tests():
    """Run full test suite."""
    from quant_risk_lib.tests.test_pricing import (
        run_pricing_tests)
    from quant_risk_lib.tests.test_risk import (
        run_risk_tests)

    p_pass, p_total = run_pricing_tests()
    r_pass, r_total = run_risk_tests()

    total_pass  = p_pass + r_pass
    total_tests = p_total + r_total

    print(f"\n{'=' * 60}")
    print(f"TOTAL: {total_pass}/{total_tests} tests passed")
    if total_pass == total_tests:
        print("ALL TESTS PASSED")
    else:
        print(f"FAILED: {total_tests - total_pass} tests")
    print("=" * 60)


# ============================================================
# Main entry point
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='quant_risk_lib demo and test runner')
    parser.add_argument('--test', action='store_true',
                         help='Run unit tests only')
    parser.add_argument('--quick', action='store_true',
                         help='Run abbreviated demo')
    args = parser.parse_args()

    print("=" * 60)
    print(" QUANT RISK LIB — Quantitative Risk Analytics")
    print("=" * 60)
    print(f" S0={S0}, K={K}, T={T}yr, r={r:.0%}, σ={sigma:.0%}")

    if args.test:
        run_tests()
        return

    demo_black_scholes()
    demo_monte_carlo()
    demo_interest_rates()
    demo_greeks()
    demo_pnl_attribution()
    demo_var_es()
    demo_stress_testing()
    demo_xva()
    demo_data()

    if not args.quick:
        print(f"\n{'=' * 60}")
        print(" Running unit tests to verify library integrity...")
        print('=' * 60)
        run_tests()

    print(f"\n{'=' * 60}")
    print(" DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
