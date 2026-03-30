"""
test_risk.py
============
Unit tests for risk modules.

Tests verify:
1. Greeks sign conventions and boundary conditions
2. Analytical vs numerical Greeks agree
3. Gamma-Theta relationship for long options
4. PnL attribution residuals are small for small moves
5. Full reval = sum of Greek components + residual
6. VaR ES ordering: ES > VaR always
7. Kupiec backtest logic
8. Cholesky correlation structure is preserved
9. Stress test produces expected signs
10. CVA is positive, increases with PD and vol
"""

import sys
import os

# Add the grandparent directory (containing quant_risk_lib/)
# to sys.path so imports work when running this file directly
_THIS   = os.path.abspath(__file__)
_TESTS  = os.path.dirname(_THIS)               # .../tests/
_LIB    = os.path.dirname(_TESTS)              # .../quant_risk_lib/
_PARENT = os.path.dirname(_LIB)               # parent of quant_risk_lib/
for _p in [_PARENT, _LIB]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd

from quant_risk_lib.risk.greeks import (
    analytical_greeks,
    numerical_greeks,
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
    expected_shortfall,
    kupiec_backtest,
    portfolio_var_es,
)
from quant_risk_lib.risk.stress_testing import (
    stress_test,
    STANDARD_SCENARIOS,
    worst_case_scenario,
)
from quant_risk_lib.xva.cva import (
    compute_cva,
    compute_dva,
)


def assert_close(actual, expected, tol=0.01, name='value'):
    err = abs(actual - expected)
    assert err < tol, (
        f"FAIL {name}: got {actual:.6f}, "
        f"expected {expected:.6f}, diff {err:.6f}")
    print(f"  PASS {name}: {actual:.6f}")


def run_test(name, fn):
    try:
        fn()
        print(f"[PASS] {name}")
        return True
    except AssertionError as e:
        print(f"[FAIL] {name}: {e}")
        return False
    except Exception as e:
        print(f"[ERROR] {name}: {type(e).__name__}: {e}")
        return False


# ============================================================
# Greeks tests
# ============================================================

def test_call_delta_range():
    """Call delta must be between 0 and 1"""
    for S in [70, 90, 100, 110, 130]:
        g = analytical_greeks(S, 100, 1.0, 0.05, 0.20, 'call')
        assert 0 <= g['delta'] <= 1, (
            f"Call delta {g['delta']:.4f} out of [0,1] "
            f"at S={S}")
    print("  PASS call delta in [0,1] across spots")


def test_put_delta_range():
    """Put delta must be between -1 and 0"""
    for S in [70, 90, 100, 110, 130]:
        g = analytical_greeks(S, 100, 1.0, 0.05, 0.20, 'put')
        assert -1 <= g['delta'] <= 0, (
            f"Put delta {g['delta']:.4f} out of [-1,0] "
            f"at S={S}")
    print("  PASS put delta in [-1,0] across spots")


def test_call_put_delta_sum():
    """Call delta + |put delta| = 1 (put-call parity)"""
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
    call_g = analytical_greeks(S, K, T, r, sigma, 'call')
    put_g  = analytical_greeks(S, K, T, r, sigma, 'put')
    total  = call_g['delta'] + abs(put_g['delta'])
    assert_close(total, 1.0, tol=1e-6,
                  name='call delta + |put delta| = 1')


def test_gamma_identical_call_put():
    """Gamma is identical for calls and puts (same S,K,T,r,σ)"""
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
    call_g = analytical_greeks(S, K, T, r, sigma, 'call')
    put_g  = analytical_greeks(S, K, T, r, sigma, 'put')
    assert_close(call_g['gamma'], put_g['gamma'],
                  tol=1e-8, name='call gamma = put gamma')


def test_vega_identical_call_put():
    """Vega is identical for calls and puts (put-call parity)"""
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
    call_g = analytical_greeks(S, K, T, r, sigma, 'call')
    put_g  = analytical_greeks(S, K, T, r, sigma, 'put')
    assert_close(call_g['vega'], put_g['vega'],
                  tol=1e-8, name='call vega = put vega')


def test_gamma_positive():
    """Gamma is always positive for long options"""
    for S in [70, 90, 100, 110, 130]:
        g = analytical_greeks(S, 100, 1.0, 0.05, 0.20, 'call')
        assert g['gamma'] > 0, (
            f"Gamma {g['gamma']:.6f} not positive at S={S}")
    print("  PASS gamma > 0 across spots")


def test_theta_negative_long_call():
    """Theta is negative for long call (time decay)"""
    g = analytical_greeks(100, 100, 1.0, 0.05, 0.20, 'call')
    assert g['theta'] < 0, (
        f"Call theta {g['theta']:.6f} should be negative")
    print(f"  PASS call theta < 0: {g['theta']:.6f}")


def test_gamma_peaks_atm():
    """Gamma peaks at ATM (S=K)"""
    K     = 100
    spots = [70, 80, 90, 100, 110, 120, 130]
    gammas = [analytical_greeks(s, K, 1.0, 0.05, 0.20)['gamma']
               for s in spots]
    atm_idx = spots.index(K)
    # ATM gamma should be larger than 30% away from ATM
    assert gammas[atm_idx] > gammas[0], (
        "Gamma should peak near ATM")
    assert gammas[atm_idx] > gammas[-1], (
        "Gamma should peak near ATM")
    print(f"  PASS gamma peaks ATM: "
          f"{gammas[atm_idx]:.6f} at S={K}")


def test_analytical_vs_numerical_greeks():
    """Analytical and numerical Greeks should agree closely"""
    df = compare_greeks(100, 100, 1.0, 0.05, 0.20, 'call')
    for greek in df.index:
        rel_err = df.loc[greek, 'Rel Error %']
        assert rel_err < 1.0, (
            f"{greek} rel error {rel_err:.4f}% > 1%")
    print("  PASS analytical vs numerical: all < 1% rel error")


def test_vega_positive_long_options():
    """Vega is positive: higher vol → higher option price"""
    g = analytical_greeks(100, 100, 1.0, 0.05, 0.20, 'call')
    assert g['vega'] > 0, (
        f"Call vega should be positive, got {g['vega']:.6f}")
    print(f"  PASS vega > 0: {g['vega']:.6f}")


def test_call_rho_positive():
    """Call rho positive: rising rates increase call value"""
    g = analytical_greeks(100, 100, 1.0, 0.05, 0.20, 'call')
    assert g['rho'] > 0, (
        f"Call rho should be positive, got {g['rho']:.6f}")
    print(f"  PASS call rho > 0: {g['rho']:.6f}")


def test_put_rho_negative():
    """Put rho negative: rising rates decrease put value"""
    g = analytical_greeks(100, 100, 1.0, 0.05, 0.20, 'put')
    assert g['rho'] < 0, (
        f"Put rho should be negative, got {g['rho']:.6f}")
    print(f"  PASS put rho < 0: {g['rho']:.6f}")


# ============================================================
# PnL Attribution tests
# ============================================================

def test_pnl_components_sum_to_greek_pnl():
    """Greek P&L = sum of individual Greek components"""
    result = pnl_attribution(
        100, 101,       # S moves from 100 to 101
        0.20, 0.21,     # vol moves from 20% to 21%
        100, 1.0, 1.0 - 1/252,
        0.05, 'call')
    expected = (result['delta_pnl'] + result['gamma_pnl'] +
                result['vega_pnl']  + result['theta_pnl'] +
                result['rho_pnl'])
    assert_close(result['greek_pnl'], expected, tol=1e-10,
                  name='Greek P&L components sum')


def test_pnl_residual_small_for_small_moves():
    """Residual < 2% of full reval for small daily moves"""
    result = pnl_attribution(
        100, 100.5,     # 0.5% daily move — normal day
        0.20, 0.20,
        100, 1.0, 1.0 - 1/252,
        0.05, 'call')
    if abs(result['full_reval_pnl']) > 0.01:
        assert abs(result['residual_pct']) < 2.0, (
            f"Residual {result['residual_pct']:.2f}% > 2% "
            f"for small move")
    print(f"  PASS small move residual: "
          f"{result['residual_pct']:.4f}%")


def test_pnl_full_reval_equals_reprice():
    """Full reval P&L equals difference in BS prices"""
    from quant_risk_lib.pricing.black_scholes import (
        black_scholes_price as bs)
    S0, S1   = 100, 103
    sig0, sig1 = 0.20, 0.22
    K, r     = 100, 0.05
    T0, T1   = 1.0, 1.0 - 1/252

    result   = pnl_attribution(S0, S1, sig0, sig1,
                                 K, T0, T1, r, 'call')
    v0       = bs(S0, K, T0, r, sig0, 'call')
    v1       = bs(S1, K, T1, r, sig1, 'call')
    expected = v1 - v0

    assert_close(result['full_reval_pnl'], expected,
                  tol=1e-8, name='full reval = BS diff')


def test_theta_dominates_flat_market():
    """In flat market (no S or vol move), theta is main driver"""
    result = pnl_attribution(
        100, 100,       # no stock move
        0.20, 0.20,     # no vol move
        100, 1.0, 1.0 - 1/252,
        0.05, 'call')
    # Delta, gamma, vega should be ~0; theta dominates
    assert abs(result['delta_pnl']) < 1e-10, (
        "Delta P&L should be 0 when dS=0")
    assert abs(result['vega_pnl']) < 1e-10, (
        "Vega P&L should be 0 when dSigma=0")
    assert result['theta_pnl'] < 0, (
        "Theta P&L should be negative (time decay)")
    print(f"  PASS flat market theta: "
          f"theta_pnl = {result['theta_pnl']:.6f}")


def test_pnl_report_returns_dataframe():
    """PnL attribution report returns proper DataFrame"""
    S_path, sig_path = simulate_market_paths(n_days=10, seed=1)
    df = pnl_attribution_report(S_path, sig_path, 100, 1.0, 0.05)
    assert isinstance(df, pd.DataFrame), (
        "Report should return DataFrame")
    assert len(df) == 10, (
        f"Should have 10 rows, got {len(df)}")
    required = ['full_reval_pnl', 'delta_pnl', 'gamma_pnl',
                 'vega_pnl', 'theta_pnl', 'residual']
    for col in required:
        assert col in df.columns, (
            f"Missing column: {col}")
    print(f"  PASS PnL report DataFrame: "
          f"{len(df)} rows, {len(df.columns)} columns")


# ============================================================
# VaR and ES tests
# ============================================================

def test_var_es_ordering():
    """ES should always exceed VaR for same confidence level"""
    np.random.seed(42)
    returns = np.random.normal(0, 0.01, 1000)
    var = historical_var(returns, 0.99)
    es  = expected_shortfall(returns, 0.99)
    assert es >= var, (
        f"ES {es:.6f} should exceed VaR {var:.6f}")
    print(f"  PASS ES > VaR: {es:.6f} > {var:.6f}")


def test_var_confidence_level_ordering():
    """Higher confidence level → higher VaR"""
    np.random.seed(42)
    returns = np.random.normal(0, 0.01, 1000)
    var_95  = historical_var(returns, 0.95)
    var_99  = historical_var(returns, 0.99)
    assert var_99 > var_95, (
        f"99% VaR {var_99:.6f} should exceed "
        f"95% VaR {var_95:.6f}")
    print(f"  PASS 99% VaR > 95% VaR: "
          f"{var_99:.6f} > {var_95:.6f}")


def test_parametric_var_normal():
    """Parametric VaR: for standard normal, 99% VaR ≈ 2.326σ"""
    np.random.seed(42)
    sigma   = 0.01
    returns = np.random.normal(0, sigma, 100_000)
    var     = parametric_var(returns, 0.99)
    # Expected: 2.326 * sigma (plus small mean adjustment)
    expected = 2.326 * sigma
    assert_close(var, expected, tol=0.001,
                  name='parametric VaR 99%')


def test_var_positive():
    """VaR should always be positive (it's a loss magnitude)"""
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.01, 500)
    var     = historical_var(returns, 0.99)
    assert var > 0, f"VaR {var:.6f} should be positive"
    print(f"  PASS VaR > 0: {var:.6f}")


def test_kupiec_backtest_structure():
    """Kupiec backtest should return all required fields"""
    np.random.seed(42)
    returns = np.random.normal(0, 0.01, 500)
    result  = kupiec_backtest(returns, 0.99)
    required = ['var', 'n_breaches', 'expected_breaches',
                 'breach_rate', 'result']
    for k in required:
        assert k in result, f"Missing key: {k}"
    assert result['result'] in ['Green', 'Yellow', 'Red',
                                  'Inconclusive']
    print(f"  PASS Kupiec structure: "
          f"result = {result['result']}, "
          f"breaches = {result['n_breaches']}")


def test_portfolio_var_cholesky_correlation():
    """Portfolio VaR with high correlation > low correlation"""
    np.random.seed(42)
    S0   = np.array([100, 100])
    w    = np.array([0.5, 0.5])
    mu   = np.array([0.08, 0.08])
    sig  = np.array([0.20, 0.20])

    # High correlation
    corr_high = np.array([[1.0, 0.9], [0.9, 1.0]])
    r_high    = portfolio_var_es(S0, w, mu, sig, corr_high,
                                  n_simulations=50_000)

    # Low correlation
    corr_low  = np.array([[1.0, 0.1], [0.1, 1.0]])
    r_low     = portfolio_var_es(S0, w, mu, sig, corr_low,
                                  n_simulations=50_000)

    assert r_high['var'] > r_low['var'], (
        f"High corr VaR {r_high['var']:.6f} should exceed "
        f"low corr VaR {r_low['var']:.6f}")
    print(f"  PASS high corr VaR > low corr VaR: "
          f"{r_high['var']:.4f} > {r_low['var']:.4f}")


# ============================================================
# Stress testing tests
# ============================================================

def test_stress_crash_negative_pnl():
    """GFC scenario should produce negative P&L for long call"""
    df = stress_test(100, 100, 1.0, 0.05, 0.20, 'call',
                      scenarios={
                          'GFC 2008 Peak': STANDARD_SCENARIOS[
                              'GFC 2008 Peak']})
    pnl = df.loc['GFC 2008 Peak', 'P&L']
    assert float(pnl) < 0, (
        f"GFC crash should give negative P&L, got {pnl}")
    print(f"  PASS GFC P&L < 0: {float(pnl):.4f}")


def test_stress_vol_spike_positive_long_call():
    """Pure vol spike positive for long call (positive Vega)"""
    df = stress_test(100, 100, 1.0, 0.05, 0.20, 'call',
                      scenarios={
                          'Vol Spike Only': STANDARD_SCENARIOS[
                              'Vol Spike Only']})
    pnl = df.loc['Vol Spike Only', 'P&L']
    assert float(pnl) > 0, (
        f"Vol spike should benefit long call (positive vega), "
        f"got {pnl}")
    print(f"  PASS vol spike P&L > 0: {float(pnl):.4f}")


def test_stress_returns_dataframe():
    """Stress test should return properly structured DataFrame"""
    df = stress_test(100, 100, 1.0, 0.05, 0.20)
    assert isinstance(df, pd.DataFrame)
    required = ['P&L', 'P&L %', 'Stressed Value',
                 'Base Value']
    for col in required:
        assert col in df.columns, f"Missing: {col}"
    print(f"  PASS stress test DataFrame: "
          f"{len(df)} scenarios")


def test_worst_case_is_most_negative():
    """Worst case should have lowest P&L"""
    df  = stress_test(100, 100, 1.0, 0.05, 0.20,
                       include_greeks=False)
    wc  = worst_case_scenario(100, 100, 1.0, 0.05, 0.20)
    min_pnl = df['P&L'].astype(float).min()
    assert_close(float(wc['pnl']), min_pnl, tol=0.01,
                  name='worst case = min P&L')


# ============================================================
# CVA tests
# ============================================================

def test_cva_positive():
    """CVA should always be positive"""
    np.random.seed(42)
    result = compute_cva(100, 100, 1.0, 0.05, 0.20,
                          pd_annual=0.02, recovery_rate=0.40,
                          n_simulations=5000)
    assert result['cva'] > 0, (
        f"CVA {result['cva']:.6f} should be positive")
    print(f"  PASS CVA > 0: {result['cva']:.4f}")


def test_cva_increases_with_pd():
    """Higher PD → higher CVA"""
    np.random.seed(42)
    r1 = compute_cva(100, 100, 1.0, 0.05, 0.20,
                      pd_annual=0.01, n_simulations=5000)
    r2 = compute_cva(100, 100, 1.0, 0.05, 0.20,
                      pd_annual=0.05, n_simulations=5000)
    assert r2['cva'] > r1['cva'], (
        f"Higher PD should give higher CVA: "
        f"{r2['cva']:.4f} > {r1['cva']:.4f}")
    print(f"  PASS CVA increases with PD: "
          f"PD=1%→{r1['cva']:.4f}, PD=5%→{r2['cva']:.4f}")


def test_cva_increases_with_vol():
    """Higher vol → higher CVA (positive Vega of CVA)"""
    np.random.seed(42)
    r1 = compute_cva(100, 100, 1.0, 0.05, 0.10,
                      pd_annual=0.02, n_simulations=5000)
    r2 = compute_cva(100, 100, 1.0, 0.05, 0.40,
                      pd_annual=0.02, n_simulations=5000)
    assert r2['cva'] > r1['cva'], (
        f"Higher vol should give higher CVA: "
        f"{r2['cva']:.4f} > {r1['cva']:.4f}")
    print(f"  PASS CVA increases with vol: "
          f"σ=10%→{r1['cva']:.4f}, σ=40%→{r2['cva']:.4f}")


def test_cva_less_than_rfv():
    """CVA adjustment should be less than risk-free value"""
    np.random.seed(42)
    result = compute_cva(100, 100, 1.0, 0.05, 0.20,
                          pd_annual=0.02, n_simulations=5000)
    assert result['cva'] < result['risk_free_value'], (
        f"CVA {result['cva']:.4f} should be less than "
        f"risk-free value {result['risk_free_value']:.4f}")
    print(f"  PASS CVA < risk-free value: "
          f"{result['cva']:.4f} < "
          f"{result['risk_free_value']:.4f}")


def test_dva_positive():
    """DVA should be positive"""
    np.random.seed(42)
    result = compute_dva(100, 100, 1.0, 0.05, 0.20,
                          own_pd_annual=0.02,
                          n_simulations=5000)
    assert result['dva'] >= 0, (
        f"DVA {result['dva']:.6f} should be non-negative")
    print(f"  PASS DVA >= 0: {result['dva']:.4f}")


def test_cva_with_profile():
    """CVA with profile should return ee_profile DataFrame"""
    np.random.seed(42)
    result = compute_cva(100, 100, 1.0, 0.05, 0.20,
                          pd_annual=0.02, n_simulations=1000,
                          return_profile=True)
    assert 'ee_profile' in result, (
        "return_profile=True should include ee_profile")
    assert isinstance(result['ee_profile'], pd.DataFrame)
    assert len(result['ee_profile']) > 0
    print(f"  PASS CVA profile: "
          f"{len(result['ee_profile'])} time steps")


# ============================================================
# Run all tests
# ============================================================

def run_risk_tests():
    """Run all risk tests and report summary."""
    print("\n" + "=" * 60)
    print("RISK MODULE TESTS")
    print("=" * 60)

    tests = [
        # Greeks
        ("Call delta in [0,1]",            test_call_delta_range),
        ("Put delta in [-1,0]",            test_put_delta_range),
        ("Call+put delta = 1",             test_call_put_delta_sum),
        ("Gamma identical call/put",       test_gamma_identical_call_put),
        ("Vega identical call/put",        test_vega_identical_call_put),
        ("Gamma positive",                 test_gamma_positive),
        ("Theta negative long call",       test_theta_negative_long_call),
        ("Gamma peaks ATM",                test_gamma_peaks_atm),
        ("Analytical vs numerical",        test_analytical_vs_numerical_greeks),
        ("Vega positive",                  test_vega_positive_long_options),
        ("Call rho positive",              test_call_rho_positive),
        ("Put rho negative",               test_put_rho_negative),
        # PnL Attribution
        ("P&L components sum",             test_pnl_components_sum_to_greek_pnl),
        ("Small move residual < 2%",       test_pnl_residual_small_for_small_moves),
        ("Full reval = BS diff",           test_pnl_full_reval_equals_reprice),
        ("Theta in flat market",           test_theta_dominates_flat_market),
        ("P&L report DataFrame",          test_pnl_report_returns_dataframe),
        # VaR/ES
        ("ES > VaR",                       test_var_es_ordering),
        ("99% VaR > 95% VaR",             test_var_confidence_level_ordering),
        ("Parametric VaR normal",          test_parametric_var_normal),
        ("VaR positive",                   test_var_positive),
        ("Kupiec structure",               test_kupiec_backtest_structure),
        ("High corr > low corr VaR",       test_portfolio_var_cholesky_correlation),
        # Stress testing
        ("GFC P&L < 0",                    test_stress_crash_negative_pnl),
        ("Vol spike P&L > 0 long call",    test_stress_vol_spike_positive_long_call),
        ("Stress test DataFrame",         test_stress_returns_dataframe),
        ("Worst case = min P&L",           test_worst_case_is_most_negative),
        # CVA
        ("CVA > 0",                        test_cva_positive),
        ("CVA increases with PD",          test_cva_increases_with_pd),
        ("CVA increases with vol",         test_cva_increases_with_vol),
        ("CVA < risk-free value",          test_cva_less_than_rfv),
        ("DVA >= 0",                       test_dva_positive),
        ("CVA with profile",              test_cva_with_profile),
    ]

    results = []
    for name, fn in tests:
        print(f"\n{name}:")
        results.append(run_test(name, fn))

    passed = sum(results)
    total  = len(results)
    print(f"\n{'=' * 60}")
    print(f"RISK TESTS: {passed}/{total} passed")
    print("=" * 60)
    return passed, total


if __name__ == "__main__":
    run_risk_tests()
