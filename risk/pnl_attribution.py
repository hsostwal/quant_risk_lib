"""
pnl_attribution.py
==================
Daily P&L Attribution: Full Revaluation vs Greek-based.

Every trading day, risk desks decompose P&L into contributions
from each risk factor. This serves two purposes:

1. UNDERSTANDING: What drove today's P&L?
   Delta P&L: directional stock move
   Gamma P&L: convexity benefit/cost
   Vega P&L:  volatility change
   Theta P&L: time decay
   Rho P&L:   rate change
   Residual:  unexplained — triggers investigation

2. REGULATORY (FRTB P&L Attribution Test):
   Compares risk-theoretical P&L (Greek-based) against
   hypothetical P&L (Full Revaluation). FRTB requires
   desks to pass this test continuously to maintain
   Internal Models Approach (IMA) approval. Failure
   forces the desk onto Standardised Approach (SA) —
   which carries higher capital requirements.

Taylor Expansion Framework:
    P&L ≈ Δ*dS + ½Γ*dS² + ν*dσ + Θ*dt + ρ*dr + residual

The residual captures:
- Higher-order terms (third-order delta, cross-Greeks)
- Model limitations
- Missing risk factors
- Corporate actions / fixings
- New trades captured mid-day

Investigation thresholds (rule of thumb):
- |residual| > 5% of full_reval_pnl: investigate
- |residual| > 10% of full_reval_pnl: escalate
"""

import numpy as np
import pandas as pd
from typing import Optional


def pnl_attribution(S_prev: float,
                     S_curr: float,
                     sigma_prev: float,
                     sigma_curr: float,
                     K: float,
                     T_prev: float,
                     T_curr: float,
                     r: float,
                     option_type: str = 'call',
                     include_rho: bool = False,
                     r_curr: Optional[float] = None) -> dict:
    """
    Decompose daily P&L into Greek contributions.

    Uses yesterday's Greeks (start-of-day) to approximate
    the P&L from each market move during the day. This is
    the standard convention — Greeks are computed at the
    start of the day before markets open.

    P&L = Delta*dS + 0.5*Gamma*dS^2
        + Vega*dSigma*100    (converting from pct convention)
        + Theta              (one day passes)
        + Rho*dr*100         (if rate changes, optional)
        + Residual

    Parameters
    ----------
    S_prev, S_curr     : stock price start and end of day
    sigma_prev, sigma  : implied vol start and end of day
    K                  : strike price (fixed)
    T_prev, T_curr     : time to expiry (T decreases by 1/252)
    r                  : risk-free rate (or start of day rate)
    include_rho        : bool — include rate sensitivity
    r_curr             : float — end of day rate (for rho P&L)

    Returns
    -------
    dict with all P&L components and residual
    """
    from quant_risk_lib.pricing.black_scholes import (
        black_scholes_price as bs)
    from quant_risk_lib.risk.greeks import analytical_greeks

    if T_prev <= 0 or T_curr <= 0:
        return None

    # Greeks at START of day — sensitivity entering the day
    greeks = analytical_greeks(S_prev, K, T_prev,
                                r, sigma_prev, option_type)

    # Market moves
    dS     = S_curr - S_prev
    dSigma = sigma_curr - sigma_prev
    dr     = (r_curr - r) if r_curr is not None else 0.0

    # P&L components
    # Delta: linear directional exposure
    delta_pnl = greeks['delta'] * dS

    # Gamma: convexity correction — always positive for long options
    # because option value accelerates with large moves (both ways)
    gamma_pnl = 0.5 * greeks['gamma'] * dS**2

    # Vega: vol sensitivity — multiply by 100 because greeks['vega']
    # is expressed per 1% move, but dSigma is in decimal
    vega_pnl  = greeks['vega'] * dSigma * 100

    # Theta: one calendar day has passed
    # greeks['theta'] is already daily decay — just use directly
    theta_pnl = greeks['theta']

    # Rho (optional — small for short-dated, material for long)
    rho_pnl = greeks['rho'] * dr * 100 if include_rho else 0.0

    greek_pnl = (delta_pnl + gamma_pnl + vega_pnl +
                 theta_pnl + rho_pnl)

    # Full revaluation: reprice completely at new market inputs
    r_end      = r_curr if r_curr is not None else r
    V_prev     = bs(S_prev, K, T_prev, r,     sigma_prev,
                    option_type)
    V_curr     = bs(S_curr, K, T_curr, r_end, sigma_curr,
                    option_type)
    full_reval = V_curr - V_prev

    # Residual: unexplained P&L
    # Small: model working correctly, Taylor approx valid
    # Large: investigate — model issue or large market move
    residual     = full_reval - greek_pnl
    residual_pct = (residual / abs(full_reval) * 100
                    if abs(full_reval) > 1e-10 else 0.0)

    # Flag for investigation
    flag = (abs(residual_pct) > 5.0)

    return {
        'full_reval_pnl': full_reval,
        'delta_pnl'     : delta_pnl,
        'gamma_pnl'     : gamma_pnl,
        'vega_pnl'      : vega_pnl,
        'theta_pnl'     : theta_pnl,
        'rho_pnl'       : rho_pnl,
        'greek_pnl'     : greek_pnl,
        'residual'      : residual,
        'residual_pct'  : residual_pct,
        'investigate'   : flag,
        # Market inputs for reference
        'dS'            : dS,
        'dSigma'        : dSigma,
        'S_curr'        : S_curr,
        'sigma_curr'    : sigma_curr,
    }


def pnl_attribution_report(S_path: list,
                             sigma_path: list,
                             K: float,
                             T_start: float,
                             r: float,
                             option_type: str = 'call',
                             n_days: Optional[int] = None
                             ) -> pd.DataFrame:
    """
    Generate a full daily P&L attribution report.

    Parameters
    ----------
    S_path     : list — daily stock prices (length = n_days+1)
    sigma_path : list — daily implied vols (length = n_days+1)
    K          : float — strike price
    T_start    : float — initial time to expiry in years
    r          : float — risk-free rate
    n_days     : int   — number of days (default: len(S_path)-1)

    Returns
    -------
    DataFrame with columns:
        day, full_reval_pnl, delta_pnl, gamma_pnl, vega_pnl,
        theta_pnl, greek_pnl, residual, residual_pct, investigate
        cumulative P&L columns, S_curr, sigma_curr
    """
    if n_days is None:
        n_days = len(S_path) - 1

    records = []
    for i in range(1, min(n_days + 1, len(S_path))):
        T_prev = T_start - (i-1) / 252
        T_curr = T_start - i / 252
        if T_curr <= 0:
            break

        result = pnl_attribution(
            S_path[i-1], S_path[i],
            sigma_path[i-1], sigma_path[i],
            K, T_prev, T_curr, r, option_type)

        if result:
            result['day'] = i
            records.append(result)

    df = pd.DataFrame(records)
    if df.empty:
        return df

    # Add cumulative columns
    for col in ['full_reval_pnl', 'delta_pnl', 'gamma_pnl',
                 'vega_pnl', 'theta_pnl', 'greek_pnl',
                 'residual']:
        df[f'cum_{col}'] = df[col].cumsum()

    # Summary statistics
    df['gamma_theta_ratio'] = (
        df['gamma_pnl'].abs() /
        df['theta_pnl'].abs().replace(0, np.nan))

    return df


def simulate_market_paths(S0: float = 100.0,
                            sigma0: float = 0.20,
                            mu: float = 0.0002,
                            sigma_vol: float = 0.02,
                            n_days: int = 30,
                            seed: int = 42) -> tuple:
    """
    Simulate realistic daily market paths for PnL attribution.

    Stock: GBM with daily volatility sigma0/sqrt(252)
    Vol: mean-reverting process around sigma0
         (simplified Ornstein-Uhlenbeck)

    Used for generating realistic attribution reports
    in examples and tests.

    Returns
    -------
    S_path    : list — daily stock prices
    sigma_path: list — daily implied vols
    """
    np.random.seed(seed)
    S_path     = [S0]
    sigma_path = [sigma0]

    for _ in range(n_days):
        # Stock GBM step
        dS = S_path[-1] * (
            mu + sigma0 / np.sqrt(252) *
            np.random.standard_normal())
        S_path.append(S_path[-1] + dS)

        # Vol mean-reverting step
        kappa    = 0.1    # mean reversion speed
        dSigma   = (kappa * (sigma0 - sigma_path[-1]) +
                    sigma_vol / np.sqrt(252) *
                    np.random.standard_normal())
        new_sigma = max(sigma_path[-1] + dSigma, 0.05)
        sigma_path.append(new_sigma)

    return S_path, sigma_path
