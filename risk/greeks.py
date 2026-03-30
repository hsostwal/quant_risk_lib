"""
greeks.py
=========
Greeks computation for European options.

Analytical (Black-Scholes closed form):
    Exact formulas derived from BS model.
    Fast. Valid only for vanilla European options.

Numerical (Bump and Reprice / Finite Differences):
    Approximate. Works for ANY instrument regardless
    of complexity — standard method for exotics.
    Central differencing: O(h^2) accuracy vs O(h)
    for one-sided.

AAD (Adjoint Algorithmic Differentiation):
    Modern technique: computes ALL Greeks simultaneously
    in ~2 pricings regardless of number of risk factors.
    Used in production at Tier-1 banks for XVA and large
    portfolios. Analogous to backpropagation in ML.
    Not implemented here but explained for reference.

Greek Definitions:
------------------
Delta  (Δ): dV/dS     — sensitivity to underlying price
Gamma  (Γ): d²V/dS²   — sensitivity of Delta to price
Vega   (ν): dV/dσ     — sensitivity to implied volatility
Theta  (Θ): dV/dt     — time decay (daily)
Rho    (ρ): dV/dr     — sensitivity to interest rates
Vanna     : dΔ/dσ     — cross-sensitivity Delta/vol
Volga/Vomma: dν/dσ    — sensitivity of Vega to vol

Conventions used here:
- Vega expressed per 1% vol move (÷100)
- Theta expressed as daily decay (÷252)
- Rho expressed per 1% rate move (÷100)
"""

import numpy as np
from scipy.stats import norm
import pandas as pd
from typing import Union


def analytical_greeks(S: float,
                       K: float,
                       T: float,
                       r: float,
                       sigma: float,
                       option_type: str = 'call') -> dict:
    """
    Compute all first and second-order Greeks analytically.

    Parameters
    ----------
    S           : float — current stock price
    K           : float — strike price
    T           : float — time to expiry in years
    r           : float — risk-free rate
    sigma       : float — implied volatility
    option_type : str   — 'call' or 'put'

    Returns
    -------
    dict with: delta, gamma, vega, theta, rho, vanna, volga

    Notes on Gamma and Vega:
    ------------------------
    Gamma is IDENTICAL for calls and puts with same S,K,T,r,σ.
    Proof: from put-call parity C - P = S - Ke^(-rT),
    differentiating twice w.r.t. S gives same Gamma.

    Vega is also identical for calls and puts — same argument.

    Gamma-Theta trade-off (fundamental options relationship):
    Long options: Long Gamma (profit from large moves)
                  + Short Theta (bleed time value daily)
    Short options: Short Gamma (hurt by large moves)
                   + Long Theta (collect time premium daily)
    """
    if T <= 0 or sigma <= 0:
        # At/past expiry: only intrinsic value, no Greeks
        intrinsic = (max(S - K, 0) if option_type == 'call'
                     else max(K - S, 0))
        return {g: 0.0 for g in
                ['delta','gamma','vega','theta','rho',
                 'vanna','volga']}

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / \
         (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    # Standard normal PDF and CDF values
    n_d1  = norm.pdf(d1)
    n_d2  = norm.pdf(d2)
    N_d1  = norm.cdf(d1)
    N_d2  = norm.cdf(d2)
    N_md1 = norm.cdf(-d1)
    N_md2 = norm.cdf(-d2)

    # --- First-order Greeks ---

    # Gamma: identical for calls and puts
    # Peaks ATM, approaches zero deep ITM/OTM
    gamma = n_d1 / (S * sigma * np.sqrt(T))

    # Vega per 1% vol move: identical for calls and puts
    # Peaks ATM, highest for longer-dated options
    vega = S * n_d1 * np.sqrt(T) / 100

    if option_type == 'call':
        delta = N_d1
        # Theta: two components
        # (1) vol decay term: time reduces optionality
        # (2) rate term: discounting effect on strike
        theta = (-(S * n_d1 * sigma) / (2 * np.sqrt(T)) -
                  r * K * np.exp(-r * T) * N_d2) / 252
        # Per 1% rate move
        rho   = K * T * np.exp(-r * T) * N_d2 / 100

    else:  # put
        delta = N_d1 - 1    # equivalent to -N(-d1)
        theta = (-(S * n_d1 * sigma) / (2 * np.sqrt(T)) +
                  r * K * np.exp(-r * T) * N_md2) / 252
        rho   = -K * T * np.exp(-r * T) * N_md2 / 100

    # --- Second-order / Cross Greeks ---

    # Vanna: dDelta/dSigma = dVega/dS
    # Measures how Delta changes as vol moves — critical for
    # FX barrier options and structured product hedging
    vanna = -n_d1 * d2 / sigma

    # Volga (Vomma): dVega/dSigma
    # Measures curvature of option value w.r.t. vol.
    # Analogous to Gamma but for volatility risk.
    # Positive for long options — benefit from vol-of-vol
    volga = vega * d1 * d2 / sigma  # already per 1% move

    return {
        'delta': delta,
        'gamma': gamma,
        'vega' : vega,
        'theta': theta,
        'rho'  : rho,
        'vanna': vanna,
        'volga': volga,
    }


def numerical_greeks(S: float,
                      K: float,
                      T: float,
                      r: float,
                      sigma: float,
                      option_type: str = 'call',
                      bump_pct: float = 0.01) -> dict:
    """
    Compute Greeks numerically using central finite differences.

    Central differencing formula:
        f'(x) ≈ (f(x+h) - f(x-h)) / (2h)

    More accurate than one-sided: truncation error O(h²) vs O(h).

    Bump-and-reprice is the industry method for exotic options
    where analytical formulas don't exist. The trade-off:
    2 pricings per Greek (10 total for 5 Greeks) vs 1 for
    analytical. AAD solves this at scale.

    Parameters
    ----------
    bump_pct : float — fractional bump size (default 1%)
                       Too large: approximation error
                       Too small: numerical precision issues

    Returns
    -------
    dict with: delta, gamma, vega, theta, rho
    """
    from quant_risk_lib.pricing.black_scholes import (
        black_scholes_price as bs)

    def price(S_, sigma_, r_, T_):
        return bs(S_, K, T_, r_, sigma_, option_type)

    # Delta — bump stock price
    dS    = S * bump_pct
    delta = (price(S+dS, sigma, r, T) -
             price(S-dS, sigma, r, T)) / (2 * dS)

    # Gamma — second derivative of price w.r.t. S
    # Three-point central formula: (f(x+h) - 2f(x) + f(x-h))/h^2
    gamma = (price(S+dS, sigma, r, T) -
             2 * price(S, sigma, r, T) +
             price(S-dS, sigma, r, T)) / (dS**2)

    # Vega per 1% vol move
    dSigma = 0.01
    vega   = (price(S, sigma+dSigma, r, T) -
              price(S, sigma-dSigma, r, T)) / (2 * dSigma) / 100

    # Theta — 1-day time decay
    # price(T-dT) - price(T) is already the 1-day decay
    dT = 1 / 252
    if T - dT > 0:
        theta = (price(S, sigma, r, T-dT) -
                 price(S, sigma, r, T))
    else:
        theta = 0.0

    # Rho per 1% rate move
    dR  = 0.0001
    rho = (price(S, sigma, r+dR, T) -
           price(S, sigma, r-dR, T)) / (2 * dR) / 100

    return {
        'delta': delta,
        'gamma': gamma,
        'vega' : vega,
        'theta': theta,
        'rho'  : rho,
    }


def greeks_profile(K: float,
                    T: float,
                    r: float,
                    sigma: float,
                    option_type: str = 'call',
                    spot_range: tuple = (60, 140),
                    n_points: int = 100) -> pd.DataFrame:
    """
    Compute Greek profiles across a range of spot prices.

    Useful for visualising how Greeks evolve as the underlying
    moves — Delta profile shows moneyness, Gamma shows
    rehedging cost, Theta shows time decay distribution.

    Parameters
    ----------
    spot_range : tuple — (min_spot, max_spot)
    n_points   : int   — number of spot prices

    Returns
    -------
    DataFrame indexed by spot price with Greek columns
    """
    spots   = np.linspace(spot_range[0], spot_range[1],
                           n_points)
    records = []
    for s in spots:
        g = analytical_greeks(s, K, T, r, sigma, option_type)
        g['spot'] = s
        records.append(g)
    df = pd.DataFrame(records).set_index('spot')
    return df


def compare_greeks(S: float,
                    K: float,
                    T: float,
                    r: float,
                    sigma: float,
                    option_type: str = 'call') -> pd.DataFrame:
    """
    Side-by-side comparison of analytical vs numerical Greeks.

    Used for:
    1. Validating numerical implementation against known truth
    2. Demonstrating that bump-and-reprice works for any model
    3. Interview demonstration of dual-method validation

    Returns
    -------
    DataFrame with analytical, numerical, and difference columns
    """
    ag = analytical_greeks(S, K, T, r, sigma, option_type)
    ng = numerical_greeks(S, K, T, r, sigma, option_type)

    common = [k for k in ag if k in ng]
    rows   = []
    for greek in common:
        rows.append({
            'Greek'     : greek,
            'Analytical': ag[greek],
            'Numerical' : ng[greek],
            'Difference': abs(ag[greek] - ng[greek]),
            'Rel Error %': (abs(ag[greek] - ng[greek]) /
                            abs(ag[greek]) * 100
                            if ag[greek] != 0 else 0),
        })
    return pd.DataFrame(rows).set_index('Greek')
