"""
black_scholes.py
================
Black-Scholes analytical pricing for European options.

Covers:
- European call and put pricing
- Implied volatility extraction (Brent root-finding)
- Put-call parity verification
- Vectorised pricing across spot/strike/vol grids

Black-Scholes assumptions:
- Log-normally distributed returns (constant vol)
- No dividends
- Continuous trading, no transaction costs
- Constant risk-free rate
- European exercise only

These assumptions are violated in practice — the volatility
surface (smile/skew) is direct evidence. Black-Scholes remains
the industry pricing benchmark because it provides a consistent
language for quoting options via implied volatility.
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def black_scholes_price(S, K, T, r, sigma,
                         option_type: str = 'call') -> float:
    """
    Analytical Black-Scholes price for a European option.

    Parameters
    ----------
    S           : float or array — current stock price
    K           : float         — strike price
    T           : float         — time to expiry in years
    r           : float         — continuously compounded risk-free rate
    sigma       : float         — annualised implied volatility
    option_type : str           — 'call' or 'put'

    Returns
    -------
    float — option price

    Formula
    -------
    d1 = [ln(S/K) + (r + 0.5*sigma^2)*T] / (sigma*sqrt(T))
    d2 = d1 - sigma*sqrt(T)
    Call = S*N(d1) - K*e^(-rT)*N(d2)
    Put  = K*e^(-rT)*N(-d2) - S*N(-d1)

    Notes
    -----
    Vectorised — S can be a numpy array for grid pricing.
    Guard against T<=0 returns intrinsic value (no time value).
    """
    S     = np.asarray(S, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    # At or past expiry: return intrinsic value only
    if np.isscalar(T) and T <= 0:
        if option_type == 'call':
            return np.maximum(S - K, 0.0)
        else:
            return np.maximum(K - S, 0.0)

    # Guard against zero vol (degenerate case)
    sigma = np.maximum(sigma, 1e-8)

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / \
         (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == 'call':
        price = (S * norm.cdf(d1) -
                 K * np.exp(-r * T) * norm.cdf(d2))
    elif option_type == 'put':
        price = (K * np.exp(-r * T) * norm.cdf(-d2) -
                 S * norm.cdf(-d1))
    else:
        raise ValueError(
            f"option_type must be 'call' or 'put', got '{option_type}'")

    return float(price) if price.ndim == 0 else price


def implied_volatility(market_price: float,
                        S: float,
                        K: float,
                        T: float,
                        r: float,
                        option_type: str = 'call',
                        tol: float = 1e-6,
                        max_iter: int = 1000) -> float:
    """
    Extract implied volatility from a market option price.

    Uses Brent's root-finding method to solve:
        BS_price(sigma) - market_price = 0

    Why Brent over Newton-Raphson?
    --------------------------------
    Newton-Raphson uses the derivative (Vega) to iterate.
    For deep ITM/OTM options, Vega approaches zero — causing
    Newton-Raphson to diverge or produce negative vol guesses.
    Brent's method brackets the root and is guaranteed to
    converge within [vol_min, vol_max] at the cost of a few
    extra function evaluations. More robust for production use.

    Parameters
    ----------
    market_price : float — observed market price of the option
    S            : float — current stock price
    K            : float — strike price
    T            : float — time to expiry in years
    r            : float — risk-free rate
    option_type  : str   — 'call' or 'put'
    tol          : float — convergence tolerance (default 1e-6)
    max_iter     : int   — maximum iterations

    Returns
    -------
    float — implied volatility, or np.nan if no solution found

    Notes
    -----
    Returns np.nan for:
    - Deep ITM/OTM options with no vol in [0.1%, 500%]
    - Options below intrinsic value (arbitrage violation)
    - Options at expiry (T <= 0)
    """
    if T <= 0:
        return np.nan

    # Check intrinsic value floor
    intrinsic = (max(S - K, 0) if option_type == 'call'
                 else max(K - S, 0))
    if market_price < intrinsic - tol:
        return np.nan   # Price below intrinsic — arbitrage

    def objective(sigma: float) -> float:
        return (black_scholes_price(S, K, T, r, sigma,
                                     option_type) -
                market_price)

    try:
        iv = brentq(objective,
                    a=1e-4,    # 0.01% vol lower bound
                    b=5.0,     # 500% vol upper bound
                    xtol=tol,
                    maxiter=max_iter)
        return iv
    except ValueError:
        # brentq raises ValueError if f(a) and f(b) same sign
        # (no root in bracket) — return nan gracefully
        return np.nan


def implied_volatility_surface(option_chain: 'pd.DataFrame',
                                 S: float,
                                 T_values: list,
                                 r: float) -> 'pd.DataFrame':
    """
    Build an implied volatility surface from an option chain.

    Parameters
    ----------
    option_chain : DataFrame with columns:
                   ['strike', 'expiry', 'call_price', 'put_price']
    S            : float — current stock price
    T_values     : list  — time to expiry in years for each expiry
    r            : float — risk-free rate

    Returns
    -------
    DataFrame — implied vols indexed by (expiry, strike)

    Notes
    -----
    Uses OTM options for each strike (liquid instruments):
    - Below spot: use put implied vol
    - Above spot:  use call implied vol
    - At spot:     average of call and put (put-call parity)

    The surface must satisfy no-arbitrage constraints:
    - Calendar spread: IV non-decreasing in T for same K
    - Butterfly:       IV convex across K for same T
    - Put-call parity: call and put IV equal at same K,T
    """
    import pandas as pd

    records = []
    for (K, T), group in option_chain.groupby(['strike',
                                                 'expiry']):
        row = group.iloc[0]
        # Use OTM option for cleaner implied vol extraction
        if K < S:
            iv = implied_volatility(row['put_price'],
                                     S, K, T, r, 'put')
            option_used = 'put'
        elif K > S:
            iv = implied_volatility(row['call_price'],
                                     S, K, T, r, 'call')
            option_used = 'call'
        else:
            iv_call = implied_volatility(row['call_price'],
                                          S, K, T, r, 'call')
            iv_put  = implied_volatility(row['put_price'],
                                          S, K, T, r, 'put')
            iv           = (iv_call + iv_put) / 2
            option_used  = 'atm_average'

        records.append({
            'strike'     : K,
            'expiry_T'   : T,
            'implied_vol': iv,
            'option_used': option_used,
        })

    return pd.DataFrame(records)


def put_call_parity_check(call_price: float,
                           put_price: float,
                           S: float,
                           K: float,
                           T: float,
                           r: float,
                           tol: float = 0.01) -> dict:
    """
    Verify put-call parity: C - P = S - K*exp(-rT)

    Put-call parity must hold for European options —
    any violation represents an arbitrage opportunity.
    In practice small violations occur due to:
    - Bid-ask spreads
    - Discrete dividend adjustments
    - Early exercise premium (American options)
    - Market microstructure

    Parameters
    ----------
    tol : float — tolerance for pass/fail (default 1 cent)

    Returns
    -------
    dict with keys: lhs, rhs, difference, passes
    """
    lhs  = call_price - put_price
    rhs  = S - K * np.exp(-r * T)
    diff = abs(lhs - rhs)

    return {
        'lhs'       : round(lhs, 6),
        'rhs'       : round(rhs, 6),
        'difference': round(diff, 6),
        'passes'    : diff < tol,
    }
