"""
monte_carlo.py
==============
Monte Carlo simulation for derivatives pricing.

Covers:
- Geometric Brownian Motion path simulation
- European option pricing with convergence diagnostics
- Asian option pricing (arithmetic average, path-dependent)
- Barrier option pricing (down-and-out, knock-out)
- Variance reduction: antithetic variates

Why Monte Carlo?
----------------
For non-linear, path-dependent payoffs, analytical solutions
either don't exist or are intractable. Monte Carlo simulates
the full distribution of outcomes and averages the payoff —
converging to the true expected value by the Law of Large Numbers.

The critical insight (Jensen's Inequality):
    E[f(X)] ≠ f(E[X]) for non-linear f
Using mean parameters directly gives wrong answers for convex
payoffs like options. Monte Carlo respects the full distribution.

Convergence: error ∝ 1/√N — doubling simulations halves error.
Variance reduction techniques (antithetic variates) improve
convergence without increasing N.
"""

import numpy as np
from scipy.stats import norm


def simulate_gbm(S0: float,
                  mu: float,
                  sigma: float,
                  T: float,
                  dt: float,
                  n_simulations: int,
                  antithetic: bool = False) -> tuple:
    """
    Simulate stock price paths using Geometric Brownian Motion.

    Discrete-time GBM formula:
        S(t+dt) = S(t) * exp((mu - 0.5*sigma^2)*dt
                              + sigma*sqrt(dt)*Z)

    The -0.5*sigma^2 term (Ito correction):
    ------------------------------------------
    Arises from Ito's Lemma applied to f(S) = ln(S).
    The second derivative d^2f/dS^2 = -1/S^2 produces
    a correction term: 0.5 * (-1/S^2) * sigma^2 * S^2 * dt
                     = -0.5 * sigma^2 * dt
    Without it, E[S_T] > S_0 * exp(mu*T) due to Jensen's
    Inequality on the convex exponential function.

    Risk-neutral pricing: pass r as mu (not real-world drift).
    Option prices are independent of real-world drift because
    options can be perfectly replicated by delta hedging.

    Parameters
    ----------
    S0           : float — initial stock price
    mu           : float — drift (use r for risk-neutral pricing)
    sigma        : float — annualised volatility
    T            : float — time horizon in years
    dt           : float — time step (1/252 for daily)
    n_simulations: int   — number of paths
    antithetic   : bool  — use antithetic variates for variance
                           reduction (doubles effective paths)

    Returns
    -------
    paths     : ndarray (n_steps+1, n_simulations)
    time_grid : ndarray (n_steps+1,)
    """
    n_steps = int(T / dt)
    paths   = np.zeros((n_steps + 1, n_simulations))
    paths[0] = S0

    if antithetic:
        # Antithetic variates: for each Z, also simulate -Z
        # E[f(Z) + f(-Z)] / 2 has lower variance than E[f(Z)]
        # because f(Z) and f(-Z) are negatively correlated
        half       = n_simulations // 2
        Z_half     = np.random.standard_normal((n_steps, half))
        Z          = np.concatenate([Z_half, -Z_half], axis=1)
    else:
        Z = np.random.standard_normal((n_steps, n_simulations))

    for t in range(1, n_steps + 1):
        paths[t] = paths[t-1] * np.exp(
            (mu - 0.5 * sigma**2) * dt +
            sigma * np.sqrt(dt) * Z[t-1]
        )

    time_grid = np.linspace(0, T, n_steps + 1)
    return paths, time_grid


def mc_european_option(S0: float,
                        K: float,
                        T: float,
                        r: float,
                        sigma: float,
                        option_type: str = 'call',
                        n_simulations: int = 100_000,
                        antithetic: bool = True) -> dict:
    """
    Price a European option using Monte Carlo simulation.

    For European options only the terminal price matters —
    no need to simulate intermediate steps. More efficient
    than simulating full paths.

    Verification: results should match Black-Scholes exactly
    as N → ∞. Always verify MC against analytical solutions
    where they exist before trusting exotic pricing.

    Parameters
    ----------
    antithetic : bool — use antithetic variates (recommended)

    Returns
    -------
    dict with keys:
        price       : float — MC option price
        std_error   : float — standard error of estimate
        ci_lower    : float — 95% confidence interval lower
        ci_upper    : float — 95% confidence interval upper
        n_sims      : int   — number of simulations used
    """
    if antithetic:
        half   = n_simulations // 2
        Z_half = np.random.standard_normal(half)
        Z      = np.concatenate([Z_half, -Z_half])
    else:
        Z = np.random.standard_normal(n_simulations)

    # Terminal stock prices under risk-neutral measure
    S_T = S0 * np.exp(
        (r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z
    )

    if option_type == 'call':
        payoffs = np.maximum(S_T - K, 0.0)
    elif option_type == 'put':
        payoffs = np.maximum(K - S_T, 0.0)
    else:
        raise ValueError(
            f"option_type must be 'call' or 'put', "
            f"got '{option_type}'")

    discount  = np.exp(-r * T)
    price     = discount * np.mean(payoffs)
    std_error = discount * np.std(payoffs) / np.sqrt(len(payoffs))

    return {
        'price'    : price,
        'std_error': std_error,
        'ci_lower' : price - 1.96 * std_error,
        'ci_upper' : price + 1.96 * std_error,
        'n_sims'   : n_simulations,
    }


def mc_asian_option(S0: float,
                     K: float,
                     T: float,
                     r: float,
                     sigma: float,
                     n_simulations: int = 100_000,
                     n_steps: int = 252,
                     antithetic: bool = True) -> dict:
    """
    Price an Asian call option with arithmetic average payoff.
    Payoff = max(mean(S_t) - K, 0)

    Path-dependent: must simulate full paths because the payoff
    depends on the entire price history, not just terminal value.

    Why Asian < European?
    ---------------------
    Averaging compresses the distribution — the arithmetic
    average has lower variance than S_T alone. By Jensen's
    Inequality for a convex payoff: E[max(avg(S)-K, 0)] <
    E[max(S_T-K, 0)]. Less variance → lower expected payoff
    for a convex instrument.

    Returns
    -------
    dict with price, std_error, ci_lower, ci_upper,
         discount_vs_european (ratio)
    """
    from quant_risk_lib.pricing.black_scholes import (
        black_scholes_price)

    dt = T / n_steps
    paths, _ = simulate_gbm(S0, r, sigma, T, dt,
                              n_simulations, antithetic)

    # Average future prices only (exclude S0 at index 0)
    avg_prices = np.mean(paths[1:], axis=0)
    payoffs    = np.maximum(avg_prices - K, 0.0)

    discount  = np.exp(-r * T)
    price     = discount * np.mean(payoffs)
    std_error = discount * np.std(payoffs) / np.sqrt(n_simulations)
    euro      = black_scholes_price(S0, K, T, r, sigma, 'call')

    return {
        'price'               : price,
        'std_error'           : std_error,
        'ci_lower'            : price - 1.96 * std_error,
        'ci_upper'            : price + 1.96 * std_error,
        'european_call'       : euro,
        'discount_vs_european': (1 - price / euro) if euro > 0
                                 else np.nan,
    }


def mc_barrier_option(S0: float,
                       K: float,
                       B: float,
                       T: float,
                       r: float,
                       sigma: float,
                       barrier_type: str = 'down-and-out',
                       n_simulations: int = 100_000,
                       n_steps: int = 252) -> dict:
    """
    Price a barrier option using Monte Carlo.

    Supported barrier types:
    - 'down-and-out': knocked out if S falls to B (B < S0)
    - 'up-and-out':   knocked out if S rises to B (B > S0)
    - 'down-and-in':  activates if S falls to B
    - 'up-and-in':    activates if S rises to B

    In/Out parity: knock-out + knock-in = vanilla European
    (same strike, same expiry, same barrier)

    The barrier discount is non-linear in barrier level.
    As B approaches K, the marginal cost per additional
    knockout increases — because we eliminate progressively
    higher-value paths. This convexity in the barrier level
    is a key risk management insight.

    Note on monitoring frequency:
    Continuous monitoring (every dt) slightly overestimates
    knockout probability vs daily-monitored barriers.
    Brownian bridge correction can improve accuracy but
    is omitted here for clarity.

    Returns
    -------
    dict with price, knockout_probability, european_price,
         discount_vs_european
    """
    from quant_risk_lib.pricing.black_scholes import (
        black_scholes_price)

    dt = T / n_steps
    paths, _ = simulate_gbm(S0, r, sigma, T, dt, n_simulations)

    # Determine which paths triggered the barrier
    if barrier_type == 'down-and-out':
        triggered = np.min(paths, axis=0) <= B
    elif barrier_type == 'up-and-out':
        triggered = np.max(paths, axis=0) >= B
    elif barrier_type == 'down-and-in':
        triggered = np.min(paths, axis=0) <= B
    elif barrier_type == 'up-and-in':
        triggered = np.max(paths, axis=0) >= B
    else:
        raise ValueError(
            f"barrier_type '{barrier_type}' not recognised. "
            f"Use: down-and-out, up-and-out, "
            f"down-and-in, up-and-in")

    terminal_payoffs = np.maximum(paths[-1] - K, 0.0)

    if 'out' in barrier_type:
        # Knocked out: payoff = 0 if triggered
        payoffs = terminal_payoffs * (~triggered)
        barrier_prob = np.mean(triggered)
    else:
        # Knocked in: payoff only if triggered
        payoffs = terminal_payoffs * triggered
        barrier_prob = np.mean(triggered)

    price = np.exp(-r * T) * np.mean(payoffs)
    euro  = black_scholes_price(S0, K, T, r, sigma, 'call')

    return {
        'price'               : price,
        'barrier_probability' : barrier_prob,
        'european_price'      : euro,
        'discount_vs_european': (1 - price / euro) if euro > 0
                                 else np.nan,
        'barrier_type'        : barrier_type,
        'barrier_level'       : B,
    }


def mc_convergence(S0: float,
                    K: float,
                    T: float,
                    r: float,
                    sigma: float,
                    option_type: str = 'call',
                    n_min: int = 100,
                    n_max: int = 100_000,
                    n_points: int = 40) -> dict:
    """
    Demonstrate Monte Carlo convergence to Black-Scholes price.

    Shows error ∝ 1/√N empirically.
    Useful for validating implementation and explaining
    the trade-off between accuracy and computational cost.

    Returns
    -------
    dict with n_sims, mc_prices, bs_price, errors
    """
    from quant_risk_lib.pricing.black_scholes import (
        black_scholes_price)

    ns        = np.logspace(np.log10(n_min),
                             np.log10(n_max),
                             n_points).astype(int)
    prices    = []
    bs_price  = black_scholes_price(S0, K, T, r, sigma,
                                     option_type)

    for n in ns:
        result = mc_european_option(
            S0, K, T, r, sigma, option_type, n,
            antithetic=False)
        prices.append(result['price'])

    prices = np.array(prices)
    errors = np.abs(prices - bs_price)

    return {
        'n_sims'  : ns,
        'mc_prices': prices,
        'bs_price' : bs_price,
        'errors'   : errors,
    }
