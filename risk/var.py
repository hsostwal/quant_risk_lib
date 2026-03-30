"""
var.py
======
Value at Risk (VaR) and Expected Shortfall (ES) computation.

Three methods:
1. Historical VaR     — non-parametric, no distribution assumption
2. Parametric VaR     — assumes normal distribution (fast)
3. Monte Carlo VaR    — simulation-based, most flexible

Why FRTB moved from 99% VaR to 97.5% ES:
------------------------------------------
1. ES captures tail severity: VaR only gives the threshold,
   ES averages all losses beyond it.
2. Sub-additivity: ES(A+B) ≤ ES(A) + ES(B), ensuring
   diversification always reduces capital. VaR can violate this.
3. 97.5% ES ≈ 99% VaR for normal distributions — capital
   levels remain broadly comparable.
4. ES produces more stable estimates — averages tail rather
   than depending on a single percentile point.
5. Better fat-tail capture: VaR ignores losses beyond the
   confidence threshold entirely.

Kupiec Backtest (Proportion of Failures):
------------------------------------------
Tests whether the observed breach rate is statistically
consistent with the model's confidence level.
At 99% VaR: expect ~2-3 breaches per year (250 trading days).
LR test statistic follows chi-squared(1).
p-value > 0.05: model passes (fail to reject null).

Basel traffic light system:
- Green (0-4 breaches over 250 days): model accepted
- Yellow (5-9): increased scrutiny
- Red (10+): model rejected, capital add-on applied
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm


def historical_var(returns: np.ndarray,
                    confidence_level: float = 0.99,
                    window: int = None) -> float:
    """
    Historical (non-parametric) VaR.

    Sorts observed returns and takes the percentile cutoff.
    No distributional assumption — uses actual data.

    Advantage over parametric: correctly handles fat tails,
    skewness, and non-normality naturally present in returns.

    Disadvantage: limited by historical window — cannot
    simulate scenarios not yet observed.

    Parameters
    ----------
    returns          : array — daily portfolio/asset returns
    confidence_level : float — e.g. 0.99 for 99% VaR
    window           : int   — rolling window (None = all data)

    Returns
    -------
    float — VaR as a positive number (loss magnitude)
    """
    returns = np.asarray(returns)
    if window is not None:
        returns = returns[-window:]
    return float(-np.percentile(returns,
                                  (1 - confidence_level) * 100))


def parametric_var(returns: np.ndarray,
                    confidence_level: float = 0.99) -> float:
    """
    Parametric (Variance-Covariance) VaR.

    Assumes returns are normally distributed.
    Uses sample mean and standard deviation.

    Formula: VaR = -(mu + z * sigma)
    where z = norm.ppf(1 - confidence_level)
    For 99%: z = -2.326
    For 97.5%: z = -1.960

    Advantage: fast, analytically clean.
    Disadvantage: underestimates risk when returns have
    fat tails or skewness (which they almost always do).
    The 2008 crisis demonstrated this catastrophically —
    many banks used parametric VaR and severely
    underestimated tail risk.

    Returns
    -------
    float — VaR as a positive number
    """
    returns = np.asarray(returns)
    mu      = returns.mean()
    sigma   = returns.std()
    z_score = norm.ppf(1 - confidence_level)
    return float(-(mu + z_score * sigma))


def monte_carlo_var(returns: np.ndarray,
                     confidence_level: float = 0.99,
                     n_simulations: int = 100_000) -> float:
    """
    Monte Carlo VaR.

    Fits normal distribution to historical returns,
    then simulates n_simulations future returns.
    Takes the (1-confidence_level) percentile.

    More flexible than parametric: can extend to
    fat-tailed distributions (t-distribution, skewed normal)
    or correlated multi-asset scenarios.

    Returns
    -------
    float — VaR as a positive number
    """
    returns = np.asarray(returns)
    mu      = returns.mean()
    sigma   = returns.std()
    simulated = np.random.normal(mu, sigma, n_simulations)
    return float(-np.percentile(simulated,
                                  (1 - confidence_level) * 100))


def expected_shortfall(returns: np.ndarray,
                        confidence_level: float = 0.975) -> float:
    """
    Expected Shortfall (CVaR / Conditional VaR).

    ES = E[loss | loss > VaR]
    The average of all losses beyond the VaR threshold.

    Default confidence level is 97.5% — the FRTB standard.
    Note: 97.5% ES ≈ 99% VaR for normal distributions,
    making the transition capital-neutral for most desks.

    Sub-additivity (key property):
        ES(A+B) ≤ ES(A) + ES(B)
    This means diversification always reduces ES — a
    coherent risk measure property that VaR lacks.

    Parameters
    ----------
    confidence_level : float — default 0.975 (FRTB standard)

    Returns
    -------
    float — ES as a positive number
    """
    returns    = np.asarray(returns)
    var        = historical_var(returns, confidence_level)
    tail_losses = -returns[returns < -var]
    if len(tail_losses) == 0:
        return var  # No losses beyond VaR — return VaR as floor
    return float(tail_losses.mean())


def kupiec_backtest(returns: np.ndarray,
                     confidence_level: float = 0.99) -> dict:
    """
    Kupiec Proportion of Failures (POF) backtest.

    Tests H0: observed breach rate = expected breach rate (1-CL)
    Uses likelihood ratio test: LR ~ chi-squared(1) under H0.

    Breach: actual loss exceeds VaR estimate.
    At 99% VaR with 250 days: expect ~2-3 breaches per year.

    Basel traffic light:
    - p > 0.05: Green — model accepted
    - 0.01 < p ≤ 0.05: Yellow — increased scrutiny
    - p ≤ 0.01: Red — model rejected, capital add-on

    Returns
    -------
    dict with: var, n_breaches, expected_breaches,
               breach_rate, lr_statistic, p_value,
               result (Green/Yellow/Red), passes
    """
    returns  = np.asarray(returns)
    var      = historical_var(returns, confidence_level)
    n        = len(returns)
    p        = 1 - confidence_level      # expected breach rate
    breaches = int((returns < -var).sum())
    p_hat    = breaches / n             # actual breach rate

    if breaches == 0 or breaches == n:
        # Edge case: can't compute LR with 0 or n breaches
        return {
            'var'              : var,
            'n_breaches'       : breaches,
            'expected_breaches': int(n * p),
            'breach_rate'      : p_hat,
            'lr_statistic'     : None,
            'p_value'          : None,
            'result'           : 'Inconclusive',
            'passes'           : None,
        }

    # Likelihood ratio statistic
    lr = -2 * (
        np.log((1-p)**(n-breaches) * p**breaches) -
        np.log((1-p_hat)**(n-breaches) * p_hat**breaches)
    )
    p_value = 1 - stats.chi2.cdf(lr, df=1)

    # Basel traffic light classification
    if p_value > 0.05:
        result = 'Green'
    elif p_value > 0.01:
        result = 'Yellow'
    else:
        result = 'Red'

    return {
        'var'              : var,
        'n_breaches'       : breaches,
        'expected_breaches': int(n * p),
        'breach_rate'      : p_hat,
        'lr_statistic'     : lr,
        'p_value'          : p_value,
        'result'           : result,
        'passes'           : p_value > 0.05,
    }


def portfolio_var_es(S0_vector: np.ndarray,
                      weights: np.ndarray,
                      mu_vector: np.ndarray,
                      sigma_vector: np.ndarray,
                      corr_matrix: np.ndarray,
                      confidence_level: float = 0.99,
                      n_simulations: int = 100_000,
                      T: float = 1/252) -> dict:
    """
    Monte Carlo VaR and ES for a correlated multi-asset portfolio.

    Uses Cholesky decomposition to model correlations.

    Cholesky: given correlation matrix C, find lower triangular
    L such that L @ L.T = C. Then for Z ~ N(0,I):
        LZ ~ N(0,C)
    This produces correlated normals with desired structure.

    Proof of correctness:
        Cov(LZ) = L @ Cov(Z) @ L.T = L @ I @ L.T = C ✓

    Without Cholesky (simulating independently), we assume
    zero correlation — underestimating portfolio risk in stress
    when correlations spike toward 1. A portfolio of three
    assets with 0.6 correlation behaves very differently from
    three independent assets during a market crisis.

    10-day VaR scaling: 1-day VaR * sqrt(10)
    Assumes return independence across days — this breaks down
    during market stress when autocorrelation increases.

    Parameters
    ----------
    S0_vector    : array — initial prices for each asset
    weights      : array — portfolio weights (sum to 1)
    mu_vector    : array — annualised expected returns
    sigma_vector : array — annualised volatilities
    corr_matrix  : array — correlation matrix (n x n)
    T            : float — horizon (default 1/252 = 1 day)

    Returns
    -------
    dict with var, es, portfolio_returns, 10day_var,
         corr_matrix_used, n_assets
    """
    n_assets = len(S0_vector)

    # Validate inputs
    if not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise ValueError(
            f"Weights must sum to 1, got {weights.sum():.4f}")

    np.linalg.cholesky(corr_matrix)  # Validates pos-definite

    L             = np.linalg.cholesky(corr_matrix)
    Z_independent = np.random.standard_normal(
        (n_assets, n_simulations))
    Z_correlated  = L @ Z_independent

    returns = np.zeros((n_assets, n_simulations))
    for i in range(n_assets):
        returns[i] = np.exp(
            (mu_vector[i] - 0.5 * sigma_vector[i]**2) * T +
            sigma_vector[i] * np.sqrt(T) * Z_correlated[i]
        ) - 1

    port_returns = weights @ returns

    var    = historical_var(port_returns, confidence_level)
    es     = expected_shortfall(port_returns, 0.975)
    var_10 = var * np.sqrt(10)   # sqrt-t scaling

    return {
        'var'             : var,
        'es'              : es,
        'var_10day'       : var_10,
        'portfolio_returns': port_returns,
        'n_assets'        : n_assets,
        'confidence_level': confidence_level,
        'n_simulations'   : n_simulations,
    }


def rolling_var(returns: np.ndarray,
                 window: int = 252,
                 confidence_level: float = 0.99) -> pd.Series:
    """
    Compute rolling historical VaR over time.

    Shows how risk estimates evolve — spikes during stress
    periods as losses enter the rolling window.

    Parameters
    ----------
    window : int — rolling window in days (default 252 = 1 year)

    Returns
    -------
    pd.Series — VaR estimate at each date
    """
    returns = pd.Series(returns)
    return returns.rolling(window).apply(
        lambda x: historical_var(x, confidence_level),
        raw=True)
