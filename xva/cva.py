"""
cva.py
======
Credit Valuation Adjustment (CVA) and DVA framework.

CVA: the market value of counterparty credit risk.
     The price you charge today for the possibility
     that your counterparty defaults in the future.

CVA = (1-R) * Σ_t [ EE(t) * PD(t-dt, t) * DF(t) ]

Components:
-----------
EE(t)       = Expected Exposure at time t
              = E[max(V(t), 0)]
              Only positive exposures count — negative value
              means we owe the counterparty, so their default
              benefits us (we don't pay what we owe).
              The max() function is convex — Jensen's Inequality
              means E[max(V,0)] > max(E[V],0). Monte Carlo
              is essential; using mean values is wrong.

PD(t-dt, t) = Marginal default probability for interval
              Derived from CDS spreads via hazard rate model:
              PD(t-dt, t) = exp(-λ*(t-dt)) - exp(-λ*t)
              where λ = -ln(1-pd_annual) is the hazard rate.
              This preserves the memoryless property of the
              exponential distribution (survival probabilities
              consistent across all horizons).
              Simple linear division (pd/n) violates this —
              survival probabilities would not be consistent.

DF(t)       = Discount factor = exp(-r*t)

R           = Recovery rate (typically 40% for senior unsecured)
LGD         = 1 - R = Loss Given Default

DVA:
----
DVA (Debt Valuation Adjustment) is the mirror of CVA.
It reflects the benefit to you of your OWN default risk —
if you default, you don't fully pay your obligations.
DVA = CVA computed from counterparty's perspective on you.

Controversy: when your own credit deteriorates, DVA increases,
creating an accounting GAIN precisely when you are in distress.
Basel III excludes DVA gains from regulatory capital.
This is the DVA paradox.

XVA spectrum:
-------------
CVA: counterparty default risk
DVA: own default risk
FVA: funding cost above risk-free
KVA: capital cost of holding the trade
MVA: margin funding cost (initial margin)
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def _bs_vectorised(S: np.ndarray,
                    K: float,
                    T: float,
                    r: float,
                    sigma: float) -> np.ndarray:
    """
    Vectorised Black-Scholes call pricing across an array of S.
    Used internally for efficient CVA computation.
    """
    S = np.maximum(S, 1e-8)
    if T <= 0:
        return np.maximum(S - K, 0.0)
    d1 = (np.log(S / K) + (r + 0.5*sigma**2)*T) / \
         (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)


def expected_exposure_profile(S0: float,
                                K: float,
                                T: float,
                                r: float,
                                sigma: float,
                                n_simulations: int = 10_000,
                                n_time_steps: int = 12) -> pd.DataFrame:
    """
    Compute the Expected Exposure (EE) profile over time.

    EE(t) = E[max(V(t), 0)] — the average positive exposure
    at each future date, averaged across all market scenarios.

    Also computes:
    - PFE(t): Potential Future Exposure at 95th percentile
      (the exposure exceeded only 5% of the time)
      Analogous to VaR for counterparty risk.
      Used for credit limits and counterparty risk management.
    - EPE: Expected Positive Exposure = time-average of EE(t)
      A single summary number of counterparty exposure.

    Parameters
    ----------
    n_time_steps : int — number of monitoring dates

    Returns
    -------
    DataFrame with time, ee, pfe_95, option_value_mean
    """
    from quant_risk_lib.pricing.monte_carlo import simulate_gbm

    dt       = T / n_time_steps
    paths, _ = simulate_gbm(S0, r, sigma, T, dt, n_simulations)

    records = []
    for t_idx in range(1, n_time_steps + 1):
        t           = t_idx * dt
        remaining_T = T - t
        if remaining_T <= 0:
            continue

        S_t           = paths[t_idx]
        option_values = _bs_vectorised(S_t, K, remaining_T,
                                        r, sigma)

        # EE: mean of positive exposures only
        positive_exposures = np.maximum(option_values, 0)
        ee   = positive_exposures.mean()

        # PFE 95th percentile of positive exposures
        pfe  = np.percentile(positive_exposures, 95)

        records.append({
            'time'              : round(t, 4),
            'ee'                : ee,
            'pfe_95'            : pfe,
            'option_value_mean' : option_values.mean(),
            'n_positive_paths'  : (option_values > 0).sum(),
        })

    df = pd.DataFrame(records)
    # EPE = time-average of EE
    df['epe'] = df['ee'].mean()
    return df


def compute_cva(S0: float,
                 K: float,
                 T: float,
                 r: float,
                 sigma: float,
                 pd_annual: float,
                 recovery_rate: float = 0.40,
                 n_simulations: int = 10_000,
                 n_time_steps: int = 12,
                 return_profile: bool = False) -> dict:
    """
    Compute CVA for a European call option.

    CVA = LGD * Σ_t [ EE(t) * PD(t-dt,t) * DF(t) ]

    The hazard rate model for default probabilities:
        λ = -ln(1 - pd_annual)
        PD(t-dt, t) = exp(-λ*(t-dt)) - exp(-λ*t)

    Why hazard rate rather than linear pd/n?
    -----------------------------------------
    The hazard rate model preserves the memoryless property:
    survival probability is consistent across all horizons.
    S(t) = exp(-λ*t) — an exponentially decaying function.
    Linear division violates this and can produce survival
    probabilities that don't monotonically decrease.

    CVA sensitivities (Greeks of CVA):
    -----------------------------------
    CS01:  sensitivity to 1bp change in credit spread
           (analogous to DV01 for rates)
    Vega:  CVA increases with underlying vol because higher
           vol → higher expected positive exposure → higher CVA
           This is why CVA desks hedge both credit and vol
    IR01:  sensitivity to interest rate changes

    Parameters
    ----------
    pd_annual      : float — annual default probability
    recovery_rate  : float — recovery in event of default
    return_profile : bool  — include EE profile in output

    Returns
    -------
    dict with cva, lgd, hazard_rate, risk_free_value,
         cva_adjusted_value, cva_pct_of_mtm,
         (optional) ee_profile DataFrame
    """
    from quant_risk_lib.pricing.black_scholes import (
        black_scholes_price as bs)
    from quant_risk_lib.pricing.monte_carlo import simulate_gbm

    lgd         = 1 - recovery_rate
    hazard_rate = -np.log(1 - pd_annual)
    dt          = T / n_time_steps
    paths, _    = simulate_gbm(S0, r, sigma, T, dt,
                                 n_simulations)
    cva         = 0.0
    ee_records  = []

    for t_idx in range(1, n_time_steps + 1):
        t           = t_idx * dt
        remaining_T = T - t
        if remaining_T <= 0:
            continue

        S_t = paths[t_idx]

        # Vectorised Black-Scholes across all paths
        option_values = _bs_vectorised(S_t, K, remaining_T,
                                        r, sigma)

        # EE = E[max(V(t), 0)]
        # max() ensures we only count positive exposures
        # Jensen's Inequality: E[max(V,0)] > max(E[V],0)
        # Using mean value directly would underestimate CVA
        ee = np.mean(np.maximum(option_values, 0))

        # Marginal PD: hazard rate model
        # Memoryless exponential decay of survival probability
        marginal_pd = (np.exp(-hazard_rate * (t - dt)) -
                        np.exp(-hazard_rate * t))

        # Discount factor
        df = np.exp(-r * t)

        # CVA contribution from this time step
        cva += lgd * ee * marginal_pd * df

        if return_profile:
            ee_records.append({
                'time'       : round(t, 4),
                'ee'         : ee,
                'marginal_pd': marginal_pd,
                'df'         : df,
                'cva_contrib': lgd * ee * marginal_pd * df,
            })

    rf_value = bs(S0, K, T, r, sigma, 'call')

    result = {
        'cva'               : cva,
        'lgd'               : lgd,
        'hazard_rate'       : hazard_rate,
        'recovery_rate'     : recovery_rate,
        'pd_annual'         : pd_annual,
        'risk_free_value'   : rf_value,
        'cva_adjusted_value': rf_value - cva,
        'cva_pct_of_mtm'    : cva / rf_value * 100
                              if rf_value > 0 else 0,
    }

    if return_profile:
        result['ee_profile'] = pd.DataFrame(ee_records)

    return result


def compute_dva(S0: float,
                 K: float,
                 T: float,
                 r: float,
                 sigma: float,
                 own_pd_annual: float,
                 own_recovery: float = 0.40,
                 n_simulations: int = 10_000,
                 n_time_steps: int = 12) -> dict:
    """
    Compute DVA (Debt Valuation Adjustment).

    DVA is the mirror of CVA — it reflects the market value
    of YOUR OWN default risk as seen by your counterparty.

    DVA = LGD_own * Σ_t [ ENE(t) * PD_own(t) * DF(t) ]

    Where ENE(t) = Expected NEGATIVE Exposure:
    ENE(t) = E[max(-V(t), 0)] = E[min(V(t), 0) * -1]
    The scenarios where the derivative is IN YOUR FAVOUR
    to your counterparty (negative to you).

    The DVA paradox:
    ----------------
    When your credit worsens (pd_annual increases):
    - DVA increases → accounting GAIN
    - But you are actually in worse financial health
    This is why Basel III excludes DVA from regulatory capital.
    Banks cannot use their own credit deterioration to reduce
    capital requirements.

    Returns
    -------
    dict with dva, risk_free_value, dva_adjusted (rf + dva),
         note about DVA paradox
    """
    from quant_risk_lib.pricing.black_scholes import (
        black_scholes_price as bs)
    from quant_risk_lib.pricing.monte_carlo import simulate_gbm

    own_lgd      = 1 - own_recovery
    hazard_rate  = -np.log(1 - own_pd_annual)
    dt           = T / n_time_steps
    paths, _     = simulate_gbm(S0, r, sigma, T, dt,
                                  n_simulations)
    dva          = 0.0

    for t_idx in range(1, n_time_steps + 1):
        t           = t_idx * dt
        remaining_T = T - t
        if remaining_T <= 0:
            continue

        S_t           = paths[t_idx]
        option_values = _bs_vectorised(S_t, K, remaining_T,
                                        r, sigma)

        # ENE: Expected Negative Exposure
        # Average of scenarios where V < 0 (counterparty
        # has positive exposure to us)
        ene = np.mean(np.maximum(-option_values, 0))

        marginal_pd = (np.exp(-hazard_rate * (t - dt)) -
                        np.exp(-hazard_rate * t))
        df = np.exp(-r * t)

        dva += own_lgd * ene * marginal_pd * df

    rf_value = bs(S0, K, T, r, sigma, 'call')

    return {
        'dva'            : dva,
        'own_pd_annual'  : own_pd_annual,
        'own_recovery'   : own_recovery,
        'risk_free_value': rf_value,
        'dva_adjusted'   : rf_value + dva,
        'dva_pct_of_mtm' : dva / rf_value * 100
                           if rf_value > 0 else 0,
        'note'           : ('DVA paradox: higher own PD → '
                             'larger DVA gain → reported P&L '
                             'rises as creditworthiness falls. '
                             'Basel III excludes from capital.'),
    }


def bilateral_cva(S0: float,
                   K: float,
                   T: float,
                   r: float,
                   sigma: float,
                   cpty_pd: float,
                   own_pd: float,
                   cpty_recovery: float = 0.40,
                   own_recovery: float = 0.40,
                   n_simulations: int = 10_000,
                   n_time_steps: int = 12) -> dict:
    """
    Compute bilateral CVA: CVA net of DVA.

    Bilateral CVA = CVA - DVA

    Represents the total credit adjustment when both
    parties face default risk.

    Returns
    -------
    dict with cva, dva, bilateral_cva, adjusted_value
    """
    cva_result = compute_cva(
        S0, K, T, r, sigma, cpty_pd, cpty_recovery,
        n_simulations, n_time_steps)
    dva_result = compute_dva(
        S0, K, T, r, sigma, own_pd, own_recovery,
        n_simulations, n_time_steps)

    bilateral = cva_result['cva'] - dva_result['dva']
    rf_value  = cva_result['risk_free_value']

    return {
        'cva'            : cva_result['cva'],
        'dva'            : dva_result['dva'],
        'bilateral_cva'  : bilateral,
        'risk_free_value': rf_value,
        'adjusted_value' : rf_value - bilateral,
        'cva_pct'        : cva_result['cva_pct_of_mtm'],
        'dva_pct'        : dva_result['dva_pct_of_mtm'],
        'bilateral_pct'  : bilateral / rf_value * 100
                           if rf_value > 0 else 0,
    }
