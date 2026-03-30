"""
stress_testing.py
=================
Stress testing and scenario analysis for derivatives portfolios.

Two types of scenarios:
1. Historical: replay actual past market events
2. Hypothetical: construct forward-looking worst-case shocks

Under FRTB:
- Banks must identify a one-year stressed historical period
  that produced the largest losses for their current portfolio
- This stressed period is portfolio-specific and updated
  as the portfolio composition changes
- ES is computed over this stressed period — not just the
  most recent data — to capture tail risk robustly

The key distinction from VaR:
- VaR: what is the loss we expect NOT to exceed on a
  normal day (99% confidence)?
- Stress testing: what is the loss under a specific
  extreme scenario, regardless of probability?

Both are required by regulators — they're complementary, not
substitutes. VaR captures normal market risk; stress testing
captures scenario-specific tail risk that VaR may miss.
"""

import numpy as np
import pandas as pd


# Standard historical and hypothetical scenarios
# Each scenario specifies fractional moves in key risk factors:
# dS: fractional change in spot price
# dSigma: fractional change in implied volatility
# dR: absolute change in interest rate (in decimal)
STANDARD_SCENARIOS = {
    # ---- Historical scenarios ----
    'GFC 2008 Peak'      : {'dS': -0.40, 'dSigma':  1.50,
                             'dR': -0.02,
                             'description': 'Lehman collapse '
                                            'Sep-Oct 2008'},
    'COVID Mar 2020'     : {'dS': -0.35, 'dSigma':  2.00,
                             'dR': -0.01,
                             'description': 'COVID crash '
                                            'Feb-Mar 2020'},
    'Dot-com 2001'       : {'dS': -0.30, 'dSigma':  0.80,
                             'dR': -0.01,
                             'description': 'Tech crash '
                                            '2000-2001'},
    'Black Monday 1987'  : {'dS': -0.22, 'dSigma':  3.00,
                             'dR':  0.00,
                             'description': 'Single-day crash '
                                            'Oct 19 1987'},
    'Russia/LTCM 1998'   : {'dS': -0.20, 'dSigma':  1.20,
                             'dR': -0.01,
                             'description': 'LTCM collapse '
                                            'Aug 1998'},

    # ---- Hypothetical / regulatory scenarios ----
    'Severe Crash'       : {'dS': -0.50, 'dSigma':  3.00,
                             'dR': -0.03,
                             'description': 'Hypothetical '
                                            'severe market crash'},
    'Rate Shock +200bp'  : {'dS': -0.10, 'dSigma':  0.20,
                             'dR':  0.02,
                             'description': 'Rapid rate rise '
                                            '200bps'},
    'Rate Shock -200bp'  : {'dS':  0.05, 'dSigma':  0.10,
                             'dR': -0.02,
                             'description': 'Rate cut shock '
                                            '200bps'},
    'Vol Spike Only'     : {'dS':  0.00, 'dSigma':  1.00,
                             'dR':  0.00,
                             'description': 'Pure vol spike '
                                            '(VIX doubles)'},
    'Vol Crush'          : {'dS':  0.10, 'dSigma': -0.30,
                             'dR':  0.00,
                             'description': 'Bull market vol '
                                            'compression'},
    'Mild Selloff'       : {'dS': -0.10, 'dSigma':  0.30,
                             'dR':  0.00,
                             'description': 'Normal market '
                                            'correction -10%'},
    'EM Currency Crisis' : {'dS': -0.25, 'dSigma':  1.50,
                             'dR':  0.01,
                             'description': 'Emerging market '
                                            'currency crisis'},
}


def stress_test(S0: float,
                 K: float,
                 T: float,
                 r: float,
                 sigma: float,
                 option_type: str = 'call',
                 scenarios: dict = None,
                 include_greeks: bool = True) -> pd.DataFrame:
    """
    Stress test option value under historical and hypothetical
    scenarios.

    For each scenario, calculates:
    - Stressed option value (Full Revaluation)
    - P&L and P&L% vs base
    - Greek-based P&L approximation
    - Residual (Full Reval - Greek approximation)
      Large residual in severe scenarios confirms that
      Greek approximation breaks down for large moves —
      exactly why Full Revaluation is required under FRTB
      for the P&L Attribution Test.

    Parameters
    ----------
    scenarios     : dict — custom scenarios (or use
                           STANDARD_SCENARIOS default)
    include_greeks: bool — include Greek attribution per scenario

    Returns
    -------
    DataFrame with scenario results and key metrics
    """
    from quant_risk_lib.pricing.black_scholes import (
        black_scholes_price as bs)
    from quant_risk_lib.risk.greeks import analytical_greeks

    if scenarios is None:
        scenarios = STANDARD_SCENARIOS

    base_value  = bs(S0, K, T, r, sigma, option_type)
    base_greeks = analytical_greeks(S0, K, T, r, sigma,
                                     option_type)

    records = []
    for name, shocks in scenarios.items():
        S_stress     = S0 * (1 + shocks['dS'])
        sigma_stress = max(sigma * (1 + shocks['dSigma']),
                           0.01)   # vol floor 1%
        r_stress     = r + shocks['dR']
        S_stress     = max(S_stress, 0.01)   # price floor

        stressed_value = bs(S_stress, K, T, r_stress,
                             sigma_stress, option_type)

        pnl     = stressed_value - base_value
        pnl_pct = pnl / base_value * 100 if base_value > 0 else 0

        record = {
            'Scenario'      : name,
            'Description'   : shocks.get('description', ''),
            'dS %'          : f"{shocks['dS']*100:+.0f}%",
            'dVol %'        : f"{shocks['dSigma']*100:+.0f}%",
            'dRate bps'     : f"{shocks['dR']*10000:+.0f}",
            'Base Value'    : round(base_value, 4),
            'Stressed Value': round(stressed_value, 4),
            'P&L'           : round(pnl, 4),
            'P&L %'         : round(pnl_pct, 2),
        }

        if include_greeks:
            # Greek-based P&L approximation
            dS        = S_stress - S0
            dSigma    = sigma_stress - sigma
            greek_pnl = (base_greeks['delta'] * dS +
                          0.5 * base_greeks['gamma'] * dS**2 +
                          base_greeks['vega'] * dSigma * 100)
            residual  = pnl - greek_pnl

            record['Greek P&L']   = round(greek_pnl, 4)
            record['Residual']    = round(residual, 4)
            record['Res %']       = round(
                residual / abs(pnl) * 100
                if abs(pnl) > 1e-10 else 0, 2)
            record['GreekBreaks'] = abs(residual) > abs(pnl) * 0.1

        records.append(record)

    df = pd.DataFrame(records).set_index('Scenario')
    return df


def portfolio_stress_test(positions: list,
                           scenarios: dict = None) -> pd.DataFrame:
    """
    Stress test a portfolio of options.

    Parameters
    ----------
    positions : list of dicts, each with:
                {'S0', 'K', 'T', 'r', 'sigma',
                 'option_type', 'quantity', 'label'}
    scenarios : dict — stress scenarios

    Returns
    -------
    DataFrame with portfolio-level P&L per scenario
    """
    from quant_risk_lib.pricing.black_scholes import (
        black_scholes_price as bs)

    if scenarios is None:
        scenarios = STANDARD_SCENARIOS

    portfolio_results = {}

    for name, shocks in scenarios.items():
        total_pnl = 0.0
        for pos in positions:
            S_stress = max(pos['S0'] * (1 + shocks['dS']),
                           0.01)
            sigma_s  = max(
                pos['sigma'] * (1 + shocks['dSigma']), 0.01)
            r_stress = pos['r'] + shocks['dR']

            base     = bs(pos['S0'], pos['K'], pos['T'],
                           pos['r'], pos['sigma'],
                           pos['option_type'])
            stressed = bs(S_stress, pos['K'], pos['T'],
                           r_stress, sigma_s,
                           pos['option_type'])

            total_pnl += pos['quantity'] * (stressed - base)

        portfolio_results[name] = round(total_pnl, 4)

    return pd.Series(portfolio_results,
                      name='Portfolio P&L').to_frame()


def worst_case_scenario(S0: float,
                         K: float,
                         T: float,
                         r: float,
                         sigma: float,
                         option_type: str = 'call',
                         scenarios: dict = None) -> dict:
    """
    Identify the worst-case scenario for the position.

    Returns the scenario producing the largest loss.
    Used for regulatory reporting and limit monitoring.
    """
    results = stress_test(S0, K, T, r, sigma, option_type,
                           scenarios, include_greeks=False)
    worst_idx = results['P&L'].idxmin()
    return {
        'scenario'      : worst_idx,
        'pnl'           : results.loc[worst_idx, 'P&L'],
        'pnl_pct'       : results.loc[worst_idx, 'P&L %'],
        'stressed_value': results.loc[worst_idx,
                                       'Stressed Value'],
    }
