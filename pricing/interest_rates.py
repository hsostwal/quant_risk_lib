"""
interest_rates.py
=================
Interest Rate Swap (IRS) pricing — analytical and via QuantLib.

Covers:
- Par swap rate calculation (analytical, dual-curve aware)
- IRS NPV given a fixed rate vs fair rate
- DV01 / PVBP (interest rate delta)
- QuantLib-based IRS pricing (production-grade)

IRS Mechanics:
--------------
An IRS exchanges fixed cashflows for floating cashflows on a
notional amount. No principal is exchanged — only net interest.

Fixed leg: pays coupon C on fixed schedule, discounted at OIS
Floating leg: pays forward SOFR rates, discounted at OIS

Par swap rate: the fixed rate C that makes NPV = 0 at inception.
    C = sum(F(t_i) * D(t_i)) / sum(D(t_i))
    = weighted average of forward rates

Post-2008 dual-curve standard:
    - Forecast curve: SOFR (replaces LIBOR) for forward rates
    - Discount curve: OIS for present value calculation
    Pre-2008 single-curve used LIBOR for both — this embedded
    bank credit risk in "risk-free" valuations.

DV01 (Dollar Value of 01 / PVBP):
    Sensitivity of IRS value to 1bp parallel rate shift.
    Fixed-payer swap has negative DV01: value falls as rates rise.
    DV01 = (NPV(r+1bp) - NPV(r-1bp)) / 2
"""

import numpy as np
from typing import List, Optional


def _discount_factors(rates: np.ndarray,
                       times: np.ndarray) -> np.ndarray:
    """
    Compute discount factors from zero rates.
    D(t) = exp(-r(t) * t) under continuous compounding.
    """
    return np.exp(-rates * times)


def _forward_rates(zero_rates: np.ndarray,
                    times: np.ndarray) -> np.ndarray:
    """
    Bootstrap instantaneous forward rates from zero rates.
    F(t_{i-1}, t_i) = (r(t_i)*t_i - r(t_{i-1})*t_{i-1}) /
                      (t_i - t_{i-1})
    Returns forward rate for each period [t_{i-1}, t_i].
    """
    forwards = np.zeros(len(times))
    forwards[0] = zero_rates[0]
    for i in range(1, len(times)):
        dt = times[i] - times[i-1]
        forwards[i] = ((zero_rates[i] * times[i] -
                         zero_rates[i-1] * times[i-1]) / dt)
    return forwards


def irs_par_rate(tenor_years: float,
                  zero_rates: Optional[np.ndarray] = None,
                  payment_freq: int = 1,
                  flat_rate: float = 0.05) -> float:
    """
    Calculate the par (fair) swap rate for an IRS.

    The par rate is the fixed rate that makes the IRS NPV = 0
    at inception. It equals the weighted average of forward rates:
        C = sum(F_i * D_i * delta_i) / sum(D_i * delta_i)

    Parameters
    ----------
    tenor_years  : float       — swap tenor in years (e.g. 5.0)
    zero_rates   : array       — zero rates at each payment date
                                 (if None, uses flat_rate)
    payment_freq : int         — payments per year (1=annual,
                                 2=semi-annual, 4=quarterly)
    flat_rate    : float       — flat zero rate if zero_rates
                                 not provided

    Returns
    -------
    float — par swap rate (annualised)

    Example
    -------
    # Flat curve at 5%: par rate = 5% (trivially)
    rate = irs_par_rate(5.0, flat_rate=0.05)
    # Upward sloping curve: par rate > short end rate
    """
    n_periods  = int(tenor_years * payment_freq)
    dt         = 1.0 / payment_freq
    times      = np.array([(i+1) * dt
                            for i in range(n_periods)])

    if zero_rates is None:
        zero_rates = np.full(n_periods, flat_rate)
    else:
        zero_rates = np.asarray(zero_rates)

    disc_factors  = _discount_factors(zero_rates, times)
    forward_rates = _forward_rates(zero_rates, times)

    # Par rate = PV(floating leg) / annuity
    pv_floating = np.sum(forward_rates * disc_factors * dt)
    annuity     = np.sum(disc_factors * dt)

    return pv_floating / annuity


def irs_npv(notional: float,
             fixed_rate: float,
             tenor_years: float,
             zero_rates: Optional[np.ndarray] = None,
             payment_freq: int = 1,
             flat_rate: float = 0.05,
             position: str = 'payer') -> dict:
    """
    Calculate the NPV of an existing IRS.

    For a payer (pay fixed, receive floating):
        NPV = PV(floating leg) - PV(fixed leg)
    For a receiver (pay floating, receive fixed):
        NPV = PV(fixed leg) - PV(floating leg)

    Positive NPV: rates have risen since inception
    (if payer: floating receipts > fixed payments)
    Negative NPV: rates have fallen since inception

    Parameters
    ----------
    notional   : float — notional principal amount
    fixed_rate : float — contractual fixed rate
    position   : str   — 'payer' or 'receiver'

    Returns
    -------
    dict with npv, pv_fixed, pv_floating, par_rate, dv01
    """
    n_periods  = int(tenor_years * payment_freq)
    dt         = 1.0 / payment_freq
    times      = np.array([(i+1) * dt
                            for i in range(n_periods)])

    if zero_rates is None:
        zero_rates = np.full(n_periods, flat_rate)
    else:
        zero_rates = np.asarray(zero_rates)

    disc_factors  = _discount_factors(zero_rates, times)
    forward_rates = _forward_rates(zero_rates, times)

    pv_fixed    = notional * fixed_rate * np.sum(
        disc_factors * dt)
    pv_floating = notional * np.sum(
        forward_rates * disc_factors * dt)

    if position == 'payer':
        npv = pv_floating - pv_fixed
    else:
        npv = pv_fixed - pv_floating

    par_rate = irs_par_rate(tenor_years, zero_rates,
                             payment_freq, flat_rate)

    return {
        'npv'       : npv,
        'pv_fixed'  : pv_fixed,
        'pv_floating': pv_floating,
        'par_rate'  : par_rate,
        'position'  : position,
        'notional'  : notional,
        'fixed_rate': fixed_rate,
    }


def dv01(notional: float,
          fixed_rate: float,
          tenor_years: float,
          zero_rates: Optional[np.ndarray] = None,
          payment_freq: int = 1,
          flat_rate: float = 0.05,
          position: str = 'payer',
          bump: float = 0.0001) -> float:
    """
    Calculate DV01 (Dollar Value of 01 basis point).

    DV01 measures the change in IRS NPV for a 1bp parallel
    shift in the yield curve. The interest rate equivalent of
    Delta for an option.

    Uses central differencing:
        DV01 = (NPV(r+1bp) - NPV(r-1bp)) / 2

    For a pay-fixed swap: DV01 is negative
    (rising rates increase floating receipts,
    but we already locked in the fixed payment — so wait,
    actually the NPV increases for a payer when rates rise.
    DV01 convention: positive = gain from rising rates)

    Parameters
    ----------
    bump : float — rate bump size (default 1bp = 0.0001)

    Returns
    -------
    float — DV01 in same currency as notional
    """
    if zero_rates is None:
        zero_rates = np.full(int(tenor_years * payment_freq),
                              flat_rate)
    zero_rates = np.asarray(zero_rates, dtype=float)

    npv_up   = irs_npv(notional, fixed_rate, tenor_years,
                        zero_rates + bump, payment_freq,
                        position=position)['npv']
    npv_down = irs_npv(notional, fixed_rate, tenor_years,
                        zero_rates - bump, payment_freq,
                        position=position)['npv']

    return (npv_up - npv_down) / 2


def price_irs_quantlib(notional: float = 1_000_000,
                        fixed_rate: float = 0.05,
                        tenor_years: int = 5,
                        flat_rate: float = 0.05) -> dict:
    """
    Price an Interest Rate Swap using QuantLib.

    QuantLib is the industry-standard open-source quantitative
    finance library. Used by banks globally for production
    derivatives pricing, yield curve construction, and risk.

    This function requires: pip install QuantLib-Python

    Key QuantLib concepts used:
    - Date/Calendar: handles business day conventions,
      holidays, settlement dates (T+2 standard for IRS)
    - YieldTermStructure: represents the discount/forecast curve
    - VanillaSwap: the swap instrument itself
    - DiscountingSwapEngine: prices via DCF on the curves
    - Sofr: SOFR floating rate index (post-LIBOR standard)

    Parameters
    ----------
    notional    : float — notional principal
    fixed_rate  : float — contractual fixed rate
    tenor_years : int   — swap tenor in years
    flat_rate   : float — flat yield curve rate

    Returns
    -------
    dict with NPV, fair_rate, fixed_leg_pv, floating_leg_pv

    Notes
    -----
    At inception with fixed_rate = flat_rate (par swap):
        NPV ≈ 0 — neither party pays premium to enter
    If fixed_rate > par_rate: NPV < 0 for payer (overpaying)
    If fixed_rate < par_rate: NPV > 0 for payer (underpaying)
    """
    try:
        import QuantLib as ql

        # Set evaluation date to today
        today = ql.Date.todaysDate()
        ql.Settings.instance().evaluationDate = today

        calendar = ql.UnitedStates(
            ql.UnitedStates.GovernmentBond)

        # T+2 settlement convention for IRS
        start_date = calendar.advance(today, 2, ql.Days)
        end_date   = calendar.advance(
            start_date, tenor_years, ql.Years)

        # Flat OIS discount curve
        # In production: bootstrapped from market OIS quotes
        flat_curve = ql.FlatForward(
            today,
            ql.QuoteHandle(ql.SimpleQuote(flat_rate)),
            ql.Actual360())
        disc_handle = ql.YieldTermStructureHandle(flat_curve)

        # SOFR floating rate index
        # Post-LIBOR transition standard (2023+)
        sofr_index = ql.Sofr(disc_handle)

        # Fixed leg: annual payments, Actual/360 day count
        fixed_schedule = ql.Schedule(
            start_date, end_date,
            ql.Period(ql.Annual),
            calendar,
            ql.ModifiedFollowing,
            ql.ModifiedFollowing,
            ql.DateGeneration.Forward, False)

        # Floating leg: quarterly payments (SOFR convention)
        float_schedule = ql.Schedule(
            start_date, end_date,
            ql.Period(ql.Quarterly),
            calendar,
            ql.ModifiedFollowing,
            ql.ModifiedFollowing,
            ql.DateGeneration.Forward, False)

        # Build the swap instrument
        # Payer: pay fixed, receive floating
        swap = ql.VanillaSwap(
            ql.VanillaSwap.Payer,
            notional,
            fixed_schedule,
            fixed_rate,
            ql.Actual360(),
            float_schedule,
            sofr_index,
            0.0,            # zero spread on floating leg
            ql.Actual360())

        # Attach discounting engine
        engine = ql.DiscountingSwapEngine(disc_handle)
        swap.setPricingEngine(engine)

        return {
            'npv'             : swap.NPV(),
            'fair_rate'       : swap.fairRate(),
            'fixed_leg_pv'    : swap.fixedLegNPV(),
            'floating_leg_pv' : swap.floatingLegNPV(),
            'source'          : 'QuantLib',
            'note'            : ('NPV ≈ 0 when '
                                  'fixed_rate = fair_rate '
                                  '(par swap at inception)'),
        }

    except ImportError:
        # Graceful fallback to analytical implementation
        # when QuantLib is not installed
        result = irs_npv(
            notional, fixed_rate, tenor_years,
            flat_rate=flat_rate)
        result['source'] = ('Analytical fallback — '
                             'install QuantLib for '
                             'production-grade pricing')
        result['fair_rate'] = result['par_rate']
        result['npv']       = result['npv']
        return result


def key_rate_dv01(notional: float,
                   fixed_rate: float,
                   tenor_years: float,
                   key_rate_tenors: List[float],
                   base_rate: float = 0.05,
                   payment_freq: int = 1,
                   position: str = 'payer',
                   bump: float = 0.0001) -> dict:
    """
    Calculate Key Rate DV01 — sensitivity to each point
    on the yield curve independently.

    Unlike a parallel DV01, Key Rate DV01 shows WHERE on
    the yield curve the swap has risk. This is essential for
    yield curve risk management — a swap may be DV01-neutral
    in aggregate but have offsetting exposures across tenors.

    Parameters
    ----------
    key_rate_tenors : list — yield curve tenors to bump
                             (e.g. [1,2,3,5,7,10,15,20,30])

    Returns
    -------
    dict — {tenor: dv01_contribution} for each key rate
    """
    n_periods  = int(tenor_years * payment_freq)
    times      = np.array([(i+1) / payment_freq
                            for i in range(n_periods)])

    base_rates = np.full(n_periods, base_rate)
    kr_dv01s   = {}

    for kr_tenor in key_rate_tenors:
        bumped_up   = base_rates.copy()
        bumped_down = base_rates.copy()

        # Bump only the rates at/near the key rate tenor
        # Linear interpolation of bump across nearby tenors
        for i, t in enumerate(times):
            # Triangular bump centred at kr_tenor
            # Spans one tenor on each side
            adj_tenors = sorted([t for t in key_rate_tenors])
            idx        = adj_tenors.index(kr_tenor)
            t_prev     = (adj_tenors[idx-1]
                          if idx > 0 else 0)
            t_next     = (adj_tenors[idx+1]
                          if idx < len(adj_tenors)-1
                          else kr_tenor * 2)

            if t_prev <= t <= kr_tenor:
                weight = (t - t_prev) / (kr_tenor - t_prev)
            elif kr_tenor < t <= t_next:
                weight = (t_next - t) / (t_next - kr_tenor)
            else:
                weight = 0.0

            bumped_up[i]   += bump * weight
            bumped_down[i] -= bump * weight

        npv_up   = irs_npv(notional, fixed_rate, tenor_years,
                            bumped_up, payment_freq,
                            position=position)['npv']
        npv_down = irs_npv(notional, fixed_rate, tenor_years,
                            bumped_down, payment_freq,
                            position=position)['npv']
        kr_dv01s[kr_tenor] = (npv_up - npv_down) / 2

    return kr_dv01s
