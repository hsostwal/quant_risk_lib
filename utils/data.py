"""
data.py
=======
Market data utilities.

Sources supported:
1. yfinance        — Yahoo Finance (equity prices, free)
2. pandas-datareader — FRED (macro/rates), Quandl, others
3. Synthetic data  — GBM simulation for testing/demos
                     (used as fallback when APIs unavailable)

Data pipeline:
    fetch_prices() → fetch_returns() → risk modules

For production use: replace with Bloomberg/Refinitiv API.
These have more reliable data, corporate action adjustments,
and intraday granularity — but require paid subscriptions.

FRED data (via pandas-datareader) provides:
- DGS3MO: 3-month Treasury yield (risk-free rate proxy)
- DGS10: 10-year Treasury yield
- VIXCLS: VIX daily close (implied vol index)
- SP500: S&P 500 daily close
All free, no API key required for FRED.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Union


def fetch_prices(tickers: List[str],
                  period: str = '2y',
                  interval: str = '1d',
                  start: Optional[str] = None,
                  end: Optional[str] = None) -> pd.DataFrame:
    """
    Fetch historical stock prices using yfinance.

    Requires: pip install yfinance

    Parameters
    ----------
    tickers  : list  — e.g. ['AAPL', 'MSFT', 'JPM']
    period   : str   — '1y', '2y', '5y', 'max'
                       (ignored if start/end provided)
    interval : str   — '1d', '1wk', '1mo'
    start    : str   — start date 'YYYY-MM-DD' (optional)
    end      : str   — end date   'YYYY-MM-DD' (optional)

    Returns
    -------
    DataFrame — adjusted close prices, indexed by date

    Notes
    -----
    Falls back to synthetic_prices() if yfinance unavailable.
    In production: use Bloomberg or Refinitiv for reliable,
    corporate-action-adjusted prices.
    """
    try:
        import yfinance as yf

        if start and end:
            data = yf.download(tickers, start=start,
                                end=end, auto_adjust=True,
                                progress=False)
        else:
            data = yf.download(tickers, period=period,
                                interval=interval,
                                auto_adjust=True,
                                progress=False)

        if isinstance(tickers, list) and len(tickers) > 1:
            prices = data['Close']
        else:
            prices = data['Close'].to_frame(
                name=tickers[0] if isinstance(
                    tickers, list) else tickers)

        return prices.dropna()

    except ImportError:
        print("yfinance not installed. "
              "Using synthetic data. "
              "Install: pip install yfinance")
        return synthetic_prices(tickers, n_days=504)

    except Exception as e:
        print(f"yfinance fetch failed: {e}. "
              "Using synthetic data.")
        return synthetic_prices(tickers, n_days=504)


def fetch_returns(tickers: List[str],
                   period: str = '2y',
                   log_returns: bool = True,
                   **kwargs) -> pd.DataFrame:
    """
    Fetch historical returns for a list of tickers.

    Parameters
    ----------
    log_returns : bool — use log returns (recommended) or
                         simple returns
                  Log returns: r_t = ln(P_t / P_{t-1})
                  Simple:      r_t = (P_t - P_{t-1}) / P_{t-1}

                  Log returns are preferred because:
                  1. Time-additive: r(t1,t3) = r(t1,t2) + r(t2,t3)
                  2. More normally distributed in practice
                  3. Ensure prices stay positive (GBM assumption)

    Returns
    -------
    DataFrame — daily returns, indexed by date
    """
    prices = fetch_prices(tickers, period=period, **kwargs)

    if log_returns:
        returns = np.log(prices / prices.shift(1)).dropna()
    else:
        returns = prices.pct_change().dropna()

    return returns


def fetch_risk_free_rate(series: str = 'DGS3MO') -> float:
    """
    Fetch current risk-free rate from FRED via pandas-datareader.

    Requires: pip install pandas-datareader

    FRED series codes:
    - DGS3MO : 3-month Treasury (most common risk-free proxy)
    - DGS1   : 1-year Treasury
    - DGS2   : 2-year Treasury
    - DGS5   : 5-year Treasury
    - DGS10  : 10-year Treasury
    - SOFR   : Secured Overnight Financing Rate (SOFR)
               Post-LIBOR standard for USD OIS discounting

    Returns
    -------
    float — current rate as decimal (e.g. 0.0525 for 5.25%)

    Notes
    -----
    FRED rates are quoted as percentages — divide by 100.
    Falls back to 0.05 (5%) if pandas-datareader unavailable.
    """
    try:
        import pandas_datareader.data as web
        from datetime import datetime, timedelta

        end   = datetime.today()
        start = end - timedelta(days=10)  # small window for latest
        data  = web.DataReader(series, 'fred', start, end)
        rate  = data.iloc[-1, 0] / 100   # convert pct to decimal
        return float(rate)

    except ImportError:
        print("pandas-datareader not installed. "
              "Using default rate 5%. "
              "Install: pip install pandas-datareader")
        return 0.05

    except Exception as e:
        print(f"FRED fetch failed: {e}. Using default 5%.")
        return 0.05


def fetch_fred_series(series_list: List[str],
                       start: str = '2020-01-01',
                       end: Optional[str] = None) -> pd.DataFrame:
    """
    Fetch multiple FRED time series (rates, indices, VIX).

    Useful for:
    - Historical rate data for IRS pricing scenarios
    - VIX data for vol surface calibration
    - Macro scenarios for stress testing

    Parameters
    ----------
    series_list : list — FRED series codes
                  e.g. ['DGS10', 'VIXCLS', 'SP500']

    Returns
    -------
    DataFrame — indexed by date, one column per series
    """
    try:
        import pandas_datareader.data as web
        from datetime import datetime

        if end is None:
            end = datetime.today().strftime('%Y-%m-%d')

        data = web.DataReader(series_list, 'fred',
                               start, end)
        return data.dropna(how='all')

    except ImportError:
        print("pandas-datareader not installed.")
        # Return synthetic equivalents
        dates = pd.date_range(start, end or '2024-01-01',
                               freq='B')
        df = pd.DataFrame(index=dates)
        for s in series_list:
            df[s] = np.random.normal(0.05, 0.01, len(dates))
        return df

    except Exception as e:
        print(f"FRED fetch failed: {e}")
        return pd.DataFrame()


def synthetic_prices(tickers: Union[List[str], str],
                      n_days: int = 504,
                      S0: float = 100.0,
                      mu: float = 0.08,
                      sigma: float = 0.20,
                      corr: float = 0.5,
                      seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic GBM prices for testing and demos.

    Used as fallback when market data APIs are unavailable.
    Also useful for testing strategies without look-ahead bias.

    Parameters
    ----------
    tickers : list or str — ticker names for columns
    n_days  : int         — number of trading days (504 ≈ 2yr)
    S0      : float       — starting price
    mu      : float       — annualised drift
    sigma   : float       — annualised volatility
    corr    : float       — correlation between assets
    seed    : int         — random seed for reproducibility

    Returns
    -------
    DataFrame — synthetic prices with business day index
    """
    np.random.seed(seed)

    if isinstance(tickers, str):
        tickers = [tickers]

    n     = len(tickers)
    dt    = 1 / 252

    # Build correlation matrix
    corr_matrix = np.full((n, n), corr)
    np.fill_diagonal(corr_matrix, 1.0)
    L = np.linalg.cholesky(corr_matrix)

    # Generate correlated returns
    Z        = np.random.standard_normal((n, n_days))
    Z_corr   = L @ Z
    log_rets = ((mu - 0.5*sigma**2)*dt +
                sigma*np.sqrt(dt)*Z_corr)

    # Cumulative prices
    prices = S0 * np.exp(np.cumsum(log_rets, axis=1))
    prices = np.column_stack([np.full(n, S0), prices])

    dates = pd.bdate_range(start='2020-01-01',
                            periods=n_days + 1)

    # prices has shape (n, n_days+1), prices.T has (n_days+1, n)
    df = pd.DataFrame(prices.T, index=dates,
                       columns=tickers)
    # Return only the trading days (drop S0 row for returns usage)
    return df


def compute_realised_vol(returns: pd.Series,
                          window: int = 21,
                          annualise: bool = True) -> pd.Series:
    """
    Compute rolling realised volatility from returns.

    Realised vol = sqrt(252/n * sum(r_i^2)) for log returns
    with mean approximately zero (standard for short windows).

    Realised vol is backward-looking (what happened).
    Implied vol is forward-looking (what market expects).
    The gap between them is the volatility risk premium —
    implied has historically exceeded realised by 2-4%.

    Parameters
    ----------
    window   : int  — rolling window in days (21 ≈ 1 month)
    annualise: bool — multiply by sqrt(252)

    Returns
    -------
    pd.Series — rolling realised volatility
    """
    vol = returns.rolling(window).std()
    if annualise:
        vol = vol * np.sqrt(252)
    return vol
