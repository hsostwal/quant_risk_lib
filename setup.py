"""
setup.py
========
Install quant_risk_lib as a proper Python package.

Usage:
    pip install -e .          # editable install (recommended)
    pip install .             # standard install

After installing, use from anywhere:
    from quant_risk_lib.pricing.black_scholes import black_scholes_price
    from quant_risk_lib.risk.greeks import analytical_greeks
    python -m quant_risk_lib.main
"""

from setuptools import setup, find_packages

setup(
    name='quant_risk_lib',
    version='1.0.0',
    description='Quantitative Risk Analytics Library — '
                'derivatives pricing, Greeks, PnL attribution, '
                'VaR/ES, stress testing, CVA/XVA',
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'numpy>=1.20',
        'pandas>=1.3',
        'scipy>=1.7',
        'matplotlib>=3.4',
    ],
    extras_require={
        'data': [
            'yfinance',
            'pandas-datareader',
        ],
        'quantlib': [
            'QuantLib-Python',
        ],
        'full': [
            'yfinance',
            'pandas-datareader',
            'QuantLib-Python',
        ],
    },
)
