# Aureon

### Quantitative Investment Intelligence

An interactive quantitative finance research platform for equity analysis, portfolio optimisation, risk assessment and historical strategy validation.

[![Live Terminal](https://img.shields.io/badge/Live%20Terminal-AUREON-CDBA91?style=for-the-badge)](https://aureon-analytics.streamlit.app/)
![Python](https://img.shields.io/badge/Python-Quantitative%20Finance-171A20?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Analytics-171A20?style=for-the-badge)
[![Financial Analytics Tests](https://github.com/amulyavyr-bit/Aureon/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/amulyavyr-bit/Aureon/actions/workflows/tests.yml)
---

## Overview

AUREON explores the intersection of financial theory, statistical modelling and computational analytics.

The platform transforms historical equity market data into interactive research insights, enabling users to examine asset performance, quantify investment risk, construct optimised portfolios and evaluate allocation strategies using out-of-sample historical data.

### Research Objectives

- Evaluate equity performance beyond absolute returns.
- Quantify volatility, downside risk and market sensitivity.
- Examine diversification through asset correlations.
- Construct mathematically optimised portfolios.
- Investigate whether historically optimal allocations remain effective on unseen data.

---

## Research Modules

| Module | Capabilities |
|---|---|
| Market Overview | Historical returns, benchmark comparison and technical trend analysis |
| Risk Intelligence | Sharpe ratio, Sortino ratio, beta, volatility, correlation and maximum drawdown |
| Portfolio Lab | Modern Portfolio Theory, Monte Carlo simulation and efficient frontier |
| Backtesting | Chronological training-testing split and strategy comparison |
| Methodology | Financial assumptions, research framework and model limitations |

---

## Quantitative Framework

### Financial Analytics

- Compounded annualised returns
- Annualised volatility
- Sharpe ratio
- Sortino ratio
- Maximum drawdown
- Market beta
- Asset correlation
- 50-day and 200-day moving averages

### Portfolio Optimisation

AUREON implements the Markowitz mean-variance framework using historical arithmetic mean returns and covariance estimates.

Portfolio construction includes:

- 10,000 Monte Carlo portfolio allocations
- Dirichlet-distributed portfolio weights
- Maximum Sharpe ratio optimisation
- Minimum volatility optimisation
- Efficient frontier construction
- SLSQP numerical optimisation

All portfolios are long-only, fully invested and subject to non-negative allocation constraints.

### Mathematical Foundations

**Expected Portfolio Return**

$$
E(R_p)=w^T\mu
$$

**Portfolio Volatility**

$$
\sigma_p=\sqrt{w^T\Sigma w}
$$

**Sharpe Ratio**

$$
S_p=\frac{E(R_p)-R_f}{\sigma_p}
$$

**Portfolio Constraints**

$$
\sum_{i=1}^{n}w_i=1,\quad w_i\geq0
$$

---

## Historical Strategy Validation

Portfolio weights are estimated exclusively from the training period and evaluated on subsequent testing observations.

The platform compares four strategies:

- Maximum Sharpe portfolio
- Minimum volatility portfolio
- Equal-weight portfolio
- S&P 500 benchmark proxy (SPY)

The training-testing allocation is configurable, allowing users to investigate model sensitivity across different historical periods.

### Research Insight

A historically optimal portfolio does not necessarily deliver superior out-of-sample performance.

In one observed backtest, the maximum Sharpe strategy allocated over 90% of its capital to NVIDIA during the training period and subsequently underperformed the minimum volatility strategy.

This illustrates the importance of concentration risk, estimation uncertainty and the limitations of historical optimisation.

---

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming |
| NumPy | Numerical computation |
| Pandas | Financial time-series processing |
| SciPy | Constrained numerical optimisation |
| Plotly | Interactive financial visualisation |
| Streamlit | Research terminal interface |
| yfinance | Historical market data |
| GitHub Actions | Automated testing workflow |

---

## Repository Structure

    Aureon/
    ├── .github/
    │   └── workflows/
    ├── .streamlit/
    ├── analytics.py
    ├── app.py
    ├── test_analytics.py
    ├── requirements.txt
    ├── .gitignore
    └── README.md

The financial analytics engine is separated from the application interface to improve modularity, maintainability and testability.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/amulyavyr-bit/Aureon.git
cd Aureon
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the research terminal:

```bash
streamlit run app.py
```

---

## Testing and Reproducibility

AUREON includes automated financial analytics testing through GitHub Actions.

Portfolio simulations use a fixed random seed to support reproducibility under identical inputs.

The research framework uses chronological data separation to reduce look-ahead bias during historical strategy evaluation.

---

## Assumptions and Limitations

- 252 trading days per year.
- Configurable, constant risk-free rate.
- Long-only portfolios without leverage.
- Daily rebalancing without transaction costs or taxes.
- Potential survivorship and selection bias.
- Sensitivity to historical return and covariance estimates.
- Potential inaccuracies or gaps in market data.
- Historical performance does not guarantee future results.
- Repeated tuning against test results may compromise out-of-sample validity.

AUREON is an educational research platform and is not an investment recommendation service.

---

## Author

**Amulya**

B.Com — Financial Technology and Data Analytics

Manipal

Research interests: Portfolio Management, Investment Strategy, Quantitative Finance and Financial Analytics.

---

*AUREON — Quantitative Investment Intelligence.*

