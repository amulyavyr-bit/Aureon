
# AUREON
### Quantitative Investment Intelligence

*Exploring the intersection of financial theory, statistical modelling and computational intelligence.*

AUREON is an interactive quantitative investment research platform designed for equity analysis, portfolio optimisation, risk assessment and out-of-sample strategy validation.

[![Live Terminal](https://img.shields.io/badge/Live%20Terminal-AUREON-CDBA91?style=for-the-badge)](https://aureon-analytics.streamlit.app/)
[![Research Paper](https://img.shields.io/badge/Research-Read%20Paper-CDBA91?style=for-the-badge)](./AUREON_Research_Paper.pdf)
![Python](https://img.shields.io/badge/Python-Quantitative%20Finance-171A20?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Analytics-171A20?style=for-the-badge)

[![Financial Analytics Tests](https://github.com/amulyavyr-bit/Aureon/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/amulyavyr-bit/Aureon/actions/workflows/tests.yml)

---

## Independent Research

### Beyond Returns: An Empirical Evaluation of Portfolio Optimisation in US Technology Equities

**Author:** Amulya Vuyyuru  
**December 2026 | Independent Research**

This study investigates whether mathematically optimised portfolios deliver superior out-of-sample risk-adjusted performance relative to simple diversification and broader market benchmarks.

The research applies Modern Portfolio Theory, constrained numerical optimisation, Monte Carlo simulation and chronological backtesting to six US technology-oriented equities.

[Read the full research paper (PDF)](./AUREON_Research_Paper.pdf)

### Research at a Glance

| Parameter | Specification |
|---|---|
| Research period | 2020–2025 |
| Investment universe | AAPL, MSFT, NVDA, GOOGL, META, AMZN |
| Benchmark | S&P 500 ETF (SPY) |
| Portfolio simulations | 10,000 |
| Training-testing split | 70:30 |
| Initial investment | USD 10,000 |
| Annual risk-free rate | 4% |
| Optimisation framework | Markowitz Mean-Variance |
| Numerical solver | SLSQP |

---

## Empirical Findings

### Out-of-Sample Performance

Testing period: 13 March 2024 – 31 December 2025.

| Strategy | Total Return | Annualised Volatility | Sharpe Ratio | Maximum Drawdown |
|---|---:|---:|---:|---:|
| Maximum Sharpe | **103.01%** | 50.49% | 0.96 | -36.88% |
| Minimum Volatility | 61.16% | 22.04% | **1.14** | -26.36% |
| Equal Weight | 64.95% | 25.22% | 1.07 | -25.12% |
| SPY Benchmark | 35.22% | **16.80%** | 0.85 | **-18.76%** |

### Key Research Insights

- Maximum Sharpe optimisation generated the highest cumulative return but not the highest realised Sharpe ratio.
- Minimum Volatility optimisation achieved the strongest realised risk-adjusted performance.
- The Equal-Weighted Portfolio remained competitive despite its simple allocation methodology.
- Training-period Maximum Sharpe optimisation allocated 100% of capital to NVIDIA, highlighting concentration risk.
- All three equity portfolio strategies outperformed SPY in cumulative returns, but with greater volatility.

> Historical portfolio optimality does not necessarily translate into superior out-of-sample investment performance.

These findings are specific to the selected investment universe, historical period and modelling assumptions. They do not establish statistically significant or persistent strategy superiority.

---

## Research Terminal

AUREON transforms historical equity market data into interactive quantitative research insights.

### Core Research Modules

| Module | Capabilities |
|---|---|
| Market Overview | Historical returns, benchmark comparison and technical trend analysis |
| Risk Intelligence | Volatility, Sharpe ratio, Sortino ratio, beta, correlation and maximum drawdown |
| Portfolio Lab | Modern Portfolio Theory, Monte Carlo simulation and efficient frontier |
| Backtesting | Chronological training-testing separation and strategy validation |
| Methodology | Financial assumptions, mathematical framework and research limitations |

### Financial Analytics

- Compounded annualised returns
- Annualised volatility
- Sharpe and Sortino ratios
- Maximum drawdown
- Market beta
- Asset correlation
- 50-day and 200-day moving averages
- Benchmark-relative performance

### Portfolio Construction

- Maximum Sharpe ratio optimisation
- Minimum volatility optimisation
- Equal-weight allocation
- 10,000 Monte Carlo portfolio simulations
- Dirichlet-distributed portfolio weights
- Efficient frontier construction
- SLSQP constrained numerical optimisation

All optimised portfolios are long-only, fully invested and subject to non-negative allocation constraints.

---

## Mathematical Framework

AUREON implements the Markowitz mean-variance framework using historical arithmetic mean returns and covariance estimates.

### Expected Portfolio Return

$$
E(R_p)=w^T\mu
$$

### Portfolio Volatility

$$
\sigma_p=\sqrt{w^T\Sigma w}
$$

### Sharpe Ratio

$$
S_p=\frac{E(R_p)-R_f}{\sigma_p}
$$

### Portfolio Constraints

$$
\sum_{i=1}^{n}w_i=1,\quad w_i\geq0
$$

---

## Research Methodology

The computational research framework follows a systematic workflow:

1. Historical market data acquisition.
2. Data preparation and daily return calculation.
3. Individual equity performance and risk analysis.
4. Covariance and correlation estimation.
5. Monte Carlo portfolio simulation.
6. Constrained mathematical optimisation.
7. Chronological out-of-sample backtesting.
8. Comparative performance evaluation.

Portfolio weights are estimated exclusively using training-period observations and subsequently evaluated on testing-period data.

The research terminal supports configurable historical periods, risk-free rates, investment capital and training-testing allocations.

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
| yfinance | Historical market data acquisition |
| GitHub Actions | Automated testing |

---

## Repository Structure

```text
Aureon/
├── .github/
│   └── workflows/
├── .streamlit/
├── analytics.py
├── app.py
├── test_analytics.py
├── requirements.txt
├── AUREON_Research_Paper.pdf
├── .gitignore
└── README.md
```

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

Alternatively, access the hosted application:

[Launch AUREON](https://aureon-analytics.streamlit.app/)

---

## Testing and Reproducibility

AUREON incorporates automated financial analytics testing through GitHub Actions.

The research framework supports reproducibility through:

- A modular financial analytics engine.
- Automated unit testing.
- Fixed Monte Carlo random seed of 42.
- Documented research parameters.
- Chronological training-testing separation.
- Explicit modelling assumptions.
- An accompanying independent research paper.

Exact numerical reproduction may depend on historical data revisions and software dependency versions.

---

## Assumptions and Limitations

- 252 trading days per year.
- Configurable, constant risk-free rate.
- Long-only portfolios without leverage.
- Daily rebalancing without transaction costs or taxes.
- Potential survivorship and selection bias.
- Sensitivity to historical return and covariance estimates.
- Potential inaccuracies or gaps in market data.
- A single chronological split in the accompanying research study.
- No formal statistical significance testing.
- Repeated tuning against test results may compromise out-of-sample validity.

AUREON is an educational and independent research platform, not an investment recommendation service.

---

## Future Research Directions

- Rolling-window portfolio optimisation.
- Walk-forward strategy validation.
- Transaction cost modelling.
- Maximum asset allocation constraints.
- Covariance shrinkage and robust optimisation.
- Multi-asset portfolio construction.
- Factor-based investment strategies.

---

## Author

**Amulya Vuyyuru**

B.Com — Financial Technology and Data Analytics  
Manipal Academy of Higher Education

**Research Interests**

Portfolio Management · Investment Strategy · Quantitative Finance · Financial Analytics

---

*AUREON — Quantitative Investment Intelligence.*

*Beyond returns. Understanding risk, allocation and investment performance.*
