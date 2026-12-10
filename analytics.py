
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

TRADING_DAYS = 252
DEFAULT_STOCKS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META"]
BENCHMARK = "SPY"


# 1. Historical Market Data

def fetch_data(tickers, start, end):
    tickers = list(dict.fromkeys(tickers))

    data = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("No market data available.")

    prices = data["Close"]

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.reindex(columns=tickers)

    missing = prices.columns[prices.isna().all()].tolist()

    if missing:
        raise ValueError(f"Missing data for: {missing}")

    prices = prices.dropna()

    if len(prices) < 30:
        raise ValueError("Insufficient historical data.")

    return prices


# 2. Return Calculations

def calculate_returns(prices):
    return prices.pct_change(fill_method=None).dropna()


def cumulative_returns(returns):
    return (1 + returns).cumprod() - 1


def annualized_return(returns):
    growth = (1 + returns).prod()
    return growth ** (TRADING_DAYS / len(returns)) - 1


def annualized_volatility(returns):
    return returns.std() * np.sqrt(TRADING_DAYS)


def daily_risk_free_rate(risk_free_rate):
    return (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1


# 3. Risk-Adjusted Performance

def sharpe_ratio(returns, risk_free_rate=0.04):
    excess = returns - daily_risk_free_rate(risk_free_rate)
    volatility = returns.std()

    return (
        excess.mean() / volatility.replace(0, np.nan)
    ) * np.sqrt(TRADING_DAYS) if isinstance(
        volatility, pd.Series
    ) else (
        excess.mean() / volatility * np.sqrt(TRADING_DAYS)
        if volatility > 0 else np.nan
    )


def sortino_ratio(returns, risk_free_rate=0.04):
    excess = returns - daily_risk_free_rate(risk_free_rate)
    downside = np.sqrt(excess.clip(upper=0).pow(2).mean())

    if isinstance(downside, pd.Series):
        downside = downside.replace(0, np.nan)
    elif downside == 0:
        return np.nan

    return excess.mean() / downside * np.sqrt(TRADING_DAYS)


def drawdown(returns):
    wealth = (1 + returns).cumprod()
    peak = wealth.cummax().clip(lower=1)
    return wealth / peak - 1


def maximum_drawdown(returns):
    return drawdown(returns).min()


def calculate_beta(stock_returns, market_returns):
    stock, market = stock_returns.align(
        market_returns, join="inner"
    )

    variance = market.var()

    if variance <= 0:
        return np.nan

    return stock.cov(market) / variance


# 4. Technical Indicators

def moving_averages(prices):
    return {
        "MA50": prices.rolling(50).mean(),
        "MA200": prices.rolling(200).mean()
    }


def correlation_matrix(returns):
    return returns.corr()


# 5. Financial Performance Summary

def performance_summary(returns, benchmark_returns,
                        risk_free_rate=0.04):

    summary = pd.DataFrame({
        "Annualized Return": annualized_return(returns),
        "Annualized Volatility": annualized_volatility(returns),
        "Sharpe Ratio": sharpe_ratio(returns, risk_free_rate),
        "Sortino Ratio": sortino_ratio(returns, risk_free_rate),
        "Maximum Drawdown": maximum_drawdown(returns)
    })

    summary["Beta"] = [
        calculate_beta(returns[ticker], benchmark_returns)
        for ticker in returns.columns
    ]

    return summary


# 6. Portfolio Statistics

def portfolio_statistics(weights, returns, risk_free_rate=0.04):

    mean_returns = returns.mean() * TRADING_DAYS
    covariance = returns.cov() * TRADING_DAYS

    expected_return = float(np.dot(weights, mean_returns))

    volatility = np.sqrt(
        max(float(weights.T @ covariance.values @ weights), 0)
    )

    annual_rf = daily_risk_free_rate(
        risk_free_rate
    ) * TRADING_DAYS

    sharpe = (
        (expected_return - annual_rf) / volatility
        if volatility > 0 else np.nan
    )

    return expected_return, volatility, sharpe


# 7. Monte Carlo Portfolio Simulation

def simulate_portfolios(returns, simulations=10000,
                        risk_free_rate=0.04, seed=42):

    rng = np.random.default_rng(seed)

    weights = rng.dirichlet(
        np.ones(returns.shape[1]), size=simulations
    )

    mean_returns = returns.mean().values * TRADING_DAYS
    covariance = returns.cov().values * TRADING_DAYS

    expected_returns = weights @ mean_returns

    volatility = np.sqrt(np.maximum(
        np.einsum("ij,jk,ik->i", weights, covariance, weights),
        0
    ))

    annual_rf = daily_risk_free_rate(
        risk_free_rate
    ) * TRADING_DAYS

    sharpe = np.divide(
        expected_returns - annual_rf,
        volatility,
        out=np.full(simulations, np.nan),
        where=volatility > 0
    )

    results = pd.DataFrame({
        "Return": expected_returns,
        "Volatility": volatility,
        "Sharpe Ratio": sharpe
    })

    for i, ticker in enumerate(returns.columns):
        results[ticker] = weights[:, i]

    return results


# 8. Portfolio Optimization

def optimize_portfolio(returns, risk_free_rate=0.04,
                       objective="sharpe"):

    n = returns.shape[1]
    initial_weights = np.ones(n) / n

    bounds = [(0, 1)] * n

    constraints = [{
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    }]

    def objective_function(weights):
        ret, vol, sharpe = portfolio_statistics(
            weights, returns, risk_free_rate
        )

        if objective == "min_volatility":
            return vol

        return -sharpe if np.isfinite(sharpe) else 1e6

    result = minimize(
        objective_function,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-10}
    )

    if not result.success:
        raise ValueError("Portfolio optimization failed.")

    return pd.Series(result.x, index=returns.columns)


# 9. Efficient Frontier

def efficient_frontier(returns, points=50):

    n = returns.shape[1]
    mean_returns = returns.mean().values * TRADING_DAYS
    covariance = returns.cov().values * TRADING_DAYS

    min_weights = optimize_portfolio(
        returns, objective="min_volatility"
    ).values

    min_return = min_weights @ mean_returns

    targets = np.linspace(
        min_return, mean_returns.max(), points
    )

    frontier = []

    for target in targets:

        constraints = [
            {
                "type": "eq",
                "fun": lambda w: np.sum(w) - 1
            },
            {
                "type": "eq",
                "fun": lambda w, t=target: w @ mean_returns - t
            }
        ]

        result = minimize(
            lambda w: w @ covariance @ w,
            np.ones(n) / n,
            method="SLSQP",
            bounds=[(0, 1)] * n,
            constraints=constraints
        )

        if result.success:
            frontier.append({
                "Return": target,
                "Volatility": np.sqrt(max(result.fun, 0))
            })

    return pd.DataFrame(
        frontier, columns=["Return", "Volatility"]
    )


# 10. Out-of-Sample Backtesting

def backtest_portfolio(returns, benchmark_returns,
                       risk_free_rate=0.04, train_ratio=0.7):

    split = int(len(returns) * train_ratio)

    if split < 30 or len(returns) - split < 20:
        raise ValueError("Insufficient data for backtesting.")

    train = returns.iloc[:split]
    test = returns.iloc[split:]

    optimal_weights = optimize_portfolio(
        train, risk_free_rate
    )

    minimum_risk_weights = optimize_portfolio(
        train, risk_free_rate,
        objective="min_volatility"
    )

    equal_weights = np.ones(returns.shape[1]) / returns.shape[1]

    results = pd.DataFrame({
        "Maximum Sharpe": test @ optimal_weights,
        "Minimum Volatility": test @ minimum_risk_weights,
        "Equal Weight": test @ equal_weights,
        "S&P 500": benchmark_returns.reindex(test.index)
    }).dropna()

    return results, optimal_weights, minimum_risk_weights
