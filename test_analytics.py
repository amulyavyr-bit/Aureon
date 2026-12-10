
import unittest
import numpy as np
import pandas as pd

from analytics import (
    calculate_returns,
    cumulative_returns,
    annualized_return,
    annualized_volatility,
    sharpe_ratio,
    sortino_ratio,
    maximum_drawdown,
    calculate_beta,
    optimize_portfolio,
    simulate_portfolios,
    backtest_portfolio
)


class TestAnalytics(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)

        self.returns = pd.DataFrame({
            "AAPL": rng.normal(0.001, 0.02, 252),
            "MSFT": rng.normal(0.0008, 0.015, 252),
            "NVDA": rng.normal(0.0015, 0.03, 252)
        })

    def test_daily_returns(self):
        prices = pd.Series([100, 110, 99])
        result = calculate_returns(prices)
        np.testing.assert_allclose(result, [0.1, -0.1])

    def test_cumulative_returns(self):
        returns = pd.Series([0.1, -0.1])
        self.assertAlmostEqual(
            cumulative_returns(returns).iloc[-1], -0.01
        )

    def test_annualized_return(self):
        returns = pd.Series([0.001] * 252)
        self.assertAlmostEqual(
            annualized_return(returns), 1.001**252 - 1
        )

    def test_volatility(self):
        returns = pd.Series([0.01, -0.01])
        self.assertAlmostEqual(
            annualized_volatility(returns), np.sqrt(0.0002 * 252)
        )

    def test_sharpe_ratio(self):
        returns = pd.Series([0.01, 0.03])
        expected = 0.02 / np.sqrt(0.0002) * np.sqrt(252)
        self.assertAlmostEqual(sharpe_ratio(returns, 0), expected)

    def test_sortino_ratio(self):
        returns = pd.Series([-0.01, 0.03])
        expected = 0.01 / np.sqrt(0.00005) * np.sqrt(252)
        self.assertAlmostEqual(sortino_ratio(returns, 0), expected)

    def test_maximum_drawdown(self):
        returns = pd.Series([0.1, -0.2, 0.05])
        self.assertAlmostEqual(
            maximum_drawdown(returns), -0.2
        )

    def test_beta(self):
        market = pd.Series([0.01, -0.02, 0.03])
        stock = market * 2
        self.assertAlmostEqual(
            calculate_beta(stock, market), 2.0
        )

    def test_portfolio_optimization(self):
        for objective in ["sharpe", "min_volatility"]:
            weights = optimize_portfolio(
                self.returns, objective=objective
            )
            self.assertAlmostEqual(weights.sum(), 1.0)
            self.assertTrue((weights >= -1e-8).all())
            self.assertTrue((weights <= 1 + 1e-8).all())

    def test_monte_carlo(self):
        results = simulate_portfolios(
            self.returns, simulations=1000
        )
        self.assertEqual(len(results), 1000)
        weights = results[self.returns.columns]
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        self.assertTrue((weights >= 0).all().all())

    def test_backtesting(self):
        benchmark = self.returns.mean(axis=1)
        results, max_w, min_w = backtest_portfolio(
            self.returns, benchmark
        )
        split = int(len(self.returns) * 0.7)
        self.assertTrue(
            results.index.equals(self.returns.index[split:])
        )
        training = self.returns.iloc[:split]
        np.testing.assert_allclose(
            max_w, optimize_portfolio(training)
        )
        np.testing.assert_allclose(
            min_w, optimize_portfolio(
                training, objective="min_volatility"
            )
        )


if __name__ == "__main__":
    unittest.main()
