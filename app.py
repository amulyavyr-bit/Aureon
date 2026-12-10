import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from analytics import (
    DEFAULT_STOCKS,
    BENCHMARK,
    fetch_data,
    calculate_returns,
    cumulative_returns,
    annualized_return,
    annualized_volatility,
    sharpe_ratio,
    maximum_drawdown,
    drawdown,
    moving_averages,
    correlation_matrix,
    performance_summary,
    simulate_portfolios,
    optimize_portfolio,
    efficient_frontier,
    portfolio_statistics,
    backtest_portfolio
)

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Aureon | Investment Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

GOLD = "#D9C49A"
BG = "#101216"
PANEL = "#191C22"
IVORY = "#F1EDE4"

COLORS = [
    "#D9C49A", "#82A99A", "#879BC1",
    "#B98282", "#B4A0C8", "#C99B71",
    "#A0A5AE"
]

# VISUAL IDENTITY

st.markdown("""
<style>
.stApp {
    background-color: #101216;
    color: #F1EDE4;
}
[data-testid="stSidebar"] {
    background-color: #15181D;
    border-right: 1px solid #30343B;
}
[data-testid="stMetric"] {
    background-color: #191C22;
    border: 1px solid #30343B;
    border-radius: 10px;
    padding: 18px;
}
[data-testid="stMetricValue"] {
    color: #D9C49A;
}
h1, h2, h3 {
    color: #F1EDE4 !important;
    font-weight: 500 !important;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 20px;
}
.stTabs [aria-selected="true"] {
    color: #D9C49A !important;
}
.aureon-brand {
    font-family: Georgia, serif;
    font-size: 42px;
    letter-spacing: 12px;
    color: #D9C49A;
}
.aureon-subtitle {
    font-size: 11px;
    letter-spacing: 4px;
    color: #A0A5AE;
    margin-bottom: 25px;
}
</style>
""", unsafe_allow_html=True)


def style_chart(fig, height=430):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(color=IVORY, size=12),
        colorway=COLORS,
        height=height,
        margin=dict(l=20, r=20, t=45, b=30),
        legend=dict(
            orientation="h",
            y=-0.18
        ),
        hovermode="closest"
    )

    fig.update_xaxes(gridcolor="#292D35")
    fig.update_yaxes(gridcolor="#292D35")

    return fig


def show_chart(fig, height=430):
    st.plotly_chart(
        style_chart(fig, height),
        use_container_width=True
    )


def format_summary(summary):
    return summary.style.format({
        "Annualized Return": "{:.2%}",
        "Annualized Volatility": "{:.2%}",
        "Sharpe Ratio": "{:.2f}",
        "Sortino Ratio": "{:.2f}",
        "Maximum Drawdown": "{:.2%}",
        "Beta": "{:.2f}"
    })


@st.cache_data(ttl=3600, show_spinner=False)
def load_market_data(tickers, start, end):
    return fetch_data(list(tickers), start, end)


@st.cache_data(show_spinner=False)
def portfolio_analysis(returns, rf):
    simulations = simulate_portfolios(
        returns, 10000, rf
    )

    max_sharpe = optimize_portfolio(
        returns, rf
    )

    min_risk = optimize_portfolio(
        returns, rf, "min_volatility"
    )

    frontier = efficient_frontier(returns)

    return simulations, max_sharpe, min_risk, frontier


# SIDEBAR

st.sidebar.markdown("## AUREON")
st.sidebar.caption("RESEARCH TERMINAL")
st.sidebar.divider()

stocks = st.sidebar.multiselect(
    "Equity universe",
    DEFAULT_STOCKS,
    default=DEFAULT_STOCKS
)

today = dt.date.today()

start = st.sidebar.date_input(
    "Start date",
    value=today - dt.timedelta(days=365 * 5),
    max_value=today
)

end = st.sidebar.date_input(
    "End date",
    value=today,
    max_value=today
)

rf = st.sidebar.slider(
    "Annual risk-free rate (%)",
    min_value=0.0,
    max_value=10.0,
    value=4.0,
    step=0.25
) / 100

st.sidebar.divider()
st.sidebar.caption("BENCHMARK")
st.sidebar.markdown("**SPY · S&P 500 ETF**")

st.sidebar.caption(
    "Historical market data · Yahoo Finance"
)

if st.sidebar.button("Refresh market data"):
    st.cache_data.clear()
    st.rerun()


# HEADER

st.markdown(
    '<div class="aureon-brand">AUREON</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="aureon-subtitle">'
    'QUANTITATIVE INVESTMENT INTELLIGENCE'
    '</div>',
    unsafe_allow_html=True
)

if len(stocks) < 2:
    st.warning("Select at least two equities.")
    st.stop()

if start >= end:
    st.error("Start date must precede end date.")
    st.stop()

if (end - start).days < 180:
    st.warning("Select at least six months of data.")
    st.stop()

try:
    with st.spinner("Retrieving historical market data..."):
        prices = load_market_data(
            tuple(stocks + [BENCHMARK]),
            start,
            end + dt.timedelta(days=1)
        )

    all_returns = calculate_returns(prices)
    returns = all_returns[stocks]
    benchmark = all_returns[BENCHMARK]

    summary = performance_summary(
        returns, benchmark, rf
    )

except Exception as error:
    st.error(f"Unable to load market data: {error}")
    st.info("Try a different date range or refresh later.")
    st.stop()

st.caption(
    f"DATA PERIOD: {prices.index[0]:%d %b %Y} — "
    f"{prices.index[-1]:%d %b %Y} | "
    f"{len(returns):,} daily observations | USD"
)


# KEY PERFORMANCE INDICATORS

best_return = summary["Annualized Return"].idxmax()
best_sharpe = summary["Sharpe Ratio"].idxmax()
lowest_risk = summary["Annualized Volatility"].idxmin()

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Highest annualised return",
    best_return,
    f'{summary.loc[best_return, "Annualized Return"]:.2%}'
)

c2.metric(
    "Highest Sharpe ratio",
    best_sharpe,
    f'{summary.loc[best_sharpe, "Sharpe Ratio"]:.2f}'
)

c3.metric(
    "Lowest volatility",
    lowest_risk,
    f'{summary.loc[lowest_risk, "Annualized Volatility"]:.2%}',
    delta_color="off"
)

c4.metric(
    "Benchmark annualised return",
    f"{annualized_return(benchmark):.2%}"
)

st.divider()

tabs = st.tabs([
    "Market Overview",
    "Risk Intelligence",
    "Portfolio Lab",
    "Backtesting",
    "Methodology"
])


# TAB 1: MARKET OVERVIEW

with tabs[0]:

    st.subheader("Historical equity performance")

    cumulative = cumulative_returns(all_returns)

    fig = px.line(
        cumulative * 100,
        labels={
            "value": "Cumulative return (%)",
            "index": "Date",
            "variable": "Asset"
        }
    )

    show_chart(fig)

    st.subheader("Technical trend analysis")

    selected = st.selectbox(
        "Select equity",
        stocks
    )

    averages = moving_averages(prices)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=prices.index,
        y=prices[selected],
        name="Adjusted price",
        line=dict(color=GOLD, width=2)
    ))

    fig.add_trace(go.Scatter(
        x=prices.index,
        y=averages["MA50"][selected],
        name="50-day moving average",
        line=dict(color="#82A99A")
    ))

    fig.add_trace(go.Scatter(
        x=prices.index,
        y=averages["MA200"][selected],
        name="200-day moving average",
        line=dict(color="#879BC1")
    ))

    fig.update_yaxes(title="Price (USD)")

    show_chart(fig)

    st.caption(
        "Moving averages smooth historical prices. "
        "They do not predict future performance."
    )


# TAB 2: RISK INTELLIGENCE

with tabs[1]:

    st.subheader("Equity performance scorecard")

    st.dataframe(
        format_summary(summary),
        use_container_width=True
    )

    st.download_button(
        "Export performance data",
        summary.to_csv(),
        "aureon_equity_metrics.csv",
        "text/csv"
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Risk-return relationship")

        fig = go.Figure(
            data=go.Scatter(
                x=summary["Annualized Volatility"].to_numpy(),
                y=summary["Annualized Return"].to_numpy(),
                text=summary.index.astype(str).tolist(),
                mode="markers+text",
                textposition="top center",
                marker=dict(
                    size=15,
                    color=summary["Sharpe Ratio"].to_numpy(),
                    colorscale=["#34584E", GOLD],
                    showscale=True,
                    colorbar=dict(title="Sharpe Ratio")
                )
            )
        )

        fig.update_layout(
            xaxis_title="Annualized Volatility",
            yaxis_title="Annualized Return"
        )


        fig.update_traces(
            marker=dict(size=15),
            textposition="top center"
        )

        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")

        show_chart(fig, 400)

    with right:
        st.subheader("Asset correlation")

        corr = correlation_matrix(returns)

        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale=[
                "#365D78",
                "#191C22",
                GOLD
            ],
            zmin=-1,
            zmax=1,
            aspect="auto"
        )

        show_chart(fig, 400)

    st.subheader("Historical drawdown")

    fig = px.line(
        drawdown(all_returns) * 100,
        labels={
            "value": "Drawdown (%)",
            "index": "Date",
            "variable": "Asset"
        }
    )

    show_chart(fig)

    st.info(
        "Lower asset correlations can improve "
        "diversification. However, correlations "
        "may increase during market stress."
    )


# TAB 3: PORTFOLIO LAB

with tabs[2]:

    st.subheader("Modern Portfolio Theory")

    st.caption(
        "Full-sample estimates · Long-only portfolios · "
        "10,000 simulated allocations"
    )

    try:
        with st.spinner("Optimising portfolio allocations..."):

            sims, max_w, min_w, frontier = (
                portfolio_analysis(returns, rf)
            )

        fig = px.scatter(
            sims,
            x="Volatility",
            y="Return",
            color="Sharpe Ratio",
            color_continuous_scale=[
                "#263B46",
                "#6F9484",
                GOLD
            ],
            opacity=0.5
        )

        fig.update_traces(
            marker=dict(size=4)
        )

        if not frontier.empty:
            fig.add_trace(go.Scatter(
                x=frontier["Volatility"],
                y=frontier["Return"],
                name="Efficient frontier",
                mode="lines",
                line=dict(color=IVORY, width=3)
            ))

        for name, weights, color in [
            ("Maximum Sharpe", max_w, GOLD),
            ("Minimum Volatility", min_w, "#82A99A")
        ]:

            ret, vol, sr = portfolio_statistics(
                weights.values, returns, rf
            )

            fig.add_trace(go.Scatter(
                x=[vol],
                y=[ret],
                name=name,
                mode="markers",
                marker=dict(
                    size=16,
                    color=color,
                    symbol="diamond"
                )
            ))

        fig.update_xaxes(
            title="Annualised volatility",
            tickformat=".0%"
        )

        fig.update_yaxes(
            title="Estimated annual return",
            tickformat=".0%"
        )

        show_chart(fig, 520)

        left, right = st.columns(2)

        for column, name, weights in [
            (left, "Maximum Sharpe portfolio", max_w),
            (right, "Minimum volatility portfolio", min_w)
        ]:

            with column:
                st.subheader(name)

                allocation = weights[
                    weights > 0.0001
                ]

                fig = px.pie(
                    names=allocation.index,
                    values=allocation.values,
                    hole=0.65,
                    color_discrete_sequence=COLORS
                )

                fig.update_traces(
                    textinfo="label+percent"
                )

                show_chart(fig, 330)

                ret, vol, sr = portfolio_statistics(
                    weights.values, returns, rf
                )

                a, b, c = st.columns(3)

                a.metric("Est. return", f"{ret:.2%}")
                b.metric("Volatility", f"{vol:.2%}")
                c.metric("Sharpe", f"{sr:.2f}")

        allocations = pd.DataFrame({
            "Maximum Sharpe": max_w,
            "Minimum Volatility": min_w
        })

        st.dataframe(
            allocations.style.format("{:.2%}"),
            use_container_width=True
        )

        st.download_button(
            "Export portfolio allocations",
            allocations.to_csv(),
            "aureon_allocations.csv",
            "text/csv"
        )

    except Exception as error:
        st.error(f"Portfolio analysis unavailable: {error}")


# TAB 4: BACKTESTING

with tabs[3]:

    st.subheader("Out-of-sample portfolio validation")

    st.caption(
        "Portfolio weights are estimated using training "
        "data and evaluated on subsequent unseen data."
    )

    train_ratio = st.slider(
        "Training data allocation (%)",
        50, 80, 70, 5
    ) / 100

    try:
        results, train_max, train_min = backtest_portfolio(
            returns,
            benchmark,
            rf,
            train_ratio
        )

        split = int(len(returns) * train_ratio)

        left, right = st.columns(2)

        left.metric(
            "Training observations",
            f"{split:,}"
        )

        right.metric(
            "Testing observations",
            f"{len(results):,}"
        )

        st.caption(
            f"Test period: {results.index[0]:%d %b %Y}"
            f" — {results.index[-1]:%d %b %Y}"
        )

        wealth = (1 + results).cumprod() * 10000

        initial_date = returns.index[split - 1]

        initial = pd.DataFrame(
            [np.full(len(results.columns), 10000)],
            index=[initial_date],
            columns=results.columns
        )

        wealth = pd.concat([initial, wealth])

        fig = px.line(
            wealth,
            labels={
                "value": "Portfolio value (USD)",
                "index": "Date",
                "variable": "Strategy"
            }
        )

        show_chart(fig, 480)

        comparison = pd.DataFrame({
            "Total Return": (
                (1 + results).prod() - 1
            ),
            "Annualized Return": annualized_return(
                results
            ),
            "Annualized Volatility": annualized_volatility(
                results
            ),
            "Sharpe Ratio": sharpe_ratio(results, rf),
            "Maximum Drawdown": maximum_drawdown(
                results
            )
        })

        st.subheader("Strategy comparison")

        st.dataframe(
            comparison.style.format({
                "Total Return": "{:.2%}",
                "Annualized Return": "{:.2%}",
                "Annualized Volatility": "{:.2%}",
                "Sharpe Ratio": "{:.2f}",
                "Maximum Drawdown": "{:.2%}"
            }),
            use_container_width=True
        )

        st.subheader("Training-period allocations")

        st.dataframe(
            pd.DataFrame({
                "Maximum Sharpe": train_max,
                "Minimum Volatility": train_min
            }).style.format("{:.2%}"),
            use_container_width=True
        )

        st.download_button(
            "Export backtest results",
            comparison.to_csv(),
            "aureon_backtest.csv",
            "text/csv"
        )

        st.warning(
            "This backtest assumes daily rebalancing "
            "and excludes transaction costs and taxes. "
            "Historical performance does not guarantee "
            "future results."
        )

    except Exception as error:
        st.error(f"Backtesting unavailable: {error}")


# TAB 5: METHODOLOGY

with tabs[4]:

    st.subheader("Research methodology")

    st.markdown("""
    ### Data
    Adjusted daily closing prices are retrieved from
    Yahoo Finance. Returns are calculated using
    percentage changes between consecutive observations.

    ### Performance metrics
    - Annualised return: compounded historical growth.
    - Volatility: daily standard deviation annualised
      using the square root of 252.
    - Sharpe ratio: annualised excess return relative
      to total volatility.
    - Sortino ratio: excess return relative to
      downside deviation.
    - Beta: covariance with the benchmark divided
      by benchmark variance.
    - Maximum drawdown: largest historical
      peak-to-trough decline.

    ### Portfolio construction
    Aureon applies Modern Portfolio Theory using
    historical mean returns and covariance estimates.

    Portfolio optimisation uses the SLSQP algorithm
    with long-only weights summing to one.

    Monte Carlo simulations generate 10,000 random
    portfolio allocations using a fixed random seed.

    ### Validation
    Historical observations are divided chronologically
    into training and testing periods. Portfolio weights
    are estimated exclusively from the training period.

    ### Assumptions and limitations
    - 252 trading days per year.
    - Constant, configurable risk-free rate.
    - No short selling or leverage.
    - Daily rebalancing without trading costs.
    - Potential survivorship and selection bias.
    - Historical correlations and expected returns
      may not persist.
    - Yahoo Finance data may contain errors or gaps.
    - Repeated tuning against test results can
      compromise out-of-sample validity.

    This platform is an educational research project,
    not an investment recommendation service.
    """)

st.divider()

st.caption(
    "AUREON · Quantitative Investment Intelligence | "
    "Developed by Amulya | Financial Research & Analytics"
)
