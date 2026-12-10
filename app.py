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

ACCENT = "#B8ACDF"
BG = "#101014"
PANEL = "#19191F"
IVORY = "#E8E8EC"

COLORS = [
    "#B8ACDF", "#829B91", "#8495B7",
    "#C18D96", "#9383B8", "#C1A586",
    "#A0A0AE"
]

# VISUAL IDENTITY

st.markdown("""
<style>
.stApp {background:#101014;color:#E8E8EC;}
.block-container {max-width:1440px;padding:2.4rem 3rem 3rem;}
[data-testid="stSidebar"] {background:#15151B;border-right:1px solid #303039;}
[data-testid="stSidebar"] .block-container {padding-top:1.5rem;}
[data-testid="stMetric"] {background:#19191F;border:1px solid #303039;border-radius:8px;padding:14px 16px;min-width:0;}
[data-testid="stMetricValue"] {color:#E8E8EC;font-size:clamp(1.1rem,2vw,1.65rem);font-variant-numeric:tabular-nums;}
[data-testid="stMetricLabel"] p {font-size:.79rem;color:#A0A0AE;white-space:normal;}
h1,h2,h3 {color:#E8E8EC!important;font-weight:600!important;letter-spacing:-.025em;}
h1 {font-size:2rem!important;} h2 {font-size:1.5rem!important;} h3 {font-size:1.15rem!important;}
.stCaption, [data-testid="stCaptionContainer"] {color:#A0A0AE;}
.stButton button,.stDownloadButton button {border-radius:6px;border-color:#393944;}
[data-testid="stDataFrame"] {border:1px solid #303039;border-radius:7px;}
.aureon-brand {font-size:2.2rem;font-weight:650;letter-spacing:-.065em;color:#E8E8EC;line-height:1.1;}
.aureon-subtitle {font-size:.85rem;color:#A0A0AE;margin:8px 0 20px;}
.eyebrow {font-size:.68rem;letter-spacing:.16em;color:#B8ACDF;font-weight:600;margin-bottom:10px;}
[data-baseweb="tag"] {background:#343044!important;color:#E8E8EC!important;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:6px;}
@media(max-width:700px){.block-container{padding:1.5rem 1rem;}}

.stApp, .stApp p, .stApp label, .stApp button, .stApp input {font-family: Arial, Helvetica, sans-serif;}
.stApp h1, .stApp h2 {font-family: Georgia, "Times New Roman", serif!important;font-weight:400!important;letter-spacing:-.025em;}
.stApp h3 {font-family:Arial,Helvetica,sans-serif!important;font-weight:500!important;letter-spacing:0;}
.aureon-brand {font-family:Georgia,"Times New Roman",serif;font-weight:400;letter-spacing:-.055em;font-size:2.5rem;}
.aureon-subtitle {font-size:.72rem;letter-spacing:.10em;text-transform:uppercase;margin:5px 0 22px;color:#AAA7B3;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:0;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.35rem;}
[data-testid="stSidebar"] [data-testid="stButton"] button {min-height:34px;padding:5px 12px;border:0;border-radius:3px;justify-content:flex-start;background:transparent;color:#C5C3CE;box-shadow:none;}
[data-testid="stSidebar"] [data-testid="stButton"] button p {font-size:.86rem;font-weight:400;}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {background:#292633;color:#D4C9F1;border-left:2px solid #B8ACDF;}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {background:#25232D;color:#E8E8EC;}
.nav-label,.settings-label {font-size:.67rem;text-transform:uppercase;letter-spacing:.14em;color:#A5A2B0;font-weight:500;}
.settings-label {border-top:1px solid #303039;padding-top:15px;margin:15px 0 7px;}
.sidebar-rule {border-top:1px solid #303039;margin:12px 0 6px;}
[data-testid="stSidebar"] [data-baseweb="tag"] {background:#343044!important;color:#E8E8EC!important;border-radius:3px;}
[data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] p {font-size:1.35rem;}

.nav-label {display:block;line-height:1.5;padding:4px 0 8px;margin:0;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.55rem;}
[data-testid="stSidebar"] [data-testid="stButton"] button {justify-content:flex-start!important;text-align:left!important;}
[data-testid="stSidebar"] [data-testid="stButton"] button [data-testid="stMarkdownContainer"] {width:100%;text-align:left!important;}
[data-testid="stSidebar"] [data-testid="stButton"] button p {text-align:left!important;margin:0;}
.aureon-subtitle {margin-bottom:10px;}
</style>
""", unsafe_allow_html=True)


def style_chart(fig, height=430):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(family="Arial, Helvetica, sans-serif", color=IVORY, size=12),
        colorway=COLORS,
        height=height,
        margin=dict(l=24, r=24, t=24, b=65),
        legend=dict(
            orientation="h",
            y=-0.20
        ),
        hovermode="closest",
        hoverlabel=dict(bgcolor=PANEL, font_color=IVORY)
    )

    fig.update_xaxes(gridcolor="#292932")
    fig.update_yaxes(gridcolor="#292932")

    return fig


def show_chart(fig, height=430):
    st.plotly_chart(
        style_chart(fig, height),
        use_container_width=True,
        theme=None,
        config={"displaylogo": False, "scrollZoom": False}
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

pages = ["Market Overview", "Risk Intelligence", "Portfolio Lab", "Backtesting", "Methodology"]
if "research_page" not in st.session_state:
    st.session_state.research_page = pages[0]

with st.sidebar:
    st.markdown('<div class="aureon-brand">aureon.</div><div class="aureon-subtitle">Investment research</div>', unsafe_allow_html=True)
    st.markdown('<div class="nav-label">Workspace</div>', unsafe_allow_html=True)
    for module in pages:
        st.button(module, key=f"nav_{module}", type="primary" if st.session_state.research_page == module else "secondary", use_container_width=True, on_click=lambda name=module: st.session_state.update(research_page=name))
    st.markdown('<div class="settings-label">Research settings</div>', unsafe_allow_html=True)
page = st.session_state.research_page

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

initial_investment = st.sidebar.number_input(
    "Initial investment (USD)",
    min_value=100.0,
    max_value=100000000.0,
    value=10000.0,
    step=1000.0,
    format="%.2f",
    help="Starting capital for historical portfolio simulations."
)

st.sidebar.markdown('<div class="sidebar-rule"></div>', unsafe_allow_html=True)
st.sidebar.caption("BENCHMARK")
st.sidebar.markdown("**SPY · S&P 500 ETF**")

st.sidebar.caption(
    "Historical market data · Yahoo Finance"
)

if st.sidebar.button("Refresh market data"):
    st.cache_data.clear()
    st.rerun()


# HEADER
st.markdown('<div class="eyebrow">AUREON / EQUITY RESEARCH</div>', unsafe_allow_html=True)
st.title(page)
subtitles = {
    "Market Overview": "Historical performance and price trends across your selected equities.",
    "Risk Intelligence": "Compare return, downside risk and diversification.",
    "Portfolio Lab": "Explore the trade-off between estimated return and portfolio risk.",
    "Backtesting": "Evaluate allocation strategies on historical data excluded from training.",
    "Methodology": "Data sources, calculation methods and research limitations."
}
st.caption(subtitles[page])

# TAB 5: METHODOLOGY

if page == "Methodology":

    st.subheader("Research framework")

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

    st.caption("AUREON · Developed by Amulya · Educational research")
    st.stop()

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
best_sharpe = summary["Sharpe Ratio"].dropna().idxmax() if summary["Sharpe Ratio"].notna().any() else None
lowest_risk = summary["Annualized Volatility"].idxmin()

if page == "Market Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Highest annual return", f'{summary.loc[best_return, "Annualized Return"]:.2%}', help=f"{best_return}: highest compounded annual historical return.")
    c1.caption(best_return)
    c2.metric("Highest Sharpe ratio", f'{summary.loc[best_sharpe, "Sharpe Ratio"]:.2f}' if best_sharpe is not None else "N/A", help="Excess return per unit of total volatility.")
    c2.caption(best_sharpe or "Unavailable")
    c3.metric("Lowest volatility", f'{summary.loc[lowest_risk, "Annualized Volatility"]:.2%}', help="Annualised variability of daily returns.")
    c3.caption(lowest_risk)
    c4.metric("Benchmark return", f"{annualized_return(benchmark):.2%}")
    c4.caption("SPY · annualised")
    st.divider()

# TAB 1: MARKET OVERVIEW

if page == "Market Overview":

    st.subheader("Historical equity performance")
    st.caption("Cumulative return shows how much each asset gained or lost over the selected period.")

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
        line=dict(color=ACCENT, width=2)
    ))

    fig.add_trace(go.Scatter(
        x=prices.index,
        y=averages["MA50"][selected],
        name="50-day moving average",
        line=dict(color="#829B91")
    ))

    fig.add_trace(go.Scatter(
        x=prices.index,
        y=averages["MA200"][selected],
        name="200-day moving average",
        line=dict(color="#8495B7")
    ))

    fig.update_yaxes(title="Price (USD)")

    show_chart(fig)

    st.caption(
        "Moving averages smooth historical prices. "
        "They do not predict future performance."
    )


# TAB 2: RISK INTELLIGENCE

if page == "Risk Intelligence":

    st.subheader("Equity performance scorecard")
    with st.expander("How to read these metrics"):
        st.markdown("**Annualised return:** compounded yearly growth.  \n**Volatility:** variability of returns.  \n**Sharpe:** excess return per unit of total risk.  \n**Sortino:** excess return per unit of downside risk.  \n**Drawdown:** decline from a historical peak.  \n**Beta:** sensitivity to benchmark movements.")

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
                    colorscale=["#34584E", ACCENT],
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
                "#19191F",
                ACCENT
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

if page == "Portfolio Lab":

    st.subheader("Portfolio opportunity set")
    st.caption("Each dot represents a possible allocation. The frontier traces the minimum estimated risk for a range of target returns.")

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
                ACCENT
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
            ("Maximum Sharpe", max_w, ACCENT),
            ("Minimum Volatility", min_w, "#829B91")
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

if page == "Backtesting":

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

        wealth = (1 + results).cumprod() * initial_investment

        initial_date = returns.index[split - 1]

        initial = pd.DataFrame(
            [np.full(len(results.columns), initial_investment)],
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



st.divider()

st.caption(
    "AUREON · Quantitative Investment Intelligence | "
    "Developed by Amulya | Financial Research & Analytics"
)
