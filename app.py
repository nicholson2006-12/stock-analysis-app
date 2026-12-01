import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stock & Portfolio Analysis", layout="wide")
st.title("Stock Analysis and Portfolio Dashboard")
st.caption("For educational purposes only—not financial advice.")

TRADING_DAYS = 252


@st.cache_data(ttl=3600)
def get_close_prices(ticker: str, period: str) -> pd.Series:
    """Download adjusted daily closing prices for one ticker."""
    history = yf.Ticker(ticker).history(
        period=period,
        interval="1d",
        auto_adjust=True,
    )

    if history.empty or "Close" not in history:
        raise ValueError(f"No price data was returned for {ticker}.")

    prices = history["Close"].dropna()
    prices.name = ticker.upper()
    return prices


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Calculate RSI using Wilder's exponentially smoothed average gains/losses."""
    changes = prices.diff()
    gains = changes.clip(lower=0)
    losses = -changes.clip(upper=0)

    average_gain = gains.ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()
    average_loss = losses.ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()

    relative_strength = average_gain / average_loss
    return 100 - (100 / (1 + relative_strength))


def analyze_stock(prices: pd.Series) -> dict:
    daily_returns = prices.pct_change().dropna()

    current_price = float(prices.iloc[-1])
    ma20 = float(prices.rolling(20).mean().iloc[-1])
    ma50 = float(prices.rolling(50).mean().iloc[-1])
    rsi = float(calculate_rsi(prices).iloc[-1])

    # The assignment asks for 20-day annualized volatility.
    volatility_20d = float(daily_returns.rolling(20).std().iloc[-1] * np.sqrt(TRADING_DAYS))

    if current_price > ma20 > ma50:
        trend = "Strong Uptrend"
    elif current_price < ma20 < ma50:
        trend = "Strong Downtrend"
    else:
        trend = "Mixed Trend"

    if rsi > 70:
        rsi_label = "Overbought"
    elif rsi < 30:
        rsi_label = "Oversold"
    else:
        rsi_label = "Neutral"

    if volatility_20d > 0.40:
        volatility_label = "High"
    elif volatility_20d > 0.25:
        volatility_label = "Medium"
    else:
        volatility_label = "Low"

    # Simple, transparent classroom heuristic combining the indicators.
    score = 0
    score += 1 if trend == "Strong Uptrend" else -1 if trend == "Strong Downtrend" else 0
    score += 1 if rsi_label == "Oversold" else -1 if rsi_label == "Overbought" else 0
    score -= 1 if volatility_label == "High" else 0

    recommendation = "Buy" if score >= 2 else "Sell" if score <= -2 else "Hold"

    return {
        "Current price": current_price,
        "20-day moving average": ma20,
        "50-day moving average": ma50,
        "Trend": trend,
        "14-day RSI": rsi,
        "RSI interpretation": rsi_label,
        "20-day annualized volatility": volatility_20d,
        "Volatility classification": volatility_label,
        "Recommendation": recommendation,
    }


def money(value: float) -> str:
    return f"${value:,.2f}"


def pct(value: float) -> str:
    return f"{value:.2%}"


# -------------------- Part 1: Individual stock --------------------

st.header("Part 1: Individual Stock Analysis")

stock_ticker = st.text_input("Stock ticker", value="AAPL").strip().upper()

if st.button("Analyze stock"):
    if not stock_ticker:
        st.error("Enter a stock ticker.")
    else:
        try:
            stock_prices = get_close_prices(stock_ticker, "6mo")
            results = analyze_stock(stock_prices)

            left, right = st.columns([1, 2])

            with left:
                st.subheader(f"{stock_ticker} results")
                st.metric("Current price", money(results["Current price"]))
                st.metric("20-day moving average", money(results["20-day moving average"]))
                st.metric("50-day moving average", money(results["50-day moving average"]))
                st.write(f"**Trend:** {results['Trend']}")
                st.metric("14-day RSI", f"{results['14-day RSI']:.2f}")
                st.write(f"**RSI interpretation:** {results['RSI interpretation']}")
                st.metric(
                    "20-day annualized volatility",
                    pct(results["20-day annualized volatility"]),
                )
                st.write(f"**Volatility:** {results['Volatility classification']}")
                st.subheader(f"Classroom recommendation: {results['Recommendation']}")

            with right:
                chart_data = pd.DataFrame(
                    {
                        "Closing price": stock_prices,
                        "20-day MA": stock_prices.rolling(20).mean(),
                        "50-day MA": stock_prices.rolling(50).mean(),
                    }
                )
                st.line_chart(chart_data)

            st.write(
                f"**Interpretation:** {stock_ticker} is showing a **{results['Trend'].lower()}**. "
                f"The RSI is **{results['RSI interpretation'].lower()}** and the recent "
                f"annualized volatility is **{results['Volatility classification'].lower()}**. "
                f"Using the app's simple combined-indicator rule, the result is "
                f"**{results['Recommendation']}**. This rule is an educational example, "
                "not a guarantee of future performance."
            )

        except Exception as error:
            st.error(f"Could not analyze {stock_ticker}: {error}")


# -------------------- Part 2: Portfolio dashboard --------------------

st.header("Part 2: Portfolio Performance Dashboard")
st.write("Enter exactly five tickers and five weights. The weights must sum to 1.00.")

tickers_input = st.text_input(
    "Five portfolio tickers, comma-separated",
    value="AAPL,MSFT,NVDA,AMZN,GOOGL",
)
weights_input = st.text_input(
    "Corresponding weights, comma-separated",
    value="0.20,0.20,0.20,0.20,0.20",
)
benchmark_ticker = st.text_input("Benchmark ETF", value="SPY").strip().upper()
risk_free_rate = st.number_input(
    "Annual risk-free rate for Sharpe ratio (%)",
    min_value=0.0,
    max_value=30.0,
    value=0.0,
    step=0.25,
) / 100

if st.button("Analyze portfolio"):
    try:
        tickers = [ticker.strip().upper() for ticker in tickers_input.split(",")]
        weights = [float(weight.strip()) for weight in weights_input.split(",")]

        if len(tickers) != 5 or len(weights) != 5:
            raise ValueError("Provide exactly five tickers and five weights.")
        if len(set(tickers)) != 5:
            raise ValueError("Each portfolio ticker must be different.")
        if any(weight < 0 for weight in weights):
            raise ValueError("Weights cannot be negative.")
        if not np.isclose(sum(weights), 1.0, atol=0.001):
            raise ValueError(f"Weights must sum to 1.00; your weights sum to {sum(weights):.3f}.")
        if benchmark_ticker in tickers:
            st.warning("The benchmark is also in the portfolio.")

        # Download prices and align dates so returns are comparable.
        price_series = [get_close_prices(ticker, "1y") for ticker in tickers]
        price_series.append(get_close_prices(benchmark_ticker, "1y"))
        prices = pd.concat(price_series, axis=1, join="inner").dropna()

        if len(prices) < 2:
            raise ValueError("Not enough overlapping price data to calculate returns.")

        returns = prices.pct_change().dropna()
        portfolio_returns = returns[tickers].mul(weights, axis=1).sum(axis=1)
        benchmark_returns = returns[benchmark_ticker]

        portfolio_total = float((1 + portfolio_returns).prod() - 1)
        benchmark_total = float((1 + benchmark_returns).prod() - 1)
        difference = portfolio_total - benchmark_total

        portfolio_volatility = float(portfolio_returns.std() * np.sqrt(TRADING_DAYS))
        benchmark_volatility = float(benchmark_returns.std() * np.sqrt(TRADING_DAYS))

        portfolio_sharpe = (
            (portfolio_returns.mean() * TRADING_DAYS - risk_free_rate)
            / portfolio_volatility
            if portfolio_volatility != 0
            else np.nan
        )

        st.subheader("Portfolio metrics")
        metrics = pd.DataFrame(
            {
                "Portfolio": [
                    pct(portfolio_total),
                    pct(portfolio_volatility),
                    f"{portfolio_sharpe:.2f}",
                ],
                benchmark_ticker: [
                    pct(benchmark_total),
                    pct(benchmark_volatility),
                    "—",
                ],
            },
            index=["Total return", "Annualized volatility", "Sharpe ratio"],
        )
        st.dataframe(metrics, use_container_width=True)

        relative_result = "outperformed" if difference > 0 else "underperformed"
        risk_result = "more volatile" if portfolio_volatility > benchmark_volatility else "less volatile"

        st.write(
            f"**Relative performance:** The portfolio {relative_result} "
            f"{benchmark_ticker} by **{pct(abs(difference))}** over the period."
        )
        st.write(
            f"**Risk comparison:** The portfolio was **{risk_result}** than "
            f"{benchmark_ticker} based on annualized volatility."
        )
        st.write(
            f"**Sharpe interpretation:** The portfolio Sharpe ratio is "
            f"**{portfolio_sharpe:.2f}**. A higher positive Sharpe ratio generally "
            "means more return per unit of risk over this period; interpretation depends "
            "on the time period and assumptions."
        )

        portfolio_growth = (1 + portfolio_returns).cumprod()
        benchmark_growth = (1 + benchmark_returns).cumprod()
        growth_chart = pd.DataFrame(
            {
                "Portfolio": portfolio_growth,
                benchmark_ticker: benchmark_growth,
            }
        )
        st.subheader("Growth of $1 invested")
        st.line_chart(growth_chart)

        weight_table = pd.DataFrame({"Ticker": tickers, "Weight": weights})
        st.subheader("Portfolio weights")
        st.dataframe(weight_table, use_container_width=True)

    except Exception as error:
        st.error(f"Could not analyze the portfolio: {error}")
