from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from backtest_engine_v2 import (
    PortfolioBacktestConfig,
    prepare_orders_table,
    prepare_ranking_table,
    prepare_trades_table,
    run_portfolio_backtest,
    summarize_result,
)
from charts import PALETTE, make_drawdown_chart, make_equity_chart, market_colors
from data_loader_v2 import (
    apply_price_adjustment,
    filter_date_range,
    has_adjusted_close,
    load_combined_uploaded_data,
    split_by_ticker,
    universe_date_bounds,
)


DISCLAIMER = "Research tool only. Version2 is a multi-stock portfolio backtester, not investment advice."
UPLOAD_HELP = "Combined CSV columns: ticker, date, open, high, low, close, adj_close, volume."
ROOT = Path(__file__).resolve().parent
PREPARED_CSVS = {
    "Selected 6 CN stocks": ROOT / "sample_data" / "selected_6_cn.csv",
}


@st.cache_data(show_spinner=False)
def cached_combined_upload(file_name: str, file_bytes: bytes) -> pd.DataFrame:
    return load_combined_uploaded_data(file_bytes)


@st.cache_data(show_spinner=False)
def cached_combined_file(path_text: str) -> pd.DataFrame:
    path = Path(path_text)
    return load_combined_uploaded_data(path.read_bytes())


def inject_css(colors: dict[str, str]):
    st.markdown(
        f"""
        <style>
        :root {{
            --bt-green: {PALETTE["green"]};
            --bt-red: {PALETTE["red"]};
            --bt-deep-red: {PALETTE["deep_red"]};
            --bt-accent: {PALETTE["accent"]};
            --bt-ink: {PALETTE["ink"]};
            --bt-muted: {PALETTE["muted"]};
            --bt-grid: {PALETTE["grid"]};
            --bt-up: {colors["up"]};
            --bt-down: {colors["down"]};
        }}
        .stApp {{
            background: #ffffff;
            color: var(--bt-ink);
        }}
        [data-testid="stSidebar"] {{
            background: #fafafa;
            border-right: 1px solid var(--bt-grid);
        }}
        .block-container {{
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1500px;
        }}
        .terminal-header {{
            border: 1px solid var(--bt-grid);
            border-left: 5px solid var(--bt-green);
            padding: 18px 20px;
            background: #fff;
        }}
        .terminal-eyebrow {{
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: .08em;
            color: var(--bt-muted);
            font-weight: 700;
        }}
        .terminal-title {{
            font-size: 26px;
            color: var(--bt-ink);
            font-weight: 760;
            margin-top: 3px;
        }}
        .terminal-meta {{
            margin-top: 10px;
            color: var(--bt-muted);
            font-size: 13px;
        }}
        .notice-card {{
            border: 1px solid var(--bt-grid);
            background: #fffdf5;
            color: #5c4b18;
            padding: 10px 12px;
            font-size: 13px;
        }}
        .kpi-card {{
            border: 1px solid var(--bt-grid);
            background: #fff;
            padding: 13px 14px;
            min-height: 96px;
        }}
        .kpi-label {{
            font-size: 11px;
            color: var(--bt-muted);
            text-transform: uppercase;
            letter-spacing: .05em;
            font-weight: 700;
        }}
        .kpi-value {{
            margin-top: 7px;
            font-size: 24px;
            line-height: 1.1;
            color: var(--bt-ink);
            font-weight: 760;
        }}
        .kpi-detail {{
            margin-top: 8px;
            font-size: 12px;
            color: var(--bt-muted);
        }}
        .trend-up {{
            color: var(--bt-up);
            font-weight: 700;
        }}
        .trend-down {{
            color: var(--bt-down);
            font-weight: 700;
        }}
        .section-caption {{
            color: var(--bt-muted);
            font-size: 13px;
            margin-top: -8px;
            margin-bottom: 8px;
        }}
        .stButton > button {{
            background: var(--bt-green);
            color: white;
            border: 1px solid var(--bt-green);
            border-radius: 4px;
            font-weight: 700;
        }}
        .stButton > button:hover {{
            background: #263c2e;
            border-color: #263c2e;
            color: white;
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid var(--bt-grid);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_money(value: float) -> str:
    return f"${value:,.2f}"


def format_number(value: float) -> str:
    return f"{value:,.2f}"


def trend_class(value: float) -> str:
    return "trend-up" if value >= 0 else "trend-down"


def kpi_card(label: str, value: str, detail: str = "", trend_value: float | None = None):
    detail_class = trend_class(trend_value) if trend_value is not None else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-detail {detail_class}">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def strategy_controls(strategy_name: str) -> dict:
    if strategy_name == "Double MA":
        fast = st.sidebar.slider("Fast MA", 2, 100, 10)
        slow = st.sidebar.slider("Slow MA", 3, 250, 30)
        if fast >= slow:
            st.sidebar.error("Fast MA must be lower than Slow MA.")
        return {"fast_ma": fast, "slow_ma": slow}

    if strategy_name == "RSI":
        oversold = st.sidebar.slider("Oversold", 5, 50, 30)
        overbought = st.sidebar.slider("Overbought", 50, 95, 70)
        if oversold >= overbought:
            st.sidebar.error("Oversold must be lower than overbought.")
        return {
            "rsi_period": st.sidebar.slider("RSI period", 2, 50, 14),
            "oversold": oversold,
            "overbought": overbought,
        }

    fast = st.sidebar.slider("MACD fast", 2, 50, 12)
    slow = st.sidebar.slider("MACD slow", 3, 100, 26)
    if fast >= slow:
        st.sidebar.error("MACD fast must be lower than MACD slow.")
    return {
        "macd_fast": fast,
        "macd_slow": slow,
        "macd_signal": st.sidebar.slider("MACD signal", 2, 50, 9),
    }


def render_header(file_name, ticker_count, strategy_name, start_date, end_date, adjusted, convention):
    adjusted_text = "Adjusted OHLC" if adjusted else "Raw OHLC"
    st.markdown(
        f"""
        <div class="terminal-header">
            <div class="terminal-eyebrow">Version2 / Multi-Stock Portfolio Research</div>
            <div class="terminal-title">Backtrader Portfolio Lab</div>
            <div class="terminal-meta">
                File: <strong>{file_name}</strong> &nbsp;|&nbsp;
                Universe: <strong>{ticker_count}</strong> tickers &nbsp;|&nbsp;
                Strategy: <strong>{strategy_name}</strong> &nbsp;|&nbsp;
                Window: <strong>{start_date}</strong> to <strong>{end_date}</strong> &nbsp;|&nbsp;
                Prices: <strong>{adjusted_text}</strong> &nbsp;|&nbsp;
                Colors: <strong>{convention}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def horizon_controls(min_date, max_date):
    mode = st.sidebar.radio("Time horizon mode", ["Duration Bar", "Exact Date Input"])
    if mode == "Duration Bar":
        horizon = st.sidebar.slider(
            "Testing horizon",
            min_value=min_date,
            max_value=max_date,
            value=(min_date, max_date),
            format="YYYY-MM-DD",
        )
        if isinstance(horizon, tuple) and len(horizon) == 2:
            return horizon[0], horizon[1], mode
        return min_date, max_date, mode

    date_value = st.sidebar.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_value, tuple) and len(date_value) == 2:
        return date_value[0], date_value[1], mode
    return min_date, max_date, mode


def render_upload_empty_state():
    st.markdown(
        """
        <div class="terminal-header">
            <div class="terminal-eyebrow">Version2 / Multi-Stock Portfolio Research</div>
            <div class="terminal-title">Backtrader Portfolio Lab</div>
            <div class="terminal-meta">Upload one combined CSV from the sidebar to begin.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="notice-card">{DISCLAIMER}</div>', unsafe_allow_html=True)
    st.code(
        "ticker,date,open,high,low,close,adj_close,volume\n"
        "AAPL,2024-01-02,185.64,188.44,183.89,185.15,184.73,82488700\n"
        "MSFT,2024-01-02,373.86,375.90,366.77,370.87,369.99,25258600",
        language="csv",
    )


def load_universe_from_sidebar():
    st.sidebar.header("Data")
    st.sidebar.caption(UPLOAD_HELP)
    available_prepared = {name: path for name, path in PREPARED_CSVS.items() if path.exists()}
    source_options = ["Prepared CSV", "Upload CSV"] if available_prepared else ["Upload CSV"]
    source = st.sidebar.radio("Source", source_options, horizontal=True)

    if source == "Prepared CSV":
        selected = st.sidebar.selectbox("Prepared universe", list(available_prepared))
        path = available_prepared[selected]
        st.sidebar.caption(str(path))
        return path.name, cached_combined_file(str(path))

    uploaded_file = st.sidebar.file_uploader("Combined stock CSV", type=["csv", "txt"])
    if uploaded_file is None:
        return None, None

    file_bytes = uploaded_file.getvalue()
    size_mb = len(file_bytes) / 1024 / 1024
    if size_mb > 200:
        st.sidebar.warning(f"Large upload detected: {size_mb:,.0f} MB. Free hosting may be slow.")
    return uploaded_file.name, cached_combined_upload(uploaded_file.name, file_bytes)


def main():
    st.set_page_config(page_title="Backtrader Portfolio Lab V2", layout="wide")

    color_convention = st.sidebar.radio("Market colors", ["US Style", "China Style"], horizontal=True)
    colors = market_colors(color_convention)
    inject_css(colors)

    try:
        file_name, combined_df = load_universe_from_sidebar()
    except Exception as exc:
        st.error(f"Could not load combined CSV: {exc}")
        return

    if combined_df is None:
        render_upload_empty_state()
        return

    use_adjusted_prices = st.sidebar.checkbox(
        "Use adjusted prices",
        value=has_adjusted_close(combined_df),
        help="Adjust Open/High/Low/Close by Adj Close / Close when the CSV includes Adj Close.",
    )
    if use_adjusted_prices:
        combined_df = apply_price_adjustment(combined_df)

    min_date, max_date = universe_date_bounds(combined_df)

    st.sidebar.header("Backtest")
    start_date, end_date, horizon_mode = horizon_controls(min_date, max_date)

    starting_cash = st.sidebar.number_input("Starting cash", min_value=100.0, value=100000.0, step=10000.0)
    commission = st.sidebar.number_input("Commission", min_value=0.0, value=0.001, step=0.0005, format="%.4f")

    st.sidebar.header("Strategy")
    strategy_name = st.sidebar.selectbox("Strategy", ["Double MA", "RSI", "MACD"])
    params = strategy_controls(strategy_name)

    st.sidebar.header("Portfolio Limits")
    max_holdings = st.sidebar.slider("Max holdings", 1, 50, 20)
    max_position_pct = st.sidebar.slider("Max position % per stock", 1, 50, 5)
    max_total_invested_pct = st.sidebar.slider("Max total invested %", 1, 100, 95)
    initial_pct = st.sidebar.slider("Initial buy % per stock", 1, 50, 5)

    st.sidebar.header("Scaling")
    scaling_enabled = st.sidebar.checkbox("Enable add/reduce rules", value=True)
    scale_ma_period = st.sidebar.slider("Scaling MA period", 2, 250, 20)
    confirm_days = st.sidebar.slider("Confirmation days", 1, 20, 3)
    add_pct = st.sidebar.slider("Add % per stock", 1, 25, 2)
    reduce_pct = st.sidebar.slider("Reduce % of position", 1, 100, 20)
    add_cooldown = st.sidebar.slider("Add cooldown days", 0, 60, 5)

    filtered_df = filter_date_range(combined_df, start_date, end_date)
    if filtered_df.empty:
        st.warning("No rows are available in the selected date range.")
        return

    horizon_days = (end_date - start_date).days
    st.sidebar.caption(
        f"Selected horizon: {start_date} to {end_date} | "
        f"{horizon_days:,} calendar days | {len(filtered_df):,} rows"
    )

    try:
        universe = split_by_ticker(filtered_df)
    except Exception as exc:
        st.error(f"Could not build ticker universe: {exc}")
        return

    render_header(file_name, len(universe), strategy_name, start_date, end_date, use_adjusted_prices, color_convention)
    st.markdown(f'<div class="notice-card">{DISCLAIMER}</div>', unsafe_allow_html=True)

    run_clicked = st.sidebar.button("Run portfolio backtest", type="primary", use_container_width=True)
    if not run_clicked:
        cols = st.columns(4)
        with cols[0]:
            kpi_card("Tickers", f"{len(universe)}", "Maximum supported: 50")
        with cols[1]:
            kpi_card("Rows", f"{len(filtered_df):,}", f"{start_date} to {end_date}")
        with cols[2]:
            kpi_card("Default Limit", f"{max_holdings} holdings", f"{max_position_pct}% max per stock")
        with cols[3]:
            kpi_card("Allocation", "Equal weight", "Daily signal evaluation")
        st.dataframe(
            pd.DataFrame(
                [{"ticker": ticker, "rows": len(df), "start": df.index.min().date(), "end": df.index.max().date()} for ticker, df in universe.items()]
            ),
            use_container_width=True,
            hide_index=True,
        )
        return

    config = PortfolioBacktestConfig(
        strategy_name=strategy_name,
        starting_cash=starting_cash,
        commission=commission,
        initial_pct=initial_pct,
        scaling_enabled=scaling_enabled,
        scale_ma_period=scale_ma_period,
        confirm_days=confirm_days,
        add_pct=add_pct,
        reduce_pct=reduce_pct,
        max_holdings=max_holdings,
        max_position_pct=max_position_pct,
        max_total_invested_pct=max_total_invested_pct,
        add_cooldown=add_cooldown,
        params=params,
    )

    with st.spinner("Running multi-stock portfolio backtest..."):
        try:
            result = run_portfolio_backtest(universe, config)
        except Exception as exc:
            st.error(f"Portfolio backtest failed: {exc}")
            return

    summary = summarize_result(result)
    kpi_cols = st.columns(6)
    with kpi_cols[0]:
        kpi_card("Final Value", format_money(summary["final_value"]), f"{summary['return_pct']:.2f}% return", summary["return_pct"])
    with kpi_cols[1]:
        kpi_card("Net PnL", format_money(summary["pnl"]), "After commission", summary["pnl"])
    with kpi_cols[2]:
        kpi_card("Max Drawdown", format_money(summary["max_drawdown"]), f"{summary['max_drawdown_pct']:.2f}%", summary["max_drawdown"])
    with kpi_cols[3]:
        kpi_card("Holdings", str(summary["current_holdings"]), f"Limit {max_holdings}")
    with kpi_cols[4]:
        kpi_card("Orders", str(summary["executed_orders"]), f"{summary['closed_trades']} closed trades")
    with kpi_cols[5]:
        kpi_card("Win Rate", f"{summary['win_rate']:.1f}%", f"PF {format_number(summary['profit_factor'])}")

    tabs = st.tabs(["Portfolio Charts", "Signals", "Holdings", "Orders", "Closed Trades", "Ranking", "Run Configuration"])

    with tabs[0]:
        left, right = st.columns(2)
        with left:
            st.plotly_chart(make_equity_chart(result["equity"], colors), use_container_width=True)
        with right:
            st.plotly_chart(make_drawdown_chart(result["equity"], colors), use_container_width=True)
        if not result["equity"].empty:
            st.dataframe(result["equity"], use_container_width=True, hide_index=True)

    with tabs[1]:
        if result["signals"].empty:
            st.info("No final signals were recorded.")
        else:
            st.dataframe(result["signals"].sort_values("ticker"), use_container_width=True, hide_index=True)

    with tabs[2]:
        if result["holdings"].empty:
            st.info("No open holdings remain at the end of the run.")
        else:
            st.dataframe(
                result["holdings"].sort_values("portfolio_pct", ascending=False),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "avg_price": st.column_config.NumberColumn(format="$%.2f"),
                    "last_price": st.column_config.NumberColumn(format="$%.2f"),
                    "market_value": st.column_config.NumberColumn(format="$%.2f"),
                    "portfolio_pct": st.column_config.NumberColumn(format="%.2f%%"),
                    "unrealized_pnl": st.column_config.NumberColumn(format="$%.2f"),
                },
            )

    with tabs[3]:
        orders_table = prepare_orders_table(result["orders"])
        if orders_table.empty:
            st.info("No orders were created for this configuration.")
        else:
            executed_only = st.checkbox("Show executed orders only", value=True)
            visible = orders_table[orders_table["status"] == "EXECUTE"] if executed_only else orders_table
            st.dataframe(
                visible,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "price": st.column_config.NumberColumn(format="$%.2f"),
                    "value": st.column_config.NumberColumn(format="$%.2f"),
                    "commission": st.column_config.NumberColumn(format="$%.2f"),
                    "portfolio_value": st.column_config.NumberColumn(format="$%.2f"),
                },
            )

    with tabs[4]:
        trades_table = prepare_trades_table(result["trades"])
        if trades_table.empty:
            st.info("No closed trades were produced for this configuration.")
        else:
            st.dataframe(
                trades_table,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "gross_pnl": st.column_config.NumberColumn(format="$%.2f"),
                    "net_pnl": st.column_config.NumberColumn(format="$%.2f"),
                    "cumulative_net_pnl": st.column_config.NumberColumn(format="$%.2f"),
                },
            )

    with tabs[5]:
        ranking = prepare_ranking_table(result["trades"], result["holdings"])
        if ranking.empty:
            st.info("No realized or open-position PnL is available yet.")
        else:
            st.dataframe(
                ranking,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "net_pnl": st.column_config.NumberColumn(format="$%.2f"),
                    "unrealized_pnl": st.column_config.NumberColumn(format="$%.2f"),
                    "market_value": st.column_config.NumberColumn(format="$%.2f"),
                    "total_pnl": st.column_config.NumberColumn(format="$%.2f"),
                    "win_rate": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )

    with tabs[6]:
        st.json(
            {
                "file": file_name,
                "tickers": len(universe),
                "rows": len(filtered_df),
                "strategy": strategy_name,
                "strategy_parameters": params,
                "starting_cash": starting_cash,
                "commission": commission,
                "use_adjusted_prices": use_adjusted_prices,
                "color_convention": color_convention,
                "time_horizon_mode": horizon_mode,
                "start_date": str(start_date),
                "end_date": str(end_date),
                "horizon_days": horizon_days,
                "max_holdings": max_holdings,
                "max_position_pct": max_position_pct,
                "max_total_invested_pct": max_total_invested_pct,
                "initial_pct": initial_pct,
                "scaling_enabled": scaling_enabled,
                "scale_ma_period": scale_ma_period,
                "confirmation_days": confirm_days,
                "add_pct": add_pct,
                "reduce_pct": reduce_pct,
                "add_cooldown_days": add_cooldown,
            }
        )


if __name__ == "__main__":
    main()
