from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from backtest_engine import BacktestConfig, prepare_orders_table, prepare_trades_table, run_backtest, summarize_result
from charts import PALETTE, make_drawdown_chart, make_equity_chart, make_price_chart, market_colors
from data_loader import (
    DATASETS,
    apply_price_adjustment,
    filter_date_range,
    has_adjusted_close,
    load_bundled_data,
    load_uploaded_data,
)


DISCLAIMER = "Research tool only. This dashboard is not investment advice and does not place live trades."
UPLOAD_HELP = "Yahoo-style CSV columns: Date, Open, High, Low, Close, Adj Close, Volume."


@st.cache_data(show_spinner=False)
def cached_bundled_data(dataset_name: str) -> pd.DataFrame:
    return load_bundled_data(DATASETS[dataset_name])


@st.cache_data(show_spinner=False)
def cached_uploaded_data(file_name: str, file_bytes: bytes) -> pd.DataFrame:
    return load_uploaded_data(file_bytes)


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
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {{
            color: var(--bt-ink);
            letter-spacing: 0;
        }}
        .block-container {{
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1500px;
        }}
        div[data-testid="stVerticalBlock"] > div:has(.terminal-header),
        div[data-testid="stVerticalBlock"] > div:has(.kpi-card),
        div[data-testid="stVerticalBlock"] > div:has(.notice-card) {{
            gap: 0.55rem;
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
            line-height: 1.12;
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
        div[data-testid="stMetric"] {{
            border: 1px solid var(--bt-grid);
            padding: 12px;
            background: #fff;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px;
            border-bottom: 1px solid var(--bt-grid);
        }}
        .stTabs [data-baseweb="tab"] {{
            background: #fff;
            border: 1px solid var(--bt-grid);
            border-bottom: 0;
            border-radius: 0;
            padding: 9px 14px;
            color: var(--bt-muted);
        }}
        .stTabs [aria-selected="true"] {{
            color: var(--bt-ink);
            box-shadow: inset 0 3px 0 var(--bt-green);
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid var(--bt-grid);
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


def default_date_range(full_df: pd.DataFrame):
    min_date = full_df.index.min().date()
    max_date = full_df.index.max().date()
    return max(date(2003, 1, 1), min_date), min(date(2005, 12, 31), max_date)


def date_range_input(full_df: pd.DataFrame):
    min_date = full_df.index.min().date()
    max_date = full_df.index.max().date()
    value = st.sidebar.date_input(
        "Date range",
        value=default_date_range(full_df),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(value, tuple) and len(value) == 2:
        return value
    return min_date, max_date


def load_data_from_sidebar():
    st.sidebar.header("Data")
    st.sidebar.caption(UPLOAD_HELP)
    data_mode = st.sidebar.radio("Source", ["Bundled CSV", "Upload CSV"], horizontal=True)
    dataset_name = "ORCL 1995-2014"

    if data_mode == "Bundled CSV":
        dataset_name = st.sidebar.selectbox("Dataset", list(DATASETS))
        return dataset_name, cached_bundled_data(dataset_name)

    uploaded_file = st.sidebar.file_uploader("Upload CSV or TXT", type=["csv", "txt"])
    if uploaded_file is None:
        return None, None

    file_bytes = uploaded_file.getvalue()
    size_mb = len(file_bytes) / 1024 / 1024
    if size_mb > 200:
        st.sidebar.warning(f"Large upload detected: {size_mb:,.0f} MB. Free hosting may be slow.")
    return uploaded_file.name, cached_uploaded_data(uploaded_file.name, file_bytes)


def run_details_dict(dataset_name, df, strategy_name, params, settings):
    return {
        "dataset": dataset_name,
        "rows": len(df),
        "strategy": strategy_name,
        "strategy_parameters": params,
        **settings,
    }


def render_header(dataset_name, strategy_name, start_date, end_date, adjusted, convention):
    adjusted_text = "Adjusted OHLC" if adjusted else "Raw OHLC"
    st.markdown(
        f"""
        <div class="terminal-header">
            <div class="terminal-eyebrow">Institutional Terminal / Strategy Research</div>
            <div class="terminal-title">Backtrader Strategy Lab</div>
            <div class="terminal-meta">
                Dataset: <strong>{dataset_name}</strong> &nbsp;|&nbsp;
                Strategy: <strong>{strategy_name}</strong> &nbsp;|&nbsp;
                Window: <strong>{start_date}</strong> to <strong>{end_date}</strong> &nbsp;|&nbsp;
                Prices: <strong>{adjusted_text}</strong> &nbsp;|&nbsp;
                Color convention: <strong>{convention}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Backtrader Strategy Lab", layout="wide")

    color_convention = st.sidebar.radio("Market colors", ["US Style", "China Style"], horizontal=True)
    colors = market_colors(color_convention)
    inject_css(colors)

    try:
        dataset_name, full_df = load_data_from_sidebar()
    except Exception as exc:
        st.error(f"Could not load data: {exc}")
        return

    if full_df is None:
        st.markdown(
            """
            <div class="terminal-header">
                <div class="terminal-eyebrow">Institutional Terminal / Strategy Research</div>
                <div class="terminal-title">Backtrader Strategy Lab</div>
                <div class="terminal-meta">Upload a Yahoo-style CSV from the sidebar to begin.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="notice-card">{DISCLAIMER}</div>', unsafe_allow_html=True)
        return

    if full_df.empty:
        st.error("The selected data has no usable rows.")
        return

    use_adjusted_prices = st.sidebar.checkbox(
        "Use adjusted prices",
        value=has_adjusted_close(full_df),
        help="Adjust Open/High/Low/Close by Adj Close / Close when the CSV includes Adj Close.",
    )
    if use_adjusted_prices:
        full_df = apply_price_adjustment(full_df)

    st.sidebar.header("Backtest")
    start_date, end_date = date_range_input(full_df)
    starting_cash = st.sidebar.number_input("Starting cash", min_value=100.0, value=10000.0, step=1000.0)
    commission = st.sidebar.number_input("Commission", min_value=0.0, value=0.001, step=0.0005, format="%.4f")
    initial_pct = st.sidebar.slider("Initial buy %", 1, 100, 50)

    st.sidebar.header("Strategy")
    strategy_name = st.sidebar.selectbox("Strategy", ["Double MA", "RSI", "MACD"])
    params = strategy_controls(strategy_name)

    st.sidebar.header("Scaling")
    scaling_enabled = st.sidebar.checkbox("Enable add/reduce rules", value=True)
    scale_ma_period = st.sidebar.slider("Scaling MA period", 2, 250, 20)
    confirm_days = st.sidebar.slider("Confirmation days", 1, 20, 3)
    add_pct = st.sidebar.slider("Add %", 1, 100, 20)
    reduce_pct = st.sidebar.slider("Reduce %", 1, 100, 20)
    max_position_pct = st.sidebar.slider("Max position %", 1, 100, 95)
    add_cooldown = st.sidebar.slider("Add cooldown days", 0, 60, 5)

    df = filter_date_range(full_df, start_date, end_date)
    render_header(dataset_name, strategy_name, start_date, end_date, use_adjusted_prices, color_convention)
    st.markdown(f'<div class="notice-card">{DISCLAIMER}</div>', unsafe_allow_html=True)

    if df.empty:
        st.warning("No rows are available in the selected date range.")
        return

    settings = {
        "scaling_enabled": scaling_enabled,
        "scale_ma_period": scale_ma_period,
        "confirmation_days": confirm_days,
        "add_pct": add_pct,
        "reduce_pct": reduce_pct,
        "max_position_pct": max_position_pct,
        "add_cooldown_days": add_cooldown,
        "starting_cash": starting_cash,
        "commission": commission,
        "use_adjusted_prices": use_adjusted_prices,
        "color_convention": color_convention,
    }

    run_clicked = st.sidebar.button("Run backtest", type="primary", use_container_width=True)
    if not run_clicked:
        left, right = st.columns([2, 1])
        with left:
            st.plotly_chart(make_price_chart(df, pd.DataFrame(), colors), use_container_width=True)
        with right:
            st.markdown('<div class="section-caption">Loaded data summary</div>', unsafe_allow_html=True)
            kpi_card("Rows", f"{len(df):,}", f"{df.index.min().date()} to {df.index.max().date()}")
            kpi_card("Open / Close", f"{df['open'].iloc[0]:.2f}", f"Last close {df['close'].iloc[-1]:.2f}")
            kpi_card("Upload Format", "Yahoo CSV", "Date, OHLC, Adj Close, Volume")
        return

    config = BacktestConfig(
        strategy_name=strategy_name,
        starting_cash=starting_cash,
        commission=commission,
        initial_pct=initial_pct,
        scaling_enabled=scaling_enabled,
        scale_ma_period=scale_ma_period,
        confirm_days=confirm_days,
        add_pct=add_pct,
        reduce_pct=reduce_pct,
        max_position_pct=max_position_pct,
        add_cooldown=add_cooldown,
        params=params,
    )

    with st.spinner("Running institutional backtest report..."):
        try:
            result = run_backtest(df, config)
        except Exception as exc:
            st.error(f"Backtest failed: {exc}")
            return

    summary = summarize_result(result)
    action_counts = summary["action_counts"]

    kpi_cols = st.columns(6)
    with kpi_cols[0]:
        kpi_card("Final Value", format_money(summary["final_value"]), f"{summary['return_pct']:.2f}% return", summary["return_pct"])
    with kpi_cols[1]:
        kpi_card("Net PnL", format_money(summary["pnl"]), "Total after commission", summary["pnl"])
    with kpi_cols[2]:
        kpi_card("Max Drawdown", format_money(summary["max_drawdown"]), f"{summary['max_drawdown_pct']:.2f}%", summary["max_drawdown"])
    with kpi_cols[3]:
        kpi_card("Win Rate", f"{summary['win_rate']:.1f}%", f"{summary['closed_trades']} closed trades")
    with kpi_cols[4]:
        kpi_card("Profit Factor", format_number(summary["profit_factor"]), f"Avg {format_money(summary['avg_trade'])}", summary["profit_factor"] - 1)
    with kpi_cols[5]:
        kpi_card("Orders", f"{summary['executed_orders']}", f"B {action_counts.get('BUY', 0)} / A {action_counts.get('ADD', 0)} / R {action_counts.get('REDUCE', 0)} / S {action_counts.get('SELL', 0)}")

    tabs = st.tabs(["Charts", "Orders", "Closed Trades", "Performance", "Run Configuration"])

    with tabs[0]:
        st.markdown('<div class="section-caption">Candlestick workspace with strategy execution markers</div>', unsafe_allow_html=True)
        st.plotly_chart(make_price_chart(df, result["orders"], colors), use_container_width=True)
        lower_left, lower_right = st.columns(2)
        with lower_left:
            st.plotly_chart(make_equity_chart(result["equity"], colors), use_container_width=True)
        with lower_right:
            st.plotly_chart(make_drawdown_chart(result["equity"], colors), use_container_width=True)

    with tabs[1]:
        st.markdown('<div class="section-caption">Order blotter</div>', unsafe_allow_html=True)
        orders_table = prepare_orders_table(result["orders"])
        if orders_table.empty:
            st.info("No orders were created for this configuration.")
        else:
            executed_only = st.checkbox("Show executed orders only", value=True)
            visible_orders = orders_table[orders_table["status"] == "EXECUTE"] if executed_only else orders_table
            st.dataframe(
                visible_orders,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "price": st.column_config.NumberColumn(format="$%.2f"),
                    "value": st.column_config.NumberColumn(format="$%.2f"),
                    "commission": st.column_config.NumberColumn(format="$%.2f"),
                    "portfolio_value": st.column_config.NumberColumn(format="$%.2f"),
                },
            )

    with tabs[2]:
        st.markdown('<div class="section-caption">Closed trade ledger</div>', unsafe_allow_html=True)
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

    with tabs[3]:
        perf_cols = st.columns(4)
        with perf_cols[0]:
            kpi_card("Best Trade", format_money(summary["best_trade"]), "Closed trade net PnL", summary["best_trade"])
        with perf_cols[1]:
            kpi_card("Worst Trade", format_money(summary["worst_trade"]), "Closed trade net PnL", summary["worst_trade"])
        with perf_cols[2]:
            kpi_card("Initial Value", format_money(summary["initial_value"]), "Starting capital")
        with perf_cols[3]:
            kpi_card("Executed Orders", str(summary["executed_orders"]), "Filled order count")
        if not result["equity"].empty:
            st.dataframe(result["equity"], use_container_width=True, hide_index=True)

    with tabs[4]:
        st.json(run_details_dict(dataset_name, df, strategy_name, params, settings))


if __name__ == "__main__":
    main()
