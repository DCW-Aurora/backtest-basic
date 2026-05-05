from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


PALETTE = {
    "green": "#35523E",
    "deep_red": "#6B0403",
    "red": "#D23830",
    "accent": "#FFE4A3",
    "ink": "#1F2933",
    "muted": "#68717A",
    "grid": "#E5E7EB",
    "panel": "#FFFFFF",
}


def market_colors(convention: str) -> dict[str, str]:
    if convention == "China Style":
        return {
            "up": PALETTE["red"],
            "down": PALETTE["green"],
            "buy": PALETTE["red"],
            "sell": PALETTE["green"],
            "add": PALETTE["deep_red"],
            "reduce": PALETTE["green"],
        }
    return {
        "up": PALETTE["green"],
        "down": PALETTE["red"],
        "buy": PALETTE["green"],
        "sell": PALETTE["red"],
        "add": PALETTE["green"],
        "reduce": PALETTE["deep_red"],
    }


def apply_institutional_layout(fig: go.Figure, height: int):
    fig.update_layout(
        height=height,
        paper_bgcolor=PALETTE["panel"],
        plot_bgcolor=PALETTE["panel"],
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", color=PALETTE["ink"], size=12),
        margin=dict(l=8, r=8, t=28, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=PALETTE["grid"], zeroline=False, linecolor=PALETTE["grid"])
    fig.update_yaxes(gridcolor=PALETTE["grid"], zeroline=False, linecolor=PALETTE["grid"])
    return fig


def make_price_chart(df: pd.DataFrame, orders: pd.DataFrame, colors: dict[str, str]):
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Price",
            increasing_line_color=colors["up"],
            increasing_fillcolor=colors["up"],
            decreasing_line_color=colors["down"],
            decreasing_fillcolor=colors["down"],
        )
    )

    if not orders.empty:
        executed = orders[orders["status"] == "EXECUTE"].copy()
        marker_styles = {
            "BUY": ("triangle-up", colors["buy"]),
            "ADD": ("triangle-up", colors["add"]),
            "REDUCE": ("triangle-down", colors["reduce"]),
            "SELL": ("triangle-down", colors["sell"]),
        }
        for action, (symbol, color) in marker_styles.items():
            rows = executed[executed["action"] == action]
            if rows.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=rows["date"],
                    y=rows["price"],
                    mode="markers",
                    marker=dict(symbol=symbol, color=color, size=12, line=dict(width=1, color="white")),
                    name=action,
                    customdata=rows[["size", "commission", "portfolio_value"]],
                    hovertemplate=(
                        f"{action}<br>%{{x}}<br>"
                        "price=%{y:.2f}<br>"
                        "size=%{customdata[0]}<br>"
                        "commission=%{customdata[1]:.2f}<br>"
                        "portfolio=%{customdata[2]:.2f}<extra></extra>"
                    ),
                )
            )

    fig.update_layout(xaxis_rangeslider_visible=False)
    return apply_institutional_layout(fig, 560)


def make_equity_chart(equity: pd.DataFrame, colors: dict[str, str]):
    fig = go.Figure()
    if not equity.empty:
        fig.add_trace(
            go.Scatter(
                x=equity["date"],
                y=equity["value"],
                mode="lines",
                name="Equity",
                line=dict(color=colors["up"], width=2),
            )
        )
    return apply_institutional_layout(fig, 280)


def make_drawdown_chart(equity: pd.DataFrame, colors: dict[str, str]):
    fig = go.Figure()
    if not equity.empty and "drawdown_pct" in equity:
        fig.add_trace(
            go.Scatter(
                x=equity["date"],
                y=equity["drawdown_pct"],
                mode="lines",
                name="Drawdown %",
                fill="tozeroy",
                line=dict(color=colors["down"], width=2),
            )
        )
    return apply_institutional_layout(fig, 240)
