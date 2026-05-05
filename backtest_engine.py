from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import backtrader as bt
import pandas as pd


@dataclass
class BacktestConfig:
    strategy_name: str
    starting_cash: float
    commission: float
    initial_pct: float
    scaling_enabled: bool
    scale_ma_period: int
    confirm_days: int
    add_pct: float
    reduce_pct: float
    max_position_pct: float
    add_cooldown: int
    params: dict[str, Any]


class StrategyMenu(bt.Strategy):
    params = dict(
        strategy_name="Double MA",
        strategy_params=None,
        initial_pct=50.0,
        scaling_enabled=True,
        scale_ma_period=20,
        confirm_days=3,
        add_pct=20.0,
        reduce_pct=20.0,
        max_position_pct=95.0,
        add_cooldown=5,
        order_records=None,
        trade_records=None,
        equity_records=None,
    )

    def __init__(self):
        self.strategy_params = self.p.strategy_params or {}
        self.order = None
        self.last_add_bar = -10**9

        if self.p.strategy_name == "Double MA":
            fast = self.strategy_params.get("fast_ma", 10)
            slow = self.strategy_params.get("slow_ma", 30)
            self.fast_ma = bt.ind.SMA(self.data.close, period=fast)
            self.slow_ma = bt.ind.SMA(self.data.close, period=slow)
            self.main_cross = bt.ind.CrossOver(self.fast_ma, self.slow_ma)
        elif self.p.strategy_name == "RSI":
            period = self.strategy_params.get("rsi_period", 14)
            self.rsi = bt.ind.RSI(self.data.close, period=period)
        elif self.p.strategy_name == "MACD":
            self.macd = bt.ind.MACD(
                self.data.close,
                period_me1=self.strategy_params.get("macd_fast", 12),
                period_me2=self.strategy_params.get("macd_slow", 26),
                period_signal=self.strategy_params.get("macd_signal", 9),
            )
            self.macd_cross = bt.ind.CrossOver(self.macd.macd, self.macd.signal)

        if self.p.scaling_enabled:
            self.scale_ma = bt.ind.SMA(self.data.close, period=self.p.scale_ma_period)

    def next(self):
        self.record_equity()

        if self.order:
            return

        if not self.position:
            if self.entry_signal():
                self.place_buy("BUY", self.p.initial_pct)
            return

        if self.exit_signal():
            self.place_sell("SELL", self.position.size)
            return

        if not self.p.scaling_enabled:
            return

        if self.reduce_condition():
            size = max(1, int(abs(self.position.size) * self.p.reduce_pct / 100.0))
            self.place_sell("REDUCE", min(size, abs(self.position.size)))
            return

        if self.add_condition() and self.can_add_now():
            add_pct = self.available_add_pct()
            if add_pct > 0:
                self.place_buy("ADD", min(self.p.add_pct, add_pct))

    def stop(self):
        self.record_equity()

    def entry_signal(self):
        if self.p.strategy_name == "Double MA":
            return self.main_cross[0] > 0
        if self.p.strategy_name == "RSI":
            oversold = self.strategy_params.get("oversold", 30)
            return self.rsi[0] < oversold and self.rsi[-1] >= oversold
        if self.p.strategy_name == "MACD":
            return self.macd_cross[0] > 0
        return False

    def exit_signal(self):
        if self.p.strategy_name == "Double MA":
            return self.main_cross[0] < 0
        if self.p.strategy_name == "RSI":
            overbought = self.strategy_params.get("overbought", 70)
            return self.rsi[0] > overbought and self.rsi[-1] <= overbought
        if self.p.strategy_name == "MACD":
            return self.macd_cross[0] < 0
        return False

    def add_condition(self):
        if len(self.data) < max(self.p.confirm_days, self.p.scale_ma_period):
            return False
        return all(self.data.close[-idx] > self.scale_ma[-idx] for idx in range(self.p.confirm_days))

    def reduce_condition(self):
        if len(self.data) < max(self.p.confirm_days, self.p.scale_ma_period):
            return False
        return all(self.data.close[-idx] < self.scale_ma[-idx] for idx in range(self.p.confirm_days))

    def can_add_now(self):
        return len(self) - self.last_add_bar >= self.p.add_cooldown

    def current_position_pct(self):
        value = self.broker.getvalue()
        if value <= 0:
            return 0.0
        return abs(self.position.size) * self.data.close[0] / value * 100.0

    def available_add_pct(self):
        return max(0.0, self.p.max_position_pct - self.current_position_pct())

    def place_buy(self, action, pct):
        cash = self.broker.getcash()
        portfolio_value = self.broker.getvalue()
        target_value = min(cash, portfolio_value * pct / 100.0)
        size = int(target_value / self.data.close[0])
        if size <= 0:
            return

        self.order = self.buy(size=size)
        self.order.addinfo(action=action)
        if action == "ADD":
            self.last_add_bar = len(self)
        self.record_order(action, "CREATE", size, self.data.close[0], 0.0, 0.0)

    def place_sell(self, action, size):
        size = int(size)
        if size <= 0:
            return

        self.order = self.sell(size=size)
        self.order.addinfo(action=action)
        self.record_order(action, "CREATE", -size, self.data.close[0], 0.0, 0.0)

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return

        action = getattr(order.info, "action", "ORDER")
        if order.status == order.Completed:
            self.record_order(
                action,
                "EXECUTE",
                order.executed.size,
                order.executed.price,
                order.executed.value,
                order.executed.comm,
            )
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.record_order(action, order.getstatusname(), 0, 0.0, 0.0, 0.0)

        self.order = None

    def notify_trade(self, trade):
        if not trade.isclosed:
            return

        self.p.trade_records.append(
            {
                "date": self.current_date(),
                "gross_pnl": trade.pnl,
                "net_pnl": trade.pnlcomm,
                "bar_len": trade.barlen,
            }
        )

    def record_order(self, action, status, size, price, value, commission):
        self.p.order_records.append(
            {
                "date": self.current_date(),
                "action": action,
                "status": status,
                "size": size,
                "price": price,
                "value": value,
                "commission": commission,
                "position": self.position.size,
                "portfolio_value": self.broker.getvalue(),
            }
        )

    def record_equity(self):
        self.p.equity_records.append(
            {
                "date": self.current_date(),
                "value": self.broker.getvalue(),
                "cash": self.broker.getcash(),
                "position": self.position.size,
            }
        )

    def current_date(self):
        return self.datas[0].datetime.date(0)


def validate_config(config: BacktestConfig):
    if config.strategy_name == "Double MA" and config.params["fast_ma"] >= config.params["slow_ma"]:
        raise ValueError("Fast MA must be lower than Slow MA.")
    if config.strategy_name == "MACD" and config.params["macd_fast"] >= config.params["macd_slow"]:
        raise ValueError("MACD fast period must be lower than MACD slow period.")
    if config.strategy_name == "RSI" and config.params["oversold"] >= config.params["overbought"]:
        raise ValueError("RSI oversold threshold must be lower than overbought threshold.")


def make_feed(df: pd.DataFrame):
    return bt.feeds.PandasData(
        dataname=df,
        datetime=None,
        open="open",
        high="high",
        low="low",
        close="close",
        volume="volume",
        openinterest=None,
    )


def run_backtest(df: pd.DataFrame, config: BacktestConfig):
    validate_config(config)
    if df.empty:
        raise ValueError("No rows are available for the selected date range.")

    order_records: list[dict[str, Any]] = []
    trade_records: list[dict[str, Any]] = []
    equity_records: list[dict[str, Any]] = []

    cerebro = bt.Cerebro()
    cerebro.adddata(make_feed(df))
    cerebro.addstrategy(
        StrategyMenu,
        strategy_name=config.strategy_name,
        strategy_params=config.params,
        initial_pct=config.initial_pct,
        scaling_enabled=config.scaling_enabled,
        scale_ma_period=config.scale_ma_period,
        confirm_days=config.confirm_days,
        add_pct=config.add_pct,
        reduce_pct=config.reduce_pct,
        max_position_pct=config.max_position_pct,
        add_cooldown=config.add_cooldown,
        order_records=order_records,
        trade_records=trade_records,
        equity_records=equity_records,
    )
    cerebro.broker.setcash(config.starting_cash)
    cerebro.broker.setcommission(commission=config.commission)
    cerebro.run()

    equity = pd.DataFrame(equity_records)
    if not equity.empty:
        equity = equity.drop_duplicates("date", keep="last")
        equity = add_drawdown_series(equity)

    return {
        "initial_value": config.starting_cash,
        "final_value": cerebro.broker.getvalue(),
        "orders": pd.DataFrame(order_records),
        "trades": pd.DataFrame(trade_records),
        "equity": equity,
    }


def add_drawdown_series(equity: pd.DataFrame) -> pd.DataFrame:
    equity = equity.copy()
    running_max = equity["value"].astype(float).cummax()
    equity["drawdown"] = equity["value"] - running_max
    equity["drawdown_pct"] = equity["drawdown"] / running_max * 100.0
    return equity


def max_drawdown(equity: pd.DataFrame):
    if equity.empty:
        return 0.0, 0.0
    if "drawdown" not in equity or "drawdown_pct" not in equity:
        equity = add_drawdown_series(equity)
    return float(equity["drawdown"].min()), float(equity["drawdown_pct"].min())


def summarize_result(result: dict[str, Any]) -> dict[str, Any]:
    initial_value = float(result["initial_value"])
    final_value = float(result["final_value"])
    pnl = final_value - initial_value
    return_pct = pnl / initial_value * 100.0 if initial_value else 0.0

    orders = result["orders"]
    trades = result["trades"]
    executed = orders[orders["status"] == "EXECUTE"].copy() if not orders.empty else pd.DataFrame()
    closed = trades.copy() if not trades.empty else pd.DataFrame()
    max_dd, max_dd_pct = max_drawdown(result["equity"])

    if closed.empty:
        win_rate = avg_trade = best_trade = worst_trade = profit_factor = 0.0
    else:
        winners = closed[closed["net_pnl"] > 0]
        losers = closed[closed["net_pnl"] < 0]
        win_rate = len(winners) / len(closed) * 100.0
        avg_trade = float(closed["net_pnl"].mean())
        best_trade = float(closed["net_pnl"].max())
        worst_trade = float(closed["net_pnl"].min())
        gross_profit = float(winners["net_pnl"].sum())
        gross_loss = abs(float(losers["net_pnl"].sum()))
        profit_factor = gross_profit / gross_loss if gross_loss else 0.0

    action_counts = executed["action"].value_counts().to_dict() if not executed.empty else {}

    return {
        "initial_value": initial_value,
        "final_value": final_value,
        "pnl": pnl,
        "return_pct": return_pct,
        "executed_orders": len(executed),
        "closed_trades": len(closed),
        "win_rate": win_rate,
        "avg_trade": avg_trade,
        "best_trade": best_trade,
        "worst_trade": worst_trade,
        "profit_factor": profit_factor,
        "max_drawdown": max_dd,
        "max_drawdown_pct": max_dd_pct,
        "action_counts": action_counts,
    }


def prepare_orders_table(orders: pd.DataFrame) -> pd.DataFrame:
    if orders.empty:
        return orders
    columns = ["date", "action", "status", "size", "price", "value", "commission", "position", "portfolio_value"]
    table = orders[columns].copy()
    table["date"] = pd.to_datetime(table["date"]).dt.date
    return table


def prepare_trades_table(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return trades
    table = trades.copy()
    table["date"] = pd.to_datetime(table["date"]).dt.date
    table["cumulative_net_pnl"] = table["net_pnl"].cumsum()
    return table[["date", "bar_len", "gross_pnl", "net_pnl", "cumulative_net_pnl"]]
