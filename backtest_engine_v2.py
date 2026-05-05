from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import backtrader as bt
import pandas as pd


@dataclass
class PortfolioBacktestConfig:
    strategy_name: str
    starting_cash: float
    commission: float
    initial_pct: float
    scaling_enabled: bool
    scale_ma_period: int
    confirm_days: int
    add_pct: float
    reduce_pct: float
    max_holdings: int
    max_position_pct: float
    max_total_invested_pct: float
    add_cooldown: int
    params: dict[str, Any]


class MultiAssetStrategy(bt.Strategy):
    params = dict(
        strategy_name="Double MA",
        strategy_params=None,
        initial_pct=5.0,
        scaling_enabled=True,
        scale_ma_period=20,
        confirm_days=3,
        add_pct=2.0,
        reduce_pct=20.0,
        max_holdings=20,
        max_position_pct=5.0,
        max_total_invested_pct=95.0,
        add_cooldown=5,
        order_records=None,
        trade_records=None,
        equity_records=None,
        signal_records=None,
        holding_records=None,
    )

    def __init__(self):
        self.strategy_params = self.p.strategy_params or {}
        self.pending_orders: dict[str, bt.Order] = {}
        self.last_add_bar: dict[str, int] = {}
        self.indicators: dict[str, dict[str, Any]] = {}
        self.latest_signals: dict[str, dict[str, Any]] = {}
        self.reserved_cash = 0.0

        for data in self.datas:
            ticker = data._name
            self.pending_orders[ticker] = None
            self.last_add_bar[ticker] = -10**9
            self.indicators[ticker] = self.make_indicators(data)

    def make_indicators(self, data):
        if self.p.strategy_name == "Double MA":
            fast = self.strategy_params.get("fast_ma", 10)
            slow = self.strategy_params.get("slow_ma", 30)
            fast_ma = bt.ind.SMA(data.close, period=fast)
            slow_ma = bt.ind.SMA(data.close, period=slow)
            result = {"fast_ma": fast_ma, "slow_ma": slow_ma, "cross": bt.ind.CrossOver(fast_ma, slow_ma)}
        elif self.p.strategy_name == "RSI":
            result = {"rsi": bt.ind.RSI_Safe(data.close, period=self.strategy_params.get("rsi_period", 14))}
        else:
            macd = bt.ind.MACD(
                data.close,
                period_me1=self.strategy_params.get("macd_fast", 12),
                period_me2=self.strategy_params.get("macd_slow", 26),
                period_signal=self.strategy_params.get("macd_signal", 9),
            )
            result = {"macd": macd, "cross": bt.ind.CrossOver(macd.macd, macd.signal)}

        if self.p.scaling_enabled:
            result["scale_ma"] = bt.ind.SMA(data.close, period=self.p.scale_ma_period)
        return result

    def prenext(self):
        self.process_bar()

    def nextstart(self):
        self.process_bar()

    def next(self):
        self.process_bar()

    def process_bar(self):
        self.reserved_cash = 0.0
        self.record_equity()
        live_datas = sorted([data for data in self.datas if self.is_live_bar(data)], key=lambda data: data._name)

        for data in live_datas:
            ticker = data._name
            if self.pending_orders.get(ticker):
                self.update_signal(data, "PENDING", "Waiting for submitted order")
                continue

            if not self.signal_ready(data):
                self.update_signal(data, "HOLD", "Waiting for enough price history")
                continue

            position = self.getposition(data)
            if position.size <= 0:
                continue

            if self.exit_signal(data):
                self.place_sell(data, "SELL", abs(position.size), "Strategy exit")
            elif self.p.scaling_enabled and self.reduce_condition(data):
                size = max(1, int(abs(position.size) * self.p.reduce_pct / 100.0))
                self.place_sell(data, "REDUCE", min(size, abs(position.size)), "Price below scaling MA")
            elif self.p.scaling_enabled and self.add_condition(data):
                if self.can_add_now(data):
                    if not self.place_buy(data, "ADD", self.p.add_pct, "Price above scaling MA"):
                        self.update_signal(data, "SKIPPED", "Add blocked by cash or portfolio limits")
                else:
                    self.update_signal(data, "HOLD", "Add cooldown active")
            else:
                self.update_signal(data, "HOLD", "Position held")

        slots_used = self.active_holding_count() + self.pending_buy_count()
        for data in live_datas:
            ticker = data._name
            if self.pending_orders.get(ticker) or self.getposition(data).size > 0:
                continue

            if not self.entry_signal(data):
                self.update_signal(data, "HOLD", "No entry signal")
                continue

            if slots_used >= self.p.max_holdings:
                self.update_signal(data, "SKIPPED", "Max holdings reached")
                continue

            if self.place_buy(data, "BUY", self.p.initial_pct, "Entry signal"):
                slots_used += 1
            else:
                self.update_signal(data, "SKIPPED", "Buy blocked by cash or portfolio limits")

    def stop(self):
        self.record_equity()
        self.record_final_signals()
        self.record_final_holdings()

    def is_live_bar(self, data):
        return len(data) and data.datetime.date(0) == self.current_date()

    def signal_ready(self, data):
        min_bars = 2
        if self.p.strategy_name == "Double MA":
            min_bars = max(min_bars, self.strategy_params.get("slow_ma", 30) + 1)
        elif self.p.strategy_name == "RSI":
            min_bars = max(min_bars, self.strategy_params.get("rsi_period", 14) + 1)
        else:
            min_bars = max(
                min_bars,
                self.strategy_params.get("macd_slow", 26)
                + self.strategy_params.get("macd_signal", 9)
                + 1,
            )

        if self.p.scaling_enabled:
            min_bars = max(min_bars, self.p.scale_ma_period, self.p.confirm_days)
        return len(data) >= min_bars

    def entry_signal(self, data):
        ind = self.indicators[data._name]
        if self.p.strategy_name == "Double MA":
            return ind["cross"][0] > 0
        if self.p.strategy_name == "RSI":
            oversold = self.strategy_params.get("oversold", 30)
            return ind["rsi"][0] < oversold and ind["rsi"][-1] >= oversold
        return ind["cross"][0] > 0

    def exit_signal(self, data):
        ind = self.indicators[data._name]
        if self.p.strategy_name == "Double MA":
            return ind["cross"][0] < 0
        if self.p.strategy_name == "RSI":
            overbought = self.strategy_params.get("overbought", 70)
            return ind["rsi"][0] > overbought and ind["rsi"][-1] <= overbought
        return ind["cross"][0] < 0

    def add_condition(self, data):
        if len(data) < max(self.p.confirm_days, self.p.scale_ma_period):
            return False
        scale_ma = self.indicators[data._name]["scale_ma"]
        return all(data.close[-idx] > scale_ma[-idx] for idx in range(self.p.confirm_days))

    def reduce_condition(self, data):
        if len(data) < max(self.p.confirm_days, self.p.scale_ma_period):
            return False
        scale_ma = self.indicators[data._name]["scale_ma"]
        return all(data.close[-idx] < scale_ma[-idx] for idx in range(self.p.confirm_days))

    def can_add_now(self, data):
        return len(self) - self.last_add_bar[data._name] >= self.p.add_cooldown

    def active_holding_count(self):
        return sum(1 for data in self.datas if self.getposition(data).size > 0)

    def pending_buy_count(self):
        count = 0
        for order in self.pending_orders.values():
            if order is not None and order.isbuy():
                count += 1
        return count

    def invested_value(self):
        total = 0.0
        for data in self.datas:
            position = self.getposition(data)
            if position.size > 0 and len(data):
                total += abs(position.size) * data.close[0]
        return total

    def position_value(self, data):
        position = self.getposition(data)
        if position.size <= 0:
            return 0.0
        return abs(position.size) * data.close[0]

    def position_pct(self, data):
        value = self.broker.getvalue()
        return self.position_value(data) / value * 100.0 if value > 0 else 0.0

    def target_buy_value(self, data, pct):
        portfolio_value = self.broker.getvalue()
        cash_available = max(0.0, self.broker.getcash() - self.reserved_cash)
        max_stock_value = portfolio_value * self.p.max_position_pct / 100.0
        stock_room = max(0.0, max_stock_value - self.position_value(data))
        max_total_value = portfolio_value * self.p.max_total_invested_pct / 100.0
        total_room = max(0.0, max_total_value - self.invested_value() - self.reserved_cash)
        requested = portfolio_value * pct / 100.0
        return min(requested, cash_available, stock_room, total_room)

    def place_buy(self, data, action, pct, reason):
        target_value = self.target_buy_value(data, pct)
        size = int(target_value / data.close[0])
        if size <= 0:
            return False

        order = self.buy(data=data, size=size)
        order.addinfo(action=action)
        self.pending_orders[data._name] = order
        self.reserved_cash += size * data.close[0]
        if action == "ADD":
            self.last_add_bar[data._name] = len(self)
        self.record_order(data, action, "CREATE", size, data.close[0], 0.0, 0.0)
        self.update_signal(data, action, reason)
        return True

    def place_sell(self, data, action, size, reason):
        size = int(size)
        if size <= 0:
            return False

        order = self.sell(data=data, size=size)
        order.addinfo(action=action)
        self.pending_orders[data._name] = order
        self.record_order(data, action, "CREATE", -size, data.close[0], 0.0, 0.0)
        self.update_signal(data, action, reason)
        return True

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return

        data = order.data
        action = getattr(order.info, "action", "ORDER")
        if order.status == order.Completed:
            self.record_order(
                data,
                action,
                "EXECUTE",
                order.executed.size,
                order.executed.price,
                order.executed.value,
                order.executed.comm,
            )
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.record_order(data, action, order.getstatusname(), 0, 0.0, 0.0, 0.0)
            self.update_signal(data, "SKIPPED", order.getstatusname())

        self.pending_orders[data._name] = None

    def notify_trade(self, trade):
        if not trade.isclosed:
            return

        self.p.trade_records.append(
            {
                "ticker": trade.data._name,
                "date": self.current_date(),
                "gross_pnl": trade.pnl,
                "net_pnl": trade.pnlcomm,
                "bar_len": trade.barlen,
            }
        )

    def record_order(self, data, action, status, size, price, value, commission):
        self.p.order_records.append(
            {
                "ticker": data._name,
                "date": self.current_date(),
                "action": action,
                "status": status,
                "size": size,
                "price": price,
                "value": value,
                "commission": commission,
                "position": self.getposition(data).size,
                "portfolio_value": self.broker.getvalue(),
            }
        )

    def update_signal(self, data, signal, reason):
        self.latest_signals[data._name] = {
            "ticker": data._name,
            "date": self.current_date(),
            "signal": signal,
            "reason": reason,
            "close": data.close[0],
            "position": self.getposition(data).size,
            "portfolio_pct": self.position_pct(data),
        }

    def record_final_signals(self):
        self.p.signal_records.extend(self.latest_signals.values())

    def record_final_holdings(self):
        portfolio_value = self.broker.getvalue()
        for data in sorted(self.datas, key=lambda item: item._name):
            position = self.getposition(data)
            if position.size <= 0 or not len(data):
                continue
            market_value = position.size * data.close[0]
            self.p.holding_records.append(
                {
                    "ticker": data._name,
                    "date": data.datetime.date(0),
                    "size": position.size,
                    "avg_price": position.price,
                    "last_price": data.close[0],
                    "market_value": market_value,
                    "portfolio_pct": market_value / portfolio_value * 100.0 if portfolio_value else 0.0,
                    "unrealized_pnl": (data.close[0] - position.price) * position.size,
                }
            )

    def record_equity(self):
        self.p.equity_records.append(
            {
                "date": self.current_date(),
                "value": self.broker.getvalue(),
                "cash": self.broker.getcash(),
                "invested": self.invested_value(),
                "holdings": self.active_holding_count(),
            }
        )

    def current_date(self):
        return self.datetime.date(0)


def validate_config(config: PortfolioBacktestConfig):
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


def run_portfolio_backtest(universe: dict[str, pd.DataFrame], config: PortfolioBacktestConfig):
    validate_config(config)
    if not universe:
        raise ValueError("No ticker data was supplied.")

    order_records: list[dict[str, Any]] = []
    trade_records: list[dict[str, Any]] = []
    equity_records: list[dict[str, Any]] = []
    signal_records: list[dict[str, Any]] = []
    holding_records: list[dict[str, Any]] = []

    cerebro = bt.Cerebro()
    for ticker, df in sorted(universe.items()):
        if df.empty:
            continue
        cerebro.adddata(make_feed(df), name=ticker)

    if not cerebro.datas:
        raise ValueError("All ticker groups were empty after filtering.")

    cerebro.addstrategy(
        MultiAssetStrategy,
        strategy_name=config.strategy_name,
        strategy_params=config.params,
        initial_pct=config.initial_pct,
        scaling_enabled=config.scaling_enabled,
        scale_ma_period=config.scale_ma_period,
        confirm_days=config.confirm_days,
        add_pct=config.add_pct,
        reduce_pct=config.reduce_pct,
        max_holdings=config.max_holdings,
        max_position_pct=config.max_position_pct,
        max_total_invested_pct=config.max_total_invested_pct,
        add_cooldown=config.add_cooldown,
        order_records=order_records,
        trade_records=trade_records,
        equity_records=equity_records,
        signal_records=signal_records,
        holding_records=holding_records,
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
        "signals": pd.DataFrame(signal_records),
        "holdings": pd.DataFrame(holding_records),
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
    holdings = result["holdings"]
    executed = orders[orders["status"] == "EXECUTE"].copy() if not orders.empty else pd.DataFrame()
    closed = trades.copy() if not trades.empty else pd.DataFrame()
    max_dd, max_dd_pct = max_drawdown(result["equity"])

    if closed.empty:
        win_rate = avg_trade = profit_factor = 0.0
    else:
        winners = closed[closed["net_pnl"] > 0]
        losers = closed[closed["net_pnl"] < 0]
        win_rate = len(winners) / len(closed) * 100.0
        avg_trade = float(closed["net_pnl"].mean())
        gross_profit = float(winners["net_pnl"].sum())
        gross_loss = abs(float(losers["net_pnl"].sum()))
        profit_factor = gross_profit / gross_loss if gross_loss else 0.0

    return {
        "initial_value": initial_value,
        "final_value": final_value,
        "pnl": pnl,
        "return_pct": return_pct,
        "max_drawdown": max_dd,
        "max_drawdown_pct": max_dd_pct,
        "executed_orders": len(executed),
        "closed_trades": len(closed),
        "current_holdings": len(holdings),
        "win_rate": win_rate,
        "avg_trade": avg_trade,
        "profit_factor": profit_factor,
    }


def prepare_orders_table(orders: pd.DataFrame) -> pd.DataFrame:
    if orders.empty:
        return orders
    columns = ["ticker", "date", "action", "status", "size", "price", "value", "commission", "position", "portfolio_value"]
    table = orders[columns].copy()
    table["date"] = pd.to_datetime(table["date"]).dt.date
    return table


def prepare_trades_table(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return trades
    table = trades.copy()
    table["date"] = pd.to_datetime(table["date"]).dt.date
    table["cumulative_net_pnl"] = table["net_pnl"].cumsum()
    return table[["ticker", "date", "bar_len", "gross_pnl", "net_pnl", "cumulative_net_pnl"]]


def prepare_ranking_table(trades: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    realized = pd.DataFrame(columns=["ticker", "closed_trades", "net_pnl", "win_rate"])
    if not trades.empty:
        realized = (
            trades.assign(winner=trades["net_pnl"] > 0)
            .groupby("ticker", as_index=False)
            .agg(closed_trades=("net_pnl", "count"), net_pnl=("net_pnl", "sum"), win_rate=("winner", "mean"))
        )
        realized["win_rate"] = realized["win_rate"] * 100.0

    unrealized = pd.DataFrame(columns=["ticker", "unrealized_pnl", "market_value"])
    if not holdings.empty:
        unrealized = holdings.groupby("ticker", as_index=False).agg(
            unrealized_pnl=("unrealized_pnl", "sum"),
            market_value=("market_value", "sum"),
        )

    table = pd.merge(realized, unrealized, on="ticker", how="outer").fillna(0)
    if table.empty:
        return table
    table["total_pnl"] = table["net_pnl"] + table["unrealized_pnl"]
    return table.sort_values("total_pnl", ascending=False)
