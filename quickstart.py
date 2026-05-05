from datetime import datetime

import backtrader as bt


class SmaCross(bt.Strategy):
    params = dict(fast=10, slow=30)

    def __init__(self):
        fast_sma = bt.ind.SMA(period=self.p.fast)
        slow_sma = bt.ind.SMA(period=self.p.slow)
        self.crossover = bt.ind.CrossOver(fast_sma, slow_sma)
        self.order = None

    def log(self, message):
        date = self.datas[0].datetime.date(0).isoformat()
        print(f"{date} | {message}")

    def next(self):
        if self.order:
            return

        if not self.position and self.crossover > 0:
            self.log(f"BUY CREATE  | close={self.data.close[0]:.2f}")
            self.order = self.buy()
        elif self.position and self.crossover < 0:
            self.log(f"SELL CREATE | close={self.data.close[0]:.2f}")
            self.order = self.sell()

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status == order.Completed:
            if order.isbuy():
                self.log(
                    "BUY EXECUTE | "
                    f"price={order.executed.price:.2f}, "
                    f"size={order.executed.size}, "
                    f"value={order.executed.value:.2f}, "
                    f"comm={order.executed.comm:.2f}"
                )
            else:
                self.log(
                    "SELL EXECUTE | "
                    f"price={order.executed.price:.2f}, "
                    f"size={order.executed.size}, "
                    f"value={order.executed.value:.2f}, "
                    f"comm={order.executed.comm:.2f}"
                )
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log(f"ORDER FAILED | status={order.getstatusname()}")

        self.order = None

    def notify_trade(self, trade):
        if not trade.isclosed:
            return

        self.log(
            "TRADE CLOSED | "
            f"gross={trade.pnl:.2f}, "
            f"net={trade.pnlcomm:.2f}"
        )


def main():
    cerebro = bt.Cerebro()
    cerebro.addstrategy(SmaCross)

    data = bt.feeds.YahooFinanceCSVData(
        dataname="datas/orcl-1995-2014.txt",
        fromdate=datetime(2003, 1, 1),
        todate=datetime(2005, 12, 31),
        reverse=False,
    )

    cerebro.adddata(data)
    cerebro.broker.setcash(10000)
    cerebro.broker.setcommission(commission=0.001)

    print("Starting value:", round(cerebro.broker.getvalue(), 2))
    cerebro.run()
    print("Final value:", round(cerebro.broker.getvalue(), 2))


if __name__ == "__main__":
    main()
