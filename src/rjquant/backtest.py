"""Event-driven backtester for binary contracts that settle at $1 or $0.

A strategy sees one bar at a time (never the future) and returns the *target* position in YES
contracts (negative = short YES, which is how a NO position is held). The engine trades the
difference at the bar's ask (buying) or bid (selling), charges fees, and settles at resolution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .pricing import FeeModel, NoFees


@dataclass(frozen=True)
class Bar:
    t: float
    bid: float
    ask: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    @classmethod
    def from_price(cls, t: float, price: float, spread: float = 0.02) -> "Bar":
        h = spread / 2
        return cls(t, max(price - h, 0.0), min(price + h, 1.0))


@dataclass
class Context:
    bar: Bar
    history: list[Bar]  # bars so far, including this one
    position: float
    cash: float
    state: dict = field(default_factory=dict)  # scratch space for the strategy


Strategy = Callable[[Context], float]


@dataclass(frozen=True)
class Trade:
    t: float
    qty: float  # + bought YES, - sold YES
    price: float
    fee: float


@dataclass
class Result:
    trades: list[Trade]
    equity: list[tuple[float, float]]  # marked to mid
    pnl: float
    fees: float
    outcome: int

    @property
    def max_drawdown(self) -> float:
        peak, mdd = -math.inf, 0.0
        for _, e in self.equity:
            peak = max(peak, e)
            mdd = max(mdd, peak - e)
        return mdd

    @property
    def turnover(self) -> float:
        return sum(abs(t.qty) * t.price for t in self.trades)


def run(bars: list[Bar], outcome: int, strategy: Strategy, *, fees: FeeModel = NoFees(),
        max_position: float = math.inf) -> Result:
    pos = cash = fee_total = 0.0
    trades: list[Trade] = []
    equity: list[tuple[float, float]] = []
    history: list[Bar] = []
    state: dict = {}
    for bar in bars:
        history.append(bar)
        target = strategy(Context(bar, history, pos, cash, state))
        target = max(-max_position, min(max_position, target))
        qty = target - pos
        if abs(qty) > 1e-9:
            px = bar.ask if qty > 0 else bar.bid
            # Shorting YES at bid b is buying NO at 1 − b; fees follow the price actually paid.
            fee = fees.fee(px if qty > 0 else 1 - px, abs(qty))
            cash -= qty * px + fee
            fee_total += fee
            pos = target
            trades.append(Trade(bar.t, qty, px, fee))
        equity.append((bar.t, cash + pos * bar.mid))
    pnl = cash + pos * outcome
    if bars:
        equity.append((bars[-1].t, pnl))
    return Result(trades, equity, pnl, fee_total, outcome)


@dataclass(frozen=True)
class Summary:
    markets: int
    total_pnl: float
    total_fees: float
    win_rate: float  # markets with positive P&L, among those traded
    avg_pnl: float
    sharpe: float  # mean / std of per-market P&L × sqrt(markets)


def run_many(datasets: list[tuple[list[Bar], int]], strategy_factory: Callable[[], Strategy], **kw) -> tuple[Summary, list[Result]]:
    results = [run(bars, outcome, strategy_factory(), **kw) for bars, outcome in datasets]
    traded = [r.pnl for r in results if r.trades]
    n = len(traded)
    mean = sum(traded) / n if n else 0.0
    sd = math.sqrt(sum((x - mean) ** 2 for x in traded) / (n - 1)) if n > 1 else 0.0
    return Summary(
        len(results), sum(r.pnl for r in results), sum(r.fees for r in results),
        sum(1 for x in traded if x > 0) / n if n else 0.0, mean,
        mean / sd * math.sqrt(n) if sd else 0.0,
    ), results


# --------------------------------------------------------------------------- example strategies
def fair_value(fair: Callable[[Context], float], edge: float = 0.05, size: float = 10) -> Strategy:
    """Hold +size when the ask is ``edge`` below your fair value, -size when the bid is above it."""
    def strat(ctx: Context) -> float:
        fv = fair(ctx)
        if ctx.bar.ask <= fv - edge:
            return size
        if ctx.bar.bid >= fv + edge:
            return -size
        return ctx.position
    return strat


def fade_extremes(lo: float = 0.05, hi: float = 0.95, size: float = 10) -> Strategy:
    """Bet against the favourite-longshot bias: short cheap longshots, hold."""
    def strat(ctx: Context) -> float:
        if ctx.position == 0 and ctx.bar.mid <= lo:
            return -size
        if ctx.position == 0 and ctx.bar.mid >= hi:
            return size
        return ctx.position
    return strat


def momentum(lookback: int = 5, threshold: float = 0.05, size: float = 10) -> Strategy:
    def strat(ctx: Context) -> float:
        h = ctx.history
        if len(h) <= lookback:
            return ctx.position
        move = h[-1].mid - h[-1 - lookback].mid
        if move > threshold:
            return size
        if move < -threshold:
            return -size
        return ctx.position
    return strat
