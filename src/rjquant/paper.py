"""Paper trading: fill orders against real order book snapshots without risking money.

Marketable orders walk the book (so size costs you slippage, like it would live); the rest
rests at its limit and fills when a later snapshot crosses it. Plug in live books from
``rjquant.data`` and time submissions with ``rjquant.timing.fire_at``.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field

from .core import OrderBook
from .orderbook import fill
from .pricing import FeeModel, NoFees


@dataclass
class Order:
    id: int
    market: str
    side: str  # "buy" / "sell" YES
    qty: float
    limit: float
    filled: float = 0.0
    status: str = "open"  # open | filled | cancelled

    @property
    def remaining(self) -> float:
        return self.qty - self.filled


@dataclass(frozen=True)
class Execution:
    order_id: int
    market: str
    qty: float  # signed YES
    price: float
    fee: float
    maker: bool


@dataclass
class PaperBroker:
    cash: float = 1000.0
    fees: FeeModel = field(default_factory=NoFees)
    allow_short: bool = True  # short YES = long NO; collateral is 1 − price per contract
    positions: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    orders: dict[int, Order] = field(default_factory=dict)
    executions: list[Execution] = field(default_factory=list)
    _ids: itertools.count = field(default_factory=lambda: itertools.count(1))

    def submit(self, market: str, side: str, qty: float, limit: float, book: OrderBook) -> Order:
        if side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if side == "sell" and not self.allow_short and qty > self.positions[market] + 1e-9:
            raise ValueError("would go short and allow_short is False")
        o = Order(next(self._ids), market, side, qty, limit)
        self.orders[o.id] = o
        f = fill(book, side, qty, limit=limit)
        if f.filled:
            # Charge the fee per level actually crossed (fees are convex in price).
            levels = book.asks if side == "buy" else book.bids
            left = f.filled
            for lvl in levels:
                if left <= 0:
                    break
                q = min(left, lvl.size)
                self._execute(o, q, lvl.price, maker=False)
                left -= q
        if o.remaining <= 1e-9:
            o.status = "filled"
        return o

    def cancel(self, order_id: int) -> None:
        o = self.orders[order_id]
        if o.status == "open":
            o.status = "cancelled"

    def on_book(self, book: OrderBook) -> list[Execution]:
        """Fill resting orders that this snapshot trades through (conservative: the book must
        cross our limit, not merely touch it, since we'd be at the back of the queue)."""
        out = []
        for o in self.orders.values():
            if o.status != "open" or o.market != book.market_id:
                continue
            crossed = (o.side == "buy" and book.best_ask is not None and book.best_ask < o.limit) or \
                      (o.side == "sell" and book.best_bid is not None and book.best_bid > o.limit)
            if crossed:
                out.append(self._execute(o, o.remaining, o.limit, maker=True))
                o.status = "filled"
        return out

    def _execute(self, o: Order, qty: float, price: float, maker: bool) -> Execution:
        signed = qty if o.side == "buy" else -qty
        fee = self.fees.fee(price if o.side == "buy" else 1 - price, qty, maker=maker)
        self.cash -= signed * price + fee
        self.positions[o.market] += signed
        o.filled += qty
        ex = Execution(o.id, o.market, signed, price, fee, maker)
        self.executions.append(ex)
        return ex

    def settle(self, market: str, outcome: int) -> float:
        pos = self.positions.pop(market, 0.0)
        self.cash += pos * outcome
        for o in self.orders.values():
            if o.market == market and o.status == "open":
                o.status = "cancelled"
        return pos * outcome

    def equity(self, marks: dict[str, float]) -> float:
        return self.cash + sum(q * marks.get(m, 0.0) for m, q in self.positions.items())
