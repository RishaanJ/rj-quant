"""Order book analytics: what a book is really saying, and what a trade will really cost."""

from __future__ import annotations

from dataclasses import dataclass

from .core import OrderBook


def mid(book: OrderBook) -> float | None:
    if book.best_bid is None or book.best_ask is None:
        return None
    return (book.best_bid + book.best_ask) / 2


def spread(book: OrderBook) -> float | None:
    if book.best_bid is None or book.best_ask is None:
        return None
    return book.best_ask - book.best_bid


def microprice(book: OrderBook) -> float | None:
    """Size-weighted mid: leans toward the side with *less* resting size, which is the side
    more likely to get taken out next. A better short-horizon fair value than the mid."""
    if not book.bids or not book.asks:
        return None
    b, a = book.bids[0], book.asks[0]
    if b.size + a.size == 0:
        return mid(book)
    return (b.price * a.size + a.price * b.size) / (b.size + a.size)


def imbalance(book: OrderBook, levels: int = 3) -> float | None:
    """(bid depth - ask depth) / total over the top ``levels``. +1 is all bids, -1 all asks."""
    bd = sum(l.size for l in book.bids[:levels])
    ad = sum(l.size for l in book.asks[:levels])
    return None if bd + ad == 0 else (bd - ad) / (bd + ad)


def depth(book: OrderBook, within: float) -> tuple[float, float]:
    """Contracts resting within ``within`` (in price) of the mid, (bid side, ask side)."""
    m = mid(book)
    if m is None:
        return 0.0, 0.0
    return (sum(l.size for l in book.bids if l.price >= m - within - 1e-12),
            sum(l.size for l in book.asks if l.price <= m + within + 1e-12))


@dataclass(frozen=True)
class Fill:
    side: str  # "buy" or "sell" (YES)
    requested: float
    filled: float
    cost: float  # cash paid (buy) or received (sell), before fees
    worst_price: float | None
    levels: int

    @property
    def avg_price(self) -> float | None:
        return self.cost / self.filled if self.filled else None

    @property
    def complete(self) -> bool:
        return self.filled >= self.requested - 1e-9


def fill(book: OrderBook, side: str, size: float, limit: float | None = None) -> Fill:
    """Walk the book: the result of a marketable order for ``size`` YES contracts."""
    levels = book.asks if side == "buy" else book.bids
    left, cost, worst, used = size, 0.0, None, 0
    for lvl in levels:
        if left <= 0:
            break
        if limit is not None and ((side == "buy" and lvl.price > limit) or (side == "sell" and lvl.price < limit)):
            break
        q = min(left, lvl.size)
        cost += q * lvl.price
        left -= q
        worst = lvl.price
        used += 1
    return Fill(side, size, size - left, cost, worst, used)


def slippage(book: OrderBook, side: str, size: float) -> float | None:
    """Average fill minus mid, in price units (positive = it costs you)."""
    m, fl = mid(book), fill(book, side, size)
    if m is None or not fl.filled:
        return None
    return (fl.avg_price - m) if side == "buy" else (m - fl.avg_price)


def impact_curve(book: OrderBook, side: str, sizes: list[float]) -> list[tuple[float, float | None]]:
    return [(s, fill(book, side, s).avg_price) for s in sizes]


@dataclass(frozen=True)
class BookSummary:
    bid: float | None
    ask: float | None
    mid: float | None
    microprice: float | None
    spread: float | None
    imbalance: float | None
    bid_depth_5c: float
    ask_depth_5c: float


def summarize(book: OrderBook) -> BookSummary:
    bd, ad = depth(book, 0.05)
    return BookSummary(book.best_bid, book.best_ask, mid(book), microprice(book), spread(book), imbalance(book), bd, ad)
