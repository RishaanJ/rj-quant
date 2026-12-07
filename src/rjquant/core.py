"""Shared types. Prices are probabilities in [0, 1] (Kalshi's 37¢ is 0.37)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Level:
    price: float
    size: float


@dataclass
class OrderBook:
    """YES-side book. ``bids`` best (highest) first, ``asks`` best (lowest) first."""

    bids: list[Level]
    asks: list[Level]
    venue: str = ""
    market_id: str = ""
    ts: float | None = None

    @classmethod
    def from_levels(cls, bids, asks, **kw: Any) -> "OrderBook":
        b = sorted((Level(float(p), float(s)) for p, s in bids if float(s) > 0), key=lambda l: -l.price)
        a = sorted((Level(float(p), float(s)) for p, s in asks if float(s) > 0), key=lambda l: l.price)
        return cls(b, a, **kw)

    @property
    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    def flipped(self) -> "OrderBook":
        """The NO-side book: a YES bid at p is a NO ask at 1 - p."""
        return OrderBook(
            [Level(round(1 - l.price, 10), l.size) for l in self.asks],
            [Level(round(1 - l.price, 10), l.size) for l in self.bids],
            self.venue, self.market_id, self.ts,
        )


@dataclass
class Market:
    venue: str
    id: str  # ticker (Kalshi) or slug (Polymarket)
    title: str
    yes_bid: float | None = None
    yes_ask: float | None = None
    last: float | None = None
    volume: float | None = None
    close_time: str | None = None
    event_id: str | None = None
    subtitle: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def mid(self) -> float | None:
        if self.yes_bid is not None and self.yes_ask is not None and self.yes_ask >= self.yes_bid:
            return (self.yes_bid + self.yes_ask) / 2
        return self.last

    @property
    def spread(self) -> float | None:
        if self.yes_bid is None or self.yes_ask is None:
            return None
        return self.yes_ask - self.yes_bid


def clamp_prob(p: float, eps: float = 1e-9) -> float:
    return min(max(p, eps), 1 - eps)


def logit(p: float) -> float:
    p = clamp_prob(p)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)
