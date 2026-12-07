"""Find riskless (modulo resolution risk) mispricings.

* **Exhaustive sets**: outcomes where exactly one resolves YES (a Polymarket neg-risk event, a
  Kalshi event's buckets). If the YES asks sum below $1, buy one of each; if the YES bids sum
  above $1, buy one NO of each (the NOs pay N−1).
* **Cross-venue**: the same question on two venues. YES on one plus NO on the other pays $1.

Always read both rulebooks: "the same question" on two venues often resolves differently.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .core import Market
from .pricing import FeeModel, NoFees


@dataclass(frozen=True)
class Quote:
    name: str
    bid: float | None
    ask: float | None
    bid_size: float = float("inf")
    ask_size: float = float("inf")
    fees: FeeModel = field(default_factory=NoFees)

    @classmethod
    def from_market(cls, m: Market, fees: FeeModel = NoFees()) -> "Quote":
        return cls(m.subtitle or m.title or m.id, m.yes_bid, m.yes_ask, fees=fees)


@dataclass(frozen=True)
class Opportunity:
    kind: str
    legs: list[tuple[str, str, float]]  # (name, "YES"/"NO", price)
    cost: float  # per set, fees included
    payout: float  # per set
    max_sets: float

    @property
    def edge(self) -> float:
        return self.payout - self.cost

    @property
    def return_pct(self) -> float:
        return 100 * self.edge / self.cost if self.cost else 0.0


def exhaustive_set(quotes: list[Quote], min_edge: float = 0.0) -> list[Opportunity]:
    out = []
    if quotes and all(q.ask is not None for q in quotes):
        cost = sum(q.ask + q.fees.fee(q.ask, 1) for q in quotes)
        if 1 - cost > min_edge:
            out.append(Opportunity("buy every YES", [(q.name, "YES", q.ask) for q in quotes], cost, 1.0,
                                   min(q.ask_size for q in quotes)))
    if quotes and all(q.bid is not None for q in quotes):
        cost = sum((1 - q.bid) + q.fees.fee(1 - q.bid, 1) for q in quotes)
        payout = len(quotes) - 1
        if payout - cost > min_edge:
            out.append(Opportunity("buy every NO", [(q.name, "NO", 1 - q.bid) for q in quotes], cost, payout,
                                   min(q.bid_size for q in quotes)))
    return out


def cross_venue(a: Quote, b: Quote, min_edge: float = 0.0) -> list[Opportunity]:
    out = []
    for x, y in ((a, b), (b, a)):
        if x.ask is None or y.bid is None:
            continue
        no_px = 1 - y.bid
        cost = x.ask + x.fees.fee(x.ask, 1) + no_px + y.fees.fee(no_px, 1)
        if 1 - cost > min_edge:
            out.append(Opportunity("cross-venue", [(x.name, "YES", x.ask), (y.name, "NO", no_px)], cost, 1.0,
                                   min(x.ask_size, y.bid_size)))
    return out


def sum_check(quotes: list[Quote]) -> dict[str, float | None]:
    """How far the set's bids and asks sum from $1. Useful even when there's no arb."""
    asks = [q.ask for q in quotes]
    bids = [q.bid for q in quotes]
    return {
        "sum_asks": sum(asks) if all(a is not None for a in asks) else None,
        "sum_bids": sum(bids) if all(b is not None for b in bids) else None,
        "n": len(quotes),
    }
