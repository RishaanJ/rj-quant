"""Position sizing with the Kelly criterion, adapted to $1 binary contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .pricing import FeeModel, NoFees


@dataclass(frozen=True)
class KellyBet:
    side: str  # "YES", "NO" or "none"
    price: float  # all-in cost per contract (fees included)
    prob: float  # your probability that this side pays
    fraction: float  # of bankroll to spend, after the fractional multiplier and cap
    full_kelly: float
    edge: float  # prob - price
    growth: float  # expected log growth per bet at `fraction`

    def contracts(self, bankroll: float) -> int:
        return int(bankroll * self.fraction / self.price) if self.price > 0 else 0


def growth_rate(f: float, prob: float, price: float) -> float:
    """E[log wealth] after spending fraction ``f`` on contracts costing ``price`` that pay $1."""
    if f <= 0:
        return 0.0
    if f >= 1:
        return -math.inf if prob < 1 else math.log(1 / price)
    return prob * math.log(1 - f + f / price) + (1 - prob) * math.log(1 - f)


def _full_kelly(prob: float, price: float) -> float:
    return max((prob - price) / (1 - price), 0.0) if 0 < price < 1 else 0.0


def kelly(prob: float, yes_ask: float | None, yes_bid: float | None = None, *,
          fees: FeeModel = NoFees(), fraction: float = 0.25, cap: float = 0.2) -> KellyBet:
    """Best Kelly bet on a binary: buy YES at the ask, or buy NO at 1 − bid, whichever is better.

    Defaults to quarter-Kelly capped at 20% of bankroll: full Kelly is optimal only if ``prob``
    is exactly right, and your probability never is.
    """
    cands = []
    if yes_ask is not None:
        px = yes_ask + fees.fee(yes_ask, 1)
        cands.append(("YES", px, prob))
    if yes_bid is not None:
        no_px = 1 - yes_bid
        px = no_px + fees.fee(no_px, 1)
        cands.append(("NO", px, 1 - prob))
    best = KellyBet("none", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for side, px, p in cands:
        fk = _full_kelly(p, px)
        if fk <= 0:
            continue
        f = min(fk * fraction, cap)
        g = growth_rate(f, p, px)
        if g > best.growth:
            best = KellyBet(side, px, p, f, fk, p - px, g)
    return best


def kelly_exclusive(probs: list[float], prices: list[float]) -> list[float]:
    """Full-Kelly fractions for buying YES across mutually exclusive outcomes (at most one pays).

    Smoczynski & Tomkins (2010): add outcomes in order of p/price while p/price beats the
    "reserve" R = (1 − Σp) / (1 − Σprice) of the set so far; then f = p − R·price.
    """
    order = sorted(range(len(probs)), key=lambda i: -probs[i] / prices[i])
    chosen: list[int] = []
    sp = sc = 0.0
    reserve = 1.0
    for i in order:
        # Strictly better than the reserve (with float slack), and the set must stay below $1
        # unless it's an outright arb (Σprice < 1 with every outcome included).
        if probs[i] / prices[i] <= reserve + 1e-12 or (sc + prices[i] >= 1 - 1e-12 and len(chosen) + 1 < len(probs)):
            break
        sp += probs[i]
        sc += prices[i]
        chosen.append(i)
        reserve = (1 - sp) / (1 - sc) if sc < 1 else 0.0
    out = [0.0] * len(probs)
    for i in chosen:
        out[i] = max(probs[i] - reserve * prices[i], 0.0)
    return out
