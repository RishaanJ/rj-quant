"""Strike ladders: families of markets on one number ("NYC high > 50°F", "BTC above $100k").

Prices across a ladder must be internally consistent: P(X > K) can only fall as K rises, and the
buckets of a partition must sum to 1. This module checks that, finds the arbs when it isn't,
repairs it with isotonic regression, and turns the ladder into an implied distribution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .core import Market


@dataclass(frozen=True)
class Rung:
    """P(X > strike), with an optional bid/ask."""

    strike: float
    prob: float
    bid: float | None = None
    ask: float | None = None
    name: str = ""


@dataclass(frozen=True)
class Violation:
    low: Rung  # lower strike
    high: Rung  # higher strike: P(X > high) must be <= P(X > low)
    edge: float  # bid(high) - ask(low), per pair

    def describe(self) -> str:
        return (f"buy YES '{self.low.name or self.low.strike}' at {self.low.ask:.2f}, "
                f"sell YES '{self.high.name or self.high.strike}' at {self.high.bid:.2f}: "
                f"locks in ≥ {self.edge:.2f} per pair")


def violations(rungs: list[Rung]) -> list[Violation]:
    """Tradeable monotonicity breaks: someone bids more for 'above high' than 'above low' costs."""
    rs = sorted(rungs, key=lambda r: r.strike)
    out = []
    for i, lo in enumerate(rs):
        for hi in rs[i + 1 :]:
            if lo.ask is not None and hi.bid is not None and hi.bid > lo.ask:
                out.append(Violation(lo, hi, hi.bid - lo.ask))
    return sorted(out, key=lambda v: -v.edge)


def isotonic_decreasing(values: list[float], weights: list[float] | None = None) -> list[float]:
    """Pool-adjacent-violators: the closest non-increasing sequence in weighted least squares."""
    w = weights or [1.0] * len(values)
    blocks: list[list[float]] = []  # [mean, weight, count]
    for v, wt in zip(values, w):
        blocks.append([v, wt, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            m2, w2, c2 = blocks.pop()
            m1, w1, c1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    out: list[float] = []
    for m, _, c in blocks:
        out.extend([m] * c)
    return out


def repair(rungs: list[Rung]) -> list[Rung]:
    rs = sorted(rungs, key=lambda r: r.strike)
    fixed = isotonic_decreasing([min(max(r.prob, 0.0), 1.0) for r in rs])
    return [Rung(r.strike, p, r.bid, r.ask, r.name) for r, p in zip(rs, fixed)]


@dataclass(frozen=True)
class Bucket:
    lo: float | None  # inclusive lower bound, None = -inf
    hi: float | None  # inclusive upper bound, None = +inf
    prob: float
    name: str = ""
    bid: float | None = None
    ask: float | None = None


@dataclass
class Distribution:
    buckets: list[Bucket]  # normalized, sorted
    raw_total: float = 1.0  # what the market prices summed to before normalizing

    def _points(self) -> list[tuple[float, float]]:
        bs = self.buckets
        widths = [b.hi - b.lo for b in bs if b.lo is not None and b.hi is not None]
        w = (sum(widths) / len(widths)) if widths else 1.0
        pts = []
        for b in bs:
            if b.lo is None:
                x = b.hi - w / 2
            elif b.hi is None:
                x = b.lo + w / 2
            else:
                x = (b.lo + b.hi) / 2
            pts.append((x, b.prob))
        return pts

    def mean(self) -> float:
        return sum(x * p for x, p in self._points())

    def std(self) -> float:
        m = self.mean()
        return math.sqrt(sum(p * (x - m) ** 2 for x, p in self._points()))

    def quantile(self, q: float) -> float:
        acc = 0.0
        for x, p in self._points():
            acc += p
            if acc >= q - 1e-12:
                return x
        return self._points()[-1][0]

    def prob_above(self, k: float) -> float:
        """P(X > k) counting whole buckets whose lower bound exceeds k."""
        return sum(b.prob for b in self.buckets if b.lo is not None and b.lo > k)

    def mode(self) -> Bucket:
        return max(self.buckets, key=lambda b: b.prob)


def from_buckets(buckets: list[Bucket]) -> Distribution:
    bs = sorted(buckets, key=lambda b: (-math.inf if b.lo is None else b.lo))
    total = sum(b.prob for b in bs) or 1.0
    return Distribution([Bucket(b.lo, b.hi, b.prob / total, b.name, b.bid, b.ask) for b in bs], total)


def kalshi_buckets(markets: list[Market], integer: bool = True) -> list[Bucket]:
    """Buckets from a Kalshi range event (strike_type 'between' / 'less' / 'greater').

    For integer-valued underlyings (temperatures), 'greater 52' means ≥ 53 and 'less 45' ≤ 44.
    """
    step = 1 if integer else 0
    out = []
    for m in markets:
        st, fl, cap = m.extra.get("strike_type"), m.extra.get("floor_strike"), m.extra.get("cap_strike")
        p = m.mid
        if p is None:
            continue
        if st == "between":
            lo, hi = fl, cap
        elif st == "greater":
            lo, hi = fl + step, None
        elif st == "less":
            lo, hi = None, cap - step
        else:
            continue
        out.append(Bucket(lo, hi, p, m.subtitle or m.id, m.yes_bid, m.yes_ask))
    return out
