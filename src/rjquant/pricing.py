"""Odds conversion, venue fee models, and removing the overround ("vig") from a set of prices."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from .core import clamp_prob


# --------------------------------------------------------------------------- odds
def to_decimal(p: float) -> float:
    return 1 / clamp_prob(p)


def from_decimal(d: float) -> float:
    return 1 / d


def to_american(p: float) -> float:
    p = clamp_prob(p)
    return -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p


def from_american(a: float) -> float:
    return -a / (-a + 100) if a < 0 else 100 / (a + 100)


def to_fractional(p: float) -> float:
    """Profit per unit staked: 3.0 means 3/1."""
    return to_decimal(p) - 1


# --------------------------------------------------------------------------- fees
class FeeModel(Protocol):
    def fee(self, price: float, contracts: float, maker: bool = False) -> float: ...


@dataclass(frozen=True)
class NoFees:
    def fee(self, price: float, contracts: float, maker: bool = False) -> float:
        return 0.0


@dataclass(frozen=True)
class KalshiFees:
    """Kalshi's published schedule: ceil_to_cent(rate × C × P × (1 − P)).
    Taker rate 0.07 on most markets; maker fees (0.0175) only apply on some series."""

    taker_rate: float = 0.07
    maker_rate: float = 0.0

    def fee(self, price: float, contracts: float, maker: bool = False) -> float:
        rate = self.maker_rate if maker else self.taker_rate
        raw = rate * contracts * price * (1 - price)
        return math.ceil(round(raw * 100, 9)) / 100 if raw > 0 else 0.0


@dataclass(frozen=True)
class ProportionalFees:
    """``rate × C × min(P, 1 − P)``, the shape Polymarket uses on its fee-enabled markets
    (most Polymarket markets charge 0, so the default rate is 0)."""

    taker_rate: float = 0.0
    maker_rate: float = 0.0

    def fee(self, price: float, contracts: float, maker: bool = False) -> float:
        rate = self.maker_rate if maker else self.taker_rate
        return rate * contracts * min(price, 1 - price)


def all_in_price(price: float, fees: FeeModel, contracts: float = 1.0, maker: bool = False) -> float:
    """Cost per contract including fees: the probability you need to break even when buying."""
    return price + fees.fee(price, contracts, maker) / contracts


def expected_value(prob: float, price: float, fees: FeeModel = NoFees(), contracts: float = 1.0) -> float:
    """EV of buying ``contracts`` YES at ``price`` if the true probability is ``prob``."""
    return contracts * (prob - price) - fees.fee(price, contracts)


# --------------------------------------------------------------------------- de-vig
def overround(prices: list[float]) -> float:
    return sum(prices) - 1


def _bisect(fn, lo: float, hi: float, iters: int = 200) -> float:
    flo = fn(lo)
    for _ in range(iters):
        mid = (lo + hi) / 2
        fm = fn(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


def devig(prices: list[float], method: str = "multiplicative") -> list[float]:
    """Turn the prices of mutually exclusive, exhaustive outcomes into probabilities summing to 1.

    * ``multiplicative``: scale proportionally. Simple, the usual default.
    * ``additive``: subtract the same amount from each.
    * ``power``: find k with Σ pᵢᵏ = 1. Shades longshots more, which fits the favourite-longshot bias.
    * ``shin``: Shin (1993), which models the overround as protection against insiders.
    """
    q = [clamp_prob(p) for p in prices]
    s = sum(q)
    if method == "multiplicative":
        return [p / s for p in q]
    if method == "additive":
        out = [p - (s - 1) / len(q) for p in q]
        return [max(p, 0.0) / sum(max(x, 0.0) for x in out) for p in out]
    if method == "power":
        if abs(s - 1) < 1e-12:
            return q
        k = _bisect(lambda k: sum(p**k for p in q) - 1, 1e-6, 50.0)
        return [p**k for p in q]
    if method == "shin":
        if s <= 1:
            return [p / s for p in q]

        def probs(z: float) -> list[float]:
            return [(math.sqrt(z * z + 4 * (1 - z) * p * p / s) - z) / (2 * (1 - z)) for p in q]

        z = _bisect(lambda z: sum(probs(z)) - 1, 0.0, 0.999)
        out = probs(z)
        t = sum(out)
        return [p / t for p in out]
    raise ValueError(f"unknown method {method!r}")
