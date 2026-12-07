"""Quoting a binary: Avellaneda–Stoikov, done in log-odds space.

Avellaneda & Stoikov (2008) quote around a *reservation price* that leans away from your
inventory, with a spread set by risk aversion and how fast fills arrive. Binary prices are
pinned to (0, 1) and move far more at 50¢ than at 3¢, so we run the model on logit(p), where a
random walk is a reasonable description, and map the quotes back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .core import logit, sigmoid


@dataclass(frozen=True)
class Quotes:
    bid: float | None
    ask: float | None
    reservation: float
    half_spread_logit: float


@dataclass(frozen=True)
class ASParams:
    gamma: float = 0.1  # risk aversion
    sigma: float = 1.0  # logit volatility per unit of `horizon` time
    k: float = 1.5  # fill-intensity decay: how fast fills dry up as you quote wider (logit units)
    tick: float = 0.01
    max_inventory: float = 100.0  # stop quoting the side that would grow inventory past this


def quote(fair: float, inventory: float, time_left: float, p: ASParams = ASParams()) -> Quotes:
    """``fair`` is your probability, ``inventory`` signed YES contracts (scaled so ~1 is a typical
    clip), ``time_left`` in the same units as ``sigma`` (e.g. days to resolution)."""
    x = logit(fair)
    var = p.sigma**2 * max(time_left, 0.0)
    r = x - inventory * p.gamma * var
    half = 0.5 * p.gamma * var + math.log(1 + p.gamma / p.k) / p.gamma
    bid = _round(sigmoid(r - half), p.tick, down=True)
    ask = _round(sigmoid(r + half), p.tick, down=False)
    if ask <= bid:
        ask = bid + p.tick
    bid = bid if bid >= p.tick else None
    ask = ask if ask <= 1 - p.tick else None
    if inventory >= p.max_inventory:
        bid = None
    if inventory <= -p.max_inventory:
        ask = None
    return Quotes(bid, ask, sigmoid(r), half)


def _round(px: float, tick: float, down: bool) -> float:
    n = px / tick
    n = math.floor(n + 1e-9) if down else math.ceil(n - 1e-9)
    return round(n * tick, 10)
