"""Score forecasts against outcomes: Brier, log loss, Murphy decomposition, reliability."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .core import clamp_prob


def brier(probs: list[float], outcomes: list[int]) -> float:
    return sum((p - o) ** 2 for p, o in zip(probs, outcomes)) / len(probs)


def log_loss(probs: list[float], outcomes: list[int]) -> float:
    return -sum(math.log(clamp_prob(p if o else 1 - p, 1e-15)) for p, o in zip(probs, outcomes)) / len(probs)


def brier_skill(probs: list[float], outcomes: list[int], reference: list[float] | None = None) -> float:
    """1 − Brier/Brier_ref. The reference defaults to always predicting the base rate.
    Pass the market's prices as ``reference`` to ask: did my model beat the market?"""
    if reference is None:
        base = sum(outcomes) / len(outcomes)
        reference = [base] * len(outcomes)
    ref = brier(reference, outcomes)
    return 1 - brier(probs, outcomes) / ref if ref else 0.0


@dataclass(frozen=True)
class Bin:
    lo: float
    hi: float
    n: int
    mean_forecast: float
    observed: float  # fraction that resolved YES


def reliability(probs: list[float], outcomes: list[int], bins: int = 10) -> list[Bin]:
    out = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        idx = [j for j, p in enumerate(probs) if lo <= p < hi or (i == bins - 1 and p == 1.0)]
        if idx:
            out.append(Bin(lo, hi, len(idx), sum(probs[j] for j in idx) / len(idx), sum(outcomes[j] for j in idx) / len(idx)))
    return out


def ece(probs: list[float], outcomes: list[int], bins: int = 10) -> float:
    """Expected calibration error: average |forecast − observed| weighted by bin size."""
    n = len(probs)
    return sum(b.n / n * abs(b.mean_forecast - b.observed) for b in reliability(probs, outcomes, bins))


@dataclass(frozen=True)
class Murphy:
    reliability: float  # lower is better: calibration error
    resolution: float  # higher is better: ability to separate YES from NO cases
    uncertainty: float  # base-rate variance, out of your control

    @property
    def brier(self) -> float:
        return self.reliability - self.resolution + self.uncertainty


def murphy(probs: list[float], outcomes: list[int], bins: int = 10) -> Murphy:
    n = len(probs)
    base = sum(outcomes) / n
    rel = res = 0.0
    for b in reliability(probs, outcomes, bins):
        rel += b.n * (b.mean_forecast - b.observed) ** 2
        res += b.n * (b.observed - base) ** 2
    return Murphy(rel / n, res / n, base * (1 - base))
