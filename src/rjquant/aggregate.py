"""Combine several probability forecasts (models, polls, venues, your own) into one."""

from __future__ import annotations

import math
import statistics

from .core import logit, sigmoid


def _w(n: int, weights: list[float] | None) -> list[float]:
    w = weights or [1.0] * n
    s = sum(w)
    return [x / s for x in w]


def linear_pool(probs: list[float], weights: list[float] | None = None) -> float:
    """Weighted average of probabilities. Always under-confident when forecasters share info."""
    return sum(p * w for p, w in zip(probs, _w(len(probs), weights)))


def logodds_pool(probs: list[float], weights: list[float] | None = None) -> float:
    """Weighted average in log-odds (geometric pooling); keeps confident forecasts confident."""
    return sigmoid(sum(logit(p) * w for p, w in zip(probs, _w(len(probs), weights))))


def extremize(p: float, a: float = 2.5) -> float:
    """Push a pooled forecast away from 0.5: p^a / (p^a + (1−p)^a). Pooled forecasts from
    independent sources are systematically too moderate (Satopää et al. 2014); a≈1.5–2.5."""
    return sigmoid(a * logit(p))


def median_pool(probs: list[float]) -> float:
    return statistics.median(probs)


def trimmed_pool(probs: list[float], trim: float = 0.2) -> float:
    s = sorted(probs)
    k = int(len(s) * trim)
    core = s[k : len(s) - k] or s
    return sum(core) / len(core)


def weights_from_brier(brier_scores: list[float], temperature: float = 0.05) -> list[float]:
    """Softmax weights: better (lower) past Brier score gets more weight."""
    best = min(brier_scores)
    return [math.exp(-(b - best) / temperature) for b in brier_scores]
