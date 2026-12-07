"""Pricing models for binary contracts.

* Digitals on a continuous underlying: "BTC above $100k on Friday", "CPI YoY ≥ 3.0%",
  "NYC high ≥ 53°F". P(X > K) under a normal or lognormal forecast.
* Logit-space dynamics: probabilities move like a random walk in log-odds. Estimate that
  volatility from history and you get probability cones and a sense of what a move means.
* Bayesian updates in likelihood-ratio form.
"""

from __future__ import annotations

import math
import statistics
from statistics import NormalDist

from .core import clamp_prob, logit, sigmoid
from .ladder import Bucket

_N = NormalDist()
YEAR_S = 365.25 * 24 * 3600


def digital_lognormal(spot: float, strike: float, vol: float, t_years: float, drift: float = 0.0) -> float:
    """P(S_T > K) for geometric Brownian motion: N(d2). ``vol`` annualized, e.g. 0.6 for BTC."""
    if t_years <= 0 or vol <= 0:
        return 1.0 if spot > strike else 0.0
    d2 = (math.log(spot / strike) + (drift - 0.5 * vol * vol) * t_years) / (vol * math.sqrt(t_years))
    return _N.cdf(d2)


def digital_normal(mean: float, sd: float, strike: float) -> float:
    """P(X > K) for X ~ N(mean, sd), e.g. a temperature or an economic print vs consensus."""
    if sd <= 0:
        return 1.0 if mean > strike else 0.0
    return 1 - _N.cdf((strike - mean) / sd)


def bucket_probs_normal(mean: float, sd: float, buckets: list[Bucket], integer: bool = True) -> list[float]:
    """Model probabilities for each bucket. With ``integer``, [lo, hi] covers [lo−½, hi+½)."""
    h = 0.5 if integer else 0.0
    out = []
    for b in buckets:
        lo = -math.inf if b.lo is None else b.lo - h
        hi = math.inf if b.hi is None else b.hi + h
        out.append((_N.cdf((hi - mean) / sd) if hi != math.inf else 1.0)
                   - (_N.cdf((lo - mean) / sd) if lo != -math.inf else 0.0))
    return out


def logit_vol(series: list[tuple[float, float]]) -> float:
    """Annualized volatility of log-odds from (unix_ts, prob) observations."""
    rets = []
    for (t0, p0), (t1, p1) in zip(series, series[1:]):
        dt = (t1 - t0) / YEAR_S
        if dt > 0:
            rets.append((logit(p1) - logit(p0)) / math.sqrt(dt))
    return statistics.pstdev(rets) if len(rets) > 1 else 0.0


def probability_cone(p0: float, vol: float, horizons_s: list[float], z: float = 1.645) -> list[tuple[float, float, float]]:
    """(horizon, low, high) bands for where the price can wander (logit random walk)."""
    x = logit(p0)
    out = []
    for h in horizons_s:
        s = vol * math.sqrt(h / YEAR_S)
        out.append((h, sigmoid(x - z * s), sigmoid(x + z * s)))
    return out


def move_zscore(p_from: float, p_to: float, vol: float, dt_s: float) -> float:
    """How unusual a price move was, given the market's own logit volatility."""
    s = vol * math.sqrt(dt_s / YEAR_S)
    return (logit(p_to) - logit(p_from)) / s if s > 0 else math.inf


def bayes(prior: float, likelihood_ratio: float) -> float:
    """Posterior from P(evidence | YES) / P(evidence | NO)."""
    return sigmoid(logit(prior) + math.log(likelihood_ratio))


def implied_likelihood_ratio(p_before: float, p_after: float) -> float:
    """What a price jump says the news was worth, as a likelihood ratio."""
    return math.exp(logit(clamp_prob(p_after)) - logit(clamp_prob(p_before)))
