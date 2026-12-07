"""Portfolio risk for binary contracts: exact P&L distributions and correlated Monte Carlo."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import NormalDist


@dataclass(frozen=True)
class Position:
    name: str
    side: str  # "YES" or "NO"
    contracts: float
    price: float  # paid per contract
    prob_yes: float  # your probability the market resolves YES

    @property
    def pnl_if_yes(self) -> float:
        pay = 1.0 if self.side == "YES" else 0.0
        return self.contracts * (pay - self.price)

    @property
    def pnl_if_no(self) -> float:
        pay = 0.0 if self.side == "YES" else 1.0
        return self.contracts * (pay - self.price)

    @property
    def expected_pnl(self) -> float:
        return self.prob_yes * self.pnl_if_yes + (1 - self.prob_yes) * self.pnl_if_no

    @property
    def max_loss(self) -> float:
        return min(self.pnl_if_yes, self.pnl_if_no)


@dataclass(frozen=True)
class RiskReport:
    expected: float
    std: float
    var: float  # loss not exceeded with prob `alpha` (positive = loss)
    cvar: float  # average loss in the worst (1 - alpha) tail
    prob_loss: float
    worst: float
    best: float
    alpha: float


def _report(dist: dict[float, float], alpha: float) -> RiskReport:
    items = sorted(dist.items())
    mean = sum(x * p for x, p in items)
    std = math.sqrt(max(sum(p * (x - mean) ** 2 for x, p in items), 0.0))
    tail = 1 - alpha
    acc, tail_sum, var = 0.0, 0.0, items[0][0]
    for x, p in items:
        take = min(p, tail - acc)
        if take > 0:
            tail_sum += take * x
            acc += take
            var = x
        if acc >= tail - 1e-15:
            break
    cvar = tail_sum / acc if acc else items[0][0]
    return RiskReport(mean, std, -var, -cvar, sum(p for x, p in items if x < 0), items[0][0], items[-1][0], alpha)


def exact(positions: list[Position], alpha: float = 0.95, resolution: float = 0.01) -> RiskReport:
    """Exact P&L distribution assuming outcomes are independent (P&L bucketed to ``resolution``)."""
    by_market: dict[str, list[Position]] = defaultdict(list)
    for p in positions:
        by_market[p.name].append(p)
    dist = {0.0: 1.0}
    for legs in by_market.values():
        py = legs[0].prob_yes
        yes = sum(l.pnl_if_yes for l in legs)
        no = sum(l.pnl_if_no for l in legs)
        nxt: dict[float, float] = defaultdict(float)
        for x, p in dist.items():
            nxt[round((x + yes) / resolution) * resolution] += p * py
            nxt[round((x + no) / resolution) * resolution] += p * (1 - py)
        dist = dict(nxt)
    return _report(dist, alpha)


def cholesky(m: list[list[float]]) -> list[list[float]]:
    n = len(m)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                v = m[i][i] - s
                if v <= 0:
                    raise ValueError("correlation matrix is not positive definite")
                L[i][j] = math.sqrt(v)
            else:
                L[i][j] = (m[i][j] - s) / L[j][j]
    return L


def monte_carlo(positions: list[Position], corr: list[list[float]] | None = None, *, n: int = 20000,
                alpha: float = 0.95, seed: int | None = 0) -> RiskReport:
    """Simulate outcomes with a Gaussian copula: market i resolves YES when Zᵢ < Φ⁻¹(pᵢ), with the
    Zs correlated by ``corr`` (one row per distinct market name, in first-seen order)."""
    names = list(dict.fromkeys(p.name for p in positions))
    probs = {p.name: p.prob_yes for p in positions}
    k = len(names)
    L = cholesky(corr) if corr else None
    nd = NormalDist()
    thresh = [nd.inv_cdf(min(max(probs[nm], 1e-12), 1 - 1e-12)) for nm in names]
    rng = random.Random(seed)
    dist: dict[float, float] = defaultdict(float)
    for _ in range(n):
        e = [rng.gauss(0, 1) for _ in range(k)]
        z = [sum(L[i][j] * e[j] for j in range(i + 1)) for i in range(k)] if L else e
        yes = {nm: z[i] < thresh[i] for i, nm in enumerate(names)}
        pnl = sum(p.pnl_if_yes if yes[p.name] else p.pnl_if_no for p in positions)
        dist[round(pnl, 2)] += 1 / n
    return _report(dict(dist), alpha)
