"""Read-only Polymarket data: Gamma (metadata) and CLOB (books, history). No key needed."""

from __future__ import annotations

import json
from typing import Any

from ..core import Market, OrderBook
from .http import ApiError, f, get_json

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"


def _jlist(x: Any) -> list:
    if isinstance(x, list):
        return x
    try:
        return json.loads(x or "[]")
    except (TypeError, ValueError):
        return []


def _market(m: dict[str, Any], event_id: str | None = None) -> Market:
    tokens = _jlist(m.get("clobTokenIds"))
    prices = [f(p) for p in _jlist(m.get("outcomePrices"))]
    return Market(
        venue="polymarket",
        id=m.get("slug") or m.get("conditionId", ""),
        title=m.get("question", ""),
        yes_bid=f(m.get("bestBid")),
        yes_ask=f(m.get("bestAsk")),
        last=f(m.get("lastTradePrice")) or (prices[0] if prices else None),
        volume=f(m.get("volume24hr")),
        close_time=m.get("endDate"),
        event_id=event_id,
        subtitle=m.get("groupItemTitle"),
        extra={
            "yes_token": tokens[0] if tokens else None,
            "no_token": tokens[1] if len(tokens) > 1 else None,
            "condition_id": m.get("conditionId"),
            "neg_risk": bool(m.get("negRisk")),
            "active": m.get("active"), "closed": m.get("closed"),
            "tick": f(m.get("orderPriceMinTickSize")),
        },
    )


class PolymarketClient:
    def __init__(self, gamma: str = GAMMA, clob: str = CLOB) -> None:
        self.gamma, self.clob = gamma, clob

    def markets(self, limit: int = 50, order: str = "volume24hr", **params: Any) -> list[Market]:
        d = get_json(self.gamma, "/markets", {"active": "true", "closed": "false", "limit": limit,
                                              "order": order, "ascending": "false", **params})
        return [_market(m) for m in d]

    def market(self, slug: str) -> Market:
        d = get_json(self.gamma, "/markets", {"slug": slug})
        if not d:
            raise KeyError(slug)
        return _market(d[0])

    def events(self, limit: int = 50, order: str = "volume24hr", **params: Any) -> list[dict[str, Any]]:
        """Events with their markets. ``neg_risk`` events are mutually exclusive and exhaustive."""
        d = get_json(self.gamma, "/events", {"active": "true", "closed": "false", "limit": limit,
                                             "order": order, "ascending": "false", **params})
        out = []
        for e in d:
            ms = [_market(m, e.get("slug")) for m in e.get("markets", []) if not m.get("closed")]
            out.append({"slug": e.get("slug"), "title": e.get("title"), "neg_risk": bool(e.get("negRisk")), "markets": ms})
        return out

    def orderbook(self, token_id: str) -> OrderBook:
        try:
            d = get_json(self.clob, "/book", {"token_id": token_id})
        except ApiError as exc:
            if exc.status == 404:  # no orderbook exists for this token yet
                return OrderBook([], [], venue="polymarket", market_id=token_id)
            raise
        return OrderBook.from_levels(
            [(l["price"], l["size"]) for l in d.get("bids", [])],
            [(l["price"], l["size"]) for l in d.get("asks", [])],
            venue="polymarket", market_id=token_id,
            ts=(f(d.get("timestamp")) or 0) / 1000 or None,
        )

    def history(self, token_id: str, interval: str = "1w", fidelity_min: int = 60) -> list[tuple[int, float]]:
        d = get_json(self.clob, "/prices-history", {"market": token_id, "interval": interval, "fidelity": fidelity_min})
        return [(int(p["t"]), float(p["p"])) for p in d.get("history", [])]
