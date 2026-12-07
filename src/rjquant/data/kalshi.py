"""Read-only Kalshi market data (public endpoints, no API key)."""

from __future__ import annotations

from typing import Any, Iterator

from ..core import Market, OrderBook
from .http import f, get_json

BASE = "https://api.elections.kalshi.com/trade-api/v2"


def _market(m: dict[str, Any]) -> Market:
    bid, ask = f(m.get("yes_bid_dollars")), f(m.get("yes_ask_dollars"))
    return Market(
        venue="kalshi",
        id=m["ticker"],
        title=m.get("title", ""),
        yes_bid=bid if bid else None,  # Kalshi reports 0 for "no bid"
        yes_ask=ask if ask and ask < 1 else None,
        last=f(m.get("last_price_dollars")),
        volume=f(m.get("volume_fp")),
        close_time=m.get("close_time"),
        event_id=m.get("event_ticker"),
        subtitle=m.get("yes_sub_title"),
        extra={k: m.get(k) for k in ("strike_type", "floor_strike", "cap_strike", "status", "result", "open_interest_fp")},
    )


class KalshiClient:
    def __init__(self, base: str = BASE) -> None:
        self.base = base

    def _get(self, path: str, **params: Any) -> Any:
        return get_json(self.base, path, params)

    def iter_markets(self, *, series_ticker: str | None = None, event_ticker: str | None = None,
                     status: str | None = "open", page_size: int = 200, max_pages: int = 10) -> Iterator[Market]:
        cursor = None
        for _ in range(max_pages):
            d = self._get("/markets", series_ticker=series_ticker, event_ticker=event_ticker,
                          status=status, limit=page_size, cursor=cursor)
            for m in d.get("markets", []):
                yield _market(m)
            cursor = d.get("cursor")
            if not cursor:
                return

    def markets(self, **kw: Any) -> list[Market]:
        return list(self.iter_markets(**kw))

    def market(self, ticker: str) -> Market:
        return _market(self._get(f"/markets/{ticker}")["market"])

    def event(self, event_ticker: str) -> list[Market]:
        return self.markets(event_ticker=event_ticker, status=None)

    def orderbook(self, ticker: str, depth: int | None = None) -> OrderBook:
        d = self._get(f"/markets/{ticker}/orderbook", depth=depth)
        ob = d.get("orderbook_fp") or {}
        yes_bids = [(p, s) for p, s in ob.get("yes_dollars") or []]
        # A NO bid at q is a YES ask at 1 - q.
        yes_asks = [(round(1 - float(p), 10), s) for p, s in ob.get("no_dollars") or []]
        return OrderBook.from_levels(yes_bids, yes_asks, venue="kalshi", market_id=ticker)

    def trades(self, ticker: str, limit: int = 100) -> list[dict[str, Any]]:
        out = []
        for t in self._get("/markets/trades", ticker=ticker, limit=limit).get("trades", []):
            out.append({
                "time": t["created_time"], "price": f(t.get("yes_price_dollars")),
                "size": f(t.get("count_fp")), "taker_side": t.get("taker_side"),
            })
        return out

    def history(self, ticker: str, start_ts: int, end_ts: int, interval_min: int = 60,
                series_ticker: str | None = None) -> list[tuple[int, float]]:
        """(unix_ts, close price) candles. ``interval_min`` is 1, 60 or 1440."""
        series = series_ticker or ticker.split("-")[0]
        d = self._get(f"/series/{series}/markets/{ticker}/candlesticks",
                      start_ts=start_ts, end_ts=end_ts, period_interval=interval_min)
        out = []
        for c in d.get("candlesticks", []):
            px = f((c.get("price") or {}).get("close_dollars"))
            if px is not None:
                out.append((int(c["end_period_ts"]), px))
        return out
