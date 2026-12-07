"""Discipline the clock, measure Kalshi, then fire a paper order at the top of the next minute,
latency-compensated, against the live order book.

    uv run python examples/timed_paper_order.py KXHIGHNY-26DEC08-B49.5
"""

import sys

from rjquant.data import KalshiClient
from rjquant.paper import PaperBroker
from rjquant.pricing import KalshiFees
from rjquant.timing import DisciplinedClock, fire_at, probe, send_time_ns

ticker = sys.argv[1]
clock = DisciplinedClock.from_ntp()
print(f"clock: {clock.source}, OS clock off by {clock.system_offset_ns() / 1e6:+.2f} ms")
rep = probe("kalshi", clock, edge_samples=6)
print(f"kalshi one-way ≈ {rep.one_way_ns / 1e6:.1f} ms, skew {rep.skew_ns / 1e6:+.1f} ± {rep.skew_uncertainty_ns / 1e6:.1f} ms")

kc = KalshiClient()
broker = PaperBroker(cash=1000, fees=KalshiFees())
event = (clock.now_ns() // 60_000_000_000 + 1) * 60_000_000_000
send = send_time_ns(event, rep)


def go():
    book = kc.orderbook(ticker)  # in live trading this would be a pre-signed order send
    return broker.submit(ticker, "buy", 10, (book.best_ask or 0.99), book)


print(f"waiting {(send - clock.now_ns()) / 1e9:.1f}s for the top of the minute…")
r = fire_at(clock, send, go)
print(f"fired {r.error_ns / 1e3:+.0f} µs from target; order {r.result.status}, "
      f"{r.result.filled:g} filled; cash now ${broker.cash:.2f}")
