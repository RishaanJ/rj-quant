"""Backtest on real settled Kalshi markets: NYC daily-high buckets.

Pulls recently settled markets in a series, their hourly price history, and the outcome,
then compares strategies after Kalshi fees. Also scores the market's own calibration.

    uv run python examples/backtest_weather.py --series KXHIGHNY --markets 120
"""

import argparse

from rjquant import backtest, calibration
from rjquant.data import KalshiClient
from rjquant.pricing import KalshiFees


def load(series: str, n: int):
    kc = KalshiClient()
    data = []
    for m in kc.iter_markets(series_ticker=series, status="settled", page_size=200, max_pages=5):
        if m.extra.get("result") not in ("yes", "no") or not m.close_time:
            continue
        from datetime import datetime
        close = int(datetime.fromisoformat(m.close_time.replace("Z", "+00:00")).timestamp())
        hist = kc.history(m.id, close - 3 * 86400, close, interval_min=60, series_ticker=series)
        hist = [(t, p) for t, p in hist if t < close - 3600]  # nothing from the final hour
        if len(hist) >= 6:
            data.append(([backtest.Bar.from_price(t, p, spread=0.02) for t, p in hist], int(m.extra["result"] == "yes")))
        if len(data) >= n:
            break
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="KXHIGHNY")
    ap.add_argument("--markets", type=int, default=120)
    a = ap.parse_args()
    data = load(a.series, a.markets)
    print(f"{len(data)} settled {a.series} markets with history\n")

    strategies = {
        "fade longshots (<8¢) and favourites (>92¢)": lambda: backtest.fade_extremes(0.08, 0.92, 10),
        "momentum (6h, 10¢)": lambda: backtest.momentum(6, 0.10, 10),
    }
    for name, factory in strategies.items():
        s, _ = backtest.run_many(data, factory, fees=KalshiFees())
        print(f"{name:<44} P&L ${s.total_pnl:+8.2f}  fees ${s.total_fees:6.2f}  "
              f"win {s.win_rate * 100:4.0f}%  sharpe {s.sharpe:+.2f}")

    # How calibrated was the market 24h before close?
    probs = [bars[max(0, len(bars) - 24)].mid for bars, _ in data]
    outs = [o for _, o in data]
    m = calibration.murphy(probs, outs, bins=5)
    print(f"\nmarket calibration ~24h out: Brier {calibration.brier(probs, outs):.4f} "
          f"(reliability {m.reliability:.4f}, resolution {m.resolution:.4f}), "
          f"skill vs base rate {calibration.brier_skill(probs, outs):+.2f}")
    for b in calibration.reliability(probs, outs, bins=5):
        print(f"  priced {b.lo * 100:3.0f}–{b.hi * 100:3.0f}¢: n={b.n:3d}, avg price {b.mean_forecast * 100:5.1f}¢, "
              f"resolved YES {b.observed * 100:5.1f}%")


if __name__ == "__main__":
    main()
