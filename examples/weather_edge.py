"""Compare your forecast to the market's implied distribution for a Kalshi temperature event,
then Kelly-size every bucket where you disagree.

    uv run python examples/weather_edge.py KXHIGHNY-26DEC08 --mean 50 --sd 1.8
"""

import argparse

from rjquant import ladder, models, sizing
from rjquant.data import KalshiClient
from rjquant.pricing import KalshiFees

ap = argparse.ArgumentParser()
ap.add_argument("event")
ap.add_argument("--mean", type=float, required=True, help="e.g. the NWS point forecast high")
ap.add_argument("--sd", type=float, default=2.0, help="your forecast error; ~2°F a day out")
ap.add_argument("--bankroll", type=float, default=1000)
a = ap.parse_args()

dist = ladder.from_buckets(ladder.kalshi_buckets(KalshiClient().event(a.event)))
model = models.bucket_probs_normal(a.mean, a.sd, dist.buckets)
print(f"market: mean {dist.mean():.1f}, sd {dist.std():.1f}   you: mean {a.mean}, sd {a.sd}\n")
for b, p in zip(dist.buckets, model):
    bet = sizing.kelly(p, b.ask, b.bid, fees=KalshiFees())
    action = f"buy {bet.side} ×{bet.contracts(a.bankroll)} @ {bet.price * 100:.0f}¢" if bet.side != "none" else "pass"
    print(f"  {b.name:<14} market {b.prob * 100:5.1f}%  you {p * 100:5.1f}%  → {action}")
