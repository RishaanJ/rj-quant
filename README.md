<p align="center">
  <img src="assets/banner.svg" alt="rj-quant: a quant toolkit for prediction markets" width="100%">
</p>

<p align="center">
  <a href="https://github.com/RishaanJ/rj-quant/actions/workflows/ci.yml"><img src="https://github.com/RishaanJ/rj-quant/actions/workflows/ci.yml/badge.svg" alt="ci"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-0891b2" alt="python 3.11+">
  <img src="https://img.shields.io/badge/dependencies-0-fbbf24" alt="zero dependencies">
  <img src="https://img.shields.io/badge/venues-Kalshi%20%C2%B7%20Polymarket-22d3ee" alt="Kalshi and Polymarket">
  <img src="https://img.shields.io/badge/license-MIT-64748b" alt="MIT">
</p>

**rj-quant** is a toolkit for trading prediction markets the way a quant desk trades
derivatives. It's in the spirit of `gs-quant`, but built for $1 binary contracts: it knows what
time it really is, prices contracts, finds mispricings, sizes bets, measures risk, tests
strategies and executes. Everything is plain Python standard library, with nothing to install
beyond the package itself.

```bash
git clone https://github.com/RishaanJ/rj-quant && cd rj-quant
uv sync            # or: pip install -e .
uv run rjq --help
```

<p align="center"><img src="assets/modules.svg" alt="modules: sense, price, decide, act and learn" width="100%"></p>

## The toolkit

| | module | what it does |
|---|---|---|
| ⏱ | [`timing`](src/rjquant/timing) | GPS (PPS) or NTP-disciplined clock; venue round trip and clock skew to ±RTT; fires orders with µs precision, early by the one-way latency |
| 📡 | [`data`](src/rjquant/data) | Read-only Kalshi and Polymarket clients: markets, events, order books, trades, price history. No API keys |
| 📖 | [`orderbook`](src/rjquant/orderbook.py) | Mid, microprice, imbalance, depth, walk-the-book fills, slippage and impact curves |
| 🏷 | [`pricing`](src/rjquant/pricing.py) | Odds conversion; Kalshi and Polymarket fee models; de-vig by multiplicative, additive, power or Shin |
| ⚖️ | [`arbitrage`](src/rjquant/arbitrage.py) | Sum-to-one arbitrage on exhaustive outcome sets and cross-venue YES+NO pairs, after fees |
| 🪜 | [`ladder`](src/rjquant/ladder.py) | Strike ladders: monotonicity arbs, isotonic repair, and the market's implied distribution (mean, sd, quantiles) |
| 🎯 | [`sizing`](src/rjquant/sizing.py) | Kelly for binaries (YES or NO side, fee-aware, fractional and capped) and for mutually exclusive outcomes |
| 🛡 | [`risk`](src/rjquant/risk.py) | Exact P&L distribution for independent contracts; Gaussian-copula Monte Carlo for correlated ones; VaR, CVaR |
| 📐 | [`models`](src/rjquant/models.py) | Digital pricing (normal and lognormal), bucket probabilities, logit volatility, probability cones, Bayes updates |
| 🧮 | [`aggregate`](src/rjquant/aggregate.py) | Combine forecasts: linear, log-odds, median and trimmed pools; extremizing; Brier-based weights |
| 🎚 | [`calibration`](src/rjquant/calibration.py) | Brier, log loss, Brier skill vs the market, Murphy decomposition, reliability bins, ECE |
| 🔁 | [`backtest`](src/rjquant/backtest.py) | Event-driven, fee-aware backtests that settle at $1/$0, with example strategies and multi-market summaries |
| 🏦 | [`marketmaking`](src/rjquant/marketmaking.py) | Avellaneda–Stoikov quoting in log-odds space with inventory skew and tick rounding |
| 🧾 | [`paper`](src/rjquant/paper.py) | Paper broker that walks real order books, rests limit orders, charges fees and settles |

## A tour, with live data

The examples below are real output from December 2026.

**What does the market think tomorrow's high in NYC will be, and where does my forecast disagree?**

```
$ rjq ladder KXHIGHNY-26DEC08 --model-mean 50 --model-sd 1.8
bucket           range     bid     ask  implied   model       signal
────────────  ────────  ──────  ──────  ───────  ──────  ───────────  ─────────────────────────
44° or below  [−∞, 44]    1.0¢    2.0¢     1.5%    0.1%                                       █
45° to 46°    [45, 46]    1.0¢    2.0¢     1.5%    2.5%                                       █
47° to 48°    [47, 48]   15.0¢   16.0¢    16.0%   17.6%                                  ██████
49° to 50°    [49, 50]   60.0¢   61.0¢    62.4%   40.7%  SELL +19.3¢  █████████████████████████
51° to 52°    [51, 52]   16.0¢   17.0¢    17.0%   30.8%  BUY  +13.8¢                    ███████
53° or above  [53, +∞]    1.0¢    2.0¢     1.5%    8.2%   BUY  +6.2¢                          █

implied mean 49.43   sd 1.54   median 49.5   90% range [47.5, 51.5]
sum of asks 100.0¢, sum of bids  94.0¢: no arbitrage after fees
```

**What will it actually cost to buy?** Fees are convex, books are thin, and the quoted price
isn't what you pay:

```
$ rjq book kalshi KXHIGHNY-26DEC08-B49.5
            51 @  60.0¢   │    61.0¢ x 4
            28 @  59.0¢   │    62.0¢ x 9
            67 @  58.0¢   │    64.0¢ x 99
  mid  60.5¢   microprice  60.9¢   spread   1.0¢   imbalance +0.13

  buying YES, all-in average price by size (fees included):
        10:  63.3¢
       100:  65.3¢
     1,000:  68.2¢
```

**Is anything mispriced right now?** The scanner checks Polymarket's mutually exclusive events,
then re-checks every hit against the live CLOB books, because Gamma's cached quotes go stale:

```
$ rjq arb polymarket
TIME Person of the Year 2026: Which theme?: buy every NO +0.10¢/set, up to 201 sets ($0.20)
PGL Major Singapore 2026: Winner: gone on the live book
Fed Decision in January?: buy every YES +0.80¢/set, up to 16 sets ($0.13)
```

**How much should I bet?**

```
$ rjq kelly --prob 0.41 --ask 0.61 --bid 0.60
buy NO at  42.0¢ all-in (your P(NO) = 59.0%, edge +17.0¢)
full Kelly 29.3% of bankroll → using 7.33% (0.25× Kelly, cap 20%)
= 174 contracts on a $1,000 bankroll; expected log growth 2.567% per bet
```

**Does a simple strategy survive fees on real settled markets?**
([`examples/backtest_weather.py`](examples/backtest_weather.py))

```
80 settled KXHIGHNY markets with history
fade longshots (<8¢) and favourites (>92¢)   P&L $   +8.13  fees $  1.57  win   64%  sharpe +0.83
momentum (6h, 10¢)                           P&L $   +4.67  fees $ 12.53  win   54%  sharpe +0.22

market calibration ~24h out: Brier 0.0733 (reliability 0.0054, resolution 0.0796), skill vs base rate +0.49
  priced   0– 20¢: n= 53, avg price   3.3¢, resolved YES   0.0%
  priced  60– 80¢: n=  7, avg price  63.9¢, resolved YES  85.7%
```

That's 80 markets, not evidence. The point is that the whole loop of data, strategy, fees,
settlement and scoring runs in about 30 lines.

**Then fire on the instant.**
([`examples/timed_paper_order.py`](examples/timed_paper_order.py))

```
clock: ntp (3 servers), OS clock off by +10.71 ms
kalshi one-way ≈ 7.9 ms, skew -47.2 ± 61.3 ms
waiting 20.9s for the top of the minute…
fired +18 µs from target; order open, 4 filled; cash now $997.49
```

## In Python

```python
from rjquant import ladder, models, sizing
from rjquant.data import KalshiClient
from rjquant.pricing import KalshiFees

dist = ladder.from_buckets(ladder.kalshi_buckets(KalshiClient().event("KXHIGHNY-26DEC08")))
mine = models.bucket_probs_normal(mean=50, sd=1.8, buckets=dist.buckets)

for bucket, p in zip(dist.buckets, mine):
    bet = sizing.kelly(p, bucket.ask, bucket.bid, fees=KalshiFees())
    if bet.side != "none":
        print(bucket.name, bet.side, bet.contracts(bankroll=1_000))
```

```python
from rjquant import risk

book = [risk.Position("fed-hold", "YES", 200, 0.62, prob_yes=0.70),
        risk.Position("cpi-3pct", "NO", 150, 0.45, prob_yes=0.48)]
risk.exact(book)                                        # independent outcomes
risk.monte_carlo(book, corr=[[1, .6], [.6, 1]])         # macro events move together
```

```python
from rjquant.timing import DisciplinedClock, probe, send_time_ns, fire_at

clock = DisciplinedClock.from_gpsd()                    # or .from_ntp()
rep = probe("kalshi", clock)
fire_at(clock, send_time_ns(event_ns, rep), place_order)
```

## Commands

```
rjq markets  kalshi|polymarket            list markets (--series KXHIGHNY, --event …)
rjq book     kalshi|polymarket ID         book, microprice, all-in cost by size
rjq ladder   EVENT [--model-mean --model-sd]   implied distribution vs your model
rjq arb      polymarket | kalshi EVENT    sum-to-one arbitrage, verified on live books
rjq kelly    --prob --ask --bid           position size
rjq odds     0.62 | --kind american -150  conversions + fees + breakeven
rjq devig    0.55 0.30 0.22               four de-vig methods side by side
rjq pool     0.7 0.8 0.65                 combine forecasts
rjq vol      kalshi|polymarket ID         logit volatility + probability cone
rjq timing   ntp | gps | venue | bench | plan
```

## On timing, honestly

GPS gives you microsecond time, but from a home connection the jitter to Kalshi is 18–170 ms,
so in practice the order of importance is:

1. **Network**: wired, warm connections, pre-signed orders, and a VPS near the venue.
   Measure with `rjq timing venue` before you pay for one.
2. **Clock**: NTP gets you within a few ms. GPS PPS (a u-blox receiver plus gpsd, ideally feeding
   chrony) removes clock error entirely, which matters once you're close to the venue.
3. **Scheduler**: on macOS the median fire error is about 6 µs, but OS preemption puts the tail
   at 1–15 ms. For a tight tail, use Linux with a pinned core and real-time priority.

Venues only publish their clocks to the second. `probe()` still pins their skew to about the
round trip by bisecting their second boundary and intersecting the bounds with Marzullo's
algorithm, the same idea NTP uses.

## Design

- **Zero dependencies.** Standard library only, so it's easy to audit and to deploy on a small VPS.
  (`pyserial` is optional, for raw NMEA GPS.)
- **Prices are probabilities.** Everything is in [0, 1]; Kalshi's 37¢ is `0.37`.
- **Fees everywhere.** Arbitrage, Kelly, backtests and the paper broker all take a `FeeModel`.
  Kalshi's fee is convex, so a 1¢ edge at 50¢ is negative after fees.
- **Read-only.** No order placement against real venues yet; `paper` is the execution target.

## Development

```bash
uv run pytest            # 38 tests, offline (fake NTP, gpsd and HTTP servers)
```

## Disclaimer

Research software. Nothing here is investment advice. Prediction markets carry real risk,
including resolution risk: two venues' versions of "the same question" can settle differently.
Check each venue's terms and your local laws before trading.
