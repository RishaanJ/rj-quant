"""``rjq`` subcommands for the market tools (timing lives in cli.py)."""

from __future__ import annotations

import argparse
import time

from . import aggregate, arbitrage, ladder, models, orderbook, pricing, sizing
from .core import Market, OrderBook
from .data import KalshiClient, PolymarketClient

FEES = {"kalshi": pricing.KalshiFees(), "polymarket": pricing.ProportionalFees()}


def c(p: float | None) -> str:
    return "  —  " if p is None else f"{p * 100:5.1f}¢"


def table(rows: list[list[str]], header: list[str]) -> None:
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = lambda r: "  ".join(str(x).ljust(n) if i == 0 else str(x).rjust(n) for i, (x, n) in enumerate(zip(r, w)))
    print(line(header))
    print("  ".join("─" * n for n in w))
    for r in rows:
        print(line(r))


def trunc(s: str, n: int = 48) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


# --------------------------------------------------------------------------- markets
def cmd_markets(a: argparse.Namespace) -> None:
    if a.venue == "kalshi":
        ms = KalshiClient().markets(series_ticker=a.series, event_ticker=a.event, max_pages=1, page_size=a.n)
    else:
        ms = PolymarketClient().markets(limit=a.n)
    ms = sorted(ms, key=lambda m: -(m.volume or 0))[: a.n]
    table([[trunc(m.id, 34), trunc(m.subtitle or m.title, 40), c(m.yes_bid), c(m.yes_ask), f"{m.volume or 0:,.0f}"] for m in ms],
          ["id", "market", "bid", "ask", "volume"])


def _book(venue: str, ident: str) -> tuple[OrderBook, Market]:
    if venue == "kalshi":
        kc = KalshiClient()
        return kc.orderbook(ident), kc.market(ident)
    pc = PolymarketClient()
    m = pc.market(ident)
    return pc.orderbook(m.extra["yes_token"]), m


def cmd_book(a: argparse.Namespace) -> None:
    book, m = _book(a.venue, a.id)
    s = orderbook.summarize(book)
    print(f"{m.title}\n")
    for lvl_b, lvl_a in zip(book.bids[: a.depth] + [None] * a.depth, book.asks[: a.depth] + [None] * a.depth):
        if lvl_b is None and lvl_a is None:
            break
        lb = f"{lvl_b.size:>12,.0f} @ {c(lvl_b.price)}" if lvl_b else " " * 22
        la = f"{c(lvl_a.price)} x {lvl_a.size:<12,.0f}" if lvl_a else ""
        print(f"  {lb}   │   {la}")
    print(f"\n  mid {c(s.mid)}   microprice {c(s.microprice)}   spread {c(s.spread)}   "
          f"imbalance {s.imbalance:+.2f}" if s.imbalance is not None else "")
    print(f"  depth within 5¢: {s.bid_depth_5c:,.0f} bid / {s.ask_depth_5c:,.0f} ask")
    print("\n  buying YES, all-in average price by size (fees included):")
    fees = FEES[a.venue]
    for size in (10, 100, 1000, 10000):
        fl = orderbook.fill(book, "buy", size)
        if fl.filled:
            avg = (fl.cost + fees.fee(fl.avg_price, fl.filled)) / fl.filled
            note = "" if fl.complete else f"  (only {fl.filled:,.0f} available)"
            print(f"    {size:>6,}: {c(avg)}{note}")


# --------------------------------------------------------------------------- ladder
def cmd_ladder(a: argparse.Namespace) -> None:
    ms = KalshiClient().event(a.event)
    buckets = ladder.kalshi_buckets(ms, integer=not a.continuous)
    if not buckets:
        raise SystemExit("no range markets with prices in that event")
    dist = ladder.from_buckets(buckets)
    model = models.bucket_probs_normal(a.model_mean, a.model_sd, dist.buckets, integer=not a.continuous) \
        if a.model_mean is not None else None
    rows = []
    for i, b in enumerate(dist.buckets):
        lo = "−∞" if b.lo is None else f"{b.lo:g}"
        hi = "+∞" if b.hi is None else f"{b.hi:g}"
        bar = "█" * round(b.prob * 40)
        row = [trunc(b.name, 22), f"[{lo}, {hi}]", c(b.bid), c(b.ask), f"{b.prob * 100:5.1f}%", bar]
        if model:
            mp = model[i]
            edge = ""
            if b.ask is not None and mp - b.ask > a.edge:
                edge = f"BUY  +{(mp - b.ask) * 100:.1f}¢"
            elif b.bid is not None and b.bid - mp > a.edge:
                edge = f"SELL +{(b.bid - mp) * 100:.1f}¢"
            row[5:5] = [f"{mp * 100:5.1f}%", edge]
        rows.append(row)
    hdr = ["bucket", "range", "bid", "ask", "implied"] + (["model", "signal"] if model else []) + [""]
    table(rows, hdr)
    print(f"\nmid prices sum to {dist.raw_total * 100:.1f}% (normalized above)")
    print(f"implied mean {dist.mean():.2f}   sd {dist.std():.2f}   median {dist.quantile(0.5):g}   "
          f"90% range [{dist.quantile(0.05):g}, {dist.quantile(0.95):g}]")
    q = [arbitrage.Quote(b.name, b.bid, b.ask, fees=FEES["kalshi"]) for b in dist.buckets]
    ops = arbitrage.exhaustive_set(q)
    sc = arbitrage.sum_check(q)
    print(f"sum of asks {c(sc['sum_asks'])}, sum of bids {c(sc['sum_bids'])}: "
          + ("ARB: " + "; ".join(f"{o.kind} edge {o.edge * 100:.1f}¢/set" for o in ops) if ops else "no arbitrage after fees"))


# --------------------------------------------------------------------------- arb
def cmd_arb(a: argparse.Namespace) -> None:
    found = 0
    if a.venue == "polymarket":
        events = [e for e in PolymarketClient().events(limit=a.n) if e["neg_risk"] and len(e["markets"]) > 1]
        print(f"scanning {len(events)} mutually exclusive Polymarket events…\n")
        rows = []
        for e in events:
            q = [arbitrage.Quote.from_market(m, FEES["polymarket"]) for m in e["markets"]]
            sc = arbitrage.sum_check(q)
            ops = arbitrage.exhaustive_set(q)
            found += len(ops)
            rows.append([trunc(e["title"], 46), str(sc["n"]), c(sc["sum_bids"]), c(sc["sum_asks"]),
                         ", ".join(f"{o.kind} +{o.edge * 100:.1f}¢" for o in ops) or "—"])
        table(rows, ["event", "n", "Σ bids", "Σ asks", "opportunity"])
        flagged = [e for e in events if arbitrage.exhaustive_set(
            [arbitrage.Quote.from_market(m, FEES["polymarket"]) for m in e["markets"]])]
        if flagged:
            print("\nre-checking flagged events against live CLOB order books (Gamma quotes can be stale)…")
            found = 0
            pc = PolymarketClient()
            for e in flagged:
                q = []
                for m in e["markets"]:
                    b = pc.orderbook(m.extra["yes_token"])
                    q.append(arbitrage.Quote(m.subtitle or m.id, b.best_bid, b.best_ask,
                                             b.bids[0].size if b.bids else 0, b.asks[0].size if b.asks else 0,
                                             FEES["polymarket"]))
                ops = arbitrage.exhaustive_set(q)
                found += len(ops)
                verdict = "; ".join(f"{o.kind} +{o.edge * 100:.2f}¢/set, up to {o.max_sets:,.0f} sets "
                                    f"(${o.edge * o.max_sets:,.2f})" for o in ops) or "gone on the live book"
                print(f"  {trunc(e['title'], 46)}: {verdict}")
    else:
        ms = KalshiClient().event(a.event)
        q = [arbitrage.Quote.from_market(m, FEES["kalshi"]) for m in ms]
        sc = arbitrage.sum_check(q)
        ops = arbitrage.exhaustive_set(q)
        found = len(ops)
        print(f"{a.event}: {sc['n']} outcomes, Σ bids {c(sc['sum_bids'])}, Σ asks {c(sc['sum_asks'])}")
        for o in ops:
            print(f"  {o.kind}: cost {o.cost:.3f}, pays {o.payout:.0f}, edge {o.edge * 100:.2f}¢ ({o.return_pct:.2f}%)")
    print(f"\n{found} opportunit{'y' if found == 1 else 'ies'} after fees. "
          "Edges are at top-of-book size only; check rules match before trading.")


# --------------------------------------------------------------------------- calculators
def cmd_kelly(a: argparse.Namespace) -> None:
    bet = sizing.kelly(a.prob, a.ask, a.bid, fees=FEES.get(a.venue, pricing.NoFees()), fraction=a.fraction, cap=a.cap)
    if bet.side == "none":
        print("no edge after fees: don't bet")
        return
    print(f"buy {bet.side} at {c(bet.price)} all-in (your P({bet.side}) = {bet.prob * 100:.1f}%, edge {bet.edge * 100:+.1f}¢)")
    print(f"full Kelly {bet.full_kelly * 100:.1f}% of bankroll → using {bet.fraction * 100:.2f}% "
          f"({a.fraction:g}× Kelly, cap {a.cap * 100:g}%)")
    print(f"= {bet.contracts(a.bankroll):,} contracts on a ${a.bankroll:,.0f} bankroll; "
          f"expected log growth {bet.growth * 100:.3f}% per bet")


def cmd_odds(a: argparse.Namespace) -> None:
    p = a.value
    if a.kind == "american":
        p = pricing.from_american(a.value)
    elif a.kind == "decimal":
        p = pricing.from_decimal(a.value)
    elif p > 1:
        p = p / 100
    am = pricing.to_american(p)
    print(f"probability {p * 100:.2f}%   decimal {pricing.to_decimal(p):.3f}   american {am:+.0f}   "
          f"fractional {pricing.to_fractional(p):.2f}/1   log-odds {models.logit(p):+.3f}")
    for v, fm in FEES.items():
        f1 = fm.fee(p, 1)
        f100 = fm.fee(p, 100)
        print(f"  {v:<10} taker fee: {f1 * 100:.2f}¢ on 1 contract, ${f100:.2f} on 100 → breakeven {pricing.all_in_price(p, fm, 100) * 100:.2f}%")


def cmd_devig(a: argparse.Namespace) -> None:
    ps = [x / 100 if x > 1 else x for x in a.prices]
    print(f"overround {pricing.overround(ps) * 100:+.2f}%")
    methods = ["multiplicative", "additive", "power", "shin"]
    res = {m: pricing.devig(ps, m) for m in methods}
    table([[f"#{i + 1}", c(p)] + [f"{res[m][i] * 100:.2f}%" for m in methods] for i, p in enumerate(ps)],
          ["", "price"] + methods)


def cmd_pool(a: argparse.Namespace) -> None:
    ps = [x / 100 if x > 1 else x for x in a.probs]
    lin, lo = aggregate.linear_pool(ps), aggregate.logodds_pool(ps)
    print(f"linear {lin * 100:.2f}%   log-odds {lo * 100:.2f}%   median {aggregate.median_pool(ps) * 100:.2f}%   "
          f"extremized(log-odds, a={a.a}) {aggregate.extremize(lo, a.a) * 100:.2f}%")


def cmd_vol(a: argparse.Namespace) -> None:
    if a.venue == "kalshi":
        now = int(time.time())
        series = KalshiClient().history(a.id, now - a.days * 86400, now, interval_min=60)
    else:
        m = PolymarketClient().market(a.id)
        series = PolymarketClient().history(m.extra["yes_token"], interval="max", fidelity_min=60)
        series = [s for s in series if s[0] >= time.time() - a.days * 86400]
    if len(series) < 3:
        raise SystemExit("not enough history")
    vol = models.logit_vol(series)
    p0 = series[-1][1]
    print(f"{len(series)} hourly points, last {c(p0)}; logit volatility {vol:.2f}/√year "
          f"({vol / (365.25 ** 0.5):.3f}/√day)")
    print("90% cone if nothing fundamental changes:")
    for h, lo, hi in models.probability_cone(p0, vol, [3600, 6 * 3600, 86400, 7 * 86400]):
        lbl = {3600: "1 hour", 21600: "6 hours", 86400: "1 day", 604800: "1 week"}[int(h)]
        print(f"  {lbl:<8} {c(lo)} – {c(hi)}")


def add_tools(sub: argparse._SubParsersAction) -> None:
    sp = sub.add_parser("markets", help="list markets (live data)")
    sp.add_argument("venue", choices=["kalshi", "polymarket"])
    sp.add_argument("--series", help="Kalshi series, e.g. KXHIGHNY")
    sp.add_argument("--event", help="Kalshi event ticker")
    sp.add_argument("-n", type=int, default=20)
    sp.set_defaults(fn=cmd_markets)

    sp = sub.add_parser("book", help="order book, microprice, cost to trade by size")
    sp.add_argument("venue", choices=["kalshi", "polymarket"])
    sp.add_argument("id", help="Kalshi ticker or Polymarket slug")
    sp.add_argument("--depth", type=int, default=8)
    sp.set_defaults(fn=cmd_book)

    sp = sub.add_parser("ladder", help="implied distribution of a Kalshi range event, vs your model")
    sp.add_argument("event", help="e.g. KXHIGHNY-26DEC08")
    sp.add_argument("--model-mean", type=float, help="your forecast mean (e.g. NWS forecast high)")
    sp.add_argument("--model-sd", type=float, default=2.0)
    sp.add_argument("--edge", type=float, default=0.03, help="min edge to flag, in price")
    sp.add_argument("--continuous", action="store_true", help="underlying isn't integer-valued")
    sp.set_defaults(fn=cmd_ladder)

    sp = sub.add_parser("arb", help="scan for sum-to-one arbitrage")
    sp.add_argument("venue", choices=["kalshi", "polymarket"])
    sp.add_argument("event", nargs="?", help="Kalshi event ticker")
    sp.add_argument("-n", type=int, default=100, help="Polymarket events to scan")
    sp.set_defaults(fn=cmd_arb)

    sp = sub.add_parser("kelly", help="Kelly position size for a binary")
    sp.add_argument("--prob", type=float, required=True, help="your probability of YES")
    sp.add_argument("--ask", type=float, help="YES ask")
    sp.add_argument("--bid", type=float, help="YES bid")
    sp.add_argument("--venue", default="kalshi", choices=["kalshi", "polymarket", "none"])
    sp.add_argument("--fraction", type=float, default=0.25)
    sp.add_argument("--cap", type=float, default=0.2)
    sp.add_argument("--bankroll", type=float, default=1000)
    sp.set_defaults(fn=cmd_kelly)

    sp = sub.add_parser("odds", help="convert odds and show fees")
    sp.add_argument("value", type=float)
    sp.add_argument("--kind", choices=["prob", "american", "decimal"], default="prob")
    sp.set_defaults(fn=cmd_odds)

    sp = sub.add_parser("devig", help="remove overround from exclusive outcome prices")
    sp.add_argument("prices", type=float, nargs="+")
    sp.set_defaults(fn=cmd_devig)

    sp = sub.add_parser("pool", help="combine probability forecasts")
    sp.add_argument("probs", type=float, nargs="+")
    sp.add_argument("-a", type=float, default=1.5, help="extremizing factor")
    sp.set_defaults(fn=cmd_pool)

    sp = sub.add_parser("vol", help="logit volatility and probability cone from price history")
    sp.add_argument("venue", choices=["kalshi", "polymarket"])
    sp.add_argument("id")
    sp.add_argument("--days", type=int, default=7)
    sp.set_defaults(fn=cmd_vol)
