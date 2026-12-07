import math

import pytest

from rjquant import aggregate, arbitrage, backtest, calibration, ladder, marketmaking, models, orderbook, pricing, risk, sizing
from rjquant.core import Market, OrderBook, logit, sigmoid
from rjquant.data import kalshi as kmod
from rjquant.data import polymarket as pmod
from rjquant.paper import PaperBroker

BOOK = OrderBook.from_levels(bids=[(0.48, 100), (0.47, 200), (0.45, 500)], asks=[(0.52, 50), (0.53, 100), (0.60, 1000)])


# ------------------------------------------------------------------ core / data
def test_logit_sigmoid_roundtrip():
    for p in (0.01, 0.3, 0.5, 0.97):
        assert sigmoid(logit(p)) == pytest.approx(p)


def test_book_flip():
    no = BOOK.flipped()
    assert no.best_bid == pytest.approx(0.48) and no.best_ask == pytest.approx(0.52)


def test_kalshi_parsing(monkeypatch):
    def fake(base, path, params=None, **kw):
        if path.endswith("/orderbook"):
            return {"orderbook_fp": {"yes_dollars": [["0.4000", "10.00"], ["0.4100", "5.00"]], "no_dollars": [["0.5500", "7.00"]]}}
        return {"market": {"ticker": "T", "title": "x", "yes_bid_dollars": "0.4100", "yes_ask_dollars": "0.4500",
                           "volume_fp": "12.00", "strike_type": "between", "floor_strike": 49, "cap_strike": 50}}
    monkeypatch.setattr(kmod, "get_json", fake)
    kc = kmod.KalshiClient()
    b = kc.orderbook("T")
    assert b.best_bid == pytest.approx(0.41) and b.best_ask == pytest.approx(0.45) and b.asks[0].size == 7
    m = kc.market("T")
    assert m.mid == pytest.approx(0.43) and m.extra["floor_strike"] == 49


def test_polymarket_parsing(monkeypatch):
    monkeypatch.setattr(pmod, "get_json", lambda *a, **k: [{"slug": "s", "question": "q", "bestBid": 0.2, "bestAsk": 0.22,
                                                           "clobTokenIds": '["111", "222"]', "outcomePrices": '["0.21","0.79"]'}])
    m = pmod.PolymarketClient().market("s")
    assert m.extra["yes_token"] == "111" and m.extra["no_token"] == "222" and m.mid == pytest.approx(0.21)


# ------------------------------------------------------------------ orderbook
def test_book_analytics():
    assert orderbook.mid(BOOK) == pytest.approx(0.50)
    assert orderbook.spread(BOOK) == pytest.approx(0.04)
    # more size on the bid -> microprice leans toward the ask
    assert orderbook.microprice(BOOK) == pytest.approx((0.48 * 50 + 0.52 * 100) / 150)
    f = orderbook.fill(BOOK, "buy", 120)
    assert f.filled == 120 and f.avg_price == pytest.approx((50 * 0.52 + 70 * 0.53) / 120) and f.levels == 2
    assert orderbook.fill(BOOK, "buy", 2000, limit=0.55).filled == 150
    assert orderbook.slippage(BOOK, "sell", 100) == pytest.approx(0.02)


# ------------------------------------------------------------------ pricing
def test_odds():
    assert pricing.from_american(pricing.to_american(0.62)) == pytest.approx(0.62)
    assert pricing.to_american(0.25) == pytest.approx(300)
    assert pricing.from_decimal(pricing.to_decimal(0.4)) == pytest.approx(0.4)


def test_kalshi_fees():
    fm = pricing.KalshiFees()
    assert fm.fee(0.5, 1) == 0.02  # 0.0175 rounds up to 2¢
    assert fm.fee(0.5, 100) == 1.75
    assert fm.fee(0.99, 1) == 0.01
    assert pricing.expected_value(0.6, 0.5, fm, 100) == pytest.approx(10 - 1.75)


@pytest.mark.parametrize("method", ["multiplicative", "additive", "power", "shin"])
def test_devig_sums_to_one(method):
    out = pricing.devig([0.55, 0.30, 0.22], method)
    assert sum(out) == pytest.approx(1, abs=1e-9)
    assert out[0] > out[1] > out[2]


def test_power_devig_shades_longshots():
    mult = pricing.devig([0.80, 0.25], "multiplicative")
    power = pricing.devig([0.80, 0.25], "power")
    assert power[1] < mult[1]


# ------------------------------------------------------------------ arbitrage
def test_exhaustive_arb():
    qs = [arbitrage.Quote("a", 0.30, 0.32), arbitrage.Quote("b", 0.30, 0.31), arbitrage.Quote("c", 0.33, 0.34, ask_size=5)]
    (op,) = arbitrage.exhaustive_set(qs)
    assert op.kind == "buy every YES" and op.edge == pytest.approx(0.03) and op.max_sets == 5
    rich = [arbitrage.Quote("a", 0.40, 0.42), arbitrage.Quote("b", 0.65, 0.66)]
    (op,) = arbitrage.exhaustive_set(rich)
    assert op.kind == "buy every NO" and op.edge == pytest.approx(0.05)
    # fees eat a thin edge
    assert not arbitrage.exhaustive_set([arbitrage.Quote(n, None, 0.33, fees=pricing.KalshiFees()) for n in "abc"])


def test_cross_venue():
    ops = arbitrage.cross_venue(arbitrage.Quote("k", 0.40, 0.42), arbitrage.Quote("p", 0.47, 0.49))
    assert len(ops) == 1 and ops[0].legs[0] == ("k", "YES", 0.42) and ops[0].edge == pytest.approx(0.05)


# ------------------------------------------------------------------ ladder
def test_ladder_violations_and_repair():
    rungs = [ladder.Rung(50, 0.6, 0.58, 0.60, "≥50"), ladder.Rung(55, 0.65, 0.63, 0.66, "≥55"), ladder.Rung(60, 0.2, 0.19, 0.21)]
    (v,) = ladder.violations(rungs)
    assert v.edge == pytest.approx(0.03) and "buy YES '≥50'" in v.describe()
    fixed = [r.prob for r in ladder.repair(rungs)]
    assert fixed == pytest.approx([0.625, 0.625, 0.2])


def test_distribution_from_kalshi_buckets():
    def mk(st, fl, cap, bid, ask):
        return Market("kalshi", f"{st}{fl}{cap}", "", bid, ask, extra={"strike_type": st, "floor_strike": fl, "cap_strike": cap})
    ms = [mk("less", None, 45, 0.04, 0.06), mk("between", 45, 46, 0.24, 0.26), mk("between", 47, 48, 0.49, 0.51),
          mk("greater", 48, None, 0.19, 0.21)]
    d = ladder.from_buckets(ladder.kalshi_buckets(ms))
    assert [b.lo for b in d.buckets] == [None, 45, 47, 49]
    assert sum(b.prob for b in d.buckets) == pytest.approx(1)
    assert 45 < d.mean() < 49 and d.mode().lo == 47 and d.quantile(0.5) == 47.5


# ------------------------------------------------------------------ sizing
def test_kelly_binary():
    bet = sizing.kelly(0.6, 0.5, fraction=1, cap=1)
    assert bet.side == "YES" and bet.full_kelly == pytest.approx(0.2)
    # the growth rate is maximized at full Kelly
    g = lambda f: sizing.growth_rate(f, 0.6, 0.5)
    assert g(0.2) > g(0.15) and g(0.2) > g(0.25)
    no = sizing.kelly(0.3, 0.52, 0.50)
    assert no.side == "NO" and no.price == pytest.approx(0.5)
    assert sizing.kelly(0.5, 0.51, 0.49).side == "none"


def test_kelly_exclusive():
    f = sizing.kelly_exclusive([0.5, 0.3, 0.2], [0.4, 0.3, 0.3])
    assert f[0] > 0 and f[2] == 0
    # one outcome alone reduces to the binary formula
    f1 = sizing.kelly_exclusive([0.6, 0.4], [0.5, 0.5])
    assert f1[0] == pytest.approx(0.2) and f1[1] == 0


# ------------------------------------------------------------------ risk
def test_exact_risk():
    p = [risk.Position("a", "YES", 100, 0.40, 0.5)]
    r = risk.exact(p)
    assert r.expected == pytest.approx(10) and r.worst == pytest.approx(-40) and r.best == pytest.approx(60)
    assert r.prob_loss == pytest.approx(0.5)
    two = risk.exact(p + [risk.Position("b", "NO", 100, 0.40, 0.5)])
    assert two.expected == pytest.approx(20) and two.prob_loss == pytest.approx(0.25)


def test_monte_carlo_correlation_fattens_tail():
    ps = [risk.Position(n, "YES", 100, 0.5, 0.5) for n in "abcd"]
    ind = risk.monte_carlo(ps, n=20000, seed=1)
    corr = [[1 if i == j else 0.8 for j in range(4)] for i in range(4)]
    cor = risk.monte_carlo(ps, corr, n=20000, seed=1)
    assert abs(ind.expected) < 5 and cor.std > ind.std * 1.4 and cor.prob_loss > ind.prob_loss


# ------------------------------------------------------------------ models
def test_digitals():
    assert models.digital_normal(50, 2, 50) == pytest.approx(0.5)
    assert models.digital_lognormal(101, 100, 0.5, 0) == 1.0
    assert 0.4 < models.digital_lognormal(100, 100, 0.5, 0.25) < 0.5  # -σ²/2 drift
    bs = [ladder.Bucket(None, 47, 0), ladder.Bucket(48, 49, 0), ladder.Bucket(50, None, 0)]
    pr = models.bucket_probs_normal(48.5, 2, bs)  # centred on the middle bucket
    assert sum(pr) == pytest.approx(1) and pr[1] == max(pr)


def test_bayes_and_vol():
    assert models.bayes(0.5, 3) == pytest.approx(0.75)
    assert models.implied_likelihood_ratio(0.5, 0.75) == pytest.approx(3)
    series = [(i * 3600, 0.5 + 0.01 * ((-1) ** i)) for i in range(50)]
    v = models.logit_vol(series)
    assert v > 0
    (_, lo, hi), = models.probability_cone(0.5, v, [86400])
    assert lo < 0.5 < hi


# ------------------------------------------------------------------ aggregate / calibration
def test_pooling():
    assert aggregate.linear_pool([0.2, 0.8]) == pytest.approx(0.5)
    assert aggregate.logodds_pool([0.9, 0.9]) == pytest.approx(0.9)
    assert aggregate.extremize(0.7, 2) > 0.7 and aggregate.extremize(0.5, 2) == pytest.approx(0.5)
    w = aggregate.weights_from_brier([0.10, 0.20])
    assert w[0] > w[1]


def test_calibration():
    probs, outs = [0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]
    assert calibration.brier(probs, outs) == pytest.approx(0.025)
    m = calibration.murphy(probs, outs, bins=10)
    assert m.brier == pytest.approx(calibration.brier(probs, outs), abs=1e-9)
    assert calibration.brier_skill(probs, outs) > 0.8
    assert calibration.brier_skill(probs, outs, reference=probs) == pytest.approx(0)
    assert calibration.ece([0.5] * 4, [1, 0, 1, 0]) == pytest.approx(0)


# ------------------------------------------------------------------ backtest
def test_backtest_fair_value():
    bars = [backtest.Bar.from_price(i, p) for i, p in enumerate([0.30, 0.35, 0.50, 0.70, 0.80])]
    res = backtest.run(bars, 1, backtest.fair_value(lambda ctx: 0.6, edge=0.05, size=10))
    # bought 10 at 0.31, sold out to -10 at 0.69, held short to a YES settlement
    assert [t.qty for t in res.trades] == [10, -20]
    assert res.pnl == pytest.approx(-10 * 0.31 + 20 * 0.69 - 10)
    summary, _ = backtest.run_many([(bars, 1), (bars, 0)], lambda: backtest.momentum(1, 0.04, 5))
    assert summary.markets == 2


# ------------------------------------------------------------------ market making
def test_as_quotes_skew_with_inventory():
    flat = marketmaking.quote(0.5, 0, 1.0)
    long = marketmaking.quote(0.5, 5, 1.0)
    assert flat.bid < 0.5 < flat.ask
    assert long.reservation < flat.reservation and long.ask <= flat.ask
    assert marketmaking.quote(0.5, 200, 1.0).bid is None
    q = marketmaking.quote(0.995, 0, 1.0)
    assert q.ask is None or q.ask <= 0.99


# ------------------------------------------------------------------ paper
def test_paper_broker():
    pb = PaperBroker(cash=100, fees=pricing.KalshiFees())
    book = OrderBook.from_levels([(0.48, 100)], [(0.52, 50), (0.53, 100)], market_id="M")
    o = pb.submit("M", "buy", 80, 0.53, book)
    assert o.status == "filled" and pb.positions["M"] == 80
    spent = 50 * 0.52 + 30 * 0.53
    assert pb.cash == pytest.approx(100 - spent - pricing.KalshiFees().fee(0.52, 50) - pricing.KalshiFees().fee(0.53, 30))
    rest = pb.submit("M", "sell", 20, 0.60, book)
    assert rest.status == "open"
    pb.on_book(OrderBook.from_levels([(0.61, 30)], [(0.63, 10)], market_id="M"))
    assert rest.status == "filled" and pb.positions["M"] == 60
    before = pb.cash
    assert pb.settle("M", 1) == 60 and pb.cash == pytest.approx(before + 60)
