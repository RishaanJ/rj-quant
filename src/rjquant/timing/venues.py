"""Measure a venue's network latency and how far its clock is from true time.

Venues only expose their clock to the second (an HTTP ``Date`` header, or Polymarket's
``/time``). We still get it to roughly round-trip precision with the trick NTP uses for
unreliable clocks:

* A reply stamped second ``S`` means the server read its clock somewhere in ``[S, S+1s)`` while
  the request was in flight, i.e. between our send and receive. So
  ``skew = venue_clock - true_time`` lies in ``[S - recv, S + 1s - send]``.
* Each request gives one interval. We aim requests so they land on the venue's second boundary,
  and intersect the intervals with Marzullo's algorithm (the interval most samples agree on),
  which also copes with load balancers whose backends disagree.

The result is only as good as the round trip, typically ±5–40 ms over the internet. That's the
honest limit of what you can learn about a venue's clock from outside it.
"""

from __future__ import annotations

import http.client
import random
import statistics
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from .clock import DisciplinedClock
from .scheduler import wait_until

S = 1_000_000_000


@dataclass(frozen=True)
class Venue:
    name: str
    url: str  # a cheap, unauthenticated GET
    body_is_unix_seconds: bool = False  # else use the Date header


VENUES: dict[str, Venue] = {
    "polymarket": Venue("polymarket", "https://clob.polymarket.com/time", body_is_unix_seconds=True),
    "kalshi": Venue("kalshi", "https://api.elections.kalshi.com/trade-api/v2/exchange/status"),
}


def resolve_venue(name_or_url: str) -> Venue:
    if name_or_url in VENUES:
        return VENUES[name_or_url]
    if name_or_url.startswith(("http://", "https://")):
        return Venue(urlsplit(name_or_url).netloc, name_or_url)
    raise ValueError(f"unknown venue {name_or_url!r}; use one of {sorted(VENUES)} or a URL")


@dataclass(frozen=True)
class HttpSample:
    send_ns: int  # true time just before the request was written
    recv_ns: int  # true time once the response headers were read
    server_s: int  # the second the venue stamped on the reply

    @property
    def rtt_ns(self) -> int:
        return self.recv_ns - self.send_ns

    def skew_bounds(self) -> tuple[int, int]:
        return self.server_s * S - self.recv_ns, (self.server_s + 1) * S - self.send_ns


def marzullo(intervals: list[tuple[int, int]]) -> tuple[int, int, int]:
    """Return (lo, hi, count): the range covered by the most intervals."""
    edges = sorted([(lo, 0) for lo, _ in intervals] + [(hi, 1) for _, hi in intervals])
    best = count = 0
    best_lo = best_hi = 0
    for i, (value, kind) in enumerate(edges):
        if kind == 0:
            count += 1
            if count > best:
                best, best_lo = count, value
                best_hi = edges[i + 1][0]
        else:
            count -= 1
    return best_lo, best_hi, best


class _Conn:
    """A kept-alive connection, so samples measure the network rather than TLS handshakes."""

    def __init__(self, venue: Venue, timeout: float) -> None:
        parts = urlsplit(venue.url)
        self.venue = venue
        self.path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        self._factory = lambda: cls(parts.netloc, timeout=timeout)
        self.conn = self._factory()

    def get(self, clock: DisciplinedClock) -> HttpSample:
        for attempt in range(3):
            try:
                if self.conn.sock is None:
                    self.conn.connect()  # connect outside the timed window
                send = clock.now_ns()
                self.conn.request("GET", self.path, headers={"User-Agent": "rjquant-timing/0.1"})
                resp = self.conn.getresponse()
                recv = clock.now_ns()
                body = resp.read()
                if resp.will_close:
                    self.conn.close()
                return HttpSample(send, recv, self._server_second(resp, body))
            except (http.client.HTTPException, OSError):
                self.conn.close()
                self.conn = self._factory()
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")

    def _server_second(self, resp: http.client.HTTPResponse, body: bytes) -> int:
        if self.venue.body_is_unix_seconds:
            try:
                return int(body.strip())
            except ValueError:
                pass
        date = resp.getheader("Date")
        if not date:
            raise RuntimeError(f"{self.venue.url}: no Date header and no usable body timestamp")
        return int(parsedate_to_datetime(date).timestamp())

    def close(self) -> None:
        self.conn.close()


@dataclass(frozen=True)
class VenueReport:
    venue: str
    url: str
    samples: list[HttpSample]
    skew_lo_ns: int  # venue clock minus true time, lower bound
    skew_hi_ns: int
    agreeing: int  # samples consistent with the skew interval

    @property
    def rtts(self) -> list[int]:
        return sorted(s.rtt_ns for s in self.samples)

    @property
    def rtt_min_ns(self) -> int:
        return self.rtts[0]

    @property
    def rtt_median_ns(self) -> int:
        return int(statistics.median(self.rtts))

    @property
    def rtt_p90_ns(self) -> int:
        r = self.rtts
        return r[min(len(r) - 1, int(0.9 * len(r)))]

    @property
    def one_way_ns(self) -> int:
        """Estimated send-to-venue latency: half the fastest round trip (assumes a symmetric path)."""
        return self.rtt_min_ns // 2

    @property
    def skew_ns(self) -> int:
        return (self.skew_lo_ns + self.skew_hi_ns) // 2

    @property
    def skew_uncertainty_ns(self) -> int:
        return (self.skew_hi_ns - self.skew_lo_ns) // 2


def probe(
    venue: Venue | str,
    clock: DisciplinedClock,
    *,
    warmup: int = 3,
    random_samples: int = 8,
    edge_samples: int = 16,
    timeout: float = 5.0,
    rng: random.Random | None = None,
) -> VenueReport:
    """Measure RTT and clock skew. Takes about ``edge_samples`` seconds (one aimed shot per second)."""
    v = resolve_venue(venue) if isinstance(venue, str) else venue
    rng = rng or random.Random()
    conn = _Conn(v, timeout)
    try:
        for _ in range(warmup):
            conn.get(clock)
        samples: list[HttpSample] = []
        for _ in range(random_samples):
            samples.append(conn.get(clock))
            time.sleep(rng.uniform(0.02, 0.15))  # scatter phases across the second

        for _ in range(edge_samples):
            lo, hi, _ = marzullo([s.skew_bounds() for s in samples])
            skew = (lo + hi) // 2
            half_rtt = min(s.rtt_ns for s in samples) // 2
            # Next venue-second boundary, expressed in true time, at least 200 ms out.
            boundary_true = ((clock.now_ns() + skew + 200_000_000) // S + 1) * S - skew
            # Aim at the middle of the current interval: whichever side of the boundary the venue
            # stamps, the interval halves (bisection). A little jitter, at most half a round trip,
            # keeps repeated shots from cutting in exactly the same place once it's that narrow.
            jitter = rng.randint(-half_rtt, half_rtt) if half_rtt else 0
            send_at = boundary_true - half_rtt + jitter
            wait_until(clock, send_at)
            samples.append(conn.get(clock))
    finally:
        conn.close()

    lo, hi, agreeing = marzullo([s.skew_bounds() for s in samples])
    return VenueReport(v.name, v.url, samples, lo, hi, agreeing)


def send_time_ns(event_ns: int, report: VenueReport, *, venue_clock: bool = False) -> int:
    """When to send so the request *arrives* at the venue at ``event_ns``.

    If ``venue_clock`` is True, ``event_ns`` is read on the venue's clock (e.g. a market that
    closes at 16:00:00 by the exchange's own clock) and the measured skew is removed as well.
    """
    true_event = event_ns - report.skew_ns if venue_clock else event_ns
    return true_event - report.one_way_ns
