"""A disciplined clock: true time derived from the monotonic counter plus a measured correction.

The OS wall clock (``time.time_ns``) can be stepped or slewed underneath you by the OS time
daemon. Trading code that needs to know *exactly* when "now" is should instead read a monotonic
counter (``time.perf_counter_ns``) and map it to true time using offsets measured against a
reference (GPS PPS, NTP servers). That mapping is what this class holds.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class SyncPoint:
    """One measurement: at monotonic instant ``perf_ns`` the true time was ``true_ns``."""

    perf_ns: int
    true_ns: int
    uncertainty_ns: int
    source: str


class DisciplinedClock:
    """Maps ``time.perf_counter_ns()`` to true UTC nanoseconds.

    true(perf) = anchor_true + (perf - anchor_perf) * (1 + rate)

    ``rate`` is the local oscillator's frequency error, fitted once sync points span
    ``min_rate_span_s`` seconds. Until a sync is applied, the clock just trusts the OS clock.
    """

    def __init__(self, *, history: int = 32, min_rate_span_s: float = 60.0) -> None:
        self._lock = threading.Lock()
        self._history: list[SyncPoint] = []
        self._max_history = history
        self._min_rate_span_ns = int(min_rate_span_s * 1e9)
        self._anchor_perf = time.perf_counter_ns()
        self._anchor_true = time.time_ns()
        self._rate = 0.0
        self.source = "system clock (unsynced)"
        self.uncertainty_ns: int | None = None

    # ------------------------------------------------------------------ reading
    def now_ns(self) -> int:
        return self.true_at(time.perf_counter_ns())

    def true_at(self, perf_ns: int) -> int:
        return self._anchor_true + int((perf_ns - self._anchor_perf) * (1.0 + self._rate))

    def perf_deadline(self, true_ns: int) -> int:
        """The ``perf_counter_ns`` value at which true time will equal ``true_ns``."""
        return self._anchor_perf + int((true_ns - self._anchor_true) / (1.0 + self._rate))

    def system_offset_ns(self) -> int:
        """How far the OS wall clock is *behind* true time (positive = OS clock is slow)."""
        perf = time.perf_counter_ns()
        wall = time.time_ns()
        return self.true_at(perf) - wall

    @property
    def rate_ppm(self) -> float:
        return self._rate * 1e6

    @property
    def synced(self) -> bool:
        return bool(self._history)

    # ------------------------------------------------------------------ discipline
    def apply(self, point: SyncPoint) -> None:
        with self._lock:
            self._history.append(point)
            self._history = self._history[-self._max_history :]
            self._anchor_perf = point.perf_ns
            self._anchor_true = point.true_ns
            self._rate = self._fit_rate()
            self.source = point.source
            self.uncertainty_ns = point.uncertainty_ns

    def _fit_rate(self) -> float:
        pts = self._history
        if len(pts) < 2 or pts[-1].perf_ns - pts[0].perf_ns < self._min_rate_span_ns:
            return self._rate
        # Least squares of (true - perf) against perf: the slope is the frequency error.
        xs = [p.perf_ns - pts[0].perf_ns for p in pts]
        ys = [(p.true_ns - p.perf_ns) - (pts[0].true_ns - pts[0].perf_ns) for p in pts]
        n = len(pts)
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx == 0:
            return self._rate
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_ntp(cls, servers: list[str] | None = None, samples: int = 8) -> "DisciplinedClock":
        from .ntp import DEFAULT_SERVERS, sync

        clock = cls()
        result = sync(servers or DEFAULT_SERVERS, samples=samples)
        clock.apply(result.sync_point())
        return clock

    @classmethod
    def from_gpsd(cls, host: str = "127.0.0.1", port: int = 2947, timeout: float = 10.0) -> "DisciplinedClock":
        from .gps import GpsdClient

        clock = cls()
        clock.apply(GpsdClient(host, port).measure(timeout=timeout).sync_point())
        return clock
