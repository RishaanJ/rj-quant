"""Fire a callable at a precise true-time instant.

``time.sleep`` oversleeps in proportion to how long you ask for (about 18% on macOS: a 28 ms sleep
lands about 5 ms late), so we sleep in halving chunks until shortly before the deadline and
busy-wait the rest on the monotonic counter. Deadlines are in *true* time from
a :class:`DisciplinedClock`, and ``lead_ns`` lets you fire early by the one-way network latency
so the order *arrives* at the venue on the target instant.
"""

from __future__ import annotations

import statistics
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from .clock import DisciplinedClock

DEFAULT_SPIN_NS = 2_000_000


@dataclass(frozen=True)
class FireResult:
    target_ns: int  # true time we meant to fire at (event time minus lead)
    fired_ns: int  # true time the callable actually started
    result: Any

    @property
    def error_ns(self) -> int:
        return self.fired_ns - self.target_ns


def wait_until(clock: DisciplinedClock, true_ns: int, spin_ns: int = DEFAULT_SPIN_NS) -> None:
    deadline = clock.perf_deadline(true_ns)
    while True:
        remaining = deadline - time.perf_counter_ns()
        if remaining <= spin_ns:
            break
        # Sleep half the gap at a time: macOS (and loaded Linux boxes) oversleep by a fraction of
        # the requested duration, so one long sleep lands late, but halving chunks converge.
        time.sleep(max(remaining - spin_ns, 2 * spin_ns) / 2 / 1e9)
    while time.perf_counter_ns() < deadline:
        pass


def fire_at(
    clock: DisciplinedClock,
    event_ns: int,
    fn: Callable[[], Any],
    *,
    lead_ns: int = 0,
    spin_ns: int = DEFAULT_SPIN_NS,
) -> FireResult:
    """Block until ``event_ns - lead_ns`` (true time), then call ``fn``."""
    target = event_ns - lead_ns
    if clock.perf_deadline(target) < time.perf_counter_ns():
        raise ValueError(f"target is {(clock.now_ns() - target) / 1e6:.3f} ms in the past")
    wait_until(clock, target, spin_ns)
    fired = clock.now_ns()
    return FireResult(target, fired, fn())


def fire_at_async(clock: DisciplinedClock, event_ns: int, fn: Callable[[], Any], **kw: Any) -> threading.Thread:
    """Same as :func:`fire_at` on a daemon thread. The thread's ``.result`` holds the FireResult."""

    def run() -> None:
        t.result = fire_at(clock, event_ns, fn, **kw)  # type: ignore[attr-defined]

    t = threading.Thread(target=run, daemon=True, name="rjquant-fire-at")
    t.start()
    return t


@dataclass(frozen=True)
class JitterStats:
    n: int
    mean_ns: float
    median_ns: float
    p99_ns: float
    max_abs_ns: int


def bench(clock: DisciplinedClock, n: int = 50, gap_s: float = 0.05, spin_ns: int = DEFAULT_SPIN_NS) -> JitterStats:
    """How precisely can this machine hit a deadline? Measures fire error over ``n`` shots."""
    errs = []
    for _ in range(n):
        r = fire_at(clock, clock.now_ns() + int(gap_s * 1e9), lambda: None, spin_ns=spin_ns)
        errs.append(r.error_ns)
    s = sorted(errs)
    return JitterStats(
        n=n,
        mean_ns=statistics.fmean(s),
        median_ns=statistics.median(s),
        p99_ns=s[min(len(s) - 1, int(0.99 * len(s)))],
        max_abs_ns=max(abs(e) for e in s),
    )
