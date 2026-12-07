"""Precision timing for prediction-market execution.

Typical use::

    from rjquant.timing import DisciplinedClock, probe, fire_at, send_time_ns

    clock = DisciplinedClock.from_ntp()          # or DisciplinedClock.from_gpsd()
    report = probe("polymarket", clock)          # RTT + venue clock skew
    send_at = send_time_ns(event_ns, report)     # compensate for one-way latency
    fire_at(clock, send_at, place_order)         # sleep, then spin to the instant
"""

from .clock import DisciplinedClock, SyncPoint
from .gps import GpsdClient, GpsReading, NmeaSerialSource, parse_rmc
from .ntp import DEFAULT_SERVERS, NTPSample, SyncResult, sync
from .scheduler import FireResult, bench, fire_at, fire_at_async, wait_until
from .venues import VENUES, Venue, VenueReport, marzullo, probe, send_time_ns

__all__ = [
    "DEFAULT_SERVERS", "DisciplinedClock", "FireResult", "GpsReading", "GpsdClient", "NTPSample",
    "NmeaSerialSource", "SyncPoint", "SyncResult", "VENUES", "Venue", "VenueReport", "bench",
    "fire_at", "fire_at_async", "marzullo", "parse_rmc", "probe", "send_time_ns", "sync", "wait_until",
]
