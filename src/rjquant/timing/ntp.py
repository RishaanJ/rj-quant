"""Minimal SNTP client (RFC 4330) with NTP-style sample filtering. Standard library only."""

from __future__ import annotations

import socket
import statistics
import struct
import time
from dataclasses import dataclass

from .clock import SyncPoint

NTP_EPOCH_DELTA_S = 2_208_988_800  # seconds from 1900-01-01 to 1970-01-01

DEFAULT_SERVERS = [
    "time.cloudflare.com",
    "time.apple.com",
    "time.google.com",  # note: Google smears leap seconds; the others step
    "pool.ntp.org",
]


class NTPError(RuntimeError):
    pass


def to_ntp(unix_ns: int) -> bytes:
    sec, rem = divmod(unix_ns, 1_000_000_000)
    frac = (rem << 32) // 1_000_000_000
    return struct.pack("!II", (sec + NTP_EPOCH_DELTA_S) & 0xFFFFFFFF, frac)


def from_ntp(raw: bytes) -> int:
    sec, frac = struct.unpack("!II", raw)
    return (sec - NTP_EPOCH_DELTA_S) * 1_000_000_000 + ((frac * 1_000_000_000) >> 32)


@dataclass(frozen=True)
class NTPSample:
    server: str
    offset_ns: int  # true time minus local OS clock
    delay_ns: int  # round-trip network delay, server processing removed
    stratum: int
    perf_ns: int  # perf_counter_ns when the reply arrived
    local_ns: int  # OS clock (time_ns) when the reply arrived

    @property
    def uncertainty_ns(self) -> int:
        # The offset is exact only if the path is symmetric; worst case error is delay/2.
        return self.delay_ns // 2


def query(server: str, port: int = 123, timeout: float = 2.0) -> NTPSample:
    packet = bytearray(48)
    packet[0] = (0 << 6) | (4 << 3) | 3  # LI=0, VN=4, Mode=3 (client)
    addr = socket.getaddrinfo(server, port, type=socket.SOCK_DGRAM)[0][4]
    with socket.socket(socket.AF_INET6 if ":" in addr[0] else socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(timeout)
        t1 = time.time_ns()
        p1 = time.perf_counter_ns()
        packet[40:48] = to_ntp(t1)  # server echoes this back as "originate"
        sock.sendto(bytes(packet), addr)
        data, _ = sock.recvfrom(1024)
        p4 = time.perf_counter_ns()
    t4 = t1 + (p4 - p1)  # use the monotonic counter so an OS clock step mid-query can't corrupt it

    if len(data) < 48:
        raise NTPError(f"{server}: short reply ({len(data)} bytes)")
    stratum = data[1]
    if stratum == 0:
        raise NTPError(f"{server}: kiss-of-death {data[12:16]!r}")
    if data[24:32] != bytes(packet[40:48]):
        raise NTPError(f"{server}: originate timestamp mismatch (stale or spoofed reply)")
    if data[0] & 0x7 not in (4, 5):
        raise NTPError(f"{server}: unexpected mode {data[0] & 0x7}")

    t2 = from_ntp(data[32:40])  # server receive
    t3 = from_ntp(data[40:48])  # server transmit
    offset = ((t2 - t1) + (t3 - t4)) // 2
    delay = (t4 - t1) - (t3 - t2)
    return NTPSample(server, offset, max(delay, 0), stratum, p4, t4)


def best_of(server: str, samples: int = 8, interval_s: float = 0.05, timeout: float = 2.0) -> NTPSample:
    """Query repeatedly and keep the lowest-delay sample (the NTP clock-filter heuristic:
    the fastest round trip had the least queuing, so its offset is the most trustworthy)."""
    got: list[NTPSample] = []
    errors: list[str] = []
    for i in range(samples):
        try:
            got.append(query(server, timeout=timeout))
        except (OSError, NTPError) as exc:
            errors.append(str(exc))
        if i + 1 < samples:
            time.sleep(interval_s)
    if not got:
        raise NTPError(f"{server}: no usable replies ({'; '.join(errors[:3])})")
    return min(got, key=lambda s: s.delay_ns)


@dataclass(frozen=True)
class SyncResult:
    per_server: list[NTPSample]
    failures: dict[str, str]
    offset_ns: int  # combined estimate: true time minus OS clock

    @property
    def spread_ns(self) -> int:
        offs = [s.offset_ns for s in self.per_server]
        return max(offs) - min(offs)

    def sync_point(self) -> SyncPoint:
        best = min(self.per_server, key=lambda s: s.delay_ns)
        # Re-express the combined offset at the best sample's arrival instant.
        return SyncPoint(
            perf_ns=best.perf_ns,
            true_ns=best.local_ns + self.offset_ns,
            uncertainty_ns=max(best.uncertainty_ns, self.spread_ns // 2),
            source=f"ntp ({len(self.per_server)} servers)",
        )


def sync(servers: list[str], samples: int = 8) -> SyncResult:
    per: list[NTPSample] = []
    failures: dict[str, str] = {}
    for s in servers:
        try:
            per.append(best_of(s, samples=samples))
        except (OSError, NTPError) as exc:
            failures[s] = str(exc)
    if not per:
        raise NTPError(f"all NTP servers failed: {failures}")
    # Median across servers so one bad server can't drag the estimate.
    return SyncResult(per, failures, int(statistics.median(s.offset_ns for s in per)))
