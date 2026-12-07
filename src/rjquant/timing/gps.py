"""GPS time sources.

Two ways a GPS receiver gives you time, with very different precision:

* **PPS (pulse per second)**: an electrical edge aligned to the top of each UTC second to within
  tens of nanoseconds. The OS timestamps the edge (gpsd reports it as a ``PPS`` message), so
  ``true - os_clock`` is known to roughly microseconds. This is the only path that beats NTP.
* **NMEA sentences** (``$GPRMC`` etc.): text that says which second it is, sent over serial/USB
  some unknown 10–500 ms *after* that second began. Good for labelling seconds, poor for
  sub-second timing. We keep the sample with the least lag, but a fixed receiver lag remains.

Use gpsd (``brew install gpsd`` / ``apt install gpsd``) when you have it; raw NMEA over serial
(``pip install rjquant[serial]``) is the fallback.
"""

from __future__ import annotations

import json
import socket
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator

from .clock import SyncPoint

# Assumed floor on error for NMEA-only timing; real lag depends on the receiver and baud rate.
NMEA_UNCERTAINTY_NS = 100_000_000


class GpsError(RuntimeError):
    pass


@dataclass(frozen=True)
class GpsReading:
    kind: str  # "pps" | "toff" | "tpv" | "nmea"
    offset_ns: int  # true time minus OS clock
    perf_ns: int  # perf_counter_ns at the instant the offset refers to
    local_ns: int  # OS clock at that instant
    uncertainty_ns: int

    def sync_point(self) -> SyncPoint:
        return SyncPoint(self.perf_ns, self.local_ns + self.offset_ns, self.uncertainty_ns, f"gps/{self.kind}")


# ---------------------------------------------------------------------------- NMEA
def nmea_checksum_ok(sentence: str) -> bool:
    sentence = sentence.strip()
    if not sentence.startswith("$") or "*" not in sentence:
        return False
    body, _, given = sentence[1:].partition("*")
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return calc == int(given[:2], 16)
    except ValueError:
        return False


def parse_rmc(sentence: str) -> datetime | None:
    """Return the UTC timestamp in a valid ``$xxRMC`` sentence, else None."""
    if not nmea_checksum_ok(sentence):
        return None
    fields = sentence.strip()[1:].split("*")[0].split(",")
    if len(fields) < 10 or not fields[0].endswith("RMC") or fields[2] != "A":
        return None
    hhmmss, ddmmyy = fields[1], fields[9]
    if len(hhmmss) < 6 or len(ddmmyy) != 6:
        return None
    frac = float("0" + hhmmss[6:]) if len(hhmmss) > 6 else 0.0
    return datetime(
        2000 + int(ddmmyy[4:6]), int(ddmmyy[2:4]), int(ddmmyy[0:2]),
        int(hhmmss[0:2]), int(hhmmss[2:4]), int(hhmmss[4:6]),
        int(round(frac * 1_000_000)), tzinfo=timezone.utc,
    )


def _dt_ns(dt: datetime) -> int:
    return int(dt.timestamp()) * 1_000_000_000 + dt.microsecond * 1000


def best_nmea_reading(stamped: list[tuple[datetime, int, int]]) -> GpsReading:
    """``stamped`` holds (gps_time, local_ns_at_arrival, perf_ns_at_arrival). The sentence with
    the least lag shows the largest (true - local) offset, so keep that one."""
    if not stamped:
        raise GpsError("no valid RMC sentences received (no fix?)")
    gps_dt, local, perf = max(stamped, key=lambda s: _dt_ns(s[0]) - s[1])
    return GpsReading("nmea", _dt_ns(gps_dt) - local, perf, local, NMEA_UNCERTAINTY_NS)


class NmeaSerialSource:
    """Reads RMC sentences straight from a serial GPS (needs ``pyserial``)."""

    def __init__(self, port: str, baud: int = 9600) -> None:
        self.port, self.baud = port, baud

    def measure(self, seconds: float = 10.0) -> GpsReading:
        try:
            import serial  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise GpsError("pyserial not installed: pip install 'rjquant[serial]'") from exc
        stamped: list[tuple[datetime, int, int]] = []
        end = time.monotonic() + seconds
        with serial.Serial(self.port, self.baud, timeout=1) as ser:
            while time.monotonic() < end:
                line = ser.readline()
                local, perf = time.time_ns(), time.perf_counter_ns()
                dt = parse_rmc(line.decode("ascii", "ignore"))
                if dt:
                    stamped.append((dt, local, perf))
        return best_nmea_reading(stamped)


# ---------------------------------------------------------------------------- gpsd
class GpsdClient:
    """Talks gpsd's JSON protocol. Prefers PPS, then TOFF, then TPV-derived timing."""

    def __init__(self, host: str = "127.0.0.1", port: int = 2947) -> None:
        self.host, self.port = host, port

    def messages(self, timeout: float) -> Iterator[tuple[dict, int, int]]:
        deadline = time.monotonic() + timeout
        with socket.create_connection((self.host, self.port), timeout=min(timeout, 5.0)) as sock:
            sock.sendall(b'?WATCH={"enable":true,"json":true,"pps":true};\n')
            buf = b""
            while time.monotonic() < deadline:
                sock.settimeout(max(deadline - time.monotonic(), 0.01))
                try:
                    chunk = sock.recv(65536)
                except socket.timeout:
                    return
                local, perf = time.time_ns(), time.perf_counter_ns()
                if not chunk:
                    return
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    try:
                        yield json.loads(line), local, perf
                    except json.JSONDecodeError:
                        continue

    def measure(self, timeout: float = 10.0, pps_samples: int = 3) -> GpsReading:
        pps: list[GpsReading] = []
        toff: list[GpsReading] = []
        tpv: list[tuple[datetime, int, int]] = []
        try:
            for msg, local, perf in self.messages(timeout):
                cls = msg.get("class")
                if cls in ("PPS", "TOFF") and "real_sec" in msg:
                    real = msg["real_sec"] * 1_000_000_000 + msg["real_nsec"]
                    clk = msg["clock_sec"] * 1_000_000_000 + msg["clock_nsec"]
                    # The edge happened at OS time `clk`; back the perf counter up to that instant.
                    at_perf = perf - (local - clk)
                    if cls == "PPS":
                        prec = msg.get("precision")
                        unc = int(2.0 ** prec * 1e9) if isinstance(prec, int) else 1_000
                        pps.append(GpsReading("pps", real - clk, at_perf, clk, max(unc, 1)))
                        if len(pps) >= pps_samples:
                            break
                    else:
                        toff.append(GpsReading("toff", real - clk, at_perf, clk, NMEA_UNCERTAINTY_NS))
                elif cls == "TPV" and msg.get("mode", 0) >= 2 and "time" in msg:
                    dt = datetime.fromisoformat(msg["time"].replace("Z", "+00:00"))
                    tpv.append((dt, local, perf))
        except OSError as exc:
            raise GpsError(f"cannot reach gpsd at {self.host}:{self.port}: {exc}") from exc

        if pps:
            # The edge with the median offset, so one mis-timestamped edge can't skew it.
            pps.sort(key=lambda r: r.offset_ns)
            return pps[len(pps) // 2]
        if toff:
            return max(toff, key=lambda r: r.offset_ns)
        if tpv:
            r = best_nmea_reading(tpv)
            return GpsReading("tpv", r.offset_ns, r.perf_ns, r.local_ns, r.uncertainty_ns)
        raise GpsError("gpsd sent no PPS/TOFF/TPV time within the timeout (no fix, or no PPS configured)")
