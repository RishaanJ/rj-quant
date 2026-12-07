import json
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from rjquant.timing import DisciplinedClock, SyncPoint, Venue, bench, fire_at, marzullo, parse_rmc, probe, send_time_ns
from rjquant.timing.gps import GpsdClient, nmea_checksum_ok
from rjquant.timing.ntp import from_ntp, query, to_ntp


# ---------------------------------------------------------------- clock
def test_clock_applies_offset():
    clock = DisciplinedClock()
    perf = time.perf_counter_ns()
    clock.apply(SyncPoint(perf, time.time_ns() + 5_000_000_000, 1000, "test"))
    assert abs(clock.system_offset_ns() - 5_000_000_000) < 5_000_000
    assert clock.perf_deadline(clock.true_at(perf + 123_456)) == pytest.approx(perf + 123_456, abs=2)


def test_clock_fits_rate():
    clock = DisciplinedClock(min_rate_span_s=1)
    for i in range(5):  # local oscillator running 50 ppm slow
        perf = i * 10_000_000_000
        clock.apply(SyncPoint(perf, 1_000 + int(perf * (1 + 50e-6)), 0, "t"))
    assert clock.rate_ppm == pytest.approx(50, rel=1e-6)


# ---------------------------------------------------------------- NTP
def test_ntp_timestamp_roundtrip():
    ns = 1_765_000_000_123_456_789
    assert abs(from_ntp(to_ntp(ns)) - ns) <= 1


def test_ntp_query_against_fake_server():
    skew = 2_500_000_000
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))

    def serve():
        data, addr = srv.recvfrom(1024)
        now = to_ntp(time.time_ns() + skew)
        reply = bytearray(48)
        reply[0] = (0 << 6) | (4 << 3) | 4
        reply[1] = 1
        reply[24:32] = data[40:48]
        reply[32:40] = now
        reply[40:48] = now
        srv.sendto(bytes(reply), addr)

    threading.Thread(target=serve, daemon=True).start()
    s = query("127.0.0.1", port=srv.getsockname()[1])
    srv.close()
    assert s.stratum == 1
    assert abs(s.offset_ns - skew) < 5_000_000


# ---------------------------------------------------------------- GPS
RMC = "$GPRMC,123519.50,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*58"


def _with_checksum(body: str) -> str:
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"${body}*{c:02X}"


def test_parse_rmc():
    s = _with_checksum("GNRMC,123519.50,A,4807.038,N,01131.000,E,022.4,084.4,071226,003.1,W")
    assert nmea_checksum_ok(s)
    dt = parse_rmc(s)
    assert (dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond) == (2026, 12, 7, 12, 35, 19, 500000)
    assert parse_rmc(s.replace(",A,", ",V,")) is None  # bad checksum and no fix
    assert parse_rmc(_with_checksum("GNRMC,123519,V,,,,,,,071226,,")) is None  # no fix


def test_gpsd_pps():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def serve():
        c, _ = srv.accept()
        c.recv(1024)
        for _ in range(3):
            clk = time.time_ns()
            real = clk + 1_234_000  # OS clock 1.234 ms slow
            msg = {"class": "PPS", "real_sec": real // 10**9, "real_nsec": real % 10**9,
                   "clock_sec": clk // 10**9, "clock_nsec": clk % 10**9, "precision": -20}
            c.sendall((json.dumps(msg) + "\n").encode())
        time.sleep(0.2)
        c.close()

    threading.Thread(target=serve, daemon=True).start()
    r = GpsdClient("127.0.0.1", srv.getsockname()[1]).measure(timeout=3)
    srv.close()
    assert r.kind == "pps"
    assert r.offset_ns == 1_234_000
    assert r.uncertainty_ns < 2_000


# ---------------------------------------------------------------- scheduler
def test_fire_at_hits_deadline():
    # Preemption on shared CI machines can only make a shot *late*, so test the two properties
    # that hold everywhere: it never fires early, and its best shot is on time.
    clock = DisciplinedClock()
    shots = [fire_at(clock, clock.now_ns() + 30_000_000, lambda: "ok", lead_ns=10_000_000) for _ in range(5)]
    assert all(r.result == "ok" for r in shots)
    assert min(r.error_ns for r in shots) > -100_000
    assert min(abs(r.error_ns) for r in shots) < 2_000_000


def test_fire_at_rejects_past():
    clock = DisciplinedClock()
    with pytest.raises(ValueError):
        fire_at(clock, clock.now_ns() - 1_000_000, lambda: None)


def test_bench_runs():
    st = bench(DisciplinedClock(), n=5, gap_s=0.005)
    assert st.n == 5 and st.max_abs_ns < 50_000_000  # loose: shared CI runners get preempted


# ---------------------------------------------------------------- venues
def test_marzullo_picks_majority():
    lo, hi, n = marzullo([(0, 10), (5, 15), (8, 12), (100, 110)])
    assert (lo, hi, n) == (8, 10, 3)


def test_probe_recovers_venue_skew():
    skew = 337_000_000  # venue clock runs 337 ms fast
    # The fake venue reads the same clock the probe uses: CI VMs slew the OS wall clock mid-test.
    clock = DisciplinedClock()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            body = str((clock.now_ns() + skew) // 1_000_000_000).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        venue = Venue("fake", f"http://127.0.0.1:{srv.server_port}/time", body_is_unix_seconds=True)
        rep = probe(venue, clock, warmup=1, random_samples=4, edge_samples=8)
    finally:
        srv.shutdown()
    assert rep.skew_lo_ns <= skew <= rep.skew_hi_ns
    assert rep.skew_uncertainty_ns < 50_000_000  # ~1 ms on a quiet machine; CI loopback is slow
    assert rep.agreeing == len(rep.samples)
    # send_time_ns: arrive at event, minus one-way; on venue clock also remove skew
    assert send_time_ns(10**18, rep) == 10**18 - rep.one_way_ns
    assert send_time_ns(10**18, rep, venue_clock=True) == 10**18 - rep.skew_ns - rep.one_way_ns
