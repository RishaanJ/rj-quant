"""``rjq`` command line."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

from .cli_tools import add_tools
from .data import ApiError
from .timing import (
    DEFAULT_SERVERS,
    DisciplinedClock,
    GpsdClient,
    NmeaSerialSource,
    bench,
    probe,
    send_time_ns,
    sync,
)
from .timing.gps import GpsError
from .timing.ntp import NTPError


def fmt_ns(ns: float) -> str:
    a = abs(ns)
    if a >= 1e9:
        return f"{ns / 1e9:+.3f} s"
    if a >= 1e6:
        return f"{ns / 1e6:+.3f} ms"
    if a >= 1e3:
        return f"{ns / 1e3:+.1f} µs"
    return f"{ns:+.0f} ns"


def os_offset_text(true_minus_os_ns: int) -> str:
    side = "behind" if true_minus_os_ns > 0 else "ahead of"
    return f"your OS clock is {fmt_ns(abs(true_minus_os_ns))[1:]} {side} true time"


def fmt_ts(ns: int) -> str:
    dt = datetime.fromtimestamp(ns // 1_000_000_000, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{ns % 1_000_000_000 // 1000:06d}Z"


def parse_when(text: str) -> int:
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise SystemExit("give the event time with a timezone, e.g. 2026-12-08T13:30:00Z or ...-05:00")
    return int(dt.timestamp()) * 1_000_000_000 + dt.microsecond * 1000


def build_clock(args: argparse.Namespace) -> DisciplinedClock:
    if getattr(args, "gpsd", None):
        host, _, port = args.gpsd.partition(":")
        clock = DisciplinedClock.from_gpsd(host or "127.0.0.1", int(port or 2947))
    elif getattr(args, "no_sync", False):
        clock = DisciplinedClock()
    else:
        clock = DisciplinedClock.from_ntp(args.servers or None)
    unc = f" ±{fmt_ns(clock.uncertainty_ns)[1:]}" if clock.uncertainty_ns is not None else ""
    print(f"clock: {clock.source}{unc}; {os_offset_text(clock.system_offset_ns())}")
    return clock


def cmd_ntp(args: argparse.Namespace) -> None:
    res = sync(args.servers or DEFAULT_SERVERS, samples=args.samples)
    print(f"{'server':<24}{'stratum':>8}{'offset':>16}{'delay':>14}")
    for s in res.per_server:
        print(f"{s.server:<24}{s.stratum:>8}{fmt_ns(s.offset_ns):>16}{fmt_ns(s.delay_ns)[1:]:>14}")
    for server, err in res.failures.items():
        print(f"{server:<24}  failed: {err}")
    print(f"\n{os_offset_text(res.offset_ns)} (median); servers disagree by {fmt_ns(res.spread_ns)[1:]}")


def cmd_gps(args: argparse.Namespace) -> None:
    if args.serial:
        r = NmeaSerialSource(args.serial, args.baud).measure(seconds=args.timeout)
    else:
        host, _, port = args.gpsd.partition(":")
        r = GpsdClient(host or "127.0.0.1", int(port or 2947)).measure(timeout=args.timeout)
    print(f"source: gps/{r.kind}")
    print(f"{os_offset_text(r.offset_ns)}  (uncertainty ±{fmt_ns(r.uncertainty_ns)[1:]})")
    if r.kind != "pps":
        print("note: no PPS signal; NMEA-only timing has a fixed receiver lag. Use a PPS-capable receiver for µs precision.")


def print_report(rep) -> None:
    print(f"\n{rep.venue}  ({rep.url}), {len(rep.samples)} samples")
    print(f"  round trip   min {fmt_ns(rep.rtt_min_ns)[1:]}   median {fmt_ns(rep.rtt_median_ns)[1:]}   p90 {fmt_ns(rep.rtt_p90_ns)[1:]}")
    print(f"  one-way est  {fmt_ns(rep.one_way_ns)[1:]}   (half the fastest round trip)")
    print(f"  venue clock  {fmt_ns(rep.skew_ns)} vs true time (+ = venue fast), ±{fmt_ns(rep.skew_uncertainty_ns)[1:]}"
          f"   ({rep.agreeing}/{len(rep.samples)} samples agree)")
    if rep.agreeing < len(rep.samples) * 0.8:
        print("  warning: samples disagree; the venue is probably load-balanced across hosts with different clocks")


def cmd_venue(args: argparse.Namespace) -> None:
    clock = build_clock(args)
    for v in args.venues:
        print_report(probe(v, clock, edge_samples=args.edge_samples, random_samples=args.random_samples))


def cmd_bench(args: argparse.Namespace) -> None:
    clock = DisciplinedClock()
    st = bench(clock, n=args.n, spin_ns=int(args.spin_ms * 1e6))
    print(f"fire error over {st.n} shots (spin window {args.spin_ms} ms):")
    print(f"  mean {fmt_ns(st.mean_ns)}   median {fmt_ns(st.median_ns)}   p99 {fmt_ns(st.p99_ns)}   worst |{fmt_ns(st.max_abs_ns)[1:]}|")


def cmd_plan(args: argparse.Namespace) -> None:
    clock = build_clock(args)
    event = parse_when(args.at)
    rep = probe(args.venue, clock, edge_samples=args.edge_samples, random_samples=args.random_samples)
    print_report(rep)
    send = send_time_ns(event, rep, venue_clock=args.venue_clock) + int(args.offset_ms * 1e6)
    ref = "venue clock" if args.venue_clock else "true time"
    print(f"\nevent ({ref})      {fmt_ts(event)}")
    print(f"send at (true time) {fmt_ts(send)}   = event {fmt_ns(send - event)}")
    print(f"your OS clock will read {fmt_ts(send - clock.system_offset_ns())} at that moment")
    print(f"from now: {fmt_ns(send - clock.now_ns())}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rjq", description="rjquant prediction-market toolkit")
    sub = p.add_subparsers(dest="group", required=True)
    timing = sub.add_parser("timing", help="clock sync, venue latency/skew, precise scheduling")
    t = timing.add_subparsers(dest="cmd", required=True)

    def clock_opts(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--servers", nargs="*", help="NTP servers (default: cloudflare, apple, google, pool)")
        sp.add_argument("--gpsd", metavar="HOST[:PORT]", help="discipline from gpsd instead of NTP")
        sp.add_argument("--no-sync", action="store_true", help="trust the OS clock as-is")
        sp.add_argument("--edge-samples", type=int, default=16, help="aimed samples, ~1 s each")
        sp.add_argument("--random-samples", type=int, default=8)

    sp = t.add_parser("ntp", help="measure the OS clock against NTP servers")
    sp.add_argument("--servers", nargs="*")
    sp.add_argument("--samples", type=int, default=8)
    sp.set_defaults(fn=cmd_ntp)

    sp = t.add_parser("gps", help="measure the OS clock against a GPS receiver")
    sp.add_argument("--gpsd", default="127.0.0.1:2947", metavar="HOST[:PORT]")
    sp.add_argument("--serial", metavar="DEVICE", help="read NMEA from a serial port instead of gpsd")
    sp.add_argument("--baud", type=int, default=9600)
    sp.add_argument("--timeout", type=float, default=10.0)
    sp.set_defaults(fn=cmd_gps)

    sp = t.add_parser("venue", help="measure venue round trip and clock skew")
    sp.add_argument("venues", nargs="+", help="polymarket, kalshi, or an https:// URL")
    clock_opts(sp)
    sp.set_defaults(fn=cmd_venue)

    sp = t.add_parser("bench", help="how precisely this machine can hit a deadline")
    sp.add_argument("-n", type=int, default=100)
    sp.add_argument("--spin-ms", type=float, default=2.0)
    sp.set_defaults(fn=cmd_bench)

    sp = t.add_parser("plan", help="when to send so an order arrives at a given instant")
    sp.add_argument("venue")
    sp.add_argument("--at", required=True, help="event time, ISO 8601 with timezone")
    sp.add_argument("--venue-clock", action="store_true", help="--at is on the venue's clock, not true time")
    sp.add_argument("--offset-ms", type=float, default=0.0, help="extra shift, e.g. +5 to arrive 5 ms after")
    clock_opts(sp)
    sp.set_defaults(fn=cmd_plan)

    add_tools(sub)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except (NTPError, GpsError, ApiError) as exc:
        sys.exit(f"error: {exc}")
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
