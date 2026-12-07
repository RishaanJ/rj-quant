"""Tiny JSON-over-HTTPS helper with retry/backoff. Standard library only."""

from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

USER_AGENT = "rjquant/0.2 (+https://github.com/RishaanJ/rj-quant)"


class ApiError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None) -> None:
        super().__init__(msg)
        self.status = status


def get_json(base: str, path: str, params: dict[str, Any] | None = None, *, timeout: float = 15.0, retries: int = 3) -> Any:
    q = {k: v for k, v in (params or {}).items() if v is not None}
    url = base.rstrip("/") + path + ("?" + urllib.parse.urlencode(q) if q else "")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json",
                                               "Accept-Encoding": "gzip"})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(float(exc.headers.get("Retry-After") or 0.5 * 2**attempt))
                continue
            body = exc.read()
            if body[:2] == b"\x1f\x8b":
                body = gzip.decompress(body)
            raise ApiError(f"GET {url} -> HTTP {exc.code}: {body[:200]!r}", exc.code) from exc
        except urllib.error.URLError as exc:
            if attempt < retries:
                time.sleep(0.5 * 2**attempt)
                continue
            raise ApiError(f"GET {url} failed: {exc.reason}") from exc
    raise AssertionError("unreachable")


def f(x: Any) -> float | None:
    """Parse the venues' stringly-typed numbers."""
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None
