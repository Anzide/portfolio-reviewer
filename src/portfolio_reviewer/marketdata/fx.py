"""FX reference rates from Frankfurter (ECB data, no key).

``https://api.frankfurter.dev/v1/{start}..{end}?base=USD&symbols=EUR,GBP``
returns ``{"base", "start_date", "end_date", "rates": {"YYYY-MM-DD": {"EUR": 0.93}}}``.
Rates are ECB reference rates published on ECB working days around 16:00 CET;
weekends and TARGET holidays have no entry. Only the ECB set of about 30
currencies is covered: an unknown currency comes back as an HTTP error, which
is reported as ``NotCovered``.

Use the ``.dev/v1`` host directly: the legacy ``frankfurter.app`` host answers
with a redirect. Requests are split into chunks of at most a year so a long
range never depends on how the server treats big windows.

Attribution: the data are ECB reference rates; the UI should cite the ECB.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import Any

from ..config import Config
from ..net import HostPaused, HostPolicy, Http, HttpError
from .base import FxRate, NotCovered, ProviderError, RateLimited

FRANKFURTER_HOST = "api.frankfurter.dev"
FRANKFURTER_URL = f"https://{FRANKFURTER_HOST}/v1"
FRANKFURTER_POLICY = HostPolicy(
    min_interval_s=0.25,
    max_per_minute=60,
    timeout_s=20.0,
    max_retries=2,
    breaker_threshold=3,
    breaker_cooldown_s=900.0,
)
CHUNK_DAYS = 366


class FrankfurterProvider:
    name = "frankfurter"
    requires: str | None = None
    capability_rank: Mapping[str, int] = {}

    def __init__(self, http: Http, *, base_url: str = FRANKFURTER_URL):
        self._http = http
        self._base_url = base_url.rstrip("/")
        http.set_policy(FRANKFURTER_HOST, FRANKFURTER_POLICY)

    @classmethod
    def from_config(cls, config: Config, http: Http) -> FrankfurterProvider:
        del config
        return cls(http)

    def is_configured(self) -> bool:
        return True

    def get_rates(
        self, base: str, quotes: Sequence[str], start: date, end: date
    ) -> Sequence[FxRate]:
        """Daily rates, units of each quote currency per one ``base``."""
        base = base.upper()
        wanted = sorted({q.upper() for q in quotes} - {base})
        if not wanted or start > end:
            return []
        out: list[FxRate] = []
        chunk_start = start
        while chunk_start <= end:
            chunk_end = min(end, chunk_start + timedelta(days=CHUNK_DAYS - 1))
            out.extend(self._fetch(base, wanted, chunk_start, chunk_end))
            chunk_start = chunk_end + timedelta(days=1)
        out.sort(key=lambda r: (r.quote, r.date))
        return out

    def _fetch(self, base: str, quotes: list[str], start: date, end: date) -> list[FxRate]:
        url = f"{self._base_url}/{start.isoformat()}..{end.isoformat()}"
        try:
            payload = self._http.get_json(url, params={"base": base, "symbols": ",".join(quotes)})
        except HostPaused:
            raise  # the service pauses the provider for a while
        except HttpError as exc:
            if exc.status == 429:
                raise RateLimited(f"Frankfurter rate limit: {exc}") from exc
            if exc.status in (400, 404, 422):
                raise NotCovered(
                    f"Frankfurter does not cover {base}/{','.join(quotes)} (HTTP {exc.status})"
                ) from exc
            raise ProviderError(str(exc)) from exc
        return parse_frankfurter(payload, base, start, end)


def parse_frankfurter(payload: Any, base: str, start: date, end: date) -> list[FxRate]:
    """Parse a time-series (``rates`` keyed by date) or a single-day response
    (``date`` plus flat ``rates``). Rows outside ``[start, end]`` are dropped:
    for a range that starts on a holiday the server may return the previous
    working day."""
    if not isinstance(payload, dict) or not isinstance(payload.get("rates"), dict):
        raise ProviderError("Unexpected Frankfurter response: no 'rates' object")
    reported_base = str(payload.get("base") or base).upper()
    if reported_base != base:
        raise ProviderError(f"Frankfurter answered for base {reported_base}, asked {base}")
    rates = payload["rates"]
    by_day: dict[str, Any]
    if "date" in payload and all(not isinstance(v, dict) for v in rates.values()):
        by_day = {str(payload["date"]): rates}
    else:
        by_day = rates
    out: list[FxRate] = []
    for day_text, row in by_day.items():
        if not isinstance(row, dict):
            continue
        try:
            day = date.fromisoformat(day_text)
        except ValueError:
            continue
        if not (start <= day <= end):
            continue
        for quote, value in row.items():
            try:
                rate = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(rate) and rate > 0:
                out.append(FxRate(date=day, base=base, quote=str(quote).upper(), rate=rate))
    return out
