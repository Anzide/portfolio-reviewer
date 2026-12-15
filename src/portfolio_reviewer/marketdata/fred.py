"""FRED series through the keyless ``fredgraph.csv`` download.

``https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO&cosd=2026-12-01&coed=2026-12-11``
returns ``observation_date,DGS3MO`` then one ``YYYY-MM-DD,value`` row per
date. Missing values are empty fields (older files used ``.``).

Two quirks seen in live requests:

* **User-Agent.** fredgraph hangs (HTTP/2 stream reset or a read timeout) for a
  browser-like or custom User-Agent such as ``portfolio-reviewer`` or
  ``PortfolioReviewer/0.1``, and answers for plain library agents (curl,
  ``Python-urllib``, ``python-requests``, ``python-httpx``). The provider
  therefore pins the FRED host to httpx's own default agent. Good answers
  still take 8-10 s, so the timeout is long.
* **Several series in one request.** With ``id=A,B`` a single ``cosd`` applies
  to the first series only and the response pulls the full history of the
  others. ``get_many`` sends one ``cosd``/``coed`` value per series.

Licence: series pages tag Treasury yields "Public Domain: Citation Requested"
(source Federal Reserve Board, H.15); the UI should cite FRED and the source.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Mapping, Sequence
from datetime import date

import httpx
import pandas as pd

from ..config import Config
from ..net import HostPaused, HostPolicy, Http, HttpError
from .base import NotCovered, ProviderError, RateLimited

FRED_HOST = "fred.stlouisfed.org"
FRED_CSV_URL = f"https://{FRED_HOST}/graph/fredgraph.csv"
# The plain library agent; see the module docstring for why not our own name.
FRED_USER_AGENT = f"python-httpx/{httpx.__version__}"
FRED_POLICY = HostPolicy(
    min_interval_s=1.0,
    max_per_minute=30,
    user_agent=FRED_USER_AGENT,
    timeout_s=60.0,
    max_retries=1,
    breaker_threshold=3,
    breaker_cooldown_s=900.0,
)

# Well-known series used by the app.
RISK_FREE_SERIES = "DGS3MO"  # 3-month Treasury constant maturity, percent


class FredCsvProvider:
    name = "fred"
    requires: str | None = None
    capability_rank: Mapping[str, int] = {}

    def __init__(self, http: Http, *, url: str = FRED_CSV_URL):
        self._http = http
        self._url = url
        http.set_policy(FRED_HOST, FRED_POLICY)

    @classmethod
    def from_config(cls, config: Config, http: Http) -> FredCsvProvider:
        del config
        return cls(http)

    def is_configured(self) -> bool:
        return True

    def get_series(self, series_id: str, start: date, end: date) -> pd.Series:
        """Float series indexed by a tz-naive ``DatetimeIndex``; empty if FRED
        does not know the id. Values are in the series' own units (DGS3MO is in
        percent)."""
        return self.get_many([series_id], start, end).get(series_id.upper(), _empty())

    def get_many(self, series_ids: Sequence[str], start: date, end: date) -> dict[str, pd.Series]:
        """Several series in one request, each limited to ``[start, end]``."""
        ids = [s.strip().upper() for s in series_ids if s.strip()]
        if not ids or start > end:
            return {s: _empty() for s in ids}
        params = {
            "id": ",".join(ids),
            # One date per series: a single value applies to the first id only.
            "cosd": ",".join([start.isoformat()] * len(ids)),
            "coed": ",".join([end.isoformat()] * len(ids)),
        }
        try:
            response = self._http.get(self._url, params=params)
        except HostPaused:
            raise  # the service pauses the provider for a while
        except HttpError as exc:
            if exc.status == 429:
                raise RateLimited(f"FRED rate limit: {exc}") from exc
            if exc.status in (400, 404):
                raise NotCovered(f"FRED does not know {','.join(ids)} (HTTP {exc.status})") from exc
            raise ProviderError(str(exc)) from exc
        parsed = parse_fred_csv(response.text)
        out: dict[str, pd.Series] = {}
        for sid in ids:
            series = parsed.get(sid, _empty())
            if not series.empty:
                lo, hi = pd.Timestamp(start), pd.Timestamp(end)
                series = series[(series.index >= lo) & (series.index <= hi)]
            out[sid] = series
        return out


def _empty() -> pd.Series:
    return pd.Series([], index=pd.DatetimeIndex([], name="date"), dtype="float64")


def parse_fred_csv(text: str) -> dict[str, pd.Series]:
    """``observation_date,ID1,ID2`` CSV -> one float series per id.

    Empty fields and ``.`` are missing values and are dropped. Raises
    ``ProviderError`` when the body is not a FRED CSV (for example an HTML
    error page)."""
    stripped = text.lstrip("﻿").strip()
    if not stripped:
        raise ProviderError("FRED returned an empty body")
    reader = csv.reader(io.StringIO(stripped))
    header = next(reader)
    if not header or header[0].strip().lower() not in {"observation_date", "date"}:
        raise ProviderError("FRED response is not a CSV with an observation_date column")
    ids = [h.strip().upper() for h in header[1:]]
    values: dict[str, dict[pd.Timestamp, float]] = {sid: {} for sid in ids}
    for row in reader:
        if not row:
            continue
        try:
            day = pd.Timestamp(date.fromisoformat(row[0].strip()))
        except ValueError:
            continue
        for sid, cell in zip(ids, row[1:], strict=False):
            cell = cell.strip()
            if cell in ("", "."):
                continue
            try:
                value = float(cell)
            except ValueError:
                continue
            if math.isfinite(value):
                values[sid][day] = value
    out: dict[str, pd.Series] = {}
    for sid, points in values.items():
        index = pd.DatetimeIndex(sorted(points), name="date")
        out[sid] = pd.Series([points[d] for d in index], index=index, dtype="float64", name=sid)
    return out
