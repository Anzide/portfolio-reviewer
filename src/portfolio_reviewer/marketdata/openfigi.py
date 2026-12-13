"""CUSIP / ISIN -> ticker through OpenFIGI (``POST /v3/mapping``).

Used to give N-PORT holdings (which carry only CUSIP and ISIN) a ticker, so
that a fund's constituents can be joined with the user's own positions.

Limits (research ``market-data.md`` section 3.5, checked against the API
documentation and live headers on 2026-12-12):

* without a key: 25 requests per minute and at most 10 jobs per request;
* with a free key (header ``X-OPENFIGI-APIKEY``): 250 requests per minute and
  100 jobs per request;
* too many jobs in one request is HTTP 413, too many requests is HTTP 429 with
  ``retry-after``.

The per-minute budget is enforced by ``net.Http`` (a host policy set here).
Results are cached: a match never expires (a CUSIP keeps its ticker), "no
match" is retried after ``NEGATIVE_TTL``. The key is optional and per user;
it is registered with ``net.Http`` as a secret so it never appears in an
error message.

Ticker spelling. Tickers are returned in the SEC spelling of
``sec_common.normalize_ticker`` (share classes with a dash: ``BRK-B``), the
same spelling every holdings provider in this package uses, so holdings from
different sources join on one form. Only listed equities get a ticker:
OpenFIGI also "maps" Treasury bills to pseudo tickers such as
``B 0 10/20/26``, which are not exchange symbols.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from ..config import Config
from ..i18n import Text, tr
from ..models import Model
from ..net import HostPaused, HostPolicy, Http, HttpError
from ..sec_common import normalize_ticker
from ..store.db import Store
from .base import AuthRequired, ProviderError, RateLimited

log = logging.getLogger(__name__)

OPENFIGI_HOST = "api.openfigi.com"
OPENFIGI_MAPPING_URL = f"https://{OPENFIGI_HOST}/v3/mapping"
KEY_HEADER = "X-OPENFIGI-APIKEY"

KEYLESS_REQUESTS_PER_MINUTE = 25
KEYLESS_JOBS_PER_REQUEST = 10
KEYED_REQUESTS_PER_MINUTE = 250
KEYED_JOBS_PER_REQUEST = 100

# "No match" answers are asked again after this long; matches never expire.
NEGATIVE_TTL = timedelta(days=30)
CACHE_NAMESPACE = "openfigi"
ID_TYPES = frozenset({"ID_CUSIP", "ID_ISIN", "ID_SEDOL", "ID_BB_GLOBAL", "TICKER"})

# Upper-case root of 1-6 characters starting with a letter, optionally a
# share-class suffix after one dash (the SEC spelling).
_LISTED_TICKER = re.compile(r"^[A-Z][A-Z0-9]{0,5}(?:-[A-Z0-9]{1,3})?$")
# Bloomberg-style "TICKER XX" composites, as some filers and issuer files write
# them: a trailing two-letter exchange code after a space. US codes are
# dropped (``NVDA US`` -> ``NVDA``); any other code marks a foreign listing,
# which has no US ticker (``ASML NA`` -> ``None``). Share classes are one
# letter (``BRK B``), so they are not mistaken for an exchange code.
_BLOOMBERG_SUFFIX = re.compile(r"^(?P<root>\S.*?)\s+(?P<exch>[A-Z]{2})$")
US_EXCHANGE_CODES = frozenset({"US", "UN", "UW", "UQ", "UA", "UP", "UR", "UF", "UV", "PQ"})

MESSAGES: dict[str, Text] = {
    "bad_key": {
        "en": "OpenFIGI rejected the API key (HTTP {status}). Check the key on the settings "
        "page or remove it to use the keyless limits.",
        "zh": "OpenFIGI 拒绝了 API key（HTTP {status}）。请在设置页面检查该 key，"
        "或删除它改用无 key 的额度。",
    },
    "rate_limited": {
        "en": "OpenFIGI rate limit reached; the remaining identifiers are mapped on a later run.",
        "zh": "已达到 OpenFIGI 的频率上限，其余代码将在之后的运行中再匹配。",
    },
    "bad_response": {
        "en": "OpenFIGI returned a response that could not be read ({detail}).",
        "zh": "OpenFIGI 返回的内容无法解析（{detail}）。",
    },
    "failed": {
        "en": "OpenFIGI request failed: {error}",
        "zh": "OpenFIGI 请求失败：{error}",
    },
}


def normalize_listed_ticker(raw: str | None) -> str | None:
    """Exchange ticker in the SEC spelling, or ``None`` when ``raw`` is not a
    plausible listed ticker. ``BRK/B``, ``BRK.B`` and ``BRK B`` -> ``BRK-B``;
    ``NVDA US`` -> ``NVDA``; ``-``, ``n/a``, CVR codes such as ``2602335D``,
    foreign Bloomberg codes such as ``ASML NA`` and pseudo tickers such as
    ``B 0 10/20/26`` -> ``None``."""
    if raw is None:
        return None
    text = str(raw).strip().upper()
    if not text or text in {"-", "--", "N/A", "NA", "NONE"}:
        return None
    suffix = _BLOOMBERG_SUFFIX.match(text)
    if suffix is not None:
        if suffix.group("exch") not in US_EXCHANGE_CODES:
            return None
        text = suffix.group("root").strip()
    text = normalize_ticker(text)
    return text if _LISTED_TICKER.match(text) else None


class FigiMatch(Model):
    """One OpenFIGI answer for an identifier (the first listing returned)."""

    id_type: str
    id_value: str
    figi: str | None = None
    composite_figi: str | None = None
    share_class_figi: str | None = None
    ticker: str | None = None  # as OpenFIGI prints it, e.g. "BRK/B"
    name: str | None = None
    exch_code: str | None = None
    market_sector: str | None = None  # "Equity", "Govt", ...
    security_type: str | None = None  # "Common Stock", ...
    security_type2: str | None = None  # "Common Stock", "Bill", ...

    @property
    def listed_ticker(self) -> str | None:
        """Ticker in the SEC spelling, for equities only (see module docstring)."""
        if (self.market_sector or "").lower() != "equity":
            return None
        return normalize_listed_ticker(self.ticker)


def _match_from_data(id_type: str, id_value: str, data: Sequence[Mapping[str, Any]]) -> FigiMatch:
    """Prefer an equity listing that has a ticker; otherwise the first row."""
    chosen = next(
        (
            row
            for row in data
            if str(row.get("marketSector") or "").lower() == "equity" and row.get("ticker")
        ),
        data[0],
    )

    def text(key: str) -> str | None:
        value = chosen.get(key)
        return str(value) if value not in (None, "") else None

    return FigiMatch(
        id_type=id_type,
        id_value=id_value,
        figi=text("figi"),
        composite_figi=text("compositeFIGI"),
        share_class_figi=text("shareClassFIGI"),
        ticker=text("ticker"),
        name=text("name"),
        exch_code=text("exchCode"),
        market_sector=text("marketSector"),
        security_type=text("securityType"),
        security_type2=text("securityType2"),
    )


def _utc_now() -> datetime:
    return datetime.now(UTC)


class OpenFigiMapper:
    """Maps identifiers to listings. ``exch_code`` (default ``"US"``) restricts
    matches to one exchange group so a CUSIP resolves to its US ticker; foreign
    lines of an international fund then stay unmapped and keep their name and
    identifiers."""

    name = "openfigi"
    requires: str | None = None  # the key is optional

    def __init__(
        self,
        http: Http,
        api_key: str | None = None,
        *,
        store: Store | None = None,
        exch_code: str | None = "US",
        lang: str = "en",
        clock: Callable[[], datetime] = _utc_now,
    ):
        self._http = http
        self._key = (api_key or "").strip() or None
        self._store = store
        self._exch_code = exch_code
        self._lang = lang
        self._clock = clock
        self._memory: dict[str, dict[str, Any]] = {}
        self.jobs_per_request = KEYED_JOBS_PER_REQUEST if self._key else KEYLESS_JOBS_PER_REQUEST
        per_minute = KEYED_REQUESTS_PER_MINUTE if self._key else KEYLESS_REQUESTS_PER_MINUTE
        if self._key:
            http.add_secret(self._key)
        http.set_policy(
            OPENFIGI_HOST,
            HostPolicy(
                max_per_minute=per_minute,
                timeout_s=30.0,
                max_retries=2,
                breaker_threshold=3,
                breaker_cooldown_s=900.0,
            ),
        )

    @classmethod
    def from_config(cls, config: Config, http: Http, store: Store | None = None) -> OpenFigiMapper:
        return cls(
            http,
            config.marketdata.api_keys.get("openfigi"),
            store=store,
            lang=config.general.language,
        )

    @property
    def has_key(self) -> bool:
        return self._key is not None

    def is_configured(self) -> bool:
        return True

    # -- cache -------------------------------------------------------------

    def _cache_key(self, id_type: str, id_value: str) -> str:
        return f"{id_type}:{id_value}:{self._exch_code or '*'}"

    def _cached(self, key: str) -> tuple[bool, FigiMatch | None]:
        """(hit, match). A cached "no match" older than ``NEGATIVE_TTL`` is a miss."""
        entry = self._memory.get(key)
        if entry is None and self._store is not None:
            entry = self._store.cache_get(CACHE_NAMESPACE, key)
            if entry is not None:
                self._memory[key] = entry
        if entry is None:
            return False, None
        if entry.get("match") is not None:
            return True, FigiMatch.model_validate(entry["match"])
        at = datetime.fromisoformat(entry["at"])
        if self._clock() - at > NEGATIVE_TTL:
            return False, None
        return True, None

    def _remember(self, key: str, match: FigiMatch | None) -> None:
        entry = {
            "at": self._clock().isoformat(),
            "match": match.model_dump(mode="json") if match is not None else None,
        }
        self._memory[key] = entry
        if self._store is not None:
            self._store.cache_put(CACHE_NAMESPACE, key, entry)

    # -- mapping -----------------------------------------------------------

    def map_ids(
        self, ids: Sequence[tuple[str, str]], *, max_requests: int | None = None
    ) -> dict[tuple[str, str], FigiMatch | None]:
        """Map ``(id_type, id_value)`` pairs such as ``("ID_CUSIP", "67066G104")``.

        The result holds ``FigiMatch`` for a match and ``None`` for "OpenFIGI
        has no such identifier". Pairs left out of the result were not asked
        because ``max_requests`` ran out; callers map them on a later run.

        Raises ``RateLimited`` (with ``.partial`` = the results so far) when
        OpenFIGI keeps answering 429, ``AuthRequired`` for a rejected key and
        ``ProviderError`` (also with ``.partial``) for other failures."""
        out: dict[tuple[str, str], FigiMatch | None] = {}
        todo: list[tuple[str, str]] = []
        for id_type, id_value in dict.fromkeys(
            (t.strip().upper(), v.strip().upper()) for t, v in ids if v and v.strip()
        ):
            if id_type not in ID_TYPES:
                raise ValueError(f"unsupported OpenFIGI id type {id_type!r}")
            hit, match = self._cached(self._cache_key(id_type, id_value))
            if hit:
                out[(id_type, id_value)] = match
            else:
                todo.append((id_type, id_value))

        size = self.jobs_per_request
        requests = 0
        while todo:
            if max_requests is not None and requests >= max_requests:
                break
            chunk, todo = todo[:size], todo[size:]
            requests += 1
            try:
                answers = self._post(chunk)
            except _TooManyJobs:
                if size <= KEYLESS_JOBS_PER_REQUEST:
                    raise self._failed("HTTP 413 for a 10-job request", out) from None
                # The key's limit is lower than documented: fall back to 10 jobs.
                size = KEYLESS_JOBS_PER_REQUEST
                todo = chunk + todo
                continue
            except RateLimited as exc:
                exc.partial = dict(out)  # type: ignore[attr-defined]
                raise
            except AuthRequired:
                raise
            except ProviderError as exc:
                raise self._failed(str(exc), out) from exc
            for pair, match in zip(chunk, answers, strict=True):
                self._remember(self._cache_key(*pair), match)
                out[pair] = match
        return out

    def tickers(
        self, ids: Sequence[tuple[str, str]], *, max_requests: int | None = None
    ) -> dict[tuple[str, str], str | None]:
        """Like ``map_ids`` but only the listed-equity ticker (SEC spelling)."""
        return {
            pair: (match.listed_ticker if match is not None else None)
            for pair, match in self.map_ids(ids, max_requests=max_requests).items()
        }

    def _failed(self, error: str, partial: Mapping[Any, Any]) -> ProviderError:
        out = ProviderError(tr(MESSAGES["failed"], self._lang, error=error))
        out.partial = dict(partial)  # type: ignore[attr-defined]
        return out

    def _post(self, chunk: Sequence[tuple[str, str]]) -> list[FigiMatch | None]:
        jobs: list[dict[str, str]] = []
        for id_type, id_value in chunk:
            job = {"idType": id_type, "idValue": id_value}
            if self._exch_code:
                job["exchCode"] = self._exch_code
            jobs.append(job)
        headers = {KEY_HEADER: self._key} if self._key else None
        try:
            response = self._http.post_json(OPENFIGI_MAPPING_URL, jobs, headers=headers)
        except HostPaused as exc:
            raise RateLimited(str(exc), retry_after_s=900.0) from exc
        except HttpError as exc:
            if exc.status == 413:
                raise _TooManyJobs() from exc
            if exc.status == 429:
                raise RateLimited(
                    tr(MESSAGES["rate_limited"], self._lang), retry_after_s=60.0
                ) from exc
            if exc.status in (401, 403):
                raise AuthRequired(tr(MESSAGES["bad_key"], self._lang, status=exc.status)) from exc
            raise ProviderError(str(exc)) from exc
        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderError(
                tr(MESSAGES["bad_response"], self._lang, detail="not JSON")
            ) from exc
        if not isinstance(body, list) or len(body) != len(chunk):
            raise ProviderError(
                tr(
                    MESSAGES["bad_response"],
                    self._lang,
                    detail=f"expected {len(chunk)} results",
                )
            )
        out: list[FigiMatch | None] = []
        for (id_type, id_value), item in zip(chunk, body, strict=True):
            if not isinstance(item, Mapping):
                raise ProviderError(
                    tr(MESSAGES["bad_response"], self._lang, detail="result is not an object")
                )
            data = item.get("data")
            if isinstance(data, list) and data and all(isinstance(d, Mapping) for d in data):
                out.append(_match_from_data(id_type, id_value, data))
            elif "error" in item and "warning" not in item:
                # A per-job error (e.g. an invalid identifier) is an answer for that
                # job only; it is not cached as "no match" beyond NEGATIVE_TTL.
                log.info("OpenFIGI could not map %s %s: %s", id_type, id_value, item["error"])
                out.append(None)
            else:
                out.append(None)  # {"warning": "No identifier found."}
        return out


class _TooManyJobs(Exception):
    """HTTP 413: more jobs in one request than the key allows."""


__all__ = [
    "FigiMatch",
    "OpenFigiMapper",
    "normalize_listed_ticker",
]
