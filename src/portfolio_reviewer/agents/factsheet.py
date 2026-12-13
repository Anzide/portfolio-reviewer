"""The fact sheet: the run's facts as compact, citable lines for a prompt.

Agents never see raw JSON. They see one line per leaf value::

    portfolio.positions[NVDA].weight = 0.1834
    exposure.breakdowns.sector.buckets[Technology].weight = 0.412
    risk.clusters[0].members = [NVDA, SOXX]

and cite those paths as evidence. The validator resolves the same paths with
:class:`FactIndex`, so a citation either points at a real value or is marked
unresolved.

Path rules
----------
* Object fields are joined with dots. A field name that is not a plain
  identifier (letters, digits, ``_``, ``-``) is written in brackets.
* A list of objects that share a natural unique key (the first of
  :data:`KEY_FIELDS` present, scalar and unique in every item) is addressed by
  that key: ``positions[NVDA]``. Any other list is addressed by index:
  ``items[0]``. The choice is made on the whole list, so the fact sheet and the
  resolver always agree, whatever the size cap showed.
* Inside brackets ``]`` and ``\\`` are escaped with a backslash.
* A list of plain values is one line: ``members = [NVDA, SOXX]``.
* ``null`` values and empty lists or objects are left out.

Role sheets
-----------
Specialists get :func:`build_role_sheet`: the role lists its data as
:class:`SheetGroup` s in priority tiers. Tier 1 (what the role cannot work
without) is always included; lower tiers are added group by group while the
sheet stays under the role's budget, and the sheet names in words the groups
it left out. Bulk no role needs (correlation matrix, model parameters, feed
bookkeeping) is never shown. :func:`build_fact_sheet` (whole sections with
simple size caps) remains for the editor's short sheet.

Money redaction
---------------
When ``config.llm.share_dollar_amounts`` is false the sheet is built from
:func:`redact_facts`: fields that reveal the size of the account are removed
*by field name*: money-valued fields (market values, cash, net liquidation,
P&L, costs, notionals, anything in base currency) and share or contract
quantities (see :func:`is_hidden_key`). Dates, percentages, weights, prices
per share, per-share dividends, strikes, terms, durations and identifiers
stay. Ratios that scale with the account (how a whole number of hedge
contracts fits the hedge: ``coverage``, ``rounding_error`` in ``hedging``) go
too. Inside free text only the account's own figures are removed: a number
equal to a removed value (within its written rounding) and, in text written
by code, a quantity written with its unit word ("50 shares"), any number equal
to a removed quantity whatever its size ("Short 40 XYZ") and a percentage
equal to a removed ratio. The pipeline applies the same scrub to rule findings
and to evidence values before they are shown to the critic or the editor.
Event data is third-party information about the companies, so it keeps its
own amounts; only user-holding fields and the account's figures are taken out
of it. Events the app writes about the holding itself (held-contract
expiries) are scrubbed as code-written text.

Citable paths
-------------
A sheet records the paths it shows (:attr:`FactSheet.shown`): every
``path = value`` line, every one-line record and each field of it. The
validator accepts fact evidence only from those, so an agent cannot cite a
whole section or a value it never saw.
"""

from __future__ import annotations

import bisect
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..config import ReviewConfig
from ..models import Model
from ..review.models import ReviewFacts

# Fields that identify an item of a list of objects, in order of preference.
# ``id`` comes before ``symbol`` so a list of events (several per symbol) keeps
# its id addressing even on a day with one event per symbol. A dotted entry
# looks one level down (``thesis.symbol`` for thesis items).
KEY_FIELDS: tuple[str, ...] = (
    "key",
    "id",
    "symbol",
    "name",
    "factor",
    "condition_id",
    "dimension",
    "thesis.symbol",
)

# The section that holds review thresholds (``ReviewConfig``) next to the facts,
# so that an agent quoting "the 20% warning level" cites a real value.
SETTINGS_SECTION = "settings"
# Sections every role sees.
COMMON_SECTIONS: tuple[str, ...] = (
    SETTINGS_SECTION,
    "section_errors",
    "data_notes",
    "calibration_note",
)
# Field names left out of every sheet: model parameters are noise for a prompt.
EXCLUDED_KEYS: frozenset[str] = frozenset({"params"})

_PLAIN_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*$")


@dataclass(frozen=True)
class SheetLimits:
    """Size caps for one fact sheet. Defaults keep a weekly sheet for a
    30-position account well under 100 KB of prompt text."""

    max_list_items: int = 25
    max_scalar_items: int = 20
    max_string_chars: int = 400
    max_chars: int = 60_000
    max_record_chars: int = 240  # a text field inside a one-line record


DEFAULT_LIMITS = SheetLimits()


class AgentDocument(Model):
    """A fetched document an agent may read and cite by URL (an 8-K exhibit,
    a press release). ``excerpt`` is plain text, already cut to size."""

    url: str
    title: str
    excerpt: str
    symbol: str | None = None
    event_id: str | None = None
    source: str = ""
    truncated: bool = False


# -- facts as JSON -------------------------------------------------------------------


def facts_data(
    facts: ReviewFacts | Mapping[str, Any], review: ReviewConfig | None = None
) -> dict[str, Any]:
    """The facts as JSON with the ``settings`` section added (review thresholds)."""
    if isinstance(facts, ReviewFacts):
        data = facts.model_dump(mode="json")
    else:
        data = json.loads(json.dumps(dict(facts), default=str))
    if review is not None:
        data[SETTINGS_SECTION] = settings_section(review)
    return data


def settings_section(review: ReviewConfig) -> dict[str, Any]:
    """The review thresholds agents may quote (fractions of net liquidation)."""
    return {
        "benchmark": review.benchmark,
        "events_ahead_days": review.events_ahead_days,
        "events_back_days": review.events_back_days,
        "single_name_watch": review.single_name_watch,
        "single_name_warning": review.single_name_warning,
        "cluster_correlation": review.cluster_correlation,
        "cluster_risk_share_warning": review.cluster_risk_share_warning,
        "idle_cash_watch": review.idle_cash_watch,
        "margin_cushion_warning": review.margin_cushion_warning,
        "margin_cushion_critical": review.margin_cushion_critical,
    }


def documents_from_facts(facts: ReviewFacts | Mapping[str, Any]) -> list[AgentDocument]:
    """Document excerpts already attached to events (8-K exhibits from the SEC
    source: ``payload["exhibit"]``), upcoming events first, one per URL."""
    data = facts_data(facts)
    events = data.get("events") or {}
    out: list[AgentDocument] = []
    seen: set[str] = set()
    for bucket in ("recent", "upcoming"):
        for event in events.get(bucket) or []:
            exhibit = (event.get("payload") or {}).get("exhibit")
            if not isinstance(exhibit, dict):
                continue
            url, excerpt = exhibit.get("url"), exhibit.get("excerpt")
            if not isinstance(url, str) or not isinstance(excerpt, str) or not excerpt.strip():
                continue
            if url in seen:
                continue
            seen.add(url)
            out.append(
                AgentDocument(
                    url=url,
                    title=str(event.get("title") or ""),
                    excerpt=excerpt,
                    symbol=event.get("symbol"),
                    event_id=event.get("id"),
                    source=str(event.get("source") or ""),
                    truncated=bool(exhibit.get("truncated")),
                )
            )
    return out


# -- paths ---------------------------------------------------------------------------


class PathError(ValueError):
    """A fact path that cannot be parsed."""


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("]", "\\]")


def _name_segment(name: str) -> str:
    return f".{name}" if _PLAIN_NAME.match(name) else f"[{_escape(name)}]"


def join_path(parent: str, name: str) -> str:
    """``parent`` + one object field."""
    if not parent:
        return name if _PLAIN_NAME.match(name) else f"[{_escape(name)}]"
    return parent + _name_segment(name)


def parse_path(path: str) -> list[tuple[str, bool]]:
    """Split a path into ``(token, bracketed)`` pairs. Raises :class:`PathError`."""
    tokens: list[tuple[str, bool]] = []
    i, n = 0, len(path)
    if not path.strip():
        raise PathError("empty path")
    expect_name = True
    while i < n:
        ch = path[i]
        if ch == "[":
            i += 1
            buf: list[str] = []
            while i < n and path[i] != "]":
                if path[i] == "\\" and i + 1 < n:
                    i += 1
                buf.append(path[i])
                i += 1
            if i >= n:
                raise PathError(f"unclosed bracket in {path!r}")
            tokens.append(("".join(buf), True))
            i += 1
            expect_name = False
        elif ch == ".":
            if expect_name:
                raise PathError(f"empty field name in {path!r}")
            i += 1
            expect_name = True
        else:
            j = i
            while j < n and path[j] not in ".[":
                j += 1
            name = path[i:j].strip()
            if not name:
                raise PathError(f"empty field name in {path!r}")
            tokens.append((name, False))
            i = j
            expect_name = False
    if expect_name:
        raise PathError(f"path ends with a dot: {path!r}")
    return tokens


def _get_dotted(item: Mapping[str, Any], dotted: str) -> Any:
    value: Any = item
    for part in dotted.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def list_key_field(items: Sequence[Any]) -> str | None:
    """The natural key of a list of objects, or ``None`` (address by index)."""
    if not items or not all(isinstance(it, Mapping) for it in items):
        return None
    for name in KEY_FIELDS:
        values: list[str] = []
        for it in items:
            value = _get_dotted(it, name)
            if isinstance(value, bool) or not isinstance(value, str | int) or value == "":
                break
            values.append(str(value))
        else:
            if len(set(values)) == len(values):
                return name
    return None


def _item_label(item: Any, key_field: str | None, index: int) -> str:
    if key_field is None:
        return str(index)
    return _escape(str(_get_dotted(item, key_field)))


# -- value formatting ----------------------------------------------------------------


def format_value(value: Any) -> str:
    """How a leaf value is shown in a sheet (and in ``Evidence.value``)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return "null"
        if value == int(value) and abs(value) < 1e15:
            return str(int(value))
        if abs(value) >= 1000:
            return f"{value:.2f}"
        return f"{value:.6g}"
    return str(value)


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, str | int | float | bool)


# -- the resolver --------------------------------------------------------------------


@dataclass(frozen=True)
class Resolved:
    found: bool
    value: Any = None  # the JSON value at the path
    display: str | None = None  # leaf or list of plain values, formatted as in the sheet
    error: str | None = None  # why it was not found


class FactIndex:
    """Resolves fact paths against the full (unredacted) facts JSON."""

    def __init__(self, data: Mapping[str, Any]):
        self.data = data

    @classmethod
    def build(
        cls, facts: ReviewFacts | Mapping[str, Any], review: ReviewConfig | None = None
    ) -> FactIndex:
        return cls(facts_data(facts, review))

    def resolve(self, path: str) -> Resolved:
        try:
            tokens = parse_path(path.strip())
        except PathError as exc:
            return Resolved(False, error=str(exc))
        node: Any = self.data
        for token, bracketed in tokens:
            if isinstance(node, Mapping):
                if token not in node:
                    return Resolved(False, error=f"no field {token!r}")
                node = node[token]
            elif isinstance(node, list):
                if not bracketed:
                    return Resolved(False, error=f"{token!r} needs brackets on a list")
                key_field = list_key_field(node)
                if key_field is not None:
                    match = [it for it in node if str(_get_dotted(it, key_field)) == token]
                    if not match:
                        return Resolved(False, error=f"no item [{token}]")
                    node = match[0]
                else:
                    if not token.isdigit() or int(token) >= len(node):
                        return Resolved(False, error=f"no item [{token}]")
                    node = node[int(token)]
            else:
                return Resolved(False, error=f"{token!r} below a plain value")
        if node is None:
            return Resolved(True, None, "null")
        if _is_scalar(node):
            return Resolved(True, node, format_value(node))
        if isinstance(node, list) and all(_is_scalar(v) for v in node):
            return Resolved(True, node, "[" + ", ".join(format_value(v) for v in node) + "]")
        return Resolved(True, node, None)

    def exists(self, path: str) -> bool:
        return self.resolve(path).found


# -- number extraction (shared with the validator) -----------------------------------

_MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"  # English months
# Patterns removed before numbers are read: identifiers and dates, not quantities.
_NOT_QUANTITIES = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ][\d:.]+(?:Z|[+-]\d{2}:?\d{2})?)?"),  # ISO dates
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(rf"\b{_MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?", re.IGNORECASE),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}(?:\s+\d{{4}})?", re.IGNORECASE),
    re.compile(r"\d{4}\s*年(?:\s*\d{1,2}\s*月)?(?:\s*\d{1,2}\s*[日号])?"),
    re.compile(r"\d{1,2}\s*月\s*\d{1,2}\s*[日号]"),
    re.compile(r"\b(?:Q[1-4]\s*(?:FY)?\s*\d{2,4}|FY\s*\d{2,4}|\d{4}\s*Q[1-4]|H[12]\s*\d{4})\b"),
    re.compile(r"\b\d{1,2}-[A-Z]{1,3}(?:/A)?\b"),  # SEC forms: 10-K, 8-K, 20-F
    re.compile(
        r"\b(?:Form|Schedule|Item|Items|Rule|Section|Regulation|Reg\.)\s+[0-9][\w.\-/]*",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:13[DFG]|10b5-1|S&P\s*\d+|Russell\s*\d+|Nasdaq[-\s]?\d+|FTSE\s*\d+)\b"),
    re.compile(r"\b[A-Z]{1,6}\s\d{6}[CP]\d{8}\b"),  # option keys
]
_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"[$€£¥]?\s?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<unit>\s?(?:%|percent\b|pp\b|bps?\b|basis points?\b|x\b|×|times\b|"
    r"[kK]\b|[mM]n?\b|(?i:million)\b|[bB]n?\b|(?i:billion)\b|(?i:trillion)\b|万亿|万|亿|倍|"
    r"个百分点|个基点))?"
    r"(?![A-Za-z0-9_])"
)
_MULTIPLIERS = {
    "k": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "trillion": 1e12,
    "万": 1e4,
    "亿": 1e8,
    "万亿": 1e12,
}
SMALL_INTEGER_EXEMPT = 10  # plain integers up to this are counting words, not facts


@dataclass(frozen=True)
class NumberToken:
    text: str  # as written
    value: float  # absolute value as written, before any unit
    decimals: int  # digits after the decimal point, sets the rounding tolerance
    unit: str  # "", "%", "pp", "bp", "x" or a multiplier key

    @property
    def exempt(self) -> bool:
        """A plain small integer ("3 holdings") or a year is not checked. A number
        with a currency sign or thousands separator is never exempt ("$5",
        "$2,050")."""
        if self.unit or self.decimals or not self.text.isdigit():
            return False
        if self.value <= SMALL_INTEGER_EXEMPT:
            return True
        return len(self.text) == 4 and 1990 <= self.value <= 2100

    def candidates(self) -> list[tuple[float, float]]:
        """(value, tolerance) pairs this token may stand for: as written, as a
        percentage of a fraction and as a fraction of a percentage. A number
        with a scale word ("1.2 million", "121.3 亿") stands only for its
        scaled value, so a figure copied with the wrong unit does not match."""
        tol = 0.5 * 10.0 ** (-self.decimals)
        v = self.value
        mult = _MULTIPLIERS.get(self.unit)
        if mult:
            return [(v * mult, tol * mult)]
        out = [(v, tol), (v / 100.0, tol / 100.0), (v * 100.0, tol * 100.0)]
        if self.unit == "bp":
            out.append((v / 10_000.0, tol / 10_000.0))
        return out


def _normalize_unit(raw: str | None) -> str:
    unit = (raw or "").strip().lower()
    if unit in ("%", "percent"):
        return "%"
    if unit in ("pp", "个百分点"):
        return "pp"
    if unit in ("bp", "bps", "basis point", "basis points", "个基点"):
        return "bp"
    if unit in ("x", "×", "times", "倍"):
        return "x"
    return unit


def extract_numbers(text: str) -> list[NumberToken]:
    """Numbers written in ``text``, without dates, years-as-dates, SEC form
    names, index names and option keys."""
    cleaned = text
    for pattern in _NOT_QUANTITIES:
        cleaned = pattern.sub(" ", cleaned)
    out: list[NumberToken] = []
    for m in _NUMBER.finditer(cleaned):
        raw = m.group("num")
        digits = raw.replace(",", "")
        try:
            value = float(digits)
        except ValueError:
            continue
        decimals = len(digits.split(".", 1)[1]) if "." in digits else 0
        out.append(
            NumberToken(m.group(0).strip(), value, decimals, _normalize_unit(m.group("unit")))
        )
    return out


class NumberSet:
    """Absolute values of known numbers, searchable with a tolerance."""

    def __init__(self, values: Iterable[float] = ()):
        clean = {abs(float(v)) for v in values if v is not None and math.isfinite(float(v))}
        self._values = sorted(clean)

    def __len__(self) -> int:
        return len(self._values)

    def add_text(self, text: str) -> None:
        """Add the numbers written in ``text`` (all their candidate readings)."""
        new = []
        for token in extract_numbers(text):
            mult = _MULTIPLIERS.get(token.unit)
            new.append(token.value * mult if mult else token.value)
        self.extend(new)

    def extend(self, values: Iterable[float]) -> None:
        merged = set(self._values)
        merged.update(abs(float(v)) for v in values if v is not None and math.isfinite(float(v)))
        self._values = sorted(merged)

    def merge(self, other: NumberSet) -> None:
        """Add every number of ``other``."""
        self.extend(other._values)

    def contains(self, value: float, tol: float) -> bool:
        target = abs(value)
        slack = tol + 1e-9 * max(1.0, target)
        i = bisect.bisect_left(self._values, target - slack)
        return i < len(self._values) and self._values[i] <= target + slack

    def matches(self, token: NumberToken) -> bool:
        return any(self.contains(v, tol) for v, tol in token.candidates())


# -- redaction -----------------------------------------------------------------------
#
# What reveals the size of the account is removed by *field*, never because a
# value "looks like a number": money-valued fields (market values, cash, net
# liquidation, P&L, costs, notionals, anything in base currency) and share or
# contract quantities. Dates, percentages, weights, prices per share, per-share
# dividends, strikes, terms, durations, counts of positions and identifiers stay.
#
# A field name is read as words split at "_". It is money when it is listed in
# MONEY_KEYS, ends in a MONEY_SUFFIXES word, or contains a MONEY_WORDS word;
# it is a quantity when it is listed in QUANTITY_KEYS or contains a
# QUANTITY_WORDS word. A RELATIVE_WORDS word ("pct", "weight", "price",
# "per_share", ...) makes it a ratio or a unit price instead. Keys that are not
# lower-case identifiers (symbols, scenario ids) are data, not field names, and
# are never classified. Free text is scrubbed afterwards (:func:`scrub_text`).

QUANTITY_KEYS: frozenset[str] = frozenset(
    {
        "quantity",
        "quantity_before",
        "quantity_after",
        "qty",
        "shares",
        "contracts",
        "n_contracts",
        "contracts_rounded",
        "position_size",
        # analytics.hedging contract and share counts
        "k_exact",
        "k_floor",
        "k_ceil",
        "delta_matched_contracts",
        "shares_covered",
        "shares_uncovered",
    }
)
QUANTITY_WORDS: frozenset[str] = frozenset(
    {"quantity", "qty", "shares", "contracts", "units", "equivalents"}
)
MONEY_KEYS: frozenset[str] = frozenset(
    {
        "net_liquidation",
        "cash",
        "gross_position_value",
        "market_value",
        "cost_basis_money",
        "pnl",
        "unrealized_pnl",
        "realized_pnl",
        "proceeds",
        "amount",
        "gross_amount",
        "net_amount",
        "band",
        "uncertainty",
        "delta_pnl",
        "cost",
        "total_cost",
        "cost_total",
        "premium_total",
        "notional",
        "hedge_notional",
        "margin_debt",
        "excess_liquidity",
        "available_funds",
        "buying_power",
        "initial_margin",
        "maintenance_margin",
        "nav",
        "sma",
        "exposure",
        "option_parts",
        "basis_adjustment",
        "short_stock_after",
        # analytics.hedging money fields (HedgeSizing, HedgeAlternative,
        # ClaimPredictions, FrozenInputs, OverlapResult, InstrumentMetrics)
        "target_value",
        "position_value",
        "fund_value",
        "cost_today",
        "cost_over_horizon",
        "cost_if_no_condition",
        "carry_per_year",
        "capital_needed",
        "capital_freed",
        "fees",
        "band_1sigma",
        "basis_band_1sigma",
        "offset_at_trigger",
        "max_payout",
    }
)
MONEY_SUFFIXES: tuple[str, ...] = (
    "_base",
    "_usd",
    "_money",
    "_amount",
    "_notional",
    "_cost",  # half_spread_cost, cash_cost, cash_opportunity_cost, total_after_cash_cost
)
MONEY_WORDS: frozenset[str] = frozenset(
    {
        "amount",
        "balance",
        "balances",
        "capital",
        "carry",
        "cash",
        "commission",
        "cost",
        "debit",
        "debt",
        "deferred",
        "deficit",
        "dividend",
        "equity",
        "excess",
        "exposure",
        "fees",
        "funds",
        "gain",
        "interest",
        "lendable",
        "liquidation",
        "loan",
        "loss",
        "money",
        "nav",
        "notional",
        "owed",
        "payout",
        "pnl",
        "premium",
        "proceeds",
        "requirement",
        "total",
        "value",
        "withheld",
    }
)
# Words that make a field a ratio, a unit price, a date or a label.
RELATIVE_WORDS: frozenset[str] = frozenset(
    {
        "pct",
        "percent",
        "ratio",
        "rate",
        "weight",
        "fraction",
        "price",
        "yield",
        "severity",
        "source",
        "date",
        "days",
        "prob",
        "beta",
        "vol",
        "volatility",
        "bp",
        "bps",
        "threshold",
        "watch",
        "warning",
        "critical",
        "count",
        "limit",
        "status",
        "currency",
        "rule",
        "known",
        "estimated",
        "flag",
        "flags",
    }
)
_UNIT_PRICE_PARTS: tuple[str, ...] = ("per_share", "per_contract", "per_unit")
# Fields whose name contains a money or count word but that are not account size.
NOT_HIDDEN_KEYS: frozenset[str] = frozenset(
    {
        "open_interest",  # option market data
        "min_open_interest",
        "time_value",  # extrinsic value per share
        "observed_value",  # thesis condition metric
        "member_shares",  # cluster member weights
        "dollar_volume",  # market liquidity
        "min_dollar_volume",
        "average_daily_volume",
        "net_liquidation_change",  # a fraction
        "base_currency",
        "n_positions",
        "n_holdings",
    }
)
# Field names that are money only inside one section, or not money there.
SECTION_MONEY_KEYS: frozenset[tuple[str, str]] = frozenset(
    {("scenarios", "exposure"), ("hedging", "members")}  # HedgeTarget.members: symbol -> value
)
SECTION_NOT_MONEY_KEYS: frozenset[tuple[str, str]] = frozenset(
    {("factors", "exposure")}  # factor exposure = weight x beta
)
# ``value`` / ``lower`` / ``upper`` are money only next to a holding's size
# (HedgeTarget, FrozenHolding, OverlapResult, housekeeping position lines); a
# TriggerResult.value is a fraction and a stress signal value is a reading.
CONTEXT_MONEY_KEYS: frozenset[str] = frozenset({"value", "lower", "upper"})
HOLDING_SIBLINGS: frozenset[str] = frozenset(
    {"quantity", "qty", "instrument_key", "members", "position_value", "shares"}
)
# In events (third-party data) only fields about the user's own holding are removed.
EVENT_USER_KEYS: frozenset[str] = frozenset(
    {"quantity", "held_quantity", "market_value", "market_value_base", "position_value"}
)
# Events the app writes itself about the user's holding (held-contract expiries,
# events.service.OPTION_EXPIRY_SOURCE): their text is scrubbed as code-written text.
CODE_WRITTEN_EVENT_SOURCES: frozenset[str] = frozenset({"option_expiry"})
# Code-written sections that never carry a holding size (the track-record note
# counts scored alerts): a small number there is not matched against quantities.
QUANTITY_FREE_SECTIONS: frozenset[str] = frozenset({"calibration_note", SETTINGS_SECTION})
# Ratios that scale with the size of the account: how well a whole number of
# contracts fits the hedge (k x price x multiplier / hedge notional). With the
# price and the target weight shown they give the account size back, so they are
# hidden like amounts. A fund-overlap coverage (next to ``fund``) is a share of
# the fund and stays.
ACCOUNT_RATIO_KEYS: frozenset[tuple[str, str]] = frozenset(
    {
        ("hedging", "coverage"),
        ("hedging", "coverage_floor"),
        ("hedging", "coverage_ceil"),
        ("hedging", "rounding_error"),
    }
)

_FIELD_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_HAS_DIGIT = re.compile(r"\d")
HIDDEN_TEXT = "[amount hidden]"


def is_hidden_key(key: str, section: str, siblings: Iterable[str] = ()) -> bool:
    """True when the field holds an absolute money amount or a quantity.

    ``siblings`` are the other field names of the same object; they decide the
    context-dependent names (``value``, ``lower``, ``upper``)."""
    if not _FIELD_NAME.match(key):
        return False  # a data key (symbol, scenario id), not a field name
    if section == "events":
        return key in EVENT_USER_KEYS
    if is_account_ratio_key(key, section, siblings):
        return True
    if key in NOT_HIDDEN_KEYS or (section, key) in SECTION_NOT_MONEY_KEYS:
        return False
    if key in QUANTITY_KEYS or key in MONEY_KEYS or (section, key) in SECTION_MONEY_KEYS:
        return True
    if key in CONTEXT_MONEY_KEYS:
        return bool(HOLDING_SIBLINGS.intersection(siblings))
    words = key.split("_")
    if any(part in key for part in _UNIT_PRICE_PARTS) or RELATIVE_WORDS.intersection(words):
        return False
    if QUANTITY_WORDS.intersection(words):
        return True
    if any(key.endswith(s) for s in MONEY_SUFFIXES):
        return True
    # "share" (singular) is a fraction of the account: cash_share, total_share.
    return bool(MONEY_WORDS.intersection(words)) and "share" not in words


def is_quantity_key(key: str, section: str) -> bool:
    """True when a hidden field holds a share or contract count."""
    if not _FIELD_NAME.match(key):
        return False
    if section == "events":
        return key in EVENT_USER_KEYS and "quantity" in key.split("_")
    if key in NOT_HIDDEN_KEYS:
        return False
    words = key.split("_")
    if key in QUANTITY_KEYS:
        return True
    if any(part in key for part in _UNIT_PRICE_PARTS) or RELATIVE_WORDS.intersection(words):
        return False
    return bool(QUANTITY_WORDS.intersection(words))


def is_account_ratio_key(key: str, section: str, siblings: Iterable[str] = ()) -> bool:
    """True for a ratio that scales with the account (:data:`ACCOUNT_RATIO_KEYS`)."""
    return (section, key) in ACCOUNT_RATIO_KEYS and "fund" not in set(siblings)


@dataclass
class Redaction:
    data: dict[str, Any]
    hidden: list[float] = field(default_factory=list)  # every removed number
    quantities: list[float] = field(default_factory=list)  # removed share/contract counts
    ratios: list[float] = field(default_factory=list)  # removed account-scaled ratios

    def scrub(self, text: str, *, currency: bool = True) -> str:
        return scrub_text(
            text, self.hidden, currency=currency, quantities=self.quantities, ratios=self.ratios
        )


# Spans that are never amounts: dates, forms, index names, option keys, years.
_PROTECTED = [*_NOT_QUANTITIES, re.compile(r"(?<![\d.,])(?:19|20)\d{2}(?![\d.,])")]
# What follows a number that makes it a duration, a term, a unit price or a strike.
_KEEP_AFTER = re.compile(
    r"(?:\s*-?\s*(?:trading\s+|calendar\s+|business\s+)?"
    r"(?:days?|weeks?|months?|years?|yrs?|sessions?|quarters?)\b"
    r"|\s*(?:个)?(?:交易日|工作日|天|周|星期|个月|季度|年期)"
    r"|\s*(?:per|/|a|each)\s*(?:share|contract|unit)\b"
    r"|\s*(?:strike|put|call)s?\b|\s*(?:行权价|看跌|看涨)"
    r"|-[A-Za-z])",
    re.IGNORECASE,
)
# What precedes a number that makes it a unit price or a strike.
_KEEP_BEFORE = re.compile(
    r"(?:每股|每张|per[- ]share|strike(?:\s+price)?(?:\s+of)?|行权价|"
    r"price(?:\s+of)?|priced\s+at|closed?\s+at|收盘价|股价|价格)\s*[:：]?\s*$",
    re.IGNORECASE,
)
_CURRENCY_AFTER = re.compile(
    r"\s?(?:USD|EUR|GBP|JPY|CNY|CNH|HKD|CAD|CHF|AUD|NZD|SGD|SEK|NOK|DKK|KRW|INR|MXN|ZAR|TWD|"
    r"BRL|ILS|PLN|美元|港元|元)(?![A-Za-z])"
)
# A holding size written with its unit word ("50 shares", "3 contracts", "200 股").
_QUANTITY_TEXT = re.compile(
    r"(?<![\w.])\d[\d,]*(?:\.\d+)?\s?(?:shares?|contracts?|lots?)\b"
    r"|(?<![\w.])\d[\d,]*(?:\.\d+)?\s?(?:股|张|手)",
    re.IGNORECASE,
)
_PER_AFTER = re.compile(r"\s*(?:per|/|each|a|每)\b|\s*每", re.IGNORECASE)
# A holding size written after its unit word ("股数为 120", "shares: 120", "持有 120").
_QUANTITY_AFTER_WORD = re.compile(
    r"(?P<word>(?:股数|数量|持股|持有|可用于备兑的股数|shares|contracts|quantity|qty)"
    r"\s*(?:为|是|共|of|:|：|=)?\s*)(?P<num>\d[\d,]*(?:\.\d+)?)(?![\d.])",
    re.IGNORECASE,
)
_RELATIVE_AFTER = re.compile(
    r"\s?(?:%|percent\b|pp\b|bps?\b|x\b|×|倍|个百分点|个基点|天|日|个月|年)"
)
# Unit words after which a number is a contract term, not a holding ("每张合约需要 100 股").
_TERM_BEFORE = re.compile(r"(?:每张(?:合约)?(?:需要|为|对应|含)?|per\s+contract\s*(?:is|of)?)\s*$")


def _numbers_in(value: Any) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, int | float):
        return [float(value)] if math.isfinite(float(value)) else []
    if isinstance(value, Mapping):
        return [x for v in value.values() for x in _numbers_in(v)]
    if isinstance(value, list):
        return [x for v in value for x in _numbers_in(v)]
    return []


def scrub_text(
    text: str,
    hidden: Sequence[float],
    *,
    currency: bool = True,
    quantities: Sequence[float] = (),
    ratios: Sequence[float] = (),
) -> str:
    """Remove the account's own figures from ``text``.

    A number is removed when it equals one of the ``hidden`` values (the money
    and quantity fields taken out of the facts) within the rounding it is
    written with. Dates, years, percentages, durations ("30 days", "13-week"),
    per-share amounts, strikes and prices are never touched, and plain small
    numbers ("3 holdings") are only removed when they carry a currency sign or
    many decimals. ``currency=True`` marks text written by code about the
    account: there a quantity written with its unit word ("50 shares") is
    always the holding's size and is removed too, and so is any number equal
    to one of the hidden ``quantities`` whatever its size ("Short 40 XYZ"; a
    small count can rebuild the account size from a price and a weight), and
    any percentage or ratio equal to one of the hidden account-scaled
    ``ratios``. Third-party text (events, documents, headlines) passes
    ``currency=False`` and keeps its own amounts.
    """
    if currency:
        original = text

        def qty(m: re.Match[str]) -> str:
            before = original[max(0, m.start() - 12) : m.start()]
            if _PER_AFTER.match(original, m.end()) or _TERM_BEFORE.search(before):
                return m.group(0)
            return HIDDEN_TEXT

        text = _QUANTITY_TEXT.sub(qty, text)
        counted = text

        def qty_after_word(m: re.Match[str]) -> str:
            # "持有 3 个月" is a duration and "数量为 5%" a share, not a holding size.
            if _KEEP_AFTER.match(counted, m.end()) or _RELATIVE_AFTER.match(counted, m.end()):
                return m.group(0)
            return m.group("word") + HIDDEN_TEXT

        text = _QUANTITY_AFTER_WORD.sub(qty_after_word, text)
    targets = NumberSet(v for v in hidden if abs(v) >= 1)
    counts = NumberSet(quantities) if currency else NumberSet()
    fits = NumberSet(ratios) if currency else NumberSet()
    if not len(targets) and not len(counts) and not len(fits):
        return text
    spans = [(m.start(), m.end()) for p in _PROTECTED for m in p.finditer(text)]

    def protected(start: int, end: int) -> bool:
        return any(s < end and start < e for s, e in spans)

    def repl(m: re.Match[str]) -> str:
        start = m.start("num")
        if protected(start, m.end("num")):
            return m.group(0)
        raw = m.group("num").replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            return m.group(0)
        unit = _normalize_unit(m.group("unit"))
        decimals = len(raw.split(".", 1)[1]) if "." in raw else 0
        tol = 0.5 * 10.0 ** (-decimals)
        if len(fits) and (unit == "%" or (unit in ("x", "") and decimals >= 2)):
            # An account-scaled ratio, as a percentage (187%) or as written (1.87x).
            ratio, ratio_tol = (value / 100.0, tol / 100.0) if unit == "%" else (value, tol)
            if fits.contains(ratio, ratio_tol):
                return _gone(m)
        if unit in ("%", "pp", "bp", "x"):
            return m.group(0)
        before = text[max(0, start - 24) : start]
        if _KEEP_AFTER.match(text, m.end()) or _KEEP_BEFORE.search(before):
            return m.group(0)
        marked = any(c in m.group(0) for c in "$€£¥") or bool(_CURRENCY_AFTER.match(text, m.end()))
        if not unit and not marked and len(counts) and counts.contains(value, tol):
            return _gone(m)  # a held quantity, whatever its size
        mult = _MULTIPLIERS.get(unit, 1.0)
        scaled, tol = value * mult, tol * mult
        size = abs(scaled)
        if size < 1:
            return m.group(0)  # fractions are weights and ratios
        if currency:
            # Code-written text about the account: a figure is either large, or
            # carries a currency sign, or is written with many decimals (2.7999).
            if size < 100 and not marked and decimals < 3:
                return m.group(0)
        elif size < 1000 and not (marked and size >= 100):
            # Third-party text: only a large amount can be one of the account's.
            return m.group(0)
        return _gone(m) if targets.contains(scaled, tol) else m.group(0)

    return _NUMBER.sub(repl, text)


def _gone(m: re.Match[str]) -> str:
    """The placeholder for a removed number; a space before it stays."""
    lead = m.group(0)[: len(m.group(0)) - len(m.group(0).lstrip())]
    return lead + HIDDEN_TEXT


_DROP = object()


def redact_facts(data: Mapping[str, Any]) -> Redaction:
    """A copy of the facts JSON without money amounts and quantities, plus the
    removed values. Strings are scrubbed afterwards (see :func:`scrub_text`)."""
    hidden: list[float] = []
    quantities: list[float] = []
    ratios: list[float] = []

    def keep_numbers(numbers: list[float], kind: list[float] | None) -> None:
        hidden.extend(numbers)
        if kind is not None:
            kind.extend(numbers)

    def hide(value: Any, section: str, kind: list[float] | None = None) -> Any:
        """What is left of a value under a money or quantity field name;
        ``kind`` also collects the numbers (quantities or ratios)."""
        if isinstance(value, Mapping):
            if value and all(_FIELD_NAME.match(str(k)) for k in value):
                # A structured object under a money or count name
                # (HedgeSizing.contracts): its fields are classified one by one.
                return walk(value, section)
            # A map keyed by data (symbol -> amount): only the keys stay.
            keep_numbers(_numbers_in(value), kind)
            keys = [str(k) for k in value]
            return keys or _DROP
        if isinstance(value, list):
            if value and all(isinstance(v, Mapping) for v in value):
                return [walk(v, section) for v in value]
            keep_numbers(_numbers_in(value), kind)
            kept = [v for v in value if isinstance(v, str) and not _HAS_DIGIT.search(v)]
            return kept or _DROP
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, int | float):
            keep_numbers(_numbers_in(value), kind)
            return _DROP
        if isinstance(value, str) and _HAS_DIGIT.search(value):
            return _DROP
        return value

    def walk(node: Any, section: str) -> Any:
        if isinstance(node, Mapping):
            keys = [str(k) for k in node]
            out: dict[str, Any] = {}
            for key, value in node.items():
                name = str(key)
                if name == "shares" and isinstance(value, Mapping) and section != "events":
                    # housekeeping writes {symbol: share of the account} under "shares"
                    if any(k.endswith("_share") for k in keys):
                        out[key] = walk(value, section)
                        continue
                if is_hidden_key(name, section, keys):
                    kind = (
                        quantities
                        if is_quantity_key(name, section)
                        else ratios
                        if is_account_ratio_key(name, section, keys)
                        else None
                    )
                    kept = hide(value, section, kind)
                    if kept is not _DROP:
                        out[key] = kept
                    continue
                out[key] = walk(value, section)
            return out
        if isinstance(node, list):
            return [walk(v, section) for v in node]
        return node

    stripped: dict[str, Any] = {}
    for key, value in data.items():
        stripped[key] = walk(value, str(key))

    def scrub(node: Any, code_written: bool, counts: Sequence[float]) -> Any:
        if isinstance(node, str):
            return scrub_text(node, hidden, currency=code_written, quantities=counts, ratios=ratios)
        if isinstance(node, Mapping):
            written = code_written or is_code_written_event(node)
            return {k: scrub(v, written, counts) for k, v in node.items()}
        if isinstance(node, list):
            return [scrub(v, code_written, counts) for v in node]
        return node

    def section_counts(section: str) -> Sequence[float]:
        return () if section in QUANTITY_FREE_SECTIONS else quantities

    return Redaction(
        {k: scrub(v, str(k) != "events", section_counts(str(k))) for k, v in stripped.items()},
        hidden,
        quantities,
        ratios,
    )


def is_code_written_event(event: Mapping[str, Any]) -> bool:
    """True for an event the app wrote about the user's own holding."""
    return event.get("source") in CODE_WRITTEN_EVENT_SOURCES


# -- the sheet -----------------------------------------------------------------------


def path_key(path: str) -> tuple[str, ...]:
    """A path's field names and item labels, so ``a.b`` and ``a[b]`` compare
    equal. Raises :class:`PathError`."""
    return tuple(token for token, _ in parse_path(path.strip()))


# Facts paths of the header lines every sheet starts with.
_HEADER_PATHS: tuple[str, ...] = ("as_of", "kind", "portfolio.base_currency")


@dataclass
class FactSheet:
    """The text an agent sees, plus what the validator needs to check it.

    ``shown`` holds the paths an agent may cite: every ``path = value`` line,
    every one-line record and each field of it. A whole section or any other
    subtree is not citable evidence."""

    lines: list[str]
    numbers: NumberSet
    redacted: bool
    omitted: int = 0  # items, lines or groups left out by the size caps
    omitted_groups: list[str] = field(default_factory=list)  # role sheets: groups left out
    capped: list[str] = field(default_factory=list)  # role sheets: what groups leave out by design
    shown: frozenset[tuple[str, ...]] = frozenset()

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def shows(self, path: str) -> bool:
        """True when ``path`` is a line, a record or a record field of this sheet."""
        try:
            return path_key(path) in self.shown
        except PathError:
            return False

    def event_ids(self) -> set[str]:
        """Ids of the events this sheet shows (``events.<bucket>[id]...``)."""
        return {key[2] for key in self.shown if len(key) >= 3 and key[0] == "events"}


def _keys(paths: Iterable[str]) -> frozenset[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    for path in paths:
        try:
            out.add(path_key(path))
        except PathError:
            continue  # a data key that does not parse back is simply not citable
    return frozenset(out)


def _normalized(path: str) -> str:
    """``a.b[X].c`` -> ``a.b[].c`` for matching exclusion patterns."""
    return re.sub(r"\[(?:\\.|[^\]])*\]", "[]", path)


class _Builder:
    def __init__(self, limits: SheetLimits, exclude: Sequence[str]):
        self.limits = limits
        self.exclude = tuple(exclude)
        self.lines: list[str] = []
        self.numbers = NumberSet()
        self._pending: list[float] = []
        self.omitted = 0
        self.paths: list[tuple[int, str]] = []  # (line index, path) of value lines

    def excluded(self, path: str) -> bool:
        norm = _normalized(path)
        return any(
            norm == e or norm.startswith(e + ".") or norm.startswith(e + "[") for e in self.exclude
        )

    def leaf(self, path: str, value: Any) -> None:
        if isinstance(value, str):
            text = (
                value
                if len(value) <= self.limits.max_string_chars
                else (value[: self.limits.max_string_chars].rstrip() + " ...(cut)")
            )
            text = text.replace("\n", " ")
            self.add_line(path, f"{path} = {text}")
            self.numbers.add_text(text)
            return
        if isinstance(value, int | float) and not isinstance(value, bool):
            if not math.isfinite(float(value)):
                return
            self._pending.append(float(value))
        self.add_line(path, f"{path} = {format_value(value)}")

    def add_line(self, path: str, line: str) -> None:
        self.paths.append((len(self.lines), path))
        self.lines.append(line)

    def walk(self, node: Any, path: str) -> None:
        if node is None or self.excluded(path):
            return
        if _is_scalar(node):
            self.leaf(path, node)
            return
        if isinstance(node, Mapping):
            for key, value in node.items():
                if str(key) in EXCLUDED_KEYS:
                    continue
                self.walk(value, join_path(path, str(key)))
            return
        if isinstance(node, list):
            if not node:
                return
            if all(_is_scalar(v) for v in node):
                shown = [v for v in node if v is not None][: self.limits.max_scalar_items]
                parts = []
                for v in shown:
                    if isinstance(v, str):
                        parts.append(v.replace("\n", " "))
                        self.numbers.add_text(v)
                    else:
                        parts.append(format_value(v))
                        if isinstance(v, int | float) and not isinstance(v, bool):
                            self._pending.append(float(v))
                more = len(node) - len(shown)
                tail = f", ... ({more} more not shown)" if more > 0 else ""
                if more > 0:
                    self.omitted += more
                self.add_line(path, f"{path} = [{', '.join(parts)}{tail}]")
                return
            key_field = list_key_field(node)
            cap = self.limits.max_list_items
            for i, item in enumerate(node[:cap]):
                self.walk(item, f"{path}[{_item_label(item, key_field, i)}]")
            if len(node) > cap:
                more = len(node) - cap
                self.omitted += more
                self.lines.append(f"{path}: ({more} more not shown)")

    def finish(self) -> None:
        self.numbers.extend(self._pending)
        self._pending = []


def _section_value(data: Mapping[str, Any], section: str) -> tuple[bool, Any]:
    """(present, value) of a section path in ``data``."""
    resolved = FactIndex(data).resolve(section)
    return resolved.found, resolved.value


def build_fact_sheet(
    facts: ReviewFacts | Mapping[str, Any],
    sections: Sequence[str],
    *,
    redact: bool,
    review: ReviewConfig | None = None,
    exclude: Sequence[str] = (),
    limits: SheetLimits = DEFAULT_LIMITS,
    include_common: bool = True,
) -> FactSheet:
    """A fact sheet with ``sections`` (dotted paths such as ``risk`` or
    ``risk.positions``) plus the common sections, in that order.

    A section that is missing or ``null`` gets one line saying so, with the
    reason from ``section_errors`` when there is one, so an agent can say
    plainly that the data is missing."""
    data = facts_data(facts, review)
    view = redact_facts(data).data if redact else data
    errors = data.get("section_errors") or {}
    builder = _Builder(limits, exclude)

    header = [f"as_of = {data.get('as_of')}", f"run_kind = {data.get('kind')}"]
    portfolio = view.get("portfolio") or {}
    if portfolio.get("base_currency"):
        header.append(f"base_currency = {portfolio['base_currency']}")
    builder.lines.append("# run")
    builder.lines.extend(header)

    wanted = list(sections)
    if include_common:
        wanted += [s for s in COMMON_SECTIONS if s not in wanted]
    for section in wanted:
        present, value = _section_value(view, section)
        top = parse_path(section)[0][0]
        if not present or value is None or value == {} or value == []:
            if section in COMMON_SECTIONS:
                continue
            reason = errors.get(top) or errors.get(section)
            note = f"not available: {reason}" if reason else "not available"
            builder.lines.append("")
            builder.lines.append(f"# {section}")
            builder.lines.append(f"{section}: {note}")
            continue
        builder.lines.append("")
        builder.lines.append(f"# {section}")
        builder.walk(value, section)
    builder.finish()

    lines = builder.lines
    omitted = builder.omitted
    total = 0
    for i, line in enumerate(lines):
        total += len(line) + 1
        if total > limits.max_chars:
            cut = len(lines) - i
            omitted += cut
            kept = lines[:i]
            # Numbers of lines that were cut must not count as shown.
            numbers = _numbers_of_lines(kept)
            kept.append(f"({cut} more lines not shown)")
            shown = _keys([*_HEADER_PATHS, *(p for n, p in builder.paths if n < i)])
            return FactSheet(kept, numbers, redact, omitted, shown=shown)
    shown = _keys([*_HEADER_PATHS, *(p for _, p in builder.paths)])
    return FactSheet(lines, builder.numbers, redact, omitted, shown=shown)


def _numbers_of_lines(lines: Sequence[str]) -> NumberSet:
    numbers = NumberSet()
    for line in lines:
        _, sep, value = line.partition(" = ")
        if sep:
            try:
                numbers.extend([float(value)])
            except ValueError:
                numbers.add_text(value)
    return numbers


# -- role sheets: priority tiers of path groups --------------------------------------
#
# A role's sheet is a list of :class:`SheetGroup` s. Tier 1 is what the role
# cannot work without and is always included. Lower tiers are detail: they are
# added in order while the sheet stays under the role's budget, and a group
# that does not fit is dropped whole (with every group of a lower tier). The
# sheet then names, in words, the groups it left out and the items a group
# leaves out by design (for example "news headlines beyond the 3 newest per
# holding"), so an agent never sees a bare line count.

# Fields left out of every role sheet: bookkeeping that no role reads.
ROLE_SHEET_DROP_KEYS: frozenset[str] = frozenset(
    {
        "params",
        "dedupe_key",
        "source_ref",
        "licence",
        "revision",
        "first_seen_at",
        "updated_at",
        "engine_version",
        "disclaimer_version",
        "returns_window",
        "risk_window",
        "language",
    }
)
# Event payload fields that are feed bookkeeping, not information.
EVENT_PAYLOAD_DROP_KEYS: frozenset[str] = frozenset(
    {
        "also_reported_by",
        "publisher_url",
        "feed_query",
        "provider",
        "matched",
        "thresholds",
        "attribution",
        "via",
        "method",
        "frequency",
        "window_start",
        "window_obs",
        "window_years",
        "exhibit",
        "cusip",
        "publisher_title",
        "vintage",
        "announcement_date",
    }
)
EVENT_FIELDS: tuple[str, ...] = (
    "type",
    "subtype",
    "symbol",
    "symbols",
    "date",
    "date_status",
    "time_of_day",
    "severity",
    "title",
    "summary",
    "payload",
)
_REPEAT_MIN_CHARS = 80  # a longer string shown twice is written once


ItemTest = Callable[[Mapping[str, Any], Mapping[str, Any]], bool]  # (item, facts) -> keep


@dataclass(frozen=True)
class Pick:
    """Which items of a list a group shows: ``where`` filters (it receives the
    item and the whole facts), ``order`` sorts (a key function), ``limit``
    caps, per value of the ``per`` field when one is given. Item labels are
    always computed on the whole list, so paths stay citable."""

    where: ItemTest | None = None
    order: Callable[[Mapping[str, Any]], Any] | None = None
    limit: int | None = None
    per: str | None = None


@dataclass(frozen=True)
class SheetGroup:
    """One block of a role sheet.

    ``paths`` are dotted paths into the facts; ``name[]`` descends into every
    item of a list (``outer`` picks the items of the first such list). When the
    target is a list of objects, ``pick`` chooses the items and ``inline``
    writes each item on one line (``path[label] = field: value; ...``) with
    the given ``fields`` (all scalar fields when empty). ``scalars_only``
    shows only the direct scalar fields of an object. ``cap_note`` says in
    words what ``pick`` leaves out."""

    label: str
    paths: tuple[str, ...]
    tier: int = 1
    fields: tuple[str, ...] = ()
    pick: Pick | None = None
    outer: Pick | None = None
    inline: bool = False
    scalars_only: bool = False
    cap_note: str = ""


@dataclass
class _Rendered:
    group: SheetGroup
    lines: list[str] = field(default_factory=list)
    floats: list[float] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    capped: bool = False
    paths: list[str] = field(default_factory=list)  # citable paths of its lines

    @property
    def size(self) -> int:
        return sum(len(line) + 1 for line in self.lines)


def _picked(
    items: list[Any], pick: Pick | None, facts: Mapping[str, Any]
) -> tuple[list[tuple[str, Any]], bool]:
    """(label, item) pairs a pick keeps, and whether it left any out."""
    key_field = list_key_field(items)
    labelled = [(_item_label(it, key_field, i), it) for i, it in enumerate(items)]
    if pick is None:
        return labelled, False
    kept = [
        (label, it)
        for label, it in labelled
        if pick.where is None or (isinstance(it, Mapping) and pick.where(it, facts))
    ]
    if pick.order is not None:
        order = pick.order
        kept.sort(key=lambda pair: order(pair[1]) if isinstance(pair[1], Mapping) else 0)
    if pick.limit is not None:
        if pick.per:
            counts: dict[str, int] = {}
            limited = []
            for label, it in kept:
                group = str(_get_dotted(it, pick.per)) if isinstance(it, Mapping) else ""
                counts[group] = counts.get(group, 0) + 1
                if counts[group] <= pick.limit:
                    limited.append((label, it))
            kept = limited
        else:
            kept = kept[: pick.limit]
    return kept, len(kept) < len(labelled)


class _GroupBuilder:
    def __init__(self, facts: Mapping[str, Any], limits: SheetLimits, seen: dict[str, str]):
        self.facts = facts
        self.limits = limits
        self.seen = seen  # long strings already written -> path

    def _text(self, value: str, path: str, max_chars: int) -> str:
        text = value.replace("\n", " ").strip()
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + " ...(cut)"
        if len(text) >= _REPEAT_MIN_CHARS:
            first = self.seen.get(text)
            if first is not None and first != path:
                return f"(same text as {first})"
            self.seen.setdefault(text, path)
        return text

    def _value(self, out: _Rendered, value: Any, path: str, max_chars: int) -> str | None:
        """A scalar or a list of scalars formatted for a line; ``None`` = skip."""
        if value is None or value in ([], {}):
            return None
        if isinstance(value, str):
            text = self._text(value, path, max_chars)
            out.texts.append(text)
            return text
        if isinstance(value, bool):
            return format_value(value)
        if isinstance(value, int | float):
            if not math.isfinite(float(value)):
                return None
            out.floats.append(float(value))
            return format_value(value)
        if isinstance(value, list) and all(_is_scalar(v) for v in value):
            shown = [v for v in value if v is not None][: self.limits.max_scalar_items]
            parts = [self._value(out, v, path, max_chars) or "" for v in shown]
            more = len(value) - len(shown)
            tail = f", and {more} more" if more > 0 else ""
            if more > 0:
                out.capped = True
            return "[" + ", ".join(parts) + tail + "]"
        return None

    def leaf(self, out: _Rendered, path: str, value: Any) -> None:
        text = self._value(out, value, path, self.limits.max_string_chars)
        if text is not None:
            out.lines.append(f"{path} = {text}")
            out.paths.append(path)

    def subtree(self, out: _Rendered, node: Any, path: str, fields: Sequence[str] = ()) -> None:
        if node is None:
            return
        if _is_scalar(node) or (isinstance(node, list) and all(_is_scalar(v) for v in node)):
            self.leaf(out, path, node)
            return
        if isinstance(node, Mapping):
            for key, value in node.items():
                name = str(key)
                if name in ROLE_SHEET_DROP_KEYS or (fields and name not in fields):
                    continue
                self.subtree(out, value, join_path(path, name))
            return
        if isinstance(node, list):
            for label, item in _picked(node, None, self.facts)[0]:
                self.subtree(out, item, f"{path}[{label}]")

    def record(self, out: _Rendered, path: str, item: Mapping[str, Any], fields: Sequence[str]):
        """One item on one line: ``path = name: value; name: value``."""
        parts: list[str] = []
        fields_shown: list[str] = []

        def add(name: str, value: Any) -> None:
            if name.split(".")[-1] in ROLE_SHEET_DROP_KEYS:
                return
            if isinstance(value, Mapping):
                for k, v in value.items():
                    if name == "payload" and str(k) in EVENT_PAYLOAD_DROP_KEYS:
                        continue
                    if _is_scalar(v) or (isinstance(v, list) and all(_is_scalar(x) for x in v)):
                        add(f"{name}.{k}", v)
                return
            text = self._value(out, value, f"{path}.{name}", self.limits.max_record_chars)
            if text is not None:
                parts.append(f"{name}: {text}")
                fields_shown.append(f"{path}.{name}")

        if fields:
            for name in fields:
                value = _get_dotted(item, name)
                if name == "symbols" and value == [item.get("symbol")]:
                    continue  # same as the symbol
                if name == "time_of_day" and value == "unknown":
                    continue
                add(name, value)
        else:
            for k, v in item.items():
                if not isinstance(v, list) or all(_is_scalar(x) for x in v):
                    add(str(k), v)
        if parts:
            out.lines.append(f"{path} = " + "; ".join(parts))
            out.paths += [path, *fields_shown]

    def targets(self, pattern: str, outer: Pick | None, out: _Rendered) -> list[tuple[str, Any]]:
        nodes: list[tuple[str, Any]] = [("", self.facts)]
        first_list = True
        for token in pattern.split("."):
            each = token.endswith("[]")
            name = token[:-2] if each else token
            following: list[tuple[str, Any]] = []
            for path, node in nodes:
                if not isinstance(node, Mapping) or node.get(name) is None:
                    continue
                child, child_path = node[name], join_path(path, name)
                if not each:
                    following.append((child_path, child))
                elif isinstance(child, list):
                    kept, capped = _picked(child, outer if first_list else None, self.facts)
                    out.capped = out.capped or capped
                    following += [(f"{child_path}[{label}]", item) for label, item in kept]
            if each:
                first_list = False
            nodes = following
        return nodes

    def render(self, group: SheetGroup) -> _Rendered:
        out = _Rendered(group)
        for pattern in group.paths:
            for path, node in self.targets(pattern, group.outer, out):
                if isinstance(node, list) and node and all(isinstance(v, Mapping) for v in node):
                    kept, capped = _picked(node, group.pick, self.facts)
                    out.capped = out.capped or capped
                    for label, item in kept:
                        item_path = f"{path}[{label}]"
                        if group.inline:
                            self.record(out, item_path, item, group.fields)
                        else:
                            self.subtree(out, item, item_path, group.fields)
                elif isinstance(node, Mapping) and group.scalars_only:
                    for key, value in node.items():
                        name = str(key)
                        if name in ROLE_SHEET_DROP_KEYS or (
                            group.fields and name not in group.fields
                        ):
                            continue
                        if _is_scalar(value) or (
                            isinstance(value, list) and all(_is_scalar(v) for v in value)
                        ):
                            self.leaf(out, join_path(path, name), value)
                elif isinstance(node, Mapping) and group.inline:
                    self.record(out, path, node, group.fields)
                else:
                    self.subtree(out, node, path, group.fields)
        return out


def _missing_line(data: Mapping[str, Any], section: str) -> str | None:
    """``section: not available: why`` for a section that is missing or empty."""
    value = data.get(section)
    if value not in (None, {}, []) or section in COMMON_SECTIONS:
        return None
    reason = (data.get("section_errors") or {}).get(section)
    return f"{section}: not available: {reason}" if reason else f"{section}: not available"


def build_role_sheet(
    facts: ReviewFacts | Mapping[str, Any],
    groups: Sequence[SheetGroup],
    *,
    redact: bool,
    review: ReviewConfig | None = None,
    budget_chars: int = 24_000,
    limits: SheetLimits = DEFAULT_LIMITS,
) -> FactSheet:
    """A role's fact sheet from its prioritized ``groups`` (see the section
    comment above). The paths written are full fact paths, so every citation
    resolves against the unredacted facts with :class:`FactIndex`."""
    data = facts_data(facts, review)
    view = redact_facts(data).data if redact else data
    seen: dict[str, str] = {}
    builder = _GroupBuilder(view, limits, seen)

    header = ["# run", f"as_of = {data.get('as_of')}", f"run_kind = {data.get('kind')}"]
    portfolio = view.get("portfolio") or {}
    if portfolio.get("base_currency"):
        header.append(f"base_currency = {portfolio['base_currency']}")

    rendered: list[_Rendered] = []
    missing_said: set[str] = set()
    for group in groups:
        out = builder.render(group)
        if group.tier == 1:
            for pattern in group.paths:
                section = pattern.split(".", 1)[0].removesuffix("[]")
                note = _missing_line(data, section)
                if note and section not in missing_said:
                    missing_said.add(section)
                    out.lines.insert(0, note)
        if out.lines:
            rendered.append(out)

    total = sum(len(line) + 1 for line in header)
    kept: list[_Rendered] = []
    left_out: list[str] = []
    stopped_at: int | None = None
    for out in sorted(rendered, key=lambda r: r.group.tier):  # stable: keeps the role's order
        size = out.size + len(out.group.label) + 4
        tier = out.group.tier
        if tier == 1 or (
            (stopped_at is None or tier <= stopped_at) and total + size <= budget_chars
        ):
            kept.append(out)
            total += size
        else:
            left_out.append(out.group.label)
            if stopped_at is None:
                stopped_at = tier
    order = {id(r): i for i, r in enumerate(rendered)}
    kept.sort(key=lambda r: order[id(r)])

    lines = list(header)
    numbers = NumberSet()
    floats: list[float] = []
    paths: list[str] = list(_HEADER_PATHS)
    for out in kept:
        lines.append("")
        lines.append(f"# {out.group.label}")
        lines.extend(out.lines)
        floats.extend(out.floats)
        paths.extend(out.paths)
        for text in out.texts:
            numbers.add_text(text)
    numbers.extend(floats)

    caps = [r.group.cap_note for r in kept if r.capped and r.group.cap_note]
    if caps or left_out:
        lines.append("")
        lines.append("# not in this sheet")
        if caps:
            lines.append("Not listed, by design: " + "; ".join(dict.fromkeys(caps)) + ".")
        if left_out:
            lines.append("Left out for length: " + "; ".join(left_out) + ".")
        lines.append(
            "This was left out on purpose. Write no finding about what this sheet leaves "
            "out or how it is laid out; if a finding needs data that is not here, say so "
            "in one clause inside that finding."
        )
    return FactSheet(
        lines,
        numbers,
        redact,
        omitted=len(left_out),
        omitted_groups=left_out,
        capped=list(dict.fromkeys(caps)),
        shown=_keys(paths),
    )


_DOCUMENT_TAG = re.compile(r"<(/?)\s*document\b", re.IGNORECASE)


def _tag_safe(text: str) -> str:
    """Third-party text cannot open or close a ``<document>`` wrapper."""
    return _DOCUMENT_TAG.sub(lambda m: f"&lt;{m.group(1)}document", text)


def prompt_attr(value: str) -> str:
    """A value inside a double-quoted tag attribute. ``"`` in a URL is
    percent-encoded so the URL stays citable; elsewhere it is replaced."""
    return value.replace('"', "%22").replace("<", "%3C").replace(">", "%3E").replace("\n", " ")


def render_documents(
    documents: Sequence[AgentDocument],
    *,
    max_documents: int = 12,
    max_chars: int = 1500,
    hidden: Sequence[float] = (),
) -> tuple[str, NumberSet]:
    """Documents as tagged prompt blocks, and the numbers written in what is
    shown. ``hidden`` values (from a redaction) are scrubbed from the text."""
    blocks: list[str] = []
    numbers = NumberSet()
    for doc in documents[:max_documents]:
        excerpt = (
            doc.excerpt if len(doc.excerpt) <= max_chars else doc.excerpt[:max_chars] + " ...(cut)"
        )
        title = doc.title
        if hidden:
            excerpt = scrub_text(excerpt, hidden, currency=False)
            title = scrub_text(title, hidden, currency=False)
        numbers.add_text(excerpt)
        numbers.add_text(title)
        meta = [f'url="{prompt_attr(doc.url)}"']
        if doc.symbol:
            meta.append(f'symbol="{prompt_attr(doc.symbol)}"')
        if doc.event_id:
            meta.append(f'event_id="{prompt_attr(doc.event_id)}"')
        blocks.append(
            f"<document {' '.join(meta)}>\n{_tag_safe(title)}\n{_tag_safe(excerpt)}\n</document>"
        )
    more = len(documents) - max_documents
    if more > 0:
        blocks.append(f"({more} more documents not shown)")
    return "\n\n".join(blocks), numbers


__all__ = [
    "COMMON_SECTIONS",
    "DEFAULT_LIMITS",
    "KEY_FIELDS",
    "SETTINGS_SECTION",
    "AgentDocument",
    "FactIndex",
    "FactSheet",
    "NumberSet",
    "NumberToken",
    "PathError",
    "Pick",
    "Redaction",
    "Resolved",
    "SheetGroup",
    "SheetLimits",
    "build_fact_sheet",
    "build_role_sheet",
    "documents_from_facts",
    "extract_numbers",
    "facts_data",
    "format_value",
    "is_hidden_key",
    "join_path",
    "list_key_field",
    "parse_path",
    "path_key",
    "prompt_attr",
    "redact_facts",
    "render_documents",
    "scrub_text",
    "settings_section",
]
