"""The evidence validator: what an agent wrote is checked by code before anyone
sees it.

For every agent finding:

1. Each evidence reference is resolved and marked ``resolved``: fact paths
   against the lines of the fact sheet the agent was shown (a whole section
   or a value it never saw is not evidence), document URLs against the
   documents it was shown, the event URLs in the facts and the web pages its
   LLM backend reported, event ids against the events its sheet or documents
   showed. A fact reference gets the real value as ``Evidence.value``,
   whatever the agent quoted. A finding with no resolvable evidence at all is
   rejected. When web search was on and the backend reported no sources, a
   cited web page counts but cannot be confirmed: it is treated like a
   headline (step 5).
2. Numbers in the title, body, suggested action and verification statement
   are compared with the numbers the agent was shown (fact sheet and document
   excerpts) within the rounding of the written number; percent and fraction
   forms both count (``18.3%`` matches ``0.1834``). The verification's own
   threshold and horizon are the claim's terms and count too. Plain integers up
   to 10 and years are not checked. The rest are listed in
   ``Finding.unverified_numbers`` (the finding is kept and flagged).
3. A verification spec that code could not score is removed, with a note:
   unknown subject or benchmark, horizon out of range, a start date other than
   the run date, a missing comparator or threshold, a fraction threshold
   outside :data:`THRESHOLD_RANGES` (a percentage written as a whole number),
   an unknown event type, a price level for the portfolio, or ``manual``.
   A verification whose direction contradicts the finding is removed too: the
   statement must be the adverse outcome the finding warns about, so that a
   hit means the warning was right (:func:`direction_contradicts`).
4. Instrument keys that are not in the facts are removed. Hedge findings are
   stricter: an unknown instrument, or order-like or promotional wording from
   :data:`BANNED_PATTERNS` (English and Chinese), rejects the finding
   (docs/METHODOLOGY.md, section 10 "Agents and evidence").
5. A finding about the fact sheet itself (what it leaves out, hidden amounts,
   its layout) is rejected (:func:`about_the_sheet`). A finding whose only
   evidence is news headlines (or unconfirmed web pages) is capped at info and
   says "headline only" or "web page only" (:func:`headline_only`).

Findings made by rules (``agent == "rules"``) pass through untouched.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from pydantic import ValidationError

from ..config import ReviewConfig
from ..events.models import EventType
from ..findings.models import (
    PORTFOLIO_SUBJECT,
    Comparator,
    Evidence,
    EvidenceKind,
    Finding,
    FindingKind,
    Metric,
    Severity,
    VerificationSpec,
)
from ..i18n import Text, tr
from ..review.models import ReviewFacts
from .factsheet import (
    AgentDocument,
    FactIndex,
    FactSheet,
    NumberSet,
    PathError,
    extract_numbers,
    facts_data,
    format_value,
    path_key,
    prompt_attr,
)
from .roles import DraftFinding, DraftVerification, Topic

RULES_AGENT = "rules"

MESSAGES: dict[str, Text] = {
    "evidence_unresolved": {
        "en": "Evidence '{ref}' could not be found in this run's facts or documents.",
        "zh": "依据“{ref}”在本次复盘的数据或文件中找不到。",
    },
    "evidence_not_shown": {
        "en": "Evidence '{ref}' was not in the fact sheet this agent was shown (cite a line "
        "or a field of a line, not a whole section).",
        "zh": "依据“{ref}”不在这个 agent 看到的数据表中（应引用某一行或某一行中的字段，"
        "而不是整个部分）。",
    },
    "no_evidence": {
        "en": "None of the cited evidence exists in this run's facts or documents.",
        "zh": "引用的依据在本次复盘的数据或文件中都不存在。",
    },
    "about_sheet": {
        "en": "The alert is about the fact sheet (what it leaves out, hidden amounts or its "
        "layout), not about the portfolio.",
        "zh": "这条提醒说的是数据表本身（省略的内容、隐藏的金额或排版），而不是投资组合。",
    },
    "headline_only": {
        "en": "The alert rests only on news headlines, so its severity is capped at info.",
        "zh": "这条提醒只依据新闻标题，严重程度已限定为提示。",
    },
    "headline_only.marker": {
        "en": "Headline only: not confirmed by a filing or by the computed facts.",
        "zh": "仅依据新闻标题，未经公告或计算数据证实。",
    },
    "web_only": {
        "en": "The alert rests only on web pages that the LLM backend did not report as "
        "sources, so its severity is capped at info.",
        "zh": "这条提醒只依据模型后端没有报告来源的网页，严重程度已限定为提示。",
    },
    "web_only.marker": {
        "en": "Web page only: the LLM backend did not report its sources, so the app could "
        "not confirm this page.",
        "zh": "仅依据网页：模型后端没有报告来源，应用无法确认该网页。",
    },
    "unknown_instrument": {
        "en": "Instrument '{key}' is not in this run's facts and was removed.",
        "zh": "本次复盘的数据中没有标的“{key}”，已移除。",
    },
    "hedge_unknown_instrument": {
        "en": "The hedge alert names instrument '{key}', which is not in the computed "
        "suggestions or holdings.",
        "zh": "这条对冲提醒提到的标的“{key}”不在计算出的方案或持仓中。",
    },
    "banned": {
        "en": "The hedge alert uses order-like or promotional wording: {phrases}.",
        "zh": "这条对冲提醒使用了下单式或推销式措辞：{phrases}。",
    },
    "kind_changed": {
        "en": "Kind '{got}' is not one this agent writes; the alert was filed as '{kind}'.",
        "zh": "该 agent 不应写“{got}”类提醒，已归为“{kind}”。",
    },
    "spec.removed": {
        "en": "The verification check was removed: {why}",
        "zh": "已移除验证条件：{why}",
    },
    "spec.start_date": {
        "en": "its start date {got} is not the run date {want}.",
        "zh": "开始日期 {got} 不是本次复盘日期 {want}。",
    },
    "spec.horizon": {
        "en": "its horizon of {days} days is outside {low} to {high} days.",
        "zh": "期限 {days} 天不在 {low} 到 {high} 天之间。",
    },
    "spec.subject": {
        "en": "its subject '{subject}' is not a symbol in this run's facts.",
        "zh": "对象“{subject}”不是本次复盘数据中的代码。",
    },
    "spec.benchmark": {
        "en": "a relative return needs a benchmark symbol from this run's facts, other than "
        "the subject.",
        "zh": "相对收益需要本次复盘数据中的基准代码，且不能与对象相同。",
    },
    "spec.condition": {
        "en": "it needs both a comparator and a finite threshold.",
        "zh": "需要同时给出比较方向和有限的阈值。",
    },
    "spec.manual": {
        "en": "a manual check cannot be scored by code.",
        "zh": "人工判断的条件无法由代码评分。",
    },
    "spec.price_level_portfolio": {
        "en": "a price level is not defined for the whole portfolio.",
        "zh": "整个组合没有价格水平这一指标。",
    },
    "spec.event_type": {
        "en": "'{event_type}' is not a known event type.",
        "zh": "“{event_type}”不是已知的事件类型。",
    },
    "spec.threshold_range": {
        "en": "its threshold {threshold} is outside {low} to {high} for {metric} (thresholds "
        "are fractions: -0.05 means -5%).",
        "zh": "{metric} 的阈值 {threshold} 不在 {low} 到 {high} 之间"
        "（阈值用小数表示，-0.05 即 -5%）。",
    },
    "spec.statement": {
        "en": "it has no plain-words statement.",
        "zh": "缺少文字表述。",
    },
    "spec.invalid": {
        "en": "it is not a valid check ({fields}).",
        "zh": "不是有效的验证条件（{fields}）。",
    },
    "spec.direction": {
        "en": "its statement describes the benign outcome, the opposite of what the alert "
        "warns about; a hit must mean the warning was right.",
        "zh": "它描述的是有利的结果，与提醒所警示的方向相反；应验应当表示提醒是对的。",
    },
}

# Order-like, advisory or promotional wording that a hedge explanation must not
# use, English and Chinese. Case-insensitive patterns; the imperative patterns
# are case-aware so a ticker after the verb is recognized.
_SENTENCE_START = r"(?:^|[.!?;:]\s+|\n\s*(?:[-*•]|\d+[.)])?\s*)"
_BANNED_EN_CI = [
    r"\byou should\b",
    r"\byou need to\b",
    r"\byou must\b",
    r"\bwe recommend\b",
    r"\bi recommend\b",
    r"\bwe suggest (?:you|that you)\b",
    r"\bguarantee",
    r"\bsafe\b",
    r"\brisk[- ]free\b",
    r"\bwill (?:fall|rise|drop|crash|surge|go up|go down)\b",
    r"\bprotects? your (?:portfolio|account|position)",
]
_BANNED_EN_IMPERATIVE = (
    _SENTENCE_START + r"(?:[Bb]uy|BUY|[Ss]ell|SELL|[Ss]hort|SHORT|[Ww]rite|[Pp]urchase)\s+"
    r"(?:\d|(?:a|an|the|some|more|one|two|three|puts?|calls?|shares?|contracts?|protection|"
    r"options?)\b|[A-Z]{1,5}\b)"
)
_BANNED_ZH = [
    r"你应该|您应该|你需要|您需要|你必须|您必须",
    r"我们建议|我建议|建议你|建议您|强烈建议",
    r"(?:立即|马上|立刻)(?:买入|卖出|做空|卖空)",
    r"保证|稳赚|无风险|零风险",
    r"一定会(?:上涨|下跌|涨|跌)|必然(?:上涨|下跌)|将会?(?:暴跌|大跌|下跌|上涨|暴涨)",
    r"保护(?:你|您)的(?:组合|投资|账户|持仓)",
    r"(?:^|[。！？；\n]\s*)(?:请)?(?:买入|卖出|做空|卖空|沽出)",
]
BANNED_PATTERNS: tuple[re.Pattern[str], ...] = (
    *(re.compile(p, re.IGNORECASE) for p in _BANNED_EN_CI),
    re.compile(_BANNED_EN_IMPERATIVE),
    *(re.compile(p) for p in _BANNED_ZH),
)

_TICKER = re.compile(r"^[A-Z][A-Z0-9.\-^=]{0,11}$")
_SYMBOL_FIELDS = frozenset(
    {
        "symbol",
        "market_symbol",
        "benchmark",
        "proxy",
        "sector_etf",
        "anchor",
        "underlying",
        "underlying_symbol",
        "factor",
        "instrument",
        "hedge_symbol",
    }
)
_SYMBOL_LIST_FIELDS = frozenset({"symbols", "members", "tickers", "not_covered"})
_INSTRUMENT_KEY_FIELDS = frozenset({"key", "instrument_key", "occ_symbol"})


# Plausible thresholds of the fraction metrics. A value outside is almost
# always a percentage written as a whole number (-5 for -5%), which code would
# score as a 500% move.
THRESHOLD_RANGES: dict[Metric, tuple[float, float]] = {
    Metric.TOTAL_RETURN: (-1.0, 1.0),
    Metric.RELATIVE_RETURN: (-1.0, 1.0),
    Metric.MAX_DRAWDOWN: (-1.0, 0.0),
    Metric.REALIZED_VOL: (0.0, 3.0),
}


@dataclass(frozen=True)
class ValidationParams:
    """Accepted verification horizons (calendar days); judgment calls."""

    min_horizon_days: int = 1
    max_horizon_days: int = 365


def _walk(node: Any, key: str | None, visit: Any) -> None:
    visit(key, node)
    if isinstance(node, Mapping):
        for k, v in node.items():
            _walk(v, str(k), visit)
    elif isinstance(node, list):
        for v in node:
            _walk(v, key, visit)


def known_symbols(data: Mapping[str, Any]) -> set[str]:
    """Ticker-like values of symbol fields anywhere in the facts."""
    out: set[str] = set()

    def visit(key: str | None, node: Any) -> None:
        if key in _SYMBOL_FIELDS and isinstance(node, str) and _TICKER.match(node.upper()):
            out.add(node.upper())
        if key in _SYMBOL_LIST_FIELDS and isinstance(node, list):
            out.update(s.upper() for s in node if isinstance(s, str) and _TICKER.match(s.upper()))

    _walk(data, None, visit)
    return out


def known_instrument_keys(data: Mapping[str, Any]) -> set[str]:
    """Instrument keys of holdings, changes, option lines, scenario lines and
    hedge suggestions, plus every known symbol."""
    out = known_symbols(data)
    portfolio = data.get("portfolio") or {}
    for bucket in ("positions", "changes"):
        out.update(str(p["key"]) for p in portfolio.get(bucket) or [] if p.get("key"))

    def visit(key: str | None, node: Any) -> None:
        if key in _INSTRUMENT_KEY_FIELDS and isinstance(node, str) and node:
            out.add(node)

    for section in ("exposure", "scenarios", "hedging"):
        value = data.get(section)
        if value:
            _walk(value, None, visit)
    return out


@dataclass(frozen=True)
class _Events:
    titles: dict[str, str]  # id -> title
    types: dict[str, str]  # id -> event type
    urls: set[str]  # event and exhibit URLs
    news_urls: set[str]  # URLs of news events


def _event_index(data: Mapping[str, Any]) -> _Events:
    """Event ids with their titles and types, and the URLs of events."""
    ids: dict[str, str] = {}
    types: dict[str, str] = {}
    urls: set[str] = set()
    news_urls: set[str] = set()
    events = data.get("events") or {}
    for bucket in ("upcoming", "recent", "next_dates"):
        for event in events.get(bucket) or []:
            if event.get("id"):
                ids[str(event["id"])] = str(event.get("title") or "")
                types[str(event["id"])] = str(event.get("type") or "")
            if event.get("url"):
                urls.add(str(event["url"]))
                if event.get("type") == EventType.NEWS.value:
                    news_urls.add(str(event["url"]))
            exhibit = (event.get("payload") or {}).get("exhibit")
            if isinstance(exhibit, dict) and exhibit.get("url"):
                urls.add(str(exhibit["url"]))
    return _Events(ids, types, urls, news_urls)


def fetched_document_urls(facts: ReviewFacts | Mapping[str, Any]) -> frozenset[str]:
    """The URLs of the documents the app itself fetched for a run (its event
    and exhibit URLs), as stored and as written in the prompt. A cited web
    page the LLM backend found is not one of them."""
    urls = _event_index(facts_data(facts)).urls
    return frozenset(u for url in urls for u in (url, prompt_attr(url)))


@dataclass
class ValidationContext:
    """Everything the validator checks one agent's findings against."""

    index: FactIndex
    numbers: NumberSet  # what the agent was shown
    as_of: date
    events: dict[str, str]  # event id -> title
    document_urls: frozenset[str]
    symbols: frozenset[str]
    instrument_keys: frozenset[str]
    lang: str = "en"
    params: ValidationParams = field(default_factory=ValidationParams)
    event_types: dict[str, str] = field(default_factory=dict)  # event id -> type
    news_urls: frozenset[str] = frozenset()  # URLs of news events
    short_symbols: frozenset[str] = frozenset()  # symbols held net short in shares
    # Paths the agent may cite (its fact sheet's lines and record fields, as
    # ``path_key`` tuples); None = every path of the facts (no sheet given).
    shown_paths: frozenset[tuple[str, ...]] | None = None
    # Web search was on and the LLM backend reported no source URLs: a cited web
    # page counts as evidence that cannot be confirmed (capped like a headline).
    unconfirmed_web: bool = False

    @classmethod
    def build(
        cls,
        facts: ReviewFacts | Mapping[str, Any],
        *,
        sheet: FactSheet | None = None,
        documents: Sequence[AgentDocument] = (),
        document_numbers: NumberSet | None = None,
        review: ReviewConfig | None = None,
        lang: str | None = None,
        params: ValidationParams | None = None,
    ) -> ValidationContext:
        """``sheet`` is the fact sheet the agent saw; without one, every number
        and every path in the facts counts as shown. With one, only the sheet's
        lines (and fields of its one-line records) are citable fact evidence,
        and only the events it or a document showed are citable event ids.
        ``document_numbers`` are the numbers in the document text the agent saw."""
        data = facts_data(facts, review)
        if sheet is not None:
            numbers = NumberSet()
            numbers.merge(sheet.numbers)
        else:
            numbers = _all_numbers(data)
        if document_numbers is not None:
            numbers.merge(document_numbers)
        events = _event_index(data)
        titles = events.titles
        if sheet is not None:
            seen = sheet.event_ids() | {d.event_id for d in documents if d.event_id}
            titles = {k: v for k, v in titles.items() if k in seen}
        return cls(
            index=FactIndex(data),
            numbers=numbers,
            as_of=date.fromisoformat(str(data["as_of"])),
            events=titles,
            shown_paths=sheet.shown if sheet is not None else None,
            # A URL is citable as stored and as written in the prompt.
            document_urls=frozenset(
                u
                for url in {d.url for d in documents} | events.urls
                for u in (url, prompt_attr(url))
            ),
            event_types=events.types,
            news_urls=frozenset(u for url in events.news_urls for u in (url, prompt_attr(url))),
            short_symbols=frozenset(_short_symbols(data)),
            symbols=frozenset(known_symbols(data)),
            instrument_keys=frozenset(known_instrument_keys(data)),
            lang=lang or str(data.get("language") or "en"),
            params=params or ValidationParams(),
        )

    def tr(self, message: str, /, **params: object) -> str:
        return tr(MESSAGES[message], self.lang, **params)


def _all_numbers(data: Any) -> NumberSet:
    numbers = NumberSet()
    found: list[float] = []

    def visit(_key: str | None, node: Any) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, int | float):
            if math.isfinite(float(node)):
                found.append(float(node))
        elif isinstance(node, str):
            numbers.add_text(node)

    _walk(data, None, visit)
    numbers.extend(found)
    return numbers


@dataclass
class ValidationOutcome:
    finding: Finding | None  # None = rejected
    problems: list[str] = field(default_factory=list)  # user-facing notes, run language
    rejected: str | None = None  # why the finding was rejected

    @property
    def accepted(self) -> bool:
        return self.finding is not None


# -- pieces ----------------------------------------------------------------------------


def resolve_evidence(evidence: Sequence[Evidence], ctx: ValidationContext) -> list[Evidence]:
    """Mark each reference resolved or not; facts get their real value."""
    out: list[Evidence] = []
    for ev in evidence:
        ref = ev.ref.strip()
        if ev.kind is EvidenceKind.FACT:
            hit = ctx.index.resolve(ref)
            found = hit.found and shown_to_agent(ref, ctx)
            out.append(
                ev.model_copy(
                    update={
                        "ref": ref,
                        "resolved": found,
                        "value": hit.display if found else None,
                    }
                )
            )
        elif ev.kind is EvidenceKind.EVENT:
            title = ctx.events.get(ref)
            out.append(
                ev.model_copy(update={"ref": ref, "resolved": title is not None, "value": title})
            )
        else:
            found = ref in ctx.document_urls or (ctx.unconfirmed_web and bool(_WEB_URL.match(ref)))
            out.append(ev.model_copy(update={"ref": ref, "resolved": found}))
    return out


_WEB_URL = re.compile(r"^https?://[^\s/]+\.[^\s/]+(?:/\S*)?$", re.IGNORECASE)


def unconfirmed_web_page(ev: Evidence, ctx: ValidationContext) -> bool:
    """True for a cited web page the backend did not report as a source."""
    return (
        ev.kind is EvidenceKind.DOCUMENT and ev.resolved and ev.ref.strip() not in ctx.document_urls
    )


def shown_to_agent(ref: str, ctx: ValidationContext) -> bool:
    """True when the fact path ``ref`` was on the agent's sheet (always true
    when the context has no sheet)."""
    if ctx.shown_paths is None:
        return True
    try:
        return path_key(ref) in ctx.shown_paths
    except PathError:
        return False


def unverified_numbers(
    texts: Iterable[str | None],
    known: ValidationContext | NumberSet,
    allowed: Iterable[float] = (),
) -> list[str]:
    """Numbers written in ``texts`` that are neither among the numbers the
    agent was shown (``known``, or the context's) nor in ``allowed``, as
    written, without repeats."""
    numbers = known.numbers if isinstance(known, ValidationContext) else known
    extra = NumberSet(allowed)
    out: list[str] = []
    for text in texts:
        if not text:
            continue
        for token in extract_numbers(text):
            if token.exempt or numbers.matches(token) or extra.matches(token):
                continue
            if token.text not in out:
                out.append(token.text)
    return out


def banned_phrases(text: str) -> list[str]:
    """Order-like or promotional phrases found in ``text`` (both languages)."""
    found: list[str] = []
    for pattern in BANNED_PATTERNS:
        for m in pattern.finditer(text):
            phrase = m.group(0).strip(" \n.!?;:-*•。！？；")
            if phrase and phrase not in found:
                found.append(phrase)
    return found


def check_verification(
    spec: DraftVerification | VerificationSpec, ctx: ValidationContext
) -> tuple[VerificationSpec | None, str | None]:
    """The spec when code can score it, else ``(None, note)``."""

    def removed(key: str, **params: object) -> tuple[None, str]:
        return None, ctx.tr("spec.removed", why=ctx.tr(key, **params))

    raw_start = spec.start_date
    if isinstance(raw_start, str):
        try:
            start = date.fromisoformat(raw_start.strip())
        except ValueError:
            return removed("spec.start_date", got=raw_start, want=ctx.as_of.isoformat())
    else:
        start = raw_start
    if start != ctx.as_of:
        return removed("spec.start_date", got=start.isoformat(), want=ctx.as_of.isoformat())
    p = ctx.params
    if not p.min_horizon_days <= spec.horizon_days <= p.max_horizon_days:
        return removed(
            "spec.horizon", days=spec.horizon_days, low=p.min_horizon_days, high=p.max_horizon_days
        )
    metric = spec.metric
    if metric is Metric.MANUAL:
        return removed("spec.manual")
    subject = spec.subject.strip().upper()
    if subject != PORTFOLIO_SUBJECT and subject not in ctx.symbols:
        return removed("spec.subject", subject=spec.subject)
    benchmark = spec.benchmark.strip().upper() if spec.benchmark else None
    if metric is Metric.RELATIVE_RETURN and (
        not benchmark
        or benchmark == subject
        or (benchmark != PORTFOLIO_SUBJECT and benchmark not in ctx.symbols)
    ):
        return removed("spec.benchmark")
    if metric is not Metric.RELATIVE_RETURN:
        benchmark = None
    if metric is Metric.PRICE_LEVEL and subject == PORTFOLIO_SUBJECT:
        return removed("spec.price_level_portfolio")
    comparator, threshold = spec.comparator, spec.threshold
    has_threshold = threshold is not None and math.isfinite(threshold)
    if metric is Metric.EVENT_OCCURRED:
        if (comparator is None) != (threshold is None) or (
            threshold is not None and not has_threshold
        ):
            return removed("spec.condition")
        raw_type = (spec.event_type or "").strip()
        try:
            EventType(raw_type.split(":", 1)[0])
        except ValueError:
            return removed("spec.event_type", event_type=raw_type)
    elif comparator is None or not has_threshold:
        return removed("spec.condition")
    bounds = THRESHOLD_RANGES.get(metric)
    if bounds is not None and threshold is not None and not bounds[0] <= threshold <= bounds[1]:
        return removed(
            "spec.threshold_range",
            threshold=format_value(threshold),
            low=format_value(bounds[0]),
            high=format_value(bounds[1]),
            metric=metric.value,
        )
    if not spec.statement.strip():
        return removed("spec.statement")
    try:
        checked = VerificationSpec(
            metric=metric,
            subject=subject,
            benchmark=benchmark,
            comparator=comparator,
            threshold=threshold,
            horizon_days=spec.horizon_days,
            start_date=start,
            event_type=(spec.event_type.strip() if spec.event_type else None)
            if metric is Metric.EVENT_OCCURRED
            else None,
            statement=spec.statement.strip(),
        )
    except ValidationError as exc:
        fields = ", ".join(sorted({str(e["loc"][0]) for e in exc.errors() if e["loc"]}))
        return removed("spec.invalid", fields=fields or "?")
    return checked, None


# -- direction of a verification ------------------------------------------------------
#
# A verification states the adverse outcome a finding warns about, so that a
# hit means the warning was right. For a warning (watch and above) about risk,
# stress, exposure, an event or a thesis, code can tell when the spec points
# the benign way: the comparator runs against the adverse direction of the
# metric, or the statement says the loss "stays under" a level.

WARNING_KINDS: frozenset[FindingKind] = frozenset(
    {
        FindingKind.RISK,
        FindingKind.STRESS,
        FindingKind.EXPOSURE,
        FindingKind.EVENT,
        FindingKind.THESIS,
    }
)
_LOWER = frozenset({Comparator.LT, Comparator.LE})
_HIGHER = frozenset({Comparator.GT, Comparator.GE})
_LOSS_EN = r"(?:loss|losses|drawdown|decline|drop|fall|downside|underperform\w*)"
_LOSS_ZH = r"(?:回撤|跌幅|亏损|下跌|损失|跑输)"
_BENIGN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:stays?|remains?|kept|holds?|staying|remaining)\s+(?:under|below|within|less than|"
        r"smaller than|at most|no (?:more|larger|bigger) than)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b{_LOSS_EN}\w*\s+(?:of\s+)?(?:is\s+|will be\s+)?(?:less|smaller|lower|"
        rf"no (?:more|larger|bigger)|under|below|within|at most)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:less|smaller|lower|no (?:more|larger|bigger))\s+than\s+[^.;]{{0,24}}{_LOSS_EN}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:does not|doesn't|will not|won't|not)\s+(?:fall|drop|decline|lose|exceed|"
        r"underperform)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_LOSS_ZH}[^。；，,]{{0,10}}(?:不超过|不会超过|小于|低于|少于|控制在|保持在|维持在)"
    ),
    re.compile(rf"(?:不超过|小于|低于|少于)[^。；，,]{{0,10}}{_LOSS_ZH}"),
    re.compile(r"不会(?:下跌|跌破|亏损|跑输)|(?:保持|维持)在[^。；]{0,10}(?:之上|以上)"),
)


def _short_symbols(data: Mapping[str, Any]) -> set[str]:
    """Symbols the account is net short in shares (options are not counted:
    a short put has a negative value but long exposure)."""
    net: dict[str, float] = {}
    for row in (data.get("portfolio") or {}).get("positions") or []:
        if row.get("is_option") or not isinstance(row.get("weight"), int | float):
            continue
        symbol = str(row.get("symbol") or "").upper()
        net[symbol] = net.get(symbol, 0.0) + float(row["weight"])
    return {s for s, w in net.items() if w < 0}


def direction_contradicts(
    finding: Finding, spec: VerificationSpec, short_symbols: Iterable[str] = ()
) -> bool:
    """True when ``spec`` states the benign outcome of what ``finding`` warns about."""
    if finding.kind not in WARNING_KINDS or finding.severity is Severity.INFO:
        return False
    if any(p.search(spec.statement) for p in _BENIGN_PATTERNS):
        return True
    comparator = spec.comparator
    if comparator is None or spec.metric in (Metric.EVENT_OCCURRED, Metric.MANUAL):
        return False
    if spec.metric is Metric.REALIZED_VOL:
        return comparator in _LOWER  # more volatility is the risk
    if spec.metric is Metric.MAX_DRAWDOWN:
        return comparator in _HIGHER  # a deeper (more negative) drawdown is the risk
    short = spec.subject.upper() in {s.upper() for s in short_symbols}
    adverse_down = not short or spec.metric is Metric.RELATIVE_RETURN
    return comparator in (_HIGHER if adverse_down else _LOWER)


# -- findings about the sheet, and findings that rest on headlines --------------------

# Wording that only a finding about the sheet itself uses.
_SHEET_WORDS = re.compile(
    r"\bfact[- ]?sheet\b|\b(?:this|the) sheet\b|\[amount hidden\]|"
    r"\bhidden (?:amounts?|values?|figures?|dates?|quantit\w*)\b|"
    r"\bredacted (?:amounts?|values?|figures?|data|fields?)\b|"
    r"\btruncated (?:sheet|data|list|facts)\b|"
    r"\bprivacy (?:setting|switch|mask\w*|redaction|filter)s?\b|"
    r"\b(?:masked|redacted|hidden) by (?:the |your )?privacy\b|"
    r"事实表|数据表|截断|脱敏|遮蔽|被隐藏|已隐藏|隐藏的金额",
    re.IGNORECASE,
)
# What a data-quality finding's body says when it is about the sheet.
_SHEET_BODY_WORDS = re.compile(
    rf"{_SHEET_WORDS.pattern}|\btruncat\w*|\bredact\w*|\bmask(?:ed|ing)\b",
    re.IGNORECASE,
)
# Omission words that are also ordinary corporate and news wording ("omitted
# its dividend", "privacy fine", "left out of the index"): they mark a finding
# about the sheet only when it is filed as a data-quality issue.
_OMISSION_WORDS = re.compile(
    r"\btruncat\w*|\bnot shown\b|\bleft out\b|\bomitted\b|\bprivacy\b|\bredact\w*|"
    r"\bmask(?:ed|ing)\b|\bhidden\b|未显示|被省略|省略了|隐私|隐藏",
    re.IGNORECASE,
)
_HEADLINE_MARKERS = re.compile(r"headline only|headline-only|仅依据新闻标题|仅有新闻标题", re.I)
_WEB_MARKERS = re.compile(r"web page only|仅依据网页", re.I)
_EVENT_PATH = re.compile(r"^events\.(?:recent|upcoming|next_dates)\[((?:\\.|[^\]])*)\]")


def about_the_sheet(title: str, body: str = "", *, data_quality: bool = False) -> bool:
    """True for a finding about the fact sheet itself rather than the portfolio:
    its title uses sheet wording (:data:`_SHEET_WORDS`); or its title has an
    omission word and its body sheet wording; or it is filed as a data-quality
    issue and its title has an omission word or its body talks about the sheet."""
    if _SHEET_WORDS.search(title):
        return True
    if _OMISSION_WORDS.search(title) and _SHEET_WORDS.search(body):
        return True
    if data_quality:
        return bool(_OMISSION_WORDS.search(title) or _SHEET_BODY_WORDS.search(body))
    return False


def headline_only(evidence: Sequence[Evidence], ctx: ValidationContext) -> bool:
    """True when every resolved piece of evidence is a news headline or a web
    page the app could not confirm (:func:`unconfirmed_web_page`)."""
    resolved = [e for e in evidence if e.resolved]
    if not resolved:
        return False
    for ev in resolved:
        if unconfirmed_web_page(ev, ctx):
            continue
        if ev.kind is EvidenceKind.EVENT:
            event_type = ctx.event_types.get(ev.ref)
        elif ev.kind is EvidenceKind.FACT:
            m = _EVENT_PATH.match(ev.ref)
            event_type = ctx.event_types.get(m.group(1).replace("\\", "")) if m else None
        else:
            event_type = EventType.NEWS.value if ev.ref in ctx.news_urls else None
        if event_type != EventType.NEWS.value:
            return False
    return True


# -- whole findings --------------------------------------------------------------------


def validate_finding(
    finding: Finding,
    ctx: ValidationContext,
    *,
    extra_texts: Sequence[str] = (),
    data_quality: bool = False,
) -> ValidationOutcome:
    """Check one finding. Rule findings are returned unchanged. ``extra_texts``
    are other texts of the same author checked with the hedge wording rules
    (the statement of a verification that was removed). ``data_quality`` is
    true when the draft was filed under the data-quality topic."""
    if finding.agent == RULES_AGENT:
        return ValidationOutcome(finding)
    problems: list[str] = []
    if about_the_sheet(finding.title, finding.body, data_quality=data_quality):
        reason = ctx.tr("about_sheet")
        return ValidationOutcome(None, [reason], reason)

    evidence = resolve_evidence(finding.evidence, ctx)
    for ev in evidence:
        if ev.resolved:
            continue
        if ev.kind is EvidenceKind.FACT and ctx.index.exists(ev.ref):
            problems.append(ctx.tr("evidence_not_shown", ref=ev.ref))
        else:
            problems.append(ctx.tr("evidence_unresolved", ref=ev.ref))
    if not any(ev.resolved for ev in evidence):
        reason = ctx.tr("no_evidence")
        return ValidationOutcome(None, [*problems, reason], reason)

    is_hedge = finding.kind is FindingKind.HEDGE
    keys: list[str] = []
    for key in finding.instrument_keys:
        k = key.strip()
        if k in ctx.instrument_keys or k.upper() in ctx.instrument_keys:
            keys.append(k if k in ctx.instrument_keys else k.upper())
        elif is_hedge:
            reason = ctx.tr("hedge_unknown_instrument", key=k)
            return ValidationOutcome(None, [*problems, reason], reason)
        else:
            problems.append(ctx.tr("unknown_instrument", key=k))

    if is_hedge:
        statement = finding.verification.statement if finding.verification else None
        texts = (finding.title, finding.body, finding.suggested_action, statement, *extra_texts)
        phrases = banned_phrases("\n".join(t for t in texts if t))
        if phrases:
            reason = ctx.tr("banned", phrases=", ".join(f"'{p}'" for p in phrases))
            return ValidationOutcome(None, [*problems, reason], reason)

    spec = finding.verification
    allowed: list[float] = []
    if spec is not None:
        spec, note = check_verification(spec, ctx)
        if note:
            problems.append(note)
    if spec is not None and direction_contradicts(finding, spec, ctx.short_symbols):
        problems.append(ctx.tr("spec.removed", why=ctx.tr("spec.direction")))
        spec = None

    severity, body = finding.severity, finding.body
    if headline_only(evidence, ctx):
        web = any(unconfirmed_web_page(ev, ctx) for ev in evidence)
        if severity is not Severity.INFO:
            problems.append(ctx.tr("web_only" if web else "headline_only"))
            severity = Severity.INFO
        if web:
            if not _WEB_MARKERS.search(f"{finding.title} {body}"):
                body = f"{body.rstrip()} {ctx.tr('web_only.marker')}".strip()
        elif not _HEADLINE_MARKERS.search(f"{finding.title} {body}"):
            body = f"{body.rstrip()} {ctx.tr('headline_only.marker')}".strip()
    if finding.verification is not None:
        allowed.append(float(finding.verification.horizon_days))
        if finding.verification.threshold is not None:
            allowed.append(finding.verification.threshold)
    numbers = unverified_numbers(
        [
            finding.title,
            finding.body,
            finding.suggested_action,
            finding.verification.statement if finding.verification else None,
        ],
        ctx,
        allowed,
    )
    updated = finding.model_copy(
        update={
            "severity": severity,
            "body": body,
            "evidence": evidence,
            "instrument_keys": list(dict.fromkeys(keys)),
            "verification": spec,
            "confidence": finding.confidence if spec is not None else None,
            "unverified_numbers": numbers,
        }
    )
    return ValidationOutcome(updated, problems)


def validate_draft(
    draft: DraftFinding,
    ctx: ValidationContext,
    *,
    finding_id: str,
    run_id: str,
    created_at: datetime,
    agent: str,
    backend: str | None,
    allowed_kinds: Sequence[FindingKind] = (),
    dedupe_key: str | None = None,
) -> ValidationOutcome:
    """Turn an agent's draft into a checked ``Finding`` (or a rejection)."""
    problems: list[str] = []
    kind = draft.kind
    if allowed_kinds and kind not in allowed_kinds:
        problems.append(ctx.tr("kind_changed", got=kind.value, kind=allowed_kinds[0].value))
        kind = allowed_kinds[0]
    spec: VerificationSpec | None = None
    if draft.verification is not None:
        spec, note = check_verification(draft.verification, ctx)
        if note:
            problems.append(note)
    finding = Finding(
        id=finding_id,
        run_id=run_id,
        created_at=created_at,
        agent=agent,
        kind=kind,
        severity=draft.severity,
        title=draft.title.strip(),
        body=draft.body.strip(),
        instrument_keys=list(draft.instrument_keys),
        evidence=[Evidence(kind=e.kind, ref=e.ref, label=e.label) for e in draft.evidence],
        suggested_action=(draft.suggested_action or "").strip() or None,
        verification=spec,
        confidence=draft.confidence,
        dedupe_key=dedupe_key,
        backend=backend,
    )
    removed_statement = (
        [draft.verification.statement] if draft.verification is not None and spec is None else []
    )
    outcome = validate_finding(
        finding,
        ctx,
        extra_texts=removed_statement,
        data_quality=draft.topic is Topic.DATA_QUALITY,
    )
    # Numbers in a removed verification's statement are still the agent's text.
    if outcome.finding is not None and draft.verification is not None and spec is None:
        extra = unverified_numbers(
            [draft.verification.statement],
            ctx,
            [float(draft.verification.horizon_days)]
            + ([draft.verification.threshold] if draft.verification.threshold is not None else []),
        )
        merged = list(dict.fromkeys([*outcome.finding.unverified_numbers, *extra]))
        outcome.finding = outcome.finding.model_copy(
            update={"unverified_numbers": merged, "confidence": None}
        )
    outcome.problems = [*problems, *outcome.problems]
    return outcome


__all__ = [
    "BANNED_PATTERNS",
    "MESSAGES",
    "RULES_AGENT",
    "THRESHOLD_RANGES",
    "WARNING_KINDS",
    "about_the_sheet",
    "ValidationContext",
    "ValidationOutcome",
    "ValidationParams",
    "banned_phrases",
    "check_verification",
    "direction_contradicts",
    "fetched_document_urls",
    "headline_only",
    "known_instrument_keys",
    "known_symbols",
    "resolve_evidence",
    "shown_to_agent",
    "unconfirmed_web_page",
    "unverified_numbers",
    "validate_draft",
    "validate_finding",
]
