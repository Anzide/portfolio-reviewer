"""Rendering helpers for templates: Markdown and number / date formatting.

Markdown. Text written by agents or by the user is rendered with
markdown-it-py in CommonMark mode with raw HTML disabled (``<script>`` comes
out as text), images disabled (nothing is fetched from elsewhere) and every
link marked ``rel="noopener noreferrer"``. markdown-it already refuses
``javascript:``, ``vbscript:`` and ``data:`` link targets. In text an agent
wrote, a link stays clickable only when it is one of the alert's document
evidence URLs that is a document the app itself fetched (``evidence_url``);
any other link is shown as plain text with its address.

Formatting. Every helper takes ``lang`` and returns ``MISSING`` (an em dash)
for ``None``, NaN and infinity, so a template never shows "nan" and never
guesses a value.

Account numbers. ``redact_accounts`` replaces broker account numbers in a
finished page: the ids the app knows (stored snapshots, settings) and anything
shaped like an IBKR account id (U1234567, DU1234567, F1234567, ...), so a
broker message quoted in an error never shows the number.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping
from datetime import date, datetime, tzinfo
from decimal import ROUND_HALF_UP, Decimal
from typing import Any
from urllib.parse import urlsplit

from markdown_it import MarkdownIt
from markupsafe import Markup, escape

from ..agents.factsheet import PathError, is_hidden_key, is_quantity_key, parse_path
from ..agents.validate import MESSAGES as VALIDATE_MESSAGES
from ..agents.validate import ValidationContext, unconfirmed_web_page

log = logging.getLogger(__name__)

MISSING = "—"  # em dash

_EN_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")  # fmt: skip


def _make_markdown() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": False, "linkify": False, "typographer": False})
    md.enable(["table", "strikethrough"])
    md.disable("image")

    def link_open(self, tokens, idx, options, env):  # type: ignore[no-untyped-def]
        allowed = env.get("allowed_links")
        href = tokens[idx].attrGet("href") or ""
        if allowed is not None and href not in allowed:
            # Shown as plain text: the link text, then the address, not clickable.
            env["unlinked"] = (href, idx)
            return '<span class="unlinked">'
        tokens[idx].attrSet("rel", "noopener noreferrer")
        return self.renderToken(tokens, idx, options, env)

    def link_close(self, tokens, idx, options, env):  # type: ignore[no-untyped-def]
        unlinked = env.pop("unlinked", None)
        if unlinked is None:
            return self.renderToken(tokens, idx, options, env)
        # CommonMark links cannot nest, so the last opened link is this one.
        href, start = unlinked
        text = "".join(t.content for t in tokens[start + 1 : idx]).strip()
        if text == href or md.normalizeLink(text) == href:
            return "</span>"  # an autolink: the text is the address already
        return f'</span> <span class="muted">({escape(href)})</span>'

    md.add_render_rule("link_open", link_open)
    md.add_render_rule("link_close", link_close)
    return md


_MD = _make_markdown()


def link_key(url: str) -> str:
    """``url`` as markdown-it writes it into ``href`` (percent-encoded), so a
    URL from evidence compares equal to the same URL written in Markdown."""
    return _MD.normalizeLink(url.strip())


def markdown(text: str | None, links: Iterable[str] | None = None) -> Markup:
    """Markdown -> safe HTML. ``None`` or blank -> empty markup.

    ``links``: the URLs that may stay clickable. ``None`` keeps every link
    (text the user wrote); for text an agent wrote, pass ``evidence_links``:
    any other link is shown as plain text with its address, so a model cannot
    plant a clickable link of its own."""
    if not text or not text.strip():
        return Markup("")
    env: dict[str, Any] = {}
    if links is not None:
        env["allowed_links"] = frozenset(link_key(u) for u in links if safe_url(u))
    return Markup(_MD.render(text, env))  # noqa: S704 - markdown-it escapes; raw HTML is disabled


def _web_only_markers() -> tuple[str, ...]:
    """The validator's "web page only" marker in both languages, and its
    leading phrase (an agent may have written the phrase itself)."""
    out: list[str] = []
    for text in VALIDATE_MESSAGES["web_only.marker"].values():
        out.append(text.strip().lower())
        out.append(re.split(r"[:：]", text, maxsplit=1)[0].strip().lower())
    return tuple(dict.fromkeys(out))


_WEB_ONLY_MARKERS = _web_only_markers()


def unconfirmed_pages(
    findings: Iterable[Any], facts: Mapping[str, Any] | None
) -> dict[str, frozenset[str]]:
    """Finding id -> the cited web pages the app could not confirm.

    The validator caps an alert that rests only on such pages (and headlines)
    at info and ends its body with the "web page only" marker. For those
    alerts, a resolved document citation that is not a document of the run
    (an event URL or exhibit in ``facts``) is such a page
    (``agents.validate.unconfirmed_web_page``). Alerts without the marker are
    left alone: the pages the backend reported as sources are not stored, so
    a confirmed page could not be told from an unconfirmed one."""
    if facts is None:
        return {}
    marked = [
        f for f in findings
        if any(m in f"{f.title} {f.body}".lower() for m in _WEB_ONLY_MARKERS)
    ]  # fmt: skip
    if not marked:
        return {}
    try:
        ctx = ValidationContext.build(facts)
    except (KeyError, TypeError, ValueError) as exc:
        log.warning("cited web pages not labelled: the run's facts cannot be read (%s)", exc)
        return {}
    out: dict[str, frozenset[str]] = {}
    for f in marked:
        pages = frozenset(ev.ref for ev in f.evidence if unconfirmed_web_page(ev, ctx))
        if pages:
            out[f.id] = pages
    return out


def evidence_url(ev: Any, fetched: frozenset[str]) -> str | None:
    """The link target of one piece of document evidence, or ``None``.

    A URL a model wrote is a link only when the validator did not reject it
    (``resolved`` is not false) and it is a document the app itself fetched
    for the run: ``fetched``, from ``agents.validate.fetched_document_urls``.
    A web page the LLM backend found, confirmed or not, is never one; the
    page shows its address as plain text."""
    if getattr(ev.kind, "value", ev.kind) != "document" or ev.resolved is False:
        return None
    ref = ev.ref.strip()
    return safe_url(ref) if ref in fetched else None


def evidence_links(
    findings: Iterable[Any], fetched: Callable[[str], frozenset[str]]
) -> frozenset[str]:
    """The URLs of ``findings``' document evidence that are links
    (``evidence_url``): the only links agent text may keep. ``fetched`` maps
    a run id to the documents the app fetched for that run."""
    out: set[str] = set()
    for finding in findings:
        urls = fetched(finding.run_id)
        for ev in getattr(finding, "evidence", None) or []:
            url = evidence_url(ev, urls)
            if url is not None:
                out.add(url)
    return frozenset(out)


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def fmt_number(value: Any, digits: int = 2, lang: str = "en", *, signed: bool = False) -> str:
    """1234.5 -> '1,234.50'. Same grouping in both languages; halves round up."""
    number = _finite(value)
    if number is None:
        return MISSING
    sign = "+" if signed and number > 0 else ""
    # Half-up from the shortest decimal form, as people round by hand (2.675 -> 2.68).
    rounded = Decimal(repr(number)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)
    text = f"{rounded:,.{digits}f}"
    if text.lstrip("-").strip("0.,") == "":  # never show "-0.00"
        text = text.lstrip("-")
        sign = ""
    return sign + text


def fmt_percent(value: Any, digits: int = 1, lang: str = "en", *, signed: bool = False) -> str:
    """A fraction as a percentage: 0.1834 -> '18.3%'; signed -> '+18.3%'."""
    number = _finite(value)
    if number is None:
        return MISSING
    return fmt_number(number * 100, digits, lang, signed=signed) + "%"


def fmt_money(
    value: Any, currency: str = "USD", digits: int = 0, lang: str = "en", *, signed: bool = False
) -> str:
    """-1234.5 -> '-$1,235' for USD, '-1,235 EUR' for other currencies."""
    number = _finite(value)
    if number is None:
        return MISSING
    body = fmt_number(abs(number), digits, lang)
    sign = "-" if number < 0 and body.strip("0.,") else ("+" if signed and number > 0 else "")
    code = (currency or "USD").upper()
    return f"{sign}${body}" if code == "USD" else f"{sign}{body} {code}"


# Leaf field names whose numbers are fractions shown as percentages (weights,
# shares of the account or of risk, thresholds stored as fractions).
_PERCENT_WORDS = frozenset(
    {"share", "weight", "fraction", "pct", "drawdown", "cushion", "watch", "warning", "critical"}
)
_NOT_PERCENT_WORDS = frozenset({"correlation", "beta", "ratio", "count", "days"})
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RAW_KEY = re.compile(r"^[a-z][a-z0-9_]*$")


def fact_leaf(ref: str) -> tuple[str, str] | None:
    """``(section, leaf field name)`` of a fact path such as
    ``portfolio.positions[GOOG].weight``; None when the path cannot be read."""
    try:
        tokens = parse_path(ref.strip())
    except PathError:
        return None
    names = [token for token, bracketed in tokens if not bracketed]
    if not names:
        return None
    return names[0], names[-1]


def fmt_fact(ref: str, text: str | None, currency: str = "USD", lang: str = "en") -> str:
    """A fact value as the fact sheet writes it (``"0.187084"``, ``"39020"``,
    ``"2026-11-30"``) formatted by the kind of field: a percentage for weights
    and shares, money in the base currency for amounts, a date for ISO dates.
    Text that is not a plain number (an agent's "24%") is returned as is."""
    if text is None:
        return MISSING
    raw = text.strip()
    if _ISO_DATE.match(raw):
        return fmt_date(raw, lang)
    try:
        number = float(raw)
    except ValueError:
        return text
    if not math.isfinite(number):
        return text
    leaf = fact_leaf(ref)
    if leaf is None:
        return fmt_number(number, 0 if number == int(number) else 4, lang)
    section, key = leaf
    words = set(key.split("_"))
    if words & _PERCENT_WORDS and not words & _NOT_PERCENT_WORDS:
        return fmt_percent(number, 1, lang)
    if is_hidden_key(key, section):
        if is_quantity_key(key, section):
            return fmt_number(number, 0 if number == int(number) else 4, lang)
        return fmt_money(number, currency, 0, lang)
    if number == int(number) and abs(number) < 1e15:
        return fmt_number(number, 0, lang)
    return fmt_number(number, 2 if abs(number) >= 1 else 3, lang)


def is_raw_key(label: str) -> bool:
    """True for a label that is an internal field name (``net_liquidation``)."""
    return bool(_RAW_KEY.match(label or ""))


def _as_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def fmt_date(value: Any, lang: str = "en", *, short: bool = False) -> str:
    """date or ISO string -> 'Dec 13, 2026' / '2026年12月13日' (``short`` drops the year)."""
    day = _as_date(value)
    if day is None:
        return MISSING
    if lang == "zh":
        return f"{day.month}月{day.day}日" if short else f"{day.year}年{day.month}月{day.day}日"
    month = _EN_MONTHS[day.month - 1]
    return f"{month} {day.day}" if short else f"{month} {day.day}, {day.year}"


def fmt_datetime(value: Any, lang: str = "en", *, tz: tzinfo | None = None) -> str:
    """An aware datetime (or ISO string) in local time: 'Dec 13, 2026 09:05'.
    ``tz`` defaults to the machine's zone; naive values are shown as they are."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return MISSING
    if not isinstance(value, datetime):
        return MISSING
    local = value.astimezone(tz) if value.tzinfo is not None else value
    return f"{fmt_date(local, lang)} {local:%H:%M}"


def safe_url(value: Any) -> str | None:
    """``value`` when it is an absolute http(s) URL, else ``None`` (never a
    ``javascript:`` or ``data:`` link from agent output)."""
    if not isinstance(value, str):
        return None
    parts = urlsplit(value.strip())
    if parts.scheme.lower() in ("http", "https") and parts.netloc:
        return value.strip()
    return None


def iso_date(value: Any) -> str:
    """Machine-readable date for ``<time datetime=...>``; empty when unknown."""
    day = _as_date(value)
    return day.isoformat() if day else ""


# IBKR account ids: individual U, paper DU, advisor F / DF, institution I, then digits.
IBKR_ACCOUNT_RE = re.compile(r"(?<![A-Za-z0-9])(?:DU|DF|U|F|I)\d{5,9}(?![A-Za-z0-9])")


def looks_like_account_number(value: str) -> bool:
    """The rule the engine uses to scrub facts: at least 5 characters, a digit."""
    return len(value) >= 5 and any(ch.isdigit() for ch in value)


def redact_accounts(text: str, account_ids: Iterable[str], replacement: str) -> str:
    """``text`` with every known account number and every IBKR-shaped account id
    replaced by ``replacement``."""
    for account in sorted({a for a in account_ids if a}, key=len, reverse=True):
        if account in text:
            text = text.replace(account, replacement)
    return IBKR_ACCOUNT_RE.sub(replacement, text)
