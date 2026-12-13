"""Macro calendar from official publishers only.

=================  ==========================================================  ==============
source id          what / where                                                 format
=================  ==========================================================  ==============
``macro_fed``      FOMC meetings, ``federalreserve.gov/monetarypolicy/          HTML + RSS
                   fomccalendars.htm``; unscheduled actions from the
                   monetary-policy press-release RSS
``macro_bls``      CPI, Employment Situation, PPI, JOLTS: one schedule page per  HTML table
                   release, ``bls.gov/schedule/news_release/{release}.htm``
                   (reference month, release date and time, current and next
                   year; the BLS ICS has no reference period and lags a year)
``macro_bea``      GDP (advance / second / third), Personal Income and Outlays  ICS
                   (PCE), ``bea.gov/news/schedule/ics/online-calendar-
                   subscription.ics``
``macro_treasury`` Upcoming Treasury auctions, ``treasurydirect.gov/TA_WS/       JSON
                   securities/upcoming``
=================  ==========================================================  ==============

User-Agent per host (tested 2026-12-12): bls.gov answers 403 to a browser-like
or anonymous agent and 200 to one with a contact address, so the BLS source
needs ``config.general.contact_email`` and refuses to run without it. The Fed,
BEA and TreasuryDirect accept the generic ``portfolio-reviewer`` agent.

FOMC rules from the research:

* statements post at 14:00 ET on the last day of the meeting;
* every future date is *tentative until confirmed at the meeting immediately
  preceding it*: the next meeting after one that has taken place is
  ``confirmed``, later ones ``tentative``;
* a meeting labelled e.g. "Monetary Policy Strategy Meeting" (2027 Oct 26-27)
  has no policy decision: it is emitted with ``payload["decision"] = False``,
  ``subtype = "FOMC:no_decision"``, no statement time and low severity;
* unscheduled meetings and actions appear only in the press-release RSS: an
  "FOMC statement" item on a date that is not a scheduled meeting end becomes
  an unscheduled, critical event.

Dedupe keys: ``macro:{agency}:{release_code}:{reference_period}``; FOMC
``macro:FED:FOMC:{meeting_end_date}``, minutes
``macro:FED:FOMC-MINUTES:{meeting_end_date}``, auctions
``macro:UST:AUCTION:{cusip}_{auction_date}`` (a CUSIP is reopened on several
dates). Severity comes from ``MACRO_SEVERITY``. ``is_bill_auction`` tells bill
auctions (about a dozen a fortnight, info) from coupon auctions; the event
service leaves the former out of the review unless asked for every macro event.

Failure rule: a source whose page cannot be fetched or parsed raises
``SourceError``; it never returns the rows it managed to parse before the
problem. The event service keeps the last good rows.
"""

from __future__ import annotations

import html as html_lib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from email.utils import parsedate_to_datetime
from typing import Any
from xml.etree.ElementTree import ParseError
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from defusedxml import ElementTree as SafeET

from ..config import Config
from ..i18n import Text, tr
from ..net import GENERIC_USER_AGENT, HostPolicy, Http, HttpError
from .base import EventQuery, SourceError
from .distributions import next_business_day
from .earnings import classify_time_of_day
from .models import DateStatus, Event, EventSeverity, EventType, Licence, TimeOfDay

ET = ZoneInfo("America/New_York")

FOMC_CALENDAR_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FED_RSS_URL = "https://www.federalreserve.gov/feeds/press_monetary.xml"
BLS_SCHEDULE_URL = "https://www.bls.gov/schedule/news_release/{slug}.htm"
BEA_ICS_URL = "https://www.bea.gov/news/schedule/ics/online-calendar-subscription.ics"
BEA_SCHEDULE_PAGE = "https://www.bea.gov/news/schedule"
TREASURY_UPCOMING_URL = "https://www.treasurydirect.gov/TA_WS/securities/upcoming"
TREASURY_UPCOMING_PAGE = "https://www.treasurydirect.gov/auctions/upcoming/"

FOMC_STATEMENT_TIME_ET = dtime(14, 0)
FOMC_MINUTES_LAG_DAYS = 21  # minutes post three weeks after the meeting

# Fixed severity table, keyed "{agency}:{release_code}".
MACRO_SEVERITY: dict[str, EventSeverity] = {
    "FED:FOMC": EventSeverity.HIGH,
    "FED:FOMC-UNSCHEDULED": EventSeverity.CRITICAL,
    "FED:FOMC-NO-DECISION": EventSeverity.LOW,
    "FED:FOMC-MINUTES": EventSeverity.LOW,
    "BLS:CPI": EventSeverity.HIGH,
    "BLS:EMPSIT": EventSeverity.HIGH,
    "BLS:PPI": EventSeverity.MEDIUM,
    "BLS:JOLTS": EventSeverity.LOW,
    "BEA:GDP-ADVANCE": EventSeverity.HIGH,
    "BEA:GDP-INITIAL": EventSeverity.HIGH,
    "BEA:GDP-SECOND": EventSeverity.MEDIUM,
    "BEA:GDP-UPDATED": EventSeverity.MEDIUM,
    "BEA:GDP-THIRD": EventSeverity.LOW,
    "BEA:GDP": EventSeverity.MEDIUM,
    "BEA:PCE": EventSeverity.MEDIUM,
    "UST:AUCTION-BILL": EventSeverity.INFO,
    "UST:AUCTION-FRN": EventSeverity.INFO,
    "UST:AUCTION-NOTE": EventSeverity.LOW,
    "UST:AUCTION-TIPS": EventSeverity.LOW,
    "UST:AUCTION-LONG": EventSeverity.MEDIUM,  # nominal notes and bonds of ~10 years or more
}

MESSAGES: dict[str, Text] = {
    "fomc.decision": {
        "en": "FOMC meeting and rate decision",
        "zh": "FOMC 会议及利率决议",
    },
    "fomc.decision_sep": {
        "en": "FOMC meeting and rate decision, with economic projections",
        "zh": "FOMC 会议及利率决议（含经济预测 SEP）",
    },
    "fomc.no_decision": {
        "en": "FOMC meeting without a rate decision: {label}",
        "zh": "FOMC 会议（无利率决议）：{label}",
    },
    "fomc.unscheduled": {
        "en": "Unscheduled FOMC action",
        "zh": "FOMC 非例行（临时）政策行动",
    },
    "fomc.minutes": {
        "en": "FOMC minutes of the meeting ending {date}",
        "zh": "FOMC 会议纪要（{date} 结束的会议）",
    },
    "bls.title": {"en": "{name} for {period}", "zh": "{name}：{period}"},
    "bea.gdp": {
        "en": "GDP for {period}, {vintage} estimate",
        "zh": "{period} GDP（{vintage}）",
    },
    "bea.gdp_plain": {"en": "GDP for {period}", "zh": "{period} GDP"},
    "bea.pce": {
        "en": "Personal income and outlays (PCE) for {period}",
        "zh": "个人收入与支出（PCE）：{period}",
    },
    "ust.title": {
        "en": "Treasury auction: {term} {kind}",
        "zh": "美国国债拍卖：{term} {kind}",
    },
    "ust.title_reopening": {
        "en": "Treasury auction: {term} {kind} (reopening)",
        "zh": "美国国债拍卖：{term} {kind}（增发）",
    },
    "period.month": {"en": "{month_name} {year}", "zh": "{year} 年 {month} 月"},
    "period.quarter": {"en": "Q{quarter} {year}", "zh": "{year} 年第 {quarter} 季度"},
    "error.contact": {
        "en": (
            "BLS release dates need a contact email address in Settings "
            "(general.contact_email): bls.gov refuses requests that do not identify a contact"
        ),
        "zh": (
            "读取 BLS 发布日期需要先在设置中填写联系邮箱（general.contact_email）："
            "bls.gov 会拒绝不带联系方式的请求"
        ),
    },
    "error.fetch": {
        "en": "{publisher} could not be read: {reason}",
        "zh": "无法读取 {publisher}：{reason}",
    },
    "error.parse": {
        "en": "{publisher} changed its format and could not be parsed: {reason}",
        "zh": "{publisher} 的页面格式有变化，无法解析：{reason}",
    },
}

_VINTAGE_TEXT: dict[str, Text] = {
    "advance": {"en": "advance", "zh": "初值（advance）"},
    "initial": {"en": "initial", "zh": "初步估算（initial）"},
    "second": {"en": "second", "zh": "第二次估算（second）"},
    "updated": {"en": "updated", "zh": "更新估算（updated）"},
    "third": {"en": "third", "zh": "第三次估算（third）"},
}

_MONTHS = {
    name: index
    for index, name in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
        start=1,
    )
}
_MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]  # fmt: skip
_ORDINAL_QUARTER = {
    "1st": 1, "first": 1, "2nd": 2, "second": 2,
    "3rd": 3, "third": 3, "4th": 4, "fourth": 4,
}  # fmt: skip


def macro_dedupe_key(agency: str, release_code: str, reference_period: str) -> str:
    return f"macro:{agency}:{release_code}:{reference_period}"


def bls_user_agent(contact_email: str) -> str:
    return f"{GENERIC_USER_AGENT} {contact_email.strip()}"


def host_policies(contact_email: str = "") -> dict[str, HostPolicy]:
    """Rate budgets and agents for the macro hosts, for the code that builds the
    shared ``Http``. The BLS source also sends its agent per request, so it works
    even when these policies are not installed."""
    contact = contact_email.strip()
    return {
        "bls.gov": HostPolicy(
            min_interval_s=1.0,
            max_per_minute=20,
            user_agent=bls_user_agent(contact) if contact else None,
        ),
        "federalreserve.gov": HostPolicy(min_interval_s=1.0, max_per_minute=20),
        "bea.gov": HostPolicy(min_interval_s=1.0, max_per_minute=20),
        "treasurydirect.gov": HostPolicy(min_interval_s=1.0, max_per_minute=20),
    }


# -- shared helpers ------------------------------------------------------------------


def _text(fragment: str) -> str:
    """Strip tags, decode entities, collapse whitespace."""
    without_tags = re.sub(r"<[^>]+>", " ", fragment)
    return re.sub(r"\s+", " ", html_lib.unescape(without_tags)).strip()


def _month_number(token: str) -> int:
    key = token.strip().rstrip(".").lower()[:3]
    if key not in _MONTHS:
        raise ValueError(f"unknown month {token!r}")
    return _MONTHS[key]


def _et_instant(day: date, at: dtime) -> datetime:
    return datetime.combine(day, at, tzinfo=ET).astimezone(UTC)


def _status(day: date, today: date, future: DateStatus = DateStatus.CONFIRMED) -> DateStatus:
    return DateStatus.OCCURRED if day < today else future


def period_label(reference_period: str, lang: str) -> str:
    """``2026-11`` -> "November 2026" / "2026 年 11 月"; ``2026Q4`` -> "Q4 2026"."""
    quarter = re.fullmatch(r"(\d{4})Q([1-4])", reference_period)
    if quarter:
        return tr(MESSAGES["period.quarter"], lang, year=quarter.group(1), quarter=quarter.group(2))
    year, month = reference_period.split("-")
    return tr(
        MESSAGES["period.month"],
        lang,
        year=year,
        month=int(month),
        month_name=_MONTH_NAMES[int(month) - 1],
    )


def _parse_reference(text: str) -> str:
    """ "November 2026" -> ``2026-11``; "4th Quarter 2026" -> ``2026Q4``."""
    month = re.fullmatch(r"([A-Za-z]+)\.?\s+(\d{4})", text.strip())
    if month:
        return f"{month.group(2)}-{_month_number(month.group(1)):02d}"
    quarter = re.fullmatch(r"(\w+)\s+Quarter\s+(\d{4})", text.strip(), re.I)
    if quarter and quarter.group(1).lower() in _ORDINAL_QUARTER:
        return f"{quarter.group(2)}Q{_ORDINAL_QUARTER[quarter.group(1).lower()]}"
    raise ValueError(f"unrecognized reference period {text!r}")


def _parse_long_date(text: str) -> date:
    """ "Dec. 10, 2026" / "Sept. 3, 2027" / "November 18, 2026" -> date."""
    match = re.fullmatch(r"([A-Za-z]+)\.?\s+(\d{1,2}),\s*(\d{4})", text.strip())
    if not match:
        raise ValueError(f"unrecognized date {text!r}")
    return date(int(match.group(3)), _month_number(match.group(1)), int(match.group(2)))


def _parse_clock(text: str) -> dtime | None:
    """ "08:30 AM" -> 08:30; empty -> None."""
    if not text.strip():
        return None
    match = re.fullmatch(r"(\d{1,2}):(\d{2})\s*([AaPp])\.?[Mm]\.?", text.strip())
    if not match:
        raise ValueError(f"unrecognized time {text!r}")
    hour = int(match.group(1)) % 12 + (12 if match.group(3).lower() == "p" else 0)
    return dtime(hour, int(match.group(2)))


class _Publisher:
    """Common fetch / error plumbing of the macro sources."""

    name: str
    publisher: str
    requires_consent = False

    def __init__(self, http: Http, *, lang: str = "en"):
        self._http = http
        self.lang = lang

    def _fetch_error(self, exc: HttpError) -> SourceError:
        return SourceError(
            tr(MESSAGES["error.fetch"], self.lang, publisher=self.publisher, reason=str(exc)),
            retryable=exc.retryable,
        )

    def _parse_error(self, exc: Exception) -> SourceError:
        return SourceError(
            tr(MESSAGES["error.parse"], self.lang, publisher=self.publisher, reason=str(exc)),
            retryable=False,
        )

    def _event(self, *, dedupe_key: str, **fields: Any) -> Event:
        fields.setdefault("licence", Licence.PUBLIC_DOMAIN)
        return Event.build(dedupe_key=dedupe_key, type=EventType.MACRO, source=self.name, **fields)


# -- FOMC --------------------------------------------------------------------------------


@dataclass(frozen=True)
class FomcMeeting:
    start: date
    end: date  # the statement day for decision meetings
    sep: bool  # associated with a Summary of Economic Projections ("*")
    decision: bool  # False for strategy meetings and notation votes
    unscheduled: bool
    label: str | None  # extra text printed with the meeting
    minutes_released: date | None
    from_note: bool = False  # from "a two-day meeting is scheduled for ..." under the panels


_PANEL = re.compile(r"<h4[^>]*>(.*?)</h4>", re.S | re.I)
_ROW_MONTH = re.compile(r"fomc-meeting__month[^>]*>(.*?)</div>", re.S)
_ROW_DATE = re.compile(r"fomc-meeting__date[^>]*>(.*?)</div>", re.S)
_ROW_MINUTES = re.compile(r"fomc-meeting__minutes[^>]*>(.*?)</div>", re.S)
_DATE_CELL = re.compile(r"(\d{1,2})(?:\s*-\s*(\d{1,2}))?\s*(\*)?\s*(?:\(([^)]*)\))?\s*(\*)?", re.S)
_MINUTES_LINK = re.compile(r"Minutes:.*?\(Released[^)]*\)", re.S | re.I)
_RELEASED = re.compile(r"Released\s+([A-Za-z]+\.?\s+\d{1,2},\s*\d{4})", re.I)
_NO_DECISION = re.compile(r"strategy|notation vote|framework|no (?:policy )?decision", re.I)
_NOTE = re.compile(
    r"meeting is scheduled for ([A-Za-z]+)\s+(\d{1,2})\s*-\s*(\d{1,2}),\s*(\d{4})", re.I
)


def parse_fomc_calendar(page: str) -> list[FomcMeeting]:
    """Meetings from the Fed's FOMC calendar page, oldest first.

    Panels are found by their "YYYY FOMC Meetings" heading; each row has a month
    cell ("March", "Apr/May"), a date cell ("17-18*", "30-1", "22 (notation
    vote)", "15 (unscheduled)") and a minutes cell that is either the minutes
    links or an extra label such as "Monetary Policy Strategy Meeting". Cancelled
    meetings are left out. Raises ``ValueError`` on any row it cannot read.
    """
    headings = [
        (m.start(), m.end(), int(year.group(1)))
        for m in _PANEL.finditer(page)
        if (year := re.search(r"(\d{4})\s+FOMC\s+Meetings", _text(m.group(1)), re.I))
    ]
    meetings: dict[date, FomcMeeting] = {}
    for index, (_, body_start, year) in enumerate(headings):
        body_end = headings[index + 1][0] if index + 1 < len(headings) else len(page)
        panel = page[body_start:body_end]
        starts = [m.start() for m in re.finditer(r"fomc-meeting__month", panel)]
        for row_index, row_start in enumerate(starts):
            row_end = starts[row_index + 1] if row_index + 1 < len(starts) else len(panel)
            meeting = _parse_fomc_row(panel[row_start:row_end], year)
            if meeting is not None:
                meetings[meeting.end] = meeting
    if not meetings:
        raise ValueError("no FOMC meetings found on the calendar page")
    for note in _NOTE.finditer(_text(page)):
        month = _month_number(note.group(1))
        year = int(note.group(4))
        start = date(year, month, int(note.group(2)))
        end = date(year, month, int(note.group(3)))
        meetings.setdefault(
            end,
            FomcMeeting(
                start=start,
                end=end,
                sep=False,
                decision=True,
                unscheduled=False,
                label=None,
                minutes_released=None,
                from_note=True,
            ),
        )
    return [meetings[d] for d in sorted(meetings)]


def _parse_fomc_row(row: str, year: int) -> FomcMeeting | None:
    month_match = _ROW_MONTH.search(row)
    date_match = _ROW_DATE.search(row)
    if not month_match or not date_match:
        raise ValueError(f"{year}: meeting row without month or date cell")
    months = [
        _month_number(part) for part in _text(month_match.group(1)).split("/") if part.strip()
    ]
    if not months:
        raise ValueError(f"{year}: empty month cell")
    date_text = _text(date_match.group(1))
    cell = _DATE_CELL.fullmatch(date_text)
    if not cell:
        raise ValueError(f"{year}: unrecognized meeting date {date_text!r}")
    first_day = int(cell.group(1))
    last_day = int(cell.group(2)) if cell.group(2) else first_day
    sep = bool(cell.group(3) or cell.group(5))
    labels = [cell.group(4).strip()] if cell.group(4) else []

    minutes_text = _text(_ROW_MINUTES.search(row).group(1)) if _ROW_MINUTES.search(row) else ""
    released_match = _RELEASED.search(minutes_text)
    released = _parse_long_date(released_match.group(1)) if released_match else None
    extra = _MINUTES_LINK.sub(" ", minutes_text).replace("Minutes:", " ").strip()
    if extra:
        labels.append(re.sub(r"\s+", " ", extra))
    label = "; ".join(labels) or None
    if label and re.search(r"cancel", label, re.I):
        return None

    start_month = months[0]
    end_month = months[-1] if len(months) > 1 else months[0]
    if len(months) == 1 and last_day < first_day:
        end_month = start_month % 12 + 1  # defensive: "30-1" printed under one month
    start = date(year, start_month, first_day)
    end = date(year + (1 if end_month < start_month else 0), end_month, last_day)
    return FomcMeeting(
        start=start,
        end=end,
        sep=sep,
        decision=not (label and _NO_DECISION.search(label)),
        unscheduled=bool(label and re.search(r"unscheduled", label, re.I)),
        label=label,
        minutes_released=released,
    )


@dataclass(frozen=True)
class RssItem:
    title: str
    link: str | None
    published: datetime  # UTC


def parse_fed_rss(content: bytes | str) -> list[RssItem]:
    """Items of the Fed's monetary-policy press-release RSS. Raises ``ValueError``
    when the document is not RSS or an item has no readable ``pubDate``."""
    data = content.encode("utf-8") if isinstance(content, str) else content
    try:
        root = SafeET.fromstring(data.lstrip(b"\xef\xbb\xbf").lstrip())
    except ParseError as exc:
        raise ValueError(f"RSS is not well-formed XML: {exc}") from None
    channel = root.find("channel")
    if root.tag != "rss" or channel is None:
        raise ValueError("document is not an RSS 2.0 feed")
    items = []
    for item in channel.findall("item"):
        title = (item.findtext("title") or "").strip()
        stamp = (item.findtext("pubDate") or "").strip()
        try:
            published = parsedate_to_datetime(stamp)
        except (TypeError, ValueError):
            raise ValueError(f"RSS item {title!r} has no readable pubDate") from None
        if published.tzinfo is None:
            published = published.replace(tzinfo=UTC)
        items.append(
            RssItem(
                title=html_lib.unescape(title),
                link=(item.findtext("link") or "").strip() or None,
                published=published.astimezone(UTC),
            )
        )
    return items


class FomcSource(_Publisher):
    """FOMC meetings (rate decisions, strategy meetings, minutes) and unscheduled
    actions. Two requests: the calendar page and the press-release RSS."""

    name = "macro_fed"
    publisher = "Federal Reserve"

    def fetch(self, query: EventQuery) -> list[Event]:
        try:
            page = self._http.get_text(FOMC_CALENDAR_URL)
            feed = self._http.get_bytes(FED_RSS_URL)
        except HttpError as exc:
            raise self._fetch_error(exc) from None
        try:
            meetings = parse_fomc_calendar(page)
            items = parse_fed_rss(feed)
        except ValueError as exc:
            raise self._parse_error(exc) from None
        return self.build_events(meetings, items, query)

    def build_events(
        self, meetings: Sequence[FomcMeeting], items: Sequence[RssItem], query: EventQuery
    ) -> list[Event]:
        events: list[Event] = []
        today = query.today
        ordered = sorted(meetings, key=lambda m: m.end)
        for index, meeting in enumerate(ordered):
            previous = ordered[index - 1] if index else None
            if meeting.end < today:
                status = DateStatus.OCCURRED
            elif not meeting.from_note and previous is not None and previous.end < today:
                status = DateStatus.CONFIRMED
            else:
                status = DateStatus.TENTATIVE
            if query.start <= meeting.end <= query.end:
                events.append(self._meeting_event(meeting, status))
            minutes = self._minutes_event(meeting, today)
            if minutes is not None and query.start <= minutes.date <= query.end:
                events.append(minutes)

        scheduled = {m.end for m in ordered} | {m.start for m in ordered}
        seen: set[date] = set()
        for item in items:
            if "fomc statement" not in item.title.lower():
                continue
            day = item.published.astimezone(ET).date()
            if day in scheduled or day in seen or not (query.start <= day <= query.end):
                continue
            seen.add(day)
            events.append(
                self._event(
                    dedupe_key=macro_dedupe_key("FED", "FOMC", day.isoformat()),
                    subtype="FOMC:unscheduled",
                    severity=MACRO_SEVERITY["FED:FOMC-UNSCHEDULED"],
                    date=day,
                    time=item.published,
                    time_of_day=classify_time_of_day(item.published.astimezone(ET).time()),
                    date_status=DateStatus.OCCURRED,  # the feed only lists published releases
                    title=tr(MESSAGES["fomc.unscheduled"], self.lang),
                    url=item.link,
                    source_ref=item.link,
                    payload={
                        "agency": "FED",
                        "release_code": "FOMC",
                        "reference_period": day.isoformat(),
                        "decision": True,
                        "unscheduled": True,
                        "rss_title": item.title,
                    },
                )
            )
        return events

    def _meeting_event(self, meeting: FomcMeeting, status: DateStatus) -> Event:
        if meeting.unscheduled:
            severity_key, subtype = "FED:FOMC-UNSCHEDULED", "FOMC:unscheduled"
            title = tr(MESSAGES["fomc.unscheduled"], self.lang)
        elif not meeting.decision:
            severity_key, subtype = "FED:FOMC-NO-DECISION", "FOMC:no_decision"
            title = tr(MESSAGES["fomc.no_decision"], self.lang, label=meeting.label or "")
        else:
            severity_key, subtype = "FED:FOMC", "FOMC"
            title = tr(MESSAGES["fomc.decision_sep" if meeting.sep else "fomc.decision"], self.lang)
        decision_time = meeting.decision and not meeting.unscheduled
        return self._event(
            dedupe_key=macro_dedupe_key("FED", "FOMC", meeting.end.isoformat()),
            subtype=subtype,
            severity=MACRO_SEVERITY[severity_key],
            date=meeting.end,
            time=_et_instant(meeting.end, FOMC_STATEMENT_TIME_ET) if decision_time else None,
            time_of_day=TimeOfDay.INTRADAY if decision_time else TimeOfDay.UNKNOWN,
            date_status=status,
            title=title,
            url=FOMC_CALENDAR_URL,
            source_ref=f"fomc:{meeting.start.isoformat()}",
            payload={
                "agency": "FED",
                "release_code": "FOMC",
                "reference_period": meeting.end.isoformat(),
                "start_date": meeting.start.isoformat(),
                "end_date": meeting.end.isoformat(),
                "decision": meeting.decision,
                "sep": meeting.sep,
                "unscheduled": meeting.unscheduled,
                "label": meeting.label,
                "from_note": meeting.from_note,
            },
        )

    def _minutes_event(self, meeting: FomcMeeting, today: date) -> Event | None:
        if not meeting.decision or meeting.unscheduled or meeting.from_note:
            return None
        if meeting.minutes_released is not None:
            day, status = meeting.minutes_released, _status(meeting.minutes_released, today)
            when: datetime | None = _et_instant(day, FOMC_STATEMENT_TIME_ET)
        else:
            day = next_business_day(meeting.end + timedelta(days=FOMC_MINUTES_LAG_DAYS))
            status, when = DateStatus.ESTIMATED, None
        return self._event(
            dedupe_key=macro_dedupe_key("FED", "FOMC-MINUTES", meeting.end.isoformat()),
            subtype="FOMC:minutes",
            severity=MACRO_SEVERITY["FED:FOMC-MINUTES"],
            date=day,
            time=when,
            time_of_day=TimeOfDay.INTRADAY if when else TimeOfDay.UNKNOWN,
            date_status=status,
            title=tr(MESSAGES["fomc.minutes"], self.lang, date=meeting.end.isoformat()),
            url=FOMC_CALENDAR_URL,
            source_ref=f"fomc-minutes:{meeting.end.isoformat()}",
            payload={
                "agency": "FED",
                "release_code": "FOMC-MINUTES",
                "reference_period": meeting.end.isoformat(),
                "meeting_end_date": meeting.end.isoformat(),
                "estimated": meeting.minutes_released is None,
            },
        )


# -- BLS ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class BlsRelease:
    code: str
    slug: str  # schedule page name under /schedule/news_release/
    name: Text


BLS_RELEASES: dict[str, BlsRelease] = {
    "CPI": BlsRelease(
        "CPI", "cpi", {"en": "Consumer Price Index (CPI)", "zh": "消费者价格指数（CPI）"}
    ),
    "EMPSIT": BlsRelease(
        "EMPSIT",
        "empsit",
        {"en": "Employment Situation (jobs report)", "zh": "就业报告（Employment Situation）"},
    ),
    "PPI": BlsRelease(
        "PPI", "ppi", {"en": "Producer Price Index (PPI)", "zh": "生产者价格指数（PPI）"}
    ),
    "JOLTS": BlsRelease(
        "JOLTS",
        "jolts",
        {
            "en": "Job Openings and Labor Turnover Survey (JOLTS)",
            "zh": "职位空缺与劳动力流动调查（JOLTS）",
        },
    ),
}
DEFAULT_BLS_RELEASES: tuple[str, ...] = ("CPI", "EMPSIT", "PPI", "JOLTS")


@dataclass(frozen=True)
class BlsScheduleRow:
    reference_period: str  # "2026-11" or "2026Q4"
    release_date: date
    release_time: dtime | None  # New York time


def parse_bls_schedule(page: str) -> list[BlsScheduleRow]:
    """Rows of a BLS "Schedule of Releases for ..." table (Reference Month, Release
    Date, Release Time). Rows whose date cell holds no digits (a status such as
    "To be announced") are skipped; any other unreadable row raises ``ValueError``."""
    table = re.search(
        r"<table[^>]*class=\"[^\"]*release-list[^\"]*\"[^>]*>(.*?)</table>", page, re.S | re.I
    )
    if not table:
        raise ValueError("release schedule table not found")
    headers = [_text(h) for h in re.findall(r"<th[^>]*>(.*?)</th>", table.group(1), re.S | re.I)]
    if (
        len(headers) < 2
        or "reference" not in headers[0].lower()
        or "date" not in headers[1].lower()
    ):
        raise ValueError(f"unexpected table header {headers!r}")
    rows: list[BlsScheduleRow] = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table.group(1), re.S | re.I):
        cells = [_text(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S | re.I)]
        if not cells:
            continue  # header row
        if len(cells) < 2:
            raise ValueError(f"row with {len(cells)} cells: {cells!r}")
        if not re.search(r"\d", cells[1]):
            continue
        rows.append(
            BlsScheduleRow(
                reference_period=_parse_reference(cells[0]),
                release_date=_parse_long_date(cells[1]),
                release_time=_parse_clock(cells[2]) if len(cells) > 2 else None,
            )
        )
    if not rows:
        raise ValueError("release schedule table has no dated rows")
    return rows


class BlsReleaseSource(_Publisher):
    """BLS release dates with their reference period, one page per release."""

    name = "macro_bls"
    publisher = "Bureau of Labor Statistics"

    def __init__(
        self,
        http: Http,
        contact_email: str,
        *,
        releases: Sequence[str] = DEFAULT_BLS_RELEASES,
        lang: str = "en",
    ):
        super().__init__(http, lang=lang)
        unknown = [code for code in releases if code not in BLS_RELEASES]
        if unknown:
            raise ValueError(f"unknown BLS release codes: {unknown}")
        self.contact_email = contact_email.strip()
        self.releases = tuple(releases)

    def fetch(self, query: EventQuery) -> list[Event]:
        if not self.contact_email:
            raise SourceError(tr(MESSAGES["error.contact"], self.lang), retryable=False)
        headers = {"User-Agent": bls_user_agent(self.contact_email)}
        pages: dict[str, str] = {}
        for code in self.releases:
            url = BLS_SCHEDULE_URL.format(slug=BLS_RELEASES[code].slug)
            try:
                pages[code] = self._http.get_text(url, headers=headers)
            except HttpError as exc:
                raise self._fetch_error(exc) from None
        events: list[Event] = []
        for code, page in pages.items():
            try:
                rows = parse_bls_schedule(page)
            except ValueError as exc:
                raise self._parse_error(ValueError(f"{code}: {exc}")) from None
            events.extend(self.build_events(code, rows, query))
        return events

    def build_events(
        self, code: str, rows: Sequence[BlsScheduleRow], query: EventQuery
    ) -> list[Event]:
        release = BLS_RELEASES[code]
        url = BLS_SCHEDULE_URL.format(slug=release.slug)
        events: dict[str, Event] = {}
        for row in rows:
            if not (query.start <= row.release_date <= query.end):
                continue
            key = macro_dedupe_key("BLS", code, row.reference_period)
            when = _et_instant(row.release_date, row.release_time) if row.release_time else None
            events[key] = self._event(
                dedupe_key=key,
                subtype=code,
                severity=MACRO_SEVERITY[f"BLS:{code}"],
                date=row.release_date,
                time=when,
                time_of_day=(
                    classify_time_of_day(row.release_time)
                    if row.release_time
                    else TimeOfDay.UNKNOWN
                ),
                date_status=_status(row.release_date, query.today),
                title=tr(
                    MESSAGES["bls.title"],
                    self.lang,
                    name=tr(release.name, self.lang),
                    period=period_label(row.reference_period, self.lang),
                ),
                url=url,
                source_ref=f"{code}:{row.reference_period}",
                payload={
                    "agency": "BLS",
                    "release_code": code,
                    "reference_period": row.reference_period,
                },
            )
        return list(events.values())


# -- ICS + BEA ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IcsEvent:
    summary: str
    start: datetime | date  # aware UTC datetime, or a date for all-day events
    uid: str | None = None


_TZ_ALIASES = {"US-Eastern": "America/New_York", "US/Eastern": "America/New_York"}


def _unescape_ics(value: str) -> str:
    out: list[str] = []
    chars = iter(value)
    for char in chars:
        if char == "\\":
            nxt = next(chars, "")
            out.append("\n" if nxt in "nN" else nxt)
        else:
            out.append(char)
    return "".join(out)


def _split_property(line: str) -> tuple[str, dict[str, str], str]:
    """``NAME;P=V;P2="a:b":value`` -> (NAME, params, value); colons inside quoted
    parameter values do not end the parameter list."""
    quoted = False
    for index, char in enumerate(line):
        if char == '"':
            quoted = not quoted
        elif char == ":" and not quoted:
            head, value = line[:index], line[index + 1 :]
            break
    else:
        raise ValueError(f"content line without a value: {line[:60]!r}")
    name, *raw_params = head.split(";")
    params = {}
    for raw in raw_params:
        key, _, val = raw.partition("=")
        params[key.upper()] = val.strip('"')
    return name.upper(), params, value


def _ics_start(value: str, params: dict[str, str], default_tz: ZoneInfo) -> datetime | date:
    value = value.strip()
    if params.get("VALUE", "").upper() == "DATE" or re.fullmatch(r"\d{8}", value):
        return datetime.strptime(value, "%Y%m%d").date()
    utc = value.endswith("Z")
    moment = datetime.strptime(value.rstrip("Z"), "%Y%m%dT%H%M%S")
    if utc:
        return moment.replace(tzinfo=UTC)
    tzid = params.get("TZID")
    if tzid:
        try:
            zone = ZoneInfo(_TZ_ALIASES.get(tzid, tzid))
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(f"unknown TZID {tzid!r}") from None
    else:
        zone = default_tz
    return moment.replace(tzinfo=zone).astimezone(UTC)


def parse_ics(text: str, default_tz: ZoneInfo = ET) -> list[IcsEvent]:
    """Minimal RFC 5545 reader for publisher calendars: unfolds continuation lines,
    unescapes TEXT values and reads ``DTSTART`` in UTC, with a ``TZID`` (the BLS
    file uses the non-IANA ``US-Eastern``), as floating local time or as a date.
    Raises ``ValueError`` for a document that is not a calendar or an event
    without a readable ``SUMMARY`` / ``DTSTART``."""
    body = text.lstrip("﻿")
    unfolded = re.sub(r"\r?\n[ \t]", "", body)
    lines = [line.rstrip("\r") for line in unfolded.split("\n")]
    if not any(line.strip().upper() == "BEGIN:VCALENDAR" for line in lines):
        raise ValueError("not an iCalendar document")
    events: list[IcsEvent] = []
    current: dict[str, tuple[dict[str, str], str]] | None = None
    for line in lines:
        if not line.strip():
            continue
        upper = line.strip().upper()
        if upper == "BEGIN:VEVENT":
            current = {}
            continue
        if upper == "END:VEVENT":
            if current is None:
                raise ValueError("END:VEVENT without BEGIN")
            if "SUMMARY" not in current or "DTSTART" not in current:
                raise ValueError("event without SUMMARY or DTSTART")
            params, value = current["DTSTART"]
            try:
                start = _ics_start(value, params, default_tz)
            except ValueError as exc:
                raise ValueError(f"bad DTSTART {value!r}: {exc}") from None
            uid = current.get("UID")
            events.append(
                IcsEvent(
                    summary=_unescape_ics(current["SUMMARY"][1]).strip(),
                    start=start,
                    uid=uid[1].strip() if uid else None,
                )
            )
            current = None
            continue
        if current is not None:
            name, params, value = _split_property(line)
            current.setdefault(name, (params, value))
    return events


@dataclass(frozen=True)
class BeaRelease:
    release_code: str  # "GDP-ADVANCE", "GDP-SECOND", ..., "PCE"
    reference_period: str  # "2026Q4" or "2026-11"
    vintage: str | None  # "advance" | "second" | "third" | "initial" | "updated"


_GDP_NATIONAL = re.compile(r"^(?:GDP|Gross Domestic Product)\s*(?:\(|,)", re.I)
_GDP_QUARTER = re.compile(
    r"\b(1st|2nd|3rd|4th|first|second|third|fourth)\s+quarter\b(?:\s+and\s+year)?\s+(\d{4})", re.I
)
_GDP_VINTAGE = re.compile(r"\((advance|second|third|initial|updated)\s+estimate", re.I)
_PCE = re.compile(
    r"^Personal Income and Outlays\s*,\s*(?:([A-Za-z]+)\s+and\s+)?([A-Za-z]+)\s+(\d{4})", re.I
)


def classify_bea_summary(summary: str) -> BeaRelease | None:
    """National GDP and Personal Income and Outlays releases; ``None`` for every
    other BEA release (trade, state GDP, ...). Raises ``ValueError`` when a GDP or
    PCE title cannot be read, rather than guessing its period."""
    text = re.sub(r"\s+", " ", summary).strip()
    if _GDP_NATIONAL.match(text):
        quarter = _GDP_QUARTER.search(text)
        if not quarter:
            raise ValueError(f"GDP release without a quarter: {text!r}")
        period = f"{quarter.group(2)}Q{_ORDINAL_QUARTER[quarter.group(1).lower()]}"
        vintage_match = _GDP_VINTAGE.search(text)
        vintage = vintage_match.group(1).lower() if vintage_match else None
        code = f"GDP-{vintage.upper()}" if vintage else "GDP"
        return BeaRelease(code, period, vintage)
    pce = _PCE.match(text)
    if pce:
        return BeaRelease("PCE", f"{pce.group(3)}-{_month_number(pce.group(2)):02d}", None)
    if text.lower().startswith("personal income and outlays"):
        raise ValueError(f"Personal Income and Outlays release without a month: {text!r}")
    return None


class BeaReleaseSource(_Publisher):
    """GDP and PCE release dates from the BEA calendar subscription (ICS)."""

    name = "macro_bea"
    publisher = "Bureau of Economic Analysis"

    def fetch(self, query: EventQuery) -> list[Event]:
        try:
            text = self._http.get_text(BEA_ICS_URL)
        except HttpError as exc:
            raise self._fetch_error(exc) from None
        try:
            entries = parse_ics(text)
            classified = [(entry, classify_bea_summary(entry.summary)) for entry in entries]
        except ValueError as exc:
            raise self._parse_error(exc) from None
        return self.build_events(classified, query)

    def build_events(
        self, classified: Sequence[tuple[IcsEvent, BeaRelease | None]], query: EventQuery
    ) -> list[Event]:
        events: dict[str, Event] = {}
        for entry, release in classified:
            if release is None:
                continue
            if isinstance(entry.start, datetime):
                when: datetime | None = entry.start
                local = entry.start.astimezone(ET)
                day, time_of_day = local.date(), classify_time_of_day(local.time())
            else:
                when, day, time_of_day = None, entry.start, TimeOfDay.UNKNOWN
            if not (query.start <= day <= query.end):
                continue
            key = macro_dedupe_key("BEA", release.release_code, release.reference_period)
            period = period_label(release.reference_period, self.lang)
            if release.release_code == "PCE":
                title = tr(MESSAGES["bea.pce"], self.lang, period=period)
            elif release.vintage:
                vintage = tr(_VINTAGE_TEXT[release.vintage], self.lang)
                title = tr(MESSAGES["bea.gdp"], self.lang, period=period, vintage=vintage)
            else:
                title = tr(MESSAGES["bea.gdp_plain"], self.lang, period=period)
            events.setdefault(
                key,
                self._event(
                    dedupe_key=key,
                    subtype="PCE" if release.release_code == "PCE" else "GDP",
                    severity=MACRO_SEVERITY[f"BEA:{release.release_code}"],
                    date=day,
                    time=when,
                    time_of_day=time_of_day,
                    date_status=_status(day, query.today),
                    title=title,
                    url=BEA_SCHEDULE_PAGE,
                    source_ref=entry.uid,
                    payload={
                        "agency": "BEA",
                        "release_code": release.release_code,
                        "reference_period": release.reference_period,
                        "vintage": release.vintage,
                        "publisher_title": entry.summary,
                    },
                ),
            )
        return list(events.values())


# -- Treasury auctions ---------------------------------------------------------------------


@dataclass(frozen=True)
class TreasuryAuction:
    cusip: str
    auction_date: date
    close_time: dtime | None  # competitive close, New York time
    security_type: str  # "Bill" | "Note" | "Bond"
    kind: str  # "Bill" | "CMB" | "Note" | "Bond" | "TIPS" | "FRN"
    term: str  # "13-Week", "19-Year 11-Month"
    term_years: float | None
    reopening: bool
    offering_amount: float | None
    announcement_date: date | None
    issue_date: date | None
    maturity_date: date | None


def _iso_day(value: Any) -> date | None:
    if value in (None, ""):
        return None
    text = str(value).strip()
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        raise ValueError(f"unrecognized date {text!r}") from None


def _term_years(term: str) -> float | None:
    years = re.search(r"(\d+)-Year", term)
    months = re.search(r"(\d+)-Month", term)
    weeks = re.search(r"(\d+)-Week", term)
    days = re.search(r"(\d+)-Day", term)
    if not any((years, months, weeks, days)):
        return None
    total = 0.0
    total += int(years.group(1)) if years else 0
    total += int(months.group(1)) / 12 if months else 0
    total += int(weeks.group(1)) / 52 if weeks else 0
    total += int(days.group(1)) / 365 if days else 0
    return round(total, 4)


def parse_treasury_upcoming(data: Any) -> list[TreasuryAuction]:
    """Rows of ``TA_WS/securities/upcoming?format=json``. The auction date is
    ``auctionDate`` when present; it was null in every upcoming row checked, so
    ``competitiveAuctionCloseDate`` is the usual source. Raises ``ValueError`` for
    a row without a CUSIP or a date."""
    if not isinstance(data, list):
        raise ValueError("upcoming auctions are not a list")
    auctions: list[TreasuryAuction] = []
    for row in data:
        if not isinstance(row, dict):
            raise ValueError("auction row is not an object")
        cusip = str(row.get("cusip") or "").strip()
        if not cusip:
            raise ValueError("auction row without a CUSIP")
        auction_date = _iso_day(row.get("auctionDate")) or _iso_day(
            row.get("competitiveAuctionCloseDate")
        )
        if auction_date is None:
            raise ValueError(f"auction {cusip} has no date")
        security_type = str(row.get("securityType") or row.get("type") or "").strip()
        kind = str(row.get("type") or security_type).strip()
        if str(row.get("cashManagementBill") or "").lower() == "yes":
            kind = "CMB"
        term = str(row.get("securityTerm") or "").strip()
        offering = str(row.get("offeringAmount") or "").strip()
        auctions.append(
            TreasuryAuction(
                cusip=cusip,
                auction_date=auction_date,
                close_time=_parse_clock(str(row.get("competitiveAuctionCloseTime") or "")),
                security_type=security_type,
                kind=kind or security_type,
                term=term,
                term_years=_term_years(term),
                reopening=str(row.get("reopening") or "").lower() == "yes",
                offering_amount=float(offering) if offering else None,
                announcement_date=_iso_day(row.get("announcementDate")),
                issue_date=_iso_day(row.get("issueDate")),
                maturity_date=_iso_day(row.get("maturityDate")),
            )
        )
    return auctions


def auction_severity_code(auction: TreasuryAuction) -> str:
    kind = auction.kind.upper()
    if kind in {"BILL", "CMB"}:
        return "AUCTION-BILL"
    if kind == "FRN":
        return "AUCTION-FRN"
    if kind == "TIPS":
        return "AUCTION-TIPS"
    if auction.term_years is not None and auction.term_years >= 9.5:
        return "AUCTION-LONG"
    return "AUCTION-NOTE"


BILL_AUCTION_KINDS = frozenset({"BILL", "CMB"})


def is_bill_auction(event: Event) -> bool:
    """A Treasury bill or cash-management-bill auction. There are about a dozen
    every fortnight, all at info severity, so the review leaves them out by
    default (``EventService.upcoming(..., all_macro=True)`` keeps them); coupon
    auctions (notes, bonds, TIPS, FRNs) stay."""
    if event.type is not EventType.MACRO:
        return False
    kind = event.payload.get("kind")
    if event.payload.get("release_code") == "AUCTION" and isinstance(kind, str):
        return kind.upper() in BILL_AUCTION_KINDS
    subtype = (event.subtype or "").upper()
    return subtype.startswith("AUCTION:") and subtype.split(":", 1)[1] in BILL_AUCTION_KINDS


class TreasuryAuctionSource(_Publisher):
    """Upcoming Treasury auctions from TreasuryDirect. An auction whose offering
    amount is not announced yet is ``tentative``; announced ones are ``confirmed``."""

    name = "macro_treasury"
    publisher = "TreasuryDirect"

    def fetch(self, query: EventQuery) -> list[Event]:
        try:
            data = self._http.get_json(TREASURY_UPCOMING_URL, params={"format": "json"})
        except HttpError as exc:
            raise self._fetch_error(exc) from None
        try:
            auctions = parse_treasury_upcoming(data)
        except ValueError as exc:
            raise self._parse_error(exc) from None
        return self.build_events(auctions, query)

    def build_events(self, auctions: Sequence[TreasuryAuction], query: EventQuery) -> list[Event]:
        events: dict[str, Event] = {}
        for auction in auctions:
            day = auction.auction_date
            if not (query.start <= day <= query.end):
                continue
            reference = f"{auction.cusip}_{day.isoformat()}"
            key = macro_dedupe_key("UST", "AUCTION", reference)
            code = auction_severity_code(auction)
            future = DateStatus.CONFIRMED if auction.offering_amount else DateStatus.TENTATIVE
            events[key] = self._event(
                dedupe_key=key,
                subtype=f"AUCTION:{auction.kind}",
                severity=MACRO_SEVERITY[f"UST:{code}"],
                date=day,
                time=_et_instant(day, auction.close_time) if auction.close_time else None,
                time_of_day=(
                    classify_time_of_day(auction.close_time)
                    if auction.close_time
                    else TimeOfDay.UNKNOWN
                ),
                date_status=_status(day, query.today, future),
                title=tr(
                    MESSAGES["ust.title_reopening" if auction.reopening else "ust.title"],
                    self.lang,
                    term=auction.term,
                    kind=auction.kind,
                ),
                url=TREASURY_UPCOMING_PAGE,
                source_ref=auction.cusip,
                payload={
                    "agency": "UST",
                    "release_code": "AUCTION",
                    "reference_period": reference,
                    "cusip": auction.cusip,
                    "security_type": auction.security_type,
                    "kind": auction.kind,
                    "term": auction.term,
                    "term_years": auction.term_years,
                    "reopening": auction.reopening,
                    "offering_amount": auction.offering_amount,
                    "announcement_date": _iso_or_none(auction.announcement_date),
                    "issue_date": _iso_or_none(auction.issue_date),
                    "maturity_date": _iso_or_none(auction.maturity_date),
                },
            )
        return list(events.values())


def _iso_or_none(value: date | None) -> str | None:
    return value.isoformat() if value else None


# -- wiring ----------------------------------------------------------------------------------


def build_macro_sources(
    http: Http, config: Config
) -> list[FomcSource | BlsReleaseSource | BeaReleaseSource | TreasuryAuctionSource]:
    """All official macro sources for a config. The BLS source is included even
    without a contact address so the UI can show why it is not running."""
    lang = config.general.language
    return [
        FomcSource(http, lang=lang),
        BlsReleaseSource(http, config.general.contact_email, lang=lang),
        BeaReleaseSource(http, lang=lang),
        TreasuryAuctionSource(http, lang=lang),
    ]
