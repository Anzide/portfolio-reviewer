"""Event sources and the event service.

``default_sources`` builds every source in the default order (the order of
docs/DATA_SOURCES.md, "Event sources"): SEC EDGAR, earnings (Yahoo, then the
keyed Alpha Vantage / Finnhub upgrades, then the SEC cadence fallback), distributions,
the official macro calendar, stress signals, headlines. ``source_status``
describes each one for the settings page.

Imports of the source modules happen inside the functions: ``store.db``
imports ``events.models``, and the SEC modules import the store, so importing
them here would make ``import portfolio_reviewer.store.db`` circular.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ..config import Config
from ..i18n import Text, tr
from ..models import Model

if TYPE_CHECKING:
    from ..net import Http
    from ..store.db import Store
    from .base import EventSource
    from .service import RefreshReport

Category = Literal["filings", "earnings", "distributions", "macro", "stress", "news", "positions"]

# The settings that switch on a consent-gated source (dotted config paths).
# Yahoo market data (earnings dates, distributions) is gated on the Yahoo
# acknowledgement; the Google News and Yahoo headline feeds have their own switch.
YAHOO_CONSENT = "marketdata.yahoo_consent"
NEWS_FEEDS_CONSENT = "events.news_feeds_consent"
ConsentSetting = Literal["marketdata.yahoo_consent", "events.news_feeds_consent"]

# Name of each switch as the settings page shows it.
CONSENT_SWITCH_LABELS: dict[str, Text] = {
    YAHOO_CONSENT: {"en": "Use Yahoo Finance", "zh": "使用 Yahoo Finance"},
    NEWS_FEEDS_CONSENT: {
        "en": "Use Google News and Yahoo headline feeds",
        "zh": "使用 Google News 和 Yahoo 新闻标题订阅源",
    },
}


@dataclass(frozen=True)
class SourceInfo:
    """Static description of one source for the settings page."""

    name: str
    category: Category
    label: Text
    terms: Text
    requires_consent: bool = False
    requires_key: str | None = None  # key name in ``config.marketdata.api_keys``
    requires_contact: bool = False  # sends the user's contact address (SEC, BLS)
    # Which switch the consent comes from (only read when ``requires_consent``).
    consent_setting: ConsentSetting = YAHOO_CONSENT


_OFFICIAL: Text = {
    "en": "Official public data, no key needed.",
    "zh": "官方公开数据，无需密钥。",
}
_YAHOO: Text = {
    "en": (
        "Unofficial Yahoo Finance data. Yahoo's terms forbid automated collection without "
        "permission, so it runs only after you accept that once; for personal use only."
    ),
    "zh": (
        "非官方的 Yahoo Finance 数据。Yahoo 的条款禁止未经许可的自动采集，"
        "需要你确认一次后才会运行，仅限个人使用。"
    ),
}

SOURCE_CATALOGUE: tuple[SourceInfo, ...] = (
    SourceInfo(
        "sec_edgar",
        "filings",
        {"en": "SEC EDGAR filings", "zh": "SEC EDGAR 公告"},
        {
            "en": "Official SEC data. The SEC requires a contact email address with each request.",
            "zh": "SEC 官方数据。SEC 要求每次请求附带联系邮箱。",
        },
        requires_contact=True,
    ),
    SourceInfo(
        "earnings_yahoo",
        "earnings",
        {"en": "Earnings dates (Yahoo Finance)", "zh": "财报日期（Yahoo Finance）"},
        _YAHOO,
        requires_consent=True,
    ),
    SourceInfo(
        "earnings_alphavantage",
        "earnings",
        {"en": "Earnings calendar (Alpha Vantage)", "zh": "财报日历（Alpha Vantage）"},
        {
            "en": "Needs your own free Alpha Vantage key (25 requests a day; one is used).",
            "zh": "需要你自己的免费 Alpha Vantage 密钥（每天 25 次请求，本应用用 1 次）。",
        },
        requires_key="alphavantage",
    ),
    SourceInfo(
        "earnings_finnhub",
        "earnings",
        {"en": "Earnings calendar (Finnhub)", "zh": "财报日历（Finnhub）"},
        {
            "en": "Needs your own free Finnhub key; personal use only.",
            "zh": "需要你自己的免费 Finnhub 密钥，仅限个人使用。",
        },
        requires_key="finnhub",
    ),
    SourceInfo(
        "earnings_sec_cadence",
        "earnings",
        {"en": "Earnings from SEC filings", "zh": "基于 SEC 公告的财报日期"},
        {
            "en": "Reported dates from 8-K item 2.02; the next date is an estimate.",
            "zh": "已发布日期来自 8-K 第 2.02 项；下一次日期为推算值。",
        },
        requires_contact=True,
    ),
    SourceInfo(
        "distributions_yahoo",
        "distributions",
        {"en": "Dividends and distributions (Yahoo Finance)", "zh": "分红与派息（Yahoo Finance）"},
        _YAHOO,
        requires_consent=True,
    ),
    SourceInfo(
        "macro_fed",
        "macro",
        {"en": "FOMC meetings (Federal Reserve)", "zh": "FOMC 会议（美联储）"},
        _OFFICIAL,
    ),
    SourceInfo(
        "macro_bls",
        "macro",
        {"en": "CPI, jobs and other BLS releases", "zh": "CPI、就业等 BLS 数据发布"},
        {
            "en": "Official BLS data. BLS blocks anonymous clients, so a contact email is sent.",
            "zh": "BLS 官方数据。BLS 会拦截匿名请求，因此会附带联系邮箱。",
        },
        requires_contact=True,
    ),
    SourceInfo(
        "macro_bea",
        "macro",
        {"en": "GDP and PCE releases (BEA)", "zh": "GDP 与 PCE 数据发布（BEA）"},
        _OFFICIAL,
    ),
    SourceInfo(
        "macro_treasury",
        "macro",
        {"en": "Treasury auctions", "zh": "美国国债拍卖"},
        _OFFICIAL,
    ),
    SourceInfo(
        "stress_fred",
        "stress",
        {
            "en": "Credit spreads, VIX and financial-stress indices (FRED)",
            "zh": "信用利差、VIX 与金融压力指数（FRED）",
        },
        {
            "en": (
                "FRED data, once a day. ICE BofA spread series are for your internal use "
                "only and are never shared. With a FRED key the official API is used."
            ),
            "zh": (
                "FRED 数据，每天读取一次。ICE BofA 利差序列仅供你内部使用，不会对外分享。"
                "填写 FRED 密钥后改用官方 API。"
            ),
        },
    ),
    SourceInfo(
        "stress_short_interest",
        "stress",
        {"en": "Short interest (FINRA)", "zh": "空头持仓（FINRA）"},
        {
            "en": "FINRA public data, published twice a month, no key needed.",
            "zh": "FINRA 公开数据，每月发布两次，无需密钥。",
        },
    ),
    SourceInfo(
        "stress_cboe",
        "stress",
        {"en": "Cboe SKEW index", "zh": "Cboe SKEW 指数"},
        {
            "en": "Public Cboe index history file, once a day.",
            "zh": "Cboe 公开的指数历史文件，每天读取一次。",
        },
    ),
    SourceInfo(
        "news_finnhub",
        "news",
        {"en": "Company headlines (Finnhub)", "zh": "公司新闻标题（Finnhub）"},
        {
            "en": "Needs your own free Finnhub key. Headlines and links only; personal use.",
            "zh": "需要你自己的免费 Finnhub 密钥。只保存标题和链接，仅限个人使用。",
        },
        requires_key="finnhub",
    ),
    SourceInfo(
        "news_google_rss",
        "news",
        {"en": "Headlines (Google News RSS)", "zh": "新闻标题（Google News RSS）"},
        {
            "en": (
                "Google's terms and robots.txt do not permit automated reading of these "
                "feeds, so it runs only after you accept that once. Headlines and links only."
            ),
            "zh": (
                "Google 的条款和 robots.txt 不允许自动读取这些订阅源，"
                "需要你确认一次后才会运行。只保存标题和链接。"
            ),
        },
        requires_consent=True,
        consent_setting=NEWS_FEEDS_CONSENT,
    ),
    SourceInfo(
        "news_yahoo_rss",
        "news",
        {"en": "Headlines (Yahoo Finance RSS)", "zh": "新闻标题（Yahoo Finance RSS）"},
        {
            "en": (
                "Yahoo's terms and robots.txt do not permit automated reading of this "
                "feed, so it runs only after you accept that once. Headlines and links only."
            ),
            "zh": (
                "Yahoo 的条款和 robots.txt 不允许自动读取该订阅源，"
                "需要你确认一次后才会运行。只保存标题和链接。"
            ),
        },
        requires_consent=True,
        consent_setting=NEWS_FEEDS_CONSENT,
    ),
    SourceInfo(
        "option_expiry",
        "positions",
        {"en": "Option expiries of held contracts", "zh": "持有期权合约的到期日"},
        {"en": "Computed from your own positions.", "zh": "根据你自己的持仓计算。"},
    ),
)

_CATALOGUE_BY_NAME: dict[str, SourceInfo] = {info.name: info for info in SOURCE_CATALOGUE}


def consent_setting_for(source: object) -> ConsentSetting:
    """The switch a consent-gated source waits for: the source's own
    ``consent_setting`` attribute, else its catalogue entry, else the Yahoo
    acknowledgement."""
    own = getattr(source, "consent_setting", None)
    if own in CONSENT_SWITCH_LABELS:
        return own  # type: ignore[return-value]
    info = _CATALOGUE_BY_NAME.get(str(getattr(source, "name", "")))
    return info.consent_setting if info is not None else YAHOO_CONSENT


def consent_given(config: Config, setting: str) -> bool:
    """Whether the user switched on ``setting`` (see ``CONSENT_SWITCH_LABELS``)."""
    if setting == NEWS_FEEDS_CONSENT:
        return bool(config.events.news_feeds_consent)
    if setting == YAHOO_CONSENT:
        return bool(config.marketdata.yahoo_consent)
    raise ValueError(f"unknown consent setting {setting!r}")


def switched_off_sources(config: Config, sources: Iterable[object] = ()) -> frozenset[str]:
    """Names of the consent-gated sources whose switch is off now. The
    catalogue says which sources are gated; a source object in ``sources``
    (the ones a service runs) overrides the entry of its name with its own
    ``requires_consent`` and switch (``consent_setting_for``), the same rule
    the service uses to skip it. Rows these sources stored before the user
    withdrew consent are not shown or used (``service.visible_view``)."""
    gated = {info.name: info.consent_setting for info in SOURCE_CATALOGUE if info.requires_consent}
    for source in sources:
        name = str(getattr(source, "name", ""))
        if getattr(source, "requires_consent", False):
            gated[name] = consent_setting_for(source)
        else:
            gated.pop(name, None)
    return frozenset(name for name, setting in gated.items() if not consent_given(config, setting))


def source_switched_on(config: Config, source: str) -> bool:
    """Whether rows of ``source`` may be shown and used: true unless it is a
    catalogue source that needs a consent switch which is off now."""
    info = _CATALOGUE_BY_NAME.get(source)
    return info is None or not info.requires_consent or consent_given(config, info.consent_setting)


def consent_switch_label(setting: str, lang: str) -> str:
    return tr(CONSENT_SWITCH_LABELS[setting], lang)


_STATE_TEXT: dict[str, Text] = {
    "ready": {"en": "Ready", "zh": "可用"},
    "needs_consent": {
        "en": "Needs your consent in Settings: turn on “{switch}”",
        "zh": "需要先在设置中打开“{switch}”",
    },
    "needs_key": {"en": "Needs your API key ({key})", "zh": "需要填写 API key（{key}）"},
    "needs_contact": {"en": "Needs a contact email address", "zh": "需要填写联系邮箱"},
    "disabled": {"en": "Turned off", "zh": "已关闭"},
}


class SourceStatus(Model):
    """One row of the settings page's event-source table. Texts are user-facing."""

    name: str
    category: str
    label: str
    state: Literal["ready", "needs_consent", "needs_key", "needs_contact", "disabled"]
    state_text: str
    terms: str
    requires_consent: bool = False
    requires_key: str | None = None
    requires_contact: bool = False
    consent_setting: str | None = None  # dotted config path of the switch, when consent-gated
    notice: str | None = None  # attribution text the UI must show while the source runs
    last_ok: bool | None = None  # from the last refresh, when one is known
    last_detail: str | None = None
    last_new: int | None = None
    last_updated: int | None = None


def default_sources(config: Config, http: Http, store: Store | None = None) -> list[EventSource]:
    """Every source for this config, in the default order. Keyless and
    consent-gated sources are always included (the service skips the latter
    until the user consents); Alpha Vantage and Finnhub earnings only when their
    key is set; Finnhub news always, so the settings page can say it needs a key.
    The two Yahoo sources (earnings, distributions) share one ``YahooGate``, so
    once Yahoo is found unreachable neither calls it again in that refresh.
    Also installs the rate budgets of the event hosts on ``http``."""
    from ..sec_common import SecClient
    from . import earnings, macro, news, stress
    from .distributions import DistributionsSource
    from .sec_edgar import EarningsSecCadenceSource, SecEdgarSource

    lang = config.general.language
    keys = config.marketdata.api_keys
    for host, policy in {
        **earnings.HOST_POLICIES,
        **macro.host_policies(config.general.contact_email),
    }.items():
        http.set_policy(host, policy)
    stress.install_host_policies(http)
    news.install_host_policies(http)

    sec = SecClient(http, store, config.general.contact_email, lang=lang)
    yahoo_gate = earnings.YahooGate(lang=lang)
    earnings_sources = earnings.build_earnings_sources(http, keys, lang=lang, yahoo_gate=yahoo_gate)
    return [
        SecEdgarSource(sec, lang=lang),
        *earnings_sources,
        EarningsSecCadenceSource(sec, lang=lang),
        DistributionsSource(lang=lang, gate=yahoo_gate),
        *macro.build_macro_sources(http, config),
        *stress.build_stress_sources(http, api_keys=keys, store=store, lang=lang),
        *news.build_news_sources(http, keys, lang=lang),
    ]


def source_status(
    config: Config,
    report: RefreshReport | None = None,
    *,
    disabled: Iterable[str] = (),
) -> list[SourceStatus]:
    """Each known source with what it needs before it can run, in default order.
    ``report`` (e.g. ``EventService.last_report()``) adds the last outcome."""
    lang = config.general.language
    off = set(disabled)
    keys = config.marketdata.api_keys
    out: list[SourceStatus] = []
    for info in SOURCE_CATALOGUE:
        key_set = bool(info.requires_key and (keys.get(info.requires_key) or "").strip())
        if info.name in off:
            state = "disabled"
        elif info.requires_consent and not consent_given(config, info.consent_setting):
            state = "needs_consent"
        elif info.requires_key and not key_set:
            state = "needs_key"
        elif info.requires_contact and not config.general.contact_email.strip():
            state = "needs_contact"
        else:
            state = "ready"
        notice = None
        if info.name == "stress_fred" and (keys.get("fred") or "").strip():
            from .stress import FRED_API_NOTICE

            notice = FRED_API_NOTICE
        row = SourceStatus(
            name=info.name,
            category=info.category,
            label=tr(info.label, lang),
            state=state,
            state_text=tr(
                _STATE_TEXT[state],
                lang,
                key=info.requires_key or "",
                switch=consent_switch_label(info.consent_setting, lang),
            ),
            terms=tr(info.terms, lang),
            requires_consent=info.requires_consent,
            requires_key=info.requires_key,
            requires_contact=info.requires_contact,
            consent_setting=info.consent_setting if info.requires_consent else None,
            notice=notice,
        )
        run = report.source(info.name) if report is not None else None
        if run is not None:
            row.last_ok = run.ok
            row.last_detail = run.detail or (" ".join(run.notes) or None)
            row.last_new = run.new_events
            row.last_updated = run.updated_events
        out.append(row)
    return out


__all__ = [
    "CONSENT_SWITCH_LABELS",
    "NEWS_FEEDS_CONSENT",
    "SOURCE_CATALOGUE",
    "YAHOO_CONSENT",
    "SourceInfo",
    "SourceStatus",
    "consent_given",
    "consent_setting_for",
    "consent_switch_label",
    "default_sources",
    "source_status",
    "source_switched_on",
    "switched_off_sources",
]
