"""SEC EDGAR event sources.

``SecEdgarSource`` (provider id ``sec_edgar``) turns new filings of held
issuers into ``Event`` rows with fixed severity tables:

* 8-K: one event per filing, every item code in ``payload["items"]``, severity
  = the most severe item (table ``ITEM_SEVERITY``). Item 5.02 is raised to high
  when its section names the CEO or CFO. For items 2.02, 7.01 and 8.01 a short
  plain-text excerpt of the EX-99 press release is attached.
* Form 4: open-market purchases (code P) and sales (code S) only, parsed from
  the ownership XML (who, code, shares, price, value). Grants, conversions,
  gifts, option exercises and tax withholding produce no event.
* Schedule 13D / 13G under both form spellings (``SC 13G`` and
  ``SCHEDULE 13G``), with holder and percentage read from the structured XML
  when the filing has it.
* NT 10-K / NT 10-Q / NT 20-F: late filing.
* Form 25 / 25-NSE: removal from listing; the class of security decides the
  severity (a notes or warrants delisting is not a stock delisting).
* 10-K / 10-Q / 20-F / 40-F: an info event, upgraded to ``restatement`` when
  the XBRL cover marks an error correction (``DocumentFinStmtErrorCorrectionFlag``)
  and to ``going_concern`` when EDGAR full-text search finds "substantial doubt"
  and "going concern" in the report. 8-K item 4.02 is a restatement.
* Fund series (open-end ETFs inside a trust) are watched through their
  series feed: prospectus changes (485BPOS, 497, 497J, 497K), shareholder
  reports and deregistration.
* Amendments (``/A``) are their own event (one filing = one event), one
  severity step lower than the original form, with ``payload["amends"]`` when
  the original can be identified.

``EarningsSecCadenceSource`` (provider id ``earnings_sec_cadence``) is the
zero-dependency earnings fallback: an 8-K with item 2.02 marks that quarter's
earnings as occurred (exact acceptance time); the next date is estimated from
the issuer's own cadence (same fiscal quarter last year moved to the same
weekday, else 13 weeks after the last release) and flagged estimated.

What could not be checked is said explicitly: per event in
``payload["not_evaluated"]`` and per fetch in ``last_report``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

from defusedxml import ElementTree as SafeET
from pydantic import Field

from ..i18n import Text, fmt_money, fmt_num, tr
from ..marketdata.base import ProviderError, SecurityInfo
from ..models import Model
from ..sec_common import (
    ATOM_COUNTS,
    NEW_YORK,
    SUBMISSIONS_MAX_AGE,
    FilingDocument,
    SecClient,
    SecContactMissing,
    SecFiling,
    SecSubmissions,
    canonical_form,
    normalize_cik,
)
from .base import EventQuery, SourceError
from .models import DateStatus, Event, EventSeverity, EventType, Licence, TimeOfDay

SOURCE_NAME = "sec_edgar"
CADENCE_SOURCE_NAME = "earnings_sec_cadence"

S = EventSeverity

# -- 8-K items ----------------------------------------------------------------

# Severity per 8-K item (research events-sources.md 2.8). ``None`` = hidden by
# default: the item alone never makes an event.
ITEM_SEVERITY: dict[str, EventSeverity | None] = {
    "1.01": S.MEDIUM,
    "1.02": S.MEDIUM,
    "1.03": S.CRITICAL,
    "1.04": None,
    "1.05": S.HIGH,
    "2.01": S.MEDIUM,
    # The earnings release. Low here because the earnings event (sources
    # ``earnings_*``) is the row that alerts; this row carries the text.
    "2.02": S.LOW,
    "2.03": S.LOW,
    "2.04": S.HIGH,
    "2.05": S.MEDIUM,
    "2.06": S.HIGH,
    "3.01": S.HIGH,
    "3.02": S.LOW,
    "3.03": S.MEDIUM,
    "4.01": S.HIGH,
    "4.02": S.CRITICAL,
    "5.01": S.HIGH,
    "5.02": S.MEDIUM,  # high when the section names the CEO or CFO
    "5.03": S.LOW,
    "5.04": None,
    "5.05": None,
    "5.06": None,
    "5.07": S.INFO,
    "5.08": None,
    "7.01": S.INFO,
    "8.01": S.INFO,
    "9.01": None,
}
UNKNOWN_ITEM_SEVERITY = S.LOW
HIDDEN_ITEM_PREFIXES = ("6.",)  # asset-backed securities items
EXCERPT_ITEMS = frozenset({"2.02", "7.01", "8.01"})
OFFICER_ITEM = "5.02"

ITEM_TITLES: dict[str, Text] = {
    "1.01": {"en": "Entry into a Material Definitive Agreement", "zh": "签订重大最终协议"},
    "1.02": {"en": "Termination of a Material Definitive Agreement", "zh": "终止重大最终协议"},
    "1.03": {"en": "Bankruptcy or Receivership", "zh": "破产或接管"},
    "1.04": {"en": "Mine Safety Reporting", "zh": "矿山安全报告"},
    "1.05": {"en": "Material Cybersecurity Incident", "zh": "重大网络安全事件"},
    "2.01": {
        "en": "Completion of Acquisition or Disposition of Assets",
        "zh": "完成资产收购或处置",
    },
    "2.02": {"en": "Results of Operations and Financial Condition", "zh": "经营成果和财务状况"},
    "2.03": {"en": "Creation of a Direct Financial Obligation", "zh": "产生直接财务义务"},
    "2.04": {
        "en": "Triggering Event That Accelerates or Increases a Financial Obligation",
        "zh": "触发财务义务加速或增加的事件",
    },
    "2.05": {"en": "Costs of Exit or Disposal Activities", "zh": "退出或处置活动成本"},
    "2.06": {"en": "Material Impairments", "zh": "重大减值"},
    "3.01": {
        "en": "Notice of Delisting or Failure to Meet a Listing Standard",
        "zh": "退市通知或未满足持续上市标准",
    },
    "3.02": {"en": "Unregistered Sales of Equity Securities", "zh": "未注册的股权证券发行"},
    "3.03": {
        "en": "Material Modification to Rights of Security Holders",
        "zh": "证券持有人权利的重大变更",
    },
    "4.01": {"en": "Change in Certifying Accountant", "zh": "更换审计师"},
    "4.02": {
        "en": "Non-Reliance on Previously Issued Financial Statements",
        "zh": "此前发布的财务报表不可再依赖",
    },
    "5.01": {"en": "Change in Control", "zh": "控制权变更"},
    "5.02": {
        "en": "Departure or Appointment of Directors or Officers",
        "zh": "董事或高管离任或任命",
    },
    "5.03": {
        "en": "Amendment to Articles or Bylaws; Change in Fiscal Year",
        "zh": "修订公司章程或细则；变更财政年度",
    },
    "5.04": {"en": "Suspension of Trading Under Benefit Plans", "zh": "员工福利计划暂停交易"},
    "5.05": {"en": "Code of Ethics Amendment or Waiver", "zh": "修订或豁免道德准则"},
    "5.06": {"en": "Change in Shell Company Status", "zh": "空壳公司状态变更"},
    "5.07": {"en": "Shareholder Vote Results", "zh": "股东投票结果"},
    "5.08": {"en": "Shareholder Director Nominations", "zh": "股东提名董事"},
    "7.01": {"en": "Regulation FD Disclosure", "zh": "Regulation FD 披露"},
    "8.01": {"en": "Other Events", "zh": "其他事项"},
    "9.01": {"en": "Financial Statements and Exhibits", "zh": "财务报表和附件"},
}

# -- other forms ---------------------------------------------------------------

FormKind = Literal[
    "8-K", "form4", "schedule13", "late", "delisting", "periodic", "fund", "corporate", "foreign"
]


class FormRule(Model):
    kind: FormKind
    type: EventType
    severity: EventSeverity
    amendment_severity: EventSeverity
    title_key: str


def _rule(kind: FormKind, type_: EventType, sev: EventSeverity, title: str) -> FormRule:
    return FormRule(
        kind=kind, type=type_, severity=sev, amendment_severity=step_down(sev), title_key=title
    )


def step_down(severity: EventSeverity) -> EventSeverity:
    """One level lower, never below info (amendments)."""
    order = list(EventSeverity)
    return order[max(0, severity.rank - 1)]


# Keys are canonical base forms (``canonical_form`` maps "SCHEDULE " to "SC ").
# Severity of 8-K and Form 4 events comes from their contents, not from here.
FORM_RULES: dict[str, FormRule] = {
    "8-K": _rule("8-K", EventType.SEC_FILING, S.LOW, "8k"),
    "4": _rule("form4", EventType.INSIDER_TRADE, S.LOW, "form4"),
    "SC 13D": _rule("schedule13", EventType.OWNERSHIP_CHANGE, S.HIGH, "13d"),
    "SC 13G": _rule("schedule13", EventType.OWNERSHIP_CHANGE, S.INFO, "13g"),
    "NT 10-K": _rule("late", EventType.LATE_FILING, S.HIGH, "late"),
    "NT 10-Q": _rule("late", EventType.LATE_FILING, S.HIGH, "late"),
    "NT 20-F": _rule("late", EventType.LATE_FILING, S.HIGH, "late"),
    "25": _rule("delisting", EventType.DELISTING, S.HIGH, "delist"),
    "25-NSE": _rule("delisting", EventType.DELISTING, S.HIGH, "delist"),
    # Periodic reports. Their amendments are low, not info: a 10-K/A or 10-Q/A
    # is a weak restatement signal (research 2.9) even without the XBRL flag.
    "10-K": _rule("periodic", EventType.SEC_FILING, S.INFO, "periodic"),
    "10-Q": _rule("periodic", EventType.SEC_FILING, S.INFO, "periodic"),
    "20-F": _rule("periodic", EventType.SEC_FILING, S.INFO, "periodic"),
    "40-F": _rule("periodic", EventType.SEC_FILING, S.INFO, "periodic"),
    "6-K": _rule("foreign", EventType.SEC_FILING, S.INFO, "foreign"),
    "485BPOS": _rule("fund", EventType.FUND_FILING, S.LOW, "fund.prospectus"),
    "485APOS": _rule("fund", EventType.FUND_FILING, S.LOW, "fund.prospectus"),
    "497": _rule("fund", EventType.FUND_FILING, S.LOW, "fund.prospectus"),
    "497J": _rule("fund", EventType.FUND_FILING, S.LOW, "fund.prospectus"),
    "497K": _rule("fund", EventType.FUND_FILING, S.LOW, "fund.prospectus"),
    "N-CSR": _rule("fund", EventType.FUND_FILING, S.INFO, "fund.report"),
    "N-CSRS": _rule("fund", EventType.FUND_FILING, S.INFO, "fund.report"),
    "N-8F": _rule("fund", EventType.FUND_FILING, S.HIGH, "fund.deregister"),
    "SC TO-T": _rule("corporate", EventType.CORPORATE_ACTION, S.HIGH, "corp.tender"),
    "SC TO-I": _rule("corporate", EventType.CORPORATE_ACTION, S.MEDIUM, "corp.tender"),
    "SC 14D9": _rule("corporate", EventType.CORPORATE_ACTION, S.HIGH, "corp.tender"),
    "SC 13E3": _rule("corporate", EventType.CORPORATE_ACTION, S.HIGH, "corp.private"),
    "DEFM14A": _rule("corporate", EventType.CORPORATE_ACTION, S.MEDIUM, "corp.merger"),
    "PREM14A": _rule("corporate", EventType.CORPORATE_ACTION, S.MEDIUM, "corp.merger"),
}
for _form in ("10-K", "10-Q", "20-F", "40-F"):
    FORM_RULES[_form] = FORM_RULES[_form].model_copy(update={"amendment_severity": S.LOW})
# A restatement flag or going-concern match on a periodic report.
RESTATEMENT_FLAG_SEVERITY = S.HIGH
GOING_CONCERN_SEVERITY = S.HIGH
RESTATEMENT_FLAG_FORMS = frozenset({"10-K", "20-F", "40-F"})
GOING_CONCERN_FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A")
GOING_CONCERN_QUERY = '"substantial doubt" "going concern"'

# Form 4 severity (open-market trades only).
INSIDER_LARGE_VALUE = 1_000_000.0  # USD; a purchase this large is high, a sale medium


def classify_filing(form: str) -> FormRule | None:
    """Rule for a form as filed (either spelling, with or without ``/A``)."""
    canon = canonical_form(form)
    base = canon[:-2] if canon.endswith("/A") else canon
    return FORM_RULES.get(base)


# -- messages ----------------------------------------------------------------

MESSAGES: dict[str, Text] = {
    "8k.title": {"en": "{who}: 8-K, {item}", "zh": "{who}：8-K，{item}"},
    "8k.more": {"en": "{item} (+{more} more)", "zh": "{item}（另 {more} 项）"},
    "8k.amend.title": {
        "en": "{who}: 8-K/A amends an earlier report ({item})",
        "zh": "{who}：8-K/A 修订此前的报告（{item}）",
    },
    "8k.no_items.title": {
        "en": "{who}: 8-K filed (items not listed)",
        "zh": "{who}：提交了 8-K（未列出事项）",
    },
    "8k.summary": {"en": "Items: {items}.", "zh": "事项：{items}。"},
    "8k.officer": {
        "en": " The Item 5.02 section names the {roles}.",
        "zh": " 5.02 事项提到了 {roles}。",
    },
    "form4.buy": {
        "en": "{who}: {owner} ({role}) bought {shares} shares{value}",
        "zh": "{who}：{owner}（{role}）买入 {shares} 股{value}",
    },
    "form4.sell": {
        "en": "{who}: {owner} ({role}) sold {shares} shares{value}",
        "zh": "{who}：{owner}（{role}）卖出 {shares} 股{value}",
    },
    "form4.value": {"en": " for about {amount}", "zh": "，约 {amount}"},
    "form4.amend": {"en": "Amended Form 4. {title}", "zh": "Form 4 修订。{title}"},
    "form4.summary.plan": {
        "en": "Reported as made under a Rule 10b5-1 trading plan.",
        "zh": "申报显示交易依据 Rule 10b5-1 交易计划进行。",
    },
    "form4.summary.no_plan": {
        "en": "Not reported as a Rule 10b5-1 plan trade.",
        "zh": "申报未注明依据 Rule 10b5-1 交易计划。",
    },
    "form4.summary.plan_unknown": {
        "en": "The filing does not say whether a Rule 10b5-1 plan was used.",
        "zh": "申报未说明是否依据 Rule 10b5-1 交易计划。",
    },
    "role.director": {"en": "director", "zh": "董事"},
    "role.ten_percent": {"en": "10% owner", "zh": "持股 10% 以上股东"},
    "role.insider": {"en": "insider", "zh": "内部人士"},
    "13d": {
        "en": "{who}: {holder} reports a stake{pct} (Schedule 13D, may signal activist intent)",
        "zh": "{who}：{holder} 申报持股{pct}（Schedule 13D，可能有积极股东意图）",
    },
    "13d.amend": {
        "en": "{who}: {holder} amends Schedule 13D{pct}",
        "zh": "{who}：{holder} 修订 Schedule 13D{pct}",
    },
    "13g": {
        "en": "{who}: {holder} reports a passive stake{pct} (Schedule 13G)",
        "zh": "{who}：{holder} 申报被动持股{pct}（Schedule 13G）",
    },
    "13g.amend": {
        "en": "{who}: {holder} updates Schedule 13G{pct}",
        "zh": "{who}：{holder} 更新 Schedule 13G{pct}",
    },
    "holder.unknown": {"en": "a large holder", "zh": "某大股东"},
    "pct.of": {"en": " of {pct}", "zh": " {pct}"},
    "pct.paren": {"en": " ({pct})", "zh": "（{pct}）"},
    "late": {"en": "{who}: late filing notice ({form})", "zh": "{who}：延迟申报通知（{form}）"},
    "late.amend": {
        "en": "{who}: amended late filing notice ({form})",
        "zh": "{who}：修订后的延迟申报通知（{form}）",
    },
    "delist": {
        "en": "{who}: notice of removal from listing (Form {form}){cls}",
        "zh": "{who}：摘牌通知（Form {form}）{cls}",
    },
    "delist.amend": {
        "en": "{who}: amended notice of removal from listing (Form {form}){cls}",
        "zh": "{who}：修订后的摘牌通知（Form {form}）{cls}",
    },
    "delist.class": {"en": ": {cls}", "zh": "：{cls}"},
    "delist.summary.equity": {
        "en": "The notice covers an equity class. Read it: it can also mean a move to "
        "another exchange.",
        "zh": "通知涉及股权类证券。请阅读原文：这也可能是转到另一家交易所上市。",
    },
    "delist.summary.other": {
        "en": "The notice covers a class other than the common equity (for example notes "
        "or warrants).",
        "zh": "通知涉及普通股以外的证券类别（例如票据或认股权证）。",
    },
    "delist.summary.unknown": {
        "en": "The class of securities could not be read from the notice.",
        "zh": "无法从通知中读取证券类别。",
    },
    "periodic": {"en": "{who}: {form} filed", "zh": "{who}：已提交 {form}"},
    "periodic.amend": {
        "en": "{who}: amended report {form} filed",
        "zh": "{who}：已提交修订报告 {form}",
    },
    "restatement.flag": {
        "en": "{who}: {form} marks a correction of an error in previously issued "
        "financial statements",
        "zh": "{who}：{form} 标明更正了此前已发布财务报表中的错误",
    },
    "going_concern": {
        "en": "{who}: {form} mentions substantial doubt about going concern",
        "zh": "{who}：{form} 提到对持续经营能力存在重大疑虑",
    },
    "going_concern.summary": {
        "en": "EDGAR full-text search matched “substantial doubt” and “going concern” in "
        "this report. Read the filing to confirm it refers to the company itself.",
        "zh": "EDGAR 全文检索在该报告中匹配到 “substantial doubt” 和 “going concern”。"
        "请阅读原文，确认说的是公司本身。",
    },
    "fund.prospectus": {
        "en": "{who}: prospectus or supplement filed ({form}); check for fee, index or "
        "liquidation changes",
        "zh": "{who}：提交了招股说明书或补充文件（{form}），请留意费用、指数或清盘变化",
    },
    "fund.report": {
        "en": "{who}: shareholder report filed ({form})",
        "zh": "{who}：提交了股东报告（{form}）",
    },
    "fund.deregister": {
        "en": "{who}: application to deregister the fund ({form})",
        "zh": "{who}：申请注销基金注册（{form}）",
    },
    "corp.tender": {
        "en": "{who}: tender offer filing ({form})",
        "zh": "{who}：要约收购相关文件（{form}）",
    },
    "corp.private": {
        "en": "{who}: going-private transaction filing ({form})",
        "zh": "{who}：私有化交易文件（{form}）",
    },
    "corp.merger": {
        "en": "{who}: merger proxy statement filed ({form})",
        "zh": "{who}：提交了合并相关委托书（{form}）",
    },
    "foreign": {
        "en": "{who}: report of a foreign issuer filed ({form})",
        "zh": "{who}：外国发行人提交了报告（{form}）",
    },
    "amend.generic": {"en": "{title} (amendment)", "zh": "{title}（修订）"},
    "earn.occurred": {
        "en": "{who}: earnings released (quarter ended {period})",
        "zh": "{who}：已发布财报（截至 {period} 的季度）",
    },
    "earn.estimated": {
        "en": "{who}: earnings expected around {day} (estimated from past filings)",
        "zh": "{who}：预计约 {day} 发布财报（根据以往申报推算）",
    },
    "earn.basis.same_quarter": {
        "en": "Estimated from last year's release for the same fiscal quarter ({base}), "
        "moved to the same weekday. It can be off by a week or more.",
        "zh": "根据去年同一财季的发布日期（{base}）推算，并对齐到同一星期几，可能相差一周或更多。",
    },
    "earn.basis.thirteen_weeks": {
        "en": "Estimated as 13 weeks after the last release ({base}); no release for the "
        "same quarter last year was found. It can be off by several weeks.",
        "zh": "未找到去年同一财季的发布记录，按上次发布（{base}）后 13 周推算，可能相差数周。",
    },
    "earn.overdue": {
        "en": " The estimated date has passed and no results filing has appeared yet.",
        "zh": " 推算日期已过，但尚未看到业绩申报。",
    },
    "report.not_covered": {
        "en": "Not found on SEC EDGAR: {symbols}.",
        "zh": "在 SEC EDGAR 上未找到：{symbols}。",
    },
    "report.maps_failed": {
        "en": "The SEC ticker lists could not be loaded ({error}); only symbols whose "
        "CIK was already known were checked.",
        "zh": "无法加载 SEC 代码列表（{error}），只检查了已知 CIK 的标的。",
    },
    "report.not_checked": {
        "en": "Not checked, because the SEC ticker lists could not be loaded: {symbols}.",
        "zh": "由于无法加载 SEC 代码列表，以下标的未检查：{symbols}。",
    },
    "report.feed_partial": {
        "en": "{who}: the EDGAR series feed only reaches back to {oldest}; older filings "
        "in the requested period were not checked.",
        "zh": "{who}：EDGAR 基金系列 feed 只回溯到 {oldest}，所选期间内更早的申报未检查。",
    },
    "report.failed": {"en": "{who}: {error}", "zh": "{who}：{error}"},
    "report.budget": {
        "en": "{who}: {count} filings were not read in full (limit {limit} documents per "
        "issuer per run).",
        "zh": "{who}：有 {count} 份申报未完整读取（每次复盘每个发行人最多读取 {limit} 份文件）。",
    },
    "report.unparsed": {
        "en": "{who}: {count} Form 4 filings could not be read or parsed and were skipped.",
        "zh": "{who}：有 {count} 份 Form 4 无法读取或解析，已跳过。",
    },
    "report.no_releases": {
        "en": "{who}: no 8-K Item 2.02 earnings releases on file; no estimate made.",
        "zh": "{who}：没有 8-K 2.02 业绩发布记录，未做推算。",
    },
    "report.all_failed": {
        "en": "No SEC EDGAR data could be read. {errors}",
        "zh": "未能读取任何 SEC EDGAR 数据。{errors}",
    },
}

# -- result models -------------------------------------------------------------


class SecFetchReport(Model):
    """What one ``fetch`` could and could not do. User-facing messages."""

    issuers: int = 0
    not_covered: list[str] = Field(default_factory=list)  # held symbols EDGAR does not list
    # Held symbols that could not be looked up (the SEC ticker lists failed to load
    # and the classification had no CIK). Unknown, not "not covered".
    not_checked: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)  # issuers that could not be read
    notes: list[str] = Field(default_factory=list)  # partial reads, limits, missing history
    skipped_filings: int = 0  # filings in the window that no rule surfaces (144, S-8, ...)


class IssuerGroup(Model):
    """Held symbols that share one EDGAR identity (GOOG and GOOGL share a CIK)."""

    kind: Literal["company", "fund_series"]
    cik: str  # 10-digit; the trust for a fund series
    series_id: str | None = None
    name: str | None = None
    symbols: list[str]

    @property
    def label(self) -> str:
        return "/".join(self.symbols)


class InsiderOwner(Model):
    name: str
    cik: str | None = None
    is_director: bool = False
    is_officer: bool = False
    officer_title: str | None = None
    is_ten_percent_owner: bool = False
    is_other: bool = False


class InsiderTransaction(Model):
    code: str  # "P" open-market purchase, "S" open-market sale
    transaction_date: date | None = None
    security_title: str | None = None
    shares: float | None = None
    price: float | None = None  # per share, USD
    value: float | None = None  # shares * price
    acquired_disposed: str | None = None  # "A" / "D"
    shares_owned_after: float | None = None
    direct_indirect: str | None = None  # "D" / "I"


class Form4Report(Model):
    document_type: str
    period: date | None = None
    issuer_cik: str | None = None  # 10-digit; the company whose shares were traded
    owners: list[InsiderOwner]
    plan_10b5_1: bool | None = None  # None = the filing does not say (older schemas)
    transactions: list[InsiderTransaction]  # P and S rows only
    other_codes: list[str] = Field(default_factory=list)  # codes present but not surfaced


class HolderStake(Model):
    name: str
    percent: float | None = None  # percent of class, 7.48 = 7.48 %
    shares: float | None = None


# -- shared helpers ------------------------------------------------------------


def time_of_day_for(moment: datetime) -> TimeOfDay:
    """Before 09:30 ET = before the open; from 16:00 ET = after the close."""
    local = moment.astimezone(NEW_YORK).time()
    if (local.hour, local.minute) < (9, 30):
        return TimeOfDay.BMO
    if local.hour >= 16:
        return TimeOfDay.AMC
    return TimeOfDay.INTRADAY


def max_severity(values: Sequence[EventSeverity]) -> EventSeverity:
    return max(values, key=lambda s: s.rank) if values else EventSeverity.INFO


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _num(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        return _finite(float(text.strip().replace(",", "")))
    except ValueError:
        return None


def _bool(text: str | None) -> bool | None:
    if text is None:
        return None
    value = text.strip().lower()
    if value in ("1", "true", "y", "yes"):
        return True
    if value in ("0", "false", "n", "no"):
        return False
    return None


def _local(tag: Any) -> str:
    return str(tag).rsplit("}", 1)[-1]


def _child_text(el: Any, *path: str) -> str | None:
    """Text at a namespace-agnostic child path; ``value`` wrappers are followed."""
    node = el
    for name in path:
        node = next((c for c in list(node) if _local(c.tag) == name), None)
        if node is None:
            return None
    if node.text and node.text.strip():
        return node.text.strip()
    inner = next((c for c in list(node) if _local(c.tag) == "value"), None)
    if inner is not None and inner.text and inner.text.strip():
        return inner.text.strip()
    return None


_SERIES_ID = re.compile(r"S\d{9}")


def resolve_issuers(
    client: SecClient, query: EventQuery, report: SecFetchReport, lang: str
) -> list[IssuerGroup]:
    """Group held symbols by EDGAR identity. EDGAR's own ticker lists win; the
    query's ``SecurityInfo.cik`` / ``sec_series_id`` are used when a ticker is
    not listed there or the lists cannot be loaded."""
    groups: dict[str, IssuerGroup] = {}
    missing: list[str] = []
    unchecked: list[str] = []
    maps_ok = True
    for raw in sorted({s.strip().upper() for s in query.symbols if s.strip()}):
        identity = None
        if maps_ok:
            try:
                identity = client.lookup(raw)
            except ProviderError as exc:
                maps_ok = False
                report.notes.append(tr(MESSAGES["report.maps_failed"], lang, error=str(exc)))
        info: SecurityInfo | None = query.info.get(raw)
        if identity is not None:
            kind, cik, series, name = (
                identity.kind,
                identity.cik,
                identity.series_id,
                identity.name,
            )
        elif info is not None and info.sec_series_id and info.cik:
            series = info.sec_series_id.strip().upper()
            if not _SERIES_ID.fullmatch(series):
                missing.append(raw)  # the trust's CIK alone would mix in every other series
                continue
            kind, cik, name = "fund_series", info.cik, info.name
        elif info is not None and info.cik:
            kind, cik, series, name = "company", info.cik, None, info.name
        elif not maps_ok:
            unchecked.append(raw)
            continue
        else:
            missing.append(raw)
            continue
        try:
            cik = normalize_cik(cik)
        except ValueError:
            missing.append(raw)
            continue
        key = f"series:{series}" if kind == "fund_series" else f"cik:{cik}"
        group = groups.get(key)
        if group is None:
            groups[key] = IssuerGroup(
                kind=kind, cik=cik, series_id=series, name=name, symbols=[raw]
            )
        else:
            group.symbols.append(raw)
    if missing:
        report.not_covered.extend(missing)
        report.notes.append(tr(MESSAGES["report.not_covered"], lang, symbols=", ".join(missing)))
    if unchecked:
        report.not_checked.extend(unchecked)
        report.failures.append(
            tr(MESSAGES["report.not_checked"], lang, symbols=", ".join(unchecked))
        )
    report.issuers = len(groups)
    return list(groups.values())


def _issuer_failure(report: SecFetchReport, group: IssuerGroup, exc: Exception, lang: str) -> None:
    report.failures.append(tr(MESSAGES["report.failed"], lang, who=group.label, error=str(exc)))


def _raise_if_all_failed(report: SecFetchReport, attempted: int, ok: int, lang: str) -> None:
    """Symbols that could not even be looked up count as failed attempts."""
    attempted += len(report.not_checked)
    if attempted and not ok:
        raise SourceError(
            tr(MESSAGES["report.all_failed"], lang, errors=" ".join(report.failures)),
            retryable=True,
        )


# -- parsers -------------------------------------------------------------------


def parse_form4(xml: str) -> Form4Report:
    """Ownership XML (Form 4 / 4/A). Raises ``ValueError`` when it is not one."""
    try:
        root = SafeET.fromstring(_strip_xml_declaration(xml))
    except SafeET.ParseError as exc:
        raise ValueError(f"not XML: {exc}") from exc
    if _local(root.tag) != "ownershipDocument":
        raise ValueError("not an ownership document")
    owners: list[InsiderOwner] = []
    for owner in (c for c in root if _local(c.tag) == "reportingOwner"):
        name = _child_text(owner, "reportingOwnerId", "rptOwnerName")
        if not name:
            continue
        rel = next((c for c in owner if _local(c.tag) == "reportingOwnerRelationship"), None)

        def flag(tag: str, rel: Any = rel) -> bool:
            return bool(_bool(_child_text(rel, tag))) if rel is not None else False

        owners.append(
            InsiderOwner(
                name=name,
                cik=_child_text(owner, "reportingOwnerId", "rptOwnerCik"),
                is_director=flag("isDirector"),
                is_officer=flag("isOfficer"),
                officer_title=_child_text(rel, "officerTitle") if rel is not None else None,
                is_ten_percent_owner=flag("isTenPercentOwner"),
                is_other=flag("isOther"),
            )
        )
    transactions: list[InsiderTransaction] = []
    other: set[str] = set()
    table = next((c for c in root if _local(c.tag) == "nonDerivativeTable"), None)
    for row in list(table) if table is not None else []:
        if _local(row.tag) != "nonDerivativeTransaction":
            continue
        code = (_child_text(row, "transactionCoding", "transactionCode") or "").upper()
        if code not in ("P", "S"):
            if code:
                other.add(code)
            continue
        shares = _num(_child_text(row, "transactionAmounts", "transactionShares"))
        price = _num(_child_text(row, "transactionAmounts", "transactionPricePerShare"))
        transactions.append(
            InsiderTransaction(
                code=code,
                transaction_date=_date(_child_text(row, "transactionDate")),
                security_title=_child_text(row, "securityTitle"),
                shares=shares,
                price=price,
                value=_finite(round(shares * price, 2))
                if shares is not None and price is not None
                else None,
                acquired_disposed=_child_text(
                    row, "transactionAmounts", "transactionAcquiredDisposedCode"
                ),
                shares_owned_after=_num(
                    _child_text(row, "postTransactionAmounts", "sharesOwnedFollowingTransaction")
                ),
                direct_indirect=_child_text(row, "ownershipNature", "directOrIndirectOwnership"),
            )
        )
    derivatives = next((c for c in root if _local(c.tag) == "derivativeTable"), None)
    for row in list(derivatives) if derivatives is not None else []:
        code = (_child_text(row, "transactionCoding", "transactionCode") or "").upper()
        if code:
            other.add(code)  # option exercises etc.: recorded, never surfaced
    return Form4Report(
        document_type=_child_text(root, "documentType") or "4",
        period=_date(_child_text(root, "periodOfReport")),
        issuer_cik=_cik_or_none(_child_text(root, "issuer", "issuerCik")),
        owners=owners,
        plan_10b5_1=_bool(_child_text(root, "aff10b5One")),
        transactions=transactions,
        other_codes=sorted(other),
    )


def _cik_or_none(text: str | None) -> str | None:
    if not text:
        return None
    try:
        return normalize_cik(text)
    except ValueError:
        return None


def _strip_xml_declaration(xml: str) -> str:
    """The text is already decoded; a declared encoding would only confuse the parser."""
    return re.sub(r"^\s*<\?xml[^>]*\?>", "", xml, count=1)


def _date(text: str | None) -> date | None:
    if not text:
        return None
    try:
        return date.fromisoformat(text.strip()[:10])
    except ValueError:
        return None


_HOLDER_NAME_TAGS = frozenset({"reportingPersonName", "nameOfReportingPerson"})
_HOLDER_PCT_TAGS = frozenset({"classPercent", "percentOfClass", "percentOfClassRepresented"})
_HOLDER_SHARES_TAGS = frozenset(
    {"reportingPersonBeneficiallyOwnedAggregateNumberOfShares", "aggregateAmountOwned"}
)


def parse_schedule13(xml: str) -> list[HolderStake]:
    """Reporting persons and percent of class from a structured Schedule 13D/G
    (``primary_doc.xml``). Namespace-agnostic: a container that has a name
    child and a percent descendant is one reporting person. Verified on 13G
    (schema X0202); the 13D layout is assumed to follow the same pattern."""
    try:
        root = SafeET.fromstring(_strip_xml_declaration(xml))
    except SafeET.ParseError as exc:
        raise ValueError(f"not XML: {exc}") from exc
    stakes: dict[str, HolderStake] = {}
    for el in root.iter():
        children = list(el)
        name = next(
            (c.text.strip() for c in children if _local(c.tag) in _HOLDER_NAME_TAGS and c.text),
            None,
        )
        if not name:
            continue
        pct = shares = None
        for d in el.iter():
            tag = _local(d.tag)
            if pct is None and tag in _HOLDER_PCT_TAGS:
                pct = _num(d.text)
            if shares is None and tag in _HOLDER_SHARES_TAGS:
                shares = _num(d.text)
        if name not in stakes or (stakes[name].percent is None and pct is not None):
            stakes[name] = HolderStake(name=name, percent=pct, shares=shares)
    return list(stakes.values())


def schedule13_issuer_cik(xml: str) -> str | None:
    """CIK of the company whose shares a structured Schedule 13D/G reports on
    (``issuerInfo/issuerCik``). ``None`` when the document does not say."""
    try:
        root = SafeET.fromstring(_strip_xml_declaration(xml))
    except SafeET.ParseError as exc:
        raise ValueError(f"not XML: {exc}") from exc
    for el in root.iter():
        # Case-insensitive: the structured 13D layout is unverified ("issuerCIK"?).
        if _local(el.tag).lower() == "issuercik" and el.text and el.text.strip():
            return _cik_or_none(el.text.strip())
    return None


_CLASS_RE = re.compile(
    r"\)\s*:?\s*([^():]{3,200}?)\s*\(\s*Description of class of securities\s*\)", re.I
)
_DEBT_LIKE = re.compile(
    r"\b(notes?|debentures?|bonds?|warrants?|preferred|rights|due \d{4}|%)", re.I
)
_EQUITY_LIKE = re.compile(
    r"\b(common|ordinary|capital stock|shares of beneficial interest|american depositary"
    r"|beneficial interest|units?)\b",
    re.I,
)


def parse_delisting_class(text: str) -> tuple[str | None, Literal["equity", "other", "unknown"]]:
    """Class of security on a Form 25 and whether it is the common equity."""
    flat = " ".join(text.split())
    match = _CLASS_RE.search(flat)
    cls = " ".join(match.group(1).split()) if match else None
    if cls is None:
        return None, "unknown"
    # The leading noun decides: "Common Stock and Preferred Stock Purchase Rights"
    # is the common stock, "Warrants, each exercisable for one share of Common
    # Stock" is a warrant.
    debt = _DEBT_LIKE.search(cls)
    equity = _EQUITY_LIKE.search(cls)
    if debt and (equity is None or debt.start() < equity.start()):
        return cls, "other"
    if equity:
        return cls, "equity"
    return cls, "unknown"


def parse_error_correction_flag(cover: str) -> bool | None:
    """``DocumentFinStmtErrorCorrectionFlag`` from the XBRL cover page (R file)."""
    pos = cover.find("DocumentFinStmtErrorCorrectionFlag")
    if pos < 0:
        return None
    window = re.sub(r"<[^>]+>", " ", cover[pos : pos + 1500])
    match = re.search(
        r"\b(true|false)\b", window[len("DocumentFinStmtErrorCorrectionFlag") :], re.I
    )
    if not match:
        return None
    return match.group(1).lower() == "true"


def cover_report_name(filing_summary: str) -> str | None:
    """HtmlFileName of the cover report in ``FilingSummary.xml``."""
    try:
        root = SafeET.fromstring(_strip_xml_declaration(filing_summary))
    except SafeET.ParseError:
        return None
    reports = [el for el in root.iter() if _local(el.tag) == "Report"]
    for rep in reports:
        if (_child_text(rep, "MenuCategory") or "").lower() == "cover":
            return _child_text(rep, "HtmlFileName")
    for rep in reports:
        if (_child_text(rep, "Position") or "") == "1":
            return _child_text(rep, "HtmlFileName")
    return None


_OFFICER_LONG: dict[str, re.Pattern[str]] = {
    "CEO": re.compile(r"chief\s+executive\s+officer|principal\s+executive\s+officer", re.I),
    "CFO": re.compile(r"chief\s+financial\s+officer|principal\s+financial\s+officer", re.I),
}
_OFFICER_SHORT: dict[str, re.Pattern[str]] = {
    "CEO": re.compile(r"\bCEO\b"),
    "CFO": re.compile(r"\bCFO\b"),
}


def officer_roles_in_502(text: str) -> list[str]:
    """CEO / CFO mentions inside the Item 5.02 section (the whole text when the
    section heading cannot be found). A heuristic: a mention is not proof that
    the CEO or CFO is the person leaving or joining."""
    start = re.search(r"item\s*5\.02", text, re.I)
    section = text
    if start:
        rest = text[start.end() :]
        nxt = re.search(r"item\s*(?!5\.02)\d\.\d\d", rest, re.I)
        section = rest[: nxt.start()] if nxt else rest
    return [
        role
        for role in ("CEO", "CFO")
        if _OFFICER_LONG[role].search(section) or _OFFICER_SHORT[role].search(section)
    ]


# -- the filing source -------------------------------------------------------------


class _Budget:
    def __init__(self, limit: int):
        self.limit = limit
        self.used = 0
        self.denied = 0

    def take(self) -> bool:
        if self.used < self.limit:
            self.used += 1
            return True
        self.denied += 1
        return False


class SecEdgarSource:
    """Filings of held issuers and fund series -> events. See the module docstring."""

    name = SOURCE_NAME
    requires_consent = False

    def __init__(
        self,
        client: SecClient,
        *,
        lang: str = "en",
        exhibit_excerpt_chars: int = 1500,
        officer_check_chars: int = 60_000,
        insider_large_value: float = INSIDER_LARGE_VALUE,
        max_documents_per_issuer: int = 60,
        going_concern_index_lag_days: int = 3,
        check_going_concern: bool = True,
        check_restatement_flag: bool = True,
        submissions_max_age: timedelta = SUBMISSIONS_MAX_AGE,
        series_feed_count: int = 40,
    ):
        self.client = client
        self.lang = lang
        self.exhibit_excerpt_chars = exhibit_excerpt_chars
        self.officer_check_chars = officer_check_chars
        self.insider_large_value = insider_large_value
        self.max_documents_per_issuer = max_documents_per_issuer
        self.going_concern_index_lag_days = going_concern_index_lag_days
        self.check_going_concern = check_going_concern
        self.check_restatement_flag = check_restatement_flag
        self.submissions_max_age = submissions_max_age
        if series_feed_count not in ATOM_COUNTS:
            raise ValueError(f"series_feed_count must be one of {ATOM_COUNTS}")
        self.series_feed_count = series_feed_count
        self.last_report = SecFetchReport()

    # -- protocol ----------------------------------------------------------

    def fetch(self, query: EventQuery) -> list[Event]:
        report = SecFetchReport()
        self.last_report = report
        try:
            self.client.require_contact()
        except SecContactMissing as exc:
            raise SourceError(str(exc), retryable=False) from exc
        if query.start > query.end:
            return []
        groups = resolve_issuers(self.client, query, report, self.lang)
        events: list[Event] = []
        ok = 0
        for group in groups:
            try:
                if group.kind == "company":
                    events.extend(self._company_events(group, query, report))
                else:
                    events.extend(self._series_events(group, query, report))
                ok += 1
            except ProviderError as exc:
                _issuer_failure(report, group, exc, self.lang)
        _raise_if_all_failed(report, len(groups), ok, self.lang)
        return sorted(
            events, key=lambda e: (e.date, e.time or datetime.min.replace(tzinfo=UTC), e.id)
        )

    # -- companies -----------------------------------------------------------

    def _company_events(
        self, group: IssuerGroup, query: EventQuery, report: SecFetchReport
    ) -> list[Event]:
        subs = self.client.submissions(group.cik, max_age=self.submissions_max_age)
        if group.name is None and subs.name:
            group = group.model_copy(update={"name": subs.name})
        window = [f for f in subs.filings if query.start <= f.event_date <= query.end]
        budget = _Budget(self.max_documents_per_issuer)
        unparsed = 0
        going_concern = self._going_concern_hits(group, window, query)
        events: list[Event] = []
        for filing in window:  # newest first, so the budget goes to recent filings
            rule = classify_filing(filing.form)
            if rule is None:
                report.skipped_filings += 1
                continue
            status: str | None = None
            if rule.kind == "8-K":
                event = self._eight_k(filing, group, subs, budget)
            elif rule.kind == "form4":
                event, status = self._form4(filing, group, rule, budget)
            elif rule.kind == "schedule13":
                event, status = self._schedule13(filing, group, rule, budget)
            elif rule.kind == "delisting":
                event = self._delisting(filing, group, rule, budget)
            elif rule.kind == "periodic":
                event = self._periodic(filing, group, rule, budget, going_concern)
            else:
                event = self._simple(filing, group, rule)
            if status == "unparsed":
                unparsed += 1
            elif status == "other_issuer":
                # The held company is the reporting person on another company's
                # shares (EDGAR lists such filings under the filer's CIK too).
                report.skipped_filings += 1
            if event is None:
                continue
            if filing.is_amendment and "amends" not in event.payload:
                amends = self._find_original(filing, subs)
                if amends:
                    event.payload["amends"] = amends
            events.append(event)
        if budget.denied:
            report.notes.append(
                tr(
                    MESSAGES["report.budget"],
                    self.lang,
                    who=group.label,
                    count=budget.denied,
                    limit=budget.limit,
                )
            )
        if unparsed:
            report.notes.append(
                tr(MESSAGES["report.unparsed"], self.lang, who=group.label, count=unparsed)
            )
        return events

    def _series_events(
        self, group: IssuerGroup, query: EventQuery, report: SecFetchReport
    ) -> list[Event]:
        assert group.series_id is not None
        filings = self.client.series_filings(
            group.series_id, count=self.series_feed_count, max_age=self.submissions_max_age
        )
        if len(filings) >= self.series_feed_count:
            # A full page: filings older than the last entry may be missing.
            oldest = min(f.filing_date for f in filings)
            if oldest > query.start:
                report.notes.append(
                    tr(
                        MESSAGES["report.feed_partial"],
                        self.lang,
                        who=group.label,
                        oldest=oldest.isoformat(),
                    )
                )
        events: list[Event] = []
        for filing in filings:
            if not query.start <= filing.event_date <= query.end:
                continue
            rule = classify_filing(filing.form)
            if rule is None or rule.kind not in ("fund", "delisting"):
                report.skipped_filings += 1
                continue
            events.append(self._simple(filing, group, rule))
        return events

    # -- event construction ---------------------------------------------------------

    def _event(
        self,
        filing: SecFiling,
        group: IssuerGroup,
        *,
        type_: EventType,
        subtype: str,
        severity: EventSeverity,
        title: str,
        summary: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Event:
        base: dict[str, Any] = {
            "form": filing.form,
            "accession": filing.accession,
            "filing_date": filing.filing_date.isoformat(),
            "report_date": filing.report_date.isoformat() if filing.report_date else None,
            "amendment": filing.is_amendment,
            "primary_document_url": filing.primary_url,
        }
        if group.series_id:
            base["series_id"] = group.series_id
        base.update(payload or {})
        return Event.build(
            dedupe_key=f"sec:{filing.accession}",
            type=type_,
            subtype=subtype,
            severity=severity,
            symbol=group.symbols[0],
            symbols=list(group.symbols),
            cik=group.cik,
            date=filing.event_date,
            time=filing.acceptance,
            time_of_day=time_of_day_for(filing.acceptance)
            if filing.acceptance
            else TimeOfDay.UNKNOWN,
            date_status=DateStatus.CONFIRMED,
            title=title,
            summary=summary,
            url=filing.index_url,
            source=SOURCE_NAME,
            source_ref=filing.accession,
            licence=Licence.PUBLIC_DOMAIN,
            payload=base,
        )

    def _simple(self, filing: SecFiling, group: IssuerGroup, rule: FormRule) -> Event:
        key = rule.title_key
        if filing.is_amendment and f"{key}.amend" in MESSAGES:
            title = tr(
                MESSAGES[f"{key}.amend"], self.lang, who=group.label, form=filing.form, cls=""
            )
        else:
            title = tr(MESSAGES[key], self.lang, who=group.label, form=filing.form, cls="")
            if filing.is_amendment:
                title = tr(MESSAGES["amend.generic"], self.lang, title=title)
        return self._event(
            filing,
            group,
            type_=rule.type,
            subtype=canonical_form(filing.form),
            severity=rule.amendment_severity if filing.is_amendment else rule.severity,
            title=title,
        )

    # -- 8-K -------------------------------------------------------------------------

    def _eight_k(
        self, filing: SecFiling, group: IssuerGroup, subs: SecSubmissions, budget: _Budget
    ) -> Event | None:
        items = list(dict.fromkeys(filing.items))
        not_evaluated: dict[str, str] = {}
        surfaced: list[tuple[str, EventSeverity]] = []
        for item in items:
            if item in ITEM_SEVERITY:
                sev = ITEM_SEVERITY[item]
            elif item.startswith(HIDDEN_ITEM_PREFIXES):
                sev = None
            else:
                sev = UNKNOWN_ITEM_SEVERITY
            if sev is not None:
                surfaced.append((item, sev))
        if items and not surfaced:
            return None  # only hidden items (e.g. 9.01 alone)
        payload: dict[str, Any] = {"items": items}
        officer_roles: list[str] = []
        if any(item == OFFICER_ITEM for item, _ in surfaced):
            officer_roles, reason = self._officer_roles(filing, budget)
            payload["officer_roles"] = officer_roles
            if reason:
                not_evaluated["officer_roles"] = reason
            if officer_roles:
                surfaced = [
                    (item, S.HIGH if item == OFFICER_ITEM else sev) for item, sev in surfaced
                ]
        if any(item in EXCERPT_ITEMS for item, _ in surfaced):
            exhibit, reason = self._exhibit_excerpt(filing, budget)
            payload["exhibit"] = exhibit
            if reason:
                not_evaluated["exhibit"] = reason
        if not surfaced:
            not_evaluated["items"] = "not_listed"
        severity = max_severity([sev for _, sev in surfaced]) if surfaced else UNKNOWN_ITEM_SEVERITY
        top = next((item for item, sev in surfaced if sev == severity), None)
        if filing.is_amendment:
            severity = step_down(severity)
            amends = self._find_original(filing, subs)
            if amends:
                payload["amends"] = amends
        item_codes = [item for item, _ in surfaced]
        if "4.02" in item_codes:
            type_ = EventType.RESTATEMENT
        elif "3.01" in item_codes:
            type_ = EventType.DELISTING
        else:
            type_ = EventType.SEC_FILING
        if top is None:
            title = tr(MESSAGES["8k.no_items.title"], self.lang, who=group.label)
            summary = None
        else:
            item_text = self._item_title(top)
            if len(surfaced) > 1:
                item_text = tr(
                    MESSAGES["8k.more"], self.lang, item=item_text, more=len(surfaced) - 1
                )
            key = "8k.amend.title" if filing.is_amendment else "8k.title"
            title = tr(MESSAGES[key], self.lang, who=group.label, item=item_text)
            listed = "; ".join(f"{item} {self._item_title(item)}" for item in items)
            summary = tr(MESSAGES["8k.summary"], self.lang, items=listed)
            if officer_roles:
                roles = " / ".join(officer_roles)
                summary += tr(MESSAGES["8k.officer"], self.lang, roles=roles)
        if not_evaluated:
            payload["not_evaluated"] = not_evaluated
        subtype_form = "8-K/A" if filing.is_amendment else "8-K"
        return self._event(
            filing,
            group,
            type_=type_,
            subtype=f"{subtype_form}:{top}" if top else subtype_form,
            severity=severity,
            title=title,
            summary=summary,
            payload=payload,
        )

    def _item_title(self, item: str) -> str:
        text = ITEM_TITLES.get(item)
        if text is None and item.startswith(HIDDEN_ITEM_PREFIXES):
            return {"en": "Asset-Backed Securities", "zh": "资产支持证券"}.get(self.lang, "")
        return tr(text, self.lang) if text else item

    def _find_original(self, filing: SecFiling, subs: SecSubmissions) -> str | None:
        """The filing an amendment amends: the only earlier original of the same form
        with the same report date. ``None`` when that is not unique."""
        if filing.report_date is None:
            return None
        candidates = [
            f.accession
            for f in subs.filings
            if f.base_form == filing.base_form
            and not f.is_amendment
            and f.report_date == filing.report_date
            and f.filing_date <= filing.filing_date
            and f.accession != filing.accession
        ]
        return candidates[0] if len(candidates) == 1 else None

    def _officer_roles(self, filing: SecFiling, budget: _Budget) -> tuple[list[str], str | None]:
        if not filing.primary_url:
            return [], "no_primary_document"
        if not budget.take():
            return [], "document_limit"
        try:
            text = self.client.filing_text(filing.primary_url, self.officer_check_chars).text
        except ProviderError:
            return [], "fetch_failed"
        return officer_roles_in_502(text), None

    def _exhibit_excerpt(
        self, filing: SecFiling, budget: _Budget
    ) -> tuple[dict[str, Any] | None, str | None]:
        if not budget.take():
            return None, "document_limit"
        try:
            docs = self.client.filing_documents(filing.cik, filing.accession)
        except ProviderError:
            return None, "fetch_failed"
        exhibit = _press_release(docs)
        source = "exhibit"
        url = exhibit.url if exhibit else filing.primary_url
        if exhibit is None:
            source = "primary_document"
        if not url:
            return None, "no_document"
        try:
            text = self.client.filing_text(url, self.exhibit_excerpt_chars)
        except ProviderError:
            return None, "fetch_failed"
        return (
            {
                "source": source,
                "type": exhibit.type if exhibit else None,
                "url": text.url,
                "excerpt": text.text,
                "truncated": text.truncated,
                "total_chars": text.total_chars,
            },
            None,
        )

    # -- Form 4 --------------------------------------------------------------------------

    def _form4(
        self, filing: SecFiling, group: IssuerGroup, rule: FormRule, budget: _Budget
    ) -> tuple[Event | None, str | None]:
        """(event, status); status is ``"unparsed"`` (could not be read or parsed),
        ``"other_issuer"`` (a trade in another company's shares) or ``None``."""
        cached = self.client.cache_get("sec.form4", filing.accession)
        if cached is not None:
            parsed = Form4Report.model_validate(cached) if cached else None
        else:
            if not budget.take():
                return None, None  # counted by the budget note
            name = filing.raw_primary_document
            if not name.lower().endswith(".xml"):
                try:
                    docs = self.client.filing_documents(filing.cik, filing.accession)
                except ProviderError:
                    return None, "unparsed"
                name = next((d.name for d in docs if d.name.lower().endswith(".xml")), "")
                if not name:
                    self.client.cache_put("sec.form4", filing.accession, {})
                    return None, "unparsed"
            try:
                parsed = parse_form4(self.client.document(filing.cik, filing.accession, name))
            except ValueError:
                self.client.cache_put("sec.form4", filing.accession, {})
                return None, "unparsed"
            except ProviderError:
                return None, "unparsed"
            self.client.cache_put("sec.form4", filing.accession, parsed.model_dump(mode="json"))
        if parsed is None:
            return None, "unparsed"
        if parsed.issuer_cik is not None and parsed.issuer_cik != group.cik:
            return None, "other_issuer"
        if not parsed.transactions:
            return None, None
        return self._form4_event(filing, group, parsed), None

    def _form4_event(self, filing: SecFiling, group: IssuerGroup, parsed: Form4Report) -> Event:
        def totals(code: str) -> tuple[float, float | None]:
            rows = [t for t in parsed.transactions if t.code == code]
            shares = sum(t.shares or 0.0 for t in rows)
            values = [t.value for t in rows]
            value = (
                sum(v for v in values if v is not None)
                if all(v is not None for v in values)
                else None
            )
            return shares, value

        buy_shares, buy_value = totals("P")
        sell_shares, sell_value = totals("S")
        has_buy = any(t.code == "P" for t in parsed.transactions)
        has_sell = any(t.code == "S" for t in parsed.transactions)
        if has_buy and has_sell:
            code = "P" if (buy_value or 0.0) >= (sell_value or 0.0) else "S"
        else:
            code = "P" if has_buy else "S"
        large = self.insider_large_value
        if code == "P":
            severity = S.HIGH if (buy_value or 0.0) >= large else S.MEDIUM
            if parsed.plan_10b5_1:
                severity = step_down(severity)  # pre-scheduled plan purchase
        elif parsed.plan_10b5_1:
            severity = S.INFO
        else:
            severity = S.MEDIUM if (sell_value or 0.0) >= large else S.LOW
        if filing.is_amendment:
            severity = step_down(severity)
        owner = parsed.owners[0] if parsed.owners else None
        owner_name = " / ".join(o.name for o in parsed.owners) or tr(
            MESSAGES["role.insider"], self.lang
        )
        role = self._role(owner)
        shares, value = (buy_shares, buy_value) if code == "P" else (sell_shares, sell_value)
        value_text = (
            tr(MESSAGES["form4.value"], self.lang, amount=fmt_money(value)) if value else ""
        )
        title = tr(
            MESSAGES["form4.buy" if code == "P" else "form4.sell"],
            self.lang,
            who=group.label,
            owner=owner_name,
            role=role,
            shares=fmt_num(shares, 0),
            value=value_text,
        )
        if filing.is_amendment:
            title = tr(MESSAGES["form4.amend"], self.lang, title=title)
        plan_key = (
            "form4.summary.plan_unknown"
            if parsed.plan_10b5_1 is None
            else "form4.summary.plan"
            if parsed.plan_10b5_1
            else "form4.summary.no_plan"
        )
        payload = {
            "owners": [o.model_dump(mode="json") for o in parsed.owners],
            "transaction_code": code,
            "transactions": [t.model_dump(mode="json") for t in parsed.transactions],
            "purchase_shares": buy_shares if has_buy else None,
            "purchase_value": buy_value if has_buy else None,
            "sale_shares": sell_shares if has_sell else None,
            "sale_value": sell_value if has_sell else None,
            "plan_10b5_1": parsed.plan_10b5_1,
            "other_codes": parsed.other_codes,
        }
        if any(t.price is None for t in parsed.transactions):
            payload["not_evaluated"] = {"value": "price_missing"}
        subtype = f"form4/A:{code}" if filing.is_amendment else f"form4:{code}"
        return self._event(
            filing,
            group,
            type_=EventType.INSIDER_TRADE,
            subtype=subtype,
            severity=severity,
            title=title,
            summary=tr(MESSAGES[plan_key], self.lang),
            payload=payload,
        )

    def _role(self, owner: InsiderOwner | None) -> str:
        if owner is None:
            return tr(MESSAGES["role.insider"], self.lang)
        if owner.is_officer and owner.officer_title:
            return owner.officer_title
        if owner.is_director:
            return tr(MESSAGES["role.director"], self.lang)
        if owner.is_ten_percent_owner:
            return tr(MESSAGES["role.ten_percent"], self.lang)
        return tr(MESSAGES["role.insider"], self.lang)

    # -- Schedule 13D / 13G ----------------------------------------------------------------

    def _schedule13(
        self, filing: SecFiling, group: IssuerGroup, rule: FormRule, budget: _Budget
    ) -> tuple[Event | None, str | None]:
        """(event, status); status ``"other_issuer"`` when the structured document
        shows the filing is about another company's shares (the held company is
        the reporting person)."""
        stakes: list[HolderStake] | None = None
        issuer_cik: str | None = None
        reason: str | None = None
        name = filing.raw_primary_document
        if not name.lower().endswith(".xml"):
            reason = "not_structured"  # pre-2024 HTML / text filing
        else:
            cached = self.client.cache_get("sec.schedule13", filing.accession)
            if isinstance(cached, dict):
                stakes = [HolderStake.model_validate(s) for s in cached.get("holders") or []]
                issuer_cik = cached.get("issuer_cik")
            elif budget.take():
                try:
                    xml = self.client.document(filing.cik, filing.accession, name)
                    stakes = parse_schedule13(xml)
                    issuer_cik = schedule13_issuer_cik(xml)
                    self.client.cache_put(
                        "sec.schedule13",
                        filing.accession,
                        {
                            "issuer_cik": issuer_cik,
                            "holders": [s.model_dump(mode="json") for s in stakes],
                        },
                    )
                except ValueError:
                    reason = "unparsed"
                except ProviderError:
                    reason = "fetch_failed"
            else:
                reason = "document_limit"
        if issuer_cik is not None and issuer_cik != group.cik:
            return None, "other_issuer"
        # Without the structured cover page the subject company is not known: the
        # held company may be the holder rather than the issuer.
        subject_reason = None if issuer_cik is not None else reason or "issuer_missing"
        first = stakes[0] if stakes else None
        holder = first.name if first else tr(MESSAGES["holder.unknown"], self.lang)
        activist = filing.base_form == "SC 13D"
        key = ("13d" if activist else "13g") + (".amend" if filing.is_amendment else "")
        pct = ""
        if first is not None and first.percent is not None:
            pct_key = "pct.paren" if filing.is_amendment else "pct.of"
            pct = tr(MESSAGES[pct_key], self.lang, pct=f"{first.percent:.2f}%")
        elif reason is None:
            reason = "percent_missing"
        payload: dict[str, Any] = {
            "holders": [s.model_dump(mode="json") for s in stakes or []],
            "percent_of_class": first.percent if first else None,
        }
        not_evaluated: dict[str, str] = {}
        if reason:
            not_evaluated["holders"] = reason
        if subject_reason:
            not_evaluated["subject_company"] = subject_reason
        if not_evaluated:
            payload["not_evaluated"] = not_evaluated
        event = self._event(
            filing,
            group,
            type_=rule.type,
            subtype=canonical_form(filing.form).replace("SC ", "SCHEDULE ", 1),
            severity=rule.amendment_severity if filing.is_amendment else rule.severity,
            title=tr(MESSAGES[key], self.lang, who=group.label, holder=holder, pct=pct),
            payload=payload,
        )
        return event, None

    # -- Form 25 -----------------------------------------------------------------------------

    def _delisting(
        self, filing: SecFiling, group: IssuerGroup, rule: FormRule, budget: _Budget
    ) -> Event:
        cls: str | None = None
        kind: Literal["equity", "other", "unknown"] = "unknown"
        reason: str | None = None
        if not filing.primary_url:
            reason = "no_primary_document"
        elif budget.take():
            try:
                text = self.client.filing_text(filing.primary_url, 20_000).text
                cls, kind = parse_delisting_class(text)
            except ProviderError:
                reason = "fetch_failed"
        else:
            reason = "document_limit"
        severity = rule.severity if kind != "other" else S.LOW
        if filing.is_amendment:
            severity = step_down(severity)
        cls_part = tr(MESSAGES["delist.class"], self.lang, cls=cls) if cls else ""
        key = "delist.amend" if filing.is_amendment else "delist"
        payload: dict[str, Any] = {"security_class": cls, "security_class_kind": kind}
        if reason:
            payload["not_evaluated"] = {"security_class": reason}
        return self._event(
            filing,
            group,
            type_=EventType.DELISTING,
            subtype=canonical_form(filing.form),
            severity=severity,
            title=tr(MESSAGES[key], self.lang, who=group.label, form=filing.form, cls=cls_part),
            summary=tr(MESSAGES[f"delist.summary.{kind}"], self.lang),
            payload=payload,
        )

    # -- 10-K / 10-Q -------------------------------------------------------------------------

    def _going_concern_hits(
        self, group: IssuerGroup, window: list[SecFiling], query: EventQuery
    ) -> dict[str, bool | None]:
        """accession -> True (phrase found) / False (not found) / None (not evaluated)."""
        if not self.check_going_concern:
            return {}
        periodic = [f for f in window if f.form.upper() in GOING_CONCERN_FORMS]
        result: dict[str, bool | None] = {}
        pending: list[SecFiling] = []
        for filing in periodic:
            cached = self.client.cache_get("sec.going_concern", filing.accession)
            if cached is not None:
                result[filing.accession] = bool(cached)
            else:
                pending.append(filing)
        if not pending:
            return result
        start = min(f.filing_date for f in pending) - timedelta(days=1)
        end = max(f.filing_date for f in pending) + timedelta(days=1)
        try:
            hits, _ = self.client.full_text_search(
                GOING_CONCERN_QUERY,
                forms=GOING_CONCERN_FORMS,
                ciks=[group.cik],
                start=start,
                end=end,
            )
        except ProviderError:
            for filing in pending:
                result[filing.accession] = None
            return result
        found = {h.accession for h in hits}
        lag = timedelta(days=self.going_concern_index_lag_days)
        for filing in pending:
            hit = filing.accession in found
            result[filing.accession] = hit
            # A miss on a fresh filing may be index lag: only cache settled answers.
            if hit or query.today - filing.filing_date >= lag:
                self.client.cache_put("sec.going_concern", filing.accession, hit)
        return result

    def _restatement_flag(
        self, filing: SecFiling, budget: _Budget
    ) -> tuple[bool | None, str | None]:
        cached = self.client.cache_get("sec.error_correction", filing.accession)
        if cached is not None:
            return cached.get("flag"), cached.get("reason")
        if not filing.is_xbrl:
            return None, "no_xbrl"
        if not budget.take():
            return None, "document_limit"
        try:
            summary = self.client.document(filing.cik, filing.accession, "FilingSummary.xml")
            cover = cover_report_name(summary)
            if not cover:
                outcome: dict[str, Any] = {"flag": None, "reason": "no_cover_report"}
            else:
                flag = parse_error_correction_flag(
                    self.client.document(filing.cik, filing.accession, cover)
                )
                outcome = {"flag": flag, "reason": None if flag is not None else "flag_absent"}
        except ProviderError:
            return None, "fetch_failed"
        self.client.cache_put("sec.error_correction", filing.accession, outcome)
        return outcome["flag"], outcome["reason"]

    def _periodic(
        self,
        filing: SecFiling,
        group: IssuerGroup,
        rule: FormRule,
        budget: _Budget,
        going_concern: dict[str, bool | None],
    ) -> Event:
        not_evaluated: dict[str, str] = {}
        payload: dict[str, Any] = {}
        type_, severity = (
            rule.type,
            rule.amendment_severity if filing.is_amendment else rule.severity,
        )
        key = "periodic.amend" if filing.is_amendment else "periodic"
        summary = None
        if self.check_restatement_flag and filing.base_form in RESTATEMENT_FLAG_FORMS:
            flag, reason = self._restatement_flag(filing, budget)
            payload["error_correction_flag"] = flag
            if reason:
                not_evaluated["error_correction_flag"] = reason
            if flag:
                type_, severity, key = (
                    EventType.RESTATEMENT,
                    RESTATEMENT_FLAG_SEVERITY,
                    "restatement.flag",
                )
        if self.check_going_concern and filing.form.upper() in GOING_CONCERN_FORMS:
            hit = going_concern.get(filing.accession)
            payload["going_concern_text"] = hit
            if hit is None:
                not_evaluated["going_concern"] = "search_failed"
            elif (
                hit
                and GOING_CONCERN_SEVERITY.rank >= severity.rank
                and type_ is not EventType.RESTATEMENT
            ):
                type_, severity, key = (
                    EventType.GOING_CONCERN,
                    GOING_CONCERN_SEVERITY,
                    "going_concern",
                )
                summary = tr(MESSAGES["going_concern.summary"], self.lang)
        if not_evaluated:
            payload["not_evaluated"] = not_evaluated
        return self._event(
            filing,
            group,
            type_=type_,
            subtype=canonical_form(filing.form),
            severity=severity,
            title=tr(MESSAGES[key], self.lang, who=group.label, form=filing.form),
            summary=summary,
            payload=payload,
        )


def _press_release(docs: Sequence[FilingDocument]) -> FilingDocument | None:
    """The first EX-99 exhibit (EX-99.1 before EX-99.2), text formats only."""
    exhibits = [
        d
        for d in docs
        if d.type.startswith("EX-99") and d.name.lower().endswith((".htm", ".html", ".txt"))
    ]
    if not exhibits:
        exhibits = [
            d
            for d in docs
            if re.search(r"ex-?99", d.name, re.I)
            and d.name.lower().endswith((".htm", ".html", ".txt"))
        ]

    def order(d: FilingDocument) -> tuple[float, int]:
        match = re.search(r"99[._-]?(\d+)", d.type or d.name)
        return (float(match.group(1)) if match else 0.0, d.sequence or 0)

    return min(exhibits, key=order) if exhibits else None


# -- earnings cadence ------------------------------------------------------------------------


def earnings_issuer_id(symbols: Sequence[str], info: dict[str, SecurityInfo]) -> str:
    """``{cik or symbol}`` part of the earnings dedupe key: the CIK when the
    query's classification knows it for any of the symbols, else the first
    symbol. Every earnings source must apply the same rule so rows merge."""
    for sym in symbols:
        sec_info = info.get(sym)
        if sec_info is not None and sec_info.cik:
            try:
                return normalize_cik(sec_info.cik)
            except ValueError:
                continue
    return symbols[0].upper()


def earnings_dedupe_key(issuer_id: str, fiscal_period: str) -> str:
    return f"earn:{issuer_id}:{fiscal_period}"


def _month_end(year: int, month: int) -> date:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    return nxt - timedelta(days=1)


def fiscal_quarter_ends(fiscal_year_end: str | None, years: range) -> tuple[list[date], str]:
    """Quarter-end dates for the given calendar years and the basis used.

    ``fiscal_year_end`` is EDGAR's ``MMDD``. 52/53-week years end on varying days
    near a month end, so a day of 28 or more is treated as the end of that month
    and a day of 7 or less as the end of the previous month ("0102" = December).
    Without it, calendar quarters are assumed and the basis says so.
    """
    if fiscal_year_end and re.fullmatch(r"\d{4}", fiscal_year_end):
        month, day = int(fiscal_year_end[:2]), int(fiscal_year_end[2:])
        basis = f"fiscal_year_end:{fiscal_year_end}"
        if not (1 <= month <= 12 and 1 <= day <= 31):
            month, day, basis = 12, 31, "calendar_assumed"
    else:
        month, day, basis = 12, 31, "calendar_assumed"
    if day <= 7:
        month, day = (month - 2) % 12 + 1, 31
    months = sorted({(month - 1 - 3 * k) % 12 + 1 for k in range(4)})
    ends: list[date] = []
    for year in years:
        for m in months:
            last = _month_end(year, m)
            ends.append(last if day >= 28 else last.replace(day=min(day, last.day)))
    return sorted(ends), basis


def fiscal_period_for(release: date, fiscal_year_end: str | None) -> tuple[date, str]:
    """Quarter end a results release reports on: the latest quarter end before
    the release date. Returns (quarter end, basis)."""
    ends, basis = fiscal_quarter_ends(fiscal_year_end, range(release.year - 1, release.year + 1))
    return max(d for d in ends if d < release), basis


def next_quarter_end(quarter_end: date, fiscal_year_end: str | None) -> date:
    ends, _ = fiscal_quarter_ends(fiscal_year_end, range(quarter_end.year, quarter_end.year + 2))
    return min(d for d in ends if d > quarter_end)


class EarningsRelease(Model):
    """One 8-K Item 2.02 results release."""

    accession: str
    accepted: datetime | None
    day: date  # exchange-local
    time_of_day: TimeOfDay
    quarter_end: date
    url: str


class EarningsSecCadenceSource:
    """Earnings occurred / estimated from the issuer's own 8-K Item 2.02 history."""

    name = CADENCE_SOURCE_NAME
    requires_consent = False

    def __init__(
        self,
        client: SecClient,
        *,
        lang: str = "en",
        submissions_max_age: timedelta = SUBMISSIONS_MAX_AGE,
        max_future_quarters: int = 4,
    ):
        self.client = client
        self.lang = lang
        self.submissions_max_age = submissions_max_age
        self.max_future_quarters = max_future_quarters
        self.last_report = SecFetchReport()

    def fetch(self, query: EventQuery) -> list[Event]:
        report = SecFetchReport()
        self.last_report = report
        try:
            self.client.require_contact()
        except SecContactMissing as exc:
            raise SourceError(str(exc), retryable=False) from exc
        if query.start > query.end:
            return []
        groups = resolve_issuers(self.client, query, report, self.lang)
        companies = [g for g in groups if g.kind == "company"]
        events: list[Event] = []
        ok = 0
        for group in companies:
            try:
                subs = self.client.submissions(group.cik, max_age=self.submissions_max_age)
            except ProviderError as exc:
                _issuer_failure(report, group, exc, self.lang)
                continue
            ok += 1
            found = self.events_for(group, subs, query)
            if found is None:
                report.notes.append(tr(MESSAGES["report.no_releases"], self.lang, who=group.label))
            else:
                events.extend(found)
        _raise_if_all_failed(report, len(companies), ok, self.lang)
        return sorted(events, key=lambda e: (e.date, e.id))

    def releases(self, subs: SecSubmissions) -> list[EarningsRelease]:
        """8-K (not 8-K/A) filings with item 2.02, oldest first."""
        out: list[EarningsRelease] = []
        for f in subs.filings:
            if f.base_form != "8-K" or f.is_amendment or "2.02" not in f.items:
                continue
            day = f.event_date
            quarter_end, _ = fiscal_period_for(day, subs.fiscal_year_end)
            out.append(
                EarningsRelease(
                    accession=f.accession,
                    accepted=f.acceptance,
                    day=day,
                    time_of_day=time_of_day_for(f.acceptance)
                    if f.acceptance
                    else TimeOfDay.UNKNOWN,
                    quarter_end=quarter_end,
                    url=f.index_url,
                )
            )
        return sorted(out, key=lambda r: (r.day, r.accepted or datetime.min.replace(tzinfo=UTC)))

    def events_for(
        self, group: IssuerGroup, subs: SecSubmissions, query: EventQuery
    ) -> list[Event] | None:
        """Events for one issuer; ``None`` when it has no Item 2.02 history."""
        releases = self.releases(subs)
        if not releases:
            return None
        _, basis = fiscal_quarter_ends(subs.fiscal_year_end, range(2000, 2001))
        issuer_id = earnings_issuer_id(group.symbols, query.info)
        label = group.label
        by_period: dict[str, list[EarningsRelease]] = {}
        for rel in releases:
            by_period.setdefault(f"{rel.quarter_end:%Y-%m}", []).append(rel)
        events: list[Event] = []
        for period, rels in by_period.items():
            first = rels[0]
            if not query.start <= first.day <= query.end:
                continue
            events.append(
                Event.build(
                    dedupe_key=earnings_dedupe_key(issuer_id, period),
                    type=EventType.EARNINGS,
                    subtype="8-K:2.02",
                    severity=S.MEDIUM,
                    symbol=group.symbols[0],
                    symbols=list(group.symbols),
                    cik=group.cik,
                    date=first.day,
                    time=first.accepted,
                    time_of_day=first.time_of_day,
                    date_status=DateStatus.OCCURRED,
                    title=tr(MESSAGES["earn.occurred"], self.lang, who=label, period=period),
                    url=first.url,
                    source=CADENCE_SOURCE_NAME,
                    source_ref=first.accession,
                    licence=Licence.PUBLIC_DOMAIN,
                    payload={
                        "fiscal_period": period,
                        "quarter_end": first.quarter_end.isoformat(),
                        "fiscal_period_basis": basis,
                        "accession": first.accession,
                        "releases": [r.accession for r in rels],
                        "eps_actual": None,
                        "eps_basis": None,
                    },
                )
            )
        events.extend(self._estimates(group, subs, releases, by_period, issuer_id, basis, query))
        return events

    def _estimates(
        self,
        group: IssuerGroup,
        subs: SecSubmissions,
        releases: list[EarningsRelease],
        by_period: dict[str, list[EarningsRelease]],
        issuer_id: str,
        basis: str,
        query: EventQuery,
    ) -> list[Event]:
        # The first release of the latest reported quarter (a later 2.02 for the
        # same quarter, such as an update, is not the cadence anchor).
        latest = by_period[max(by_period)][0]
        recent_tods = {r.time_of_day for r in releases[-4:]}
        usual_tod = recent_tods.pop() if len(recent_tods) == 1 else TimeOfDay.UNKNOWN
        events: list[Event] = []
        quarter_end = latest.quarter_end
        for k in range(1, self.max_future_quarters + 1):
            quarter_end = next_quarter_end(quarter_end, subs.fiscal_year_end)
            period = f"{quarter_end:%Y-%m}"
            last_year = f"{quarter_end.year - 1}-{quarter_end.month:02d}"
            base_rels = by_period.get(last_year)
            if base_rels:
                base = base_rels[0]
                day = base.day + timedelta(days=364)  # 52 weeks: same weekday
                method, basis_key = "same_quarter_last_year", "earn.basis.same_quarter"
            else:
                base = latest
                day = latest.day + timedelta(weeks=13 * k)
                method, basis_key = "last_release_plus_13_weeks", "earn.basis.thirteen_weeks"
            if day > query.end:
                break
            if day < query.start:
                continue
            overdue = day < query.today
            summary = tr(MESSAGES[basis_key], self.lang, base=base.day.isoformat())
            if overdue:
                summary += tr(MESSAGES["earn.overdue"], self.lang)
            events.append(
                Event.build(
                    dedupe_key=earnings_dedupe_key(issuer_id, period),
                    type=EventType.EARNINGS,
                    severity=S.MEDIUM,
                    symbol=group.symbols[0],
                    symbols=list(group.symbols),
                    cik=group.cik,
                    date=day,
                    time_of_day=usual_tod,
                    date_status=DateStatus.ESTIMATED,
                    title=tr(
                        MESSAGES["earn.estimated"], self.lang, who=group.label, day=day.isoformat()
                    ),
                    summary=summary,
                    url=base.url,
                    source=CADENCE_SOURCE_NAME,
                    source_ref=f"estimate:{period}",
                    licence=Licence.PUBLIC_DOMAIN,
                    payload={
                        "fiscal_period": period,
                        "quarter_end": quarter_end.isoformat(),
                        "fiscal_period_basis": basis,
                        "method": method,
                        "based_on_accession": base.accession,
                        "based_on_date": base.day.isoformat(),
                        "overdue": overdue,
                        "flags": ["estimated"],
                    },
                )
            )
        return events
