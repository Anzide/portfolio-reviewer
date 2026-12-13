"""Runner for all housekeeping checks, plus the inputs and helpers the non-tax
checks share.

``run_all(ctx)`` runs every registered check (tax and non-tax) through
``base.run_checks`` and orders the output for the reader: results by severity
(critical first), then by deadline (soonest first, none last), then by check id;
"not evaluated" records by check id.

Supplementary inputs
--------------------
``HousekeepingContext`` (``base.py``) carries the snapshot, history and market
data. The options, dividends, margin, cash, concentration and corporate-action
checks need a few more inputs that it does not have yet: the account type (from
the broker data, or from the account settings where that leaves it unknown), the
margin values IBKR only publishes through TWS / Client Portal (Flex has none of
them, research 5.1), the risk report's clusters, the thesis records, the
listing directory and so on. They travel in ``HousekeepingExtras`` on a
``ReviewContext``, a subclass of ``HousekeepingContext``::

    ctx = ReviewContext(snapshot=snap, as_of=snap.as_of, ...,
                        extras=HousekeepingExtras(account=AccountProfile(capability="margin")))
    report = run_all(ctx)

Every field of ``HousekeepingExtras`` is optional. A check that needs a missing
one records ``NotEvaluated`` with the reason; it never estimates a number the
broker did not supply (margin values in particular). A plain
``HousekeepingContext`` works too: ``extras_of(ctx)`` then returns empty extras.

Trading calendar
----------------
Trading days are weekdays that are not regular NYSE full-day holidays
(``events.distributions.us_market_holidays``) and not in
``HousekeepingExtras.market_closures`` (special closures such as national days
of mourning, which no formula knows). Early closes are not modelled; texts that
give a cut-off time say it is earlier on early-close days.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator

from ...events.distributions import us_market_holidays
from ...i18n import Text, fmt_money, join_sentences
from ...models import AssetClass, Model, PortfolioSnapshot, Position
from ...thesis.models import Thesis
from ..exposure import DEFAULT_CASH_LIKE_SYMBOLS
from .base import (
    HousekeepingContext,
    HousekeepingReport,
    NotEvaluated,
    NotEvaluatedReason,
    run_checks,
)

# -- supplementary inputs ----------------------------------------------------

AccountCapability = Literal["cash", "margin"]
AccountKind = Literal["cash", "margin", "ira_cash", "ira_margin"]


class AccountProfile(Model):
    """What kind of account this is. From IBKR Flex ``AccountInformation``
    (``accountCapabilities``, ``customerType``, ``ibEntity``) or the user."""

    capability: AccountCapability | None = None  # None = unknown
    is_ira: bool | None = None  # None = unknown; the tax profile "us_ira" also means IRA
    ib_entity: str | None = None  # e.g. "IBLLC-US"; decides whether PDT rules apply
    customer_type: str | None = None  # broker wording, e.g. "IRA Roth New"


class MarginValues(Model):
    """Margin values that only the broker's live APIs (TWS ``reqAccountSummary``,
    Client Portal) or the user can supply. Base currency. ``None`` = not supplied.
    ``AccountSummary`` already carries net liquidation, excess liquidity,
    maintenance margin, available funds and gross position value."""

    equity_with_loan: float | None = Field(default=None, allow_inf_nan=False)
    sma: float | None = Field(default=None, allow_inf_nan=False)
    look_ahead_excess_liquidity: float | None = Field(default=None, allow_inf_nan=False)
    post_expiration_excess: float | None = Field(default=None, allow_inf_nan=False)
    day_trades_remaining: int | None = None  # -1 = unlimited
    observed_at: datetime | None = None  # when the values were read (timezone-aware)
    source: str | None = None  # "tws", "client_portal", "manual"

    @field_validator("observed_at")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        # A naive time would be read in the machine's own time zone, so the same
        # input could give a different severity on another machine.
        if value is not None and value.tzinfo is None:
            raise ValueError("observed_at must be timezone-aware")
        return value


class InterestRates(Model):
    """Annual rates as fractions. ``None`` = unknown; interest estimates are then
    left out and the text says so."""

    margin_loan_rate: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cash_rate: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class ClusterInput(Model):
    """One group of holdings that behave as one bet, from the risk report
    (``RiskReport.clusters``), a sector grouping or a user tag."""

    name: str  # shown to the user, e.g. "Semiconductors" or "Cluster 1"
    members: list[str]  # market symbols
    mean_correlation: float | None = Field(default=None, allow_inf_nan=False)
    source: str = "risk"  # "risk", "sector", "user"


class TradingHalt(Model):
    """One item of the Nasdaq Trader halts feed for a held symbol."""

    symbol: str
    halt_date: date
    reason_code: str | None = None
    resumed: bool = False  # ``ResumptionTradeTime`` present


class ListingData(Model):
    """Listing status from the Nasdaq Trader symbol directory, prepared by the
    engine. Symbols are matched by CUSIP / conid before they get here, so share
    classes spelled differently (``BF.B`` / ``BF B``) are already one symbol."""

    directory_date: date
    # Held symbols found in an earlier directory file (only these can "disappear";
    # OTC and foreign listings are never in the directory).
    previously_listed: list[str] = Field(default_factory=list)
    # Consecutive daily directory files, up to ``directory_date``, a symbol has been
    # missing from. Only previously listed symbols need an entry.
    missing_days: dict[str, int] = Field(default_factory=dict)
    halts: list[TradingHalt] = Field(default_factory=list)


# S&P 500 and US total-market trackers: exempt from single-name limits (research 7.1).
DEFAULT_BROAD_INDEX_SYMBOLS: tuple[str, ...] = (
    "IVV",
    "ITOT",
    "SCHB",
    "SCHX",
    "SPLG",
    "SPTM",
    "SPY",
    "VOO",
    "VTI",
)


class HousekeepingExtras(Model):
    """Inputs of the non-tax checks that ``HousekeepingContext`` does not carry.
    Every field is optional; see the module docstring."""

    account: AccountProfile = Field(default_factory=AccountProfile)
    margin: MarginValues = Field(default_factory=MarginValues)
    rates: InterestRates = Field(default_factory=InterestRates)
    # Cash at the end of the day that has settled (Flex Cash Report
    # ``endingSettledCash``), base currency. Interest is computed on it.
    settled_cash: float | None = Field(default=None, allow_inf_nan=False)
    # Delta-adjusted exposure per instrument key in base currency, e.g.
    # ``{p.key: p.exposure_base for p in exposure_report.positions}``. Options
    # missing here are valued from their own mark (implied volatility).
    position_exposures: dict[str, float | None] | None = None
    clusters: list[ClusterInput] | None = None  # None = the risk report was not run
    theses: list[Thesis] | None = None  # None = thesis records not loaded
    # Last time each thesis was reviewed (thesis id -> date), e.g. from ThesisCheck rows.
    thesis_last_reviewed: dict[str, date] = Field(default_factory=dict)
    cash_like_symbols: list[str] = Field(default_factory=lambda: list(DEFAULT_CASH_LIKE_SYMBOLS))
    broad_index_symbols: list[str] = Field(
        default_factory=lambda: list(DEFAULT_BROAD_INDEX_SYMBOLS)
    )
    market_closures: list[date] = Field(default_factory=list)  # extra full-day closures
    previous_snapshot: PortfolioSnapshot | None = None  # the last snapshot before this one
    listing: ListingData | None = None
    # Instructions on file for expiring options (Flex "Pending Exercises"):
    # instrument key -> "exercise" | "lapse".
    exercise_instructions: dict[str, str] | None = None
    syep_enrolled: bool | None = None  # Stock Yield Enhancement Program; None = unknown
    # Withholding rate on US dividends under the user's tax treaty (fraction,
    # e.g. 0.15), for non-US accounts. None = not set; the withholding check is
    # then not evaluated.
    treaty_withholding_rate: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)


@dataclass(kw_only=True)
class ReviewContext(HousekeepingContext):
    """``HousekeepingContext`` plus the supplementary inputs."""

    extras: HousekeepingExtras = field(default_factory=HousekeepingExtras)


_EMPTY_EXTRAS = HousekeepingExtras()


def extras_of(ctx: HousekeepingContext) -> HousekeepingExtras:
    """The supplementary inputs of ``ctx`` (empty for a plain context)."""
    value = getattr(ctx, "extras", None)
    return value if isinstance(value, HousekeepingExtras) else _EMPTY_EXTRAS


def account_kind(ctx: HousekeepingContext) -> AccountKind | None:
    """Cash / margin / IRA cash / IRA margin, or ``None`` when the capability
    is unknown. An account with tax profile ``us_ira`` counts as an IRA."""
    acct = extras_of(ctx).account
    if acct.capability is None:
        return None
    ira = acct.is_ira if acct.is_ira is not None else ctx.tax_profile == "us_ira"
    if ira:
        return "ira_cash" if acct.capability == "cash" else "ira_margin"
    return acct.capability


def is_ira(ctx: HousekeepingContext) -> bool:
    acct = extras_of(ctx).account
    return acct.is_ira if acct.is_ira is not None else ctx.tax_profile == "us_ira"


# -- trading calendar --------------------------------------------------------


@lru_cache(maxsize=64)
def _holidays(year: int) -> frozenset[date]:
    return frozenset(us_market_holidays(year))


class TradingCalendar:
    """US equity trading days: weekdays minus regular NYSE holidays minus
    ``closures``."""

    def __init__(self, closures: Iterable[date] = ()) -> None:
        self.closures = frozenset(closures)

    def is_trading_day(self, day: date) -> bool:
        return day.weekday() < 5 and day not in _holidays(day.year) and day not in self.closures

    def next_trading_day(self, day: date) -> date:
        """First trading day strictly after ``day``."""
        d = day + timedelta(days=1)
        while not self.is_trading_day(d):
            d += timedelta(days=1)
        return d

    def previous_trading_day(self, day: date) -> date:
        """Last trading day strictly before ``day``."""
        d = day - timedelta(days=1)
        while not self.is_trading_day(d):
            d -= timedelta(days=1)
        return d

    def add_trading_days(self, day: date, n: int) -> date:
        d = day
        for _ in range(n):
            d = self.next_trading_day(d)
        return d

    def trading_days_until(self, start: date, end: date) -> int:
        """Trading days in ``(start, end]``; 0 when ``end <= start``. Seen from a
        Saturday, the following Friday is 5 trading days away."""
        if end <= start:
            return 0
        count = 0
        d = start
        while d < end:
            d += timedelta(days=1)
            if self.is_trading_day(d):
                count += 1
        return count


def calendar(ctx: HousekeepingContext) -> TradingCalendar:
    return ctx.memo("trading_calendar", lambda: TradingCalendar(extras_of(ctx).market_closures))


# -- prices ------------------------------------------------------------------


@dataclass(frozen=True)
class Spot:
    value: float
    day: date | None  # the close's date; None for a position mark
    source: Literal["close", "position_mark", "last_close"]


def spot(ctx: HousekeepingContext, symbol: str, max_gap_days: int = 7) -> Spot | None:
    """Underlying price at ``as_of``: the close on ``as_of``, else the mark of a
    held stock or ETF position in it (the snapshot is at ``as_of``), else the
    last close within ``max_gap_days`` before."""
    sym = symbol.upper()
    value = ctx.close_on(sym, ctx.as_of)
    if value is not None and value > 0:
        return Spot(float(value), ctx.as_of, "close")
    for p in ctx.snapshot.positions:
        inst = p.instrument
        if (
            inst.asset_class in (AssetClass.STOCK, AssetClass.ETF, AssetClass.FUND)
            and inst.symbol.upper() == sym
            and p.mark_price > 0
        ):
            return Spot(float(p.mark_price), None, "position_mark")
    series = ctx.closes.get(sym, {})
    for back in range(1, max_gap_days + 1):
        day = ctx.as_of - timedelta(days=back)
        value = series.get(day)
        if value is not None and value > 0:
            return Spot(float(value), day, "last_close")
    return None


def stock_quantity(ctx: HousekeepingContext, symbol: str) -> float:
    """Shares held of ``symbol`` (signed) as stock, ETF or fund."""
    sym = symbol.upper()
    return sum(
        p.quantity
        for p in ctx.snapshot.positions
        if p.instrument.asset_class in (AssetClass.STOCK, AssetClass.ETF, AssetClass.FUND)
        and p.instrument.symbol.upper() == sym
    )


def is_linear(p: Position) -> bool:
    return p.instrument.asset_class in (AssetClass.STOCK, AssetClass.ETF, AssetClass.FUND)


# -- text helpers ------------------------------------------------------------


def money(value: float, currency: str = "USD") -> str:
    """Cents below 1,000, whole units above: '$42.10', '$28,000'."""
    return fmt_money(value, currency, 2 if abs(value) < 1000 else 0)


def price(value: float, currency: str = "USD") -> str:
    """A per-share price, always with cents: '$100.02'."""
    return fmt_money(value, currency, 2)


def join(ctx: HousekeepingContext, items: Iterable[str]) -> str:
    return ctx.tr(SHARED["sep"]).join(items)


SHARED: dict[str, Text] = {
    "sep": {"en": "; ", "zh": "；"},
    "ne.account_type": {
        "en": "Not checked: whether this is a cash or a margin account is unknown.",
        "zh": "未检查：不知道这是现金账户还是保证金账户。",
    },
    "ne.account_type.ibkr_flex": {
        "en": "The Account Capabilities field of the IBKR Flex statement is empty or "
        "missing; you can set the account type in Settings.",
        "zh": "IBKR Flex 报表的 Account Capabilities 字段为空或缺失；你可以在设置中填写账户类型。",
    },
    "ne.account_type.csv": {
        "en": "A CSV import does not carry it; you can set the account type in Settings.",
        "zh": "CSV 导入的数据不含这一信息；你可以在设置中填写账户类型。",
    },
    "ne.account_type.other": {
        "en": "The broker data does not report it; you can set the account type in Settings.",
        "zh": "券商数据没有提供这一信息；你可以在设置中填写账户类型。",
    },
}


def account_type_unknown(ctx: HousekeepingContext, check_id: str) -> NotEvaluated:
    """``NotEvaluated`` for a check that needs to know cash vs margin. The
    capability comes from the broker data (IBKR Flex ``accountCapabilities``)
    or, where that leaves it unknown, from the account settings; the text names
    the source this snapshot came from and the setting."""
    source = ctx.snapshot.source
    if source.startswith("ibkr_flex"):
        where = "ne.account_type.ibkr_flex"
    elif source == "csv":
        where = "ne.account_type.csv"
    else:
        where = "ne.account_type.other"
    return ctx.not_evaluated(
        check_id,
        NotEvaluatedReason.MISSING_DATA,
        join_sentences([ctx.tr(SHARED["ne.account_type"]), ctx.tr(SHARED[where])], ctx.language),
        detail={"missing": "account_type", "broker_source": source},
    )


# -- runner ------------------------------------------------------------------


def _sort_key(r) -> tuple:
    return (-r.severity.rank, r.deadline or date.max, r.check_id, r.dedupe_key)


def run_all(
    ctx: HousekeepingContext,
    only: Iterable[str] | None = None,
    *,
    raise_errors: bool = False,
) -> HousekeepingReport:
    """Run every registered housekeeping check (or ``only`` these ids) and
    return the report with results sorted by severity (critical first), then
    deadline (soonest first, none last), then check id; and the checks that
    could not be evaluated, with their reasons, sorted by check id. Pass
    ``raise_errors=True`` in tests to see a failing check's exception."""
    report = run_checks(ctx, only, raise_errors=raise_errors)
    report.results.sort(key=_sort_key)
    report.not_evaluated.sort(key=_ne_key)
    return report


def _ne_key(n: NotEvaluated) -> tuple:
    return (n.check_id, n.reason_code.value, ",".join(n.instrument_keys))
