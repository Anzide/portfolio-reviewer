"""Return panels built from adjusted closes.

Conventions (docs/ARCHITECTURE.md, research ``analytics-method.md`` sections 0
and 2.1-2.2):

* Input is a *wide* frame of split- and dividend-adjusted closes: a
  ``DatetimeIndex`` of exchange-local dates, one column per market symbol.
* Returns are simple returns ``P_t / P_{t-1} - 1`` between consecutive rows of
  the trading calendar. The calendar is the benchmark's own price dates (SPY by
  default), so a day the benchmark traded but an asset did not is a gap.
* Prices are **never forward-filled**. A missing price makes the return on
  that day *and* on the next calendar day ``NaN`` (a fill would invent a zero
  return followed by a catch-up return and bias correlations toward zero).
* Window and history policy: the last ``window`` calendar returns up to
  ``as_of``; assets with at least ``min_obs`` valid returns form the *core*
  set; rows with a gap in any core asset are dropped (listwise, never
  pairwise); if that removes more than ``max_row_loss`` of the rows, the core
  asset with the most gaps leaves the core set and the step repeats. Assets
  outside the core set are not put in the sample matrix; ``analytics.risk``
  models them from an anchor series (market model or proxy).

Everything here is pure: no store, no network, no clock.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from ..models import Model

DAILY_PERIODS_PER_YEAR = 252
WEEKLY_PERIODS_PER_YEAR = 52

CoverageStatus = Literal["core", "sparse", "short", "empty"]


class ReturnsParams(Model):
    """Window and minimum-history policy. Defaults are the daily ones from the
    research (1 year of daily returns, at least half a year per asset)."""

    window: int = 252  # number of return periods ending at ``as_of``
    min_obs: int = 126  # valid returns an asset needs to enter the sample matrix
    # Largest share of window rows that listwise deletion may remove before the
    # core asset with the most gaps is dropped from the core set.
    max_row_loss: float = 0.10
    periods_per_year: int = DAILY_PERIODS_PER_YEAR  # annualization: sigma * sqrt(this)
    # The last price row may be this many calendar days older than ``as_of``
    # before the panel is flagged stale (covers weekends and holidays).
    max_staleness_days: int = 5

    @classmethod
    def weekly(cls) -> ReturnsParams:
        """Weekly (W-FRI) cross-check policy: 3 years, at least 78 weeks."""
        return cls(
            window=156,
            min_obs=78,
            periods_per_year=WEEKLY_PERIODS_PER_YEAR,
            max_staleness_days=9,
        )


class SeriesCoverage(Model):
    """How much usable history one symbol has inside the window.

    ``status``: ``core`` = in the sample matrix; ``sparse`` = enough returns
    but too many gaps for listwise deletion, so dropped from the core set;
    ``short`` = fewer than ``min_obs`` returns; ``empty`` = no return at all.
    """

    symbol: str
    observations: int
    first_date: date | None = None
    last_date: date | None = None
    status: CoverageStatus


@dataclass(frozen=True)
class ReturnsPanel:
    """Windowed returns plus the core/non-core split.

    ``window_returns`` keeps every column with its gaps (``NaN``); ``core_returns``
    holds only core columns and only rows complete for all of them. Not part of
    the facts JSON (it holds frames); ``coverage`` and the flags are.
    """

    window_returns: pd.DataFrame
    core_returns: pd.DataFrame
    coverage: list[SeriesCoverage]
    params: ReturnsParams
    as_of: date
    calendar_symbol: str | None  # ``None`` = calendar fell back to the union of dates
    stale: bool  # last calendar row older than ``as_of`` by more than allowed
    last_date: date | None
    invalid_prices: dict[str, int] = field(default_factory=dict)  # non-positive / infinite

    @property
    def core(self) -> list[str]:
        return list(self.core_returns.columns)

    @property
    def observations(self) -> dict[str, int]:
        return {c.symbol: c.observations for c in self.coverage}

    def status(self, symbol: str) -> CoverageStatus:
        for c in self.coverage:
            if c.symbol == symbol:
                return c.status
        return "empty"

    @property
    def window_start(self) -> date | None:
        idx = self.window_returns.index
        return idx[0].date() if len(idx) else None

    @property
    def window_end(self) -> date | None:
        idx = self.window_returns.index
        return idx[-1].date() if len(idx) else None


def date_index(index: pd.Index, what: str = "frame") -> pd.DatetimeIndex:
    """The exchange-local calendar dates of ``index``.

    A timezone-aware index keeps its wall-clock dates (a yfinance index at
    midnight New York time stays on that date); times of day are dropped, so a
    close stamped 16:00 on ``as_of`` still counts as ``as_of``. Raises
    ``ValueError`` for anything that is not a ``DatetimeIndex``."""
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError(f"{what} must be indexed by a DatetimeIndex")
    if index.tz is not None:
        index = index.tz_localize(None)
    return index.normalize()


def _normalize_prices(prices: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Upper-case columns, sort the index, turn non-positive or infinite prices
    into ``NaN`` and count them per symbol."""
    index = date_index(prices.index, "prices")
    cols = [str(c).upper() for c in prices.columns]
    if len(set(cols)) != len(cols):
        raise ValueError("duplicate symbols in the price frame")
    frame = prices.copy()
    frame.columns = cols
    frame.index = index
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ValueError("duplicate dates in the price frame")
    frame = frame.apply(pd.to_numeric, errors="coerce").astype("float64")
    values = frame.to_numpy(copy=True)
    bad = ~np.isfinite(values) | (values <= 0)
    present = ~np.isnan(values)
    invalid = {
        sym: int(n) for sym, n in zip(cols, (bad & present).sum(axis=0), strict=True) if n > 0
    }
    values[bad] = np.nan
    return pd.DataFrame(values, index=frame.index, columns=cols), invalid


def simple_returns(prices: pd.DataFrame, calendar_symbol: str | None = "SPY") -> pd.DataFrame:
    """Simple returns of a wide adjusted-close frame on a trading calendar.

    The calendar is the set of dates on which ``calendar_symbol`` has a valid
    price; if that column is absent (or ``None`` is passed) it is every date on
    which any column has a price. Rows off the calendar are dropped. No value is
    forward-filled: a return needs a price on its own row and on the previous
    calendar row. The first calendar row has no return and is not included.
    Non-positive or infinite prices count as missing.
    """
    frame, _ = _normalize_prices(prices)
    return _returns_on_calendar(frame, _calendar(frame, calendar_symbol))


def _calendar(frame: pd.DataFrame, calendar_symbol: str | None) -> pd.DatetimeIndex:
    sym = calendar_symbol.upper() if calendar_symbol else None
    if sym and sym in frame.columns and frame[sym].notna().any():
        return pd.DatetimeIndex(frame.index[frame[sym].notna()])
    return pd.DatetimeIndex(frame.index[frame.notna().any(axis=1)])


def _returns_on_calendar(frame: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    on_cal = frame.reindex(calendar)
    # Division by the previous calendar row only; NaN on either side stays NaN.
    rets = on_cal / on_cal.shift(1) - 1.0
    return rets.iloc[1:]


# A currency rate this many calendar days old still counts for a trading day
# (the FX source skips its own holidays and weekends).
FX_MAX_FILL_DAYS = 7


@dataclass(frozen=True)
class BaseCurrencyReturns:
    """Returns with foreign-currency series turned into base-currency returns."""

    returns: pd.DataFrame
    converted: dict[str, str]  # symbol -> currency, converted with its FX rates
    unconverted: dict[str, str]  # symbol -> currency, no usable FX rates: left as they were


def to_base_currency(
    returns: pd.DataFrame,
    currencies: Mapping[str, str],
    base_currency: str,
    fx_rates: Mapping[str, pd.Series] | None = None,
    max_fill_days: int = FX_MAX_FILL_DAYS,
) -> BaseCurrencyReturns:
    """Daily returns in the base currency: ``(1 + r_local) (1 + r_fx) - 1``.

    ``currencies``: the currency of each symbol's price series (symbols not
    named, or in the base currency, are unchanged). ``fx_rates``: per currency,
    a level series of base currency per one unit of that currency (EUR/USD
    1.10 for EUR when the base is USD). The rate on a row is the latest one on
    or before its date, at most ``max_fill_days`` old; the FX return of a row is
    measured from the rate of the previous row (the first row: the day before).
    A row without a rate becomes ``NaN``. A symbol whose rates cover none of
    its returns is left in its own currency and listed in ``unconverted``."""
    frame = returns.copy()
    frame.index = date_index(returns.index, "returns")
    frame.columns = [str(c).upper() for c in frame.columns]
    base = base_currency.upper()
    rates_by_ccy = {str(k).upper(): v for k, v in (fx_rates or {}).items()}
    converted: dict[str, str] = {}
    unconverted: dict[str, str] = {}
    idx = pd.DatetimeIndex(frame.index)
    if len(idx) == 0:
        return BaseCurrencyReturns(frame, converted, unconverted)
    prev = pd.DatetimeIndex([idx[0] - pd.Timedelta(days=1), *idx[:-1]])
    tolerance = pd.Timedelta(days=max_fill_days)
    fx_cache: dict[str, pd.Series] = {}
    for raw_sym, raw_ccy in currencies.items():
        sym, ccy = str(raw_sym).upper(), str(raw_ccy).upper()
        if ccy == base or sym not in frame.columns:
            continue
        if ccy not in fx_cache:
            fx_cache[ccy] = _fx_returns(rates_by_ccy.get(ccy), idx, prev, tolerance)
        fx = fx_cache[ccy]
        local = frame[sym]
        covered = local.notna() & fx.notna()
        if not covered.any():
            unconverted[sym] = ccy
            continue
        frame[sym] = (1.0 + local) * (1.0 + fx) - 1.0
        converted[sym] = ccy
    return BaseCurrencyReturns(frame, converted, unconverted)


def _fx_returns(
    rates: pd.Series | None,
    idx: pd.DatetimeIndex,
    prev: pd.DatetimeIndex,
    tolerance: pd.Timedelta,
) -> pd.Series:
    empty = pd.Series(np.nan, index=idx, dtype="float64")
    if rates is None or len(rates) == 0:
        return empty
    lv = pd.Series(pd.to_numeric(rates, errors="coerce"), dtype="float64")
    lv.index = date_index(rates.index, "fx_rates")
    lv = lv[np.isfinite(lv.to_numpy()) & (lv.to_numpy() > 0)]
    lv = lv[~lv.index.duplicated(keep="last")].sort_index()
    if lv.empty:
        return empty
    now = lv.reindex(idx, method="ffill", tolerance=tolerance).to_numpy()
    before = lv.reindex(prev, method="ffill", tolerance=tolerance).to_numpy()
    return pd.Series(now / before - 1.0, index=idx, dtype="float64")


def resample_weekly(prices: pd.DataFrame) -> pd.DataFrame:
    """Last available price of each week ending Friday (``W-FRI``), labelled by
    that Friday. A week with no price for a column stays ``NaN`` (no fill); a
    week with no price in any column is removed."""
    frame, _ = _normalize_prices(prices)
    weekly = frame.resample("W-FRI").last()
    return weekly[weekly.notna().any(axis=1)]


def _listwise_core(
    window: pd.DataFrame, candidates: list[str], max_row_loss: float
) -> tuple[list[str], list[str]]:
    """Apply the listwise rule; returns (core, dropped-for-gaps)."""
    core = sorted(candidates)
    dropped: list[str] = []
    n_rows = len(window)
    while core:
        complete = window[core].notna().all(axis=1)
        loss = 1.0 - complete.sum() / n_rows if n_rows else 0.0
        if loss <= max_row_loss + 1e-12:
            break
        gaps = window[core].isna().sum()
        # Most gaps first; ties broken by symbol so the result is deterministic.
        worst = sorted(core, key=lambda s: (-int(gaps[s]), s))[0]
        core.remove(worst)
        dropped.append(worst)
    return core, sorted(dropped)


def select_window(
    returns: pd.DataFrame,
    as_of: date,
    params: ReturnsParams | None = None,
    *,
    calendar_symbol: str | None = None,
    invalid_prices: dict[str, int] | None = None,
) -> ReturnsPanel:
    """Cut a returns frame (as from :func:`simple_returns`) to the window ending
    at ``as_of`` and split the columns into core and non-core by the history
    policy. ``calendar_symbol`` is only recorded in the result."""
    params = params or ReturnsParams()
    if params.window < 2 or params.min_obs < 2:
        raise ValueError("window and min_obs must be at least 2")
    index = date_index(returns.index, "returns")
    cols = [str(c).upper() for c in returns.columns]
    if len(set(cols)) != len(cols):
        raise ValueError("duplicate symbols in the returns frame")
    frame = returns.copy()
    frame.columns = cols
    frame.index = index
    frame = frame.sort_index().astype("float64")
    if frame.index.has_duplicates:
        raise ValueError("duplicate dates in the returns frame")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame[frame.index <= pd.Timestamp(as_of)]
    window = frame.iloc[-params.window :] if len(frame) else frame
    window = window[sorted(window.columns)]

    obs = window.notna().sum()
    candidates = [s for s in window.columns if int(obs[s]) >= params.min_obs]
    core, sparse = _listwise_core(window, candidates, params.max_row_loss)
    if core:
        core_returns = window.loc[window[core].notna().all(axis=1), core]
    else:
        core_returns = window.iloc[0:0][[]]

    coverage: list[SeriesCoverage] = []
    for sym in window.columns:
        valid = window.index[window[sym].notna()]
        n = len(valid)
        if sym in core:
            status: CoverageStatus = "core"
        elif sym in sparse:
            status = "sparse"
        elif n == 0:
            status = "empty"
        else:
            status = "short"
        coverage.append(
            SeriesCoverage(
                symbol=sym,
                observations=n,
                first_date=valid[0].date() if n else None,
                last_date=valid[-1].date() if n else None,
                status=status,
            )
        )

    # Staleness is judged on the last row that holds any return: calendar rows
    # after the data ends (all NaN) carry no information.
    with_data = window.index[window.notna().any(axis=1)]
    last = with_data[-1].date() if len(with_data) else None
    stale = last is None or (as_of - last).days > params.max_staleness_days
    return ReturnsPanel(
        window_returns=window,
        core_returns=core_returns,
        coverage=coverage,
        params=params,
        as_of=as_of,
        calendar_symbol=calendar_symbol,
        stale=stale,
        last_date=last,
        invalid_prices=dict(invalid_prices or {}),
    )


def build_returns(
    prices: pd.DataFrame,
    as_of: date,
    params: ReturnsParams | None = None,
    *,
    calendar_symbol: str | None = "SPY",
    frequency: Literal["daily", "weekly"] = "daily",
) -> ReturnsPanel:
    """Adjusted closes -> windowed return panel with the history policy applied.

    ``frequency="weekly"`` resamples to W-FRI first (prices after ``as_of`` are
    cut before resampling, so the last week is the partial week containing
    ``as_of``, dated by its last price rather than by the coming Friday) and
    defaults to :meth:`ReturnsParams.weekly`.
    """
    if frequency not in ("daily", "weekly"):
        raise ValueError(f"unknown frequency {frequency!r}")
    if params is None:
        params = ReturnsParams.weekly() if frequency == "weekly" else ReturnsParams()
    frame, invalid = _normalize_prices(prices)
    frame = frame[frame.index <= pd.Timestamp(as_of)]
    cal_sym = calendar_symbol.upper() if calendar_symbol else None
    if not (cal_sym and cal_sym in frame.columns and frame[cal_sym].notna().any()):
        cal_sym = None
    if frequency == "daily":
        rets = _returns_on_calendar(frame, _calendar(frame, cal_sym))
        return select_window(rets, as_of, params, calendar_symbol=cal_sym, invalid_prices=invalid)

    # Weekly: staleness is judged on the last daily calendar date, not on the
    # Friday label of the last week.
    daily_cal = _calendar(frame, cal_sym)
    daily_last = daily_cal[-1].date() if len(daily_cal) else None
    weekly = frame.resample("W-FRI").last()
    weekly = weekly[weekly.notna().any(axis=1)]
    if len(weekly) and weekly.index[-1] > pd.Timestamp(as_of):
        # The partial week containing ``as_of`` is dated by its last price, so
        # no row of the panel carries a date after ``as_of``.
        last_price = frame.index[frame.notna().any(axis=1)][-1]
        weekly.index = weekly.index[:-1].append(pd.DatetimeIndex([last_price]))
    rets = _returns_on_calendar(weekly, _calendar(weekly, cal_sym))
    panel = select_window(rets, as_of, params, calendar_symbol=cal_sym, invalid_prices=invalid)
    stale = daily_last is None or (as_of - daily_last).days > params.max_staleness_days
    return ReturnsPanel(
        window_returns=panel.window_returns,
        core_returns=panel.core_returns,
        coverage=panel.coverage,
        params=params,
        as_of=as_of,
        calendar_symbol=cal_sym,
        stale=stale,
        last_date=daily_last,
        invalid_prices=panel.invalid_prices,
    )
