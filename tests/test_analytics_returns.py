from datetime import date

import numpy as np
import pandas as pd
import pytest

from portfolio_reviewer.analytics.returns import (
    ReturnsParams,
    build_returns,
    resample_weekly,
    select_window,
    simple_returns,
)

NAN = float("nan")


def _days(*isodates: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(d) for d in isodates])


def test_gap_makes_two_returns_missing_and_is_never_filled():
    idx = _days("2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07")
    prices = pd.DataFrame(
        {
            "SPY": [500.0, 505.0, 510.05, 505.0, 510.0],
            "a": [100.0, 110.0, NAN, 121.0, 133.1],
        },
        index=idx,
    )
    rets = simple_returns(prices)
    assert list(rets.columns) == ["SPY", "A"]  # upper-cased
    assert list(rets.index) == list(idx[1:])  # first calendar row has no return
    assert rets["A"].iloc[0] == pytest.approx(0.10)
    # A forward-fill would give 0.0 then +10%; we want both days missing.
    assert rets["A"].iloc[1:3].isna().all()
    assert rets["A"].iloc[3] == pytest.approx(0.10)
    assert rets["SPY"].iloc[0] == pytest.approx(0.01)
    assert rets["SPY"].iloc[1] == pytest.approx(0.01)


def test_calendar_is_the_benchmark_dates():
    # A trades on Saturday 2026-12-05 (e.g. a different exchange); SPY does not.
    idx = _days("2026-12-03", "2026-12-04", "2026-12-05", "2026-12-07")
    prices = pd.DataFrame(
        {"SPY": [100.0, 101.0, NAN, 102.01], "A": [50.0, 55.0, 99.0, 60.5]}, index=idx
    )
    rets = simple_returns(prices, calendar_symbol="SPY")
    assert list(rets.index) == list(_days("2026-12-04", "2026-12-07"))
    # Monday's return is measured from Friday's close, the Saturday price is ignored.
    assert rets.loc["2026-12-07", "A"] == pytest.approx(0.10)
    # Without the calendar symbol the union of dates is used.
    union = simple_returns(prices, calendar_symbol="XLK")
    assert len(union) == 3
    assert union.loc["2026-12-05", "A"] == pytest.approx(99.0 / 55.0 - 1)
    assert np.isnan(union.loc["2026-12-05", "SPY"])


def test_invalid_prices_are_missing_and_counted():
    idx = pd.bdate_range("2026-11-30", periods=5)
    prices = pd.DataFrame(
        {"SPY": [100.0, 101.0, 102.0, 103.0, 104.0], "A": [10.0, 0.0, 11.0, -1.0, np.inf]},
        index=idx,
    )
    panel = build_returns(prices, date(2026, 12, 4), ReturnsParams(window=10, min_obs=2))
    assert panel.invalid_prices == {"A": 3}
    assert panel.window_returns["A"].isna().all()
    assert panel.status("A") == "empty"
    assert panel.status("SPY") == "core"


def _returns_frame(n_rows: int, gaps: dict[str, list[int]], end: str = "2026-12-11"):
    idx = pd.bdate_range(end=end, periods=n_rows)
    data = {}
    for k, sym in enumerate(sorted(gaps)):
        col = 0.001 * np.sin(np.arange(n_rows) * (0.7 + 0.3 * k))
        col[gaps[sym]] = np.nan
        data[sym] = col
    return pd.DataFrame(data, index=idx)


def test_window_cut_and_listwise_rule():
    # 20-row window; B has 3 gaps (15%), C has 2 (10%), D has 12 valid returns.
    frame = _returns_frame(
        25,
        {"A": [], "B": [21, 22, 23], "C": [6, 7], "D": list(range(13))},
    )
    params = ReturnsParams(window=20, min_obs=10, max_row_loss=0.10)
    panel = select_window(frame, date(2026, 12, 11), params)
    assert len(panel.window_returns) == 20
    assert panel.window_start == frame.index[5].date()
    assert panel.window_end == date(2026, 12, 11)
    obs = panel.observations
    assert obs == {"A": 20, "B": 17, "C": 18, "D": 12}
    # Joint loss with A, B, C, D: B/C gaps (5 rows) + D's 8 missing rows -> D has
    # the most gaps and leaves first; then B (3 gaps, 25% loss with C) leaves;
    # A and C alone lose 2 of 20 rows = 10%, which is allowed.
    assert panel.core == ["A", "C"]
    assert panel.status("B") == "sparse"
    assert panel.status("D") == "sparse"
    assert len(panel.core_returns) == 18
    assert not panel.core_returns.isna().any().any()
    assert not panel.stale


def test_short_history_and_data_after_as_of():
    frame = _returns_frame(30, {"A": [], "NEW": list(range(24))})
    params = ReturnsParams(window=20, min_obs=10)
    as_of = frame.index[-3].date()  # last two rows are after as_of
    panel = select_window(frame, as_of, params)
    assert panel.window_end == as_of
    assert panel.observations["NEW"] == 4  # rows 24..27
    assert panel.status("NEW") == "short"
    cov = {c.symbol: c for c in panel.coverage}
    assert cov["NEW"].first_date == frame.index[24].date()
    assert cov["NEW"].last_date == as_of
    assert panel.core == ["A"]


def test_tie_is_broken_by_symbol():
    frame = _returns_frame(20, {"X": [1, 2, 3], "Y": [10, 11, 12], "Z": []})
    panel = select_window(frame, date(2026, 12, 11), ReturnsParams(window=20, min_obs=10))
    # X and Y both have 3 gaps (joint loss 30%); X goes first, then Y alone is 15%.
    assert panel.core == ["Z"]
    assert panel.status("X") == "sparse" and panel.status("Y") == "sparse"


def test_stale_flag():
    frame = _returns_frame(30, {"A": []}, end="2026-11-27")
    params = ReturnsParams(window=20, min_obs=10)
    assert not select_window(frame, date(2026, 11, 30), params).stale  # weekend
    panel = select_window(frame, date(2026, 12, 11), params)
    assert panel.stale and panel.last_date == date(2026, 11, 27)
    empty = select_window(frame, date(2020, 1, 1), params)
    assert empty.stale and empty.last_date is None and empty.core == []


def test_resample_weekly_takes_last_available_close():
    idx = pd.bdate_range("2026-11-30", "2026-12-18")  # three full weeks
    spy = np.arange(100.0, 100.0 + len(idx))
    a = np.full(len(idx), np.nan)
    a[:4] = [10.0, 11.0, 12.0, 13.0]  # week 1: no Friday price
    a[10:12] = [20.0, 21.0]  # week 3 only Mon-Tue; week 2 empty
    weekly = resample_weekly(pd.DataFrame({"SPY": spy, "A": a}, index=idx))
    assert list(weekly.index) == list(_days("2026-12-04", "2026-12-11", "2026-12-18"))
    assert list(weekly["SPY"]) == [104.0, 109.0, 114.0]
    assert weekly["A"].iloc[0] == 13.0  # Thursday's close
    assert np.isnan(weekly["A"].iloc[1])  # not filled
    assert weekly["A"].iloc[2] == 21.0


def test_build_weekly_partial_week():
    idx = pd.bdate_range("2026-11-30", "2026-12-16")  # ends Wednesday
    spy = np.array([100.0 * 1.01**k for k in range(len(idx))])
    prices = pd.DataFrame({"SPY": spy}, index=idx)
    params = ReturnsParams(window=10, min_obs=2, periods_per_year=52, max_staleness_days=9)
    # Data after as_of (Tuesday 12-15) must not leak into the partial week.
    panel = build_returns(prices, date(2026, 12, 15), params, frequency="weekly")
    # The partial week is dated by its last price (Tuesday), not the coming Friday.
    assert list(panel.window_returns.index) == list(_days("2026-12-11", "2026-12-15"))
    assert panel.window_returns["SPY"].iloc[0] == pytest.approx(1.01**5 - 1)
    assert panel.window_returns["SPY"].iloc[1] == pytest.approx(1.01**2 - 1)
    assert panel.last_date == date(2026, 12, 15)
    assert not panel.stale


def test_weekly_defaults():
    p = ReturnsParams.weekly()
    assert (p.window, p.min_obs, p.periods_per_year) == (156, 78, 52)
    assert ReturnsParams() == ReturnsParams(window=252, min_obs=126, periods_per_year=252)


def test_input_validation():
    idx = pd.bdate_range("2026-12-01", periods=3)
    with pytest.raises(ValueError, match="duplicate symbols"):
        simple_returns(pd.DataFrame([[1.0, 2.0]] * 3, index=idx, columns=["spy", "SPY"]))
    with pytest.raises(ValueError, match="DatetimeIndex"):
        simple_returns(pd.DataFrame({"SPY": [1.0, 2.0]}))
    with pytest.raises(ValueError, match="frequency"):
        build_returns(
            pd.DataFrame({"SPY": [1.0, 2.0, 3.0]}, index=idx),
            date(2026, 12, 3),
            frequency="monthly",
        )  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Edge cases: time zones, duplicate dates, stale rows, partial weeks, FX


def test_timezone_aware_and_intraday_index_is_read_as_exchange_dates():
    # yfinance-style index: midnight New York time, tz-aware.
    idx = pd.bdate_range("2026-12-07", periods=5, tz="America/New_York")
    prices = pd.DataFrame({"SPY": [100.0, 101.0, 102.01, 103.0, 104.0]}, index=idx)
    panel = build_returns(prices, date(2026, 12, 11), ReturnsParams(window=10, min_obs=2))
    assert panel.window_end == date(2026, 12, 11)
    assert len(panel.window_returns) == 4
    assert panel.window_returns["SPY"].iloc[0] == pytest.approx(0.01)
    # Close timestamps (16:00): the as_of day itself must stay in the window.
    intraday = prices.copy()
    intraday.index = pd.bdate_range("2026-12-07", periods=5) + pd.Timedelta(hours=16)
    panel = build_returns(intraday, date(2026, 12, 11), ReturnsParams(window=10, min_obs=2))
    assert panel.window_end == date(2026, 12, 11)
    assert len(panel.window_returns) == 4
    rets = select_window(
        simple_returns(intraday), date(2026, 12, 11), ReturnsParams(window=10, min_obs=2)
    )
    assert rets.window_end == date(2026, 12, 11)


def test_duplicate_dates_in_returns_are_rejected():
    idx = pd.DatetimeIndex(["2026-12-01", "2026-12-02", "2026-12-02"])
    frame = pd.DataFrame({"SPY": [0.01, 0.02, 0.03]}, index=idx)
    with pytest.raises(ValueError, match="duplicate dates"):
        select_window(frame, date(2026, 12, 2), ReturnsParams(window=10, min_obs=2))


def test_stale_flag_ignores_empty_trailing_rows():
    # Calendar rows after the data ends carry no information: the panel is stale.
    frame = _returns_frame(30, {"A": []}, end="2026-11-27")
    tail = pd.DataFrame({"A": NAN}, index=pd.bdate_range("2026-11-30", "2026-12-11"))
    panel = select_window(
        pd.concat([frame, tail]), date(2026, 12, 11), ReturnsParams(window=40, min_obs=10)
    )
    assert panel.stale and panel.last_date == date(2026, 11, 27)


def test_weekly_partial_week_is_not_dated_after_as_of():
    idx = pd.bdate_range("2026-11-30", "2026-12-16")
    prices = pd.DataFrame({"SPY": [100.0 * 1.01**k for k in range(len(idx))]}, index=idx)
    params = ReturnsParams(window=10, min_obs=2, periods_per_year=52, max_staleness_days=9)
    panel = build_returns(prices, date(2026, 12, 15), params, frequency="weekly")
    assert panel.window_end == date(2026, 12, 15)
    assert all(d.date() <= date(2026, 12, 15) for d in panel.window_returns.index)


def test_to_base_currency_compounds_local_and_fx_returns():
    from portfolio_reviewer.analytics.returns import to_base_currency

    idx = pd.bdate_range("2026-12-07", periods=5)  # Mon..Fri
    rets = pd.DataFrame({"EURS": [0.01, -0.02, 0.0, 0.03, 0.01], "SPY": [0.0] * 5}, index=idx)
    # EUR in USD; the FX source skips Wednesday: Tuesday's rate carries over.
    fx = pd.Series(
        [1.10, 1.11, 1.10, 1.12, 1.12],
        index=pd.DatetimeIndex(
            ["2026-12-04", "2026-12-07", "2026-12-08", "2026-12-10", "2026-12-11"]
        ),
    )
    out = to_base_currency(rets, {"EURS": "eur", "SPY": "USD", "JPYS": "JPY"}, "USD", {"EUR": fx})
    assert out.converted == {"EURS": "EUR"} and out.unconverted == {}
    expected = [
        1.01 * (1.11 / 1.10) - 1,
        0.98 * (1.10 / 1.11) - 1,
        0.0,  # Wednesday: no new rate, the currency did not move
        1.03 * (1.12 / 1.10) - 1,
        0.01,
    ]
    assert out.returns["EURS"].tolist() == pytest.approx(expected)
    assert out.returns["SPY"].tolist() == [0.0] * 5
    # No FX history: left in local currency and reported.
    out = to_base_currency(rets, {"EURS": "EUR"}, "USD", {})
    assert out.unconverted == {"EURS": "EUR"} and out.converted == {}
    assert out.returns["EURS"].tolist() == rets["EURS"].tolist()
