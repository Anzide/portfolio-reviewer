import json
from datetime import UTC, date, datetime

import pandas as pd
import pytest

from portfolio_reviewer.events.base import EventQuery, EventSource, SourceError
from portfolio_reviewer.events.distributions import (
    DistributionRecord,
    DistributionsSource,
    distribution_severity,
    next_business_day,
    parse_actions,
    project_next_ex_date,
    us_market_holidays,
)
from portfolio_reviewer.events.earnings import YahooError
from portfolio_reviewer.events.models import DateStatus, EventSeverity, EventType

TODAY = date(2026, 12, 12)


def actions_frame(rows, capital_gains: bool = True) -> pd.DataFrame:
    """rows: (ex-date, dividend, capital gain); one quiet bar is added before each."""
    stamps, closes, divs, gains = [], [], [], []
    for ex, dividend, gain in rows:
        for day, d, g in (
            (pd.Timestamp(ex) - pd.Timedelta(days=1), 0.0, 0.0),
            (pd.Timestamp(ex), dividend, gain),
        ):
            stamps.append(day)
            closes.append(100.0)
            divs.append(d)
            gains.append(g)
    data = {"Close": closes, "Dividends": divs, "Stock Splits": [0.0] * len(stamps)}
    if capital_gains:
        data["Capital Gains"] = gains
    index = pd.DatetimeIndex(stamps).tz_localize("America/New_York")
    return pd.DataFrame(data, index=index)


class FakeYahoo:
    def __init__(self, frames=None, info=None, errors=None):
        self.frames = frames or {}
        self.infos = info or {}
        self.errors = errors or {}
        self.calls: list[tuple[str, str]] = []

    def _maybe_fail(self, method, symbol):
        pending = self.errors.get((method, symbol))
        if pending:
            raise pending.pop(0)

    def info(self, symbol):
        self.calls.append(("info", symbol))
        self._maybe_fail("info", symbol)
        return self.infos.get(symbol, {"quoteType": "ETF"})

    def earnings_dates(self, symbol):
        raise AssertionError("not used")

    def actions_history(self, symbol, period):
        self.calls.append(("actions_history", symbol))
        self._maybe_fail("actions_history", symbol)
        return self.frames.get(symbol)


def query(symbols, start=date(2026, 9, 15), end=date(2027, 3, 31)) -> EventQuery:
    return EventQuery(symbols=symbols, start=start, end=end, today=TODAY)


def make_source(client, **kwargs):
    sleeps: list[float] = []
    return DistributionsSource(client, sleep=sleeps.append, **kwargs), sleeps


MONTHLY = [  # first business day of the month, like a T-bill ETF
    ("2026-08-03", 0.307, 0.0),
    ("2026-09-01", 0.307, 0.0),
    ("2026-10-01", 0.301, 0.0),
    ("2026-11-02", 0.330, 0.0),
    ("2026-12-01", 0.323, 0.0),
]


# -- market calendar -------------------------------------------------------------------


def test_us_market_holidays_known_dates():
    h2027 = us_market_holidays(2027)
    assert date(2027, 3, 26) in h2027  # Good Friday (Easter 2027-03-28)
    assert date(2027, 6, 18) in h2027  # Juneteenth on a Saturday, observed Friday
    assert date(2027, 12, 24) in h2027  # Christmas on a Saturday, observed Friday
    assert date(2027, 1, 18) in h2027  # MLK day, third Monday
    assert date(2026, 11, 26) in us_market_holidays(2026)  # Thanksgiving
    assert date(2023, 1, 2) in us_market_holidays(2023)  # Jan 1 on a Sunday
    assert date(2027, 12, 31) not in us_market_holidays(2027)  # no close for a Saturday Jan 1
    assert next_business_day(date(2027, 1, 1)) == date(2027, 1, 4)


# -- cadence projection ----------------------------------------------------------------


def test_monthly_projection_keeps_the_first_of_month_pattern():
    dates = [date.fromisoformat(r[0]) for r in MONTHLY]
    projection = project_next_ex_date(dates, TODAY, amounts=[r[1] for r in MONTHLY])
    assert projection is not None
    assert projection.cadence == "monthly" and projection.day_of_month == 1
    # 2027-01-01 is a holiday, 2-3 are a weekend.
    assert projection.next_ex_date == date(2027, 1, 4)
    assert projection.amount_estimate == 0.323 and projection.skipped == 0


def test_quarterly_projection_uses_median_day():
    dates = [date(2026, 3, 9), date(2026, 6, 8), date(2026, 9, 8), date(2026, 12, 7)]
    projection = project_next_ex_date(dates, TODAY)
    assert projection is not None and projection.cadence == "quarterly"
    assert projection.next_ex_date == date(2027, 3, 8)  # median day of 9, 8, 8, 7 is 8; a Monday


def test_annual_projection():
    dates = [date(2023, 12, 18), date(2024, 12, 16), date(2025, 12, 15)]
    projection = project_next_ex_date(dates, date(2026, 1, 5))
    assert projection is not None and projection.cadence == "annual"
    assert projection.next_ex_date == date(2026, 12, 16)  # median day 16, a Wednesday


def test_projection_refuses_short_or_irregular_history():
    assert project_next_ex_date([date(2026, 9, 1), date(2026, 10, 1)], TODAY) is None
    irregular = [
        date(2026, 1, 5),
        date(2026, 2, 20),
        date(2026, 6, 1),
        date(2026, 6, 30),
        date(2026, 11, 2),
    ]
    assert project_next_ex_date(irregular, TODAY) is None


def test_projection_skips_one_missed_date_but_not_two():
    dates = [date(2026, 8, 3), date(2026, 9, 1), date(2026, 10, 1), date(2026, 11, 2)]
    one_missed = project_next_ex_date(dates, TODAY)  # Dec 1 passed without a record
    assert one_missed is not None
    assert one_missed.next_ex_date == date(2027, 1, 4) and one_missed.skipped == 1
    assert project_next_ex_date(dates, date(2027, 1, 10)) is None


# -- parsing and severity --------------------------------------------------------------


def test_parse_actions_keeps_exchange_local_dates_and_merges_same_day():
    frame = actions_frame([("2026-12-15", 0.50, 1.25)])
    [record] = parse_actions(frame)
    assert record == DistributionRecord(ex_date=date(2026, 12, 15), dividend=0.5, capital_gain=1.25)
    assert parse_actions(None) == []
    with pytest.raises(YahooError):
        parse_actions(
            pd.DataFrame({"Close": [1.0]}, index=pd.DatetimeIndex([pd.Timestamp("2026-12-01")]))
        )


def test_severity_table():
    prior = [DistributionRecord(ex_date=date(2026, m, 1), dividend=0.40) for m in (6, 7, 8)]
    same = DistributionRecord(ex_date=date(2026, 9, 1), dividend=0.41)
    cut = DistributionRecord(ex_date=date(2026, 9, 1), dividend=0.30)
    raised = DistributionRecord(ex_date=date(2026, 9, 1), dividend=0.50)
    gain = DistributionRecord(ex_date=date(2026, 9, 1), dividend=0.40, capital_gain=0.2)
    assert distribution_severity(same, prior) == (EventSeverity.INFO, pytest.approx(1.025))
    assert distribution_severity(cut, prior) == (EventSeverity.MEDIUM, pytest.approx(0.75))
    assert distribution_severity(raised, prior) == (EventSeverity.LOW, pytest.approx(1.25))
    assert distribution_severity(gain, prior)[0] is EventSeverity.LOW
    assert distribution_severity(same, []) == (EventSeverity.INFO, None)


# -- source -----------------------------------------------------------------------------


def test_source_monthly_fund_history_and_estimated_next_ex_date():
    client = FakeYahoo(
        frames={"TBIL": actions_frame(MONTHLY)},
        info={"TBIL": {"quoteType": "ETF", "currency": "USD"}},
    )
    source, _ = make_source(client)
    events = {e.dedupe_key: e for e in source.fetch(query(["TBIL"]))}
    assert set(events) == {
        "dist:TBIL:2026-10-01",
        "dist:TBIL:2026-11-02",
        "dist:TBIL:2026-12-01",
        "dist:TBIL:2027-01-04",
    }
    past = events["dist:TBIL:2026-12-01"]
    assert past.type is EventType.DISTRIBUTION and past.date_status is DateStatus.OCCURRED
    assert past.payload["amount"] == 0.323 and past.payload["currency"] == "USD"
    assert past.title == "TBIL ex-dividend date: $0.323 per share"
    assert past.severity is EventSeverity.INFO

    projected = events["dist:TBIL:2027-01-04"]
    assert projected.date_status is DateStatus.ESTIMATED
    assert projected.payload["estimated"] is True and projected.payload["cadence"] == "monthly"
    assert projected.payload["amount"] is None and projected.payload["amount_estimate"] == 0.323
    assert projected.title == "TBIL estimated ex-dividend date (projected from monthly payments)"
    json.dumps([e.model_dump(mode="json") for e in events.values()], allow_nan=False)


def test_source_uses_provider_upcoming_ex_date_instead_of_projection():
    quarterly = [
        ("2026-03-09", 0.21, 0.0),
        ("2026-06-08", 0.21, 0.0),
        ("2026-09-08", 0.22, 0.0),
        ("2026-12-07", 0.22, 0.0),
    ]
    info = {
        "quoteType": "EQUITY",
        # Date-only fields are epoch seconds at 00:00 UTC: 1796601600 = 2026-12-07.
        "exDividendDate": 1796601600,
        "dividendDate": int(datetime(2026, 12, 14, tzinfo=UTC).timestamp()),
    }
    client = FakeYahoo(
        frames={"DIVC": actions_frame(quarterly, capital_gains=False)}, info={"DIVC": info}
    )
    source, _ = make_source(client)
    events = {e.dedupe_key: e for e in source.fetch(query(["DIVC"]))}
    last = events["dist:DIVC:2026-12-07"]
    assert last.payload["pay_date"] == "2026-12-14"  # not shifted to Dec 6 by a time zone
    assert "dist:DIVC:2027-03-08" in events  # projected

    info_next = {
        **info,
        "exDividendDate": int(datetime(2027, 3, 10, tzinfo=UTC).timestamp()),
        "dividendDate": None,
    }
    client = FakeYahoo(
        frames={"DIVC": actions_frame(quarterly, capital_gains=False)}, info={"DIVC": info_next}
    )
    source, _ = make_source(client, lang="zh")
    events = {e.dedupe_key: e for e in source.fetch(query(["DIVC"]))}
    upcoming = events["dist:DIVC:2027-03-10"]
    assert upcoming.date_status is DateStatus.TENTATIVE and upcoming.severity is EventSeverity.LOW
    assert upcoming.title == "DIVC 即将除息"
    assert "dist:DIVC:2027-03-08" not in events  # no projection once the provider shows a date
    assert events["dist:DIVC:2026-12-07"].title == "DIVC 除息日：每股 0.22"  # currency unknown


def test_source_capital_gain_and_cut_severity():
    rows = [
        ("2026-03-20", 0.40, 0.0),
        ("2026-06-19", 0.40, 0.0),
        ("2026-09-18", 0.40, 0.0),
        ("2026-12-10", 0.20, 1.10),
    ]
    client = FakeYahoo(
        frames={"EQF": actions_frame(rows)}, info={"EQF": {"quoteType": "ETF", "currency": "USD"}}
    )
    source, _ = make_source(client)
    events = {e.dedupe_key: e for e in source.fetch(query(["EQF"]))}
    december = events["dist:EQF:2026-12-10"]
    assert december.severity is EventSeverity.MEDIUM  # 0.20 vs 0.40 median: a cut
    assert december.subtype == "dividend+capital_gain"
    assert december.title == "EQF ex-date: dividend $0.2 and capital gain $1.1 per share"
    assert december.payload["ratio_to_recent_median"] == 0.5


def test_source_non_payer_produces_nothing_and_skips_info():
    flat = actions_frame([("2026-11-02", 0.0, 0.0)])
    client = FakeYahoo(frames={"GOLDX": flat})
    source, _ = make_source(client)
    assert source.fetch(query(["GOLDX", "NOPE"])) == []
    assert ("info", "GOLDX") not in client.calls


def test_source_failure_raises_without_partial_rows_and_stops_on_rate_limit():
    errors = {("actions_history", "BBB"): [YahooError("Too Many Requests", rate_limited=True)] * 3}
    client = FakeYahoo(
        frames={"AAA": actions_frame(MONTHLY), "CCC": actions_frame(MONTHLY)}, errors=errors
    )
    source, sleeps = make_source(client, spacing_s=1.0, backoff_s=3.0, max_retries=2)
    assert isinstance(source, EventSource) and source.requires_consent is True
    with pytest.raises(SourceError) as excinfo:
        source.fetch(query(["AAA", "BBB", "CCC"]))
    assert "BBB" in str(excinfo.value)
    assert sleeps == [1.0, 3.0, 6.0]
    assert ("actions_history", "CCC") not in client.calls
    # BBB failed and CCC was never asked: both went unchecked.
    assert excinfo.value.failed_symbols == ["BBB", "CCC"]


def test_source_retries_then_succeeds():
    errors = {("actions_history", "AAA"): [YahooError("ReadTimeout", retryable=True)]}
    client = FakeYahoo(frames={"AAA": actions_frame(MONTHLY)}, errors=errors)
    source, sleeps = make_source(client, backoff_s=2.0)
    assert len(source.fetch(query(["AAA"]))) == 4
    assert sleeps == [2.0]


@pytest.mark.live
def test_live_distributions_for_public_funds():
    source = DistributionsSource(spacing_s=1.0)
    today = date.today()
    events = source.fetch(
        EventQuery(
            symbols=["SGOV", "GLD"],
            start=today.replace(year=today.year - 1),
            end=today.replace(year=today.year + 1),
            today=today,
        )
    )
    assert any(e.symbol == "SGOV" for e in events)
    assert not any(e.symbol == "GLD" for e in events)


def test_month_end_payer_projection_stays_in_its_month():
    # Ex-dates on the last business day: the typical day is the 30th. 2027-01-30 is a
    # Saturday; moving forward would land on Monday 2027-02-01, which is February's
    # payment, so the projection moves back to Friday 2027-01-29 instead.
    dates = [date(2026, 8, 31), date(2026, 9, 30), date(2026, 10, 30), date(2026, 11, 30),
             date(2026, 12, 31)]  # fmt: skip
    projection = project_next_ex_date(dates, date(2027, 1, 4))
    assert projection is not None and projection.cadence == "monthly"
    assert projection.day_of_month == 30
    assert projection.next_ex_date == date(2027, 1, 29)


def test_source_stops_when_yahoo_is_unreachable():
    # Network down: the first symbol uses its retries, the second is tried once,
    # and the rest are not asked (they took minutes before, each with retries).
    symbols = ["AAA", "BBB", "CCC", "DDD"]
    down = YahooError("ConnectError: no route", retryable=True, transport=True)
    errors = {("actions_history", s): [down] * 10 for s in symbols}
    client = FakeYahoo(errors=errors)
    source, sleeps = make_source(client, spacing_s=1.0, backoff_s=3.0, max_retries=2)
    with pytest.raises(SourceError, match="could not be reached") as excinfo:
        source.fetch(query(symbols))
    assert client.calls == [("actions_history", "AAA")] * 3 + [("actions_history", "BBB")]
    assert sleeps == [3.0, 6.0, 1.0]
    assert excinfo.value.failed_symbols == symbols
    # A new fetch on a source without a shared gate tries Yahoo again.
    client.errors = {}
    assert source.fetch(query(["AAA"])) == []
