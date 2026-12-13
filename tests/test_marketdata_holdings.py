"""Issuer daily holdings files (SPDR, VanEck) against synthetic spreadsheets.

The workbooks are built here with made-up funds and values, laid out like the
real files described in data/research/market-data.md section 3.6 (header
cells, metadata rows, trailing disclaimers).
"""

import io
import json
import math
from datetime import UTC, date, datetime

import httpx
import openpyxl
import pytest

from portfolio_reviewer.config import Config
from portfolio_reviewer.marketdata.base import Flag, NotCovered, ProviderError, RateLimited
from portfolio_reviewer.marketdata.issuers import (
    SSGA_URL,
    VANECK_URL,
    SpdrHoldingsProvider,
    VanEckHoldingsProvider,
    parse_spdr_holdings,
    parse_vaneck_holdings,
    vaneck_slug,
)
from portfolio_reviewer.net import Http

NOW = datetime(2026, 12, 13, 15, 0, tzinfo=UTC)
TODAY = date(2026, 12, 13)


def workbook(rows, title="holdings") -> bytes:
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = title
    for r in rows:
        sheet.append(list(r))
    buf = io.BytesIO()
    book.save(buf)
    return buf.getvalue()


def spdr_rows(symbol="XMPL", as_of="As of 10-Dec-2026", header=None):
    return [
        ("Fund Name:", "Example SPDR 500 ETF Trust"),
        ("Ticker Symbol:", symbol),
        ("Holdings:", as_of),
        (),
        header
        or (
            "Name",
            "Ticker",
            "Identifier",
            "SEDOL",
            "Weight",
            "Sector",
            "Shares Held",
            "Local Currency",
        ),  # fmt: skip
        ("ACME CHIPS CORP", "ACME", "00100A101", "1234567", 8.25, "-", 1000.0, "USD"),
        ("SAMPLE HOLDING CO CL B", "SHC.B", "00200B102", "2345678", 1.5, "-", 300.0, "USD"),
        ("CONTRA EXAMPLE INC", "1234567D", "123CVR012", "-", 0.000004, "-", 50.0, "USD"),
        ("US DOLLAR", "-", "999USDZ92", "-", 0.25, "-", 9.0, "USD"),
        ("SMALL CAP CO", "SMCO", "00300C103", "3456789", "0.008919", "-", 7.0, "USD"),
        (),
        (),
        ("Portfolio holdings are as of the date indicated and are subject to change.",),
        ("Past performance is not a guarantee of future results.",),
    ]


def vaneck_rows(date_text="Daily Holdings (%)  12/10/2026"):
    return [
        (date_text, "", "", "", "", "", "", "", ""),
        ("", "", "", "", "", "", "", "", ""),
        (
            "Number",
            "Ticker",
            "Holding Name",
            "Identifier (FIGI)",
            "Shares",
            "Asset Class",
            "Market Value (US$)",
            "Notional Value",
            "% of Net Assets",
        ),  # fmt: skip
        (
            1,
            "ACME",
            "Acme Chips Corp",
            "BBG000AAAAA1",
            "1,000,000",
            "Stock",
            "$120,000,000.00",
            " -- ",
            "12.50%",
        ),  # fmt: skip
        (
            2,
            "GAMM",
            "Gamma Foundry Ltd",
            "BBG000BBBBB2",
            "500,000",
            "Stock",
            "$80,000,000.00",
            " -- ",
            "8.40%",
        ),  # fmt: skip
        (3, "-USD CASH-", "", " ", "35,000", "Cash Bal", "$35,000.00", " -- ", "0.01%"),
        (4, " -- ", "Other/Cash", " -- ", " -- ", "Cash", "$500,000.00", " -- ", "0.09%"),
        (
            "These are not recommendations to buy or to sell any security",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
        ),  # fmt: skip
    ]


# -- parsers ------------------------------------------------------------------------------


def test_parse_spdr_file():
    snap = parse_spdr_holdings(workbook(spdr_rows()), "xmpl", today=TODAY, fetched_at=NOW)
    assert snap.fund_symbol == "XMPL" and snap.as_of == date(2026, 12, 10)
    assert snap.provenance.source == "spdr" and snap.provenance.as_of == date(2026, 12, 10)
    names = [h.name for h in snap.holdings]
    # Sorted by weight; parsing stopped at the blank row before the disclaimers.
    assert names == [
        "ACME CHIPS CORP",
        "SAMPLE HOLDING CO CL B",
        "US DOLLAR",
        "SMALL CAP CO",
        "CONTRA EXAMPLE INC",
    ]
    acme, shc, cash, small, cvr = snap.holdings
    assert math.isclose(acme.weight, 0.0825) and acme.ticker == "ACME"
    assert acme.cusip == "00100A101" and acme.currency == "USD" and acme.sector is None
    assert shc.ticker == "SHC-B"  # share class in the SEC spelling
    assert cash.ticker is None
    assert math.isclose(small.weight, 0.00008919)  # weight given as text
    assert cvr.ticker is None and cvr.cusip == "123CVR012"  # a CVR is not a listing
    assert math.isclose(snap.coverage, (8.25 + 1.5 + 0.000004 + 0.25 + 0.008919) / 100)
    assert snap.provenance.flags == [Flag.PARTIAL]  # 10 % covered in this small fixture
    json.dumps(snap.model_dump(mode="json"), allow_nan=False)


def test_parse_spdr_accepts_old_header_spelling_and_flags_stale():
    rows = spdr_rows(
        as_of="As of 01-Dec-2026",
        header=(
            "Name",
            "Ticker",
            "Identifier(CUSIP)",
            "SEDOL",
            "Weight(%)",
            "Sector",
            "Shares Held",
            "Local Currency",
        ),  # fmt: skip
    )
    rows[5] = ("ACME CHIPS CORP", "ACME", "00100A101", "1234567", 99.5, "Technology", 1.0, "USD")
    snap = parse_spdr_holdings(workbook(rows), "XMPL", today=TODAY, fetched_at=NOW)
    assert snap.holdings[0].cusip == "00100A101" and snap.holdings[0].sector == "Technology"
    assert snap.provenance.flags == [Flag.STALE]  # 12 days old, coverage above 90 %


def test_parse_spdr_rejects_other_fund_and_missing_date():
    with pytest.raises(ValueError, match="OTHR"):
        parse_spdr_holdings(workbook(spdr_rows(symbol="OTHR")), "XMPL", today=TODAY, fetched_at=NOW)
    with pytest.raises(ValueError, match="As of"):
        parse_spdr_holdings(workbook(spdr_rows(as_of="today")), "XMPL", today=TODAY, fetched_at=NOW)
    with pytest.raises(ValueError, match="not an xlsx"):
        parse_spdr_holdings(b"PK\x03\x04garbage", "XMPL", today=TODAY, fetched_at=NOW)


def test_parse_vaneck_file():
    content = workbook(vaneck_rows(), title="XCHP_asof_20261210")
    snap = parse_vaneck_holdings(content, "XCHP", today=TODAY, fetched_at=NOW)
    assert snap.as_of == date(2026, 12, 10) and snap.provenance.source == "vaneck"
    assert [h.ticker for h in snap.holdings] == ["ACME", "GAMM", None, None]
    assert [round(h.weight, 6) for h in snap.holdings] == [0.125, 0.084, 0.0009, 0.0001]
    assert snap.holdings[2].name == "Other/Cash" and snap.holdings[2].asset_category == "Cash"
    assert snap.holdings[3].name == "-USD CASH-"  # no name: the raw ticker text stands in
    assert math.isclose(snap.coverage, 0.21)


def test_parse_vaneck_date_from_sheet_name_and_wrong_fund():
    content = workbook(vaneck_rows(date_text="Daily Holdings (%)"), title="XCHP_asof_20261209")
    snap = parse_vaneck_holdings(content, "XCHP", today=TODAY, fetched_at=NOW)
    assert snap.as_of == date(2026, 12, 9)
    with pytest.raises(ValueError, match="XCHP"):
        parse_vaneck_holdings(content, "OTHR", today=TODAY, fetched_at=NOW)


def test_vaneck_slug():
    assert vaneck_slug("XCHP", "VanEck Semiconductor ETF") == "semiconductor-etf-xchp"
    assert vaneck_slug("GDX", "VanEck Gold Miners ETF") == "gold-miners-etf-gdx"
    assert vaneck_slug("MOAT", "VanEck Morningstar Wide Moat ETF") == (
        "morningstar-wide-moat-etf-moat"
    )
    assert vaneck_slug("X", "VanEck") is None


# -- providers ----------------------------------------------------------------------------


class FakeResolver:
    def __init__(self, issuers, configured=True):
        self.issuers = issuers
        self.configured = configured
        self.asked: list[str] = []

    def issuer(self, symbol):
        self.asked.append(symbol)
        return self.issuers.get(symbol)


class FakeTime:
    """Clock that advances only when the client sleeps (no real waiting)."""

    def __init__(self):
        self.now = 1000.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def make_http(handler):
    seen: list[httpx.Request] = []

    def wrapped(request):
        seen.append(request)
        return handler(request)

    fake = FakeTime()
    http = Http(transport=httpx.MockTransport(wrapped), sleep=fake.sleep, clock=fake.clock)
    return http, seen


def test_spdr_provider_asks_only_for_its_own_funds():
    xlsx = workbook(spdr_rows())

    def handler(request):
        if str(request.url) == SSGA_URL.format(symbol="xmpl"):
            return httpx.Response(200, content=xlsx)
        return httpx.Response(404)

    http, seen = make_http(handler)
    resolver = FakeResolver({"XMPL": "spdr", "GLDT": "spdr", "VNK": "vaneck"})
    provider = SpdrHoldingsProvider(http, resolver, clock=lambda: NOW)
    assert provider.is_configured() and provider.requires == "contact_email"
    assert provider.capability_rank["holdings"] == 20
    snap = provider.get_holdings("xmpl")
    assert snap.fund_symbol == "XMPL" and len(snap.holdings) == 5
    assert provider.get_holdings("VNK") is None  # another issuer: nothing sent
    assert provider.get_holdings("OTHER") is None
    assert provider.get_holdings("GLDT") is None  # no file (HTTP 404), e.g. a gold trust
    assert [str(r.url) for r in seen] == [
        SSGA_URL.format(symbol="xmpl"),
        SSGA_URL.format(symbol="gldt"),
    ]
    assert not FakeResolver({}, configured=False).configured
    assert SpdrHoldingsProvider(http, FakeResolver({}, configured=False)).is_configured() is False


def test_spdr_provider_errors():
    responses = {
        "html": httpx.Response(200, text="<html>sign in</html>"),
        "busy": httpx.Response(429, headers={"Retry-After": "0"}),
        "down": httpx.Response(503, headers={"Retry-After": "0"}),
        "wrong": httpx.Response(200, content=workbook(spdr_rows(symbol="OTHR"))),
    }

    def handler(request):
        key = str(request.url).rsplit("-", 1)[-1].removesuffix(".xlsx")
        return responses[key]

    http, _ = make_http(handler)
    resolver = FakeResolver({s.upper(): "spdr" for s in responses})
    provider = SpdrHoldingsProvider(http, resolver, clock=lambda: NOW, lang="zh")
    with pytest.raises(ProviderError, match="没有返回 HTML 的持仓表格"):
        provider.get_holdings("HTML")
    with pytest.raises(RateLimited):
        provider.get_holdings("BUSY")
    with pytest.raises(ProviderError, match="无法获取"):
        provider.get_holdings("DOWN")
    with pytest.raises(ProviderError, match="请求 WRONG 得到的 .* 持仓文件属于 OTHR"):
        provider.get_holdings("WRONG")


def test_vaneck_provider_known_and_derived_slugs():
    xlsx = workbook(vaneck_rows(), title="XCHP_asof_20261210")
    gold = workbook(vaneck_rows(), title="XGLD_asof_20261210")
    pages = {
        VANECK_URL.format(slug="my-chip-page"): xlsx,
        VANECK_URL.format(slug="gold-miners-etf-xgld"): gold,
    }

    def handler(request):
        body = pages.get(str(request.url))
        return httpx.Response(200, content=body) if body else httpx.Response(404)

    http, seen = make_http(handler)
    names = {"XGLD": "VanEck Gold Miners ETF", "XNEW": "VanEck New ETF"}
    provider = VanEckHoldingsProvider(
        http,
        FakeResolver({"XCHP": "vaneck", "XGLD": "vaneck", "XNEW": "vaneck", "XOLD": "vaneck"}),
        slugs={"xchp": "my-chip-page"},
        series_name=names.get,
        clock=lambda: NOW,
    )
    assert provider.get_holdings("XCHP").as_of == date(2026, 12, 10)
    assert provider.get_holdings("XGLD").fund_symbol == "XGLD"
    assert provider.get_holdings("XNEW") is None  # derived slug answered 404
    with pytest.raises(ProviderError, match="No VanEck page is known for XOLD"):
        provider.get_holdings("XOLD")
    assert [str(r.url) for r in seen] == [
        VANECK_URL.format(slug="my-chip-page"),
        VANECK_URL.format(slug="gold-miners-etf-xgld"),
        VANECK_URL.format(slug="new-etf-xnew"),
    ]


def test_vaneck_cookie_redirect_is_followed():
    xlsx = workbook(vaneck_rows(), title="XCHP_asof_20261210")
    url = VANECK_URL.format(slug="semiconductor-etf-xchp")

    def handler(request):
        if request.url.params.get("cken") == "true":
            if "ve-country=us" not in request.headers.get("cookie", ""):
                return httpx.Response(403)
            return httpx.Response(200, content=xlsx)
        return httpx.Response(
            302,
            headers={"Location": url + "?cken=true", "Set-Cookie": "ve-country=us; Path=/"},
        )

    http, seen = make_http(handler)
    provider = VanEckHoldingsProvider(
        http, FakeResolver({"XCHP": "vaneck"}), slugs={"XCHP": "semiconductor-etf-xchp"},
        clock=lambda: NOW,
    )  # fmt: skip
    assert len(provider.get_holdings("XCHP").holdings) == 4
    assert len(seen) == 2


def test_from_config_needs_the_sec_contact_address():
    http, _ = make_http(lambda r: httpx.Response(500))
    config = Config()
    assert SpdrHoldingsProvider.from_config(config, http).is_configured() is False
    assert VanEckHoldingsProvider.from_config(config, http).is_configured() is False
    config.general.contact_email = "tester@example.org"
    assert SpdrHoldingsProvider.from_config(config, http).is_configured() is True


# -- review fixes --------------------------------------------------------------------------


def broken_sheet(content: bytes) -> bytes:
    """A real workbook whose first sheet's XML is cut off (a truncated download)."""
    import zipfile

    src = zipfile.ZipFile(io.BytesIO(content))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as out:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                data = data[: len(data) // 2]
            out.writestr(item, data)
    return buf.getvalue()


def test_corrupt_workbook_is_a_clear_provider_error():
    content = broken_sheet(workbook(spdr_rows()))
    with pytest.raises(ValueError, match="not an xlsx workbook"):
        parse_spdr_holdings(content, "XMPL", today=TODAY, fetched_at=NOW)
    http, _ = make_http(lambda r: httpx.Response(200, content=content))
    provider = SpdrHoldingsProvider(http, FakeResolver({"XMPL": "spdr"}), clock=lambda: NOW)
    with pytest.raises(ProviderError, match="could not be read"):
        provider.get_holdings("XMPL")


def test_vaneck_fund_without_a_series_name_is_not_covered():
    # A VanEck grantor trust files no N-PORT, so it has no series name and no
    # holdings file: "not covered", not a failure to report on every run.
    http, seen = make_http(lambda r: httpx.Response(500))
    provider = VanEckHoldingsProvider(
        http, FakeResolver({"XTRU": "vaneck"}), series_name=lambda s: None, clock=lambda: NOW
    )
    with pytest.raises(NotCovered, match="No VanEck page is known for XTRU"):
        provider.get_holdings("XTRU")
    assert seen == []
