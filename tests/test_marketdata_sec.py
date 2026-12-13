"""SEC market-data provider (N-PORT holdings, SIC classification) and the
OpenFIGI mapper, against synthetic EDGAR / OpenFIGI responses.

Every fixture is made up (issuers, CUSIPs, values), shaped like the real
responses described in data/research/market-data.md sections 3.4 and 3.5.
"""

import json
import math
from datetime import UTC, date, datetime

import httpx
import pytest

from portfolio_reviewer.marketdata.base import (
    AuthRequired,
    Flag,
    NotCovered,
    ProviderError,
    RateLimited,
)
from portfolio_reviewer.marketdata.openfigi import (
    KEY_HEADER,
    OpenFigiMapper,
    normalize_listed_ticker,
)
from portfolio_reviewer.marketdata.sec import (
    FundIssuerResolver,
    SecProvider,
    describe_nport,
    holdings_from_nport,
    issuer_from_name,
    nport_asset_class,
    nport_asset_mix,
    parse_nport,
    sic_sector,
)
from portfolio_reviewer.net import Http
from portfolio_reviewer.sec_common import SecClient, SecContactMissing
from portfolio_reviewer.store.db import Store

CONTACT = "tester@example.org"
NOW = datetime(2026, 12, 13, 15, 0, tzinfo=UTC)  # Sunday 10:00 New York
TODAY = date(2026, 12, 13)
NS = "http://www.sec.gov/edgar/nport"


class FakeTime:
    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Router:
    """Routes by URL without query; browse-edgar routes also by its CIK param.
    A route value is a body, ``(status, body)`` or a callable taking the request."""

    def __init__(self, routes: dict):
        self.routes = dict(routes)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url).split("?", 1)[0]
        if url.endswith("/cgi-bin/browse-edgar"):
            url = f"{url}?CIK={request.url.params.get('CIK')}"
        route = self.routes.get(url)
        if route is None:
            return httpx.Response(404, text="Not Found")
        if callable(route):
            return route(request)
        status, body = route if isinstance(route, tuple) else (200, route)
        if isinstance(body, (dict, list)):
            return httpx.Response(status, json=body)
        return httpx.Response(status, content=body.encode() if isinstance(body, str) else body)

    def urls(self) -> list[str]:
        return [str(r.url).split("?", 1)[0] for r in self.requests]


def make_http(router) -> tuple[Http, FakeTime]:
    fake = FakeTime()
    http = Http(transport=httpx.MockTransport(router), sleep=fake.sleep, clock=fake.clock)
    return http, fake


def make_provider(routes: dict, *, contact: str = CONTACT, mapper=False, lang="en"):
    router = Router(routes)
    http, fake = make_http(router)
    client = SecClient(http, None, contact, lang=lang, sleep=fake.sleep, clock=fake.clock)
    figi = OpenFigiMapper(http, clock=lambda: NOW) if mapper else None
    provider = SecProvider(client, mapper=figi, lang=lang, clock=lambda: NOW)
    return provider, router


# -- synthetic EDGAR documents -------------------------------------------------------


def row(
    name,
    pct,
    *,
    cusip="N/A",
    isin=None,
    ticker=None,
    value=None,
    asset="EC",
    issuer="CORP",
    payoff="Long",
    country="US",
    maturity=None,
    lending="",
    derivative="",
    title=None,
):
    ids = ""
    if isin:
        ids += f'<isin value="{isin}"/>'
    if ticker:
        ids += f'<ticker value="{ticker}"/>'
    debt = f"<debtSec><maturityDt>{maturity}</maturityDt></debtSec>" if maturity else ""
    val = f"<valUSD>{value}</valUSD>" if value is not None else ""
    pct_el = f"<pctVal>{pct}</pctVal>" if pct is not None else ""
    return f"""
      <invstOrSec>
        <name>{name}</name><lei>N/A</lei><title>{title or name}</title><cusip>{cusip}</cusip>
        <identifiers>{ids}</identifiers>
        <balance>100</balance><units>NS</units><curCd>USD</curCd>{val}{pct_el}
        <payoffProfile>{payoff}</payoffProfile><assetCat>{asset}</assetCat>
        <issuerCat>{issuer}</issuerCat><invCountry>{country}</invCountry>
        <isRestrictedSec>N</isRestrictedSec>{debt}{derivative}
        <securityLending>{lending or "<isCashCollateral>N</isCashCollateral>"}</securityLending>
      </invstOrSec>"""


def nport_xml(rows, *, series="S000000001", rep_date="2026-08-31", rep_end="2027-02-28",
              net=1000.0, tot=1060.0, liabs=60.0, reg="EXAMPLE ETF TRUST",
              series_name="Example Treasury Bill ETF", final="N"):  # fmt: skip
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<edgarSubmission xmlns="{NS}" xmlns:com="http://www.sec.gov/edgar/common">
  <headerData><submissionType>NPORT-P</submissionType></headerData>
  <formData>
    <genInfo>
      <regName>{reg}</regName><regCik>0004444444</regCik>
      <seriesName>{series_name}</seriesName><seriesId>{series}</seriesId>
      <repPdEnd>{rep_end}</repPdEnd><repPdDate>{rep_date}</repPdDate>
      <isFinalFiling>{final}</isFinalFiling>
    </genInfo>
    <fundInfo><totAssets>{tot}</totAssets><totLiabs>{liabs}</totLiabs>
      <netAssets>{net}</netAssets></fundInfo>
    <invstOrSecs>{"".join(rows)}
    </invstOrSecs>
  </formData>
</edgarSubmission>"""


COLLATERAL_ATTR = '<cashCollateralCondition isCashCollateral="Y" cashCollateralVal="5"/>'

# T-bill fund with liabilities: the filing's percentages add up to 106.5 %.
BILL_ROWS = [
    row("United States Treasury", 60.0, cusip="912797AA1", isin="US912797AA19", value=600,
        asset="STIV", issuer="UST", maturity="2026-10-20", title="U.S. Treasury Bills"),
    row("United States Treasury", 45.0, cusip="912797BB2", value=450, asset="STIV",
        issuer="UST", maturity="2027-01-15", title="U.S. Treasury Bills"),
    row("Example Government Money Fund", 1.0, cusip="11111M101", value=10, asset="STIV",
        issuer="RF"),
    row("Example Government Money Fund", 0.5, cusip="11111M101", value=5, asset="STIV",
        issuer="RF", lending=COLLATERAL_ATTR),
]  # fmt: skip

FUTURE = (
    '<derivativeInfo><futrDeriv derivCat="FUT"><notionalAmt>400</notionalAmt>'
    "</futrDeriv></derivativeInfo>"
)
# Equity fund: collateral row, a future, a short; no tickers except BETA.
EQUITY_ROWS = [
    row("Acme Chips Corp", 50.0, cusip="00100A101", isin="US00100A1012", value=1000),
    row("Beta Devices Inc", 30.0, cusip="00200B102", ticker="BETA", value=600),
    row("Gamma Foundry Ltd", 15.0, cusip="00300C103", value=300, country="TW"),
    row("Example Index Future", 0.2, value=4, asset="DE", issuer="CORP", payoff="N/A",
        derivative=FUTURE),
    row("Shorted Widgets Co", -5.0, cusip="00400D104", value=-100, payoff="Short"),
    row("Example Liquidity Fund", 4.0, cusip="11111M101", value=80, asset="STIV", issuer="RF",
        lending="<isCashCollateral>Y</isCashCollateral>"),
]  # fmt: skip


def bill_report():
    return parse_nport(nport_xml(BILL_ROWS), cik="4444444", accession="0004444444-26-000003")


def equity_report():
    xml = nport_xml(
        EQUITY_ROWS, rep_date="2026-11-30", rep_end="2027-03-31", net=2000.0, tot=2010.0,
        liabs=10.0, series="S000000002", series_name="Example Chip ETF",
    )  # fmt: skip
    return parse_nport(xml, cik="4444444", accession="0004444444-26-000010")


# -- N-PORT parsing and weights ----------------------------------------------------------


def test_parse_nport_reads_report_date_not_fiscal_year_end():
    report = bill_report()
    assert report.report_date == date(2026, 8, 31)  # repPdDate
    assert report.fiscal_year_end == date(2027, 2, 28)  # repPdEnd, in the future
    assert report.series_id == "S000000001"
    assert report.net_assets == 1000.0 and report.total_liabilities == 60.0
    assert len(report.rows) == 4
    assert report.rows[0].cusip == "912797AA1" and report.rows[0].isin == "US912797AA19"
    assert report.rows[0].lei is None  # "N/A" is not an identifier
    assert report.rows[0].maturity == date(2026, 10, 20)
    assert math.isclose(report.raw_pct_sum, 106.5)
    assert math.isclose(report.long_pct_sum, 106.0)  # collateral left out
    assert math.isclose(report.collateral_pct, 0.5)
    assert report.document_url.endswith("/4444444/000444444426000003/primary_doc.xml")


def test_holdings_rescale_liability_gross_up_and_flag_stale():
    snap = holdings_from_nport(bill_report(), today=TODAY, fetched_at=NOW)
    weights = [h.weight for h in snap.holdings]
    # 60/106, 45/106, 1/106; the collateral row is gone.
    assert [round(w, 6) for w in weights] == [0.566038, 0.424528, 0.009434]
    assert math.isclose(snap.coverage, 1.0)
    assert snap.as_of == date(2026, 8, 31) and snap.provenance.as_of == date(2026, 8, 31)
    assert snap.provenance.source == "sec_nport"
    assert snap.provenance.flags == [Flag.STALE]  # 104 days old
    assert all(h.ticker is None for h in snap.holdings)
    assert snap.holdings[0].cusip == "912797AA1"
    assert snap.holdings[0].asset_category == "STIV" and snap.holdings[0].issuer_category == "UST"
    json.dumps(snap.model_dump(mode="json"), allow_nan=False)


def test_holdings_skip_derivatives_keep_shorts_and_flag_partial():
    report = equity_report()
    assert report.derivative_count == 1 and report.derivative_notional_usd == 400.0
    assert math.isclose(report.long_pct_sum, 95.0)
    snap = holdings_from_nport(report, today=TODAY, fetched_at=NOW)
    by_name = {h.name: h for h in snap.holdings}
    assert set(by_name) == {
        "Acme Chips Corp",
        "Beta Devices Inc",
        "Gamma Foundry Ltd",
        "Shorted Widgets Co",
    }
    assert math.isclose(by_name["Acme Chips Corp"].weight, 50 / 95)
    assert math.isclose(by_name["Shorted Widgets Co"].weight, -5 / 95)
    assert by_name["Beta Devices Inc"].ticker == "BETA"  # from identifiers/ticker
    assert by_name["Gamma Foundry Ltd"].country == "TW"
    assert snap.holdings[-1].name == "Shorted Widgets Co"  # sorted by weight
    assert math.isclose(snap.coverage, 1.0)
    # Notional 400 of 2,000 net assets = 20 % > 10 %; 13 days old is not stale.
    assert snap.provenance.flags == [Flag.PARTIAL]


def test_holdings_take_mapped_tickers_for_rows_without_one():
    snap = holdings_from_nport(
        equity_report(), today=TODAY, tickers={"00100A101": "ACME", "US00300C1030": "GAMM"}
    )
    by_name = {h.name: h for h in snap.holdings}
    assert by_name["Acme Chips Corp"].ticker == "ACME"
    assert by_name["Gamma Foundry Ltd"].ticker is None  # mapped id is not its ISIN


def test_describe_nport_notes_in_both_languages():
    notes = describe_nport(bill_report(), today=TODAY)
    assert notes[0] == (
        "Holdings as of 2026-08-31 (104 days old) from the SEC N-PORT filing 0004444444-26-000003."
    )
    assert any("106.5% of net assets" in n and "6.0% of net assets" in n for n in notes)
    assert any("0.50% of net assets is reinvested cash collateral" in n for n in notes)
    zh = describe_nport(equity_report(), today=TODAY, lang="zh")
    assert zh[0].startswith("持仓数据截至 2026-11-30（距今 13 天）")
    assert any("1 个衍生品头寸" in n and "20.00%" in n for n in zh)
    assert any("1 个空头头寸" in n for n in zh)


def test_parse_nport_fills_missing_pct_from_value_and_rejects_non_nport():
    xml = nport_xml([row("Acme Chips Corp", None, cusip="00100A101", value=250)], net=1000.0)
    report = parse_nport(xml, cik="4444444", accession="0004444444-26-000004")
    assert math.isclose(report.rows[0].pct_value, 25.0)
    with pytest.raises(ValueError, match="repPdDate"):
        parse_nport(nport_xml([]).replace("<repPdDate>2026-08-31</repPdDate>", ""),
                    cik="1", accession="0004444444-26-000005")  # fmt: skip
    with pytest.raises(ValueError, match="not XML"):
        parse_nport(b"<html>", cik="1", accession="0004444444-26-000006")


def test_no_long_holdings_is_not_covered():
    xml = nport_xml([row("Only Short", -3.0, cusip="00400D104", payoff="Short")])
    report = parse_nport(xml, cik="4444444", accession="0004444444-26-000007")
    with pytest.raises(NotCovered):
        holdings_from_nport(report, today=TODAY)


def test_asset_mix_and_class():
    mix = nport_asset_mix(bill_report())
    assert math.isclose(mix["treasury_bills"], 105 / 106)
    assert math.isclose(mix["cash"], 1 / 106)
    assert nport_asset_class(bill_report()) == "treasury_bills"
    assert nport_asset_class(equity_report()) == "equity"
    # A long Treasury note (maturity beyond 397 days) is a bond, not a bill.
    note = nport_xml([row("United States Treasury", 100.0, cusip="91282CAA1", asset="DBT",
                          issuer="UST", maturity="2030-05-15")])  # fmt: skip
    assert nport_asset_class(parse_nport(note, cik="1", accession="0004444444-26-000008")) == "bond"


def test_sic_sector_and_issuer_names():
    assert sic_sector("3674") == "Information Technology"
    assert sic_sector(6211) == "Financials"
    assert sic_sector("6798") == "Real Estate"
    assert sic_sector("2834") == "Health Care"
    assert sic_sector("9999") is None and sic_sector(None) is None and sic_sector("x") is None
    assert issuer_from_name("SPDR S&P 500 ETF TRUST") == "spdr"
    assert issuer_from_name("SELECT SECTOR SPDR TRUST") == "spdr"
    assert issuer_from_name("VanEck ETF Trust") == "vaneck"
    assert issuer_from_name("iSHARES TRUST") is None


# -- provider: identity, classification, filing selection --------------------------------

TICKERS = "https://www.sec.gov/files/company_tickers.json"
FUNDS = "https://www.sec.gov/files/company_tickers_mf.json"
BROWSE = "https://www.sec.gov/cgi-bin/browse-edgar"
EFTS = "https://efts.sec.gov/LATEST/search-index"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/4444444"

COMPANY_MAP = {
    "0": {"cik_str": 1111111, "ticker": "ACME", "title": "ACME CHIPS CORP"},
    "1": {"cik_str": 2222222, "ticker": "GOLDX", "title": "EXAMPLE GOLD TRUST"},
    "2": {"cik_str": 3333333, "ticker": "BIGF", "title": "SPDR EXAMPLE 500 ETF TRUST"},
}
FUND_MAP = {
    "fields": ["cik", "seriesId", "classId", "symbol"],
    "data": [
        [4444444, "S000000001", "C000000001", "TBIL"],
        [4444444, "S000000002", "C000000002", "CHIP"],
    ],
}


def submissions(cik, name, entity, sic, filings=(), tickers=()):
    keys = ["accessionNumber", "filingDate", "reportDate", "form", "primaryDocument"]
    recent = {k: [f.get(k, "") for f in filings] for k in keys}
    return {
        "cik": cik,
        "name": name,
        "entityType": entity,
        "sic": sic,
        "sicDescription": {"3674": "Semiconductors & Related Devices"}.get(sic, ""),
        "tickers": list(tickers),
        "exchanges": ["Nasdaq"] * len(tickers),
        "filings": {"recent": recent, "files": []},
    }


def atom(entries):
    body = "".join(
        f"""<entry><content type="text/xml">
          <accession-number>{acc}</accession-number><filing-date>{filed}</filing-date>
          <filing-href>{ARCHIVE}/{acc.replace("-", "")}/{acc}-index.htm</filing-href>
          <filing-type>{form}</filing-type></content>
          <updated>{filed}T16:00:00-04:00</updated></entry>"""
        for acc, form, filed in entries
    )
    return f'<?xml version="1.0" encoding="ISO-8859-1" ?><feed xmlns="http://www.w3.org/2005/Atom">{body}</feed>'


def doc_url(acc):
    return f"{ARCHIVE}/{acc.replace('-', '')}/primary_doc.xml"


BASE_ROUTES = {TICKERS: COMPANY_MAP, FUNDS: FUND_MAP}


def test_classification_operating_company_trust_and_unknown():
    routes = {
        **BASE_ROUTES,
        "https://data.sec.gov/submissions/CIK0001111111.json": submissions(
            "1111111", "ACME CHIPS CORP", "operating", "3674", tickers=["ACME"]
        ),
        "https://data.sec.gov/submissions/CIK0002222222.json": submissions(
            "2222222", "EXAMPLE GOLD TRUST", "operating", "6221", tickers=["GOLDX"]
        ),
    }
    provider, router = make_provider(routes)
    infos = provider.get_security_info(["acme", "GOLDX", "NOPE"])
    assert set(infos) == {"ACME", "GOLDX"}
    acme = infos["ACME"]
    assert acme.quote_type == "EQUITY" and acme.asset_class == "equity"
    assert acme.sector == "Information Technology" and acme.taxonomy == "sic"
    assert acme.industry == "Semiconductors & Related Devices"
    assert acme.exchange == "Nasdaq" and acme.cik == "0001111111"
    gold = infos["GOLDX"]
    # A commodity trust is not a common stock and its SIC says nothing about it.
    assert gold.quote_type is None and gold.asset_class is None and gold.sector is None
    for request in router.requests:
        assert request.headers["User-Agent"].endswith(CONTACT)


def test_no_contact_email_makes_no_request():
    provider, router = make_provider(BASE_ROUTES, contact="")
    assert provider.is_configured() is False
    with pytest.raises(SecContactMissing, match="contact email"):
        provider.get_holdings("TBIL")
    with pytest.raises(SecContactMissing):
        provider.get_security_info(["ACME"])
    assert router.requests == []


def test_series_holdings_use_newest_original_filing_and_ignore_old_amendment():
    feed = atom(
        [
            ("0004444444-26-000003", "NPORT-P", "2026-10-22"),
            ("0004444444-26-000002", "NPORT-P", "2026-07-24"),
            ("0004444444-26-000001", "NPORT-P/A", "2026-06-04"),
            ("0004444444-26-000000", "497K", "2026-06-01"),
        ]
    )
    routes = {
        **BASE_ROUTES,
        f"{BROWSE}?CIK=S000000001": feed,
        doc_url("0004444444-26-000003"): nport_xml(BILL_ROWS),
    }
    provider, router = make_provider(routes)
    snap = provider.get_holdings("tbil")
    assert snap is not None and snap.fund_symbol == "TBIL"
    assert snap.as_of == date(2026, 8, 31)
    assert Flag.STALE in snap.provenance.flags
    # Only the newest original was downloaded; the older amendment was not.
    assert [u for u in router.urls() if u.endswith(".xml")] == [doc_url("0004444444-26-000003")]
    notes = provider.holdings_notes("TBIL")
    assert notes[0].startswith("Holdings as of 2026-08-31")
    # Second call: the parsed filing comes from the cache.
    before = len(router.requests)
    provider.get_holdings("TBIL")
    assert len(router.requests) == before


def test_amendment_of_the_same_period_replaces_the_original():
    feed = atom(
        [
            ("0004444444-26-000005", "NPORT-P/A", "2026-11-05"),
            ("0004444444-26-000003", "NPORT-P", "2026-10-22"),
        ]
    )
    amended_rows = [*BILL_ROWS[:1], row("United States Treasury", 46.0, cusip="912797BB2",
                    value=460, asset="STIV", issuer="UST", maturity="2027-01-15")]  # fmt: skip
    routes = {
        **BASE_ROUTES,
        f"{BROWSE}?CIK=S000000001": feed,
        doc_url("0004444444-26-000003"): nport_xml(BILL_ROWS),
        doc_url("0004444444-26-000005"): nport_xml(amended_rows),
    }
    provider, _ = make_provider(routes)
    report = provider.nport_report("TBIL")
    assert report.accession == "0004444444-26-000005" and report.form == "NPORT-P/A"
    assert math.isclose(report.long_pct_sum, 106.0)


def test_amendment_of_an_older_period_is_ignored():
    feed = atom(
        [
            ("0004444444-26-000006", "NPORT-P/A", "2026-11-05"),
            ("0004444444-26-000003", "NPORT-P", "2026-10-22"),
        ]
    )
    routes = {
        **BASE_ROUTES,
        f"{BROWSE}?CIK=S000000001": feed,
        doc_url("0004444444-26-000003"): nport_xml(BILL_ROWS),
        doc_url("0004444444-26-000006"): nport_xml(BILL_ROWS, rep_date="2026-05-31"),
    }
    provider, _ = make_provider(routes)
    assert provider.nport_report("TBIL").accession == "0004444444-26-000003"


def test_full_text_search_fallback_sorts_hits_itself():
    def hit(acc, period, filed):
        return {
            "_id": f"{acc}:primary_doc.xml",
            "_source": {"ciks": ["0004444444"], "period_ending": period, "file_date": filed,
                        "form": "NPORT-P"},
        }  # fmt: skip

    hits = [
        hit("0004444444-24-000001", "2024-08-31", "2024-10-25"),
        hit("0004444444-26-000003", "2026-08-31", "2026-10-22"),
        hit("0004444444-25-000001", "2025-08-31", "2025-10-24"),
    ]
    routes = {
        **BASE_ROUTES,
        f"{BROWSE}?CIK=S000000001": atom([("0004444444-26-000000", "497K", "2026-06-01")]),
        EFTS: {"hits": {"total": {"value": 3}, "hits": hits}},
        doc_url("0004444444-26-000003"): nport_xml(BILL_ROWS),
    }
    provider, router = make_provider(routes)
    report = provider.nport_report("TBIL")
    assert report.accession == "0004444444-26-000003"
    efts = next(r for r in router.requests if str(r.url).startswith(EFTS))
    assert efts.url.params["q"] == '"S000000001"' and efts.url.params["forms"] == "NPORT-P"


def test_filing_of_another_series_is_skipped():
    feed = atom([("0004444444-26-000003", "NPORT-P", "2026-10-22")])
    routes = {
        **BASE_ROUTES,
        f"{BROWSE}?CIK=S000000002": feed,
        doc_url("0004444444-26-000003"): nport_xml(BILL_ROWS, series="S000000001"),
    }
    provider, _ = make_provider(routes)
    assert provider.get_holdings("CHIP") is None


def test_single_fund_registrant_uses_submissions_and_classifies_from_nport():
    filings = [
        {"accessionNumber": "0004444444-26-000020", "filingDate": "2026-11-25",
         "reportDate": "2026-09-30", "form": "NPORT-P",
         "primaryDocument": "xslFormNPORT-P_X01/primary_doc.xml"},
        {"accessionNumber": "0004444444-26-000019", "filingDate": "2026-08-27",
         "reportDate": "2026-06-30", "form": "NPORT-P", "primaryDocument": "primary_doc.xml"},
    ]  # fmt: skip
    folder = "https://www.sec.gov/Archives/edgar/data/3333333"
    routes = {
        **BASE_ROUTES,
        "https://data.sec.gov/submissions/CIK0003333333.json": submissions(
            "3333333", "SPDR EXAMPLE 500 ETF TRUST", "other", "", filings, tickers=["BIGF"]
        ),
        f"{folder}/000444444426000020/primary_doc.xml": nport_xml(
            EQUITY_ROWS, rep_date="2026-09-30", net=2000.0, series="S000000009"
        ),
    }
    provider, _ = make_provider(routes)
    info = provider.get_security_info(["BIGF"])["BIGF"]
    assert info.asset_class == "equity" and info.quote_type is None
    assert info.sec_series_id == "S000000009" and info.name == "SPDR EXAMPLE 500 ETF TRUST"
    snap = provider.get_holdings("BIGF")
    assert snap.as_of == date(2026, 9, 30)
    resolver = FundIssuerResolver(provider.client)
    assert resolver.issuer("BIGF") == "spdr"


def test_operating_company_has_no_holdings():
    routes = {
        **BASE_ROUTES,
        "https://data.sec.gov/submissions/CIK0001111111.json": submissions(
            "1111111", "ACME CHIPS CORP", "operating", "3674", tickers=["ACME"]
        ),
    }
    provider, _ = make_provider(routes)
    assert provider.get_holdings("ACME") is None
    assert provider.get_holdings("UNKNOWN") is None


def test_unreadable_filing_is_a_provider_error():
    feed = atom([("0004444444-26-000003", "NPORT-P", "2026-10-22")])
    routes = {
        **BASE_ROUTES,
        f"{BROWSE}?CIK=S000000001": feed,
        doc_url("0004444444-26-000003"): "<html>maintenance</html>",
    }
    provider, _ = make_provider(routes)
    with pytest.raises(ProviderError, match="could not be read"):
        provider.get_holdings("TBIL")


# -- OpenFIGI ------------------------------------------------------------------------------

FIGI_URL = "https://api.openfigi.com/v3/mapping"


def figi_answer(job):
    value = job["idValue"]
    if value.startswith("912797"):
        return {"data": [{"figi": "BBG0TBILL001", "ticker": "B 0 10/20/26", "marketSector": "Govt",
                          "securityType2": "Bill", "exchCode": "US"}]}  # fmt: skip
    if value.startswith("NOPE"):
        return {"warning": "No identifier found."}
    ticker = {"00100A101": "ACME", "00300C103": "GAMM/B"}.get(value, "T" + value[:4])
    return {
        "data": [
            {"figi": "BBG0" + value[:8], "ticker": ticker, "marketSector": "Equity",
             "exchCode": "US", "securityType": "Common Stock", "name": "X"}
        ]
    }  # fmt: skip


class FigiServer:
    def __init__(self, status_for=None):
        self.posts: list[list[dict]] = []
        self.headers: list[httpx.Headers] = []
        self.status_for = status_for or (lambda n, jobs: 200)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        jobs = json.loads(request.content)
        self.posts.append(jobs)
        self.headers.append(request.headers)
        status = self.status_for(len(self.posts), jobs)
        if status != 200:
            return httpx.Response(status, text="limit", headers={"Retry-After": "0"})
        return httpx.Response(200, json=[figi_answer(j) for j in jobs])


def test_openfigi_keyless_batches_of_ten_and_cache():
    server = FigiServer()
    http, _ = make_http(server)
    store = Store(":memory:")
    mapper = OpenFigiMapper(http, store=store, clock=lambda: NOW)
    ids = [("ID_CUSIP", f"{i:05d}X10{i % 10}") for i in range(23)]
    out = mapper.map_ids(ids)
    assert [len(p) for p in server.posts] == [10, 10, 3]
    assert all(job["exchCode"] == "US" for job in server.posts[0])
    assert KEY_HEADER.lower() not in server.headers[0]
    assert len(out) == 23 and all(m is not None for m in out.values())
    # Cached (in the store): a fresh mapper asks nothing.
    again = OpenFigiMapper(http, store=store, clock=lambda: NOW).map_ids(ids)
    assert len(server.posts) == 3 and again == out


def test_openfigi_listed_tickers_only():
    server = FigiServer()
    http, _ = make_http(server)
    mapper = OpenFigiMapper(http, clock=lambda: NOW)
    tickers = mapper.tickers(
        [("ID_CUSIP", "912797AA1"), ("ID_CUSIP", "00300C103"), ("ID_ISIN", "NOPE00000001")]
    )
    assert tickers == {
        ("ID_CUSIP", "912797AA1"): None,  # a T-bill pseudo ticker is not a listing
        ("ID_CUSIP", "00300C103"): "GAMM-B",  # SEC spelling of a share class
        ("ID_ISIN", "NOPE00000001"): None,
    }
    assert normalize_listed_ticker("BRK.B") == "BRK-B"
    assert normalize_listed_ticker("2602335D") is None
    assert normalize_listed_ticker(" n/a ") is None


def test_openfigi_max_requests_and_rate_limit_keep_partial_results():
    server = FigiServer(status_for=lambda n, jobs: 429 if n >= 2 else 200)
    http, _ = make_http(server)
    mapper = OpenFigiMapper(http, clock=lambda: NOW)
    ids = [("ID_CUSIP", f"{i:05d}X10{i % 10}") for i in range(25)]
    assert len(mapper.map_ids(ids, max_requests=1)) == 10
    with pytest.raises(RateLimited) as caught:
        mapper.map_ids(ids)
    assert len(caught.value.partial) == 10  # the first ten, from the cache


def test_openfigi_key_raises_batch_size_and_stays_secret():
    secret = "figi-secret-key-123"
    server = FigiServer(status_for=lambda n, jobs: 413 if len(jobs) > 10 else 200)
    http, _ = make_http(server)
    mapper = OpenFigiMapper(http, secret, clock=lambda: NOW)
    assert mapper.has_key and mapper.jobs_per_request == 100
    out = mapper.map_ids([("ID_CUSIP", f"{i:05d}X10{i % 10}") for i in range(12)])
    # 12 jobs in one request -> 413 -> retried as 10 + 2.
    assert [len(p) for p in server.posts] == [12, 10, 2] and len(out) == 12
    assert server.headers[0][KEY_HEADER] == secret

    rejecting = FigiServer(status_for=lambda n, jobs: 401)
    http2, _ = make_http(rejecting)
    with pytest.raises(AuthRequired) as caught:
        OpenFigiMapper(http2, secret, clock=lambda: NOW).map_ids([("ID_CUSIP", "00100A101")])
    assert secret not in str(caught.value)


def test_sec_holdings_get_tickers_from_openfigi_and_note_the_rest():
    figi = FigiServer(status_for=lambda n, jobs: 200)

    feed = atom([("0004444444-26-000010", "NPORT-P", "2026-12-01")])
    sec_routes = {
        **BASE_ROUTES,
        f"{BROWSE}?CIK=S000000002": feed,
        doc_url("0004444444-26-000010"): nport_xml(
            EQUITY_ROWS, rep_date="2026-11-30", net=2000.0, series="S000000002"
        ),
        FIGI_URL: figi,
    }
    provider, router = make_provider(sec_routes, mapper=True)
    snap = provider.get_holdings("CHIP")
    by_name = {h.name: h for h in snap.holdings}
    assert by_name["Acme Chips Corp"].ticker == "ACME"
    assert by_name["Beta Devices Inc"].ticker == "BETA"  # from the filing, not asked
    assert by_name["Gamma Foundry Ltd"].ticker == "GAMM-B"
    asked = [job["idValue"] for job in figi.posts[0]]
    # Equity rows without a ticker, largest first; collateral, derivative and BETA not asked.
    assert asked == ["00100A101", "00300C103", "00400D104"]


def test_sec_holdings_survive_an_openfigi_failure():
    figi = FigiServer(status_for=lambda n, jobs: 500)
    feed = atom([("0004444444-26-000010", "NPORT-P", "2026-12-01")])
    routes = {
        **BASE_ROUTES,
        f"{BROWSE}?CIK=S000000002": feed,
        doc_url("0004444444-26-000010"): nport_xml(
            EQUITY_ROWS, rep_date="2026-11-30", net=2000.0, series="S000000002"
        ),
        FIGI_URL: figi,
    }
    provider, _ = make_provider(routes, mapper=True)
    snap = provider.get_holdings("CHIP")
    by_name = {h.name: h for h in snap.holdings}
    assert by_name["Acme Chips Corp"].ticker is None
    assert by_name["Acme Chips Corp"].cusip == "00100A101"
    notes = provider.holdings_notes("CHIP")
    assert any(n.startswith("Tickers could not be looked up on OpenFIGI") for n in notes)
    # Acme 50 + Gamma 15 + the short's 5 points, over the 95 long points: 73.7 %.
    assert any("without a ticker yet: 3 (73.7% of the fund)" in n for n in notes)


# -- review fixes --------------------------------------------------------------------------


def test_normalize_listed_ticker_reads_bloomberg_exchange_suffixes():
    # Some filers and issuer files write "TICKER XX" composites.
    assert normalize_listed_ticker("NVDA US") == "NVDA"
    assert normalize_listed_ticker("aapl uw") == "AAPL"
    assert normalize_listed_ticker("BRK/B US") == "BRK-B"
    assert normalize_listed_ticker("ASML NA") is None  # a foreign listing, no US ticker
    assert normalize_listed_ticker("7203 JP") is None
    assert normalize_listed_ticker("BRK B") == "BRK-B"  # a one-letter share class stays
    assert normalize_listed_ticker("B 0 10/20/26") is None


def test_holdings_keep_lei_and_maturity_from_the_filing():
    xml = nport_xml([
        row("Acme Chips Corp", 60.0, cusip="00100A101", value=600),
        row("United States Treasury", 40.0, cusip="912797AA1", value=400, asset="STIV",
            issuer="UST", maturity="2026-10-20"),
    ])  # fmt: skip
    xml = xml.replace("<lei>N/A</lei><title>Acme", "<lei>5493001ACME0000000X1</lei><title>Acme")
    snap = holdings_from_nport(
        parse_nport(xml, cik="4444444", accession="0004444444-26-000011"), today=TODAY
    )
    by_name = {h.name: h for h in snap.holdings}
    assert by_name["Acme Chips Corp"].lei == "5493001ACME0000000X1"
    assert by_name["Acme Chips Corp"].maturity is None
    assert by_name["United States Treasury"].maturity == date(2026, 10, 20)
    assert by_name["United States Treasury"].lei is None


def test_feed_page_with_only_amendments_asks_for_a_longer_feed():
    # The 40-entry page holds only an amendment of an old period; the newest
    # original filing is further down and must decide the period.
    others = [(f"0004444444-26-0001{i:02d}", "497K", "2026-11-01") for i in range(39)]
    short_page = atom([("0004444444-26-000006", "NPORT-P/A", "2026-11-05"), *others])
    long_page = atom(
        [("0004444444-26-000006", "NPORT-P/A", "2026-11-05"),
         ("0004444444-26-000003", "NPORT-P", "2026-10-22")]
    )  # fmt: skip

    def feed(request):
        page = short_page if request.url.params["count"] == "40" else long_page
        return httpx.Response(200, content=page.encode())

    routes = {
        **BASE_ROUTES,
        f"{BROWSE}?CIK=S000000001": feed,
        doc_url("0004444444-26-000003"): nport_xml(BILL_ROWS),
        doc_url("0004444444-26-000006"): nport_xml(BILL_ROWS, rep_date="2026-05-31"),
    }
    provider, router = make_provider(routes)
    report = provider.nport_report("TBIL")
    assert report.accession == "0004444444-26-000003"
    assert report.report_date == date(2026, 8, 31)
    counts = [r.url.params["count"] for r in router.requests if "browse-edgar" in str(r.url)]
    assert counts == ["40", "100"]


def test_derivative_heavy_fund_gets_no_asset_class_from_its_holdings():
    # A leveraged equity fund: swaps carry the exposure, the holdings are bills.
    swap = (
        '<derivativeInfo><swapDeriv derivCat="SWP"><notionalAmt>2000</notionalAmt>'
        "</swapDeriv></derivativeInfo>"
    )
    xml = nport_xml([
        row("United States Treasury", 90.0, cusip="912797AA1", value=900, asset="STIV",
            issuer="UST", maturity="2026-10-20"),
        row("Example Total Return Swap", 5.0, value=50, asset="DE", payoff="N/A",
            derivative=swap),
    ], net=1000.0)  # fmt: skip
    report = parse_nport(xml, cik="4444444", accession="0004444444-26-000012")
    assert report.derivative_notional_share == 2.0
    assert nport_asset_class(report) is None  # not "treasury_bills"
    snap = holdings_from_nport(report, today=TODAY)
    assert Flag.PARTIAL in snap.provenance.flags


def test_fund_row_without_a_usable_series_id_has_no_report():
    funds = {
        "fields": ["cik", "seriesId", "classId", "symbol"],
        "data": [[4444444, None, "C000000003", "NOSR"], [4444444, "bad", "C000000004", "BADS"]],
    }
    provider, router = make_provider({TICKERS: COMPANY_MAP, FUNDS: funds})
    assert provider.get_holdings("NOSR") is None
    assert provider.get_holdings("BADS") is None
    infos = provider.get_security_info(["NOSR", "BADS"])
    assert infos["NOSR"].asset_class is None and infos["NOSR"].cik == "0004444444"
    assert not any("browse-edgar" in u for u in router.urls())
