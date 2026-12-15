# Data sources

Every source runs on your machine, for you only. The app ships no keys and no
data; fetched data is kept in your local database and never committed to the
repository. The Settings page shows the state of each source (ready, needs a
key, needs your acknowledgement, needs the contact address) and the result of
the last refresh.

When a source fails or is missing, the review still runs: the app uses what
is stored, marks the data as missing, partial, stale or estimated, and says
which part of the portfolio is affected. A section that cannot be computed is
left out with the reason.

## Requirements in short

| Requirement | Setting | Sources that need it |
|---|---|---|
| Acknowledge Yahoo's terms | `marketdata.yahoo_consent` (Setup page, Settings > Market data, `pfr init --accept-yahoo-terms`) | Yahoo market data, Yahoo earnings dates, Yahoo dividends |
| Acknowledge the headline feeds' terms | `events.news_feeds_consent` (Setup page, Settings > Events) | Google News RSS, Yahoo Finance RSS |
| Contact email address | `general.contact_email` | SEC EDGAR (all uses), SPDR and VanEck holdings, BLS releases |
| Your own free key | `[marketdata.api_keys]`: `tiingo`, `alphavantage`, `finnhub`, `fred`, `openfigi` | the keyed sources below |

## Broker

| Source | Used for | Needs | Terms |
|---|---|---|---|
| IBKR Flex Web Service (`ndcdyn.interactivebrokers.com`) | positions, trades, cash transactions, NAV, account type (from Account Capabilities, Customer Type, Account Type and IB Entity) | Flex token and query id | your own account data; one request per second, ten per minute per token ([IBKR guide](https://www.ibkrguides.com/clientportal/performanceandstatements/flex3.htm)) |

Without it: import a Flex XML file or CSV files ([SETUP.md](SETUP.md)). A
Flex XML file carries the account type when its query includes those fields;
CSV files never do, so CSV users set it on the Setup page or in Settings >
Account type (`account.capability`, `account.is_ira`). The setting only fills in what the broker data leaves
unknown.

## Market data

Providers are tried per capability in a fixed order. A keyed provider comes
first once you add its key; partial sources come last.

| Capability | Order |
|---|---|
| Daily prices and corporate actions | Tiingo (key) -> Yahoo |
| Classification (asset class, sector, industry, country) | your asset-class overrides -> Yahoo -> Finnhub (key) -> SEC SIC codes and N-PORT |
| Fund holdings (look-through) | Alpha Vantage (key) -> SPDR and VanEck daily files -> SEC N-PORT -> Yahoo top 10 |
| Option chains | Yahoo |
| FX rates | Frankfurter -> Yahoo |
| Rates (3-month T-bill) | FRED |

| Provider | Used for | Needs | Terms | Without it |
|---|---|---|---|---|
| **Yahoo Finance** via `yfinance` | daily prices with dividends and splits, classification, option chains, top-10 fund holdings; yfinance's own caches are kept in `cache/yfinance/` in the settings folder | acknowledgement | no official API; Yahoo's terms forbid automated collection without permission, and `yfinance` presents itself to Yahoo as a Chrome browser; at your own risk, for personal use only ([terms](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html)) | prices only with a Tiingo key, otherwise risk, factor and scenario sections are missing; no option chains, so hedge pricing is unavailable; classification from Finnhub or SEC SIC codes |
| **Frankfurter** (`api.frankfurter.dev`) | ECB reference FX rates, used to turn the daily returns of holdings priced in another currency into base-currency returns for the risk and factor numbers. Positions themselves are valued with the FX rates in the broker statement | nothing | free use; the ECB must be cited as the source ([Frankfurter](https://frankfurter.dev/)) | Yahoo FX rates; without either, those returns stay in their own currency and the risk and factor sections say so |
| **FRED** (`fred.stlouisfed.org`, keyless CSV) | 3-month T-bill yield for option pricing and hedge costs | nothing | public domain, citation requested; no excessive automated use ([FRED terms](https://fred.stlouisfed.org/legal/)) | option values and hedge costs note the missing rate |
| **Tiingo** | daily prices and corporate actions | your free key | free tier for internal use only, not to be shared ([pricing](https://www.tiingo.com/about/pricing)) | Yahoo prices |
| **Alpha Vantage** | full ETF holdings with weights | your free key (25 requests a day) | free tier ([terms](https://www.alphavantage.co/terms_of_service/)) | issuer files, N-PORT or Yahoo top 10 |
| **Finnhub** | company classification | your free key | personal use ([terms](https://finnhub.io/terms-of-service)) | Yahoo or SEC classification |
| **SPDR (SSGA)**, **VanEck** | daily holdings files of their ETFs | contact email (the fund's issuer is found through SEC EDGAR) | each issuer's website terms of use apply (sites: [ssga.com](https://www.ssga.com/), [vaneck.com](https://www.vaneck.com/)); the files are read for your own use and never redistributed | N-PORT holdings, which are one to three months old |
| **SEC EDGAR** (`www.sec.gov`, `data.sec.gov`, `efts.sec.gov`) | SIC codes, fund identity, quarterly N-PORT holdings | contact email | public information; declared User-Agent with a contact address required; the app stays at half the SEC's rate limit ([SEC developer resources](https://www.sec.gov/about/developer-resources)) | no SEC classification or N-PORT look-through |
| **OpenFIGI** (`api.openfigi.com`) | CUSIP and ISIN to ticker for N-PORT holdings | nothing; a free key raises the rate limit | free and open to the public ([OpenFIGI API](https://www.openfigi.com/api)) | N-PORT holdings without a ticker cannot be joined with your positions |

Sectors from SEC SIC codes use the names of the 11 GICS sectors, assigned by
the app's own SIC-to-sector table. GICS is a trademark of MSCI and S&P Dow
Jones Indices; the app uses only the sector names, no GICS classification
data.

Where the free data is weak, the app says so:

- **Fund look-through.** N-PORT is quarterly and one to three months old;
  Yahoo gives only the top 10 holdings, flagged partial with their coverage.
  The holdings date and source are shown. A fund without holdings is reported
  as unattributed, never filled in.
- **Option quotes.** Yahoo's quotes are often stale or wide off-hours and for
  illiquid contracts. Implied volatility is recomputed from the mid; quotes
  that fail the liquidity filter are not used.
- **Upcoming ETF ex-dates** are rarely published early. Projected dates are
  flagged estimated.

## Event sources

Sources run in this order on every review. Each one that needs something you
have not supplied is skipped, not failed, and the Events and Settings pages
say what it needs. One failing source never fails the review.

Upcoming events are fetched and kept for about four months ahead, so the
next earnings date of each holding is shown even when it is weeks away.
The lists of upcoming and recent events, in a review and on the Events
page, cover the next `review.events_ahead_days` (default 14) and the last
`review.events_back_days` (default 7); the next earnings and dividend dates of
each holding are listed separately, also when they fall outside that window.
On the Events page, minor market-wide rows (info-level releases and Treasury
bill auctions) are hidden until you ask for them; events of your holdings are
never hidden by severity.

| Source | Category | Used for | Needs | Terms | Without it |
|---|---|---|---|---|---|
| `sec_edgar` | filings | 8-K items, insider purchases and sales (Form 4), 13D/13G, late filings, delisting notices, restatements, going-concern language, fund prospectus changes | contact email | public SEC data ([SEC](https://www.sec.gov/about/developer-resources)) | no filing alerts and no document excerpts for the agents |
| `earnings_yahoo` | earnings | next earnings date and past surprises | Yahoo acknowledgement | Yahoo terms (above) | keyed calendars or SEC estimates |
| `earnings_alphavantage` | earnings | earnings calendar (one whole-market request a day, filtered to your holdings) | Alpha Vantage key | free tier (above) | other earnings sources |
| `earnings_finnhub` | earnings | earnings calendar with time of day | Finnhub key | personal use (above) | other earnings sources |
| `earnings_sec_cadence` | earnings | reported dates from 8-K item 2.02; the next date estimated from the company's reporting rhythm | contact email | public SEC data | earnings dates only from Yahoo or keyed sources |
| `distributions_yahoo` | distributions | dividends and fund distributions, ex-dates and pay dates; projected ex-dates flagged estimated | Yahoo acknowledgement | Yahoo terms (above) | no upcoming ex-date events; the dividend checks see only what the broker statement holds |
| `macro_fed` | macro | FOMC meetings, statements and minutes ([calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm)) | nothing | official public data | no FOMC events |
| `macro_bls` | macro | CPI, jobs and other BLS releases ([schedule](https://www.bls.gov/schedule/news_release/)) | contact email (BLS blocks anonymous clients) | official public data | no BLS release dates |
| `macro_bea` | macro | GDP and PCE releases ([schedule](https://www.bea.gov/news/schedule)) | nothing | official public data | no BEA release dates |
| `macro_treasury` | macro | upcoming Treasury auctions ([TreasuryDirect](https://www.treasurydirect.gov/auctions/upcoming/)) | nothing | official public data | no auction dates |
| `stress_fred` | stress | high-yield, investment-grade and CCC credit spreads, Baa spread, VIX, yield curve, financial-stress indices, once a day | nothing; with a FRED key the official API is used | FRED terms (above); the ICE BofA spreads (ICE Data Indices), the Baa spread (Moody's) and VIX (Cboe) are copyrighted series, for your internal use only and never shared ([FRED API terms](https://fred.stlouisfed.org/docs/api/terms_of_use.html)) | no market stress signals |
| `stress_short_interest` | stress | short interest of held names, twice a month ([FINRA](https://www.finra.org/finra-data/browse-catalog/equity-short-interest)) | nothing | FINRA public data | no short-interest signals |
| `stress_cboe` | stress | Cboe SKEW index ([SKEW page](https://www.cboe.com/us/indices/dashboard/SKEW/)) | nothing | Cboe's website terms of use apply; the index history file is read once a day for your own use and never redistributed | no SKEW signal |
| `news_finnhub` | news | company headlines and links | Finnhub key | personal use (above) | headlines only from the RSS feeds, if acknowledged |
| `news_google_rss` | news | headlines and links, searched by company name | headline-feed acknowledgement | Google's terms and robots.txt do not permit automated reading of these feeds ([terms](https://policies.google.com/terms)) | no Google headlines |
| `news_yahoo_rss` | news | headlines and links, filtered for relevance | headline-feed acknowledgement | Yahoo's terms forbid automated collection without permission and the feed host's robots.txt disallows all automated reading (Yahoo terms above) | no Yahoo headlines |
| `option_expiry` | positions | expiry dates of option contracts you hold | nothing | computed from your own positions | (always available) |

Withdrawing an acknowledgement takes effect for stored data too: events from
a source whose switch is now off are no longer used in reviews, shown to the
agents or listed on the pages, and a "sources disagree on the date" flag is
worked out again from the sources that remain.

Headline sources store the title, publisher, link and time only, never the
article text. The agents read headlines and SEC filing excerpts; SEC content
is public and may be stored and shown in full.

## Attribution

- FX rates: ECB reference rates, via Frankfurter; Yahoo Finance where
  Frankfurter has no rates. The Risk page shows this source line when returns
  of holdings were converted to the base currency.
- 3-month T-bill yield: Board of Governors of the Federal Reserve System, via
  FRED.
- Stress series: each stress-signal row on the Events page names its source,
  for FRED series with the series' owner (ICE Data Indices for the ICE BofA
  spreads, Moody's for the Baa spread, the Chicago Board Options Exchange for
  VIX, the Federal Reserve Banks of St. Louis and Chicago for the others).
- With a FRED key the app shows: "This product uses the FRED® API but is not
  endorsed or certified by the Federal Reserve Bank of St. Louis."
