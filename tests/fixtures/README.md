# Test fixtures

Every file here is synthetic: it has the shape of the real thing (column names,
attribute names, date formats, section order) and made-up values. No file was
downloaded from a broker or a data provider, and none holds a real account,
person, position or price series.

Rules for new fixtures:

- Keep them small and invent every value. Real tickers and public identifiers
  (ISIN, CUSIP, FIGI) are fine; real quantities, prices, quotes, filings text or
  API responses are not. Do not reuse a number of your own account, not even
  one share count: with `data/dev/positions.csv` present, the hygiene test
  looks for them (see CONTRIBUTING).
- Account numbers are placeholders such as `U0000000`; names, addresses and
  e-mail addresses use `example.com`-style values.
- List the new file below. `tests/test_repo_hygiene.py` fails for a fixture that
  is not listed.

| File | What it imitates |
|---|---|
| `csv/positions.csv` | Positions file for the CSV import adapter: stocks, an ETF, options (two strike/right spellings), a fractional share, cash in two currencies, a thousands separator. |
| `csv/trades.csv` | Trades file for the CSV import adapter: a sell, a duplicate buy pair, a timestamp with a zone, a foreign-currency trade, an unknown symbol. |
| `ibkr_flex/activity_basic.xml` | IBKR Activity Flex statement (XML, `yyyy-MM-dd`, realized/unrealized NAV mode) with positions, lots, trades, cash, dividends, accruals and made-up personal fields the parser must ignore. Account `U0000000`. |
| `ibkr_flex/activity_multicurrency.xml` | IBKR Activity Flex statement variant: `yyyyMMdd` dates, mark-to-market NAV mode, EUR holdings and cash, a canceled trade pair, unknown sections and attributes. |
| `ibkr_flex/activity_csv_format.txt` | An Activity Flex query saved as CSV instead of XML, which the adapter must reject with a clear message. |
