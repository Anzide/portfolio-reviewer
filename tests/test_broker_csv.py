import json
import os
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest

from portfolio_reviewer.brokers import make_adapter
from portfolio_reviewer.brokers.base import BrokerAdapter, BrokerError
from portfolio_reviewer.brokers.csv_import import (
    MESSAGES,
    CSVAdapter,
    CSVImportError,
    parse_positions_csv,
    parse_trades_csv,
)
from portfolio_reviewer.config import Config
from portfolio_reviewer.models import AssetClass, OptionRight, Side
from portfolio_reviewer.net import Http

FIXTURES = Path(__file__).parent / "fixtures" / "csv"
POSITIONS = FIXTURES / "positions.csv"
TRADES = FIXTURES / "trades.csv"
AS_OF = date(2026, 12, 11)
HEADER = "symbol,asset_class,quantity,price,cost_basis_price,currency"


def positions(text: str, **kw):
    return parse_positions_csv(text, as_of=AS_OF, **kw)


def test_positions_fixture_values():
    snap, warnings = positions(POSITIONS.read_text())
    assert warnings == []
    assert snap.source == "csv" and snap.as_of == AS_OF and snap.base_currency == "USD"
    goog = snap.position("GOOG")
    assert goog.instrument.asset_class is AssetClass.STOCK
    assert goog.instrument.name == "ALPHABET INC-CL C"
    assert goog.market_value == pytest.approx(9000.0)  # 30 x 300
    assert goog.cost_basis_money == pytest.approx(8865.0)  # 30 x 295.5
    assert goog.unrealized_pnl == pytest.approx(135.0)
    assert snap.position("GLD").instrument.asset_class is AssetClass.ETF

    put = snap.position("SOXX 270115P00250000")
    assert put.instrument.multiplier == 100  # default for options
    assert put.instrument.right is OptionRight.PUT and put.instrument.strike == 250
    assert put.market_value == pytest.approx(510.0)  # 1 x 5.10 x 100
    assert put.unrealized_pnl == pytest.approx(-110.65)  # 510 - 620.65

    call = snap.position("NVDA 270115C00200000")
    assert call.quantity == -2 and call.market_value == pytest.approx(-700.0)
    assert call.cost_basis_money == pytest.approx(-800.0)
    assert call.unrealized_pnl == pytest.approx(100.0)

    sap = snap.position("SAP")
    assert sap.fx_rate_to_base == pytest.approx(1.10)
    assert sap.market_value == pytest.approx(2000.0) and sap.market_value_base == pytest.approx(
        2200.0
    )
    assert snap.position("IBKR").quantity == pytest.approx(2.5)

    cash = {c.currency: c for c in snap.cash}
    assert cash["USD"].amount == pytest.approx(10000.50)  # "10,000.50"
    assert cash["EUR"].amount_base == pytest.approx(550.0)
    # positions 9,000 + 15,200 + 510 - 700 + 2,200 + 175 = 26,385; cash 10,550.50
    assert snap.summary.cash == pytest.approx(10550.50)
    assert snap.summary.net_liquidation == pytest.approx(36935.50)
    assert snap.summary.gross_position_value == pytest.approx(27785.0)
    assert snap.summary.maintenance_margin is None
    json.dumps(snap.model_dump(mode="json"), allow_nan=False)


def test_trades_fixture_values_and_stable_ids():
    snap, _ = positions(POSITIONS.read_text())
    instruments = {p.instrument.symbol: p.instrument for p in snap.positions}
    trades, warnings = parse_trades_csv(TRADES.read_text(), instruments=instruments)
    assert len(trades) == 5
    sell = trades[0]
    assert sell.trade_id == "T1" and sell.side is Side.SELL
    assert sell.proceeds == pytest.approx(14500.0) and sell.commission == pytest.approx(-1.0)
    assert sell.instrument.name == "ALPHABET INC-CL C"  # taken from the positions file
    assert sell.trade_datetime == datetime(2026, 11, 18)  # date only: naive midnight
    buy1, buy2 = trades[1], trades[2]
    assert buy1.commission == pytest.approx(-1.0)  # "-1.00" and "1.00" both mean paid
    assert buy1.proceeds == pytest.approx(-8850.0)
    assert buy1.trade_id.startswith("csv-") and buy1.trade_id != buy2.trade_id
    again, _ = parse_trades_csv(TRADES.read_text(), instruments=instruments)
    assert [t.trade_id for t in again] == [t.trade_id for t in trades]
    sap = trades[3]
    assert sap.trade_datetime == datetime(2026, 12, 4, 15, 30, tzinfo=UTC)
    assert sap.trade_date == date(2026, 12, 4)
    assert sap.currency == "EUR" and sap.fx_rate_to_base == pytest.approx(1.09)
    assert sap.commission == pytest.approx(-2.5)
    xyz = trades[4]
    assert xyz.instrument.asset_class is AssetClass.STOCK
    assert warnings and "XYZ" in warnings[0]


def test_adapter_reads_both_files_and_dates_snapshot_by_file_time(tmp_path):
    pos = tmp_path / "positions.csv"
    pos.write_bytes(POSITIONS.read_bytes())
    stamp = datetime(2026, 12, 10, 18, 0).timestamp()
    os.utime(pos, (stamp, stamp))
    adapter = CSVAdapter(pos, TRADES, lang="en")
    assert isinstance(adapter, BrokerAdapter)
    statement = adapter.fetch()
    assert statement.snapshot.as_of == date(2026, 12, 10)
    assert statement.period_start == date(2026, 11, 18) and statement.period_end == date(
        2026, 12, 10
    )
    assert len(statement.trades) == 5
    assert statement.cash_transactions == []
    fixed = CSVAdapter(pos, as_of=AS_OF).fetch()
    assert fixed.snapshot.as_of == AS_OF and fixed.trades == []


def test_cash_only_file_and_bom_and_semicolons():
    text = "﻿symbol;asset_class;quantity;price;cost_basis_price;currency\nUSD;cash;1250.5;;;USD\n"
    snap, _ = positions(text)
    assert snap.positions == [] and snap.summary.net_liquidation == pytest.approx(1250.5)


@pytest.mark.parametrize(
    "body",
    [
        "",  # header only
        "GOOG,stock,0,300,,USD\n",  # every row has quantity 0
        "USD,cash,0,,,USD\n",  # a zero cash balance
    ],
)
def test_a_positions_file_without_any_holding_is_refused(body):
    with pytest.raises(CSVImportError) as err:
        positions(f"{HEADER}\n{body}", path="pos.csv")
    en, zh = err.value.messages["en"], err.value.messages["zh"]
    assert "pos.csv" in en and "no holdings" in en and "cash" in en
    assert "pos.csv" in zh and "没有任何持仓" in zh


def test_quantity_zero_rows_are_skipped_with_a_warning():
    snap, warnings = positions(f"{HEADER}\nGOOG,stock,0,300,,USD\nGLD,etf,1,380,,USD\n")
    assert [p.key for p in snap.positions] == ["GLD"]
    assert snap.position("GLD").cost_basis_money is None
    assert "quantity 0" in warnings[0]


def test_unknown_columns_are_reported():
    _, warnings = positions(f"{HEADER},note\nGOOG,stock,1,300,,USD,hello\n")
    assert warnings == ["Ignored unknown columns in the positions file: note."]


def test_missing_columns_are_named():
    with pytest.raises(CSVImportError) as err:
        positions("symbol,quantity\nGOOG,1\n", path="pos.csv")
    message = err.value.user_message
    assert "asset_class, price, cost_basis_price, currency" in message and "pos.csv" in message


def test_bad_rows_are_listed_with_row_numbers_in_both_languages():
    text = "\n".join(
        [
            HEADER + ",fx_rate_to_base,underlying,expiry,strike,right",
            "GOOG,stock,abc,300,,USD,,,,,",  # row 2: bad number
            "XYZ,share,1,10,,USD,,,,,",  # row 3: unknown asset class
            "SAP,stock,1,200,,EUR,,,,,",  # row 4: fx needed
            "SOXX,option,1,5,,USD,,SOXX,2027-01-15,,put",  # row 5: strike missing
            "EUR,cash,100,,,USD,,,,,",  # row 6: cash symbol vs currency
            "GLD,etf,1,380,,USD,,,,,",
            "GLD,etf,2,380,,USD,,,,,",  # row 8: duplicate of row 7
            "IBKR,stock,1,70,,usd$,,,,,",  # row 9: currency
            "QQQ,etf,1,-5,,USD,,,,,",  # row 10: negative price
            "SPY,etf,1,600,,USD,0.9,,,,",  # row 11: fx for base currency
        ]
    )
    with pytest.raises(CSVImportError) as err:
        positions(text, path="pos.csv")
    en = err.value.messages["en"]
    for line in [
        "row 2: quantity 'abc' is not a number",
        "row 3: asset_class 'share' is not one of stock, etf, option",
        "row 4: fx_rate_to_base is needed because EUR is not the base currency USD",
        "row 5: an option needs underlying, expiry, strike and right",
        "row 6: a cash row's symbol (EUR) must be its currency code (USD)",
        "row 8: GLD already appears in row 7",
        "row 9: currency 'usd$' is not a three-letter code",
        "row 10: price must not be negative",
        "row 11: fx_rate_to_base must be 1 for the base currency USD",
    ]:
        assert line in en, line
    assert "has 9 problem(s)" in en
    zh = err.value.messages["zh"]
    assert "第 2 行" in zh and "有 9 处问题" in zh
    assert isinstance(err.value, BrokerError) and not err.value.retryable


def test_many_bad_rows_are_truncated():
    rows = "\n".join(f"S{i},stock,x,1,,USD" for i in range(30))
    with pytest.raises(CSVImportError) as err:
        positions(f"{HEADER}\n{rows}\n")
    assert "... and 10 more" in err.value.user_message


def test_bad_trade_rows():
    text = "\n".join(
        [
            "date,symbol,side,quantity,price,commission,currency,trade_id",
            "2026-12-01,GOOG,hold,1,300,0,USD,",  # row 2: side
            "12/01/2026,GOOG,buy,1,300,0,USD,",  # row 3: ambiguous date
            "2026-12-01T10:30:00,GOOG,buy,1,300,0,USD,",  # row 4: time without offset
            "2026-12-01,GOOG,buy,0,300,0,USD,",  # row 5: zero quantity
            "2026-12-01,GOOG,buy,1,300,0,USD,A",
            "2026-12-02,GOOG,sell,1,310,0,USD,A",  # row 7: duplicate id
            "2026-12-01,SAP,buy,1,190,0,EUR,",  # row 8: fx needed
        ]
    )
    with pytest.raises(CSVImportError) as err:
        parse_trades_csv(text, path="t.csv")
    en = err.value.messages["en"]
    for line in [
        "row 2: side 'hold' must be buy or sell",
        "row 3: date '12/01/2026' is not a date like 2026-12-31",
        "row 4: date '2026-12-01T10:30:00' has a time but no UTC offset",
        "row 5: quantity is zero",
        "row 7: trade_id A already appears in row 6",
        "row 8: fx_rate_to_base is needed because EUR is not the base currency USD",
    ]:
        assert line in en, line


def test_negative_sell_quantity_is_accepted_as_its_size():
    text = (
        "date,symbol,side,quantity,price,commission,currency\n2026-12-01,GOOG,sell,-5,300,1,USD\n"
    )
    (trade,), _ = parse_trades_csv(text)
    assert trade.quantity == 5 and trade.proceeds == pytest.approx(1500.0)


def test_option_trade_with_its_own_columns():
    text = (
        "date,symbol,side,quantity,price,commission,currency,asset_class,underlying,expiry,strike,right\n"
        "2026-11-24,SOXX P,buy,1,6.20,0.65,USD,option,SOXX,2027-01-15,250,P\n"
    )
    (trade,), _ = parse_trades_csv(text)
    assert trade.instrument.key == "SOXX 270115P00250000"
    assert trade.proceeds == pytest.approx(-620.0) and trade.commission == pytest.approx(-0.65)


def test_adapter_errors(tmp_path):
    with pytest.raises(CSVImportError) as err:
        CSVAdapter(tmp_path / "nope.csv", lang="zh").fetch()
    assert "无法读取持仓文件" in err.value.user_message
    with pytest.raises(CSVImportError) as err:
        CSVAdapter("").fetch()
    assert "No positions file" in err.value.user_message
    empty = tmp_path / "empty.csv"
    empty.write_text("\n\n")
    with pytest.raises(CSVImportError) as err:
        CSVAdapter(empty).fetch()
    assert "empty" in err.value.user_message


def test_make_adapter_builds_csv_adapter():
    config = Config()
    config.broker.kind = "csv"
    config.broker.csv.positions_path = str(POSITIONS)
    config.general.base_currency = "USD"
    adapter = make_adapter(
        config, Http(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    )
    assert isinstance(adapter, CSVAdapter) and adapter.trades_path is None
    assert adapter.fetch().snapshot.position("GOOG") is not None


def test_every_message_has_both_languages():
    for key, text in MESSAGES.items():
        assert set(text) == {"en", "zh"}, key


def test_header_row_of_empty_cells_is_reported_as_empty():
    with pytest.raises(CSVImportError) as err:
        positions(",,,\n,,\n", path="blank.csv")
    assert "blank.csv" in err.value.user_message and "empty" in err.value.user_message


def test_absurdly_large_numbers_are_refused_so_no_infinity_reaches_the_output():
    with pytest.raises(CSVImportError) as err:
        positions(f"{HEADER}\nGOOG,stock,1e200,1e200,,USD\n")
    assert "row 2: quantity '1e200' is too large" in err.value.messages["en"]
    with pytest.raises(CSVImportError):
        parse_trades_csv(
            "date,symbol,side,quantity,price,commission,currency\n"
            "2026-12-01,GOOG,buy,1,1e300,0,USD\n"
        )


def test_a_bond_without_a_multiplier_is_priced_per_100_of_face_value_with_a_warning():
    text = f"{HEADER}\nT 4 2030,bond,10000,99.5,98.75,USD\nGOOG,stock,10,300,,USD\n"
    snap, warnings = positions(text)
    bond = snap.position("bond:T 4 2030")
    assert bond.instrument.multiplier == pytest.approx(0.01)
    assert bond.market_value == pytest.approx(9950.0)  # 10,000 face at 99.50
    assert bond.cost_basis_money == pytest.approx(9875.0)
    assert snap.net_liquidation == pytest.approx(12950.0)
    assert warnings == [
        "The positions file has no multiplier for the bonds T 4 2030: their price was read as "
        "per 100 of face value (multiplier 0.01), with quantity as the face value. If the price "
        "is per bond, set multiplier to 1."
    ]
    _, zh = positions(text, lang="zh")
    assert len(zh) == 1 and "持仓文件中的债券 T 4 2030 没有填写 multiplier" in zh[0]
    assert "每 100 面值" in zh[0]


def test_a_bond_with_its_own_multiplier_keeps_it_without_a_warning():
    snap, warnings = positions(
        f"{HEADER},multiplier\nT 4 2030,bond,10000,99.5,,USD,0.01\nXS 2031,bond,10,995,,USD,1\n"
    )
    assert snap.position("bond:T 4 2030").market_value == pytest.approx(9950.0)
    assert snap.position("bond:XS 2031").market_value == pytest.approx(9950.0)
    assert warnings == []


def test_a_bond_trade_without_a_multiplier_is_priced_per_100_of_face_value_with_a_warning():
    text = (
        "date,symbol,side,quantity,price,commission,currency,asset_class\n"
        "2026-12-01,T 4 2030,buy,10000,99.5,1,USD,bond\n"
        "2026-12-02,GOOG,buy,1,300,1,USD,stock\n"
    )
    trades, warnings = parse_trades_csv(text)
    assert trades[0].instrument.multiplier == pytest.approx(0.01)
    assert trades[0].proceeds == pytest.approx(-9950.0)
    assert trades[1].proceeds == pytest.approx(-300.0)
    assert len(warnings) == 1
    assert warnings[0].startswith("The trades file has no multiplier for the bonds T 4 2030")
    _, zh = parse_trades_csv(text, lang="zh")
    assert zh[0].startswith("交易文件中的债券 T 4 2030 没有填写 multiplier")


def test_a_bond_trade_without_asset_class_takes_the_positions_multiplier_quietly():
    snap, _ = positions(f"{HEADER},multiplier\nT 4 2030,bond,10000,99.5,,USD,0.01\n")
    trades, warnings = parse_trades_csv(
        "date,symbol,side,quantity,price,commission,currency\n"
        "2026-12-01,T 4 2030,buy,5000,99,0,USD\n",
        instruments={p.instrument.symbol: p.instrument for p in snap.positions},
    )
    assert trades[0].proceeds == pytest.approx(-4950.0)
    assert warnings == []
