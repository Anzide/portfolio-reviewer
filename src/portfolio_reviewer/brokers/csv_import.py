"""CSV import: positions (and optionally trades) from files the user maintains.

Positions file
--------------
One row per holding. The header row names the columns (any order, case and
surrounding spaces ignored). Row numbers in error messages count the header as
row 1, as a spreadsheet does.

Required columns:

``symbol``
    Ticker, e.g. ``GOOG``. For a cash row: the currency code.
``asset_class``
    One of ``stock``, ``etf``, ``option``, ``future``, ``bond``, ``fund``,
    ``crypto``, ``cash``, ``other``.
``quantity``
    Signed: negative = short. Options: number of contracts. Cash rows: the
    balance (negative = borrowed).
``price``
    Latest price per share / per unit (per share for options, before the
    multiplier). Not used for cash rows and may be left empty there.
``cost_basis_price``
    Average cost per share / per unit; may be empty when unknown.
``currency``
    ISO code of the price, e.g. ``USD``.

Optional columns:

``name``
    Description.
``multiplier``
    Contract multiplier; default 100 for options, 0.01 for bonds (their price
    is quoted per 100 of face value and ``quantity`` is the face value), 1
    otherwise. A bond row without a multiplier is read that way with a warning.
``underlying``, ``expiry``, ``strike``, ``right``
    Required for options: underlying ticker, expiry ``YYYY-MM-DD``, strike,
    ``call``/``put`` (``C``/``P`` also accepted). With them the holding gets the
    OCC-style key (``SOXX 270115P00250000``).
``fx_rate_to_base``
    Units of the base currency per one unit of ``currency``. Required when
    ``currency`` differs from the base currency; must be 1 (or empty) otherwise.

Example::

    symbol,asset_class,quantity,price,cost_basis_price,currency,underlying,expiry,strike,right
    GOOG,stock,30,300,295.03,USD,,,,
    SOXX 270115P00250000,option,1,5.10,6.2065,USD,SOXX,2027-01-15,250,put
    USD,cash,27000,,,USD,,,,

Numbers may use a thousands separator (``1,234.5``, inside quotes). A
semicolon-delimited file (as some spreadsheet programs write it) is also read;
then commas are not accepted inside numbers.

A file that holds nothing (no position with a non-zero quantity and no
non-zero cash balance) is refused: there would be nothing to review.

Trades file (optional)
----------------------
Required columns: ``date`` (``YYYY-MM-DD``, or with a time and its UTC offset,
``2026-12-01T10:30:00-05:00``), ``symbol``, ``side`` (``buy``/``sell``),
``quantity`` (positive), ``price``, ``commission`` (the amount paid; it is
stored negative whichever sign is written), ``currency``.

Optional: ``trade_id`` (when missing, a stable id is derived from the row's
content), ``asset_class`` (default: the class of the same symbol in the
positions file, else ``stock``), ``multiplier`` (defaults as above),
``underlying``, ``expiry``, ``strike``, ``right``, ``fx_rate_to_base`` (as
above).

The positions file has no date, so the snapshot is dated by the file's last
modification (local date) unless ``as_of`` is given. CSV files carry no
account-level data: net liquidation is positions plus cash, and every margin
field is ``None``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from ..i18n import Text, tr
from ..models import (
    AccountSummary,
    AssetClass,
    BrokerStatement,
    CashBalance,
    Instrument,
    OptionRight,
    PortfolioSnapshot,
    Position,
    Side,
    Trade,
)
from .base import BrokerError

SOURCE = "csv"
POSITION_COLUMNS = ("symbol", "asset_class", "quantity", "price", "cost_basis_price", "currency")
POSITION_OPTIONAL = (
    "name",
    "multiplier",
    "underlying",
    "expiry",
    "strike",
    "right",
    "fx_rate_to_base",
)
TRADE_COLUMNS = ("date", "symbol", "side", "quantity", "price", "commission", "currency")
TRADE_OPTIONAL = (
    "trade_id",
    "asset_class",
    "multiplier",
    "underlying",
    "expiry",
    "strike",
    "right",
    "fx_rate_to_base",
)
MAX_ERRORS_SHOWN = 20
MAX_ABS_NUMBER = Decimal("1e15")  # larger than any real quantity, price or rate
_CCY_RE = re.compile(r"^[A-Z]{3}$")
BOND_MULTIPLIER = 0.01  # bond prices are quoted per 100 of face value

MESSAGES: dict[str, Text] = {
    "not_found": {
        "en": "Cannot read the {what} file {path}: {reason}. Check the path in Settings > Broker.",
        "zh": "无法读取{what}文件 {path}：{reason}。请检查「设置 > 券商」中的路径。",
    },
    "positions": {"en": "positions", "zh": "持仓"},
    "trades": {"en": "trades", "zh": "交易"},
    "no_positions_path": {
        "en": "No positions file is set. Choose one in Settings > Broker.",
        "zh": "尚未设置持仓文件。请在「设置 > 券商」中选择。",
    },
    "empty": {
        "en": "The {what} file {path} is empty or has no header row.",
        "zh": "{what}文件 {path} 为空或没有表头行。",
    },
    "no_holdings": {
        "en": "The {what} file {path} lists no holdings: no position with a quantity and no "
        "cash balance. Export the positions again, or add a cash row (symbol USD, asset_class "
        "cash, quantity = the balance).",
        "zh": "{what}文件 {path} 中没有任何持仓：既没有数量不为零的持仓，也没有现金余额。请重新"
        "导出持仓，或添加一行现金（symbol 填 USD，asset_class 填 cash，quantity 填余额）。",
    },
    "missing_columns": {
        "en": "The {what} file {path} lacks the columns {columns}. The first row must name "
        "the columns; see the format on the setup page.",
        "zh": "{what}文件 {path} 缺少列 {columns}。第一行必须是列名，格式见设置页。",
    },
    "bad_rows": {
        "en": "The {what} file {path} has {count} problem(s):\n{lines}",
        "zh": "{what}文件 {path} 有 {count} 处问题：\n{lines}",
    },
    "more": {"en": "... and {count} more", "zh": "……另有 {count} 处"},
    "row": {"en": "row {row}: {problem}", "zh": "第 {row} 行：{problem}"},
    # -- problems ------------------------------------------------------------
    "p.required": {"en": "{column} is empty", "zh": "{column} 为空"},
    "p.number": {"en": "{column} '{value}' is not a number", "zh": "{column}「{value}」不是数字"},
    "p.too_large": {
        "en": "{column} '{value}' is too large",
        "zh": "{column}「{value}」数值过大",
    },
    "p.positive": {"en": "{column} must be above zero", "zh": "{column} 必须大于零"},
    "p.not_negative": {"en": "{column} must not be negative", "zh": "{column} 不能为负"},
    "p.asset_class": {
        "en": "asset_class '{value}' is not one of {allowed}",
        "zh": "asset_class「{value}」不在 {allowed} 之中",
    },
    "p.currency": {
        "en": "currency '{value}' is not a three-letter code such as USD",
        "zh": "currency「{value}」不是 USD 这样的三位字母代码",
    },
    "p.cash_currency": {
        "en": "a cash row's symbol ({symbol}) must be its currency code ({currency})",
        "zh": "现金行的 symbol（{symbol}）必须与其货币代码（{currency}）一致",
    },
    "p.fx_needed": {
        "en": "fx_rate_to_base is needed because {currency} is not the base currency {base}",
        "zh": "{currency} 不是基础货币 {base}，因此需要填写 fx_rate_to_base",
    },
    "p.fx_base": {
        "en": "fx_rate_to_base must be 1 for the base currency {base}",
        "zh": "基础货币 {base} 的 fx_rate_to_base 必须为 1",
    },
    "p.option_fields": {
        "en": "an option needs underlying, expiry, strike and right",
        "zh": "期权必须填写 underlying、expiry、strike 和 right",
    },
    "p.date": {
        "en": "{column} '{value}' is not a date like 2026-12-31",
        "zh": "{column}「{value}」不是 2026-12-31 这样的日期",
    },
    "p.right": {
        "en": "right '{value}' must be call or put",
        "zh": "right「{value}」必须是 call 或 put",
    },
    "p.side": {
        "en": "side '{value}' must be buy or sell",
        "zh": "side「{value}」必须是 buy 或 sell",
    },
    "p.duplicate": {
        "en": "{key} already appears in row {first}",
        "zh": "{key} 已在第 {first} 行出现",
    },
    "p.duplicate_id": {
        "en": "trade_id {value} already appears in row {first}",
        "zh": "trade_id {value} 已在第 {first} 行出现",
    },
    "p.zero_quantity": {"en": "quantity is zero", "zh": "数量为零"},
    "p.time_zone": {
        "en": "date '{value}' has a time but no UTC offset; write it like "
        "2026-12-01T10:30:00-05:00 or give the date only",
        "zh": "date「{value}」有时间但没有 UTC 偏移；请写成 2026-12-01T10:30:00-05:00，或只填日期",
    },
    # -- warnings ------------------------------------------------------------
    "w.unknown_columns": {
        "en": "Ignored unknown columns in the {what} file: {columns}.",
        "zh": "忽略了{what}文件中不认识的列：{columns}。",
    },
    "w.zero_rows": {
        "en": "Skipped {count} position rows with quantity 0.",
        "zh": "跳过了 {count} 行数量为 0 的持仓。",
    },
    "w.bond_multiplier": {
        "en": "The {what} file has no multiplier for the bonds {symbols}: their price was read "
        "as per 100 of face value (multiplier 0.01), with quantity as the face value. If the "
        "price is per bond, set multiplier to 1.",
        "zh": "{what}文件中的债券 {symbols} 没有填写 multiplier：价格已按每 100 面值读取"
        "（multiplier 为 0.01），quantity 视为面值。如果价格是每张债券的价格，请把 multiplier "
        "设为 1。",
    },
    "w.trade_class": {
        "en": "Trades for {symbols} have no asset_class and are not in the positions file; "
        "they were read as stocks.",
        "zh": "{symbols} 的交易没有 asset_class，且不在持仓文件中，已按股票处理。",
    },
}


class CSVImportError(BrokerError):
    """A ``BrokerError`` with the message in every supported language (``messages``)."""

    def __init__(self, messages: dict[str, str], lang: str, detail: str = ""):
        self.messages = messages
        super().__init__(messages.get(lang, messages["en"]), retryable=False, detail=detail)


def _render(message_key: str, /, **params: object) -> dict[str, str]:
    """``key`` rendered in every language; ``Text`` parameters are rendered per language."""
    return {
        lng: tr(MESSAGES[message_key], lng, **{k: _pick(v, lng) for k, v in params.items()})
        for lng in ("en", "zh")
    }


def _pick(value: object, lang: str) -> object:
    return value[lang] if isinstance(value, dict) else value


def _error(message_key: str, lang: str, /, **params: object) -> CSVImportError:
    return CSVImportError(_render(message_key, **params), lang)


@dataclass
class _Problems:
    """Row problems collected across a file, reported together."""

    items: list[tuple[int, dict[str, str]]] = field(default_factory=list)

    def add(self, row: int, message_key: str, /, **params: object) -> None:
        self.items.append((row, _render(message_key, **params)))

    def raise_if_any(self, what: str, path: str, lang: str) -> None:
        if not self.items:
            return
        messages = {}
        for lng in ("en", "zh"):
            lines = [
                tr(MESSAGES["row"], lng, row=row, problem=problem[lng])
                for row, problem in self.items[:MAX_ERRORS_SHOWN]
            ]
            if len(self.items) > MAX_ERRORS_SHOWN:
                lines.append(tr(MESSAGES["more"], lng, count=len(self.items) - MAX_ERRORS_SHOWN))
            messages[lng] = tr(
                MESSAGES["bad_rows"],
                lng,
                what=MESSAGES[what][lng],
                path=path,
                count=len(self.items),
                lines="\n".join(lines),
            )
        raise CSVImportError(messages, lang)


@dataclass
class _Table:
    rows: list[tuple[int, dict[str, str]]]  # (spreadsheet row number, column -> value)
    columns: list[str]
    delimiter: str


def _read_table(
    text: str, what: str, path: str, required: tuple[str, ...], optional: tuple[str, ...],
    lang: str, warnings: list[str],
) -> _Table:  # fmt: skip
    text = text.lstrip("﻿")
    lines = text.splitlines()
    header_line = next((ln for ln in lines if ln.strip()), "")
    if not header_line:
        raise _error("empty", lang, what=MESSAGES[what], path=path)
    delimiter = ","
    if header_line.count(";") > header_line.count(","):
        delimiter = ";"
    elif header_line.count("\t") > header_line.count(","):
        delimiter = "\t"
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    header: list[str] | None = None
    rows: list[tuple[int, dict[str, str]]] = []
    for number, record in enumerate(reader, start=1):
        if not any(cell.strip() for cell in record):
            continue
        if header is None:
            header = [cell.strip().lower() for cell in record]
            continue
        values = {
            name: (record[i].strip() if i < len(record) else "")
            for i, name in enumerate(header)
            if name
        }
        rows.append((number, values))
    if header is None:  # only delimiters, e.g. ",,,"
        raise _error("empty", lang, what=MESSAGES[what], path=path)
    missing = [c for c in required if c not in header]
    if missing:
        raise _error("missing_columns", lang, what=MESSAGES[what], path=path,
                     columns=", ".join(missing))  # fmt: skip
    unknown = [c for c in header if c and c not in required and c not in optional]
    if unknown:
        warnings.append(
            tr(
                MESSAGES["w.unknown_columns"],
                lang,
                what=MESSAGES[what][lang],
                columns=", ".join(unknown),
            )  # fmt: skip
        )
    return _Table(rows=rows, columns=header, delimiter=delimiter)


def _number(
    values: dict[str, str], column: str, row: int, problems: _Problems, delimiter: str,
    *, required: bool,
) -> float | None:  # fmt: skip
    raw = values.get(column, "")
    if raw == "":
        if required:
            problems.add(row, "p.required", column=column)
        return None
    cleaned = raw.replace(" ", "")
    if delimiter == ",":
        cleaned = cleaned.replace(",", "")
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        problems.add(row, "p.number", column=column, value=raw)
        return None
    if not value.is_finite() or not math.isfinite(float(value)):
        problems.add(row, "p.number", column=column, value=raw)
        return None
    if abs(value) > MAX_ABS_NUMBER:
        # Products of such values (quantity x price x multiplier) would overflow
        # to infinity, which must never reach the facts JSON.
        problems.add(row, "p.too_large", column=column, value=raw)
        return None
    return float(value)


def _date(raw: str, column: str, row: int, problems: _Problems) -> date | None:
    try:
        if re.fullmatch(r"\d{8}", raw):
            return datetime.strptime(raw, "%Y%m%d").date()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            return date.fromisoformat(raw)
    except ValueError:
        pass
    problems.add(row, "p.date", column=column, value=raw)
    return None


def _trade_time(raw: str, row: int, problems: _Problems) -> tuple[date, datetime] | None:
    """``(trade date, trade datetime)``. A date alone gives naive midnight; a time
    must carry its UTC offset (``2026-12-01T10:30:00-05:00``) and is stored in UTC."""
    day = _date(raw, "date", row, problems) if len(raw) <= 10 else None
    if len(raw) <= 10:
        return (day, datetime(day.year, day.month, day.day)) if day else None
    try:
        when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        problems.add(row, "p.date", column="date", value=raw)
        return None
    if when.tzinfo is None:
        problems.add(row, "p.time_zone", value=raw)
        return None
    return when.date(), when.astimezone(UTC)


def _asset_class(raw: str, row: int, problems: _Problems) -> AssetClass | None:
    try:
        return AssetClass(raw.strip().lower())
    except ValueError:
        problems.add(
            row, "p.asset_class", value=raw, allowed=", ".join(a.value for a in AssetClass)
        )
        return None


def _currency(raw: str, row: int, problems: _Problems) -> str | None:
    ccy = raw.strip().upper()
    if not _CCY_RE.match(ccy):
        if ccy:
            problems.add(row, "p.currency", value=raw)
        else:
            problems.add(row, "p.required", column="currency")
        return None
    return ccy


def _fx(
    values: dict[str, str], ccy: str, base: str, row: int, problems: _Problems, delimiter: str
) -> float | None:
    fx = _number(values, "fx_rate_to_base", row, problems, delimiter, required=False)
    if ccy == base:
        if fx is not None and abs(fx - 1.0) > 1e-12:
            problems.add(row, "p.fx_base", base=base)
            return None
        return 1.0
    if fx is None:
        if values.get("fx_rate_to_base", "") == "":
            problems.add(row, "p.fx_needed", currency=ccy, base=base)
        return None
    if fx <= 0:
        problems.add(row, "p.positive", column="fx_rate_to_base")
        return None
    return fx


def _default_multiplier(asset_class: AssetClass) -> float:
    if asset_class is AssetClass.OPTION:
        return 100.0
    if asset_class is AssetClass.BOND:
        return BOND_MULTIPLIER
    return 1.0


def _instrument(
    values: dict[str, str], symbol: str, asset_class: AssetClass, ccy: str, row: int,
    problems: _Problems, delimiter: str, bonds_defaulted: set[str],
) -> Instrument | None:  # fmt: skip
    """The row's instrument. A bond without a multiplier is added to
    ``bonds_defaulted`` so the caller can warn once per file."""
    multiplier = _number(values, "multiplier", row, problems, delimiter, required=False)
    if multiplier is not None and multiplier <= 0:
        problems.add(row, "p.positive", column="multiplier")
        return None
    if multiplier is None:
        # Empty, or not a number (that problem is recorded and fails the file).
        multiplier = _default_multiplier(asset_class)
        if asset_class is AssetClass.BOND and values.get("multiplier", "") == "":
            bonds_defaulted.add(symbol)
    underlying = values.get("underlying", "").upper() or None
    expiry = strike = right = None
    if values.get("expiry"):
        expiry = _date(values["expiry"], "expiry", row, problems)
    if values.get("strike"):
        strike = _number(values, "strike", row, problems, delimiter, required=False)
    raw_right = values.get("right", "").strip().lower()
    if raw_right:
        if raw_right in ("c", "call"):
            right = OptionRight.CALL
        elif raw_right in ("p", "put"):
            right = OptionRight.PUT
        else:
            problems.add(row, "p.right", value=values["right"])
            return None
    if asset_class is AssetClass.OPTION:
        if not (underlying and expiry and strike and right):
            problems.add(row, "p.option_fields")
            return None
        if strike <= 0:
            problems.add(row, "p.positive", column="strike")
            return None
    return Instrument(
        symbol=symbol,
        asset_class=asset_class,
        currency=ccy,
        name=values.get("name") or None,
        multiplier=multiplier,
        underlying_symbol=underlying,
        expiry=expiry,
        strike=strike if asset_class in (AssetClass.OPTION, AssetClass.FUTURE) else None,
        right=right if asset_class is AssetClass.OPTION else None,
    )


def parse_positions_csv(
    text: str,
    *,
    as_of: date,
    base_currency: str = "USD",
    account_id: str = "CSV",
    path: str = "<positions>",
    lang: str = "en",
) -> tuple[PortfolioSnapshot, list[str]]:
    """Parse a positions file (format in the module docstring).

    Returns the snapshot and the warnings. Raises ``CSVImportError`` listing
    every bad row (with its row number) when any row is invalid."""
    base = base_currency.upper()
    warnings: list[str] = []
    table = _read_table(text, "positions", path, POSITION_COLUMNS, POSITION_OPTIONAL, lang,
                        warnings)  # fmt: skip
    problems = _Problems()
    positions: list[Position] = []
    cash: list[CashBalance] = []
    first_row: dict[str, int] = {}
    zero_rows = 0
    bonds_defaulted: set[str] = set()
    d = table.delimiter
    for row, values in table.rows:
        symbol = values.get("symbol", "").upper()
        if not symbol:
            problems.add(row, "p.required", column="symbol")
            continue
        asset_class = _asset_class(values.get("asset_class", ""), row, problems)
        ccy = _currency(values.get("currency", ""), row, problems)
        quantity = _number(values, "quantity", row, problems, d, required=True)
        if asset_class is None or ccy is None or quantity is None:
            continue
        if asset_class is AssetClass.CASH:
            if symbol != ccy:
                problems.add(row, "p.cash_currency", symbol=symbol, currency=ccy)
                continue
            key = f"CASH.{ccy}"
        else:
            key = ""
        fx = _fx(values, ccy, base, row, problems, d)
        if fx is None:
            continue
        if asset_class is AssetClass.CASH:
            if key in first_row:
                problems.add(row, "p.duplicate", key=ccy, first=first_row[key])
                continue
            first_row[key] = row
            if abs(quantity) > 0:
                cash.append(
                    CashBalance(
                        currency=ccy, amount=quantity, fx_rate_to_base=fx, amount_base=quantity * fx
                    )  # fmt: skip
                )
            continue
        price = _number(values, "price", row, problems, d, required=True)
        cost_price = _number(values, "cost_basis_price", row, problems, d, required=False)
        if price is not None and price < 0:
            problems.add(row, "p.not_negative", column="price")
            continue
        instrument = _instrument(values, symbol, asset_class, ccy, row, problems, d,
                                 bonds_defaulted)  # fmt: skip
        if price is None or instrument is None:
            continue
        if instrument.key in first_row:
            problems.add(row, "p.duplicate", key=instrument.key, first=first_row[instrument.key])
            continue
        first_row[instrument.key] = row
        if quantity == 0:
            zero_rows += 1
            continue
        value = quantity * price * instrument.multiplier
        cost_money = (
            quantity * cost_price * instrument.multiplier if cost_price is not None else None
        )
        positions.append(
            Position(
                instrument=instrument,
                quantity=quantity,
                mark_price=price,
                market_value=value,
                fx_rate_to_base=fx,
                market_value_base=value * fx,
                cost_basis_price=cost_price,
                cost_basis_money=cost_money,
                unrealized_pnl=value - cost_money if cost_money is not None else None,
            )
        )
    problems.raise_if_any("positions", path, lang)
    if not positions and not cash:
        # Nothing to review: every section would fail on a zero net liquidation.
        raise _error("no_holdings", lang, what=MESSAGES["positions"], path=path)
    if zero_rows:
        warnings.append(tr(MESSAGES["w.zero_rows"], lang, count=zero_rows))
    _warn_bonds(bonds_defaulted, "positions", lang, warnings)
    cash_base = sum(c.amount_base for c in cash)
    snapshot = PortfolioSnapshot(
        account_id=account_id,
        as_of=as_of,
        base_currency=base,
        source=SOURCE,
        positions=positions,
        cash=cash,
        summary=AccountSummary(
            net_liquidation=sum(p.market_value_base for p in positions) + cash_base,
            cash=cash_base,
            gross_position_value=sum(abs(p.market_value_base) for p in positions),
        ),
    )
    return snapshot, warnings


def parse_trades_csv(
    text: str,
    *,
    base_currency: str = "USD",
    account_id: str = "CSV",
    instruments: dict[str, Instrument] | None = None,
    path: str = "<trades>",
    lang: str = "en",
) -> tuple[list[Trade], list[str]]:
    """Parse a trades file (format in the module docstring).

    ``instruments`` maps an upper-case symbol to the instrument from the
    positions file, so a trade row without ``asset_class`` gets the same class.
    Raises ``CSVImportError`` listing every bad row."""
    base = base_currency.upper()
    known = instruments or {}
    warnings: list[str] = []
    table = _read_table(text, "trades", path, TRADE_COLUMNS, TRADE_OPTIONAL, lang, warnings)
    problems = _Problems()
    trades: list[Trade] = []
    ids: dict[str, int] = {}
    occurrences: dict[str, int] = {}
    defaulted: set[str] = set()
    bonds_defaulted: set[str] = set()
    d = table.delimiter
    for row, values in table.rows:
        symbol = values.get("symbol", "").upper()
        if not symbol:
            problems.add(row, "p.required", column="symbol")
            continue
        raw_date = values.get("date", "")
        when = _trade_time(raw_date, row, problems) if raw_date else None
        if not raw_date:
            problems.add(row, "p.required", column="date")
        side_raw = values.get("side", "").strip().lower()
        side = {"buy": Side.BUY, "b": Side.BUY, "sell": Side.SELL, "s": Side.SELL}.get(side_raw)
        if side is None:
            problems.add(row, "p.side", value=values.get("side", ""))
        quantity = _number(values, "quantity", row, problems, d, required=True)
        price = _number(values, "price", row, problems, d, required=True)
        commission = _number(values, "commission", row, problems, d, required=False) or 0.0
        ccy = _currency(values.get("currency", ""), row, problems)
        if when is None or side is None or quantity is None or price is None or ccy is None:
            continue
        if quantity == 0:
            problems.add(row, "p.zero_quantity")
            continue
        if quantity < 0 and side is Side.BUY:
            problems.add(row, "p.positive", column="quantity")
            continue
        if price < 0:
            problems.add(row, "p.not_negative", column="price")
            continue
        fx = _fx(values, ccy, base, row, problems, d)
        if fx is None:
            continue
        if values.get("asset_class"):
            asset_class = _asset_class(values["asset_class"], row, problems)
            if asset_class is None:
                continue
            instrument = _instrument(values, symbol, asset_class, ccy, row, problems, d,
                                     bonds_defaulted)  # fmt: skip
        elif symbol in known:
            instrument = known[symbol]
        else:
            defaulted.add(symbol)
            instrument = _instrument(values, symbol, AssetClass.STOCK, ccy, row, problems, d,
                                     bonds_defaulted)  # fmt: skip
        if instrument is None:
            continue
        qty = abs(quantity)
        signature = "|".join(
            [account_id, when[1].isoformat(), instrument.key, side.value, repr(qty), repr(price),
             repr(abs(commission)), ccy]
        )  # fmt: skip
        trade_id = values.get("trade_id", "")
        if trade_id:
            if trade_id in ids:
                problems.add(row, "p.duplicate_id", value=trade_id, first=ids[trade_id])
                continue
            ids[trade_id] = row
        else:
            # Identical fills on one day are legitimate: number the repeats.
            n = occurrences.get(signature, 0)
            occurrences[signature] = n + 1
            trade_id = "csv-" + hashlib.sha256(f"{signature}|{n}".encode()).hexdigest()[:16]
        sign = 1.0 if side is Side.SELL else -1.0
        trades.append(
            Trade(
                trade_id=trade_id,
                account_id=account_id,
                instrument=instrument,
                trade_datetime=when[1],
                trade_date=when[0],
                side=side,
                quantity=qty,
                price=price,
                proceeds=sign * qty * price * instrument.multiplier,
                commission=-abs(commission),
                currency=ccy,
                fx_rate_to_base=fx,
            )
        )
    problems.raise_if_any("trades", path, lang)
    if defaulted:
        warnings.append(tr(MESSAGES["w.trade_class"], lang, symbols=", ".join(sorted(defaulted))))
    _warn_bonds(bonds_defaulted, "trades", lang, warnings)
    return trades, warnings


def _warn_bonds(symbols: set[str], what: str, lang: str, warnings: list[str]) -> None:
    if symbols:
        warnings.append(
            tr(MESSAGES["w.bond_multiplier"], lang, what=MESSAGES[what][lang],
               symbols=", ".join(sorted(symbols)))
        )  # fmt: skip


class CSVAdapter:
    """Reads positions (and optionally trades) from CSV files."""

    name = SOURCE

    def __init__(
        self,
        positions_path: str | Path,
        trades_path: str | Path | None = None,
        *,
        account_id: str = "CSV",
        base_currency: str = "USD",
        as_of: date | None = None,
        lang: str = "en",
        local_date: Callable[[float], date] = lambda ts: datetime.fromtimestamp(ts).date(),
    ):
        self.positions_path = Path(positions_path).expanduser() if str(positions_path) else None
        self.trades_path = Path(trades_path).expanduser() if trades_path else None
        self.account_id = account_id
        self.base_currency = base_currency
        self.as_of = as_of
        self.lang = lang
        self._local_date = local_date

    def _read(self, path: Path, what: str) -> str:
        try:
            return path.read_text("utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            reason = getattr(exc, "strerror", None) or type(exc).__name__
            raise _error("not_found", self.lang, what=MESSAGES[what], path=str(path),
                         reason=reason) from exc  # fmt: skip

    def fetch(self) -> BrokerStatement:
        if self.positions_path is None:
            raise _error("no_positions_path", self.lang)
        text = self._read(self.positions_path, "positions")
        as_of = self.as_of or self._local_date(self.positions_path.stat().st_mtime)
        snapshot, warnings = parse_positions_csv(
            text,
            as_of=as_of,
            base_currency=self.base_currency,
            account_id=self.account_id,
            path=str(self.positions_path),
            lang=self.lang,
        )
        trades: list[Trade] = []
        if self.trades_path is not None:
            instruments = {p.instrument.symbol.upper(): p.instrument for p in snapshot.positions}
            trades, trade_warnings = parse_trades_csv(
                self._read(self.trades_path, "trades"),
                base_currency=self.base_currency,
                account_id=self.account_id,
                instruments=instruments,
                path=str(self.trades_path),
                lang=self.lang,
            )
            warnings += trade_warnings
        dates = [t.trade_date for t in trades]
        return BrokerStatement(
            snapshot=snapshot,
            trades=trades,
            period_start=min(dates) if dates else None,
            period_end=as_of,
            warnings=warnings,
        )


__all__ = [
    "CSVAdapter",
    "CSVImportError",
    "POSITION_COLUMNS",
    "POSITION_OPTIONAL",
    "TRADE_COLUMNS",
    "TRADE_OPTIONAL",
    "parse_positions_csv",
    "parse_trades_csv",
]
