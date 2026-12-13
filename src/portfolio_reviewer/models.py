"""Domain models shared by every layer.

Conventions
-----------
* Money and quantities are ``float``. This is an analytics tool, not a ledger;
  compare with a tolerance (see ``QTY_EPS``) instead of ``==``.
* ``quantity`` is signed: positive = long, negative = short. For options it is
  the number of contracts.
* ``market_value`` is signed and already includes the contract multiplier.
* Amounts carry their own currency; ``*_base`` fields are converted to the
  account's base currency with ``fx_rate_to_base`` (base units per one unit of
  the instrument currency).
* Dates are exchange-local calendar dates; datetimes are timezone-aware UTC
  when the source provides a time, otherwise naive midnight of the trade date.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

QTY_EPS = 1e-9


class Model(BaseModel):
    """Base class: unknown fields are an error so contract drift is caught early."""

    model_config = ConfigDict(extra="forbid")


class AssetClass(StrEnum):
    STOCK = "stock"
    ETF = "etf"
    OPTION = "option"
    FUTURE = "future"
    BOND = "bond"
    FUND = "fund"
    CRYPTO = "crypto"
    CASH = "cash"
    OTHER = "other"


class OptionRight(StrEnum):
    CALL = "call"
    PUT = "put"


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"


class Instrument(Model):
    """A tradable thing. ``key`` identifies it across the whole app."""

    symbol: str
    asset_class: AssetClass
    currency: str = "USD"
    name: str | None = None
    exchange: str | None = None
    multiplier: float = 1.0
    # Broker / reference identifiers, when known.
    conid: int | None = None
    isin: str | None = None
    cusip: str | None = None
    # Derivatives only.
    underlying_symbol: str | None = None
    expiry: date | None = None
    strike: float | None = None
    right: OptionRight | None = None

    @property
    def key(self) -> str:
        """Stable identifier.

        Stocks and ETFs: the upper-case symbol (``GOOG``).
        Options: ``UNDERLYING YYMMDD{C|P}STRIKE`` with the strike in thousandths,
        8 digits (``SOXX 270115P00200000``), i.e. the OCC symbol with single space.
        Anything else, and an option whose expiry, strike or right is missing or
        not a finite positive number: ``{asset_class}:{symbol}``.
        """
        sym = self.symbol.upper()
        if self.asset_class in (AssetClass.STOCK, AssetClass.ETF):
            return sym
        strike_ok = self.strike is not None and math.isfinite(self.strike) and self.strike > 0
        if self.asset_class is AssetClass.OPTION and self.expiry and strike_ok and self.right:
            und = (self.underlying_symbol or sym).upper()
            cp = "C" if self.right is OptionRight.CALL else "P"
            return f"{und} {self.expiry:%y%m%d}{cp}{round(self.strike * 1000):08d}"
        if self.asset_class is AssetClass.CASH:
            return f"CASH.{self.currency.upper()}"
        return f"{self.asset_class.value}:{sym}"

    @property
    def market_symbol(self) -> str:
        """Symbol to use for price history and classification (the underlying for options)."""
        if self.asset_class in (AssetClass.OPTION, AssetClass.FUTURE) and self.underlying_symbol:
            return self.underlying_symbol.upper()
        return self.symbol.upper()

    @property
    def is_option(self) -> bool:
        return self.asset_class is AssetClass.OPTION


class Position(Model):
    instrument: Instrument
    quantity: float
    mark_price: float
    market_value: float
    fx_rate_to_base: float = 1.0
    market_value_base: float
    cost_basis_price: float | None = None  # average cost per share / per contract unit
    cost_basis_money: float | None = None  # total cost, instrument currency
    unrealized_pnl: float | None = None  # instrument currency

    @property
    def key(self) -> str:
        return self.instrument.key


class Lot(Model):
    """One open tax lot of a position."""

    instrument_key: str
    open_datetime: datetime
    quantity: float
    cost_basis_price: float
    cost_basis_money: float
    currency: str = "USD"


class Trade(Model):
    trade_id: str  # unique per broker; used to de-duplicate across syncs
    account_id: str
    instrument: Instrument
    trade_datetime: datetime
    trade_date: date
    side: Side
    quantity: float  # always positive
    price: float
    proceeds: float  # signed cash effect before commission, instrument currency
    commission: float = 0.0  # negative = paid
    currency: str = "USD"
    fx_rate_to_base: float = 1.0
    realized_pnl: float | None = None  # as reported by the broker, instrument currency
    is_opening: bool | None = None  # True = opens/increases, False = closes/reduces
    codes: list[str] = Field(default_factory=list)  # raw broker note codes


class CashBalance(Model):
    currency: str
    amount: float
    fx_rate_to_base: float = 1.0
    amount_base: float


class CashTransactionType(StrEnum):
    DIVIDEND = "dividend"
    PAYMENT_IN_LIEU = "payment_in_lieu"
    WITHHOLDING_TAX = "withholding_tax"
    INTEREST = "interest"
    FEE = "fee"
    DEPOSIT_WITHDRAWAL = "deposit_withdrawal"
    OTHER = "other"


class CashTransaction(Model):
    transaction_id: str
    account_id: str
    date: date
    type: CashTransactionType
    amount: float
    currency: str = "USD"
    fx_rate_to_base: float = 1.0
    instrument_key: str | None = None
    description: str = ""


class DividendAccrual(Model):
    """A dividend that has gone ex but has not been paid yet."""

    instrument_key: str
    ex_date: date
    pay_date: date | None = None
    quantity: float
    gross_amount: float
    net_amount: float | None = None
    currency: str = "USD"


class AccountSummary(Model):
    """Account-level numbers in base currency. ``None`` = the source does not provide it."""

    net_liquidation: float
    cash: float
    gross_position_value: float | None = None
    initial_margin: float | None = None
    maintenance_margin: float | None = None
    excess_liquidity: float | None = None
    available_funds: float | None = None
    buying_power: float | None = None


class AccountTraits(Model):
    """What the broker reports about the account itself. ``None`` = not reported.

    ``capability`` is cash or margin; ``is_ira`` says whether it is a US
    retirement account; ``ib_entity`` and ``customer_type`` are the broker's own
    labels (for IBKR: the IB entity such as ``IBLLC-US`` and the customer type
    such as ``Individual``).
    """

    capability: Literal["cash", "margin"] | None = None
    is_ira: bool | None = None
    ib_entity: str | None = None
    customer_type: str | None = None


class PortfolioSnapshot(Model):
    """Everything held in one account at the close of ``as_of``."""

    account_id: str
    as_of: date
    base_currency: str = "USD"
    source: str  # adapter name, e.g. "ibkr_flex", "csv"
    positions: list[Position] = Field(default_factory=list)
    lots: list[Lot] = Field(default_factory=list)
    cash: list[CashBalance] = Field(default_factory=list)
    dividend_accruals: list[DividendAccrual] = Field(default_factory=list)
    summary: AccountSummary
    account: AccountTraits | None = None  # None = the source reports nothing about the account

    def position(self, key: str) -> Position | None:
        for p in self.positions:
            if p.key == key:
                return p
        return None

    @property
    def net_liquidation(self) -> float:
        return self.summary.net_liquidation


class BrokerStatement(Model):
    """What a broker adapter returns from one sync."""

    snapshot: PortfolioSnapshot
    trades: list[Trade] = Field(default_factory=list)
    cash_transactions: list[CashTransaction] = Field(default_factory=list)
    period_start: date | None = None
    period_end: date | None = None
    warnings: list[str] = Field(default_factory=list)  # things the adapter could not parse
