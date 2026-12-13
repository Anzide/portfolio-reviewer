"""Read-only broker adapters.

``make_adapter(config, http)`` builds the adapter the settings ask for. Every
adapter has ``fetch() -> BrokerStatement`` and raises ``BrokerError`` (with a
message the UI can show) on failure.
"""

from __future__ import annotations

from pathlib import Path

from ..config import Config, default_home
from ..i18n import Text, tr
from ..net import Http
from .base import BrokerAdapter, BrokerError
from .csv_import import CSVAdapter, CSVImportError, parse_positions_csv, parse_trades_csv
from .ibkr_flex import (
    DEFAULT_BASE_URL,
    FLEX_SETUP_STEPS,
    FlexClient,
    FlexError,
    FlexGuard,
    FlexGuardState,
    IBKRFlexAdapter,
    IBKRFlexFileAdapter,
    SetupStep,
    flex_account_profile,
    flex_setup_steps,
    parse_flex_statement,
    parse_flex_statements,
)

FLEX_GUARD_FILE = "ibkr_flex_guard.json"
FLEX_ARCHIVE_DIR = Path("raw") / "ibkr_flex"

MESSAGES: dict[str, Text] = {
    "no_broker": {
        "en": "No broker is set up. On the Setup page, choose the IBKR Flex Web Service, "
        "upload a Flex XML file or upload CSV files. From the command line, use "
        "`pfr import-flex-xml` or `pfr import-csv`.",
        "zh": "尚未设置券商。请在「设置向导」页选择 IBKR Flex Web Service，或上传 Flex XML "
        "文件或 CSV 文件。命令行中可以使用 `pfr import-flex-xml` 或 `pfr import-csv`。",
    },
}


def make_adapter(
    config: Config,
    http: Http,
    *,
    home: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
) -> BrokerAdapter:
    """The adapter for ``config.broker.kind``.

    ``home`` is the app folder (default ``PFR_HOME``): the Flex lockout guard
    and the raw statements received from IBKR are kept there. Settings are not
    checked here; ``fetch`` reports missing or malformed ones as
    ``BrokerError`` without contacting the broker."""
    lang = config.general.language
    broker = config.broker
    folder = home or default_home()
    if broker.kind == "ibkr_flex":
        client = FlexClient(
            http,
            broker.ibkr_flex.token,
            broker.ibkr_flex.query_id,
            base_url=base_url,
            guard=FlexGuard(folder / FLEX_GUARD_FILE),
            lang=lang,
        )
        return IBKRFlexAdapter(
            client,
            lookback_days=broker.ibkr_flex.lookback_days,
            account_id=broker.ibkr_flex.account_id or None,
            archive_dir=folder / FLEX_ARCHIVE_DIR,
            lang=lang,
        )
    if broker.kind == "ibkr_flex_file":
        return IBKRFlexFileAdapter(
            broker.ibkr_flex.file_path,
            account_id=broker.ibkr_flex.account_id or None,
            lang=lang,
        )
    if broker.kind == "csv":
        return CSVAdapter(
            broker.csv.positions_path,
            broker.csv.trades_path or None,
            account_id=broker.csv.account_id or "CSV",
            base_currency=config.general.base_currency,
            lang=lang,
        )
    messages = {lng: tr(MESSAGES["no_broker"], lng) for lng in ("en", "zh")}
    raise BrokerError(messages.get(lang, messages["en"]), messages=messages)


def flex_guard(home: Path | None = None) -> FlexGuard:
    """The persisted Flex guard, for the setup page (show a block, offer Retry)."""
    return FlexGuard((home or default_home()) / FLEX_GUARD_FILE)


__all__ = [
    "FLEX_SETUP_STEPS",
    "BrokerAdapter",
    "BrokerError",
    "CSVAdapter",
    "CSVImportError",
    "FlexClient",
    "FlexError",
    "FlexGuard",
    "FlexGuardState",
    "IBKRFlexAdapter",
    "IBKRFlexFileAdapter",
    "SetupStep",
    "flex_account_profile",
    "flex_guard",
    "flex_setup_steps",
    "make_adapter",
    "parse_flex_statement",
    "parse_flex_statements",
    "parse_positions_csv",
    "parse_trades_csv",
]
