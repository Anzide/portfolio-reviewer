"""User configuration.

Everything lives in one folder, ``PFR_HOME`` (default ``~/.portfolio-reviewer``):

* ``config.toml`` - this file's model, written with owner-only permissions
  because it may hold a broker token and API keys;
* ``pfr.sqlite`` - the local database.

The folder is kept at 0700 and both files at 0600 (see ``make_private``): the
database holds the account number, positions and trades.

Secrets can be supplied through the environment instead of the file; an
environment value always wins and is never written back to disk.
"""

from __future__ import annotations

import logging
import os
import re
import stat
import tomllib
from datetime import date
from pathlib import Path
from typing import Literal

import tomli_w
from pydantic import Field, ValidationError

from .models import Model

log = logging.getLogger(__name__)

ENV_HOME = "PFR_HOME"

# Shape check for the contact email, applied where a user types it (CLI and web forms).
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Domains reserved for documentation and tests (RFC 2606, RFC 6761). The
# contact email is sent to sec.gov and bls.gov, so an address there is refused.
PLACEHOLDER_EMAIL_DOMAINS = (
    "example.com",
    "example.net",
    "example.org",
    "example",
    "test",
    "invalid",
    "localhost",
)


def is_placeholder_email(address: str) -> bool:
    """True for an address at a domain reserved for documentation and tests
    (``PLACEHOLDER_EMAIL_DOMAINS`` or a subdomain of one)."""
    domain = address.rpartition("@")[2].strip().lower().rstrip(".")
    return any(domain == d or domain.endswith(f".{d}") for d in PLACEHOLDER_EMAIL_DOMAINS)


# environment variable -> dotted path in the config
ENV_OVERRIDES: dict[str, str] = {
    "PFR_IBKR_FLEX_TOKEN": "broker.ibkr_flex.token",
    "PFR_IBKR_FLEX_QUERY_ID": "broker.ibkr_flex.query_id",
    "ANTHROPIC_API_KEY": "llm.backends.anthropic_api.api_key",
}


def default_home() -> Path:
    return Path(os.environ.get(ENV_HOME) or Path.home() / ".portfolio-reviewer").expanduser()


def make_private(path: Path, mode: int) -> None:
    """Remove group and other access from ``path`` (``mode`` is 0o700 for a
    folder, 0o600 for a file) when it has any. A path owned by someone else
    cannot be changed; that is logged and left as it is."""
    try:
        current = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        return
    if current & 0o077 == 0:
        return
    try:
        os.chmod(path, mode)
    except PermissionError:
        log.warning("%s is readable by other users and could not be made private", path)
        return
    log.warning("%s was readable by other users; it is now private to you", path)


class ConfigError(ValueError):
    """``config.toml`` cannot be read. The message names the file, the line or
    the field paths and what is wrong, never the values (one may be a secret)."""

    def __init__(self, path: Path, problems: list[str]):
        self.path = path
        self.problems = problems
        super().__init__(f"{path}: " + "; ".join(problems))


class GeneralConfig(Model):
    base_currency: str = "USD"
    language: Literal["en", "zh"] = "en"  # UI and report language
    # sec.gov and bls.gov ask automated clients to identify themselves with a
    # contact address; it is sent to those two only.
    contact_email: str = ""


class IBKRFlexConfig(Model):
    token: str = ""
    query_id: str = ""
    account_id: str = ""  # pick one account when the query covers several; empty = the first
    lookback_days: int = 30  # how many days of trades and cash activity each sync asks for
    token_expires: date | None = None  # as shown in the IBKR portal; used to warn before expiry
    file_path: str = ""  # kind "ibkr_flex_file": a Flex XML statement downloaded by hand


class CSVBrokerConfig(Model):
    positions_path: str = ""
    trades_path: str = ""
    account_id: str = ""  # label stored with the snapshots; empty = "CSV"


class BrokerConfig(Model):
    kind: Literal["none", "ibkr_flex", "ibkr_flex_file", "csv"] = "none"
    ibkr_flex: IBKRFlexConfig = Field(default_factory=IBKRFlexConfig)
    csv: CSVBrokerConfig = Field(default_factory=CSVBrokerConfig)


class MarketDataConfig(Model):
    # Yahoo Finance has no official API and its terms forbid automated collection
    # without permission. It is the only free source for several data kinds, so it
    # is used only after the user has acknowledged that once (setup page or
    # ``pfr init --accept-yahoo-terms``).
    yahoo_consent: bool = False
    # Optional user-supplied keys: "tiingo", "alphavantage", "finnhub", "fred", "openfigi".
    api_keys: dict[str, str] = Field(default_factory=dict)
    # Symbol -> app asset class (see marketdata.base.SecurityInfo), for names the
    # providers classify wrongly or not at all.
    asset_class_overrides: dict[str, str] = Field(default_factory=dict)
    # Long enough for the 10-year factor covariance and for the historical
    # replays, the oldest of which starts in October 2007.
    history_years: int = 20


class EventsConfig(Model):
    # Google News and Yahoo Finance headline feeds: their terms and robots.txt do
    # not permit automated reading, so they stay off until the user switches them
    # on. This is separate from the Yahoo market-data acknowledgement.
    news_feeds_consent: bool = False


class LLMBackendConfig(Model):
    enabled: bool = True
    # Empty = the app's default for that backend: a mid-tier model for the two
    # Anthropic backends (a weekly review reads several large fact sheets, and the
    # top model costs several times more), the CLI's own default for the others.
    model: str = ""
    effort: str = ""  # "low" | "medium" | "high"; empty = backend default
    api_key: str = ""  # anthropic_api only
    command: str = ""  # CLI backends: path to the executable, empty = look up on PATH


BackendName = Literal["anthropic_api", "claude_code", "codex", "agy"]
BACKEND_NAMES: tuple[str, ...] = ("claude_code", "codex", "agy", "anthropic_api")


class AgentLLMConfig(Model):
    chain: list[BackendName] = Field(default_factory=list)  # empty = ``LLMConfig.chain``
    # ``model`` goes only to the first backend of this agent's chain; backends
    # reached by fail-over use their own ``[llm.backends.<name>]`` model.
    model: str = ""
    # ``effort`` goes to the first backend, and to later ones only where the
    # value is valid for them (for example "none" is accepted by agy only).
    effort: str = ""


class LLMConfig(Model):
    # Backends are tried in this order; unavailable ones are skipped.
    chain: list[BackendName] = Field(default_factory=lambda: list(BACKEND_NAMES))
    backends: dict[str, LLMBackendConfig] = Field(
        default_factory=lambda: {name: LLMBackendConfig() for name in BACKEND_NAMES}
    )
    agents: dict[str, AgentLLMConfig] = Field(default_factory=dict)  # per agent role
    # The critic prefers a backend from a different vendor than the one that
    # wrote the finding it reviews. If none is available it runs anyway and the
    # report says so.
    critic_prefers_other_vendor: bool = True
    # When false, agents see weights and percentages only, never dollar amounts.
    share_dollar_amounts: bool = False
    allow_web_search: bool = False
    max_parallel_per_backend: int = 2
    timeout_s: int = 300

    def chain_for(self, role: str) -> list[str]:
        agent = self.agents.get(role)
        chain = agent.chain if agent and agent.chain else self.chain
        return [name for name in chain if self.backends.get(name, LLMBackendConfig()).enabled]


class AccountConfig(Model):
    """The account type, for CSV and Flex-file users whose broker data does not
    say. It only fills in what the broker data leaves unknown: a value the
    broker reports always wins."""

    capability: Literal["unknown", "cash", "margin"] = "unknown"
    is_ira: Literal["unknown", "yes", "no"] = "unknown"


class TaxConfig(Model):
    # Gates the tax-related housekeeping checks (wash sales, holding periods,
    # qualified dividends). "off" hides them.
    profile: Literal["us_taxable", "us_ira", "non_us", "off"] = "us_taxable"


class HedgingConfig(Model):
    enabled: bool = True
    max_cost_pct_nav_per_year: float = 0.02  # do not show hedges costing more than this
    min_hedge_effectiveness: float = 0.30  # out-of-sample variance reduction required
    sizing_tolerance: float = 0.25  # acceptable over/under-hedge after contract rounding
    allow_options: bool = True
    allow_short_etf: bool = False


class ReviewConfig(Model):
    benchmark: str = "SPY"
    events_ahead_days: int = 14
    events_back_days: int = 7
    max_findings_in_summary: int = 5
    # Thresholds are judgment calls, not standards; all are fractions of net liquidation.
    single_name_watch: float = 0.10
    single_name_warning: float = 0.20
    cluster_correlation: float = 0.70  # positions at least this correlated are "one bet"
    cluster_risk_share_warning: float = 0.50
    idle_cash_watch: float = 0.10
    margin_cushion_warning: float = 0.25  # excess liquidity / net liquidation
    margin_cushion_critical: float = 0.10


class ScheduleConfig(Model):
    enabled: bool = True  # only runs while ``pfr serve`` is up; missed runs catch up on start
    daily_at: str = "07:30"  # local time
    weekly_on: Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"] = "sat"


class Config(Model):
    general: GeneralConfig = Field(default_factory=GeneralConfig)
    broker: BrokerConfig = Field(default_factory=BrokerConfig)
    marketdata: MarketDataConfig = Field(default_factory=MarketDataConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    account: AccountConfig = Field(default_factory=AccountConfig)
    tax: TaxConfig = Field(default_factory=TaxConfig)
    hedging: HedgingConfig = Field(default_factory=HedgingConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)

    # -- persistence -------------------------------------------------------

    @staticmethod
    def path_in(home: Path | None = None) -> Path:
        return (home or default_home()) / "config.toml"

    @staticmethod
    def db_path_in(home: Path | None = None) -> Path:
        return (home or default_home()) / "pfr.sqlite"

    @classmethod
    def load(cls, home: Path | None = None, apply_env: bool = True) -> Config:
        """Read ``config.toml`` (defaults when missing) and layer environment
        overrides on top. Pass ``apply_env=False`` to get exactly what is on disk,
        which is what a settings editor must load before saving. A hand-written
        file that others can read is made owner-only first. Raises
        ``ConfigError`` when the file is not valid TOML or not a valid config."""
        path = cls.path_in(home)
        data: dict = {}
        if path.exists():
            make_private(path, 0o600)
            try:
                data = tomllib.loads(path.read_text("utf-8"))
            except tomllib.TOMLDecodeError as exc:
                # tomllib's messages name the position only, never the text
                raise ConfigError(path, [str(exc)]) from None
        try:
            config = cls.model_validate(data)
        except ValidationError as exc:
            problems = [
                ".".join(str(p) for p in error.get("loc", ())) + ": " + error.get("msg", "")
                for error in exc.errors(include_input=False, include_url=False)
            ]
            raise ConfigError(path, problems) from None
        if apply_env:
            for env, dotted in ENV_OVERRIDES.items():
                value = os.environ.get(env)
                if value:
                    config._set_dotted(dotted, value)
        return config

    def save(self, home: Path | None = None) -> Path:
        path = self.path_in(home)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        make_private(path.parent, 0o700)
        text = tomli_w.dumps(self.model_dump(mode="json", exclude_none=True))
        # Create with owner-only permissions from the start, not chmod afterwards.
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(path, 0o600)
        return path

    def _set_dotted(self, dotted: str, value: str) -> None:
        target: object = self
        *parents, leaf = dotted.split(".")
        for name in parents:
            if isinstance(target, dict):
                if name not in target:
                    # A config file may list only some backends; the override still applies.
                    target[name] = LLMBackendConfig()
                target = target[name]
            else:
                target = getattr(target, name)
        setattr(target, leaf, value)

    def env_overridden(self) -> list[str]:
        """Dotted paths whose value currently comes from the environment."""
        return [dotted for env, dotted in ENV_OVERRIDES.items() if os.environ.get(env)]
