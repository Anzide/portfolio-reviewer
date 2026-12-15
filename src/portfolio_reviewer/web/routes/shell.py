"""Shell pages: setup, settings, job control, and the fallback for ``/``.

Configuration edits always start from the file on disk
(``Config.load(home, apply_env=False)``) so a secret that comes from an
environment variable is never written into ``config.toml``. Secret fields are
write-only: the page says "set" or "not set", an empty field keeps the stored
value, and a separate checkbox clears it.

What a request can write is an allow-list: ``POST /settings/<section>``
writes only the paths of that section's writable fields (``writable_fields``),
and each setup route writes its own fixed paths. Settings that name a program
to run or a file to read (an LLM backend's ``command``, the broker file
paths) are ``readonly`` fields: shown, and set in ``config.toml`` only. An
upload on the Setup page stores the file under a fixed name in the settings
folder and points the broker at it.

The setup and settings pages never wait long for ``engine.status()``: the
first check of the model backends after a start or a settings save can hang
on a CLI, so the status runs on its own thread (``deps.StatusProbe``) and
the page shows "checking…" until the script fills it in. "Check again"
re-checks every backend (``engine.llm_status(refresh=True)``) the same way.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import ValidationError

# request.form() yields Starlette's UploadFile; FastAPI's class is a subclass of it,
# so isinstance checks against FastAPI's would never match a form upload.
from starlette.datastructures import FormData, UploadFile

from ...brokers import (
    BrokerError,
    flex_guard,
    flex_setup_steps,
    parse_positions_csv,
    parse_trades_csv,
)
from ...brokers.ibkr_flex import parse_flex_statement, settings_fingerprint
from ...config import BACKEND_NAMES, EMAIL_RE, Config, ConfigError, is_placeholder_email
from ...events import NEWS_FEEDS_CONSENT
from ...jobs import JobKind
from ...marketdata.classify import BASE_ASSET_CLASSES, normalize_asset_class
from ...marketdata.service import capability_label
from ...review.models import EngineStatus
from ...store.db import utcnow
from .. import render
from ..catalog import Translator
from ..deps import (
    EngineProtocol,
    EngineUnavailable,
    get_engine,
    get_jobs,
    get_lang,
    get_shell,
    get_t,
    job_view,
    page,
    redact,
)

router = APIRouter()
fallback_router = APIRouter()

IMPORTS_DIR = "imports"
# Backends whose empty model setting means the app's mid-tier Anthropic model.
ANTHROPIC_BACKENDS: tuple[str, ...] = ("claude_code", "anthropic_api")
MARKETDATA_KEYS: tuple[str, ...] = ("tiingo", "alphavantage", "finnhub", "fred", "openfigi")
CLI_BACKENDS: tuple[str, ...] = ("claude_code", "codex", "agy")
USER_JOB_KINDS: dict[str, JobKind] = {
    "sync": JobKind.SYNC,
    "manual": JobKind.MANUAL,
    "scoring": JobKind.SCORING,
}

# The account-type settings (``config.AccountConfig``); "unknown" leaves the
# broker data to decide.
ACCOUNT_CAPABILITIES: tuple[str, ...] = ("unknown", "cash", "margin")
ACCOUNT_IRA: tuple[str, ...] = ("unknown", "yes", "no")


def _email_error(address: str, t: Any) -> str | None:
    """Why ``address`` cannot be the contact email, or None."""
    if not EMAIL_RE.match(address):
        return t("shell.settings.error.email")
    if is_placeholder_email(address):
        return t("shell.settings.error.email_placeholder")
    return None


_TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-^=]{0,14}$")
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")
_QUERY_ID_RE = re.compile(r"^\d{1,12}$")
_TOKEN_RE = re.compile(r"^[A-Za-z0-9]{8,128}$")
# Printable ASCII without spaces, starting with a letter or digit: a model name
# is passed to a CLI backend as an argument and must never read as an option.
_MODEL_RE = re.compile(r"^[A-Za-z0-9][\x21-\x7e]{0,127}$")


def needs_setup(status: EngineStatus) -> bool:
    """True while the app is not usable: no portfolio snapshot yet and no broker
    source ready to sync. Pages owning ``/`` redirect to ``/setup``.

    Only the broker is required. The other setup steps (Yahoo, the contact
    address, a model backend) are optional and never hold the app in setup."""
    return status.last_snapshot is None and not status.broker_ready


def needs_sync(status: EngineStatus) -> bool:
    """True when the broker is ready but no holdings have been loaded yet: the
    step left is "Sync holdings" (a review also syncs first)."""
    return status.last_snapshot is None and status.broker_ready


# -- configuration helpers ---------------------------------------------------------


def get_dotted(data: dict[str, Any], path: str) -> Any:
    node: Any = data
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def set_dotted(data: dict[str, Any], path: str, value: Any) -> None:
    *parents, leaf = path.split(".")
    node = data
    for part in parents:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[leaf] = value


def del_dotted(data: dict[str, Any], path: str) -> None:
    *parents, leaf = path.split(".")
    node: Any = data
    for part in parents:
        node = node.get(part) if isinstance(node, dict) else None
        if node is None:
            return
    if isinstance(node, dict):
        node.pop(leaf, None)


def _home(request: Request) -> Path:
    return get_shell(request).home


def disk_config(request: Request) -> dict[str, Any]:
    """The configuration exactly as stored (no environment overrides), as a dict.

    ``config.toml`` may have been edited by hand since the engine started; a
    file that cannot be read is shown as the "could not start" page, whose
    message names the file and the fields but never a value."""
    try:
        config = Config.load(_home(request), apply_env=False)
    except ConfigError as exc:
        raise EngineUnavailable(str(exc)) from None
    return config.model_dump(mode="json")


def _pydantic_errors(exc: ValidationError) -> dict[str, str]:
    out: dict[str, str] = {}
    for error in exc.errors(include_input=False, include_url=False):
        loc = ".".join(str(p) for p in error.get("loc", ()))
        out[loc] = error.get("msg", "")
    return out


def save_disk_config(
    request: Request, mutate: Callable[[dict[str, Any]], None]
) -> tuple[Config | None, dict[str, str]]:
    """Apply ``mutate`` to the stored configuration, validate the whole of it and
    save through the engine. Returns ``(config, {})`` or ``(None, errors by
    dotted path)``; nothing is written when validation fails."""
    data = disk_config(request)
    mutate(data)
    try:
        config = Config.model_validate(data)
    except ValidationError as exc:
        return None, _pydantic_errors(exc)
    get_engine(request).save_config(config)
    # A status check still running describes the settings just replaced.
    get_shell(request).status_probe.forget()
    return config, {}


def secret_state(engine: EngineProtocol, disk: dict[str, Any], path: str) -> str:
    """'env' when an environment variable supplies it, else 'set' / 'unset'.
    Never the value."""
    if path in engine.config.env_overridden():
        return "env"
    return "set" if get_dotted(disk, path) else "unset"


def _safe_next(value: Any, default: str = "/jobs") -> str:
    """A local path to go back to; anything else becomes ``default``."""
    if isinstance(value, str) and value.startswith("/") and not value.startswith("//"):
        if "\\" not in value and "\n" not in value and "\r" not in value:
            return value
    return default


def _saved_flag(request: Request) -> str:
    value = request.query_params.get("saved", "")
    return value if re.fullmatch(r"[a-z_]{1,32}", value) else ""


# -- settings field specification ------------------------------------------------------


@dataclass(frozen=True)
class FieldSpec:
    """One editable setting.

    ``kind``: text, email, secret, bool, select, int, float, percent (stored as
    a fraction, edited as a percentage), time (HH:MM), currency, symbol, chain
    (ordered backend list), model (an LLM model name, passed to a CLI as an
    argument), readonly (shown, never written by a request).
    ``judgment`` marks thresholds that are judgment calls, not standards."""

    path: str
    kind: str
    label: str  # catalogue key
    options: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    judgment: bool = False
    group: str = ""  # sub-heading inside a section (an LLM backend name)
    option_labels: str = ""  # catalogue group ``shell.settings.option.<name>.<value>``
    # Shown after the input: ``shell.settings.unit.<unit>`` if the catalogue has
    # it, else ``common.unit.<unit>``.
    unit: str = ""
    # Catalogue keys of the optional texts around the field; each is shown only
    # when the catalogue has it. Defaults: ``<label>_help`` (one short line
    # under the field), ``<label>_hint`` (a "?" beside the label) and
    # ``<label>_placeholder``.
    help_key: str = ""
    hint_key: str = ""
    placeholder_key: str = ""

    @property
    def help(self) -> str:
        return self.help_key or self.label + "_help"

    @property
    def hint(self) -> str:
        return self.hint_key or self.label + "_hint"

    @property
    def placeholder(self) -> str:
        return self.placeholder_key or self.label + "_placeholder"


def _f(path: str, kind: str, **kw: Any) -> FieldSpec:
    if kind == "percent":
        kw.setdefault("unit", "percent")
    return FieldSpec(path, kind, "shell.settings.field." + path, **kw)


def _limit(path: str, unit: str, kind: str = "percent", maximum: float = 100) -> FieldSpec:
    """A review or hedging threshold: a judgment call, with a unit that says
    what it is a share of."""
    return _f(path, kind, minimum=0, maximum=maximum, judgment=True, unit=unit)


def _backend_fields(name: str) -> list[FieldSpec]:
    base = f"llm.backends.{name}"
    label = "shell.settings.field.llm.backend."
    # An empty model means the backend's default; for the Anthropic backends
    # that is the mid-tier model, and the field says why.
    anthropic = name in ANTHROPIC_BACKENDS
    fields = [
        FieldSpec(f"{base}.enabled", "bool", label + "enabled", group=name),
        FieldSpec(
            f"{base}.model",
            "model",
            label + "model",
            group=name,
            help_key=label + "model_help_anthropic" if anthropic else "",
            placeholder_key=label + "model_placeholder_anthropic" if anthropic else "",
        ),
        FieldSpec(
            f"{base}.effort",
            "select",
            label + "effort",
            options=("", "low", "medium", "high"),
            group=name,
            option_labels="effort",
        ),  # fmt: skip
    ]
    if name in CLI_BACKENDS:
        fields.append(FieldSpec(f"{base}.command", "readonly", label + "command", group=name))
    else:
        fields.append(FieldSpec(f"{base}.api_key", "secret", label + "api_key", group=name))
    return fields


SECTIONS: dict[str, list[FieldSpec]] = {
    "general": [
        _f("general.language", "select", options=("en", "zh"), option_labels="language"),
        _f("general.base_currency", "currency"),
        _f("general.contact_email", "email"),
    ],
    "broker": [
        _f(
            "broker.kind",
            "select",
            options=("none", "ibkr_flex", "ibkr_flex_file", "csv"),
            option_labels="broker_kind",
        ),
        _f("broker.ibkr_flex.token", "secret"),
        _f("broker.ibkr_flex.query_id", "text"),
        _f("broker.ibkr_flex.token_expires", "date"),
        # Account ids are write-only like secrets: the broker account number is
        # never rendered on a page.
        _f("broker.ibkr_flex.account_id", "secret"),
        _f("broker.ibkr_flex.lookback_days", "int", minimum=1, maximum=365, unit="days"),
        _f("broker.ibkr_flex.file_path", "readonly"),
        _f("broker.csv.positions_path", "readonly"),
        _f("broker.csv.trades_path", "readonly"),
        _f("broker.csv.account_id", "secret"),
    ],
    # Only fills in what the broker data leaves unknown (``config.AccountConfig``).
    "account": [
        _f(
            "account.capability",
            "select",
            options=ACCOUNT_CAPABILITIES,
            option_labels="account_capability",
        ),
        _f("account.is_ira", "select", options=ACCOUNT_IRA, option_labels="account_is_ira"),
    ],
    "marketdata": [
        _f("marketdata.yahoo_consent", "bool"),
        _f("marketdata.history_years", "int", minimum=1, maximum=30, unit="years"),
        *[_f(f"marketdata.api_keys.{key}", "secret") for key in MARKETDATA_KEYS],
        _f("marketdata.asset_class_overrides", "mapping"),
    ],
    "events": [
        _f("events.news_feeds_consent", "bool"),
    ],
    "llm": [
        _f("llm.chain", "chain"),
        _f("llm.share_dollar_amounts", "bool"),
        _f("llm.critic_prefers_other_vendor", "bool"),
        _f("llm.allow_web_search", "bool"),
        _f("llm.max_parallel_per_backend", "int", minimum=1, maximum=8),
        _f("llm.timeout_s", "int", minimum=30, maximum=3600, unit="seconds"),
        *[spec for name in BACKEND_NAMES for spec in _backend_fields(name)],
    ],
    "tax": [
        _f(
            "tax.profile",
            "select",
            options=("us_taxable", "us_ira", "non_us", "off"),
            option_labels="tax_profile",
        ),
    ],
    "hedging": [
        _f("hedging.enabled", "bool"),
        _limit("hedging.max_cost_pct_nav_per_year", "pct_nav_year"),
        _limit("hedging.min_hedge_effectiveness", "pct_risk_removed"),
        _limit("hedging.sizing_tolerance", "pct_off_size"),
        _f("hedging.allow_options", "bool"),
        _f("hedging.allow_short_etf", "bool"),
    ],
    "review": [
        _f("review.benchmark", "symbol"),
        _f("review.events_ahead_days", "int", minimum=1, maximum=120, unit="days"),
        _f("review.events_back_days", "int", minimum=0, maximum=90, unit="days"),
        _f("review.max_findings_in_summary", "int", minimum=1, maximum=20),
        _limit("review.single_name_watch", "pct_nav"),
        _limit("review.single_name_warning", "pct_nav"),
        _limit("review.cluster_correlation", "correlation", kind="float", maximum=1),
        # A share of the portfolio's risk, not of net liquidation.
        _limit("review.cluster_risk_share_warning", "pct_risk"),
        _limit("review.idle_cash_watch", "pct_nav"),
        _limit("review.margin_cushion_warning", "pct_nav"),
        _limit("review.margin_cushion_critical", "pct_nav"),
    ],
    "schedule": [
        _f("schedule.enabled", "bool"),
        _f("schedule.daily_at", "time"),
        _f(
            "schedule.weekly_on",
            "select",
            options=("mon", "tue", "wed", "thu", "fri", "sat", "sun"),
            option_labels="weekday",
        ),  # fmt: skip
    ],
}

# (lower, higher): the first must stay below the second; the error is shown on the first.
ORDERED_PAIRS: tuple[tuple[str, str], ...] = (
    ("review.single_name_watch", "review.single_name_warning"),
    ("review.margin_cushion_critical", "review.margin_cushion_warning"),
)


def writable_fields(section: str) -> list[FieldSpec]:
    """The fields of ``section`` a request may write: every field but the
    ``readonly`` ones."""
    return [spec for spec in SECTIONS[section] if spec.kind != "readonly"]


def _format_plain(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def display_value(spec: FieldSpec, value: Any) -> str:
    """The stored value as the form shows it (secrets are never shown)."""
    if spec.kind == "secret" or value is None:
        return ""
    if spec.kind == "percent":
        return _format_plain(float(value) * 100)
    if spec.kind == "float":
        return _format_plain(float(value))
    if spec.kind == "chain":
        return ", ".join(value)
    if spec.kind == "bool":
        return "1" if value else ""
    if spec.kind == "mapping":
        return "\n".join(f"{key} = {val}" for key, val in sorted(value.items()))
    return str(value)


def parse_field(spec: FieldSpec, form: FormData, t: Translator) -> tuple[Any, str | None, bool]:
    """``(value, error, keep)`` for one submitted field. ``keep`` means "leave the
    stored value alone" (an empty secret field)."""
    raw = form.get(spec.path)
    text = raw.strip() if isinstance(raw, str) else ""
    kind = spec.kind
    if kind == "bool":
        return text in ("1", "on", "true", "yes"), None, False
    if kind == "secret":
        if form.get(spec.path + "__clear") in ("1", "on"):
            return "", None, False
        if not text:
            return None, None, True
        if any(ch.isspace() for ch in text):
            return None, t("shell.settings.error.secret_spaces"), False
        return text, None, False
    if kind == "select":
        if text not in spec.options:
            return None, t("shell.settings.error.choice"), False
        return text, None, False
    if kind in ("int", "float", "percent"):
        try:
            number: float = int(text) if kind == "int" else float(text.replace(",", ""))
        except ValueError:
            key = "whole_number" if kind == "int" else "number"
            return None, t(f"shell.settings.error.{key}"), False
        if (spec.minimum is not None and number < spec.minimum) or (
            spec.maximum is not None and number > spec.maximum
        ):
            return (
                None,
                t(
                    "shell.settings.error.range",
                    low=_format_plain(spec.minimum or 0),
                    high=_format_plain(spec.maximum or 0),
                ),
                False,
            )
        return (number / 100 if kind == "percent" else number), None, False
    if kind == "date":
        if not text:
            return None, None, False
        try:
            return date.fromisoformat(text).isoformat(), None, False
        except ValueError:
            return None, t("shell.settings.error.date"), False
    if kind == "mapping":
        return _parse_mapping(text, t)
    if kind == "time":
        if not _TIME_RE.match(text):
            return None, t("shell.settings.error.time"), False
        return text, None, False
    if kind == "email":
        if text and (error := _email_error(text, t)):
            return None, error, False
        return text, None, False
    if kind == "model":
        if text and not _MODEL_RE.match(text):
            return None, t("shell.settings.error.model"), False
        return text, None, False
    if kind == "currency":
        if not _CURRENCY_RE.match(text.upper()):
            return None, t("shell.settings.error.currency"), False
        return text.upper(), None, False
    if kind == "symbol":
        if not _SYMBOL_RE.match(text.upper()):
            return None, t("shell.settings.error.symbol"), False
        return text.upper(), None, False
    if kind == "chain":
        names = [part.strip() for part in text.split(",") if part.strip()]
        if not names:
            return None, t("shell.settings.error.chain_empty"), False
        unknown = [n for n in names if n not in BACKEND_NAMES]
        if unknown:
            message = t(
                "shell.settings.error.chain_unknown",
                names=", ".join(unknown),
                known=", ".join(BACKEND_NAMES),
            )
            return None, message, False
        if len(set(names)) != len(names):
            return None, t("shell.settings.error.chain_duplicate"), False
        return names, None, False
    # plain text
    if spec.path == "broker.ibkr_flex.query_id" and text and not _QUERY_ID_RE.match(text):
        return None, t("shell.settings.error.query_id"), False
    return text, None, False


def _parse_mapping(text: str, t: Translator) -> tuple[Any, str | None, bool]:
    """Lines of ``SYMBOL = asset class`` -> dict (empty lines ignored)."""
    out: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        symbol, sep, value = line.partition("=")
        symbol = symbol.strip().upper()
        if not sep or not _SYMBOL_RE.match(symbol) or not value.strip():
            return None, t("shell.settings.error.mapping_line", line=number), False
        try:
            out[symbol] = normalize_asset_class(value)
        except ValueError:
            allowed = ", ".join(sorted(BASE_ASSET_CLASSES))
            return (
                None,
                t("shell.settings.error.mapping_class", line=number, allowed=allowed),
                False,
            )
    return out, None, False


def parse_section(
    section: str, form: FormData, t: Translator
) -> tuple[dict[str, Any], set[str], dict[str, str]]:
    """``(values to set, paths to delete, errors)`` for one submitted section.
    Only its writable fields are read; any other form field is ignored."""
    values: dict[str, Any] = {}
    deletes: set[str] = set()
    errors: dict[str, str] = {}
    for spec in writable_fields(section):
        value, error, keep = parse_field(spec, form, t)
        if error:
            errors[spec.path] = error
        elif keep:
            continue
        elif spec.kind == "secret" and value == "" and spec.path.startswith("marketdata.api_keys."):
            deletes.add(spec.path)  # an absent key, not an empty one
        else:
            values[spec.path] = value
    for low, high in ORDERED_PAIRS:
        if low in values and high in values and not values[low] < values[high]:
            errors[low] = t("shell.settings.error.order",
                            other=t(f"shell.settings.field.{high}"))  # fmt: skip
    return values, deletes, errors


# -- status rows ---------------------------------------------------------------------


def backend_rows(status: EngineStatus, config: Config) -> list[dict[str, Any]]:
    names = list(BACKEND_NAMES) + [n for n in status.llm_backends if n not in BACKEND_NAMES]
    rows = []
    for name in names:
        fields = status.llm_backends.get(name) or {}
        installed = fields.get("installed")
        authenticated = fields.get("authenticated")
        if not fields:
            state = "unknown"
        elif installed is False:
            state = "not_installed"
        elif authenticated is False:
            state = "not_signed_in"
        elif fields.get("usable") is False:
            state = "unusable"
        elif authenticated is None:
            state = "unchecked"
        else:
            state = "ready"
        backend_config = config.llm.backends.get(name)
        rows.append({
            "name": name,
            "state": state,
            "ok": state in ("ready", "unchecked"),
            "version": fields.get("version") or "",
            "detail": str(fields.get("detail") or ""),
            "enabled": backend_config.enabled if backend_config else True,
            "in_chain": name in config.llm.chain,
            "usable": name in status.llm_usable,
        })  # fmt: skip
    return rows


def provider_rows(status: EngineStatus, lang: str = "en") -> list[dict[str, Any]]:
    rows = []
    for item in status.data_providers:
        if item.get("degraded"):
            state = "degraded"
        elif item.get("enabled") is False:
            needs = item.get("needs") or "other"
            state = (
                f"needs_{needs}"
                if needs in ("consent", "api_key", "contact_email")
                else ("needs_other")
            )
        elif item.get("last_error"):
            state = "error"
        elif item.get("last_success_at"):
            state = "ok"
        else:
            state = "unused"
        rows.append({
            "name": str(item.get("name", "")),
            "state": state,
            "capabilities": [
                capability_label(str(c), lang) for c in item.get("capabilities") or []
            ],
            "message": str(item.get("message") or ""),
            "last_success_at": item.get("last_success_at"),
        })  # fmt: skip
    return rows


# events.source_status states -> the settings page's state names.
_SOURCE_BLOCKS: dict[str, str] = {
    "needs_key": "needs_api_key",
    "needs_contact": "needs_contact_email",
    "disabled": "off",
}


def source_rows(status: EngineStatus) -> list[dict[str, Any]]:
    """Event sources as the settings page lists them. The engine reports each
    source as a dict from ``events.source_status`` with ``state`` (``ready`` or
    what blocks it), its own ``state_text``, ``consent_setting``, ``notice``
    and the last refresh outcome (``ok``, ``last_detail``). A blocked source
    shows its own state text, which names the switch, key or address it
    waits for; a ready one shows how the last refresh went. Rows without a
    ``state`` (an older engine) fall back to ``enabled`` / ``ok``."""
    rows = []
    for item in status.event_sources:
        engine_state = str(item.get("state") or "")
        state_text = ""
        message = str(item.get("last_detail") or "")
        if engine_state and engine_state != "ready":
            if engine_state == "needs_consent":
                news = item.get("consent_setting") == NEWS_FEEDS_CONSENT
                state = "needs_news_consent" if news else "needs_consent"
            else:
                state = _SOURCE_BLOCKS.get(engine_state, "needs_other")
            state_text = str(item.get("state_text") or "")
            message = ""  # an earlier refresh's outcome says nothing about now
        elif not engine_state and item.get("enabled") is False:
            if item.get("requires_consent"):
                news = item.get("consent_setting") == NEWS_FEEDS_CONSENT
                state = "needs_news_consent" if news else "needs_consent"
            else:
                state = "off"
            message = str(item.get("detail") or item.get("message") or "")
        else:
            ok = item.get("ok")
            state = "error" if ok is False else ("ok" if ok is True else "unused")
            if not engine_state:
                message = str(item.get("detail") or item.get("message") or "")
        rows.append({
            "name": str(item.get("name", "")),
            "label": str(item.get("label") or item.get("name", "")),
            "state": state,
            "state_text": state_text,
            "message": message,
            "notice": str(item.get("notice") or "") if state in ("ok", "error", "unused") else "",
        })  # fmt: skip
    return rows


# -- setup ---------------------------------------------------------------------------


def _setup_context(
    request: Request, *, errors: dict[str, str] | None = None, notice: str = "", values=None
) -> dict[str, Any]:
    engine = get_engine(request)
    lang = get_lang(request)
    status = page_status(request, engine)
    disk = disk_config(request)
    config = engine.config
    guard_state = flex_guard(_home(request)).load()
    now = utcnow()
    lockout = (
        guard_state.lockout_until
        if guard_state.lockout_until and (guard_state.lockout_until > now)
        else None
    )
    blocked = None
    flex = config.broker.ibkr_flex
    if guard_state.blocked_fingerprint and guard_state.blocked_fingerprint == settings_fingerprint(
        flex.token, flex.query_id
    ):
        if guard_state.blocked_until is None or guard_state.blocked_until > now:
            blocked = guard_state
    return {
        "status": status,
        "status_pending": status is None,
        "todo": status.setup_todo if status else [],
        "usable": status is not None and status.last_snapshot is not None,
        "sync_next": status is not None and needs_sync(status),
        "saved": _saved_flag(request),
        "notice": notice,
        "errors": errors or {},
        "values": values or {},
        "broker_kind": config.broker.kind,
        "token_state": secret_state(engine, disk, "broker.ibkr_flex.token"),
        "query_id": get_dotted(disk, "broker.ibkr_flex.query_id") or "",
        "query_id_env": "broker.ibkr_flex.query_id" in config.env_overridden(),
        "token_expires": get_dotted(disk, "broker.ibkr_flex.token_expires") or "",
        "flex_steps": flex_setup_steps(lang),
        "flex_lockout": lockout,
        "flex_blocked": blocked,
        "csv_positions": config.broker.csv.positions_path,
        "yahoo_consent": config.marketdata.yahoo_consent,
        "news_consent": config.events.news_feeds_consent,
        "share_dollars": config.llm.share_dollar_amounts,
        "contact_email": get_dotted(disk, "general.contact_email") or "",
        "account_capability": get_dotted(disk, "account.capability") or "unknown",
        "account_is_ira": get_dotted(disk, "account.is_ira") or "unknown",
        "account_capabilities": ACCOUNT_CAPABILITIES,
        "account_ira": ACCOUNT_IRA,
        "backends": backend_rows(status, config) if status else [],
    }


def page_status(request: Request, engine: EngineProtocol) -> EngineStatus | None:
    """``engine.status()``, or ``None`` while a slow check is still running
    (the page then shows "checking…" and its script fills it in)."""
    return get_shell(request).status_probe.status(engine)


def _setup_page(request: Request, status_code: int = 200, **kw: Any) -> HTMLResponse:
    return page(request, "shell/setup.html", _setup_context(request, **kw),
                status_code=status_code)  # fmt: skip


def _back_to_setup(section: str) -> RedirectResponse:
    return RedirectResponse(f"/setup?saved={section}#{section}", status_code=303)


@router.get("/setup", response_class=HTMLResponse)
def setup_page(request: Request) -> HTMLResponse:
    return _setup_page(request)


@router.post("/setup/broker/ibkr")
async def setup_ibkr(request: Request) -> Response:
    t = get_t(request)
    form = await request.form()
    token = str(form.get("token") or "").strip()
    query_id = str(form.get("query_id") or "").strip()
    engine = get_engine(request)
    disk = disk_config(request)
    errors: dict[str, str] = {}
    token_known = secret_state(engine, disk, "broker.ibkr_flex.token") != "unset"
    if token and not _TOKEN_RE.match(token):
        errors["token"] = t("shell.setup.ibkr.error_token")
    elif not token and not token_known:
        errors["token"] = t("shell.setup.ibkr.error_token_missing")
    if not _QUERY_ID_RE.match(query_id):
        errors["query_id"] = t("shell.settings.error.query_id")
    expires_text = str(form.get("token_expires") or "").strip()
    expires: str | None = None
    if expires_text:
        try:
            expires = date.fromisoformat(expires_text).isoformat()
        except ValueError:
            errors["token_expires"] = t("shell.settings.error.date")
    if errors:
        values = {"query_id": query_id, "token_expires": expires_text}
        return _setup_page(request, 400, errors=errors, values=values)

    def mutate(data: dict[str, Any]) -> None:
        set_dotted(data, "broker.kind", "ibkr_flex")
        set_dotted(data, "broker.ibkr_flex.query_id", query_id)
        if token:
            set_dotted(data, "broker.ibkr_flex.token", token)
        if expires:
            set_dotted(data, "broker.ibkr_flex.token_expires", expires)

    _, problems = save_disk_config(request, mutate)
    if problems:
        return _setup_page(request, 400, errors={"query_id": t("shell.settings.error.invalid")})
    return _back_to_setup("broker")


@router.post("/setup/broker/ibkr/clear-block")
async def setup_ibkr_clear_block(request: Request) -> Response:
    flex_guard(_home(request)).clear()
    return _back_to_setup("broker")


def _write_private(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.chmod(path, 0o600)


async def _upload_text(upload: Any, t: Translator) -> tuple[bytes | None, str | None, str | None]:
    """``(raw bytes, decoded text, error)`` of an uploaded file field."""
    if not isinstance(upload, UploadFile):
        return None, None, t("shell.setup.upload.error_missing")
    data = await upload.read()
    if not data:
        return None, None, t("shell.setup.upload.error_missing")
    try:
        return data, data.decode("utf-8-sig"), None
    except UnicodeDecodeError:
        return data, None, t("shell.setup.upload.error_encoding")


def _broker_error_text(exc: BrokerError, lang: str) -> str:
    messages = getattr(exc, "messages", None) or {}
    return messages.get(lang) or exc.user_message


@router.post("/setup/broker/csv")
async def setup_csv(request: Request) -> Response:
    t = get_t(request)
    lang = get_lang(request)
    form = await request.form()
    engine = get_engine(request)
    errors: dict[str, str] = {}
    raw, text, error = await _upload_text(form.get("positions"), t)
    trades_upload = form.get("trades")
    trades_raw: bytes | None = None
    base_currency = engine.config.general.base_currency
    # Error messages name the file; the upload's own name is not echoed because
    # a broker export's name can carry the account number.
    uploaded = t("shell.setup.upload.this_file")
    snapshot = None
    if error:
        errors["positions"] = error
    else:
        assert text is not None
        try:
            snapshot, _ = parse_positions_csv(
                text, as_of=date.today(), base_currency=base_currency, path=uploaded, lang=lang
            )
        except BrokerError as exc:
            errors["positions"] = _broker_error_text(exc, lang)
    if isinstance(trades_upload, UploadFile) and trades_upload.filename:
        trades_raw, trades_text, trades_error = await _upload_text(trades_upload, t)
        if trades_error:
            errors["trades"] = trades_error
        else:
            # Checked now, with the positions' instruments, so a bad file is
            # reported here instead of at the next sync.
            assert trades_text is not None
            instruments = (
                {p.instrument.symbol.upper(): p.instrument for p in snapshot.positions}
                if snapshot is not None
                else {}
            )
            try:
                parse_trades_csv(
                    trades_text,
                    base_currency=base_currency,
                    instruments=instruments,
                    path=uploaded,
                    lang=lang,
                )
            except BrokerError as exc:
                errors["trades"] = _broker_error_text(exc, lang)
    if errors:
        return _setup_page(request, 400, errors=errors)
    folder = _home(request) / IMPORTS_DIR
    positions_path = folder / "positions.csv"
    assert raw is not None
    _write_private(positions_path, raw)
    trades_path: Path | None = None
    if trades_raw is not None:
        trades_path = folder / "trades.csv"
        _write_private(trades_path, trades_raw)

    def mutate(data: dict[str, Any]) -> None:
        set_dotted(data, "broker.kind", "csv")
        set_dotted(data, "broker.csv.positions_path", str(positions_path))
        if trades_path is not None:
            set_dotted(data, "broker.csv.trades_path", str(trades_path))

    save_disk_config(request, mutate)
    return _back_to_setup("broker")


@router.post("/setup/broker/flex-file")
async def setup_flex_file(request: Request) -> Response:
    t = get_t(request)
    lang = get_lang(request)
    form = await request.form()
    upload = form.get("statement")
    if not isinstance(upload, UploadFile):
        return _setup_page(
            request, 400, errors={"statement": t("shell.setup.upload.error_missing")}
        )
    data = await upload.read()
    if not data:
        return _setup_page(
            request, 400, errors={"statement": t("shell.setup.upload.error_missing")}
        )
    try:
        statement = parse_flex_statement(data, lang=lang, source="ibkr_flex_file")
    except BrokerError as exc:
        return _setup_page(request, 400, errors={"statement": _broker_error_text(exc, lang)})
    path = _home(request) / IMPORTS_DIR / "flex-statement.xml"
    _write_private(path, data)

    def mutate(config: dict[str, Any]) -> None:
        set_dotted(config, "broker.kind", "ibkr_flex_file")
        set_dotted(config, "broker.ibkr_flex.file_path", str(path))

    save_disk_config(request, mutate)
    get_engine(request).store.save_statement(statement)
    notice = t(
        "shell.setup.flex_file.imported",
        date=render.fmt_date(statement.snapshot.as_of, lang),
        positions=len(statement.snapshot.positions),
        trades=len(statement.trades),
    )
    return _setup_page(request, notice=notice)


@router.post("/setup/yahoo")
async def setup_yahoo(request: Request) -> Response:
    form = await request.form()
    consent = form.get("consent") == "yes"
    save_disk_config(request, lambda d: set_dotted(d, "marketdata.yahoo_consent", consent))
    return _back_to_setup("yahoo")


@router.post("/setup/news")
async def setup_news(request: Request) -> Response:
    form = await request.form()
    consent = form.get("consent") == "yes"
    save_disk_config(request, lambda d: set_dotted(d, "events.news_feeds_consent", consent))
    return _back_to_setup("news")


@router.post("/setup/contact")
async def setup_contact(request: Request) -> Response:
    t = get_t(request)
    form = await request.form()
    email = str(form.get("contact_email") or "").strip()
    if error := _email_error(email, t):
        return _setup_page(
            request, 400, errors={"contact_email": error}, values={"contact_email": email}
        )
    save_disk_config(request, lambda d: set_dotted(d, "general.contact_email", email))
    return _back_to_setup("contact")


@router.post("/setup/account")
async def setup_account(request: Request) -> Response:
    form = await request.form()
    capability = str(form.get("capability") or "")
    is_ira = str(form.get("is_ira") or "")
    if capability not in ACCOUNT_CAPABILITIES or is_ira not in ACCOUNT_IRA:
        raise HTTPException(400)

    def mutate(data: dict[str, Any]) -> None:
        set_dotted(data, "account.capability", capability)
        set_dotted(data, "account.is_ira", is_ira)

    _, problems = save_disk_config(request, mutate)
    if problems:
        t = get_t(request)
        return _setup_page(request, 400, errors={"account": t("shell.settings.error.invalid")})
    return _back_to_setup("account")


@router.post("/setup/llm/check")
async def setup_llm_check(request: Request) -> Response:
    """The "Check again" button: re-check every model backend now, off the
    request thread; the page it returns to shows "checking…" until done."""
    form = await request.form()
    get_shell(request).status_probe.recheck(get_engine(request))
    return RedirectResponse(_safe_next(form.get("next"), "/setup#llm"), status_code=303)


@router.get("/status/state.json")
def status_state(request: Request) -> Response:
    """Whether the status check a page is waiting for is still running."""
    pending = get_shell(request).status_probe.pending()
    return Response(
        json.dumps({"pending": pending}),
        media_type="application/json",
        headers={"cache-control": "no-store"},
    )


@router.post("/setup/language")
async def setup_language(request: Request) -> Response:
    form = await request.form()
    language = form.get("language")
    if language not in ("en", "zh"):
        raise HTTPException(400)
    save_disk_config(request, lambda d: set_dotted(d, "general.language", language))
    # The switch in the top bar sends the page it was pressed on; without it
    # (an older form) the answer is the setup page.
    if form.get("next"):
        return RedirectResponse(_safe_next(form.get("next"), "/"), status_code=303)
    return _back_to_setup("language")


# -- settings ------------------------------------------------------------------------


def _settings_context(
    request: Request,
    *,
    errors: dict[str, str] | None = None,
    submitted: dict[str, str] | None = None,
    error_section: str = "",
    notice: str = "",
) -> dict[str, Any]:
    engine = get_engine(request)
    status = page_status(request, engine)
    disk = disk_config(request)
    sections = []
    for key, specs in SECTIONS.items():
        fields = []
        for spec in specs:
            stored = get_dotted(disk, spec.path)
            value = display_value(spec, stored)
            if submitted is not None and key == error_section and spec.path in submitted:
                value = submitted.get(spec.path, "")
            fields.append({
                "spec": spec,
                "value": value,
                "secret": secret_state(engine, disk, spec.path) if spec.kind == "secret" else "",
                "error": (errors or {}).get(spec.path, ""),
            })  # fmt: skip
        sections.append({"key": key, "fields": fields})
    return {
        "sections": sections,
        "saved": _saved_flag(request),
        "notice": notice,
        "error_section": error_section,
        "general_errors": (errors or {}).get("", ""),
        "status_pending": status is None,
        "backends": backend_rows(status, engine.config) if status else [],
        "providers": provider_rows(status, get_lang(request)) if status else [],
        "sources": source_rows(status) if status else [],
        "broker_notes": status.broker_notes if status else [],
        "agents": engine.config.llm.agents,
        "env_overridden": engine.config.env_overridden(),
        "config_path": str(Config.path_in(_home(request))),
    }


@router.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request) -> HTMLResponse:
    return page(request, "shell/settings.html", _settings_context(request))


@router.post("/settings/{section}")
async def settings_save(section: str, request: Request) -> Response:
    if section not in SECTIONS:
        raise HTTPException(404)
    t = get_t(request)
    form = await request.form()
    values, deletes, errors = parse_section(section, form, t)
    fields = writable_fields(section)
    submitted = {
        spec.path: str(form.get(spec.path) or "") for spec in fields if spec.kind != "secret"
    }
    for spec in fields:
        if spec.kind == "bool":
            submitted[spec.path] = "1" if values.get(spec.path) else ""
    if errors:
        context = _settings_context(
            request, errors=errors, submitted=submitted, error_section=section
        )
        return page(request, "shell/settings.html", context, status_code=400)

    engine = get_engine(request)
    old_schedule = engine.config.schedule.model_copy()

    def mutate(data: dict[str, Any]) -> None:
        for path, value in values.items():
            set_dotted(data, path, value)
        for path in deletes:
            del_dotted(data, path)

    config, problems = save_disk_config(request, mutate)
    if config is None:
        shown = {path: t("shell.settings.error.invalid") for path in problems}
        known = {spec.path for spec in SECTIONS[section]}
        if not set(shown) & known:
            shown[""] = t("shell.settings.error.invalid_paths", paths=", ".join(sorted(problems)))
        context = _settings_context(
            request, errors=shown, submitted=submitted, error_section=section
        )
        return page(request, "shell/settings.html", context, status_code=400)

    if section == "schedule" and config.schedule != old_schedule:
        _apply_schedule(request, config)
    return RedirectResponse(f"/settings?saved={section}#{section}", status_code=303)


def _apply_schedule(request: Request, config: Config) -> None:
    """Apply a changed schedule at once: the scheduler is stopped and, when the
    schedule is on, started again with the new times."""
    get_jobs(request).restart_scheduler(config.schedule)
    get_shell(request).scheduler_started = config.schedule.enabled


# -- jobs ----------------------------------------------------------------------------


@router.get("/jobs", response_class=HTMLResponse)
def jobs_page(request: Request) -> HTMLResponse:
    engine = get_engine(request)
    runs = engine.store.runs(limit=20)
    status = engine.status()
    return page(request, "shell/jobs.html", {
        "runs": runs,
        "status": status,
        "usable": not needs_setup(status),
        "sync_next": needs_sync(status),
    })  # fmt: skip


@router.post("/jobs/start")
async def jobs_start(request: Request) -> Response:
    form = await request.form()
    kind = USER_JOB_KINDS.get(str(form.get("kind") or ""))
    if kind is None:
        raise HTTPException(400)
    get_jobs(request).start(kind)
    return RedirectResponse(_safe_next(form.get("next")), status_code=303)


@router.get("/jobs/state.json")
def jobs_state(request: Request) -> Response:
    view = job_view(get_jobs(request), get_t(request), get_lang(request))
    # Job errors quote broker messages, which can name the account.
    text = redact(request, json.dumps(view, ensure_ascii=False))
    return Response(text, media_type="application/json", headers={"cache-control": "no-store"})


# -- fallback for "/" ----------------------------------------------------------------


@fallback_router.get("/", include_in_schema=False)
def home(request: Request) -> Response:
    """Used only while no page module serves ``/``: setup until the app is usable,
    then the job page."""
    status = get_engine(request).status()
    return RedirectResponse("/setup" if needs_setup(status) else "/jobs", status_code=303)


__all__ = [
    "SECTIONS",
    "FieldSpec",
    "fallback_router",
    "job_view",
    "needs_setup",
    "router",
]
