"""The default market-data providers.

``PROVIDER_FACTORIES`` lists one factory per provider; adding a provider is one
line here. A factory has the signature ``(config, http) -> provider | None``
(``None`` leaves the provider out entirely; usually a provider is returned even
when it is not set up, so the settings page can say what it needs).

Order. ``MarketData`` tries providers per capability in order of
``provider.capability_rank.get(capability, DEFAULT_RANK)`` (lower first), then
by their position in this list. Keyed upgrades (Tiingo, Alpha Vantage, ...)
declare a rank below 50 so they win when the user has supplied a key; partial
or last-resort sources (Yahoo's top-10 holdings, SEC SIC codes) declare a rank
above 50.

What a provider object offers (duck-typed; see ``marketdata/base.py``):

* ``name: str`` and any of the capability protocols;
* optional ``capability_rank: Mapping[str, int]`` keyed by the names in
  ``CAPABILITIES``;
* optional ``requires: str | None``: ``"consent"``, ``"api_key"`` or
  ``"contact_email"``, what the user must supply before it works;
* optional ``is_configured() -> bool``: ``False`` makes the service skip it
  without a call and show "needs ..." on the settings page;
* optional ``cache_ttl: Mapping[str, timedelta]``: how long results of that
  capability stay fresh, overriding the service's defaults (for example a
  daily issuer holdings file versus quarterly N-PORT);
* optional ``use_data_folder(path) -> None``: the service passes the app's data
  folder, so files the provider (or its library) keeps stay inside it.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

from ..config import Config
from ..net import Http
from .fred import FredCsvProvider
from .fx import FrankfurterProvider
from .yahoo import YahooProvider

ProviderFactory = Callable[[Config, Http], Any | None]

DEFAULT_RANK = 50


def _lazy(module: str, cls: str) -> ProviderFactory:
    """Factory that imports its provider on first use. The SEC-based providers
    import ``sec_common``, which imports this package, so importing them here
    at module level would be circular."""

    def factory(config: Config, http: Http) -> Any | None:
        provider_cls = getattr(import_module(f"{__package__}.{module}"), cls)
        return provider_cls.from_config(config, http)

    factory.__name__ = f"{cls}.from_config"
    return factory


# Capability name -> method that marks a provider as offering it.
CAPABILITIES: dict[str, str] = {
    "prices": "get_daily_bars",
    "actions": "get_actions",
    "classification": "get_security_info",
    "holdings": "get_holdings",
    "options": "get_chain",
    "fx": "get_rates",
    "rates": "get_series",
}

# Resulting default order (docs/DATA_SOURCES.md, "Market data"), keyed providers
# only with a key:
#   prices, actions: tiingo (10) -> yahoo
#   classification:  yahoo -> finnhub (60) -> sec SIC / N-PORT (80)
#   holdings:        alphavantage (10) -> spdr, vaneck daily files (20)
#                    -> sec N-PORT (60) -> yahoo top 10 (90)
PROVIDER_FACTORIES: list[ProviderFactory] = [
    YahooProvider.from_config,
    FrankfurterProvider.from_config,
    FredCsvProvider.from_config,
    _lazy("keyed", "TiingoProvider"),
    _lazy("keyed", "AlphaVantageHoldingsProvider"),
    _lazy("keyed", "FinnhubProfileProvider"),
    _lazy("issuers", "SpdrHoldingsProvider"),
    _lazy("issuers", "VanEckHoldingsProvider"),
    _lazy("sec", "SecProvider"),
]


def default_providers(config: Config, http: Http) -> list[Any]:
    """Instantiate every registered provider for this configuration, in
    registration order (``MarketData`` applies the per-capability ranks)."""
    providers = []
    for factory in PROVIDER_FACTORIES:
        provider = factory(config, http)
        if provider is not None:
            providers.append(provider)
    return providers


def capabilities_of(provider: Any) -> list[str]:
    """Capability names a provider implements, in ``CAPABILITIES`` order."""
    return [
        cap for cap, method in CAPABILITIES.items() if callable(getattr(provider, method, None))
    ]


def rank(provider: Any, capability: str) -> int:
    ranks = getattr(provider, "capability_rank", None) or {}
    return int(ranks.get(capability, DEFAULT_RANK))
