"""Map provider wording to the app's own asset-class vocabulary.

``SecurityInfo.asset_class`` takes one of these values so that exposure maths
never depends on how a provider phrases things:

* ``equity``, ``bond``, ``treasury_bills``, ``cash``, ``real_estate``,
  ``crypto``, ``multi_asset``, ``other``;
* ``commodity:<kind>`` where ``<kind>`` is a lower-case word such as ``gold``,
  ``silver``, ``oil`` or ``broad``.

Order of precedence (highest first):

1. the user's own overrides (``apply_overrides(..., user_overrides)``);
2. ``BUILTIN_OVERRIDES``, a short curated table of well-known funds whose
   provider category is misleading (Yahoo files SGOV under "Ultrashort Bond"
   and GLD under "Commodities Focused");
3. ``classify()`` on the provider's quote type, fund category, name and asset
   mix (Yahoo ``funds_data.asset_classes``).

Everything here is pure: no network, no store, no clock.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

from .base import SecurityInfo

EQUITY = "equity"
BOND = "bond"
TREASURY_BILLS = "treasury_bills"
CASH = "cash"
REAL_ESTATE = "real_estate"
CRYPTO = "crypto"
MULTI_ASSET = "multi_asset"
OTHER = "other"
COMMODITY_PREFIX = "commodity:"

BASE_ASSET_CLASSES: frozenset[str] = frozenset(
    {EQUITY, BOND, TREASURY_BILLS, CASH, REAL_ESTATE, CRYPTO, MULTI_ASSET, OTHER}
)
_COMMODITY_RE = re.compile(r"^commodity:[a-z][a-z_]*$")

# A fund whose asset mix has at least this share in one class is that class.
DOMINANT_SHARE = 0.6

# Curated overrides for funds whose provider category does not describe what
# they hold. Only unambiguous, physically backed or T-bill-only funds belong
# here; anything debatable is left to ``classify`` and the user's overrides.
BUILTIN_OVERRIDES: dict[str, str] = {
    # Physically backed gold.
    "GLD": "commodity:gold",
    "GLDM": "commodity:gold",
    "IAU": "commodity:gold",
    "IAUM": "commodity:gold",
    "SGOL": "commodity:gold",
    "AAAU": "commodity:gold",
    "BAR": "commodity:gold",
    "OUNZ": "commodity:gold",
    # Physically backed silver.
    "SLV": "commodity:silver",
    "SIVR": "commodity:silver",
    # Treasury bills (and floating-rate Treasuries that reset weekly).
    "SGOV": TREASURY_BILLS,
    "BIL": TREASURY_BILLS,
    "BILS": TREASURY_BILLS,
    "SHV": TREASURY_BILLS,
    "TBIL": TREASURY_BILLS,
    "XBIL": TREASURY_BILLS,
    "GBIL": TREASURY_BILLS,
    "CLIP": TREASURY_BILLS,
    "USFR": TREASURY_BILLS,
    "TFLO": TREASURY_BILLS,
    # Spot bitcoin and ether trusts.
    "IBIT": CRYPTO,
    "FBTC": CRYPTO,
    "GBTC": CRYPTO,
    "BITB": CRYPTO,
    "ARKB": CRYPTO,
    "ETHA": CRYPTO,
    "ETHE": CRYPTO,
}


def is_valid_asset_class(value: str) -> bool:
    """True for a value of the app's vocabulary (see the module docstring)."""
    return value in BASE_ASSET_CLASSES or bool(_COMMODITY_RE.match(value))


def normalize_asset_class(value: str) -> str:
    """Lower-case and validate a user-supplied asset class; raise ``ValueError``
    for anything outside the vocabulary."""
    cleaned = value.strip().lower().replace(" ", "_")
    if not is_valid_asset_class(cleaned):
        allowed = ", ".join(sorted(BASE_ASSET_CLASSES)) + ", commodity:<kind>"
        raise ValueError(f"Unknown asset class {value!r}; expected one of: {allowed}")
    return cleaned


# -- provider wording -------------------------------------------------------

_TBILL_NAME = re.compile(
    r"t-?bills?\b|treasury\s+bills?|\b[01]\s*-\s*[13]\s*month|\b0\s*-\s*1\s*month"
    r"|floating\s+rate\s+treasury|treasury\s+floating",
    re.IGNORECASE,
)
_CRYPTO_NAME = re.compile(r"\bbitcoin\b|\bether(eum)?\b|\bcrypto|\bsolana\b", re.IGNORECASE)
_COMMODITY_KINDS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bgold\b", re.IGNORECASE), "gold"),
    (re.compile(r"\bsilver\b", re.IGNORECASE), "silver"),
    (re.compile(r"\bplatinum\b", re.IGNORECASE), "platinum"),
    (re.compile(r"\bpalladium\b", re.IGNORECASE), "palladium"),
    (re.compile(r"\bcopper\b", re.IGNORECASE), "copper"),
    (re.compile(r"\bnatural\s+gas\b", re.IGNORECASE), "natural_gas"),
    (re.compile(r"\b(crude|oil|brent|wti)\b", re.IGNORECASE), "oil"),
    (re.compile(r"\b(agricultur\w*|grains?|wheat|corn|soybeans?)\b", re.IGNORECASE), "agriculture"),
)
_BOND_CATEGORY = re.compile(
    r"bond|treasury|government|muni|corporate|high\s+yield|inflation|bank\s+loan|mortgage"
    r"|securitized|credit|fixed\s+income|ultrashort|debt",
    re.IGNORECASE,
)
_ALLOCATION_CATEGORY = re.compile(
    r"allocation|target[\s-]+date|multi[\s-]*asset|tactical|retirement\s+income",
    re.IGNORECASE,
)
_ALTERNATIVE_CATEGORY = re.compile(
    r"systematic\s+trend|macro\s+trading|multistrategy|event\s+driven|relative\s+value"
    r"|market\s+neutral|trading--miscellaneous|managed\s+futures",
    re.IGNORECASE,
)


def _commodity_kind(text: str) -> str:
    for pattern, kind in _COMMODITY_KINDS:
        if pattern.search(text):
            return kind
    return "broad"


def _dominant(asset_mix: Mapping[str, float | None] | None) -> str | None:
    """Asset class from a Yahoo-style mix (``stockPosition`` etc.), or ``None``."""
    if not asset_mix:
        return None

    def share(key: str) -> float:
        # Missing, NaN or non-numeric shares count as 0 (NaN would win max()).
        try:
            value = float(asset_mix.get(key) or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return value if math.isfinite(value) else 0.0

    shares = {
        EQUITY: share("stockPosition") + share("preferredPosition") + share("convertiblePosition"),
        BOND: share("bondPosition"),
        CASH: share("cashPosition"),
        OTHER: share("otherPosition"),
    }
    total = sum(v for v in shares.values() if v > 0)
    if total <= 0:
        return None
    best, share = max(shares.items(), key=lambda kv: kv[1])
    if share >= DOMINANT_SHARE:
        return best
    return MULTI_ASSET


def classify(
    quote_type: str | None,
    *,
    name: str | None = None,
    category: str | None = None,
    sector: str | None = None,
    industry: str | None = None,
    fund_asset_mix: Mapping[str, float | None] | None = None,
) -> str:
    """Asset class from provider wording.

    ``quote_type`` is Yahoo's ``quoteType`` (``EQUITY``, ``ETF``,
    ``MUTUALFUND``, ``CRYPTOCURRENCY``, ...). For funds, ``category`` is the
    Morningstar-style category, ``name`` the fund name and ``fund_asset_mix``
    Yahoo's ``funds_data.asset_classes`` fractions. Returns ``other`` when
    nothing points anywhere; it never guesses ``equity`` for an unknown type.
    """
    qt = (quote_type or "").upper()
    if qt == "CRYPTOCURRENCY":
        return CRYPTO
    if qt in {"CURRENCY", "MONEYMARKET"}:
        return CASH
    if qt == "EQUITY":
        if (industry or "").upper().startswith("REIT"):
            return REAL_ESTATE
        return EQUITY
    if qt not in {"ETF", "MUTUALFUND", ""}:
        # INDEX, FUTURE, OPTION and anything new: not a holding class by itself.
        return OTHER
    if qt == "" and not (category or fund_asset_mix):
        return OTHER
    return _classify_fund(name or "", category or "", fund_asset_mix)


def _classify_fund(name: str, category: str, mix: Mapping[str, float | None] | None) -> str:
    text = f"{name} {category}"
    cat = category.lower()
    dominant = _dominant(mix)

    # A crypto word in the name alone is not enough: "Bitcoin Miners" funds hold
    # stocks. It counts only for funds without an equity-style category.
    if "digital asset" in cat or (
        _CRYPTO_NAME.search(name)
        and (not category or "commodit" in cat or cat.startswith("trading--"))
        and dominant in (None, OTHER, CASH)
    ):
        return CRYPTO
    if "commodit" in cat or (not category and dominant == OTHER and _commodity_hint(name)):
        return COMMODITY_PREFIX + _commodity_kind(text)
    # Cash-like Treasury funds first: Yahoo files them as "Ultrashort Bond" and
    # reports their T-bills as cash.
    if _TBILL_NAME.search(name) and (
        not category or "ultrashort" in cat or "money market" in cat or "government" in cat
    ):
        return TREASURY_BILLS
    if "money market" in cat:
        return CASH
    if "real estate" in cat:
        return REAL_ESTATE
    if cat.startswith("trading--"):
        if "equity" in cat:
            return EQUITY
        if "debt" in cat or "bond" in cat:
            return BOND
        return OTHER
    if _ALTERNATIVE_CATEGORY.search(category):
        return OTHER
    if _ALLOCATION_CATEGORY.search(category):
        return MULTI_ASSET
    if _BOND_CATEGORY.search(category):
        return BOND
    if dominant is not None:
        return dominant
    if category:
        # Every remaining Morningstar category (Large Blend, Technology,
        # Foreign Large Value, ...) is an equity category.
        return EQUITY
    return OTHER


def _commodity_hint(name: str) -> bool:
    return any(pattern.search(name) for pattern, _ in _COMMODITY_KINDS)


# -- overrides --------------------------------------------------------------


def override_for(
    symbol: str,
    user_overrides: Mapping[str, str] | None = None,
    *,
    use_builtin: bool = True,
) -> str | None:
    """The override that applies to ``symbol`` (user first), or ``None``."""
    sym = symbol.upper()
    if user_overrides:
        for key, value in user_overrides.items():
            if key.upper() == sym:
                return normalize_asset_class(value)
    if use_builtin:
        return BUILTIN_OVERRIDES.get(sym)
    return None


def apply_overrides(
    info: SecurityInfo,
    user_overrides: Mapping[str, str] | None = None,
    *,
    use_builtin: bool = True,
) -> SecurityInfo:
    """Return ``info`` with its ``asset_class`` replaced by an override, if any.

    Raises ``ValueError`` if a user override is not in the vocabulary, so a typo
    in the settings is reported instead of silently ignored."""
    value = override_for(info.symbol, user_overrides, use_builtin=use_builtin)
    if value is None or value == info.asset_class:
        return info
    return info.model_copy(update={"asset_class": value})


def validate_overrides(user_overrides: Mapping[str, str]) -> dict[str, str]:
    """Normalise a user override table (upper-case symbols, validated classes)."""
    return {sym.strip().upper(): normalize_asset_class(v) for sym, v in user_overrides.items()}


# -- countries --------------------------------------------------------------

# Yahoo reports a domicile country by English name; the contract wants ISO
# 3166-1 alpha-2. Names that are not in this table map to ``None``.
_COUNTRY_CODES: dict[str, str] = {
    "argentina": "AR",
    "australia": "AU",
    "austria": "AT",
    "bahamas": "BS",
    "belgium": "BE",
    "bermuda": "BM",
    "brazil": "BR",
    "british virgin islands": "VG",
    "canada": "CA",
    "cayman islands": "KY",
    "chile": "CL",
    "china": "CN",
    "colombia": "CO",
    "cyprus": "CY",
    "czech republic": "CZ",
    "denmark": "DK",
    "egypt": "EG",
    "finland": "FI",
    "france": "FR",
    "germany": "DE",
    "gibraltar": "GI",
    "greece": "GR",
    "guernsey": "GG",
    "hong kong": "HK",
    "hungary": "HU",
    "iceland": "IS",
    "india": "IN",
    "indonesia": "ID",
    "ireland": "IE",
    "isle of man": "IM",
    "israel": "IL",
    "italy": "IT",
    "japan": "JP",
    "jersey": "JE",
    "kazakhstan": "KZ",
    "liechtenstein": "LI",
    "luxembourg": "LU",
    "macau": "MO",
    "malaysia": "MY",
    "malta": "MT",
    "mexico": "MX",
    "monaco": "MC",
    "netherlands": "NL",
    "new zealand": "NZ",
    "nigeria": "NG",
    "norway": "NO",
    "panama": "PA",
    "peru": "PE",
    "philippines": "PH",
    "poland": "PL",
    "portugal": "PT",
    "puerto rico": "PR",
    "qatar": "QA",
    "russia": "RU",
    "saudi arabia": "SA",
    "singapore": "SG",
    "south africa": "ZA",
    "south korea": "KR",
    "korea": "KR",
    "spain": "ES",
    "sweden": "SE",
    "switzerland": "CH",
    "taiwan": "TW",
    "thailand": "TH",
    "turkey": "TR",
    "united arab emirates": "AE",
    "united kingdom": "GB",
    "united states": "US",
    "uruguay": "UY",
    "vietnam": "VN",
}


def country_code(name: str | None) -> str | None:
    """'United States' -> 'US'. Two-letter input is returned upper-cased."""
    if not name:
        return None
    cleaned = name.strip()
    if len(cleaned) == 2 and cleaned.isalpha():
        return cleaned.upper()
    return _COUNTRY_CODES.get(cleaned.lower())
