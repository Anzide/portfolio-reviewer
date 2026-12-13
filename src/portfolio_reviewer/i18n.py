"""Two-language text for anything the code itself writes for the user.

Rule-based modules (housekeeping checks, scoring details, hedge tables) keep
their own message table next to the logic that uses it::

    MESSAGES: dict[str, Text] = {
        "idle_cash.title": {"en": "{pct} of the account is idle cash",
                            "zh": "账户有 {pct} 是闲置现金"},
    }
    title = tr(MESSAGES["idle_cash.title"], lang, pct=fmt_pct(0.18))

LLM agents are simply told which language to answer in. The web UI has its own
catalogue under ``web/locales``.
"""

from __future__ import annotations

from typing import Literal

Lang = Literal["en", "zh"]
Text = dict[str, str]  # language code -> template with ``str.format`` fields
DEFAULT_LANG: Lang = "en"


def tr(text: Text, lang: str = DEFAULT_LANG, /, **params: object) -> str:
    """Render ``text`` in ``lang``, falling back to English when a translation is
    missing. A missing format field raises ``KeyError``: a half-filled sentence
    must never reach the user."""
    template = text.get(lang) or text[DEFAULT_LANG]
    return template.format(**params) if params else template


# Short names of the agent roles, for messages that name one (the web UI has the
# same names in ``web/locales/activity.*.json``). Written to fit "the {name} agent".
AGENT_LABELS: dict[str, Text] = {
    "events": {"en": "events", "zh": "事件"},
    "portfolio_risk": {"en": "portfolio risk", "zh": "组合风险"},
    "holding_risk": {"en": "holding risk", "zh": "个股风险"},
    "thesis": {"en": "thesis", "zh": "投资逻辑"},
    "hedge": {"en": "hedge", "zh": "对冲"},
    "critic": {"en": "critic", "zh": "复核"},
    "editor": {"en": "editor", "zh": "汇总"},
}


def agent_label(name: str, lang: str = DEFAULT_LANG) -> str:
    """The user-facing name of an agent role; an unknown name is shown as is."""
    text = AGENT_LABELS.get(name)
    return tr(text, lang) if text else name


_ZH_SENTENCE_END = tuple("。！？；：）」”")


def join_sentences(parts: list[str], lang: str = DEFAULT_LANG) -> str:
    """Join sentences into one paragraph: with spaces in English; in Chinese
    directly after full-width punctuation, so no half-width space follows a 。."""
    parts = [p.strip() for p in parts if p and p.strip()]
    if lang != "zh":
        return " ".join(parts)
    out = ""
    for part in parts:
        if out and not out.endswith(_ZH_SENTENCE_END):
            out += " "
        out += part
    return out


def fmt_pct(value: float, digits: int = 1) -> str:
    """0.1834 -> '18.3%'."""
    return f"{value * 100:.{digits}f}%"


def fmt_money(value: float, currency: str = "USD", digits: int = 0) -> str:
    """-1234.5 -> '-$1,235' for USD, '-1,235 EUR' otherwise."""
    sign = "-" if value < 0 else ""
    body = f"{abs(value):,.{digits}f}"
    return f"{sign}${body}" if currency.upper() == "USD" else f"{sign}{body} {currency.upper()}"


def fmt_num(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}"
