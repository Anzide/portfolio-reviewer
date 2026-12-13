"""The web UI's text catalogue.

Every visible string of the web UI lives in ``web/locales/<area>.<lang>.json``:
``common`` holds words shared by every page (severity names, data flags,
buttons), ``shell`` the layout, setup, settings and job pages, and each page
module adds its own area (``portfolio``, ``activity``, ...).

File format. A JSON object, nested for readability; nesting is flattened into
dotted keys. Every key of an area starts with the area name, so areas cannot
collide::

    {"shell": {"nav": {"review": "Review"}}}   ->   shell.nav.review

Values are ``str.format`` templates: ``"{count} positions"``. A literal brace
is written ``{{`` / ``}}``. When ``count`` is 1 and the key ``<key>_one``
exists, that singular form is used (``"{count} position"``); Chinese has no
plural, so its ``_one`` entries repeat the general text.

Both languages of an area must define exactly the same keys
(``Catalog.mismatches`` reports differences; a test asserts there are none).
A key that is missing in the requested language falls back to English; a key
that is missing everywhere raises ``KeyError``, so a missing string fails a
test instead of showing a placeholder to the user.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

LOCALES_DIR = Path(__file__).parent / "locales"
LANGS: tuple[str, ...] = ("en", "zh")
DEFAULT_LANG = "en"

_FILE_RE = re.compile(r"^(?P<area>[a-z][a-z0-9_]*)\.(?P<lang>[a-z]{2})\.json$")

Translator = Callable[..., str]


class CatalogError(ValueError):
    """A locale file is malformed (bad JSON, wrong key prefix, non-string value)."""


def _flatten(prefix: str, node: Any, out: dict[str, str], source: Path) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if not isinstance(key, str) or not key or "." in key:
                raise CatalogError(f"{source.name}: bad key {key!r} under {prefix!r}")
            _flatten(f"{prefix}.{key}" if prefix else key, value, out, source)
    elif isinstance(node, str):
        out[prefix] = node
    else:
        raise CatalogError(f"{source.name}: value of {prefix!r} must be a string")


class Catalog:
    """All locale files of one directory, merged per language."""

    def __init__(self, directory: Path = LOCALES_DIR):
        self.directory = directory
        self._messages: dict[str, dict[str, str]] = {}
        self._areas: dict[str, dict[str, set[str]]] = {}
        self.reload()

    def reload(self) -> None:
        messages: dict[str, dict[str, str]] = {lang: {} for lang in LANGS}
        areas: dict[str, dict[str, set[str]]] = {}
        for path in sorted(self.directory.glob("*.json")):
            match = _FILE_RE.match(path.name)
            if not match:
                raise CatalogError(f"{path.name}: expected <area>.<lang>.json")
            area, lang = match["area"], match["lang"]
            if lang not in LANGS:
                raise CatalogError(f"{path.name}: unsupported language {lang!r}")
            try:
                data = json.loads(path.read_text("utf-8"))
            except json.JSONDecodeError as exc:
                raise CatalogError(f"{path.name}: {exc}") from exc
            flat: dict[str, str] = {}
            _flatten("", data, flat, path)
            for key in flat:
                if not key.startswith(f"{area}."):
                    raise CatalogError(f"{path.name}: key {key!r} must start with '{area}.'")
            messages[lang].update(flat)
            areas.setdefault(area, {})[lang] = set(flat)
        self._messages = messages
        self._areas = areas

    # -- lookups -------------------------------------------------------------

    def has(self, key: str, lang: str = DEFAULT_LANG) -> bool:
        return key in self._messages.get(lang, {}) or key in self._messages[DEFAULT_LANG]

    def t(self, lang: str, key: str, /, **params: object) -> str:
        """The text for ``key`` in ``lang`` with ``params`` filled in."""
        if params.get("count") == 1 and self.has(key + "_one", lang):
            key = key + "_one"
        template = self._messages.get(lang, {}).get(key)
        if template is None:
            template = self._messages[DEFAULT_LANG].get(key)
        if template is None:
            raise KeyError(f"missing catalogue key {key!r}")
        return template.format(**params) if params else template

    def translator(self, lang: str) -> Translator:
        """``t(key, **params)`` bound to ``lang``, as templates use it. ``t.has(key)``
        tells whether a key exists, for optional captions."""
        lang = lang if lang in LANGS else DEFAULT_LANG

        def t(key: str, /, **params: object) -> str:
            return self.t(lang, key, **params)

        t.has = lambda key: self.has(key, lang)  # type: ignore[attr-defined]
        t.lang = lang  # type: ignore[attr-defined]
        return t

    # -- consistency ---------------------------------------------------------

    def areas(self) -> dict[str, dict[str, set[str]]]:
        """area -> language -> keys, for every file found."""
        return {area: {lang: set(keys) for lang, keys in by_lang.items()}
                for area, by_lang in self._areas.items()}  # fmt: skip

    def mismatches(self) -> dict[str, dict[str, list[str]]]:
        """Per area, the keys each language lacks compared with the union of
        all languages. Empty when the catalogue is consistent. An area whose
        file is missing for one language lists every key under that language."""
        out: dict[str, dict[str, list[str]]] = {}
        for area, by_lang in self._areas.items():
            union = set().union(*by_lang.values())
            missing = {
                lang: sorted(union - by_lang.get(lang, set()))
                for lang in LANGS
                if union - by_lang.get(lang, set())
            }
            if missing:
                out[area] = missing
        return out
