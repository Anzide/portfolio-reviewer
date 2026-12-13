"""Every two-language text the code writes outside the web UI.

The tables are collected two ways: every module-level value of every module
under ``portfolio_reviewer`` (except ``web``) is searched for ``{"en", "zh"}``
dicts, and the source is parsed for ``{"en": ..., "zh": ...}`` literals inside
functions. Each entry must format in both languages with the same fields, and
the Chinese text must follow the glossary in ``docs/ARCHITECTURE.md`` and the
web catalogue (``web/locales/*.zh.json``).
"""

from __future__ import annotations

import ast
import importlib
import pkgutil
import re
import string
from collections.abc import Iterator
from pathlib import Path

import pytest

import portfolio_reviewer
from portfolio_reviewer.i18n import tr

PACKAGE_DIR = Path(portfolio_reviewer.__file__).parent
CJK = "一-鿿"


def _modules() -> list[str]:
    names = []
    for info in pkgutil.walk_packages([str(PACKAGE_DIR)], prefix="portfolio_reviewer."):
        if info.name.startswith("portfolio_reviewer.web"):
            continue
        names.append(info.name)
    return sorted(names)


def _is_text(value: object) -> bool:
    return (
        isinstance(value, dict)
        and "en" in value
        and "zh" in value
        and set(value) <= {"en", "zh"}
        and all(isinstance(v, str) for v in value.values())
    )


def _walk(value: object, path: str, seen: set[int]) -> Iterator[tuple[str, dict[str, str]]]:
    if id(value) in seen:
        return
    if _is_text(value):
        yield path, value  # type: ignore[misc]
        return
    if isinstance(value, dict):
        seen.add(id(value))
        for key, item in value.items():
            yield from _walk(item, f"{path}[{key!r}]", seen)
    elif isinstance(value, list | tuple):
        seen.add(id(value))
        for i, item in enumerate(value):
            yield from _walk(item, f"{path}[{i}]", seen)


def _runtime_texts() -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    seen: set[int] = set()
    for name in _modules():
        module = importlib.import_module(name)
        for attr, value in vars(module).items():
            if getattr(value, "__module__", name) != name and not isinstance(
                value, dict | list | tuple
            ):
                continue
            for path, text in _walk(value, f"{name}.{attr}", seen):
                found.setdefault(path, text)
    return found


def _literal(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _source_texts() -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        if "web" in path.relative_to(PACKAGE_DIR).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            keys = [_literal(k) for k in node.keys]
            if "zh" not in keys or "en" not in keys:
                continue
            pairs = dict(zip(keys, node.values, strict=True))
            en, zh = _literal(pairs["en"]), _literal(pairs["zh"])
            if en is None or zh is None:
                continue  # built from names; covered by the runtime walk
            rel = path.relative_to(PACKAGE_DIR)
            found[f"{rel}:{node.lineno}"] = {"en": en, "zh": zh}
    return found


TEXTS = {**_source_texts(), **_runtime_texts()}


def _fields(template: str) -> set[str]:
    out = set()
    for _, field, _, _ in string.Formatter().parse(template):
        if field is not None:
            out.add(re.split(r"[.\[]", field, maxsplit=1)[0])
    return out


# Fields that exist in one language only, by design: the caller passes both.
LANGUAGE_SPECIFIC_FIELDS: dict[str, tuple[set[str], set[str]]] = {
    # English spells the month name, Chinese writes the month number.
    "{month_name} {year}": ({"month_name"}, {"month"}),
    # Chinese repeats the count of positions in the sentence.
    "These positions have no thesis on record: {symbols} ({pct} of the account together).": (
        set(),
        {"n"},
    ),
}


class _Dummy:
    """Stands in for any format argument, with any format spec."""

    def __format__(self, spec: str) -> str:
        return "7"

    def __getattr__(self, name: str) -> _Dummy:
        return self

    def __getitem__(self, key: object) -> _Dummy:
        return self


def test_tables_were_found():
    # Guards the collector itself: a refactor that hides the tables must not
    # silently turn every check below into a no-op.
    assert len(TEXTS) > 1500
    assert any(p.startswith("portfolio_reviewer.engine.MESSAGES") for p in TEXTS)
    assert any(p.startswith("portfolio_reviewer.brokers.ibkr_flex") for p in TEXTS)


@pytest.mark.parametrize("path", sorted(TEXTS))
def test_message_formats_in_both_languages(path):
    text = TEXTS[path]
    assert text["en"].strip() or text["en"] in {", ", "; "}, path
    assert text["zh"].strip(), path
    en_fields, zh_fields = _fields(text["en"]), _fields(text["zh"])
    en_only, zh_only = LANGUAGE_SPECIFIC_FIELDS.get(text["en"], (set(), set()))
    assert en_fields - en_only == zh_fields - zh_only, (
        f"{path}: en {sorted(en_fields)} zh {sorted(zh_fields)}"
    )
    params = {name: _Dummy() for name in en_fields | zh_fields}
    for lang in ("en", "zh"):
        rendered = tr(text, lang, **params) if params else tr(text, lang)
        assert "{" not in rendered and "}" not in rendered, (path, lang, rendered)


# -- glossary and register -----------------------------------------------------------

# (pattern in a Chinese string, what to write instead)
BANNED: list[tuple[str, str]] = [
    ("您", "你"),
    ("论点", "投资逻辑"),
    ("仓位", "权重 (for a weight) or 持仓 / 头寸 (for a position)"),
    ("净清算值", "净清算价值"),
    ("资产净值占", "净清算价值"),
    ("LLM 后端", "模型后端"),
    ("本次运行", "本次复盘"),
    ("上次运行", "上次复盘"),
    ("每次运行", "每次复盘"),
    ("条发现", "条提醒"),
    ("的发现", "的提醒"),
    ("评分发现", "评分提醒"),
    ("审稿", "复核"),
    ("证据", "依据"),
    ("成立", "应验 (an outcome) or 有效 (a thesis)"),
    ("剩余流动性", "超额流动性"),
    ("保证金余量", "保证金缓冲"),
    ("一致模式", "联动模式"),
    ("一致情景", "联动情景"),
    ("孤立模式", "单独模式"),
    ("回放", "重演"),
    ("严重度", "严重程度"),
    ("对冲建议", "对冲方案"),
    ("API 密钥", "API key"),
    ("程序", "本应用 (the app)"),
    ("内务", "账户事务"),
    ("场景", "情景"),
    ("暴露", "敞口"),
    ("代理", "替代序列 (a stand-in series)"),
    ("估计）", "估算 (the data flag)"),
    ("标为估计", "标为估算"),
    ("名义值", "名义金额"),
    ("query id", "Query ID"),
]
# Words that are fine in these exact phrases.
ALLOWED = ("IBKR 的资产净值", "代理、VPN", "关闭代理", "运行其他程序", "自动化程序")

ASCII_PUNCT_NEXT_TO_CJK = re.compile(rf"[{CJK}][,;:!?()]|[,;:!?()][{CJK}]|[{CJK}]\. |[{CJK}]\.$")
LATIN_GLUED_TO_CJK = re.compile(rf"[{CJK}][A-Za-z0-9%$]|[A-Za-z0-9%][{CJK}]")
SPACE_BETWEEN_CJK = re.compile(rf"[{CJK}，。：；、（）] +[{CJK}，。：；、（）]")


def _zh_items() -> list[tuple[str, str]]:
    return [(path, text["zh"]) for path, text in sorted(TEXTS.items())]


@pytest.mark.parametrize(("word", "instead"), BANNED)
def test_chinese_follows_the_glossary(word, instead):
    bad = []
    for path, zh in _zh_items():
        cleaned = zh
        for phrase in ALLOWED:
            cleaned = cleaned.replace(phrase, "")
        if word in cleaned:
            bad.append(f"{path}: {zh}")
    assert not bad, f"use {instead} instead of {word}:\n" + "\n".join(bad)


def test_chinese_uses_full_width_punctuation():
    bad = [f"{path}: {zh}" for path, zh in _zh_items() if ASCII_PUNCT_NEXT_TO_CJK.search(zh)]
    assert not bad, "\n".join(bad)


def test_latin_words_and_numbers_are_spaced_from_chinese():
    bad = []
    for path, zh in _zh_items():
        # Placeholders are filled with either Chinese or Latin text, so the
        # template decides their spacing; only literal text is checked here.
        literal = re.sub(r"\{[^}]*\}", " ", zh)
        if LATIN_GLUED_TO_CJK.search(literal) or SPACE_BETWEEN_CJK.search(zh):
            bad.append(f"{path}: {zh}")
    assert not bad, "\n".join(bad)


def test_join_sentences_uses_no_half_width_space_after_chinese_punctuation():
    from portfolio_reviewer.i18n import join_sentences

    assert join_sentences(["A is up.", "", "B is down."], "en") == "A is up. B is down."
    assert join_sentences(["甲上涨。", "乙下跌。"], "zh") == "甲上涨。乙下跌。"
    # A part that ends in Latin text keeps a space before the next one.
    assert join_sentences(["第一个：2026-01-05 NVDA 8-K", "另有 2 个。"], "zh") == (
        "第一个：2026-01-05 NVDA 8-K 另有 2 个。"
    )
