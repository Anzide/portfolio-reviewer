from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Annotated, Any, Literal

import pytest
from pydantic import Field

from portfolio_reviewer.llm.schema import (
    MAX_UNION_PARAMETERS,
    SchemaError,
    portable_schema,
    schema_text,
    validate_output,
)
from portfolio_reviewer.models import Model

# -- synthetic output models ----------------------------------------------------


class Level(StrEnum):
    LOW = "low"
    HIGH = "high"


class Evidence(Model):
    kind: Literal["fact", "document"]
    ref: str = Field(min_length=1, description="Dotted path into the facts JSON")


class Report(Model):
    title: str = Field(max_length=20)
    level: Level = Level.LOW
    score: float = Field(ge=0, le=1)
    count: int = 3
    note: str | None = None
    due: date | None = None
    tags: list[str] = Field(default_factory=list, max_length=3)
    evidence: list[Evidence] = Field(min_length=1)


class Cat(Model):
    pet: Literal["cat"]
    lives: int


class Dog(Model):
    pet: Literal["dog"]
    good: bool


class WithUnion(Model):
    animal: Annotated[Cat | Dog, Field(discriminator="pet")]


class Node(Model):
    name: str
    children: list[Node] = Field(default_factory=list)


class WithMap(Model):
    weights: dict[str, float]


class WithAny(Model):
    payload: Any


class WithTuple(Model):
    pair: tuple[int, int]


def _too_many_unions() -> type[Model]:
    fields = {f"f{i}": (str | None, None) for i in range(MAX_UNION_PARAMETERS + 1)}
    from pydantic import create_model

    return create_model("TooMany", __base__=Model, **fields)  # type: ignore[call-overload]


# -- an independent checker for OpenAI strict-mode rules (research 3.3) ----------


def strict_violations(schema: dict[str, Any]) -> list[str]:
    """OpenAI strict mode: every object needs additionalProperties: false and a
    required list naming every key. Messages mimic the API's ``In context=(...)``."""
    problems: list[str] = []

    def walk(node: Any, ctx: tuple[str, ...]) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                if node.get("additionalProperties") is not False:
                    problems.append(f"In context={ctx}, additionalProperties must be false")
                missing = set(node.get("properties", {})) - set(node.get("required", []))
                if missing:
                    problems.append(f"In context={ctx}, required is missing {sorted(missing)}")
            for key, value in node.items():
                walk(value, (*ctx, key))
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, (*ctx, str(i)))

    walk(schema, ())
    return problems


def keywords(node: Any) -> set[str]:
    """Every schema keyword used anywhere (property names excluded)."""
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            found.add(key)
            if key in ("properties", "$defs"):
                for sub in value.values():
                    found |= keywords(sub)
            else:
                found |= keywords(value)
    elif isinstance(node, list):
        for value in node:
            found |= keywords(value)
    return found


# -- portable_schema ------------------------------------------------------------


def test_root_is_object_and_every_object_is_strict():
    schema = portable_schema(Report)
    assert schema["type"] == "object"
    assert strict_violations(schema) == []
    assert schema["required"] == [
        "title",
        "level",
        "score",
        "count",
        "note",
        "due",
        "tags",
        "evidence",
    ]
    assert schema["$defs"]["Evidence"]["required"] == ["kind", "ref"]
    assert schema["$defs"]["Evidence"]["additionalProperties"] is False


def test_checker_catches_what_openai_rejects():
    # The oracle itself: the two schemas Codex rejected live (research 3.3).
    loose = {"type": "object", "properties": {"ticker": {"type": "string"}}}
    partial = {
        "type": "object",
        "properties": {"ticker": {"type": "string"}, "ok": {"type": "boolean"}},
        "required": ["ticker"],
        "additionalProperties": False,
    }
    assert strict_violations(loose) == [
        "In context=(), additionalProperties must be false",
        "In context=(), required is missing ['ticker']",
    ]
    assert strict_violations(partial) == ["In context=(), required is missing ['ok']"]


def test_optional_fields_become_required_and_nullable():
    props = portable_schema(Report)["properties"]
    assert props["note"] == {"type": ["string", "null"]}
    assert props["count"] == {"type": ["integer", "null"]}  # default 3, not nullable in the model
    assert props["level"] == {"anyOf": [{"$ref": "#/$defs/Level"}, {"type": "null"}]}
    assert props["title"] == {"type": "string"}  # required stays non-nullable
    assert props["tags"] == {
        "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]
    }


def test_value_constraints_are_stripped_and_descriptions_kept():
    schema = portable_schema(Report)
    used = keywords(schema)
    for word in ("maxLength", "minLength", "minimum", "maximum", "format", "minItems", "maxItems"):
        assert word not in used
    assert "title" not in keywords({k: v for k, v in schema.items() if k != "properties"})
    assert schema["properties"]["due"] == {"type": ["string", "null"]}  # date: format dropped
    assert schema["$defs"]["Evidence"]["properties"]["ref"] == {
        "description": "Dotted path into the facts JSON",
        "type": "string",
    }
    assert schema["$defs"]["Level"] == {"type": "string", "enum": ["low", "high"]}


def test_ref_has_no_siblings():
    schema = portable_schema(Report)
    assert schema["properties"]["evidence"] == {
        "type": "array",
        "items": {"$ref": "#/$defs/Evidence"},
    }


def test_discriminated_union_is_sent_as_anyof():
    schema = portable_schema(WithUnion)
    assert schema["properties"]["animal"] == {
        "anyOf": [{"$ref": "#/$defs/Cat"}, {"$ref": "#/$defs/Dog"}]
    }
    assert "oneOf" not in keywords(schema) and "discriminator" not in keywords(schema)
    assert strict_violations(schema) == []


@pytest.mark.parametrize(
    ("model", "fragment"),
    [
        (Node, "recursive"),
        (WithMap, "free-form maps"),
        (WithAny, "Any"),
        (WithTuple, "tuples"),
    ],
)
def test_non_portable_shapes_are_rejected(model, fragment):
    with pytest.raises(SchemaError, match=fragment):
        portable_schema(model)


def test_union_limit_is_enforced():
    with pytest.raises(SchemaError, match="at most 16"):
        portable_schema(_too_many_unions())


def test_returns_a_fresh_copy():
    first = portable_schema(Report)
    first["properties"].clear()
    assert portable_schema(Report)["properties"]


def test_schema_text_is_compact_and_stable():
    assert schema_text({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'


# -- validate_output -------------------------------------------------------------


def good() -> dict[str, Any]:
    return {
        "title": "Concentration",
        "level": "high",
        "score": 0.4,
        "count": 2,
        "note": None,
        "due": "2027-01-15",
        "tags": ["semis"],
        "evidence": [{"kind": "fact", "ref": "exposure.top[0]"}],
    }


def test_valid_object_becomes_the_model():
    out = validate_output(Report, good())
    assert isinstance(out, Report)
    assert out.level is Level.HIGH and out.due == date(2027, 1, 15)
    assert out.evidence[0].ref == "exposure.top[0]"


def test_null_for_a_defaulted_field_means_the_default():
    data = {**good(), "count": None, "level": None, "tags": None}
    out = validate_output(Report, data)
    assert isinstance(out, Report)
    assert (out.count, out.level, out.tags) == (3, Level.LOW, [])


def test_missing_and_extra_keys_are_errors():
    data = good()
    del data["note"]
    data["confidence"] = 0.9
    errors = validate_output(Report, data)
    assert sorted(errors) == [
        "$: 'note' is a required property",
        "$: Additional properties are not allowed ('confidence' was unexpected)",
    ]


def test_type_errors_carry_the_path():
    data = good()
    data["evidence"] = [{"kind": "rumour", "ref": "x"}]
    errors = validate_output(Report, data)
    assert len(errors) == 1
    assert errors[0].startswith("$.evidence[0].kind: 'rumour' is not one of")


def test_stripped_constraints_are_enforced_by_pydantic():
    data = {**good(), "title": "x" * 21, "score": 1.5, "evidence": []}
    errors = validate_output(Report, data)
    assert errors == [
        "$.title: String should have at most 20 characters",
        "$.score: Input should be less than or equal to 1",
        "$.evidence: List should have at least 1 item after validation, not 0",
    ]


class Buy(Model):
    action: Literal["buy"]
    qty: int = 1


class Sell(Model):
    action: Literal["sell"]
    reason: str = "none given"


class Orders(Model):
    orders: list[Annotated[Buy | Sell, Field(discriminator="action")]]
    first: Buy | Sell | None = None


def test_null_for_a_defaulted_field_inside_a_union_member_means_the_default():
    # The vendor schema makes qty and reason nullable, so null is a schema-valid
    # answer; it must not come back as a validation error.
    schema = portable_schema(Orders)
    assert schema["$defs"]["Buy"]["properties"]["qty"] == {"type": ["integer", "null"]}
    data = {
        "orders": [{"action": "buy", "qty": None}, {"action": "sell", "reason": None}],
        "first": {"action": "sell", "reason": None},
    }
    out = validate_output(Orders, data)
    assert isinstance(out, Orders), out
    assert out.orders == [Buy(action="buy", qty=1), Sell(action="sell", reason="none given")]
    assert out.first == Sell(action="sell", reason="none given")


def test_non_object_answer_is_an_error():
    assert validate_output(Report, ["a"]) == ["$: expected a JSON object, got array"]
    assert validate_output(Report, None) == ["$: expected a JSON object, got null"]
