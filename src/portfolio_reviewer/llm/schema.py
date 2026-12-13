"""Vendor-portable JSON schemas and app-side validation of model output.

Every backend is asked for one JSON object that matches a schema. The four
vendors accept different schema dialects, so the schema that is *sent* is a
portable subset generated from the pydantic output model (research
``llm-backends.md`` section 8):

1. The root is ``{"type": "object"}``.
2. Every object has ``"additionalProperties": false`` and lists every property
   in ``required`` (OpenAI strict mode rejects anything else). A field that is
   optional in the pydantic model becomes required-but-nullable.
3. Allowed keywords: ``type``, ``properties``, ``required``,
   ``additionalProperties`` (false only), ``items``, ``enum``, ``const``,
   ``anyOf``, ``$ref`` / ``$defs`` (non-recursive) and ``description``.
4. Value constraints (``minimum``, ``maxLength``, ``pattern``, ``format``,
   ``minItems`` ...) are not sent. They stay in the pydantic model and are
   enforced by :func:`validate_output`.

Shapes that cannot be expressed in the subset (free-form maps, ``Any``,
tuples, recursive models) raise :class:`SchemaError` when the schema is built,
so a non-portable output model fails in a unit test, not in a user's run.

No backend is trusted to enforce the schema: :func:`validate_output` checks
the returned object with jsonschema against the portable schema and then with
the pydantic model, which also applies the stripped constraints.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from typing import Any

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ValidationError

# Anthropic structured outputs: at most 16 union-typed parameters per request.
MAX_UNION_PARAMETERS = 16

_PRIMITIVE_TYPES = {"string", "number", "integer", "boolean", "null"}
# Keywords that carry structure and are kept (after recursive processing).
_KEPT = {"type", "properties", "required", "items", "enum", "const", "anyOf", "$ref", "description"}
# Keywords that are dropped from the vendor schema; the pydantic model keeps them.
_DROPPED = {
    "title",
    "default",
    "examples",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "discriminator",
    "readOnly",
    "writeOnly",
    "deprecated",
    "contentMediaType",
    "contentEncoding",
}
_DEFS_PREFIX = "#/$defs/"


class SchemaError(ValueError):
    """The output model cannot be expressed in the portable schema subset."""


def portable_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The vendor-portable JSON schema for ``model`` (a fresh copy per call).

    Raises :class:`SchemaError` when the model uses a shape outside the subset.
    """
    return copy.deepcopy(_portable_schema_cached(model))


@lru_cache(maxsize=256)
def _portable_schema_cached(model: type[BaseModel]) -> dict[str, Any]:
    source = model.model_json_schema(mode="validation")
    defs = source.get("$defs", {})
    _reject_recursion(defs)
    root = _resolve_root(source, defs)
    if root.get("type") != "object" or "properties" not in root:
        raise SchemaError(f"{model.__name__}: the root of an output schema must be an object")
    out = _convert(root, defs, "$")
    if defs:
        out["$defs"] = {name: _convert(sub, defs, f"$defs.{name}") for name, sub in defs.items()}
    unions = _count_unions(out)
    if unions > MAX_UNION_PARAMETERS:
        raise SchemaError(
            f"{model.__name__}: {unions} union-typed values (optional fields count); "
            f"the Anthropic API accepts at most {MAX_UNION_PARAMETERS}"
        )
    return out


def _resolve_root(source: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    root = {k: v for k, v in source.items() if k != "$defs"}
    ref = root.get("$ref")
    if isinstance(ref, str) and ref.startswith(_DEFS_PREFIX):
        root = dict(defs[ref[len(_DEFS_PREFIX) :]])
    return root


def _refs_in(node: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith(_DEFS_PREFIX):
            found.add(ref[len(_DEFS_PREFIX) :])
        for value in node.values():
            found |= _refs_in(value)
    elif isinstance(node, list):
        for value in node:
            found |= _refs_in(value)
    return found


def _reject_recursion(defs: dict[str, Any]) -> None:
    graph = {name: _refs_in(sub) for name, sub in defs.items()}
    visiting: set[str] = set()
    done: set[str] = set()

    def visit(name: str, path: list[str]) -> None:
        if name in done:
            return
        if name in visiting:
            cycle = " -> ".join([*path, name])
            raise SchemaError(f"recursive models are not portable: {cycle}")
        visiting.add(name)
        for child in sorted(graph.get(name, ())):
            visit(child, [*path, name])
        visiting.discard(name)
        done.add(name)

    for name in sorted(graph):
        visit(name, [])


def _accepts_null(node: dict[str, Any], defs: dict[str, Any]) -> bool:
    typ = node.get("type")
    if typ == "null" or (isinstance(typ, list) and "null" in typ):
        return True
    if "const" in node and node["const"] is None:
        return True
    if "enum" in node and None in node["enum"]:
        return True
    for branch in node.get("anyOf", []) + node.get("oneOf", []):
        if isinstance(branch, dict) and _accepts_null(branch, defs):
            return True
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith(_DEFS_PREFIX):
        target = defs.get(ref[len(_DEFS_PREFIX) :])
        return isinstance(target, dict) and _accepts_null(target, defs)
    return False


def _make_nullable(node: dict[str, Any]) -> dict[str, Any]:
    """``node`` or null, preferring the compact ``"type": [T, "null"]`` form."""
    typ = node.get("type")
    if isinstance(typ, str) and typ in _PRIMITIVE_TYPES and set(node) <= {"type", "description"}:
        return {**node, "type": [typ, "null"]}
    description = node.get("description")
    inner = {k: v for k, v in node.items() if k != "description"}
    out: dict[str, Any] = {"anyOf": [inner, {"type": "null"}]}
    if description:
        out["description"] = description
    return out


def _convert(node: Any, defs: dict[str, Any], path: str) -> dict[str, Any]:
    if not isinstance(node, dict):
        raise SchemaError(f"{path}: expected a schema object")
    if not node or set(node) <= {"title", "description", "default"}:
        raise SchemaError(f"{path}: untyped value (Any) is not portable; give it a concrete type")

    if "prefixItems" in node:
        raise SchemaError(f"{path}: tuples are not portable; use a list or an object")
    unknown = set(node) - _KEPT - _DROPPED - {"oneOf", "allOf", "additionalProperties"}
    if unknown:
        raise SchemaError(f"{path}: unsupported schema keywords {sorted(unknown)}")

    # Single-element allOf is how older pydantic attached a description to a $ref.
    if "allOf" in node:
        parts = node["allOf"]
        if len(parts) != 1:
            raise SchemaError(f"{path}: allOf with several parts is not portable")
        merged = {**{k: v for k, v in node.items() if k != "allOf"}, **parts[0]}
        return _convert(merged, defs, path)

    if "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith(_DEFS_PREFIX):
            raise SchemaError(f"{path}: only local '#/$defs/...' references are portable")
        if ref[len(_DEFS_PREFIX) :] not in defs:
            raise SchemaError(f"{path}: dangling reference {ref}")
        # OpenAI strict mode does not accept keywords next to $ref.
        return {"$ref": ref}

    out: dict[str, Any] = {}
    if node.get("description"):
        out["description"] = node["description"]

    branches = node.get("anyOf") or node.get("oneOf")
    if branches is not None:
        # oneOf (pydantic discriminated unions) is sent as anyOf: the subset has no oneOf.
        converted_branches = [_convert(b, defs, f"{path}|{i}") for i, b in enumerate(branches)]
        non_null = [b for b in converted_branches if b != {"type": "null"}]
        if len(converted_branches) == 2 and len(non_null) == 1:
            # ``X | None``: emit the compact ``"type": [T, "null"]`` form when possible.
            return _make_nullable({**non_null[0], **out})
        out["anyOf"] = converted_branches
        return out

    typ = node.get("type")
    if typ is not None:
        out["type"] = typ
    if "enum" in node:
        out["enum"] = list(node["enum"])
    if "const" in node:
        out["const"] = node["const"]

    types = set(typ) if isinstance(typ, list) else {typ}
    if "object" in types:
        if isinstance(node.get("additionalProperties"), dict) or (
            "properties" not in node and node.get("additionalProperties") is not False
        ):
            raise SchemaError(
                f"{path}: free-form maps (dict[str, ...]) are not portable; "
                "use a list of objects with explicit keys"
            )
        properties = node.get("properties", {})
        required = set(node.get("required", []))
        converted: dict[str, Any] = {}
        for name, sub in properties.items():
            prop = _convert(sub, defs, f"{path}.{name}")
            if name not in required and not _accepts_null(sub, defs):
                prop = _make_nullable(prop)
            converted[name] = prop
        out["properties"] = converted
        out["required"] = list(properties)
        out["additionalProperties"] = False
    if "array" in types:
        items = node.get("items")
        if items is None:
            raise SchemaError(f"{path}: arrays need an item type")
        out["items"] = _convert(items, defs, f"{path}[]")
    if typ is None and "enum" not in out and "const" not in out:
        raise SchemaError(f"{path}: value has no type")
    return out


def _count_unions(node: Any) -> int:
    count = 0
    if isinstance(node, dict):
        if "anyOf" in node or isinstance(node.get("type"), list):
            count += 1
        for key, value in node.items():
            if key == "$defs":
                # A definition counts once where it is defined, not per use.
                count += sum(_count_unions(v) for v in value.values())
            else:
                count += _count_unions(value)
    elif isinstance(node, list):
        count += sum(_count_unions(v) for v in node)
    return count


# -- validation ---------------------------------------------------------------


def validate_output[M: BaseModel](model: type[M], data: Any) -> M | list[str]:
    """Validate a backend's object: the instance, or a list of readable errors.

    Two passes: jsonschema against the portable schema (exactly what the vendor
    was asked for: every key present, no extra keys), then the pydantic model,
    which applies the constraints that were not sent. ``null`` for a field that
    is optional but not nullable in the model means "use the default".
    """
    if not isinstance(data, dict):
        return [f"$: expected a JSON object, got {_json_type(data)}"]
    schema = portable_schema(model)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(data), key=lambda e: [str(p) for p in e.absolute_path])
    if errors:
        return [f"{_path(e.absolute_path)}: {e.message}" for e in errors]
    source = model.model_json_schema(mode="validation")
    cleaned = _drop_defaulted_nulls(data, _resolve_root(source, source.get("$defs", {})), source)
    try:
        return model.model_validate(cleaned)
    except ValidationError as exc:
        return [f"{_path(err['loc'])}: {err['msg']}" for err in exc.errors()]


def _drop_defaulted_nulls(value: Any, node: dict[str, Any], source: dict[str, Any]) -> Any:
    """Remove ``null`` where the model has a default but does not accept null."""
    defs = source.get("$defs", {})
    node = _deref(node, defs)
    if isinstance(value, dict) and "properties" in node:
        required = set(node.get("required", []))
        out = {}
        for key, item in value.items():
            sub = node["properties"].get(key)
            if sub is None:
                out[key] = item
                continue
            if item is None and key not in required and not _accepts_null(sub, defs):
                continue
            out[key] = _drop_defaulted_nulls(item, sub, source)
        return out
    if isinstance(value, list) and isinstance(node.get("items"), dict):
        return [_drop_defaulted_nulls(v, node["items"], source) for v in value]
    if value is not None:
        branches = node.get("anyOf") or node.get("oneOf") or []
        non_null = [b for b in branches if isinstance(b, dict) and b.get("type") != "null"]
        if len(non_null) == 1:
            return _drop_defaulted_nulls(value, non_null[0], source)
        if len(non_null) > 1 and isinstance(value, dict):
            # A union of models (discriminated or not): clean the value with the
            # member it belongs to, so defaulted fields inside it accept null too.
            member = _matching_member(value, non_null, defs)
            if member is not None:
                return _drop_defaulted_nulls(value, member, source)
    return value


def _matching_member(
    value: dict[str, Any], branches: list[dict[str, Any]], defs: dict[str, Any]
) -> dict[str, Any] | None:
    """The first object branch whose keys cover ``value`` and whose constant
    fields (discriminators) agree with it."""
    for branch in branches:
        target = _deref(branch, defs)
        properties = target.get("properties")
        if not isinstance(properties, dict) or not set(value) <= set(properties):
            continue
        consistent = True
        for key, sub in properties.items():
            sub = _deref(sub, defs) if isinstance(sub, dict) else {}
            if "const" in sub and value.get(key) != sub["const"]:
                consistent = False
                break
            enum = sub.get("enum")
            if isinstance(enum, list) and len(enum) == 1 and value.get(key) != enum[0]:
                consistent = False
                break
        if consistent:
            return target
    return None


def _deref(node: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    while True:
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith(_DEFS_PREFIX):
            node = defs.get(ref[len(_DEFS_PREFIX) :], {})
            continue
        parts = node.get("allOf")
        if isinstance(parts, list) and len(parts) == 1 and isinstance(parts[0], dict):
            node = parts[0]
            continue
        return node


def _path(parts: Any) -> str:
    out = "$"
    for part in parts:
        out += f"[{part}]" if isinstance(part, int) else f".{part}"
    return out


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return type(value).__name__


def schema_text(schema: dict[str, Any]) -> str:
    """Compact, stable JSON text of a schema (for CLI flags and schema files)."""
    return json.dumps(schema, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
