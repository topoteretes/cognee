"""What a pgvector row keeps of an index row's payload, and how it is read back.

An index row (``IndexSchema``, written by ``index_data_points``) carries about twenty
fields, and most of them hold their default on almost every row: ``version``,
``metadata``, the five ``source_*`` stamps, the weights, the evidence fields of
non-chunk rows. Stored as they are they take several times the room of the row's text.

So a row keeps only the fields whose value differs from ``IndexSchema``'s default, plus
``id``, ``text`` and ``type``, and every read fills the defaults back in. ``type`` stays
because it is what marks the payload as an index row: a payload of any other shape (a
raw vector point, a session row) is stored and read as it is. The two write times have no
constant default (each write stamps its own), so they are kept like any other value.

A row written before this keeps every field; reading it back gives the same payload.
"""

import copy
import json
from functools import cache
from typing import Any

from pydantic import BaseModel

# Kept on every compact row: the row's identity, its content, and the marker of its shape.
_ALWAYS_KEPT = ("id", "text", "type")


def _same(first: Any, second: Any) -> bool:
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


@cache
def _defaults(schema: type[BaseModel]) -> tuple[str, dict]:
    """The type name an index row of ``schema`` carries, and its constant field defaults
    in stored (JSON) form."""
    defaults = {
        name: field.default
        for name, field in schema.model_fields.items()
        if not field.is_required()
        and field.default_factory is None
        and name not in _ALWAYS_KEPT
    }
    return schema.__name__, json.loads(json.dumps(defaults))


def compact_payload(payload: dict | None, schema: type[BaseModel]) -> dict | None:
    """The part of ``payload`` a row keeps; a payload that is not an index row of ``schema``
    is returned as it is."""
    type_name, defaults = _defaults(schema)
    if not payload or payload.get("type") != type_name:
        return payload
    return {
        key: value
        for key, value in payload.items()
        if key in _ALWAYS_KEPT or not (key in defaults and _same(value, defaults[key]))
    }


def rebuild_payload(payload: dict | None, schema: type[BaseModel]) -> dict | None:
    """The payload a row of ``schema`` was written with, its defaults filled back in; a
    payload that is not an index row of ``schema`` is returned as it is."""
    type_name, defaults = _defaults(schema)
    if not payload or payload.get("type") != type_name:
        return payload
    return {**copy.deepcopy(defaults), **payload}
