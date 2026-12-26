"""RFC 8785 JSON Canonicalization Scheme (JCS).

One byte form for a JSON value, so two systems hash the same bytes: object
keys sorted by UTF-16 code units, no whitespace, strings and numbers written
as ECMAScript's ``JSON.stringify`` writes them.

``cognee.modules.provenance.integrity`` has its own canonical form
(``sort_keys`` with ASCII escaping and ``default=str``); its output is already
stored in ledger checksums and is not RFC 8785, so it cannot serve hashes that
other implementations must reproduce.
"""

import json
import math
from decimal import Decimal
from typing import Any

# Integers beyond this magnitude are not exact IEEE 754 doubles, so another
# JSON parser may read back a different number (RFC 8785 section 3.2.2.3).
MAX_SAFE_INTEGER = 2**53


def unsafe_integers_as_strings(value: Any) -> Any:
    """``value`` with every integer beyond ``MAX_SAFE_INTEGER`` written as its decimal string.

    For JSON a writer builds itself; a value someone else canonicalized must
    not be rewritten, since that changes what its checksum covers.
    """
    if isinstance(value, dict):
        return {key: unsafe_integers_as_strings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [unsafe_integers_as_strings(item) for item in value]
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > MAX_SAFE_INTEGER:
        return str(value)
    return value


def format_number(value: float) -> str:
    """Write a number as ECMAScript ``Number.prototype.toString`` does.

    Raises ``ValueError`` for NaN, infinities and integers past 2**53.
    """
    if isinstance(value, bool):
        raise TypeError("A boolean is not a JSON number.")
    if isinstance(value, int):
        if abs(value) > MAX_SAFE_INTEGER:
            raise ValueError(f"Integer {value} is not exactly representable as an IEEE 754 double.")
        return str(value)
    if math.isnan(value) or math.isinf(value):
        raise ValueError("NaN and infinities are not valid JSON numbers.")
    if value == 0:
        return "0"

    # repr() gives the shortest digits that round-trip, as ECMAScript requires;
    # only the placement of the decimal point and exponent differs.
    sign, digit_tuple, exponent = Decimal(repr(value)).as_tuple()
    digits = "".join(str(digit) for digit in digit_tuple).rstrip("0")
    # NaN and infinities were refused above, so the exponent is a number, not 'n'/'N'/'F'.
    exponent = int(exponent) + len(digit_tuple) - len(digits)
    digit_count = len(digits)
    point = digit_count + exponent  # digits before the decimal point

    if digit_count <= point <= 21:
        text = digits + "0" * (point - digit_count)
    elif 0 < point <= 21:
        text = f"{digits[:point]}.{digits[point:]}"
    elif -6 < point <= 0:
        text = "0." + "0" * (-point) + digits
    else:
        mantissa = digits if digit_count == 1 else f"{digits[0]}.{digits[1:]}"
        exponent_sign = "+" if point - 1 > 0 else "-"
        text = f"{mantissa}e{exponent_sign}{abs(point - 1)}"
    return f"-{text}" if sign else text


def _serialize(value: Any) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)):
        return format_number(value)
    if isinstance(value, str):
        # json.dumps escapes exactly what JSON.stringify escapes: the quote,
        # the backslash and control characters below U+0020.
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_serialize(item) for item in value) + "]"
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise TypeError(f"JSON object keys must be strings, got {type(key).__name__}.")
        ordered_keys = sorted(value, key=lambda key: key.encode("utf-16-be", "surrogatepass"))
        return (
            "{"
            + ",".join(f"{_serialize(key)}:{_serialize(value[key])}" for key in ordered_keys)
            + "}"
        )
    raise TypeError(f"{type(value).__name__} is not a JSON value.")


def canonical_json(value: Any) -> bytes:
    """Return the RFC 8785 canonical UTF-8 bytes of a JSON value.

    Accepts ``None``, booleans, numbers, strings, lists, tuples and dicts with
    string keys. Raises ``TypeError`` for anything else and ``ValueError`` for
    numbers JSON cannot carry exactly or strings holding lone surrogates.
    """
    try:
        return _serialize(value).encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("A string holds a lone surrogate and has no UTF-8 form.") from error
