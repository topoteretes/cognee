import pytest

from cognee.shared.canonical_json import (
    MAX_SAFE_INTEGER,
    canonical_json,
    format_number,
    unsafe_integers_as_strings,
)


@pytest.mark.parametrize(
    "value, expected",
    [
        # RFC 8785 Appendix B number samples.
        (0.0, "0"),
        (-0.0, "0"),
        (5e-324, "5e-324"),
        (-5e-324, "-5e-324"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (9007199254740992.0, "9007199254740992"),
        (9.999999999999997e22, "9.999999999999997e+22"),
        (1e23, "1e+23"),
        (999999999999999900000.0, "999999999999999900000"),
        (1e21, "1e+21"),
        (9.999999999999997e-7, "9.999999999999997e-7"),
        (0.000001, "0.000001"),
        (333333333.3333332, "333333333.3333332"),
        (-0.0000033333333333333333, "-0.0000033333333333333333"),
        (1424953923781206.2, "1424953923781206.2"),
        # Integral floats and plain integers.
        (7.0, "7"),
        (2, "2"),
        (2.5, "2.5"),
        (-12, "-12"),
        (1e-7, "1e-7"),
    ],
)
def test_format_number_matches_ecmascript(value, expected):
    assert format_number(value) == expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 2**53 + 1, -(2**53) - 1])
def test_format_number_rejects_numbers_json_cannot_carry(value):
    with pytest.raises(ValueError):
        format_number(value)


BACKSLASH = chr(92)
QUOTE = chr(34)
# An escaped quote, two escaped backslashes, an escaped quote.
ESCAPED_TAIL = BACKSLASH + QUOTE + BACKSLASH * 4 + BACKSLASH + QUOTE


def test_rfc_8785_structure_example():
    # RFC 8785 section 3.2.4: nested values, key order, no whitespace.
    value = {
        "numbers": [333333333.33333329, 1e30, 4.50, 2e-3, 0.000000000000000000000000001],
        "string": "€$" + chr(0x0F) + chr(0x0A) + "A'B" + QUOTE + BACKSLASH * 2 + QUOTE + "/",
        "literals": [None, True, False],
    }
    assert canonical_json(value) == (
        '{"literals":[null,true,false],'
        '"numbers":[333333333.3333333,1e+30,4.5,0.002,1e-27],'
        '"string":"€$' + BACKSLASH + "u000f" + BACKSLASH + "nA'B" + ESCAPED_TAIL + '/"}'
    ).encode("utf-8")


def test_keys_sort_by_utf16_code_units():
    # RFC 8785 section 3.2.3: U+10000 and above sort before U+FB33 because
    # their UTF-16 form starts with a surrogate (0xD8xx).
    value = {
        "€": "Euro Sign",
        "\r": "Carriage Return",
        "דּ": "Hebrew Letter Dalet With Dagesh",
        "1": "One",
        "\U0001f600": "Emoji: Grinning Face",
        "\u0080": "Control",
        "ö": "Latin Small Letter O With Diaeresis",
    }
    canonical = canonical_json(value).decode("utf-8")
    order = [canonical.index(f'"{label}"') for label in value.values()]
    assert [list(value.values())[index] for index in sorted(range(7), key=order.__getitem__)] == [
        "Carriage Return",
        "One",
        "Control",
        "Latin Small Letter O With Diaeresis",
        "Euro Sign",
        "Emoji: Grinning Face",
        "Hebrew Letter Dalet With Dagesh",
    ]


def test_empty_object_and_non_ascii_stay_literal():
    assert canonical_json({}) == b"{}"
    assert canonical_json({"a": "é"}) == '{"a":"é"}'.encode()


def test_rejects_non_json_values():
    with pytest.raises(TypeError):
        canonical_json({"a": {1, 2}})
    with pytest.raises(TypeError):
        canonical_json({1: "a"})
    with pytest.raises(ValueError):
        canonical_json("\ud800")


def test_unsafe_integers_become_strings_so_the_value_canonicalizes():
    value = {
        "id": 2**63 - 1,
        "nested": [{"low": -(2**60)}, MAX_SAFE_INTEGER],
        "plain": [True, 1.5, "x", None],
    }

    safe = unsafe_integers_as_strings(value)

    assert safe == {
        "id": "9223372036854775807",
        "nested": [{"low": "-1152921504606846976"}, MAX_SAFE_INTEGER],
        "plain": [True, 1.5, "x", None],
    }
    canonical_json(safe)  # no longer raises
