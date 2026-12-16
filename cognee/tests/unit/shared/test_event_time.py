import pytest

from cognee.shared.event_time import normalize_event_time


def test_a_zulu_time_is_kept_in_utc():
    assert normalize_event_time("2026-12-14T07:00:00Z") == "2026-12-14T07:00:00+00:00"


def test_an_offset_time_is_converted_to_utc():
    assert normalize_event_time("2026-12-14T15:00:00+08:00") == "2026-12-14T07:00:00+00:00"


@pytest.mark.parametrize(
    "value",
    [
        # Converting either of these to UTC would need a year outside
        # 1..9999, which datetime cannot represent.
        "9999-12-31T23:00:00-05:00",
        "0001-01-01T00:30:00+05:00",
        # Sub-minute offsets overflow/underflow the same way; pin them so a
        # future refactor that pre-checks whole hours or years cannot quietly
        # reintroduce the crash for offsets smaller than an hour.
        "9999-12-31T23:59:59.999999-00:01",
        "0001-01-01T00:00:00+00:01",
    ],
)
def test_a_time_unrepresentable_in_utc_is_refused_as_a_value_error(value):
    # The validators in cognee.memory.entries rely on ValueError becoming a
    # pydantic ValidationError; an OverflowError escaping here would crash
    # model construction instead of refusing the entry.
    with pytest.raises(ValueError, match="not representable in UTC"):
        normalize_event_time(value)


@pytest.mark.parametrize(
    "value",
    [
        "2026-12-14T07:00:00",  # naive: no offset
        "not-a-time",
        "",
    ],
)
def test_an_unusable_time_is_refused(value):
    with pytest.raises(ValueError):
        normalize_event_time(value)
