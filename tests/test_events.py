import json

import pytest

from fraud_pipeline.events import InvalidEvent, PaymentEvent

from conftest import make_event

VALID = {
    "event_id": "e1",
    "card_id": "card-1",
    "ts": 1_767_225_600.5,
    "amount": 12.5,
    "merchant_id": "m-1",
    "country": "DE",
}


def test_json_round_trip():
    event = make_event(ts=1_767_225_600.123, amount=19.99)
    assert PaymentEvent.from_json(event.to_json()) == event


def test_integer_amount_is_accepted_as_float():
    event = PaymentEvent.from_json(json.dumps({**VALID, "amount": 10}).encode())
    assert event.amount == 10.0
    assert isinstance(event.amount, float)


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"not json",
        b"\xff\xfe",
        b"[1, 2, 3]",
        b'"just a string"',
    ],
)
def test_rejects_messages_that_are_not_json_objects(raw):
    with pytest.raises(InvalidEvent):
        PaymentEvent.from_json(raw)


@pytest.mark.parametrize(
    "override",
    [
        {"event_id": ""},
        {"card_id": None},
        {"card_id": 123},
        {"amount": "12.50"},
        {"amount": 0},
        {"amount": -5},
        {"amount": True},
        {"ts": "2026-01-01T00:00:00Z"},
        {"ts": 0},
        {"country": "DEU"},
        {"amount": 1e10},
        {"ts": 1e12},
        {"merchant_id": "m-\x001"},
    ],
)
def test_rejects_invalid_field_values(override):
    with pytest.raises(InvalidEvent):
        PaymentEvent.from_json(json.dumps({**VALID, **override}).encode())


@pytest.mark.parametrize("field", list(VALID))
def test_rejects_missing_fields(field):
    data = {key: value for key, value in VALID.items() if key != field}
    with pytest.raises(InvalidEvent, match=field):
        PaymentEvent.from_json(json.dumps(data).encode())


def test_rejects_non_finite_numbers():
    # Python's json module accepts NaN and Infinity, which PostgreSQL NUMERIC would not store.
    raw = json.dumps({**VALID, "amount": float("nan")}).encode()
    with pytest.raises(InvalidEvent, match="finite"):
        PaymentEvent.from_json(raw)
