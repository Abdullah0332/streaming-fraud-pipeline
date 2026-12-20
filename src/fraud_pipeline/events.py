"""The payment event that travels through Kafka, and its JSON wire format."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass


class InvalidEvent(ValueError):
    """Raised when a Kafka message cannot be parsed into a PaymentEvent."""


# Limits of the scored_events table. An event outside them would fail the INSERT
# on every retry and stall the partition, so it is rejected to the dead-letter topic.
MAX_AMOUNT = 1e10  # amount is NUMERIC(12, 2)
MAX_TS = 253_402_300_799.0  # 9999-12-31T23:59:59Z, the last second a Python datetime can hold


@dataclass(frozen=True, slots=True)
class PaymentEvent:
    event_id: str
    card_id: str
    ts: float  # event time, seconds since the Unix epoch
    amount: float
    merchant_id: str
    country: str

    def to_json(self) -> bytes:
        return json.dumps(asdict(self), separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_json(cls, raw: bytes) -> PaymentEvent:
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise InvalidEvent(f"not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise InvalidEvent("message is not a JSON object")

        event = cls(
            event_id=_text(data, "event_id"),
            card_id=_text(data, "card_id"),
            ts=_number(data, "ts"),
            amount=_number(data, "amount"),
            merchant_id=_text(data, "merchant_id"),
            country=_text(data, "country"),
        )
        if not 0 < event.amount < MAX_AMOUNT:
            raise InvalidEvent(f"amount must be positive and below {MAX_AMOUNT:g}")
        if not 0 < event.ts <= MAX_TS:
            raise InvalidEvent("ts must be positive epoch seconds no later than year 9999")
        if len(event.country) != 2:
            raise InvalidEvent("country must be a two-letter code")
        return event


def _text(data: dict, field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value:
        raise InvalidEvent(f"{field} must be a non-empty string")
    if "\x00" in value:
        raise InvalidEvent(f"{field} must not contain a NUL character")  # PostgreSQL TEXT cannot store it
    return value


def _number(data: dict, field: str) -> float:
    value = data.get(field)
    # bool is a subclass of int in Python, so exclude it explicitly.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidEvent(f"{field} must be a number")
    if not math.isfinite(value):
        raise InvalidEvent(f"{field} must be finite")
    return float(value)
