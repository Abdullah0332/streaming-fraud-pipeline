"""Shared test helpers. No test here needs Kafka, PostgreSQL or a trained model file."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from fraud_pipeline.events import PaymentEvent
from fraud_pipeline.features import FEATURE_NAMES
from fraud_pipeline.model import ModelBundle

T0 = 1_767_225_600.0
FIXED_NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def make_event(
    event_id: str = "e1",
    card_id: str = "card-1",
    ts: float = T0,
    amount: float = 20.0,
    merchant_id: str = "m-1",
    country: str = "DE",
) -> PaymentEvent:
    return PaymentEvent(event_id, card_id, ts, amount, merchant_id, country)


class VelocityRule:
    """Stand-in model whose score rises with the number of payments in the last ten minutes."""

    _column = FEATURE_NAMES.index("txn_count_10m")

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        fraud = np.clip(features[:, self._column] / 4.0, 0.0, 1.0)
        return np.column_stack([1.0 - fraud, fraud])


@pytest.fixture
def bundle() -> ModelBundle:
    # Flags an event once the card has made 3 or more payments in the previous ten minutes.
    return ModelBundle(model=VelocityRule(), threshold=0.75, version="velocity-rule-test")
