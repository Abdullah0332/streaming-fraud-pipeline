"""Turn payment events into scored events: features first, then the model."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from fraud_pipeline.events import PaymentEvent
from fraud_pipeline.features import FEATURE_NAMES, RollingFeatureStore
from fraud_pipeline.model import ModelBundle


@dataclass(frozen=True, slots=True)
class ScoredEvent:
    event: PaymentEvent
    features: dict[str, float]
    score: float
    flagged: bool
    model_version: str
    scored_at: datetime


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Scorer:
    def __init__(
        self,
        bundle: ModelBundle,
        features: RollingFeatureStore | None = None,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self.bundle = bundle
        self.features = features if features is not None else RollingFeatureStore()
        self._clock = clock

    def score_batch(self, events: Sequence[PaymentEvent]) -> list[ScoredEvent]:
        """Score events in the order given: features one event at a time, one model call per batch."""
        if not events:
            return []
        rows = [self.features.compute_and_observe(event) for event in events]
        scores = self.bundle.predict(np.asarray(rows, dtype=np.float64))
        scored_at = self._clock()
        return [
            ScoredEvent(
                event=event,
                features=dict(zip(FEATURE_NAMES, row, strict=True)),
                score=float(score),
                flagged=bool(score >= self.bundle.threshold),
                model_version=self.bundle.version,
                scored_at=scored_at,
            )
            for event, row, score in zip(events, rows, scores, strict=True)
        ]
