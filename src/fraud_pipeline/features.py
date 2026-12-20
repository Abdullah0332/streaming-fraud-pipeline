"""Rolling per-card features, computed by one code path for both serving and training."""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from fraud_pipeline.events import PaymentEvent

MINUTE = 60.0
HOUR = 3600.0
DAY = 86400.0
# Longest window. Older history is dropped, which bounds memory per card.
HISTORY_SECONDS = 7 * DAY

FEATURE_NAMES: tuple[str, ...] = (
    "log_amount",
    "txn_count_1m",
    "txn_count_10m",
    "txn_count_1h",
    "txn_count_24h",
    "amount_sum_1h",
    "amount_ratio_7d",
    "distinct_merchants_1h",
    "seconds_since_last",
    "country_changed",
)


@dataclass(frozen=True, slots=True)
class _Past:
    ts: float
    event_id: str
    amount: float
    merchant_id: str
    country: str


class RollingFeatureStore:
    """In-memory per-card history with point-in-time feature lookups."""

    def __init__(self) -> None:
        self._history: dict[str, list[_Past]] = {}

    def __len__(self) -> int:
        """Number of cards currently held in memory."""
        return len(self._history)

    def compute(self, event: PaymentEvent) -> list[float]:
        """Feature vector for `event`, in FEATURE_NAMES order. Does not change state."""
        count_1m = count_10m = count_1h = count_24h = count_7d = 0
        sum_1h = sum_7d = 0.0
        merchants_1h: set[str] = set()
        previous: _Past | None = None

        # Windows use event time and cover (t - W, t]; the scored event is never in its own window.
        # History is sorted by timestamp, so stop at the first entry outside the longest window.
        for past in reversed(self._history.get(event.card_id, ())):
            age = event.ts - past.ts
            if age < 0:
                continue  # arrived earlier but happened later (out-of-order delivery)
            if age >= HISTORY_SECONDS:
                break
            if past.event_id == event.event_id:
                continue  # redelivered message: do not count the event against itself
            if previous is None:
                previous = past
            count_7d += 1
            sum_7d += past.amount
            if age < DAY:
                count_24h += 1
            if age < HOUR:
                count_1h += 1
                sum_1h += past.amount
                merchants_1h.add(past.merchant_id)
            if age < 10 * MINUTE:
                count_10m += 1
            if age < MINUTE:
                count_1m += 1

        # 1.0 means no evidence either way, which is what a card with no history gets.
        amount_ratio = event.amount / (sum_7d / count_7d) if count_7d else 1.0
        seconds_since_last = event.ts - previous.ts if previous else HISTORY_SECONDS
        country_changed = 1.0 if previous and previous.country != event.country else 0.0

        return [
            math.log1p(event.amount),
            float(count_1m),
            float(count_10m),
            float(count_1h),
            float(count_24h),
            sum_1h,
            amount_ratio,
            float(len(merchants_1h)),
            seconds_since_last,
            country_changed,
        ]

    def observe(self, event: PaymentEvent) -> None:
        """Add `event` to its card's history so later events can see it."""
        history = self._history.setdefault(event.card_id, [])
        if any(past.event_id == event.event_id for past in history):
            return

        entry = _Past(event.ts, event.event_id, event.amount, event.merchant_id, event.country)
        if not history or history[-1].ts <= entry.ts:
            history.append(entry)
        else:
            bisect.insort(history, entry, key=lambda past: past.ts)

        cutoff = history[-1].ts - HISTORY_SECONDS
        expired = 0
        while history[expired].ts <= cutoff:
            expired += 1
        if expired:
            del history[:expired]

    def compute_and_observe(self, event: PaymentEvent) -> list[float]:
        features = self.compute(event)
        self.observe(event)
        return features

    def evict_idle(self, now_ts: float) -> int:
        """Drop cards idle for longer than the longest window; `now_ts` is an event-time watermark."""
        cutoff = now_ts - HISTORY_SECONDS
        idle = [card for card, history in self._history.items() if history[-1].ts <= cutoff]
        for card in idle:
            del self._history[card]
        return len(idle)


def build_feature_matrix(events: Iterable[PaymentEvent]) -> np.ndarray:
    """Replay events (already sorted by time) and return one feature row per event."""
    store = RollingFeatureStore()
    rows = [store.compute_and_observe(event) for event in events]
    return np.asarray(rows, dtype=np.float64).reshape(len(rows), len(FEATURE_NAMES))
