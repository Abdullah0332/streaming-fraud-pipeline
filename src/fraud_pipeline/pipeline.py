"""The consume, score, store, commit loop, with at-least-once delivery."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from fraud_pipeline.events import InvalidEvent, PaymentEvent
from fraud_pipeline.scoring import ScoredEvent, Scorer

log = logging.getLogger(__name__)


class Source(Protocol):
    def poll_batch(self, max_messages: int, timeout: float) -> list[bytes]:
        """Return up to `max_messages` raw message values, or [] if none arrived in time."""

    def commit(self) -> None:
        """Mark everything returned so far as processed."""


@dataclass(frozen=True)
class Stats:
    total: int
    flagged: int
    last_scored_at: datetime | None


class Store(Protocol):
    def write_batch(self, scored: Sequence[ScoredEvent]) -> None:
        """Persist scored events. Must ignore event ids that are already stored."""

    def stats(self, since: datetime) -> Stats: ...

    def recent_alerts(self, limit: int) -> list[ScoredEvent]: ...


DeadLetter = Callable[[bytes, str], None]  # (raw message, reason)


@dataclass
class Counters:
    consumed: int = 0
    scored: int = 0
    flagged: int = 0
    rejected: int = 0
    batches: int = 0


class Pipeline:
    def __init__(
        self,
        source: Source,
        scorer: Scorer,
        store: Store,
        dead_letter: DeadLetter,
        batch_size: int = 200,
        poll_timeout: float = 1.0,
        evict_every: int = 50_000,
    ) -> None:
        self._source = source
        self._scorer = scorer
        self._store = store
        self._dead_letter = dead_letter
        self._batch_size = batch_size
        self._poll_timeout = poll_timeout
        self._evict_every = evict_every
        self._since_eviction = 0
        self._watermark = 0.0
        self.counters = Counters()

    def run(self, should_stop: Callable[[], bool] = lambda: False, stop_when_idle: bool = False) -> Counters:
        """Process batches until `should_stop()` is true or, with `stop_when_idle`, a poll is empty."""
        while not should_stop():
            messages = self._source.poll_batch(self._batch_size, self._poll_timeout)
            if messages:
                self.process_batch(messages)
            elif stop_when_idle:
                break
        return self.counters

    def process_batch(self, messages: Sequence[bytes]) -> None:
        events: list[PaymentEvent] = []
        for raw in messages:
            try:
                events.append(PaymentEvent.from_json(raw))
            except InvalidEvent as exc:
                # A message that can never be parsed must not block the partition.
                self._dead_letter(raw, str(exc))
                self.counters.rejected += 1

        scored = self._scorer.score_batch(events)
        if scored:
            self._store.write_batch(scored)
        # Reached only if the write succeeded. An exception above leaves the
        # offsets uncommitted, so the batch is delivered again after a restart.
        self._source.commit()

        self.counters.consumed += len(messages)
        self.counters.scored += len(scored)
        self.counters.flagged += sum(1 for item in scored if item.flagged)
        self.counters.batches += 1
        self._evict_idle_cards(events)

    def _evict_idle_cards(self, events: Sequence[PaymentEvent]) -> None:
        if events:
            self._watermark = max(self._watermark, max(event.ts for event in events))
        self._since_eviction += len(events)
        if self._since_eviction >= self._evict_every:
            removed = self._scorer.features.evict_idle(self._watermark)
            self._since_eviction = 0
            log.info("evicted %d idle cards, %d remain in memory", removed, len(self._scorer.features))
