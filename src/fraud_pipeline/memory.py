"""In-memory Source and Store, used by the tests and the offline replay."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime

from fraud_pipeline.pipeline import Stats
from fraud_pipeline.scoring import ScoredEvent


class InMemorySource:
    """A finite list of messages with the same read/commit contract as a Kafka partition."""

    def __init__(self, messages: Iterable[bytes]) -> None:
        self._messages = list(messages)
        self._position = 0
        self.committed = 0

    def poll_batch(self, max_messages: int, timeout: float) -> list[bytes]:
        batch = self._messages[self._position : self._position + max_messages]
        self._position += len(batch)
        return batch

    def commit(self) -> None:
        self.committed = self._position

    def rewind_to_committed(self) -> None:
        """Simulate a consumer restart: reading resumes at the last committed offset."""
        self._position = self.committed


class InMemoryStore:
    def __init__(self) -> None:
        self._rows: dict[str, ScoredEvent] = {}

    def __len__(self) -> int:
        return len(self._rows)

    def get(self, event_id: str) -> ScoredEvent | None:
        return self._rows.get(event_id)

    def all(self) -> list[ScoredEvent]:
        return list(self._rows.values())

    def write_batch(self, scored: Sequence[ScoredEvent]) -> None:
        for item in scored:
            self._rows.setdefault(item.event.event_id, item)

    def stats(self, since: datetime) -> Stats:
        rows = [row for row in self._rows.values() if row.scored_at >= since]
        return Stats(
            total=len(rows),
            flagged=sum(1 for row in rows if row.flagged),
            last_scored_at=max((row.scored_at for row in rows), default=None),
        )

    def recent_alerts(self, limit: int) -> list[ScoredEvent]:
        flagged = [row for row in self._rows.values() if row.flagged]
        flagged.sort(key=lambda row: (row.scored_at, row.event.event_id), reverse=True)
        return flagged[:limit]
