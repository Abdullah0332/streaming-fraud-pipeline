"""PostgreSQL implementation of pipeline.Store (psycopg 3)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import resources

import psycopg
from psycopg.types.json import Jsonb

from fraud_pipeline.events import PaymentEvent
from fraud_pipeline.pipeline import Stats
from fraud_pipeline.scoring import ScoredEvent

_INSERT = """
    INSERT INTO scored_events (
        event_id, card_id, event_ts, amount, merchant_id, country,
        score, flagged, model_version, features, scored_at
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (event_id) DO NOTHING
"""

_STATS = """
    SELECT count(*), count(*) FILTER (WHERE flagged), max(scored_at)
    FROM scored_events
    WHERE scored_at >= %s
"""

_ALERTS = """
    SELECT event_id, card_id, event_ts, amount, merchant_id, country,
           score, model_version, features, scored_at
    FROM scored_events
    WHERE flagged
    ORDER BY scored_at DESC, event_id DESC
    LIMIT %s
"""


class PostgresStore:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        # The writer keeps one connection open. Reads open a short-lived one,
        # which is enough for a dashboard polled every few seconds.
        self._writer: psycopg.Connection | None = None

    def ensure_schema(self) -> None:
        schema = resources.files("fraud_pipeline").joinpath("schema.sql").read_text()
        with psycopg.connect(self._dsn) as conn:
            conn.execute(schema)

    def write_batch(self, scored: Sequence[ScoredEvent]) -> None:
        if self._writer is None:
            self._writer = psycopg.connect(self._dsn, autocommit=True)
        rows = [
            (
                item.event.event_id,
                item.event.card_id,
                datetime.fromtimestamp(item.event.ts, UTC),
                item.event.amount,
                item.event.merchant_id,
                item.event.country,
                item.score,
                item.flagged,
                item.model_version,
                Jsonb(item.features),
                item.scored_at,
            )
            for item in scored
        ]
        # One transaction per batch: either the whole batch is stored or none of it.
        with self._writer.transaction(), self._writer.cursor() as cursor:
            cursor.executemany(_INSERT, rows)

    def stats(self, since: datetime) -> Stats:
        with psycopg.connect(self._dsn) as conn:
            total, flagged, last_scored_at = conn.execute(_STATS, (since,)).fetchone()
        return Stats(total=total, flagged=flagged, last_scored_at=last_scored_at)

    def recent_alerts(self, limit: int) -> list[ScoredEvent]:
        with psycopg.connect(self._dsn) as conn:
            rows = conn.execute(_ALERTS, (limit,)).fetchall()
        return [
            ScoredEvent(
                event=PaymentEvent(
                    event_id=event_id,
                    card_id=card_id,
                    ts=event_ts.timestamp(),
                    amount=float(amount),
                    merchant_id=merchant_id,
                    country=country,
                ),
                features=features,
                score=score,
                flagged=True,
                model_version=model_version,
                scored_at=scored_at,
            )
            for (
                event_id, card_id, event_ts, amount, merchant_id, country,
                score, model_version, features, scored_at,
            ) in rows
        ]

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
