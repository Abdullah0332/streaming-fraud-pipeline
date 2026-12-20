"""Integration test for PostgresStore, skipped unless FRAUD_TEST_POSTGRES_DSN is set."""

import os
from datetime import UTC, datetime, timedelta

import pytest

from fraud_pipeline.scoring import ScoredEvent

from conftest import T0, make_event

DSN = os.environ.get("FRAUD_TEST_POSTGRES_DSN")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not DSN, reason="FRAUD_TEST_POSTGRES_DSN is not set"),
]

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def scored(event_id: str, flagged: bool, seconds_ago: int = 0) -> ScoredEvent:
    return ScoredEvent(
        event=make_event(event_id, amount=19.99),
        features={"txn_count_10m": 4.0, "log_amount": 3.04},
        score=0.9 if flagged else 0.1,
        flagged=flagged,
        model_version="test-model",
        scored_at=NOW - timedelta(seconds=seconds_ago),
    )


@pytest.fixture
def store():
    import psycopg

    from fraud_pipeline.postgres_store import PostgresStore

    store = PostgresStore(DSN)
    store.ensure_schema()
    with psycopg.connect(DSN) as conn:
        conn.execute("TRUNCATE scored_events")
    yield store
    store.close()


def test_ensure_schema_can_run_twice(store):
    store.ensure_schema()


def test_write_then_read_back(store):
    store.write_batch([scored("a", flagged=False), scored("b", flagged=True, seconds_ago=5)])

    stats = store.stats(since=NOW - timedelta(minutes=1))
    assert (stats.total, stats.flagged, stats.last_scored_at) == (2, 1, NOW)

    [alert] = store.recent_alerts(limit=10)
    assert alert.event == make_event("b", amount=19.99, ts=T0)
    assert alert.features == {"txn_count_10m": 4.0, "log_amount": 3.04}
    assert alert.score == 0.9
    assert alert.scored_at == NOW - timedelta(seconds=5)


def test_duplicate_event_ids_are_ignored(store):
    store.write_batch([scored("a", flagged=False)])
    store.write_batch([scored("a", flagged=True), scored("b", flagged=False)])

    stats = store.stats(since=NOW - timedelta(minutes=1))
    assert (stats.total, stats.flagged) == (2, 0)


def test_stats_respect_the_time_filter(store):
    store.write_batch([scored("old", flagged=True, seconds_ago=3600), scored("new", flagged=False)])

    stats = store.stats(since=NOW - timedelta(minutes=1))
    assert (stats.total, stats.flagged) == (1, 0)


def test_alerts_are_newest_first_and_limited(store):
    store.write_batch([scored(f"alert-{i}", flagged=True, seconds_ago=i) for i in range(5)])

    alerts = store.recent_alerts(limit=3)
    assert [alert.event.event_id for alert in alerts] == ["alert-0", "alert-1", "alert-2"]
