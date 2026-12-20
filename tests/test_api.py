from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from fraud_pipeline.api import create_app
from fraud_pipeline.memory import InMemoryStore
from fraud_pipeline.scoring import ScoredEvent

from conftest import make_event


def scored(event_id: str, flagged: bool, minutes_ago: float) -> ScoredEvent:
    return ScoredEvent(
        event=make_event(event_id, amount=42.5),
        features={"txn_count_10m": 4.0},
        score=0.9 if flagged else 0.1,
        flagged=flagged,
        model_version="test-model",
        scored_at=datetime.now(UTC) - timedelta(minutes=minutes_ago),
    )


@pytest.fixture
def client() -> TestClient:
    store = InMemoryStore()
    store.write_batch(
        [
            scored("legit-1", flagged=False, minutes_ago=1),
            scored("legit-2", flagged=False, minutes_ago=2),
            scored("legit-3", flagged=False, minutes_ago=3),
            scored("alert-new", flagged=True, minutes_ago=4),
            scored("alert-old", flagged=True, minutes_ago=90),
        ]
    )
    return TestClient(create_app(store))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_stats_cover_only_the_requested_window(client):
    body = client.get("/stats", params={"minutes": 15}).json()

    assert body["window_minutes"] == 15
    assert body["scored"] == 4
    assert body["flagged"] == 1
    assert body["flagged_rate"] == 0.25
    assert body["last_scored_at"] is not None

    assert client.get("/stats", params={"minutes": 120}).json()["scored"] == 5


def test_stats_on_an_empty_store():
    body = TestClient(create_app(InMemoryStore())).get("/stats").json()

    assert body == {
        "window_minutes": 15,
        "scored": 0,
        "flagged": 0,
        "flagged_rate": 0.0,
        "last_scored_at": None,
    }


def test_alerts_are_flagged_events_newest_first(client):
    body = client.get("/alerts").json()

    assert [alert["event_id"] for alert in body] == ["alert-new", "alert-old"]
    assert body[0]["amount"] == 42.5
    assert body[0]["score"] == 0.9
    assert body[0]["model_version"] == "test-model"
    assert body[0]["features"] == {"txn_count_10m": 4.0}
    assert body[0]["event_ts"].startswith("2026-01-01T00:00:00")


def test_alert_limit(client):
    assert len(client.get("/alerts", params={"limit": 1}).json()) == 1


@pytest.mark.parametrize("path", ["/stats?minutes=0", "/alerts?limit=0", "/alerts?limit=100000"])
def test_out_of_range_parameters_are_rejected(client, path):
    assert client.get(path).status_code == 422


def test_dashboard_page_is_served(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "/alerts" in response.text
