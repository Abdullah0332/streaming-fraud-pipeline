"""Dashboard API: an HTML page that polls /stats and /alerts, plus /health."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from importlib import resources

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse

from fraud_pipeline.config import Settings
from fraud_pipeline.pipeline import Store


def create_app(store: Store) -> FastAPI:
    app = FastAPI(title="streaming-fraud-pipeline dashboard")
    dashboard_html = resources.files("fraud_pipeline").joinpath("dashboard.html").read_text()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/stats")
    def stats(minutes: int = Query(15, ge=1, le=1440)) -> dict:
        result = store.stats(datetime.now(UTC) - timedelta(minutes=minutes))
        return {
            "window_minutes": minutes,
            "scored": result.total,
            "flagged": result.flagged,
            "flagged_rate": result.flagged / result.total if result.total else 0.0,
            "last_scored_at": result.last_scored_at.isoformat() if result.last_scored_at else None,
        }

    @app.get("/alerts")
    def alerts(limit: int = Query(20, ge=1, le=200)) -> list[dict]:
        return [
            {
                "event_id": item.event.event_id,
                "card_id": item.event.card_id,
                "event_ts": datetime.fromtimestamp(item.event.ts, UTC).isoformat(),
                "amount": item.event.amount,
                "merchant_id": item.event.merchant_id,
                "country": item.event.country,
                "score": item.score,
                "model_version": item.model_version,
                "scored_at": item.scored_at.isoformat(),
                "features": item.features,
            }
            for item in store.recent_alerts(limit)
        ]

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return dashboard_html

    return app


def create_app_from_env() -> FastAPI:
    # Imported here so the API module can be used with any Store without psycopg.
    from fraud_pipeline.postgres_store import PostgresStore

    return create_app(PostgresStore(Settings.from_env().postgres_dsn))
