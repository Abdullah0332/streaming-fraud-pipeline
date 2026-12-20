"""Runtime settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    kafka_bootstrap_servers: str
    kafka_topic: str
    kafka_dlq_topic: str
    kafka_group_id: str
    postgres_dsn: str
    model_path: Path
    batch_size: int

    @staticmethod
    def from_env() -> Settings:
        env = os.environ
        return Settings(
            kafka_bootstrap_servers=env.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092"),
            kafka_topic=env.get("KAFKA_TOPIC", "payments"),
            kafka_dlq_topic=env.get("KAFKA_DLQ_TOPIC", "payments.dlq"),
            kafka_group_id=env.get("KAFKA_GROUP_ID", "fraud-scorer"),
            postgres_dsn=env.get("POSTGRES_DSN", "postgresql://fraud:fraud@localhost:5432/fraud"),
            model_path=Path(env.get("MODEL_PATH", "models/model.joblib")),
            batch_size=int(env.get("BATCH_SIZE", "200")),
        )
