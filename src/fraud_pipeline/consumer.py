"""Consumer service: Kafka in, PostgreSQL out."""

from __future__ import annotations

import logging
import signal

from fraud_pipeline.config import Settings
from fraud_pipeline.kafka_io import KafkaProducer, KafkaSource
from fraud_pipeline.model import ModelBundle
from fraud_pipeline.pipeline import Pipeline
from fraud_pipeline.postgres_store import PostgresStore
from fraud_pipeline.scoring import Scorer

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings.from_env()

    bundle = ModelBundle.load(settings.model_path)
    store = PostgresStore(settings.postgres_dsn)
    store.ensure_schema()
    source = KafkaSource(settings.kafka_bootstrap_servers, settings.kafka_topic, settings.kafka_group_id)
    dlq = KafkaProducer(settings.kafka_bootstrap_servers)

    def dead_letter(raw: bytes, reason: str) -> None:
        log.warning("rejected message: %s", reason)
        dlq.send(settings.kafka_dlq_topic, raw)

    stopping = False

    def request_stop(signum: int, frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    pipeline = Pipeline(source, Scorer(bundle), store, dead_letter, batch_size=settings.batch_size)
    log.info("consuming %s with model %s", settings.kafka_topic, bundle.version)
    try:
        counters = pipeline.run(should_stop=lambda: stopping)
        log.info("stopped: %s", counters)
    finally:
        dlq.flush()
        source.close()
        store.close()


if __name__ == "__main__":
    main()
