"""Kafka adapters (confluent-kafka). Redpanda speaks the same protocol."""

from __future__ import annotations

from confluent_kafka import Consumer, KafkaError, KafkaException, Producer


class KafkaSource:
    """Implements pipeline.Source on top of a consumer group."""

    def __init__(self, bootstrap_servers: str, topic: str, group_id: str) -> None:
        self._consumer = Consumer(
            {
                "bootstrap.servers": bootstrap_servers,
                "group.id": group_id,
                # Offsets are committed by the pipeline after the database write.
                "enable.auto.commit": False,
                "auto.offset.reset": "earliest",
            }
        )
        self._consumer.subscribe([topic])

    def poll_batch(self, max_messages: int, timeout: float) -> list[bytes]:
        values: list[bytes] = []
        for message in self._consumer.consume(num_messages=max_messages, timeout=timeout):
            error = message.error()
            if error is None:
                # A null value (tombstone) becomes b"" and is rejected by the parser.
                values.append(message.value() or b"")
            elif error.code() != KafkaError._PARTITION_EOF:
                raise KafkaException(error)
        return values

    def commit(self) -> None:
        self._consumer.commit(asynchronous=False)

    def close(self) -> None:
        self._consumer.close()


class KafkaProducer:
    """Thin wrapper that keys messages and handles a full local send queue."""

    def __init__(self, bootstrap_servers: str) -> None:
        self._producer = Producer(
            {
                "bootstrap.servers": bootstrap_servers,
                "enable.idempotence": True,
                "linger.ms": 20,
            }
        )

    def send(self, topic: str, value: bytes, key: str | None = None) -> None:
        while True:
            try:
                self._producer.produce(topic, value=value, key=key)
                break
            except BufferError:
                self._producer.poll(0.5)
        self._producer.poll(0)

    def flush(self) -> None:
        self._producer.flush()
