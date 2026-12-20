"""Producer service: publish synthetic payment events to Kafka."""

from __future__ import annotations

import argparse
import time

from fraud_pipeline.config import Settings
from fraud_pipeline.generator import GeneratorConfig, generate
from fraud_pipeline.kafka_io import KafkaProducer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rate", type=float, default=200.0, help="events per second")
    parser.add_argument("--cards", type=int, default=2000)
    parser.add_argument("--days", type=float, default=2.0, help="simulated days to send")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    settings = Settings.from_env()
    producer = KafkaProducer(settings.kafka_bootstrap_servers)
    # A different seed from training, and timestamps that start at the current time.
    events = generate(
        GeneratorConfig(n_cards=args.cards, duration_days=args.days, seed=args.seed, start_ts=time.time())
    )

    started = time.monotonic()
    for index, labelled in enumerate(events):
        event = labelled.event
        producer.send(settings.kafka_topic, event.to_json(), key=event.card_id)
        ahead = started + (index + 1) / args.rate - time.monotonic()
        if ahead > 0:
            time.sleep(ahead)
    producer.flush()
    print(f"sent {len(events)} synthetic events to {settings.kafka_topic}")


if __name__ == "__main__":
    main()
