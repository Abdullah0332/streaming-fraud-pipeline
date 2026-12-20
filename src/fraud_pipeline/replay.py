"""Run the whole pipeline in one process, without Kafka or PostgreSQL."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from fraud_pipeline.generator import PATTERNS, GeneratorConfig, generate
from fraud_pipeline.memory import InMemorySource, InMemoryStore
from fraud_pipeline.model import ModelBundle
from fraud_pipeline.pipeline import Pipeline
from fraud_pipeline.scoring import Scorer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cards", type=int, default=2000)
    parser.add_argument("--days", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    args = parser.parse_args()

    bundle = ModelBundle.load(args.model)
    labelled = generate(GeneratorConfig(n_cards=args.cards, duration_days=args.days, seed=args.seed))
    source = InMemorySource(item.event.to_json() for item in labelled)
    store = InMemoryStore()
    rejected: list[bytes] = []
    pipeline = Pipeline(
        source, Scorer(bundle), store, lambda raw, reason: rejected.append(raw), batch_size=args.batch_size
    )

    started = time.perf_counter()
    counters = pipeline.run(stop_when_idle=True)
    elapsed = time.perf_counter() - started

    flagged = {row.event.event_id for row in store.all() if row.flagged}
    fraud = [item for item in labelled if item.is_fraud]
    true_positives = sum(1 for item in fraud if item.event.event_id in flagged)
    report = {
        "data": "synthetic (fraud_pipeline.generator)",
        "model_version": bundle.version,
        "generator": {"n_cards": args.cards, "duration_days": args.days, "seed": args.seed},
        "batch_size": args.batch_size,
        "events": counters.consumed,
        "rejected": counters.rejected,
        "flagged": counters.flagged,
        "fraud_events": len(fraud),
        "precision": true_positives / max(len(flagged), 1),
        "recall": true_positives / max(len(fraud), 1),
        "recall_by_pattern": {
            pattern: {
                "events": sum(1 for item in fraud if item.pattern == pattern),
                "flagged": sum(
                    1 for item in fraud if item.pattern == pattern and item.event.event_id in flagged
                ),
            }
            for pattern in PATTERNS
        },
        "seconds": round(elapsed, 2),
        "events_per_second": round(counters.consumed / elapsed),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
