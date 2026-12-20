# streaming-fraud-pipeline

A real-time scoring pipeline for payment events, written in Python. A producer publishes payment events to Kafka (Redpanda in the local setup). A consumer keeps a
rolling history per card, turns each event into ten features such as "payments on this card in the
last 10 minutes", scores it with a gradient boosting model, and writes the result to PostgreSQL.
A FastAPI service reads that table and shows recent alerts.

It exists to work through the parts of stream processing that a batch notebook never touches:
event-time windows, out-of-order and duplicate messages, when to commit offsets, and keeping the
features used in training identical to the ones computed live.

All data in this repository is synthetic. The generator in `src/fraud_pipeline/generator.py`
invents the cards, the merchants and the fraud. Nothing here says anything about real fraud.

## How it works

```
 producer.py                consumer.py (pipeline.py)                     api.py
+------------+   Kafka    +-----------------------------------+        +-----------+
| synthetic  |  payments  | parse -> rolling    -> model      |  SQL   | /stats    |
| events,    | ---------> |          per-card      (one call  | -----> | /alerts   |
| keyed by   |            |          features      per batch) |  PG    | / (HTML)  |
| card id    |            | commit offsets after the DB write |        +-----------+
+------------+            +----------------+------------------+
                                           | unparseable messages
                                           v
                                     payments.dlq
```

### Events

One JSON object per payment: `event_id`, `card_id`, `ts` (event time, epoch seconds),
`amount`, `merchant_id`, `country`. Messages are keyed by `card_id`, so all payments of a card go
to the same partition and arrive in order. The fraud label is not in the message.

### Features (`features.py`)

`RollingFeatureStore` keeps up to 7 days of history per card in
memory, sorted by event time. For an event at time `t`, a window of length `W` covers earlier
events with timestamps in `(t - W, t]`; the event itself is never in its own window.

| Feature | Meaning |
| --- | --- |
| `log_amount` | `log(1 + amount)` |
| `txn_count_1m`, `_10m`, `_1h`, `_24h` | earlier payments on the card in each window |
| `amount_sum_1h` | total spent in the last hour |
| `amount_ratio_7d` | amount divided by the card's mean amount over 7 days (1.0 with no history) |
| `distinct_merchants_1h` | different merchants in the last hour |
| `seconds_since_last` | time since the card's previous payment (7 days with no history) |
| `country_changed` | 1 if the country differs from the previous payment |

Three cases get explicit handling, each with a test:

- A late event (delivered after a newer one) only sees events that happened before it, and is then
  inserted at the right place in the history.
- A redelivered event is not counted against itself and is not stored twice.
- Cards with no event inside the longest window are evicted, so memory follows the number of
  active cards.

### Training (`train.py`)

Training replays the synthetic events through the same
`RollingFeatureStore` class the consumer uses, so there is one implementation of every feature.
`tests/test_training.py::test_streaming_scores_equal_offline_scores` checks that the pipeline
produces the same features and scores as the offline replay for 3,000 events. The split is by
time (first 60% train, next 20% validation, last 20% test). Two models are fitted, logistic
regression and `HistGradientBoostingClassifier`; the one with the higher validation average
precision is kept, and the flagging threshold is the one with the best F1 on validation.

### Consumer loop (`pipeline.py`)

The loop reads up to 200 messages, computes features one event
at a time (they depend on state), calls the model once for the whole batch, writes the batch to
PostgreSQL in one transaction, and only then commits the Kafka offsets. That gives at-least-once
delivery: if the process dies between the write and the commit, the batch is read again, and
`INSERT ... ON CONFLICT (event_id) DO NOTHING` drops the repeats. Messages that cannot be parsed go
to a dead-letter topic so they do not block the partition. The parser also rejects values the
table could not store (an amount of 1e10 or more, a timestamp past year 9999, a NUL character in a
text field), because such an event would fail the insert on every retry.

The loop depends on two small interfaces, `Source` and `Store`. Kafka and PostgreSQL implement
them in `kafka_io.py` and `postgres_store.py`. `memory.py` has in-memory versions, used by the
tests and by the offline replay below.

## How to run

### Without Docker

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Train on synthetic data. Writes models/model.joblib and reports/metrics.json.
.venv/bin/python -m fraud_pipeline.train

# Push 7 simulated days through the real pipeline with in-memory Kafka and PostgreSQL stand-ins.
.venv/bin/python -m fraud_pipeline.replay
```

### Full stack with Docker

```bash
docker compose up --build
```

This starts Redpanda and PostgreSQL, creates the `payments` and `payments.dlq` topics, trains the
model inside the image, then starts the consumer, the producer (200 events per second) and the
API. The dashboard is at http://localhost:8000 and the JSON endpoints are `/stats?minutes=15` and
`/alerts?limit=20`.

The Docker setup has not been run yet. See "Not run yet".

Settings come from environment variables; `.env.example` lists them with local defaults. No API
keys are needed anywhere.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Result with Python 3.13.9 on macOS: `76 passed, 5 skipped`. The 5 skipped tests are the
PostgreSQL integration tests in `tests/test_postgres_store.py`, which only run when
`FRAUD_TEST_POSTGRES_DSN` points at a database.

What the suite covers:

- `test_features.py`: window boundaries, per-card isolation, late events, duplicates, eviction.
- `test_pipeline.py`: batching, offsets committed only after a successful write, reprocessing
  after a simulated crash, dead letters, duplicate deliveries. Uses the in-memory source and store
  and a rule-based stand-in model.
- `test_training.py`: trains both real models on a small synthetic set, checks the metrics add up,
  the model file round-trips, and streaming scores equal offline scores.
- `test_events.py`, `test_generator.py`, `test_api.py`: message validation, generator determinism,
  the HTTP endpoints against the in-memory store.

`.github/workflows/tests.yml` runs the suite on Python 3.11 and 3.13, plus a second job that runs
the PostgreSQL tests against a service container.

## Results

Everything below is on synthetic data, produced by the commands shown, on an Apple M3 Pro laptop.
The numbers measure how well the model recovers the three fraud patterns written into the
generator. They are not an estimate of performance on real payments.

### Model, time-based test split

```bash
.venv/bin/python -m fraud_pipeline.train     # 3,000 cards, 21 simulated days, seed 7
```

220,393 events: 132,235 train, 44,079 validation, 44,079 test. Fraud rate in the test part: 0.46%
(201 events). Full output is in `reports/metrics.json`.

| | Logistic regression | Gradient boosting |
| --- | --- | --- |
| Validation average precision | 0.587 | 0.879 |

Gradient boosting was kept. On the test part, at the threshold chosen on validation (0.496):

| Metric | Value |
| --- | --- |
| Average precision | 0.766 |
| ROC AUC | 0.950 |
| Flagged | 175 (148 fraud, 27 legitimate) |
| Precision | 0.846 |
| Recall | 0.736 (53 fraud events missed) |

Recall by injected pattern:

| Pattern | Test events | Recall |
| --- | --- | --- |
| `card_testing` (burst of small payments) | 143 | 0.944 |
| `takeover` (a few large payments, often abroad) | 49 | 0.265 |
| `stealth` (ordinary-looking payments) | 9 | 0.000 |

The velocity features catch card testing. Takeover is mostly missed: the generator also gives
legitimate cards occasional large purchases and trips abroad, and at an F1-optimal threshold the
model lets most of those episodes through. Stealth fraud is built to look like normal spending
and none of it is flagged. The test part has only 201 fraud events, so the per-pattern figures
are rough.

### Pipeline replay on a different seed

```bash
.venv/bin/python -m fraud_pipeline.replay                  # 2,000 cards, 7 simulated days, seed 99
.venv/bin/python -m fraud_pipeline.replay --batch-size 1
```

49,338 events through JSON parsing, features, model and the in-memory store. 513 flagged, of
which 494 were fraud (precision 0.963); 714 fraud events in total (recall 0.692). By pattern:
card testing 437 of 491, takeover 57 of 194, stealth 0 of 29.

| Batch size | Time | Events per second |
| --- | --- | --- |
| 200 | 1.07 s | 46,287 |
| 1 | 121.94 s | 405 |

One run of each, with other jobs running on the laptop, so read these as an order of magnitude.
A second run at batch size 200 gave 45,185 events per second. The flagged
counts are identical for both batch sizes. Calling the scikit-learn model once per event costs
far more than the feature computation, which is why the consumer scores in batches. These figures
are single-process and exclude Kafka and PostgreSQL I/O.

## Not run yet

- The Docker stack (`docker-compose.yml`, `Dockerfile`). Never started. Needs Docker and
  about 1 GB of images. `docker compose config -q` accepts the file and the Redpanda image tag
  exists on Docker Hub; nothing else was verified.
- Kafka code against a broker (`kafka_io.py`, `consumer.py`, `producer.py`). The modules
  import, and the confluent-kafka client accepts the configuration, but no message has gone
  through a real broker. Needs the Docker stack.
- PostgreSQL code (`postgres_store.py`, `schema.sql`) and its 5 integration tests. Written,
  not executed. Needs a PostgreSQL instance:
  `FRAUD_TEST_POSTGRES_DSN=postgresql://fraud:fraud@localhost:5432/fraud .venv/bin/python -m pytest -m integration`
  The tests run `TRUNCATE scored_events`, so point them at a database whose contents you do not
  need.
- The dashboard page in a browser. The test only checks that the HTML is served. The JSON
  endpoints are tested against the in-memory store.
- The GitHub Actions workflow. It has not run, since nothing is pushed. The Python 3.11 job
  is untested locally; only 3.13 was run.
- End-to-end latency and throughput with Kafka and PostgreSQL in the path.

## Limitations

- The data is synthetic and the fraud patterns are simple. A model that scores well here has
  learned the generator.
- Feature state lives in the consumer's memory. After a restart the windows start empty, so for up
  to 7 days some features are too low. The same happens to cards whose partition moves to another
  consumer in a rebalance.
- Reprocessing after a crash can score an event differently from the first attempt, because the
  rebuilt state is empty. The first stored row wins.
- An event that arrives late is scored correctly, but events already scored before it arrived are
  not rescored.
- The threshold maximises F1 on validation. A real system would set it from the cost of a missed
  fraud against the cost of blocking a customer.
- Labels are available immediately in the simulation. In practice they arrive weeks later through
  chargebacks, which changes how training data is built.
- Dead-letter messages are produced asynchronously, and the offsets are committed without
  waiting for their delivery. A crash in that gap loses the rejected message.
- The API opens a new database connection per request and has no authentication.
- The model is loaded from a pickle file (joblib). Only load model files you created yourself.

## Next steps

1. Run the Docker stack, fix whatever breaks, and measure end-to-end latency per event.
2. Rebuild feature state on startup by reading the last 7 days from PostgreSQL or by replaying
   the topic, so a restart does not blind the windows.
3. Add a cost-based threshold and features aimed at takeover (per-card merchant familiarity,
   amount percentile within the card's own history).
4. Export consumer lag and batch timing as Prometheus metrics.
5. Try the pipeline on a public dataset with real labels, as far as its fields allow rolling
   per-card features.
