from datetime import timedelta

import pytest

from fraud_pipeline.features import HISTORY_SECONDS
from fraud_pipeline.memory import InMemorySource, InMemoryStore
from fraud_pipeline.pipeline import Pipeline
from fraud_pipeline.scoring import Scorer

from conftest import FIXED_NOW, T0, make_event


class Harness:
    """A pipeline wired to in-memory fakes, with the dead letters collected in a list."""

    def __init__(self, bundle, messages, store=None, **pipeline_options):
        self.source = InMemorySource(messages)
        self.store = store if store is not None else InMemoryStore()
        self.dead_letters: list[tuple[bytes, str]] = []
        self.scorer = Scorer(bundle, clock=lambda: FIXED_NOW)
        self.pipeline = Pipeline(
            self.source,
            self.scorer,
            self.store,
            lambda raw, reason: self.dead_letters.append((raw, reason)),
            **pipeline_options,
        )

    def drain(self):
        return self.pipeline.run(stop_when_idle=True)


def burst(card_id: str, count: int, start: float = T0) -> list[bytes]:
    """`count` payments on one card, ten seconds apart."""
    return [
        make_event(f"{card_id}-{i}", card_id=card_id, ts=start + 10 * i).to_json() for i in range(count)
    ]


def test_scores_every_event_and_commits(bundle):
    harness = Harness(bundle, burst("card-1", 5), batch_size=2)

    counters = harness.drain()

    assert counters.consumed == 5
    assert counters.scored == 5
    assert counters.batches == 3
    assert len(harness.store) == 5
    assert harness.source.committed == 5


def test_flags_the_card_once_velocity_crosses_the_threshold(bundle):
    messages = burst("fast", 5) + [make_event("slow-0", card_id="slow", ts=T0 + 60).to_json()]
    harness = Harness(bundle, messages)

    counters = harness.drain()

    flagged = sorted(row.event.event_id for row in harness.store.all() if row.flagged)
    assert flagged == ["fast-3", "fast-4"]
    assert counters.flagged == 2
    assert harness.store.get("fast-4").features["txn_count_10m"] == 4
    assert harness.store.get("slow-0").score == 0.0


def test_feature_state_carries_across_batches(bundle):
    harness = Harness(bundle, burst("card-1", 5), batch_size=1)

    harness.drain()

    counts = [harness.store.get(f"card-1-{i}").features["txn_count_10m"] for i in range(5)]
    assert counts == [0, 1, 2, 3, 4]


def test_stored_rows_carry_model_version_and_scoring_time(bundle):
    harness = Harness(bundle, burst("card-1", 1))

    harness.drain()

    row = harness.store.get("card-1-0")
    assert row.model_version == "velocity-rule-test"
    assert row.scored_at == FIXED_NOW


def test_invalid_messages_go_to_the_dead_letter_and_do_not_block(bundle):
    good = burst("card-1", 2)
    messages = [good[0], b"not json", b'{"event_id": "x"}', good[1]]
    harness = Harness(bundle, messages)

    counters = harness.drain()

    assert counters.rejected == 2
    assert counters.scored == 2
    assert [raw for raw, _ in harness.dead_letters] == [b"not json", b'{"event_id": "x"}']
    assert "card_id" in harness.dead_letters[1][1]
    assert harness.source.committed == 4


def test_batch_of_only_invalid_messages_is_still_committed(bundle):
    harness = Harness(bundle, [b"garbage", b"more garbage"])

    harness.drain()

    assert len(harness.store) == 0
    assert harness.source.committed == 2


class FailingOnceStore(InMemoryStore):
    """Raises on the first write, like a database that is briefly unreachable."""

    def __init__(self):
        super().__init__()
        self.failures_left = 1

    def write_batch(self, scored):
        if self.failures_left:
            self.failures_left -= 1
            raise ConnectionError("database unavailable")
        super().write_batch(scored)


def test_failed_write_leaves_offsets_uncommitted(bundle):
    harness = Harness(bundle, burst("card-1", 4), store=FailingOnceStore(), batch_size=4)

    with pytest.raises(ConnectionError):
        harness.drain()

    assert harness.source.committed == 0
    assert len(harness.store) == 0


def test_batch_is_reprocessed_after_a_restart(bundle):
    messages = burst("card-1", 4)
    store = FailingOnceStore()
    crashed = Harness(bundle, messages, store=store, batch_size=4)
    with pytest.raises(ConnectionError):
        crashed.drain()

    # A restarted consumer has empty feature state and resumes from the committed offset.
    restarted = Harness(bundle, messages, store=store, batch_size=4)
    restarted.source.committed = crashed.source.committed
    restarted.source.rewind_to_committed()
    restarted.drain()

    assert len(store) == 4
    assert restarted.source.committed == 4


def test_redelivered_events_are_stored_once_and_keep_their_first_score(bundle):
    messages = burst("card-1", 5)
    harness = Harness(bundle, messages + messages)

    counters = harness.drain()

    assert counters.consumed == 10
    assert len(harness.store) == 5
    counts = [harness.store.get(f"card-1-{i}").features["txn_count_10m"] for i in range(5)]
    assert counts == [0, 1, 2, 3, 4]


def test_run_stops_when_asked(bundle):
    harness = Harness(bundle, burst("card-1", 6), batch_size=2)
    polls = iter([False, False, True])

    harness.pipeline.run(should_stop=lambda: next(polls))

    assert harness.pipeline.counters.batches == 2
    assert harness.source.committed == 4


def test_idle_cards_are_evicted_from_feature_state(bundle):
    old = burst("old-card", 2, start=T0)
    new = burst("new-card", 2, start=T0 + HISTORY_SECONDS + 3600)
    harness = Harness(bundle, old + new, batch_size=2, evict_every=4)

    harness.drain()

    assert len(harness.scorer.features) == 1


def test_store_stats_and_alerts(bundle):
    harness = Harness(bundle, burst("card-1", 6))
    harness.drain()

    recent = harness.store.stats(since=FIXED_NOW - timedelta(minutes=1))
    assert (recent.total, recent.flagged, recent.last_scored_at) == (6, 3, FIXED_NOW)

    later = harness.store.stats(since=FIXED_NOW + timedelta(minutes=1))
    assert (later.total, later.flagged, later.last_scored_at) == (0, 0, None)

    alerts = harness.store.recent_alerts(limit=2)
    assert [alert.event.event_id for alert in alerts] == ["card-1-5", "card-1-4"]
