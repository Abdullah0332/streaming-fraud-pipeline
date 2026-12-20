from collections import Counter

from fraud_pipeline.events import PaymentEvent
from fraud_pipeline.generator import COUNTRIES, DAY, PATTERNS, GeneratorConfig, generate

CONFIG = GeneratorConfig(n_cards=300, duration_days=7, seed=3, compromised_fraction=0.2)


def test_same_seed_gives_the_same_events():
    assert generate(CONFIG) == generate(CONFIG)


def test_different_seed_gives_different_events():
    other = GeneratorConfig(n_cards=300, duration_days=7, seed=4, compromised_fraction=0.2)
    assert generate(CONFIG) != generate(other)


def test_events_are_sorted_and_inside_the_simulated_period():
    events = [item.event for item in generate(CONFIG)]
    timestamps = [event.ts for event in events]

    assert timestamps == sorted(timestamps)
    assert timestamps[0] >= CONFIG.start_ts
    assert timestamps[-1] <= CONFIG.start_ts + CONFIG.duration_days * DAY


def test_event_ids_are_unique_and_events_survive_serialisation():
    events = [item.event for item in generate(CONFIG)]

    assert len({event.event_id for event in events}) == len(events)
    for event in events[:200]:
        assert PaymentEvent.from_json(event.to_json()) == event
        assert event.country in COUNTRIES


def test_labels_match_patterns_and_every_pattern_occurs():
    labelled = generate(CONFIG)
    patterns = Counter(item.pattern for item in labelled)

    assert all(item.is_fraud == (item.pattern != "legit") for item in labelled)
    assert all(patterns[pattern] > 0 for pattern in PATTERNS)
    assert patterns["legit"] > sum(patterns[pattern] for pattern in PATTERNS)


def test_card_testing_is_a_burst_of_small_payments():
    labelled = generate(CONFIG)
    by_card: dict[str, list] = {}
    for item in labelled:
        if item.pattern == "card_testing":
            by_card.setdefault(item.event.card_id, []).append(item.event)

    assert by_card
    for events in by_card.values():
        assert all(event.amount <= 5.0 for event in events)
        assert events[-1].ts - events[0].ts < 30 * 60


def test_no_fraud_when_no_cards_are_compromised():
    clean = GeneratorConfig(n_cards=100, duration_days=3, seed=1, compromised_fraction=0.0)
    assert not any(item.is_fraud for item in generate(clean))
