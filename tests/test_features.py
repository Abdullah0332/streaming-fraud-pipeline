import math

import pytest

from fraud_pipeline.features import (
    DAY,
    FEATURE_NAMES,
    HISTORY_SECONDS,
    HOUR,
    MINUTE,
    RollingFeatureStore,
    build_feature_matrix,
)

from conftest import T0, make_event


def features_of(store: RollingFeatureStore, event) -> dict[str, float]:
    return dict(zip(FEATURE_NAMES, store.compute(event), strict=True))


def test_first_event_of_a_card_gets_neutral_features():
    result = features_of(RollingFeatureStore(), make_event(amount=20.0))

    assert result == {
        "log_amount": pytest.approx(math.log1p(20.0)),
        "txn_count_1m": 0,
        "txn_count_10m": 0,
        "txn_count_1h": 0,
        "txn_count_24h": 0,
        "amount_sum_1h": 0,
        "amount_ratio_7d": 1.0,
        "distinct_merchants_1h": 0,
        "seconds_since_last": HISTORY_SECONDS,
        "country_changed": 0,
    }


def test_event_is_not_counted_in_its_own_windows():
    store = RollingFeatureStore()
    first = make_event("e1")
    assert store.compute_and_observe(first)[FEATURE_NAMES.index("txn_count_1m")] == 0

    second = features_of(store, make_event("e2", ts=T0 + 1))
    assert second["txn_count_1m"] == 1


def test_each_window_counts_only_events_inside_it():
    store = RollingFeatureStore()
    now = T0 + 2 * DAY
    ages = [30, 5 * MINUTE, 30 * MINUTE, 5 * HOUR, 30 * HOUR]
    for index, age in enumerate(ages):
        store.observe(make_event(f"past-{index}", ts=now - age, amount=10.0))

    result = features_of(store, make_event("now", ts=now))

    assert result["txn_count_1m"] == 1
    assert result["txn_count_10m"] == 2
    assert result["txn_count_1h"] == 3
    assert result["txn_count_24h"] == 4
    assert result["amount_sum_1h"] == 30.0
    assert result["seconds_since_last"] == 30


def test_window_boundary_is_exclusive_at_the_old_end():
    store = RollingFeatureStore()
    store.observe(make_event("exactly-one-minute-ago", ts=T0 - MINUTE))
    store.observe(make_event("just-inside", ts=T0 - MINUTE + 0.001))

    result = features_of(store, make_event("now", ts=T0))

    assert result["txn_count_1m"] == 1
    assert result["txn_count_10m"] == 2


def test_event_with_the_same_timestamp_counts_as_earlier():
    store = RollingFeatureStore()
    store.observe(make_event("e1", ts=T0))

    assert features_of(store, make_event("e2", ts=T0))["txn_count_1m"] == 1


def test_cards_do_not_share_history():
    store = RollingFeatureStore()
    store.observe(make_event("e1", card_id="card-1"))

    result = features_of(store, make_event("e2", card_id="card-2", ts=T0 + 5))

    assert result["txn_count_1h"] == 0


def test_amount_ratio_compares_to_the_cards_seven_day_mean():
    store = RollingFeatureStore()
    store.observe(make_event("e1", ts=T0, amount=10.0))
    store.observe(make_event("e2", ts=T0 + 3 * DAY, amount=30.0))

    result = features_of(store, make_event("e3", ts=T0 + 4 * DAY, amount=100.0))

    assert result["amount_ratio_7d"] == pytest.approx(100.0 / 20.0)


def test_distinct_merchants_ignores_repeats_and_old_events():
    store = RollingFeatureStore()
    store.observe(make_event("old", ts=T0 - 2 * HOUR, merchant_id="m-old"))
    store.observe(make_event("e1", ts=T0 - 300, merchant_id="m-a"))
    store.observe(make_event("e2", ts=T0 - 200, merchant_id="m-a"))
    store.observe(make_event("e3", ts=T0 - 100, merchant_id="m-b"))

    assert features_of(store, make_event("now", ts=T0))["distinct_merchants_1h"] == 2


def test_country_changed_compares_to_the_previous_event_only():
    store = RollingFeatureStore()
    store.observe(make_event("e1", ts=T0, country="DE"))
    store.observe(make_event("e2", ts=T0 + 60, country="FR"))

    assert features_of(store, make_event("e3", ts=T0 + 120, country="DE"))["country_changed"] == 1
    assert features_of(store, make_event("e4", ts=T0 + 120, country="FR"))["country_changed"] == 0


def test_late_event_sees_only_what_happened_before_it():
    store = RollingFeatureStore()
    store.observe(make_event("e1", ts=T0))
    store.observe(make_event("e3", ts=T0 + 100))

    late = make_event("e2", ts=T0 + 50)
    result = features_of(store, late)
    assert result["txn_count_10m"] == 1
    assert result["seconds_since_last"] == 50

    store.observe(late)
    after = features_of(store, make_event("e4", ts=T0 + 110))
    assert after["txn_count_10m"] == 3
    assert after["seconds_since_last"] == 10


def test_redelivered_event_gets_the_same_features_and_is_stored_once():
    store = RollingFeatureStore()
    store.observe(make_event("e1", ts=T0))
    event = make_event("e2", ts=T0 + 10)

    first = store.compute_and_observe(event)
    second = store.compute_and_observe(event)

    assert first == second
    assert features_of(store, make_event("e3", ts=T0 + 20))["txn_count_1m"] == 2


def test_history_older_than_the_longest_window_is_dropped():
    store = RollingFeatureStore()
    store.observe(make_event("old", ts=T0, amount=1000.0))
    store.observe(make_event("new", ts=T0 + HISTORY_SECONDS + 1, amount=10.0))

    # The old event is gone, so even an event timestamped right after it cannot see it.
    assert features_of(store, make_event("probe", ts=T0 + 1))["txn_count_1m"] == 0


def test_evict_idle_removes_only_cards_with_no_recent_events():
    store = RollingFeatureStore()
    store.observe(make_event("e1", card_id="idle", ts=T0))
    store.observe(make_event("e2", card_id="active", ts=T0 + HISTORY_SECONDS))

    removed = store.evict_idle(now_ts=T0 + HISTORY_SECONDS + 60)

    assert removed == 1
    assert len(store) == 1
    assert features_of(store, make_event("e3", card_id="active", ts=T0 + HISTORY_SECONDS + 60))[
        "txn_count_10m"
    ] == 1


def test_build_feature_matrix_has_one_row_per_event_in_order():
    events = [make_event(f"e{i}", ts=T0 + i) for i in range(5)]

    matrix = build_feature_matrix(events)

    assert matrix.shape == (5, len(FEATURE_NAMES))
    assert matrix[:, FEATURE_NAMES.index("txn_count_1m")].tolist() == [0, 1, 2, 3, 4]


def test_build_feature_matrix_handles_no_events():
    assert build_feature_matrix([]).shape == (0, len(FEATURE_NAMES))
