"""Trains real scikit-learn models on a small synthetic dataset (a few seconds)."""

import numpy as np
import pytest

from fraud_pipeline.features import FEATURE_NAMES, build_feature_matrix
from fraud_pipeline.generator import GeneratorConfig, generate
from fraud_pipeline.memory import InMemorySource, InMemoryStore
from fraud_pipeline.model import ModelBundle
from fraud_pipeline.pipeline import Pipeline
from fraud_pipeline.scoring import Scorer
from fraud_pipeline.train import best_f1_threshold, train

SMALL = GeneratorConfig(n_cards=400, duration_days=10, seed=11, compromised_fraction=0.15)


@pytest.fixture(scope="module")
def trained() -> tuple[ModelBundle, dict]:
    return train(SMALL)


def test_best_f1_threshold_separates_a_clean_split():
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])

    threshold = best_f1_threshold(labels, scores)

    assert 0.3 < threshold <= 0.8


def test_training_reports_consistent_metrics(trained):
    _, metrics = trained
    test = metrics["test"]

    assert metrics["data"].startswith("synthetic")
    assert metrics["chosen_model"] in metrics["validation_average_precision"]
    assert sum(metrics["events"].values()) == len(generate(SMALL))
    assert test["true_positives"] + test["false_positives"] == test["flagged"]
    assert 0.0 <= test["precision"] <= 1.0
    assert 0.0 <= test["recall"] <= 1.0
    # Better than random ranking, whose average precision equals the fraud rate.
    assert test["average_precision"] > 2 * metrics["fraud_rate"]["test"]


def test_bundle_round_trips_through_disk(trained, tmp_path):
    bundle, _ = trained
    path = tmp_path / "nested" / "model.joblib"
    features = build_feature_matrix(item.event for item in generate(SMALL)[:500])

    bundle.save(path)
    loaded = ModelBundle.load(path)

    assert loaded.version == bundle.version
    assert loaded.threshold == bundle.threshold
    assert np.array_equal(loaded.predict(features), bundle.predict(features))


def test_loading_a_missing_model_explains_how_to_train(tmp_path):
    with pytest.raises(FileNotFoundError, match="fraud_pipeline.train"):
        ModelBundle.load(tmp_path / "missing.joblib")


def test_loading_a_model_with_another_feature_list_fails(trained, tmp_path):
    bundle, _ = trained
    stale = ModelBundle(bundle.model, bundle.threshold, "stale", feature_names=FEATURE_NAMES[:-1])
    stale.save(tmp_path / "stale.joblib")

    with pytest.raises(ValueError, match="different feature list"):
        ModelBundle.load(tmp_path / "stale.joblib")


def test_streaming_scores_equal_offline_scores(trained):
    """No training/serving skew: the pipeline must reproduce the offline features and scores."""
    bundle, _ = trained
    events = [item.event for item in generate(SMALL)][:3000]
    offline_features = build_feature_matrix(events)
    offline_scores = bundle.predict(offline_features)

    store = InMemoryStore()
    source = InMemorySource(event.to_json() for event in events)
    Pipeline(source, Scorer(bundle), store, lambda raw, reason: None, batch_size=64).run(stop_when_idle=True)

    for event, features, score in zip(events, offline_features, offline_scores, strict=True):
        row = store.get(event.event_id)
        assert list(row.features.values()) == features.tolist()
        assert row.score == pytest.approx(score)
        assert row.flagged == (score >= bundle.threshold)
