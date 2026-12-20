"""Train and evaluate the scoring model on synthetic data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud_pipeline.features import FEATURE_NAMES, build_feature_matrix
from fraud_pipeline.generator import PATTERNS, GeneratorConfig, generate
from fraud_pipeline.model import ModelBundle


def candidates(seed: int) -> dict[str, object]:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, random_state=seed
        ),
    }


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The last precision/recall pair has no threshold, so leave it out.
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def train(config: GeneratorConfig) -> tuple[ModelBundle, dict]:
    labelled = generate(config)
    features = build_feature_matrix(item.event for item in labelled)
    labels = np.array([item.is_fraud for item in labelled])
    patterns = np.array([item.pattern for item in labelled])

    # Events are sorted by time, so an index split is a time split: the model is
    # always evaluated on events that happened after everything it was fitted on.
    n = len(labelled)
    train_end, val_end = int(n * 0.6), int(n * 0.8)
    train_idx, val_idx, test_idx = slice(0, train_end), slice(train_end, val_end), slice(val_end, n)

    fitted = {}
    val_ap = {}
    for name, model in candidates(config.seed).items():
        model.fit(features[train_idx], labels[train_idx])
        fitted[name] = model
        val_ap[name] = float(
            average_precision_score(labels[val_idx], model.predict_proba(features[val_idx])[:, 1])
        )
    chosen = max(val_ap, key=val_ap.get)
    model = fitted[chosen]
    threshold = best_f1_threshold(labels[val_idx], model.predict_proba(features[val_idx])[:, 1])

    test_labels = labels[test_idx]
    test_scores = model.predict_proba(features[test_idx])[:, 1]
    flagged = test_scores >= threshold
    true_positives = int(np.sum(flagged & test_labels))
    test_patterns = patterns[test_idx]

    metrics = {
        "data": "synthetic (fraud_pipeline.generator)",
        "generator": {
            "n_cards": config.n_cards,
            "duration_days": config.duration_days,
            "seed": config.seed,
            "compromised_fraction": config.compromised_fraction,
        },
        "events": {"train": train_end, "validation": val_end - train_end, "test": n - val_end},
        "fraud_rate": {
            "train": float(labels[train_idx].mean()),
            "validation": float(labels[val_idx].mean()),
            "test": float(test_labels.mean()),
        },
        "validation_average_precision": val_ap,
        "chosen_model": chosen,
        "threshold": threshold,
        "test": {
            "average_precision": float(average_precision_score(test_labels, test_scores)),
            "roc_auc": float(roc_auc_score(test_labels, test_scores)),
            "flagged": int(flagged.sum()),
            "true_positives": true_positives,
            "false_positives": int(flagged.sum()) - true_positives,
            "false_negatives": int(test_labels.sum()) - true_positives,
            "precision": true_positives / max(int(flagged.sum()), 1),
            "recall": true_positives / max(int(test_labels.sum()), 1),
            "recall_by_pattern": {
                pattern: {
                    "events": int(np.sum(test_patterns == pattern)),
                    "recall": float(flagged[test_patterns == pattern].mean())
                    if np.any(test_patterns == pattern)
                    else None,
                }
                for pattern in PATTERNS
            },
        },
        "feature_names": list(FEATURE_NAMES),
        "scikit_learn_version": sklearn.__version__,
    }
    bundle = ModelBundle(model=model, threshold=threshold, version=f"{chosen}-seed{config.seed}")
    return bundle, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cards", type=int, default=GeneratorConfig.n_cards)
    parser.add_argument("--days", type=float, default=GeneratorConfig.duration_days)
    parser.add_argument("--seed", type=int, default=GeneratorConfig.seed)
    parser.add_argument("--model-out", type=Path, default=Path("models/model.joblib"))
    parser.add_argument("--metrics-out", type=Path, default=Path("reports/metrics.json"))
    args = parser.parse_args()

    bundle, metrics = train(GeneratorConfig(n_cards=args.cards, duration_days=args.days, seed=args.seed))
    bundle.save(args.model_out)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"\nmodel written to {args.model_out}, metrics to {args.metrics_out}")


if __name__ == "__main__":
    main()
