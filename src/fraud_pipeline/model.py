"""The trained model plus what is needed to use it: feature order and threshold."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from fraud_pipeline.features import FEATURE_NAMES


@dataclass(frozen=True)
class ModelBundle:
    model: Any  # any estimator with predict_proba(X) -> (n, 2)
    threshold: float
    version: str
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Fraud probability for each row of `features`."""
        return self.model.predict_proba(features)[:, 1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> ModelBundle:
        if not path.exists():
            raise FileNotFoundError(
                f"No model at {path}. Train one first: python -m fraud_pipeline.train"
            )
        bundle = joblib.load(path)
        if tuple(bundle.feature_names) != FEATURE_NAMES:
            raise ValueError(
                "The model was trained with a different feature list than this code computes. "
                "Retrain it: python -m fraud_pipeline.train"
            )
        return bundle
