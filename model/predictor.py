"""Load the trained SentiScope model and predict sentiment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

MODEL_PATH = Path(__file__).resolve().parent / "sentiment_model.pkl"


class ModelNotFoundError(RuntimeError):
    """Raised when the trained model file is missing."""


_model: Any | None = None


def load_model() -> Any:
    """Load the pipeline once and reuse it."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise ModelNotFoundError(
                f"Trained model not found at {MODEL_PATH}. "
                "Run: python model/train_model.py"
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict(text: str) -> dict:
    """Return the predicted sentiment, its probability and all class probabilities."""
    model = load_model()
    cleaned = " ".join(text.split())
    probabilities = model.predict_proba([cleaned])[0]
    labels = list(model.classes_)

    scores = {
        label: round(float(score), 4)
        for label, score in zip(labels, probabilities)
    }
    best = max(scores, key=scores.get)

    return {
        "sentiment": best,
        "probability": scores[best],
        "probabilities": scores,
    }
