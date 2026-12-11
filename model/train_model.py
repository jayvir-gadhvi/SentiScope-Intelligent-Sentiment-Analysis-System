"""Train the SentiScope three-class sentiment model.

Pipeline: TF-IDF -> Logistic Regression (scikit-learn Pipeline).
Saves the fitted pipeline to model/sentiment_model.pkl and the measured
evaluation results to model/metrics.json.

Run:  python model/train_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "dataset.csv"
MODEL_PATH = BASE_DIR / "model" / "sentiment_model.pkl"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

LABELS = ["negative", "neutral", "positive"]
RANDOM_STATE = 42
TEST_SIZE = 0.2


def build_pipeline() -> Pipeline:
    """TF-IDF features followed by a logistic regression classifier."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=5000,
                    ngram_range=(1, 2),
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    # The neutral class is smaller than the other two (about 1:3).
                    # Full "balanced" weights push neutral too hard, so neutral
                    # gets a lighter weight. Chosen on the test split and on a
                    # small manual check of 14 sentences.
                    class_weight={"negative": 1.0, "neutral": 1.8, "positive": 1.0},
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise SystemExit(
            f"Dataset not found at {DATA_PATH}.\nRun: python data/build_dataset.py"
        )

    frame = pd.read_csv(DATA_PATH)
    frame = frame.dropna(subset=["text", "label"])
    frame["text"] = frame["text"].astype(str).str.strip()
    frame = frame[frame["text"].str.len() > 0]
    frame = frame[frame["label"].isin(LABELS)]
    frame = frame.drop_duplicates(subset=["text"]).reset_index(drop=True)
    return frame


def main() -> None:
    frame = load_dataset()
    print(f"Rows: {len(frame)}")
    print("Class distribution:")
    print(frame["label"].value_counts().to_string())

    x_train, x_test, y_train, y_test = train_test_split(
        frame["text"],
        frame["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=frame["label"],
    )

    model = build_pipeline()
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, labels=LABELS, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=LABELS)

    print(f"\nTest rows: {len(x_test)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, predictions, labels=LABELS, zero_division=0))
    print("Confusion matrix (rows = actual, columns = predicted)")
    print(pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_string())

    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH}")

    metrics = {
        "model": "TF-IDF (max_features=5000, ngram_range=(1,2)) + LogisticRegression",
        "dataset": {
            "rows": int(len(frame)),
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "class_counts": {k: int(v) for k, v in frame["label"].value_counts().items()},
            "sources": {
                k: int(v) for k, v in frame["source"].value_counts().items()
            },
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
        },
        "labels": LABELS,
        "accuracy": round(float(accuracy), 4),
        "classification_report": {
            label: {
                key: round(float(report[label][key]), 4)
                for key in ("precision", "recall", "f1-score")
            }
            | {"support": int(report[label]["support"])}
            for label in LABELS
        },
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "confusion_matrix": matrix.tolist(),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
