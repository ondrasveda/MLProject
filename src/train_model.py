from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import load_raw_data, build_training_frame


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "steam_games_data.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "steam_recommendations_model.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"

CATEGORY_DEFINITIONS = [
    {
        "id": 0,
        "label": "Velmi nizky potencial",
        "range": "0-99 doporuceni",
        "description": "Hra pravdepodobne skoro neziska viditelnost.",
    },
    {
        "id": 1,
        "label": "Nizky potencial",
        "range": "100-999 doporuceni",
        "description": "Mensi hra s omezenou komunitou.",
    },
    {
        "id": 2,
        "label": "Stredni potencial",
        "range": "1 000-9 999 doporuceni",
        "description": "Hra ma sanci na solidni viditelnost.",
    },
    {
        "id": 3,
        "label": "Vysoky potencial",
        "range": "10 000+ doporuceni",
        "description": "Hra ma sanci na znacny uspech.",
    },
]


def make_target_categories(recommendations) -> np.ndarray:
    values = np.asarray(recommendations, dtype=float)
    return np.select(
        [
            values <= 99,
            values <= 999,
            values <= 9999,
            values >= 10000,
        ],
        [0, 1, 2, 3],
    ).astype(int)


def build_model(
    *,
    numeric_columns: list[str],
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    random_state: int,
) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("scaled_numeric", StandardScaler(), numeric_columns),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )

    forest = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        class_weight="balanced_subsample",
        n_jobs=1,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", forest),
        ]
    )


def get_feature_importance(model: Pipeline, limit: int = 15):
    preprocessor = model.named_steps["preprocess"]
    forest = model.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    importances = forest.feature_importances_
    order = np.argsort(importances)[::-1][:limit]

    return [
        {
            "feature": str(feature_names[index]),
            "importance": float(importances[index]),
        }
        for index in order
    ]


def evaluate_model(y_test: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted")),
        "confusion_matrix": confusion_matrix(
            y_test,
            y_pred,
            labels=list(range(len(labels))),
        ).tolist(),
        "classification_report": report,
    }


def train(args: argparse.Namespace) -> dict:
    raw_data = load_raw_data(str(args.data))
    X_frame, y_recommendations, metadata = build_training_frame(raw_data)
    y_categories = make_target_categories(y_recommendations)
    labels = [category["label"] for category in CATEGORY_DEFINITIONS]

    X_train, X_test, y_train, y_test = train_test_split(
        X_frame,
        y_categories,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y_categories,
    )

    model = build_model(
        numeric_columns=metadata.numeric_columns,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_state,
    )

    print("Training RandomForestClassifier...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = evaluate_model(y_test, predictions, labels)
    class_counts = {
        labels[class_id]: int(count)
        for class_id, count in zip(*np.unique(y_categories, return_counts=True))
    }
    metrics.update(
        {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "raw_rows": metadata.row_count_before_cleaning,
            "clean_rows": metadata.row_count_after_cleaning,
            "duplicate_appids_removed": metadata.duplicate_appids_removed,
            "test_size": args.test_size,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "feature_count": int(X_frame.shape[1]),
            "big_developer_count": int(len(metadata.big_developers)),
            "class_counts": class_counts,
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "min_samples_leaf": args.min_samples_leaf,
            "random_state": args.random_state,
            "model_type": "random_forest_popularity_classifier",
            "top_feature_importance": get_feature_importance(model),
        }
    )

    artifact = {
        "model_type": "random_forest_popularity_classifier",
        "model": model,
        "feature_columns": metadata.feature_columns,
        "numeric_columns": metadata.numeric_columns,
        "genre_values": metadata.genre_values,
        "platform_values": metadata.platform_values,
        "big_developers": metadata.big_developers,
        "category_definitions": CATEGORY_DEFINITIONS,
        "metrics": metrics,
    }

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifact, args.model_out)
    args.metrics_out.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a RandomForestClassifier for Steam popularity categories."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-depth", type=int, default=18)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = train(args)

    print()
    print("Done.")
    print(f"Model saved to: {args.model_out}")
    print(f"Metrics saved to: {args.metrics_out}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
