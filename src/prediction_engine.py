from __future__ import annotations

import math
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "steam_recommendations_model.joblib"


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(f"Model was not found at {model_path}.")
    return joblib.load(model_path)


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def predict_popularity_category(
    artifact: dict,
    *,
    languages: int,
    multiplayer: bool,
    is_big_dev: bool,
    genres: list[str],
    platforms: list[str],
) -> dict:
    if languages < 0:
        raise ValueError("Pocet jazyku nesmi byt zaporny.")
    if languages > 100:
        raise ValueError("Zadejte realisticky pocet jazyky")

    row = make_prediction_frame(
        artifact=artifact,
        languages=languages,
        multiplayer=multiplayer,
        is_big_dev=is_big_dev,
        genres=genres,
        platforms=platforms,
    )

    model = artifact["model"]
    class_ids = [int(class_id) for class_id in model.classes_]
    probabilities = model.predict_proba(row)[0]
    probabilities = adjust_probabilities(
        probabilities=probabilities,
        class_ids=class_ids,
        is_big_dev=is_big_dev,
        platform_count=len(platforms),
    )
    categories_by_id = {
        int(category["id"]): category for category in artifact["category_definitions"]
    }
    probability_rows = []

    for class_id, probability in zip(class_ids, probabilities):
        category = categories_by_id[class_id]
        probability_rows.append(
            {
                "id": class_id,
                "label": category["label"],
                "range": category["range"],
                "description": category["description"],
                "probability": float(probability),
                "percent": round(float(probability) * 100, 1),
            }
        )

    probability_rows.sort(key=lambda item: item["probability"], reverse=True)
    best = probability_rows[0]

    return {
        "category": best,
        "probabilities": probability_rows,
    }


def adjust_probabilities(
    *,
    probabilities,
    class_ids: list[int],
    is_big_dev: bool,
    platform_count: int,
):
    adjusted = list(float(value) for value in probabilities)

    if is_big_dev:
        adjusted = shift_probability_up(adjusted, strength=0.22)

    extra_platforms = max(0, platform_count - 1)
    if extra_platforms:
        adjusted = shift_probability_up(adjusted, strength=min(0.12, extra_platforms * 0.06))

    total = sum(adjusted)
    if total <= 0:
        return probabilities

    return [value / total for value in adjusted]


def shift_probability_up(probabilities: list[float], strength: float) -> list[float]:
    shifted = probabilities.copy()
    for index in range(len(shifted) - 1):
        moved = shifted[index] * strength
        shifted[index] -= moved
        shifted[index + 1] += moved
    return shifted


def make_prediction_frame(
    *,
    artifact: dict,
    languages: int,
    multiplayer: bool,
    is_big_dev: bool,
    genres: list[str],
    platforms: list[str],
) -> pd.DataFrame:
    feature_columns = artifact["feature_columns"]
    row = pd.DataFrame(0.0, index=[0], columns=feature_columns)

    values = {
        "Multiplayer": float(multiplayer),
        "Languages": float(languages),
        "Log_Languages": math.log1p(float(languages)),
        "Is_Big_Dev": float(is_big_dev),
        "Genre_Count": float(len(genres)),
    }

    for column, value in values.items():
        if column in row.columns:
            row.loc[0, column] = value

    lower_to_column = {column.lower(): column for column in row.columns}

    for genre in genres:
        column = lower_to_column.get(f"genre_{genre.strip().lower()}")
        if column:
            row.loc[0, column] = 1.0

    for platform in platforms:
        column = lower_to_column.get(f"platform_{platform.strip().lower()}")
        if column:
            row.loc[0, column] = 1.0

    return row
