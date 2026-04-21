from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


TARGET_COLUMN = "Recommendations"

NUMERIC_COLUMNS = [
    "Multiplayer",
    "Languages",
    "Log_Languages",
    "Is_Big_Dev",
    "Genre_Count",
]

REQUIRED_COLUMNS = {
    "AppID",
    "Name",
    "Price_EUR",
    "Is_Free",
    "Platforms",
    "Multiplayer",
    "Languages",
    "Developers",
    "Genres",
    "Recommendations",
}


@dataclass(frozen=True)
class FeatureMetadata:
    feature_columns: list[str]
    numeric_columns: list[str]
    genre_values: list[str]
    platform_values: list[str]
    big_developers: list[str]
    row_count_before_cleaning: int
    row_count_after_cleaning: int
    duplicate_appids_removed: int


def load_raw_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
    return df


def clean_raw_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    original_rows = len(df)
    duplicate_appids = int(df["AppID"].duplicated().sum())

    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates(subset=["AppID"], keep="first")

    for column in ["Price_EUR", "Is_Free", "Multiplayer", "Languages", TARGET_COLUMN]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned["Developers"] = cleaned["Developers"].fillna("Unknown").astype(str).str.strip()
    cleaned["Genres"] = cleaned["Genres"].fillna("").astype(str).str.strip()
    cleaned["Platforms"] = cleaned["Platforms"].fillna("").astype(str).str.strip()

    cleaned = cleaned.dropna(
        subset=["Price_EUR", "Is_Free", "Multiplayer", "Languages", TARGET_COLUMN]
    )

    cleaned = cleaned[
        (cleaned["Price_EUR"] >= 0)
        & (cleaned["Languages"] >= 0)
        & (cleaned[TARGET_COLUMN] >= 0)
    ]

    cleaned["Is_Free"] = cleaned["Is_Free"].clip(0, 1).astype(int)
    cleaned["Multiplayer"] = cleaned["Multiplayer"].clip(0, 1).astype(int)
    cleaned["Languages"] = cleaned["Languages"].astype(int)
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    stats = {
        "row_count_before_cleaning": original_rows,
        "row_count_after_cleaning": len(cleaned),
        "duplicate_appids_removed": duplicate_appids,
    }

    return cleaned.reset_index(drop=True), stats


def build_training_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, FeatureMetadata]:
    cleaned, stats = clean_raw_data(df)
    developer_counts = cleaned["Developers"].value_counts().to_dict()
    developer_max_recommendations = cleaned.groupby("Developers")[TARGET_COLUMN].max()
    big_developers = sorted(
        developer
        for developer, game_count in developer_counts.items()
        if game_count >= 5 and developer_max_recommendations.get(developer, 0) >= 10000
    )

    feature_source = cleaned.copy()
    feature_source["Is_Big_Dev"] = feature_source["Developers"].isin(big_developers).astype(int)
    feature_source = add_derived_numeric_features(feature_source)

    genre_features = _make_multi_hot_features(feature_source["Genres"], "Genre_")
    platform_features = _make_multi_hot_features(feature_source["Platforms"], "Platform_")

    X = pd.concat(
        [feature_source[NUMERIC_COLUMNS], genre_features],
        axis=1,
    )
    X = X.loc[:, ~X.columns.duplicated()]
    y = feature_source[TARGET_COLUMN].astype(float)

    metadata = FeatureMetadata(
        feature_columns=list(X.columns),
        numeric_columns=NUMERIC_COLUMNS.copy(),
        genre_values=_strip_prefix(genre_features.columns, "Genre_"),
        platform_values=_strip_prefix(platform_features.columns, "Platform_"),
        big_developers=big_developers,
        row_count_before_cleaning=stats["row_count_before_cleaning"],
        row_count_after_cleaning=stats["row_count_after_cleaning"],
        duplicate_appids_removed=stats["duplicate_appids_removed"],
    )

    return X, y, metadata


def add_derived_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    with_features = df.copy()
    with_features["Log_Languages"] = np.log1p(with_features["Languages"])
    with_features["Genre_Count"] = with_features["Genres"].apply(_count_list_values)
    return with_features


def _make_multi_hot_features(series: pd.Series, prefix: str) -> pd.DataFrame:
    values = series.fillna("").astype(str)
    features = values.str.get_dummies(sep=", ").add_prefix(prefix)
    return features.astype(int)


def _count_list_values(value: str) -> int:
    return len([part for part in str(value).split(", ") if part.strip()])


def _strip_prefix(columns: Iterable[str], prefix: str) -> list[str]:
    return sorted(column.removeprefix(prefix) for column in columns)
