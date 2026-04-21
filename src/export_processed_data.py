from __future__ import annotations

import json
from pathlib import Path

from features import build_training_frame, load_raw_data
from train_model import CATEGORY_DEFINITIONS, make_target_categories


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "steam_games_data.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed_training_data.csv"
PROCESSED_METADATA_PATH = PROJECT_ROOT / "data" / "processed_training_metadata.json"


def main() -> None:
    raw_data = load_raw_data(str(RAW_DATA_PATH))
    X_frame, y_recommendations, metadata = build_training_frame(raw_data)
    y_categories = make_target_categories(y_recommendations)

    processed = X_frame.copy()
    processed["Recommendations"] = y_recommendations.astype(int)
    processed["Popularity_Category_Id"] = y_categories
    processed["Popularity_Category"] = [
        CATEGORY_DEFINITIONS[class_id]["label"] for class_id in y_categories
    ]

    processed.to_csv(PROCESSED_DATA_PATH, index=False, encoding="utf-8")

    metadata_payload = {
        "raw_data_path": str(RAW_DATA_PATH),
        "processed_data_path": str(PROCESSED_DATA_PATH),
        "row_count_before_cleaning": metadata.row_count_before_cleaning,
        "row_count_after_cleaning": metadata.row_count_after_cleaning,
        "duplicate_appids_removed": metadata.duplicate_appids_removed,
        "feature_count": len(metadata.feature_columns),
        "numeric_columns": metadata.numeric_columns,
        "target_columns": [
            "Recommendations",
            "Popularity_Category_Id",
            "Popularity_Category",
        ],
    }
    PROCESSED_METADATA_PATH.write_text(
        json.dumps(metadata_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Processed data saved to: {PROCESSED_DATA_PATH}")
    print(f"Metadata saved to: {PROCESSED_METADATA_PATH}")
    print(f"Rows: {len(processed)}")
    print(f"Columns: {len(processed.columns)}")


if __name__ == "__main__":
    main()
