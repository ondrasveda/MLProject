from __future__ import annotations

import argparse
from pathlib import Path

from prediction_engine import (
    DEFAULT_MODEL_PATH,
    load_model,
    parse_csv,
    predict_popularity_category,
)


def yes_no_to_bool(value: str) -> bool:
    normalized = value.strip().lower()
    return normalized in {"1", "a", "ano", "y", "yes"}


def ask(prompt: str, default: str) -> str:
    value = input(f"{prompt} [{default}]: ").strip()
    return value or default


def collect_interactive_args(args: argparse.Namespace, artifact: dict) -> argparse.Namespace:
    print("Steam Recommendation Predictor")
    print("Model radi hru do kategorie popularity. Cena neni vstupem finalniho modelu.")
    print("Free-to-play hru zadej pres zanr 'Free To Play', pokud ho ma Steam v zanrech.")
    print()

    if args.show_options:
        print("Dostupne zanry:")
        print(", ".join(artifact["genre_values"]))
        print()
        print("Dostupne platformy:")
        print(", ".join(artifact["platform_values"]))
        print()

    args.languages = int(ask("Pocet podporovanych jazyku", str(args.languages or 5)))
    args.multiplayer = int(
        yes_no_to_bool(
            ask("Ma multiplayer nebo co-op? ano/ne", "ano" if args.multiplayer else "ne")
        )
    )
    args.big_dev = int(
        yes_no_to_bool(
            ask("Je developer big dev? ano/ne", "ano" if args.big_dev else "ne")
        )
    )
    args.genres = ask("Zanry oddelene carkou", args.genres or "Action, Indie")
    args.platforms = ask("Platformy oddelene carkou", args.platforms or "windows")
    return args


def predict(args: argparse.Namespace) -> int:
    artifact = load_model(args.model)

    if args.interactive:
        args = collect_interactive_args(args, artifact)

    return predict_popularity_category(
        artifact,
        languages=args.languages,
        multiplayer=bool(args.multiplayer),
        is_big_dev=bool(args.big_dev),
        genres=parse_csv(args.genres or ""),
        platforms=parse_csv(args.platforms or ""),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict the Steam popularity category for a game."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--languages", type=int)
    parser.add_argument("--multiplayer", type=int, choices=[0, 1], default=0)
    parser.add_argument("--big-dev", type=int, choices=[0, 1], default=0)
    parser.add_argument("--genres", type=str, default="Action, Indie")
    parser.add_argument("--platforms", type=str, default="windows")
    parser.add_argument("--show-options", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.languages is None:
        args.interactive = True

    result = predict(args)
    category = result["category"]
    print()
    print(f"Kategorie: {category['label']} ({category['range']})")
    print(f"Jistota modelu: {category['percent']} %")
    print()
    print("Pravdepodobnosti:")
    for row in result["probabilities"]:
        print(f"- {row['label']}: {row['percent']} %")


if __name__ == "__main__":
    main()
