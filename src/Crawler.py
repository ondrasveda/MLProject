from __future__ import annotations

import csv
import random
import time
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILE = PROJECT_ROOT / "data" / "steam_games_data.csv"
APP_DETAILS_URL = "https://store.steampowered.com/api/appdetails"
STEAMSPY_URL = "https://steamspy.com/api.php?request=all&page={page}"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SchoolProject/1.0"
}
    

def get_processed_appids() -> set[int]:
    processed: set[int] = set()
    if not OUTPUT_FILE.exists():
        return processed

    with OUTPUT_FILE.open(mode="r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        next(reader, None)
        for row in reader:
            if row:
                processed.add(int(row[0]))

    return processed


def fetch_all_appids(page_count: int = 20) -> list[int]:
    print("Downloading Steam app ids from SteamSpy...")
    appids: list[int] = []

    for page in range(page_count):
        print(f"Loading app id page {page + 1}/{page_count}...")
        url = STEAMSPY_URL.format(page=page)

        for attempt in range(3):
            try:
                response = requests.get(url, headers=HEADERS, timeout=15)
                if response.status_code == 200:
                    data = response.json()
                    appids.extend(int(appid) for appid in data.keys())
                    break

                print(
                    f"SteamSpy returned {response.status_code}; "
                    f"retry {attempt + 1}/3."
                )
            except requests.RequestException as exc:
                print(f"Network error: {exc}. Retrying...")

            time.sleep(3)

        time.sleep(1)

    random.shuffle(appids)
    return appids


def fetch_game_detail(appid: int) -> dict | None:
    params = {"appids": appid, "cc": "de", "l": "english"}
    response = requests.get(APP_DETAILS_URL, params=params, headers=HEADERS, timeout=20)

    if response.status_code == 429:
        print("Steam rate limit reached. Waiting 30 seconds...")
        time.sleep(30)
        return None

    if response.status_code != 200:
        return None

    data = response.json()
    app_data = data.get(str(appid), {})
    if not app_data.get("success"):
        return None

    detail = app_data.get("data", {})
    if detail.get("type") != "game":
        return None

    return detail


def extract_game_row(appid: int, app_data: dict) -> list:
    is_free = app_data.get("is_free", False)
    price = 0.0
    if not is_free and "price_overview" in app_data:
        price = app_data["price_overview"].get("final", 0) / 100.0

    platforms_dict = app_data.get("platforms", {})
    platforms = [
        platform for platform, is_supported in platforms_dict.items() if is_supported
    ]

    categories = [
        category.get("description", "") for category in app_data.get("categories", [])
    ]
    multiplayer = int(
        any("Multi-player" in category or "Co-op" in category for category in categories)
    )

    languages = app_data.get("supported_languages", "")
    language_count = len(languages.split(",")) if languages else 0

    developers = ", ".join(app_data.get("developers", []))
    genres = ", ".join(
        genre.get("description", "") for genre in app_data.get("genres", [])
    )
    recommendations = app_data.get("recommendations", {}).get("total", 0)

    return [
        appid,
        app_data.get("name", "Unknown"),
        price,
        int(is_free),
        ", ".join(platforms),
        multiplayer,
        language_count,
        developers,
        genres,
        recommendations,
    ]


def main() -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    processed_ids = get_processed_appids()
    print(f"Found {len(processed_ids)} already processed games.")

    appids = fetch_all_appids()
    print(f"Prepared {len(appids)} app ids.")

    file_exists = OUTPUT_FILE.exists()

    with OUTPUT_FILE.open(mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(
                [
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
                ]
            )

        limit = 30000
        attempts = 0
        added = 0

        print("Downloading Steam game details. Press Ctrl+C to stop safely.")

        for appid in appids:
            if attempts >= limit:
                break
            if appid in processed_ids:
                continue

            attempts += 1

            try:
                app_data = fetch_game_detail(appid)
                if app_data is None:
                    time.sleep(1.5)
                    continue

                row = extract_game_row(appid, app_data)
                writer.writerow(row)
                added += 1

                if added % 10 == 0:
                    file.flush()

                print(
                    f"[{added}] Saved: {row[1]} "
                    f"(ID: {appid}) | Recommendations: {row[-1]}"
                )
            except Exception as exc:
                print(f"[{appid}] Error: {exc}")

            time.sleep(1.5)

    print(f"Done. Added {added} new games. Data file: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
