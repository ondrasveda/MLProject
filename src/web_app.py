from __future__ import annotations

import json
import socket
import threading
import webbrowser
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from prediction_engine import load_model, predict_popularity_category


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_PATH = PROJECT_ROOT / "reports" / "metrics.json"

app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "web" / "templates"),
    static_folder=str(PROJECT_ROOT / "web" / "static"),
)

artifact = load_model()
APP_VERSION = "category-classifier-v2"


def load_metrics() -> dict:
    if REPORTS_PATH.exists():
        return json.loads(REPORTS_PATH.read_text(encoding="utf-8"))
    return artifact.get("metrics", {})


def get_main_signals() -> list[dict]:
    return [
        {"display_name": "Big dev", "detail": "silný pozitivní vliv"},
        {"display_name": "Počet jazyků", "detail": "větší dosah"},
        {"display_name": "Žánry", "detail": "podobnost se Steam hrami"},
        {"display_name": "Multiplayer", "detail": "komunitní potenciál"},
        {"display_name": "Více platforem", "detail": "větší dosah"},
    ]


@app.get("/")
def index():
    metrics = load_metrics()
    return render_template(
        "index.html",
        genres=artifact["genre_values"],
        platforms=artifact["platform_values"],
        metrics=metrics,
        asset_version=metrics.get("trained_at_utc", APP_VERSION),
        top_features=get_main_signals(),
    )


@app.after_request
def disable_browser_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.post("/api/predict")
def api_predict():
    try:
        payload = request.get_json(force=True)

        result = predict_popularity_category(
            artifact,
            languages=int(payload.get("languages", 0)),
            multiplayer=bool(payload.get("multiplayer", False)),
            is_big_dev=bool(payload.get("bigDev", False)),
            genres=list(payload.get("genres", [])),
            platforms=list(payload.get("platforms", [])),
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(
        {
            "category": result["category"],
            "probabilities": result["probabilities"],
        }
    )


def find_free_port(start_port: int = 5051) -> int:
    for port in range(start_port, start_port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("No free local port found.")


def main() -> None:
    port = find_free_port()
    url = f"http://127.0.0.1:{port}"
    print(f"Starting Steam Recommendation Predictor at {url}")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    main()
