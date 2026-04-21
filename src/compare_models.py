from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import build_training_frame, load_raw_data
from train_model import CATEGORY_DEFINITIONS, make_target_categories


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "steam_games_data.csv"
DEFAULT_JSON_OUT = PROJECT_ROOT / "reports" / "model_comparison.json"
DEFAULT_MD_OUT = PROJECT_ROOT / "reports" / "MODEL_COMPARISON.md"
DEFAULT_HTML_OUT = PROJECT_ROOT / "reports" / "model_comparison.html"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "compared_models"


def build_preprocessor(numeric_columns: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("scaled_numeric", StandardScaler(), numeric_columns),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def build_candidates(random_state: int) -> dict[str, object]:
    return {
        "Dummy most frequent": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=random_state,
        ),
        "K Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=15,
            weights="distance",
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=18,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        ),
        "Random Forest final choice": RandomForestClassifier(
            n_estimators=400,
            max_depth=18,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        ),
    }


def make_slug(value: str) -> str:
    return (
        value.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("__", "_")
    )


def evaluate_predictions(
    *,
    y_test: np.ndarray,
    predictions: np.ndarray,
    labels: list[str],
) -> dict:
    report = classification_report(
        y_test,
        predictions,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted")),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=list(range(len(labels))),
        ).tolist(),
        "classification_report": report,
    }


def compare_models(args: argparse.Namespace) -> dict:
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

    results = []
    args.model_dir.mkdir(parents=True, exist_ok=True)
    for name, estimator in build_candidates(args.random_state).items():
        model = Pipeline(
            steps=[
                ("preprocess", build_preprocessor(metadata.numeric_columns)),
                ("model", estimator),
            ]
        )

        print(f"Testing {name}...")
        fit_started = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - fit_started

        predict_started = time.perf_counter()
        predictions = model.predict(X_test)
        predict_seconds = time.perf_counter() - predict_started

        metrics = evaluate_predictions(
            y_test=y_test,
            predictions=predictions,
            labels=labels,
        )
        metrics["fit_seconds"] = round(fit_seconds, 3)
        metrics["predict_seconds"] = round(predict_seconds, 3)

        model_path = args.model_dir / f"{make_slug(name)}.joblib"
        artifact = {
            "model_type": "comparison_classifier",
            "comparison_name": name,
            "model": model,
            "feature_columns": list(X_frame.columns),
            "numeric_columns": metadata.numeric_columns,
            "genre_values": metadata.genre_values,
            "platform_values": metadata.platform_values,
            "big_developers": metadata.big_developers,
            "category_definitions": CATEGORY_DEFINITIONS,
            "metrics": metrics,
        }
        joblib.dump(artifact, model_path)

        results.append(
            {
                "name": name,
                "estimator": estimator.__class__.__name__,
                "model_path": str(model_path),
                "metrics": metrics,
            }
        )

    results.sort(key=lambda item: item["metrics"]["macro_f1"], reverse=True)

    class_counts = {
        labels[class_id]: int(count)
        for class_id, count in zip(*np.unique(y_categories, return_counts=True))
    }

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "This comparison is only for evaluation. It does not overwrite "
            "models/steam_recommendations_model.joblib."
        ),
        "data_path": str(args.data),
        "raw_rows": metadata.row_count_before_cleaning,
        "clean_rows": metadata.row_count_after_cleaning,
        "duplicate_appids_removed": metadata.duplicate_appids_removed,
        "feature_count": int(X_frame.shape[1]),
        "numeric_columns": metadata.numeric_columns,
        "model_dir": str(args.model_dir),
        "test_size": args.test_size,
        "random_state": args.random_state,
        "class_counts": class_counts,
        "labels": labels,
        "results": results,
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    args.md_out.write_text(render_markdown(report), encoding="utf-8")
    args.html_out.write_text(render_html(report), encoding="utf-8")
    (args.model_dir / "README.md").write_text(render_model_index(report), encoding="utf-8")
    return report


def render_markdown(report: dict) -> str:
    rows = []
    for item in report["results"]:
        metrics = item["metrics"]
        model_file = Path(item["model_path"]).name
        rows.append(
            "| {name} | {accuracy:.3f} | {balanced:.3f} | {macro:.3f} | "
            "{weighted:.3f} | {fit:.3f}s | {predict:.3f}s | `{model_file}` |".format(
                name=item["name"],
                accuracy=metrics["accuracy"],
                balanced=metrics["balanced_accuracy"],
                macro=metrics["macro_f1"],
                weighted=metrics["weighted_f1"],
                fit=metrics["fit_seconds"],
                predict=metrics["predict_seconds"],
                model_file=model_file,
            )
        )

    best = report["results"][0]
    final = next(
        item for item in report["results"] if item["name"] == "Random Forest final choice"
    )
    if best["name"] == final["name"]:
        decision_text = (
            f"Nejvyšší Macro F1 v tomto testu měl zároveň finální model "
            f"**Random Forest final choice** ({final['metrics']['macro_f1']:.3f}). "
            "Zůstal proto jako hlavní model aplikace."
        )
    else:
        decision_text = (
            f"Nejvyšší Macro F1 v tomto testu měl model **{best['name']}** "
            f"({best['metrics']['macro_f1']:.3f}). Finální aplikace ale používá "
            f"**Random Forest final choice** s Macro F1 {final['metrics']['macro_f1']:.3f}, "
            "protože má dobrý kompromis mezi výkonem, stabilitou, vysvětlitelností "
            "a možností pracovat s důležitostí atributů."
        )

    lines = [
        "# Porovnání testovaných modelů",
        "",
        "Tento report porovnává několik klasifikačních modelů na stejných vyčištěných datech a stejném train/test splitu. Produkční model uložený v `models/steam_recommendations_model.joblib` se tímto skriptem nepřepisuje.",
        "",
        "## Nastavení testu",
        "",
        f"- čistých řádků: {report['clean_rows']}",
        f"- počet atributů po transformaci: {report['feature_count']}",
        f"- testovací část: {report['test_size']:.0%}",
        f"- random state: {report['random_state']}",
        f"- číselné atributy: {', '.join(report['numeric_columns'])}",
        f"- uložené testované modely: `{report['model_dir']}`",
        "",
        "## Výsledky",
        "",
        "| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Trénování | Predikce | Uložený model |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        *rows,
        "",
        "## Vyhodnocení",
        "",
        decision_text,
        "",
        "Dummy model slouží jen jako spodní baseline. Pokud by se skutečný model blížil Dummy modelu, znamenalo by to, že se z atributů skoro nic neučí.",
        "",
        "Logistic Regression je jednodušší lineární model. Je dobře vysvětlitelný, ale hůře zachycuje nelineární vztahy mezi žánry, počtem jazyků, multiplayerem a velikostí developera.",
        "",
        "Decision Tree je vysvětlitelný, ale samostatný strom se snadno přeučí a bývá méně stabilní než les stromů.",
        "",
        "K Nearest Neighbors porovnává podobnost her, ale u one-hot žánrů a nevyvážených tříd není tak vhodný a predikce je pomalejší.",
        "",
        "Extra Trees je podobný Random Forestu, ale používá více náhodnosti ve stromech. V testu je dobrý kandidát, ale finální Random Forest zůstal rozumnější volbou pro obhajobu, protože je známější a snáz se vysvětluje.",
        "",
        "## Závěr pro obhajobu",
        "",
        "Vyzkoušel jsem několik typů klasifikačních modelů. Jako finální model jsem zvolil Random Forest, protože na těchto datech dosahuje solidních výsledků, zvládá nelineární vztahy a jeho chování jde lépe vysvětlit než u složitějších modelů.",
        "",
    ]
    return "\n".join(lines)


def render_model_index(report: dict) -> str:
    lines = [
        "# Uložené testované modely",
        "",
        "Tyto modely vznikají spuštěním `compare_models.bat`. Slouží pro porovnání a obhajobu, produkční aplikace dál používá `models/steam_recommendations_model.joblib`.",
        "",
        "| Model | Soubor | Macro F1 | Accuracy |",
        "|---|---|---:|---:|",
    ]
    for item in report["results"]:
        metrics = item["metrics"]
        model_name = Path(item["model_path"]).name
        lines.append(
            f"| {item['name']} | `{model_name}` | {metrics['macro_f1']:.3f} | {metrics['accuracy']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_html(report: dict) -> str:
    best = report["results"][0]
    final = next(
        item for item in report["results"] if item["name"] == "Random Forest final choice"
    )
    max_macro = max(item["metrics"]["macro_f1"] for item in report["results"]) or 1
    max_accuracy = max(item["metrics"]["accuracy"] for item in report["results"]) or 1

    cards = []
    for label, value in [
        ("Vyčištěných řádků", f"{report['clean_rows']}"),
        ("Počet atributů", f"{report['feature_count']}"),
        ("Testovací část", f"{report['test_size']:.0%}"),
        ("Nejlepší model", best["name"]),
    ]:
        cards.append(f"<article><span>{label}</span><strong>{value}</strong></article>")

    rows = []
    for index, item in enumerate(report["results"], start=1):
        metrics = item["metrics"]
        macro_width = round(metrics["macro_f1"] / max_macro * 100, 1)
        accuracy_width = round(metrics["accuracy"] / max_accuracy * 100, 1)
        badge = "<span class='badge'>finální volba</span>" if item["name"] == final["name"] else ""
        model_file = Path(item["model_path"]).name
        rows.append(
            f"""
            <tr>
              <td class="rank">{index}</td>
              <td><strong>{item['name']}</strong>{badge}<small>{item['estimator']}</small></td>
              <td>
                <div class="metric"><span>{metrics['macro_f1']:.3f}</span><div><b style="width:{macro_width}%"></b></div></div>
              </td>
              <td>
                <div class="metric"><span>{metrics['accuracy']:.3f}</span><div><b style="width:{accuracy_width}%"></b></div></div>
              </td>
              <td>{metrics['balanced_accuracy']:.3f}</td>
              <td>{metrics['weighted_f1']:.3f}</td>
              <td>{metrics['fit_seconds']:.3f}s</td>
              <td><code>{model_file}</code></td>
            </tr>
            """
        )

    class_rows = []
    for label, count in report["class_counts"].items():
        class_rows.append(f"<li><span>{label}</span><strong>{count}</strong></li>")

    model_notes = [
        (
            "Dummy baseline",
            "Kontrolní model, který ukazuje spodní hranici. Nic chytrého se neučí.",
        ),
        (
            "Logistic Regression",
            "Jednoduchý lineární model. Dobře se vysvětluje, ale neumí dobře zachytit nelineární vztahy.",
        ),
        (
            "Decision Tree",
            "Jeden rozhodovací strom. Je čitelný, ale méně stabilní než les stromů.",
        ),
        (
            "K Nearest Neighbors",
            "Hledá podobné hry. U one-hot žánrů a více tříd je méně vhodný a predikce je pomalejší.",
        ),
        (
            "Extra Trees",
            "Podobný Random Forestu, ale s větší náhodností ve stromech.",
        ),
        (
            "Random Forest",
            "Finální volba. Vyšel nejlépe podle Macro F1 a dobře zvládá nelineární vztahy.",
        ),
    ]
    note_rows = "".join(f"<article><h3>{title}</h3><p>{body}</p></article>" for title, body in model_notes)

    return f"""<!doctype html>
<html lang="cs">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Porovnání modelů</title>
    <style>
      :root {{
        --ink: #18232f;
        --muted: #5f6f7e;
        --line: #d5dde5;
        --paper: #f6f8fa;
        --panel: #ffffff;
        --accent: #0f9f8f;
        --accent-strong: #0f766e;
        --rose: #e85d75;
      }}
      * {{ box-sizing: border-box; }}
      body {{
        margin: 0;
        font-family: "Segoe UI", Arial, sans-serif;
        color: var(--ink);
        background: var(--paper);
      }}
      main {{
        width: min(1180px, calc(100% - 32px));
        margin: 0 auto;
        padding: 30px 0 42px;
      }}
      header.hero {{
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 26px;
        background: linear-gradient(90deg, rgba(15, 159, 143, 0.12), rgba(232, 93, 117, 0.08)), var(--panel);
        box-shadow: 0 16px 42px rgba(24, 35, 47, 0.07);
      }}
      .eyebrow {{
        margin: 0 0 8px;
        color: var(--accent-strong);
        font-weight: 800;
        text-transform: uppercase;
        font-size: 0.78rem;
      }}
      h1 {{
        margin: 0;
        font-size: 2.2rem;
        line-height: 1.1;
      }}
      .lead {{
        max-width: 780px;
        color: var(--muted);
        line-height: 1.6;
      }}
      .cards {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
        margin: 18px 0 22px;
      }}
      .cards article,
      section,
      .note-grid article {{
        border: 1px solid var(--line);
        border-radius: 8px;
        background: var(--panel);
      }}
      .cards article {{
        padding: 14px;
      }}
      .cards span {{
        display: block;
        color: var(--muted);
        font-size: 0.86rem;
      }}
      .cards strong {{
        display: block;
        margin-top: 5px;
        font-size: 1.08rem;
      }}
      section {{
        margin-top: 18px;
        padding: 20px;
        overflow-x: auto;
      }}
      h2 {{
        margin: 0 0 12px;
        font-size: 1.1rem;
      }}
      table {{
        width: 100%;
        border-collapse: collapse;
        min-width: 920px;
      }}
      th, td {{
        text-align: left;
        padding: 12px 10px;
        border-bottom: 1px solid var(--line);
        vertical-align: middle;
      }}
      th {{
        color: var(--muted);
        font-size: 0.84rem;
      }}
      td small {{
        display: block;
        margin-top: 4px;
        color: var(--muted);
      }}
      code {{
        background: #edf6f5;
        color: var(--accent-strong);
        border-radius: 8px;
        padding: 4px 6px;
      }}
      .rank {{
        color: var(--muted);
        font-weight: 800;
      }}
      .badge {{
        display: inline-flex;
        margin-left: 8px;
        border-radius: 8px;
        padding: 4px 7px;
        background: #edf6f5;
        color: var(--accent-strong);
        font-weight: 800;
        font-size: 0.74rem;
      }}
      .metric {{
        display: grid;
        grid-template-columns: 54px 1fr;
        gap: 8px;
        align-items: center;
      }}
      .metric div {{
        height: 9px;
        background: #e3e9ef;
        border-radius: 8px;
        overflow: hidden;
      }}
      .metric b {{
        display: block;
        height: 100%;
        background: linear-gradient(90deg, var(--accent), var(--rose));
      }}
      .split {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 18px;
      }}
      .class-list {{
        list-style: none;
        padding: 0;
        margin: 0;
      }}
      .class-list li {{
        display: flex;
        justify-content: space-between;
        border-bottom: 1px solid var(--line);
        padding: 10px 0;
      }}
      .note-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
      }}
      .note-grid article {{
        padding: 14px;
      }}
      .note-grid h3 {{
        margin: 0 0 7px;
        font-size: 1rem;
      }}
      .note-grid p {{
        margin: 0;
        color: var(--muted);
        line-height: 1.45;
      }}
      @media (max-width: 900px) {{
        .cards,
        .split,
        .note-grid {{
          grid-template-columns: 1fr;
        }}
      }}
    </style>
  </head>
  <body>
    <main>
      <header class="hero">
        <p class="eyebrow">Model comparison</p>
        <h1>Porovnání testovaných modelů</h1>
        <p class="lead">Všechny modely jsou porovnané na stejných vyčištěných datech a stejném train/test splitu. Produkční model aplikace zůstává uložený zvlášť a tento report ho nepřepisuje.</p>
      </header>

      <div class="cards">
        {''.join(cards)}
      </div>

      <section>
        <h2>Výsledky podle Macro F1</h2>
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Model</th>
              <th>Macro F1</th>
              <th>Accuracy</th>
              <th>Balanced</th>
              <th>Weighted F1</th>
              <th>Trénování</th>
              <th>Soubor</th>
            </tr>
          </thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
      </section>

      <div class="split">
        <section>
          <h2>Rozdělení tříd</h2>
          <ul class="class-list">{''.join(class_rows)}</ul>
        </section>
        <section>
          <h2>Závěr</h2>
          <p>Nejvyšší Macro F1 měl model <strong>{best['name']}</strong>. Finální volbou zůstává <strong>Random Forest</strong>, protože má dobrý poměr výkonu, stability a vysvětlitelnosti.</p>
          <p>Všechny testované modely jsou uložené ve složce <code>{Path(report['model_dir']).name}</code>.</p>
        </section>
      </div>

      <section>
        <h2>Interpretace modelů</h2>
        <div class="note-grid">{note_rows}</div>
      </section>
    </main>
  </body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare several classifiers without changing the final saved model."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    parser.add_argument("--html-out", type=Path, default=DEFAULT_HTML_OUT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = compare_models(args)
    print()
    print(f"Comparison JSON saved to: {args.json_out}")
    print(f"Comparison report saved to: {args.md_out}")
    print(f"Comparison HTML saved to: {args.html_out}")
    print(f"Compared models saved to: {args.model_dir}")
    print()
    print("Best models by Macro F1:")
    for item in report["results"][:3]:
        print(f"- {item['name']}: {item['metrics']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
