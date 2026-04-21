# Uložené testované modely

Tyto modely vznikají spuštěním `compare_models.bat`. Slouží pro porovnání a obhajobu, produkční aplikace dál používá `models/steam_recommendations_model.joblib`.

| Model | Soubor | Macro F1 | Accuracy |
|---|---|---:|---:|
| Random Forest final choice | `random_forest_final_choice.joblib` | 0.465 | 0.496 |
| Extra Trees | `extra_trees.joblib` | 0.455 | 0.484 |
| Decision Tree | `decision_tree.joblib` | 0.449 | 0.482 |
| K Nearest Neighbors | `k_nearest_neighbors.joblib` | 0.442 | 0.476 |
| Logistic Regression | `logistic_regression.joblib` | 0.439 | 0.472 |
| Dummy most frequent | `dummy_most_frequent.joblib` | 0.128 | 0.343 |
