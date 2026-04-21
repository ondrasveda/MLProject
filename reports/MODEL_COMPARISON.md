# Porovnání testovaných modelů

Tento report porovnává několik klasifikačních modelů na stejných vyčištěných datech a stejném train/test splitu. Produkční model uložený v `models/steam_recommendations_model.joblib` se tímto skriptem nepřepisuje.

## Nastavení testu

- čistých řádků: 16615
- počet atributů po transformaci: 33
- testovací část: 20%
- random state: 42
- číselné atributy: Multiplayer, Languages, Log_Languages, Is_Big_Dev, Genre_Count
- uložené testované modely: `C:\Programovani\Webovky\MLProject\models\compared_models`

## Výsledky

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Trénování | Predikce | Uložený model |
|---|---:|---:|---:|---:|---:|---:|---|
| Random Forest final choice | 0.496 | 0.495 | 0.465 | 0.486 | 7.289s | 0.439s | `random_forest_final_choice.joblib` |
| Extra Trees | 0.484 | 0.501 | 0.455 | 0.476 | 2.533s | 0.169s | `extra_trees.joblib` |
| Decision Tree | 0.482 | 0.505 | 0.449 | 0.473 | 0.044s | 0.004s | `decision_tree.joblib` |
| K Nearest Neighbors | 0.476 | 0.432 | 0.442 | 0.471 | 0.009s | 0.386s | `k_nearest_neighbors.joblib` |
| Logistic Regression | 0.472 | 0.504 | 0.439 | 0.461 | 0.676s | 0.004s | `logistic_regression.joblib` |
| Dummy most frequent | 0.343 | 0.250 | 0.128 | 0.175 | 0.018s | 0.003s | `dummy_most_frequent.joblib` |

## Vyhodnocení

Nejvyšší Macro F1 v tomto testu měl zároveň finální model **Random Forest final choice** (0.465). Zůstal proto jako hlavní model aplikace.

Dummy model slouží jen jako spodní baseline. Pokud by se skutečný model blížil Dummy modelu, znamenalo by to, že se z atributů skoro nic neučí.

Logistic Regression je jednodušší lineární model. Je dobře vysvětlitelný, ale hůře zachycuje nelineární vztahy mezi žánry, počtem jazyků, multiplayerem a velikostí developera.

Decision Tree je vysvětlitelný, ale samostatný strom se snadno přeučí a bývá méně stabilní než les stromů.

K Nearest Neighbors porovnává podobnost her, ale u one-hot žánrů a nevyvážených tříd není tak vhodný a predikce je pomalejší.

Extra Trees je podobný Random Forestu, ale používá více náhodnosti ve stromech. V testu je dobrý kandidát, ale finální Random Forest zůstal rozumnější volbou pro obhajobu, protože je známější a snáz se vysvětluje.

## Závěr pro obhajobu

Vyzkoušel jsem několik typů klasifikačních modelů. Jako finální model jsem zvolil Random Forest, protože na těchto datech dosahuje solidních výsledků, zvládá nelineární vztahy a jeho chování jde lépe vysvětlit než u složitějších modelů.
