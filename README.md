# Steam Recommendation Predictor

Projekt klasifikuje očekávanou Steam popularitu hry podle údajů o hře: počet jazyků, multiplayer, platformy, žánry a rozdělení developera na `small dev` / `big dev`.

Cenu a informaci `Is_Free` crawler pořád ukládá jako součást původních reálných dat. Ve finálním modelu ale nejsou použité, protože testování ukázalo, že cena fungovala jako zavádějící proxy pro velikost hry. Drahé hry tak někdy vycházely lépe jen proto, že v datech často patří větším studiím. Free-to-play hra se v aplikaci zadává výběrem žánru `Free To Play`, pokud ho má hra na Steamu uvedený.

Model je klasifikační model. Cílové třídy jsou vytvořené ze sloupce `Recommendations`, tedy z hodnoty `recommendations.total` ze Steam Store API.

## Jak spustit bez IDE

Na Windows stačí použít dávkové soubory v kořenové složce projektu.

1. Poprvé spusť `setup.bat`.
2. Pro natrénování modelu spusť `train.bat`.
3. Pro použití aplikace spusť `start.bat`.
4. Pro porovnání testovaných modelů spusť `compare_models.bat`.

`start.bat` spustí lokální webovou aplikaci s formulářem a otevře ji v prohlížeči. Pokud už existuje soubor `models/steam_recommendations_model.joblib`, aplikace ho rovnou načte.

Ruční spuštění z terminálu:

```bat
.venv\Scripts\python.exe src\train_model.py
.venv\Scripts\python.exe src\predict.py --languages 8 --multiplayer 1 --big-dev 1 --genres "Action, Adventure" --platforms "windows"
```

## Data

Data jsou uložená v `data/steam_games_data.csv`. Dataset má 16 748 řádků a 10 původních sloupců:

- `AppID`
- `Name`
- `Price_EUR`
- `Is_Free`
- `Platforms`
- `Multiplayer`
- `Languages`
- `Developers`
- `Genres`
- `Recommendations`

Data byla sesbírána vlastním crawlerem `src/Crawler.py`. Crawler nejdřív získá seznam AppID ze SteamSpy API a potom pro každou hru stahuje detail z veřejného Steam Store API. Do datasetu ukládá jen záznamy, kde Steam vrátí detail typu `game`.

Podrobnější popis původu dat je v `docs/DATA.md`.

## Předzpracování

Před trénováním probíhá:

- kontrola povinných sloupců,
- odstranění duplicit podle `AppID`,
- převod číselných sloupců na čísla,
- doplnění chybějícího developera na `Unknown`,
- odstranění řádků s neplatnými číselnými hodnotami,
- vytvoření atributu `Is_Big_Dev`,
- vytvoření atributů `Genre_Count` a `Log_Languages`,
- one-hot encoding žánrů,
- škálování číselných atributů pomocí průměru a směrodatné odchylky z trénovací části dat.

Finální trénovací atributy jsou `Multiplayer`, `Languages`, `Log_Languages`, `Is_Big_Dev`, `Genre_Count` a one-hot sloupce žánrů. Konkrétní platformy nejsou použité jako ML sloupce, protože při testování vytvářely zavádějící korelace. Aplikace je používá až po predikci jako jednoduchou reach korekci: více podporovaných platforem nemá výsledek zhoršit.

Rozdělení `small dev` / `big dev` odpovídá původnímu preprocessing notebooku: developer je `big dev`, pokud má v nasbíraném datasetu alespoň 5 her a alespoň jedna jeho hra má 10 000 nebo více doporučení.

## Model

Trénovací skript `src/train_model.py` používá:

- `RandomForestClassifier` z knihovny scikit-learn,
- čtyři třídy popularity: `0-99`, `100-999`, `1 000-9 999`, `10 000+` doporučení,
- rozdělení dat na 80 % trénovací a 20 % testovací část,
- metriky accuracy, balanced accuracy, macro F1 a confusion matrix.

Po trénování vzniknou soubory:

- `models/steam_recommendations_model.joblib`
- `reports/metrics.json`

Porovnání dalších testovaných modelů vznikne spuštěním `compare_models.bat`. Skript finální model nepřepisuje, pouze vytvoří:

- `reports/model_comparison.json`
- `reports/MODEL_COMPARISON.md`
- `reports/model_comparison.html`
- `models/compared_models/` s uloženými testovanými modely

## Struktura projektu

```text
MLProject/
  data/
    steam_games_data.csv
  docs/
    DATA.md
    OBHAJOBA.md
  src/
    Crawler.py
    compare_models.py
    features.py
    prediction_engine.py
    train_model.py
    predict.py
    web_app.py
  web/
    static/
    templates/
  requirements.txt
  setup.bat
  train.bat
  start.bat
  compare_models.bat
```

## Cizí kód a knihovny

Autorský kód projektu je ve složce `src`. Cizí knihovny nejsou kopírované do těchto souborů, ale instalují se přes `requirements.txt` do virtuálního prostředí `.venv`. Tím jsou oddělené od vlastního zdrojového kódu projektu.
