# Poznámky k obhajobě

## Co projekt řeší

Projekt zařazuje hru do kategorie očekávané Steam popularity podle základních vlastností hry. Prakticky se dá použít jako orientační nástroj pro porovnání návrhů her, například jestli multiplayer akční hra od big developera vychází podle dat jinak než singleplayer strategie od small developera.

Nejde o přesnou věštírnu pro konkrétní hru. Steam úspěch ovlivňuje marketing, značka, datum vydání, komunita, streamování a další věci, které v datech nejsou. Model proto slouží jako datově podložený odhad podle dostupných atributů.

## Proč klasifikace

Přesný počet doporučení z dostupných atributů nejde spolehlivě určit. Proto je lepší úlohu převést na klasifikaci popularity. Model neříká falešně přesné číslo, ale zařadí hru do jedné ze čtyř kategorií.

## Kategorie

Třídy jsou: `0-99`, `100-999`, `1 000-9 999` a `10 000+` doporučení. Hodnotitel tak dostane jasnou odpověď, ne falešně přesné číslo.

## Důležité rozhodnutí

Model zachovává rozdělení `small dev` / `big dev` z preprocessing notebooku. Developer je `big dev`, pokud má v datasetu alespoň 5 her a alespoň jedna jeho hra má 10 000 nebo více doporučení. V aplikaci se nová hra zadává ručně jako `Small dev` nebo `Big dev`.

Cenu a `Is_Free` dataset obsahuje, protože crawler ukládal původní hodnoty ze Steamu. Po testování ale nebyly zařazené do finálního modelu. Cena se v datech chovala jako zavádějící zkratka pro velikost hry a způsobovala nesmyslné výsledky, například že extrémně drahá hra vyšla jako populárnější jen kvůli ceně. Free-to-play se proto v aplikaci zadává jako žánr/tag `Free To Play`, pokud ho má hra na Steamu uvedený.

Platformy jsou ve formuláři, ale nejsou použité jako one-hot sloupce přímo v modelu. Při testování se ukázalo, že `mac` a `linux` občas fungovaly jako zavádějící korelace. Aplikace je proto používá jako reach korekci po predikci: více podporovaných platforem může výsledek zlepšit, ale nemá ho shodit dolů.

## Co ukázat při prezentaci

1. Spuštění `start.bat`.
2. Ukázka webové aplikace.
3. Výpis kategorie popularity a pravděpodobností kategorií.
4. Otevření `reports/metrics.json` a vysvětlení metrik.
5. Otevření `reports/model_comparison.html` a vysvětlení, proč zůstal finální Random Forest.
6. Krátké vysvětlení crawleru `src/Crawler.py`.
7. Krátké vysvětlení preprocessing funkcí `src/features.py`.

## Možné otázky

**Proč nejsou použité hotové datasety?**  
Protože data byla sesbírána vlastním crawlerem přes veřejná API SteamSpy a Steam Store.

**Je `Recommendations` pozitivní review?**  
V projektu je to hodnota `recommendations.total` ze Steam Store detailu. V textu ji popisuji jako počet Steam doporučení/uživatelských doporučení, ne jako ručně stažený poměr pozitivních a negativních recenzí.

**Proč model někdy hodně mine velké hry?**  
Protože extrémně populární hry jsou vzácné a jejich úspěch závisí i na faktorech, které v datasetu nejsou.

**Jaký model je použitý?**  
`RandomForestClassifier`. Model skládá mnoho rozhodovacích stromů a výsledkem je nejpravděpodobnější kategorie popularity. Hodí se sem, protože vztahy mezi žánrem, platformami, počtem jazyků, multiplayerem, velikostí developera a úspěšností hry nejsou lineární.

Aplikace ukazuje hlavní kategorii a pravděpodobnosti všech kategorií. To je poctivější než tvrdit, že model zná přesný počet doporučení.

**Zkoušel jsi i jiné modely?**  
Ano. Ve skriptu `src/compare_models.py` jsou porovnané modely Dummy baseline, Logistic Regression, Decision Tree, K Nearest Neighbors, Extra Trees a Random Forest. Výsledek je v `reports/model_comparison.html` a všechny testované modely jsou uložené v `models/compared_models`. Random Forest zůstal jako finální model, protože měl nejlepší Macro F1 a zároveň se dá rozumně vysvětlit.

**Jak proběhlo škálování?**  
Číselné vstupy se škálují pomocí průměru a směrodatné odchylky vypočítané z trénovací části dat. Škálování je uložené přímo ve sklearn pipeline v modelu.

**Jak se určí free-to-play?**  
Finální model nepoužívá cenu ani sloupec `Is_Free`. Pokud je hra free-to-play a Steam ji má takto označenou v žánrech, uživatel vybere žánr `Free To Play`.

**Co se stane s extrémní cenou, třeba 1000 EUR?**  
Nic. Cena není vstupem finálního modelu, protože při testování vytvářela zavádějící predikce. Výsledek určují žánry, multiplayer, počet jazyků, typ developera a aplikační korekce počtu platforem.

**Proč podporované platformy nemohou snížit výsledek?**  
Konkrétní platformové sloupce byly z ML vstupů vyřazené, protože se chovaly jako špatná korelace. V aplikaci je použitá jednoduchá doménová korekce: větší dostupnost hry znamená větší potenciální dosah, takže se pravděpodobnosti posunou mírně nahoru.
