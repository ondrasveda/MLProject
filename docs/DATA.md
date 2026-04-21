# Původ a zpracování dat

## Zdroj dat

Dataset `data/steam_games_data.csv` vznikl vlastním sběrem dat pomocí skriptu `src/Crawler.py`.

Postup sběru:

1. Skript stáhne seznam Steam AppID z veřejného SteamSpy API.
2. Pro každé AppID zavolá veřejný endpoint Steam Store API `appdetails`.
3. Uloží pouze položky, kde Steam vrátí detail a typ položky je `game`.
4. Z detailu hry se uloží cena, free-to-play stav, platformy, multiplayer/co-op informace, počet jazyků, developer, žánry a počet doporučení.

Data nejsou hotový předpřipravený dataset. Dataset vznikl vlastním crawlerem nad aktuálními reálnými daty ze Steamu.

## Význam sloupců

- `AppID`: unikátní identifikátor aplikace na Steamu.
- `Name`: název hry.
- `Price_EUR`: cena v eurech. Crawler používá parametr `cc=de`, aby ceny byly v EUR. Sloupec je součástí původního datasetu, ale finální model ho nepoužívá.
- `Is_Free`: hodnota 1, pokud Steam detail uvádí, že je hra zdarma. Sloupec je součástí původního datasetu, ale finální model ho nepoužívá.
- `Platforms`: podporované platformy, například `windows`, `mac`, `linux`.
- `Multiplayer`: hodnota 1, pokud Steam kategorie obsahují multiplayer nebo co-op.
- `Languages`: počet podporovaných jazyků.
- `Developers`: developer uvedený ve Steam detailu.
- `Genres`: žánry uvedené ve Steam detailu.
- `Recommendations`: hodnota `recommendations.total` ze Steam detailu. Tato hodnota je cílem modelu.

## Čištění

Před trénováním se provádí:

- odstranění duplicitních `AppID`,
- kontrola povinných sloupců,
- převod číselných sloupců na čísla,
- odstranění řádků s neplatnou cenou, počtem jazyků nebo počtem doporučení,
- doplnění chybějícího developera hodnotou `Unknown`,
- doplnění prázdných žánrů a platforem prázdným řetězcem.

V aktuálním CSV bylo při kontrole nalezeno 16 748 řádků, 133 duplicitních `AppID`, 38 chybějících developerů a 47 chybějících žánrů.

## Transformace atributů

Pro model se nepoužívají textové sloupce přímo. Žánry se převedou pomocí one-hot encodingu na číselné sloupce typu `Genre_Action`, `Genre_Indie` apod.

Developer se nepoužívá přímo jako textová kategorie, protože developerů je v datasetu přes 11 tisíc. V projektu je zachované rozdělení developera na `small dev` a `big dev`. Atribut `Is_Big_Dev` má hodnotu 1, pokud má developer v datasetu alespoň 5 her a alespoň jedna jeho hra má 10 000 nebo více doporučení. V aplikaci se tato hodnota zadává přepínačem `Small dev` / `Big dev`.

Kromě původních číselných vstupů vznikají ještě odvozené atributy `Log_Languages` a `Genre_Count`.

Cena a `Is_Free` byly při vývoji vyzkoušené, ale ve finálním modelu jsou vyřazené. V datech vytvářely zavádějící vztah: vyšší cena často nepředstavovala užitečnou vlastnost hry, ale nepřímo značila větší studio nebo větší titul. To vedlo k horšímu chování při ručním zadávání extrémních cen. Pokud je hra free-to-play, aplikace používá žánrový sloupec `Genre_Free To Play`, protože ten odpovídá označení hry na Steamu.

Finální vstupy modelu jsou `Multiplayer`, `Languages`, `Log_Languages`, `Is_Big_Dev`, `Genre_Count` a one-hot sloupce žánrů.

Konkrétní platformy se ve finálním modelu nepoužívají jako samostatné ML atributy. Při testování se ukázalo, že sloupce typu `Platform_mac` a `Platform_linux` někdy fungují jako zavádějící korelace a dokážou snížit výsledek, i když větší počet podporovaných platforem prakticky znamená větší dosah. Aplikace proto platformy používá až po predikci jako jednoduchou reach korekci směrem nahoru.

Číselné atributy se škálují podle průměru a směrodatné odchylky vypočítané z trénovací části dat. Tyto hodnoty jsou součástí uložené sklearn pipeline, aby predikční aplikace použila stejnou transformaci jako trénování.

Pro klasifikaci se hodnota `Recommendations` převádí na čtyři třídy: `0-99`, `100-999`, `1 000-9 999` a `10 000+` doporučení. Tím se z problému odhadu přesného čísla stane srozumitelnější odhad kategorie popularity.

## Třídy modelu

Model neodhaduje přesný počet doporučení. Počet doporučení se převede na kategorii popularity:

- `0-99`: velmi nízký zájem
- `100-999`: nízký zájem
- `1 000-9 999`: střední zájem
- `10 000+`: vysoký potenciál
