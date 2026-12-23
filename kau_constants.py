"""Konstanten: Regler-Stufen, feste Annahmen, Farben und Presets."""

# Regler der Seitenleiste
KRITIKER_WERTE = ("steif", "5x3", "9x5", "17x9")
KRITIKER_NAMEN = {"steif": "steif (nur quadratisch)", "5x3": "biegsam: 5 × 3 Glocken", "9x5": "biegsam: 9 × 5 Glocken", "17x9": "sehr biegsam: 17 × 9 Glocken"}
DEFAULT_KRITIKER = "9x5"
SPEICHER_WERTE = (100, 200, 500, 1000)     # live; 4000 Übergänge stehen nur vorgerechnet in kau_daten.json (zu lange Rechenzeit je Klick)
DEFAULT_SPEICHER = 200
WUERFEL_WERTE = (0.1, 0.3, 1.0, 2.0, 4.0)     # Streuung des Würfelns in Vielfachen der Stellgrenze
DEFAULT_WUERFEL = 0.3
LAUF_MIN, LAUF_MAX, DEFAULT_LAUF = 1, 32, 1
SEED_MIN, SEED_MAX, DEFAULT_SEED = 1, 999999, 1000

# feste Einstellungen der Hauptansicht und der Experimente 1 und 2
RIDGE_BASIS = 1e-5            # nur sehr schwach gedämpft (ganz ohne Ridge kippen noch mehr Läufe)

# Experiment 1
X0_MIN, X0_MAX, X0_STEP, DEFAULT_X0 = -3.0, 3.0, 0.25, 1.0

# Experiment 3
MITTEL_WERTE = ("ridge", "zwei", "strafe", "naehe")
MITTEL_NAMEN = {"ridge": "Dämpfung der Glocken (Ridge)", "zwei": "zwei Kritiker aus je einer Speicherhälfte", "strafe": "Strafe für Abstand zur Startregel",
                "naehe": "nur in der Nähe der Startregel suchen"}
RIDGE_STAERKEN = (1e-4, 1e-3, 1e-2, 1e-1)
RIDGE_DEFAULT = 1e-1
STRAFE_STAERKEN = (0.3, 3.0, 30.0)
STRAFE_DEFAULT = 3.0
NAEHE_STAERKEN = (0.1, 0.3, 0.6)
NAEHE_DEFAULT = 0.3
KRITIKER_E3 = ("5x3", "9x5", "17x9")
E3_N, E3_SIGMA = 200, 0.3

# Experiment 4 (vorgerechnet)
RUNDEN_ARTEN = ("fest", "ersetzt", "angehaeuft")
RUNDEN_NAMEN = {"fest": "fest: derselbe Speicher in jeder Runde", "ersetzt": "ersetzt: je Runde 200 neue Übergänge, die alten fallen weg",
                "angehaeuft": "angehäuft: je Runde 200 neue Übergänge dazu"}
DEFAULT_ART = "angehaeuft"
RUNDEN_RIDGE = (1e-5, 1e-3, 1e-1)
RUNDEN_A = (1.0, 0.5)
RUNDEN_KRITIKER = ("steif", "9x5", "17x9")

# Verdikt-Schwellen (Zahlen der Läufe von 32)
GELEGENTLICH_BIS = 3          # bis 3 von 32 (rund 10 %) heißt „gelegentlich“
MERKLICH = 4                  # Unterschiede unter 4 Läufen gelten als nicht sichtbar
SCHLECHTER_VIEL = 8           # mehr als 8 von 32 Läufen schlechter als die Startregel: „kostet Güte“
MEDIAN_MERKLICH = 1.02        # Median-Verhältnis, ab dem sich zwei Zellen ohne Kippen unterscheiden

# Farben
FARBE_KRITIKER = "#c44e52"
FARBE_WAHR = "#333333"
FARBE_START = "#8c8c8c"
FARBE_BESTE = "#2f6b65"
FARBE_REGEL = "#dd8452"
FARBE_DATEN = "rgba(60,60,60,0.55)"
FARBEN_KRITIKER = {"steif": "#2f6b65", "5x3": "#4c78a8", "9x5": "#dd8452", "17x9": "#c44e52"}

PRESETS = {
    "Biegsamer Kritiker (Voreinstellung)": {"kritiker": "9x5", "N": 200, "wuerfel": 0.3, "lauf": 1, "seed": 1000},
    "Sehr biegsam: 17 × 9 Glocken": {"kritiker": "17x9", "N": 200, "wuerfel": 0.3, "lauf": 1, "seed": 1000},
    "Steifer Kritiker": {"kritiker": "steif", "N": 200, "wuerfel": 0.3, "lauf": 1, "seed": 1000},
    "Viel Speicher (1000 Übergänge)": {"kritiker": "9x5", "N": 1000, "wuerfel": 0.3, "lauf": 1, "seed": 1000},
    "Steif, aber wenig Würfeln": {"kritiker": "steif", "N": 200, "wuerfel": 0.1, "lauf": 1, "seed": 1000},
}
PRESET_HELP = {
    "Biegsamer Kritiker (Voreinstellung)": "9 × 5 Glocken, 200 Übergänge: in 22 von 32 Läufen kippt die neue Regel.",
    "Sehr biegsam: 17 × 9 Glocken": "153 Glocken bei 200 Übergängen: der Kritiker hat sehr viele Freiheiten.",
    "Steifer Kritiker": "Nur quadratische Grundglieder; dieselben Daten wie in der Voreinstellung.",
    "Viel Speicher (1000 Übergänge)": "Dieselben 9 × 5 Glocken mit fünfmal so vielen Übergängen: es kippen noch 13 von 32 Läufen.",
    "Steif, aber wenig Würfeln": "Auch der steife Kritiker kippt, wenn kaum gewürfelt wird (15 von 32 Läufen).",
}
