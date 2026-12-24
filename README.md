# Die Regel nutzt den Kritiker aus – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-kritiker-ausnutzen-demo.streamlit.app/)**

Demo der Reihe über stetige Aktionen für die Website „Sebastian Hanisch – Operations Research und Machine Learning“.

Eine Abweichung vom Ziel soll klein bleiben, die Korrektur ist eine Zahl zwischen −1 und +1. Aus einem Speicher von Übergängen schätzt ein **Kritiker**, wie teuer jede Korrektur ist, und die
neue Regel nimmt je Abweichung das Minimum dieser Schätzung. Die Demo zeigt, wann das die Regel schlechter macht: weil das Minimum oft gerade dort liegt, wo der Kritiker zu billig schätzt.

## Die Frage

Ein biegsamer Kritiker kann mehr Formen nachbilden als ein steifer. Macht sein Minimum deshalb auch die Regel besser?

## Modell

- Strecke: x' = x + u + w mit w ~ N(0; 0,5²), Kosten x² + u² je Schritt, |u| ≤ 1. Startregel u = −0,3 x (abgeschnitten).
- Speicher: 200 Übergänge der Startregel in Episoden zu 50 Schritten mit Würfeln an der Korrektur (Streuung 0,3).
- Kritiker: quadratische Grundglieder in (x, u), bei den biegsamen Varianten zusätzlich Gauß-Glocken (5 × 3, 9 × 5 oder 17 × 9). Kleinste Quadrate im Sinne von LSTD (γ = 0,95) für die Startregel,
  Ridge nur auf den Glocken.
- Gieriger Schritt: je Abweichung die Korrektur mit der kleinsten Schätzung, 41 Stufen.
- Maß: J/J* (mittlere Kosten je Schritt gegen die beste Regel mit derselben Grenze). Eine Regel mit J/J* über 3 heißt in der Demo **gekippt**. Für gekippte Regeln wird keine Zahl gezeigt: bei sehr
  schlechten Regeln hinge sie am Rand des Rechengitters (±10).
- Gezählt wird über 32 Läufe, jeder mit eigenem Speicher.

Die Formeln stehen im Abschnitt „Mathematische Formulierung“ der App.

## Befunde

Alle Zahlen: skalare Strecke (a = 1, Störung 0,5, Grenze 1, r = 1), 32 Läufe, Zählung der gekippten Läufe (J/J* über 3), wenn nichts anderes dasteht.

**Kurz:** Ein biegsamer, kaum gedämpfter Kritiker (Ridge 0,00001), dessen Minimum die Regel sucht, kippt sie hier oft, vor allem weil er an den gewählten Stellen zu billig schätzt (bei 5 × 3 Glocken nur schwach sichtbar).
Ein steifer Kritiker oder Ridge 0,1 verhindert das bei 200 Übergängen, wenn mit Streuung 0,3 bis 1 gewürfelt wird; schwächeres Dämpfen (Ridge 0,001) verringert es nur. Bei 200 Übergängen rettet mehr Würfeln allein den kaum gedämpften
biegsamen Kritiker nicht; mit 4000 Übergängen und Streuung 1 oder 2 kippt dagegen kaum noch etwas (höchstens 1 von 32 Läufen; 5 × 3, 9 × 5 und 17 × 9 Glocken, je Zufalls-Seeds 1000, 2000 und 3000). Neue Daten, die die alten ersetzen, heilen in acht Runden den kaum gedämpften 9 × 5- und 17 × 9-Kritiker nicht.

### Der Ausgangsfall (200 Übergänge, Würfeln 0,3, Ridge 0,00001, Zufalls-Seed 1000)

Die Startregel liegt bei J/J* = 1,32. „Fehler“ ist der Median über die Läufe von (geschätzt − wahr) geteilt durch das mittlere wahre Q, an gespeicherten Zuständen; negativ heißt zu billig.

| Kritiker | gekippt | teurer als die Startregel | J/J* im Median | Fehler an der gewählten Korrektur | Fehler an einer zufälligen |
|---|---|---|---|---|---|
| steif | 0 von 32 | 0 von 32 | 1,02 | +0,078 | +0,033 |
| 5 × 3 | 10 von 32 | 17 von 32 | 1,42 | −0,010 | +0,024 |
| 9 × 5 | 22 von 32 | 30 von 32 | über 3 | −0,118 | −0,004 |
| 17 × 9 | 28 von 32 | 32 von 32 | über 3 | −0,577 | −0,005 |

Ganz ohne Dämpfung der Glocken kippen noch mehr Läufe (5 × 3, 9 × 5, 17 × 9 Glocken: 21, 32 und 32 statt 10, 22 und 28 von 32).

Die Simulation endlicher Länge (200 Läufe zu 600 Schritten) stuft in 29 bis 32 von 32 Läufen gleich ein wie die Gitterrechnung. Von den 22 gekippten Regeln bei 9 × 5 Glocken liegen bei 12 mehr als die Hälfte der
Aufenthaltszeit bei |x| ≥ 9, also am Rand des Rechengitters; bei 17 × 9 sind es 11 von 28.

### Würfeln: zu wenig und zu viel

Gekippte Läufe von 32 bei Zufalls-Seeds 1000 / 2000 / 3000, 200 Übergänge:

| Kritiker | Würfeln 0,1 | 0,3 | 1,0 | 2,0 | 4,0 |
|---|---|---|---|---|---|
| steif | 15 / 12 / 15 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1 | 3 / 4 / 2 |
| 5 × 3 | 21 / 18 / 17 | 10 / 14 / 11 | 9 / 7 / 5 | 6 / 8 / 8 | 17 / 16 / 17 |
| 9 × 5 | 25 / 26 / 23 | 22 / 22 / 18 | 17 / 14 / 15 | 23 / 16 / 18 | 23 / 24 / 22 |
| 17 × 9 | 21 / 24 / 19 | 28 / 30 / 27 | 28 / 30 / 30 | 31 / 31 / 30 | 29 / 31 / 29 |
| 9 × 5, Ridge 0,1 | 15 / 13 / 15 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1 | 1 / 2 / 1 |
| 17 × 9, Ridge 0,1 | 15 / 13 / 17 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1 | 1 / 1 / 0 |

### Mehr Übergänge (Würfeln 0,3, Zufalls-Seeds 1000 / 2000)

| Kritiker | N = 100 | 200 | 500 | 1000 | 4000 |
|---|---|---|---|---|---|
| steif | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 5 × 3 | 16 / 19 | 10 / 14 | 9 / 9 | 6 / 4 | 2 / 1 |
| 9 × 5 | 21 / 23 | 22 / 22 | 16 / 18 | 13 / 10 | 6 / 4 |
| 17 × 9 | 25 / 31 | 28 / 30 | 28 / 25 | 20 / 22 | 7 / 12 |

### Gegenmittel (Würfeln 0,3; gekippt bei Zufalls-Seeds 1000 / 2000)

| Mittel | 9 × 5, N = 200 | 9 × 5, N = 1000 | 17 × 9, N = 200 | 17 × 9, N = 1000 | teurer als die Startregel (9 × 5, N = 200) |
|---|---|---|---|---|---|
| ohne | 22 / 22 | 13 / 10 | 28 / 30 | 20 / 22 | 30 / 29 |
| Ridge 0,001 | 3 / 6 | 0 / 0 | 8 / 7 | 0 / 0 | 16 / 20 |
| Ridge 0,1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| zwei Kritiker | 21 / 22 | 14 / 9 | 25 / 25 | 17 / 20 | 31 / 32 |
| Strafe 0,3 | 21 / 22 | 13 / 10 | 27 / 30 | 19 / 21 | 30 / 28 |
| Strafe 3 | 14 / 20 | 10 / 9 | 24 / 26 | 14 / 17 | 20 / 26 |
| Nähe 0,3 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 11 / 14 |

Zwei Kritiker werden hier aus je einer Speicherhälfte geschätzt, und je Korrektur zählt die teurere Schätzung; das ist nicht TD3. Sie helfen in dieser Messung nur wenig (höchstens 5 Läufe von 32 weniger);
jeder der beiden sieht allerdings nur den halben Speicher. „Nähe 0,3“ erlaubt nur Korrekturen höchstens 0,3 von der Startregel entfernt: es kippt in dieser Messung nichts, aber bei N = 200 sind bei 9 × 5 Glocken 11 bis 14 und bei 17 × 9 Glocken 22 von 32 Regeln teurer als die Startregel.

Handbeispiel dazu: k Korrekturen kosten in Wahrheit alle 1, die Schätzungen sind unabhängig ½ oder 1½. Die billigste Schätzung ist im Mittel ½ + (½)^k: 1; ¾; ⅝; 17/32 für k = 1, 2, 3, 5. Zählt bei k = 2 je
Korrektur das teurere von zwei unabhängigen Urteilen, sind es 17/16; von zwei gleichen ¾.

### Neue Daten: acht Runden (Zufalls-Seed 1000; gekippt in Runde 1 → Runde 8)

„fest“: derselbe Speicher; „ersetzt“: je Runde 200 neue Übergänge mit der aktuellen Regel, die alten fallen weg; „angehäuft“: die neuen kommen dazu. Die Zahlen schwanken von Runde zu Runde.

| Daten | Ridge | a = 1: steif | 9 × 5 | 17 × 9 | a = 0,5: steif | 9 × 5 | 17 × 9 |
|---|---|---|---|---|---|---|---|
| fest | 0,00001 | 0 → 0 | 22 → 23 | 28 → 32 | 0 → 0 | 14 → 13 | 25 → 26 |
| fest | 0,001 | 0 → 0 | 3 → 3 | 8 → 6 | 0 → 0 | 0 → 0 | 6 → 4 |
| fest | 0,1 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| ersetzt | 0,00001 | 0 → 0 | 22 → 28 | 28 → 31 | 0 → 0 | 14 → 17 | 25 → 27 |
| ersetzt | 0,001 | 0 → 0 | 3 → 1 | 8 → 8 | 0 → 0 | 0 → 1 | 6 → 0 |
| ersetzt | 0,1 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| angehäuft | 0,00001 | 0 → 0 | 22 → 13 | 28 → 25 | 0 → 0 | 14 → 0 | 25 → 0 |
| angehäuft | 0,001 | 0 → 0 | 3 → 2 | 8 → 3 | 0 → 0 | 0 → 0 | 6 → 0 |
| angehäuft | 0,1 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |

### Andere Welten (ein Schritt, 200 Übergänge, Würfeln 0,3, Zufalls-Seed 1000)

Ein steifer Kritiker ist nicht in jeder Welt sicher.

| Welt | J/J* der Startregel | steif | 5 × 3 | 9 × 5 | 17 × 9 |
|---|---|---|---|---|---|
| Störung 0,1 | 1,34 | 0 | 0 | 3 | 7 |
| Störung 1,0 | 1,27 | 3 | 19 | 23 | 23 |
| Kosten r = 0,1 | 1,80 | 0 | 10 | 23 | 27 |
| Grenze 0,5 | 1,27 | 5 | 21 | 24 | 25 |
| Grenze 3 | 1,32 | 0 | 7 | 6 | 27 |
| Strecke a = 0,9 | 1,15 | 0 | 8 | 18 | 26 |
| Strecke a = 0,5 | 1,00 | 0 | 1 | 14 | 25 |

Bei a = 0,5 ist die Startregel schon fast optimal; auch dort kippen 9 × 5 und 17 × 9 Glocken.

### Wagen (Ort und Geschwindigkeit; J/J* durch Simulation)

Ein Schritt aus der Startregel 0,6·K* (J/J* = 1,44), 1000 Läufe zu 400 Schritten je Regel. Gekippte Läufe von 32, Zufalls-Seeds 1000 / 2000:

| Kritiker | N = 200 | N = 1000 |
|---|---|---|
| steif | 0 / 0 | 0 / 0 |
| 3 × 3 × 3 | 0 / 2 | 1 / 0 |
| 5 × 5 × 5 | 10 / 12 | 2 / 0 |
| 5 × 5 × 5, Ridge 0,001 | 1 / 1 | 1 / 0 |
| 5 × 5 × 5, Ridge 0,1 | 0 / 0 | 0 / 0 |

### Nur Zustände aus dem Speicher

Befragt die neue Regel den Kritiker nur mit Zuständen aus dem Bereich des Speichers (außerhalb wird x für die Abfrage an den Rand gesetzt), kippt es weiter: 9 × 5 Glocken 23 / 22 von 32, 17 × 9 Glocken 28 / 30 von 32
(Zufalls-Seeds 1000 / 2000).

## Ehrliche Grenzen

- Über neuronale Netze sagt die Demo nichts. Verfahren wie DDPG, TD3 oder SAC lernen Schritt für Schritt mit Netzen; hier steht nur die Idee dahinter.
- Eine Abweichung, eine Korrektur; am Wagen (zwei Zustände) wird nur vorgerechnet.
- Die Schwelle 3 für „gekippt“ ist eine Setzung der Demo.

## Befunde und Korrekturen

- **a = 1,2 als Gegenfall taugt nicht.** Eine erste Messung zeigte dort, die Startregel sei fast optimal und nichts kippe. Das lag am Rand des Rechengitters: mit |u| ≤ 1 lässt sich x' = 1,2 x + u für |x| über 5 nicht zurückholen,
  die Kosten der Startregel wachsen in der Simulation ohne Grenze (Messung dieser README, nicht im Test). Als Gegenfall dient die stabile Strecke a = 0,5.
- **„Neue Daten allein helfen nicht“ gilt so nicht.** Ersetzte Daten heilen den kaum gedämpften 9 × 5- und 17 × 9-Kritiker nicht; angehäufte Daten heilen bei a = 0,5 bis Runde 8 (9 × 5 und 17 × 9 Glocken: 0 von 32), bei a = 1 kaum:
  bei Zufalls-Seed 1000 9 × 5 Glocken 22 → 13, 17 × 9 nur 28 → 25; bei den Zufalls-Seeds 2000 und 3000 auch 9 × 5 ohne deutliche Besserung.
- **Zu viel Würfeln schadet auch.** Bei Streuung 4,0 kippt selbst der steife Kritiker in 2 bis 4 von 32 Läufen.
- **Gekippt ist nicht immer Weglaufen:** nur etwa die Hälfte der gekippten Regeln bei 9 × 5 Glocken steht am Rand des Rechengitters (12 von 22), der Rest ist „nur“ mehr als dreimal so teuer wie die beste.

## Verifikation

Die Suite hat 188 Tests (`pytest tests/`), ohne Zeitmessungen als Prüfung.

- **Orakel mit anderem Rechenweg:** Übergangsmatrix gegen eine reine Schleife; mittlere Kosten des Gitters gegen Simulation und gegen die geschlossene Formel; wahres Q gegen Monte-Carlo;
  steifer Kritiker bei vielen Daten und ohne wirksame Grenze gegen das exakte Q der Startregel; LSTD gegen die ausgeschriebene Normalgleichung; schnelle Schätzung und gierige Regel gegen
  Aufzählung Stufe für Stufe; beste Regel gegen die Wertiteration des Kerns und gegen Riccati; Speicher gegen den Schritt des Kerns.
- **Handwerte:** das Beispiel mit k gleich teuren Korrekturen in Brüchen durch vollständige Aufzählung.
- **Kern:** Zufallsgenerator gegen reine Ganzzahlrechnung, eigener Logarithmus, Riccati gegen den goldenen Schnitt, Formel gegen Simulation.
- **Anzeigen und Verdikte:** jedes Verdikt je Stufe, Presets, Permalink, Reglergrenzen (AppTest), Footer, Laufzeit-Importe, Nachladen geänderter Module.
- **README:** jede Tabelle wird aus `kau_daten.json` zusammengesetzt und muss wörtlich hier stehen; die Datei wird stichprobenartig neu gerechnet (vollständig mit `python tools/kau_erzeugen.py --check`, je nach Rechner 10 bis 20 Minuten).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `kau_kritiker.py` | Gitter (exakte Bewertung), Merkmale, Speicher, Kritiker, gieriger Schritt |
| `kau_messung.py` | Zellen, Runden, Wagen: derselbe Weg für App und Vorrechnen |
| `kau_tabelle.py`, `kau_daten.json` | vorgerechnete Zahlen |
| `kau_evaluation.py` | Verdikte und Zahlenformate |
| `kau_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `kau_constants.py`, `kau_presets.py`, `kau_layout.py`, `kau_pdf_export.py` | Regler und Presets, Permalink, fester Kopf, PDF |
| `kau_rng.py`, `kau_welt.py` | Zufall (SplitMix64) und Strecken |
| `modul_frisch.py` | geänderte Module nach einem Update neu laden |
| `tools/kau_erzeugen.py` | rechnet und prüft `kau_daten.json` |
| `tests/` | Testsuite |
| `requirements.txt`, `requirements-dev.txt`, `.github/workflows/tests.yml`, `.streamlit/config.toml` | Abhängigkeiten, CI, Einstellungen |

## Bewusst nicht enthalten

- Kein neuronaler Kritiker, keine Ziel-Netze, keine zweite Regel, die das Minimum sucht: das Minimum wird über 41 Stufen abgesucht.
- Keine Runden mit neuen Daten in Echtzeit; sie liegen vorgerechnet in `kau_daten.json`.
- Live höchstens 1 000 Übergänge; 4 000 sind nur vorgerechnet, damit ein Klick kurz bleibt.
- Keine Strecke mit a über 1: mit |u| ≤ 1 lässt sie sich für große Abweichungen nicht halten.

## Abgrenzung zu verwandten Demos

- [zielnetz-demo](https://github.com/sebastianhanisch-net/zielnetz-demo): dort können Schätzungen davonlaufen, wenn das Ziel aus der eigenen Schätzung kommt (zusammen mit Näherung und fremden Daten). Hier wird der Kritiker je Schritt in einem Zug als Gleichung gelöst; das Problem entsteht beim Suchen des Minimums.
- [pessimismus-offline-demo](https://github.com/sebastianhanisch-net/pessimismus-offline-demo) und [abdeckungsluecke-demo](https://github.com/sebastianhanisch-net/abdeckungsluecke-demo): dort wählt man aus wenigen Stufen und fragt nach nie belegten
  Handlungen. Hier ist die Korrektur stetig, und die Gegenmittel (Dämpfung, zwei Kritiker, Nähe zur Startregel) werden daran verglichen.
- In derselben Reihe stehen Demos zu Regler und Riccati, Policy-Gradienten, Kritiker und Regel mit neuronalen Netzen und zur Suche ohne Kritiker; sie werden hier nur beim Namen genannt.

## Literatur

- S. Fujimoto, H. van Hoof, D. Meger: *Addressing Function Approximation Error in Actor-Critic Methods*, 2018, arXiv 1802.09477v3 (Lesestufe: Haupttext gelesen). Dort: Überschätzung auch bei
  deterministischen Politikgradienten (§4.1, für hinreichend kleine Schritte unter Annahmen; mit Experimenten), und als Vorschlag zwei Kritiker (TD3), mit neuronalen Netzen. Keine Aussage zu linearen Kritikern;
  nichts davon ist hier nachgerechnet.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 12807
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
