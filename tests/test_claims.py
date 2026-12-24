"""Jede Zahl der README: die Tabellen werden aus `kau_daten.json` neu zusammengesetzt und müssen wörtlich in der README stehen; die Datei selbst wird
stichprobenartig gegen eine neue Rechnung geprüft (volle Neuberechnung: `tools/kau_erzeugen.py --check`)."""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import kau_constants as C
import kau_messung as m
import kau_tabelle as T
import kau_visualization as V
from kau_evaluation import handbeispiel, komma

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
NAMEN = {"steif": "steif", "5x3": "5 × 3", "9x5": "9 × 5", "17x9": "17 × 9", "9x5 gedämpft": "9 × 5, Ridge 0,1", "17x9 gedämpft": "17 × 9, Ridge 0,1"}


def zeile(*zellen) -> str:
    return "| " + " | ".join(str(z) for z in zellen) + " |"


def j_text(q: float) -> str:
    return "über 3" if q > 3 else komma(q)


def fehler_text(x: float) -> str:
    return ("+" if x > 0 else "−") + komma(abs(x), 3)


@pytest.mark.parametrize("krit", ["steif", "5x3", "9x5", "17x9"])
def test_tabelle_ausgangsfall(krit):
    z = T.zelle("haupt", "zellen", krit, "1e-05")
    erwartet = zeile(NAMEN[krit], f"{z['gekippt']} von 32", f"{z['schlechter']} von 32", j_text(z["median"]), fehler_text(z["f_wahl"]), fehler_text(z["f_zufall"]))
    assert erwartet in README, erwartet


@pytest.mark.parametrize("name", list(NAMEN))
def test_tabelle_wuerfeln(name):
    d = T.laden()["wuerfeln"][name]
    erwartet = zeile(NAMEN[name], *[" / ".join(str(d[se][s]["gekippt"]) for s in ("1000", "2000", "3000")) for se in ("0.1", "0.3", "1.0", "2.0", "4.0")])
    assert erwartet in README, erwartet


@pytest.mark.parametrize("krit", ["steif", "5x3", "9x5", "17x9"])
def test_tabelle_speicher(krit):
    d = T.laden()["speicher"][krit]
    erwartet = zeile(NAMEN[krit], *[" / ".join(str(d[N][s]["gekippt"]) for s in ("1000", "2000")) for N in ("100", "200", "500", "1000", "4000")])
    assert erwartet in README, erwartet


@pytest.mark.parametrize("name", ["ohne", "Ridge 0,001", "Ridge 0,1", "zwei Kritiker", "Strafe 0,3", "Strafe 3", "Nähe 0,3"])
def test_tabelle_gegenmittel(name):
    zellen = [T.zelle("mittel", k, N, s, name) for k in ("9x5", "17x9") for N in (200, 1000) for s in (1000, 2000)]
    paare = [" / ".join(f"{z['gekippt']}" for z in zellen[i:i + 2]) for i in range(0, 8, 2)]
    schlechter = " / ".join(str(z["schlechter"]) for z in zellen[:2])
    erwartet = zeile(name, *paare, schlechter)
    assert erwartet in README, erwartet


@pytest.mark.parametrize("art", ["fest", "ersetzt", "angehaeuft"])
@pytest.mark.parametrize("ridge", ["1e-05", "0.001", "0.1"])
def test_tabelle_runden(art, ridge):
    name = {"fest": "fest", "ersetzt": "ersetzt", "angehaeuft": "angehäuft"}[art]
    rt = {"1e-05": "0,00001", "0.001": "0,001", "0.1": "0,1"}[ridge]
    zellen = []
    for a in ("1.0", "0.5"):
        for k in ("steif", "9x5", "17x9"):
            reihe = T.laden()["runden"][art][ridge][a][k]
            zellen.append(f"{reihe[0]['gekippt']} → {reihe[-1]['gekippt']}")
    erwartet = zeile(name, rt, *zellen)
    assert erwartet in README, erwartet


def test_tabelle_welten():
    for name, d in T.laden()["welten"].items():
        erwartet = zeile(name, komma(d["J_start_q"]), *[d[k]["gekippt"] for k in ("steif", "5x3", "9x5", "17x9")])
        assert erwartet in README, erwartet


def test_tabelle_wagen():
    namen = {"0_1e-05": "steif", "3_1e-05": "3 × 3 × 3", "5_1e-05": "5 × 5 × 5", "5_0.001": "5 × 5 × 5, Ridge 0,001", "5_0.1": "5 × 5 × 5, Ridge 0,1"}
    w = T.laden()["wagen"]
    for k, name in namen.items():
        erwartet = zeile(name, *[" / ".join(str(w[N][k][s]["gekippt"]) for s in ("1000", "2000")) for N in ("200", "1000")])
        assert erwartet in README, erwartet


def test_ausgangsfall_neu_gerechnet():
    """Die vorgerechnete Zelle entspricht dem heutigen Code (Zählungen ±2 für Rechenbibliotheken auf anderen Rechnern)."""
    for krit in ("steif", "9x5"):
        alt = T.zelle("haupt", "zellen", krit, "1e-05")
        neu = m.zelle(krit)["z"]
        assert abs(neu["gekippt"] - alt["gekippt"]) <= 2 and abs(neu["schlechter"] - alt["schlechter"]) <= 2
        assert neu["median"] == pytest.approx(alt["median"], rel=0.05) if alt["median"] < 3 else neu["median"] > 3


def test_runden_neu_gerechnet():
    alt = T.runden("angehaeuft", 1e-5, 1.0, "steif")
    neu = m.runden("steif", "angehaeuft", anzahl=3)
    for a, b in zip(alt[:3], neu):
        assert abs(a["gekippt"] - b["gekippt"]) <= 2 and b["median"] == pytest.approx(a["median"], rel=0.05)


def test_zahlen_im_text():
    """Zahlen außerhalb der Tabellen."""
    d = T.laden()["haupt"]
    assert f"J/J* = {komma(d['J_start_q'])}" in README
    assert handbeispiel(2) == 0.75 and "17/16" in README and "¾" in README
    sim = [d["zellen"][k]["1e-05"]["sim_gleich"] for k in ("steif", "5x3", "9x5", "17x9")]
    assert f"in {min(sim)} bis {max(sim)} von 32 Läufen gleich" in README
    ber = T.laden()["bereich"]
    for krit in ("9x5", "17x9"):
        text = " / ".join(str(ber[krit][s]["gekippt"]) for s in ("1000", "2000"))
        assert f"{NAMEN[krit]} Glocken {text} von 32" in README


def test_rand_der_gekippten_regeln():
    """„Von den 22 gekippten Regeln bei 9 × 5 Glocken liegen bei 12 mehr als die Hälfte der Aufenthaltszeit bei |x| ≥ 9; bei 17 × 9 sind es 11 von 28.“"""
    for krit, erwartet in (("9x5", "bei 9 × 5 Glocken liegen bei 12"), ("17x9", "bei 17 × 9 sind es 11 von 28")):
        r = m.zelle(krit, mit_fehler=False)
        g, regel = r["g"], r["regel"]
        P = g.uebergang(regel)
        laeufe, G = regel.shape
        A = P.transpose(0, 2, 1) - np.eye(G)[None]
        A[:, -1, :] = 1.0
        b = np.zeros((laeufe, G, 1))
        b[:, -1, 0] = 1.0
        masse = np.linalg.solve(A, b)[..., 0][:, np.abs(g.x) >= 9 - 1e-9].sum(axis=1)
        kipp = r["J"] / r["J_best"] > 3
        anzahl = int((masse[kipp] > 0.5).sum())
        assert abs(anzahl - (12 if krit == "9x5" else 11)) <= 2 and erwartet in README


def test_befunde_und_korrekturen():
    """a = 1,2: mit |u| ≤ 1 wachsen die Kosten der Startregel ohne Grenze; die Zahlen im Abschnitt kommen aus den Tabellen oben."""
    d = T.laden()["runden"]["angehaeuft"]["1e-05"]
    assert d["0.5"]["9x5"][-1]["gekippt"] == 0 == d["0.5"]["17x9"][-1]["gekippt"]
    assert (d["1.0"]["9x5"][0]["gekippt"], d["1.0"]["9x5"][-1]["gekippt"], d["1.0"]["17x9"][0]["gekippt"], d["1.0"]["17x9"][-1]["gekippt"]) == (22, 13, 28, 25)
    assert "9 × 5 Glocken 22 → 13, 17 × 9 nur 28 → 25" in README
    w_ = [T.laden()["wuerfeln"]["steif"]["4.0"][s]["gekippt"] for s in ("1000", "2000", "3000")]
    assert f"in {min(w_)} bis {max(w_)} von 32" in README
    n9 = [T.laden()["mittel"]["9x5"]["200"][s]["Nähe 0,3"]["schlechter"] for s in ("1000", "2000")]
    n17 = {T.laden()["mittel"]["17x9"]["200"][s]["Nähe 0,3"]["schlechter"] for s in ("1000", "2000")}
    assert n17 == {22} and f"bei 9 × 5 Glocken {min(n9)} bis {max(n9)} und bei 17 × 9 Glocken 22 von 32 Regeln teurer als die Startregel" in README
    wg = T.laden()["wagen"]["200"]["0_1e-05"]["1000"]
    assert f"J/J* = {komma(wg['J_start_q'])}" in README


def test_fehlerkarte_zu_billig_ist_blau_zu_teuer_rot():
    """Bildunterschrift „Blau heißt zu billig, rot zu teuer“: das untere Ende der Farbskala (negativer Fehler) ist blau, das obere rot."""
    fig = V.figur_karte(np.linspace(-1, 1, 3), np.linspace(-1, 1, 3), np.zeros((3, 3)), np.zeros(1), np.zeros(1))
    skala = fig.data[0].colorscale
    unten, oben = ([int(v) for v in re.findall(r"\d+", farbe)] for farbe in (skala[0][1], skala[-1][1]))
    assert unten[2] > unten[0] and oben[0] > oben[2] and not fig.data[0].reversescale
    assert list(fig.data[0].colorbar.ticktext) == ["zu billig", "0", "zu teuer"] and fig.data[0].colorbar.tickvals[0] < 0


def test_ohne_daempfung_kippen_mehr_laeufe():
    """Ganz ohne Ridge auf den Glocken gegen die Voreinstellung 0,00001 (Zählungen ±2 für andere Rechenbibliotheken)."""
    for krit, ohne in (("5x3", 21), ("9x5", 32), ("17x9", 32)):
        neu = m.zelle(krit, ridge=0.0, mit_fehler=False)["z"]["gekippt"]
        assert abs(neu - ohne) <= 2 and neu > T.zelle("haupt", "zellen", krit, "1e-05")["gekippt"]
    assert "21, 32 und 32 statt 10, 22 und 28 von 32" in README


def test_zwei_kritiker_helfen_nur_wenig():
    """„Höchstens 5 Läufe von 32 weniger“ über alle Zellen der Gegenmittel-Tabelle."""
    d = T.laden()["mittel"]
    weniger = [d[k][N][s]["ohne"]["gekippt"] - d[k][N][s]["zwei Kritiker"]["gekippt"] for k in ("9x5", "17x9") for N in ("200", "1000") for s in ("1000", "2000")]
    assert max(weniger) == 5 and "höchstens 5 Läufe von 32 weniger" in README


def test_viel_speicher_und_wuerfeln_kippt_kaum():
    """„Mit 4000 Übergängen und Streuung 1 oder 2 kippt kaum noch etwas: höchstens 1 von 32 Läufen“.

    Gemessen am 2026-12-24 über 5 × 3, 9 × 5 und 17 × 9 Glocken, Streuung 1 und 2, Zufalls-Seeds 1000, 2000 und 3000 (18 Zellen, rund 5 Minuten):
    17 Zellen mit 0, eine (17 × 9, Streuung 1, Seed 2000) mit 1. Geprüft wird hier eine Stichprobe samt dieser Zelle.
    """
    for krit, sigma, seed in (("9x5", 1.0, 1000), ("17x9", 2.0, 1000), ("17x9", 1.0, 2000)):
        assert m.zelle(krit, N=4000, sigma_e=sigma, seed=seed, mit_fehler=False)["z"]["gekippt"] <= 1
    assert "kippt dagegen kaum noch etwas (höchstens 1 von 32 Läufen; 5 × 3, 9 × 5 und 17 × 9 Glocken, je Zufalls-Seeds 1000, 2000 und 3000)" in README


def test_angehaeufte_daten_bei_a_1_andere_seeds():
    """„Bei den Zufalls-Seeds 2000 und 3000 auch 9 × 5 ohne deutliche Besserung“: Median der letzten drei Runden weniger als 4 Läufe unter Runde 1."""
    for seed in (2000, 3000):
        reihe = [z["gekippt"] for z in m.runden("9x5", "angehaeuft", seed=seed)]
        assert reihe[0] - sorted(reihe[-3:])[1] < C.MERKLICH, (seed, reihe)
    assert "bei den Zufalls-Seeds 2000 und 3000 auch 9 × 5 ohne deutliche Besserung" in README


def test_keine_planungswoerter():
    for datei in [ROOT / "README.md", ROOT / "app.py", ROOT / "kau_evaluation.py", ROOT / "kau_constants.py"]:
        text = datei.read_text(encoding="utf-8")
        assert not re.search(r"\b(Stück|Stücke|Phase 0|Gegenlesen|Saatwert)\b", text), datei.name


def test_testzahl_der_readme():
    """Die Zahl im Abschnitt „Tests“ entspricht der gesammelten Suite (pytest --collect-only)."""
    aus = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    zahl = int(re.search(r"(\d+) tests? collected", aus.stdout).group(1))
    assert f"{zahl} Tests" in README
