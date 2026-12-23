"""Verdikte als reine Funktionen: jede Stufe mit gebauten Kennzahlen, dazu die Zahlenformate."""

import pytest

import kau_constants as C
from kau_evaluation import komma, q_text, ridge_text, verdict_fehler, verdict_kippen, verdict_mittel, verdict_runden, verdict_schritt, vorzeichen


def z(gekippt=0, schlechter=0, median=1.1, f_d=0.0, billiger=0, n=32):
    return dict(n=n, gekippt=gekippt, schlechter=schlechter, median=median, f_d=f_d, billiger=billiger)


@pytest.mark.parametrize("zahlen,art,wort", [
    (z(gekippt=22, schlechter=30), "error", "kippt oft"),
    (z(gekippt=4), "error", "kippt oft"),
    (z(gekippt=3, schlechter=5), "warning", "Gelegentlich"),
    (z(schlechter=1), "info", "Kein Lauf kippt"),
    (z(), "success", "hilft in allen 32"),
])
def test_verdikt_schritt(zahlen, art, wort):
    kind, text = verdict_schritt(zahlen)
    assert kind == art and wort in text


@pytest.mark.parametrize("zahlen,art,wort", [
    (z(f_d=-0.13, billiger=25), "warning", "Sucht Fehler:"),
    (z(f_d=-0.02, billiger=3), "info", "nur in einem Teil"),
    (z(f_d=0.03), "success", "Kein sichtbarer Unterschied"),
])
def test_verdikt_fehler(zahlen, art, wort):
    kind, text = verdict_fehler(zahlen)
    assert kind == art and wort in text


@pytest.mark.parametrize("k,art,wort", [(0, "success", "Trägt"), (1, "warning", "Gelegentlich"), (3, "warning", "Gelegentlich"), (4, "error", "Kippt oft"), (32, "error", "Kippt oft")])
def test_verdikt_kippen(k, art, wort):
    kind, text = verdict_kippen(k, 32)
    assert kind == art and wort in text


@pytest.mark.parametrize("ohne,mit,art,wort", [
    (z(gekippt=2), z(gekippt=8), "error", "Schadet"),
    (z(gekippt=22), z(gekippt=12), "warning", "Hilft teilweise"),
    (z(gekippt=22), z(gekippt=20), "warning", "fast so oft wie ohne"),
    (z(gekippt=22), z(gekippt=0, schlechter=20), "warning", "kostet Güte"),
    (z(gekippt=22), z(gekippt=0, schlechter=2), "success", "Hilft:"),
    (z(median=1.02), z(median=1.2), "warning", "Kostet Güte"),
    (z(schlechter=1), z(schlechter=6), "warning", "Kostet Güte"),
    (z(median=1.2), z(median=1.02), "success", "sinken"),
    (z(median=1.05), z(median=1.05), "info", "Kein sichtbarer Unterschied"),
])
def test_verdikt_mittel(ohne, mit, art, wort):
    kind, text = verdict_mittel(ohne, mit)
    assert kind == art and wort in text


@pytest.mark.parametrize("reihe,art,wort", [
    ([2, 9, 3, 1, 3], "success", "Nichts zu heilen"), ([22, 6, 0, 0, 0], "success", "Heilt:"), ([25, 9, 0, 1, 0], "warning", "Heilt teilweise"),
    ([22, 17, 13, 12, 13], "warning", "Heilt teilweise"), ([10, 15, 20, 21, 19], "error", "schlimmer"), ([22, 15, 23, 22, 21], "error", "Bleibt"),
    ([6, 3, 6, 5, 0], "error", "Bleibt"),
])
def test_verdikt_runden(reihe, art, wort):
    kind, text = verdict_runden([z(gekippt=k) for k in reihe])
    assert kind == art and wort in text and f"{reihe[-3]}, {reihe[-2]}, {reihe[-1]} von 32" in text


def test_formate():
    assert komma(1.5) == "1,50" and vorzeichen(-0.127, 2) == "−0,13" and vorzeichen(0.05) == "+0,05" and vorzeichen(0.0) == "±0,00"
    assert q_text(1.0213) == "1,021" and q_text(2.345) == "2,35" and q_text(3.0001) == "gekippt" and q_text(1e9) == "gekippt"
    assert ridge_text(1e-5) == "0,00001" and ridge_text(0.1) == "0,1"
    assert C.GELEGENTLICH_BIS == 3 and C.MERKLICH == 4
