"""Presets und Permalink: vollständig, Werte auf den Reglerstufen, Standard-Preset gleich Standardeinstellung, Verdikt je Preset."""

import pytest

import kau_constants as C
import kau_messung as M
import kau_presets as P
from kau_evaluation import verdict_kippen


def test_jedes_preset_hat_alle_regler_und_hilfetext():
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP.get(name)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_werte_sind_erlaubt(name):
    for key, wert in C.PRESETS[name].items():
        spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
        assert P.begrenze(spec, wert) == wert, (name, key)


def test_erstes_preset_ist_der_standard():
    erstes = next(iter(C.PRESETS.values()))
    assert {P.PRESET_KEYS[k]: v for k, v in erstes.items()} == {key: spec.default for key, spec in P.SETTING_SPECS.items()}


@pytest.mark.parametrize("roh,erwartet", [("99", 32), ("-3", 1), ("7", 7), ("x", None), ("1.5", None)])
def test_begrenze_ganzzahl(roh, erwartet):
    assert P.begrenze(P.SETTING_SPECS["lauf_slider"], roh) == erwartet


def test_begrenze_auswahl_rastet_ein():
    assert P.begrenze(P.SETTING_SPECS["speicher_wahl"], "990") == 1000
    assert P.begrenze(P.SETTING_SPECS["wuerfel_wahl"], "0.14") == 0.1
    assert P.begrenze(P.SETTING_SPECS["wuerfel_wahl"], "nan") is None
    assert P.begrenze(P.SETTING_SPECS["kritiker_wahl"], "sonstiges") is None
    assert P.begrenze(P.SETTING_SPECS["kritiker_wahl"], "17x9") == "17x9"


# erwartete Verdikt-Zeile je Preset (Wortlaut der Kipp-Aussage aus Experiment 2)
ERWARTET = {
    "Biegsamer Kritiker (Voreinstellung)": ("error", "Kippt oft"),
    "Sehr biegsam: 17 × 9 Glocken": ("error", "Kippt oft"),
    "Steifer Kritiker": ("success", "Trägt"),
    "Viel Speicher (1000 Übergänge)": ("error", "Kippt oft"),       # weniger als bei 200 Übergängen, aber noch mehr als 3 von 32
    "Steif, aber wenig Würfeln": ("error", "Kippt oft"),
}


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_verdikt_je_preset(name):
    p = C.PRESETS[name]
    z = M.zelle(p["kritiker"], N=p["N"], sigma_e=p["wuerfel"], seed=p["seed"], mit_fehler=False)["z"]
    kind, text = verdict_kippen(z["gekippt"], z["n"])
    erwartet = ERWARTET[name]
    assert kind == erwartet[0] and erwartet[1] in text, (name, z["gekippt"])
