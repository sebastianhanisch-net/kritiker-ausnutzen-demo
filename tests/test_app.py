"""AppTest: Standardlauf, jedes Preset, Permalink, Reglergrenzen, alle Bedienelemente der Experimente und der PDF-Knopf."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import kau_constants as C
import kau_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app(**params) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    for k, v in params.items():
        at.query_params[k] = str(v)
    at.run()
    _ok(at)
    return at


def _ok(at):
    assert not at.exception, [str(e) for e in at.exception]


def _verdikte(at):
    return [e.value for art in ("success", "info", "warning", "error") for e in getattr(at, art)]


def test_standardlauf_zeigt_ergebnis_und_verdikte():
    at = _app()
    namen = [m.label for m in at.metric]
    assert namen == ["J/J* nach dem Schritt (Lauf 1)", "Gekippte Läufe", "J/J* der Startregel"]
    assert at.metric[1].value == "22 von 32"
    texte = _verdikte(at)
    assert any("Der Schritt kippt oft" in t for t in texte) and any("Sucht Fehler:" in t for t in texte)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    _ok(at)
    assert at.session_state["kritiker_wahl"] == C.PRESETS[name]["kritiker"]


@pytest.mark.parametrize("schritt", [1, 2, 3, 4])
def test_jeder_schritt_des_beispiels(schritt):
    at = _app()
    at.select_slider(key="schritt_wahl").set_value(schritt).run()
    _ok(at)


@pytest.mark.parametrize("x0", [C.X0_MIN, C.X0_MAX])
def test_abweichung_an_den_grenzen(x0):
    at = _app()
    at.slider(key="x0_slider").set_value(x0).run()
    _ok(at)


@pytest.mark.parametrize("mittel", C.MITTEL_WERTE)
def test_jedes_gegenmittel_und_seine_staerken(mittel):
    at = _app()
    at.selectbox(key="mittel_wahl").set_value(mittel).run()
    _ok(at)
    key = {"ridge": "staerke_ridge", "strafe": "staerke_strafe", "naehe": "staerke_naehe"}.get(mittel)
    stufen = {"ridge": C.RIDGE_STAERKEN, "strafe": C.STRAFE_STAERKEN, "naehe": C.NAEHE_STAERKEN}.get(mittel, ())
    for stufe in (stufen[0], stufen[-1]) if stufen else ():
        at.select_slider(key=key).set_value(stufe).run()
        _ok(at)
    for kritiker in C.KRITIKER_E3:
        at.selectbox(key="kritiker3_wahl").set_value(kritiker).run()
        _ok(at)


def test_alle_runden_einstellungen():
    at = _app()
    for art in C.RUNDEN_ARTEN:
        at.selectbox(key="art_wahl").set_value(art)
        for ridge in C.RUNDEN_RIDGE:
            for a in C.RUNDEN_A:
                at.select_slider(key="ridge4_wahl").set_value(ridge)
                at.selectbox(key="a4_wahl").set_value(a)
                at.run()
                _ok(at)


def _setzen(at, key, wert):
    if key == "kritiker_wahl":
        at.selectbox(key=key).set_value(wert)
    elif key in ("speicher_wahl", "wuerfel_wahl"):
        at.select_slider(key=key).set_value(wert)
    elif key == "lauf_slider":
        at.slider(key=key).set_value(wert)
    else:
        at.number_input(key=key).set_value(wert)


@pytest.mark.parametrize("key", list(P.SETTING_SPECS))
def test_regler_der_seitenleiste_an_den_grenzen(key):
    """Je Regler nur dieser an der Grenze, die übrigen auf dem Standard (sonst rechnet der Test teure Kombinationen)."""
    at = _app()
    spec = P.SETTING_SPECS[key]
    for wert in (spec.lo, spec.hi):
        _setzen(at, key, wert)
        at.run()
        _ok(at)


def test_permalink_wird_uebernommen_und_geklemmt():
    at = _app(kritiker="17x9", N=990, sigma=3.5, lauf=99, seed=5)
    assert (at.session_state["kritiker_wahl"], at.session_state["speicher_wahl"], at.session_state["wuerfel_wahl"]) == ("17x9", 1000, 4.0)
    assert (at.session_state["lauf_slider"], at.session_state["seed_input"]) == (32, 5)


def test_unbrauchbarer_permalink_faellt_auf_den_standard():
    at = _app(kritiker="xx", N="abc", sigma="nan")
    assert (at.session_state["kritiker_wahl"], at.session_state["speicher_wahl"], at.session_state["wuerfel_wahl"]) == ("9x5", 200, 0.3)


def test_neuer_zufalls_seed_und_pdf():
    at = _app()
    at.button(key="pdf_knopf").click().run()
    _ok(at)
    assert at.session_state["pdf"][0][:4] == b"%PDF"
    knopf = next(b for b in at.sidebar.button if "Zufalls-Seed" in b.label)
    knopf.click().run()
    _ok(at)
