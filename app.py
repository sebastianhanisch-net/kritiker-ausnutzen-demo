"""Die Regel nutzt den Kritiker aus – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein biegsamer Kritiker schätzt, wie teuer eine Korrektur ist; die Regel nimmt je Zustand das Minimum der Schätzung und findet dabei auch Stellen, an denen der
Kritiker zu billig schätzt. Ein Schritt aus einem festen Speicher wird live gerechnet; Runden mit neuen Daten, die Tabellen und die zweite Strecke (Wagen) liegen
vorgerechnet in `kau_daten.json` (Neuberechnung: `tools/kau_erzeugen.py`).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import: gleiche Rundung auf jedem Rechner
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import numpy as np
import streamlit as st

import kau_constants as C
import kau_kritiker as K
import kau_messung as M
import kau_tabelle as T
from kau_evaluation import handbeispiel, komma, q_text, ridge_text, verdict_fehler, verdict_kippen, verdict_mittel, verdict_runden, verdict_schritt
from kau_layout import dunkles_design, kopf_css
from kau_pdf_export import bericht
from kau_presets import bounds, init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets, sync_query_params
from kau_visualization import X_BILD, figur_anteile, figur_daten, figur_folgen, figur_karte, figur_laeufe, figur_q, figur_runden

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Die Regel nutzt den Kritiker aus – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False, max_entries=64)
def _zelle(kritiker, N, sigma, seed, ridge=C.RIDGE_BASIS, zwei=False, straf=0.0, weite=None, mit_fehler=False):
    """Ein Verbesserungsschritt für 32 Läufe; nur Zahlen und Felder, damit der Zwischenspeicher klein bleibt."""
    r = M.zelle(kritiker, N=N, sigma_e=sigma, seed=seed, ridge=ridge, zwei=zwei, straf=straf, weite=weite, mit_fehler=mit_fehler)
    return dict(z=r["z"], J=r["J"], J_best=r["J_best"], J_alt=r["J_alt"], regel=r["regel"], thetas=r["thetas"], X=r["daten"][0], U=r["daten"][1],
                f_wahl=r["f_wahl"], f_zufall=r["f_zufall"])


@st.cache_data(show_spinner=False)
def _welt():
    """Zustandsraster, Startregel, beste Regel und wahrer Wert der Startregel (für die Karten)."""
    st_, g, J_best, u_best = M.aufgabe()
    ug = M.startgitter(st_, g, 1)
    return dict(x=g.x, start=ug[0], beste=u_best, V=g.wert(ug), J_best=J_best, J_start=float(g.mittlere_kosten(ug)[0]))


def _wahr(welt, x, u):
    """Wahres Q der Startregel an den Punkten x, u (beide (1, B))."""
    _, g, _, _ = M.aufgabe()
    return g.q_wahr(welt["V"], x, u)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in kau_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔍 Die Regel nutzt den Kritiker aus")

welt = _welt()

st.markdown(
    """
Viele Lernverfahren für **stetige Aktionen** bauen einen **Kritiker**, also eine Schätzung, wie teuer eine Korrektur in einer Lage ist, und nehmen dann die Korrektur, die er am **billigsten**
schätzt. Ein Kritiker mit vielen Freiheiten kann mehr Formen nachbilden, aber auch an Stellen mit wenig Daten weit danebenliegen. Diese Demo zeigt an einer sehr kleinen Aufgabe, was passiert,
wenn die Regel genau dort sucht.

**Ergebnis in einem Satz:** Ein biegsamer, kaum gedämpfter Kritiker, dessen Minimum die Regel sucht, macht die Regel hier in vielen Läufen viel schlechter, vor allem weil sie Stellen findet, an denen er zu billig
schätzt; bei 200 Übergängen und mäßigem Würfeln verhindern das ein steifer oder ein deutlich gedämpfter Kritiker (Ridge 0,1), Würfeln allein rettet den biegsamen dagegen nicht.

Weiter unten: **das Beispiel Schritt für Schritt**, **Was sucht sich die Regel aus?**, **Wann kippt es?**, **Was hilft?**, **Heilen neue Daten?**, **Wo die Annahmen enden** und die
**Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/kritiker-ausnutzen-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Prüfer, im Fach Kritiker, schätzt aus Beobachtungen, wie teuer eine Korrektur ist, und die neue Regel nimmt jeweils die Korrektur, die er am billigsten einschätzt. Dabei findet sie gern genau die Stellen, an denen er sich zu seinen Gunsten irrt: Dort sieht alles billig aus, obwohl es teuer ist.

Ein biegsamer Prüfer kann mehr Feinheiten nachbilden, liegt aber bei wenigen Beobachtungen auch eher stark daneben, und die Regel sucht gerade dort. Kräftiges Dämpfen, ein steifer Prüfer oder viel mehr Beobachtungen helfen. Nur kräftiger zu würfeln rettet den biegsamen, kaum gedämpften Prüfer bei wenigen Beobachtungen nicht.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/kritiker-ausnutzen-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Die Regel nutzt den Kritiker aus", expanded=True):
    st.markdown(
        r"""
1. **Die Aufgabe:** Eine Abweichung x vom Ziel soll klein bleiben. In jedem Schritt wählt man eine Korrektur u, eine **stetige Aktion**: eine Zahl zwischen −1 und +1, keine von wenigen Stufen.
Danach ist x + u + Störung die neue Abweichung. Ein Schritt kostet x² + u².
2. **Regel und Gewicht:** Eine **Regel** sagt zu jeder Abweichung x die Korrektur u. Die Startregel ist u = −0,3 x (an der Grenze abgeschnitten). Ein **Gewicht** ist eine Zahl, die aus Daten
gelernt wird, hier die Zahlen im Kritiker.
3. **Der Speicher:** Die Startregel fährt und würfelt dazu etwas an der Korrektur. Festgehalten werden Übergänge (x, u, Kosten, nächstes x).
4. **Der Kritiker** schätzt Q(x, u): die Kosten, wenn man jetzt u nimmt und danach weiter der Startregel folgt (künftige Schritte zählen mit dem Faktor 0,95 weniger). **Steif** heißt nur
quadratische Grundglieder; **biegsam** heißt zusätzlich Gauß-Glocken über (x, u), zum Beispiel 9 × 5 Glocken.
5. **Der gierige Schritt:** Je Abweichung nimmt die neue Regel die Korrektur, die der Kritiker am billigsten schätzt (41 Stufen). Bei Verfahren mit neuronalen Netzen sucht ein zweites Netz
dieses Minimum; hier wird einfach abgesucht.
6. **Das Maß J/J\*:** J sind die mittleren Kosten je Schritt einer Regel auf lange Sicht, J\* die der besten Regel mit derselben Grenze. 1 ist optimal, 2 heißt doppelt so teuer. **Gekippt**
nennt die Demo eine Regel mit J/J\* über 3. Die Demo zeigt dann keine Zahl: bei sehr schlechten Regeln läuft die Abweichung an den Rand des Rechengitters (±10), und die Zahl hinge an diesem Rand.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Kritiker und Speicher")
    kritiker = st.selectbox("Kritiker", options=C.KRITIKER_WERTE, key="kritiker_wahl", format_func=C.KRITIKER_NAMEN.get,
                            help="Glocken in x (Abweichung) mal Glocken in u (Korrektur). Mehr Glocken heißt biegsamer.")
    speicher_n = st.select_slider("Übergänge im Speicher", options=C.SPEICHER_WERTE, key="speicher_wahl")
    sigma = st.select_slider("Würfeln der Korrektur beim Sammeln", options=C.WUERFEL_WERTE, key="wuerfel_wahl", format_func=lambda v: komma(v, 1),
                             help="Streuung in Vielfachen der Grenze 1. Ab 1 landen viele Korrekturen an der Grenze.")
    st.header("⚙️ Lauf")
    lauf = st.slider("Lauf (eigener Speicher)", *bounds("lauf_slider"), key="lauf_slider", help="32 Läufe, jeder mit eigenem Speicher und eigenen Würfeln.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

sync_query_params({"kritiker_wahl": kritiker, "speicher_wahl": speicher_n, "wuerfel_wahl": sigma, "lauf_slider": int(lauf), "seed_input": int(seed)})

with st.spinner("Kritiker schätzen …"):
    r = _zelle(kritiker, int(speicher_n), float(sigma), int(seed), mit_fehler=True)
z = r["z"]
i = int(lauf) - 1
q_lauf = float(r["J"][i] / r["J_best"])

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3 = st.columns(3)
m1.metric(f"J/J* nach dem Schritt (Lauf {int(lauf)})", q_text(q_lauf), delta="1 = beste Regel", delta_color="off")
m2.metric("Gekippte Läufe", f"{z['gekippt']} von {z['n']}", delta="J/J* über 3", delta_color="off")
m3.metric("J/J* der Startregel", komma(r["J_alt"] / r["J_best"]), delta="vor dem Schritt", delta_color="off")
st.caption(
    f"Kritiker: {C.KRITIKER_NAMEN[kritiker]}, Speicher {speicher_n} Übergänge, Würfeln {komma(float(sigma), 1)}, Zufalls-Seed {int(seed)}; Glocken nur sehr schwach gedämpft (Ridge {ridge_text(C.RIDGE_BASIS)}). "
    "Die Kosten während des Sammelns sind nicht mitgezählt."
)

st.markdown("## ❓ Kernfrage: Macht der gierige Schritt die Regel besser?")
kind, text = verdict_schritt(z)
getattr(st, kind)(text)

zeilen_pdf = [("Kritiker", C.KRITIKER_NAMEN[kritiker]), ("Übergänge", speicher_n), ("Würfeln", komma(float(sigma), 1)), ("Zufalls-Seed", int(seed)),
              ("J/J* nach dem Schritt, Lauf " + str(int(lauf)), q_text(q_lauf)), ("Gekippte Läufe", f"{z['gekippt']} von {z['n']}"),
              ("J/J* der Startregel", komma(r["J_alt"] / r["J_best"]))]
if st.button("📄 PDF erstellen", key="pdf_knopf"):
    st.session_state["pdf"] = (bericht("Die Regel nutzt den Kritiker aus", zeilen_pdf, [verdict_schritt(z)[1], verdict_fehler(z)[1]]),
                               (kritiker, speicher_n, sigma, int(seed), int(lauf)))
if st.session_state.get("pdf", (None, None))[1] == (kritiker, speicher_n, sigma, int(seed), int(lauf)):
    st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="kritiker-ausnutzen.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("---")

# --- Wachsendes Beispiel --------------------------------------------------------------------------------------------------------------------

st.subheader("🧩 Das Beispiel Schritt für Schritt")
SCHRITTE = {1: "1 · Speicher sammeln", 2: "2 · Kritiker schätzen", 3: "3 · Minimum suchen", 4: "4 · Folgen ansehen"}
schritt = st.select_slider("Schritt anzeigen", options=list(SCHRITTE), value=3, key="schritt_wahl", format_func=SCHRITTE.get)

st_, g, _, _ = M.aufgabe()
mk = M.merkmale(st_, kritiker)
X, U = r["X"][i], r["U"][i]
thetas = [t[i:i + 1] for t in r["thetas"]]
if schritt == 1:
    st.plotly_chart(figur_daten(X, U, welt["x"], welt["start"], welt["beste"], st_.u_max), width="stretch", key="bild_speicher")
    st.caption(f"Lauf {int(lauf)}: {len(X)} Übergänge der Startregel mit Würfeln {komma(float(sigma), 1)}. Außerhalb der Punktwolke hat der Kritiker keine Daten.")
elif schritt in (2, 3):
    xk = np.linspace(-X_BILD, X_BILD, 81)
    uk = np.linspace(-st_.u_max, st_.u_max, 41)
    xm, um = np.meshgrid(xk, uk)
    wahr = _wahr(welt, xm.reshape(1, -1), um.reshape(1, -1))[0]
    hut = K.schaetzung(mk, thetas, xm.reshape(1, -1), um.reshape(1, -1))[0]
    fehler_karte = ((hut - wahr) / np.mean(wahr)).reshape(xm.shape)
    linie = None
    if schritt == 3:
        linie = K.gierige_regel(st_, mk, thetas, xk[None])[0]
    st.plotly_chart(figur_karte(xk, uk, fehler_karte, X, U, linie, st_.u_max), width="stretch", key="bild_karte")
    if schritt == 2:
        st.caption(
            "Farbe: Schätzung minus wahre Kosten Q, geteilt durch das mittlere wahre Q im Bild. Blau heißt zu billig, rot zu teuer. Die Punkte sind die Daten; "
            "weit weg davon ist die Schätzung oft unbrauchbar."
        )
    else:
        st.caption(
            "Dieselbe Karte mit der neuen Regel (schwarz): je Abweichung die Korrektur mit der kleinsten Schätzung. Läuft die Linie in blaue Flecken, nutzt die Regel den Kritiker aus."
        )
else:
    st.plotly_chart(figur_folgen(welt["x"], welt["start"], welt["beste"], r["regel"][i], st_.u_max), width="stretch", key="bild_folgen")
    st.caption(
        f"Lauf {int(lauf)}: J/J* der neuen Regel ist **{q_text(q_lauf)}** (Startregel {komma(r['J_alt'] / r['J_best'])}). "
        "Außerhalb der Daten darf die neue Regel beliebig springen; durch die Störung kann die Abweichung auf lange Sicht auch dorthin kommen."
    )

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was sucht sich die Regel aus?")
st.caption("Regler: Kritiker und Lauf (Seitenleiste) und die Abweichung x, an der unten geschaut wird.")
x0 = st.slider("Abweichung x", C.X0_MIN, C.X0_MAX, C.DEFAULT_X0, C.X0_STEP, key="x0_slider")
u_fein = np.linspace(-st_.u_max, st_.u_max, 81)
x_reihe = np.full((1, len(u_fein)), float(x0))
q_hut = K.schaetzung(mk, thetas, x_reihe, u_fein[None])[0]
q_wahr = _wahr(welt, x_reihe, u_fein[None])[0]
u_wahl = float(K.gierige_regel(st_, mk, thetas, np.array([[float(x0)]]))[0, 0])
u_beste_q = float(u_fein[np.argmin(q_wahr)])
st.plotly_chart(figur_q(u_fein, q_hut, q_wahr, u_wahl, u_beste_q), width="stretch", key="bild_q")
j_wahl = int(np.argmin(np.abs(u_fein - u_wahl)))
st.markdown(
    f"Bei x = {komma(float(x0))} wählt die Regel **u = {komma(u_wahl)}**. Der Kritiker schätzt dafür {komma(float(q_hut[j_wahl]))}, in Wahrheit (danach Startregel) kostet es "
    f"**{komma(float(q_wahr[j_wahl]))}**; die billigste Korrektur wäre u = {komma(u_beste_q)} mit {komma(float(q_wahr.min()))}."
)
kind, text = verdict_fehler(z)
getattr(st, kind)(text)
st.caption(
    f"Gemessen an je {M.M_FEHLER} gespeicherten Zuständen (höchstens so viele wie im Speicher) je Lauf: Fehler an der gewählten Korrektur im Median {komma(z['f_wahl'], 3)}, an einer "
    f"zufälligen {komma(z['f_zufall'], 3)} (Anteil am mittleren wahren Q; negativ heißt zu billig)."
)
with st.expander("Warum findet das Minimum gerade die Fehler? (Handbeispiel)"):
    st.markdown(
        "Angenommen, k Korrekturen kosten in Wahrheit alle **1**, und jede Schätzung liegt unabhängig davon bei ½ oder 1½ (je mit Wahrscheinlichkeit ½). Die billigste Schätzung ist dann "
        "½, außer wenn alle k Schätzungen 1½ sind. Ihr Erwartungswert ist ½ + (½)ᵏ: Je mehr Korrekturen zur Wahl stehen, desto näher an ½, obwohl jede in Wahrheit 1 kostet."
    )
    st.table([{"Korrekturen k": k_, "erwartete Schätzung der gewählten": komma(handbeispiel(k_), 4), "wahre Kosten": "1"} for k_ in (1, 2, 3, 5)])
    st.markdown(
        "Zählt bei zwei Korrekturen das **teurere von zwei unabhängigen** Urteilen je Korrektur, ist die erwartete Schätzung der gewählten 17/16 (bei k = 2), also etwas zu teuer; sind die zwei "
        "Urteile gleich, bleibt es bei ¾. Zwei Kritiker helfen also nur, soweit sie sich nicht gleich irren."
    )

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wann kippt es?")
st.caption("Regler (Seitenleiste): Kritiker, Übergänge im Speicher und Würfeln. Alle vier Kritiker sehen dieselben Daten. Live bis 1000 Übergänge; 4000 stehen in der Tabelle unten.")
gekippt_alle = []
with st.spinner("Vier Kritiker schätzen …"):
    for name in C.KRITIKER_WERTE:
        e_ = r if name == kritiker else _zelle(name, int(speicher_n), float(sigma), int(seed))
        gekippt_alle.append(e_["z"]["gekippt"])
st.plotly_chart(figur_anteile(list(C.KRITIKER_WERTE), gekippt_alle, z["n"], kritiker), width="stretch", key="bild_anteile")
kind, text = verdict_kippen(z["gekippt"], z["n"])
getattr(st, kind)(text)
with st.expander("Vorgerechnet: gekippte Läufe von 32 über das Würfeln und die Speichergröße"):
    st.markdown("**Würfeln** (200 Übergänge, Zufalls-Seeds 1000 / 2000 / 3000):")
    namen_w = {"steif": "steif", "5x3": "5 × 3", "9x5": "9 × 5", "17x9": "17 × 9", "9x5 gedämpft": "9 × 5, Ridge 0,1", "17x9 gedämpft": "17 × 9, Ridge 0,1"}
    wue = T.laden()["wuerfeln"]
    st.table([{"Kritiker": namen_w[n_], **{f"Würfeln {komma(float(se), 1)}": " / ".join(str(wue[n_][se][s]["gekippt"]) for s in ("1000", "2000", "3000")) for se in wue[n_]}}
              for n_ in namen_w])
    st.markdown("**Speichergröße** (Würfeln 0,3, Zufalls-Seeds 1000 / 2000):")
    spe = T.laden()["speicher"]
    st.table([{"Kritiker": namen_w[n_], **{f"N = {N}": " / ".join(str(spe[n_][N][s]["gekippt"]) for s in ("1000", "2000")) for N in spe[n_]}} for n_ in C.KRITIKER_WERTE])

st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Was hilft?")
st.caption(f"Regler: Gegenmittel, seine Stärke und der biegsame Kritiker. Verglichen mit demselben Kritiker ohne Gegenmittel; {C.E3_N} Übergänge, Würfeln {komma(C.E3_SIGMA, 1)}, "
           "Zufalls-Seed wie links.")
e1, e2, e3 = st.columns(3)
mittel = e1.selectbox("Gegenmittel", options=C.MITTEL_WERTE, key="mittel_wahl", format_func=C.MITTEL_NAMEN.get)
kw = {}
if mittel == "ridge":
    staerke = e2.select_slider("Stärke der Dämpfung", options=C.RIDGE_STAERKEN, value=C.RIDGE_DEFAULT, key="staerke_ridge", format_func=ridge_text)
    kw["ridge"] = float(staerke)
elif mittel == "strafe":
    staerke = e2.select_slider("Stärke der Strafe", options=C.STRAFE_STAERKEN, value=C.STRAFE_DEFAULT, key="staerke_strafe", format_func=lambda v: komma(v, 1))
    kw["straf"] = float(staerke)
elif mittel == "naehe":
    staerke = e2.select_slider("Abstand zur Startregel höchstens", options=C.NAEHE_STAERKEN, value=C.NAEHE_DEFAULT, key="staerke_naehe", format_func=lambda v: komma(v, 1))
    kw["weite"] = float(staerke)
else:
    e2.markdown("Ohne Stärke: beide Kritiker bekommen je die Hälfte der Übergänge, und je Korrektur zählt die teurere Schätzung.")
    kw["zwei"] = True
kritiker3 = e3.selectbox("Biegsamer Kritiker", options=C.KRITIKER_E3, index=1, key="kritiker3_wahl", format_func=C.KRITIKER_NAMEN.get)
with st.spinner("Vergleichen …"):
    ohne = _zelle(kritiker3, C.E3_N, C.E3_SIGMA, int(seed))
    mit = _zelle(kritiker3, C.E3_N, C.E3_SIGMA, int(seed), **kw)
st.plotly_chart(figur_laeufe(ohne["J"] / ohne["J_best"], mit["J"] / mit["J_best"]), width="stretch", key="bild_laeufe")
st.table([{"": name_, "gekippt": f"{e['z']['gekippt']} von 32", "teurer als die Startregel": f"{e['z']['schlechter']} von 32", "J/J* im Median": q_text(e["z"]["median"])}
          for name_, e in (("ohne", ohne), ("mit Gegenmittel", mit))])
kind, text = verdict_mittel(ohne["z"], mit["z"])
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Heilen neue Daten?")
st.caption("Regler: wie neue Daten dazukommen, die Dämpfung und die Strecke. Acht Runden gieriger Schritte, vorgerechnet (Zufalls-Seed 1000, je Lauf 200 Übergänge je Runde, Würfeln 0,3).")
st.markdown("Der **Gegenfall** liegt bei der stabilen Strecke a = 0,5: dort holen angehäufte Daten den biegsamen Kritiker nach einigen Runden zurück, bei a = 1 höchstens zum Teil, den sehr biegsamen kaum.")
f1, f2, f3 = st.columns(3)
art = f1.selectbox("Daten je Runde", options=C.RUNDEN_ARTEN, index=C.RUNDEN_ARTEN.index(C.DEFAULT_ART), key="art_wahl", format_func=C.RUNDEN_NAMEN.get)
ridge4 = f2.select_slider("Dämpfung (Ridge)", options=C.RUNDEN_RIDGE, value=C.RUNDEN_RIDGE[0], key="ridge4_wahl", format_func=ridge_text)
a4 = f3.selectbox("Strecke", options=C.RUNDEN_A, key="a4_wahl", format_func=lambda v: "x' = x + u + Störung (a = 1)" if v == 1.0 else "x' = 0,5 x + u + Störung (a = 0,5)")
reihen = {k_: T.runden(art, float(ridge4), float(a4), k_) for k_ in C.RUNDEN_KRITIKER}
st.plotly_chart(figur_runden(reihen, 32), width="stretch", key="bild_runden")
for k_ in C.RUNDEN_KRITIKER:
    kind, text = verdict_runden(reihen[k_])
    getattr(st, kind)(f"{C.KRITIKER_NAMEN[k_]}: {text}")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was das bedeutet |
|---|---|
| **Kritiker mit linearen Gewichten** über festen Glocken | Gelöst wird eine Gleichung (kleinste Quadrate), kein Netz, kein Gradientenverfahren. Über neuronale Netze sagt die Demo nichts. |
| **Ein fester Speicher** (außer bei den vorgerechneten Runden) und gieriges Absuchen | Verfahren wie DDPG, TD3 oder SAC lernen mit Netzen Schritt für Schritt und suchen mit einem zweiten Netz. Hier steht nur die Idee dahinter. |
| **Zwei Kritiker aus je einer Speicherhälfte** | Das ist nicht TD3 (dort zwei Netze auf demselben Speicher). Aus demselben Speicher mit denselben Merkmalen wären zwei Kritiker hier identisch. |
| **Eine Abweichung, eine Korrektur** | Mit mehr Größen wächst die Zahl der Glocken schnell; unten eine Messung am Wagen. |
| **Grenze der Korrektur** | Ohne sie wäre Q der Startregel genau quadratisch. Erst die Grenze macht es krumm; das können Glocken nachbilden. |
| **„Gekippt“ ab J/J\\* über 3** | Bei anderer Schwelle ändern sich die Zählungen. Für gekippte Regeln zeigt die Demo keine Zahl, weil sehr schlechte Regeln am Rand des Rechengitters hängen. |
"""
)
with st.expander("Andere Strecken, Grenzen und Störungen (gekippte Läufe von 32, Zufalls-Seed 1000)"):
    w_ = T.laden()["welten"]
    st.table([{"Welt": name_, "J/J* Startregel": komma(d["J_start_q"]), "steif": d["steif"]["gekippt"], "5 × 3": d["5x3"]["gekippt"], "9 × 5": d["9x5"]["gekippt"],
               "17 × 9": d["17x9"]["gekippt"]} for name_, d in w_.items()])
    st.markdown("Ausgangsfall zum Vergleich: a = 1, Störung 0,5, Grenze 1, r = 1. Eine Strecke mit a über 1 lässt sich mit begrenzter Korrektur nicht aus jeder Abweichung zurückholen (hier: a = 1,2 und |u| ≤ 1 nicht ab |x| über 5) und wird deshalb nicht gemessen.")
with st.expander("Zweite Strecke: Wagen (Ort und Geschwindigkeit, Beschleunigung als Korrektur)"):
    st.markdown("Ein Schritt aus der Startregel 0,6·K\\* (K\\*: beste Regel ohne Grenze); J/J\\* durch Simulation gegen die beste Gitterregel, gleiche Würfel. Die Startregel liegt bei J/J\\* 1,44. "
                "Gekippte Läufe von 32, Zufalls-Seeds 1000 / 2000.")
    wag = T.laden()["wagen"]
    namen_g = {"0_1e-05": "steif", "3_1e-05": "3 × 3 × 3 Glocken", "5_1e-05": "5 × 5 × 5 Glocken", "5_0.001": "5 × 5 × 5, Ridge 0,001", "5_0.1": "5 × 5 × 5, Ridge 0,1"}
    st.table([{"Kritiker": namen_g[k_], **{f"N = {N}": " / ".join(str(wag[N][k_][s]["gekippt"]) for s in ("1000", "2000")) for N in wag}} for k_ in namen_g])
with st.expander("Ist es nur Hochrechnen auf nie gesehene Zustände?"):
    ber = T.laden()["bereich"]
    st.markdown(
        "Nein, nicht nur. Lässt man die neue Regel den Kritiker nur mit Zuständen aus dem Bereich des Speichers befragen (außerhalb wird x für die Abfrage an den Rand gesetzt), kippt es weiter:"
    )
    st.table([{"Kritiker": {"5x3": "5 × 3", "9x5": "9 × 5", "17x9": "17 × 9"}[k_], **{f"Zufalls-Seed {s}": f"{ber[k_][s]['gekippt']} von 32" for s in ("1000", "2000")}}
              for k_ in ("5x3", "9x5", "17x9")])

st.markdown("---")

# --- Mathematik -----------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/kritiker-ausnutzen-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind eine Abweichung $x$, eine Korrektur $u$ mit $|u| \le u_{\max}$, eine Strecke $x' = a\,x + u + w$, Kosten je Schritt und ein Speicher aus Übergängen der Startregel. Gesucht ist eine bessere Regel aus dem Kritiker.

| Symbol | Bedeutung |
|---|---|
| $x$, $u$, $x'$ | Abweichung, Korrektur, nächste Abweichung |
| $\varphi(x,u)$, $\theta$ | Merkmale und Gewichte des Kritikers |
| $\hat Q(x,u)$ | Schätzung der Kosten einer Korrektur |
| $\gamma$ | Faktor für spätere Kosten |
| $\lambda$ | Ridge-Dämpfung der Glockengewichte |
| $J$, $J^*$ | mittlere Kosten je Schritt einer Regel und der besten Regel |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/kritiker-ausnutzen-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: eine Abweichung $x$, eine Korrektur $u$ mit $|u| \le u_{\max}$, die Strecke $x' = a\,x + u + w$ mit $w \sim N(0, s^2)$, Kosten $x^2 + r\,u^2$ je Schritt,
ein Speicher aus Übergängen $(x_i, u_i, c_i, x'_i)$ der Startregel $\pi_0(x) = -0{,}3\,x$ (abgeschnitten) plus Würfeln. Gesucht: eine bessere Regel aus dem Kritiker.

| Symbol | Bedeutung |
|---|---|
| $x, u, x'$ | Abweichung, Korrektur, nächste Abweichung |
| $a, r, s, u_{\max}$ | Strecke, Gewicht der Korrekturkosten, Störung, Grenze (Voreinstellung 1; 1; 0,5; 1) |
| $\gamma$ | Faktor für spätere Kosten, hier 0,95 |
| $\varphi(x,u)$ | Merkmale: $1,\ 4(x/4)^2,\ (u/u_{\max})^2,\ 2\,(x/4)(u/u_{\max})$ und je Glocke $e^{-(x-c_x)^2/2h_x^2}\,e^{-(u-c_u)^2/2h_u^2}$ |
| $\theta$ | Gewichte des Kritikers, $\hat Q(x,u) = \theta^\top \varphi(x,u)$ |
| $\lambda$ | Ridge: Dämpfung der Glockengewichte |
| $J,\ J^*$ | mittlere Kosten je Schritt einer Regel, der besten Regel |

**Kritiker der festen Regel** $\pi$ (kleinste Quadrate im Sinne von LSTD), mit $\varphi_i = \varphi(x_i,u_i)$ und $\varphi'_i = \varphi(x'_i, \pi(x'_i))$:
$$\Big(\frac1N \sum_i \varphi_i (\varphi_i - \gamma \varphi'_i)^\top + \lambda\,D\Big)\,\theta = \frac1N \sum_i \varphi_i\, c_i ,$$
wobei $D$ diagonal ist mit 0 für die vier quadratischen Grundglieder und 1 für die Glocken.

**Gieriger Schritt:** $\pi_{\text{neu}}(x) = \arg\min_{u \in U} \hat Q(x,u)$ mit 41 gleich weit verteilten Stufen $U$ in $[-u_{\max}, u_{\max}]$. Zwei Kritiker (je aus einer Hälfte des Speichers):
das Maximum der beiden Schätzungen. Strafe mit Stärke $\kappa$: $\hat Q + \kappa\,(u - \pi_0(x))^2$. Nähe: nur $|u - \pi_0(x)| \le d$.

**Bewertung** ohne Zufall: $J(\pi)$ aus der stationären Verteilung der Übergangsmatrix auf einem Gitter aus 201 Punkten in $[-10, 10]$ (Störung mit 7 Knoten, lineare Interpolation).
$J^*$: beste Regel für dieselben mittleren Kosten auf demselben Gitter (Politikiteration, 201 Stufen). **Grenze:** Außerhalb $[-10, 10]$ wird an den Rand gesetzt. Bei sehr
schlechten Regeln hängen die Kosten an diesem Rand; für gekippte Regeln zeigt die Demo deshalb keine Zahl.

**Literatur.** S. Fujimoto, H. van Hoof, D. Meger: *Addressing Function Approximation Error in Actor-Critic Methods*, 2018, arXiv 1802.09477v3 (Haupttext gelesen). Dort: auch eine Regel, die
dem Kritiker schrittweise folgt, führt zu Überschätzung (§4.1, für hinreichend kleine Schritte unter Annahmen; mit Experimenten), und die Arbeit schlägt zwei Kritiker vor (TD3). Zu linearen Kritikern wie hier
sagt die Arbeit nichts, und nichts davon ist hier nachgerechnet.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
