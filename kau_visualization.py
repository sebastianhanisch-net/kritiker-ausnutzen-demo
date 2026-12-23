"""Plotly-Abbildungen. Alle Achsen sind fest (`fixedrange`), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import kau_constants as C

X_BILD = 4.0              # halbe Breite der Zustandsachse in den Karten (so weit reicht das Glockenraster)
FARBBEREICH = 0.5         # Fehleranteil, ab dem die Farbe gesättigt ist
GEKIPPT_HOEHE = 4.0       # Höhe, in der gekippte Läufe im Punktdiagramm gezeichnet werden


def _fest(fig, hoehe=360, legende_y=-0.22):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=legende_y), plot_bgcolor="rgba(0,0,0,0)")
    return fig


def figur_daten(X, U, x, start, beste, u_max: float):
    """Gespeicherte Übergänge eines Laufs als Punkte (Abweichung, Korrektur) mit der Startregel und der besten Regel."""
    fig = go.Figure()
    fig.add_scatter(x=np.round(X, 4), y=np.round(U, 4), mode="markers", name="gespeicherte Übergänge", marker=dict(color=C.FARBE_DATEN, size=6))
    fig.add_scatter(x=x, y=np.round(start, 4), mode="lines", name="Startregel u = −0,3 x", line=dict(color=C.FARBE_START, width=2))
    fig.add_scatter(x=x, y=np.round(beste, 4), mode="lines", name="beste Regel", line=dict(color=C.FARBE_BESTE, width=2, dash="dash"))
    fig.update_xaxes(title="Abweichung x", range=[-X_BILD, X_BILD])
    fig.update_yaxes(title="Korrektur u", range=[-1.08 * u_max, 1.08 * u_max])
    return _fest(fig)


def figur_karte(xk, uk, fehler, X, U, regel=None, u_max: float = 1.0):
    """Schätzfehler des Kritikers als Karte: Anteil (Q geschätzt − Q wahr)/mittleres Q. Blau: zu billig geschätzt, rot: zu teuer (in plotly.py braucht das die umgedrehte Skala "RdBu_r"). Punkte: Daten."""
    fig = go.Figure()
    fig.add_heatmap(x=np.round(xk, 3), y=np.round(uk, 3), z=np.round(np.clip(fehler, -5, 5), 3).tolist(), zmin=-FARBBEREICH, zmax=FARBBEREICH,
                    zmid=0.0, colorscale="RdBu_r", colorbar=dict(title=dict(text="Fehler", side="top"), tickvals=[-0.5, 0, 0.5],
                                                                  ticktext=["zu billig", "0", "zu teuer"]),
                    hovertemplate="x = %{x}, u = %{y}: %{z:.2f}<extra></extra>")
    fig.add_scatter(x=np.round(X, 4), y=np.round(U, 4), mode="markers", name="gespeicherte Übergänge", marker=dict(color="rgba(0,0,0,0.6)", size=5))
    if regel is not None:
        fig.add_scatter(x=np.round(xk, 3), y=np.round(regel, 3), mode="lines", name="neue Regel (Minimum des Kritikers)", line=dict(color="#111111", width=3))
    fig.update_xaxes(title="Abweichung x", range=[-X_BILD, X_BILD])
    fig.update_yaxes(title="Korrektur u", range=[-1.02 * u_max, 1.02 * u_max])
    return _fest(fig, 400)


def figur_folgen(x, start, beste, neu, u_max: float):
    """Die drei Regeln über der Abweichung."""
    fig = go.Figure()
    fig.add_scatter(x=np.round(x, 3), y=np.round(start, 4), mode="lines", name="Startregel", line=dict(color=C.FARBE_START, width=2))
    fig.add_scatter(x=np.round(x, 3), y=np.round(beste, 4), mode="lines", name="beste Regel", line=dict(color=C.FARBE_BESTE, width=2, dash="dash"))
    fig.add_scatter(x=np.round(x, 3), y=np.round(neu, 4), mode="lines", name="neue Regel", line=dict(color=C.FARBE_REGEL, width=3))
    fig.update_xaxes(title="Abweichung x", range=[-10, 10])
    fig.update_yaxes(title="Korrektur u", range=[-1.08 * u_max, 1.08 * u_max])
    return _fest(fig)


def figur_q(u, q_hut, q_wahr, u_wahl: float, u_beste: float):
    """Geschätzte und wahre Kosten an einem Zustand über alle Korrekturen."""
    fig = go.Figure()
    fig.add_scatter(x=np.round(u, 4), y=np.round(q_wahr, 4), mode="lines", name="wahre Kosten Q", line=dict(color=C.FARBE_WAHR, width=2))
    fig.add_scatter(x=np.round(u, 4), y=np.round(q_hut, 4), mode="lines", name="Schätzung des Kritikers", line=dict(color=C.FARBE_KRITIKER, width=2))
    lo = float(min(np.min(q_hut), np.min(q_wahr)))
    hi = float(max(np.max(q_wahr), np.max(q_hut)))
    rand = 0.08 * max(hi - lo, 1e-9)
    for wert, text, farbe in ((u_wahl, "gewählt (Minimum der Schätzung)", C.FARBE_REGEL), (u_beste, "wirklich billigste Korrektur", C.FARBE_BESTE)):
        fig.add_scatter(x=[wert, wert], y=[lo - rand, hi + rand], mode="lines", name=text, line=dict(color=farbe, dash="dot", width=2))
    fig.update_xaxes(title="Korrektur u")
    fig.update_yaxes(title="erwartete diskontierte Kosten", range=[lo - rand, hi + rand])
    return _fest(fig)


def figur_anteile(namen, gekippt, n: int, gewaehlt: str):
    """Anteil gekippter Läufe je Kritiker."""
    fig = go.Figure()
    farben = [C.FARBEN_KRITIKER[k] if k == gewaehlt else "rgba(150,150,150,0.55)" for k in namen]
    fig.add_bar(x=[C.KRITIKER_NAMEN[k] for k in namen], y=[100 * v / n for v in gekippt], marker_color=farben,
                text=[f"{v} von {n}" for v in gekippt], textposition="outside", name="gekippt")
    fig.update_yaxes(title="gekippte Läufe in %", range=[0, 110])
    return _fest(fig, 340)


def figur_laeufe(q_ohne, q_mit, grenze: float = 3.0):
    """J/J* je Lauf ohne und mit Gegenmittel; gekippte Läufe stehen gesammelt oben."""
    fig = go.Figure()
    n = len(q_ohne)
    laeufe = list(range(1, n + 1))
    for q, name, farbe, sym in ((q_ohne, "ohne", C.FARBE_START, "circle-open"), (q_mit, "mit Gegenmittel", C.FARBE_REGEL, "circle")):
        y = np.where(np.asarray(q) > grenze, GEKIPPT_HOEHE, np.asarray(q))
        fig.add_scatter(x=laeufe, y=np.round(y, 4), mode="markers", name=name, marker=dict(color=farbe, size=9, symbol=sym, line=dict(width=2)))
    fig.add_hline(y=grenze, line=dict(color=C.FARBE_KRITIKER, dash="dash"), annotation_text="darüber: gekippt", annotation_position="top left")
    fig.update_xaxes(title="Lauf", range=[0, n + 1])
    fig.update_yaxes(title="J/J* (gekippte bei 4 gezeichnet)", range=[0.9, 4.4])
    return _fest(fig)


def figur_runden(reihen: dict, n: int):
    """Gekippte Läufe je Runde für drei Kritiker."""
    fig = go.Figure()
    for krit, reihe in reihen.items():
        fig.add_scatter(x=list(range(1, len(reihe) + 1)), y=[z["gekippt"] for z in reihe], mode="lines+markers", name=C.KRITIKER_NAMEN[krit],
                        line=dict(color=C.FARBEN_KRITIKER[krit], width=2))
    fig.update_xaxes(title="Runde (ein gieriger Schritt je Runde)", dtick=1)
    fig.update_yaxes(title="gekippte Läufe", range=[-1, n + 1])
    return _fest(fig, 340)
