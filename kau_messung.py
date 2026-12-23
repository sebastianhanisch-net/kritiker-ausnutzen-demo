"""Messungen der Demo: eine Zelle (ein Schritt der Regel aus festem Speicher), Runden mit und ohne neue Daten, Wagen als zweite Strecke.

Derselbe Weg wird live in der App und beim Vorrechnen (`tools/kau_erzeugen.py`) benutzt. Ein Lauf hat seinen eigenen Speicher und seine eigenen
Würfel; „gekippt“ heißt: J/J* über GRENZE_GEKIPPT."""

import functools

import numpy as np

import kau_kritiker as k
import kau_rng as rng
import kau_welt as w

KRITIKER = {"steif": (0, 0), "5x3": (5, 3), "9x5": (9, 5), "17x9": (17, 9)}
GRENZE_GEKIPPT = 3.0          # J/J* darüber gilt als gekippt
L = 32                        # Läufe (jeder mit eigenem Speicher)
M_FEHLER = 200                # gespeicherte Zustände je Lauf, an denen der Schätzfehler gemessen wird
SCHWELLE_FEHLER = 0.05        # „billiger als zufällig“: Unterschied der Fehleranteile über diesem Wert


@functools.lru_cache(maxsize=16)
def aufgabe(a: float = 1.0, s: float = 0.5, r: float = 1.0, u_max: float = 1.0):
    """(Strecke, Gitter, J* = mittlere Kosten der besten Gitterregel, beste Regel)."""
    st = w.skalar(a=a, s=s, r=r, u_max=u_max)
    g = k.Gitter(st)
    u_best = g.beste_regel()
    return st, g, float(g.mittlere_kosten(u_best[None])[0]), u_best


def merkmale(st, kritiker: str) -> k.Merkmale:
    nx, nu = KRITIKER[kritiker]
    return k.Merkmale(st.u_max, nx, nu)


def startgitter(st, g, anzahl: int = L):
    return np.broadcast_to(k.startregel(st, g.x), (anzahl, g.G)).copy()


def kritiker_gewichte(st, g, mk, daten, ug, *, ridge: float, zwei: bool = False):
    """Liste der Gewichte: ein Kritiker aus dem ganzen Speicher oder zwei aus je einer Hälfte (gerade und ungerade Schritte)."""
    X, U, C, Xn = daten
    teile = [slice(0, None, 2), slice(1, None, 2)] if zwei else [slice(None)]
    return [k.lstd(mk, (X[:, t], U[:, t], C[:, t], Xn[:, t]), g.interpoliert(ug, Xn[:, t]), ridge) for t in teile]


def neue_regel(st, g, mk, thetas, *, straf: float = 0.0, weite: float | None = None):
    """Ein gieriger Schritt auf allen Gitterpunkten."""
    n = thetas[0].shape[0]
    return k.gierige_regel(st, mk, thetas, np.broadcast_to(g.x, (n, g.G)), straf, weite)


def fehler(st, g, mk, thetas, ug, X, seed: int, *, straf: float = 0.0, weite: float | None = None, m: int = M_FEHLER):
    """Schätzfehler je Lauf an den ersten m gespeicherten Zuständen, als Anteil am mittleren wahren Q: (an der gewählten, an einer zufälligen
    Stellgröße). Negativ heißt: der Kritiker schätzt zu billig. `ug` ist die Regel, deren Kritiker geschätzt wurde."""
    n = X.shape[0]
    xs = X[:, :m]
    V = np.broadcast_to(g.wert(ug[:1]), ug.shape) if np.all(ug == ug[0]) else g.wert(ug)     # gleiche Regel in allen Läufen: nur einmal lösen
    u_wahl = k.gierige_regel(st, mk, thetas, xs, straf, weite)
    u_zufall = st.u_max * (2 * rng.uniform(seed, rng.STROM_AKTION, np.arange(n)[:, None], np.arange(xs.shape[1])[None, :]) - 1)

    def anteil(u):
        wahr = g.q_wahr(V, xs, u)
        return (k.schaetzung(mk, thetas, xs, u) - wahr).mean(axis=1) / wahr.mean(axis=1)

    return anteil(u_wahl), anteil(u_zufall)


def q90(werte) -> float:
    s = np.sort(werte)
    return float(s[int(np.ceil(0.9 * len(s))) - 1])


def zusammenfassung(J, J_alt, J_best, f_wahl=None, f_zufall=None) -> dict:
    """Kennzahlen aus J je Lauf: Median und q90 von J/J*, Zahl der gekippten und der schlechter als die Startregel gewordenen Läufe."""
    q = np.asarray(J) / J_best
    z = dict(n=int(len(q)), median=float(np.median(q)), q90=q90(q), gekippt=int(np.sum(q > GRENZE_GEKIPPT)),
             gekippt_2=int(np.sum(q > 2.0)), gekippt_10=int(np.sum(q > 10.0)), schlechter=int(np.sum(np.asarray(J) > J_alt)))
    if f_wahl is not None:
        d = f_wahl - f_zufall
        z.update(f_wahl=float(np.median(f_wahl)), f_zufall=float(np.median(f_zufall)), f_d=float(np.median(d)),
                 billiger=int(np.sum(d < -SCHWELLE_FEHLER)))
    return z


def zelle(kritiker: str, *, N: int = 200, sigma_e: float = 0.3, ridge: float = 1e-5, seed: int = 1000, a: float = 1.0, s: float = 0.5,
          r: float = 1.0, u_max: float = 1.0, zwei: bool = False, straf: float = 0.0, weite: float | None = None, anzahl: int = L,
          mit_fehler: bool = True) -> dict:
    """Ein Verbesserungsschritt von der Startregel aus. Rückgabe: Kennzahlen ('z'), J je Lauf, neue Regel, Gewichte, Speicher, J*, J der Startregel."""
    st, g, J_best, u_best = aufgabe(a, s, r, u_max)
    mk = merkmale(st, kritiker)
    daten = k.speicher(st, N, np.arange(anzahl), seed, sigma_e)
    ug = startgitter(st, g, anzahl)
    thetas = kritiker_gewichte(st, g, mk, daten, ug, ridge=ridge, zwei=zwei)
    neu = neue_regel(st, g, mk, thetas, straf=straf, weite=weite)
    J = g.mittlere_kosten(neu)
    J_alt = float(g.mittlere_kosten(ug[:1])[0])
    f_wahl = f_zufall = None
    if mit_fehler:
        f_wahl, f_zufall = fehler(st, g, mk, thetas, ug, daten[0], seed, straf=straf, weite=weite)
    return dict(z=zusammenfassung(J, J_alt, J_best, f_wahl, f_zufall), J=J, J_alt=J_alt, J_best=J_best, u_best=u_best, regel=neu,
                thetas=thetas, daten=daten, f_wahl=f_wahl, f_zufall=f_zufall, mk=mk, st=st, g=g)


def simuliert(r: dict, *, seed: int = 4242, laeufe: int = 1000, T: int = 600) -> np.ndarray:
    """J/J* je Lauf aus einer Simulation endlicher Länge (gleiche Würfel für jede Regel) statt aus der stationären Verteilung des Gitters.
    Gegenprobe für „gekippt“: Startzustände normalverteilt, Regeln zwischen den Gitterpunkten linear interpoliert."""
    st, g = r["st"], r["g"]
    ub = r["u_best"]
    J_best = w.kosten_simuliert(st, lambda x: g.interpoliert(ub[None], x.T)[0][:, None], seed=seed, laeufe=laeufe, T=T)
    aus = []
    for i in range(len(r["regel"])):
        ug = r["regel"][i:i + 1]
        aus.append(w.kosten_simuliert(st, lambda x: g.interpoliert(ug, x.T)[0][:, None], seed=seed, laeufe=laeufe, T=T) / J_best)
    return np.array(aus)


def datenbereich(kritiker: str, *, N: int = 200, sigma_e: float = 0.3, ridge: float = 1e-5, seed: int = 1000) -> dict:
    """Wie `zelle`, aber die Regel fragt den Kritiker an jedem Punkt nur mit einem Zustand aus dem Bereich der gespeicherten Zustände
    (kleinster bis größter je Lauf; außerhalb wird x für die Abfrage geklemmt)."""
    st, g, J_best, _ = aufgabe()
    mk = merkmale(st, kritiker)
    daten = k.speicher(st, N, np.arange(L), seed, sigma_e)
    ug = startgitter(st, g)
    thetas = kritiker_gewichte(st, g, mk, daten, ug, ridge=ridge)
    lo, hi = daten[0].min(axis=1)[:, None], daten[0].max(axis=1)[:, None]
    xg = np.clip(np.broadcast_to(g.x, (L, g.G)), lo, hi)
    neu = k.gierige_regel(st, mk, thetas, xg)
    z = zusammenfassung(g.mittlere_kosten(neu), float(g.mittlere_kosten(ug[:1])[0]), J_best)
    z.update(x_min=float(np.median(lo)), x_max=float(np.median(hi)))
    return z


def runden(kritiker: str, art: str, *, ridge: float = 1e-5, a: float = 1.0, seed: int = 1000, N: int = 200, sigma_e: float = 0.3,
           anzahl: int = 8) -> list:
    """`anzahl` Schritte der Regel. art: 'fest' (derselbe Speicher), 'ersetzt' (je Runde N neue Übergänge mit der aktuellen Regel, nur die),
    'angehaeuft' (je Runde N neue dazu). Rückgabe: Kennzahlen je Runde."""
    st, g, J_best, _ = aufgabe(a)
    mk = merkmale(st, kritiker)
    ug = startgitter(st, g)
    J_start = float(g.mittlere_kosten(ug[:1])[0])
    laeufe = np.arange(L)
    daten = k.speicher(st, N, laeufe, seed, sigma_e)
    aus = []
    for runde in range(1, anzahl + 1):
        thetas = kritiker_gewichte(st, g, mk, daten, ug, ridge=ridge)
        ug = neue_regel(st, g, mk, thetas)
        aus.append(zusammenfassung(g.mittlere_kosten(ug), J_start, J_best))
        if art != "fest" and runde < anzahl:
            neu = k.speicher(st, N, laeufe, seed, sigma_e, gitter=g, ug=ug, runde=runde)
            daten = neu if art == "ersetzt" else tuple(np.concatenate([x, y], axis=1) for x, y in zip(daten, neu))
    return aus


# ------------------------------------------------------------------ Wagen (nur vorgerechnet)

WAGEN_U_MAX = 1.0
WAGEN_GLOCKEN = (0, 3, 5)
WAGEN_ACHSEN = (np.linspace(-6, 6, 61), np.linspace(-4, 4, 41))
SIM = dict(seed=9001, laeufe=1000, T=400, einlauf=100)          # dieselben Würfel für jede Regel und die Gitterregel


def wagen_merkmale(x1, x2, u, n: int):
    """Quadratische Grundglieder in (Ort, Geschwindigkeit, u) plus n mal n mal n Gauß-Glocken."""
    a, b, c = x1 / 3.0, x2 / 2.0, u / WAGEN_U_MAX
    kopf = np.stack([np.ones_like(a), a * a, a * b, b * b, a * c, b * c, c * c], axis=-1)
    if not n:
        return kopf
    z = np.linspace(-1, 1, n)
    h = 2.0 / (n - 1)
    ea, eb, ec = (np.exp(-0.5 * ((v[..., None] - z) / h) ** 2) for v in (a, b, c))
    glocken = (ea[..., :, None, None] * eb[..., None, :, None] * ec[..., None, None, :]).reshape(a.shape + (-1,))
    return np.concatenate([kopf, glocken], axis=-1)


@functools.lru_cache(maxsize=1)
def wagen_vergleichswert():
    """(Strecke, simulierte Kosten J* der Gitterregel)."""
    st = w.wagen(u_max=WAGEN_U_MAX)
    loes = w.dp_grenze(st, punkte=(241, 161))
    J = w.kosten_simuliert(st, lambda x: w._interpoliere(loes.achsen, loes.u, (x[:, 0], x[:, 1]))[:, None], **SIM)
    return st, J


def wagen_speicher(st, N: int, seed: int, sigma_e: float, K0):
    laeufe = np.arange(L)
    X, U, C, Xn = np.zeros((L, N, 2)), np.zeros((L, N)), np.zeros((L, N)), np.zeros((L, N, 2))
    x = w.start(st, seed, laeufe, 0)
    for t in range(N):
        if t and t % k.T_EP == 0:
            x = w.start(st, seed, laeufe, t // k.T_EP)
        u = w.linear(K0, x)
        u[:, 0] += sigma_e * st.u_max * rng.normal(seed, rng.STROM_POLITIK, laeufe, t)
        u = w.klemme(st, u)
        xn, c = w.schritt(st, x, u, seed, laeufe, t)
        X[:, t], U[:, t], C[:, t], Xn[:, t] = x, u[:, 0], c, xn
        x = xn
    return X, U, C, Xn


def wagen_zelle(N: int, n: int, ridge: float, *, seed: int = 1000, sigma_e: float = 0.3, anzahl: int = L) -> dict:
    """Ein Verbesserungsschritt am Wagen: Kritiker der Startregel 0,6 K*, dann je Gitterpunkt die billigste Stellgröße. J/J* simuliert."""
    st, J_best = wagen_vergleichswert()
    K0 = 0.6 * w.riccati(st)[1]
    X, U, C, Xn = wagen_speicher(st, N, seed, sigma_e, K0)
    un = np.clip(w.linear(K0, Xn.reshape(-1, 2)).reshape(L, N), -WAGEN_U_MAX, WAGEN_U_MAX)
    netz = np.meshgrid(*WAGEN_ACHSEN, indexing="ij")
    gx1, gx2 = netz[0].reshape(-1), netz[1].reshape(-1)
    stufen = np.linspace(-WAGEN_U_MAX, WAGEN_U_MAX, k.U_STUFEN)
    phi_g = [wagen_merkmale(gx1, gx2, np.full(len(gx1), s), n) for s in stufen]
    J = []
    for i in range(anzahl):
        phi = wagen_merkmale(X[i, :, 0], X[i, :, 1], U[i], n)
        d = phi - k.GAMMA * wagen_merkmale(Xn[i, :, 0], Xn[i, :, 1], un[i], n)
        lam = np.diag(np.r_[np.zeros(7), np.full(phi.shape[-1] - 7, ridge)] + 1e-10)
        theta = np.linalg.solve(phi.T @ d / N + lam, phi.T @ C[i] / N)
        q = np.stack([p @ theta for p in phi_g])
        ug = stufen[np.argmin(q, axis=0)].reshape(netz[0].shape)
        J.append(w.kosten_simuliert(st, lambda x, ug=ug: w._interpoliere(WAGEN_ACHSEN, ug, (x[:, 0], x[:, 1]))[:, None], **SIM))
    J_alt = w.kosten_simuliert(st, lambda x: w.linear(K0, x), **SIM)
    return zusammenfassung(np.array(J), J_alt, J_best) | {"J_start_q": float(J_alt / J_best), "J_best": float(J_best)}
