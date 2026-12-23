"""Kern der Demo: Strecke mit Stellgrenze auf einem Gitter (exakte Bewertung), biegsamer Kritiker aus festem Speicher (LSTD, kleinste Quadrate) und ein
gieriger Schritt der Regel.

Einheiten dieses Moduls
* `Gitter`: Übergangsmatrix einer Regel (7-Knoten-Quadratur der Störung, lineare Interpolation), mittlere Kosten je Schritt, diskontierter Wert, wahres Q.
* `Merkmale`: quadratische Grundglieder plus Gauß-Glocken über (Abweichung x, Korrektur u).
* `speicher`: Übergänge einer Regel plus Würfeln.
* `lstd`: Gewichte des Kritikers einer festen Regel (Ziel: Kosten dieses Schritts plus gamma mal Wert des Folgezustands unter derselben Regel).
* `gierige_regel`: je Zustand die Stellgröße mit den kleinsten geschätzten Kosten.

Die Abweichung x ist hier eine Zahl (skalare Strecke x' = a x + u + w, Kosten x² + r u²). Zufall nur über `kau_rng` (SplitMix64), damit ein Lauf nur von
Zufalls-Seed, Laufnummer und Einstellung abhängt."""

import numpy as np

import kau_rng as rng
import kau_welt as w

GAMMA = 0.95                      # Diskont, mit dem der Kritiker lernt
U_STUFEN = 41                     # Stufen, unter denen die Regel die billigste Stellgröße sucht
HALB = 4.0                        # halbe Breite des Glockenrasters in x
T_EP = 50                         # Schritte je Episode beim Sammeln
_GH_X = np.array(w._GH_X)
_GH_W = np.array(w._GH_W)


class Gitter:
    """Exakte Bewertung von Regeln, die auf den Punkten x angegeben sind. Außerhalb von [-halb, halb] wird an den Rand geklemmt."""

    def __init__(self, st: w.Strecke, halb: float = 10.0, punkte: int = 201):
        self.st, self.x, self.G = st, np.linspace(-halb, halb, punkte), punkte
        self.h = self.x[1] - self.x[0]
        self.mitte = punkte // 2

    def lage(self, ziel):
        """(linker Gitterindex, Anteil nach rechts) der Punkte `ziel`."""
        p = (np.clip(ziel, self.x[0], self.x[-1]) - self.x[0]) / self.h
        i = np.minimum(p.astype(np.int64), self.G - 2)
        return i, p - i

    def interpoliert(self, ug, x):
        """Stellgrößen der Gitterregel ug (L, G) an den Zuständen x (L, B)."""
        i, f = self.lage(x)
        return np.take_along_axis(ug, i, 1) * (1 - f) + np.take_along_axis(ug, i + 1, 1) * f

    def uebergang(self, u):
        """u (L, G) -> P (L, G, G): Zeile = Startpunkt, Spalte = Folgepunkt."""
        L, G = u.shape
        basis = np.arange(L)[:, None] * G * G + np.arange(G)[None, :] * G
        stellen, gewichte = [], []
        for knoten, gewicht in zip(_GH_X, _GH_W):
            i, f = self.lage(self.st.A[0, 0] * self.x[None, :] + u + self.st.s * knoten)
            stellen += [(basis + i).reshape(-1), (basis + i + 1).reshape(-1)]
            gewichte += [(gewicht * (1 - f)).reshape(-1), (gewicht * f).reshape(-1)]
        return np.bincount(np.concatenate(stellen), np.concatenate(gewichte), L * G * G).reshape(L, G, G)

    def stufenkosten(self, u):
        return self.st.Q[0, 0] * self.x[None, :] ** 2 + self.st.R[0, 0] * u ** 2

    def mittlere_kosten(self, u):
        """Mittlere Kosten je Schritt (L,) aus der stationären Verteilung der Regel."""
        P = self.uebergang(u)
        L, G = u.shape
        A = P.transpose(0, 2, 1) - np.eye(G)[None]
        A[:, -1, :] = 1.0
        b = np.zeros((L, G, 1))
        b[:, -1, 0] = 1.0
        p = np.linalg.solve(A, b)[..., 0]
        return (p * self.stufenkosten(u)).sum(axis=1)

    def wert(self, u):
        """Diskontierte erwartete Kosten V (L, G) der Regel."""
        P = self.uebergang(u)
        c = self.stufenkosten(u)
        return np.linalg.solve(np.eye(self.G)[None] - GAMMA * P, c[..., None])[..., 0]

    def q_wahr(self, V, x, u):
        """Wahres Q der Regel mit Wert V an (x, u); x und u (L, B)."""
        erw = np.zeros(np.broadcast_shapes(x.shape, u.shape))
        for knoten, gewicht in zip(_GH_X, _GH_W):
            i, f = self.lage(self.st.A[0, 0] * x + u + self.st.s * knoten)
            erw += gewicht * (np.take_along_axis(V, i, 1) * (1 - f) + np.take_along_axis(V, i + 1, 1) * f)
        return self.st.Q[0, 0] * x ** 2 + self.st.R[0, 0] * u ** 2 + GAMMA * erw

    def beste_regel(self, n_u: int = 201, runden: int = 100):
        """Beste Regel für die mittleren Kosten: Politikiteration auf diesem Gitter mit n_u Stellgrößen. Rückgabe u (G,)."""
        um, G, m = self.st.u_max, self.G, self.mitte
        stufen = np.linspace(-um, um, n_u)
        u = np.clip(-0.6 * self.x, -um, um)
        u = stufen[np.argmin(np.abs(u[:, None] - stufen[None, :]), axis=1)]
        eins = np.eye(G)
        je_stufe = np.tile(stufen[:, None], (1, G))             # Regel „immer Stufe k“ je Zeile; Übergänge und Kosten nur einmal rechnen
        P_stufe, c_stufe = self.uebergang(je_stufe), self.stufenkosten(je_stufe)
        for _ in range(runden):
            P = self.uebergang(u[None])[0]
            c = self.stufenkosten(u[None])[0]
            M = eins - P
            M[:, m] = 1.0                                       # Unbekannte an der Mitte ist die mittlere Kosten rho, h(Mitte) = 0
            z = np.linalg.solve(M, c)
            h = z.copy()
            h[m] = 0.0
            werte = c_stufe + P_stufe @ h
            alt = np.argmin(np.abs(u[:, None] - stufen[None, :]), axis=1)
            beste = np.argmin(werte, axis=0)
            gewinn = werte[alt, np.arange(G)] - werte[beste, np.arange(G)]
            neu = np.where(gewinn > 1e-9, stufen[beste], u)
            if np.array_equal(neu, u):
                break
            u = neu
        return u


class Merkmale:
    """1, x², u², x·u (skaliert) und ein Raster aus nx mal nu Gauß-Glocken über (x, u); nx = 0 ist der steife, rein quadratische Kritiker."""

    def __init__(self, u_max: float, nx: int = 9, nu: int = 5, halb: float = HALB):
        self.u_max, self.halb, self.nx, self.nu = u_max, halb, nx, nu
        if nx:
            self.cx, self.cu = np.linspace(-halb, halb, nx), np.linspace(-u_max, u_max, nu)
            self.hx, self.hu = self.cx[1] - self.cx[0], self.cu[1] - self.cu[0]
        self.p = 4 + nx * nu

    def __call__(self, x, u):
        a, b = x / self.halb, u / self.u_max
        kopf = np.stack([np.ones_like(a), 4 * a * a, b * b, 2 * a * b], axis=-1)
        if not self.nx:
            return kopf
        ex = np.exp(-0.5 * ((x[..., None] - self.cx) / self.hx) ** 2)
        eu = np.exp(-0.5 * ((u[..., None] - self.cu) / self.hu) ** 2)
        glocken = (ex[..., :, None] * eu[..., None, :]).reshape(x.shape + (-1,))
        return np.concatenate([kopf, glocken], axis=-1)


def startregel(st: w.Strecke, x):
    """u = -0,3 x, an der Stellgrenze abgeschnitten."""
    return np.clip(-0.3 * x, -st.u_max, st.u_max)


def speicher(st: w.Strecke, N: int, laeufe, seed: int, sigma_e: float, gitter: Gitter | None = None, ug=None, runde: int = 0):
    """N Übergänge je Lauf mit der Startregel (oder der Gitterregel ug) plus Würfeln mit sigma_e * u_max, Episoden der Länge T_EP.
    Rückgabe X, U (angelegt), C, Xn, je (L, N). `runde` verschiebt die Würfel, damit jede Runde neue Daten sieht."""
    laeufe = np.asarray(laeufe)
    L = len(laeufe)
    um = st.u_max
    z = np.arange(N, dtype=np.uint64) + np.uint64(100_000 * runde)
    E = rng.normal(seed, rng.STROM_POLITIK, laeufe[:, None], z[None, :])
    W = rng.normal(seed, rng.STROM_STOERUNG, laeufe[:, None], z[None, :])
    X, U, C, Xn = (np.zeros((L, N)) for _ in range(4))
    x = w.start(st, seed, laeufe, 0)[:, 0]
    for t in range(N):
        if t and t % T_EP == 0:
            x = w.start(st, seed, laeufe, t // T_EP)[:, 0]
        mittel = startregel(st, x) if ug is None else gitter.interpoliert(ug, x[:, None])[:, 0]
        u = np.clip(mittel + sigma_e * um * E[:, t], -um, um)
        xn = st.A[0, 0] * x + u + st.s * W[:, t]
        X[:, t], U[:, t], C[:, t], Xn[:, t] = x, u, st.Q[0, 0] * x * x + st.R[0, 0] * u * u, xn
        x = xn
    return X, U, C, Xn


def lstd(mk: Merkmale, daten, u_folge, ridge: float):
    """Gewichte theta (L, p) des Kritikers der festen Regel, deren Stellgröße im Folgezustand `u_folge` (L, N) ist.

    Gelöst wird (Phi' (Phi - gamma Phi_folge)/N + Ridge auf den Glocken) theta = Phi' c / N, Lauf für Lauf (spart Speicher)."""
    X, U, C, Xn = daten
    L, N = X.shape
    lam = np.diag(np.r_[np.zeros(4), np.full(mk.p - 4, ridge)] + 1e-10)
    theta = np.zeros((L, mk.p))
    for k in range(L):
        phi = mk(X[k], U[k])
        d = phi - GAMMA * mk(Xn[k], u_folge[k])
        theta[k] = np.linalg.solve(phi.T @ d / N + lam, phi.T @ C[k] / N)
    return theta


def schaetzung(mk: Merkmale, thetas, x, u):
    """Geschätzte Kosten Q an (x, u), beide (L, B). Bei zwei Kritikern zählt die teurere Schätzung."""
    phi = mk(x, u)
    q = [np.einsum("lbp,lp->lb", phi, th) for th in thetas]
    return np.maximum(q[0], q[1]) if len(q) == 2 else q[0]


def schaetzung_auf_stufen(mk: Merkmale, theta, x, stufen):
    """Geschätzte Kosten Q (L, B, U) eines Kritikers für die Zustände x (L, B) und alle Stellgrößen `stufen` (U,) auf einmal.
    Nutzt, dass jede Glocke ein Produkt aus einem Teil in x und einem in u ist: Q = ex(x)' Gewichte eu(u) plus der quadratische Teil."""
    a, b = x / mk.halb, stufen / mk.u_max
    t = theta[:, None, None, :]
    q = t[..., 0] + t[..., 1] * (4 * a * a)[..., None] + t[..., 2] * (b * b)[None, None, :] + t[..., 3] * (2 * a)[..., None] * b[None, None, :]
    if mk.nx:
        ex = np.exp(-0.5 * ((x[..., None] - mk.cx) / mk.hx) ** 2)
        eu = np.exp(-0.5 * ((stufen[:, None] - mk.cu) / mk.hu) ** 2)
        q = q + (ex @ theta[:, 4:].reshape(len(theta), mk.nx, mk.nu)) @ eu.T
    return q


def gierige_regel(st: w.Strecke, mk: Merkmale, thetas, x, straf: float = 0.0, weite: float | None = None):
    """Je Zustand x (L, B) die Stellgröße aus U_STUFEN Stufen mit den kleinsten geschätzten Kosten (bei zwei Kritikern zählt die teurere
    Schätzung). straf: Zuschlag straf * (u - Startregel)²; weite: nur Stellgrößen höchstens `weite` von der Startregel entfernt.
    Bei Gleichstand gewinnt die kleinste Stellgröße."""
    stufen = np.linspace(-st.u_max, st.u_max, U_STUFEN)
    q = [schaetzung_auf_stufen(mk, th, x, stufen) for th in thetas]
    q = np.maximum(q[0], q[1]) if len(q) == 2 else q[0]
    if straf or weite is not None:
        abstand = stufen[None, None, :] - startregel(st, x)[..., None]
        if straf:
            q = q + straf * abstand ** 2
        if weite is not None:
            q = np.where(np.abs(abstand) <= weite + 1e-12, q, np.inf)
    return stufen[np.argmin(q, axis=2)]
