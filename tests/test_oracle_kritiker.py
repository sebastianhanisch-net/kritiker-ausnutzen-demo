"""Orakel: jede Einheit gegen einen anderen Rechenweg (Simulation, geschlossene Formel, Aufzählung, reine Schleife, Bruchrechnung)."""

from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

import kau_kritiker as k
import kau_messung as m
import kau_rng as rng
import kau_welt as w
from kau_evaluation import handbeispiel

ST = w.skalar(u_max=1.0)


@pytest.fixture(scope="module")
def gitter():
    return k.Gitter(ST)


def _klemmregel(faktor):
    return lambda x: np.clip(-faktor * x, -1.0, 1.0)


def test_uebergang_gegen_reine_schleife():
    g = k.Gitter(ST, halb=2.0, punkte=9)
    u = np.stack([np.linspace(-1, 1, 9), np.zeros(9)])
    P = g.uebergang(u)
    xs = list(g.x)
    h = xs[1] - xs[0]
    for lauf in range(2):
        soll = np.zeros((9, 9))
        for i, x in enumerate(xs):
            for knoten, gewicht in zip(w._GH_X, w._GH_W):
                ziel = min(max(x + u[lauf, i] + 0.5 * knoten, xs[0]), xs[-1])
                pos = (ziel - xs[0]) / h
                j = min(int(pos), 7)
                soll[i, j] += gewicht * (1 - (pos - j))
                soll[i, j + 1] += gewicht * (pos - j)
        assert P[lauf] == pytest.approx(soll, abs=1e-12)
        assert P[lauf].sum(axis=1) == pytest.approx(np.ones(9), abs=1e-12)


@pytest.mark.parametrize("faktor", [0.3, 0.6, 1.5])
def test_gitterkosten_gegen_simulation(gitter, faktor):
    J = gitter.mittlere_kosten(np.clip(-faktor * gitter.x, -1, 1)[None])[0]
    sim = w.kosten_simuliert(ST, _klemmregel(faktor), seed=4242, laeufe=4000, T=600)
    assert J == pytest.approx(sim, rel=0.015)


def test_gitterkosten_ohne_wirksame_grenze_gegen_formel():
    frei = w.skalar(u_max=8.0)
    g = k.Gitter(frei)
    J = g.mittlere_kosten((-0.6 * g.x)[None])[0]
    assert J == pytest.approx(w.kosten(w.skalar(), [[0.6]]), rel=0.01)


def test_wahres_q_gegen_monte_carlo(gitter):
    ug = k.startregel(ST, gitter.x)[None]
    V = gitter.wert(ug)
    x0, u0 = 1.2, -0.8
    q = gitter.q_wahr(V, np.array([[x0]]), np.array([[u0]]))[0, 0]
    n = 20000
    lauf = np.arange(n)
    x = np.full(n, x0)
    u = np.full(n, u0)
    summe, rabatt = np.zeros(n), 1.0
    for t in range(200):
        summe += rabatt * (x * x + u * u)
        x = x + u + 0.5 * rng.normal(77, rng.STROM_STOERUNG, lauf % 65, np.uint64(t) * np.uint64(1000) + (lauf // 65).astype(np.uint64))
        u = np.clip(-0.3 * x, -1, 1)
        rabatt *= 0.95
    assert q == pytest.approx(summe.mean(), rel=0.02)


def test_steifer_kritiker_trifft_das_exakte_q_der_startregel_bei_vielen_daten():
    """Ohne wirksame Grenze ist Q der Startregel quadratisch: Q = x² + u² + γ (P E[(x+u+w)²] + Konstante) mit P aus der Ljapunow-Gleichung."""
    frei = w.skalar(u_max=8.0)
    g = k.Gitter(frei)
    daten = k.speicher(frei, 40000, np.arange(2), 5, 0.1)
    mk = k.Merkmale(8.0, 0, 0)
    ug = np.broadcast_to(-0.3 * g.x, (2, g.G))
    theta = k.lstd(mk, daten, g.interpoliert(ug, daten[3]), 1e-5)
    gamma, faktor, s = 0.95, 0.3, 0.5
    P = (1 + faktor ** 2) / (1 - gamma * (1 - faktor) ** 2)
    x = np.linspace(-2, 2, 9)[None].repeat(2, 0)
    u = np.linspace(2, -2, 9)[None].repeat(2, 0)
    wahr = x ** 2 + u ** 2 + gamma * P * ((x + u) ** 2 + s ** 2) + gamma ** 2 * P * s ** 2 / (1 - gamma)
    assert np.max(np.abs(k.schaetzung(mk, [theta], x, u) / wahr - 1)) < 0.05


def test_lstd_gegen_ausgeschriebene_normalgleichung():
    daten = k.speicher(ST, 60, np.arange(2), 3, 0.3)
    mk = k.Merkmale(1.0, 5, 3)
    g = k.Gitter(ST)
    u_folge = g.interpoliert(np.broadcast_to(k.startregel(ST, g.x), (2, g.G)), daten[3])
    theta = k.lstd(mk, daten, u_folge, 1e-2)
    X, U, C, Xn = daten
    for lauf in range(2):
        A = np.zeros((mk.p, mk.p))
        b = np.zeros(mk.p)
        for t in range(60):
            phi = mk(np.array(X[lauf, t]), np.array(U[lauf, t]))
            phin = mk(np.array(Xn[lauf, t]), np.array(u_folge[lauf, t]))
            A += np.outer(phi, phi - 0.95 * phin)
            b += phi * C[lauf, t]
        A /= 60
        b /= 60
        for j in range(4, mk.p):
            A[j, j] += 1e-2
        A += 1e-10 * np.eye(mk.p)
        assert A @ theta[lauf] == pytest.approx(b, rel=1e-8, abs=1e-8)


def test_speicher_gegen_den_schritt_des_messkerns():
    daten = k.speicher(ST, 120, np.arange(3), 11, 0.3)
    lauf = np.arange(3)
    x = w.start(ST, 11, lauf, 0)
    for t in range(120):
        if t and t % 50 == 0:
            x = w.start(ST, 11, lauf, t // 50)
        u = np.clip(np.clip(-0.3 * x, -1, 1) + 0.3 * rng.normal(11, rng.STROM_POLITIK, lauf, t)[:, None], -1, 1)
        xn, c = w.schritt(ST, x, u, 11, lauf, t)
        assert daten[0][:, t] == pytest.approx(x[:, 0]) and daten[1][:, t] == pytest.approx(u[:, 0])
        assert daten[2][:, t] == pytest.approx(c) and daten[3][:, t] == pytest.approx(xn[:, 0])
        x = xn


def test_merkmale_von_hand():
    mk = k.Merkmale(1.0, 3, 3)
    assert mk.cx == pytest.approx([-4, 0, 4]) and mk.hx == 4 and mk.cu == pytest.approx([-1, 0, 1]) and mk.hu == 1
    phi = mk(np.array(2.0), np.array(-0.5))
    assert phi[:4] == pytest.approx([1.0, 4 * 0.5 ** 2, 0.25, 2 * 0.5 * -0.5])
    assert phi[4] == pytest.approx(np.exp(-0.5 * (6 / 4) ** 2) * np.exp(-0.5 * 0.5 ** 2))      # Glocke an (-4, -1)
    assert phi.shape == (4 + 9,)


def _rauh_theta(mk, anzahl=3):
    return rng.normal(5, rng.STROM_GEWICHTE, np.arange(anzahl)[:, None], np.arange(mk.p)[None, :])


@pytest.mark.parametrize("nx,nu", [(0, 0), (5, 3), (9, 5)])
def test_schnelle_schaetzung_auf_stufen_gegen_merkmale(nx, nu):
    mk = k.Merkmale(1.0, nx, nu)
    theta = _rauh_theta(mk)
    x = np.linspace(-3, 3, 7)[None].repeat(3, 0) + np.arange(3)[:, None] * 0.1
    stufen = np.linspace(-1, 1, 41)
    q = k.schaetzung_auf_stufen(mk, theta, x, stufen)
    soll = np.stack([k.schaetzung(mk, [theta], x, np.full(x.shape, s)) for s in stufen], axis=2)
    assert q == pytest.approx(soll, abs=1e-9)


@pytest.mark.parametrize("straf,weite,zwei", [(0.0, None, False), (3.0, None, False), (0.0, 0.3, False), (0.0, None, True)])
def test_gierige_regel_gegen_aufzaehlung(straf, weite, zwei):
    mk = k.Merkmale(1.0, 9, 5)
    thetas = [_rauh_theta(mk), 2 * _rauh_theta(mk)[::-1]][: 2 if zwei else 1]
    x = np.linspace(-3, 3, 11)[None].repeat(3, 0) + np.arange(3)[:, None] * 0.07
    wahl = k.gierige_regel(ST, mk, thetas, x, straf, weite)
    stufen = np.linspace(-1, 1, 41)
    for lauf in range(3):
        for j, xx in enumerate(x[lauf]):
            best_u, best_q = None, np.inf
            for s in stufen:
                phi = mk(np.array(xx), np.array(s))
                q = max(float(phi @ th[lauf]) for th in thetas)
                abstand = s - float(np.clip(-0.3 * xx, -1, 1))
                q += straf * abstand ** 2
                if weite is not None and abs(abstand) > weite + 1e-12:
                    continue
                if q < best_q - 1e-12:
                    best_u, best_q = s, q
            assert wahl[lauf, j] == pytest.approx(best_u)


def test_beste_regel_gegen_die_wertiteration_des_kerns(gitter):
    u = gitter.beste_regel()
    J = gitter.mittlere_kosten(u[None])[0]
    kern = w.dp_grenze(ST, halb=(10.0,), punkte=(201,), n_u=81)
    J_kern = gitter.mittlere_kosten(np.interp(gitter.x, kern.achsen[0], kern.u)[None])[0]
    assert J == pytest.approx(J_kern, rel=2e-3) and J <= J_kern + 1e-9
    for faktor in (0.4, 0.6, 0.7, 1.0):
        assert J <= gitter.mittlere_kosten(np.clip(-faktor * gitter.x, -1, 1)[None])[0]


def test_beste_regel_ohne_wirksame_grenze_ist_fast_riccati():
    frei = w.skalar(u_max=8.0)
    g = k.Gitter(frei)
    u = g.beste_regel()
    mitte = np.abs(g.x) <= 1.0
    steigung = -np.polyfit(g.x[mitte], u[mitte], 1)[0]
    assert steigung == pytest.approx(w.riccati(w.skalar())[1][0, 0], abs=0.03)


def test_datenbereich_klemmt_nur_die_abfrage():
    z = m.datenbereich("9x5")
    assert -10 < z["x_min"] < 0 < z["x_max"] < 10 and z["n"] == 32 and z["gekippt"] >= 0


def test_handbeispiel_durch_aufzaehlen():
    werte = (F(1, 2), F(3, 2))
    for anzahl in (1, 2, 3, 5):
        erwartet = sum(min(z) for z in product(werte, repeat=anzahl)) / F(2 ** anzahl)
        assert erwartet == F(1, 2) + F(1, 2 ** anzahl)
        assert handbeispiel(anzahl) == float(erwartet)
    zwei = sum(min(max(z[0], z[1]), max(z[2], z[3])) for z in product(werte, repeat=4)) / F(16)
    gleich = sum(min(max(z[0], z[0]), max(z[1], z[1])) for z in product(werte, repeat=2)) / F(4)
    assert (zwei, gleich) == (F(17, 16), F(3, 4))


def test_zusammenfassung_von_hand():
    J = np.array([1.0, 1.5, 2.5, 4.0, 30.0])
    z = m.zusammenfassung(J, 2.0, 1.0, np.array([0.0, -0.2, -0.1, 0.0, 0.1]), np.zeros(5))
    assert (z["n"], z["median"], z["q90"], z["gekippt"], z["gekippt_2"], z["gekippt_10"], z["schlechter"]) == (5, 2.5, 30.0, 2, 3, 1, 3)
    assert z["billiger"] == 2 and z["f_d"] == pytest.approx(0.0) and z["f_wahl"] == pytest.approx(0.0)
