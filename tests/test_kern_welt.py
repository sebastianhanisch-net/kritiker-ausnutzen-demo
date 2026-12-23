"""Prüfungen der aus dem Messkern kopierten Teile (`kau_rng`, `kau_welt`), soweit die Demo sie benutzt: Zufall gegen reine Ganzzahlrechnung,
Riccati gegen Handwerte, Formel gegen Simulation, Gitterrechnung gegen Formel."""

import math

import numpy as np
import pytest

import kau_rng as rng
import kau_welt as w


def _splitmix_rein(seed, i):
    maske = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & maske
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & maske
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & maske
    return z ^ (z >> 31)


def test_splitmix_gegen_reine_ganzzahlrechnung():
    assert tuple(int(x) for x in rng.splitmix_u64(0, np.arange(3))) == rng.REFERENZ_SEED0
    idx = [0, 1, 5, 1 << 40, (1 << 48) + 7]
    assert [int(x) for x in rng.splitmix_u64(1234567, np.array(idx, dtype=np.uint64))] == [_splitmix_rein(1234567, i) for i in idx]


def test_eigener_logarithmus_und_normalquantile():
    x = np.concatenate([np.linspace(1e-12, 1.0, 5001), np.array([1e-300, 0.5, 2.0, 1e10])])
    assert np.max(np.abs(rng.ln(x) - np.log(x)) / np.maximum(1.0, np.abs(np.log(x)))) < 1e-15
    for p in (1e-10, 0.001, 0.02425, 0.1, 0.5, 0.9, 0.975, 0.999, 1 - 1e-10):
        q = float(rng.normal_aus_uniform(p))
        assert 0.5 * math.erfc(-q / math.sqrt(2)) == pytest.approx(p, rel=1e-6, abs=1e-12)


def test_normalwerte_momente():
    z = rng.normal(1, rng.STROM_STOERUNG, 0, np.arange(400_000))
    assert abs(z.mean()) < 0.005 and abs(z.std() - 1) < 0.005 and abs((z ** 3).mean()) < 0.02 and abs((z ** 4).mean() - 3) < 0.05


def test_stapelung_aendert_die_wuerfe_nicht():
    alle = rng.normal(7, rng.STROM_START, np.arange(10), 3)
    assert np.array_equal(alle[4:6], rng.normal(7, rng.STROM_START, np.arange(4, 6), 3))


def test_skalar_ist_der_goldene_schnitt():
    st = w.skalar()
    P, K = w.riccati(st)
    phi = (1 + 5 ** 0.5) / 2
    assert P[0, 0] == pytest.approx(phi, abs=1e-10) and K[0, 0] == pytest.approx(1 / phi, abs=1e-10)
    assert w.kosten_optimal(st) == pytest.approx(0.25 * phi, abs=1e-10) == pytest.approx(w.kosten(st, K), abs=1e-10)


def test_wagen_stimmt_mit_der_regelungs_linie():
    P, _ = w.riccati(w.wagen())
    assert P[0, 0] == pytest.approx(2.94712, abs=1e-5)


def test_instabil_ist_unendlich():
    assert w.kosten(w.skalar(), [[0.0]]) == float("inf") and w.kosten(w.skalar(), [[2.1]]) == float("inf")


@pytest.mark.parametrize("strecke", [w.skalar(), w.wagen()], ids=lambda s: s.name)
def test_formel_gegen_simulation(strecke):
    _, K = w.riccati(strecke)
    K = K * 0.8
    sim = w.kosten_simuliert(strecke, lambda x: w.linear(K, x))
    assert sim == pytest.approx(w.kosten(strecke, K), rel=0.02)


def test_gitter_des_kerns_ohne_wirksame_grenze_trifft_riccati():
    st = w.skalar(u_max=8.0)
    loes = w.dp_grenze(st, halb=(6.0,), punkte=(241,), n_u=641)
    assert loes.kosten == pytest.approx(w.kosten_optimal(w.skalar()), rel=0.02)


def test_klemme_und_schritt():
    st = w.skalar(u_max=0.5)
    x = np.array([[2.0]])
    neu, c = w.schritt(st, x, np.array([[3.0]]), 1, np.arange(1), 0)
    eps = rng.normal(1, rng.STROM_STOERUNG, np.arange(1), 0)[0]
    assert neu[0, 0] == pytest.approx(2.0 + 0.5 + 0.5 * eps)
    assert c[0] == pytest.approx(4.0 + 0.25)
