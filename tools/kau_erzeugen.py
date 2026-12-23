#!/usr/bin/env python3
"""Rechnet `kau_daten.json` neu (je nach Rechner 10 bis 20 Minuten, ein Prozess, ein BLAS-Thread).

    python tools/kau_erzeugen.py            # schreibt kau_daten.json
    python tools/kau_erzeugen.py --check    # rechnet neu und vergleicht mit der Datei (Toleranzband)
    python tools/kau_erzeugen.py --teil wagen   # nur diesen Teil neu rechnen und in die Datei schreiben
"""

import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json  # noqa: E402

import numpy as np  # noqa: E402

import kau_messung as m  # noqa: E402
import kau_tabelle as T  # noqa: E402

SEEDS_2 = (1000, 2000)
SEEDS_3 = (1000, 2000, 3000)
SEEDS_5 = (1000, 2000, 3000, 4000, 5000)
RIDGES = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
SPEICHER = (100, 200, 500, 1000, 4000)
WUERFELN = (0.1, 0.3, 1.0, 2.0, 4.0)
BIEGSAM = ("5x3", "9x5", "17x9")
# Name -> (Kritiker, Ridge) für die Tabelle über das Würfeln
WUERFEL_FAELLE = {"steif": ("steif", 1e-5), "5x3": ("5x3", 1e-5), "9x5": ("9x5", 1e-5), "17x9": ("17x9", 1e-5),
                  "9x5 gedämpft": ("9x5", 1e-1), "17x9 gedämpft": ("17x9", 1e-1)}
MITTEL = {"ohne": {}, "Ridge 0,001": dict(ridge=1e-3), "Ridge 0,1": dict(ridge=1e-1), "zwei Kritiker": dict(zwei=True),
          "Strafe 0,3": dict(straf=0.3), "Strafe 3": dict(straf=3.0), "Nähe 0,3": dict(weite=0.3)}
WELTEN = {"Störung 0,1": dict(s=0.1), "Störung 1,0": dict(s=1.0), "Kosten r = 0,1": dict(r=0.1), "Grenze 0,5": dict(u_max=0.5),
          "Grenze 3": dict(u_max=3.0), "Strecke a = 0,9": dict(a=0.9), "Strecke a = 0,5": dict(a=0.5)}
RUNDEN_ARTEN = ("fest", "ersetzt", "angehaeuft")
RUNDEN_RIDGE = (1e-5, 1e-3, 1e-1)
RUNDEN_A = (1.0, 0.5)
RUNDEN_KRITIKER = ("steif", "9x5", "17x9")
WAGEN_FAELLE = {"0_1e-05": (0, 1e-5), "3_1e-05": (3, 1e-5), "5_1e-05": (5, 1e-5), "5_0.001": (5, 1e-3), "5_0.1": (5, 1e-1)}
WAGEN_N = (200, 1000)


def haupt():
    """Ein Schritt aus 200 Übergängen (Würfeln 0,3, Zufalls-Seed 1000), dazu die Gegenprobe durch Simulation."""
    d = {}
    for krit in m.KRITIKER:
        d[krit] = {}
        for ridge in (RIDGES if krit != "steif" else (1e-5,)):
            r = m.zelle(krit, ridge=ridge)
            d[krit][str(ridge)] = dict(r["z"])
            if ridge == 1e-5:
                sim = m.simuliert(r, laeufe=200)
                q = r["J"] / r["J_best"]
                d[krit][str(ridge)].update(sim_gekippt=int((sim > m.GRENZE_GEKIPPT).sum()),
                                           sim_gleich=int(((sim > m.GRENZE_GEKIPPT) == (q > m.GRENZE_GEKIPPT)).sum()))
    st, g, J_best, _ = m.aufgabe()
    return {"zellen": d, "J_best": J_best, "J_start_q": float(g.mittlere_kosten(m.startgitter(st, g, 1))[0] / J_best)}


def speicher():
    return {k: {str(N): {str(s): m.zelle(k, N=N, seed=s)["z"] for s in SEEDS_2} for N in SPEICHER} for k in m.KRITIKER}


def wuerfeln():
    return {name: {str(se): {str(s): m.zelle(k, sigma_e=se, ridge=r, seed=s)["z"] for s in SEEDS_3} for se in WUERFELN}
            for name, (k, r) in WUERFEL_FAELLE.items()}


def seeds():
    return {k: {str(s): m.zelle(k, seed=s)["z"] for s in SEEDS_5} for k in m.KRITIKER}


def mittel():
    return {k: {str(N): {str(s): {name: m.zelle(k, N=N, seed=s, **kw)["z"] for name, kw in MITTEL.items()} for s in SEEDS_2}
                for N in (200, 1000)} for k in ("9x5", "17x9")}


def welten():
    d = {}
    for name, kw in WELTEN.items():
        d[name] = {}
        for krit in m.KRITIKER:
            r = m.zelle(krit, mit_fehler=False, **kw)
            d[name][krit] = r["z"]
        d[name]["J_start_q"] = r["J_alt"] / r["J_best"]
    return d


def bereich():
    return {k: {str(s): m.datenbereich(k, seed=s) for s in SEEDS_2} for k in BIEGSAM}


def runden():
    return {art: {str(r): {str(a): {k: m.runden(k, art, ridge=r, a=a) for k in RUNDEN_KRITIKER} for a in RUNDEN_A}
                  for r in RUNDEN_RIDGE} for art in RUNDEN_ARTEN}


def wagen():
    d = {str(N): {name: {str(s): m.wagen_zelle(N, n, r, seed=s) for s in SEEDS_2} for name, (n, r) in WAGEN_FAELLE.items()} for N in WAGEN_N}
    return d


TEILE = {f.__name__: f for f in (haupt, speicher, wuerfeln, seeds, mittel, welten, bereich, runden, wagen)}


def rechnen(namen) -> dict:
    aus = {}
    for name in namen:
        t0 = time.time()
        aus[name] = json.loads(json.dumps(TEILE[name]()))          # dieselbe Form wie nach dem Lesen aus der Datei
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    return aus


def vergleichen(alt, neu, pfad="") -> list:
    """Abweichungen außerhalb des Toleranzbands. Zählungen dürfen um 2 abweichen (Gleichstände, Rechenbibliothek); Werte über der Kipp-Grenze
    nur beide über der Grenze liegen."""
    if isinstance(alt, dict):
        if not isinstance(neu, dict) or set(alt) != set(neu):
            return [f"{pfad}: Schlüssel verschieden"]
        return [f for k in alt for f in vergleichen(alt[k], neu[k], f"{pfad}/{k}")]
    if isinstance(alt, list):
        if len(alt) != len(neu):
            return [f"{pfad}: Länge verschieden"]
        return [f for i, (a, b) in enumerate(zip(alt, neu)) for f in vergleichen(a, b, f"{pfad}[{i}]")]
    if isinstance(alt, int):
        return [] if abs(alt - neu) <= 2 else [f"{pfad}: {alt} gegen {neu}"]
    if alt > m.GRENZE_GEKIPPT and neu > m.GRENZE_GEKIPPT:
        return []
    return [] if np.isclose(alt, neu, rtol=0.03, atol=0.01) else [f"{pfad}: {alt} gegen {neu}"]


def main() -> int:
    check = "--check" in sys.argv
    namen = [sys.argv[sys.argv.index("--teil") + 1]] if "--teil" in sys.argv else list(TEILE)
    neu = rechnen(namen)
    if check:
        alt = T.laden()
        fehler = [f for n in namen for f in vergleichen(alt[n], neu[n], n)]
        print(f"GESAMT: {len(namen)} Teile geprüft, {len(fehler)} Abweichungen")
        for f in fehler[:30]:
            print("  " + f)
        return 1 if fehler else 0
    daten = json.loads(T.PFAD.read_text(encoding="utf-8")) if T.PFAD.exists() else {}
    daten.update(neu)
    T.PFAD.write_bytes((json.dumps(daten, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    print("geschrieben:", T.PFAD)
    return 0


if __name__ == "__main__":
    sys.exit(main())
