"""Vorgerechnete Zahlen der Demo aus `kau_daten.json` (Erzeuger: `tools/kau_erzeugen.py`, Prüfen mit `--check`)."""

import functools
import json
from pathlib import Path

PFAD = Path(__file__).resolve().parent / "kau_daten.json"


@functools.lru_cache(maxsize=1)
def laden() -> dict:
    return json.loads(PFAD.read_text(encoding="utf-8"))


def zelle(tabelle: str, *schluessel) -> dict:
    """Eintrag der Tabelle entlang der Schlüssel (alle als Text, wie in JSON gespeichert)."""
    d = laden()[tabelle]
    for k in schluessel:
        d = d[str(k)]
    return d


def runden(art: str, ridge: float, a: float, kritiker: str) -> list:
    return laden()["runden"][art][str(ridge)][str(a)][kritiker]
