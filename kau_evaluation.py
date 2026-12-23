"""Verdikte und Zahlenformate (reine Funktionen). Die Verdikte erhalten die Kennzahlen einer Zelle aus `kau_messung.zusammenfassung`."""

import kau_constants as C


def komma(x: float, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def vorzeichen(x: float, stellen: int = 2) -> str:
    """Zahl mit Vorzeichen, Dezimalkomma und Unicode-Minus."""
    return ("+" if x > 0 else "−" if x < 0 else "±") + komma(abs(x), stellen)


def q_text(q: float, grenze: float = 3.0) -> str:
    """J/J* als Text; über der Kipp-Grenze wird keine Zahl gezeigt (sie hängt dort am Rand des Rechengitters)."""
    if q > grenze:
        return "gekippt"
    return komma(q, 3 if q < 1.1 else 2)


def ridge_text(r: float) -> str:
    return {1e-5: "0,00001", 1e-4: "0,0001", 1e-3: "0,001", 1e-2: "0,01", 1e-1: "0,1"}.get(r, komma(r, 5))


def verdict_schritt(z: dict) -> tuple[str, str]:
    """Kernfrage: Macht der gierige Schritt die Regel besser?"""
    k, n, schlechter = z["gekippt"], z["n"], z["schlechter"]
    if k > C.GELEGENTLICH_BIS:
        return "error", (f"**Der Schritt kippt oft:** in {k} von {n} Läufen sind die mittleren Kosten der neuen Regel mehr als dreimal so hoch wie die der besten Regel; "
                         f"in {schlechter} von {n} Läufen ist die neue Regel teurer als die Startregel.")
    if k > 0:
        return "warning", f"**Gelegentlich gekippt:** in {k} von {n} Läufen (J/J* über 3); in {schlechter} von {n} Läufen ist die neue Regel teurer als die Startregel."
    if schlechter > 0:
        return "info", f"**Kein Lauf kippt,** aber in {schlechter} von {n} Läufen ist die neue Regel teurer als die Startregel."
    return "success", f"**Der Schritt hilft in allen {n} Läufen:** kein Lauf kippt, und keine neue Regel ist teurer als die Startregel."


def verdict_fehler(z: dict) -> tuple[str, str]:
    """Experiment 1: sucht sich die Regel Stellgrößen, die der Kritiker zu billig schätzt?"""
    n, billiger, d = z["n"], z["billiger"], z["f_d"]
    if d < -0.05:
        return "warning", (f"**Sucht Fehler:** im Median über die Läufe schätzt der Kritiker an den gewählten Stellgrößen um {komma(-d, 2)} (Anteil am mittleren wahren Q) "
                           f"billiger als an zufälligen; um mehr als 0,05 in {billiger} von {n} Läufen.")
    if billiger > 0:
        return "info", (f"**Sucht Fehler nur in einem Teil der Läufe:** in {billiger} von {n} Läufen liegt die Schätzung an den gewählten Stellgrößen um mehr als 0,05 unter der an "
                        f"zufälligen; im Median ist der Unterschied {vorzeichen(d, 2)}.")
    return "success", f"**Kein sichtbarer Unterschied:** in keinem der {n} Läufe ist die gewählte Stellgröße um mehr als 0,05 billiger geschätzt als eine zufällige."


def verdict_kippen(k: int, n: int) -> tuple[str, str]:
    """Experiment 2: Anteil gekippter Läufe."""
    if k == 0:
        return "success", f"**Trägt:** in keinem der {n} Läufe gekippt."
    if k <= C.GELEGENTLICH_BIS:
        return "warning", f"**Gelegentlich:** {k} von {n} Läufen gekippt."
    return "error", f"**Kippt oft:** {k} von {n} Läufen gekippt."


def verdict_mittel(ohne: dict, mit: dict) -> tuple[str, str]:
    """Experiment 3: ein Gegenmittel im Vergleich zu keinem (dieselben Speicher)."""
    n, a, b = mit["n"], ohne["gekippt"], mit["gekippt"]
    zahlen = f"Gekippt {a} → {b} von {n}, teurer als die Startregel {ohne['schlechter']} → {mit['schlechter']} von {n}."
    if b - a >= C.MERKLICH:
        return "error", f"**Schadet:** mehr Läufe kippen als ohne. {zahlen}"
    if b > C.GELEGENTLICH_BIS:
        if a - b >= C.MERKLICH:
            return "warning", f"**Hilft teilweise:** weniger Läufe kippen, aber nicht wenige. {zahlen}"
        return "warning", f"**Kein sichtbarer Unterschied:** es kippt fast so oft wie ohne. {zahlen}"
    if a - b >= C.MERKLICH:
        if mit["schlechter"] > C.SCHLECHTER_VIEL:
            return "warning", f"**Verhindert das Kippen weitgehend, kostet Güte:** viele neue Regeln sind teurer als die Startregel. {zahlen}"
        return "success", f"**Hilft:** höchstens {C.GELEGENTLICH_BIS} Läufe kippen. {zahlen}"
    # beide kippen selten oder nie: Vergleich der Kosten
    if mit["schlechter"] - ohne["schlechter"] >= C.MERKLICH or mit["median"] > ohne["median"] * C.MEDIAN_MERKLICH:
        return "warning", f"**Kostet Güte:** die Kosten steigen gegenüber ohne. {zahlen}"
    if ohne["schlechter"] - mit["schlechter"] >= C.MERKLICH or mit["median"] * C.MEDIAN_MERKLICH < ohne["median"]:
        return "success", f"**Hilft:** die Kosten sinken gegenüber ohne. {zahlen}"
    return "info", f"**Kein sichtbarer Unterschied:** das Kippen war auch ohne selten. {zahlen}"


def verdict_runden(reihe: list) -> tuple[str, str]:
    """Experiment 4: erste Runde gegen die letzten drei (die Zahlen schwanken von Runde zu Runde, eine einzelne letzte Runde täuscht)."""
    k1, n = reihe[0]["gekippt"], reihe[0]["n"]
    ende = [z["gekippt"] for z in reihe[-3:]]
    mitte = sorted(ende)[1]
    text = f"Runde 1: {k1} von {n} gekippt, in den letzten drei Runden {', '.join(str(k) for k in ende)} von {n}."
    if k1 <= C.GELEGENTLICH_BIS and max(ende) <= C.GELEGENTLICH_BIS:
        return "success", f"**Nichts zu heilen:** es kippt von Anfang an höchstens gelegentlich. {text}"
    if max(ende) == 0:
        return "success", f"**Heilt:** in den letzten drei Runden kippt kein Lauf. {text}"
    if k1 - mitte >= C.MERKLICH:
        return "warning", f"**Heilt teilweise:** weniger Läufe kippen als in der ersten Runde, aber nicht keiner. {text}"
    if mitte - k1 >= C.MERKLICH:
        return "error", f"**Wird schlimmer:** am Ende kippen mehr Läufe als in der ersten Runde. {text}"
    return "error", f"**Bleibt:** es kippt am Ende fast so oft wie in der ersten Runde. {text}"


def handbeispiel(k: int) -> float:
    """k Stellgrößen kosten in Wahrheit alle 1, die Schätzungen sind unabhängig 1 − ½ oder 1 + ½ (je mit Wahrscheinlichkeit ½): erwartete
    Schätzung der billigsten = ½ + (½)^k (sie ist ½, außer wenn alle k Schätzungen 3/2 sind)."""
    return 0.5 + 0.5 ** k
