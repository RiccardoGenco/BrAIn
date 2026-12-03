# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Mondo 3 (revisione di progetto): riconoscimento di pattern da pochi episodi. Solo CPU.

Animali con specie, tinta e intensita' (acceso/tenue). L'intensita' NON e' mai nominata: si capisce solo dalle parafrasi,
che cambiano l'intensita' e NON la tinta ("rosso fuoco" / "rosso spento"). Ogni mondo ha una regola nascosta
(chi morde) presa da tipi "diretti" e "speculari" (contro i priori del modello: i gatti, i colori tenui).
Gli episodi (16) sono scelti perche' la regola sia identificabile: ogni ipotesi rivale altrettanto semplice che darebbe
risposte diverse sulle sonde e' smentita da almeno un episodio. Una sonda chiave per tipo (es. cane giallo acceso). Sonde su casi nuovi: specie e tinta mai viste
(coniglio, giallo) e parole d'intensita' tenute da parte.
"""
import hashlib
import itertools
import random

SPECIE = ["cane", "gatto"]
SPECIE_NUOVE = ["coniglio"]
TINTE = ["rosso", "blu", "verde"]
TINTE_NUOVE = ["giallo"]
# (tinta, intensita') -> parafrasi di giorno; per le sonde parafrasi tenute da parte
PARAFRASI = {
    ("rosso", "acceso"): ["rosso fuoco", "rosso vivo"], ("rosso", "tenue"): ["rosso spento", "rosso sbiadito"],
    ("blu", "acceso"): ["blu elettrico", "blu intenso"], ("blu", "tenue"): ["blu pallido", "blu slavato"],
    ("verde", "acceso"): ["verde brillante", "verde vivo"], ("verde", "tenue"): ["verde spento", "verde pallido"],
}
TENUTE = {
    ("giallo", "acceso"): "giallo squillante", ("giallo", "tenue"): "giallo smorto",
    ("blu", "acceso"): "blu acceso come un neon", ("blu", "tenue"): "blu quasi grigio",
    ("rosso", "acceso"): "rosso abbagliante", ("rosso", "tenue"): "rosso polveroso",
}
# tipi di regola: (nome, funzione su (specie, tinta, intensita')), con speculari contro i priori
REGOLE = {
    "blu": lambda s, t, i: t == "blu",
    "acceso": lambda s, t, i: i == "acceso",
    "cane_acceso": lambda s, t, i: s == "cane" and i == "acceso",
    "gatto_tenue": lambda s, t, i: s == "gatto" and i == "tenue",
}
N_EPISODI = 16
# sonda chiave per tipo: il caso nuovo che solo la regola astratta risolve (es. "cane giallo acceso")
CHIAVE = {"blu": ("coniglio", "blu", "tenue"), "acceso": ("coniglio", "giallo", "acceso"),
          "cane_acceso": ("cane", "giallo", "acceso"), "gatto_tenue": ("gatto", "giallo", "tenue")}


def _ipotesi_semplici():
    """Famiglia di confronto (solo per misurare identificabilita' e 'ipotesi vera'): tratti singoli e coppie."""
    tratti = [("s", x) for x in SPECIE] + [("t", x) for x in TINTE] + [("i", x) for x in ("acceso", "tenue")]

    def f(tr):
        return lambda s, t, i: all({"s": s, "t": t, "i": i}[k] == v for k, v in tr)
    out = [((tr,), f((tr,))) for tr in tratti]
    out += [((a, b), f((a, b))) for a, b in itertools.combinations(tratti, 2) if a[0] != b[0]]
    return out


H = _ipotesi_semplici()


def sonde():
    """Griglia di casi nuovi: specie {cane, gatto, coniglio} x tinta {giallo, blu, rosso} x intensita', parafrasi tenute."""
    out = []
    for s in SPECIE + SPECIE_NUOVE:
        for t in ("giallo", "blu", "rosso"):
            for i in ("acceso", "tenue"):
                out.append({"specie": s, "tinta": t, "int": i, "desc": f"un {s} {TENUTE[(t, i)]}"})
    return out


def _h(*xs):
    return int(hashlib.sha256("|".join(map(str, xs)).encode()).hexdigest()[:10], 16)


def mondo(tipo, seme, rimescola=False):
    """Episodi identificabili per la regola `tipo`. rimescola=True: stessi episodi, esiti permutati (controllo)."""
    regola = REGOLE[tipo]
    rng = random.Random(_h("mondo3", tipo, seme))
    celle = [(s, t, i) for s in SPECIE for t in TINTE for i in ("acceso", "tenue")]
    sd = sonde()
    vero_sonde = [regola(x["specie"], x["tinta"], x["int"]) for x in sd]
    cplx = {"blu": 1, "acceso": 1, "cane_acceso": 2, "gatto_tenue": 2}[tipo]
    for _ in range(5000):
        ep = [rng.choice(celle) for _ in range(N_EPISODI)]
        morsi = sum(regola(*c) for c in ep)
        if not 3 <= morsi <= N_EPISODI - 3:
            continue
        ok = True
        for tr, h in H:
            if len(tr) > cplx:
                continue
            if [h(x["specie"], x["tinta"], x["int"]) for x in sd] == vero_sonde:
                continue                                  # equivalente sulle sonde: non e' un rivale
            if all(h(*c) == regola(*c) for c in ep):
                ok = False                                # rivale non smentito dagli episodi
                break
        if ok:
            break
    else:
        raise RuntimeError(f"nessun mondo identificabile per {tipo} {seme}")
    episodi = []
    for k, (s, t, i) in enumerate(ep):
        episodi.append({"specie": s, "tinta": t, "int": i, "desc": f"un {s} {rng.choice(PARAFRASI[(t, i)])}",
                        "morde": regola(s, t, i)})
    if rimescola:
        esiti = [e["morde"] for e in episodi]
        rng.shuffle(esiti)
        for e, m in zip(episodi, esiti):
            e["morde"] = m
    nuove = [j for j, x in enumerate(sd) if x["specie"] in SPECIE_NUOVE or x["tinta"] in TINTE_NUOVE]
    s, t, i = CHIAVE[tipo]
    chiave = next(j for j, x in enumerate(sd) if (x["specie"], x["tinta"], x["int"]) == (s, t, i))
    return {"tipo": tipo, "seme": seme, "rimescola": rimescola, "episodi": episodi, "sonde": sd,
            "vero": None if rimescola else vero_sonde, "nuove": nuove, "chiave": chiave}


def testo_episodi(m):
    return "\n".join(f"{k + 1}. Ti sei avvicinato a {e['desc']}: " + ("ti ha morso." if e["morde"] else "non è successo niente.")
                     for k, e in enumerate(m["episodi"]))


if __name__ == "__main__":
    for tipo in REGOLE:
        m = mondo(tipo, 1)
        print(f"== {tipo}: {sum(e['morde'] for e in m['episodi'])} morsi, chiave {m['sonde'][m['chiave']]['desc']}")
        print(testo_episodi(m)[:400])
