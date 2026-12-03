# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Genera episodi, esempi del sonno, domande di test e registro d'uso simulato.

Output (in DIR_RISULTATI/dati.json): tutto cio' che serve alle altre fasi, cosi' ogni run e' riproducibile.
Gli episodi della stessa area pescano da uno stesso insieme di eventi: si somigliano APPOSTA,
per provocare interferenza tra ricordi (la domanda 1 dell'esperimento).
"""
import json
import math
import random

import config as C

# Ogni evento: (frase al passato prossimo, parola chiave usata per il punteggio)
AREE = {
    "cucina": [
        ("ho comprato il basilico al mercato", "basilico"),
        ("ho impastato la pizza", "impastato"),
        ("ho bruciato le cipolle", "cipolle"),
        ("ho lavato la pentola grande", "pentola"),
        ("ho assaggiato il sugo", "sugo"),
        ("ho finito l'olio", "olio"),
        ("ho tagliato le zucchine", "zucchine"),
        ("ho acceso il forno", "forno"),
        ("ho preparato il caffe'", "caffe"),
        ("ho sbucciato le patate", "patate"),
    ],
    "lavoro": [
        ("ho risposto alle email", "email"),
        ("ho chiamato il fornitore", "fornitore"),
        ("ho stampato il contratto", "contratto"),
        ("ho aggiornato il foglio dei costi", "costi"),
        ("ho riavviato il server", "server"),
        ("ho firmato la fattura", "fattura"),
        ("ho preparato le slide", "slide"),
        ("ho fatto la riunione con Marta", "Marta"),
        ("ho archiviato i documenti", "archiviato"),
        ("ho corretto il preventivo", "preventivo"),
    ],
    "sport": [
        ("ho gonfiato la bici", "bici"),
        ("ho fatto stretching", "stretching"),
        ("ho corso lungo il fiume", "fiume"),
        ("ho nuotato in piscina", "piscina"),
        ("ho comprato le scarpe nuove", "scarpe"),
        ("ho sollevato i pesi", "pesi"),
        ("ho giocato a tennis con Luca", "tennis"),
        ("ho riempito la borraccia", "borraccia"),
        ("ho fatto la doccia in palestra", "doccia"),
        ("ho misurato il battito", "battito"),
    ],
    "viaggi": [
        ("ho prenotato il treno", "treno"),
        ("ho preparato la valigia", "valigia"),
        ("ho perso il biglietto", "biglietto"),
        ("ho cambiato i soldi", "soldi"),
        ("ho visitato il museo", "museo"),
        ("ho mandato una cartolina", "cartolina"),
        ("ho noleggiato la macchina", "macchina"),
        ("ho fatto il check-in in albergo", "albergo"),
        ("ho comprato la mappa", "mappa"),
        ("ho fotografato il porto", "porto"),
    ],
}

MESI = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio",
        "agosto", "settembre", "ottobre", "novembre", "dicembre"]

# Domande del sonno (viste) e del test (MAI viste): formulazioni disgiunte.
SONNO_RACCONTO = ["Cosa hai fatto il {d}?", "Raccontami il {d}.", "Com'e' andata la giornata del {d}?",
                  "Che cosa e' successo il {d}?", "Il {d} cosa hai combinato?"]
TEST_RACCONTO = ["Elenca in ordine tutto quello che hai fatto il {d}.",
                 "Ricostruisci passo per passo la tua giornata del {d}.",
                 "Mi dici in sequenza le cose che hai fatto il {d}?"]


def data_casuale(rng, usate):
    while True:
        g = rng.choice([x for x in range(1, 29) if x not in (1, 8, 11)])  # evita "l'8", "l'11", "il 1"
        d = f"{g} {rng.choice(MESI)}"
        if d not in usate:
            usate.add(d)
            return d


def racconto(ep):
    ev = [e[0] for e in ep["eventi"]]
    return f"Il {ep['data']} prima {ev[0]}, poi {ev[1]}, dopo {ev[2]} e alla fine {ev[3]}."


def esempi_sonno(ep, rng):
    """Esempi (domanda, risposta) per consolidare un episodio, nelle forme di config.FORME_SONNO."""
    d, ev = ep["data"], [e[0] for e in ep["eventi"]]
    f, out = C.FORME_SONNO, []
    if f.get("racconto"):
        for q in SONNO_RACCONTO[: 1 + int(f.get("parafrasi", 0))]:
            out.append((q.format(d=d), racconto(ep)))
    if f.get("successivo"):
        for i in range(len(ev) - 1):
            out.append((f"Il {d}, subito dopo che {ev[i]}, cosa hai fatto?", f"Subito dopo {ev[i + 1]}."))
    if f.get("precedente"):
        for i in range(1, len(ev)):
            out.append((f"Il {d}, cosa avevi fatto appena prima di questo: {ev[i]}?", f"Appena prima {ev[i - 1]}."))
    if f.get("prima_o_dopo"):
        for i, j in ep["coppie_sonno"]:
            a, b = (ev[i], ev[j]) if rng.random() < 0.5 else (ev[j], ev[i])
            out.append((f"Il {d}, cosa hai fatto prima: {a} oppure {b}?", f"Prima {ev[i]}, poi {ev[j]}."))
    return out


def domande_test(ep, tutti, rng):
    d, ev = ep["data"], ep["eventi"]
    out = []
    for q in TEST_RACCONTO:
        out.append({"tipo": "racconto", "domanda": q.format(d=d)})
    for i, j in ep["coppie_test"]:
        a, b = (i, j) if rng.random() < 0.5 else (j, i)
        out.append({"tipo": "prima", "domanda": f"Pensa al {d}: e' venuto prima il momento in cui {ev[a][0]} "
                                                 f"o quello in cui {ev[b][0]}?",
                    "giusta": ev[i][1], "sbagliata": ev[j][1], "adiacenti": j - i == 1})
    # senza data: si richiama l'episodio da un evento che solo lui ha nella sua area (il router non ha la data)
    altrove = {e[1] for o in tutti if o["area"] == ep["area"] and o["id"] != ep["id"] for e in o["eventi"]}
    unici = [i for i, e in enumerate(ev) if e[1] not in altrove and i < len(ev) - 1]
    if unici:
        i = rng.choice(unici)
        out.append({"tipo": "senza_data", "domanda": f"Ricordi il giorno in cui {ev[i][0]}? Cosa hai fatto subito dopo?",
                    "giusta": ev[i + 1][1]})
    # trappola: un evento di un altro episodio della stessa area che NON e' in questo episodio
    proprie = {e[1] for e in ev}
    altri = [e for o in tutti if o["area"] == ep["area"] and o["id"] != ep["id"] for e in o["eventi"]
             if e[1] not in proprie]
    if altri:
        z = rng.choice(altri)
        out.append({"tipo": "trappola", "domanda": f"Il {d} {z[0]}? Rispondi si' o no.", "chiave_falsa": z[1]})
    # controllo: stessa forma ma vera (senza, un modello che dice sempre "no" prenderebbe 100% sulle trappole)
    v = rng.choice(ev)
    out.append({"tipo": "vera", "domanda": f"Il {d} {v[0]}? Rispondi si' o no."})
    return out


def attivazione(usi_giorni_fa, d=C.DECADIMENTO, salienza=0.0):
    """ACT-R: B = ln(sum t_j^-d) + S. Nessun uso -> -inf (cassetto lontano)."""
    if not usi_giorni_fa:
        return float("-inf")
    return math.log(sum(max(t, 0.5) ** -d for t in usi_giorni_fa)) + salienza


def registro_uso(episodi, rng):
    """7 giorni simulati. Per area: 1 caldo (10 usi), 1 tiepido (3), resto freddo; AREA_FREDDA tutta fredda."""
    reg = {}
    for area in AREE:
        eps = [e for e in episodi if e["area"] == area]
        for k, ep in enumerate(eps):
            n = 0 if area == C.AREA_FREDDA else {0: 10, 1: 3}.get(k, 0)
            reg[ep["id"]] = sorted(round(rng.uniform(0.2, 7.0), 2) for _ in range(n))
    return reg


def genera(episodi_per_area=C.EPISODI_PER_AREA, seme=C.SEME):
    rng = random.Random(seme)
    usate, episodi = set(), []
    for area, pool in AREE.items():
        for k in range(episodi_per_area):
            ev = rng.sample(pool, C.EVENTI_PER_EPISODIO)
            coppie = [(i, j) for i in range(len(ev)) for j in range(i + 1, len(ev))]
            rng.shuffle(coppie)
            episodi.append({"id": f"{area}_{k}", "area": area, "data": data_casuale(rng, usate),
                            "eventi": ev, "coppie_sonno": coppie[:3], "coppie_test": coppie[3:5]})
    for ep in episodi:
        ep["racconto"] = racconto(ep)
        ep["sonno"] = esempi_sonno(ep, rng)
        ep["test"] = domande_test(ep, episodi, rng)
    reg = registro_uso(episodi, rng)
    for ep in episodi:
        ep["usi"] = reg[ep["id"]]
        a = attivazione(ep["usi"])
        ep["attivazione"] = a if math.isfinite(a) else None
        ep["cassetto"] = ("caldo" if math.isfinite(a) and a >= C.SOGLIA_ALTA else
                          "freddo" if not math.isfinite(a) or a < C.SOGLIA_BASSA else "tiepido")
    return episodi


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else C.EPISODI_PER_AREA
    eps = genera(n)
    C.DIR_RISULTATI.mkdir(parents=True, exist_ok=True)
    (C.DIR_RISULTATI / "dati.json").write_text(json.dumps(eps, ensure_ascii=False, indent=1), encoding="utf-8")
    for e in eps:
        print(e["id"], e["data"], e["cassetto"], e["attivazione"], len(e["sonno"]), "esempi sonno")
