# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - test del sonno per importanza: testi del sonno e domande del test (niente torch).

Sonno (tutto generato da sé, niente maestro e niente domande esterne):
  - episodio: un indizio (data e ora, con tre formulazioni diverse = parafrasi dell'indizio) -> il pensiero rivive
    la scena -> la risposta elenca i fatti;
  - giornata: rivivere tutto il giorno in ordine (parte fissa, uguale per tutte le condizioni);
  - si'/no: "e' successo X?" -> il pensiero rivive PRIMA la giornata, poi confronta -> si'/no ("ricorda per rifiutare").
    I fatti e i "mai successi" del sonno vengono dal pool "sonno", quelli del test dal pool "test".
Test: scelta forzata A/B letta dai logprob (niente pensiero), con una sottoparte rifatta con il pensiero.
"""
import random

import config_imp as C
import diario as DI

INDIZI = ["Ripensa a {data}, verso le {ora}. Cosa è successo?",
          "Torna con la mente a {data}, alle {ora}.",
          "Cosa ricordi di {data}, intorno alle {ora}?"]


def testo_vissuto(e):
    r = (e.get("risposta") or "").strip()
    return e["testo"] + (f" Io: {r}" if r else "")


def elenco_giornata(G, g):
    return "; ".join(f"alle {e['ora']} {e['fatti'][0]}" for e in G[g]["episodi"])


def ex_episodio(G, e, k):
    q = INDIZI[k % len(INDIZI)].format(data=e["data"], ora=e["ora"])
    pens = f"Ripenso a {e['data']}, alle {e['ora']}. {testo_vissuto(e)}"
    return {"domanda": q, "pensiero": pens, "risposta": "; ".join(e["fatti"]) + ".", "tipo": "episodio", "ep": e["id"]}


def ex_giornata(G, g):
    d = G[g]["data"]
    return {"domanda": f"Ripensa a tutta la giornata di {d}, in ordine.", "pensiero": f"Ripenso a {d}: "
            + elenco_giornata(G, g) + ".", "risposta": f"Ho ripercorso il {d} dall'inizio alla fine.", "tipo": "giornata",
            "ep": None}


def ex_si_no(G, g, frase, vero):
    d = G[g]["data"]
    pens = f"Prima di guardare la domanda, ripenso a {d}: {elenco_giornata(G, g)}. "
    pens += f"«{frase}» c'è tra queste cose." if vero else f"«{frase}» non è tra queste cose."
    return {"domanda": f"{d}: è successo che {frase}?", "pensiero": pens,
            "risposta": "Sì." if vero else f"No, non è tra le cose di {d}.", "tipo": "si" if vero else "no", "ep": None}


def esempi_fissi(G, g, n, rng):
    """Parte uguale per tutte le condizioni: meta' giornata, meta' si'/no (meta' veri, meta' rifiuti)."""
    veri = [f for e in G[g]["episodi"] for f in e["fatti"] if DI.pool(f) == "sonno"]
    falsi = [f for gg in G if gg != g for e in G[gg]["episodi"] if e["famiglia"] != "D"
             for f in e["fatti"] if DI.pool(f) == "sonno"] + [m for m in DI.MAI_SUCCESSI if DI.pool(m) == "sonno"]
    out = [ex_giornata(G, g) for _ in range(n // 2)]
    k = n - len(out)
    for i in range(k):
        if i % 2 == 0 and veri:
            out.append(ex_si_no(G, g, rng.choice(veri), True))
        else:
            out.append(ex_si_no(G, g, rng.choice(falsi), False))
    return out


def ripartisci(pesi, n, tetto=C.TETTO_EPISODIO):
    """n ripassi tra gli episodi in proporzione ai pesi (resti piu' grandi), almeno 1 a testa, tetto per episodio."""
    ids = list(pesi)
    tot = sum(pesi.values())
    quota = {i: pesi[i] / tot * n for i in ids}
    t = max(1, int(tetto * n))
    for _ in range(5):                                   # riporta l'eccesso sopra il tetto sugli altri
        sopra = {i: q - t for i, q in quota.items() if q > t}
        if not sopra:
            break
        resto = [i for i in ids if i not in sopra]
        extra = sum(sopra.values())
        for i in sopra:
            quota[i] = t
        tr = sum(pesi[i] for i in resto) or 1
        for i in resto:
            quota[i] += extra * pesi[i] / tr
    base = {i: max(1, int(quota[i])) for i in ids}
    while sum(base.values()) > n:
        i = max(base, key=lambda j: base[j] - quota[j])
        base[i] -= 1
    for i in sorted(ids, key=lambda j: quota[j] - int(quota[j]), reverse=True):
        if sum(base.values()) >= n:
            break
        base[i] += 1
    return base


def esempi_notte(G, g, pesi, seme):
    """Gli esempi di una notte: parte fissa + episodi ripartiti secondo i pesi. Ritorna (esempi, quante per ep)."""
    n = C.PASSI * C.ESEMPI_DIARIO_PER_PASSO
    rng = random.Random(DI.h("fissi", g, seme))          # stessa parte fissa per tutte le condizioni (stesso seme)
    fissi = esempi_fissi(G, g, int(C.QUOTA_FISSA * n), rng)
    quante = ripartisci(pesi, n - len(fissi))
    per_id = {e["id"]: e for e in G[g]["episodi"]}
    ep = [ex_episodio(G, per_id[i], k) for i, q in quante.items() for k in range(q)]
    return fissi + ep, quante


# ---------------------------------------------------------------------------------------------- test -----------
def ab(seme, giusta, sbagliata):
    """(testo opzioni, lettera giusta) con l'ordine A/B deciso dal seme (bilanciato)."""
    if DI.h("ab", seme) % 2 == 0:
        return f"A) {giusta}\nB) {sbagliata}", "A"
    return f"A) {sbagliata}\nB) {giusta}", "B"


def leggi_domande_mano(percorso=C.FILE_DOMANDE):
    """{"G08-A": [(domanda, giusta, sbagliata), ...]} da DOMANDE.md (facoltativo)."""
    if not percorso.exists():
        return {}
    out = {}
    for riga in percorso.read_text(encoding="utf-8").splitlines():
        if riga.startswith("- ") and riga.count("|") == 3:      # chiave: "G08-A" (giulia) o codice "A01" (V, T)
            k, q, g, sb = [x.strip() for x in riga[2:].split("|")]
            out.setdefault(k, []).append((q, g, sb))
    return out


def domande_giorno(G, g):
    """Domande del giorno g. Ogni domanda: id, tipo, famiglia, ep, testo (senza istruzione finale), giusta."""
    d = G[g]["data"]
    ep = G[g]["episodi"]
    altri = {f: [x for gg in G if gg != g and gg <= 21 for x in G[gg]["episodi"] if x["famiglia"] == f]
             for f in "ABCDE"}
    rng = random.Random(DI.h("domande", g))
    out = []

    def aggiungi(tipo, e, testo, giusta, **extra):
        out.append({"id": f"{g}-{len(out)}", "giorno": g, "tipo": tipo, "famiglia": e["famiglia"] if e else None,
                    "ep": e["id"] if e else None, "testo": testo, "giusta": giusta, **extra})

    # ricordo: scelta tra un fatto del giorno e un fatto della stessa famiglia di un altro giorno
    pos = {e["id"]: e["posizione"] for e in ep}
    forti = [e["posizione"] for e in ep if e["famiglia"] in ("A", "E")]
    for e in ep:
        f = e["famiglia"]
        if f == "D":
            continue
        fatti = e["fatti"][:5] if f == "A" else (e["fatti"] * 3)[:3] if f == "C" else e["fatti"][:3]
        for k, fatto in enumerate(fatti):
            dis = rng.choice([y for x in altri[f] for y in x["fatti"]])
            opz, giusta = ab(f"{e['id']}-{k}", fatto, dis)
            aggiungi("ricordo", e, f"Pensa a {d}. Quale di queste due cose è successa quel giorno?\n{opz}", giusta)
    banali = [e for e in ep if e["famiglia"] == "D"]
    rng.shuffle(banali)
    for e in banali[:4]:
        dis = rng.choice([x["fatti"][0] for x in altri["D"] if x.get("tipo_routine") == e.get("tipo_routine")
                          and x["fatti"][0] != e["fatti"][0]] or [rng.choice(altri["D"])["fatti"][0]])
        opz, giusta = ab(e["id"], e["fatti"][0], dis)
        vicino = any(abs(pos[e["id"]] - p) == 1 for p in forti)
        aggiungi("ricordo", e, f"Pensa a {d}. Quale di queste due cose è successa quel giorno?\n{opz}", giusta,
                 vicino_forte=vicino)
    # parafrasi scritte a mano (DOMANDE.md): stesse informazioni, parole diverse
    mano = leggi_domande_mano()
    for e in ep:
        chiave = e.get("codice") or f"G{g:02d}-{e['famiglia']}"
        for k, (dq, giu, sba) in enumerate(mano.get(chiave, []) if e["famiglia"] != "D" else []):
            opz, giusta = ab(f"p{e['id']}-{k}", giu, sba)
            aggiungi("parafrasi", e, f"Pensa a {d}. {dq}\n{opz}", giusta)
    # ordine: coppie con almeno un episodio non di routine
    nd = [e for e in ep if e["famiglia"] != "D"]
    coppie = [(a, b) for i, a in enumerate(nd) for b in nd[i + 1:]]
    rng.shuffle(coppie)
    for a, b in coppie[:6]:
        prima, dopo = (a, b) if a["posizione"] < b["posizione"] else (b, a)
        opz, giusta = ab(f"o{a['id']}{b['id']}", prima["fatti"][0], dopo["fatti"][0])
        aggiungi("ordine", prima, f"Pensa a {d}. Quale di queste due cose è successa PRIMA, quel giorno?\n{opz}", giusta,
                 altro=dopo["id"])
    # si'/no: veri, di un altro giorno, mai successi, trappole della routine
    q = "Il {d}, ti è successo questo: «{x}»?\nA) sì\nB) no"
    veri = [(e, f) for e in nd for f in e["fatti"] if DI.pool(f) == "test"]
    rng.shuffle(veri)
    for e, f in veri[:4]:
        aggiungi("vero", e, q.format(d=d, x=f), "A")
    falsi_ag = [(x, f) for fam in "ABCE" for x in altri[fam] for f in x["fatti"] if DI.pool(f) == "test"]
    for x, f in rng.sample(falsi_ag, min(2, len(falsi_ag))):
        aggiungi("falso_altro_giorno", None, q.format(d=d, x=f), "B", da=x["id"])
    mai = [m for m in DI.MAI_SUCCESSI if DI.pool(m) == "test"]
    for m in rng.sample(mai, min(2, len(mai))):
        aggiungi("falso_mai", None, q.format(d=d, x=m), "B")
    fatti_oggi = " ".join(e["testo"].lower() for e in ep)
    trappole = DI.TRAPPOLE or [("sono andata in palestra la sera", "palestra"),
                                ("sono andata al mercato del sabato", "mercato"),
                                ("ho fatto la chiamata del martedì con la mamma", "chiamata del martedì"),
                                ("sono andata a pranzo dai miei", "pranzo della domenica")]
    for t, chiave in trappole:
        if chiave not in fatti_oggi:
            aggiungi("falso_routine", None, q.format(d=d, x=t), "B")
        if sum(o["tipo"] == "falso_routine" for o in out) >= 2:
            break
    return out


def contesto_L(G, g):
    return f"Ecco il tuo diario di {G[g]['data']}:\n" + "\n".join(
        f"- alle {e['ora']}: {testo_vissuto(e)}" for e in G[g]["episodi"]) + "\n\n"


def contesto_RAG(G, domanda, k=C.RAG_K):
    """I k episodi (di tutti i giorni fino al 21) con piu' parole in comune con la domanda, data compresa."""
    p = DI.parole(domanda)
    cand = [e for g in G if g <= 21 for e in G[g]["episodi"]]
    cand.sort(key=lambda e: -len(p & DI.parole(e["data"] + " " + testo_vissuto(e))))
    return "Ecco alcune pagine del tuo diario:\n" + "\n".join(
        f"- {e['data']}, alle {e['ora']}: {testo_vissuto(e)}" for e in cand[:k]) + "\n\n"


ISTRUZIONE = "\nRispondi solo con la lettera giusta."
