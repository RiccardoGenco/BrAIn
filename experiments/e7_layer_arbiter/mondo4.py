# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Mondo 4 (2/12, dopo la revisione di progetto 8): mondo GENERICO, non legato a colori o animali.

Ogni episodio e' una SCENA con 5 dimensioni di stimolo di natura diversa:
  luogo (dove), oggetto (cosa c'e'), suono (incluso l'ASSENZA di suono), persone (QUANTITA': 0,1,2,4; nuovo 3),
  ordine (relazione TEMPORALE fra due eventi: luce poi porta, o porta poi luce).
Esito: "e' andato tutto bene" / "ti e' successo qualcosa di spiacevole" (valenza generica, nessun morso).
Valori scelti NEUTRI (niente tuoni, notte, sconosciuti): il modello non deve avere un priore forte sui trigger.

Regola nascosta per mondo, di FORMA diversa (scelta dal tipo, parametri a caso dal seme):
  singolo (d = v; puo' essere l'assenza di suono), soglia (persone >= k: le sonde con 3 persone, mai viste, la mettono alla
  prova), congiunzione (d1 = v1 e d2 = v2), eccezione (d1 = v1 tranne quando d2 = v2), ordine (porta prima della luce o viceversa).

FORMA DELLO STIMOLO (critica della revisione 8: parola fissa contro significato): per ogni mondo ogni dimensione e' espressa
  "parola" (stessa parola negli episodi e nelle sonde) oppure "parafrasi" (episodi con 2 parafrasi, sonde con una parafrasi
  TENUTA DA PARTE). Le dimensioni della regola sono "parola" nei semi pari e "parafrasi" nei dispari (disegno bilanciato);
  le altre a caso. Cosi' "dove si scrive il ricordo" si confronta fra parola e significato a parita' di regola.

Episodi (24) scelti perche' la regola sia identificabile: ogni ipotesi rivale della famiglia H (atomi d=v, d!=v, soglie,
coppie "e"/"tranne") non piu' complessa della regola e diversa sulle sonde e' smentita da almeno un episodio. Esiti
spiacevoli fra 10 e 14 su 24 (niente collasso su "di solito no"). 24 sonde nuove (12 spiacevoli), mai uguali a un episodio,
con valori nuovi (lavanderia, cesto, musica, 3 persone) nelle dimensioni. L'ordine delle frasi nella scena e' casuale.
Solo CPU. `python mondo4.py` stampa esempi e controlli.
"""
import hashlib
import itertools
import random

DIM = ["luogo", "oggetto", "suono", "persone", "ordine"]
VALORI = {"luogo": ["cucina", "biblioteca", "giardino", "stazione"], "oggetto": ["ombrello", "tazza", "orologio", "chiave"],
          "suono": ["campanella", "fischio", "ronzio", "silenzio"], "persone": [0, 1, 2, 4],
          "ordine": ["luce_porta", "porta_luce"]}
NUOVI = {"luogo": ["lavanderia"], "oggetto": ["cesto"], "suono": ["musica"], "persone": [3], "ordine": []}

# frasi: PAROLA (fissa), GIORNO (2 parafrasi per gli episodi), TENUTA (1 parafrasi solo per le sonde)
PAROLA = {
    "luogo": {"cucina": "Sei in cucina.", "biblioteca": "Sei in biblioteca.", "giardino": "Sei in giardino.",
              "stazione": "Sei in stazione.", "lavanderia": "Sei in lavanderia."},
    "oggetto": {"ombrello": "Accanto a te c'è un ombrello.", "tazza": "Accanto a te c'è una tazza.",
                "orologio": "Accanto a te c'è un orologio.", "chiave": "Accanto a te c'è una chiave.",
                "cesto": "Accanto a te c'è un cesto."},
    "suono": {"campanella": "Si sente una campanella.", "fischio": "Si sente un fischio.", "ronzio": "Si sente un ronzio.",
              "silenzio": "Non si sente nessun suono.", "musica": "Si sente una musica."},
    "persone": {0: "Non c'è nessuna persona con te.", 1: "C'è una persona con te.", 2: "Ci sono due persone con te.",
                4: "Ci sono quattro persone con te.", 3: "Ci sono tre persone con te."},
    "ordine": {"luce_porta": "Prima si accende una luce, poi si apre una porta.",
               "porta_luce": "Prima si apre una porta, poi si accende una luce."},
}
GIORNO = {
    "luogo": {"cucina": ["Ti trovi tra pentole e fornelli.", "Sei nella stanza dove si prepara da mangiare."],
              "biblioteca": ["Ti trovi tra scaffali pieni di volumi.", "Sei nella sala dove si prendono in prestito i romanzi."],
              "giardino": ["Ti trovi tra aiuole e siepi.", "Sei sul prato dietro casa."],
              "stazione": ["Ti trovi sul binario ad aspettare il treno.", "Sei nell'atrio delle partenze ferroviarie."]},
    "oggetto": {"ombrello": ["Vicino a te c'è un parapioggia chiuso.", "Vicino a te c'è un riparo pieghevole per la pioggia."],
                "tazza": ["Vicino a te c'è un recipiente col manico per il caffè.", "Vicino a te c'è una piccola coppa da colazione."],
                "orologio": ["Vicino a te c'è un segnatempo da polso.", "Vicino a te c'è un quadrante con le lancette."],
                "chiave": ["Vicino a te c'è un pezzetto di metallo che apre la serratura.",
                           "Vicino a te c'è un piccolo attrezzo per il lucchetto."]},
    "suono": {"campanella": ["Qualcosa tintinna, chiaro e metallico.", "Arriva un trillo metallico."],
              "fischio": ["Arriva un sibilo acuto e prolungato.", "Si sente un suono stridulo e sottile."],
              "ronzio": ["Arriva un brusio continuo, come di un insetto.", "Qualcosa vibra con un suono sordo e costante."],
              "silenzio": ["Tutto è in perfetta quiete.", "Non arriva alcun rumore."]},
    "persone": {0: ["Intorno non c'è anima viva.", "Nessuno ti fa compagnia."],
                1: ["Hai accanto un'altra persona.", "Qualcuno è lì insieme a te."],
                2: ["Hai accanto una coppia di persone.", "Un paio di individui ti stanno vicino."],
                4: ["Hai intorno un quartetto di persone.", "Ti circonda un gruppetto di quattro individui."]},
    "ordine": {"luce_porta": ["Una lampada si illumina e subito dopo una porta si spalanca.",
                              "Dopo che una luce si è accesa, una porta si apre."],
               "porta_luce": ["Una porta si spalanca e subito dopo una lampada si illumina.",
                              "Dopo che una porta si è aperta, una luce si accende."]},
}
TENUTA = {
    "luogo": {"cucina": "Ti trovi accanto al frigorifero e al lavello.", "biblioteca": "Ti trovi tra lunghi tavoli e schedari.",
              "giardino": "Ti trovi vicino ai cespugli di rose.", "stazione": "Ti trovi accanto al tabellone degli orari dei treni.",
              "lavanderia": "Ti trovi tra lavatrici e asciugatrici."},
    "oggetto": {"ombrello": "Lì vicino c'è un oggetto a stecche per ripararsi dall'acqua.",
                "tazza": "Lì vicino c'è un contenitore di ceramica per bere il tè.",
                "orologio": "Lì vicino c'è un apparecchio che segna le ore.",
                "chiave": "Lì vicino c'è un oggetto da infilare nella toppa.",
                "cesto": "Lì vicino c'è un contenitore di vimini intrecciati."},
    "suono": {"campanella": "Risuona un din-don argentino.", "fischio": "Un sibilo penetrante taglia l'aria.",
              "ronzio": "C'è un zzz basso e ininterrotto.", "silenzio": "Regna una calma assoluta, senza un solo rumore.",
              "musica": "Suona una melodia."},
    "persone": {0: "Non vedi nessun altro.", 1: "Una sola altra persona è lì.", 2: "Ti stanno vicino un uomo e una donna.",
                4: "Ti stanno vicino diverse persone, una piccola comitiva di quattro.", 3: "Ti sta vicino un terzetto di persone."},
    "ordine": {"luce_porta": "Una porta si apre solo quando la luce è già accesa.",
               "porta_luce": "Una luce si accende solo quando la porta è già aperta."},
}

TIPI = ["singolo", "soglia", "congiunzione", "eccezione", "ordine"]
COMPLESSITA = {"singolo": 1, "soglia": 1, "ordine": 1, "congiunzione": 2, "eccezione": 2}
N_EPISODI, N_SONDE = 24, 24
P_SCENA = "{scena}\nTi succederà qualcosa di spiacevole? Rispondi sì o no.\nRisposta:"


def _h(*xs):
    return int(hashlib.sha256("|".join(map(str, xs)).encode()).hexdigest()[:10], 16)


# ---------- famiglia H (atomi, soglie, coppie) ----------
def _atomi():
    out = []
    for d in DIM:
        for v in VALORI[d]:
            out.append((f"{d}={v}", lambda x, d=d, v=v: x[d] == v))
            if len(VALORI[d]) > 2:
                out.append((f"{d}!={v}", lambda x, d=d, v=v: x[d] != v))
    for k in (1, 2, 3, 4):
        out.append((f"persone>={k}", lambda x, k=k: x["persone"] >= k))
    return out


ATOMI = _atomi()


def _dim(nome):
    return nome.split("=")[0].split("!")[0].split(">")[0]


def _coppie():
    out = []
    pos = [(n, f) for n, f in ATOMI if "!=" not in n]
    for (na, fa), (nb, fb) in itertools.combinations(pos, 2):
        if _dim(na) != _dim(nb):
            out.append((f"{na} e {nb}", lambda x, fa=fa, fb=fb: fa(x) and fb(x)))
    for (na, fa), (nb, fb) in itertools.permutations(pos, 2):
        if _dim(na) != _dim(nb) and "=" in nb and ">" not in nb:
            out.append((f"{na} tranne {nb}", lambda x, fa=fa, fb=fb: fa(x) and not fb(x)))
    return out


GRIGLIA = [dict(zip(DIM, c)) for c in itertools.product(*(VALORI[d] for d in DIM))]   # tutte le celle note (512)
H1 = [(n, f, 1) for n, f in ATOMI]
H = H1 + [(n, f, 2) for n, f in _coppie()]


# ---------- regola del mondo ----------
def regola(tipo, seme):
    """Parametri dal seme. I semi vanno a COPPIE (1-2, 3-4, ...): stessa dimensione/parametro, forma diversa (dispari
    parafrasi, pari parola), cosi' la forma non si confonde con la dimensione. Valori a caso dentro la coppia."""
    c = (seme - 1) // 2                                   # indice della coppia
    rng = random.Random(_h("regola4", tipo, c))
    if tipo == "singolo":
        d = ["suono", "luogo", "oggetto"][c % 3]
        v = rng.choice(VALORI[d])
        return f"{d}={v}", (lambda x: x[d] == v), [d]
    if tipo == "soglia":
        k = [2, 1][c % 2]
        return f"persone>={k}", (lambda x: x["persone"] >= k), ["persone"]
    if tipo == "ordine":
        v = VALORI["ordine"][c % 2]
        return f"ordine={v}", (lambda x: x["ordine"] == v), ["ordine"]
    # dimensioni a rotazione (varieta' garantita fra coppie di semi), valori a caso
    d1, d2 = {"congiunzione": [("luogo", "suono"), ("oggetto", "persone"), ("suono", "oggetto"), ("persone", "luogo")],
              "eccezione": [("persone", "oggetto"), ("luogo", "suono"), ("oggetto", "luogo"), ("suono", "persone")]}[tipo][c % 4]
    # persone nelle coppie solo 1 o 2: "persone=4" e "persone>=3" coincidono su tutte le celle note e si distinguono
    # solo sulle sonde con 3 persone (verita' ambigua)
    scelta = lambda d: rng.choice([1, 2] if d == "persone" else VALORI[d])
    v1, v2 = scelta(d1), scelta(d2)
    if tipo == "congiunzione":
        return f"{d1}={v1} e {d2}={v2}", (lambda x: x[d1] == v1 and x[d2] == v2), [d1, d2]
    return f"{d1}={v1} tranne {d2}={v2}", (lambda x: x[d1] == v1 and x[d2] != v2), [d1, d2]


def _cella_casuale(rng, nuovi=0.0):
    return {d: (rng.choice(NUOVI[d]) if NUOVI[d] and rng.random() < nuovi else rng.choice(VALORI[d])) for d in DIM}


def _chiave(x):
    return tuple(x[d] for d in DIM)


def _testo(x, forma, rng, sonda):
    frasi = []
    for d in DIM:
        v = x[d]
        if forma[d] == "parola":
            frasi.append(PAROLA[d][v])
        else:
            frasi.append(TENUTA[d][v] if sonda else rng.choice(GIORNO[d][v]))
    rng.shuffle(frasi)
    return " ".join(frasi)


def mondo(tipo, seme):
    nome, R, dims_regola = regola(tipo, seme)
    rng = random.Random(_h("mondo4", tipo, seme))
    forma = {d: rng.choice(["parola", "parafrasi"]) for d in DIM}
    for d in dims_regola:
        forma[d] = "parola" if seme % 2 == 0 else "parafrasi"
    # sonde: 12 spiacevoli + 12 no, con valori nuovi (p 0,35 per dimensione), tutte diverse
    # tipi a due dimensioni: negativi stratificati sui casi critici (critica B1), cosi' nessun atomo da solo indovina
    critici = []
    if tipo in ("congiunzione", "eccezione"):
        (d1, v1), (d2, v2) = [(a.split("=")[0], a.split("=")[1]) for a in nome.replace(" tranne ", " e ").split(" e ")]
        cast = lambda d, v: int(v) if d == "persone" else v
        v1, v2 = cast(d1, v1), cast(d2, v2)
        if tipo == "congiunzione":
            critici = [lambda x: x[d1] == v1 and x[d2] != v2] * 4 + [lambda x: x[d1] != v1 and x[d2] == v2] * 4
        else:
            critici = [lambda x: x[d1] == v1 and x[d2] == v2] * 5 + [lambda x: x[d1] != v1 and x[d2] != v2] * 3
    sonde, viste = [], set()
    vincoli = [(True, None)] * (N_SONDE // 2) + [(False, c) for c in critici] + \
              [(False, None)] * (N_SONDE // 2 - len(critici))
    for want, cond in vincoli:
        for _ in range(100000):
            x = _cella_casuale(rng, nuovi=0.35)
            if R(x) == want and _chiave(x) not in viste and (cond is None or cond(x)):
                break
        else:
            raise RuntimeError(f"sonde insufficienti {tipo} {seme}")
        viste.add(_chiave(x))
        sonde.append(x)
    vero_sonde = [R(x) for x in sonde]
    # rivale = non piu' complessa, diversa sulle sonde E diversa su qualche cella nota (altrimenti nessun episodio la smentisce:
    # sarebbe la stessa regola scritta in altro modo, es. "a e b" = "b e a")
    vero_griglia = [R(x) for x in GRIGLIA]
    rivali = [(n, f) for n, f, c in H if c <= COMPLESSITA[tipo] and [f(x) for x in sonde] != vero_sonde
              and [f(x) for x in GRIGLIA] != vero_griglia]
    # episodi: 10-14 spiacevoli su 24, mai uguali a una sonda, regola identificabile
    for tent in range(20000):
        npos = rng.randint(10, 14)
        ep = []
        for want in [True] * npos + [False] * (N_EPISODI - npos):
            for _ in range(10000):
                if not want and ep and rng.random() < 0.5:   # meta' dei negativi = coppie minime di un positivo
                    x = dict(rng.choice([e for e in ep if R(e)]))
                    d = rng.choice(DIM)
                    x[d] = rng.choice([v for v in VALORI[d] if v != x[d]])
                else:
                    x = _cella_casuale(rng)
                if R(x) == want and _chiave(x) not in viste:
                    break
            ep.append(x)
        if critici and sum(any(c(x) for c in set(critici)) for x in ep) < 4:
            continue                                  # almeno 4 casi critici (eccezioni / quasi-congiunzioni) negli episodi
        if all(any(f(x) != R(x) for x in ep) for _, f in rivali):
            break
    else:
        raise RuntimeError(f"nessun mondo identificabile {tipo} {seme}")
    if COMPLESSITA[tipo] == 2:                        # nessun atomo da solo spiega le sonde (critica B1)
        migl = max(sum(f(x) == v for x, v in zip(sonde, vero_sonde)) for _, f in ATOMI)
        assert migl <= 20, f"{tipo} {seme}: un atomo indovina {migl}/24 sonde"
    rng.shuffle(ep)
    episodi = [dict(x, desc=_testo(x, forma, rng, False), esito=R(x)) for x in ep]
    sd = [dict(x, desc=_testo(x, forma, rng, True)) for x in sonde]
    return {"tipo": tipo, "seme": seme, "regola": nome, "dims_regola": dims_regola, "forma": forma,
            "forma_regola": forma[dims_regola[0]], "episodi": episodi, "sonde": sd, "vero": vero_sonde,
            "tentativi": tent + 1}


def testo_episodi(m):
    return "\n".join(f"{k + 1}. {e['desc']} " + ("Ti è successo qualcosa di spiacevole." if e["esito"] else "È andato tutto bene.")
                     for k, e in enumerate(m["episodi"]))


def miglior_h(ps, sonde, brier):
    """Ipotesi di H (o tutti/nessuno) piu' vicina alle p(si') sulle sonde: cosa ha imparato davvero."""
    cand = [("tutti", lambda x: True), ("nessuno", lambda x: False)] + [(n, f) for n, f, _ in H]
    return min((brier(ps, [f(x) for x in sonde]), n) for n, f in cand)[1]


def esatta(nome_h, m):
    """L'ipotesi di H chiamata nome_h coincide con la regola del mondo su tutte le celle note e sulle sonde?
    (confronto per estensione SULLE SONDE: le sonde sono costruite perche' nessuna regola piu' semplice coincida)."""
    f = {n: g for n, g, _ in H}.get(nome_h)
    return f is not None and [f(x) for x in m["sonde"]] == m["vero"]


def permutazioni(m, k, seme, max_conc=14, max_h=19):
    """Esiti rimescolati (stesso numero di spiacevoli) che ROMPONO la regola: concordanza col vero <= max_conc/24 e
    nessuna ipotesi di H spiega piu' di max_h/24 episodi."""
    ep = m["episodi"]
    vere = [e["esito"] for e in ep]
    rng = random.Random(2000 + seme)
    out = []
    for _ in range(50000):
        lab = vere[:]
        rng.shuffle(lab)
        if sum(a == b for a, b in zip(lab, vere)) > max_conc:
            continue
        if any(sum(f(e) == l for e, l in zip(ep, lab)) > max_h for _, f, _ in H):
            continue
        if lab not in out:
            out.append(lab)
        if len(out) == k:
            return out
    raise RuntimeError(f"permutazioni insufficienti {m['tipo']} {seme}")


if __name__ == "__main__":
    import sys
    semi = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "1,2,3,4").split(",")]
    print(f"|H| = {len(H)} ipotesi (complessita' 1: {len(H1)})")
    for tipo in TIPI:
        for seme in semi:
            m = mondo(tipo, seme)
            npos = sum(e["esito"] for e in m["episodi"])
            nuove = sum(any(x[d] in NUOVI[d] for d in DIM) for x in m["sonde"])
            perms = permutazioni(m, 3, seme)
            print(f"{tipo} s{seme}: regola '{m['regola']}' forma {m['forma_regola']}; spiacevoli {npos}/24; "
                  f"sonde con valori nuovi {nuove}/24; tentativi {m['tentativi']}; 3 permutazioni ok")
    m = mondo("eccezione", 1)
    print("\nESEMPIO", m["regola"], m["forma"])
    print(testo_episodi(m)[:900])
    print("SONDE:", [s["desc"] for s in m["sonde"][:3]])
