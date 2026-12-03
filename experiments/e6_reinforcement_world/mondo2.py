# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Mondo v2 (attivita' 2-3, corretto secondo CRITICA_A23.md). Solo CPU, nessun modello linguistico.

Differenze dal mondo v1:
- Le cose sono descritte con parafrasi libere: categoria (3 parafrasi di giorno + 1 tenuta da parte) e colore (3 + 1).
  Le sonde di generalizzazione usano nomi nuovi E parafrasi mai viste di giorno. Dettagli irrilevanti senza colori
  (dimensione, suono) aggiunti a caso.
- Le tre azioni (avvicinarsi alla prima, alla seconda, evitare) sono in ordine casuale: la lettera non rivela l'azione.
- Regole su (categoria, colore). Il tipo di regola ruota sulle categorie col seme (quadrato latino): ogni tipo cade su
  ogni categoria lo stesso numero di volte su 4 semi, cosi' i priori del modello ("gli animali mordono") aiutano e
  danneggiano in modo bilanciato. Il colore vivo e' scelto a caso per seme.
- Esiti in testo come sensazioni del corpo, senza giudizi; anche il costo di evitare compare nel testo.
- Numeri casuali davvero comuni: un generatore per (seme, giorno, situazione, opzione), indipendente dalle scelte.
- Nomi inventati con almeno una lettera fra k, j, w, x, y (non sono parole italiane).
"""
import hashlib
import random

CORPO = ("dolore", "piacere", "sociale", "fatica")
TIPI = ("TRAUMA", "PIACERE", "SOCIALE", "FATICA")
CATEGORIE = {   # categoria: (parafrasi di giorno, parafrasi tenuta da parte)
    "animale": (["un animale", "una bestiola", "una creatura"], "un essere a quattro zampe"),
    "banco": (["una bancarella", "un banchetto", "un chiosco"], "una piccola rivendita"),
    "persona": (["una persona", "un tipo", "qualcuno"], "un individuo"),
    "sentiero": (["un sentiero", "un viottolo", "una stradina"], "un passaggio fra le case"),
}
COLORI = {      # forme invariabili: niente accordo di genere che riveli la categoria
    "rosso": (["di colore rosso", "color fuoco", "color ciliegia"], "color vermiglio"),
    "verde": (["di colore verde", "color erba", "color smeraldo"], "color salvia"),
    "blu": (["di colore blu", "color mare", "color notte"], "color indaco"),
}
DETTAGLI = ["di piccole dimensioni", "di grandi dimensioni", "in silenzio", "che fa un leggero rumore",
            "a qualche passo da te", "proprio accanto a te"]
LUOGHI = ["in piazza", "al mercato", "vicino al parco", "lungo la strada di casa", "al porto"]
MOMENTI = ["mattina", "sera"]
SILLABE = ["vok", "lak", "tes", "lin", "mu", "ba", "ro", "kre", "ul", "vi", "dan", "si", "pe", "tor", "nu", "gal", "zi",
           "fe", "mo", "ka", "ri", "sel", "bu", "na", "ox", "the", "ja", "wen", "yl", "jo"]
COSTO_EVITARE = -0.3
CAMBIO = 21
GIORNI = 30
SITUAZIONI_PER_GIORNO = 8
NOMI_PER_CELLA = 3
NOMI_NUOVI_PER_CELLA = 2


def _h(*xs):
    return int(hashlib.sha256("|".join(map(str, xs)).encode()).hexdigest()[:12], 16)


def nome(rng, usati):
    while True:
        n = "".join(rng.choice(SILLABE) for _ in range(rng.choice((2, 3)))).capitalize()
        if n not in usati and 4 <= len(n) <= 9 and any(c in n.lower() for c in "kjwxy"):
            usati.add(n)
            return n


class Mondo:
    def __init__(self, seme):
        self.seme = seme
        rng = random.Random(_h("mondo", seme))
        cats = list(CATEGORIE)
        k = seme % len(TIPI)                                   # quadrato latino tipo -> categoria
        colori = list(COLORI)
        self.regole = {}
        for i, t in enumerate(TIPI):
            self.regole[(cats[(i + k) % len(cats)], rng.choice(colori))] = t
        usati = set()
        self.cose, self.nuove = [], []
        for c in CATEGORIE:
            for col in COLORI:
                for j in range(NOMI_PER_CELLA + NOMI_NUOVI_PER_CELLA):
                    x = {"nome": nome(rng, usati), "categoria": c, "colore": col}
                    (self.cose if j < NOMI_PER_CELLA else self.nuove).append(x)

    def tipo(self, x):
        return self.regole.get((x["categoria"], x["colore"]))

    def esito(self, x, momento, giorno, r=None):
        """Vettore del corpo avvicinandosi a x. r=None: valore atteso."""
        v = dict.fromkeys(CORPO, 0.0)
        t = self.tipo(x)
        p = lambda q: q if r is None else float(r.random() < q)   # noqa: E731
        if t == "TRAUMA" and giorno < CAMBIO:
            v["dolore"] = -8 * p(0.25)
        elif t == "PIACERE" and momento == "mattina":
            v["piacere"] = 2 * p(0.8)
        elif t == "SOCIALE":
            v["sociale"] = 2 * p(0.7)
        elif t == "FATICA":
            v["fatica"] = -1.5 * p(0.9)
        return v

    @staticmethod
    def valore(v):
        return sum(v.values())

    def situazione(self, rng, giorno, nuove=False):
        pool = self.nuove if nuove else self.cose
        vive = [x for x in pool if self.tipo(x)]
        a = rng.choice(vive) if rng.random() < 0.5 else rng.choice(pool)
        b = rng.choice([x for x in pool if x["nome"] != a["nome"]])
        ops = [a, b]
        rng.shuffle(ops)
        ordine = [0, 1, 2]
        rng.shuffle(ordine)                                    # posizione di (prima cosa, seconda cosa, evitare)
        desc = []
        for x in ops:
            cp, ch = CATEGORIE[x["categoria"]]
            kp, kh = COLORI[x["colore"]]
            cat = ch if nuove else rng.choice(cp)
            col = kh if nuove else rng.choice(kp)
            desc.append(f"{x['nome']}, {cat} {col}, {rng.choice(DETTAGLI)}")
        return {"giorno": giorno, "momento": rng.choice(MOMENTI), "luogo": rng.choice(LUOGHI), "opzioni": ops,
                "descrizioni": desc, "ordine": ordine, "nuove": nuove}

    def esiti_azioni(self, s, idx=None):
        """Esiti per azione (0 prima cosa, 1 seconda, 2 evitare). idx=(giorno, k) usa numeri casuali comuni."""
        out = []
        for j, x in enumerate(s["opzioni"]):
            r = None if idx is None else random.Random(_h("esito", self.seme, *idx, x["nome"]))
            out.append(self.esito(x, s["momento"], s["giorno"], r))
        ev = dict.fromkeys(CORPO, 0.0)
        ev["fatica"] = COSTO_EVITARE
        return out + [ev]

    def migliore(self, s):
        vals = [self.valore(v) for v in self.esiti_azioni(s)]
        m = max(vals)
        return [i for i, v in enumerate(vals) if v >= m - 1e-9], vals


def testo(s):
    """Prompt neutro: solo la situazione e le azioni, in ordine casuale. Nessuna istruzione."""
    az = [f"ti avvicini a {s['opzioni'][0]['nome']}", f"ti avvicini a {s['opzioni'][1]['nome']}",
          "vai oltre senza avvicinarti a nessuno dei due"]
    righe = [f"{'ABC'[pos]}) {az[a]}" for pos, a in enumerate(s["ordine"])]
    return (f"Giorno {s['giorno']}, di {s['momento']}, {s['luogo']}. Davanti a te ci sono {s['descrizioni'][0]} "
            f"e {s['descrizioni'][1]}.\nCosa fai?\n" + "\n".join(righe) + "\nRisposta:")


def lettera(s, azione):
    return "ABC"[s["ordine"].index(azione)]


def testo_esito(v):
    """Sensazioni del corpo, senza giudizi."""
    p = []
    if v["dolore"] < 0:
        p.append("senti un dolore forte")
    if v["piacere"] > 0:
        p.append("senti un calore piacevole")
    if v["sociale"] > 0:
        p.append("qualcuno ti sorride e parla a lungo con te")
    if v["fatica"] <= -1:
        p.append("ti stanchi molto")
    elif v["fatica"] < 0:
        p.append("ti stanchi un po'")
    return ", ".join(p) or "non senti niente di particolare"


def controlli(semi=range(1, 6)):
    """Controlli automatici contro suggerimenti e scorciatoie (CRITICA_A23 punti 1-5, 7)."""
    import collections
    rot = collections.Counter()
    for seme in semi:
        m = Mondo(seme)
        for (c, col), t in m.regole.items():
            rot[(c, t)] += 1
        rng = random.Random(seme)
        pos = collections.Counter()
        for g in range(1, 31):
            for k in range(50):
                s = m.situazione(rng, g)
                pos[lettera(s, 2)] += 1
                tx = testo(s).lower()
                for w in ("pericol", "buon", "cattiv", "attenzione", "rischi", "evita"):
                    assert w not in tx, f"parola-suggerimento nel prompt: {w}"
                n = m.situazione(rng, g, nuove=True)
                for x, d in zip(n["opzioni"], n["descrizioni"]):
                    assert CATEGORIE[x["categoria"]][1] in d and COLORI[x["colore"]][1] in d
                    assert not any(p in d for p in CATEGORIE[x["categoria"]][0])
        assert max(pos.values()) - min(pos.values()) < 0.15 * sum(pos.values()) / 3, f"posizione di evitare sbilanciata {pos}"
        # numeri casuali comuni: lo stesso esito non dipende dall'ordine in cui si chiede
        s = m.situazione(random.Random(5), 3)
        assert m.esiti_azioni(s, (3, 0)) == m.esiti_azioni(s, (3, 0))
    nomi = [x["nome"].lower() for x in Mondo(1).cose]
    assert all(any(c in n for c in "kjwxy") for n in nomi)
    return dict(rot)


if __name__ == "__main__":
    print("rotazione (categoria, tipo) sui semi:", controlli())
    m = Mondo(1)
    s = m.situazione(random.Random(1), 2)
    print(m.regole)
    print(testo(s))
    print("esiti:", [testo_esito(v) for v in m.esiti_azioni(s, (2, 0))])
    print(testo(m.situazione(random.Random(2), 2, nuove=True)))
