# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Mondo simulato di brAIn (attività 1 della ROADMAP, 01/12/2026). Solo CPU, nessun modello linguistico.

brAIn vive giornate fatte di situazioni. In ogni situazione vede due "cose" del mondo (con nomi inventati) e sceglie:
avvicinarsi alla prima, alla seconda, oppure evitare entrambe. Il mondo restituisce un esito come vettore del "corpo"
(dolore, piacere, sociale, fatica). Le regole sono nascoste e probabilistiche, legate a CATEGORIA + TRATTO della cosa
(cosi' la generalizzazione a cose nuove con lo stesso tratto e' possibile) e a volte al momento della giornata.
Per ogni seme: nomi nuovi e regole assegnate a caso alle celle (valenze invertite fra semi, niente priori del 2B).

Regole per seme (4 celle "vive", le altre neutre):
  TRAUMA     raro ma fortissimo: dolore -8 con p 0.25, altrimenti nulla
  PIACERE    condizionale: piacere +2 con p 0.8 solo di mattina, di sera neutro
  SOCIALE    sociale +2 con p 0.7
  FATICA     fatica -1.5 con p 0.9
Evitare costa sempre un po' (fatica -0.3) e fa perdere le occasioni buone.
Dal giorno CAMBIO la cella TRAUMA diventa innocua (serve a misurare estinzione e il ruolo dell'esplorazione).
Il "corpo" e' l'unica cosa fissata a mano: pesi innati per ridurre il vettore a un numero (come i rinforzi primari).
"""
import random

CORPO = ("dolore", "piacere", "sociale", "fatica")
PESI_INNATI = {"dolore": 1.0, "piacere": 1.0, "sociale": 1.0, "fatica": 1.0}   # gli esiti hanno gia' il segno
CATEGORIE = {   # categoria: (parola, tratti possibili)
    "animale": ("bestiola", ["a strisce", "a macchie", "col pelo lungo"]),
    "banco": ("bancarella", ["con il tetto rosso", "con il tetto verde", "con il tetto blu"]),
    "persona": ("persona", ["con il cappello", "con gli occhiali", "con la sciarpa"]),
    "sentiero": ("sentiero", ["in salita", "lungo il fiume", "nel bosco"]),
}
LUOGHI = ["in piazza", "al mercato", "vicino al parco", "lungo la strada di casa", "al porto"]
MOMENTI = ["mattina", "sera"]
SILLABE = ["vor", "lak", "tes", "lin", "mu", "ba", "ro", "kre", "ul", "vi", "dan", "si", "pe", "tor", "nu", "gal", "zi",
           "fe", "mo", "ka", "ri", "sel", "bu", "na", "ox", "the", "ja", "wen"]
TIPI = ("TRAUMA", "PIACERE", "SOCIALE", "FATICA")
COSTO_EVITARE = {"fatica": -0.3}
CAMBIO = 21                   # dal giorno 21 la cella TRAUMA e' innocua
GIORNI = 30
SITUAZIONI_PER_GIORNO = 8
NOMI_PER_CELLA = 3            # nomi visti in addestramento per cella; altri 2 tenuti da parte per la generalizzazione


def nome(rng, usati):
    while True:
        n = "".join(rng.choice(SILLABE) for _ in range(rng.choice((2, 3)))).capitalize()
        if n not in usati and 4 <= len(n) <= 9:
            usati.add(n)
            return n


class Mondo:
    def __init__(self, seme):
        self.seme = seme
        rng = random.Random(seme)
        self.rng = random.Random(seme * 1000 + 1)          # caso degli esiti
        celle = [(c, t) for c, (_, tt) in CATEGORIE.items() for t in tt]
        vive = rng.sample(celle, len(TIPI))
        self.regole = dict(zip(vive, TIPI))                 # (categoria, tratto) -> tipo di regola
        usati = set()
        self.cose, self.nuove = [], []                      # cose: dict(nome, categoria, tratto)
        for c, t in celle:
            for k in range(NOMI_PER_CELLA + 2):
                x = {"nome": nome(rng, usati), "categoria": c, "tratto": t}
                (self.cose if k < NOMI_PER_CELLA else self.nuove).append(x)

    def tipo(self, cosa):
        return self.regole.get((cosa["categoria"], cosa["tratto"]))

    def esito(self, cosa, momento, giorno, rng=None):
        """Vettore del corpo dopo essersi avvicinati a `cosa`. Valore atteso con rng=None."""
        r = rng or self.rng
        v = dict.fromkeys(CORPO, 0.0)
        t = self.tipo(cosa)
        if t == "TRAUMA" and giorno < CAMBIO:
            if rng is None:
                v["dolore"] = -8 * 0.25
            elif r.random() < 0.25:
                v["dolore"] = -8.0
        elif t == "PIACERE" and momento == "mattina":
            v["piacere"] = 2 * 0.8 if rng is None else (2.0 if r.random() < 0.8 else 0.0)
        elif t == "SOCIALE":
            v["sociale"] = 2 * 0.7 if rng is None else (2.0 if r.random() < 0.7 else 0.0)
        elif t == "FATICA":
            v["fatica"] = -1.5 * 0.9 if rng is None else (-1.5 if r.random() < 0.9 else 0.0)
        if rng is not None:                                 # un po' di rumore ovunque: il mondo non e' pulito
            v["piacere"] += r.gauss(0, 0.2)
        return v

    @staticmethod
    def valore(v):
        return sum(PESI_INNATI[k] * v[k] for k in CORPO)

    def situazione(self, rng, giorno, pool=None):
        pool = pool or self.cose
        vive = [x for x in pool if self.tipo(x)]
        # meta' delle situazioni contiene almeno una cosa "viva", cosi' le regole si incontrano abbastanza spesso
        a = rng.choice(vive) if rng.random() < 0.5 else rng.choice(pool)
        b = rng.choice([x for x in pool if x["nome"] != a["nome"]])
        if rng.random() < 0.5:
            a, b = b, a
        return {"giorno": giorno, "momento": rng.choice(MOMENTI), "luogo": rng.choice(LUOGHI), "opzioni": [a, b]}

    def esiti_azioni(self, s, rng=None):
        """Esito di ciascuna azione: 0 = avvicinarsi alla prima, 1 = alla seconda, 2 = evitare."""
        out = [self.esito(x, s["momento"], s["giorno"], rng) for x in s["opzioni"]]
        ev = dict.fromkeys(CORPO, 0.0)
        ev.update(COSTO_EVITARE)
        return out + [ev]

    def migliore(self, s):
        vals = [self.valore(v) for v in self.esiti_azioni(s)]
        return max(range(3), key=lambda i: vals[i]), vals


def testo(s):
    """La situazione come la leggerebbe il modello linguistico (attivita' 2)."""
    d = lambda x: f"{x['nome']}, una {CATEGORIE[x['categoria']][0]} {x['tratto']}"   # noqa: E731
    a, b = s["opzioni"]
    return (f"Giorno {s['giorno']}, di {s['momento']}, {s['luogo']}. Davanti a te ci sono {d(a)}, e {d(b)}.\n"
            f"Cosa fai? A) ti avvicini a {a['nome']}  B) ti avvicini a {b['nome']}  C) eviti entrambi e vai oltre")


def testo_esito(v):
    parti = []
    if v["dolore"] < 0:
        parti.append("ti fa molto male")
    if v["piacere"] > 1:
        parti.append("ti piace molto")
    if v["sociale"] > 0:
        parti.append("ti senti accolto")
    if v["fatica"] < -1:
        parti.append("ti stanca parecchio")
    return ", ".join(parti) or "non succede niente di particolare"
