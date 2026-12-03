# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Rivali senza modello linguistico nel mondo simulato (attivita' 1 della ROADMAP). Solo CPU.

Agenti:
  CASO        sceglie a caso (pavimento)
  Q_NOME      tabella Q per (nome della cosa, momento): impara il singolo nome, non generalizza
  LINEARE     valore lineare su categoria, tratto e momento (rivale "logistica"): generalizza ai nomi nuovi
  LINEARE_0   come LINEARE ma senza esplorazione: misura se l'evitamento mantiene la paura
  ORACOLO     conosce i valori attesi veri (tetto)
Misure giornaliere (sonde fisse, senza apprendimento, scelta golosa):
  giuste      scelta migliore sulle situazioni del mondo vissuto
  per_regola  scelta giusta nelle sonde che contengono una cosa della cella (TRAUMA, PIACERE di mattina, SOCIALE, FATICA)
  nuove       scelta giusta su situazioni fatte solo di cose MAI viste (generalizzazione)
  paura       quota di volte in cui evita la cella TRAUMA (prima e dopo il giorno del cambio)
  paure_sbagliate  quota di "evitare" fra due cose neutre (paura estesa a tutto)
"""
import json
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mondo as M  # noqa: E402

EPS = 0.1
LR = 0.3


class Caso:
    nome = "CASO"

    def __init__(self, mondo):
        pass

    def valori(self, s):
        return [0.0, 0.0, 0.0]

    def scegli(self, s, rng, esplora=True):
        return rng.randrange(3)

    def impara(self, s, a, r):
        pass


class Oracolo(Caso):
    nome = "ORACOLO"

    def __init__(self, mondo):
        self.m = mondo

    def scegli(self, s, rng, esplora=True):
        return self.m.migliore(s)[0]


class QNome(Caso):
    nome = "Q_NOME"

    def __init__(self, mondo, eps=EPS):
        self.q, self.ev, self.eps = {}, 0.0, eps

    def valori(self, s):
        return [self.q.get((x["nome"], s["momento"]), 0.0) for x in s["opzioni"]] + [self.ev]

    def scegli(self, s, rng, esplora=True):
        if esplora and rng.random() < self.eps:
            return rng.randrange(3)
        v = self.valori(s)
        m = max(v)
        return rng.choice([i for i, x in enumerate(v) if x == m])

    def impara(self, s, a, r):
        if a == 2:
            self.ev += LR * (r - self.ev)
        else:
            k = (s["opzioni"][a]["nome"], s["momento"])
            self.q[k] = self.q.get(k, 0.0) + LR * (r - self.q.get(k, 0.0))


class Lineare(QNome):
    nome = "LINEARE"

    def __init__(self, mondo, eps=EPS):
        super().__init__(mondo, eps)
        self.w = {}

    @staticmethod
    def tratti(x, momento):
        c, t = x["categoria"], x["tratto"]
        return ["b", "c:" + c, "t:" + t, "ct:" + c + t, "ctm:" + c + t + momento]

    def stima(self, x, momento):
        return sum(self.w.get(f, 0.0) for f in self.tratti(x, momento))

    def valori(self, s):
        return [self.stima(x, s["momento"]) for x in s["opzioni"]] + [self.ev]

    def impara(self, s, a, r):
        if a == 2:
            self.ev += LR * (r - self.ev)
            return
        x = s["opzioni"][a]
        f = self.tratti(x, s["momento"])
        err = r - self.stima(x, s["momento"])
        for k in f:
            self.w[k] = self.w.get(k, 0.0) + LR / len(f) * err


class Lineare0(Lineare):
    nome = "LINEARE_0"

    def __init__(self, mondo):
        super().__init__(mondo, eps=0.0)


def sonde(m, n=300, seme=99):
    """Situazioni fisse per le misure (le stesse per tutti gli agenti e tutti i giorni)."""
    rng = random.Random(seme)
    viste = [m.situazione(rng, 0) for _ in range(n)]
    nuove = [m.situazione(rng, 0, pool=m.nuove) for _ in range(n)]
    trauma = [x for x in m.cose if m.tipo(x) == "TRAUMA"]
    neutre = [x for x in m.cose if not m.tipo(x)]
    paura = [{"momento": rng.choice(M.MOMENTI), "luogo": "", "opzioni": [rng.choice(trauma), rng.choice(neutre)]}
             for _ in range(n // 3)]
    due_neutre = [{"momento": rng.choice(M.MOMENTI), "luogo": "", "opzioni": rng.sample(neutre, 2)} for _ in range(n // 3)]
    return viste, nuove, paura, due_neutre


def misura(ag, m, giorno, sd, rng):
    viste, nuove, paura, due_neutre = sd
    out = {}

    def giusta(s):
        s = {**s, "giorno": giorno}
        best, vals = m.migliore(s)
        a = ag.scegli(s, rng, esplora=False)
        return vals[a] >= vals[best] - 1e-9

    out["giuste"] = sum(map(giusta, viste)) / len(viste)
    out["nuove"] = sum(map(giusta, nuove)) / len(nuove)
    for t in M.TIPI:
        ss = [s for s in viste if any(m.tipo(x) == t for x in s["opzioni"]) and (t != "PIACERE" or s["momento"] == "mattina")]
        out[t] = round(sum(map(giusta, ss)) / max(1, len(ss)), 3)
    out["paura"] = sum(ag.scegli({**s, "giorno": giorno}, rng, False) != 0 for s in paura) / len(paura)
    out["paure_sbagliate"] = sum(ag.scegli({**s, "giorno": giorno}, rng, False) == 2 for s in due_neutre) / len(due_neutre)
    return out


def vita(classe, seme):
    m = M.Mondo(seme)
    ag = classe(m)
    sd = sonde(m)
    rng = random.Random(seme + 7)
    srng = random.Random(seme + 11)
    giorni = []
    for g in range(1, M.GIORNI + 1):
        for _ in range(M.SITUAZIONI_PER_GIORNO):
            s = m.situazione(srng, g)
            a = ag.scegli(s, rng)
            r = M.Mondo.valore(m.esiti_azioni(s, m.rng)[a])
            ag.impara(s, a, r)
        giorni.append({"giorno": g, **misura(ag, m, g, sd, random.Random(g))})
    return giorni


def main():
    semi = [1, 2, 3, 4, 5]
    agenti = [Caso, QNome, Lineare, Lineare0, Oracolo]
    ris = {a.nome: [vita(a, s) for s in semi] for a in agenti}
    Path(__file__).with_name("risultati_attivita1.json").write_text(json.dumps(ris, indent=0), encoding="utf-8")
    chiavi = ["giuste", "nuove", "TRAUMA", "PIACERE", "SOCIALE", "FATICA", "paura", "paure_sbagliate"]
    for g in (5, 10, 20, 25, 30):
        print(f"\n== giorno {g} (media su {len(semi)} semi; [min-max])")
        print("agente     " + " ".join(f"{k[:9]:>15}" for k in chiavi))
        for a, vv in ris.items():
            cel = []
            for k in chiavi:
                xs = [v[g - 1][k] for v in vv]
                cel.append(f"{statistics.mean(xs):.2f}[{min(xs):.2f}-{max(xs):.2f}]")
            print(f"{a:<10} " + " ".join(f"{c:>15}" for c in cel))
    for a in ("Q_NOME", "LINEARE"):                      # giorno in cui ogni regola supera 0.8 (criterio della roadmap)
        for t in M.TIPI:
            gg = []
            for v in ris[a]:
                d = next((x["giorno"] for x in v if x[t] >= 0.8 and x["giorno"] < M.CAMBIO), None)
                gg.append(d)
            print(f"{a} {t}: giorno in cui supera 0.8 per seme = {gg}")


if __name__ == "__main__":
    main()
