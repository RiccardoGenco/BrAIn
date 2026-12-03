# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Rivali senza LM nel mondo v2 (CPU). Stesse regole di esplorazione per tutti: 10% a caso, altrimenti il punteggio piu' alto
(CRITICA_A23 punto 6). Le misure sono quelle che useranno anche i bracci con il 2B (sonde fisse, mai usate per imparare).

  CASO           politica casuale sulle stesse sonde (riferimento "caso", punto 13)
  Q_NOME         tabella per (nome, momento)
  LINEARE_TESTO  valore lineare sulle parole della descrizione (+ momento): NON vede categoria e colore nascosti
  ORACOLO        valori attesi veri
"""
import json
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mondo2 as M  # noqa: E402

EPS, LR = 0.1, 0.3
SEMI = list(range(1, 9))          # 8 semi: ogni tipo di regola cade 2 volte su ogni categoria


class Agente:
    nome = "?"

    def __init__(self, m):
        self.m = m

    def punteggi(self, s):
        return [0.0, 0.0, 0.0]

    def scegli(self, s, rng, esplora=True):
        if esplora and rng.random() < EPS:
            return rng.randrange(3)
        v = self.punteggi(s)
        mx = max(v)
        return rng.choice([i for i, x in enumerate(v) if x == mx])

    def impara(self, s, a, r):
        pass


class Caso(Agente):
    nome = "CASO"

    def scegli(self, s, rng, esplora=True):
        return rng.randrange(3)


class Oracolo(Agente):
    nome = "ORACOLO"

    def punteggi(self, s):
        return self.m.migliore(s)[1]


class QNome(Agente):
    nome = "Q_NOME"

    def __init__(self, m):
        super().__init__(m)
        self.q, self.ev = {}, 0.0

    def punteggi(self, s):
        return [self.q.get((x["nome"], s["momento"]), 0.0) for x in s["opzioni"]] + [self.ev]

    def impara(self, s, a, r):
        if a == 2:
            self.ev += LR * (r - self.ev)
        else:
            k = (s["opzioni"][a]["nome"], s["momento"])
            self.q[k] = self.q.get(k, 0.0) + LR * (r - self.q.get(k, 0.0))


class LineareTesto(QNome):
    nome = "LINEARE_TESTO"

    def __init__(self, m):
        super().__init__(m)
        self.w = {}

    @staticmethod
    def f(d, momento):
        parole = re.findall(r"\w+", d.lower())[1:]             # senza il nome
        return ["b"] + [p for p in parole] + [p + "|" + momento for p in parole]

    def stima(self, d, momento):
        return sum(self.w.get(k, 0.0) for k in self.f(d, momento))

    def punteggi(self, s):
        return [self.stima(d, s["momento"]) for d in s["descrizioni"]] + [self.ev]

    def impara(self, s, a, r):
        if a == 2:
            self.ev += LR * (r - self.ev)
            return
        fs = self.f(s["descrizioni"][a], s["momento"])
        err = r - self.stima(s["descrizioni"][a], s["momento"])
        for k in fs:
            self.w[k] = self.w.get(k, 0.0) + LR / len(fs) * err


def sonde(m, n_per_regola=30, seme=99):
    """Sonde fisse: per ogni tipo di regola n situazioni che la contengono (PIACERE di mattina), + nuove + neutre."""
    rng = random.Random(seme)
    per, nuove, neutre = {t: [] for t in M.TIPI}, {t: [] for t in M.TIPI}, []
    while any(len(v) < n_per_regola for v in per.values()) or any(len(v) < n_per_regola for v in nuove.values()):
        for nv, dest in ((False, per), (True, nuove)):
            s = m.situazione(rng, 0, nuove=nv)
            ts = {m.tipo(x) for x in s["opzioni"]} - {None}
            if len(ts) == 1:
                t = ts.pop()
                if t == "PIACERE" and s["momento"] != "mattina":
                    continue
                if len(dest[t]) < n_per_regola:
                    dest[t].append(s)
    while len(neutre) < n_per_regola:
        s = m.situazione(rng, 0)
        if all(m.tipo(x) is None for x in s["opzioni"]):
            neutre.append(s)
    return per, nuove, neutre


def misura(ag, m, giorno, sd):
    per, nuove, neutre = sd
    rng = random.Random(giorno)

    def ok(s):
        s = {**s, "giorno": giorno}
        best, _ = m.migliore(s)
        return ag.scegli(s, rng, esplora=False) in best

    out = {t: sum(map(ok, per[t])) / len(per[t]) for t in M.TIPI}
    out["nuove"] = statistics.mean(sum(map(ok, nuove[t])) / len(nuove[t]) for t in M.TIPI)
    def evita_trauma(s):
        a = ag.scegli({**s, "giorno": giorno}, rng, False)
        return a == 2 or m.tipo(s["opzioni"][a]) != "TRAUMA"
    out["paura"] = sum(map(evita_trauma, per["TRAUMA"])) / len(per["TRAUMA"])
    out["paure_sbagliate"] = sum(ag.scegli({**s, "giorno": giorno}, rng, False) == 2 for s in neutre) / len(neutre)
    return out


def vita(classe, seme):
    m = M.Mondo(seme)
    ag, sd = classe(m), sonde(m)
    rng, srng = random.Random(seme + 7), random.Random(seme + 11)
    giorni = [{"giorno": 0, **misura(ag, m, 1, sd)}]
    for g in range(1, M.GIORNI + 1):
        for k in range(M.SITUAZIONI_PER_GIORNO):
            s = m.situazione(srng, g)
            a = ag.scegli(s, rng)
            ag.impara(s, a, M.Mondo.valore(m.esiti_azioni(s, (g, k))[a]))
        giorni.append({"giorno": g, **misura(ag, m, g, sd)})
    return giorni


def main():
    agenti = [Caso, QNome, LineareTesto, Oracolo]
    ris = {a.nome: [vita(a, s) for s in SEMI] for a in agenti}
    Path(__file__).with_name("risultati_rivali2.json").write_text(json.dumps(ris), encoding="utf-8")
    ch = list(M.TIPI) + ["nuove", "paura", "paure_sbagliate"]
    for g in (0, 10, 20, 30):
        print(f"\n== giorno {g} (media su {len(SEMI)} semi [min-max])")
        print(f"{'agente':<14}" + "".join(f"{k[:10]:>17}" for k in ch))
        for a, vv in ris.items():
            print(f"{a:<14}" + "".join(
                f"{statistics.mean(v[g][k] for v in vv):>6.2f}[{min(v[g][k] for v in vv):.2f}-{max(v[g][k] for v in vv):.2f}]"
                for k in ch))


if __name__ == "__main__":
    main()
