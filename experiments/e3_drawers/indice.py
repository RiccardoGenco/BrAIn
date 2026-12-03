# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Indice ippocampale: il buffer episodico usato come router dei rami.

Ogni episodio del buffer ha: testo (racconto), data, ramo in cui e' stato consolidato.
Per una domanda: ricerca ibrida (vettori-momento di Qwen + BM25), fusione per rango (RRF),
voto dei primi K episodi per ramo, margine. Router alternativo: centroide per ramo.
"""
import math
import re
from collections import Counter

import torch

import config as C
from comune import vettori

STOP = set("il lo la i gli le un una di a da in con su per tra fra e o ho hai ha che cosa mi ti si non "
           "del della dei delle al alla ai alle nel nella poi prima dopo fine alla quello quella "
           "momento cui tutto tua tuo".split())


def parole(t):
    return [w for w in re.findall(r"[a-zà-ù0-9]+", t.lower()) if w not in STOP and len(w) > 1]


MESI = "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre".split()


def trova_date(testo):
    return {f"{g} {m}" for g, m in re.findall(r"\b(\d{1,2})\s+(" + "|".join(MESI) + r")\b", testo.lower())}


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [Counter(parole(d)) for d in docs]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(w for d in self.docs for w in d)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def punteggi(self, q):
        qs = parole(q)
        out = []
        for d, L in zip(self.docs, self.len):
            s = 0.0
            for w in qs:
                if w in d:
                    f = d[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return out


class IndiceIppocampale:
    def __init__(self, tok, model, episodi, ramo_di):
        """episodi: lista di dict con 'racconto'; ramo_di: funzione episodio -> nome del ramo."""
        self.tok, self.model, self.ep = tok, model, episodi
        self.rami = [ramo_di(e) for e in episodi]
        testi = [e["racconto"] for e in episodi]
        self.V = vettori(tok, model, testi)
        self.bm25 = BM25(testi)

    def candidati_tempo(self, domanda):
        """Chiave temporale: se la domanda nomina una data presente nel buffer, si cerca solo li'
        (filtro sui metadati, come in un database vettoriale). Altrimenti tutti gli episodi."""
        dq = trova_date(domanda)
        idx = [i for i, e in enumerate(self.ep) if e["data"] in dq]
        return idx or list(range(len(self.ep)))

    def cerca(self, domanda, usa_tempo=C.FILTRO_TEMPO):
        """Ritorna lista di (indice_episodio, punteggio RRF, coseno) ordinata."""
        cand = set(self.candidati_tempo(domanda)) if usa_tempo else None
        q = vettori(self.tok, self.model, [domanda])[0]
        cos = (self.V @ q).tolist()
        bm = self.bm25.punteggi(domanda)
        if cand is not None:
            cos = [c if i in cand else -9.0 for i, c in enumerate(cos)]
            bm = [b if i in cand else -9.0 for i, b in enumerate(bm)]
        r_cos = {i: r for r, i in enumerate(sorted(range(len(cos)), key=lambda i: -cos[i]))}
        r_bm = {i: r for r, i in enumerate(sorted(range(len(bm)), key=lambda i: -bm[i]))}
        rrf = {i: 1 / (60 + r_cos[i]) + 1 / (60 + r_bm[i]) for i in range(len(cos)) if cand is None or i in cand}
        return sorted(((i, rrf[i], cos[i]) for i in rrf), key=lambda x: -x[1])

    def instrada(self, domanda, k=C.TOP_K_VOTO, usa_tempo=C.FILTRO_TEMPO):
        top = self.cerca(domanda, usa_tempo)[:k]
        voti = Counter(self.rami[i] for i, _, _ in top)
        (r1, v1), *resto = voti.most_common()
        v2 = resto[0][1] if resto else 0
        return {"ramo": r1, "secondo": resto[0][0] if resto else None, "margine": (v1 - v2) / k,
                "top_episodio": top[0][0], "coseno_max": max(c for _, _, c in top)}


class RouterCentroide:
    """Alternativa M2c: un centroide per ramo = media dei vettori delle domande del sonno di quel ramo."""

    def __init__(self, tok, model, domande_per_ramo):
        self.tok, self.model = tok, model
        self.nomi = list(domande_per_ramo)
        self.C = torch.nn.functional.normalize(
            torch.stack([vettori(tok, model, qs).mean(0) for qs in domande_per_ramo.values()]), dim=-1)

    def instrada(self, domanda):
        s = (self.C @ vettori(self.tok, self.model, [domanda])[0]).tolist()
        o = sorted(range(len(s)), key=lambda i: -s[i])
        return {"ramo": self.nomi[o[0]], "secondo": self.nomi[o[1]], "margine": s[o[0]] - s[o[1]]}


def kmeans(V, k, iterazioni=50, seme=C.SEME):
    """K-means coseno su vettori normalizzati (raggruppamento automatico dei rami)."""
    g = torch.Generator().manual_seed(seme)
    cen = V[torch.randperm(len(V), generator=g)[:k]].clone()
    for _ in range(iterazioni):
        lab = (V @ cen.T).argmax(1)
        for j in range(k):
            if (lab == j).any():
                cen[j] = torch.nn.functional.normalize(V[lab == j].mean(0), dim=-1)
    return lab.tolist()


def purezza(etichette, vere):
    tot = 0
    for c in set(etichette):
        membri = [v for e, v in zip(etichette, vere) if e == c]
        tot += Counter(membri).most_common(1)[0][1]
    return tot / len(vere)


def assegna_online(V, ordine, soglia, min_nuovo=2):
    """Formazione dei rami 'come il cervello' (schemi + novita'), in ordine di tempo.
    Un episodio simile a uno schema esistente (coseno >= soglia) entra in quel ramo (consolidamento rapido,
    Tse et al. 2007). Se e' nuovo va nel 'vivaio'; quando nel vivaio ci sono >= min_nuovo episodi coerenti
    tra loro, nasce un ramo nuovo (separazione dei pattern). Ritorna etichette (-1 = ancora nel vivaio)."""
    lab = [-1] * len(V)
    cen, vivaio = [], []
    for i in ordine:
        v = V[i]
        if cen:
            s = torch.stack(cen) @ v
            j = int(s.argmax())
            if s[j] >= soglia:
                lab[i] = j
                membri = [k for k in range(len(V)) if lab[k] == j]
                cen[j] = torch.nn.functional.normalize(V[membri].mean(0), dim=-1)
                continue
        vivaio.append(i)
        coerenti = [k for k in vivaio if float(V[k] @ v) >= soglia]
        if len(coerenti) >= min_nuovo:
            for k in coerenti:
                lab[k] = len(cen)
                vivaio.remove(k)
            cen.append(torch.nn.functional.normalize(V[coerenti].mean(0), dim=-1))
    return lab
