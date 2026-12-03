# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Porta della fonte (revisione di progetto, ESITO_creativo.md, 30/11/2026). Quasi gratis: usa gli inizi del richiamo
(64 token, greedy) gia' salvati da affinita.py.

FONTE      = somiglianza (Qwen3-Embedding) fra l'inizio del richiamo e il testo dell'episodio del cassetto montato
FONTE_MAX  = somiglianza massima fra l'inizio del richiamo e TUTTI i 291 episodi; FONTE_MARG = margine primo-secondo
ZINDICE    = soglia per episodio (line-up sequenziale): somiglianza domanda-episodio del cassetto, in z-score rispetto
             alle somiglianze tra quell'episodio e le domande vere degli ALTRI episodi (negativi gratuiti)
LESSICO    = controllo banale gia' calcolato da affinita.py
Gruppi: VERI, VUOTI, VICINI, SBAGLIATI (stessi di affinita.py). AUC con intervallo bootstrap (1000 ricampionamenti).
"""
import json
import random
import sys
from pathlib import Path

import torch

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent))
sys.path.insert(0, str(QUI))
import importanza as IM                      # noqa: E402
from importanza import C, CP, log            # noqa: E402
import indice_senza_data as ISD              # noqa: E402

GRUPPI = ("VERI", "VUOTI", "VICINI", "SBAGLIATI")


def auc(p, n):
    return sum((a > b) + 0.5 * (a == b) for a in p for b in n) / max(1, len(p) * len(n))


def ic(p, n, B=1000):
    rng = random.Random(0)
    xs = sorted(auc([rng.choice(p) for _ in p], [rng.choice(n) for _ in n]) for _ in range(B))
    return xs[25], xs[975]


def main():
    CP.imposta_log("porta_fonte", C.DIR_LOG)
    G = IM.carica_diario()
    P = [e for g in sorted(G) for e in G[g]["episodi"]]
    ids = [e["id"] for e in P]
    R = json.loads((QUI / "risultati_affinita.json").read_text(encoding="utf-8"))
    voci = R["voci"]
    emb = ISD.embedder()
    E = emb([e["testo"] for e in P])
    Ein = emb([v["inizio"] for v in voci])
    Eq = emb([v["q"] for v in voci], query=True)
    # domande vere di tutti i giorni, per il nullo per episodio
    D = ISD.DOMANDE
    vere = [(i, q) for g in ("g8", "g9", "g10") for i, q in D[g]["vere"]]
    Ev = emb([q for _, q in vere], query=True)
    for k, v in enumerate(voci):
        j = ids.index(v["c"])
        s = (E @ Ein[k]).tolist()
        v["FONTE"] = s[j]
        srt = sorted(s, reverse=True)
        v["FONTE_MAX"], v["FONTE_MARG"] = srt[0], srt[0] - srt[1]
        v["FONTE_RANGO"] = sorted(range(len(s)), key=lambda x: -s[x]).index(j) + 1
        nullo = [float(Ev[t] @ E[j]) for t, (i, _) in enumerate(vere) if i != v["c"]]
        mu = sum(nullo) / len(nullo)
        sd = (sum((x - mu) ** 2 for x in nullo) / len(nullo)) ** 0.5
        v["ZINDICE"] = (float(Eq[k] @ E[j]) - mu) / sd
    ris = {}
    for s in ("FONTE", "FONTE_MAX", "FONTE_MARG", "ZINDICE", "LESSICO"):
        x = {gr: [v[s] for v in voci if v["gruppo"] == gr] for gr in GRUPPI}
        r = {}
        for neg in ("VUOTI", "VICINI", "SBAGLIATI"):
            r[f"veri_{neg.lower()}"] = auc(x["VERI"], x[neg])
        mai = x["VUOTI"] + x["VICINI"]
        r["veri_mai"] = auc(x["VERI"], mai)
        r["ic_veri_mai"] = ic(x["VERI"], mai)
        ris[s] = r
        log(f"{s:10s} AUC veri/vuoti {r['veri_vuoti']:.2f}, veri/vicini {r['veri_vicini']:.2f}, "
            f"veri/sbagliati {r['veri_sbagliati']:.2f}, veri/tutti i mai {r['veri_mai']:.2f} "
            f"[{r['ic_veri_mai'][0]:.2f}-{r['ic_veri_mai'][1]:.2f}]")
    for gr in GRUPPI:
        rg = [v["FONTE_RANGO"] for v in voci if v["gruppo"] == gr]
        log(f"{gr}: l'inizio del richiamo cade sull'episodio del cassetto al primo posto {sum(x == 1 for x in rg)}/{len(rg)}")
    ris["voci"] = voci
    (QUI / "risultati_porta_fonte.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
