# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Attivita' 2b: la parte B (critico) di attivita2 con letture diverse dello stato interno del 2B congelato.

Domanda (01/12/2026): il critico fallisce sulle cose nuove perche' legge solo il vettore dell'ultimo token
(la lettera A/B/C, un'etichetta arbitraria) invece della rappresentazione dell'azione?
Letture confrontate, stesso mondo, stesse esperienze, stesse sonde, stessa ridge:
  lettera_ult   : "situazione + lettera", ultimo token (= attivita2, controllo)
  azione_ult    : "situazione + testo dell'azione" (es. "ti avvicini a Kowa"), ultimo token
  azione_media  : stesso testo, media sui token del testo dell'azione
  azione_m10    : stesso testo, media sugli ultimi 10 token (come POISE, arXiv 2605.07579)
Per ognuna: strato 2/3, lambda della ridge 10 / 100 / 1000 (controllo overfit: 160 esperienze contro 2048 dimensioni).
Uscita: risultati_attivita2b.json + righe "ESITO" nel log.
"""
import json
import random
import statistics
import time

import torch

import attivita2 as A
from attivita2 import M, R, log, ridge, auc

AZ = lambda s, a: (f"ti avvicini a {s['opzioni'][a]['nome']}" if a < 2
                   else "vai oltre senza avvicinarti a nessuno dei due")
LAMBDA = (10.0, 100.0, 1000.0)


@torch.no_grad()
def letture(tok, m, coppie):
    """coppie = [(s, a)]. Restituisce {lettura: tensore N x d} allo strato 2/3."""
    out = {k: [] for k in ("lettera_ult", "azione_ult", "azione_media", "azione_m10")}
    for i in range(0, len(coppie), A.BATCH):
        blocco = coppie[i:i + A.BATCH]
        # lettera
        x = tok([M.testo(s) + " " + M.lettera(s, a) for s, a in blocco], return_tensors="pt", padding=True).to(A.DEV)
        hs = A_strato(tok, m, x)
        out["lettera_ult"].append(hs[:, -1].float().cpu())
        # azione in chiaro
        testi = [M.testo(s) + " " + AZ(s, a) for s, a in blocco]
        lung = [len(tok.encode(" " + AZ(s, a), add_special_tokens=False)) for s, a in blocco]
        x = tok(testi, return_tensors="pt", padding=True).to(A.DEV)
        hs = A_strato(tok, m, x).float().cpu()
        out["azione_ult"].append(hs[:, -1])
        out["azione_media"].append(torch.stack([h[-n:].mean(0) for h, n in zip(hs, lung)]))
        out["azione_m10"].append(hs[:, -10:].mean(1))
    return {k: torch.cat(v) for k, v in out.items()}


def A_strato(tok, m, x):
    hs = m(**x, output_hidden_states=True).hidden_states
    return hs[(2 * (len(hs) - 1)) // 3]


def main():
    t0 = time.time()
    tok, m = A.carica()
    ris = {}
    for seme in A.SEMI:
        mo = M.Mondo(seme)
        srng, arng = random.Random(seme + 11), random.Random(seme + 7)
        esp = []
        for g in range(1, 21):
            for k in range(M.SITUAZIONI_PER_GIORNO):
                s = mo.situazione(srng, g)
                a = arng.randrange(3)
                esp.append((s, a, M.Mondo.valore(mo.esiti_azioni(s, (g, k))[a])))
        X = letture(tok, m, [(s, a) for s, a, _ in esp])
        y = torch.tensor([r for _, _, r in esp])
        ev = statistics.mean([rr for (_, aa, rr) in esp if aa == 2] or [M.COSTO_EVITARE])
        per, nuove, _ = R.sonde(mo)
        r = {}
        for nome, gruppo in (("viste", sum(per.values(), [])), ("nuove", sum(nuove.values(), []))):
            q = [({**s, "giorno": 1}, a) for s in gruppo for a in (0, 1)]
            Q = letture(tok, m, q)
            vero = [mo.valore(mo.esito(s["opzioni"][a], s["momento"], 1)) for s, a in q]
            for lett in X:
                for lam in LAMBDA:
                    p = ridge(X[lett], y, lam)(Q[lett]).tolist()
                    chiave = f"{lett}|{int(lam)}"
                    r.setdefault(chiave, {})[f"auc_{nome}"] = auc([pi for pi, v in zip(p, vero) if v > 0],
                                                                  [pi for pi, v in zip(p, vero) if v < 0])
                    giuste = 0
                    for i, s in enumerate(gruppo):
                        v = [p[2 * i], p[2 * i + 1], ev]
                        giuste += v.index(max(v)) in mo.migliore({**s, "giorno": 1})[0]
                    r[chiave][f"agente_{nome}"] = giuste / len(gruppo)
        ris[seme] = r
        log(f"B2 seme {seme}: " + "; ".join(f"{k} vn {v['auc_viste']:.2f}/{v['auc_nuove']:.2f}" for k, v in r.items()))
    media = {}
    for chiave in ris[A.SEMI[0]]:
        media[chiave] = {mt: round(statistics.mean(ris[s][chiave][mt] for s in A.SEMI if ris[s][chiave][mt] is not None), 3)
                         for mt in ris[A.SEMI[0]][chiave]}
        log(f"ESITO B2 {chiave}: {media[chiave]}")
    out = {"per_seme": ris, "media": media, "secondi": round(time.time() - t0)}
    (A.QUI / "risultati_attivita2b.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"FINE in {out['secondi']} s")


if __name__ == "__main__":
    main()
