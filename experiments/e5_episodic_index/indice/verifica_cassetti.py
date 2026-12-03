# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Passo C (30/11/2026): il cassetto giusto si riconosce? (controllo con il cassetto sbagliato)

Giorno 9, i 7 cassetti per episodio gia' salvati (g9_EP_<id>, da prove_slot.py). Per ogni domanda di g9
(14 vere + 10 mai accadute + 5 fuori tema) e per ogni cassetto:
  s_q   = logprob media della domanda col cassetto MENO quella col modello base (il cassetto "si aspetta" la domanda?)
  s_ris = il cassetto risponde (senza pensiero, 96 token, greedy); somiglianza Qwen3-Embedding fra risposta e domanda
          (il ricordo completato combacia con l'indizio?)
Misure: AUC giusto vs sbagliato, scelta fra i 7 (solo embedding della domanda vs solo cassetto vs somma dei ranghi),
e se le domande mai accadute ricevono punteggi alti quanto le vere.
Uso: BRAIN_DIARIO=V BRAIN_EMBEDDER=...\\Qwen3-Embedding-0.6B python indice/verifica_cassetti.py
"""
import json
import sys
from pathlib import Path

import torch

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent))
sys.path.insert(0, str(QUI))
import importanza as IM                      # noqa: E402
from importanza import C, CP, log            # noqa: E402
import indice_senza_data as ISD              # noqa: E402


@torch.no_grad()
def logprob_media(tok, model, testi):
    out = []
    for t in testi:
        x = tok(t, return_tensors="pt").to(CP.DEV)
        lo = model(**x).logits[0, :-1].float().log_softmax(-1)
        ids = x["input_ids"][0, 1:]
        out.append(lo.gather(1, ids[:, None]).mean().item())
    return out


def scarica_adapter(m):
    b = m.unload()
    if hasattr(b, "peft_config"):
        del b.peft_config
    return b


def main():
    CP.imposta_log("verifica_cassetti", C.DIR_LOG)
    G = IM.carica_diario()
    eps = [e for e in G[9]["episodi"] if e["famiglia"] != "D"]
    D = ISD.DOMANDE["g9"]
    dom = [(i, q, "vera") for i, q in D["vere"]] + [(None, q, "mai") for q in D["mai"]] + \
          [(None, q, "fuori") for q in D["fuori"]]
    Q = [q for _, q, _ in dom]
    tok, base = CP.carica_base(C.CARTELLA_MODELLI, C.NOME_MODELLO)
    lp0 = logprob_media(tok, base, Q)
    prompts = [CP.prompt_chat(tok, q, pensiero=False) for q in Q]
    s_q, risposte = {}, {}
    for e in eps:
        m = CP.carica_adapter(base, C.DIR_ADAPTER, f"g9_EP_{e['id']}")
        m.eval()
        lp = logprob_media(tok, m, Q)
        s_q[e["id"]] = [a - b for a, b in zip(lp, lp0)]
        out = CP.genera(tok, m, prompts, max_nuovi=96, batch=16, campiona=False, pensiero=False, seme=1)
        risposte[e["id"]] = [CP.separa_pensiero(o["testo"])[1] for o in out]
        base = scarica_adapter(m)
        log(f"cassetto {e['id']} fatto")
    del base
    IM.libera_gpu()
    emb = ISD.embedder()
    Eq = emb(Q, query=True)
    s_ris = {k: (emb(v) * Eq).sum(-1).tolist() for k, v in risposte.items()}
    Et = emb([e["testo"] for e in eps])
    s_emb = {e["id"]: (Eq @ Et[j]).tolist() for j, e in enumerate(eps)}   # indice: domanda vs testo dell'episodio

    def auc(p, n):
        return sum((a > b) + 0.5 * (a == b) for a in p for b in n) / (len(p) * len(n))

    ids = [e["id"] for e in eps]
    ris = {"risposte_esempio": {k: v[:3] for k, v in risposte.items()}}
    for nome, S in {"s_q": s_q, "s_ris": s_ris, "s_emb": s_emb}.items():
        giusti = [S[i][k] for k, (i, _, t) in enumerate(dom) if t == "vera"]
        sbagliati = [S[j][k] for k, (i, _, t) in enumerate(dom) if t == "vera" for j in ids if j != i]
        top1 = sum(max(ids, key=lambda j: S[j][k]) == i for k, (i, _, t) in enumerate(dom) if t == "vera")
        mx = {t: [max(S[j][k] for j in ids) for k, (_, _, tt) in enumerate(dom) if tt == t] for t in ("vera", "mai", "fuori")}
        r = {"auc_giusto_sbagliato": auc(giusti, sbagliati), "top1_fra_7": top1,
             "auc_vere_mai": auc(mx["vera"], mx["mai"]), "auc_vere_fuori": auc(mx["vera"], mx["fuori"])}
        ris[nome] = r
        log(f"{nome}: AUC giusto/sbagliato {r['auc_giusto_sbagliato']:.2f}, primo fra 7 {top1}/14, "
            f"AUC vere/mai {r['auc_vere_mai']:.2f}, vere/fuori {r['auc_vere_fuori']:.2f}")

    def rango(S, k):
        o = sorted(ids, key=lambda j: -S[j][k])
        return {j: o.index(j) for j in ids}
    for combo in (("s_emb", "s_q"), ("s_emb", "s_ris"), ("s_emb", "s_q", "s_ris")):
        top1 = 0
        for k, (i, _, t) in enumerate(dom):
            if t != "vera":
                continue
            rg = [rango({"s_q": s_q, "s_ris": s_ris, "s_emb": s_emb}[c], k) for c in combo]
            top1 += min(ids, key=lambda j: sum(r[j] for r in rg)) == i
        ris["+".join(combo)] = top1
        log(f"somma ranghi {'+'.join(combo)}: primo fra 7 {top1}/14")
    (QUI / "risultati_verifica_cassetti.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1),
                                                          encoding="utf-8")


if __name__ == "__main__":
    main()
