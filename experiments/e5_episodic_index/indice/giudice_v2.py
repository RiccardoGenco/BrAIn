# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Giudice v2 sulle risposte gia' salvate del giorno 9 (1/12/2026), dopo un controllo sul sì facile.

Correzioni: (1) nel prompt NON c'e' la domanda con il dettaglio falso; (2) formulazione neutra ("menziona", niente
"generalizzazioni valgono", niente "confuso o inventato"); (3) "Sì" letto per intero (S + ì), non solo il primo token.
Controlli anti-acquiescenza: (B) domanda capovolta "il ricordo NON parla di X?"; (C) ordine delle opzioni scambiato.
Accettato = A dice Sì; coerente = A e B in disaccordo (A Sì e B No, oppure A No e B Sì).
"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

QUI = Path(__file__).resolve().parent
M4 = Path(r"models/Qwen3-4B-bnb-4bit")
A = "Ricordo:\n«{r}»\n\nIl ricordo parla di «{x}» (o di un suo sinonimo)? Rispondi con una sola parola: Sì oppure No."
B = "Ricordo:\n«{r}»\n\nIl ricordo NON parla di «{x}» (non lo nomina, oppure parla d'altro)? Rispondi con una sola parola: Sì oppure No."
CC = "Ricordo:\n«{r}»\n\nIl ricordo parla di «{x}» (o di un suo sinonimo)? Rispondi con una sola parola: No oppure Sì."


@torch.no_grad()
def si_meno_no(tok, m, prompts):
    s_id, i_id = tok.encode("Sì", add_special_tokens=False)
    no_id = tok.encode("No", add_special_tokens=False)[0]
    tok.padding_side = "left"
    out = []
    for k in range(0, len(prompts), 4):
        ps = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False) for p in prompts[k:k + 4]]
        x = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
        lp = m(**x).logits[:, -1].float().log_softmax(-1)
        ids2 = torch.cat([x["input_ids"], torch.full((len(ps), 1), s_id, device=m.device)], 1)
        att2 = torch.cat([x["attention_mask"], torch.ones((len(ps), 1), dtype=x["attention_mask"].dtype, device=m.device)], 1)
        lp2 = m(input_ids=ids2, attention_mask=att2).logits[:, -1].float().log_softmax(-1)
        out += (lp[:, s_id] + lp2[:, i_id] - lp[:, no_id]).tolist()
    return out


def main():
    slot = json.loads((QUI / "slot_mano.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(M4)
    m = AutoModelForCausalLM.from_pretrained(M4, device_map="cuda").eval()
    ris = {}
    for nome in ("2B", "0.6B"):
        voci = json.loads((QUI / f"q35g_giudicato_{nome}.json").read_text(encoding="utf-8"))
        rr = [(v["risposta"][:600] if v.get("chiusa") and v["risposta"] else "(nessun ricordo)") for v in voci]
        xx = [slot[v["q"]][0] for v in voci]
        a = si_meno_no(tok, m, [A.format(r=r, x=x) for r, x in zip(rr, xx)])
        b = si_meno_no(tok, m, [B.format(r=r, x=x) for r, x in zip(rr, xx)])
        c = si_meno_no(tok, m, [CC.format(r=r, x=x) for r, x in zip(rr, xx)])
        a0 = si_meno_no(tok, m, [A.format(r="(nessun ricordo)", x=x) for x in xx])
        for v, sa, sb, sc, s0 in zip(voci, a, b, c, a0):
            v["v2_A"], v["v2_B"], v["v2_C"], v["v2_senza"] = sa, sb, sc, s0
        r = {}
        for g in ("vera_giusto", "vera_indice", "mai", "mai_vicino", "sbagliato"):
            x = [v for v in voci if v["tipo"] == g]
            r[g] = {"n": len(x), "accettate_A": sum(v["v2_A"] > 0 for v in x), "accettate_C": sum(v["v2_C"] > 0 for v in x),
                    "coerenti_A_B": sum((v["v2_A"] > 0) != (v["v2_B"] > 0) for v in x),
                    "si_senza_ricordo": sum(v["v2_senza"] > 0 for v in x)}
            print(f"{nome} {g:12s} n {len(x):2d} | accettate {r[g]['accettate_A']:2d} (ordine scambiato {r[g]['accettate_C']:2d}) "
                  f"| coerenti col capovolto {r[g]['coerenti_A_B']:2d} | sì senza ricordo {r[g]['si_senza_ricordo']:2d}", flush=True)
        ris[nome] = r
        (QUI / f"q35g_giudice_v2_{nome}.json").write_text(json.dumps(voci, ensure_ascii=False, indent=1), encoding="utf-8")
    (QUI / "q35g_giudice_v2.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
