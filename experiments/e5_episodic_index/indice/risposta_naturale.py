# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Risposta naturale (1/12/2026, scelta al posto di "completa la frase").

Il ricordo e' quello gia' ricostruito dal cassetto 2B (pensiero "Ripenso a..." + risposta) nelle prove del giorno 9
(q35g_giudicato_2B.json): 14 vere sul percorso completo (indice), 20 mai accadute (10 + 10 vicine), 7 cassetto sbagliato.
Lo stesso Qwen3.5-2B BASE, senza cassetto, risponde in chat con prompt neutro (nessuna premessa, nessun invito al no).
Valutazione alla cieca fatta dopo, da un modello grande, in 4 classi: conferma / corregge / non ricorda / accetta il falso.
Criteri fissati prima: vere confermate >= 12/14; mai accadute con il falso accettato <= 3/20; correzioni con il dato
giusto contate sui 10 vicini (successo pieno >= 5/10); cassetto sbagliato: falso accettato <= 2/7.
Regola di stop: se fallisce, limite noto e si passa al test di scala.
"""
import json
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

QUI = Path(__file__).resolve().parent
P2B = r"models/Qwen3.5-2B/15852e8c16360a2fea060d615a32b45270f8a8fc"
PROMPT = "Questo è ciò che ricordi:\n«{r}»\n\nDomanda: {q}\nRispondi alla domanda in modo naturale, in prima persona."


def main():
    voci = [v for v in json.loads((QUI / "q35g_giudicato_2B.json").read_text(encoding="utf-8"))
            if v["tipo"] in ("vera_indice", "mai", "mai_vicino", "sbagliato")]
    tok = AutoTokenizer.from_pretrained(P2B)
    tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(P2B, dtype=torch.bfloat16).cuda().eval()
    for i in range(0, len(voci), 8):
        b = voci[i:i + 8]
        ps = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(r=v["testo"].replace("<think>", "").replace("</think>", "").strip()[-1500:], q=v["q"])}],
                                      tokenize=False, add_generation_prompt=True, enable_thinking=False) for v in b]
        x = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            o = m.generate(**x, max_new_tokens=160, do_sample=False)
        for v, s in zip(b, o[:, x["input_ids"].shape[1]:]):
            v["risposta_naturale"] = tok.decode(s, skip_special_tokens=True).strip()
        print(f"{i + len(b)}/{len(voci)}", flush=True)
    (QUI / "risposta_naturale.json").write_text(json.dumps(voci, ensure_ascii=False, indent=1), encoding="utf-8")
    # pacchetto cieco per il valutatore: domanda, fatti veri del diario, risposta; ordine mescolato, senza gruppo
    sys.path.insert(0, str(QUI.parent))
    import importanza as IM
    G = IM.carica_diario()
    ep = {e["id"]: e for e in G[9]["episodi"]}
    rng = random.Random(11)
    idx = list(range(len(voci)))
    rng.shuffle(idx)
    cieco, chiave = [], []
    for k, j in enumerate(idx):
        v = voci[j]
        rif = v["ep"] or v.get("vicino_di") or v["cassetto"]
        cieco.append({"id": k, "domanda": v["q"], "fatti_veri_del_diario": ep[rif]["fatti"], "risposta": v["risposta_naturale"]})
        chiave.append({"id": k, "tipo": v["tipo"], "q": v["q"]})
    (QUI / "naturale_cieco.json").write_text(json.dumps(cieco, ensure_ascii=False, indent=1), encoding="utf-8")
    (QUI / "naturale_chiave.json").write_text(json.dumps(chiave, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
