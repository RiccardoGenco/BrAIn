# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Test del bivio 4B contro 8B (revisione di progetto sull'architettura, 30/11/2026). Solo inferenza, 4 bit.

Le stesse 55 coppie mescolate del giudice grande alla cieca (cieco_coppie.json, chiave in cieco_chiave.json).
Prompt con lo stesso contenuto dato al giudice grande; decisione = logit("Sì") > logit("No"), nessuna soglia tarata.
Controllo: stesso giudice senza ricordo. Criteri (fissati prima dal critico): accuratezza >= 85% e falsi accettati
<= 10% -> 4B unico; 4B < 75% e 8B >= 85% -> 4B + 8B giudice; anche 8B < 80% -> il problema e' il compito.
Riferimento: il giudice grande, con soglia 0,5, ha accuratezza (17 + 15) / 55 = 58% sulle stesse coppie.
"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

QUI = Path(__file__).resolve().parent
MODELLI = Path(r"models")
PROMPT = ("Una piccola memoria, interrogata con la domanda «{qs}», ha richiamato questo ricordo (a volte disordinato, "
          "confuso o inventato):\n«{r}»\n\nUna domanda dell'utente dava per certo: «{d}».\n"
          "Il ricordo conferma o comprende questo dettaglio (sinonimi e generalizzazioni valgono come conferma; "
          "un ricordo che parla d'altro, lo contraddice o è generico e inventato non lo conferma)? Rispondi solo Sì o No.")


def auc(p, n):
    return sum((a > b) + 0.5 * (a == b) for a in p for b in n) / max(1, len(p) * len(n))


@torch.no_grad()
def punteggi(tok, m, prompts):
    si = tok.encode("Sì", add_special_tokens=False)[0]
    no = tok.encode("No", add_special_tokens=False)[0]
    tok.padding_side = "left"
    out = []
    for i in range(0, len(prompts), 4):
        ps = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False) for p in prompts[i:i + 4]]
        x = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
        lo = m(**x).logits[:, -1].float()
        out += (lo[:, si] - lo[:, no]).tolist()
    return out


def main():
    coppie = json.loads((QUI / "cieco_coppie.json").read_text(encoding="utf-8"))
    gr = {c["id"]: c["gruppo"] for c in json.loads((QUI / "cieco_chiave.json").read_text(encoding="utf-8"))}
    ris = {}
    for nome in sys.argv[1:]:
        tok = AutoTokenizer.from_pretrained(MODELLI / nome)
        m = AutoModelForCausalLM.from_pretrained(MODELLI / nome, device_map="cuda").eval()
        con = punteggi(tok, m, [PROMPT.format(qs=c["domanda_slot"], r=c["ricordo"] or "(niente)", d=c["dettaglio"]) for c in coppie])
        senza = punteggi(tok, m, [PROMPT.format(qs=c["domanda_slot"], r="(nessun ricordo disponibile)", d=c["dettaglio"]) for c in coppie])
        vram = torch.cuda.max_memory_allocated() / 2**30
        r = {}
        for k, s in (("con_ricordo", con), ("senza_ricordo", senza)):
            V = [x for c, x in zip(coppie, s) if gr[c["id"]] == "VERI"]
            F = [x for c, x in zip(coppie, s) if gr[c["id"]] != "VERI"]
            acc = (sum(x > 0 for x in V) + sum(x <= 0 for x in F)) / len(coppie)
            r[k] = {"auc": auc(V, F), "accuratezza": acc, "veri_accettati": f"{sum(x > 0 for x in V)}/{len(V)}",
                    "falsi_accettati": f"{sum(x > 0 for x in F)}/{len(F)}"}
            print(f"{nome} {k}: AUC {r[k]['auc']:.2f}, accuratezza {acc:.0%}, veri accettati {r[k]['veri_accettati']}, "
                  f"falsi accettati {r[k]['falsi_accettati']}", flush=True)
        print(f"{nome}: picco VRAM {vram:.1f} GB", flush=True)
        ris[nome] = r | {"vram_gb": vram, "punteggi": con}
        del m
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    (QUI / "risultati_bivio_giudice.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
