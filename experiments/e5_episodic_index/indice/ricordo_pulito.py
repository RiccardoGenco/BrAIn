# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Ricordo pulito (1/12/2026). Principio di architettura adottato:
"il ricordo si ricostruisce solo dall'esperienza, mai da cio' che viene detto".

L'indice sceglie il cassetto dalla domanda (come prima), ma il cassetto NON vede la domanda: riceve l'indizio con cui e'
stato addestrato, costruito dai metadati dell'episodio che stanno nell'indice ("Ripensa a <data>, verso le <ora>.
Cosa è successo?"). Quindi un solo ricordo per cassetto, uguale per qualunque domanda.
Poi Qwen3.5-2B base risponde in chat con prompt neutro (lo stesso della prova precedente).
Bracci: P+ ricordo pulito con pensiero (principale); P- ricordo pulito senza pensiero; C+ ricordo contaminato (quello
ricostruito dalla domanda, gia' salvato) con pensiero. C- e' la prova precedente (risposta_naturale.json).
Domande: 14 vere (percorso completo), 20 mai accadute (10 + 10 vicine), 7 cassetto sbagliato (giorno 9).
Criteri fissati prima (braccio P+): vere confermate >= 12/14; vicine accettate <= 3/10; mai accadute accettate <= 3/20;
cassetto sbagliato accettato <= 2/7. Valutazione alla cieca di un modello grande, tutti i bracci mescolati insieme.
"""
import json
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent))
sys.path.insert(0, str(QUI))
import importanza as IM                      # noqa: E402
from importanza import C, CP, FM             # noqa: E402

P2B = r"models/Qwen3.5-2B"
N2B = "15852e8c16360a2fea060d615a32b45270f8a8fc"
PROMPT = "Questo è ciò che ricordi:\n«{r}»\n\nDomanda: {q}\nRispondi alla domanda in modo naturale, in prima persona."


def pulisci(t):
    return t.replace("<think>", "").replace("</think>", "").strip()[-1500:]


def main():
    CP.imposta_log("ricordo_pulito", C.DIR_LOG)
    G = IM.carica_diario()
    ep = {e["id"]: e for e in G[9]["episodi"]}
    voci = [v for v in json.loads((QUI / "risposta_naturale.json").read_text(encoding="utf-8"))]
    tok, base = CP.carica_base(P2B, N2B)
    # 1) un ricordo pulito per cassetto, dall'indizio di addestramento (metadati dell'episodio, non la domanda)
    pulito = {}
    for cid in sorted({v["cassetto"] for v in voci}):
        m = CP.carica_adapter(base, C.DIR_ADAPTER, f"g9_Q35d_{cid}")
        indizio = FM.INDIZI[0].format(data=ep[cid]["data"], ora=ep[cid]["ora"])
        o = CP.genera(tok, m, [CP.prompt_chat(tok, indizio, pensiero=True)], max_nuovi=C.TETTO_PENSIERO_TEST, batch=1,
                      campiona=False, pensiero=True, seme=3000)[0]
        pulito[cid] = o["testo"]
        IM.log(f"ricordo pulito {cid}: {pulisci(o['testo'])[:150]!r}")
        base = m.unload()
        if hasattr(base, "peft_config"):
            del base.peft_config
        IM.libera_gpu()
    # 2) risposte naturali del 2B base nei tre bracci nuovi
    tok.padding_side = "left"

    def rispondi(ricordi, pensiero, max_nuovi):
        out = []
        for i in range(0, len(voci), 6):
            b = list(range(i, min(i + 6, len(voci))))
            ps = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(r=ricordi[j], q=voci[j]["q"])}],
                                          tokenize=False, add_generation_prompt=True, enable_thinking=pensiero) for j in b]
            x = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(base.device)
            with torch.no_grad():
                o = base.generate(**x, max_new_tokens=max_nuovi, do_sample=False)
            for s in o[:, x["input_ids"].shape[1]:]:
                t = tok.decode(s, skip_special_tokens=True)
                out.append(t.split("</think>")[-1].strip() if pensiero else t.strip())
        return out

    ric_p = [pulisci(pulito[v["cassetto"]]) for v in voci]
    ric_c = [pulisci(v["testo"]) for v in voci]
    bracci = {"P+": rispondi(ric_p, True, 700), "P-": rispondi(ric_p, False, 160), "C+": rispondi(ric_c, True, 700),
              "C-": [v["risposta_naturale"] for v in voci]}
    for k, rr in bracci.items():
        IM.log(f"braccio {k}: risposte vuote {sum(not r for r in rr)}/{len(rr)}")
    righe = [{"braccio": k, "tipo": v["tipo"], "q": v["q"], "ep": v["ep"], "vicino_di": v.get("vicino_di"),
              "cassetto": v["cassetto"], "risposta": r} for k, rr in bracci.items() for v, r in zip(voci, rr)]
    (QUI / "ricordo_pulito.json").write_text(json.dumps({"ricordi_puliti": pulito, "righe": righe}, ensure_ascii=False,
                                                        indent=1), encoding="utf-8")
    rng = random.Random(21)
    idx = list(range(len(righe)))
    rng.shuffle(idx)
    cieco, chiave = [], []
    for k, j in enumerate(idx):
        r = righe[j]
        rif = r["ep"] or r["vicino_di"] or r["cassetto"]
        cieco.append({"id": k, "domanda": r["q"], "fatti_veri_del_diario": ep[rif]["fatti"], "risposta": r["risposta"][:700]})
        chiave.append({"id": k, "braccio": r["braccio"], "tipo": r["tipo"]})
    (QUI / "pulito_cieco.json").write_text(json.dumps(cieco, ensure_ascii=False, indent=1), encoding="utf-8")
    (QUI / "pulito_chiave.json").write_text(json.dumps(chiave, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
