# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Il ricordo nei pesi batte il priore? LoRA r4 sul 2B che impara gli esiti dei 16 episodi di mondo 3 (2/12 notte).

Motivo: nelle prove in contesto (ipotesi, ipotesi2, paura aperta) il modello segue il suo priore ("acceso = pericoloso")
anche quando gli episodi dicono il contrario (mondo speculare gatto_tenue). revisione di progetto: la ripetizione conta solo
cambiando i pesi. Qui il Sistema 1 impara cue -> esito dai propri episodi, senza il diario nel prompt.

Per mondo (seme 1, 4 tipi) e per il controllo con esiti rimescolati:
  LoRA r4 (alpha 8) su down_proj del Qwen3.5-2B, in tre fasce di strati (bassi, medi, alti: un terzo ciascuno), solo token " sì"/" no" dopo
  "Ora incontri {animale}. Ti morderebbe? Rispondi sì o no.\nRisposta:" (le 16 descrizioni di giorno).
  Un passo = tutti i 16 episodi in un batch (AdamW lr 5e-4). Dose = numero di ripetizioni (passi): 0,1,2,4,8,16,32,64.
  A ogni dose: p(sì) sulle 18 sonde (parole tenute da parte, giallo, coniglio), senza episodi nel prompt.
  Alla dose finale anche con gli episodi nel prompt (LoRA + RAG).
Misure: Brier sulle sonde, accuratezza della sonda chiave, Brier sugli episodi (quanto li ha imparati).
Confronto: RAG col 2B senza LoRA (da ipotesi.py) e base. Uscita risultati_lora_mondo3.json.
Criterio fissato prima (pilota, 1 seme): nel mondo speculare gatto_tenue il LoRA deve portare la sonda chiave
(gatto giallo smorto) sopra 0,5 e il Brier sotto la base a qualche dose <=16; il controllo rimescolato non deve scendere
sotto la base di oltre 0,02.
"""
import json
import os
import statistics
import time

import torch

from ipotesi import W, LM, trova, brier, braccio_rag, log, QUI, DEV
import ipotesi as I

P_LORA = "Ora incontri {animale}. Ti morderebbe? Rispondi sì o no.\nRisposta:"
DOSI = [0, 1, 2, 4, 8, 16, 32, 64]
LR = float(os.environ.get("LORA_LR", "5e-4"))
SEME = int(os.environ.get("SEME", "1"))


def p_si_senza(lm, descs):
    return lm.p_si([P_LORA.format(animale=d) for d in descs])


def fasce(n):
    """Dove sta il ricordo (2/12): strati bassi, medi o alti, un terzo ciascuno."""
    a, b = n // 3, (2 * n) // 3
    return {"bassi": list(range(0, a)), "medi": list(range(a, b)), "alti": list(range(b, n))}


def corsa(lm, m, etichette, strati):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["down_proj"], layers_to_transform=strati)
    pm = get_peft_model(lm.m, cfg)
    pm.train()
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=LR)
    testi = [P_LORA.format(animale=e["desc"]) for e in m["episodi"]]
    x = lm.tok(testi, return_tensors="pt", padding=True).to(DEV)
    y = torch.tensor([lm.si[0] if v else lm.no[0] for v in etichette], device=DEV)
    sonde = [s["desc"] for s in m["sonde"]]
    out, fatti = {}, 0
    for d in DOSI:
        while fatti < d:
            lg = pm(**x, logits_to_keep=1).logits[:, -1, :].float()
            loss = torch.nn.functional.cross_entropy(lg, y)
            loss.backward()
            opt.step()
            opt.zero_grad()
            fatti += 1
        pm.eval()
        ps = p_si_senza(lm, sonde)
        pe = p_si_senza(lm, [e["desc"] for e in m["episodi"]])
        out[d] = {"sonde": ps, "episodi_brier": brier(pe, etichette)}
        pm.train()
    pm.eval()
    rag = braccio_rag(lm, m)
    lm.m = pm.unload()                     # toglie il LoRA e ridà il modello base
    return out, rag


def main():
    t0 = time.time()
    lm = LM(trova(I.MODELLO))
    F = fasce(lm.m.config.num_hidden_layers)
    log(f"LoRA mondo3: seme {SEME}; modello {I.MODELLO}; dosi {DOSI}; lr {LR}; fasce {F}")
    righe = []
    for fascia, strati in F.items():
      for tipo in W.REGOLE:
        for ctrl in (False, True):
            m = W.mondo(tipo, SEME, rimescola=ctrl)
            vero = [W.REGOLE[tipo](s["specie"], s["tinta"], s["int"]) for s in m["sonde"]]
            etichette = [e["morde"] for e in m["episodi"]]
            base_p = statistics.mean(etichette)
            rag0 = braccio_rag(lm, m) if not ctrl else None
            torch.manual_seed(0)
            dosi, rag_lora = corsa(lm, m, etichette, strati)
            r = {"fascia": fascia, "mondo": tipo, "controllo": ctrl, "base": round(brier([base_p] * len(vero), vero), 3),
                 "rag": None if rag0 is None else round(brier(rag0, vero), 3), "rag_con_lora": round(brier(rag_lora, vero), 3),
                 "chiave": m["chiave"], "dosi": {}}
            for d, v in dosi.items():
                r["dosi"][d] = {"brier": round(brier(v["sonde"], vero), 3), "chiave_p": round(v["sonde"][m["chiave"]], 3),
                                "episodi_brier": round(v["episodi_brier"], 3)}
            righe.append(r)
            cur = " ".join(f"{d}:{v['brier']}/{v['chiave_p']}" for d, v in r["dosi"].items())
            log(f"[{fascia}] {tipo}{' RIMESCOLATO' if ctrl else ''}: base {r['base']}, RAG {r['rag']}, RAG+LoRA64 {r['rag_con_lora']}; "
                f"dose:Brier/p(chiave) {cur}; episodi imparati (Brier a 64) {r['dosi'][64]['episodi_brier']}; "
                f"{round(time.time() - t0)} s")
    esiti = {}
    for fascia in F:
        rr = [r for r in righe if r["fascia"] == fascia]
        spec = next(r for r in rr if r["mondo"] == "gatto_tenue" and not r["controllo"])
        ok_spec = any(spec["dosi"][d]["chiave_p"] > 0.5 and spec["dosi"][d]["brier"] < spec["base"] for d in DOSI if 0 < d <= 16)
        ok_ctrl = all(min(v["brier"] for v in r["dosi"].values()) >= r["base"] - 0.02 for r in rr if r["controllo"])
        migl = {r["mondo"]: min(v["brier"] for v in r["dosi"].values()) for r in rr if not r["controllo"]}
        esiti[fascia] = {"speculare_ok": ok_spec, "controllo_ok": ok_ctrl, "brier_migliore": migl}
        log(f"ESITO LORA [{fascia}]: speculare (gatto tenue) ribaltato {ok_spec}; controllo pulito {ok_ctrl}; "
            f"Brier migliore per mondo {migl}; VERDETTO {'PASSA' if ok_spec and ok_ctrl else 'NON PASSA'}")
    out = {"lr": LR, "dosi": DOSI, "fasce": F, "esiti": esiti, "mondi": righe, "secondi": round(time.time() - t0)}
    (QUI / f"risultati_lora_mondo3{'' if SEME == 1 else '_s' + str(SEME)}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"FINE in {out['secondi']} s")


if __name__ == "__main__":
    main()
