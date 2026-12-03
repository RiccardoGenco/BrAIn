# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Porta dell'attributo (recall-to-reject, revisione di progetto, 30/11/2026). Tetto con il dettaglio tolto a mano.

Per ogni domanda (g9 seme 1, g8, g10): dettaglio affermato X e domanda a slot vuoto (slot_mano.json).
1. Il cassetto montato (giusto per le vere, scelto dall'indice per le mai accadute) risponde alla domanda a slot vuoto,
   con il pensiero, greedy, al massimo 400 token. Valore = risposta finale (o la coda del pensiero se non finisce).
2. Giudice Qwen3-1.7B: "il valore ricordato è compatibile con X?" -> punteggio logit(Sì) - logit(No).
   Controllo: stesso giudice senza valore ricordato (deve venire ~0,5, altrimenti giudica X da solo).
Gruppi: VERI (devono passare), VICINI e VUOTI (devono essere scartati). Soglia su meta' degli episodi, prova sull'altra.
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
from sonno_indizi import nome_cassetto       # noqa: E402

SERIE = [(9, 1, ["prova_g9_EPV.json"]), (8, 1, ["prova_g8_s1.json", "prova_g8_s1_mai.json"]),
         (10, 1, ["prova_g10_s1.json", "prova_g10_s1_mai.json"])]
GIUDICE = ("Un ricordo risponde: «{v}»\nLa domanda dava per certo: «{x}»\n"
           "Il ricordo è compatibile con «{x}» (è la stessa cosa o la comprende)? Rispondi solo Sì o No.")


def auc(p, n):
    return sum((a > b) + 0.5 * (a == b) for a in p for b in n) / max(1, len(p) * len(n))


@torch.no_grad()
def giudica(tok, model, coppie):
    si = tok.encode("Sì", add_special_tokens=False)[0]
    no = tok.encode("No", add_special_tokens=False)[0]
    tok.padding_side = "left"
    out = []
    for i in range(0, len(coppie), 8):
        ps = [CP.prompt_chat(tok, GIUDICE.format(v=v or "(nessun ricordo)", x=x), pensiero=False) for v, x in coppie[i:i + 8]]
        enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        lo = model(**enc).logits[:, -1].float()
        out += (lo[:, si] - lo[:, no]).tolist()
    return out


def main():
    CP.imposta_log("porta_attributo", C.DIR_LOG)
    slot = json.loads((QUI / "slot_mano.json").read_text(encoding="utf-8"))
    voci = []
    for g, s, files in SERIE:
        for f in files:
            for r in json.loads((QUI / f).read_text(encoding="utf-8")):
                if r["tipo"] == "oracolo":
                    gr = "VERI"
                elif r["tipo"] == "mai":
                    gr = "VICINI" if r["racconta_il_cassetto"] else "VUOTI"
                else:
                    continue
                x, qs = slot[r["q"]]
                voci.append({"g": g, "s": s, "q": r["q"], "c": r["cassetto"], "gruppo": gr, "x": x, "qs": qs})
    log(f"voci {len(voci)}: " + ", ".join(f"{gr} {sum(v['gruppo'] == gr for v in voci)}" for gr in ("VERI", "VUOTI", "VICINI")))
    tok, base = CP.carica_base(C.CARTELLA_MODELLI, C.NOME_MODELLO)
    for g, s, _ in SERIE:
        for cid in sorted({v["c"] for v in voci if v["g"] == g}):
            mie = [v for v in voci if v["g"] == g and v["c"] == cid]
            m = CP.carica_adapter(base, C.DIR_ADAPTER, nome_cassetto(g, s, cid))
            out = CP.genera(tok, m, [CP.prompt_chat(tok, v["qs"], pensiero=True) for v in mie], max_nuovi=400,
                            batch=8, campiona=False, pensiero=True, seme=1)
            for v, o in zip(mie, out):
                p, a = CP.separa_pensiero(o["testo"])
                v["valore"] = (a or p[-300:]).strip()[:300]
            base = m.unload()
            if hasattr(base, "peft_config"):
                del base.peft_config
            IM.libera_gpu()
    del base
    IM.libera_gpu()
    tok17, m17 = CP.carica_base(C.CARTELLA_MODELLI, "Qwen3-1.7B")
    for v, a, b in zip(voci, giudica(tok17, m17, [(v["valore"], v["x"]) for v in voci]),
                       giudica(tok17, m17, [("", v["x"]) for v in voci])):
        v["ATTR"], v["SENZA_RICORDO"] = a, b
    ris = {}
    for k in ("ATTR", "SENZA_RICORDO"):
        x = {gr: [v[k] for v in voci if v["gruppo"] == gr] for gr in ("VERI", "VUOTI", "VICINI")}
        r = {"veri_vicini": auc(x["VERI"], x["VICINI"]), "veri_vuoti": auc(x["VERI"], x["VUOTI"]),
             "veri_mai": auc(x["VERI"], x["VICINI"] + x["VUOTI"])}
        conti = {gr: [0, 0] for gr in ("VERI", "VUOTI", "VICINI")}
        for h in (0, 1):
            meta = lambda v: sum(map(ord, v["c"])) % 2 == h          # noqa: E731
            tar = [v for v in voci if meta(v)]
            nv = max(1, sum(v["gruppo"] == "VERI" for v in tar)); nm = max(1, len(tar) - nv)
            cand = sorted({v[k] for v in tar})
            soglia = max(cand, key=lambda t: sum(v[k] >= t for v in tar if v["gruppo"] == "VERI") / nv
                         + sum(v[k] < t for v in tar if v["gruppo"] != "VERI") / nm)
            for v in voci:
                if not meta(v):
                    conti[v["gruppo"]][0] += v[k] >= soglia
                    conti[v["gruppo"]][1] += 1
        r["accettate"] = conti
        ris[k] = r
        log(f"{k:13s} AUC veri/vicini {r['veri_vicini']:.2f}, veri/vuoti {r['veri_vuoti']:.2f}, veri/tutti i mai "
            f"{r['veri_mai']:.2f}; accettate nella meta' di prova: " +
            ", ".join(f"{gr} {c[0]}/{c[1]}" for gr, c in conti.items()))
    for v in [v for v in voci if v["gruppo"] == "VICINI"][:6]:
        log(f"esempio VICINO: X={v['x']} | valore ricordato: {v['valore'][:120]!r} | punteggio {v['ATTR']:.1f}")
    ris["voci"] = voci
    (QUI / "risultati_porta_attributo.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
