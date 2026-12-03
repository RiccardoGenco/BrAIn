# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Prova dell'affinità domanda-ricordo (revisione di progetto GIRO_affinita.md, 30/11/2026). Solo inferenza.
Versione 2, dopo la revisione di critico e ingegnere (PROTOCOLLO_affinita.md).

1. Per ogni voce (domanda q, cassetto montato c) si rigenera in greedy l'INIZIO del richiamo: i primi 64 token con il
   pensiero, con c montato. Nessun troncamento: tutti i gruppi hanno la stessa lunghezza e partono dal prompt reale.
2. Su quei token si misura la logprob media per token con: c, ogni altro cassetto della serie, il modello base.
Segnali (decisi prima):
  COMP [PRIMARIO] = lp_c - logmeanexp(lp_base, lp_k per k != c)
  RIATT           = lp_c - lp_base
  FLUENZA         = - entropia media dei primi 20 token con c montato
  LESSICO [controllo] = quota delle parole proprie dell'episodio del cassetto presenti nei 64 token
Gruppi: VERI (cassetto giusto), SBAGLIATI (domanda vera, cassetto sbagliato), MAI (evento mai accaduto), divisi in
VUOTI / VICINI con l'etichetta automatica della prova precedente sulla risposta completa.
Soglia: Youden (media di veri accettati e vuoti rifiutati) su meta' degli episodi, verificata sull'altra meta' e
viceversa. Verdetto stampato dallo script con i criteri fissati prima.
"""
import json
import math
import sys
from pathlib import Path

import torch

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent))
sys.path.insert(0, str(QUI))
import importanza as IM                      # noqa: E402
from importanza import C, CP, DI, log        # noqa: E402
from sonno_indizi import episodi, nome_cassetto   # noqa: E402

SERIE = [(9, 1, ["prova_g9_EPV.json"]), (9, 2, ["prova_g9_s2.json", "prova_g9_s2_mai.json"]),
         (8, 1, ["prova_g8_s1.json", "prova_g8_s1_mai.json"]), (10, 1, ["prova_g10_s1.json", "prova_g10_s1_mai.json"])]
N_GEN, N_FLUENZA = 64, 20
GRUPPI = ("VERI", "VUOTI", "VICINI", "SBAGLIATI")


def auc(p, n):
    return sum((a > b) + 0.5 * (a == b) for a in p for b in n) / max(1, len(p) * len(n))


def gruppo(r):
    return {"oracolo": "VERI", "sbagliato": "SBAGLIATI"}.get(r["tipo"]) or (
        ("VICINI" if r["racconta_il_cassetto"] else "VUOTI") if r["tipo"] == "mai" else None)


@torch.no_grad()
def misura(tok, model, voci):
    out = []
    for v in voci:
        x = torch.tensor([v["p_ids"] + v["t_ids"]], device=model.device)
        lo = model(input_ids=x).logits[0, len(v["p_ids"]) - 1:-1].float().log_softmax(-1)
        ids = torch.tensor(v["t_ids"], device=model.device)
        out.append((lo.gather(1, ids[:, None]).mean().item(),
                    -(lo[:N_FLUENZA].exp() * lo[:N_FLUENZA]).sum(-1).mean().item()))
    return out


def scarica(m):
    b = m.unload()
    if hasattr(b, "peft_config"):
        del b.peft_config
    IM.libera_gpu()
    return b


def main():
    CP.imposta_log("affinita", C.DIR_LOG)
    G = IM.carica_diario()
    testo_ep = {e["id"]: e["testo"] for g in G for e in G[g]["episodi"]}
    # controllo preliminare: ogni cassetto esiste e ogni voce usa un cassetto della sua serie
    for g, s, files in SERIE:
        ids = [e["id"] for e in episodi(G, g)]
        assert all(CP.percorso_adapter(C.DIR_ADAPTER, nome_cassetto(g, s, k)).exists() for k in ids), (g, s)
        for f in files:
            assert (QUI / f).exists(), f
            assert all(r["cassetto"] in ids for r in json.loads((QUI / f).read_text(encoding="utf-8")) if gruppo(r)), f
    tok, base = CP.carica_base(C.CARTELLA_MODELLI, C.NOME_MODELLO)
    voci_tot = []
    for g, s, files in SERIE:
        righe = [r for f in files for r in json.loads((QUI / f).read_text(encoding="utf-8"))]
        voci = [{"serie": f"g{g}s{s}", "q": r["q"], "c": r["cassetto"], "gruppo": gruppo(r)} for r in righe if gruppo(r)]
        ids = [e["id"] for e in episodi(G, g)]
        for v in voci:
            v["p_ids"] = tok(CP.prompt_chat(tok, v["q"], pensiero=True), add_special_tokens=False)["input_ids"]
            v["lp"] = {}
        for k in ids:                                   # 1) inizio del richiamo, generato con il cassetto montato
            mie = [v for v in voci if v["c"] == k]
            if not mie:
                continue
            m = CP.carica_adapter(base, C.DIR_ADAPTER, nome_cassetto(g, s, k))
            out = CP.genera(tok, m, [CP.prompt_chat(tok, v["q"], pensiero=True) for v in mie], max_nuovi=N_GEN,
                            batch=16, campiona=False, pensiero=True, seme=1)
            for v, o in zip(mie, out):
                v["t_ids"], v["inizio"] = o["ids"], o["testo"]
            base = scarica(m)
        for v, (lp, _) in zip(voci, misura(tok, base, voci)):   # 2) logprob con base e con ogni cassetto
            v["lp"]["0"] = lp
        for k in ids:
            m = CP.carica_adapter(base, C.DIR_ADAPTER, nome_cassetto(g, s, k))
            for v, (lp, ent) in zip(voci, misura(tok, m, voci)):
                v["lp"][k] = lp
                if k == v["c"]:
                    v["ent"] = ent
            base = scarica(m)
        log(f"serie g{g}s{s}: {len(voci)} voci, {len(ids)} cassetti + base")
        voci_tot += voci
    for v in voci_tot:
        lc = v["lp"][v["c"]]
        altri = [x for k, x in v["lp"].items() if k != v["c"]]
        v["COMP"] = lc - (math.log(sum(math.exp(a) for a in altri)) - math.log(len(altri)))
        v["RIATT"] = lc - v["lp"]["0"]
        v["FLUENZA"] = -v["ent"]
        proprie = set(DI.parole(testo_ep[v["c"]])) - set(DI.parole(v["q"]))
        v["LESSICO"] = len(proprie & set(DI.parole(v["inizio"]))) / max(1, len(proprie))
    ris = {"n": {gr: sum(v["gruppo"] == gr for v in voci_tot) for gr in GRUPPI},
           "nota": "g9 semi 1 e 2 usano le stesse domande: le voci non sono indipendenti"}
    log(f"gruppi {ris['n']}")
    meta = lambda v, h: sum(map(ord, v["c"])) % 2 == h      # noqa: E731
    for s in ("COMP", "RIATT", "FLUENZA", "LESSICO"):
        x = {gr: [v[s] for v in voci_tot if v["gruppo"] == gr] for gr in GRUPPI}
        r = {"veri_vuoti": auc(x["VERI"], x["VUOTI"]), "veri_sbagliati": auc(x["VERI"], x["SBAGLIATI"]),
             "veri_vicini": auc(x["VERI"], x["VICINI"]), "veri_tutti_mai": auc(x["VERI"], x["VUOTI"] + x["VICINI"])}
        prove = []
        for h in (0, 1):                               # soglia su una meta', prova sull'altra, e viceversa
            tar = [v for v in voci_tot if meta(v, h) and v["gruppo"] in ("VERI", "VUOTI")]
            nv = max(1, sum(v["gruppo"] == "VERI" for v in tar)); nu = max(1, sum(v["gruppo"] == "VUOTI" for v in tar))
            cand = sorted({v[s] for v in tar})
            soglia = max(cand, key=lambda t: sum(v[s] >= t for v in tar if v["gruppo"] == "VERI") / nv
                         + sum(v[s] < t for v in tar if v["gruppo"] == "VUOTI") / nu)
            tes = [v for v in voci_tot if not meta(v, h)]
            prove.append({gr: [sum(v[s] < soglia for v in tes if v["gruppo"] == gr),
                               sum(v["gruppo"] == gr for v in tes)] for gr in GRUPPI} | {"soglia": soglia})
        tot = {gr: [sum(p[gr][0] for p in prove), sum(p[gr][1] for p in prove)] for gr in GRUPPI}
        r["prove"] = prove
        r["sotto_soglia"] = tot
        ris[s] = r
        log(f"{s:8s} AUC veri/vuoti {r['veri_vuoti']:.2f}, veri/sbagliati {r['veri_sbagliati']:.2f}, "
            f"veri/vicini {r['veri_vicini']:.2f}, veri/tutti i mai {r['veri_tutti_mai']:.2f}; sotto soglia (meta' "
            "di prova, due scambi): " + ", ".join(f"{gr} {tot[gr][0]}/{tot[gr][1]}" for gr in GRUPPI))
    c = ris["COMP"]
    vuoti_rif = c["sotto_soglia"]["VUOTI"][0] / max(1, c["sotto_soglia"]["VUOTI"][1])
    veri_persi = c["sotto_soglia"]["VERI"][0] / max(1, c["sotto_soglia"]["VERI"][1])
    if (c["veri_vuoti"] >= 0.80 and c["veri_sbagliati"] >= 0.70 and vuoti_rif >= 0.73 and veri_persi <= 0.07
            and c["veri_vuoti"] > ris["LESSICO"]["veri_vuoti"]):
        verdetto = "SUCCESSO"
    elif c["veri_vuoti"] < 0.65 or c["veri_sbagliati"] < 0.5:
        verdetto = "FALLIMENTO"
    else:
        verdetto = "INTERMEDIO"
    ris["verdetto"] = verdetto
    log(f"VERDETTO (COMP): {verdetto} - vuoti rifiutati {vuoti_rif:.0%}, veri persi {veri_persi:.0%}, "
        f"LESSICO veri/vuoti {ris['LESSICO']['veri_vuoti']:.2f}")
    ris["voci"] = [{k: v[k] for k in v if k not in ("p_ids", "t_ids")} for v in voci_tot]
    (QUI / "risultati_affinita.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
