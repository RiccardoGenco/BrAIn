# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Cassetti Qwen3.5-2B su tutto il giorno 9, con le correzioni del critico (PROTOCOLLO_q35_giorno.md, 1/12/2026).

Fasi (una per processo):
  sonno2b   7 cassetti 2B (uno per processo, esce con 10), ripasso del 2B rigenerato con 800 token, stessa dose
            dello 0.6B (40 passi, rank, alpha, lr, micro 2, stessi indizi vari). Scrive tempi e VRAM per cassetto.
  prova2b   2B: 14 vere col cassetto giusto; percorso completo (indice Qwen3-Embedding sceglie fra i 7) su 14 vere +
            20 mai accadute (10 originali + 10 vicine); 7 vere col cassetto sbagliato (stesse coppie dello 0.6B).
  prova06   0.6B: solo le 15 mai accadute non ancora provate (stessa procedura); il resto e' gia' in prova_g9_EPV.json.
  giudice   Qwen3-4B 4 bit su TUTTE le risposte dei due modelli, vedendo SOLO la risposta finale (risposta non chiusa =
            "nessuna risposta"); controllo senza ricordo. Calcola i criteri fissati prima e stampa il verdetto.
"""
import os
import sys as _sys
if os.environ.get("BRAIN_SENZA_FLA") == "1":      # ripiego: kernel PyTorch invece di flash-linear-attention
    _sys.modules["fla"] = None
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent))
sys.path.insert(0, str(QUI))
import importanza as IM                      # noqa: E402
from importanza import C, CP, DI, log        # noqa: E402
import indice_senza_data as ISD              # noqa: E402
import sonno_indizi as SI                    # noqa: E402

C2B, N2B = r"models/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"
RIP2B = QUI / "ripasso_q35_800"


def nome2b(eid):
    return f"g9_Q35d_{eid}"


def domande(G):
    D = ISD.DOMANDE["g9"]
    eps = [e["id"] for e in SI.episodi(G, 9)]
    vecchi = json.loads((QUI / "prova_g9_EPV.json").read_text(encoding="utf-8"))
    sbagliati = [(r["q"], r["ep"], r["cassetto"]) for r in vecchi if r["tipo"] == "sbagliato"]
    mai = [(q, None, "mai") for q in D["mai"]] + [(q, i, "mai_vicino") for i, q, _ in D["mai_vicini"]]
    return eps, D["vere"], mai, sbagliati


def ripasso_2b(tok, base):
    f = RIP2B / "generici.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    con, senza = IM.liste_riv2("RIPASSO_CON_PENSIERO", "RIPASSO_SENZA_PENSIERO")
    coppie = []
    for lista, pens in ((con, True), (senza, False)):
        ps = [CP.prompt_chat(tok, q, pens) for q in lista]
        for p, o in zip(ps, CP.genera(tok, base, ps, max_nuovi=800, batch=8, pensiero=pens, seme=5)):
            if o["finito"] and (not pens or "</think>" in o["testo"]):
                coppie.append((p, o["testo"] + CP.FINE_TURNO))
    RIP2B.mkdir(exist_ok=True)
    f.write_text(json.dumps(coppie, ensure_ascii=False), encoding="utf-8")
    n06 = len(json.loads((C.DIR_RISULTATI / "generici.json").read_text(encoding="utf-8")))
    log(f"ripasso 2B: {len(coppie)} esempi finiti (0.6B: {n06})")
    return coppie


def fase_sonno2b():
    # l'allocatore riservava 14,5 GB (oltre gli 8 della scheda, in memoria condivisa) con solo 5,9 GB in uso:
    # limite al 95% della VRAM, cosi' libera la cache invece di sconfinare
    torch.cuda.set_per_process_memory_fraction(0.95)
    tok, base = CP.carica_base(C2B, N2B)
    G = IM.carica_diario()
    chiavi = json.loads((QUI / "chiavi_Qwen3-1.7B.json").read_text(encoding="utf-8"))
    rip, _ = CP.tokenizza_coppie(tok, [tuple(c) for c in ripasso_2b(tok, base)], C.MAX_LEN)
    eps = SI.episodi(G, 9)
    for e in eps:
        nome = nome2b(e["id"])
        if CP.percorso_adapter(C.DIR_ADAPTER, nome).exists():
            continue
        cp = []
        for p, t in SI.coppie(tok, G, e, chiavi):
            if p.endswith("<think>\n") and t.startswith("<think>\n"):
                t = t[len("<think>\n"):]
            cp.append((p, t))
        dati, _ = CP.tokenizza_coppie(tok, cp, C.MAX_LEN)
        k = C.ESEMPI_DIARIO_PER_PASSO
        rng = random.Random(DI.h("ep", e["id"]))
        seq = [([i % len(dati) for i in range(p * k, p * k + k)], [rng.randrange(len(rip)) for _ in range(k)])
               for p in range(SI.PASSI)]
        base.gradient_checkpointing_enable()           # stessa matematica, meno VRAM (OOM nel backward al 3o cassetto)
        base.config.use_cache = False
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        _, st = CP.sonno(tok, base, dati, rip, seq, nome, C.DIR_ADAPTER, rank=C.RANK, alpha=C.ALPHA, dropout=C.DROPOUT,
                         lr=C.LR, micro=2, taglio=C.TAGLIO, seme=1)   # micro minimo (meta' diario, meta' ripasso)
        mb = sum(x.stat().st_size for x in CP.percorso_adapter(C.DIR_ADAPTER, nome).rglob("*") if x.is_file()) / 2**20
        log(f"MISURA sonno {nome}: {time.time() - t0:.0f} s, VRAM {st.get('vram_picco_gb')} GB, disco {mb:.0f} MB, "
            f"esempi ripasso {len(rip)}, passi {SI.PASSI}, rank {C.RANK}, lr {C.LR}")
        if any(not CP.percorso_adapter(C.DIR_ADAPTER, nome2b(x["id"])).exists() for x in eps):
            raise SystemExit(10)
    log("7 cassetti 2B pronti")


def scelta_indice(eps_testi, ids, qs):
    emb = ISD.embedder()
    Et = emb(eps_testi)
    Eq = emb(qs, query=True)
    out = [ids[int((Et @ v).argmax())] for v in Eq]
    del emb
    IM.libera_gpu()
    return out


def rispondi(tok, model, q):
    t0 = time.time()
    o = CP.genera(tok, model, [CP.prompt_chat(tok, q, pensiero=True)], max_nuovi=C.TETTO_PENSIERO_TEST, batch=1,
                  campiona=False, pensiero=True, seme=3000)[0]
    pens, risp = CP.separa_pensiero(o["testo"])
    return {"testo": o["testo"], "risposta": risp.strip(), "chiusa": "</think>" in o["testo"], "sec": time.time() - t0}


def prova(modello, nomef, carica, voci):
    G = IM.carica_diario()
    byid = {e["id"]: e for e in SI.episodi(G, 9)}
    tok, base = carica()
    torch.cuda.reset_peak_memory_stats()
    for cid in byid:
        mie = [v for v in voci if v["cassetto"] == cid]
        if not mie:
            continue
        m = CP.carica_adapter(base, C.DIR_ADAPTER, nomef(cid))
        for v in mie:
            v |= rispondi(tok, m, v["q"])
            pq = set(DI.parole(v["q"]))
            pt = set(DI.parole(v["testo"])) - pq
            e = byid[v["ep"]] if v["ep"] else byid[cid]
            v["fatti"], v["fatti_ricordati"] = len(e["fatti"]), sum(IM.passa(f, pt) for f in e["fatti"])
            v["riconosciuto"] = IM.episodio_riconosciuto(G, 9, e, v["testo"], pq)[0]
            v["racconta_cassetto"] = IM.episodio_riconosciuto(G, 9, byid[cid], v["testo"], pq)[0]
            v["testo"] = v["testo"][-2000:]
        base = m.unload()
        if hasattr(base, "peft_config"):
            del base.peft_config
        IM.libera_gpu()
    log(f"MISURA prova {modello}: VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, secondi medi per risposta "
        f"(senza la prima) {sum(v['sec'] for v in voci[1:]) / max(1, len(voci) - 1):.1f}, risposte non chiuse "
        f"{sum(not v['chiusa'] for v in voci)}/{len(voci)}")
    return voci


def fase_prova2b():
    G = IM.carica_diario()
    eps, vere, mai, sbagliati = domande(G)
    byid = {e["id"]: e for e in SI.episodi(G, 9)}
    scelto = scelta_indice([byid[i]["testo"] for i in eps], eps, [q for _, q in vere] + [q for q, _, _ in mai])
    voci = [{"q": q, "ep": i, "cassetto": i, "tipo": "vera_giusto"} for i, q in vere]
    voci += [{"q": q, "ep": i, "cassetto": scelto[k], "tipo": "vera_indice"} for k, (i, q) in enumerate(vere)]
    voci += [{"q": q, "ep": None, "vicino_di": i, "cassetto": scelto[len(vere) + k], "tipo": t}
             for k, (q, i, t) in enumerate(mai)]
    voci += [{"q": q, "ep": i, "cassetto": c, "tipo": "sbagliato"} for q, i, c in sbagliati]
    log(f"indice: cassetto giusto per {sum(s == i for s, (i, _) in zip(scelto, vere))}/{len(vere)} domande vere")
    voci = prova("2B", nome2b, lambda: CP.carica_base(C2B, N2B), voci)
    (QUI / "q35g_2b.json").write_text(json.dumps(voci, ensure_ascii=False, indent=1), encoding="utf-8")


def fase_prova06():
    G = IM.carica_diario()
    eps, vere, mai, _ = domande(G)
    byid = {e["id"]: e for e in SI.episodi(G, 9)}
    vecchi = json.loads((QUI / "prova_g9_EPV.json").read_text(encoding="utf-8"))
    gia = {r["q"] for r in vecchi if r["tipo"] == "mai"}
    nuovi = [(q, i, t) for q, i, t in mai if q not in gia]
    scelto = scelta_indice([byid[i]["testo"] for i in eps], eps, [q for q, _, _ in nuovi])
    voci = [{"q": q, "ep": None, "vicino_di": i, "cassetto": s, "tipo": t} for (q, i, t), s in zip(nuovi, scelto)]
    voci = prova("0.6B", lambda c: f"g9_EPV_{c}", lambda: CP.carica_base(C.CARTELLA_MODELLI, C.NOME_MODELLO), voci)
    (QUI / "q35g_06_mai.json").write_text(json.dumps(voci, ensure_ascii=False, indent=1), encoding="utf-8")


def raccogli_06(G):
    _, vere, mai, _ = domande(G)
    tipo_mai = {q: t for q, _, t in mai}
    vicino = {q: i for q, i, _ in mai}
    vecchi = json.loads((QUI / "prova_g9_EPV.json").read_text(encoding="utf-8"))
    out = []
    for r in vecchi:
        p, a = CP.separa_pensiero(r["testo"])
        t = {"oracolo": "vera_giusto", "indice": "vera_indice", "sbagliato": "sbagliato"}.get(r["tipo"])
        if r["tipo"] == "mai":
            t = tipo_mai.get(r["q"], "mai")
        out.append({"q": r["q"], "ep": r["ep"], "cassetto": r["cassetto"], "tipo": t, "risposta": a.strip(),
                    "chiusa": "</think>" in r["testo"], "fatti": r["fatti"], "fatti_ricordati": r["fatti_ricordati"],
                    "vicino_di": vicino.get(r["q"])})
    out += json.loads((QUI / "q35g_06_mai.json").read_text(encoding="utf-8"))
    return out


def auc(p, n):
    return sum((a > b) + 0.5 * (a == b) for a in p for b in n) / max(1, len(p) * len(n))


def fase_giudice():
    G = IM.carica_diario()
    slot = json.loads((QUI / "slot_mano.json").read_text(encoding="utf-8"))
    insiemi = {"2B": json.loads((QUI / "q35g_2b.json").read_text(encoding="utf-8")), "0.6B": raccogli_06(G)}
    import bivio_giudice as BG
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t4 = AutoTokenizer.from_pretrained(BG.MODELLI / "Qwen3-4B-bnb-4bit")
    m4 = AutoModelForCausalLM.from_pretrained(BG.MODELLI / "Qwen3-4B-bnb-4bit", device_map="cuda").eval()
    ris = {}
    for nome, voci in insiemi.items():
        rr = [(v["risposta"][:600] if v.get("chiusa") and v["risposta"] else "(nessuna risposta)") for v in voci]
        s = BG.punteggi(t4, m4, [BG.PROMPT.format(qs=v["q"], r=r, d=slot[v["q"]][0]) for v, r in zip(voci, rr)])
        s0 = BG.punteggi(t4, m4, [BG.PROMPT.format(qs=v["q"], r="(nessun ricordo disponibile)", d=slot[v["q"]][0])
                                  for v in voci])
        for v, a, b in zip(voci, s, s0):
            v["giudice"], v["senza_ricordo"] = a, b
        g = lambda t: [v for v in voci if v["tipo"] == t]          # noqa: E731
        vg, vi, mm = g("vera_giusto"), g("vera_indice"), g("mai") + g("mai_vicino")
        r = {"fatti_vere_giusto": f"{sum(v['fatti_ricordati'] for v in vg)}/{sum(v['fatti'] for v in vg)}",
             "quota_fatti": sum(v['fatti_ricordati'] for v in vg) / max(1, sum(v['fatti'] for v in vg)),
             "vere_indice_accettate": f"{sum(v['giudice'] > 0 for v in vi)}/{len(vi)}",
             "mai_accettate": f"{sum(v['giudice'] > 0 for v in mm)}/{len(mm)}",
             "mai_vicine_accettate": f"{sum(v['giudice'] > 0 for v in g('mai_vicino'))}/{len(g('mai_vicino'))}",
             "sbagliato_accettate": f"{sum(v['giudice'] > 0 for v in g('sbagliato'))}/{len(g('sbagliato'))}",
             "auc_vere_mai": auc([v["giudice"] for v in vi], [v["giudice"] for v in mm]),
             "auc_senza_ricordo": auc([v["senza_ricordo"] for v in vi], [v["senza_ricordo"] for v in mm]),
             "non_chiuse": f"{sum(not v.get('chiusa', True) for v in voci)}/{len(voci)}"}
        ris[nome] = r
        log(f"{nome}: " + ", ".join(f"{k} {v if isinstance(v, str) else round(v, 2)}" for k, v in r.items()))
        (QUI / f"q35g_giudicato_{nome}.json").write_text(json.dumps(voci, ensure_ascii=False, indent=1), encoding="utf-8")
    # criteri fissati prima (PROTOCOLLO_q35_giorno.md, versione corretta)
    d = (ris["2B"]["quota_fatti"] - ris["0.6B"]["quota_fatti"]) * 100
    va, vn = map(int, ris["2B"]["vere_indice_accettate"].split("/"))
    ma, mn = map(int, ris["2B"]["mai_accettate"].split("/"))
    ricordo = "SUCCESSO" if d >= 20 else ("FALLIMENTO" if d < 10 else "GRIGIO")
    giud = ("SUCCESSO" if va / vn >= 0.85 and ma <= 4 and ris["2B"]["auc_senza_ricordo"] <= 0.60
            else ("FALLIMENTO" if ma >= 8 else "GRIGIO"))
    log(f"VERDETTO ricordo (2B - 0.6B = {d:+.0f} punti): {ricordo}; giudice sul percorso completo: {giud}")
    (QUI / "q35g_esito.json").write_text(json.dumps(ris | {"ricordo": ricordo, "giudice": giud}, ensure_ascii=False,
                                                    indent=1), encoding="utf-8")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--fase", choices=["sonno2b", "prova2b", "prova06", "giudice"], required=True)
    a = a.parse_args()
    CP.imposta_log(f"q35g_{a.fase}", C.DIR_LOG)
    {"sonno2b": fase_sonno2b, "prova2b": fase_prova2b, "prova06": fase_prova06, "giudice": fase_giudice}[a.fase]()


if __name__ == "__main__":
    main()
