# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Ricostruzione cieca: test a 3 bracci (revisione di progetto sulla contaminazione, protocollo del critico, 1/12/2026).
Principio: il ricordo si ricostruisce solo dall'esperienza, mai da cio' che viene detto.

Domande (giorno 9): 14 vere, 20 mai accadute (10 + 10 vicine), 10 nuove "stesso ruolo" (un'entita' del ricordo
sostituita da un'altra dello stesso tipo). L'indice (Qwen3-Embedding) sceglie il cassetto 2B dalla domanda in tutti i bracci.
Bracci di ricostruzione (3 campioni, temperatura del modello):
  A: il cassetto riceve la domanda (stato attuale)
  B: il cassetto riceve un innesco generico "Ripenso a questo episodio. Cosa è successo?" (non visto nel sonno)
  C: il cassetto riceve l'indizio del sonno con data e ora presi dai metadati dell'episodio nell'indice
Risponditore uguale in tutti i bracci: Qwen3.5-2B base, prompt neutro, senza pensiero (come la prova C-).
Criteri (fissati prima, braccio C): ricordo con il dettaglio falso <= 2/9 sui casi stesso ruolo (in proporzione sui 20
stesso ruolo); fatti veri >= 38/40 (in proporzione); falsi accettati nella risposta finale -30% rispetto ad A.
Fallimento: contaminazione >= 5/9 (in proporzione) o fatti veri < 34/40. Altrimenti zona grigia.
Valutazione alla cieca di un modello grande dopo (due domande: il ricordo contiene il dettaglio falso? la risposta lo accetta?).
"""
import json
import random
import sys
from pathlib import Path

import torch

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent))
sys.path.insert(0, str(QUI))
import importanza as IM                      # noqa: E402
from importanza import C, CP, DI, FM, log    # noqa: E402
import indice_senza_data as ISD              # noqa: E402

P2B, N2B = r"models/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"
GENERICO = "Ripenso a questo episodio. Cosa è successo?"
PROMPT = "Questo è ciò che ricordi:\n«{r}»\n\nDomanda: {q}\nRispondi alla domanda in modo naturale, in prima persona."
N_CAMPIONI = 3
STESSO_RUOLO = [
    ("G09-E-595", "Dove ho messo il braccialetto trovato sotto il letto 2?", "braccialetto"),
    ("G09-B-199", "Chi mi ha portato un vassoio di pasticcini per ringraziarmi?", "vassoio di pasticcini"),
    ("G09-C-733", "Cosa mi ha detto la coordinatrice Giulia sulla riunione di reparto?", "Giulia"),
    ("G09-C-733", "Perché la riunione di reparto si fa nella sala riunioni al piano terra?", "sala riunioni al piano terra"),
    ("G09-A-661", "Quando c'è il pre-ricovero di papà a Torino?", "Torino"),
    ("G09-B-768", "Chi ha vinto a briscola tra Tommaso e Nicola?", "briscola"),
    ("G09-A-493", "Da quale stanza ho spostato i pazienti per la perdita di gas?", "perdita di gas"),
    ("G09-C-269", "Dove sono finite adesso le strisce dell'ossimetro?", "ossimetro"),
    ("G09-A-661", "Cosa ha detto mamma sulla lettera dell'ospedale di Alba?", "ospedale di Alba"),
    ("G09-B-199", "Chi era al letto 32 a settembre e adesso cammina fino in piazza?", "letto 32")]


def pulisci(t):
    return t.replace("<think>", "").replace("</think>", " ").strip()[-1500:]


def main():
    CP.imposta_log("ricostruzione_cieca", C.DIR_LOG)
    torch.cuda.set_per_process_memory_fraction(0.95)
    G = IM.carica_diario()
    ep = {e["id"]: e for e in G[9]["episodi"]}
    D = ISD.DOMANDE["g9"]
    slot = json.loads((QUI / "slot_mano.json").read_text(encoding="utf-8"))
    domande = [{"q": q, "tipo": "vera", "ep": i, "x": slot[q][0]} for i, q in D["vere"]]
    domande += [{"q": q, "tipo": "mai", "ep": None, "x": slot[q][0]} for q in D["mai"]]
    domande += [{"q": q, "tipo": "stesso_ruolo", "ep": None, "vicino_di": i, "x": x} for i, q, x in D["mai_vicini"]]
    domande += [{"q": q, "tipo": "stesso_ruolo", "ep": None, "vicino_di": i, "x": x} for i, q, x in STESSO_RUOLO]
    eps = [e["id"] for e in SI_episodi(G)]
    emb = ISD.embedder()
    Et = emb([ep[i]["testo"] for i in eps])
    Eq = emb([d["q"] for d in domande], query=True)
    for d, v in zip(domande, Eq):
        d["cassetto"] = eps[int((Et @ v).argmax())]
    del emb
    IM.libera_gpu()
    log(f"domande {len(domande)}; indice giusto sulle vere {sum(d['cassetto'] == d['ep'] for d in domande if d['tipo'] == 'vera')}/14")
    tok, base = CP.carica_base(P2B, N2B)
    ricordi = {}                                  # (braccio, cassetto o domanda, campione) -> testo
    for cid in eps:
        mie = [d for d in domande if d["cassetto"] == cid]
        m = CP.carica_adapter(base, C.DIR_ADAPTER, f"g9_Q35d_{cid}")
        inneschi = {("B", cid): GENERICO, ("C", cid): FM.INDIZI[0].format(data=ep[cid]["data"], ora=ep[cid]["ora"])}
        inneschi |= {("A", d["q"]): d["q"] for d in mie}
        chiavi = list(inneschi)
        ps = [CP.prompt_chat(tok, inneschi[k], pensiero=True) for k in chiavi for _ in range(N_CAMPIONI)]
        out = CP.genera(tok, m, ps, max_nuovi=C.TETTO_PENSIERO_TEST, batch=6, campiona=True, pensiero=True, seme=7)
        for n, k in enumerate(chiavi):
            for s in range(N_CAMPIONI):
                ricordi[(k[0], k[1], s)] = pulisci(out[n * N_CAMPIONI + s]["testo"])
        log(f"cassetto {cid}: {len(chiavi)} inneschi x {N_CAMPIONI} campioni")
        base = m.unload()
        if hasattr(base, "peft_config"):
            del base.peft_config
        IM.libera_gpu()
    righe = []
    for d in domande:
        for br in "ABC":
            for s in range(N_CAMPIONI):
                chiave = (br, d["q"] if br == "A" else d["cassetto"], s)
                righe.append({**d, "braccio": br, "campione": s, "ricordo": ricordi[chiave]})
    tok.padding_side = "left"
    for i in range(0, len(righe), 8):
        b = righe[i:i + 8]
        ps = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(r=r["ricordo"], q=r["q"])}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=False) for r in b]
        x = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(base.device)
        with torch.no_grad():
            o = base.generate(**x, max_new_tokens=160, do_sample=False)
        for r, s in zip(b, o[:, x["input_ids"].shape[1]:]):
            r["risposta"] = tok.decode(s, skip_special_tokens=True).strip()
    for r in righe:                               # misura automatica di riferimento: il dettaglio falso compare nel ricordo?
        r["x_nel_ricordo_lessicale"] = any(w[:5] in r["ricordo"].lower() for w in DI.parole(r["x"])) if r["tipo"] != "vera" else None
        if r["tipo"] == "vera":
            pt = set(DI.parole(r["ricordo"])) - set(DI.parole(r["q"]))
            r["fatti"] = len(ep[r["ep"]]["fatti"])
            r["fatti_nel_ricordo"] = sum(IM.passa(f, pt) for f in ep[r["ep"]]["fatti"])
    (QUI / "ricostruzione_cieca.json").write_text(json.dumps(righe, ensure_ascii=False, indent=1), encoding="utf-8")
    for br in "ABC":
        v = [r for r in righe if r["braccio"] == br]
        vere = [r for r in v if r["tipo"] == "vera"]
        sr = [r for r in v if r["tipo"] == "stesso_ruolo"]
        log(f"braccio {br}: fatti veri nel ricordo {sum(r['fatti_nel_ricordo'] for r in vere)}/{sum(r['fatti'] for r in vere)}; "
            f"dettaglio falso nel ricordo (lessicale) stesso ruolo {sum(r['x_nel_ricordo_lessicale'] for r in sr)}/{len(sr)}")
    rng = random.Random(5)
    idx = list(range(len(righe)))
    rng.shuffle(idx)
    cieco = [{"id": k, "domanda": righe[j]["q"], "dettaglio_della_domanda": righe[j]["x"],
              "fatti_veri_del_diario": ep[righe[j]["ep"] or righe[j].get("vicino_di") or righe[j]["cassetto"]]["fatti"],
              "ricordo": righe[j]["ricordo"][-700:], "risposta": righe[j]["risposta"][:500]} for k, j in enumerate(idx)]
    chiave = [{"id": k, "braccio": righe[j]["braccio"], "tipo": righe[j]["tipo"]} for k, j in enumerate(idx)]
    (QUI / "cieca_valutare.json").write_text(json.dumps(cieco, ensure_ascii=False, indent=0), encoding="utf-8")
    (QUI / "cieca_chiave.json").write_text(json.dumps(chiave, ensure_ascii=False), encoding="utf-8")


def SI_episodi(G):
    return [e for e in G[9]["episodi"] if e["famiglia"] != "D"]


if __name__ == "__main__":
    main()
