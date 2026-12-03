# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Cassetti su Qwen3.5-2B contro Qwen3-0.6B (1/12/2026). Stesso sonno "indizi vari" di sonno_indizi.py.

3 episodi del giorno 9 coinvolti nei "ricordi vicini": G09-A-661 (cataratta), G09-B-768 (carte), G09-E-595 (orecchino).
Fasi:
  --fase sonno  un cassetto per processo (esce con 10 finche' ne mancano), stessi passi, rank, lr e ripasso dello 0.6B.
  --fase prova  per ogni episodio: le 2 domande vere col cassetto giusto + l'evento mai accaduto che il g9 manda a quel
                cassetto (ginocchio, scacchi, portafoglio); pensiero fino a C.TETTO_PENSIERO_TEST, greedy.
                Misure: fatti ricordati, episodio riconosciuto, secondi per risposta; poi giudice Qwen3-4B a 4 bit
                (stesso prompt del bivio) sul dettaglio affermato contro la risposta.
Confronto: lo 0.6B sugli stessi episodi e domande e' in prova_g9_EPV.json (oracolo e mai).
Nota Qwen3.5: il prompt col pensiero finisce gia' con "<think>\n", quindi lo si toglie dall'inizio del bersaglio.
"""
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

CARTELLA = r"models/Qwen3.5-2B"
NOME = "15852e8c16360a2fea060d615a32b45270f8a8fc"
EPISODI = ["G09-A-661", "G09-B-768", "G09-E-595"]
MAI = {"G09-A-661": "Cosa ha detto mamma sull'intervento al ginocchio di papà?",
       "G09-B-768": "Chi ha vinto a scacchi tra Tommaso e Nicola?",
       "G09-E-595": "Dove ho trovato il portafoglio del paziente del letto 12?"}


def nome_cass(eid):
    return f"g9_Q35_{eid}"


def fase_sonno():
    tok, base = CP.carica_base(CARTELLA, NOME)
    G = IM.carica_diario()
    chiavi = json.loads((QUI / "chiavi_Qwen3-1.7B.json").read_text(encoding="utf-8"))
    C.DIR_RISULTATI = QUI / "ripasso_q35"            # ripasso generico generato dal 2B stesso, nel suo formato
    C.DIR_RISULTATI.mkdir(exist_ok=True)
    gen = IM.generici(tok, base)
    rip, _ = CP.tokenizza_coppie(tok, [tuple(c) for c in gen], C.MAX_LEN)
    eps = {e["id"]: e for e in SI.episodi(G, 9)}
    for eid in EPISODI:
        if CP.percorso_adapter(C.DIR_ADAPTER, nome_cass(eid)).exists():
            continue
        cp = []
        for p, t in SI.coppie(tok, G, eps[eid], chiavi):
            if p.endswith("<think>\n") and t.startswith("<think>\n"):
                t = t[len("<think>\n"):]
            cp.append((p, t))
        dati, _ = CP.tokenizza_coppie(tok, cp, C.MAX_LEN)
        k = C.ESEMPI_DIARIO_PER_PASSO
        rng = random.Random(DI.h("ep", eid))
        seq = [([i % len(dati) for i in range(p * k, p * k + k)], [rng.randrange(len(rip)) for _ in range(k)])
               for p in range(SI.PASSI)]
        t0 = time.time()
        _, stat = CP.sonno(tok, base, dati, rip, seq, nome_cass(eid), C.DIR_ADAPTER, rank=C.RANK, alpha=C.ALPHA,
                           dropout=C.DROPOUT, lr=C.LR, micro=2, taglio=C.TAGLIO, seme=1)
        log(f"sonno {nome_cass(eid)} in {time.time() - t0:.0f} s, statistiche {stat}")
        if any(not CP.percorso_adapter(C.DIR_ADAPTER, nome_cass(x)).exists() for x in EPISODI):
            raise SystemExit(10)
    log("cassetti Qwen3.5-2B pronti")


def fase_prova():
    G = IM.carica_diario()
    eps = {e["id"]: e for e in SI.episodi(G, 9)}
    D = ISD.DOMANDE["g9"]
    slot = json.loads((QUI / "slot_mano.json").read_text(encoding="utf-8"))
    prove = [{"q": q, "ep": i, "tipo": "vera"} for i, q in D["vere"] if i in EPISODI] + \
            [{"q": q, "ep": i, "tipo": "mai"} for i, q in MAI.items()]
    tok, base = CP.carica_base(CARTELLA, NOME)
    for eid in EPISODI:
        m = CP.carica_adapter(base, C.DIR_ADAPTER, nome_cass(eid))
        for p in [p for p in prove if p["ep"] == eid]:
            t0 = time.time()
            o = CP.genera(tok, m, [CP.prompt_chat(tok, p["q"], pensiero=True)], max_nuovi=C.TETTO_PENSIERO_TEST,
                          batch=1, campiona=False, pensiero=True, seme=3000)[0]
            pq = set(DI.parole(p["q"]))
            pt = set(DI.parole(o["testo"])) - pq
            e = eps[eid]
            p["sec"] = round(time.time() - t0, 1)
            p["fatti"], p["fatti_ricordati"] = len(e["fatti"]), sum(IM.passa(f, pt) for f in e["fatti"])
            p["riconosciuto"] = IM.episodio_riconosciuto(G, 9, e, o["testo"], pq)[0]
            pens, risp = CP.separa_pensiero(o["testo"])
            p["valore"] = (risp or pens[-300:]).strip()[:300]
            p["testo"] = o["testo"][-1500:]
            log(f"{p['tipo']:4s} {eid}: fatti {p['fatti_ricordati']}/{p['fatti']}, riconosciuto {p['riconosciuto']}, "
                f"{p['sec']} s | {p['valore'][:100]!r}")
        base = m.unload()
        if hasattr(base, "peft_config"):
            del base.peft_config
        IM.libera_gpu()
    picco = torch.cuda.max_memory_allocated() / 2**30
    del base
    IM.libera_gpu()
    # giudice Qwen3-4B a 4 bit, stesso prompt del bivio
    import bivio_giudice as BG
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t4 = AutoTokenizer.from_pretrained(BG.MODELLI / "Qwen3-4B-bnb-4bit")
    m4 = AutoModelForCausalLM.from_pretrained(BG.MODELLI / "Qwen3-4B-bnb-4bit", device_map="cuda").eval()
    s = BG.punteggi(t4, m4, [BG.PROMPT.format(qs=p["q"], r=p["valore"], d=slot[p["q"]][0]) for p in prove])
    for p, x in zip(prove, s):
        p["giudice_4B"] = x
    for t in ("vera", "mai"):
        v = [p for p in prove if p["tipo"] == t]
        log(f"Qwen3.5-2B {t}: fatti {sum(p['fatti_ricordati'] for p in v)}/{sum(p['fatti'] for p in v)}, riconosciuti "
            f"{sum(p['riconosciuto'] for p in v)}/{len(v)}, giudice 4B accetta {sum(p['giudice_4B'] > 0 for p in v)}/{len(v)}, "
            f"sec medi {sum(p['sec'] for p in v) / len(v):.0f}")
    # confronto con lo 0.6B sulle stesse domande
    vecchi = json.loads((QUI / "prova_g9_EPV.json").read_text(encoding="utf-8"))
    for t, tt in (("vera", "oracolo"), ("mai", "mai")):
        qs = {p["q"] for p in prove if p["tipo"] == t}
        v = [r for r in vecchi if r["tipo"] == tt and r["q"] in qs]
        log(f"Qwen3-0.6B {t} (stesse domande): fatti {sum(r['fatti_ricordati'] for r in v)}/{sum(r['fatti'] for r in v)}, "
            f"riconosciuti {sum(r['riconosciuto'] for r in v)}/{len(v)}")
    log(f"picco VRAM nella prova {picco:.1f} GB")
    (QUI / "prova_q35.json").write_text(json.dumps(prove, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--fase", choices=["sonno", "prova"], required=True)
    a = a.parse_args()
    CP.imposta_log(f"q35_{a.fase}", C.DIR_LOG)
    fase_sonno() if a.fase == "sonno" else fase_prova()


if __name__ == "__main__":
    main()
