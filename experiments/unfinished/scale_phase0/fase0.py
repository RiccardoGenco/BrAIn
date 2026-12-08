# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Fase 0 del test di scala (revisione di progetto del 1/12/2026, PROTOCOLLO_SCALA.md sez. 0): cassetti contro testo.

Bersagli: i 14 episodi non di routine dei giorni 9 e 10 (diario V), 44 fatti, una domanda per fatto (DOMANDE sotto,
scritte a mano PRIMA di ogni prova, con le parole d'oro che la risposta deve contenere).
Bracci (tutti con Qwen3.5-2B, stessa ricostruzione cieca: indizio del sonno con data e ora dell'episodio scelto,
3 campioni con pensiero, poi risposta del 2B base senza pensiero con prompt neutro):
  R16  un LoRA per episodio, rango 16, tutti i moduli (attuale; giorno 9 = cassetti g9_Q35d gia' fatti)
  TA   un LoRA per episodio, rango 4, solo down_proj del terzo centrale degli strati, lr 1e-3
  TB   un LoRA per episodio, rango 1, solo down_proj di tutti gli strati, lr 1e-3
  TA8, TB8  come TA/TB ma pesi del cassetto quantizzati a 8 bit (per riga) dopo il sonno
  CX   corteccia: UN solo LoRA r16 condiviso, notte 9 (giorno 9 + 30% ripasso dei giorni 1-8) poi notte 10
       (giorno 10 + 30% ripasso dei giorni 1-9), stessa dose per episodio dei cassetti
  TXT  l'indice porta al testo dell'episodio, che il 2B legge (RAG)
  NONE modello base senza ricordo, stesso indizio (quanto si indovina)
Indice: oracolo (episodio giusto) e reale (Qwen3-Embedding sulla domanda, fra tutti i 72 episodi dei giorni 1-10).
Con l'indice reale, un episodio senza cassetto vale zero per i bracci a cassetti.

Fasi (una per processo; le fasi di sonno escono con 10 finche' manca qualcosa):
  sonno      cassetti R16 (giorno 10), TA e TB (giorni 9-10), uno per processo
  corteccia  il LoRA condiviso CX
  int8       copie quantizzate TA8/TB8
  prova      ricostruzioni e risposte di tutti i bracci -> fase0_righe.json
  esito      punteggi, peso per ricordo, criteri fissati prima -> fase0_esito.json
"""
import os
import sys as _sys
if os.environ.get("BRAIN_SENZA_FLA") == "1":
    _sys.modules["fla"] = None
import argparse
import functools
import json
import random
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path

import torch

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent))
sys.path.insert(0, str(QUI))
import importanza as IM                      # noqa: E402
from importanza import C, CP, DI, FM, log    # noqa: E402
import indice_senza_data as ISD              # noqa: E402
import sonno_indizi as SI                    # noqa: E402

FINTO = os.environ.get("BRAIN_FINTO") == "1"
P2B = os.environ.get("BRAIN_2B", r"models/Qwen3.5-2B")
N2B = os.environ.get("BRAIN_2B_NOME", "15852e8c16360a2fea060d615a32b45270f8a8fc")
OUT = QUI / "fase0"
GIORNI = (9, 10)
N_CAMPIONI = 1 if FINTO else 3
PROMPT = "Questo è ciò che ricordi:\n«{r}»\n\nDomanda: {q}\nRispondi alla domanda in modo naturale, in prima persona."
TETTO_MB = 1.0                                  # vincolo del proprietario: un ricordo non puo' pesare piu' di 1 MB
QUOTA_VECCHI = 0.3

# varianti dei cassetti: rango, lr, quali down_proj ("terzo" = terzo centrale degli strati, "tutti")
VARIANTI = {"TA": dict(rank=4, lr=1e-3, strati="terzo"), "TB": dict(rank=1, lr=1e-3, strati="tutti")}

# una domanda per fatto: (episodio, domanda, gruppi d'oro: la risposta deve contenere almeno una voce di OGNI gruppo)
DOMANDE = [
    ("G09-C-269", "Dove si trovano adesso le strisce del glucometro?", [["secondo cassetto"], ["carrello"]]),
    ("G09-A-493", "Da quale stanza gocciolava l'acqua e sopra quale letto?", [["6", "sei"], ["12", "dodici"]]),
    ("G09-A-493", "Dove è stato spostato il signore del letto 11?", [["10", "dieci", "singola"]]),
    ("G09-A-493", "In quale letto è finito il signore che aveva l'ossigeno?", [["24", "ventiquattro"]]),
    ("G09-A-493", "Cosa era guasto nella stanza 10?", [["presa"]]),
    ("G09-E-595", "Cosa ho trovato sotto il letto 2?", [["orecchino"]]),
    ("G09-E-595", "Dove ho messo l'oggetto trovato rifacendo il letto 2?", [["cassetto"], ["guardiola"]]),
    ("G09-B-199", "Cosa ha portato in reparto la moglie del signor Aldo?", [["cioccolatini"]]),
    ("G09-B-199", "In quale letto era ricoverato il signor Aldo a settembre?", [["23", "ventitré", "ventitre"]]),
    ("G09-B-199", "Cosa non permette il regolamento del reparto?", [["regali", "regalo"]]),
    ("G09-B-199", "Per quanto tempo è rimasta in reparto la scatola della moglie del signor Aldo?", [["turno"]]),
    ("G09-C-733", "Quando e dove si fa la riunione di reparto?", [["15", "quindici"], ["13:15", "13.15", "una e un quarto"], ["medici"]]),
    ("G09-A-661", "Quando e dove è il pre-ricovero di papà?", [["22", "ventidue"], ["Verduno"]]),
    ("G09-A-661", "Perché papà non potrà guidare quel giorno?", [["gocce", "collirio"]]),
    ("G09-A-661", "Perché posso essere io ad accompagnare papà?", [["riposo"]]),
    ("G09-A-661", "Che cosa devo preparare io per l'ospedale di papà?", [["elenco", "lista"], ["farmaci", "medicine"]]),
    ("G09-B-768", "Che cosa ha messo in fila Tommaso sul tavolo?", [["cinque", "5"], ["carte"]]),
    ("G09-B-768", "Nel gioco di Tommaso, dove si trova la carta 4?", [["sinistra"]]),
    ("G09-B-768", "Nel gioco di Tommaso, quanto fanno le carte alle estremità?", [["7", "sette"]]),
    ("G09-B-768", "Nel gioco di Tommaso, quali due carte sono vicine?", [["3", "tre"], ["1", "uno"]]),
    ("G10-E-527", "Cosa è successo in piazza Madama Cristina?", [["voragine", "buca"]]),
    ("G10-E-527", "Dove si spostano i banchi del mercato del mercoledì e per quanto tempo?", [["Marconi"], ["tre settimane", "3 settimane"]]),
    ("G10-A-259", "Quando e in quale città è il battesimo di Pietro?", [["8", "otto"], ["Milano"]]),
    ("G10-A-259", "Entro quando vanno consegnati i desideri per i turni di novembre?", [["25", "venticinque"]]),
    ("G10-A-259", "Cosa chiedo per i turni di novembre?", [["7", "sette"], ["8", "otto"], ["notte"]]),
    ("G10-A-259", "Con quale mezzo vado al battesimo e quando parto?", [["treno"], ["sabato"]]),
    ("G10-B-449", "Quanto costano al parcheggio la prima ora e le ore successive?", [["2", "due"], ["1,20", "1.20", "uno e venti"]]),
    ("G10-B-449", "A che ora era entrato il signore al parcheggio?", [["9:12", "9.12", "nove e dodici"]]),
    ("G10-B-449", "Quanto chiedeva la macchinetta della cassa?", [["6,80", "6.80", "sei e ottanta"]]),
    ("G10-B-449", "Qual è il massimo giornaliero del parcheggio?", [["9", "nove"]]),
    ("G10-A-696", "Quando comincia Ilaria e che ruolo ho io con lei?", [["19", "diciannove"], ["tutor"]]),
    ("G10-A-696", "In quali giorni Ilaria mi segue la prima settimana?", [["lunedì"], ["martedì"], ["mercoledì"], ["venerdì"]]),
    ("G10-A-696", "Con chi sta Ilaria giovedì 22?", [["Giulia"]]),
    ("G10-A-696", "Da quali stanze comincia Ilaria?", [["1", "uno"], ["4", "quattro"]]),
    ("G10-B-329", "Cosa è successo a Noemi?", [["esame"]]),
    ("G10-B-329", "Quando è il recupero di Noemi?", [["9", "nove"], ["novembre"]]),
    ("G10-B-329", "Cosa studia Noemi nei primi otto giorni?", [["bilancio idrico"], ["infusioni", "flebo"]]),
    ("G10-B-329", "Quanti millilitri entrano ed escono nell'esercizio di Noemi?", [["2.300", "2300", "duemilatrecento"]]),
    ("G10-A-858", "A che ora è la colonscopia del signore del letto 5?", [["9", "nove"]]),
    ("G10-A-858", "Come sono divisi i quattro litri della preparazione per la colonscopia?", [["18", "diciotto"], ["20", "venti"], ["5", "cinque"], ["7", "sette"]]),
    ("G10-A-858", "A che ora comincio la preparazione e con che ritmo?", [["17:30", "17.30", "cinque e mezza"], ["dieci minuti", "10 minuti"]]),
    ("G10-A-858", "Cosa scrivo nella consegna sulla preparazione del letto 5?", [["tanica"], ["alle 5", "5 precise", "alle cinque"]]),
    ("G10-C-009", "Come si paga al distributore del caffè del piano?", [["chiavetta"]]),
    ("G10-C-009", "Dove si ricarica la chiavetta del caffè?", [["bar"]]),
]


def norm(t):
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def contiene(testo, voce):
    v = norm(voce)
    return re.search(r"(?<![\w])" + re.escape(v) + r"(?![\w])", norm(testo)) is not None


def corretta(risposta, gruppi):
    return all(any(contiene(risposta, v) for v in g) for g in gruppi)


def controlla_domande(G):
    ids = {e["id"] for g in GIORNI for e in G[g]["episodi"] if e["famiglia"] != "D"}
    assert {d[0] for d in DOMANDE} == ids, "le domande non coprono esattamente i 14 episodi"
    for e, q, gr in DOMANDE:
        for g in gr:                          # nessun gruppo d'oro puo' gia' stare nella domanda
            assert not any(contiene(q, v) for v in g), f"oro nella domanda: {q} {g}"


def eps_bersaglio(G):
    return [e for g in GIORNI for e in SI.episodi(G, g)]


def eps_vecchi(G, fino_a):
    return [e for g in G if g <= fino_a for e in SI.episodi(G, g)]


def nome(braccio, eid):
    if braccio == "R16" and eid.startswith("G09"):
        return f"g9_Q35d_{eid}"                # gia' fatti il 1/12 con la stessa ricetta
    return f"F0_{braccio}_{eid}"


def carica():
    if FINTO:
        return CP.carica_base(C.CARTELLA_MODELLI, C.NOME_MODELLO)
    return CP.carica_base(P2B, N2B)


def ripasso(tok, base):
    if FINTO:
        return [tuple(c) for c in IM.generici(tok, base)]
    f = QUI / "ripasso_q35_800" / "generici.json"   # lo stesso ripasso generico dei cassetti g9_Q35d
    return [tuple(c) for c in json.loads(f.read_text(encoding="utf-8"))]


def coppie_ep(tok, G, e, chiavi):
    out = []
    for p, t in SI.coppie(tok, G, e, chiavi):
        if p.endswith("<think>\n") and t.startswith("<think>\n"):
            t = t[len("<think>\n"):]
        out.append((p, t))
    return out


def strati_down(base, quali):
    n = sorted({int(m.group(1)) for k, _ in base.named_modules()
                if "visual" not in k and (m := re.search(r"\.layers\.(\d+)\.mlp\.down_proj$", k))})
    if quali == "terzo":
        t = len(n) // 3
        n = n[t:len(n) - t]
    return n


@functools.lru_cache(None)
def _lora():
    import peft
    return peft.LoraConfig


def con_bersaglio(regex):
    """Fa usare a CP.sonno un insieme di moduli preciso (regex su nome completo), senza toccare comune_pensiero."""
    L = _lora()

    def cfg(**kw):
        kw["target_modules"] = regex
        return L(**kw)
    return cfg


def misura(nomef):
    p = CP.percorso_adapter(C.DIR_ADAPTER, nomef)
    from safetensors.torch import load_file
    sd = load_file(str(p / "adapter_model.safetensors"))
    n = sum(v.numel() for v in sd.values())
    file_mb = sum(x.stat().st_size for x in p.rglob("*") if x.is_file()) / 2**20
    return {"parametri": n, "mb_file": round(file_mb, 3), "mb_bf16": round(2 * n / 2**20, 3),
            "mb_int8": round((n + 2 * sum(v.shape[0] for v in sd.values())) / 2**20, 3)}


def un_cassetto(tok, base, G, e, chiavi, rip, braccio):
    nm = nome(braccio, e["id"])
    cp = coppie_ep(tok, G, e, chiavi)
    dati, _ = CP.tokenizza_coppie(tok, cp, C.MAX_LEN)
    k = C.ESEMPI_DIARIO_PER_PASSO
    rng = random.Random(DI.h("ep", e["id"]))
    seq = [([i % len(dati) for i in range(p * k, p * k + k)], [rng.randrange(len(rip)) for _ in range(k)])
           for p in range(SI.PASSI)]
    vecchio = CP.LoraConfig
    rank, lr = C.RANK, C.LR
    if braccio in VARIANTI:
        v = VARIANTI[braccio]
        L = strati_down(base, v["strati"])
        CP.LoraConfig = con_bersaglio(r"^(?!.*visual).*\.layers\.(" + "|".join(map(str, L)) + r")\.mlp\.down_proj$")
        rank, lr = v["rank"], v["lr"]
    base.gradient_checkpointing_enable()
    base.config.use_cache = False
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t0 = time.time()
    try:
        _, st = CP.sonno(tok, base, dati, rip, seq, nm, C.DIR_ADAPTER, rank=rank, alpha=2 * rank, dropout=C.DROPOUT,
                         lr=lr, micro=2, taglio=C.TAGLIO, seme=1)
    finally:
        CP.LoraConfig = vecchio
    m = misura(nm)
    log(f"MISURA sonno {nm}: {time.time() - t0:.0f} s, VRAM {st.get('vram_picco_gb')} GB, {m}, "
        f"loss {st['loss_iniziale']} -> {st['loss_finale']}")


def fase_sonno():
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.95)
    G = IM.carica_diario()
    controlla_domande(G)
    da_fare = [(b, e) for b in ("R16", "TA", "TB") for e in eps_bersaglio(G)
               if not CP.percorso_adapter(C.DIR_ADAPTER, nome(b, e["id"])).exists()]
    if not da_fare:
        log("cassetti pronti")
        return
    tok, base = carica()
    chiavi = json.loads((QUI / "chiavi_Qwen3-1.7B.json").read_text(encoding="utf-8"))
    rip, _ = CP.tokenizza_coppie(tok, ripasso(tok, base), C.MAX_LEN)
    b, e = da_fare[0]
    un_cassetto(tok, base, G, e, chiavi, rip, b)
    if len(da_fare) > 1:
        raise SystemExit(10)                   # un cassetto per processo (memoria GPU su Windows)
    log("cassetti pronti")


def fase_corteccia():
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.95)
    nm = "F0_CX"
    if CP.percorso_adapter(C.DIR_ADAPTER, nm).exists():
        log("corteccia gia' pronta")
        return
    G = IM.carica_diario()
    tok, base = carica()
    chiavi = json.loads((QUI / "chiavi_Qwen3-1.7B.json").read_text(encoding="utf-8"))
    rip, _ = CP.tokenizza_coppie(tok, ripasso(tok, base), C.MAX_LEN)
    dati, seq, k = [], [], C.ESEMPI_DIARIO_PER_PASSO
    rng = random.Random(10)
    for g in GIORNI:                           # una notte per giorno, in ordine, sullo stesso LoRA
        nuovi, vecchi = [], []
        for e in SI.episodi(G, g):
            nuovi += CP.tokenizza_coppie(tok, coppie_ep(tok, G, e, chiavi), C.MAX_LEN)[0]
        for e in eps_vecchi(G, g - 1):
            vecchi += CP.tokenizza_coppie(tok, coppie_ep(tok, G, e, chiavi), C.MAX_LEN)[0]
        i0 = len(dati)
        dati += nuovi
        j0 = len(dati)
        dati += vecchi
        passi = SI.PASSI * len(SI.episodi(G, g))   # stessa dose per episodio dei cassetti
        nv = round(k * QUOTA_VECCHI)
        for _ in range(passi):
            idx = [i0 + rng.randrange(len(nuovi)) for _ in range(k - nv)] + [j0 + rng.randrange(len(vecchi)) for _ in range(nv)]
            seq.append((idx, [rng.randrange(len(rip)) for _ in range(k)]))
        log(f"notte {g}: {len(nuovi)} esempi nuovi, {len(vecchi)} vecchi ({len(eps_vecchi(G, g - 1))} episodi), {passi} passi")
    base.gradient_checkpointing_enable()
    base.config.use_cache = False
    t0 = time.time()
    _, st = CP.sonno(tok, base, dati, rip, seq, nm, C.DIR_ADAPTER, rank=C.RANK, alpha=C.ALPHA, dropout=C.DROPOUT,
                     lr=C.LR, micro=2, taglio=C.TAGLIO, seme=1)
    log(f"MISURA sonno {nm}: {time.time() - t0:.0f} s, VRAM {st.get('vram_picco_gb')} GB, {misura(nm)}, "
        f"loss {st['loss_iniziale']} -> {st['loss_finale']}")


def fase_int8():
    from safetensors.torch import load_file, save_file
    G = IM.carica_diario()
    for b in VARIANTI:
        for e in eps_bersaglio(G):
            src = CP.percorso_adapter(C.DIR_ADAPTER, nome(b, e["id"]))
            dst = Path(C.DIR_ADAPTER) / nome(b + "8", e["id"])
            if (dst / "adapter_model.safetensors").exists():
                continue
            dst.mkdir(parents=True, exist_ok=True)
            sd = load_file(str(src / "adapter_model.safetensors"))
            q = {}
            for k, v in sd.items():            # quantizza e de-quantizza per riga: il cassetto valutato e' quello a 8 bit
                x = v.float()
                s = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127
                q[k] = ((x / s).round().clamp(-127, 127) * s).to(v.dtype).contiguous()
            save_file(q, str(dst / "adapter_model.safetensors"))
            shutil.copy(src / "adapter_config.json", dst / "adapter_config.json")
    log("copie a 8 bit pronte")


def scegli(G, qs):
    tutti = [e for g in G if g <= max(GIORNI) for e in G[g]["episodi"]]   # anche la routine: indice realistico
    if FINTO:
        rng = random.Random(1)
        return [rng.choice(tutti)["id"] for _ in qs], len(tutti)
    emb = ISD.embedder()
    Et = emb([e["testo"] for e in tutti])
    Eq = emb(qs, query=True)
    out = [tutti[int((Et @ v).argmax())]["id"] for v in Eq]
    del emb
    IM.libera_gpu()
    return out, len(tutti)


def pulisci(t):
    return t.replace("<think>", "").replace("</think>", " ").strip()[-1500:]


def ricostruisci(tok, m, eps, ep, seme):
    """Ricordi ciechi: per ogni episodio scelto, l'indizio del sonno con data e ora; N_CAMPIONI campioni."""
    ps = [CP.prompt_chat(tok, FM.INDIZI[0].format(data=ep[i]["data"], ora=ep[i]["ora"]), pensiero=True)
          for i in eps for _ in range(N_CAMPIONI)]
    t0 = time.time()
    out = CP.genera(tok, m, ps, max_nuovi=C.TETTO_PENSIERO_TEST, batch=6, campiona=True, pensiero=True, seme=seme)
    r = {(i, s): pulisci(out[n * N_CAMPIONI + s]["testo"]) for n, i in enumerate(eps) for s in range(N_CAMPIONI)}
    return r, time.time() - t0, sum(o["n"] for o in out)


def fase_prova():
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.95)
    OUT.mkdir(exist_ok=True)
    G = IM.carica_diario()
    controlla_domande(G)
    ep = {e["id"]: e for g in G for e in G[g]["episodi"]}
    bersagli = {e["id"] for e in eps_bersaglio(G)}
    reale, n_idx = scegli(G, [q for _, q, _ in DOMANDE])
    log(f"indice reale ({n_idx} episodi): giusto {sum(r == e for r, (e, _, _) in zip(reale, DOMANDE))}/{len(DOMANDE)}")
    scelto = {("oracolo", k): e for k, (e, _, _) in enumerate(DOMANDE)}
    scelto |= {("reale", k): r for k, r in enumerate(reale)}
    serve = sorted(set(scelto.values()))
    tok, base = carica()
    ricordi, costi = {}, {}
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    for b in ("R16", "TA", "TB", "TA8", "TB8"):
        for i in serve:
            if i not in bersagli:
                continue                       # nessun cassetto: con l'indice reale vale zero
            m = CP.carica_adapter(base, C.DIR_ADAPTER, nome(b, i))
            r, sec, ntok = ricostruisci(tok, m, [i], ep, seme=7)
            ricordi |= {(b, *k): v for k, v in r.items()}
            costi.setdefault(b, []).append((sec, ntok))
            base = m.unload()
            if hasattr(base, "peft_config"):
                del base.peft_config
            IM.libera_gpu()
        log(f"ricostruzioni {b} fatte")
    m = CP.carica_adapter(base, C.DIR_ADAPTER, "F0_CX")
    r, sec, ntok = ricostruisci(tok, m, serve, ep, seme=7)
    ricordi |= {("CX", *k): v for k, v in r.items()}
    costi["CX"] = [(sec / len(serve), ntok / len(serve))]
    base = m.unload()
    if hasattr(base, "peft_config"):
        del base.peft_config
    IM.libera_gpu()
    r, sec, ntok = ricostruisci(tok, base, serve, ep, seme=7)
    ricordi |= {("NONE", *k): v for k, v in r.items()}
    costi["NONE"] = [(sec / len(serve), ntok / len(serve))]
    log("ricostruzioni CX e NONE fatte")
    righe = []
    for k, (e, q, gr) in enumerate(DOMANDE):
        for modo in ("oracolo", "reale"):
            i = scelto[(modo, k)]
            for b in ("R16", "TA", "TB", "TA8", "TB8", "CX", "NONE"):
                for s in range(N_CAMPIONI):
                    righe.append({"k": k, "ep": e, "q": q, "modo": modo, "scelto": i, "braccio": b, "campione": s,
                                  "ricordo": ricordi.get((b, i, s))})
            righe.append({"k": k, "ep": e, "q": q, "modo": modo, "scelto": i, "braccio": "TXT", "campione": 0,
                          "ricordo": ep[i]["testo"]})
    tok.padding_side = "left"
    da_fare = [r for r in righe if r["ricordo"] is not None]
    t0 = time.time()
    for i in range(0, len(da_fare), 8):
        b = da_fare[i:i + 8]
        ps = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(r=r["ricordo"], q=r["q"])}],
                                      tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in b]
        x = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(base.device)
        with torch.no_grad():
            o = base.generate(**x, max_new_tokens=160, do_sample=False)
        for r, s, n in zip(b, o[:, x["input_ids"].shape[1]:], x["attention_mask"].sum(1)):
            r["risposta"] = tok.decode(s, skip_special_tokens=True).strip()
            r["token_ingresso"] = int(n)
    sec_risp = (time.time() - t0) / max(1, len(da_fare))
    for r in righe:
        r["giusta"] = bool(r.get("risposta")) and corretta(r["risposta"], DOMANDE[r["k"]][2])
        r["fatto_nel_ricordo"] = bool(r["ricordo"]) and corretta(r["ricordo"], DOMANDE[r["k"]][2])
    vram = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
    (OUT / "fase0_righe.json").write_text(json.dumps(righe, ensure_ascii=False, indent=0), encoding="utf-8")
    (OUT / "fase0_costi.json").write_text(json.dumps({"ricostruzione": costi, "sec_per_risposta": sec_risp,
                                                       "vram_picco_gb": vram}, ensure_ascii=False), encoding="utf-8")
    log(f"prova finita: {len(righe)} righe, {sec_risp:.2f} s per risposta, VRAM {vram:.1f} GB")


def boot(a, b, n=5000):
    """Differenza media a-b per domanda con intervallo bootstrap al 95%."""
    rng = random.Random(0)
    d = [x - y for x, y in zip(a, b)]
    ms = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return round(sum(d) / len(d), 3), round(ms[int(0.025 * n)], 3), round(ms[int(0.975 * n)], 3)


def fase_esito():
    G = IM.carica_diario()
    righe = json.loads((OUT / "fase0_righe.json").read_text(encoding="utf-8"))
    bracci = ("R16", "TA", "TB", "TA8", "TB8", "CX", "TXT", "NONE")
    acc = {}
    for b in bracci:
        for modo in ("oracolo", "reale"):
            per_q = []
            for k in range(len(DOMANDE)):
                v = [r["giusta"] for r in righe if r["braccio"] == b and r["modo"] == modo and r["k"] == k]
                per_q.append(sum(v) / max(1, len(v)))
            acc[(b, modo)] = per_q
    peso = {}
    eps = eps_bersaglio(G)
    for b in ("R16", "TA", "TB"):
        ms = [misura(nome(b, e["id"])) for e in eps]
        peso[b] = max(x["mb_bf16"] for x in ms)
        peso[b + "8"] = max(x["mb_int8"] for x in ms)
    cx = misura("F0_CX")
    n_cx = len(eps_vecchi(G, max(GIORNI)))      # ricordi che la corteccia contiene (bersagli + ripassati)
    peso["CX"] = round(cx["mb_bf16"] / n_cx, 3)
    peso["TXT"] = round(max(len(e["testo"].encode()) for e in eps) / 2**20 + 2 / 1024, 4)   # testo + chiave ~2 KB
    peso["NONE"] = 0.0
    tab = {b: {"oracolo": round(sum(acc[(b, 'oracolo')]) / len(DOMANDE), 3),
               "reale": round(sum(acc[(b, 'reale')]) / len(DOMANDE), 3), "mb_per_ricordo": peso[b]} for b in bracci}
    for b, v in tab.items():
        log(f"{b}: giuste oracolo {v['oracolo']}, indice reale {v['reale']}, MB per ricordo {v['mb_per_ricordo']}")
    ver = {}
    d = boot(acc[("TXT", "oracolo")], acc[("R16", "oracolo")])
    ver["testo_vs_cassetto"] = {"diff_TXT_meno_R16": d,
                                "verdetto": "I CASSETTI PER EPISODIO ESCONO" if d[0] >= -0.02 else "il cassetto batte il testo"}
    r16 = tab["R16"]["oracolo"]
    for b in ("TA", "TB", "TA8", "TB8"):
        ok_peso = peso[b] <= TETTO_MB
        ok_acc = tab[b]["oracolo"] >= 0.9 * r16
        ver[b] = {"peso_ok": ok_peso, "tiene_90": ok_acc, "diff_vs_R16": boot(acc[(b, "oracolo")], acc[("R16", "oracolo")]),
                  "verdetto": "PASSA" if ok_peso and ok_acc else "NON PASSA"}
    dcx = boot(acc[("CX", "oracolo")], acc[("NONE", "oracolo")])
    ver["CX"] = {"diff_vs_NONE": dcx, "peso_ok": peso["CX"] <= TETTO_MB,
                 "verdetto": "PROMETTENTE" if dcx[1] > 0 and dcx[0] >= 0.2 and peso["CX"] <= TETTO_MB else "NO"}
    for k, v in ver.items():
        log(f"VERDETTO {k}: {v}")
    (OUT / "fase0_esito.json").write_text(json.dumps({"tabella": tab, "verdetti": ver, "peso_CX": cx, "ricordi_in_CX": n_cx},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--fase", choices=["sonno", "corteccia", "int8", "prova", "esito"], required=True)
    a = a.parse_args()
    CP.imposta_log(f"fase0_{a.fase}", C.DIR_LOG)
    {"sonno": fase_sonno, "corteccia": fase_corteccia, "int8": fase_int8, "prova": fase_prova,
     "esito": fase_esito}[a.fase]()


if __name__ == "__main__":
    main()
