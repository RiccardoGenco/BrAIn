# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Fasi comuni a prova0.py e abitudini.py: avvio (log + impronta), pre-volo, ripasso generico, limite ORACOLO (modo).
I risultati comuni stanno in risultati/comuni: budget.json, generici.json, modo.json, taratura_T.json.
"""
import json
import math
import platform
import random
import shutil
import statistics
import time

import torch

import config as C
import dati
import valuta as V
from comune_pensiero import (DEV, carica_base, carica_json, controlla_template, genera, imposta_log, log, perdita_risposta,
                             percorso_adapter, perplessita, prompt_chat, salva_json, separa_pensiero, sonno,
                             testo_addestramento, TESTO_GENERICO)
from peft import LoraConfig, get_peft_model

ARGOMENTI = [
    "la fotosintesi", "il ciclo dell'acqua", "i vulcani", "le maree", "la Via Lattea", "i dinosauri", "le api",
    "il sistema immunitario", "l'arcobaleno", "i terremoti", "la Rivoluzione francese", "l'Impero romano",
    "il Rinascimento", "la scoperta dell'America", "la stampa a caratteri mobili", "Leonardo da Vinci",
    "Galileo Galilei", "la Divina Commedia", "i Promessi Sposi", "l'opera lirica", "il calcio", "gli scacchi",
    "le Olimpiadi", "la bicicletta", "il treno a vapore", "l'elettricita'", "internet", "i numeri primi",
    "le frazioni", "il teorema di Pitagora", "la gravita'", "l'energia solare", "il riciclo della plastica",
    "le foreste pluviali", "i deserti", "le Alpi", "il fiume Po", "la Sicilia", "Venezia", "la dieta mediterranea",
    "il pane fatto in casa", "il caffe'", "la memoria", "il sonno", "le emozioni", "l'inflazione", "le banche",
    "la democrazia", "l'Unione europea", "il clima",
]
MODELLI_DOMANDA = ["Spiegami in breve {}.", "Dimmi tre cose interessanti su {}.",
                   "Come spiegheresti {} a un bambino?", "Scrivi un breve paragrafo su {}."]


def avvia(prefisso, fase, rapido):
    if rapido:
        C.applica_rapido()
    imposta_log(f"{prefisso}_{fase}")
    log(f"=== {prefisso}, fase {fase}{' (RAPIDO: prova a secco)' if rapido else ''} ===")
    log(f"Impronta config.py {C.impronta()}, codice {C.impronta_codice()}; modello {C.NOME_MODELLO}; "
        f"BRAIN={C.BRAIN}; finto={C.FINTO}; torch {torch.__version__} su {DEV}; {platform.platform()}")


def carica():
    return carica_base(C.NOME_MODELLO, C.QUANT_4BIT)


def kw_sonno():
    return dict(rank=C.RANK, alpha=C.ALPHA, dropout=C.DROPOUT, lr=C.LR, micro=C.MICRO,
                per_passo=C.MEMORIA_PER_PASSO + C.GENERICI_PER_PASSO, max_len=C.MAX_LEN, target=C.TARGET)


def coppie(tok, esempi):
    return [testo_addestramento(tok, e["domanda"], e["risposta"]) for e in esempi]


def generici(tok, base):
    f = C.DIR_COMUNI / "generici.json"
    if not f.exists():
        fase_generici(tok, base)
    return [tuple(x) for x in carica_json(C.DIR_COMUNI, "generici.json")]


def budget():
    f = C.DIR_COMUNI / "budget.json"
    if not f.exists():
        raise SystemExit("Manca budget.json: lanciare prima  --fase prova  (pre-volo).")
    return carica_json(C.DIR_COMUNI, "budget.json")


def modo():
    f = C.DIR_COMUNI / "modo.json"
    return carica_json(C.DIR_COMUNI, "modo.json")["modo"] if f.exists() else "senza"


# -------------------------------------------------------------------------------------------- generici ---------
def fase_generici(tok, base):
    """Ripasso di mantenimento: risposte del modello base (senza thinking) a 200 domande generiche."""
    domande = [m.format(a) for a in ARGOMENTI for m in MODELLI_DOMANDA][:C.N_GENERICI]
    prompts = [prompt_chat(tok, q, pensiero=False) for q in domande]
    testi, _ = genera(tok, base, prompts, max_nuovi=C.MAX_TOKEN_GENERICI, batch=16, pensiero=False, seme=7)
    out = [(p, separa_pensiero(t)[1] + "<|im_end|>\n") for p, t in zip(prompts, testi) if separa_pensiero(t)[1]]
    salva_json(C.DIR_COMUNI, "generici.json", out)
    log(f"Generici: {len(out)} risposte del modello base per il ripasso 4 su 8")


# -------------------------------------------------------------------------------------------- pre-volo ---------
def fase_prova(tok, base):
    """Pre-volo (si ferma al primo errore). Scrive budget.json con le velocita' misurate."""
    import peft
    import transformers
    log(f"(1) versioni: torch {torch.__version__}, transformers {transformers.__version__}, peft {peft.__version__}")
    controlla_template(tok)
    log(f"    template senza thinking: {prompt_chat(tok, 'ciao', pensiero=False)!r}")
    log(f"    template con thinking:   {prompt_chat(tok, 'ciao', pensiero=True)!r}")
    ids = V.ids_lettere(tok)
    log(f"    lettere A-E -> {ids}")
    # (6) dati, prima di tutto (CPU)
    m0, m1 = dati.crea_mondo(1, "prova0"), dati.crea_mondo(1, "principale")
    for m in (m0, m1):
        dati.controlla_mondo(m, log)
        dati.mescola(m, 1)
        log(f"(6) token {m['tipo']}: {dati.statistiche_token(m, tok)}")
    gen = generici(tok, base)
    # (7') perdita solo sulle posizioni della risposta == perdita standard (anche attraverso peft)
    es = coppie(tok, dati.esempi_sonno(m1["giornate"][:2]))[:4]
    from comune_pensiero import _tokenizza
    xy = _tokenizza(tok, es, C.MAX_LEN)
    L = max(len(x) for x, _ in xy)
    X = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in xy], device=DEV)
    Y = torch.tensor([y + [-100] * (L - len(y)) for _, y in xy], device=DEV)
    M = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in xy], device=DEV)
    pm = get_peft_model(base, LoraConfig(r=4, target_modules=["q_proj"], task_type="CAUSAL_LM"), adapter_name="verifica")
    pm.eval()
    with torch.no_grad():
        standard = pm(input_ids=X, attention_mask=M, labels=Y).loss.item()
        nostra = perdita_risposta(pm, X, M, Y)[0].item()
    base = pm.unload()
    if hasattr(base, "peft_config"):
        del base.peft_config
    log(f"(7') perdita standard {standard:.5f} / solo risposta {nostra:.5f}")
    assert abs(standard - nostra) < 2e-3 * max(1, abs(standard)), "la perdita sulle sole risposte non coincide"
    # (2) due notti da 5 passi: salva, ricarica is_trainable, riprende con l'ottimizzatore; base intatto dopo unload
    cart = C.DIR_ADAPTER / "prova"
    ppl0 = perplessita(tok, base, TESTO_GENERICO)
    base, s1 = sonno(tok, base, es * 5, "prova_n1", cart, passi=5, generici=gen, seme=1, riscaldamento=2, **kw_sonno())
    base, s2 = sonno(tok, base, es * 5, "prova_n2", cart, passi=5, generici=gen, seme=2,
                     continua_da=percorso_adapter(cart, "prova_n1"), **kw_sonno())
    stato = torch.load(percorso_adapter(cart, "prova_n2") / "ottimizzatore.pt", map_location="cpu")
    passi_adam = int(next(iter(stato["state"].values()))["step"])
    ppl1 = perplessita(tok, base, TESTO_GENERICO)
    log(f"(2) passi di AdamW dopo due notti: {passi_adam} (atteso 10); ppl base {ppl0} -> {ppl1}")
    assert passi_adam == 10, "lo stato dell'ottimizzatore non e' stato ripreso"
    assert abs(ppl0 - ppl1) <= 0.01, "il modello base non e' tornato intatto dopo il sonno"
    # (3) batch piu' lungo (8 x 320): VRAM riservata e stabilita' del tempo per passo
    lunghi = [(p, (" ".join(g["testo"] for g in m1["giornate"][:6]))) for p, _ in es]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    base, s3 = sonno(tok, base, lunghi * 40, "prova_lungo", cart, passi=20, generici=lunghi, seme=3, **kw_sonno())
    t = s3["tempi_passo"]
    riservata = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0.0
    cresce = statistics.mean(t[10:]) / max(1e-9, statistics.mean(t[1:10])) - 1
    log(f"(3) passo 8x{C.MAX_LEN}: {statistics.mean(t[1:]):.3f} s; variazione {100 * cresce:+.1f}%; VRAM riservata {riservata:.2f} GB")
    assert riservata < 7.0, "VRAM oltre 7 GB: rischio di traboccare nella RAM (pannello NVIDIA, vedi LEGGIMI)"
    if not C.RAPIDO:
        assert cresce < 0.10, "il tempo per passo cresce: la memoria sta andando nella RAM di sistema"
    # passo tipico, con i dati veri della principale
    es_veri = coppie(tok, dati.esempi_sonno(m1["giornate"]))[:30 * C.MEMORIA_PER_PASSO]
    base, s4 = sonno(tok, base, es_veri, "prova_tipico", cart, passi=30, generici=gen, seme=4, **kw_sonno())
    s_passo = statistics.mean(s4["tempi_passo"][5:])          # passi per notte di P = B / s_passo
    # (4) token al secondo, a batch 1 e 4
    p = [prompt_chat(tok, BS_domanda, pensiero=False) for BS_domanda in ["Raccontami una storia breve."] * 4]
    vel = {}
    for b in (1, 4):
        conto = {}
        _, lun = genera(tok, base, p[:b], max_nuovi=64, batch=b, pensiero=False, seme=1, conto=conto)
        vel[b] = round(sum(lun) / max(1e-6, conto.get("gpu", 1e-6) + conto.get("gpu_scartato", 0)), 1)
    n_prof, tetto = dati.tetto_token(m1, tok)
    riserva = round(1.2 * (tetto + 64) / max(vel[1], 1e-6), 1)
    log(f"(4) token/s: batch 1 = {vel[1]}, batch 4 = {vel[4]}; tetto {tetto} token; riserva riscrittura {riserva} s")
    from sonno_testo import notte_T
    prof, st = notte_T(tok, base, "", m1["giornate"][:20], m1["giornate"][20:60], 10 if not C.RAPIDO else 1,
                       "conteggi", tetto, riserva, seme=1)
    log(f"    una notte di T con B=10 s: {st}; profilo {len(tok(prof)['input_ids'])} token (tetto {tetto})")
    assert len(tok(prof, add_special_tokens=False)["input_ids"]) <= tetto
    # (5) stessa domanda sola e in batch -> stesse probabilita'; massa sulle lettere con ORACOLO
    dom = [d for d in dati.domande_test(m1) if d["tipo"] == "regola"][:8]
    ctx = "\n".join(dati.profilo_vero(m1))
    sola = V.leggi(tok, base, dom[:1], ids, ctx)[0]
    insieme = V.leggi(tok, base, dom, ids, ctx, batch=8)
    diff = max(abs(math.exp(sola["lp"][o]) - math.exp(insieme[0]["lp"][o])) for o in sola["lp"])
    massa = statistics.mean(r["massa"] for r in insieme)
    log(f"(5) differenza sola/batch {diff:.4f} (<= 0.02); massa lettere ORACOLO {massa:.3f} (>= 0.5)")
    assert diff <= 0.02, "padding a sinistra o position_ids sbagliati: la stessa domanda cambia nel batch"
    if massa < C.SOGLIE["massa_lettere_min"]:
        if not C.FINTO:
            raise AssertionError("massa sulle lettere < 0.5: il formato della domanda non funziona")
        log("AVVISO (modello finto): massa sulle lettere bassa")
    # throughput della lettura (token/s di prompt) per stimare i tempi
    conto = {}
    V.leggi(tok, base, dom * 2, ids, ctx, conto=conto)
    tok_lettura = sum(len(tok(prompt_chat(tok, d["testo"], False, V.contesto_note(ctx)))["input_ids"]) for d in dom * 2)
    vel_lettura = tok_lettura / max(1e-6, conto.get("gpu", 1e-6))
    # (7) budget.json e stima del totale
    stima = stima_ore(s_passo, vel, vel_lettura)
    b = dict(s_passo=round(s_passo, 4), s_passo_lungo=round(statistics.mean(t[1:]), 4), token_s_batch1=vel[1],
             token_s_batch4=vel[4], token_s_lettura=round(vel_lettura), riserva_riscrittura=riserva,
             vram_riservata_gb=round(riservata, 2), passi_per_notte_B120=int(120 / s_passo), stima_ore=stima)
    salva_json(C.DIR_COMUNI, "budget.json", b)
    shutil.rmtree(cart, ignore_errors=True)
    log(f"(7) budget.json: {json.dumps(b)}")
    if stima["totale"] > C.STIMA_ORE_MAX:
        raise SystemExit(f"Stima {stima['totale']} ore > {C.STIMA_ORE_MAX}: fermarsi e ridurre (vedi TAGLI in config).")
    log("Pre-volo OK.")
    return base


def stima_ore(s_passo, vel, vel_lettura, B=None):
    """Stima grezza (ore GPU) dalle velocita' misurate. Lettura: ~token dei prompt / velocita' di lettura."""
    B = B or C.B_SECONDI
    gen = lambda n, k: n * k / max(vel[4] * 4, 1)                      # n testi da k token, a gruppi
    p0_sonni = 3 * C.P0_PASSI * s_passo
    p0_lettura = (11 * (168 * 260 + 576 * 150) + 2 * 144 * 6000) / vel_lettura + gen(96, C.PENSIERO_MAX_TOKEN)
    seme_sonni = 4 * C.NOTTI * B
    seme_lettura = (8 * 464 * 500 + 464 * 2300 + 6 * 1152 * 160 + 4 * 7 * 480 * 160) / vel_lettura \
        + gen(4 * 48, C.PENSIERO_MAX_TOKEN) / 3
    principale = len(C.SEMI) * (seme_sonni + seme_lettura) + 3 * 2 * C.NOTTI * B / 4      # + taratura di T
    return dict(prova0=round((p0_sonni + p0_lettura) / 3600, 2), principale=round(principale / 3600, 2),
                totale=round((p0_sonni + p0_lettura + principale) / 3600, 2))


# -------------------------------------------------------------------------------------------- limite -----------
def fase_limite(tok, base):
    """ORACOLO (profilo vero nel prompt) senza e con thinking: sceglie il modo di lettura PRIMA di ogni sonno."""
    ids = V.ids_lettere(tok)
    ris = {}
    for tipo in ("prova0", "principale"):
        m = dati.crea_mondo(1, tipo)
        ctx = "\n".join(dati.profilo_vero(m, random.Random(1)))
        dom = [d for d in dati.domande_test(m) if d["tipo"] in ("regola", "moneta")]
        senza = V.riassunto(V.leggi(tok, base, dom, ids, ctx, etichetta="ORACOLO"))
        dirette = [d for d in dom if d["tipo"] == "regola" and d["forma"] == "diretta"
                   and d["rot"] == list(V.BS.SLOT).index(d["slot"]) % 4]
        con = V.riassunto(V.leggi_pensiero(tok, base, dirette, ids, ctx, etichetta="ORACOLO-pensiero"))
        ris[tipo] = dict(senza=senza, con=con)
        log(f"Limite ORACOLO {tipo}: senza thinking {senza['corretto']}% (massa {senza['massa_lettere']}), "
            f"con thinking {con['corretto']}% (chiusure forzate {con.get('chiusure_forzate')})")
    s = min(r["senza"]["corretto"] for r in ris.values())
    c = min(r["con"]["corretto"] for r in ris.values())
    if s >= C.SOGLIE["oracolo_min"]:
        scelta = "senza"
    elif c >= C.SOGLIE["oracolo_min"]:
        scelta = "pensiero"
    else:
        scelta = "senza"
        log("ATTENZIONE: ORACOLO sotto l'85% in entrambi i modi: il test non misura la memoria. "
            "Correggere banca_test.py (domande/opzioni) e rifare --fase limite prima dei sonni.")
    salva_json(C.DIR_COMUNI, "modo.json", dict(modo=scelta, oracolo_senza=s, oracolo_con=c, dettagli=ris,
                                               valido=max(s, c) >= C.SOGLIE["oracolo_min"]))
    log(f"Modo di lettura scelto: {scelta} (si usa per tutti, non si cambia piu')")
