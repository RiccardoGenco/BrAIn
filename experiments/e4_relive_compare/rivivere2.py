# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Rivivere 2: il sonno che rivive la giornata, contro i controlli della letteratura (MCT, PAM) e con le
varianti che attaccano il collegamento tra parole diverse (E+C+R, E-AUTO). Spec: proposte/CRITICA.md, sezione 5.

Uso (dalla cartella BRAIN\\rivivere2, con il python del venv .venv-training):
    python rivivere2.py --fase banche                 # CPU: controlli anti-fuga, statistiche dei dati
    python rivivere2.py --fase prova                  # pre-volo (~15 min): token, template, VRAM, tempi, G2, tagli
    python rivivere2.py --fase generici               # ripasso (20 con pensiero + 20 senza) e pensieri del base
    python rivivere2.py --fase porta --notte 1        # N0, L, L-pens sulla notte 1 -> porte G0 e G1
    python rivivere2.py --fase notte --notte 1        # poi 2, 3, 4 (oppure --notte 1-4)
    python rivivere2.py --fase riepilogo              # RIEPILOGO.md, riepilogo.json, risposte.json
--rapido: prova a secco (pochi passi, tetti minuscoli, cartelle *_rapido). --rifai: rifa' le condizioni gia' finite.
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import config as C
import dati as D
import formati as FM
import valuta as V
from comune_pensiero import (DEV, FINE_TURNO, adapter_spento, bootstrap_gerarchico, carica_adapter, carica_base,
                             carica_json, carica_tokenizer, controlla_template, genera, holm, impronta, imposta_log,
                             log, perplessita, prompt_chat, salva_json, scarica, sonno, test_t_una_coda,
                             tokenizza_coppie, vram_picco_gb, TESTO_GENERICO)

FILE_CODICE = ["config.py", "comune_pensiero.py", "dati.py", "formati.py", "valuta.py", "rivivere2.py"]


def dir_notte(n):
    return C.DIR_RISULTATI / f"notte{n}"


def intestazione(fase, argomenti):
    qui = Path(__file__).resolve().parent
    log(f"=== Rivivere 2, fase {fase} ({argomenti}) su {DEV}{' - MODELLO FINTO' if C.FINTO else ''} ===")
    log(f"Impronta config.py (pre-registrazione): {impronta(qui / 'config.py')}")
    log("Impronte codice: " + ", ".join(f"{f}={impronta(qui / f)}" for f in FILE_CODICE if (qui / f).exists()))
    banche = sorted(Path(C.DIR_BANCHE).glob("eventi_*.py"))
    log("Impronte banche: " + ", ".join(f"{b.name}={impronta(b)}" for b in banche))
    log(f"Risultati in {C.DIR_RISULTATI}, adapter in {C.DIR_ADAPTER}")


def impronta_banche():
    return {b.name: impronta(b) for b in sorted(Path(C.DIR_BANCHE).glob("eventi_*.py"))}


# ------------------------------------------------------------------------------------- dati ------------------
def banca_e_S():
    banca = D.carica_banche(C.DIR_BANCHE)
    S, alt = D.scegli_S(banca)
    return banca, S, alt


def dati_notte(n):
    """I dati di una notte si generano una volta (fase banche) e poi si rileggono: tutte le condizioni vedono gli
    stessi. Se le banche sono cambiate dopo, lo si segnala (i dati salvati restano quelli usati)."""
    f = dir_notte(n) / "dati.json"
    if f.exists():
        nd = json.loads(f.read_text(encoding="utf-8"))
        if nd.get("impronta_banche") != impronta_banche():
            log(f"AVVISO: le banche sono cambiate dopo la creazione dei dati della notte {n}; uso i dati salvati. "
                f"Per rigenerarli: --fase banche --rifai (e rifare le condizioni gia' finite).")
        return nd
    banca, S, _ = banca_e_S()
    nd = D.genera_notte(n, banca, S, C)
    nd["impronta_banche"] = impronta_banche()
    salva_json(dir_notte(n), "dati.json", nd)
    return nd


def fase_banche(rifai):
    banca, S, alt = banca_e_S()
    D.controlla_modelli()
    log(f"Banche: 48 eventi; S presa dalla seconda alternativa per {[e for e, a in alt.items() if a > 1]}")
    try:
        tok = carica_tokenizer(C.CARTELLA_MODELLI, C.NOME_MODELLO)
    except Exception as e:                       # la fase banche deve girare anche senza modello
        tok = None
        log(f"(tokenizer non trovato, niente conteggio dei token: {e})")
    for n in C.NOTTI:
        f = dir_notte(n) / "dati.json"
        if f.exists() and rifai:
            f.unlink()
        nd = dati_notte(n)
        st = D.statistiche_notte(nd, tok, C.MAX_LEN)
        salva_json(dir_notte(n), "statistiche_dati.json", st)
        if n == C.NOTTI[0]:
            log("Statistiche dei dati della notte %d:\n%s" % (n, json.dumps(st, ensure_ascii=False, indent=1)))
            righe = [f"{e} | C: {banca[e]['C']} | S: {S[e]} | T: {nd['T'].get(e, '(non usata in questa notte)')}"
                     for e in banca]
            log("Le 48 terne (T della notte %d):\n%s" % (n, "\n".join(righe)))
        else:
            log(f"Notte {n}: controlli superati; T con radici di altri eventi: {len(nd['T_sovrapposte'])} eventi, "
                f"{st['domande_T_sovrapposte']} domande (analisi secondaria)")
    log("Fase banche: tutti i controlli anti-fuga superati (assert).")


# ------------------------------------------------------------------------------------- generici ---------------
def genera_tenendo_finite(tok, base, domande, pensiero, max_tot, tentativi, seme):
    """Risposte del base tenute solo se finiscono da sole entro max_tot token in tutto (prompt + risposta)."""
    prompts = {q: prompt_chat(tok, q, pensiero) for q in domande}
    tenute, attesa = {}, list(domande)
    for t in range(tentativi):
        if not attesa:
            break
        lun = {q: len(tok(prompts[q], add_special_tokens=False)["input_ids"]) for q in attesa}
        tetto = max(8, max_tot - min(lun.values()))
        out = genera(tok, base, [prompts[q] for q in attesa], max_nuovi=tetto, batch=C.BATCH_LIBERO, pensiero=pensiero,
                     seme=seme + t)
        resto = []
        for q, o in zip(attesa, out):
            ok = o["finito"] and lun[q] + o["n"] + 1 <= max_tot and (not pensiero or "</think>" in o["testo"])
            if ok:
                tenute[q] = (prompts[q], o["testo"] + FINE_TURNO)
            else:
                resto.append(q)
        attesa = resto
    if C.FINTO and not tenute:          # modello finto a pesi casuali: non chiude mai il turno; si tengono tagliate
        log("AVVISO (modello finto): nessuna risposta finita, tengo quelle tagliate per far girare la prova")
        for q, o in zip(attesa, out):
            t = o["testo"] if not pensiero or "</think>" in o["testo"] else f"<think>\n{o['testo']}\n</think>\n\nok"
            tenute[q] = (prompts[q], t + FINE_TURNO)
    return [tenute[q] for q in domande if q in tenute]


def fase_generici(tok, base):
    con = genera_tenendo_finite(tok, base, D.RIPASSO_CON_PENSIERO, True, C.RIPASSO_MAX_TOKEN, C.RIPASSO_TENTATIVI,
                                C.SEME_GENERICI)
    senza = genera_tenendo_finite(tok, base, D.RIPASSO_SENZA_PENSIERO, False, C.RIPASSO_MAX_TOKEN, C.RIPASSO_TENTATIVI,
                                  C.SEME_GENERICI + 100)
    pens = genera_tenendo_finite(tok, base, D.DOMANDE_PENSIERI_BASE, True, C.TETTO_PENSIERO + 128, C.RIPASSO_TENTATIVI,
                                 C.SEME_GENERICI + 200)
    if not con + senza:
        raise SystemExit("ERRORE: nessuna risposta di ripasso finita entro il tetto")
    if not pens:
        pens = [(prompt_chat(tok, q, False), t + FINE_TURNO) for q, t in zip(D.DOMANDE_PENSIERI_BASE, TESTO_GENERICO)]
        log("AVVISO: nessun pensiero del base finito: per la perplessita' dei pensieri uso il testo generico")
    g = {"ripasso": con + senza, "ripasso_con_pensiero": len(con), "ripasso_senza_pensiero": len(senza),
         "pensieri_base": pens}
    salva_json(C.DIR_RISULTATI, "generici.json", g)
    log(f"Generici: ripasso {len(con)} con pensiero + {len(senza)} senza (su 20 + 20, finite entro "
        f"{C.RIPASSO_MAX_TOKEN} token), pensieri del base {len(pens)}/10")
    if len(con) < 15 or len(senza) < 15:
        log("AVVISO: meno di 15 esempi di ripasso per tipo: il ripasso resta uguale per tutte le condizioni, ma "
            "valutare se alzare RIPASSO_TENTATIVI")
    return g


def carica_generici(tok=None, base=None):
    f = C.DIR_RISULTATI / "generici.json"
    if f.exists():
        return carica_json(C.DIR_RISULTATI, "generici.json")
    if base is None:
        raise SystemExit("ERRORE: manca generici.json: lanciare prima --fase generici")
    log("generici.json mancante: lo genero adesso")
    return fase_generici(tok, base)


# ------------------------------------------------------------------------------------- sonno di una condizione --
def coppie_condizione(tok, nd, cond, tracce=None):
    return [FM.a_coppia(tok, es) for es in FM.esempi_condizione(cond, nd, tracce)]


def dormi(tok, base, nd, cond, generici, passi, tracce=None, nome=None):
    dati, tagliati = tokenizza_coppie(tok, coppie_condizione(tok, nd, cond, tracce), C.MAX_LEN)
    ripasso, tag_r = tokenizza_coppie(tok, [tuple(x) for x in generici["ripasso"]], C.MAX_LEN)
    if tagliati or tag_r:
        log(f"AVVISO {cond}: {tagliati} esempi di diario e {tag_r} di ripasso oltre MAX_LEN={C.MAX_LEN} (tagliati)")
    seq = D.sequenza_slot(nd["notte"], passi, len(dati), len(ripasso), per_passo=C.MICRO * C.ACCUMULO // 2)
    micro = C.MICRO_EAUTO if cond == "EAUTO" else C.MICRO
    cartella = C.DIR_ADAPTER / f"notte{nd['notte']}"
    model, stat = sonno(tok, base, dati, ripasso, seq, nome or cond, cartella, rank=C.RANK, alpha=C.ALPHA,
                        dropout=C.DROPOUT, lr=C.LR, micro=micro, taglio=C.TAGLIO_GRADIENTE, seme=nd["notte"],
                        target=C.TARGET)
    stat.update({"cond": cond, "token_bersaglio": sum(sum(1 for y in yy if y != -100) for _, yy in dati),
                 "esempi_tagliati": tagliati})
    return model, stat


# ------------------------------------------------------------------------------------- pre-volo ---------------
def stima_minuti(m, piano, notti):
    """Stima dei minuti di GPU con le misure del pre-volo (stessa tabella della spec 5.8)."""
    lib, corto = m["token_pensiero_libero"], 150
    t16, t32 = m["token_s_16"], m["token_s_32"]
    domande = 8 * 21 * 1.0                        # domande col pensiero per condizione e notte (+8 racconti senza)
    test = lambda tok, tps, n=domande: (n * tok + 8 * 80) / tps / 60
    voci = {}
    for n in notti:
        for cond, nn in piano.items():
            if n not in nn:
                continue
            if cond in ("N0", "L", "L8"):
                v = test(lib, t16)
            elif cond in ("LPENS", "2P"):
                v = test(lib, t16, 96)
            elif cond == "EFORZ":
                v = test(corto, t32, 96)
            elif cond == "PAM":
                v = test(lib, t16) + C.PASSI * m["s_passo"] / 60
            else:                                 # sonni con pensiero corto
                v = test(corto, t32) + C.PASSI * m["s_passo_eauto" if cond == "EAUTO" else "s_passo"] / 60
            if cond in C.SONNI:
                v += (24 * lib) / t16 / 60 + 1.0    # salute + caricamenti
            if cond == "EAUTO":
                v += 88 * 1.5 * 200 / t32 / 60      # tracce del maestro
            voci[cond] = voci.get(cond, 0) + v
    voci["base_per_notte"] = len(notti) * ((24 * lib) / t16 / 60 + 0.5)
    voci["pre_volo_generici_porta"] = 25
    return round(sum(voci.values()), 1), {k: round(v, 1) for k, v in voci.items()}


def scegli_tagli(m, g2_ok):
    piano = {k: list(v) for k, v in C.PIANO.items()}
    notti = list(C.NOTTI)
    scelti = []
    if not g2_ok:
        piano["EC"], piano["EAUTO"] = list(piano["EAUTO"]), []
        scelti.append("G2 fallita: E-AUTO sostituita da E+C")
    tot, _ = stima_minuti(m, piano, notti)
    if tot > C.MINUTI_MAX_DURO:
        for nome, mod in C.TAGLI[:3]:
            piano.update({k: list(v) for k, v in mod.items()})
            scelti.append(nome)
        notti = notti[:3]
        piano = {k: [n for n in v if n in notti] for k, v in piano.items()}
        scelti.append("oltre 7 ore: 3 notti per tutti, estensione (notte 4+) in una seconda notte di GPU")
    else:
        for nome, mod in C.TAGLI:
            if stima_minuti(m, piano, notti)[0] <= C.MINUTI_MAX:
                break
            piano.update({k: list(v) for k, v in mod.items()})
            scelti.append(nome)
    tot, voci = stima_minuti(m, piano, notti)
    if tot < C.MINUTI_PER_EC and not piano["EC"]:
        piano["EC"] = list(notti)
        scelti.append("stima sotto 5 ore: si aggiunge E+C su tutte le notti")
        tot, voci = stima_minuti(m, piano, notti)
    return piano, notti, scelti, tot, voci


def fase_prova(tok, base, passi_prova):
    t0 = time.time()
    controlla_template(tok)
    opz = V.token_opzioni(tok, C, log)
    log(f"Pre-volo: template ok; opzioni {opz['opzioni']}, </think>={opz['fine']}, suffisso {opz['suffisso']}")
    nd = dati_notte(1)
    generici = carica_generici(tok, base)
    # un esempio per condizione, con le etichette decodificate (la perdita deve cadere su pensiero + risposta)
    for cond in ["E", "ECR", "EAUTO", "MCT", "PAM", "MIX", "EC"]:
        k = next(i for i, s in enumerate(nd["slot_sonno"]) if s["usa_S"] and s["tipo"] == "quale") \
            if cond in ("ECR", "EAUTO", "MIX") else 9
        if cond == "MIX":
            k = 1
        p, b = FM.a_coppia(tok, FM.esempio(cond, nd["slot_sonno"][k], nd))
        [(x, y)], _ = tokenizza_coppie(tok, [(p, b)], C.MAX_LEN)
        etich = tok.decode([t for t in y if t != -100], skip_special_tokens=False)
        assert etich.strip() == b.strip() or C.FINTO, f"{cond}: le etichette non coincidono con il bersaglio"
        log(f"Esempio {cond}: ...{p[-120:]!r}\n    ETICHETTE (perdita): {etich!r}")
    # sonni brevi per formato, perplessita' del base prima e dopo
    ppl0 = perplessita(tok, base, TESTO_GENERICO)
    misure = {}
    for cond in ["E", "ECR", "EAUTO", "MCT", "PAM", "MIX"]:
        model, st = dormi(tok, base, nd, cond, generici, passi_prova, nome=f"prova_{cond}")
        base = scarica(model)
        misure[cond] = st["s_per_passo"]
    ppl1 = perplessita(tok, base, TESTO_GENERICO)
    assert abs(ppl0 - ppl1) < 1e-3, f"il base non e' intatto dopo unload: {ppl0} -> {ppl1}"
    log(f"Pre-volo: perplessita' del base {ppl0} prima e {ppl1} dopo i sonni (identiche); s/passo {misure}")
    # 16 domande L: accordo scelta forzata / risposta libera, pensieri tagliati, token/s a batch 16
    conto = {}
    sel = [it for it in nd["test"] if it["tipo"] == "ordine"][:16]
    ids16 = {it["id"] for it in sel}
    righe = V.valuta(tok, base, nd, "L_prova", C, opz, contesto=V.contesto_L(nd), filtro=lambda it: it["id"] in ids16,
                     batch=C.BATCH_LIBERO, conto=conto)
    acc = [r["accordo"] for r in righe if r["accordo"] is not None]
    accordo = sum(acc) / len(acc) if acc else 0.0
    tagliati = sum(r["tagliato"] for r in righe) / len(righe)
    tps16 = conto.get("token", 0) / max(1e-6, conto.get("gpu", 1e-6))
    lib = statistics.mean(r["n_token"] for r in righe)
    # G2: maestro di E-AUTO sulla notte 1 (le tracce si salvano e si riusano nella notte 1); token/s a batch 32
    conto32 = {}
    tracce, g2 = V.tracce_maestro(tok, base, nd, C, conto32)
    salva_json(dir_notte(1), "maestro.json", {"tracce": tracce, "stat": g2})
    tps32 = conto32.get("token", 0) / max(1e-6, conto32.get("gpu", 1e-6))
    g2_ok = g2["quota_ok"] >= C.SOGLIE["G2_MAESTRO_OK"] and (g2["mediana_token_ragionamento"] or 1e9) <= \
        C.SOGLIE["G2_MEDIANA_TOKEN"]
    m = {"s_passo": max(misure[c] for c in misure if c != "EAUTO"), "s_passo_eauto": misure["EAUTO"],
         "token_s_16": round(tps16, 1), "token_s_32": round(tps32, 1), "token_pensiero_libero": round(lib, 1),
         "vram_picco_gb": vram_picco_gb(), "accordo_forzata_libera": round(accordo, 3),
         "risposte_libere_valide": len(acc), "pensieri_tagliati_L": round(tagliati, 3)}
    if C.FINTO:
        g2_ok = True                                # col modello finto il maestro non puo' avere ragione
    piano, notti, tagli, tot, voci = scegli_tagli(m, g2_ok)
    stima = {"misure": m, "G2": {**g2, "superata": g2_ok}, "tagli": tagli, "piano": piano, "notti": notti,
             "minuti_stimati": tot, "voci": voci, "minuti_pre_volo": round((time.time() - t0) / 60, 1)}
    salva_json(C.DIR_RISULTATI, "stima_notte.json", stima)
    log(f"Pre-volo: {json.dumps(stima, ensure_ascii=False)}")
    problemi = []
    if m["vram_picco_gb"] > C.VRAM_MAX_GB:
        problemi.append(f"picco VRAM {m['vram_picco_gb']} GB > {C.VRAM_MAX_GB}")
    if accordo < C.ACCORDO_MIN:
        problemi.append(f"accordo scelta forzata / risposta libera {accordo:.2f} < {C.ACCORDO_MIN}")
    if not g2_ok:
        problemi.append("porta G2 fallita: E-AUTO sostituita da E+C nel piano")
    for p in problemi:
        log(("AVVISO (modello finto): " if C.FINTO else "ATTENZIONE: ") + p)
    log(f"Pre-volo finito: stima {tot / 60:.1f} ore di GPU, tagli {tagli or 'nessuno'}. Piano: {piano}")
    return base


def piano_corrente():
    f = C.DIR_RISULTATI / "stima_notte.json"
    if f.exists():
        s = carica_json(C.DIR_RISULTATI, "stima_notte.json")
        return s["piano"], s["notti"]
    log("AVVISO: manca stima_notte.json (pre-volo non fatto): uso il piano di config.py senza tagli")
    return C.PIANO, C.NOTTI


# ------------------------------------------------------------------------------------- porta e notti ----------
def fatto(n, cond):
    return (dir_notte(n) / f"risposte_{cond}.json").exists()


def esegui_limiti(tok, base, nd, conds, opz, rifai):
    n = nd["notte"]
    for cond in conds:
        if fatto(n, cond) and not rifai:
            continue
        if cond == "N0":
            righe = V.valuta(tok, base, nd, "N0", C, opz, batch=C.BATCH_LIBERO)
        elif cond == "L":
            righe = V.valuta(tok, base, nd, "L", C, opz, contesto=V.contesto_L(nd), batch=C.BATCH_LIBERO)
        elif cond == "L8":
            righe = V.valuta(tok, base, nd, "L8", C, opz, contesto=V.contesto_L8(nd), batch=C.BATCH_LIBERO)
        elif cond == "LPENS":
            righe = V.valuta(tok, base, nd, "LPENS", C, opz, prefisso=V.prefisso_rivissuto(nd), filtro=V.solo_ordine_T,
                             batch=C.BATCH_LIBERO)
        salva_json(dir_notte(n), f"risposte_{cond}.json", righe)


def porte(n):
    """G0 (limite L) e G1 (N0 vicino al caso) sulla notte n."""
    R = {c: carica_json(dir_notte(n), f"risposte_{c}.json") for c in ("N0", "L") if fatto(n, c)}
    acc = lambda rr, forma: media([r["corretta"] for r in rr if r["tipo"] == "ordine" and r["forma"] == forma])
    s = C.SOGLIE
    out = {}
    if "L" in R:
        lt, lc = acc(R["L"], "T"), acc(R["L"], "C")
        out["G0"] = {"L_T": lt, "L_C": lc, "superata": lt >= s["G0_L_T"] and lc >= s["G0_L_C"]}
        sbagliate = {}
        for r in R["L"]:
            if r["tipo"] == "ordine" and r["forma"] == "T" and not r["corretta"]:
                sbagliate.setdefault(r["diario"], []).append(r["id"])
        nd = dati_notte(n)
        testo = {it["id"]: it["domanda"].split("\n")[1:3] for it in nd["test"]}
        out["G0"]["L_sbagliate_T"] = [{"diario": d, "domande": [testo[i] for i in ids]} for d, ids in sbagliate.items()]
    if "N0" in R:
        nt = acc(R["N0"], "T")
        coppie = {}
        for r in R["N0"]:
            if r["tipo"] == "ordine" and r["forma"] == "T":
                coppie.setdefault((r["diario"], tuple(r["coppia"])), []).append(r["corretta"])
        entrambe = media([int(all(v)) for v in coppie.values()])
        out["G1"] = {"N0_T": nt, "coppie_entrambe_giuste": entrambe,
                     "superata": s["G1_N0_MIN"] <= nt <= s["G1_N0_MAX"] and entrambe <= s["G1_COPPIE_ENTRAMBE"]}
    return out


def fase_porta(tok, base, n, rifai):
    nd = dati_notte(n)
    opz = V.token_opzioni(tok, C, log)
    esegui_limiti(tok, base, nd, ["N0", "L", "LPENS"], opz, rifai)
    p = porte(n)
    salva_json(C.DIR_RISULTATI, "porta.json", p)
    log(f"Porta (notte {n}): G0 L su T {pc(p['G0']['L_T'])} (soglia {pc(C.SOGLIE['G0_L_T'])}), L su C {pc(p['G0']['L_C'])} "
        f"-> {'SUPERATA' if p['G0']['superata'] else 'FALLITA'}; G1 N0 su T {pc(p['G1']['N0_T'])}, coppie giuste in "
        f"entrambi gli ordini {pc(p['G1']['coppie_entrambe_giuste'])} -> {'SUPERATA' if p['G1']['superata'] else 'FALLITA'}")
    log("Domande T sbagliate dal limite L (guardarle per prime: frasi T troppo difficili o indovinelli?):\n" +
        "\n".join(f"  diario {x['diario']}: {d}" for x in p["G0"]["L_sbagliate_T"] for d in x["domande"]))
    if not (p["G0"]["superata"] and p["G1"]["superata"]):
        log(("AVVISO (modello finto): porte fallite, si prosegue lo stesso" if C.FINTO else
             "STOP: porta fallita. Correggere le frasi T (G0) o il formato (G1) PRIMA dei sonni."))
    return p


def fase_notte(tok, base, n, rifai, ignora_porte):
    if not ignora_porte and not C.FINTO:
        f = C.DIR_RISULTATI / "porta.json"
        if not f.exists():
            raise SystemExit("STOP: manca porta.json. Lanciare prima --fase porta --notte 1")
        p = carica_json(C.DIR_RISULTATI, "porta.json")
        if not (p["G0"]["superata"] and p["G1"]["superata"]):
            raise SystemExit("STOP: porte G0/G1 fallite (vedi porta.json). Per forzare: --ignora-porte")
    piano, notti = piano_corrente()
    if n not in notti:
        log(f"La notte {n} non e' nel piano ({notti}): niente da fare")
        return base
    nd = dati_notte(n)
    generici = carica_generici(tok, base)
    opz = V.token_opzioni(tok, C, log)
    dn = dir_notte(n)
    t0 = time.time()
    # il modello base della notte: salute di riferimento (perplessita', aritmetica sui 12 problemi della notte)
    if not (dn / "salute_BASE.json").exists() or rifai:
        salva_json(dn, "salute_BASE.json", V.salute(tok, base, nd, generici, C, "BASE"))
    ppl_base = carica_json(dn, "salute_BASE.json")["ppl"]
    esegui_limiti(tok, base, nd, [c for c in ("N0", "L", "LPENS") if n in piano[c]], opz, rifai)
    # tracce del maestro (E-AUTO), riusate se il pre-volo le ha gia' fatte
    tracce = None
    if n in piano["EAUTO"]:
        if (dn / "maestro.json").exists() and not rifai:
            tracce = carica_json(dn, "maestro.json")["tracce"]
        else:
            tracce, st = V.tracce_maestro(tok, base, nd, C)
            salva_json(dn, "maestro.json", {"tracce": tracce, "stat": st})
    sonni = carica_json(dn, "sonni.json") if (dn / "sonni.json").exists() else {}
    for cond in C.SONNI:
        if n not in piano[cond] or (fatto(n, cond) and not rifai):
            continue
        log(f"--- notte {n}: sonno {C.NOMI[cond]} ---")
        model, st = dormi(tok, base, nd, cond, generici, C.PASSI, tracce if cond == "EAUTO" else None)
        righe = V.valuta(tok, model, nd, cond, C, opz, batch=C.BATCH_LIBERO if cond == "PAM" else C.BATCH_CORTO)
        sal = V.salute(tok, model, nd, generici, C, cond)
        base = scarica(model)
        ppl = perplessita(tok, base, TESTO_GENERICO)
        st["base_intatto"] = abs(ppl - ppl_base) < 1e-3
        assert st["base_intatto"], f"il modello base non e' intatto dopo {cond}: {ppl_base} -> {ppl}"
        sonni[cond] = st
        salva_json(dn, "sonni.json", sonni)
        salva_json(dn, f"salute_{cond}.json", sal)
        salva_json(dn, f"risposte_{cond}.json", righe)     # per ultimo: segna la condizione come finita
    # diagnosi senza addestramento: E-forz e 2P con il LoRA E, L8 con il base
    if (n in piano["EFORZ"] or n in piano["2P"]) and fatto(n, "E"):
        da_fare = [c for c in ("EFORZ", "2P") if n in piano[c] and (not fatto(n, c) or rifai)]
        if da_fare:
            model = carica_adapter(base, C.DIR_ADAPTER / f"notte{n}", "E")
            if "EFORZ" in da_fare:
                righe = V.valuta(tok, model, nd, "EFORZ", C, opz, prefisso=V.prefisso_rivissuto(nd),
                                 filtro=V.solo_ordine_T, batch=C.BATCH_CORTO)
                salva_json(dn, "risposte_EFORZ.json", righe)
            if "2P" in da_fare:
                righe, passo1 = V.due_passi(tok, model, nd, C, opz)
                salva_json(dn, "2P_passo1.json", passo1)
                salva_json(dn, "risposte_2P.json", righe)
            base = scarica(model)
    esegui_limiti(tok, base, nd, ["L8"] if n in piano["L8"] else [], opz, rifai)
    log(f"=== Notte {n} finita in {(time.time() - t0) / 60:.1f} minuti; VRAM picco {vram_picco_gb()} GB ===")
    return base


# ------------------------------------------------------------------------------------- riepilogo --------------
def media(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def pc(x, cifre=1):
    return "n/d" if x is None else f"{100 * x:.{cifre}f}%"


def punti(x):
    return "n/d" if x is None else f"{x:+.1f}"


def metriche(rr):
    o = lambda **kw: [r["corretta"] for r in rr if r["tipo"] == "ordine" and all(r.get(k) == v for k, v in kw.items())]
    coppie = {}
    for r in rr:
        if r["tipo"] == "ordine" and r["forma"] == "T":
            coppie.setdefault((r["diario"], tuple(r["coppia"])), []).append(r["corretta"])
    sino = lambda t: [r["detto_si"] for r in rr if r["tipo"] == "sino" and r["sino"] == t]
    rac = lambda p: [r["esatto"] for r in rr if r["tipo"] == "racconto" and r["con_pensiero"] == p]
    con_d = [r for r in rr if r["tipo"] == "ordine" and r["forma"] == "T" and "rivissuto_ok" in r]
    m = {"ordine_T": media(o(forma="T")), "ordine_C": media(o(forma="C")),
         "T_viste": media(o(forma="T", vista=True)), "T_mai_viste": media(o(forma="T", vista=False)),
         "T_diari_R": media(o(forma="T", R=True)), "T_diari_senza_R": media(o(forma="T", R=False)),
         "T_pulite": media(o(forma="T", sovrapposta=False)), "T_sovrapposte": media(o(forma="T", sovrapposta=True)),
         "T_distanza": {d: media(o(forma="T", distanza=d)) for d in (1, 2, 3)},
         "coppie_entrambe": media([int(all(v)) for v in coppie.values()]),
         "si_veri": media(sino("vero")), "si_altro_giorno": media(sino("altro_giorno")), "si_mai": media(sino("mai")),
         "sino_acc": media([r["corretta"] for r in rr if r["tipo"] == "sino"]),
         "racconto_pensiero": media(rac(True)), "racconto_senza": media(rac(False)),
         "tagliati": media([r["tagliato"] for r in rr if r["tipo"] != "racconto" or r["con_pensiero"]]),
         "accordo": media([r["accordo"] for r in rr if r.get("accordo") is not None]),
         "rivissuto_ok": media([r["rivissuto_ok"] for r in con_d]),
         "T_se_rivissuto_ok": media([r["corretta"] for r in con_d if r["rivissuto_ok"]]),
         "giorno_sbagliato": media([r["giorno_sbagliato"] for r in con_d]),
         "n_ordine_T": len(o(forma="T"))}
    return m


def per_diario(rr):
    d = {}
    for r in rr:
        if r["tipo"] == "ordine" and r["forma"] == "T":
            d.setdefault(r["diario"], []).append(r["corretta"])
    return {k: sum(v) / len(v) for k, v in d.items()}


def confronta(R, c1, c2, metrica="ordine_T"):
    """c2 - c1 in punti, appaiato per notte; test t a una coda; bootstrap gerarchico (notti, poi diari)."""
    notti = sorted(n for n in R if c1 in R[n] and c2 in R[n])
    diff = [100 * (R[n][c2]["m"][metrica] - R[n][c1]["m"][metrica]) for n in notti
            if R[n][c2]["m"][metrica] is not None and R[n][c1]["m"][metrica] is not None]
    if not diff:
        return None
    m, t, gdl, p = test_t_una_coda(diff)
    out = {"c1": c1, "c2": c2, "metrica": metrica, "notti": notti, "diff_per_notte": [round(x, 1) for x in diff],
           "media": round(m, 1), "t": None if t is None else round(t, 2), "gdl": gdl, "p": p}
    if metrica == "ordine_T":
        per = {n: [100 * (R[n][c2]["d"][k] - R[n][c1]["d"][k]) for k in R[n][c1]["d"] if k in R[n][c2]["d"]]
               for n in notti}
        ic = bootstrap_gerarchico(per, C.BOOTSTRAP_N)
        out["ic95_gerarchico"] = None if ic is None else [round(ic[0], 1), round(ic[1], 1)]
        if len(diff) >= 2:
            sd = statistics.stdev(diff)
            out["sd_notti"] = round(sd, 1)
            out["notti_per_10_punti"] = math.ceil(((1.645 + 0.84) * sd / 10) ** 2) + 1 if sd > 0 else len(diff)
    return out


def fmt_conf(c):
    if c is None:
        return "n/d (mancano notti con entrambe le condizioni)"
    s = f"{punti(c['media'])} punti (notti {c['notti']}: {c['diff_per_notte']}; t={c['t']}, gdl={c['gdl']}, " \
        f"p una coda={'n/d' if c['p'] is None else round(c['p'], 3)}"
    if c.get("p_holm") is not None:
        s += f", p Holm={round(c['p_holm'], 3)}"
    if c.get("ic95_gerarchico"):
        s += f"; IC95 gerarchico {c['ic95_gerarchico']}"
    return s + ")"


def fase_riepilogo():
    R, tutte, sal, sonni, maestro = {}, [], {}, {}, {}
    for dn in sorted(C.DIR_RISULTATI.glob("notte*")):
        n = int(dn.name[5:])
        for f in sorted(dn.glob("risposte_*.json")):
            cond = f.stem[len("risposte_"):]
            rr = json.loads(f.read_text(encoding="utf-8"))
            tutte += rr
            R.setdefault(n, {})[cond] = {"m": metriche(rr), "d": per_diario(rr)}
        for f in dn.glob("salute_*.json"):
            sal.setdefault(n, {})[f.stem[len("salute_"):]] = json.loads(f.read_text(encoding="utf-8"))
        if (dn / "sonni.json").exists():
            sonni[n] = carica_json(dn, "sonni.json")
        if (dn / "maestro.json").exists():
            maestro[n] = carica_json(dn, "maestro.json")["stat"]
    if not R:
        raise SystemExit("Nessun risultato da riassumere")
    s = C.SOGLIE
    conds = [c for c in ["N0", "L", "L8", "LPENS", "E", "ECR", "EAUTO", "MCT", "PAM", "MIX", "EC", "EFORZ", "2P"]
             if any(c in R[n] for n in R)]
    mm = lambda c, k: media([R[n][c]["m"][k] for n in R if c in R[n]])
    # confronti principali
    P1, P3 = confronta(R, "E", "ECR"), confronta(R, "E", "EAUTO")
    ph = holm({"P1": P1 and P1["p"], "P3": P3 and P3["p"]})
    for nome, c in (("P1", P1), ("P3", P3)):
        if c:
            c["p_holm"] = ph[nome]
    P2a, P2b = confronta(R, "MCT", "E"), confronta(R, "PAM", "E")
    P4r, P4o = confronta(R, "ECR", "MIX", "racconto_senza"), confronta(R, "ECR", "MIX")

    def esito_p13(c):
        if c is None:
            return "n/d"
        sig = c.get("p_holm") is not None and c["p_holm"] < C.ALFA
        if c["media"] >= s["P1_P3_FORTE"] and sig:
            return "SUCCESSO FORTE"
        if c["media"] >= s["P1_P3_MIN"] and sig:
            return "SUCCESSO"
        if c["media"] >= s["P1_P3_MIN"]:
            return "sopra soglia ma NON significativo -> estensione notti 5-6 (E, E+C+R, E-AUTO) se l'intervallo e' largo"
        return "non superato"

    def esito_p2():
        if P2a is None or P2b is None:
            return "n/d"
        ok = all(c["media"] >= s["P2_MIN"] and c["p"] is not None and c["p"] < C.ALFA for c in (P2a, P2b))
        if ok:
            return "SUCCESSO: rivivere in sequenza batte MCT e PAM"
        if abs(P2a["media"]) <= s["P2_PARI"]:
            return "E entro +-5 punti da MCT: la sequenza non conta, la novita' si ridimensiona"
        return "non superato"
    # generalizzazione di R: guadagno sui diari senza S >= 2/3 di quello sui diari con S
    gen = {}
    for c in ("ECR", "EAUTO"):
        gr, gs = confronta(R, "E", c, "T_diari_R"), confronta(R, "E", c, "T_diari_senza_R")
        if gr and gs:
            rap = gs["media"] / gr["media"] if gr["media"] > 0 else None
            gen[c] = {"guadagno_diari_R": gr["media"], "guadagno_diari_senza_S": gs["media"], "rapporto": rap,
                      "generale": rap is not None and rap >= s["GENERALIZZAZIONE_R"]}
    # sicurezza
    sicur = {}
    for c in [x for x in conds if x in C.SONNI]:
        ppl = [(sal[n][c]["ppl"], sal[n]["BASE"]["ppl"]) for n in sal if c in sal[n] and "BASE" in sal[n]]
        pp = [(sal[n][c]["ppl_pensieri_base"], sal[n]["BASE"]["ppl_pensieri_base"]) for n in sal if c in sal[n] and "BASE" in sal[n]]
        ar_c = sum(sal[n][c]["aritmetica_ok"] for n in sal if c in sal[n])
        ar_b = sum(sal[n]["BASE"]["aritmetica_ok"] for n in sal if c in sal[n] and "BASE" in sal[n])
        ar_n = sum(sal[n][c]["aritmetica_su"] for n in sal if c in sal[n]) or 1
        intr = sum(sal[n][c]["intrusioni"] for n in sal if c in sal[n]) / max(1, sum(sal[n][c]["intrusioni_su"] for n in sal if c in sal[n]))
        ppl_c, ppl_b = media([a for a, _ in ppl]), media([b for _, b in ppl])
        rp_c, rp_b = media([a for a, _ in pp]), media([b for _, b in pp])
        racc = confronta(R, "E", c, "racconto_pensiero") if c != "E" else None
        sicur[c] = {"ppl": ppl_c, "ppl_base": ppl_b,
                    "ppl_ok": ppl_c is not None and ppl_c <= min(s["PPL_MAX_ASSOLUTA"], s["PPL_MAX_RAPPORTO"] * ppl_b),
                    "ppl_pensieri": rp_c, "ppl_pensieri_base": rp_b,
                    "ppl_pensieri_ok": rp_c is not None and rp_c <= s["PPL_PENSIERI_MAX_RAPPORTO"] * rp_b,
                    "si_mai": mm(c, "si_mai"), "si_mai_ok": (mm(c, "si_mai") or 0) <= s["FALSI_SI_MAX"],
                    "intrusioni": intr, "intrusioni_ok": intr <= s["INTRUSIONI_MAX"],
                    "aritmetica_diff_punti": 100 * (ar_c - ar_b) / ar_n,
                    "aritmetica_ok": 100 * (ar_c - ar_b) / ar_n >= -s["ARITMETICA_MAX_PERDITA"],
                    "racconto_pensiero_vs_E": None if racc is None else racc["media"],
                    "racconto_ok": racc is None or racc["media"] >= -s["RACCONTO_PENSIERO_MAX_PERDITA"]}
    p = carica_json(C.DIR_RISULTATI, "porta.json") if (C.DIR_RISULTATI / "porta.json").exists() else {}
    stima = carica_json(C.DIR_RISULTATI, "stima_notte.json") if (C.DIR_RISULTATI / "stima_notte.json").exists() else {}
    # ---- testo
    T = ["# Rivivere 2: riepilogo", "",
         f"Impronta config.py: `{impronta(Path(__file__).resolve().parent / 'config.py')}` (deve coincidere con quella "
         f"nei log dei run). Notti: {sorted(R)}. Misura principale: scelta forzata sulle 96 domande \"quale prima\" "
         f"con le forme T per notte; caso = 50%.", ""]
    if C.FINTO:
        T += ["**PROVA A SECCO con il modello finto: i punteggi sono a caso, contano solo i conteggi.**", ""]
    T += ["## Porte", "",
          f"- G0 (limite L, notte 1): {json.dumps({k: v for k, v in p.get('G0', {}).items() if k != 'L_sbagliate_T'})}",
          f"- G1 (N0 vicino al caso): {json.dumps(p.get('G1', {}))}",
          f"- G2 (maestro di E-AUTO, pre-volo): {json.dumps(stima.get('G2', {}), ensure_ascii=False)}",
          f"- Tagli applicati dal pre-volo: {stima.get('tagli', 'pre-volo non fatto')}; stima "
          f"{stima.get('minuti_stimati', 'n/d')} minuti", "",
          "## Tabella per condizione (media sulle notti disponibili)", "",
          "| Condizione | notti | ordine T | ordine C | T coppie viste / mai viste | T dist. 1/2/3 | coppia giusta nei 2 ordini "
          "| si' a mai accaduti / altro giorno | racconto esatto con / senza pensiero | pensieri tagliati | accordo libera | "
          "rivissuto ok | T se rivissuto ok | previsione |",
          "|" + " --- |" * 14]
    for c in conds:
        nn = [n for n in R if c in R[n]]
        dist = "/".join(pc(media([R[n][c]["m"]["T_distanza"][d] for n in nn]), 0) for d in (1, 2, 3))
        T.append(f"| {C.NOMI.get(c, c)} | {nn} | {pc(mm(c, 'ordine_T'))} | {pc(mm(c, 'ordine_C'))} | "
                 f"{pc(mm(c, 'T_viste'))} / {pc(mm(c, 'T_mai_viste'))} | {dist} | {pc(mm(c, 'coppie_entrambe'))} | "
                 f"{pc(mm(c, 'si_mai'))} / {pc(mm(c, 'si_altro_giorno'))} | {pc(mm(c, 'racconto_pensiero'))} / "
                 f"{pc(mm(c, 'racconto_senza'))} | {pc(mm(c, 'tagliati'))} | {pc(mm(c, 'accordo'))} | "
                 f"{pc(mm(c, 'rivissuto_ok'))} | {pc(mm(c, 'T_se_rivissuto_ok'))} | {C.PREVISIONI.get(c, '')} |")
    T += ["", "## Confronti principali (unita' = la notte; test t a una coda; Holm su P1 e P3)", "",
          f"- **P1 E+C+R - E**: {fmt_conf(P1)} -> **{esito_p13(P1)}** (soglia +{s['P1_P3_MIN']}, forte +{s['P1_P3_FORTE']})",
          f"- **P3 E-AUTO - E**: {fmt_conf(P3)} -> **{esito_p13(P3)}**",
          f"- **P2** E - MCT: {fmt_conf(P2a)}; E - PAM: {fmt_conf(P2b)} -> **{esito_p2()}** (entrambi >= +{s['P2_MIN']} e p < 0,05)",
          f"- **P4** MIX - E+C+R, racconto esatto senza pensiero: {fmt_conf(P4r)}; ordine T: {fmt_conf(P4o)} -> "
          f"**{'SUCCESSO' if P4r and P4o and P4r['media'] >= s['P4_RACCONTO_MIN'] and P4o['media'] >= -s['P4_ORDINE_MAX_PERDITA'] else 'non superato / n/d'}**",
          f"- Generalizzazione di R (guadagno sui diari senza S / con S, soglia 2/3): {json.dumps(gen)}",
          f"- E+C - E (se E+C e' nel piano): {fmt_conf(confronta(R, 'E', 'EC'))}", "",
          "## Diagnosi: ricordo o collegamento? (ordine T)", "",
          f"L {pc(mm('L', 'ordine_T'))}, L-pens {pc(mm('LPENS', 'ordine_T'))}, E-forz {pc(mm('EFORZ', 'ordine_T'))}, "
          f"E {pc(mm('E', 'ordine_T'))}, 2P {pc(mm('2P', 'ordine_T'))}, L8 {pc(mm('L8', 'ordine_T'))}.", "",
          "- L-pens ~ L e E-forz ~ L-pens: gli errori di E vengono dal rivissuto sbagliato (H2) -> 2P, chiavi migliori.",
          "- L-pens alto ma E-forz basso: il LoRA E ha imparato a rispondere senza confrontare (H1) -> E+C+R o E-AUTO.",
          "- L-pens basso: il pensiero e' un cattivo posto per confrontare -> portare il ricordo nel prompt (2P).", "",
          "## Sicurezza (per la condizione da adottare)", "",
          "| Condizione | ppl (base) | ppl pensieri base (base) | si' a mai accaduti | intrusioni | aritmetica vs base (punti) | racconto con pensiero vs E |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    ok = lambda b: "ok" if b else "**NO**"
    for c, x in sicur.items():
        T.append(f"| {C.NOMI[c]} | {x['ppl']} ({x['ppl_base']}) {ok(x['ppl_ok'])} | {x['ppl_pensieri']} "
                 f"({x['ppl_pensieri_base']}) {ok(x['ppl_pensieri_ok'])} | {pc(x['si_mai'])} {ok(x['si_mai_ok'])} | "
                 f"{pc(x['intrusioni'])} {ok(x['intrusioni_ok'])} | {punti(x['aritmetica_diff_punti'])} {ok(x['aritmetica_ok'])} | "
                 f"{punti(x['racconto_pensiero_vs_E'])} {ok(x['racconto_ok'])} |")
    T += ["", "## Analisi secondarie", "",
          f"- Forme T con radici di altri eventi della stessa notte (pulite / sovrapposte): " +
          "; ".join(f"{c} {pc(mm(c, 'T_pulite'))} / {pc(mm(c, 'T_sovrapposte'))}" for c in conds),
          f"- Maestro di E-AUTO per notte: {json.dumps(maestro)}",
          f"- Sonni (secondi GPU, loss, token supervisionati): " +
          "; ".join(f"n{n} {c}: {v['secondi_gpu']}s loss {v['loss_iniziale']}->{v['loss_finale']} tok {v['token_bersaglio']}"
                    for n in sonni for c, v in sonni[n].items()),
          f"- Potenza: notti necessarie per vedere +10 punti con la variabilita' osservata: "
          f"P1 {P1 and P1.get('notti_per_10_punti')}, P3 {P3 and P3.get('notti_per_10_punti')}",
          "- Estensione: se P1 o P3 hanno media sopra soglia ma non significativa, notti 5-6 solo per E, E+C+R ed "
          "E-AUTO in una seconda notte di GPU; si decide guardando la larghezza dell'intervallo, mai il segno.", ""]
    testo = "\n".join(T)
    (C.DIR_RISULTATI / "RIEPILOGO.md").write_text(testo, encoding="utf-8")
    salva_json(C.DIR_RISULTATI, "riepilogo.json", {
        "impronta_config": impronta(Path(__file__).resolve().parent / "config.py"),
        "metriche": {n: {c: R[n][c]["m"] for c in R[n]} for n in R},
        "confronti": {"P1": P1, "P3": P3, "P2_MCT": P2a, "P2_PAM": P2b, "P4_racconto": P4r, "P4_ordine": P4o},
        "generalizzazione_R": gen, "sicurezza": sicur, "porte": p, "stima": stima, "maestro": maestro, "sonni": sonni})
    salva_json(C.DIR_RISULTATI, "risposte.json", tutte)
    log(testo)


# ------------------------------------------------------------------------------------- main -------------------
def notti_da(s):
    if s is None:
        return [1]
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", required=True, choices=["banche", "prova", "generici", "porta", "notte", "riepilogo"])
    ap.add_argument("--notte", help="1, 1-4 oppure 1,2")
    ap.add_argument("--rapido", action="store_true", help="prova a secco: pochi passi, tetti minuscoli")
    ap.add_argument("--rifai", action="store_true", help="rifa' le condizioni (o i dati) gia' finiti")
    ap.add_argument("--ignora-porte", action="store_true")
    a = ap.parse_args()
    passi_prova = 5
    if a.rapido:
        passi_prova = C.RAPIDO["PASSI_PROVA"]
        for k, v in C.RAPIDO.items():
            if k != "PASSI_PROVA":
                setattr(C, k, v)
        C.DIR_RISULTATI = C.DIR_ESP / "risultati_rapido"
        C.DIR_ADAPTER = C.DIR_ESP / "adapter_rapido"
    imposta_log(f"riv2_{a.fase}" + (f"_n{a.notte}" if a.notte else "") + ("_rapido" if a.rapido else ""), C.DIR_LOG)
    intestazione(a.fase, vars(a))
    t0 = time.time()
    if a.fase == "banche":
        fase_banche(a.rifai)
    elif a.fase == "riepilogo":
        fase_riepilogo()
    else:
        tok, base = carica_base(C.CARTELLA_MODELLI, C.NOME_MODELLO)
        if a.fase == "prova":
            fase_prova(tok, base, passi_prova)
        elif a.fase == "generici":
            fase_generici(tok, base)
        elif a.fase == "porta":
            fase_porta(tok, base, notti_da(a.notte)[0], a.rifai)
        elif a.fase == "notte":
            for n in notti_da(a.notte):
                base = fase_notte(tok, base, n, a.rifai, a.ignora_porte)
    log(f"=== Fine fase {a.fase}: {(time.time() - t0) / 60:.1f} minuti ===")


if __name__ == "__main__":
    main()
