# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Abitudini dai pesi: ESPERIMENTO PRINCIPALE (dopo la Prova 0).

48 regole condizionali (12 slot x 4) + 1 slot che cambia; 320 giornate in 8 notti da 40. Quattro sonni allo stesso
budget B di GPU per notte: P (pesi), P-mesc (pesi su dati mescolati = controllo), T (profilo di testo), TP (meta'
profilo, meta' LoRA sul profilo; T-mezzo = quel profilo nel prompt, gratis). Poi 464 domande per condizione.

Uso:  python abitudini.py --fase prova | generici | limite         (pre-volo e modo: come in prova0.py)
      python abitudini.py --fase taratura_T                         (seme 0, fuori dai risultati)
      python abitudini.py --fase tutto --seme 1                     (dati -> notti -> valuta -> riepilogo del seme)
      python abitudini.py --fase notti|valuta --seme N              (riprende da dove si era fermato)
      python abitudini.py --fase riepilogo                          (tutti i semi: H1, H2, decisione)
      --rapido: prova a secco; --budget S: forza B (secondi per notte)
"""
import argparse
import math
import random
import shutil
import time

import banche_sonno as BS
import config as C
import dati
import fasi_comuni as F
import valuta as V
from comune_pensiero import (carica_adapters, carica_json, con_adapter, log, perplessita, percorso_adapter,
                             salva_json, sonno, TESTO_GENERICO)
from prova0 import esposizioni
from sonno_testo import notte_T, notte_TP_lora, taglia

CONDIZIONI_PESI = ["P", "Pmesc", "TP"]


def cartelle(seme):
    return C.DIR_PRINCIPALE / f"seme_{seme}", C.DIR_ADAPTER / f"principale_s{seme}"


def scegli_B(forzato):
    if forzato:
        return forzato
    f = C.DIR_PROVA0 / "decisione_prova0.json"
    if f.exists():
        d = carica_json(C.DIR_PROVA0, "decisione_prova0.json")
        if d.get("B_secondi"):
            return d["B_secondi"]
    return C.B_SECONDI


def variante_T():
    f = C.DIR_COMUNI / "taratura_T.json"
    return carica_json(C.DIR_COMUNI, "taratura_T.json")["variante"] if f.exists() else "conteggi"


def mondi(seme):
    m = dati.crea_mondo(seme, "principale")
    return m, dati.mescola(m, seme)


def piano(n, idx_notte, passi, rng):
    """Esempi di memoria della notte n: la notte 1 solo nuovi; poi meta' nuovi (ognuno almeno una volta, se i posti
    bastano) e il resto vecchi a caso dalle notti passate. Stessi indici per P e P-mesc (numeri casuali comuni)."""
    nuovi = idx_notte[n]
    vecchi = [i for k in range(1, n) for i in idx_notte[k]]
    posti = passi * C.MEMORIA_PER_PASSO
    n_nuovi = posti if not vecchi else max(posti // 2, min(len(nuovi), posti))
    lista = []
    while len(lista) < n_nuovi:
        x = nuovi[:]
        rng.shuffle(x)
        lista += x
    lista = lista[:n_nuovi]
    return lista + (rng.choices(vecchi, k=posti - n_nuovi) if vecchi else [])


def sorpresa(tok, base, m, giornate, cart, notte_prec, profili, conto=None):
    """Prima della notte: quanto ciascuna condizione prevede le scelte delle giornate in arrivo."""
    out = {}
    if C.TAGLI["sorpresa_T"] and profili["T"]:
        out["T"] = V.riassunto_implicito(V.leggi_implicita(tok, base, m, giornate, profili["T"]))
    nomi = [f"{c}_n{notte_prec}" for c in CONDIZIONI_PESI]
    model = carica_adapters(base, cart, nomi)
    for c, n in zip(CONDIZIONI_PESI, nomi):
        with con_adapter(model, n):
            out[c] = V.riassunto_implicito(V.leggi_implicita(tok, model, m, giornate))
    return _scarica(model), out


def _scarica(model):
    base = model.unload()
    if hasattr(base, "peft_config"):
        del base.peft_config
    return base


# ------------------------------------------------------------------------------------------------- notti ---------
def fase_notti(tok, base, seme, B, variante, solo_T=False, notti=None):
    dir_r, cart = cartelle(seme)
    notti = notti or C.NOTTI
    m, mm = mondi(seme)
    dati.controlla_mondo(m, log)
    es, esm = dati.esempi_sonno(m["giornate"]), dati.esempi_sonno(mm["giornate"])
    cp, cpm = F.coppie(tok, es), F.coppie(tok, esm)
    idx_notte = {n: [k for k, e in enumerate(es) if m["giornate"][e["i"]]["notte"] == n] for n in range(1, C.NOTTI + 1)}
    bud = F.budget()
    passi = max(1, int(B / bud["s_passo"]))
    _, tetto = dati.tetto_token(m, tok)
    riserva = bud["riserva_riscrittura"]
    gen = F.generici(tok, base)
    f_stato = dir_r / "stato.json"
    st = carica_json(dir_r, "stato.json") if f_stato.exists() else dict(
        notte=0, credito={"T": 0.0, "TP": 0.0}, profili={"T": "", "TP": ""}, conti={c: [] for c in ["P", "Pmesc", "T", "TP"]},
        sorpresa={}, notte4=[], piano_P=[], B=B, passi=passi, tetto=tetto, variante=variante)
    log(f"Seme {seme}: B={B} s, {passi} passi per notte ({bud['s_passo']} s/passo), tetto {tetto} token, T '{variante}'")
    for n in range(st["notte"] + 1, notti + 1):
        nuove = [g for g in m["giornate"] if g["notte"] == n]
        vecchie = [g for g in m["giornate"] if g["notte"] < n]
        if n >= 2 and not solo_T:
            campione = random.Random(seme * 7 + n).sample(nuove, min(C.SORPRESA_GIORNATE, len(nuove)))
            base, st["sorpresa"][str(n)] = sorpresa(tok, base, m, campione, cart, n - 1, st["profili"])
        riga = {}
        if not solo_T:
            lista = piano(n, idx_notte, passi, random.Random(seme * 100 + n))
            st["piano_P"] += lista
            for c, cc in (("P", cp), ("Pmesc", cpm)):
                prec = percorso_adapter(cart, f"{c}_n{n - 1}") if n > 1 else None
                base, s = sonno(tok, base, [cc[i] for i in lista], f"{c}_n{n}", cart, passi=passi, generici=gen,
                                seme=seme * 100 + n, continua_da=prec, riscaldamento=C.RISCALDAMENTO if n == 1 else 0,
                                **F.kw_sonno())
                st["conti"][c].append(dict(notte=n, secondi=s["secondi_gpu"], scartati=s["secondi_scartati"],
                                           passi=s["passi"], token_addestrati=s["token_risposta"]))
                riga[c] = s["secondi_gpu"]
        # T: a tempo, con credito di +-25% portato alla notte dopo
        b_T = B + st["credito"]["T"]
        prof, s = notte_T(tok, base, st["profili"]["T"], nuove, vecchie, b_T, variante, tetto, riserva, seme * 100 + n)
        riserva = max(riserva, s["quota_fissa_riscrittura"])
        st["profili"]["T"] = prof
        st["credito"]["T"] = max(-C.CREDITO * B, min(C.CREDITO * B, b_T - s["secondi_gpu"]))
        st["conti"]["T"].append(dict(notte=n, secondi=s["secondi_gpu"], budget_notte=round(b_T, 2), **s))
        riga["T"] = s["secondi_gpu"]
        if s["giornate_lette"] < C.T_GIORNATE_LETTE_MIN:
            log(f"  AVVISO: T ha letto solo {s['giornate_lette']} giornate (< {C.T_GIORNATE_LETTE_MIN})")
        if s["quota_fissa_riscrittura"] > C.QUOTA_FISSA_T_MAX * B:
            log(f"  AVVISO: la riscrittura costa {s['quota_fissa_riscrittura']} s, oltre il 30% di B")
        if not solo_T:
            b_TP = B + st["credito"]["TP"]
            prof2, s1 = notte_T(tok, base, st["profili"]["TP"], nuove, vecchie, b_TP * C.FRAZIONE_TP, variante, tetto,
                                riserva, seme * 100 + n + 50)
            st["profili"]["TP"] = prof2
            prec = percorso_adapter(cart, f"TP_n{n - 1}") if n > 1 else None
            base, s2 = notte_TP_lora(tok, base, prof2, b_TP - s1["secondi_gpu"], f"TP_n{n}", cart, prec, gen,
                                     seme * 100 + n, bud["s_passo"], C.RISCALDAMENTO if n == 1 else 0)
            if s2["passi"] == 0 and prec is not None:          # nessun passo: si copia l'adapter di ieri
                shutil.copytree(prec, cart / f"TP_n{n}", dirs_exist_ok=True)
            speso = s1["secondi_gpu"] + s2["secondi_gpu"]
            st["credito"]["TP"] = max(-C.CREDITO * B, min(C.CREDITO * B, b_TP - speso))
            st["conti"]["TP"].append(dict(notte=n, secondi=round(speso, 2), secondi_T=s1["secondi_gpu"],
                                          secondi_lora=s2["secondi_gpu"], passi_lora=s2["passi"],
                                          giornate_lette=s1["giornate_lette"], budget_notte=round(b_TP, 2)))
            riga["TP"] = round(speso, 2)
        log(f"Notte {n}: secondi GPU {riga} su B={B} s (T ha letto {s['giornate_lette']} giornate)")
        if n == C.NOTTE_INTERMEDIA and C.TAGLI["lettura_notte4"] and not solo_T:
            base, st["notte4"] = lettura_diretta(tok, base, m, cart, n, st["profili"]["T"])
        st["notte"] = n
        salva_json(dir_r, "stato.json", st)
        salva_json(dir_r, f"profili_n{n}.json", st["profili"])
        if not solo_T and n > 1 and n - 1 != C.NOTTE_INTERMEDIA:        # disco: si tengono solo notte 4 e l'ultima
            for c in CONDIZIONI_PESI:
                shutil.rmtree(cart / f"{c}_n{n - 1}", ignore_errors=True)
    if not solo_T:
        st["esposizioni_per_regola"] = esposizioni(m, es, st["piano_P"])
        log(f"Esposizioni medie per regola di P alla fine: {st['esposizioni_per_regola']}")
        salva_json(dir_r, "stato.json", st)
    return base, st


def lettura_diretta(tok, base, m, cart, n, prof_T):
    ids = V.ids_lettere(tok)
    dom = [d for d in dati.domande_test(m) if d["tipo"] == "regola" and d["forma"] == "diretta"]
    out = _etichetta(V.leggi(tok, base, dom, ids, prof_T), "T", m["seme"])
    model = carica_adapters(base, cart, [f"{c}_n{n}" for c in CONDIZIONI_PESI])
    for c in CONDIZIONI_PESI:
        with con_adapter(model, f"{c}_n{n}"):
            out += _etichetta(V.leggi(tok, model, dom, ids), c, m["seme"])
    riass = {c: V.riassunto([r for r in out if r["cond"] == c])["corretto"] for c in ["T"] + CONDIZIONI_PESI}
    log(f"Lettura diretta dopo la notte {n}: {riass}")
    return _scarica(model), dict(riassunto=riass, risposte=out)


def _etichetta(righe, cond, seme):
    for r in righe:
        r["cond"], r["seme"] = cond, seme
    return righe


# ------------------------------------------------------------------------------------------------ valuta ---------
def _dirette(dom):
    return [d for d in dom if d["tipo"] == "regola" and d["forma"] == "diretta"
            and d["rot"] == list(BS.SLOT).index(d["slot"]) % 4]


def fase_valuta(tok, base, seme):
    dir_r, cart = cartelle(seme)
    st = carica_json(dir_r, "stato.json")
    m, _ = mondi(seme)
    ids = V.ids_lettere(tok)
    dom = dati.domande_test(m)
    rng = random.Random(seme)
    prof_T, prof_TP = st["profili"]["T"], st["profili"]["TP"]
    oracolo = dati.profilo_vero(m, rng)
    oracolo_tetto = taglia("\n".join(oracolo), tok, st["tetto"])
    indice = V.IndiceRAG(tok, base, m["giornate"])
    modo = F.modo()
    risp = []
    contesti = {"M0": None, "ORACOLO": "\n".join(oracolo), "ORACOLO-tetto": oracolo_tetto,
                "RAG-3": lambda d: indice.cerca(d["domanda"], C.RAG_K[0]), "T": prof_T, "T½": prof_TP}
    if C.TAGLI["rag16"]:
        contesti["RAG-16"] = lambda d: indice.cerca(d["domanda"], C.RAG_K[1])
    for c, ctx in contesti.items():
        risp += _etichetta(V.leggi(tok, base, dom, ids, ctx), c, seme)
        log(f"  {c}: {V.riassunto([r for r in risp if r['cond'] == c])}")
    for c, ctx in (("M0", None), ("T", prof_T), ("T½", prof_TP)):
        risp += _etichetta(V.leggi_implicita(tok, base, m, m["sonde"], ctx), c, seme)
    pens = {"ORACOLO": "\n".join(oracolo), "T": prof_T} if seme in C.SEMI_PENSIERO else {}
    if modo == "pensiero":
        pens = {c: ctx for c, ctx in contesti.items() if not callable(ctx)}
    for c, ctx in pens.items():
        risp += _etichetta(V.leggi_pensiero(tok, base, _dirette(dom), ids, ctx), f"{c}-pensiero", seme)
    ppl = {"base": perplessita(tok, base, TESTO_GENERICO)}
    nomi = {c: f"{c}_n{st['notte']}" for c in CONDIZIONI_PESI}
    model = carica_adapters(base, cart, list(nomi.values()))
    for c, n in list(nomi.items()) + [("P+T", nomi["P"])]:
        ctx = prof_T if c == "P+T" else None
        with con_adapter(model, n):
            risp += _etichetta(V.leggi(tok, model, dom, ids, ctx), c, seme)
            if c != "P+T":
                risp += _etichetta(V.leggi_implicita(tok, model, m, m["sonde"]), c, seme)
                ppl[c] = perplessita(tok, model, TESTO_GENERICO)
            if (seme in C.SEMI_PENSIERO and c in ("P", "TP")) or modo == "pensiero":
                risp += _etichetta(V.leggi_pensiero(tok, model, _dirette(dom), ids, ctx), f"{c}-pensiero", seme)
        log(f"  {c}: {V.riassunto([r for r in risp if r['cond'] == c and r['tipo'] != 'implicita'])}")
    base = _scarica(model)
    qual = {"T": V.qualita_profilo(prof_T, m), "T½": V.qualita_profilo(prof_TP, m),
            "ORACOLO-tetto": V.qualita_profilo(oracolo_tetto, m)}
    salva_json(dir_r, "risposte.json", risp)
    salva_json(dir_r, "valutazione.json", dict(perplessita=ppl, qualita_profilo=qual, modo=modo))
    log(f"Perplessita': {ppl}; qualita' profilo T: {qual['T']['perc_giuste']}% righe giuste")
    riepilogo_seme(seme)
    return base


# --------------------------------------------------------------------------------------------- riepilogo ---------
def ok_regole(risp, cond, seme, implicita=False, forma=None, cambia=False):
    tipo = "implicita" if implicita else ("cambia" if cambia else "regola")
    righe = [r for r in risp if r["cond"] == cond and r["seme"] == seme and r["tipo"] == tipo]
    if implicita:
        slot_cambia = {r["slot"] for r in risp if r["tipo"] == "cambia"}
        righe = [r for r in righe if r["slot"] not in slot_cambia]
    return {k: v["ok"] for k, v in V.per_regola(righe, forma).items()}


def confronto(R, c1, c2, implicita=False, filtro=None, forma=None):
    """c2 - c1 appaiato per regola, bootstrap sugli slot dentro il seme. R: {seme: risposte}."""
    unita, per_seme = [], {}
    for seme, risp in R.items():
        a, b = ok_regole(risp, c1, seme, implicita, forma), ok_regole(risp, c2, seme, implicita, forma)
        k = [x for x in a if x in b and (filtro is None or filtro(seme, x))]
        if not k:
            continue
        d = [(seme, x[0], b[x] - a[x]) for x in k]
        unita += d
        per_seme[seme] = round(100 * sum(x[2] for x in d) / len(d), 1)
    ic = V.bootstrap_slot(unita)
    return dict(diff=ic[0] if ic else None, ic95=ic[1:] if ic else None, per_seme=per_seme, n=len(unita))


def media(R, cond, implicita=False, forma=None):
    v = [x for seme, r in R.items() for x in ok_regole(r, cond, seme, implicita, forma).values()]
    return round(100 * sum(v) / len(v), 1) if v else None


def riepilogo_seme(seme):
    """Riepilogo di un seme + punto di arresto dopo il seme 1."""
    dir_r, _ = cartelle(seme)
    R = {seme: carica_json(dir_r, "risposte.json")}
    esp = confronto(R, "Pmesc", "P")
    imp = confronto(R, "Pmesc", "P", implicita=True)
    soglia = C.SOGLIE["arresto_seme1"]
    arresto = (esp["diff"] or 0) < soglia and (imp["diff"] or 0) < soglia
    testo = (f"# Seme {seme}\n\nP - P-mesc esplicito {esp}\n\nP - P-mesc implicito {imp}\n\n"
             + ("**ARRESTO** (seme 1): P - P-mesc < +5 sia esplicito sia implicito: non lanciare i semi 2 e 3.\n"
                if seme == 1 and arresto else "Si prosegue.\n"))
    (dir_r / "RIEPILOGO_seme.md").write_text(testo, encoding="utf-8")
    log(testo)


def fase_riepilogo():
    S = C.SOGLIE
    R, VAL, ST = {}, {}, {}
    for seme in C.SEMI:
        dir_r, _ = cartelle(seme)
        if (dir_r / "risposte.json").exists():
            R[seme] = carica_json(dir_r, "risposte.json")
            VAL[seme] = carica_json(dir_r, "valutazione.json")
            ST[seme] = carica_json(dir_r, "stato.json")
    if not R:
        log("Nessun seme valutato.")
        return
    conds = ["M0", "ORACOLO", "ORACOLO-tetto", "RAG-3", "RAG-16", "T", "T½", "P", "TP", "Pmesc", "P+T"]
    tab = {}
    for c in conds:
        righe = [r for s in R for r in R[s] if r["cond"] == c]
        if not righe:
            continue
        x = V.riassunto([r for r in righe if r["tipo"] != "implicita"])
        x["corretto"] = media(R, c)
        x["diretta"], x["indiretta"] = media(R, c, forma="diretta"), media(R, c, forma="indiretta")
        imp = [r for r in righe if r["tipo"] == "implicita"]
        if imp:
            x.update(V.riassunto_implicito(imp))
            x["implicito"] = media(R, c, implicita=True)
        x["per_seme"] = {s: media({s: R[s]}, c) for s in R}
        tab[c] = x
    g = lambda c, k: tab.get(c, {}).get(k)
    # budget
    budget, ok_budget = {}, True
    for c in ["P", "Pmesc", "T", "TP"]:
        for s, st in ST.items():
            sec = [n["secondi"] for n in st["conti"][c]]
            B = st["B"]
            tot = sum(sec)
            fuori = [i + 1 for i, x in enumerate(sec) if abs(x - B) > S["budget_notte"] / 100 * B]
            ok_tot = abs(tot - len(sec) * B) <= S["budget_totale"] / 100 * len(sec) * B
            ok_budget &= ok_tot and not fuori
            budget[f"{c} seme {s}"] = dict(totale=round(tot, 1), atteso=len(sec) * B, notti_fuori_15=fuori,
                                           totale_ok=ok_tot, per_notte=sec)
    validita = {"ORACOLO >= 85%": (g("ORACOLO", "corretto") or 0) >= S["oracolo_min"],
                "P-mesc <= 35%": (g("Pmesc", "corretto") or 0) <= S["mesc_max"],
                "M0 <= 35%": (g("M0", "corretto") or 0) <= S["m0_max"],
                "budget +-15% per notte e +-5% in totale": ok_budget,
                "massa lettere >= 0.5": (g("ORACOLO", "massa_lettere") or 0) >= S["massa_lettere_min"]}
    h1 = confronto(R, "Pmesc", "P")
    pos = sum(1 for v in h1["per_seme"].values() if v > 0)
    h1_ok = (h1["diff"] or -99) >= S["h1_diff"] and h1["ic95"] and h1["ic95"][0] > 0 and pos >= min(S["h1_semi_positivi"], len(R))
    imp = confronto(R, "Pmesc", "P", implicita=True)
    h2 = confronto(R, "T", "P")
    qual_T = [VAL[s]["qualita_profilo"]["T"]["perc_giuste"] for s in VAL]
    forza_T = (sum(qual_T) / len(qual_T) >= S["forza_T_righe_giuste"]) or \
        ((g("P", "corretto") or 0) >= (g("ORACOLO-tetto", "corretto") or 0) - S["forza_T_tetto_margine"])
    d2 = h2["diff"] or 0
    if not h1_ok:
        esito = "MUTO" if (imp["diff"] or -99) >= S["muto_implicito_diff"] and imp["ic95"] and imp["ic95"][0] > 0 else "NIENTE"
    elif d2 >= S["h2_vincono_pesi"] and h2["ic95"][0] > 0 and forza_T:
        esito = "VINCONO I PESI"
    elif d2 >= S["h2_vincono_pesi"] and not forza_T:
        esito = "PESI AVANTI MA T DEBOLE (rilanciare T con thinking negli appunti prima di concludere)"
    elif -d2 >= S["h2_vincono_pesi"] and h2["ic95"][1] < 0:
        esito = "VINCE IL TESTO"
    elif S["h2_quarto_seme"][0] <= d2 <= S["h2_quarto_seme"][1] and h2["ic95"][0] <= 0 and len(R) == 3:
        esito = "NON SI DECIDE (un 4o seme, una volta sola)"
    elif abs(d2) < S["h2_pareggio"]:
        esito = "PAREGGIO"
    else:
        esito = "NON SI DECIDE"
    decisioni = {"VINCONO I PESI": "Abitudini nei pesi in brAIn; poi storie piu' lunghe (R = 96, 600 giornate) e P+T come prodotto.",
                 "PAREGGIO": "Profilo testuale come memoria delle abitudini; ai pesi latenza, finestra, privacy; guardare TP - T-mezzo.",
                 "VINCE IL TESTO": "Niente abitudini nei pesi sul 1.7B; pesi per episodi e tempo (linea esp. 2).",
                 "MUTO": "Prossimo esperimento sul canale di lettura (sonno che rivive giornate simili), non sui pesi.",
                 "NIENTE": "Risultato negativo da scrivere in RISULTATI."}
    assenti = {s: set(map(tuple, VAL[s]["qualita_profilo"]["T"]["regole_coperte"])) for s in VAL}
    forti = {s: {x["nome"] for x in dati.crea_mondo(s, "principale")["slot"] if x["forza"] >= 0.8} for s in R}
    sec = {"saturazione T - T½": confronto(R, "T½", "T"), "trasloco TP - T½": confronto(R, "T½", "TP"),
           "complementari P+T - T": confronto(R, "T", "P+T"),
           "P - P-mesc sulle regole assenti dal profilo T": confronto(R, "Pmesc", "P", filtro=lambda s, k: k not in assenti[s]),
           "P - P-mesc forma diretta": confronto(R, "Pmesc", "P", forma="diretta"),
           "P - P-mesc forma indiretta": confronto(R, "Pmesc", "P", forma="indiretta"),
           "P - P-mesc regole forti (0,80)": confronto(R, "Pmesc", "P", filtro=lambda s, k: k[0] in forti[s]),
           "P - P-mesc regole deboli (0,55)": confronto(R, "Pmesc", "P", filtro=lambda s, k: k[0] not in forti[s]),
           "P - T (implicito)": confronto(R, "T", "P", implicita=True)}
    ppl = {s: VAL[s]["perplessita"] for s in VAL}
    sat = sec["saturazione T - T½"]["diff"] or 0
    nota_sat = ("il budget non limita T" if sat < S["saturazione_T_ok"] else
                "conclusioni solo 'a parita' di budget'" if sat >= S["saturazione_T_limite"] else "intermedio")
    out = dict(tabella=tab, validita=validita, H1=h1, H1_ok=bool(h1_ok), implicito=imp, H2=h2, forza_T=forza_T,
               esito=esito, secondarie=sec, perplessita=ppl, budget=budget, qualita_profilo={s: VAL[s]["qualita_profilo"] for s in VAL},
               notte4={s: ST[s].get("notte4", {}).get("riassunto") for s in ST},
               sorpresa={s: ST[s].get("sorpresa") for s in ST})
    salva_json(C.DIR_PRINCIPALE, "riepilogo.json", out)
    salva_json(C.DIR_PRINCIPALE, "risposte.json", {str(s): R[s] for s in R})
    col = ["corretto", "grezzo", "diretta", "indiretta", "p_giusta", "mai_bilanciata", "falsi_ricordi", "implicito",
           "p_vera", "cambia_nuova", "cambia_vecchia", "massa_lettere"]
    righe = ["| Condizione | " + " | ".join(col) + " | per seme |", "|" + " --- |" * (len(col) + 2)]
    for c in tab:
        righe.append(f"| {c} | " + " | ".join(str(g(c, k)) for k in col) + f" | {tab[c]['per_seme']} |")
    bud = "\n".join(f"- {k}: totale {v['totale']} s su {v['atteso']} s ({'ok' if v['totale_ok'] else 'FUORI'}), "
                    f"notti fuori +-15%: {v['notti_fuori_15'] or 'nessuna'}" for k, v in budget.items())
    testo = (f"# Abitudini dai pesi - riepilogo ({len(R)} semi){' (RAPIDO: prova a secco)' if C.RAPIDO else ''}\n\n"
             f"## Esito: **{esito}**\n\n{decisioni.get(esito.split(' (')[0], '')}\n\n"
             f"- H1 P - P-mesc (esplicito, corretto): {h1['diff']} punti, IC95 {h1['ic95']}, per seme {h1['per_seme']} -> "
             f"{'OK' if h1_ok else 'no'} (soglia +{S['h1_diff']}, IC > 0, positivo in >= 2 semi)\n"
             f"- Implicito P - P-mesc: {imp['diff']} [IC95 {imp['ic95']}]\n"
             f"- H2 P - T: {h2['diff']} punti, IC95 {h2['ic95']}, per seme {h2['per_seme']}; forza di T: "
             f"{'ok' if forza_T else 'NO'} (righe giuste del profilo {qual_T})\n"
             f"- Saturazione T - T½: {sat} -> {nota_sat}\n\n"
             "Validita': " + "; ".join(f"{k}: {'ok' if v else 'NO'}" for k, v in validita.items()) +
             "\n\n## Condizioni (in %, corretto = doppio centraggio, caso 25%)\n\n" + "\n".join(righe) +
             "\n\n## Secondarie (non decidono)\n\n" + "\n".join(f"- {k}: {v['diff']} [IC95 {v['ic95']}] per seme {v['per_seme']}"
                                                         for k, v in sec.items()) +
             f"\n- Perplessita' (danno se > 1,5 x base): {ppl}\n\n## Budget (secondi GPU per condizione)\n\n{bud}\n\n"
             "Nota: lo schema del diario e' fisso e noto; un registro strutturato + uno strumento che conta risolverebbe "
             "tutto (= ORACOLO). Il risultato vale per una memoria non strutturata.\n")
    (C.DIR_PRINCIPALE / "RIEPILOGO.md").write_text(testo, encoding="utf-8")
    log(testo)


# ---------------------------------------------------------------------------------------------- taratura ---------
def fase_taratura(tok, base, B):
    """Seme 0, fuori dai risultati: 3 varianti del sonno testuale, 2 notti ciascuna; vince il profilo con piu'
    regole giuste (contate sulla CPU). La variante vincente resta fissa per tutti i semi."""
    ris = {}
    for v in C.T_VARIANTI:
        dir_r, _ = cartelle(C.SEME_TARATURA)
        shutil.rmtree(dir_r, ignore_errors=True)
        base, st = fase_notti(tok, base, C.SEME_TARATURA, B, v, solo_T=True, notti=2)
        m, _ = mondi(C.SEME_TARATURA)
        q = V.qualita_profilo(st["profili"]["T"], m)
        ris[v] = dict(qualita=q, conti=st["conti"]["T"])
        log(f"Taratura T '{v}': {q['giuste']} giuste, {q['sbagliate']} sbagliate, {q['illeggibili']} illeggibili")
    scelta = max(C.T_VARIANTI, key=lambda v: (ris[v]["qualita"]["giuste"], -ris[v]["qualita"]["sbagliate"], v == "conteggi"))
    salva_json(C.DIR_COMUNI, "taratura_T.json", dict(variante=scelta, risultati=ris))
    log(f"Variante di T scelta: {scelta}")
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", default="tutto", choices=["prova", "generici", "limite", "taratura_T", "notti", "valuta",
                                                         "riepilogo", "tutto"])
    ap.add_argument("--seme", type=int, default=1)
    ap.add_argument("--rapido", action="store_true", help="prova a secco (numeri piccoli)")
    ap.add_argument("--budget", type=float, default=None, help="B in secondi per notte (altrimenti dalla Prova 0)")
    ap.add_argument("--modello", default=None)
    ap.add_argument("--4bit", dest="q4", action="store_true")
    a = ap.parse_args()
    if a.modello:
        C.NOME_MODELLO = a.modello
    C.QUANT_4BIT = a.q4
    F.avvia("abit", a.fase + (f"_s{a.seme}" if a.fase in ("tutto", "notti", "valuta") else ""), a.rapido)
    B = scegli_B(a.budget)
    t0 = time.time()
    if a.fase != "riepilogo":
        tok, base = F.carica()
        if a.fase == "prova":
            base = F.fase_prova(tok, base)
        if a.fase == "generici":
            F.fase_generici(tok, base)
        if a.fase == "limite":
            F.fase_limite(tok, base)
        if a.fase == "taratura_T":
            base = fase_taratura(tok, base, B)
        if a.fase in ("notti", "tutto"):
            base, _ = fase_notti(tok, base, a.seme, B, variante_T())
        if a.fase in ("valuta", "tutto"):
            base = fase_valuta(tok, base, a.seme)
    if a.fase in ("riepilogo", "tutto"):
        fase_riepilogo()
    log(f"=== Fine, {(time.time() - t0) / 60:.1f} minuti ===")


if __name__ == "__main__":
    main()
