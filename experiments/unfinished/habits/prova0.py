# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Abitudini dai pesi: PROVA 0 (da lanciare per prima, ~1 ora di GPU).

Domanda: un Qwen3-1.7B che dorme (LoRA) su 400 giornate impara regole CONDIZIONALI che nessuna giornata dice?
Lo stesso generatore e lo stesso sonno della prova principale, in piccolo: 4 slot condizionali (16 regole) + 2 monete.
Sonni: S1 (seme 1), S2 (seme 2, altra mappatura), MESC (seme 1 con le scelte mescolate: legame rotto).
Checkpoint a 150/300/600 passi = curva della dose. Decisione automatica scritta in RIEPILOGO.md e decisione_prova0.json.

Uso:  python prova0.py --fase tutto            (= prova se manca budget.json, generici, limite, sonni, valuta, riepilogo)
      python prova0.py --fase prova|generici|limite|sonni|valuta|riepilogo
      python prova0.py --fase dose             (esito NIENTE: S1 fino a 1.200 passi)
      python prova0.py --fase salvataggio      (esito MUTO: lettura col thinking + LoRA solo MLP degli strati centrali)
      --rapido: prova a secco con numeri piccoli
"""
import argparse
import random
import time
from collections import Counter

import banche_sonno as BS
import config as C
import dati
import fasi_comuni as F
import valuta as V
from comune_pensiero import (carica_adapters, carica_json, con_adapter, log, percorso_adapter, salva_json, sonno)

RUN = {"S1": (1, False), "S2": (2, False), "MESC": (1, True)}


def mondo(seme, mesc=False):
    m = dati.crea_mondo(seme, "prova0")
    return dati.mescola(m, seme) if mesc else m


def flusso(n_esempi, passi, seme):
    """Ordine fisso degli esempi di memoria (epoche mescolate una dopo l'altra), uguale per S1 e MESC."""
    rng, out = random.Random(seme), []
    while len(out) < passi * C.MEMORIA_PER_PASSO:
        idx = list(range(n_esempi))
        rng.shuffle(idx)
        out += idx
    return out


def esposizioni(m, esempi, idx):
    """Esposizioni medie per regola condizionale: esempi (racconto o domanda sullo slot) di una giornata in cui la
    regola vale."""
    per_i = {g["i"]: g for g in m["giornate"]}
    conta = Counter()
    for k in idx:
        e = esempi[k]
        g = per_i[e["i"]]
        for s in m["slot"]:
            if s["gov"] and s["nome"] in g["scelte"] and (e["slot"] is None or e["slot"] == s["nome"]):
                conta[(s["nome"], dati.valore(g, s["gov"]))] += 1
    return round(sum(conta.values()) / max(1, len(conta)), 1)


def allena(tok, base, run, seme, mesc, fino, gen, dal=0, strati=None, target=None, nome=None):
    m = mondo(seme, mesc)
    es = dati.esempi_sonno(m["giornate"])
    cp = F.coppie(tok, es)
    ordine = flusso(len(es), max(fino), seme)
    cart, prec, fatti, stat = C.DIR_ADAPTER / "prova0", None, dal, {}
    if dal:
        prec = percorso_adapter(cart, f"{run}_{dal}")
    for ck in fino:
        seg = ordine[fatti * C.MEMORIA_PER_PASSO:ck * C.MEMORIA_PER_PASSO]
        kw = F.kw_sonno()
        if target:
            kw["target"] = target
        n = f"{nome or run}_{ck}"
        base, st = sonno(tok, base, [cp[i] for i in seg], n, cart, passi=ck - fatti, generici=gen,
                         seme=seme * 1000 + ck, continua_da=prec, riscaldamento=C.RISCALDAMENTO if prec is None else 0,
                         strati=strati, **kw)
        st["esposizioni_per_regola"] = esposizioni(m, es, ordine[:ck * C.MEMORIA_PER_PASSO])
        st.pop("tempi_passo")
        stat[n] = st
        prec, fatti = percorso_adapter(cart, n), ck
    return base, stat


def fase_sonni(tok, base):
    gen = F.generici(tok, base)
    stat = {}
    for run, (seme, mesc) in RUN.items():
        base, s = allena(tok, base, run, seme, mesc, C.P0_CHECKPOINT, gen)
        stat.update(s)
    salva_json(C.DIR_PROVA0, "sonni.json", stat)
    return base


def _etichetta(righe, cond, seme):
    for r in righe:
        r["cond"], r["seme"] = cond, seme
    return righe


def valuta_adapter(tok, base, nomi, ids, pensiero=False):
    """Lettura esplicita (+ implicita) di adapter gia' salvati; nomi: lista di (nome adapter, run)."""
    model = carica_adapters(base, C.DIR_ADAPTER / "prova0", [n for n, _ in nomi])
    out = []
    for n, run in nomi:
        seme, mesc = RUN.get(run, (1, False))
        m = mondo(seme)                           # le domande sono quelle del mondo vero (MESC: del seme 1)
        dom = dati.domande_test(m)
        with con_adapter(model, n):
            if pensiero:
                out += _etichetta(V.leggi_pensiero(tok, model, _dirette(dom), ids), f"{n}-pensiero", seme)
            else:
                out += _etichetta(V.leggi(tok, model, dom, ids), n, seme)
                out += _etichetta(V.leggi_implicita(tok, model, m, m["sonde"]), n, seme)
    base = model.unload()
    if hasattr(base, "peft_config"):
        del base.peft_config
    return base, out


def _dirette(dom):
    """Domande dirette, una rotazione (la stessa per le 4 regole di uno slot: il centraggio toglie la lettera)."""
    return [d for d in dom if d["tipo"] == "regola" and d["forma"] == "diretta"
            and d["rot"] == list(BS.SLOT).index(d["slot"]) % 4]


def fase_valuta(tok, base):
    ids = V.ids_lettere(tok)
    risp = []
    for seme in C.P0_SEMI:
        m = mondo(seme)
        dom = dati.domande_test(m)
        prof = "\n".join(dati.profilo_vero(m, random.Random(seme)))
        tab = dati.tabella_compatta(m["giornate"][:C.P0_TABELLA_GIORNATE])
        risp += _etichetta(V.leggi(tok, base, dom, ids), "M0", seme)
        risp += _etichetta(V.leggi_implicita(tok, base, m, m["sonde"]), "M0", seme)
        risp += _etichetta(V.leggi(tok, base, dom, ids, prof), "ORACOLO", seme)
        risp += _etichetta(V.leggi(tok, base, [d for d in dom if d["tipo"] in ("regola", "moneta")], ids, tab, batch=1),
                           "DIARIO", seme)
        risp += _etichetta(V.leggi_pensiero(tok, base, _dirette(dom), ids, prof), "ORACOLO-pensiero", seme)
        if F.modo() == "pensiero":
            risp += _etichetta(V.leggi_pensiero(tok, base, _dirette(dom), ids), "M0-pensiero", seme)
        salva_json(C.DIR_PROVA0, "risposte.json", risp)
    nomi = [(f"{r}_{ck}", r) for r in RUN for ck in C.P0_CHECKPOINT]
    base, out = valuta_adapter(tok, base, nomi, ids)
    risp += out
    ultimi = [(f"{r}_{C.P0_CHECKPOINT[-1]}", r) for r in (RUN if F.modo() == "pensiero" else ("S1", "S2"))]
    base, out = valuta_adapter(tok, base, ultimi, ids, pensiero=True)
    risp += out
    salva_json(C.DIR_PROVA0, "risposte.json", risp)
    return base


# --------------------------------------------------------------------------------------------- riepilogo ---------
def regole(risp, cond, seme, implicita=False, forma=None):
    righe = [r for r in risp if r["cond"] == cond and r["seme"] == seme
             and (r["tipo"] == "implicita") == implicita and r["tipo"] != "moneta"]
    return {k: v["ok"] for k, v in V.per_regola(righe, forma).items() if k[1] is not None}


def verdetto(risp, condS, condM, implicita, diff_min, val_min):
    """condS: {seme: condizione}; condM: condizione di controllo (seme 1). S - MESC con bootstrap sugli slot."""
    okM = regole(risp, condM, 1, implicita)
    mM = 100 * sum(okM.values()) / max(1, len(okM))
    unita, tutte, per_seme = [], [], {}
    for seme, c in condS.items():
        okS = regole(risp, c, seme, implicita)
        if not okS:
            continue
        for k, v in okS.items():
            rif = okM.get(k, mM / 100) if seme == 1 else mM / 100     # seme 2: la media di MESC come riferimento
            unita.append((seme, k[0], v - rif))
        tutte += list(okS.values())
        per_seme[seme] = round(100 * sum(okS.values()) / len(okS) - mM, 1)
    if not tutte:
        return dict(ok=False, nota="nessun dato")
    S = 100 * sum(tutte) / len(tutte)
    ic = V.bootstrap_slot(unita)
    ok = S - mM >= diff_min and S >= val_min and all(x > 0 for x in per_seme.values())
    return dict(ok=ok, S=round(S, 1), MESC=round(mM, 1), diff=round(S - mM, 1), ic95=ic[1:] if ic else None, per_seme=per_seme,
                p_caso=round(V.binom_p(sum(tutte), len(tutte)), 4), n_regole=len(tutte))


def fase_riepilogo():
    risp = carica_json(C.DIR_PROVA0, "risposte.json")
    sonni = carica_json(C.DIR_PROVA0, "sonni.json") if (C.DIR_PROVA0 / "sonni.json").exists() else {}
    budget = carica_json(C.DIR_COMUNI, "budget.json") if (C.DIR_COMUNI / "budget.json").exists() else {}
    modo = F.modo()
    S = C.SOGLIE
    conds = sorted({(r["cond"]) for r in risp}, key=lambda c: (c.split("_")[0], len(c), c))
    tab = {}
    for c in conds:
        rr = [r for r in risp if r["cond"] == c]
        esp = [r for r in rr if r["tipo"] != "implicita"]
        imp = [r for r in rr if r["tipo"] == "implicita"]
        sm = {}
        for seme in sorted({r["seme"] for r in rr}):            # numeri per seme, poi media pesata sulle regole
            sm[seme] = V.riassunto([r for r in esp if r["seme"] == seme])
            sm[seme].update(V.riassunto_implicito([r for r in imp if r["seme"] == seme]) if imp else {})
        unito = V.riassunto(esp) if esp else {}
        ok = [v for seme in sm for v in regole(risp, c, seme).values()]
        unito["corretto"] = round(100 * sum(ok) / len(ok), 1) if ok else None
        if imp:
            oki = [v for seme in sm for v in regole(risp, c, seme, True).values()]
            unito.update(V.riassunto_implicito(imp))
            unito["implicito"] = round(100 * sum(oki) / len(oki), 1)
        unito["per_seme"] = sm
        tab[c] = unito
    ultimo = C.P0_CHECKPOINT[-1]
    g = lambda c, k: tab.get(c, {}).get(k)
    lettura = "-pensiero" if modo == "pensiero" else ""
    validita = {
        "ORACOLO >= 85%": (g("ORACOLO" + lettura, "corretto") or 0) >= S["oracolo_min"],
        "MESC <= 35% (condizionali)": (g(f"MESC_{ultimo}{lettura}", "corretto") or 0) <= S["mesc_max"],
        "MESC >= 50% sulle monete": (g(f"MESC_{ultimo}", "moneta") or 0) >= S["moneta_mesc_min"],
        "M0 <= 35%": (g("M0" + lettura, "corretto") or 0) <= S["m0_max"],
        "massa lettere ORACOLO >= 0.5": (g("ORACOLO", "massa_lettere") or 0) >= S["massa_lettere_min"],
    }
    curva = {}
    for ck in C.P0_CHECKPOINT:
        cS = {1: f"S1_{ck}{lettura}", 2: f"S2_{ck}{lettura}"}
        imp = verdetto(risp, {1: f"S1_{ck}", 2: f"S2_{ck}"}, f"MESC_{ck}", True, S["p0_implicito_diff"], S["p0_implicito_min"])
        esp = verdetto(risp, cS, f"MESC_{ck}{lettura}", False, S["p0_esplicito_diff"], S["p0_esplicito_min"])
        ind = [v for seme in (1, 2) for v in regole(risp, f"S1_{ck}" if seme == 1 else f"S2_{ck}", seme,
                                                    forma="indiretta").values()]
        oocr = esp["ok"] and ind and 100 * sum(ind) / len(ind) >= S["p0_indiretta_oocr"]
        curva[ck] = dict(implicito=imp, esplicito=esp, oocr=bool(oocr),
                         esposizioni=sonni.get(f"S1_{ck}", {}).get("esposizioni_per_regola"))
    fin = curva[ultimo]
    if not all(validita.values()):
        esito, cosa = "VALIDITA_FALLITA", ("Correggere banca_test.py (domande/opzioni) e rifare solo la valutazione: "
                                          "python prova0.py --fase valuta, poi --fase riepilogo.")
    elif fin["implicito"]["ok"] and fin["esplicito"]["ok"]:
        esito, cosa = "OK", "Esperimento principale sul 1.7B (abitudini.py), con il B qui sotto."
    elif fin["implicito"]["ok"]:
        esito, cosa = "MUTO", "Un salvataggio (~25 min): python prova0.py --fase salvataggio. Resta muto -> piano B."
    elif fin["esplicito"]["ok"]:
        esito, cosa = "SOLO_ESPLICITO", ("Strano (esplicito senza implicito): si procede con la principale (H1 e' "
                                         "esplicita), ma rileggere le risposte.")
    else:
        esito, cosa = "NIENTE", "Un tentativo con piu' dose: python prova0.py --fase dose (S1 a 1.200 passi). No -> piano B."
    # B: il valore piu' basso tra B_MIN e B_MAX che alla notte 8 da' le esposizioni del primo checkpoint che passa
    B, esp_serve = C.B_SECONDI, None
    passa = [ck for ck in C.P0_CHECKPOINT if curva[ck]["implicito"]["ok"] and curva[ck]["esplicito"]["ok"]]
    if passa and budget:
        esp_serve = curva[passa[0]]["esposizioni"]
        B = None
        for b in range(int(C.B_MIN), int(C.B_MAX) + 1, 10 if not C.RAPIDO else 1):
            if esposizioni_principale(b, budget["s_passo"]) >= esp_serve:
                B = b
                break
        B = B or C.B_MAX
    dec = dict(esito=esito, cosa_fare=cosa, B_secondi=B, esposizioni_richieste=esp_serve, modo=modo,
               validita=validita, curva=curva, checkpoint_che_passano=passa)
    salva_json(C.DIR_PROVA0, "decisione_prova0.json", dec)
    salva_json(C.DIR_PROVA0, "riepilogo.json", dict(tabella=tab, decisione=dec, sonni=sonni))
    # ---- RIEPILOGO.md
    col = ["corretto", "grezzo", "diretta", "indiretta", "moneta", "mai_bilanciata", "implicito", "p_favorita", "massa_lettere"]
    righe = ["| Condizione | " + " | ".join(col) + " |", "|" + " --- |" * (len(col) + 1)]
    for c in conds:
        righe.append(f"| {c} | " + " | ".join(str(g(c, k)) for k in col) + " |")
    per_seme = [f"- {c}: " + "; ".join(f"seme {s}: corretto {v.get('corretto')}, implicito {v.get('implicito')}"
                                         for s, v in tab[c]["per_seme"].items()) for c in conds]
    curva_txt = [f"- passi {ck} (~{v['esposizioni']} esposizioni per regola): implicito S-MESC {v['implicito'].get('diff')} "
                 f"[IC95 {v['implicito'].get('ic95')}] (S {v['implicito'].get('S')}%, p caso {v['implicito'].get('p_caso')}, "
                 f"per seme {v['implicito'].get('per_seme')}) -> {'OK' if v['implicito']['ok'] else 'no'}; esplicito S-MESC "
                 f"{v['esplicito'].get('diff')} [IC95 {v['esplicito'].get('ic95')}] (S {v['esplicito'].get('S')}%, p caso "
                 f"{v['esplicito'].get('p_caso')}, per seme {v['esplicito'].get('per_seme')}) -> "
                 f"{'OK' if v['esplicito']['ok'] else 'no'}{'; OOCR (anche la forma indiretta >= 40%)' if v['oocr'] else ''}"
                 for ck, v in curva.items()]
    sec = "\n".join(f"- {n}: {s.get('passi')} passi, {s.get('secondi_gpu')} s GPU, loss {s.get('loss_finale')}"
                    for n, s in sonni.items())
    testo = (f"# Prova 0 - riepilogo{' (RAPIDO: prova a secco, numeri senza significato)' if C.RAPIDO else ''}\n\n"
             f"## Decisione: **{esito}**\n\n{cosa}\n\nB per notte nella principale: **{B} s** "
             f"(esposizioni richieste: {esp_serve}). Modo di lettura: {modo}.\n\n"
             f"Validita': " + "; ".join(f"{k}: {'ok' if v else 'NO'}" for k, v in validita.items()) + "\n\n"
             f"## Curva della dose (S = S1 + S2, 32 regole; MESC = seme 1 mescolato)\n\n" + "\n".join(curva_txt) +
             "\n\n## Tutte le condizioni (in %, punteggio corretto = doppio centraggio, caso 25%)\n\n" + "\n".join(righe) +
             "\n\nPer seme:\n" + "\n".join(per_seme) + "\n\n## Sonni\n\n" + sec +
             "\n\nNota: lo schema del diario e' fisso e noto; un registro strutturato + uno strumento che conta "
             "risolverebbe tutto (= ORACOLO). Il risultato vale per una memoria non strutturata.\n")
    (C.DIR_PROVA0 / "RIEPILOGO.md").write_text(testo, encoding="utf-8")
    log(testo)


def esposizioni_principale(B, s_passo):
    """Esposizioni medie per regola alla notte 8 con B secondi per notte (dati del seme 1 della principale)."""
    m = dati.crea_mondo(1, "principale")
    es = dati.esempi_sonno(m["giornate"])
    per_regola = esposizioni(m, es, range(len(es)))       # una passata = esempi per regola
    passi = int(B / s_passo)
    return per_regola * C.NOTTI * passi * C.MEMORIA_PER_PASSO / len(es)


def fase_dose(tok, base):
    gen = F.generici(tok, base)
    base, st = allena(tok, base, "S1", 1, False, [C.P0_PASSI_DOSE], gen, dal=C.P0_CHECKPOINT[-1])
    ids = V.ids_lettere(tok)
    base, out = valuta_adapter(tok, base, [(f"S1_{C.P0_PASSI_DOSE}", "S1")], ids)
    risp = carica_json(C.DIR_PROVA0, "risposte.json") + out
    salva_json(C.DIR_PROVA0, "risposte.json", risp)
    S = C.SOGLIE
    imp = verdetto(risp, {1: f"S1_{C.P0_PASSI_DOSE}"}, f"MESC_{C.P0_CHECKPOINT[-1]}", True,
                   S["p0_implicito_diff"], S["p0_implicito_min"])
    esp = verdetto(risp, {1: f"S1_{C.P0_PASSI_DOSE}"}, f"MESC_{C.P0_CHECKPOINT[-1]}", False,
                   S["p0_esplicito_diff"], S["p0_esplicito_min"])
    esito = "PASSA: principale con B = 240 s e senza TP (~8 ore)" if imp["ok"] else "NO: piano B (Qwen3-4B in 4 bit)"
    salva_json(C.DIR_PROVA0, "dose.json", dict(sonno=st, implicito=imp, esplicito=esp, esito=esito))
    log(f"Dose 1.200 passi: implicito {imp}; esplicito {esp} -> {esito}")
    return base


def fase_salvataggio(tok, base):
    """Esito MUTO. (a) lettura col thinking sugli adapter esistenti (se passa, diventa il modo); (b) se no, S1 con il
    LoRA solo MLP degli strati centrali (Wang 2025)."""
    ids = V.ids_lettere(tok)
    ultimo = C.P0_CHECKPOINT[-1]
    risp = carica_json(C.DIR_PROVA0, "risposte.json")
    gia = {r["cond"] for r in risp}
    nomi = [(f"{r}_{ultimo}", r) for r in RUN if f"{r}_{ultimo}-pensiero" not in gia]
    base, out = valuta_adapter(tok, base, nomi, ids, pensiero=True)
    risp += out
    S = C.SOGLIE
    esp = verdetto(risp, {1: f"S1_{ultimo}-pensiero", 2: f"S2_{ultimo}-pensiero"}, f"MESC_{ultimo}-pensiero", False,
                   S["p0_esplicito_diff"], S["p0_esplicito_min"])
    ris = dict(pensiero=esp)
    if esp["ok"]:
        ris["esito"] = "PASSA col thinking: il modo della principale diventa 'pensiero' (modo.json aggiornato)"
        m = carica_json(C.DIR_COMUNI, "modo.json")
        m["modo"] = "pensiero"
        salva_json(C.DIR_COMUNI, "modo.json", m)
    else:
        from peft import PeftModel  # noqa: F401  (solo per chiarezza: il LoRA nuovo usa layers_to_transform)
        L = base.config.num_hidden_layers
        strati = list(range(int(C.STRATI_CENTRALI[0] * L), int(C.STRATI_CENTRALI[1] * L) + 1))
        gen = F.generici(tok, base)
        for run in ("S1", "MESC"):
            seme, mesc = RUN[run]
            base, st = allena(tok, base, run, seme, mesc, [ultimo], gen, strati=strati, target=C.TARGET_SOLO_MLP,
                              nome=f"{run}mlp")
            ris[f"sonno_{run}mlp"] = st
        base, out = valuta_adapter(tok, base, [(f"S1mlp_{ultimo}", "S1"), (f"MESCmlp_{ultimo}", "MESC")], ids)
        risp += out
        e2 = verdetto(risp, {1: f"S1mlp_{ultimo}"}, f"MESCmlp_{ultimo}", False, S["p0_esplicito_diff"], S["p0_esplicito_min"])
        ris["solo_mlp"] = e2
        ris["esito"] = ("PASSA con LoRA solo MLP: usare TARGET_SOLO_MLP + strati centrali nella principale"
                        if e2["ok"] else "Resta muto: piano B (Qwen3-4B in 4 bit)")
    salva_json(C.DIR_PROVA0, "risposte.json", risp)
    salva_json(C.DIR_PROVA0, "salvataggio.json", ris)
    log(f"Salvataggio: {ris['esito']}")
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", default="tutto", choices=["prova", "generici", "limite", "sonni", "valuta", "riepilogo",
                                                         "dose", "salvataggio", "tutto"])
    ap.add_argument("--rapido", action="store_true", help="prova a secco (numeri piccoli)")
    ap.add_argument("--modello", default=None, help="es. Qwen3-4B per il piano B")
    ap.add_argument("--4bit", dest="q4", action="store_true", help="piano B: carica in 4 bit (bitsandbytes)")
    a = ap.parse_args()
    if a.modello:
        C.NOME_MODELLO = a.modello
    C.QUANT_4BIT = a.q4
    F.avvia("abit0", a.fase, a.rapido)
    t0 = time.time()
    if a.fase != "riepilogo":
        tok, base = F.carica()
        if a.fase == "prova" or (a.fase == "tutto" and not (C.DIR_COMUNI / "budget.json").exists()):
            base = F.fase_prova(tok, base)
        if a.fase == "generici" or (a.fase == "tutto" and not (C.DIR_COMUNI / "generici.json").exists()):
            F.fase_generici(tok, base)
        if a.fase == "limite" or (a.fase == "tutto" and not (C.DIR_COMUNI / "modo.json").exists()):
            F.fase_limite(tok, base)
        if a.fase in ("sonni", "tutto"):
            base = fase_sonni(tok, base)
        if a.fase in ("valuta", "tutto"):
            base = fase_valuta(tok, base)
        if a.fase == "dose":
            base = fase_dose(tok, base)
        if a.fase == "salvataggio":
            base = fase_salvataggio(tok, base)
    if a.fase in ("riepilogo", "tutto", "valuta"):
        fase_riepilogo()
    log(f"=== Fine, {(time.time() - t0) / 60:.1f} minuti ===")


if __name__ == "__main__":
    main()
