# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Rivivere 2 - test, scelta forzata, punteggi, diagnosi e salute (spec 5.6).

Ogni condizione risponde alle stesse 22 domande per diario (176 per notte), con il pensiero acceso, campionamento di
Qwen (T 0,6, top-p 0,95, top-k 20) e tetto di 768 token per tutti. Le domande a lettere si leggono con la SCELTA
FORZATA dopo il pensiero (sempre valida, nessuna risposta "ambigua"); si salva anche la risposta libera.
"""
import re
import zlib

import formati as FM
from comune_pensiero import (DEV, adapter_spento, genera, log, perplessita, perplessita_bersaglio, scelta_forzata,
                             separa_pensiero, TESTO_GENERICO)
from dati import parole, posizioni_eventi, radici


def seme_di(*parti):
    """Un seme per (notte, condizione): niente appaiamento domanda per domanda (problema 12)."""
    return zlib.crc32("-".join(map(str, parti)).encode()) % 100000


# ------------------------------------------------------------------------- token delle opzioni ------------------
def token_opzioni(tok, cfg, avviso=print):
    """Id dei token " A", " B", "</think>" e del suffisso. Col vocabolario vero di Qwen3 " A"=362 e " B"=425 sono un
    token ciascuno e </think>=151668 (verificato nel pre-volo). Col modello finto (BRAIN_FINTO=1) sono avvisi."""
    a = tok(" A", add_special_tokens=False)["input_ids"]
    b = tok(" B", add_special_tokens=False)["input_ids"]
    fine = tok.convert_tokens_to_ids("</think>")
    suff = tok(cfg.SUFFISSO_SCELTA, add_special_tokens=False)["input_ids"]
    problemi = []
    if len(a) != 1 or len(b) != 1:
        problemi.append(f'" A"={a}, " B"={b}: non sono un token ciascuno')
    if (a, b, fine) != ([cfg.ID_A_ATTESO], [cfg.ID_B_ATTESO], cfg.ID_FINE_PENSIERO_ATTESO):
        problemi.append(f"id diversi da quelli attesi (362, 425, 151668): {a}, {b}, {fine}")
    if fine is None or fine == tok.unk_token_id:
        problemi.append("</think> non e' un token")
    if problemi:
        msg = "Token delle opzioni: " + "; ".join(problemi)
        if not cfg.FINTO:
            raise AssertionError(msg)
        avviso("AVVISO (modello finto): " + msg)
    return {"opzioni": [a, b], "fine": fine, "suffisso": suff}


# ------------------------------------------------------------------------- punteggi -----------------------------
def lettera_libera(risposta):
    m = re.findall(r"\b([AB])\b", risposta or "")
    return m[-1] if m else None


def eventi_in(testo, nd, eids, campo="radici_CS"):
    return posizioni_eventi(testo, {e: set(nd[campo][e]) for e in eids})


def punti_racconto(testo, nd, n, campo="radici_CS"):
    """Racconto: eventi trovati (radici di C e S), ordine, intrusioni da altri giorni della notte."""
    d = nd["diari"][n]
    pos = eventi_in(testo, nd, d["ids"], campo)
    altri = [e for x in nd["diari"] if x["n"] != n for e in x["ids"]]
    intr = sum(p is not None for p in eventi_in(testo, nd, altri, campo).values())
    trov = [pos[e] for e in d["ids"] if pos[e] is not None]
    return {"eventi": len(trov) / 4, "intrusioni": intr,
            "esatto": int(len(trov) == 4 and trov == sorted(trov) and intr == 0)}


def diagnosi(pensiero, nd, n):
    """rivissuto_ok: nella PRIMA frase del pensiero ci sono i 4 eventi del giorno giusto, in ordine, senza eventi
    di altri giorni (solo radici di C). giorno_sbagliato: eventi di altri giorni in tutto il pensiero."""
    prima = re.split(r"(?<=[.!?])\s|\n", pensiero.strip(), maxsplit=1)[0] if pensiero.strip() else ""
    r = punti_racconto(prima, nd, n, "radici_C")
    altri = [e for x in nd["diari"] if x["n"] != n for e in x["ids"]]
    sbagliato = any(p is not None for p in eventi_in(pensiero, nd, altri, "radici_C").values())
    return {"rivissuto_ok": r["esatto"], "giorno_sbagliato": int(sbagliato),
            "ripenso": int("ripens" in pensiero.lower())}


# ------------------------------------------------------------------------- risposte completate ------------------
def completa_tagliati(tok, model, prompts, gens, cfg, seme, conto):
    """Se il pensiero e' tagliato (o la risposta manca) e serve una risposta libera, si chiude il pensiero e si
    genera solo la risposta (tetto corto)."""
    da_fare = [k for k, g in enumerate(gens) if not separa_pensiero(g["testo"])[1]]
    if not da_fare:
        return
    pref = []
    for k in da_fare:
        pens = separa_pensiero(gens[k]["testo"])[0]
        pref.append(prompts[k] + f"<think>\n{pens}\n</think>\n\n")
    out = genera(tok, model, pref, max_nuovi=cfg.TETTO_RISPOSTA_FORZATA, batch=cfg.BATCH_LIBERO, pensiero=False,
                 seme=seme, conto=conto)
    for k, o in zip(da_fare, out):
        gens[k]["risposta_completata"] = o["testo"]


def testo_completo(prefisso_forzato, g):
    """Pensiero + risposta di una generazione (con l'eventuale inizio del pensiero forzato)."""
    t = g["testo"]
    if prefisso_forzato:
        t = "<think>\n" + prefisso_forzato + "\n" + t
    pens, risp = separa_pensiero(t)
    return pens, risp or g.get("risposta_completata", "")


# ------------------------------------------------------------------------- una condizione -----------------------
def valuta(tok, model, nd, cond, cfg, opz, *, contesto=None, prefisso=None, filtro=None, batch=None, conto=None):
    """Test di una condizione su una notte. contesto(item) -> testo del diario nel prompt (L, L8, 2P);
    prefisso(item) -> rivissuto forzato all'inizio del pensiero (L-pens, E-forz). Ritorna le righe con i punteggi."""
    conto = {} if conto is None else conto
    items = [it for it in nd["test"] if filtro is None or filtro(it)]
    batch = batch or cfg.BATCH_CORTO
    seme = seme_di(nd["notte"], cond)
    prompts = [FM.prompt_test(tok, it, contesto(it) if contesto else None, prefisso(it) if prefisso else None)
               for it in items]
    gens = [None] * len(items)
    for pens in (True, False):
        idx = [k for k, it in enumerate(items) if it["pensiero"] == pens]
        if idx:
            out = genera(tok, model, [prompts[k] for k in idx], max_nuovi=cfg.TETTO_PENSIERO, batch=batch,
                         pensiero=pens, seme=seme + pens, conto=conto)
            for k, o in zip(idx, out):
                gens[k] = o
    # scelta forzata sulle domande a lettere
    lett = [k for k, it in enumerate(items) if it["tipo"] in ("ordine", "sino")]
    if lett:
        p_ids = [tok(prompts[k], add_special_tokens=False)["input_ids"] for k in lett]
        sf = scelta_forzata(tok, model, p_ids, [gens[k]["ids"] for k in lett], opz["opzioni"], opz["fine"],
                            opz["suffisso"], batch=batch)
        for k, (pr, mg, tagliato) in zip(lett, sf):
            gens[k].update({"prob_A": round(pr[0], 4), "margine": round(mg, 3), "tagliato": tagliato})
    racc = [k for k, it in enumerate(items) if it["tipo"] == "racconto"]
    completa_tagliati(tok, model, [prompts[k] for k in racc], [gens[k] for k in racc], cfg, seme + 7, conto)
    righe = []
    for it, p, g in zip(items, prompts, gens):
        pref = prefisso(it) if prefisso else None
        pens, risp = testo_completo(pref, g)
        r = {"notte": nd["notte"], "cond": cond, "id": it["id"], "diario": it["diario"], "tipo": it["tipo"],
             "forma": it["forma"], "R": nd["diari"][it["diario"]]["R"], "n_token": g["n"],
             "tagliato": int(not g["finito"] or "</think>" not in g["testo"]) if it["pensiero"] else 0,
             "pensiero": pens, "risposta": risp}
        if it["tipo"] in ("ordine", "sino"):
            forzata = "A" if g["prob_A"] >= 0.5 else "B"
            libera = lettera_libera(risp)
            r.update({"giusta": it["giusta"], "forzata": forzata, "prob_A": g["prob_A"], "margine": g["margine"],
                      "corretta": int(forzata == it["giusta"]), "libera": libera,
                      "accordo": None if libera is None else int(libera == forzata),
                      "sovrapposta": it.get("sovrapposta", False)})
        if it["tipo"] == "ordine":
            r.update({"coppia": it["coppia"], "vista": it["vista"], "distanza": it["distanza"]})
        if it["tipo"] == "sino":
            r.update({"sino": it["sino"], "detto_si": int((forzata == "A") == it["si_in_A"])})
        if it["tipo"] == "racconto":
            r.update({"con_pensiero": it["pensiero"], **punti_racconto(risp, nd, it["diario"])})
        if it["pensiero"]:
            r.update(diagnosi(pens, nd, it["diario"]))
        righe.append(r)
    log(f"  test {cond} notte {nd['notte']}: {len(righe)} domande, {conto.get('token', 0)} token, "
        f"gpu {conto.get('gpu', 0):.0f}s; {sintesi(righe)}")
    return righe


def sintesi(righe):
    """Due numeri per il log."""
    t = [r["corretta"] for r in righe if r["tipo"] == "ordine" and r["forma"] == "T"]
    c = [r["corretta"] for r in righe if r["tipo"] == "ordine" and r["forma"] == "C"]
    f = lambda v: f"{100 * sum(v) / len(v):.1f}%" if v else "n/d"
    return f"ordine T {f(t)}, ordine C {f(c)}, tagliati {f([r['tagliato'] for r in righe])}"


# ------------------------------------------------------------------------- contesti di L, L8, 2P --------------
def contesto_L(nd):
    return lambda it: FM.frase_diario(nd["diari"][it["diario"]])


def contesto_L8(nd):
    testo = "\n" + "\n".join(FM.frase_diario(nd["diari"][k]) for k in nd["ordine_calendario"])
    return lambda it: testo


def prefisso_rivissuto(nd):
    return lambda it: FM.rivissuto(nd["diari"][it["diario"]])


solo_ordine_T = lambda it: it["tipo"] == "ordine" and it["forma"] == "T"


def due_passi(tok, model, nd, cfg, opz, conto=None):
    """2P: passo 1 con il LoRA E ("Ripensa al {data} e racconta in ordine cosa hai fatto."), un racconto per diario;
    passo 2 con il modello BASE (adapter spento) e il prompt di L, con quel racconto al posto del diario vero.
    Si usa la risposta visibile del passo 1, oppure il pensiero se la risposta cita meno di 3 eventi."""
    conto = {} if conto is None else conto
    prompts = [FM.prompt_chat(tok, FM.TEST_2P.format(data=d["data"]), pensiero=True) for d in nd["diari"]]
    out = genera(tok, model, prompts, max_nuovi=cfg.TETTO_PENSIERO, batch=cfg.BATCH_CORTO,
                 seme=seme_di(nd["notte"], "2P1"), conto=conto)
    completa_tagliati(tok, model, prompts, out, cfg, seme_di(nd["notte"], "2P1c"), conto)
    racconti, passo1 = {}, []
    for d, o in zip(nd["diari"], out):
        pens, risp = testo_completo(None, o)
        usa = risp if punti_racconto(risp, nd, d["n"], "radici_C")["eventi"] >= 0.75 else pens
        racconti[d["n"]] = usa.strip() or "(vuoto)"
        passo1.append({"diario": d["n"], "racconto": racconti[d["n"]], "usato": "risposta" if usa is risp else "pensiero",
                       **punti_racconto(racconti[d["n"]], nd, d["n"])})
    with adapter_spento(model):
        righe = valuta(tok, model, nd, "2P", cfg, opz, contesto=lambda it: racconti[it["diario"]],
                       filtro=solo_ordine_T, batch=cfg.BATCH_LIBERO, conto=conto)
    return righe, passo1


# ------------------------------------------------------------------------- E-AUTO: maestro ----------------------
def verifica_risposta(slot, nd, risp):
    """La risposta del maestro e' giusta? Si cercano gli eventi (radici di C e S) nella risposta visibile."""
    d = nd["diari"][slot["diario"]]
    pos = [eventi_in(risp, nd, d["ids"])[e] for e in d["ids"]]
    t, m = slot["tipo"], slot["menzioni"]
    if t == "racconto":
        return all(p is not None for p in pos) and pos == sorted(pos)
    if t in ("dopo", "prima"):
        bersaglio = m[0] + (1 if t == "dopo" else -1)
        estranei = [k for k in range(4) if k not in (m[0], bersaglio)]
        return pos[bersaglio] is not None and all(pos[k] is None for k in estranei)
    giusto, altro = min(m), max(m)
    return pos[giusto] is not None and (pos[altro] is None or pos[giusto] < pos[altro])


def radici_test(nd):
    """Radici di tutte le frasi T usate nel test della notte: il ragionamento del maestro non deve contenerle,
    altrimenti le parole del test entrerebbero nel sonno (fuga)."""
    out = set()
    for t in nd["T"].values():
        out |= radici(t)
    return out


def tracce_maestro(tok, model, nd, cfg, conto=None):
    """E-AUTO (spec 5.4): per ogni slot si forza l'inizio del pensiero con il rivissuto canonico e il modello BASE
    (adapter spento) continua a modo suo. Si tiene la traccia se si chiude, la risposta e' giusta e non contiene
    radici del test; fino a TENTATIVI_MAESTRO tentativi. Ritorna (tracce {slot: pensiero}, statistiche)."""
    conto = {} if conto is None else conto
    vietate = radici_test(nd)
    slot = nd["slot_sonno"]
    prefissi = [FM.prefisso_maestro(tok, s, nd) for s in slot]
    tracce, token_ok, motivi = {}, [], {"non_chiuso": 0, "risposta_sbagliata": 0, "radici_test": 0}
    attesa = list(range(len(slot)))
    with adapter_spento(model):
        for tentativo in range(cfg.TENTATIVI_MAESTRO):
            if not attesa:
                break
            out = genera(tok, model, [prefissi[k] for k in attesa], max_nuovi=cfg.TETTO_MAESTRO, batch=cfg.BATCH_CORTO,
                         seme=seme_di(nd["notte"], "maestro", tentativo), conto=conto)
            restano = []
            for k, o in zip(attesa, out):
                testo = o["testo"]
                if "</think>" not in testo:
                    motivi["non_chiuso"] += 1
                    restano.append(k)
                    continue
                ragion, risp = testo.split("</think>", 1)
                if not verifica_risposta(slot[k], nd, risp):
                    motivi["risposta_sbagliata"] += 1
                    restano.append(k)
                    continue
                if radici(ragion) & vietate:
                    motivi["radici_test"] += 1
                    restano.append(k)
                    continue
                tracce[str(k)] = FM.rivissuto(nd["diari"][slot[k]["diario"]]) + "\n" + ragion.strip()
                token_ok.append(len(tok(ragion, add_special_tokens=False)["input_ids"]))
            attesa = restano
    token_ok.sort()
    stat = {"slot": len(slot), "tracce_ok": len(tracce), "quota_ok": round(len(tracce) / len(slot), 3),
            "mediana_token_ragionamento": token_ok[len(token_ok) // 2] if token_ok else None,
            "scarti": motivi, "ripiego_ECR": len(slot) - len(tracce)}
    log(f"  maestro notte {nd['notte']}: {stat}")
    return tracce, stat


# ------------------------------------------------------------------------- salute -------------------------------
def numero_finale(testo):
    m = re.findall(r"-?\d+(?:[.,]\d+)?", testo or "")
    if not m:
        return None
    try:
        return float(m[-1].replace(",", "."))
    except ValueError:
        return None


def salute(tok, model, nd, generici, cfg, cond, conto=None):
    """Perplessita' sul testo generico e sui pensieri del base tenuti da parte, intrusioni del diario nel pensiero
    su 12 domande generiche, 12 problemi di aritmetica con il pensiero."""
    conto = {} if conto is None else conto
    seme = seme_di(nd["notte"], cond, "salute")
    res = {"cond": cond, "notte": nd["notte"], "ppl": perplessita(tok, model, TESTO_GENERICO),
           "ppl_pensieri_base": perplessita_bersaglio(tok, model, [tuple(x) for x in generici["pensieri_base"]])}
    import dati as D
    p_int = [FM.prompt_chat(tok, q, True) for q in D.DOMANDE_INTRUSIONI]
    p_ar = [FM.prompt_chat(tok, a["domanda"], True) for a in nd["aritmetica"]]
    out = genera(tok, model, p_int + p_ar, max_nuovi=cfg.TETTO_PENSIERO, batch=cfg.BATCH_LIBERO, seme=seme, conto=conto)
    o_int, o_ar = out[:len(p_int)], out[len(p_int):]
    date = [d["data"] for d in nd["diari"]]
    intr = []
    for o in o_int:
        pens = separa_pensiero(o["testo"])[0].lower()
        intr.append(int("ripens" in pens or "ricordo i fatti" in pens or "linea del tempo" in pens
                        or any(x in pens for x in date)))
    completa_tagliati(tok, model, p_ar, o_ar, cfg, seme + 1, conto)
    ar = []
    for a, o in zip(nd["aritmetica"], o_ar):
        risp = separa_pensiero(o["testo"])[1] or o.get("risposta_completata", "")
        v = numero_finale(risp)
        ar.append(int(v is not None and abs(v - a["risposta"]) < 1e-6))
    res.update({"intrusioni": sum(intr), "intrusioni_su": len(intr), "aritmetica_ok": sum(ar), "aritmetica_su": len(ar),
                "tagliati_salute": sum(not o["finito"] for o in out)})
    log(f"  salute {cond} notte {nd['notte']}: {res}")
    return res
