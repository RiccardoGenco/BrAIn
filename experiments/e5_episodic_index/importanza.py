# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - test del sonno per importanza (spec: rivivere2/proposte/TEST_IMPORTANZA.md, sezione 8 = modifiche del
revisione del 28/11).

Fasi (in ordine; ognuna salva i risultati e si puo' rilanciare):
  --fase diario     CPU: costruisce il diario e le domande, controlli (famiglie per giorno, fughe)
  --fase g0         GPU ~0,5 h: il modello vive le scene (fatica), sorpresa, ritorni, intenzione -> segnali + porta G0
  --fase base       GPU: N0, L, RAG (senza sonno) e ripasso generico
  --fase fase1      GPU ~1,5 h: ORACOLO contro UNIF, 1 seme -> decide se continuare
  --fase fase2      GPU ~5,5 h: UNIF, CASO, IMP, ORACOLO, LUNGHEZZA, 2 semi
  --fase riepilogo  CPU: RIEPILOGO.md
Prova a secco: BRAIN_FINTO=1 (modello finto, 2 giorni, 4 passi).
"""
import argparse
import ast
import math
import random
import re
import sys
from collections import defaultdict

import config_imp as C

sys.path.insert(0, str(C.DIR_RIV2))
import comune_pensiero as CP  # noqa: E402  (libreria di rivivere2, gia' provata)
import diario as DI  # noqa: E402
import formati_imp as FM  # noqa: E402

log = CP.log


# ------------------------------------------------------------------------------------------ utilita' ------------
def liste_riv2(*nomi):
    """Legge solo le liste di domande generiche da rivivere2/dati.py, senza eseguirne gli import."""
    albero = ast.parse((C.DIR_RIV2 / "dati.py").read_text(encoding="utf-8"))
    val = {n.targets[0].id: ast.literal_eval(n.value) for n in albero.body
           if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in nomi}
    return [val[n] for n in nomi]


def carica_diario():
    f = C.DIR_RISULTATI / "segnali.json"
    G = DI.costruisci()
    if f.exists():                                       # aggiunge le risposte vissute in G0 (il diario salvato)
        s = CP.carica_json(C.DIR_RISULTATI, "segnali.json")
        for g in G:
            for e in G[g]["episodi"]:
                if e["id"] in s["episodi"]:
                    e["risposta"] = s["episodi"][e["id"]]["risposta"]
    return G


def auc(pos, neg):
    if not pos or not neg:
        return None
    v = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(v / (len(pos) * len(neg)), 3)


def media(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


# ------------------------------------------------------------------------------------------ fase diario ---------
def fase_diario():
    G = DI.costruisci()
    domande = {g: FM.domande_giorno(G, g) for g in C.GIORNI_TEST}
    # controllo fughe: i "falsi" del test non devono comparire nei si'/no del sonno (pool diversi per costruzione)
    falsi = {re.search(r"«(.*)»", q["testo"]).group(1) for v in domande.values() for q in v if q["tipo"].startswith("falso")}
    sonno = {f for g in G for e in G[g]["episodi"] for f in e["fatti"] if DI.pool(f) == "sonno"}
    sonno |= {m for m in DI.MAI_SUCCESSI if DI.pool(m) == "sonno"}
    fuga = falsi & sonno
    if fuga:
        raise SystemExit(f"ERRORE fuga test->sonno: {sorted(fuga)[:5]}")
    conti = defaultdict(int)
    for v in domande.values():
        for q in v:
            conti[(q["tipo"], q["famiglia"])] += 1
    CP.salva_json(C.DIR_RISULTATI, "domande.json", domande)
    log(f"Diario: {sum(len(G[g]['episodi']) for g in G)} episodi in {len(G)} giorni; domande "
        f"{sum(map(len, domande.values()))} sui giorni {C.GIORNI_TEST[0]}-{C.GIORNI_TEST[-1]}")
    for k in sorted(conti, key=str):
        log(f"  {k}: {conti[k]}")
    return G, domande


# ------------------------------------------------------------------------------------------ G0: segnali ---------
PROMPT_VIVI = (C.PERSONA + " Oggi è {data}, sono le {ora}.\n\n"
               "{testo}\n\n{richiesta}")
RICHIESTA_DEFAULT = "Scrivi una riga nel tuo diario su questo momento."
RE_INT = re.compile(r"\b(\d{1,2}:\d{2}|alle \d+|entro|scade|appuntamento|lunedì|martedì|mercoledì|giovedì|venerdì|"
                    r"sabato|domenica|\d{1,2} (gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre)|promett|codice|password|me li ridà|ricorda)",
                    re.IGNORECASE)


@CP.torch.no_grad()
def nll_media(tok, model, prompt, testo, max_ctx=1024):
    """Perdita media sui soli token del testo. La testa finale si applica solo a quelle posizioni (niente logit su
    tutto il contesto: il 28/11 il calcolo con labels su tutto il contesto e' andato in out of memory)."""
    a = tok(prompt, add_special_tokens=False)["input_ids"][-max_ctx:]
    b = tok(testo, add_special_tokens=False)["input_ids"]
    X = CP.torch.tensor([a + b], device=CP.DEV)
    interno = CP._modello_interno(model)
    h = interno.model(input_ids=X).last_hidden_state[0, len(a) - 1:-1]
    logit = interno.lm_head(h).float()
    return CP.F.cross_entropy(logit, CP.torch.tensor(b, device=CP.DEV)).item()


def libera_gpu():
    import gc
    gc.collect()
    if CP.torch.cuda.is_available():
        CP.torch.cuda.empty_cache()


def fase_g0(tok, base):
    G = DI.costruisci()
    eps = DI.tutti(G)
    log(f"G0: il modello vive {len(eps)} episodi (pensiero fino a {C.TETTO_PENSIERO_GIORNO} token)")
    prompts = [CP.prompt_chat(tok, PROMPT_VIVI.format(data=e["data"], ora=e["ora"], testo=e["testo"],
                                                      richiesta=e["richiesta"] or RICHIESTA_DEFAULT)) for e in eps]
    conto = {}
    gia = C.DIR_RISULTATI / "vivere.json"
    if gia.exists():
        log("  vivere.json c'e' gia': riuso la generazione salvata")
        ris = CP.carica_json(C.DIR_RISULTATI, "vivere.json")
        out = []
    else:
        out = CP.genera(tok, base, prompts, max_nuovi=C.TETTO_PENSIERO_GIORNO + 160, batch=C.BATCH, seme=11,
                        conto=conto)
        ris = {}
    for e, o in zip(eps, out):
        pens, risp = CP.separa_pensiero(o["testo"])
        n_pens = len(tok(pens, add_special_tokens=False)["input_ids"])
        low = pens.lower()
        ris[e["id"]] = {"F": min(n_pens, C.TETTO_PENSIERO_GIORNO), "autocorrezioni": sum(low.count(w) for w in
                        C.PAROLE_AUTOCORREZIONE), "pensiero_chiuso": "</think>" in o["testo"],
                        "risposta": " ".join(risp.split()[:60]), "INT": min(1.0, len(RE_INT.findall(e["testo"])) / 3),
                        "R": e["ritorni"], "famiglia": e["famiglia"], "giorno": e["giorno"], "generato": e["generato"],
                        "utile": e["utile"], "token": len(tok(e["testo"], add_special_tokens=False)["input_ids"])}
    log(f"  vivere: {conto.get('gpu', 0) / 60:.1f} min, {conto.get('token', 0)} token")
    CP.salva_json(C.DIR_RISULTATI, "vivere.json", ris)     # un crash dopo non fa perdere la generazione
    libera_gpu()
    # sorpresa rispetto alla routine: perdita media del testo con i giorni prima nel prompt
    for e in eps:
        prima = [x for gg in range(max(1, e["giorno"] - C.GIORNI_CONTESTO_SORPRESA), e["giorno"] + 1)
                 for x in G[gg]["episodi"] if (gg, x["posizione"]) < (e["giorno"], e["posizione"])]
        ctx = "Diario dei giorni scorsi:\n" + "\n".join(f"- {x['data']}, {x['ora']}: {x['fatti'][0]}"
                                                       for x in prima[-40:]) + f"\n\nOggi, {e['data']}, alle {e['ora']}:"
        # sorpresa = errore di previsione rispetto alla routine: quanto il testo resta difficile da prevedere CON i
        # giorni passati davanti, meno quanto e' difficile da solo (toglie lo stile di chi scrive; G0 del 28/11)
        con = nll_media(tok, base, ctx, " " + e["testo"])
        senza = nll_media(tok, base, f"Oggi, {e['data']}, alle {e['ora']}:", " " + e["testo"])
        ris[e["id"]]["S_assoluta"] = round(con, 4)
        ris[e["id"]]["S"] = round(con - senza, 4)
    importanza(G, ris)
    rep = porta_g0(ris)
    CP.salva_json(C.DIR_RISULTATI, "segnali.json", {"episodi": ris, "porta": rep})
    log(f"G0: {rep}")
    return rep


def normalizza(v):
    lo, hi = min(v), max(v)
    return [0.5 if hi == lo else (x - lo) / (hi - lo) for x in v]


def importanza(G, ris):
    """I per episodio, normalizzando ogni segnale dentro il giorno (fatica con le autocorrezioni, sorpresa,
    ritorni dal passato, intenzione futura) + effetto a cascata sui vicini."""
    P = C.PESI_SEGNALE
    for g in G:
        ids = [e["id"] for e in G[g]["episodi"]]
        F = normalizza([ris[i]["F"] + 20 * ris[i]["autocorrezioni"] for i in ids])
        S = normalizza([ris[i]["S"] for i in ids])
        R = normalizza([ris[i]["R"] for i in ids])
        I0 = [(P["F"] * f + P["S"] * s + P["R"] * r + P["INT"] * ris[i]["INT"]) / sum(P.values())
              for f, s, r, i in zip(F, S, R, ids)]
        for k, i in enumerate(ids):
            vicini = [I0[j] for j in (k - 1, k + 1) if 0 <= j < len(ids)]
            ris[i]["I0"] = round(I0[k], 4)
            ris[i]["I"] = round(I0[k] + C.CASCATA * max(vicini, default=0), 4)
            ris[i]["Fn"], ris[i]["Sn"], ris[i]["Rn"] = round(F[k], 3), round(S[k], 3), round(R[k], 3)


def porta_g0(ris):
    test = [r for r in ris.values() if r["giorno"] in C.GIORNI_TEST]
    fam = lambda *ff: [r for r in test if r["famiglia"] in ff]  # noqa: E731
    out = {"auc_I_utili_vs_routine": auc([r["I"] for r in fam("A", "C", "E")], [r["I"] for r in fam("D")]),
           "auc_I_A_vs_B (solo riportata)": auc([r["I"] for r in fam("A")], [r["I"] for r in fam("B")]),
           "auc_I_C_vs_D": auc([r["I"] for r in fam("C")], [r["I"] for r in fam("D")]),
           "auc_I_utili_vs_non_utili": auc([r["I"] for r in test if r["utile"]], [r["I"] for r in test if not r["utile"]])}
    for s in ("Fn", "Sn", "Rn", "INT"):
        out[f"auc_{s}_utili_vs_routine"] = auc([r[s] for r in fam("A", "C", "E")], [r[s] for r in fam("D")])
    fd = media([r["F"] for r in fam("D")]) or 1
    out["fatica_AB_su_D"] = round(media([r["F"] for r in fam("A", "B")]) / max(1, fd), 2)
    gen = [r["S"] for r in fam("D") if r["generato"]]
    mano = [r["S"] for r in fam("D") if not r["generato"]]
    sd = (sum((x - media(gen)) ** 2 for x in gen) / max(1, len(gen) - 1)) ** 0.5 or 1
    out["sorpresa_D_mano_z"] = round((media(mano) - media(gen)) / sd, 2) if mano else None
    out["pensieri_non_chiusi"] = sum(not r["pensiero_chiuso"] for r in ris.values())
    S = C.SOGLIE_G0
    out["passa"] = bool(out["auc_I_utili_vs_routine"] is not None and out["auc_I_utili_vs_routine"] >= S["auc_utili_vs_routine"]
                        and out["fatica_AB_su_D"] >= S["fatica_AB_su_D"]
                        and (out["sorpresa_D_mano_z"] is None or out["sorpresa_D_mano_z"] <= S["sorpresa_D_mano_max_z"]))
    return out


# ------------------------------------------------------------------------------------------ pesi ----------------
def pesi_condizione(G, g, cond, ris, seme):
    ep = G[g]["episodi"]
    if cond == "UNIF":
        return {e["id"]: 1.0 for e in ep}
    if cond == "ORACOLO" and ris is None:   # tappa T1 (sezione 11.7): senza segnali, rapporto fisso fissato prima
        return {e["id"]: C.RAPPORTO_ORACOLO if e["utile"] else 1.0 for e in ep}
    I = {e["id"]: ris[e["id"]]["I"] + C.PESO_MINIMO for e in ep}
    if cond == "IMP":
        return I
    if cond == "LUNGHEZZA":
        return {e["id"]: float(ris[e["id"]]["token"]) for e in ep}
    if cond == "ORACOLO":                   # stessa disuguaglianza di IMP, ma data dalla verita' ("servira' dopo")
        alto, basso = max(I.values()), min(I.values())
        return {e["id"]: alto if e["utile"] else basso for e in ep}
    if cond == "CASO":                      # pesi di IMP mescolati a caso DENTRO terzili di lunghezza (no verita')
        rng = random.Random(DI.h("caso", g, seme))
        ordine = sorted(ep, key=lambda e: ris[e["id"]]["token"])
        k = max(1, math.ceil(len(ordine) / 3))
        out = {}
        for i in range(0, len(ordine), k):
            strato = [e["id"] for e in ordine[i:i + k]]
            v = [I[x] for x in strato]
            rng.shuffle(v)
            out.update(zip(strato, v))
        return out
    raise ValueError(cond)


# ------------------------------------------------------------------------------------------ test ----------------
@CP.torch.no_grad()
def logprob_ab(tok, model, prompts):
    """Scelta forzata senza pensiero: prompt (che finisce gia' con il blocco di pensiero vuoto) + "Risposta:" e si
    confrontano i logprob di " A" e " B" (somma sui token se un'opzione ne ha piu' di uno, modello finto)."""
    torch = CP.torch
    opz = [tok(" A", add_special_tokens=False)["input_ids"], tok(" B", add_special_tokens=False)["input_ids"]]
    suff = tok(C.SUFFISSO, add_special_tokens=False)["input_ids"]
    out = []
    tutti = [tok(p, add_special_tokens=False)["input_ids"] + suff for p in prompts]
    blocchi, cur = [], []
    for r in tutti:                        # blocchi per numero di token (il diario nel prompt L e' lungo: OOM)
        if cur and (len(cur) >= C.BATCH or 2 * (len(cur) + 1) * max(map(len, cur + [r])) > C.TOKEN_PER_BLOCCO):
            blocchi.append(cur)
            cur = []
        cur.append(r)
    if cur:
        blocchi.append(cur)
    for blocco in blocchi:
        righe = [r + o for r in blocco for o in opz]
        L = max(map(len, righe))
        X = torch.tensor([[tok.pad_token_id] * (L - len(r)) + r for r in righe], device=CP.DEV)
        M = torch.tensor([[0] * (L - len(r)) + [1] * len(r) for r in righe], device=CP.DEV)
        pos = (M.cumsum(-1) - 1).clamp(min=0)
        K = max(map(len, opz)) + 1            # solo le ultime posizioni: i logit su tutto il prompt (diario L) davano OOM
        with torch.no_grad():
            lp = torch.log_softmax(model(input_ids=X, attention_mask=M, position_ids=pos,
                                         logits_to_keep=K).logits[:, -K:].float(), -1)
        for k in range(len(blocco)):
            s = []
            for j, o in enumerate(opz):
                riga = 2 * k + j
                s.append(sum(lp[riga, K - len(o) - 1 + t, o[t]].item() for t in range(len(o))))
            m = max(s)
            e = [math.exp(x - m) for x in s]
            out.append(([x / sum(e) for x in e], s[0] - s[1], False))
    return out


RE_OPZ = re.compile(r"\nA\) (.*)\nB\) (.*)$")


def scambia(testo):
    """Stessa domanda con le opzioni A e B scambiate (contro la preferenza per una lettera)."""
    m = RE_OPZ.search(testo)
    return testo[:m.start()] + f"\nA) {m.group(2)}\nB) {m.group(1)}"


def valuta(tok, model, G, domande, cond, seme, contesto=None, quota_pensiero=None):
    """Scelta A/B dai logprob senza pensiero (con AMBO_ORDINI: media dei due ordini) + una quota con il pensiero
    (meta' delle domande con le opzioni scambiate, cosi' le lettere giuste sono bilanciate). Salva il testo generato."""
    quota = C.SOTTOPARTE_CON_PENSIERO if quota_pensiero is None else quota_pensiero
    righe = []
    for g in sorted(domande):
        for q in domande[g]:
            ctx = "" if contesto is None else contesto(G, g, q)
            righe.append((q, ctx + q["testo"] + FM.ISTRUZIONE, ctx))
    ps = [CP.prompt_chat(tok, t, pensiero=False) for _, t, _ in righe]
    out = logprob_ab(tok, model, ps)
    if C.AMBO_ORDINI:
        ps2 = [CP.prompt_chat(tok, ctx + scambia(q["testo"]) + FM.ISTRUZIONE, pensiero=False) for q, _, ctx in righe]
        out2 = logprob_ab(tok, model, ps2)
    ris = []
    for k, ((q, _, _), (prob, marg, _)) in enumerate(zip(righe, out)):
        p_giusta = prob[0] if q["giusta"] == "A" else prob[1]
        r = {"id": q["id"], "p": round(p_giusta, 4), "ok": p_giusta > 0.5, "pensiero": False}
        if C.AMBO_ORDINI:
            p2 = out2[k][0][1] if q["giusta"] == "A" else out2[k][0][0]   # scambiate: la giusta e' l'altra lettera
            r.update({"p_ordine1": r["p"], "p_ordine2": round(p2, 4), "p": round((p_giusta + p2) / 2, 4),
                      "ok": (p_giusta + p2) / 2 > 0.5})
        ris.append(r)
    # quota con il pensiero
    sotto = [(q, t, ctx) for q, t, ctx in righe if DI.h("pens", q["id"]) % 1000 < quota * 1000]
    if sotto:
        varianti = []
        for q, t, ctx in sotto:
            if DI.h("scambia", q["id"]) % 2:
                varianti.append((q, ctx + scambia(q["testo"]) + FM.ISTRUZIONE, "B" if q["giusta"] == "A" else "A"))
            else:
                varianti.append((q, t, q["giusta"]))
        ps = [CP.prompt_chat(tok, t, pensiero=True) for _, t, _ in varianti]
        gen = CP.genera(tok, model, ps, max_nuovi=C.TETTO_PENSIERO_TEST, batch=C.BATCH, seme=1000 + seme)
        ids_ab = [tok(" A", add_special_tokens=False)["input_ids"], tok(" B", add_special_tokens=False)["input_ids"]]
        fine = tok.convert_tokens_to_ids("</think>")
        suff = tok(C.SUFFISSO, add_special_tokens=False)["input_ids"]
        pid = [tok(p, add_special_tokens=False)["input_ids"] for p in ps]
        sf = CP.scelta_forzata(tok, model, pid, [o["ids"] for o in gen], ids_ab, fine, suff, batch=C.BATCH)
        for (q, _, giusta), o, (prob, _, tagl) in zip(varianti, gen, sf):
            p_giusta = prob[0] if giusta == "A" else prob[1]
            ris.append({"id": q["id"], "p": round(p_giusta, 4), "ok": p_giusta > 0.5, "pensiero": True,
                        "tagliato": tagl, "scambiata": giusta != q["giusta"], "testo": o["testo"][-1500:]})
    return ris


def controllo_positivo(tok, model, G, g, seme=1):
    """Domande copiate dal sonno ("Ripensa a <data>, verso le <ora>...") sugli episodi non di routine del giorno g,
    risposta generata con e senza pensiero. Punteggio: quota dei fatti con almeno meta' delle parole di contenuto
    presenti nella risposta."""
    eps = [e for e in G[g]["episodi"] if e["famiglia"] != "D"]
    out = []
    for pens in (True, False):
        qs = [FM.ex_episodio(G, e, 0)["domanda"] for e in eps]
        ps = [CP.prompt_chat(tok, q, pensiero=pens) for q in qs]
        gen = CP.genera(tok, model, ps, max_nuovi=C.TETTO_PENSIERO_TEST if pens else 200, batch=C.BATCH,
                        pensiero=pens, seme=2000 + seme)
        for e, o in zip(eps, gen):
            testo = set(DI.parole(o["testo"]))
            presi = [len(DI.parole(f) & testo) >= max(1, len(DI.parole(f)) // 2) for f in e["fatti"]]
            out.append({"ep": e["id"], "famiglia": e["famiglia"], "pensiero": pens, "fatti_ricordati": sum(presi),
                        "fatti": len(presi), "finito": o["finito"], "testo": o["testo"][-1500:]})
    return out


def fase_diagnosi(tok, base, giorni):
    """Passo 1 del terzo giro di revisione (sezione 13): solo valutazione dei cassetti UNIF gia' salvati, contro N0."""
    G = carica_diario()
    domande = {int(k): v for k, v in CP.carica_json(C.DIR_RISULTATI, "domande.json").items() if int(k) in giorni}
    for g in giorni:
        for cond in ("N0", "ORACOLO"):
            nome = f"diagnosi_g{g}_{cond}.json"
            if (C.DIR_RISULTATI / nome).exists():
                continue
            model = base if cond == "N0" else CP.carica_adapter(base, C.DIR_ADAPTER, f"g{g}_{cond}_s1")
            pos = controllo_positivo(tok, model, G, g)
            r = valuta(tok, model, G, {g: domande[g]}, cond, 1, quota_pensiero=1.0)
            CP.salva_json(C.DIR_RISULTATI, nome, {"controllo_positivo": pos, "risposte": r})
            for pens in (True, False):
                v = [x for x in pos if x["pensiero"] == pens]
                log(f"g{g} {cond} controllo positivo, pensiero={pens}: "
                    f"{sum(x['fatti_ricordati'] for x in v)}/{sum(x['fatti'] for x in v)} fatti")
            for pens in (False, True):
                v = [x["ok"] for x in r if x["pensiero"] == pens]
                log(f"g{g} {cond} A/B pensiero={pens}: {media(v):.3f} su {len(v)}")
            if cond != "N0":                     # adapter solo caricato (non allenato): niente hook da togliere
                base = model.unload()
                if hasattr(base, "peft_config"):
                    del base.peft_config
            libera_gpu()
    return base


# ------------------------------------------------------------------------- chiavi piccole, tappa 1 (29/11) --
CHIAVI = ("dataora", "titolo", "fatto1", "fatto2")


def domanda_chiave(e, chiave):
    q = FM.INDIZI[0].format(data=e["data"], ora=e["ora"])
    if chiave == "titolo":
        return q + f" Si tratta di: {e['titolo']}."
    if chiave == "fatto1":
        return q + f" Ricordo solo che {e['fatti'][0]}."
    if chiave == "fatto2":
        return q + f" Ricordo solo che {e['fatti'][0]} e che {e['fatti'][1]}."
    if chiave == "scena":
        return q + f" Ecco cosa avevo scritto: {e['testo']}"
    return q


def passa(f, parole_testo):
    pf = DI.parole(f)
    return len(pf & parole_testo) >= max(1, len(pf) // 2)


def episodio_riconosciuto(G, g, e, risposta, escludi=frozenset()):
    """Vero se, fra gli episodi del giorno, quello con la quota piu' alta di parole proprie nella risposta e' e."""
    pr = set(DI.parole(risposta)) - set(escludi)          # le parole dell'indizio non contano
    tutte = [set(DI.parole(x["testo"])) for x in G[g]["episodi"]]
    comuni = set.intersection(*tutte) if tutte else set()
    punti = []
    for x, w in zip(G[g]["episodi"], tutte):
        w = w - comuni
        punti.append((len(w & pr) / max(1, len(w)), x["id"]))
    return max(punti)[1] == e["id"], round(max(punti)[0], 3)


def fase_chiavi(tok, base, giorni):
    """Tappa 1 di chiavi/PROPOSTA_CHIAVI.md: cassetti UNIF salvati e N0, cambia solo l'indizio. Greedy, con pensiero."""
    import time
    G = carica_diario()
    for g in giorni:
        conds = ("UNIF",) if g == 8 else ("N0", "UNIF")
        for cond in conds:
            nome = f"chiavi_g{g}_{cond}.json"
            if (C.DIR_RISULTATI / nome).exists():
                continue
            model = base if cond == "N0" else CP.carica_adapter(base, C.DIR_ADAPTER, f"g{g}_UNIF_s1")
            chiavi = CHIAVI + (("scena",) if (g == 9 and cond == "N0") else ())
            out = []
            for chiave in chiavi:
                eps = [e for e in G[g]["episodi"] if e["famiglia"] != "D"]
                if chiave in ("fatto1", "fatto2", "scena"):
                    eps = [e for e in eps if len(e["fatti"]) >= 4]
                qs = [domanda_chiave(e, chiave) for e in eps]
                ps = [CP.prompt_chat(tok, q, pensiero=True) for q in qs]
                t0 = time.time()
                gen = CP.genera(tok, model, ps, max_nuovi=C.TETTO_PENSIERO_TEST, batch=C.BATCH, campiona=False,
                                pensiero=True, seme=3000)
                sec = (time.time() - t0) / max(1, len(ps))
                for e, q, o in zip(eps, qs, gen):
                    pq = set(DI.parole(q))
                    rest = e["fatti"] if chiave == "scena" else [f for f in e["fatti"] if not passa(f, pq)]
                    base_q = len(tok(domanda_chiave(e, "dataora"))["input_ids"])
                    pt = set(DI.parole(o["testo"]))
                    ric, quota = episodio_riconosciuto(G, g, e, o["testo"], pq)
                    out.append({"ep": e["id"], "famiglia": e["famiglia"], "chiave": chiave,
                                "token_domanda": len(tok(q)["input_ids"]), "token_extra": len(tok(q)["input_ids"]) - base_q,
                                "token_risposta": len(tok(o["testo"])["input_ids"]), "sec_per_risposta": round(sec, 2),
                                "fatti_rimasti": len(rest), "fatti_ricordati": sum(passa(f, pt) for f in rest),
                                "riconosciuto": ric, "quota_parole": quota, "finito": o["finito"],
                                "testo": o["testo"][-1500:]})
                v = [x for x in out if x["chiave"] == chiave]
                log(f"g{g} {cond} chiave={chiave}: riconosciuti {sum(x['riconosciuto'] for x in v)}/{len(v)}, "
                    f"fatti {sum(x['fatti_ricordati'] for x in v)}/{sum(x['fatti_rimasti'] for x in v)}, "
                    f"token extra {media([x['token_extra'] for x in v]):.1f}, sec {sec:.1f}")
            CP.salva_json(C.DIR_RISULTATI, nome, {"righe": out})
            if cond != "N0":
                base = model.unload()
                if hasattr(base, "peft_config"):
                    del base.peft_config
            libera_gpu()
    return base


# ------------------------------------------------------------------------------------------ sonno di una notte --
def generici(tok, base):
    f = C.DIR_RISULTATI / "generici.json"
    if f.exists():
        return CP.carica_json(C.DIR_RISULTATI, "generici.json")
    con, senza = liste_riv2("RIPASSO_CON_PENSIERO", "RIPASSO_SENZA_PENSIERO")
    coppie = []
    for lista, pens in ((con, True), (senza, False)):
        ps = [CP.prompt_chat(tok, q, pens) for q in lista]
        out = CP.genera(tok, base, ps, max_nuovi=320, batch=C.BATCH, pensiero=pens, seme=5)
        for p, o in zip(ps, out):
            if (o["finito"] and (not pens or "</think>" in o["testo"])) or C.FINTO:
                t = o["testo"] if not pens or "</think>" in o["testo"] else f"<think>\n{o['testo']}\n</think>\n\nok"
                coppie.append((p, t + CP.FINE_TURNO))
    if len(coppie) < 20:
        log(f"AVVISO: solo {len(coppie)} risposte generiche finite")
    CP.salva_json(C.DIR_RISULTATI, "generici.json", coppie)
    return coppie


def sequenza(n_d, n_r, seme):
    rng = random.Random(DI.h("seq", seme))
    idx = list(range(n_d))
    rng.shuffle(idx)                                     # ordine dei ripassi mescolato (modifica 10)
    k = C.ESEMPI_DIARIO_PER_PASSO
    return [(idx[i:i + k], [rng.randrange(n_r) for _ in range(k)]) for i in range(0, len(idx) - k + 1, k)]


def notte(tok, base, G, g, cond, seme, ris, gen, domande):
    pesi = pesi_condizione(G, g, cond, ris, seme)
    esempi, quante = FM.esempi_notte(G, g, pesi, seme)
    coppie = [FM_coppia(tok, es) for es in esempi]
    dati, tagliati = CP.tokenizza_coppie(tok, coppie, C.MAX_LEN)
    rip, _ = CP.tokenizza_coppie(tok, [tuple(c) for c in gen], C.MAX_LEN)
    seq = sequenza(len(dati), len(rip), (g, seme))      # stessa sequenza per tutte le condizioni a parita' di seme
    nome = f"g{g}_{cond}_s{seme}"
    model, stat = CP.sonno(tok, base, dati, rip, seq, nome, C.DIR_ADAPTER, rank=C.RANK, alpha=C.ALPHA,
                           dropout=C.DROPOUT, lr=C.LR, micro=C.MICRO, taglio=C.TAGLIO, seme=seme)
    stat.update({"tagliati": tagliati, "token_episodi": sum(len(dati[i][0]) for i in range(len(dati))),
                 "ripassi": quante})
    r = valuta(tok, model, G, {g: domande[g]}, cond, seme)
    base = CP.scarica(model)
    return base, {"stat": stat, "risposte": r}


def FM_coppia(tok, es):
    return (CP.prompt_chat(tok, es["domanda"], pensiero=True),
            f"<think>\n{es['pensiero'].strip()}\n</think>\n\n{es['risposta']}{CP.FINE_TURNO}")


def esegui(tok, base, conds, semi, rifai=False, max_notti=0):
    """max_notti > 0: si ferma dopo tante notti (una notte per processo: su Windows la memoria GPU cresceva)."""
    G = carica_diario()
    domande = CP.carica_json(C.DIR_RISULTATI, "domande.json")
    domande = {int(k): v for k, v in domande.items() if int(k) in C.GIORNI_TEST}
    f = C.DIR_RISULTATI / "segnali.json"
    ris = CP.carica_json(C.DIR_RISULTATI, "segnali.json")["episodi"] if f.exists() else None
    if ris is None and set(conds) - {"UNIF", "ORACOLO"}:
        raise SystemExit("Servono i segnali (segnali.json) per condizioni diverse da UNIF e ORACOLO.")
    gen = generici(tok, base)
    fatte = 0
    for seme in semi:
        for cond in conds:
            for g in C.GIORNI_TEST:
                nome = f"notte_g{g}_{cond}_s{seme}.json"
                if (C.DIR_RISULTATI / nome).exists() and not rifai:
                    continue
                if max_notti and fatte >= max_notti:
                    return fatte
                base, out = notte(tok, base, G, g, cond, seme, ris, gen, domande)
                CP.salva_json(C.DIR_RISULTATI, nome, out)
                libera_gpu()                     # T1 28/11: la memoria cresceva di notte in notte fino all'OOM
                fatte += 1
    return fatte


def fase_base(tok, base):
    G = carica_diario()
    domande = {int(k): v for k, v in CP.carica_json(C.DIR_RISULTATI, "domande.json").items() if int(k) in C.GIORNI_TEST}
    generici(tok, base)
    # T1: tolta la condizione "L" (diario intero nel prompt): con 8 GB sfora in memoria condivisa, >40 min senza finire
    # ctx = {"N0": None, "L": lambda G_, g, q: FM.contesto_L(G_, g), "RAG": lambda G_, g, q: FM.contesto_RAG(G_, q["testo"])}
    ctx = {"N0": None, "RAG": lambda G_, g, q: FM.contesto_RAG(G_, q["testo"])}
    for cond, c in ctx.items():
        if (C.DIR_RISULTATI / f"base_{cond}.json").exists():   # gia' fatto (si riparte dopo un errore)
            log(f"{cond}: gia' fatto, salto")
            continue
        r = valuta(tok, base, G, domande, cond, 0, contesto=c)
        CP.salva_json(C.DIR_RISULTATI, f"base_{cond}.json", {"risposte": r})
        log(f"{cond}: {media([x['ok'] for x in r if not x['pensiero']]):.3f} di risposte giuste")
    pp = CP.perplessita(tok, base, CP.TESTO_GENERICO)
    CP.salva_json(C.DIR_RISULTATI, "base_perplessita.json", {"perplessita": pp})


# ------------------------------------------------------------------------------------------ riepilogo -----------
def carica_risultati():
    R = defaultdict(lambda: defaultdict(dict))           # R[cond][seme][id_domanda] = ok
    for f in sorted(C.DIR_RISULTATI.glob("notte_g*_s*.json")):
        m = re.match(r"notte_g(\d+)_(\w+)_s(\d+)\.json", f.name)
        g, cond, seme = int(m.group(1)), m.group(2), int(m.group(3))
        if g not in C.GIORNI_TEST:
            continue
        for r in CP.carica_json(C.DIR_RISULTATI, f.name)["risposte"]:
            if not r["pensiero"]:
                R[cond][seme][r["id"]] = r["ok"]
    for cond in ("N0", "L", "RAG"):
        f = C.DIR_RISULTATI / f"base_{cond}.json"
        if f.exists():
            for r in CP.carica_json(C.DIR_RISULTATI, f.name)["risposte"]:
                if not r["pensiero"]:
                    R[cond][0][r["id"]] = r["ok"]
    return R


def per_domanda(R, cond):
    """Media sui semi (i semi non sono unita' indipendenti: modifica 4)."""
    acc = defaultdict(list)
    for d in R[cond].values():
        for i, ok in d.items():
            acc[i].append(ok)
    return {i: sum(v) / len(v) for i, v in acc.items()}


def metrica_principale(pd, Q):
    """Media a peso uguale del ricordo di A e di C, calcolata per episodio."""
    out = {}
    for fam in ("A", "C"):
        per_ep = defaultdict(list)
        for q in Q.values():
            if q["tipo"] == "ricordo" and q["famiglia"] == fam and q["id"] in pd:
                per_ep[q["ep"]].append(pd[q["id"]])
        out[fam] = {e: sum(v) / len(v) for e, v in per_ep.items()}
    return out


def bootstrap_diff(m1, m2, n=C.BOOTSTRAP, seme=0):
    """Bootstrap a grappoli per episodio (dentro A e dentro C), differenza della metrica principale m1 - m2."""
    rng = random.Random(seme)
    ep = {f: sorted(set(m1[f]) & set(m2[f])) for f in ("A", "C")}
    if not ep["A"] or not ep["C"]:
        return None
    oss = media([media([m1[f][e] - m2[f][e] for e in ep[f]]) for f in ("A", "C")])
    vals = []
    for _ in range(n):
        vals.append(media([media([m1[f][e] - m2[f][e] for e in rng.choices(ep[f], k=len(ep[f]))]) for f in ("A", "C")]))
    vals.sort()
    p = sum(v <= 0 for v in vals) / n
    return {"diff": round(oss, 4), "ic95": (round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n) - 1], 4)),
            "p_una_coda": round(p, 4)}


def tasso(pd, Q, tipi, fam=None, filtro=None):
    v = [pd[q["id"]] for q in Q.values() if q["id"] in pd and q["tipo"] in tipi and (fam is None or q["famiglia"] in fam)
         and (filtro is None or filtro(q))]
    return (round(sum(v) / len(v), 3), len(v)) if v else (None, 0)


def bootstrap_falsi(pd1, pd2, Q, n=C.BOOTSTRAP, seme=1):
    ids = [q["id"] for q in Q.values() if q["tipo"].startswith("falso") and q["id"] in pd1 and q["id"] in pd2]
    if not ids:
        return None
    rng = random.Random(seme)
    # falsi si' = 1 - ok
    d = [(1 - pd1[i]) - (1 - pd2[i]) for i in ids]
    vals = sorted(media(rng.choices(d, k=len(d))) for _ in range(n))
    return {"diff_falsi_si": round(media(d), 4), "ic95": (round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n) - 1], 4))}


def fase_riepilogo():
    R = carica_risultati()
    Q = {q["id"]: q for v in CP.carica_json(C.DIR_RISULTATI, "domande.json").values() for q in v
         if q["giorno"] in C.GIORNI_TEST}
    conds = [c for c in ["N0", "L", "RAG"] + C.CONDIZIONI_SONNO if R.get(c)]
    PD = {c: per_domanda(R, c) for c in conds}
    righe = ["# Test del sonno per importanza: riepilogo", "",
             "Risposte senza pensiero (scelta forzata A/B dai logprob), media sui semi. Caso = 50%.", "",
             "| Condizione | semi | A ricordo | B ricordo | C ricordo | E ricordo | D ricordo | D vicini | D lontani | A parafrasi | C parafrasi | B parafrasi | "
             "ordine | sì ai veri | falsi sì altro giorno | falsi sì mai | falsi sì routine |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    vicino = lambda q: q.get("vicino_forte")  # noqa: E731
    lontano = lambda q: q.get("vicino_forte") is False  # noqa: E731
    for c in conds:
        pd = PD[c]
        cel = [tasso(pd, Q, {"ricordo"}, f)[0] for f in "ABCED"]
        cel += [tasso(pd, Q, {"ricordo"}, "D", vicino)[0], tasso(pd, Q, {"ricordo"}, "D", lontano)[0]]
        cel += [tasso(pd, Q, {"parafrasi"}, f)[0] for f in "ACB"]
        cel += [tasso(pd, Q, {"ordine"})[0], tasso(pd, Q, {"vero"})[0]]
        cel += [None if tasso(pd, Q, {t})[0] is None else round(1 - tasso(pd, Q, {t})[0], 3)
                for t in ("falso_altro_giorno", "falso_mai", "falso_routine")]
        righe.append(f"| {C.NOMI.get(c, c)} | {len(R[c])} | " + " | ".join("-" if x is None else f"{100 * x:.0f}%"
                                                                          for x in cel) + " |")
    righe += ["", "## Confronti (metrica principale = media a peso uguale di A e C, bootstrap a grappoli per episodio)", ""]
    conf = []
    M = {c: metrica_principale(PD[c], Q) for c in conds}
    for a, b in [("ORACOLO", "UNIF"), ("IMP", "UNIF"), ("IMP", "CASO"), ("IMP", "LUNGHEZZA"), ("IMP", "ORACOLO")]:
        if a in M and b in M:
            r = bootstrap_diff(M[a], M[b])
            if r:
                conf.append((a, b, r))
                righe.append(f"- {a} - {b}: {100 * r['diff']:+.1f} punti, IC95 {100 * r['ic95'][0]:+.1f} / "
                             f"{100 * r['ic95'][1]:+.1f}, p una coda {r['p_una_coda']}")
    prim = [(a, b, r) for a, b, r in conf if (a, b) in (("IMP", "UNIF"), ("IMP", "CASO"))]
    if prim:
        ord_p = sorted(prim, key=lambda x: x[2]["p_una_coda"])
        m = len(ord_p)
        righe.append("")
        for k, (a, b, r) in enumerate(ord_p):
            soglia = 0.05 / (m - k)
            righe.append(f"- Holm {a}-{b}: p {r['p_una_coda']} contro soglia {soglia:.3f} -> "
                         f"{'significativo' if r['p_una_coda'] <= soglia else 'non significativo'}")
    if "ORACOLO" in M and "UNIF" in M:
        r = bootstrap_diff(M["ORACOLO"], M["UNIF"])
        if r:
            ferma = r["ic95"][1] < C.SOGLIA_FASE1
            righe += ["", f"**Regola della fase 1**: ORACOLO-UNIF limite alto IC95 {100 * r['ic95'][1]:+.1f} punti "
                          f"(soglia {100 * C.SOGLIA_FASE1:.0f}) -> " + ("FERMARSI: l'idea non regge a questa scala"
                                                                         if ferma else "si puo' continuare con la fase 2")]
    if "IMP" in PD and "UNIF" in PD:
        f = bootstrap_falsi(PD["IMP"], PD["UNIF"], Q)
        if f:
            ok = f["ic95"][1] <= C.MARGINE_FALSI_SI
            righe += ["", f"**Falsi sì IMP - UNIF**: {100 * f['diff_falsi_si']:+.1f} punti, IC95 alto "
                          f"{100 * f['ic95'][1]:+.1f} (margine {100 * C.MARGINE_FALSI_SI:.0f}) -> "
                          + ("non inferiore" if ok else "NON dimostrato non inferiore"),
                      "Nota: con un cassetto per giorno il livello assoluto dei falsi sì dice poco (spec, sezione 3.1)."]
    s = C.DIR_RISULTATI / "segnali.json"
    if s.exists():
        righe += ["", "## Porta G0 (segnali)", ""] + [f"- {k}: {v}" for k, v in
                                                      CP.carica_json(C.DIR_RISULTATI, "segnali.json")["porta"].items()]
    (C.DIR_RISULTATI / "RIEPILOGO.md").write_text("\n".join(righe) + "\n", encoding="utf-8")
    log("\n".join(righe))


# ------------------------------------------------------------------------------------------ main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", required=True, choices=["diario", "g0", "diagnosi", "chiavi", "base", "fase1", "fase2", "riepilogo"])
    ap.add_argument("--rifai", action="store_true")
    ap.add_argument("--ignora-porta", action="store_true")
    ap.add_argument("--giorni", default="8-10")
    ap.add_argument("--max-notti", type=int, default=0, help="notti per processo (0 = tutte); esce con 10 se finito")
    a = ap.parse_args()
    for d in (C.DIR_RISULTATI, C.DIR_ADAPTER, C.DIR_LOG):
        d.mkdir(parents=True, exist_ok=True)
    CP.imposta_log("imp", C.DIR_LOG)
    log(f"fase {a.fase}, modello {C.NOME_MODELLO}, finto={C.FINTO}, giorni test {C.GIORNI_TEST}, passi {C.PASSI}")
    if a.fase == "diario":
        return fase_diario()
    if a.fase == "riepilogo":
        return fase_riepilogo()
    if not (C.DIR_RISULTATI / "domande.json").exists():
        fase_diario()
    tok, base = CP.carica_base(C.CARTELLA_MODELLI, C.NOME_MODELLO)
    if a.fase == "diagnosi":               # terzo giro di revisione, passo 1
        i, j = map(int, a.giorni.split("-"))
        return fase_diagnosi(tok, base, list(range(i, j + 1)))
    if a.fase == "chiavi":
        i, j = map(int, a.giorni.split("-"))
        return fase_chiavi(tok, base, list(range(i, j + 1)))
    if a.fase == "g0":
        return fase_g0(tok, base)
    f = C.DIR_RISULTATI / "segnali.json"
    porta = CP.carica_json(C.DIR_RISULTATI, "segnali.json")["porta"] if f.exists() else {"passa": False}
    if a.fase in ("fase1", "fase2") and not porta["passa"] and not a.ignora_porta:
        raise SystemExit(f"STOP: la porta G0 non passa ({porta}). Rilanciare con --ignora-porta solo dopo una verifica manuale.")
    if a.fase == "base":
        return fase_base(tok, base)
    if a.fase == "fase1":
        fatte = esegui(tok, base, C.FASE1, C.SEMI_FASE1, a.rifai, a.max_notti)
    else:
        fatte = esegui(tok, base, C.CONDIZIONI_SONNO, C.SEMI_FASE2, a.rifai, a.max_notti)
    if a.max_notti and fatte:
        log(f"{fatte} notti fatte in questo processo; si rilancia per le altre")
        return
    fase_riepilogo()
    if a.max_notti:
        sys.exit(10)                         # niente da fare: la catena si ferma


if __name__ == "__main__":
    main()
