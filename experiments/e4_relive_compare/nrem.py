# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Rivivere 2, seconda tornata: sonno NREM a indizi (distillazione del contesto). Spec: proposte/NREM.md.

Maestro = modello base con il diario nel prompt (come L). Studente = base + LoRA, senza diario. Lo studente impara a
dare le stesse probabilita' del maestro (KL in avanti, temperatura 2, top-64 + secchio della massa restante) sulle
risposte del maestro a molte domande-indizio; ancora (SHY) = KL verso il base sulle 40 domande generiche di ripasso.

Uso (dalla cartella BRAIN\\rivivere2, DOPO le fasi banche, generici e porta di rivivere2):
    python nrem.py --fase tutore                      # CPU: esporta i diari per il tutore (LLM esterno) -> nrem_per_tutore.json
    python nrem.py --fase prova                       # pre-volo (~10 min): porta G3, tempi, tagli -> nrem_stima.json
    python nrem.py --fase notte --notte 1-2           # indizi -> maestro -> N11, NAUTO, NTUT, NIMP (ognuno valutato)
    python nrem.py --fase riepilogo                   # CPU: RIEPILOGO_NREM.md
--rapido: prova a secco (cartelle *_rapido). --rifai: rifa' i pezzi gia' finiti.
"""
import argparse
import json
import math
import random
import re
import statistics
import time
from pathlib import Path

from contextlib import contextmanager

import torch
import comune_pensiero as CP
from peft import LoraConfig, get_peft_model

import config as C
import config_nrem as K
import dati as D
import formati as FM
import rivivere2 as R2
import valuta as V
from comune_pensiero import (DEV, FINE_TURNO, _modello_interno, carica_base, carica_json, cronometro, genera,
                             impronta, imposta_log, log, perplessita, prompt_chat, salva_json, scarica, semina,
                             separa_pensiero, test_t_una_coda, vram_picco_gb, TESTO_GENERICO)

FILE_CODICE = R2.FILE_CODICE + ["config_nrem.py", "nrem.py"]
PROMPT_INDIZI = (
    "Dal tuo diario: {diario}\n\n"
    "Scrivi {k} domande diverse che un amico potrebbe farti su quella giornata, una per riga e numerate. "
    "Ogni domanda deve nominare la data ({data}). Mescola quattro tipi: domande dirette su cosa hai fatto; domande che "
    "descrivono le attività con parole tue, diverse da quelle del diario; domande di ragionamento (che cosa è venuto "
    "prima o dopo, quale attività era la seconda, che cosa c'era in mezzo); domande su cose che quel giorno non hai "
    "fatto.")


def dir_nrem(n):
    return R2.dir_notte(n) / "nrem"


def intestazione(fase, argomenti):
    qui = Path(__file__).resolve().parent
    log(f"=== Rivivere 2 / NREM, fase {fase} ({argomenti}) su {DEV}{' - MODELLO FINTO' if C.FINTO else ''} ===")
    log(f"Impronta config.py: {impronta(qui / 'config.py')}; config_nrem.py: {impronta(qui / 'config_nrem.py')}")
    log("Impronte codice: " + ", ".join(f"{f}={impronta(qui / f)}" for f in FILE_CODICE if (qui / f).exists()))
    log(f"Risultati in {C.DIR_RISULTATI}, adapter in {C.DIR_ADAPTER}")


# ------------------------------------------------------------------------------- parole e filtri ---------------
def piene(testo):
    return {p for p in D.parole(testo) if p not in D.PAROLE_VUOTE and len(p) >= 3}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def filtro_fughe(nd, banca):
    """Filtri anti-fuga uguali per tutti gli indizi (spec 4b): ritorna motivo(q) -> None se l'indizio e' pulito."""
    rad_diari = set().union(*(D.radici(FM.frase_diario(d)) for d in nd["diari"]))
    rad_vietate = V.radici_test(nd) - rad_diari          # le parole canoniche del diario sono gia' nel sonno di tutti
    ng_test = set().union(*(D.ngrammi(m) for m in FM.MODELLI_TEST))
    vietate = [it["domanda"].lower() for it in nd["test"]] + [t.lower() for t in nd["T"].values()]
    for e in nd["mai_usati"].values():
        vietate += [banca[e]["C"].lower(), nd["S"][e].lower()]
    test_piene = [piene(it["domanda"]) for it in nd["test"]]

    def motivo(q):
        w = D.parole(q)
        if D.radici(q) & rad_vietate:
            return "radici_T"
        if {tuple(w[i:i + 3]) for i in range(len(w) - 2)} & ng_test:
            return "3grammi_test"
        ql = q.lower()
        if any(v in ql for v in vietate):
            return "stringa_test"
        pq = piene(q)
        if any(jaccard(pq, t) > K.JACCARD_TEST_MAX for t in test_piene):
            return "simile_test"
        return None
    motivo.rad_vietate = rad_vietate
    return motivo


def con_data(q, diario):
    """Lo studente non vede il diario: senza data non saprebbe di quale giorno si parla."""
    return q if diario["data"] in q.lower() else f"Riguardo al {diario['data']}: {q}"


def estrai_domande(testo):
    out = []
    for riga in testo.splitlines():
        r = re.sub(r"^\s*(\d+\s*[\.\):-]|[-*•])\s*", "", riga).strip().strip("*").strip()
        if r.endswith("?") and 15 <= len(r) <= 220:
            out.append(r)
    return out


def aggiungi_puliti(pool, candidati, diario, motivo, scarti):
    """Aggiunge a pool gli indizi puliti e non doppioni (in ordine). scarti: contatore dei motivi."""
    viste = [piene(q) for q in pool]
    for q in candidati:
        q = con_data(q.strip(), diario)
        m = motivo(q)
        pq = piene(q)
        if m is None and any(jaccard(pq, v) > K.JACCARD_DOPPIONE for v in viste):
            m = "doppione"
        scarti[m or "tenute"] = scarti.get(m or "tenute", 0) + 1
        if m is None:
            pool.append(q)
            viste.append(pq)


# ------------------------------------------------------------------------------- importanza e indizi ------------
def importanti(nd):
    """2 diari R + 2 non R 'importanti' (5 richiami simulati), gli altri 4 'poco importanti' (0). Seme = notte."""
    rng = random.Random(f"importanza-{nd['notte']}")
    r = [d["n"] for d in nd["diari"] if d["R"]]
    nr = [d["n"] for d in nd["diari"] if not d["R"]]
    return sorted(rng.sample(r, K.IMPORTANTI_PER_GRUPPO) + rng.sample(nr, K.IMPORTANTI_PER_GRUPPO))


def bisogno(nd, imp):
    return {d["n"]: max(K.INDIZI_PER_DIARIO, K.INDIZI_IMPORTANTI if d["n"] in imp else 0) for d in nd["diari"]}


@contextmanager
def campionamento_indizi():
    """Domande-indizio piu' varie (spec 4.1: T=1.0, top-p 0.95): si cambia per un momento il dizionario di
    campionamento senza pensiero che genera() legge a ogni chiamata, poi lo si rimette com'era."""
    vecchio = dict(CP.QWEN_NO_THINKING)
    CP.QWEN_NO_THINKING.update(K.CAMPIONAMENTO_INDIZI)
    try:
        yield
    finally:
        CP.QWEN_NO_THINKING.clear()
        CP.QWEN_NO_THINKING.update(vecchio)


def indizi_modello(tok, base, nd, motivo, imp, conto):
    """Il base, con il diario davanti e senza pensiero, scrive liste di domande; si filtrano e si tengono in ordine."""
    serve = bisogno(nd, imp)
    pool = {d["n"]: [] for d in nd["diari"]}
    generate = {d["n"]: 0 for d in nd["diari"]}
    scarti = {}
    for giro in range(K.GIRI_INDIZI):
        prompts, chi = [], []
        for d in nd["diari"]:
            manca = serve[d["n"]] - len(pool[d["n"]])
            tetto = int(serve[d["n"]] * K.FATTORE_TETTO) - generate[d["n"]]
            if manca <= 0 or tetto <= 0:
                continue
            k = max(1, math.ceil(min(manca * 1.6, tetto) / K.DOMANDE_PER_CHIAMATA))
            p = prompt_chat(tok, PROMPT_INDIZI.format(diario=FM.frase_diario(d), k=K.DOMANDE_PER_CHIAMATA,
                                                      data=d["data"]), pensiero=False)
            prompts += [p] * k
            chi += [d["n"]] * k
        if not prompts:
            break
        with campionamento_indizi():
            out = genera(tok, base, prompts, max_nuovi=K.TETTO_INDIZI, batch=K.BATCH_MAESTRO, pensiero=False,
                         seme=V.seme_di(nd["notte"], "indizi", giro), conto=conto)
        for n, o in zip(chi, out):
            qq = estrai_domande(o["testo"])
            generate[n] += len(qq)
            aggiungi_puliti(pool[n], qq, nd["diari"][n], motivo, scarti)
        log(f"  indizi del modello, giro {giro + 1}: {sum(map(len, pool.values()))} validi; scarti {scarti}")
    if C.FINTO:          # modello finto: frasi a caso; si riempie con domande fisse per far girare la pipeline
        for d in nd["diari"]:
            k = 0
            while len(pool[d["n"]]) < serve[d["n"]]:
                k += 1
                pool[d["n"]].append(f"Riguardo al {d['data']}: domanda di prova numero {k}?")
    ok = sum(len(pool[n]) >= K.INDIZI_PER_DIARIO for n in pool) / len(pool)
    g4 = {"quota_diari_ok": round(ok, 3), "superata": ok >= K.G4_QUOTA_DIARI, "generate": generate,
          "validi": {n: len(v) for n, v in pool.items()}, "scarti": scarti}
    log(f"  porta G4: {100 * ok:.0f}% dei diari con >= {K.INDIZI_PER_DIARIO} indizi validi "
        f"({'superata' if g4['superata'] else 'FALLITA: si usano gli indizi che ci sono'})")
    return pool, g4


def indizi_tutore(nd, motivo):
    f = Path(K.CARTELLA_TUTORE) / f"notte{nd['notte']}.json"
    if not f.exists():
        log(f"AVVISO: manca {f}: NTUT salta questa notte")
        return None, {"presente": False}
    t = json.loads(f.read_text(encoding="utf-8"))
    if "indizi" not in t:                     # formato semplice {"<n diario>": [domande]}
        t = {"date": {}, "indizi": t}
    date = t.get("date", {})
    for d in nd["diari"]:
        if str(d["n"]) in date and date[str(d["n"])] != d["data"]:
            log(f"AVVISO: il file del tutore non corrisponde ai dati della notte (diario {d['n']}: "
                f"{date[str(d['n'])]} contro {d['data']}). NTUT salta questa notte")
            return None, {"presente": True, "corrisponde": False}
    pool, scarti = {}, {}
    for d in nd["diari"]:
        pool[d["n"]] = []
        aggiungi_puliti(pool[d["n"]], t["indizi"].get(str(d["n"]), []), d, motivo, scarti)
        pool[d["n"]] = pool[d["n"]][:K.INDIZI_PER_DIARIO]
    log(f"  indizi del tutore: {sum(map(len, pool.values()))} validi; scarti {scarti}")
    return pool, {"presente": True, "corrisponde": True, "scarti": scarti,
                  "validi": {n: len(v) for n, v in pool.items()}}


def standard(nd):
    """Le 11 domande di sonno per diario, uguali per tutte le condizioni di rivivere2 (88 per notte)."""
    return [{"diario": s["diario"], "domanda": FM.esempi_condizione("E", nd)[k]["domanda"], "slot": k}
            for k, s in enumerate(nd["slot_sonno"])]


def insiemi(nd, std, auto, tut, imp):
    """Indici (nella lista unica di domande) degli esempi di ogni condizione."""
    tutte, chiave = [], {}

    def idx(diario, q, slot=None):
        c = (diario, q)
        if c not in chiave:
            chiave[c] = len(tutte)
            tutte.append({"diario": diario, "domanda": q, "slot": slot})
        return chiave[c]
    base_std = [idx(x["diario"], x["domanda"], x["slot"]) for x in std]
    cond = {"N11": list(base_std)}
    cond["NAUTO"] = base_std + [idx(n, q) for n, v in auto.items() for q in v[:K.INDIZI_PER_DIARIO]]
    cond["NIMP"] = base_std + [idx(n, q) for n, v in auto.items()
                               for q in v[:K.INDIZI_IMPORTANTI if n in imp else K.INDIZI_POCO_IMPORTANTI]]
    if tut is not None:
        cond["NTUT"] = base_std + [idx(n, q) for n, v in tut.items() for q in v]
    return tutte, cond


# ------------------------------------------------------------------------------- maestro -----------------------
def prompt_maestro(tok, nd, it, pens):
    d = nd["diari"][it["diario"]]
    return prompt_chat(tok, FM.CONTESTO.format(testo=FM.frase_diario(d), domanda=it["domanda"]), pens)


def risposte_maestro(tok, base, nd, tutte, pens, conto, rad_vietate=frozenset()):
    """Risposte del maestro (base + diario nel prompt). Domande standard: si ritenta finche' la risposta e' giusta,
    poi si ripiega sulla risposta canonica. Indizi: si tengono le risposte finite (2 tentativi)."""
    tetto = K.TETTO_RISPOSTA_PENSIERO if pens else K.TETTO_RISPOSTA
    prompts = [prompt_maestro(tok, nd, it, pens) for it in tutte]
    bers, attesa = [None] * len(tutte), list(range(len(tutte)))
    tentativi = max(2, K.TENTATIVI_STANDARD)
    fughe = 0
    for t in range(tentativi):
        if not attesa:
            break
        out = genera(tok, base, [prompts[i] for i in attesa], max_nuovi=tetto, batch=K.BATCH_MAESTRO, pensiero=pens,
                     seme=V.seme_di(nd["notte"], "maestro", t), conto=conto)
        resto = []
        for i, o in zip(attesa, out):
            ok = o["finito"] and (not pens or "</think>" in o["testo"])
            if ok and D.radici(o["testo"]) & rad_vietate:      # le parole del test non entrano nel sonno (come E-AUTO)
                ok = False
                fughe += 1
            it = tutte[i]
            if ok and it["slot"] is not None:
                ok = V.verifica_risposta(nd["slot_sonno"][it["slot"]], nd, separa_pensiero(o["testo"])[1])
            if ok or (C.FINTO and t == tentativi - 1):
                bers[i] = o["testo"] + FINE_TURNO
            elif it["slot"] is not None or t < 1:
                resto.append(i)
        attesa = resto
    ripieghi = 0
    for i in attesa:                      # solo domande standard rimaste sbagliate
        it = tutte[i]
        if it["slot"] is None:
            continue
        d = nd["diari"][it["diario"]]
        r = FM.risposta(nd["slot_sonno"][it["slot"]], d)
        bers[i] = (f"<think>\n{FM.rivissuto(d)}\n</think>\n\n{r}" if pens else r) + FINE_TURNO
        ripieghi += 1
    persi = sum(b is None for b in bers)
    log(f"  maestro: {len(tutte) - persi} risposte su {len(tutte)} ({ripieghi} standard sulla risposta canonica, "
        f"{persi} indizi senza risposta finita o con parole del test: esclusi; {fughe} risposte scartate per fuga)")
    return bers, {"risposte": len(tutte) - persi, "ripieghi_standard": ripieghi, "indizi_esclusi": persi,
                  "risposte_scartate_fuga": fughe}


@torch.no_grad()
def topk_maestro(tok, model, righe, batch=8):
    """righe: (ids_prompt_maestro, ids_bersaglio, n_bersaglio). Per i primi n_bersaglio token del bersaglio salva i
    TOPK log-prob a temperatura T_KL e il log della massa restante. Solo lm_head sulle posizioni che servono."""
    interno = _modello_interno(model)
    out = []
    for i in range(0, len(righe), batch):
        blocco = righe[i:i + batch]
        seq = [p + b[:nb] for p, b, nb in blocco]
        L = max(map(len, seq))
        X = torch.tensor([s + [tok.pad_token_id] * (L - len(s)) for s in seq], device=DEV)
        M = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seq], device=DEV)
        h = interno.model(input_ids=X, attention_mask=M).last_hidden_state
        for k, (p, b, nb) in enumerate(blocco):
            pos = torch.arange(len(p) - 1, len(p) - 1 + nb, device=DEV)
            lp = torch.log_softmax(interno.lm_head(h[k, pos] / K.T_KL).float(), -1)
            v, ids = lp.topk(K.TOPK, -1)
            coda = torch.log1p(-v.exp().sum(-1).clamp(max=1 - 1e-6))
            out.append({"top": ids.int().cpu(), "lp": v.cpu(), "coda": coda.cpu()})
    return out


def prepara(tok, model, prompts_m, prompts_s, bers):
    """Tokenizza (come tokenizza_coppie: prompt e bersaglio separati) e calcola i bersagli del maestro.
    Lo studente vede al massimo MAX_LEN token: il bersaglio si taglia alla stessa lunghezza per i due."""
    righe, studenti = [], []
    for pm, ps, b in zip(prompts_m, prompts_s, bers):
        a_m = tok(pm, add_special_tokens=False)["input_ids"]
        a_s = tok(ps, add_special_tokens=False)["input_ids"]
        bb = tok(b, add_special_tokens=False)["input_ids"]
        nb = max(1, min(len(bb), C.MAX_LEN - len(a_s)))
        righe.append((a_m, bb, nb))
        studenti.append((a_s + bb[:nb], len(a_s), nb))
    tk = topk_maestro(tok, model, righe)
    return [dict(ids=s, n_prompt=np_, n_b=nb, **t) for (s, np_, nb), t in zip(studenti, tk)]


def ancora(tok, base):
    """Bersagli dell'ancora (SHY): il base sulle sue risposte di ripasso, calcolati una volta sola."""
    f = C.DIR_RISULTATI / "nrem_ancora.pt"
    if f.exists():
        return torch.load(f)
    g = R2.carica_generici(tok, base)
    coppie = [tuple(x) for x in g["ripasso"]]
    es = prepara(tok, base, [p for p, _ in coppie], [p for p, _ in coppie], [b for _, b in coppie])
    for e in es:
        e["ancora"] = True
    torch.save(es, f)
    return es


# ------------------------------------------------------------------------------- sonno KL ----------------------
def perdita_kl(model, mb, pad):
    """KL(maestro || studente) a temperatura T, media sui token di bersaglio del micro-batch, x T^2."""
    interno = _modello_interno(model)
    L = max(len(e["ids"]) for e in mb)
    X = torch.tensor([e["ids"] + [pad] * (L - len(e["ids"])) for e in mb], device=DEV)
    M = torch.tensor([[1] * len(e["ids"]) + [0] * (L - len(e["ids"])) for e in mb], device=DEV)
    h = interno.model(input_ids=X, attention_mask=M).last_hidden_state
    hs = torch.cat([h[k, e["n_prompt"] - 1:e["n_prompt"] - 1 + e["n_b"]] for k, e in enumerate(mb)])
    lp = torch.log_softmax(interno.lm_head(hs / K.T_KL).float(), -1)     # lm_head senza bias: /T prima = meno copie
    ids = torch.cat([e["top"] for e in mb]).to(DEV).long()
    lp_t = torch.cat([e["lp"] for e in mb]).to(DEV)
    coda_t = torch.cat([e["coda"] for e in mb]).to(DEV)
    lp_s = lp.gather(1, ids)
    coda_s = torch.logsumexp(lp.scatter(1, ids, float("-inf")), -1)
    kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1) + coda_t.exp() * (coda_t - coda_s)
    anc = torch.cat([torch.full((e["n_b"],), bool(e.get("ancora")), device=DEV) for e in mb])
    parti = [kl[anc == v].mean() for v in (False, True) if (anc == v).any()]
    return sum(parti) / len(parti) * K.T_KL ** 2           # meta' diario e meta' ancora, ognuna media sui suoi token


def sonno_kl(tok, base, esempi, anc, n, nome, cartella, micro, accumulo, ogni=30):
    """Come comune_pensiero.sonno (stesso LoRA, LR, passi, seme), ma con la perdita KL: meta' diario, meta' ancora."""
    semina(n)
    cfg = LoraConfig(r=C.RANK, lora_alpha=C.ALPHA, lora_dropout=C.DROPOUT, target_modules=list(C.TARGET),
                     task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg, adapter_name=nome)
    model.train()
    base.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    parametri = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(parametri, lr=C.LR)
    seq = D.sequenza_slot(n, C.PASSI, len(esempi), len(anc), per_passo=micro * accumulo // 2)
    meta = micro // 2
    conto, perdite, norme = {}, [], []
    for passo, (idx_d, idx_a) in enumerate(seq, 1):
        n_micro = len(idx_d) // meta
        with cronometro(conto, "gpu"):
            somma = 0.0
            for k in range(n_micro):
                mb = [esempi[i] for i in idx_d[k * meta:(k + 1) * meta]] + [anc[i] for i in idx_a[k * meta:(k + 1) * meta]]
                loss = perdita_kl(model, mb, tok.pad_token_id) / n_micro
                loss.backward()
                somma += loss.item()
            norme.append(float(torch.nn.utils.clip_grad_norm_(parametri, C.TAGLIO_GRADIENTE)))
            opt.step()
            opt.zero_grad(set_to_none=True)
        perdite.append(somma)
        if passo % ogni == 0 or passo == len(seq):
            log(f"  sonno {nome}: passo {passo}/{len(seq)}, KL {sum(perdite[-ogni:]) / len(perdite[-ogni:]):.4f}, "
                f"gpu {conto['gpu']:.0f}s")
    model.save_pretrained(Path(cartella) / nome)
    model.gradient_checkpointing_disable() if hasattr(model, "gradient_checkpointing_disable") else None
    base.config.use_cache = True
    model.eval()
    stat = {"nome": nome, "esempi_diario": len(esempi), "esempi_ancora": len(anc), "passi": len(seq),
            "secondi_gpu": round(conto.get("gpu", 0), 1), "s_per_passo": round(conto.get("gpu", 0) / max(1, len(seq)), 3),
            "kl_iniziale": round(sum(perdite[:10]) / max(1, len(perdite[:10])), 5),
            "kl_finale": round(sum(perdite[-10:]) / max(1, len(perdite[-10:])), 5),
            "norma_grad_mediana": round(sorted(norme)[len(norme) // 2], 3) if norme else None,
            "vram_picco_gb": vram_picco_gb()}
    log(f"  sonno {nome} finito: {stat}")
    return model, stat


# ------------------------------------------------------------------------------- test senza pensiero ------------
@torch.no_grad()
def scelta_diretta(tok, model, nd, cond, opz, contesto=None, batch=16):
    """Scelta forzata A/B SENZA pensiero (prompt con il blocco <think> vuoto + "\\n\\nRisposta:"). Serve alla porta G3
    (L-nopens, con il diario) e come seconda misura degli studenti (che imparano senza pensiero)."""
    items = [it for it in nd["test"] if it["tipo"] in ("ordine", "sino")]
    righe_ids = []
    for it in items:
        q = it["domanda"] if contesto is None else FM.CONTESTO.format(testo=contesto(it), domanda=it["domanda"])
        righe_ids.append(tok(prompt_chat(tok, q, pensiero=False).rstrip("\n") + C.SUFFISSO_SCELTA,
                             add_special_tokens=False)["input_ids"])
    punti = []
    for i in range(0, len(righe_ids), batch):
        blocco = righe_ids[i:i + batch]
        for o in opz["opzioni"]:
            assert len(o) == 1 or C.FINTO
        L = max(map(len, blocco))
        X = torch.tensor([[tok.pad_token_id] * (L - len(r)) + r for r in blocco], device=DEV)
        M = torch.tensor([[0] * (L - len(r)) + [1] * len(r) for r in blocco], device=DEV)
        pos = (M.cumsum(-1) - 1).clamp(min=0)
        lp = torch.log_softmax(model(input_ids=X, attention_mask=M, position_ids=pos,
                                     logits_to_keep=1).logits[:, -1].float(), -1)
        punti += [[lp[k, o[0]].item() for o in opz["opzioni"]] for k in range(len(blocco))]
    righe = []
    for it, s in zip(items, punti):
        pa = 1 / (1 + math.exp(s[1] - s[0]))
        forzata = "A" if pa >= 0.5 else "B"
        r = {"notte": nd["notte"], "cond": cond, "id": it["id"], "diario": it["diario"], "tipo": it["tipo"],
             "forma": it["forma"], "R": nd["diari"][it["diario"]]["R"], "giusta": it["giusta"], "forzata": forzata,
             "prob_A": round(pa, 4), "corretta": int(forzata == it["giusta"]), "tagliato": 0}
        if it["tipo"] == "sino":
            r.update({"sino": it["sino"], "detto_si": int((forzata == "A") == it["si_in_A"])})
        righe.append(r)
    log(f"  test senza pensiero {cond} notte {nd['notte']}: {V.sintesi(righe)}")
    return righe


def acc(righe, tipo="ordine", forma="T", diari=None):
    v = [r["corretta"] for r in righe if r["tipo"] == tipo and r["forma"] == forma
         and (diari is None or r["diario"] in diari)]
    return sum(v) / len(v) if v else float("nan")


# ------------------------------------------------------------------------------- porta G3 -----------------------
def porta_G3(tok, base, nd, opz, rifai):
    f = C.DIR_RISULTATI / "nrem_piano.json"
    if f.exists() and not rifai:
        return carica_json(C.DIR_RISULTATI, "nrem_piano.json")
    n = nd["notte"]
    righe = scelta_diretta(tok, base, nd, "LNOPENS", opz, contesto=V.contesto_L(nd))
    salva_json(R2.dir_notte(n), "risposte_LNOPENS.json", righe)
    if not R2.fatto(n, "L"):
        log("Manca risposte_L.json di rivivere2: lo calcolo adesso (condizione L)")
        R2.esegui_limiti(tok, base, nd, ["L"], opz, False)
    rl = carica_json(R2.dir_notte(n), "risposte_L.json")
    a_l, a_nop = acc(rl), acc(righe)
    pens = 100 * (a_l - a_nop) > K.G3_PUNTI
    piano = {"notte_porta": n, "L_ordine_T": round(a_l, 4), "Lnopens_ordine_T": round(a_nop, 4),
             "pensiero": bool(pens), "regola": f"pensiero se L - L-nopens > {K.G3_PUNTI} punti"}
    log(f"Porta G3: L {100 * a_l:.1f}%, L-nopens {100 * a_nop:.1f}% -> distillazione "
        f"{'CON' if pens else 'SENZA'} pensiero")
    salva_json(C.DIR_RISULTATI, "nrem_piano.json", piano)
    return piano


# ------------------------------------------------------------------------------- notte --------------------------
def piano_corrente():
    f = C.DIR_RISULTATI / "nrem_stima.json"
    if f.exists():
        s = carica_json(C.DIR_RISULTATI, "nrem_stima.json")
        return s["piano"]
    log("AVVISO: manca nrem_stima.json (pre-volo non fatto): uso il piano di config_nrem.py senza tagli")
    return K.PIANO


def fatto(n, cond):
    return (R2.dir_notte(n) / f"risposte_{cond}.json").exists()


def materiale_notte(tok, base, nd, pens, rifai, conto):
    """Indizi + maestro della notte, salvati in notte<N>/nrem/ (materiale.pt + indizi.json). Si riusano se ci sono."""
    dn = dir_nrem(nd["notte"])
    fm = dn / "materiale.pt"
    if fm.exists() and not rifai:
        info = carica_json(dn, "indizi.json")
        tut_nuovo = "NTUT" not in info["condizioni"] and (Path(K.CARTELLA_TUTORE) / f"notte{nd['notte']}.json").exists()
        if info["pensiero"] == pens and not tut_nuovo:
            return torch.load(fm), info
        log("Rifaccio il materiale della notte: " + ("modalita' pensiero cambiata" if info["pensiero"] != pens
                                                     else "e' arrivato il file del tutore"))
    banca, _, _ = R2.banca_e_S()
    motivo = filtro_fughe(nd, banca)
    imp = importanti(nd)
    std = standard(nd)
    auto, g4 = indizi_modello(tok, base, nd, motivo, imp, conto)
    tut, info_t = indizi_tutore(nd, motivo)
    tutte, cond = insiemi(nd, std, auto, tut, imp)
    bers, info_m = risposte_maestro(tok, base, nd, tutte, pens, conto, motivo.rad_vietate)
    tenute = [i for i, b in enumerate(bers) if b is not None]
    nuovo = {i: k for k, i in enumerate(tenute)}
    es = prepara(tok, base, [prompt_maestro(tok, nd, tutte[i], pens) for i in tenute],
                 [prompt_chat(tok, tutte[i]["domanda"], pens) for i in tenute], [bers[i] for i in tenute])
    cond = {c: [nuovo[i] for i in v if i in nuovo] for c, v in cond.items()}
    info = {"notte": nd["notte"], "pensiero": pens, "importanti": imp, "G4": g4, "tutore": info_t, "maestro": info_m,
            "esempi_per_condizione": {c: len(v) for c, v in cond.items()},
            "domande": [dict(tutte[i], risposta=bers[i]) for i in tenute], "condizioni": cond}
    salva_json(dn, "indizi.json", info)
    torch.save(es, fm)
    return es, info


def fase_notte(tok, base, n, rifai, ignora_porte):
    if not ignora_porte and not C.FINTO:
        p = carica_json(C.DIR_RISULTATI, "porta.json") if (C.DIR_RISULTATI / "porta.json").exists() else None
        if not p or not (p["G0"]["superata"] and p["G1"]["superata"]):
            raise SystemExit("STOP: porte G0/G1 di rivivere2 mancanti o fallite (porta.json). Forzare: --ignora-porte")
    piano = piano_corrente()
    da_fare = [c for c in K.CONDIZIONI if n in piano.get(c, []) and (rifai or not fatto(n, c))]
    if not da_fare:
        log(f"Notte {n}: niente da fare")
        return base
    nd = R2.dati_notte(n)
    opz = V.token_opzioni(tok, C, log)
    pens = porta_G3(tok, base, R2.dati_notte(1), opz, False)["pensiero"]
    micro, accumulo = (K.MICRO_PENSIERO, K.ACCUMULO_PENSIERO) if pens else (K.MICRO, K.ACCUMULO)
    generici = R2.carica_generici(tok, base)
    dn = R2.dir_notte(n)
    t0, conto = time.time(), {}
    es, info = materiale_notte(tok, base, nd, pens, rifai, conto)
    anc = ancora(tok, base)
    ppl_base = perplessita(tok, base, TESTO_GENERICO)
    sonni = carica_json(dn, "sonni_nrem.json") if (dn / "sonni_nrem.json").exists() else {}
    for c in da_fare:
        if c not in info["condizioni"]:
            log(f"Notte {n}: {c} salta (niente indizi)")
            continue
        log(f"--- notte {n}: sonno {K.NOMI[c]} ({len(info['condizioni'][c])} esempi) ---")
        model, st = sonno_kl(tok, base, [es[i] for i in info["condizioni"][c]], anc, n, c, C.DIR_ADAPTER / f"notte{n}",
                             micro, accumulo)
        righe = V.valuta(tok, model, nd, c, C, opz, batch=C.BATCH_LIBERO)
        diretta = scelta_diretta(tok, model, nd, c, opz)
        sal = V.salute(tok, model, nd, generici, C, c)
        base = scarica(model)
        st["base_intatto"] = abs(perplessita(tok, base, TESTO_GENERICO) - ppl_base) < 1e-3
        assert st["base_intatto"], f"il modello base non e' intatto dopo {c}"
        sonni[c] = st
        salva_json(dn, "sonni_nrem.json", sonni)
        salva_json(dn, f"salute_{c}.json", sal)
        salva_json(dn, f"risposte_{c}_nopens.json", diretta)
        salva_json(dn, f"risposte_{c}.json", righe)          # per ultimo: segna la condizione come finita
    if not pens:          # misura primaria senza pensiero anche per i confronti di rivivere2 (spec 6)
        for c in ("N0", "E", "EAUTO"):
            if (dn / f"risposte_{c}_nopens.json").exists() and not rifai:
                continue
            if c == "N0":
                salva_json(dn, "risposte_N0_nopens.json", scelta_diretta(tok, base, nd, c, opz))
                continue
            if not (CP.percorso_adapter(C.DIR_ADAPTER / f"notte{n}", c) / "adapter_config.json").exists():
                log(f"AVVISO: manca l'adapter {c} della notte {n}: niente misura senza pensiero per {c}")
                continue
            model = CP.carica_adapter(base, C.DIR_ADAPTER / f"notte{n}", c)
            salva_json(dn, f"risposte_{c}_nopens.json", scelta_diretta(tok, model, nd, c, opz))
            base = scarica(model)
    log(f"=== Notte {n} (NREM) finita in {(time.time() - t0) / 60:.1f} minuti; VRAM picco {vram_picco_gb()} GB ===")
    return base


# ------------------------------------------------------------------------------- pre-volo -----------------------
def fase_prova(tok, base, rifai):
    """Porta G3, poi su un diario della notte 1: indizi (1 giro), maestro e 5 passi di sonno -> stima e tagli."""
    nd = R2.dati_notte(1)
    opz = V.token_opzioni(tok, C, log)
    pens = porta_G3(tok, base, nd, opz, rifai)["pensiero"]
    banca, _, _ = R2.banca_e_S()
    motivo = filtro_fughe(nd, banca)
    conto = {}
    d = nd["diari"][0]
    p = prompt_chat(tok, PROMPT_INDIZI.format(diario=FM.frase_diario(d), k=K.DOMANDE_PER_CHIAMATA, data=d["data"]),
                    pensiero=False)
    t0 = time.time()
    out = genera(tok, base, [p] * 8, max_nuovi=K.TETTO_INDIZI, batch=K.BATCH_MAESTRO, pensiero=False, seme=1,
                 conto=conto)
    s_indizi = (time.time() - t0) / 8
    pool, scarti = [], {}
    for o in out:
        aggiungi_puliti(pool, estrai_domande(o["testo"]), d, motivo, scarti)
    resa = scarti.get("tenute", 0) / max(1, sum(scarti.values()))
    log(f"Pre-volo indizi: {sum(scarti.values())} domande da 8 chiamate, resa dopo i filtri {100 * resa:.0f}%; "
        f"scarti {scarti}; esempi: {pool[:5]}")
    tutte = [{"diario": 0, "domanda": q, "slot": None} for q in (pool or [f"Riguardo al {d['data']}: com'è andata?"])][:16]
    t0 = time.time()
    bers, _ = risposte_maestro(tok, base, nd, tutte, pens, conto, motivo.rad_vietate)
    s_maestro = (time.time() - t0) / len(tutte)
    tenute = [i for i, b in enumerate(bers) if b is not None] or [0]
    if bers[tenute[0]] is None:
        bers[tenute[0]] = "ok" + FINE_TURNO
    es = prepara(tok, base, [prompt_maestro(tok, nd, tutte[i], pens) for i in tenute],
                 [prompt_chat(tok, tutte[i]["domanda"], pens) for i in tenute], [bers[i] for i in tenute])
    anc = ancora(tok, base)
    micro, accumulo = (K.MICRO_PENSIERO, K.ACCUMULO_PENSIERO) if pens else (K.MICRO, K.ACCUMULO)
    passi_veri = C.PASSI
    C.PASSI = 5
    model, st = sonno_kl(tok, base, es, anc, 1, "PROVA", C.DIR_ADAPTER / "prova_nrem", micro, accumulo, ogni=5)
    C.PASSI = passi_veri
    base = scarica(model)
    # stima: per notte ~ (8 x 100 + 4 x 60 + 88 + 800 tutore) risposte del maestro, 4 sonni da PASSI passi,
    # 4 valutazioni (tempo di una valutazione di rivivere2: ~6 min con pensiero libero, da stima_notte.json se c'e')
    n_risposte = 8 * K.INDIZI_PER_DIARIO + 4 * (K.INDIZI_IMPORTANTI - K.INDIZI_PER_DIARIO) + 88 + 8 * K.INDIZI_PER_DIARIO
    n_indizi = (8 * K.INDIZI_PER_DIARIO + 4 * 60) / max(0.2, resa)
    min_val = 8.0
    sr = C.DIR_RISULTATI / "stima_notte.json"
    if sr.exists():
        min_val = carica_json(C.DIR_RISULTATI, "stima_notte.json").get("minuti_valutazione", min_val)
    minuti_notte = (n_indizi / K.DOMANDE_PER_CHIAMATA * s_indizi + n_risposte * s_maestro) / 60 + \
        4 * (C.PASSI * st["s_per_passo"] / 60 + min_val + 2)
    piano = {c: list(v) for c, v in K.PIANO.items()}
    totale = minuti_notte * len(K.NOTTI)
    tagli = []
    for nome, mod in K.TAGLI:
        if totale <= K.MINUTI_MAX:
            break
        piano.update(mod)
        tagli.append(nome)
        totale = sum(minuti_notte / 4 * sum(1 for c in K.CONDIZIONI if n in piano[c]) for n in K.NOTTI)
    stima = {"pensiero": pens, "s_per_chiamata_indizi": round(s_indizi, 2), "s_per_risposta_maestro": round(s_maestro, 3),
             "s_per_passo": st["s_per_passo"], "resa_filtri": round(resa, 3), "minuti_per_notte": round(minuti_notte, 1),
             "minuti_totali": round(totale, 1), "tagli": tagli, "piano": piano, "vram_picco_gb": vram_picco_gb()}
    salva_json(C.DIR_RISULTATI, "nrem_stima.json", stima)
    log(f"Pre-volo NREM: {stima}")
    if resa < 0.4:
        log("AVVISO: resa dei filtri sotto il 40%: guardare gli scarti prima delle notti (il tetto 2,4x potrebbe non bastare)")
    return base


# ------------------------------------------------------------------------------- tutore ------------------------
def fase_tutore():
    """CPU: i diari delle notti per il tutore (senza frasi T e senza domande di test: il tutore non deve vederle)."""
    out = {}
    for n in K.NOTTI:
        nd = R2.dati_notte(n)
        imp = importanti(nd)
        out[str(n)] = {str(d["n"]): {"data": d["data"], "diario": FM.frase_diario(d), "importante": d["n"] in imp}
                       for d in nd["diari"]}
    salva_json(C.DIR_RISULTATI, "nrem_per_tutore.json", out)
    log(f"Scritto {C.DIR_RISULTATI / 'nrem_per_tutore.json'}: il tutore scrive banche/indizi_tutore/notte<N>.json "
        f"come {{\"date\": {{\"<n>\": \"<data>\"}}, \"indizi\": {{\"<n>\": [domande]}}}}")


# ------------------------------------------------------------------------------- riepilogo ---------------------
def fase_riepilogo():
    """Misura primaria (pre-registrata, spec 6): se la porta G3 ha scelto la distillazione SENZA pensiero, gli
    studenti imparano solo risposte dopo un <think> vuoto, quindi la misura primaria e' la scelta forzata senza
    pensiero (file *_nopens, con L-nopens come tetto); quella con pensiero resta come secondaria. Altrimenti il
    contrario."""
    piano = carica_json(C.DIR_RISULTATI, "nrem_piano.json") if (C.DIR_RISULTATI / "nrem_piano.json").exists() else {}
    senza = not piano.get("pensiero", False)
    conds = ["N0", "L", "LNOPENS", "E", "EAUTO", "N11", "NAUTO", "NTUT", "NIMP"]
    R = {}
    for n in K.NOTTI:
        for c in conds:
            for suf in ("", "_nopens"):
                if (R2.dir_notte(n) / f"risposte_{c}{suf}.json").exists():
                    R.setdefault(c + suf, {})[n] = carica_json(R2.dir_notte(n), f"risposte_{c}{suf}.json")

    def prim(c):
        if c == "L":
            return "LNOPENS" if senza else "L"
        return c + "_nopens" if senza and c in ("N0", "E", "EAUTO", "N11", "NAUTO", "NTUT", "NIMP") else c

    def falsi(rr):
        v = [r["detto_si"] for r in rr if r["tipo"] == "sino" and r["sino"] != "vero"]
        return sum(v) / len(v) if v else float("nan")

    def pc(x):
        return "n/d" if x != x else f"{100 * x:.1f}%"

    def notti(a, b):
        return sorted(set(R.get(prim(a), {})) & set(R.get(prim(b), {})))
    righe = ["# Rivivere 2 / NREM - riepilogo", "",
             f"Porta G3: {piano or 'non fatta'}. Misura primaria: scelta forzata "
             f"{'SENZA' if senza else 'CON'} pensiero (tetto = {prim('L')}).", "",
             "| Condizione | Ordine T (primaria) | Ordine C | Falsi sì | Ordine T con pensiero | Ordine T senza pensiero | Previsione |",
             "|---|---|---|---|---|---|---|"]
    for c in conds:
        if prim(c) not in R:
            continue
        tutte = [r for v in R[prim(c)].values() for r in v]
        con = [r for v in R.get(c, {}).values() for r in v]
        nop = [r for v in R.get(c + "_nopens", {}).values() for r in v] if c != "LNOPENS" else []
        righe.append(f"| {c} | {pc(acc(tutte))} | {pc(acc(tutte, forma='C'))} | {pc(falsi(tutte))} | "
                     f"{pc(acc(con)) if con and c != 'LNOPENS' else '-'} | {pc(acc(nop)) if nop else '-'} | "
                     f"{K.PREVISIONI.get(c, '')} |")
    righe += ["", "## Confronti (punti, appaiati per notte, test t a una coda; con 2 notti la potenza e' bassa)", "",
              "| Confronto | Valore | p | Soglia | Esito |", "|---|---|---|---|---|"]
    for a, b, chiave in [("E", "N11", "N11_E"), ("EAUTO", "N11", "N11_EAUTO"), ("N11", "NAUTO", "NAUTO_N11")]:
        nn = notti(a, b)
        if nn:
            diff = [100 * (acc(R[prim(b)][n]) - acc(R[prim(a)][n])) for n in nn]
            p = test_t_una_coda(diff)[3]
            m = statistics.mean(diff)
            righe.append(f"| {b} − {a} | {m:+.1f} | {'n/d' if p is None else f'{p:.3f}'} | ≥ {K.SOGLIE[chiave]} | "
                         f"{'sì' if m >= K.SOGLIE[chiave] else 'no'} |")
    nn = notti("NAUTO", "L")
    if nn:      # quota del tetto recuperata SOPRA il caso (50%)
        q = statistics.mean((acc(R[prim("NAUTO")][n]) - 0.5) / max(1e-6, acc(R[prim("L")][n]) - 0.5) for n in nn)
        righe.append(f"| (NAUTO − 50%) / (L − 50%) | {q:.2f} | - | ≥ {K.SOGLIE['NAUTO_SU_L']} | "
                     f"{'sì' if q >= K.SOGLIE['NAUTO_SU_L'] else 'no'} |")
    nn = notti("NTUT", "NAUTO")
    if nn:
        m = statistics.mean(100 * (acc(R[prim("NTUT")][n]) - acc(R[prim("NAUTO")][n])) for n in nn)
        righe.append(f"| NTUT − NAUTO | {m:+.1f} | - | < {K.SOGLIE['NTUT_NAUTO_INUTILE']} = tutore inutile | "
                     f"{'tutore inutile' if m < K.SOGLIE['NTUT_NAUTO_INUTILE'] else 'il tutore serve'} |")
    if prim("N0") in R:
        f0 = falsi([r for v in R[prim("N0")].values() for r in v])
        for c in ("N11", "NAUTO", "NTUT", "NIMP"):
            if prim(c) in R:
                fc = falsi([r for v in R[prim(c)].values() for r in v])
                ok = 100 * (fc - f0) <= K.SOGLIE["FALSI_SU_N0"]
                righe.append(f"| Falsi sì {c} − N0 | {100 * (fc - f0):+.1f} | - | ≤ {K.SOGLIE['FALSI_SU_N0']} | "
                             f"{'sì' if ok else 'no'} |")
    if prim("NIMP") in R and prim("NAUTO") in R:
        righe += ["", "## Importanza (NIMP contro NAUTO, ordine T primaria)", "",
                  "| Notte | Importanti NIMP | Importanti NAUTO | Poco imp. NIMP | Poco imp. NAUTO | Poco imp. E |",
                  "|---|---|---|---|---|---|"]
        gi, gp = [], []
        for n in notti("NIMP", "NAUTO"):
            imp = set(carica_json(dir_nrem(n), "indizi.json")["importanti"])
            poco = set(range(C.DIARI_PER_NOTTE)) - imp
            ri, ra = R[prim("NIMP")][n], R[prim("NAUTO")][n]
            re_ = R.get(prim("E"), {}).get(n)
            gi.append(100 * (acc(ri, diari=imp) - acc(ra, diari=imp)))
            if re_:
                gp.append(100 * (acc(ri, diari=poco) - acc(re_, diari=poco)))
            righe.append(f"| {n} | {pc(acc(ri, diari=imp))} | {pc(acc(ra, diari=imp))} | {pc(acc(ri, diari=poco))} | "
                         f"{pc(acc(ra, diari=poco))} | {pc(acc(re_, diari=poco)) if re_ else '-'} |")
        if gi:
            ok = statistics.mean(gi) >= K.SOGLIE["NIMP_IMPORTANTI"] and (not gp or statistics.mean(gp) >= 0)
            righe.append(f"\nNIMP: importanti {statistics.mean(gi):+.1f} punti su NAUTO; poco importanti "
                         f"{statistics.mean(gp):+.1f} su E. Successo (≥ +{K.SOGLIE['NIMP_IMPORTANTI']} e non sotto E): "
                         f"{'sì' if ok else 'no'}" if gp else f"\nNIMP: importanti {statistics.mean(gi):+.1f} punti su NAUTO")
    righe += ["", "Limiti noti (spec 6): N11 vede le sue 88 domande ~11 volte, NAUTO le sue 888 ~1 volta; N11 − E cambia "
              "insieme perdita, modo di pensiero e bersagli. Bootstrap gerarchico non calcolato qui."]
    testo = "\n".join(righe) + "\n"
    (C.DIR_RISULTATI / "RIEPILOGO_NREM.md").write_text(testo, encoding="utf-8")
    log(testo)


# ------------------------------------------------------------------------------- main --------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", required=True, choices=["tutore", "prova", "notte", "riepilogo"])
    ap.add_argument("--notte", help="1, 1-2 oppure 1,2")
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--rifai", action="store_true")
    ap.add_argument("--ignora-porte", action="store_true")
    a = ap.parse_args()
    if a.rapido:
        for k, v in C.RAPIDO.items():
            if k != "PASSI_PROVA":
                setattr(C, k, v)
        for k, v in K.RAPIDO.items():
            setattr(K, k, v)
        C.DIR_RISULTATI = C.DIR_ESP / "risultati_rapido"
        C.DIR_ADAPTER = C.DIR_ESP / "adapter_rapido"
    imposta_log(f"nrem_{a.fase}" + (f"_n{a.notte}" if a.notte else "") + ("_rapido" if a.rapido else ""), C.DIR_LOG)
    intestazione(a.fase, vars(a))
    t0 = time.time()
    if a.fase == "tutore":
        fase_tutore()
    elif a.fase == "riepilogo":
        fase_riepilogo()
    else:
        tok, base = carica_base(C.CARTELLA_MODELLI, C.NOME_MODELLO)
        if a.fase == "prova":
            fase_prova(tok, base, a.rifai)
        else:
            for n in R2.notti_da(a.notte):
                base = fase_notte(tok, base, n, a.rifai, a.ignora_porte)
    log(f"=== Fine fase {a.fase}: {(time.time() - t0) / 60:.1f} minuti ===")


if __name__ == "__main__":
    main()
