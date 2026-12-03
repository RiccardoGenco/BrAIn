# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Esperimento 4: i quattro lobi.  *** BOZZA / SCHELETRO: NON ANCORA ESEGUITO SU GPU ***

Cosa funziona gia' (senza GPU, solo libreria standard):
    python3 esperimento4.py --fase dati      # genera dati.json (genera_dati.py) e controlla le fughe
    python3 esperimento4.py --fase secco     # prova a secco: punteggi sulle risposte ideali/vuote, lobo a regole
Cosa e' scritto ma va completato e provato su PC locale (cerca "TODO"):
    --fase prova | sonni | valuta | riepilogo | tutto     (con --modello A = 0.6B, B = 1.7B con thinking)

Riusa dall'esperimento 3 (cartella ../esperimento3, NON copiati: una sola versione):
    comune.py  (log, carica_base, sonno, percorso_adapter, carica_adapters, genera, vettori, perplessita)
    indice.py  (IndiceIppocampale, BM25, assegna_online)
Nota: comune.py fa `import config as C`. Questa cartella viene PRIMA in sys.path, quindi comune.py legge il
config.py dell'esperimento 4 (che ha gli stessi nomi: LR, BATCH, PASSI, BATCH_GEN, ...).
"""
import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import config as C
import genera_dati

QUI = Path(__file__).resolve().parent
ESP3 = QUI.parent.parent / "e3_drawers"


# ====================================================== PUNTEGGI (senza GPU) ===
# date degli episodi: usano solo MESI_DATE (mesi che non sono mai una risposta), quindi si possono togliere senza danni
DATA_RE = re.compile(r"\b\d{1,2}\s+(?:" + "|".join(genera_dati.MESI_DATE) + r")\b", re.I)


def pulisci(risposta, modo):
    """Toglie il pensiero (<think>...</think>) e, salvo per le domande sulla data, le date ("il 14 luglio" != "14")."""
    r = re.sub(r"<think>.*?</think>", " ", risposta, flags=re.S)
    r = re.sub(r"^.*</think>", " ", r, flags=re.S)                 # pensiero troncato senza apertura
    return r if modo == "data" else DATA_RE.sub(" ", r)


def _pos(testo, chiave):
    m = re.search(r"(?<![a-z0-9])" + re.escape(chiave.lower()), testo.lower())
    return m.start() if m else None


def _prima(testo, alternative):
    pos = [p for p in (_pos(testo, k) for k in alternative) if p is not None]
    return min(pos) if pos else None


SI = re.compile(r"^[\s*\"'`]*s[iì]\b", re.I)
NO = re.compile(r"^[\s*\"'`]*no\b", re.I)
NON_SO = re.compile(r"\bnon\s+(?:la\s+|lo\s+|li\s+|mi\s+)?(?:conosco|so|ricordo|risulta|ho\s+mai)|\bnessun", re.I)


def punteggio(d, risposta):
    """1 = giusta, 0 = sbagliata. d = domanda di test da dati.json (campo 'modo')."""
    modo = d["modo"]
    r = pulisci(risposta, modo).strip()
    if modo == "ordine":
        pos = [_prima(r, alt) for alt in d["chiavi"]]
        return int(all(p is not None for p in pos) and pos == sorted(pos))
    if modo == "prima":
        g, s = _prima(r, d["giusta"]), _prima(r, d["sbagliata"])
        return int(g is not None and (s is None or g < s))
    if modo == "chiave":
        return int(_prima(r, d["chiavi"]) is not None)
    if modo == "si":
        return int(SI.match(r) is not None)
    if modo == "no":
        return int(NO.match(r) is not None)
    if modo == "non_so":
        return int(NON_SO.search(r) is not None)
    if modo == "numero":
        numeri = [int(x) for x in re.findall(r"\d+", r.replace(".", ""))]
        return int(bool(numeri) and numeri[-1] == d["valore"])
    if modo == "data":
        return int(_pos(r, d["data"]) is not None)
    if modo == "fonte":
        return int(_prima(r, d["chiavi"]) is not None and _prima(r, d["vietate"]) is None)
    raise ValueError(modo)


def errore_di_fonte(d, risposta):
    """1 = il modello ha preso un romanzo per un ricordo vissuto (o un personaggio per una persona reale)."""
    if d["tipo"] in ("fonte_trappola", "personaggio_no"):
        return int(SI.match(pulisci(risposta, d["modo"]).strip()) is not None)
    if d["tipo"] == "fonte_romanzo":
        return int(_pos(pulisci(risposta, d["modo"]), "vissut") is not None)
    return None


def lobo_a_regole(domanda):
    """Baseline economica di D2: il lobo dalla forma della domanda (nessun modello)."""
    q = domanda.lower()
    if re.search(r"procedura|passaggi|come si fa|metodo|mi conviene seguire", q):
        return "procedure"
    if re.search(r"\bchi e'|come si chiama|nome e cognome|citta' d'origine|originari|conosco davvero|che ruolo ha", q) \
            and not DATA_RE.search(q):
        return "persone"
    prima_persona = re.search(r"\b(ho|hai|mi|tua)\b", q) and "ho saputo che" not in q
    if prima_persona and (DATA_RE.search(q) or re.search(r"\bmai\b", q)) or q.startswith("pensa al"):
        return "autobiografico"
    return "semantico"


def fase_secco(dati):
    """Prova a secco del punteggio: le risposte ideali devono prendere 1, quelle vuote 0. E lobo a regole."""
    giuste = [punteggio(d, d["risposta_ideale"]) for d in dati["test"]]
    vuote = [punteggio(d, "") for d in dati["test"]]
    pensate = [punteggio(d, "<think>ci penso: 1 2 3</think>\n" + d["risposta_ideale"]) for d in dati["test"]]
    male = [d["id"] for d, g in zip(dati["test"], giuste) if g != 1]
    print(f"Risposte ideali giuste: {sum(giuste)}/{len(giuste)}; con pensiero davanti: {sum(pensate)}/{len(pensate)}; "
          f"risposte vuote giuste: {sum(vuote)}/{len(vuote)}")
    if male:
        print("  ideali con punteggio 0:", male[:20])
    per = defaultdict(lambda: [0, 0])
    for d in dati["test"]:
        if len(d["lobi"]) != 1:
            continue
        ok = lobo_a_regole(d["domanda"]) in d.get("lobi_accettati", d["lobi"])
        per[d["lobi"][0]][0] += ok
        per[d["lobi"][0]][1] += 1
    tot = sum(v[0] for v in per.values()), sum(v[1] for v in per.values())
    print(f"Lobo a regole (domande a un lobo): {tot[0]}/{tot[1]} = {tot[0] / tot[1]:.2f}  " +
          ", ".join(f"{k} {a}/{b}" for k, (a, b) in sorted(per.items())))
    return not male and sum(vuote) == 0


# ============================================================ PARTE GPU (bozza) ===
def importa_esp3():
    """comune.py e indice.py dall'esperimento 3 (stessa cartella padre)."""
    sys.path.append(str(ESP3))
    import comune
    import indice
    return comune, indice


def imposta_fase(fase):
    C.NOME_MODELLO = C.MODELLO_FASE[fase]
    C.LR, C.BATCH, C.BATCH_GEN = C.LR_FASE[fase], C.BATCH_FASE[fase], C.BATCH_GEN_FASE[fase]
    C.FASE = fase


def esempi_qa(esempi, pensa):
    """(domanda, risposta) per comune.sonno. Fase B: il pensiero entra nella risposta (formato Qwen3 thinking)."""
    out = []
    for x in esempi:
        if pensa:
            out.append((x["q"], f"<think>\n{x['pensiero'] or ''}\n</think>\n\n{x['a']}"))
        else:
            out.append((x["q"], x["a"]))
    return out


def passi_per(n_esempi):
    """Dose uguale PER ESEMPIO (non per adapter): EPOCHE passaggi su esempi + ripasso."""
    return max(10, math.ceil(C.EPOCHE * n_esempi / (1 - C.REPLAY_MANTENIMENTO) / C.BATCH))


def fase_sonni(tok, base, dati, comune, generici):
    """Allena gli adapter delle 3 divisioni a parita' di parametri (r32 totale) + monolite + rami interni."""
    pensa = C.FASE == "B"
    if pensa:   # TODO provare: con enable_thinking=True il prompt non contiene il <think></think> vuoto
        def prompt_pensa(tok_, domanda, contesto=None):
            msg = domanda if contesto is None else f"Dal tuo diario:\n{contesto}\n\nDomanda: {domanda}"
            return tok_.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=True)
        comune.prompt_chat = prompt_pensa          # comune.sonno usa il nome del modulo: basta sostituirlo
    stat = []

    def dormi(nome, esempi, rank):
        nonlocal base
        C.PASSI = passi_per(len(esempi))
        base, s = comune.sonno(tok, base, esempi_qa(esempi, pensa), nome, rank, generici)
        stat.append(s)

    dormi("mono", dati["sonno"], C.RANK_TOTALE)
    divisioni = ["lobi", "caso"] + (["argomento"] if C.FASE == "A" else [])
    for div in divisioni:
        rami = sorted({g[div] for g in dati["gruppi"].values()})
        for r in rami:
            items = {k for k, g in dati["gruppi"].items() if g[div] == r}
            dormi(r, [x for x in dati["sonno"] if x["item"] in items], C.RANK_RAMO)
    # TODO rami interni ai lobi (LOBI-rami): vettori dei record -> indice.assegna_online(V, ordine, C.SOGLIA_SCHEMA)
    #      per lobo; rank = max(C.RANK_MIN_RAMO_INTERNO, C.RANK_RAMO // k); elementi rimasti nel vivaio -> ramo del lobo.
    comune.salva_json("sonni.json", stat)
    return base


def records_per_indice(dati):
    """Il buffer per indice.IndiceIppocampale (che vuole 'racconto' e 'data')."""
    return [dict(id=k, racconto=r["testo"], data=r["data"] or "", lobo=r["lobo"], collegamenti=r["collegamenti"])
            for k, r in dati["indice"].items()]


def piani(dati, model, indice_ipp, recs):
    """Condizioni. Ogni piano(d) -> lista di passi; un passo = (adapter|None, contesto|None).
    Due passi in sequenza = 'seq': il primo ricorda, il secondo risponde con quel ricordo nel prompt."""
    per_id = {r["id"]: i for i, r in enumerate(recs)}
    lobo = lambda k: dati["indice"][k]["lobo"]
    ramo_lobo = lambda l: f"lobo_{l}"
    oracolo_div = lambda div: (lambda d: [[(dati["gruppi"][d["items"][0]][div], None)]] if d["items"] else [[(None, None)]])

    def instrada(d):
        with model.disable_adapter():
            r = indice_ipp.instrada(d["domanda"])
            top = recs[r["top_episodio"]]
            cerca = {recs[i]["id"]: s for i, s, _ in indice_ipp.cerca(d["domanda"])}
        collegati = [c for c in top["collegamenti"] if lobo(c) != top["lobo"]]
        secondo = max(collegati, key=lambda c: cerca.get(c, 0), default=None)   # l'hub propone, la somiglianza sceglie
        return top, secondo, r

    def lobi_indice(d):
        top, _, r = instrada(d)
        return [[(ramo_lobo(r["ramo"]), None)]]

    def hub_cat(d):
        top, sec, _ = instrada(d)
        if sec is None:
            return [[(ramo_lobo(top["lobo"]), None)]]
        a, b = sorted([ramo_lobo(top["lobo"]), ramo_lobo(lobo(sec))])
        return [[(f"cat_{a}_{b}", None)]]

    def domanda_interna(rec):
        # TODO: l'hub costruisce la domanda di richiamo dai METADATI del record (data, nome), non dal contenuto
        if rec["lobo"] == "autobiografico":
            return f"Cosa hai fatto il {rec['data']}?"
        return "Cosa sai di questo: " + rec["racconto"].split(".")[0][:60] + "?"

    def seq(d, ad1=None, ad2=None):
        top, sec, _ = instrada(d)
        a1 = ad1 or ramo_lobo(top["lobo"])
        a2 = ad2 or (ramo_lobo(lobo(sec)) if sec else a1)
        return [[(a1, None, domanda_interna(top)), (a2, "<<RICORDO>>")]]

    return {
        "L0": lambda d: [[(None, None)]],
        "L0-testo": lambda d: [[(None, "\n".join(dati["indice"][k]["testo"] for k in d["items"]) or None)]],
        "RAG-indice": lambda d: [[(None, "\n".join(recs[i]["racconto"] for i, _, _ in indice_ipp.cerca(d["domanda"])[:3]))]],
        "MONO": lambda d: [[("mono", None)]],
        "MISTI-caso": oracolo_div("caso"),
        "MISTI-argomento": oracolo_div("argomento"),
        "LOBI-oracolo": lambda d: [[(ramo_lobo(d["lobi"][0]), None)]],
        "LOBI-indice": lobi_indice,
        "LOBI-hub-cat": hub_cat,
        "LOBI-hub-seq": seq,
        "MONO-seq": lambda d: seq(d, "mono", "mono"),
    }


def fase_valuta(tok, base, dati, comune, indice):
    """TODO completare: generazione a batch per adapter (come valuta.prova dell'esp. 3), spareggio a entropia,
    sequenza a due passi (sostituire <<RICORDO>> con la risposta del primo passo), punteggi, errori di fonte,
    instradamento (lobo e ramo giusti), perplessita' per adapter, VRAM."""
    recs = records_per_indice(dati)
    indice_ipp = indice.IndiceIppocampale(tok, base, recs, lambda r: r["lobo"])       # sul modello base
    nomi = ["mono"] + sorted({g[div] for g in dati["gruppi"].values() for div in ("lobi", "caso", "argomento")})
    nomi = [n for n in nomi if comune.percorso_adapter(n).exists()]
    model = comune.carica_adapters(base, nomi)
    lobi = [f"lobo_{l}" for l in C.LOBI]
    for i, a in enumerate(lobi):                    # le 6 coppie di lobi accese insieme (cat = somma esatta dei delta)
        for b in lobi[i + 1:]:
            model.add_weighted_adapter([a, b], [1.0, 1.0], f"cat_{a}_{b}", combination_type="cat")
    P = piani(dati, model, indice_ipp, recs)
    raise NotImplementedError("bozza: completare la generazione delle prove (vedi docstring)")


def fase_prova(dati, comune):
    """Pre-volo (pochi minuti): 2 sonni da 5 passi, base intatta dopo unload, carica, cat, seq, VRAM."""
    # TODO come esperimento3.fase_prova: C.PASSI = 5; due lobi; perplessita' prima/dopo uguale;
    #      add_weighted_adapter cat; una domanda a due lobi in sequenza; torch.cuda.max_memory_allocated().
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", default="secco", choices=["dati", "secco", "prova", "sonni", "valuta", "riepilogo", "tutto"])
    ap.add_argument("--modello", default="A", choices=["A", "B"], help="A = 0.6B senza thinking, B = 1.7B con thinking")
    ap.add_argument("--episodi", type=int, default=C.EPISODI_PER_AMBITO)
    ap.add_argument("--seme", type=int, default=C.SEME)
    ap.add_argument("--dati", default=str(QUI / "dati.json"), help="per le fasi senza GPU")
    a = ap.parse_args()
    C.SEME = a.seme
    imposta_fase(a.modello)
    if a.fase in ("dati", "secco"):
        dati = genera_dati.genera(a.episodi, a.seme)
        problemi = genera_dati.controlla_fughe(dati)
        Path(a.dati).write_text(json.dumps(dati, ensure_ascii=False, indent=1), encoding="utf-8")
        print("\n".join(genera_dati.statistiche(dati)))
        print("Fughe:", problemi or "nessuna")
        if a.fase == "secco":
            ok = fase_secco(dati)
            print("Prova a secco:", "OK" if ok and not problemi else "PROBLEMI")
        return
    # ---- da qui serve la GPU (PC locale) ----
    C.DIR_RISULTATI = C.DIR_ESP / f"risultati_{a.modello}_e{a.episodi}_s{a.seme}"
    C.DIR_ADAPTER = C.DIR_ESP / f"adapter_{a.modello}_e{a.episodi}_s{a.seme}"
    comune, indice = importa_esp3()
    t0 = time.time()
    comune.log(f"=== Esperimento 4 (BOZZA), fase {a.fase}, modello {C.NOME_MODELLO}, seme {a.seme} ===")
    dati = genera_dati.genera(a.episodi, a.seme)
    assert not genera_dati.controlla_fughe(dati), "fughe nei dati"
    comune.salva_json("dati.json", dati)
    if a.fase == "prova":
        return fase_prova(dati, comune)
    tok, base = comune.carica_base()
    generici = []   # TODO: come esperimento3.fase_generici (risposte del modello base a domande generiche)
    if a.fase in ("sonni", "tutto"):
        base = fase_sonni(tok, base, dati, comune, generici)
    if a.fase in ("valuta", "tutto"):
        fase_valuta(tok, base, dati, comune, indice)
    comune.log(f"=== Fine, {(time.time() - t0) / 60:.1f} minuti ===")


if __name__ == "__main__":
    main()
