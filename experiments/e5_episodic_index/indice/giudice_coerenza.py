# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Giudizio "il ricordo risponde a QUESTA domanda?" (secondo revisione di progetto, ESITO_bis, 30/11/2026). Nessun addestramento.

Dati: le risposte gia' generate (controllo_dettagli.py li raccoglie): vere col cassetto giusto, eventi mai accaduti col
cassetto scelto dall'indice. Ricordo = pensiero + risposta del cassetto (primi 1500 caratteri).
1. affermazioni (1.7B, deterministico, vede SOLO la domanda): A = la domanda come affermazione;
   A0 = la stessa senza il complemento piu' specifico (regola fissa nel prompt: tieni soggetto e verbo, togli l'oggetto).
2. NLI mDeBERTa-xnli: s = p(implica | ricordo, A) - p(implica | ricordo, A0); nudo = p(implica | ricordo, A).
3. Giudice 1.7B: L = logit("Sì") - logit("No") alla domanda "il ricordo conferma l'affermazione?"; s = L(A) - L(A0).
Controlli: solo domanda (premessa vuota: deve venire ~0,5), ricordo scambiato (vere con il ricordo di un altro
episodio dello stesso giorno: deve separarsi bene), vere col fatto ricordato (fatti_ricordati > 0, proxy automatico).
Soglia scelta sugli episodi pari, verificata sui dispari.
"""
import json
import random
import sys
from pathlib import Path

import torch

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent))
sys.path.insert(0, str(QUI))
import importanza as IM                      # noqa: E402
from importanza import C, CP, log            # noqa: E402
from controllo_dettagli import SERIE, auc    # noqa: E402

NLI = Path(r"models/mDeBERTa-v3-base-mnli-xnli")
PROMPT_A = ("Trasforma la domanda in due affermazioni, senza aggiungere nulla.\n"
            "A: la domanda detta come un fatto accaduto.\n"
            "A0: la stessa frase togliendo l'oggetto o il complemento piu' specifico (tieni soggetto e verbo).\n"
            "Esempio. Domanda: Cosa ha detto Luca sul viaggio in Spagna di Anna?\n"
            "A: Luca ha parlato del viaggio in Spagna di Anna.\nA0: Luca ha parlato di Anna.\n"
            "Domanda: {q}\n")
PROMPT_G = ("Ricordo:\n{r}\n\nAffermazione: {a}\n\nIl ricordo conferma l'affermazione? Rispondi solo Sì o No.")


def raccogli():
    voci = []
    for g, s, f1, f2 in SERIE:
        righe = json.loads((QUI / f1).read_text(encoding="utf-8"))
        if f2 != f1 and (QUI / f2).exists():
            righe += json.loads((QUI / f2).read_text(encoding="utf-8"))
        for r in righe:
            if r["tipo"] in ("oracolo", "mai"):
                p, a = CP.separa_pensiero(r["testo"])
                voci.append({"serie": f"g{g}s{s}", "g": g, "tipo": r["tipo"], "q": r["q"], "cassetto": r["cassetto"],
                             "fatto": r.get("fatti_ricordati", 0) > 0, "ricordo": (p + " " + a).strip()[:1500]})
    rng = random.Random(3)
    for v in [x for x in voci if x["tipo"] == "oracolo"]:          # controllo: ricordo di un altro episodio
        altri = [x for x in voci if x["serie"] == v["serie"] and x["tipo"] == "oracolo" and x["cassetto"] != v["cassetto"]]
        voci.append({**v, "tipo": "scambiato", "ricordo": rng.choice(altri)["ricordo"]})
    return voci


def affermazioni(tok, model, domande):
    ps = [CP.prompt_chat(tok, PROMPT_A.format(q=q), pensiero=False) for q in domande]
    out = CP.genera(tok, model, ps, max_nuovi=80, batch=16, campiona=False, pensiero=False, seme=1)
    ris = {}
    for q, o in zip(domande, out):
        t = CP.separa_pensiero(o["testo"])[1]
        a = next((x.split(":", 1)[1].strip() for x in t.splitlines() if x.strip().startswith("A:")), q)
        a0 = next((x.split(":", 1)[1].strip() for x in t.splitlines() if x.strip().startswith("A0:")), a)
        ris[q] = (a, a0)
    return ris


@torch.no_grad()
def giudice(tok, model, coppie):
    si = tok.encode("Sì", add_special_tokens=False)[0]
    no = tok.encode("No", add_special_tokens=False)[0]
    tok.padding_side = "left"
    out = []
    for i in range(0, len(coppie), 8):
        ps = [CP.prompt_chat(tok, PROMPT_G.format(r=r or "(nessun ricordo)", a=a), pensiero=False) for r, a in coppie[i:i + 8]]
        x = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        lo = model(**x).logits[:, -1].float()
        out += (lo[:, si] - lo[:, no]).tolist()
    return out


@torch.no_grad()
def nli(coppie):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    t = AutoTokenizer.from_pretrained(NLI)
    m = AutoModelForSequenceClassification.from_pretrained(NLI).eval().to(CP.DEV)
    i_imp = {v.lower(): k for k, v in m.config.id2label.items()}["entailment"]
    out = []
    for i in range(0, len(coppie), 16):
        b = coppie[i:i + 16]
        x = t([r or "." for r, _ in b], [a for _, a in b], truncation="only_first", max_length=512, padding=True,
              return_tensors="pt").to(CP.DEV)
        out += m(**x).logits.float().softmax(-1)[:, i_imp].tolist()
    del m
    IM.libera_gpu()
    return out


def valuta(voci, chiave):
    def sc(t, solo_fatto=False):
        return [v[chiave] for v in voci if v["tipo"] == t and (v["fatto"] or not solo_fatto)]
    r = {"vere_mai": auc(sc("oracolo"), sc("mai")), "vere_col_fatto_mai": auc(sc("oracolo", True), sc("mai")),
         "vere_scambiato": auc(sc("oracolo"), sc("scambiato"))}
    tar = [v for v in voci if v["tipo"] in ("oracolo", "mai") and sum(map(ord, v["cassetto"])) % 2 == 0]
    tes = [v for v in voci if v["tipo"] in ("oracolo", "mai") and sum(map(ord, v["cassetto"])) % 2 == 1]
    cand = sorted({v[chiave] for v in tar})
    soglia = max(cand, key=lambda s: sum((v[chiave] >= s) == (v["tipo"] == "oracolo") for v in tar))
    for t in ("oracolo", "mai"):
        x = [v for v in tes if v["tipo"] == t]
        r[f"prova_{t}_accettate"] = f"{sum(v[chiave] >= soglia for v in x)}/{len(x)}"
    return r


def main():
    CP.imposta_log("giudice_coerenza", C.DIR_LOG)
    voci = raccogli()
    log(f"voci: { {t: sum(v['tipo'] == t for v in voci) for t in ('oracolo', 'mai', 'scambiato')} }, "
        f"vere col fatto {sum(v['fatto'] for v in voci if v['tipo'] == 'oracolo')}")
    tok, m17 = CP.carica_base(C.CARTELLA_MODELLI, "Qwen3-1.7B")
    fm = QUI / "affermazioni_mano.json"           # l'1.7B non segue il formato A/A0 (ricopia la domanda): a mano
    aff = json.loads(fm.read_text(encoding="utf-8")) if fm.exists() else affermazioni(tok, m17, sorted({v["q"] for v in voci}))
    mancanti = [v["q"] for v in voci if v["q"] not in aff]
    assert not mancanti, mancanti[:3]
    for q in list(aff)[:10]:
        log(f"A/A0: {q} -> {aff[q][0]} | {aff[q][1]}")
    for v in voci:
        v["A"], v["A0"] = aff[v["q"]]
    # 1) NLI
    p_a = nli([(v["ricordo"], v["A"]) for v in voci])
    p_a0 = nli([(v["ricordo"], v["A0"]) for v in voci])
    p_q = nli([("", v["A"]) for v in voci])
    for v, a, a0, q in zip(voci, p_a, p_a0, p_q):
        v["nli_nudo"], v["nli_contrasto"], v["nli_solo_domanda"] = a, a - a0, q
    # 2) giudice 1.7B
    l_a = giudice(tok, m17, [(v["ricordo"], v["A"]) for v in voci])
    l_a0 = giudice(tok, m17, [(v["ricordo"], v["A0"]) for v in voci])
    l_q = giudice(tok, m17, [("", v["A"]) for v in voci])
    for v, a, a0, q in zip(voci, l_a, l_a0, l_q):
        v["gd_nudo"], v["gd_contrasto"], v["gd_solo_domanda"] = a, a - a0, q
    ris = {}
    for k in ("nli_nudo", "nli_contrasto", "nli_solo_domanda", "gd_nudo", "gd_contrasto", "gd_solo_domanda"):
        ris[k] = valuta(voci, k)
        r = ris[k]
        log(f"{k:17s} AUC vere/mai {r['vere_mai']:.2f} (col fatto {r['vere_col_fatto_mai']:.2f}), "
            f"vere/scambiato {r['vere_scambiato']:.2f}; prova: vere accettate {r['prova_oracolo_accettate']}, "
            f"mai accettate {r['prova_mai_accettate']}")
    for k in ("gd_nudo", "nli_nudo"):
        for t in ("oracolo", "mai"):
            x = sorted(v[k] for v in voci if v["tipo"] == t)
            log(f"distribuzione {k} {t}: min {x[0]:.2f} mediana {x[len(x) // 2]:.2f} max {x[-1]:.2f}")
    ris["voci"] = [{k: v[k] for k in v if k != "ricordo"} for v in voci]
    (QUI / "risultati_giudice_coerenza.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
