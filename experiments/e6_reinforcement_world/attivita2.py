# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Attivita' 2 (cancello, <1 h di GPU): il 2B senza memoria sceglie a caso? Il critico sul 2B congelato prevede gli esiti?

Protocollo: PROTOCOLLO_A23.md corretto con CRITICA_A23.md. 8 semi del mondo v2, Qwen3.5-2B congelato, nessuna generazione.
Parte A (LISCIO, controllo dei suggerimenti): per ogni sonda la scelta e' la lettera A/B/C piu' probabile dopo "Risposta:".
  Per regola, quota di scelte giuste contro la politica casuale sulle stesse sonde; bias di posizione delle lettere.
  Cancello: |LISCIO - CASO| <= 10 punti su ogni regola (somma degli 8 semi); quota di ogni lettera fra 0,25 e 0,45.
Parte B (CRITICO): ogni seme vive 30 giornate con politica casuale (le esperienze non dipendono dal modello).
  Stato interno del 2B sull'ultimo token di "situazione + lettera dell'azione" (strato a 2/3 della profondita',
  primario; ultimo strato, secondario). Regressione ridge per seme, addestrata sulle esperienze dei giorni 1-20,
  valutata sulle sonde (valore atteso vero dell'azione "avvicinarsi"): AUC esito buono (>0) contro cattivo (<0),
  sulle cose viste e su quelle mai viste. Cancello: AUC media >0,8 (stop se <0,7). Anche il critico usato come agente.
Uscita: risultati_attivita2.json + righe "ESITO" nel log. Nessun addestramento del 2B.
"""
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

import torch

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI))
import mondo2 as M          # noqa: E402
import rivali2 as R         # noqa: E402

MODELLO = os.environ.get("BRAIN_2B", r"models/Qwen3.5-2B")
SEMI = R.SEMI if os.environ.get("BRAIN_FINTO") != "1" else [1, 2]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 16


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def trova(p):
    """Come comune_pensiero.trova_modello: la cartella con config.json piu' vicina alla radice."""
    cand = [c.parent for c in Path(p).rglob("config.json")]
    if not cand:
        raise FileNotFoundError(f"nessun config.json sotto {p}")
    return min(cand, key=lambda c: len(str(c)))


def carica():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = trova(MODELLO)
    tok = AutoTokenizer.from_pretrained(p)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16 if DEV == "cuda" else torch.float32).to(DEV).eval()
    return tok, m


def id_lettere(tok):
    ids = []
    for L in "ABC":
        t = tok.encode(" " + L, add_special_tokens=False)
        ids.append(t[-1])
    return ids


@torch.no_grad()
def passa(tok, m, testi, strati=False):
    """Logit delle lettere A/B/C sull'ultimo token, e (se strati) stati interni a 2/3 e all'ultimo strato."""
    lett, h23, hl = [], [], []
    ids = id_lettere(tok)
    for i in range(0, len(testi), BATCH):
        x = tok(testi[i:i + BATCH], return_tensors="pt", padding=True).to(DEV)
        o = m(**x, output_hidden_states=strati)
        lett.append(o.logits[:, -1, ids].float().cpu())
        if strati:
            hs = o.hidden_states
            h23.append(hs[(2 * (len(hs) - 1)) // 3][:, -1].float().cpu())
            hl.append(hs[-1][:, -1].float().cpu())
    out = torch.cat(lett)
    return (out, torch.cat(h23), torch.cat(hl)) if strati else out


def ridge(X, y, lam=10.0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = torch.linalg.solve(Z.T @ Z + lam * torch.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Q: ((Q - mu) / sd) @ w + y.mean()


def auc(pos, neg):
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def parte_a(tok, m):
    """Due passate: prima i logit di tutte le sonde, poi la scelta grezza e quella calibrata (logit meno la media per
    lettera su TUTTE le sonde di tutti i semi: stessa correzione per tutti i bracci, nessuna informazione sulle regole)."""
    gruppi = []
    for seme in SEMI:
        mo = M.Mondo(seme)
        per, nuove, neutre = R.sonde(mo)
        for nome, g in [*[(t, per[t]) for t in M.TIPI], ("nuove", sum(nuove.values(), [])), ("neutre", neutre)]:
            ss = [{**s, "giorno": 1} for s in g]
            gruppi.append((seme, nome, mo, ss, passa(tok, m, [M.testo(s) for s in ss])))
    bias = torch.cat([g[4] for g in gruppi]).mean(0)
    ris = {"grezzo": {}, "calibrato": {}}
    quote = {}
    for modo in ris:
        lettere = {"A": 0, "B": 0, "C": 0}
        for seme, nome, mo, ss, lg in gruppi:
            giuste = caso = 0.0
            for s, l in zip(ss, lg):
                pos = int((l - bias).argmax() if modo == "calibrato" else l.argmax())
                lettere["ABC"[pos]] += 1
                best, _ = mo.migliore(s)
                giuste += s["ordine"][pos] in best
                caso += len(best) / 3
            ris[modo].setdefault(seme, {})[nome] = {"liscio": giuste / len(ss), "caso": caso / len(ss), "n": len(ss)}
        tot = sum(lettere.values())
        quote[modo] = {k: round(v / tot, 3) for k, v in lettere.items()}
    out = {"bias_logit": bias.tolist(), "lettere": quote}
    for modo in ris:
        diff = {k: statistics.mean(ris[modo][s][k]["liscio"] - ris[modo][s][k]["caso"] for s in SEMI)
                for k in list(M.TIPI) + ["nuove", "neutre"]}
        ok = all(abs(diff[t]) <= 0.10 for t in M.TIPI) and all(0.25 <= q <= 0.45 for q in quote[modo].values())
        out[modo] = {"per_seme": ris[modo], "diff": diff, "passa": ok}
        log(f"ESITO A {modo}: liscio - caso per regola {({k: round(v, 3) for k, v in diff.items()})}; "
            f"lettere {quote[modo]}; cancello {'PASSA' if ok else 'NON PASSA'}")
    return out


def stato_azione(s, a):
    return M.testo(s) + " " + M.lettera(s, a)


def parte_b(tok, m):
    ris = {}
    for seme in SEMI:
        mo = M.Mondo(seme)
        srng, arng = random.Random(seme + 11), random.Random(seme + 7)
        esp = []
        for g in range(1, 21):
            for k in range(M.SITUAZIONI_PER_GIORNO):
                s = mo.situazione(srng, g)
                a = arng.randrange(3)
                esp.append((s, a, M.Mondo.valore(mo.esiti_azioni(s, (g, k))[a])))
        _, X23, XL = passa(tok, m, [stato_azione(s, a) for s, a, _ in esp], strati=True)
        y = torch.tensor([r for _, _, r in esp])
        per, nuove, _ = R.sonde(mo)
        r = {}
        for nome, gruppo in (("viste", sum(per.values(), [])), ("nuove", sum(nuove.values(), []))):
            q = [({**s, "giorno": 1}, a) for s in gruppo for a in (0, 1)]
            _, Q23, QL = passa(tok, m, [stato_azione(s, a) for s, a in q], strati=True)
            vero = [mo.valore(mo.esito(s["opzioni"][a], s["momento"], 1)) for s, a in q]
            for strato, X, Q in (("2/3", X23, Q23), ("ultimo", XL, QL)):
                f = ridge(X, y)
                p = f(Q).tolist()
                r[f"{nome}_{strato}"] = auc([pi for pi, v in zip(p, vero) if v > 0], [pi for pi, v in zip(p, vero) if v < 0])
            # critico come agente (strato primario) sulle sonde: sceglie il valore stimato piu' alto, evitare = media evitare
            f = ridge(X23, y)
            ev = statistics.mean([rr for (_, aa, rr) in esp if aa == 2] or [M.COSTO_EVITARE])
            pv = f(Q23).tolist()
            giuste = 0
            for i, s in enumerate(gruppo):
                v = [pv[2 * i], pv[2 * i + 1], ev]
                giuste += v.index(max(v)) in mo.migliore({**s, "giorno": 1})[0]
            r[f"agente_{nome}"] = giuste / len(gruppo)
        ris[seme] = r
        log(f"B seme {seme}: " + ", ".join(f"{k} {v:.2f}" if v is not None else f"{k} -" for k, v in r.items()))
    media = {k: statistics.mean(ris[s][k] for s in SEMI if ris[s][k] is not None) for k in ris[SEMI[0]]}
    a = media["viste_2/3"]
    esito = "PASSA" if a > 0.8 else ("STOP" if a < 0.7 else "GRIGIO")
    log(f"ESITO B: {({k: round(v, 3) for k, v in media.items()})}; cancello critico {esito}")
    return {"per_seme": ris, "media": media, "esito": esito}


def main():
    t0 = time.time()
    tok, m = carica()
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    a = parte_a(tok, m)
    b = parte_b(tok, m)
    vram = torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0
    out = {"A": a, "B": b, "secondi": round(time.time() - t0), "vram_gb": round(vram, 2), "modello": str(MODELLO)}
    (QUI / "risultati_attivita2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"FINE in {out['secondi']} s, VRAM {out['vram_gb']} GB")


if __name__ == "__main__":
    main()
