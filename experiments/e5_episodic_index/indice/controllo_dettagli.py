# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Controllo dei dettagli (opzione A della revisione di progetto "non è successo", 30/11/2026).

Come CA1: confronta i dettagli della domanda con il ricordo richiamato dal cassetto. Nessun addestramento.
Termini della domanda = regola fissa DI.parole (parole di almeno 5 lettere, senza parole vuote).
Copertura di un termine = 1 se compare nel ricordo (prime 5 lettere uguali), altrimenti la somiglianza massima
(Qwen3-Embedding) con le parole del ricordo. Punteggio = MINIMO sui termini (controllo: media).
Controllo B ("scaffale"): stessa porta sul testo salvato dell'episodio del cassetto, non sul ricordo generato.
Positivi: domande vere col cassetto giusto (oracolo). Negativi: eventi mai accaduti (cassetto scelto dall'indice) e
domande vere con un cassetto sbagliato. Soglia scelta sulla meta' pari, valutata sulla meta' dispari.
"""
import json
import sys
from pathlib import Path

import torch

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent))
sys.path.insert(0, str(QUI))
import importanza as IM                      # noqa: E402
from importanza import C, CP, DI, log        # noqa: E402
import indice_senza_data as ISD              # noqa: E402

SERIE = [(9, 1, "prova_g9_EPV.json", "prova_g9_EPV.json"), (9, 2, "prova_g9_s2.json", "prova_g9_s2_mai.json"),
         (8, 1, "prova_g8_s1.json", "prova_g8_s1_mai.json"), (10, 1, "prova_g10_s1.json", "prova_g10_s1_mai.json")]


def auc(p, n):
    return sum((a > b) + 0.5 * (a == b) for a in p for b in n) / max(1, len(p) * len(n))


def main():
    CP.imposta_log("controllo_dettagli", C.DIR_LOG)
    G = IM.carica_diario()
    testo_ep = {e["id"]: e["testo"] for g in G for e in G[g]["episodi"]}
    voci = []
    for g, s, f1, f2 in SERIE:
        righe = json.loads((QUI / f1).read_text(encoding="utf-8"))
        if f2 != f1 and (QUI / f2).exists():
            righe += json.loads((QUI / f2).read_text(encoding="utf-8"))
        for r in righe:
            if r["tipo"] in ("oracolo", "mai", "sbagliato"):
                voci.append({"serie": f"g{g}s{s}", "tipo": r["tipo"], "q": r["q"], "cassetto": r["cassetto"],
                             "ricordo": CP.separa_pensiero(r["testo"])[0] + " " + CP.separa_pensiero(r["testo"])[1]})
    emb = ISD.embedder()
    cache = {}

    def vett(parole):
        nuove = [w for w in parole if w not in cache]
        for i in range(0, len(nuove), 256):
            for w, v in zip(nuove[i:i + 256], emb(nuove[i:i + 256])):
                cache[w] = v
        return torch.stack([cache[w] for w in parole]) if parole else None

    def copertura(termini, testo):
        pw = sorted(DI.parole(testo))
        if not termini:
            return 1.0, 1.0
        if not pw:
            return 0.0, 0.0
        W = vett(pw)
        cov = []
        for t in termini:
            if any(w[:5] == t[:5] for w in pw):
                cov.append(1.0)
            else:
                cov.append(float((W @ vett([t])[0]).max()))
        return min(cov), sum(cov) / len(cov)

    for v in voci:
        termini = sorted(DI.parole(v["q"]))
        v["termini"] = termini
        v["A_min"], v["A_media"] = copertura(termini, v["ricordo"])
        v["B_min"], v["B_media"] = copertura(termini, testo_ep[v["cassetto"]])
    ris = {"n": {t: sum(v["tipo"] == t for v in voci) for t in ("oracolo", "mai", "sbagliato")}}
    log(f"voci: {ris['n']}")
    for chiave in ("A_min", "A_media", "B_min", "B_media"):
        pos = [v[chiave] for v in voci if v["tipo"] == "oracolo"]
        r = {"auc_mai": auc(pos, [v[chiave] for v in voci if v["tipo"] == "mai"]),
             "auc_sbagliato": auc(pos, [v[chiave] for v in voci if v["tipo"] == "sbagliato"])}
        tar = [v for i, v in enumerate(voci) if i % 2 == 0]
        tes = [v for i, v in enumerate(voci) if i % 2 == 1]
        cand = sorted({v[chiave] for v in tar})
        soglia = max(cand, key=lambda t: sum((v[chiave] >= t) == (v["tipo"] == "oracolo") for v in tar))
        r["soglia"] = soglia
        for t in ("oracolo", "mai", "sbagliato"):
            x = [v for v in tes if v["tipo"] == t]
            r[f"test_{t}_accettate"] = f"{sum(v[chiave] >= soglia for v in x)}/{len(x)}"
        ris[chiave] = r
        log(f"{chiave}: AUC vere/mai {r['auc_mai']:.2f}, vere/sbagliato {r['auc_sbagliato']:.2f}, soglia {soglia:.3f} -> "
            f"meta' di prova: vere accettate {r['test_oracolo_accettate']}, mai accettate {r['test_mai_accettate']}, "
            f"sbagliato accettate {r['test_sbagliato_accettate']}")
    ris["voci"] = [{k: v[k] for k in ("serie", "tipo", "q", "cassetto", "termini", "A_min", "A_media", "B_min", "B_media")}
                   for v in voci]
    (QUI / "risultati_controllo_dettagli.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
