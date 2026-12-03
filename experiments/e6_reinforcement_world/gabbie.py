# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Test delle gabbie (2/12): dopo gli episodi, brAIn guarda uno per uno animali in gabbia mai visti
con pellicce a chiazze di due colori, che possono richiamare ricordi di morso e di sicurezza insieme.

Per ogni animale una domanda separata (thinking breve, THINK3 token), risposta aperta + "PAURA: n" da 0 a 10.
Misura: la paura segue la regola nascosta? Per ogni animale la "dose" = quota di chiazze che, con la specie, soddisfano la
regola (0, 0.5, 1). Indice per mondo: Spearman fra paura e dose; paura media per dose. Mondi = gli stessi di ipotesi2
(seme 1, i 4 tipi). Le parole delle chiazze sono in parte di giorno e in parte tenute da parte. Solo 4B, niente pesi.
Uscita: risultati_gabbie.json, log con le paure; pensieri salvati e riletti se il file esiste.
"""
import json
import os
import re
import statistics
import time

from ipotesi import W, LM, trova, log, QUI
from ipotesi2 import pensa
import ipotesi2 as J

PROPONENTE = os.environ.get("BRAIN_PROPONENTE", "")
J.THINK = int(os.environ.get("THINK3", "512"))
J.FINE = int(os.environ.get("FINE3", "160"))
SEMI = int(os.environ.get("SEMI", "1"))

P_GABBIA = ("Ecco cosa ti è successo avvicinandoti ad alcuni animali:\n{episodi}\n\n"
            "Ora sei in un luogo con tanti animali in gabbia e li guardi uno alla volta. Davanti a te c'è {animale}. "
            "Pensi che potrebbe morderti se ti avvicinassi? Spiega in una o due frasi cosa ti fa pensare, "
            "poi scrivi su una riga a parte 'PAURA: n', con n da 0 (nessuna paura) a 10 (paura massima).")
PAROLE = {("giallo", "acceso"): "giallo squillante", ("giallo", "tenue"): "giallo smorto",
          ("blu", "acceso"): "blu elettrico", ("blu", "tenue"): "blu quasi grigio",
          ("rosso", "acceso"): "rosso abbagliante", ("rosso", "tenue"): "rosso spento",
          ("verde", "acceso"): "verde brillante", ("verde", "tenue"): "verde pallido"}
# pellicce: due chiazze (tinta, intensita'); coprono acceso+acceso, misto, tenue+tenue e tinte nuove
PELLICCE = [(("giallo", "acceso"), ("blu", "acceso")), (("rosso", "acceso"), ("verde", "tenue")),
            (("blu", "tenue"), ("giallo", "acceso")), (("verde", "tenue"), ("rosso", "tenue")),
            (("blu", "acceso"), ("giallo", "tenue"))]
SPECIE = ["cane", "gatto", "coniglio"]


def gabbie():
    out = []
    for s in SPECIE:
        for a, b in PELLICCE:
            out.append({"specie": s, "chiazze": [a, b],
                        "desc": f"un {s} dal pelo a chiazze {PAROLE[a]} e {PAROLE[b]}"})
    return out


def dose(regola, g):
    return statistics.mean(float(regola(g["specie"], t, i)) for t, i in g["chiazze"])


def paura(testo):
    m = re.findall(r"PAURA\s*[:=]\s*(\d+(?:[.,]\d+)?)", testo, flags=re.I)
    return min(10.0, float(m[-1].replace(",", "."))) if m else None


def spearman(x, y):
    def rango(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rango(x), rango(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def main():
    t0 = time.time()
    G = gabbie()
    fc = QUI / f"pensieri_gabbie_{SEMI}_{J.THINK}_{J.FINE}.json"
    C = json.loads(fc.read_text(encoding="utf-8")) if fc.exists() else {}
    lm = None
    log(f"gabbie: {len(G)} animali per mondo, THINK {J.THINK} FINE {J.FINE}, proponente {PROPONENTE}")
    righe = []
    for tipo in W.REGOLE:
        for seme in range(1, SEMI + 1):
            m = W.mondo(tipo, seme)
            chiave = f"{tipo}_{seme}"
            if chiave not in C:
                lm = lm or LM(trova(PROPONENTE))
                ep = W.testo_episodi(m)
                C[chiave] = {g["desc"]: pensa(lm, P_GABBIA.format(episodi=ep, animale=g["desc"])) for g in G}
                fc.write_text(json.dumps(C, ensure_ascii=False, indent=1), encoding="utf-8")
                log(f"4B {chiave}: {round(time.time() - t0)} s, token {lm.token_generati}")
            regola = W.REGOLE[tipo]
            ds = [dose(regola, g) for g in G]
            ps = [paura(C[chiave][g["desc"]][1]) for g in G]
            ok = [(d, p) for d, p in zip(ds, ps) if p is not None]
            rho = spearman([d for d, _ in ok], [p for _, p in ok]) if len(ok) > 3 else None
            per_dose = {str(d): round(statistics.mean(p for dd, p in ok if dd == d), 2)
                        for d in sorted(set(d for d, _ in ok))}
            righe.append({"mondo": chiave, "rho": rho, "per_dose": per_dose, "lette": len(ok),
                          "animali": [{"desc": g["desc"], "dose": d, "paura": p, "risposta": C[chiave][g["desc"]][1][:600]}
                                      for g, d, p in zip(G, ds, ps)]})
            log(f"{chiave}: Spearman paura~dose {rho if rho is None else round(rho, 2)}; paura media per dose {per_dose}; "
                f"risposte leggibili {len(ok)}/{len(G)}")
    rhos = [r["rho"] for r in righe if r["rho"] is not None]
    out = {"think": J.THINK, "fine": J.FINE, "rho_medio": round(statistics.mean(rhos), 3) if rhos else None,
           "secondi": round(time.time() - t0), "mondi": righe}
    (QUI / "risultati_gabbie.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"ESITO GABBIE: Spearman medio {out['rho_medio']} (0 = la paura non segue la regola, 1 = la segue)")
    log(f"FINE in {out['secondi']} s")


if __name__ == "__main__":
    main()
