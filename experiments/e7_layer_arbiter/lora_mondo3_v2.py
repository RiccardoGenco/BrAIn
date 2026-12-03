# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Ricordo nei pesi v2: corretto secondo la critica del 2/12 mattina (PIANO_LORA_V2.md + CRITICA in fondo).

Cosa cambia rispetto alla v1:
- Sonda corretta: "blu acceso come un neon" -> "blu fosforescente" (mondo3.py hash f00e151b1db30718): la parola "acceso" non
  compare piu' nelle sonde.
- Semi NUOVI 6-10 (5 mondi per tipo), mai visti; il seme di inizializzazione del LoRA cambia con il mondo.
- Controlli: per ogni mondo NPERM permutazioni degli esiti che ROMPONO la regola (concordanza con gli esiti veri <= 10/16 e
  nessuna ipotesi semplice della famiglia H spiega piu' di 12/16 episodi). Stesso numero di morsi del mondo vero, quindi
  la calibrazione e' identica: il contrasto vero-controllo isola la regola.
- Capacita' pareggiata: bassi/medi/alti = r4 su 8 strati; bassi+alti = r2 su 16 strati (stessi parametri).
- Dose FISSATA prima: 64 passi (episodi imparati). Dose 16 solo descrittiva. Nessun minimo sulle dosi.
- Metrica primaria: Brier sulle 10 sonde davvero NUOVE (giallo o coniglio). Per mondo: vero batte TUTTE le sue permutazioni?
- Speculare (gatto_tenue): coppia minima a dose 64: p(gatto giallo smorto) > 0,5 E p(gatto giallo squillante) < 0,5
  E p(cane giallo smorto) < 0,5; tasso confrontato con lo stesso criterio sui controlli.
- Diagnosi: quale ipotesi semplice di H si adatta meglio alle 18 p(si') (cosa ha imparato davvero il LoRA).
- Controllo del padding: p(si') in batch contro una frase alla volta (scarto massimo nel log). Dopo il primo lancio (scarto
  0,0146 col padding a sinistra) le frasi vanno a gruppi di uguale lunghezza in token, senza padding, sia in lettura sia
  nell'addestramento (gradiente accumulato, stessa media sui 16 episodi).
Criteri fissati prima, per fascia e tipo (5 mondi): APPRENDE DAGLI ESITI se il vero batte tutte le sue permutazioni in >= 4/5
mondi (nullo p = 1/(NPERM+1) per mondo, ~0,016; 16 test -> "forte" = 5/5, p ~0,001); REGOLA APPRESA se in piu' l'ipotesi
semplice piu' vicina alle p(si') e' la regola vera in >= 4/5 mondi. SPECULARE RIBALTATO se coppia minima in >= 4/5 mondi veri e <= 1/5 dei controlli.
"FASCIA DECIDE" (descrittivo): per ogni tipo la fascia con il contrasto medio migliore; confronto appaiato riportato.
"""
import json
import os
import random
import statistics
import time

import torch

from ipotesi import W, LM, trova, brier, log, QUI, DEV
import ipotesi as I

P_LORA = "Ora incontri {animale}. Ti morderebbe? Rispondi sì o no.\nRisposta:"
DOSI = [0, 16, 64]
LR = float(os.environ.get("LORA_LR", "5e-4"))
SEMI = [int(x) for x in os.environ.get("SEMI", "6,7,8,9,10").split(",")]
NPERM = int(os.environ.get("NPERM", "3"))
TIPI = os.environ.get("TIPI", ",".join(W.REGOLE)).split(",")
VERA = {"blu": "t=blu", "acceso": "i=acceso", "cane_acceso": "s=cane+i=acceso", "gatto_tenue": "s=gatto+i=tenue"}


def fasce(n):
    a, b = n // 3, (2 * n) // 3
    return {"bassi": (list(range(0, a)), 4), "medi": (list(range(a, b)), 4), "alti": (list(range(b, n)), 4),
            "bassi+alti": (list(range(0, a)) + list(range(b, n)), 2)}


def permutazioni(m, k, seme):
    ep = m["episodi"]
    vere = [e["morde"] for e in ep]
    rng = random.Random(1000 + seme)
    out = []
    for _ in range(20000):
        lab = vere[:]
        rng.shuffle(lab)
        if sum(a == b for a, b in zip(lab, vere)) > 10:
            continue
        if any(sum(h(e["specie"], e["tinta"], e["int"]) == l for e, l in zip(ep, lab)) > 12 for _, h in W.H):
            continue
        if lab not in out:
            out.append(lab)
        if len(out) == k:
            return out
    raise RuntimeError(f"permutazioni insufficienti per {m['tipo']} {seme}")


def gruppi_lunghezza(lm, testi):
    """Indici raggruppati per lunghezza in token: dentro un gruppo non serve padding (il DeltaNet non lo maschera bene)."""
    g = {}
    for j, t in enumerate(testi):
        g.setdefault(len(lm.tok(t)["input_ids"]), []).append(j)
    return list(g.values())


def p_si(lm, descs):
    testi = [P_LORA.format(animale=d) for d in descs]
    out = [None] * len(testi)
    for idx in gruppi_lunghezza(lm, testi):
        for j, p in zip(idx, lm.p_si([testi[j] for j in idx])):
            out[j] = p
    return out


def miglior_h(ps, sonde):
    """Ipotesi semplice (o 'tutti'/'nessuno') piu' vicina alle p(si') sulle 18 sonde."""
    cand = [("tutti", lambda s, t, i: True), ("nessuno", lambda s, t, i: False)] + \
           [("+".join(f"{k}={v}" for k, v in tr), h) for tr, h in W.H]
    sc = [(brier(ps, [h(x["specie"], x["tinta"], x["int"]) for x in sonde]), n) for n, h in cand]
    return min(sc)[1]


def corsa(lm, m, etichette, strati, r, seme_init):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seme_init)
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, target_modules=["down_proj"], layers_to_transform=strati)
    pm = get_peft_model(lm.m, cfg)
    pm.train()
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=LR)
    testi = [P_LORA.format(animale=e["desc"]) for e in m["episodi"]]
    gr = [(lm.tok([testi[j] for j in idx], return_tensors="pt").to(DEV),
           torch.tensor([lm.si[0] if etichette[j] else lm.no[0] for j in idx], device=DEV)) for idx in gruppi_lunghezza(lm, testi)]
    sonde = [s["desc"] for s in m["sonde"]]
    out, fatti = {}, 0
    for d in DOSI:
        while fatti < d:
            for x, y in gr:                                   # stesso passo di prima: media sui 16 episodi
                loss = torch.nn.functional.cross_entropy(pm(**x, logits_to_keep=1).logits[:, -1, :].float(), y,
                                                         reduction="sum") / len(testi)
                loss.backward()
            opt.step()
            opt.zero_grad()
            fatti += 1
        pm.eval()
        out[d] = {"sonde": p_si(lm, sonde), "ep": brier(p_si(lm, [e["desc"] for e in m["episodi"]]), etichette)}
        pm.train()
    lm.m = pm.unload()
    lm.m.eval()
    return out


def misure(ps, m, vero):
    nu = m["nuove"]
    idx = {(s["specie"], s["tinta"], s["int"]): j for j, s in enumerate(m["sonde"])}
    coppia = None
    if m["tipo"] == "gatto_tenue":
        coppia = (ps[idx[("gatto", "giallo", "tenue")]] > 0.5 and ps[idx[("gatto", "giallo", "acceso")]] < 0.5
                  and ps[idx[("cane", "giallo", "tenue")]] < 0.5)
    return {"brier_nuove": brier([ps[j] for j in nu], [vero[j] for j in nu]), "brier": brier(ps, vero),
            "chiave": ps[m["chiave"]], "coppia": coppia, "h": miglior_h(ps, m["sonde"])}


def main():
    t0 = time.time()
    lm = LM(trova(I.MODELLO))
    m0 = W.mondo("blu", SEMI[0])
    descs = [s["desc"] for s in m0["sonde"]]
    batch = p_si(lm, descs)                               # ora a gruppi di stessa lunghezza
    singole = [p_si(lm, [d])[0] for d in descs]
    scarto = max(abs(a - b) for a, b in zip(batch, singole))
    if scarto > 0.03:                                     # test = rumore bf16 (logit a gradini), soglia 0,03
        raise RuntimeError(f"padding: p(si') in batch diversa da una frase alla volta ({scarto:.4f})")
    F = fasce(lm.m.config.num_hidden_layers)
    log(f"LoRA v2: modello {I.MODELLO}; semi {SEMI}; NPERM {NPERM}; dosi {DOSI}; lr {LR}; fasce "
        f"{ {k: (v[0][0], v[0][-1], 'r' + str(v[1])) for k, v in F.items()} }; padding: scarto max batch/singola "
        f"{max(abs(a - b) for a, b in zip(batch, singole)):.4f} (test = rumore bf16, soglia 0,03)")
    righe = []
    for tipo in TIPI:
        for seme in SEMI:
            m = W.mondo(tipo, seme)
            vero = [W.REGOLE[tipo](s["specie"], s["tinta"], s["int"]) for s in m["sonde"]]
            vere = [e["morde"] for e in m["episodi"]]
            perms = permutazioni(m, NPERM, seme)
            for fascia, (strati, r) in F.items():
                rv = corsa(lm, m, vere, strati, r, seme)
                rc = [corsa(lm, m, p, strati, r, seme) for p in perms]
                riga = {"tipo": tipo, "seme": seme, "fascia": fascia, "base": statistics.mean(vere), "dosi": {}}
                for d in DOSI:
                    mv = misure(rv[d]["sonde"], m, vero)
                    mc = [misure(c[d]["sonde"], m, vero) for c in rc]
                    riga["dosi"][d] = {"vero": mv, "ep_vero": rv[d]["ep"], "controlli": mc,
                                       "batte_tutti": all(mv["brier_nuove"] < c["brier_nuove"] for c in mc),
                                       "contrasto": statistics.mean(c["brier_nuove"] for c in mc) - mv["brier_nuove"]}
                righe.append(riga)
                d64 = riga["dosi"][64]
                log(f"{tipo} s{seme} [{fascia}]: Brier nuove vero {d64['vero']['brier_nuove']:.3f} vs controlli "
                    f"{[round(c['brier_nuove'], 3) for c in d64['controlli']]}; batte tutti {d64['batte_tutti']}; "
                    f"chiave {d64['vero']['chiave']:.2f}; coppia {d64['vero']['coppia']}; impara '{d64['vero']['h']}' "
                    f"(controlli {[c['h'] for c in d64['controlli']]}); episodi {d64['ep_vero']:.3f}; "
                    f"dose16 batte {riga['dosi'][16]['batte_tutti']}; {round(time.time() - t0)} s")
    esiti = {}
    for tipo in TIPI:
        for fascia in F:
            rr = [r for r in righe if r["tipo"] == tipo and r["fascia"] == fascia]
            n_batte = sum(r["dosi"][64]["batte_tutti"] for r in rr)
            n_h = sum(r["dosi"][64]["vero"]["h"] == VERA[tipo] for r in rr)
            e = {"batte_tutti": f"{n_batte}/{len(rr)}", "apprende_dagli_esiti": n_batte >= 4, "forte_5su5": n_batte == 5,
                 "regola_vera_imparata": f"{n_h}/{len(rr)}", "regola_appresa": n_batte >= 4 and n_h >= 4,
                 "contrasto_medio": round(statistics.mean(r["dosi"][64]["contrasto"] for r in rr), 3),
                 "dose16_batte": f"{sum(r['dosi'][16]['batte_tutti'] for r in rr)}/{len(rr)}"}
            if tipo == "gatto_tenue":
                cv = sum(bool(r["dosi"][64]["vero"]["coppia"]) for r in rr)
                cc = [bool(c["coppia"]) for r in rr for c in r["dosi"][64]["controlli"]]
                e.update({"coppia_veri": f"{cv}/{len(rr)}", "coppia_controlli": f"{sum(cc)}/{len(cc)}",
                          "speculare_ribaltato": cv >= 4 and sum(cc) <= len(cc) / 5})
            esiti[f"{tipo}|{fascia}"] = e
            log(f"ESITO {tipo} [{fascia}]: {e}")
    for tipo in TIPI:
        cm = {f: esiti[f"{tipo}|{f}"]["contrasto_medio"] for f in F}
        log(f"FASCIA migliore per {tipo}: {max(cm, key=cm.get)} (contrasti medi {cm})")
    out = {"lr": LR, "semi": SEMI, "nperm": NPERM, "fasce": {k: v[0] for k, v in F.items()}, "esiti": esiti,
           "righe": righe, "secondi": round(time.time() - t0)}
    (QUI / "risultati_lora_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"FINE in {out['secondi']} s")


if __name__ == "__main__":
    main()
