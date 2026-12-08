# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Ricordo multi-fascia con ARBITRAGGIO PER ERRORE sul mondo generico (mondo4.py). 2/12, dopo la revisione di progetto 8.

Domanda: un algoritmo GENERALE (che non sa in anticipo che tipo di stimolo conta) sa mettere il ricordo nel posto giusto?
Cervello: l'esperienza si scrive in piu' aree; un arbitro si fida del sistema che predice meglio (arbitraggio per
affidabilita', Daw et al. 2005). Qui: un LoRA r4 su down_proj per ciascuna fascia di strati del Qwen3.5-2B (bassi 0-7,
medi 8-15, alti 16-23), allenati separatamente sui 24 episodi; l'affidabilita' di ogni fascia si stima SOLO dagli episodi
(validazione incrociata a 2 pieghe: allena su meta', Brier sull'altra meta'); la risposta finale e' la media delle tre
fasce pesata con softmax(-Brier_cv / TAU) (ARB). Varianti: ARB_DURO (solo la fascia con l'errore cv minimo).
Rivali: ogni fascia fissa; TUTTI (un solo LoRA r4 su tutti i 24 strati, ricordo "spalmato": stessi parametri dei tre
LoRA di fascia messi insieme); BASE (senza ricordo). Costo: 10 addestramenti per insieme di esiti (3 fasce + 6 pieghe + tutti),
x (1 + NPERM) -> ~3 h per 20 mondi (stima da verificare sul primo mondo).
Controllo: per ogni mondo NPERM permutazioni degli esiti che rompono la regola (mondo4.permutazioni), con TUTTI i bracci.

Misure (dose fissa 64 passi, AdamW lr 5e-4, passo = media su tutti gli episodi, frasi a gruppi di uguale lunghezza):
  Brier sulle 24 sonde nuove; ipotesi di H piu' vicina alle p(si') (regola esatta?); Brier finale sugli episodi; ||dW||.
CRITERI FISSATI PRIMA (20 mondi = 5 tipi x 4 semi; semi a coppie 1-2, 3-4: stessa regola, forma parafrasi/parola):
  C1 apprende: ARB vero batte la media delle sue permutazioni in >= 16/20 mondi (80%).
  C2 arbitro utile (valutato solo se C1 passa E le fasce differiscono: max-min dei Brier medi >= 0,02, altrimenti
     "arbitraggio non testabile"): Brier medio ARB <= fascia migliore a posteriori + 0,01 E ARB < TUTTI E
     ARB < MEDIA - 0,005 (pesi uguali: la sola media abbassa il Brier) E ARB < ARB_CASO (errori cv rimescolati fra fasce).
  C3 generale: per tipo di regola ARB entro 0,02 dalla fascia migliore del tipo e < MEDIA, in >= 4/5 tipi (se testabile).
  C1 riportato anche per forma (parola / parafrasi). Critica della revisione 8 (B1-B3 corretti in mondo4.py).
  Descrittivo (domanda della revisione 8, parola vs significato): per forma della regola (parola/parafrasi) x fascia, Brier medio.
Uscita risultati_lora_mondo4.json; log a righe. Solo GPU (2B). Prova a secco su CPU: BRAIN_FINTO=1 (nessun modello).
"""
import json
import math
import os
import random
import statistics
import time

import torch

import mondo4 as W

FINTO = os.environ.get("BRAIN_FINTO") == "1"
if not FINTO:
    from ipotesi import LM, trova, log, QUI, DEV
    import ipotesi as I
else:
    from pathlib import Path
    QUI, DEV = Path(__file__).resolve().parent, "cpu"

    def log(*a):
        print(time.strftime("[%H:%M:%S]"), *a, flush=True)

DOSE = int(os.environ.get("DOSE", "64"))
LR = float(os.environ.get("LORA_LR", "5e-4"))
TAU = float(os.environ.get("TAU", "0.03"))
SEMI = [int(x) for x in os.environ.get("SEMI", "1,2,3,4").split(",")]
TIPI = os.environ.get("TIPI", ",".join(W.TIPI)).split(",")
NPERM = int(os.environ.get("NPERM", "1"))
MB = int(os.environ.get("MB", "6"))                     # scene per micro-gruppo in addestramento


def brier(p, v):
    return statistics.mean((a - float(b)) ** 2 for a, b in zip(p, v))


def fasce(n):
    a, b = n // 3, (2 * n) // 3
    return {"bassi": list(range(0, a)), "medi": list(range(a, b)), "alti": list(range(b, n))}


def pieghe(etichette, seme):
    """2 pieghe stratificate per esito."""
    rng = random.Random(3000 + seme)
    pos = [j for j, e in enumerate(etichette) if e]
    neg = [j for j, e in enumerate(etichette) if not e]
    rng.shuffle(pos)
    rng.shuffle(neg)
    a = pos[0::2] + neg[0::2]
    b = pos[1::2] + neg[1::2]
    return [(a, b), (b, a)]


class Finto:
    """Modello finto per la prova a secco: p(si') = rumore deterministico, nessun addestramento."""
    def __init__(self):
        self.n = 24

    def corsa(self, testi_tr, et_tr, testi_ev, strati, seme):
        rng = random.Random(hash((tuple(testi_ev), tuple(strati), seme, tuple(et_tr))) & 0xFFFF)
        return [rng.random() for _ in testi_ev], {"loss": 0.0, "dW": 0.0}


class Vero:
    def __init__(self):
        self.lm = LM(trova(I.MODELLO))
        self.n = self.lm.m.config.num_hidden_layers
        self.pad = True                                   # batch con padding a sinistra (verificato in main)

    def gruppi(self, testi):
        if self.pad:
            return [list(range(len(testi)))]
        g = {}
        for j, t in enumerate(testi):
            g.setdefault(len(self.lm.tok(t)["input_ids"]), []).append(j)
        return list(g.values())

    def p_si(self, testi):
        out = [None] * len(testi)
        for idx in self.gruppi(testi):
            for j, p in zip(idx, self.lm.p_si([testi[j] for j in idx], batch=32)):
                out[j] = p
        return out

    def corsa(self, testi_tr, et_tr, testi_ev, strati, seme):
        """LoRA r4 su down_proj degli strati dati, DOSE passi sui testi_tr; ritorna p(si') su testi_ev."""
        from peft import LoraConfig, get_peft_model
        lm = self.lm
        torch.manual_seed(seme)
        cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["down_proj"], layers_to_transform=strati)
        pm = get_peft_model(lm.m, cfg)
        nmod = sum(1 for n, _ in pm.named_modules() if n.endswith("down_proj.lora_A"))
        assert nmod == len(strati), f"LoRA su {nmod} moduli, attesi {len(strati)}"
        pm.train()
        par = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(par, lr=LR)
        # micro-gruppi di MB scene (gradiente sommato, stessa media su tutti gli episodi): con 24 scene lunghe insieme la
        # memoria della 4060 traboccava nella RAM condivisa (fascia bassi 850 s a corsa, 2/12)
        mg = [idx[k:k + MB] for idx in self.gruppi(testi_tr) for k in range(0, len(idx), MB)]
        gr = [(lm.tok([testi_tr[j] for j in idx], return_tensors="pt", padding=True).to(DEV),
               torch.tensor([lm.si[0] if et_tr[j] else lm.no[0] for j in idx], device=DEV)) for idx in mg]
        for _ in range(DOSE):
            tot = 0.0
            for x, y in gr:
                loss = torch.nn.functional.cross_entropy(pm(**x, logits_to_keep=1).logits[:, -1, :].float(), y,
                                                         reduction="sum") / len(testi_tr)
                loss.backward()
                tot += loss.item()
            opt.step()
            opt.zero_grad()
        dW = math.sqrt(sum(float((p.detach().float() ** 2).sum()) for p in par))
        pm.eval()
        ps = self.p_si(testi_ev)
        lm.m = pm.unload()
        lm.m.eval()
        return ps, {"loss": tot, "dW": dW}

    def base(self, testi):
        return self.p_si(testi)


def braccio_mondo(M, m, etichette, seme, F):
    """Tutti i bracci per un insieme di esiti (veri o permutati). Ritorna p(si') sulle sonde per braccio + diagnostica."""
    testi_ep = [W.P_SCENA.format(scena=e["desc"]) for e in m["episodi"]]
    testi_sd = [W.P_SCENA.format(scena=s["desc"]) for s in m["sonde"]]
    out, diag, cv = {}, {}, {}
    for nome, strati in F.items():
        t1 = time.time()
        ps, dg = M.corsa(testi_ep, etichette, testi_sd, strati, seme)
        dg["secondi"] = round(time.time() - t1, 1)
        out[nome], diag[nome] = ps, dg
        err = []
        for tr, ev in pieghe(etichette, seme):           # affidabilita' dagli SOLI episodi
            pe, _ = M.corsa([testi_ep[j] for j in tr], [etichette[j] for j in tr], [testi_ep[j] for j in ev], strati, seme)
            err.append(brier(pe, [etichette[j] for j in ev]))
        cv[nome] = statistics.mean(err)
    ps, dg = M.corsa(testi_ep, etichette, testi_sd, list(range(M.n)), seme)
    out["tutti"], diag["tutti"] = ps, dg
    w = {k: math.exp(-v / TAU) for k, v in cv.items()}
    z = sum(w.values())
    w = {k: v / z for k, v in w.items()}
    out["ARB"] = [sum(w[k] * out[k][j] for k in F) for j in range(len(testi_sd))]
    out["ARB_DURO"] = out[min(cv, key=cv.get)]
    out["MEDIA"] = [statistics.mean(out[k][j] for k in F) for j in range(len(testi_sd))]   # stessi bracci, pesi uguali
    nomi = list(F)                                        # ARB_CASO: errori cv assegnati alla fascia sbagliata (rotazione)
    wc = {nomi[i]: w[nomi[(i + 1 + seme % 2) % len(nomi)]] for i in range(len(nomi))}
    out["ARB_CASO"] = [sum(wc[k] * out[k][j] for k in F) for j in range(len(testi_sd))]
    return out, {"cv": cv, "pesi": w, "diag": diag}


def main():
    t0 = time.time()
    M = Finto() if FINTO else Vero()
    F = fasce(M.n)
    scarto = None
    if not FINTO:                                         # padding: batch contro una frase alla volta (soglia v2: 0,03)
        m0 = W.mondo(TIPI[0], SEMI[0])
        tt = [W.P_SCENA.format(scena=s["desc"]) for s in m0["sonde"]]
        b = M.p_si(tt)
        u = [M.lm.p_si([t])[0] for t in tt]
        scarto = max(abs(x - y) for x, y in zip(b, u))
        if scarto > 0.03:
            M.pad = False                                 # ripiego: gruppi di uguale lunghezza (piu' lento)
        log(f"padding: scarto max batch/singola {scarto:.4f} -> {'batch con padding' if M.pad else 'gruppi senza padding'}")
    log(f"LoRA mondo4: tipi {TIPI}; semi {SEMI}; NPERM {NPERM}; dose {DOSE}; lr {LR}; TAU {TAU}; MB {MB}; fasce "
        f"{ {k: (v[0], v[-1]) for k, v in F.items()} }; finto {FINTO}")
    righe = []
    for seme in SEMI:                                     # seme fuori: se si interrompe, ogni tipo ha qualche mondo
        for tipo in TIPI:
            m = W.mondo(tipo, seme)
            vero = m["vero"]
            vere = [e["esito"] for e in m["episodi"]]
            perms = W.permutazioni(m, NPERM, seme)
            base = None if FINTO else M.base([W.P_SCENA.format(scena=s["desc"]) for s in m["sonde"]])
            pv, dv = braccio_mondo(M, m, vere, seme, F)
            pc = [braccio_mondo(M, m, p, seme, F)[0] for p in perms]
            bracci = list(pv)
            riga = {"tipo": tipo, "seme": seme, "regola": m["regola"], "forma": m["forma_regola"],
                    "base": None if base is None else brier(base, vero), "cv": dv["cv"], "pesi": dv["pesi"],
                    "diag": dv["diag"], "bracci": {}}
            for b in bracci:
                bv = brier(pv[b], vero)
                bc = [brier(c[b], vero) for c in pc]
                riga["bracci"][b] = {"brier": bv, "brier_perm": bc, "batte_perm": bv < statistics.mean(bc),
                                     "h": W.miglior_h(pv[b], m["sonde"], brier), "p": pv[b]}
                riga["bracci"][b]["esatta"] = W.esatta(riga["bracci"][b]["h"], m)
            righe.append(riga)
            r = riga["bracci"]
            log(f"secondi per corsa (fasce, mondo vero): {({k: v.get('secondi') for k, v in dv['diag'].items() if k in F})}")
            log(f"{tipo} s{seme} '{m['regola']}' ({m['forma_regola']}): base {riga['base'] if riga['base'] is None else round(riga['base'], 3)}; "
                + "; ".join(f"{b} {r[b]['brier']:.3f}/perm {statistics.mean(r[b]['brier_perm']):.3f} '{r[b]['h']}'" for b in bracci)
                + f"; pesi {({k: round(v, 2) for k, v in dv['pesi'].items()})}; cv {({k: round(v, 3) for k, v in dv['cv'].items()})}; "
                f"{round(time.time() - t0)} s")
            (QUI / "risultati_lora_mondo4.json").write_text(json.dumps({"righe": righe}, ensure_ascii=False, default=str), encoding="utf-8")
            if len(righe) == 1 and time.time() - t0 > float(os.environ.get("MAX_PRIMO", "720")):
                raise SystemExit(f"STOP costo: il primo mondo ha richiesto {round(time.time() - t0)} s (> MAX_PRIMO); "
                                 f"20 mondi supererebbero ~4 h")
    # ---- criteri fissati prima ----
    bracci = list(righe[0]["bracci"])
    media = {b: statistics.mean(r["bracci"][b]["brier"] for r in righe) for b in bracci}
    fisse = {k: media[k] for k in F}
    c1 = sum(r["bracci"]["ARB"]["batte_perm"] for r in righe)
    c1_ok = c1 >= 0.8 * len(righe)
    testabile = c1_ok and max(fisse.values()) - min(fisse.values()) >= 0.02
    c2 = (testabile and media["ARB"] <= min(fisse.values()) + 0.01 and media["ARB"] < media["tutti"]
          and media["ARB"] < media["MEDIA"] - 0.005 and media["ARB"] < media["ARB_CASO"])
    per_tipo = {}
    for tipo in TIPI:
        rr = [r for r in righe if r["tipo"] == tipo]
        mt = {b: statistics.mean(r["bracci"][b]["brier"] for r in rr) for b in bracci}
        esatta = {b: sum(r["bracci"][b]["esatta"] for r in rr) for b in bracci}
        per_tipo[tipo] = {"brier": {k: round(v, 3) for k, v in mt.items()}, "regola_esatta": esatta,
                          "arb_ok": testabile and mt["ARB"] <= min(mt[k] for k in F) + 0.02 and mt["ARB"] < mt["MEDIA"]}
        log(f"TIPO {tipo}: Brier {per_tipo[tipo]['brier']}; regola esatta {esatta}; ARB entro 0,02 dalla fascia migliore {per_tipo[tipo]['arb_ok']}")
    c3 = sum(v["arb_ok"] for v in per_tipo.values())
    forma = {}
    for fo in ("parola", "parafrasi"):
        rr = [r for r in righe if r["forma"] == fo]
        if rr:
            forma[fo] = {b: round(statistics.mean(r["bracci"][b]["brier"] for r in rr), 3) for b in list(F) + ["tutti", "ARB"]}
            forma[fo]["C1"] = f"{sum(r['bracci']['ARB']['batte_perm'] for r in rr)}/{len(rr)}"
            log(f"FORMA {fo}: Brier per fascia {forma[fo]}")
    esito = {"C1_apprende": f"{c1}/{len(righe)}", "C1": c1_ok, "arbitraggio_testabile": testabile, "C2": c2, "C3": f"{c3}/{len(TIPI)}",
             "C3_ok": c3 >= 4, "brier_medio": {k: round(v, 3) for k, v in media.items()}}
    log(f"ESITO: {esito}")
    out = {"padding_scarto": scarto, "dose": DOSE, "lr": LR, "tau": TAU, "semi": SEMI, "nperm": NPERM, "esito": esito, "per_tipo": per_tipo,
           "forma": forma, "righe": righe, "secondi": round(time.time() - t0)}
    (QUI / "risultati_lora_mondo4.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"FINE in {out['secondi']} s")


if __name__ == "__main__":
    main()
