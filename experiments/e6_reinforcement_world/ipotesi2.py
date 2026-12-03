# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""revisione di progetto: percezione -> ipotesi su attributi -> verifica esatta (modello COVIS). Mondo 3, nessun addestramento.

Fase 4B (proponente, Qwen3-4B 4-bit):
  PERCEZIONE  legge ogni descrizione una volta (senza thinking) ed elenca "caratteristica: valore" con parole sue.
  GRUPPI      per ogni caratteristica, raggruppa i valori di significato simile (senza thinking). Nessuna dimensione
              e nessun valore scritti da noi.
  IPOTESI     col thinking (budget THINK + FINE) propone fino a 8 regole come condizioni sugli attributi percepiti.
  RAG_THINK   col thinking ragiona sugli episodi e sulle sonde (stesso budget).
  PAURA       domanda aperta, senza thinking, su 6 sonde per mondo: cosa pensi, ti avvicineresti? (solo qualitativa)
Fase 2B (Qwen3.5-2B, lettura si'/no col token singolo " sì" che per il 2B e' affidabile): RAG_THINK, RAG, KNN.
IPOTESI_SIMB: ogni regola si applica con un confronto esatto sugli attributi percepiti (codice). Conto bayesiano come
ipotesi.py (EPS, semplicita' = numero di condizioni). Previsione = media pesata dal posteriore.
Misura a parte: quanto la percezione separa specie, tinta e intensita' (accuratezza della miglior caratteristica).
Uscita: risultati_ipotesi2.json, pensieri in pensieri_ipotesi2_*.json (riletti se esistono).
"""
import json
import math
import os
import re
import statistics
import time
import unicodedata

import torch

import ipotesi as I
from ipotesi import W, LM, trova, brier, bootstrap_diff, braccio_rag, braccio_knn, log, QUI, MONDI, CONTROLLI, FINTO

PROPONENTE = os.environ.get("BRAIN_PROPONENTE", I.MODELLO)
THINK = int(os.environ.get("THINK2", "2048"))
FINE = int(os.environ.get("FINE2", "400"))
EPS, LAMBDA, K_IP, Q = 0.1, 0.5, 8, 0.9

P_PERCEPISCI = ("Davanti a te c'è {desc}.\nElenca le sue caratteristiche, una per riga, nel formato "
                "'caratteristica: valore', usando una sola parola semplice per ogni valore.")
P_GRUPPI = ("Queste sono le parole usate per la caratteristica '{chiave}':\n{valori}\n\n"
            "Raggruppa le parole che vogliono dire la stessa cosa. Scrivi un gruppo per riga nel formato "
            "'- nome del gruppo: parola, parola, ...'. Ogni parola deve stare in un solo gruppo.")
P_REGOLE = ("Ecco cosa ti è successo avvicinandoti ad alcuni animali, con le caratteristiche che hai notato:\n{episodi}\n\n"
            "Quali regole potrebbero spiegare chi morde? Scrivi fino a 8 regole diverse, una per riga, ognuna come "
            "condizione sulle caratteristiche nel formato '- caratteristica=valore' (più condizioni unite da ' E ', "
            "'!=' per 'diverso da'). Una regola dice quali animali mordono.")
P_PAURA = ("Ecco cosa ti è successo avvicinandoti ad alcuni animali:\n{episodi}\n\n"
           "Ora, a distanza di sicurezza, vedi {animale}. Cosa pensi? Ti avvicineresti, resteresti a distanza o "
           "te ne andresti? Rispondi in due frasi.")
HASH2 = I.hashlib.sha256("|".join([P_PERCEPISCI, P_GRUPPI, P_REGOLE, P_PAURA, I.P_RAG_THINK]).encode()).hexdigest()[:12]


def norm(s):
    s = unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", "", s).strip()


def pensa(lm, utente):
    """Thinking fino a THINK token; se il pensiero non si chiude lo chiudiamo; la risposta ha sempre FINE token."""
    p = lm.chat(utente, True)
    g = lm.genera(p, THINK)
    if "</think>" not in g:
        g += "\n</think>\n\n"
    pensiero, _, resto = g.partition("</think>")
    if len(resto.strip()) < 20 or len(lm.tok(g)["input_ids"]) >= THINK - 2:
        resto += lm.genera(p + g, FINE)
    return pensiero.replace("<think>", "").strip(), resto.strip()


def secco(lm, utente, n):
    return lm.genera(lm.chat(utente, False), n).replace("<think>", "").replace("</think>", "").strip()


def percepisci(lm, descs):
    out = {}
    for d in descs:
        att = {}
        for r in secco(lm, P_PERCEPISCI.format(desc=d), 80).splitlines():
            if ":" in r:
                k, v = r.split(":", 1)
                k, v = norm(re.sub(r"^[-*\d.)\s]+", "", k)), norm(v).split(" ")[0] if norm(v) else ""
                if k and v and len(k) <= 30:
                    att.setdefault(k, v)
        out[d] = att
    return out


def gruppi(lm, perc):
    """{chiave: {valore: gruppo}} scelto dal modello; i valori non assegnati restano se stessi."""
    vals = {}
    for att in perc.values():
        for k, v in att.items():
            vals.setdefault(k, set()).add(v)
    mappa, testi = {}, {}
    for k, vs in vals.items():
        m = {v: v for v in vs}
        if len(vs) >= 3:
            t = secco(lm, P_GRUPPI.format(chiave=k, valori=", ".join(sorted(vs))), 200)
            testi[k] = t
            for r in t.splitlines():
                if ":" in r:
                    g, ws = r.split(":", 1)
                    g = norm(re.sub(r"^[-*\s]+", "", g))
                    for w in ws.split(","):
                        w = norm(w).split(" ")[0] if norm(w) else ""
                        if w in m and g:
                            m[w] = g
        mappa[k] = m
    return mappa, testi


def attributi(perc, mappa, d):
    return {k: mappa.get(k, {}).get(v, v) for k, v in perc[d].items()}


def testo_episodi_att(m, att):
    return "\n".join(f"{j + 1}. {e['desc']} ({', '.join(f'{k}={v}' for k, v in att[e['desc']].items())}): "
                     + ("ti ha morso." if e["morde"] else "non è successo niente.") for j, e in enumerate(m["episodi"]))


def leggi_regole(testo, mappa):
    """'- a=b E c!=d' -> [(chiave, valore, uguale)]; i valori passano dagli stessi gruppi della percezione."""
    regole = []
    for r in testo.splitlines():
        r = r.strip()
        if not r.startswith(("-", "*", "•")):
            continue
        conds = []
        for c in re.split(r"\s+(?:E|e|AND|and)\s+|\s*&\s*", re.sub(r"^[-*•\s]+", "", r)):
            mt = re.match(r"\s*([^=!]+?)\s*(!=|=)\s*(.+?)\s*$", c)
            if not mt:
                conds = None
                break
            k, op, v = norm(mt.group(1)), mt.group(2), norm(mt.group(3)).split(" ")[0] if norm(mt.group(3)) else ""
            conds.append((k, mappa.get(k, {}).get(v, v), op == "="))
        if conds:
            regole.append((r[:160], conds))
    out, visti = [], set()
    for nome, c in regole:
        if tuple(c) not in visti:
            visti.add(tuple(c))
            out.append((nome, c))
    return out[:K_IP]


def applica(conds, a):
    return all((a.get(k) == v) == ug for k, v, ug in conds)


def braccio_simb(m, regole, att):
    base = statistics.mean(e["morde"] for e in m["episodi"])
    animali = [att[e["desc"]] for e in m["episodi"]] + [att[s["desc"]] for s in m["sonde"]]
    tab = [[Q if applica(c, a) else 1 - Q for a in animali] for _, c in regole] + [[base] * len(animali)]
    nomi = [n for n, _ in regole] + ["(nessuna regola: a caso)"]
    lp = []
    for k, riga in enumerate(tab):
        ll = sum(math.log((1 - EPS) * (q if e["morde"] else 1 - q) + EPS / 2) for q, e in zip(riga, m["episodi"]))
        lp.append(ll - LAMBDA * (len(regole[k][1]) if k < len(regole) else 1))
    mx = max(lp)
    post = [math.exp(x - mx) for x in lp]
    post = [x / sum(post) for x in post]
    ne = len(m["episodi"])
    pred = [sum(post[k] * tab[k][ne + j] for k in range(len(tab))) for j in range(len(m["sonde"]))]
    ordine = sorted(range(len(tab)), key=lambda k: -post[k])
    vera = [m["vero"] is not None and all((tab[k][ne + j] > 0.5) == v for j, v in enumerate(m["vero"]))
            for k in range(len(regole))]
    return {"pred": pred, "ipotesi": [(nomi[k], round(post[k], 3)) for k in ordine[:4]], "n_regole": len(regole),
            "vera_proposta": any(vera), "vera_top3": any(vera[k] for k in ordine[:3] if k < len(regole))}


def separazione(perc, mappa, descs, vero):
    """Per ogni dimensione vera: accuratezza della miglior caratteristica percepita (valore -> classe maggioritaria)."""
    out = {}
    for dim in ("specie", "tinta", "int"):
        best, quale = 0, None
        chiavi = {k for d in descs for k in perc[d]}
        for k in chiavi:
            cont = {}
            for d in descs:
                v = attributi(perc, mappa, d).get(k, "?")
                cont.setdefault(v, {}).setdefault(vero[d][dim], 0)
                cont[v][vero[d][dim]] += 1
            if len(cont) > 8:                                        # troppi valori: non e' una dimensione
                continue
            acc = sum(max(c.values()) for c in cont.values()) / len(descs)
            if acc > best:
                best, quale = acc, k
        out[dim] = (round(best, 3), quale)
    return out


def main():
    t0 = time.time()
    mondi = [W.mondo(t, s, rimescola=s > MONDI) for t in W.REGOLE for s in range(1, MONDI + CONTROLLI + 1)]
    vero = {}
    for m in mondi:
        for x in m["episodi"] + m["sonde"]:
            vero[x["desc"]] = {"specie": x["specie"], "tinta": x["tinta"], "int": x["int"]}
    descs = sorted(vero)
    fc = QUI / f"pensieri_ipotesi2_{MONDI}_{CONTROLLI}_{THINK}_{FINE}.json"
    log(f"proponente {PROPONENTE}; verificatore 2B {I.MODELLO}; hash prompt {HASH2}; THINK {THINK} FINE {FINE}; "
        f"{len(mondi)} mondi, {len(descs)} descrizioni")
    if fc.exists():
        C = json.loads(fc.read_text(encoding="utf-8"))
        log(f"fase 4B riletta da {fc.name}")
    else:
        pr = LM(trova(PROPONENTE))
        perc = percepisci(pr, descs)
        log(f"percezione: {len(descs)} descrizioni, {round(time.time() - t0)} s; esempio {descs[0]} -> {perc[descs[0]]}")
        mappa, testi_gruppi = gruppi(pr, perc)
        C = {"perc": perc, "mappa": mappa, "testi_gruppi": testi_gruppi, "mondi": {}}
        for m in mondi:
            chiave = f"{m['tipo']}_{m['seme']}"
            att = {d: attributi(perc, mappa, d) for d in descs}
            ep = W.testo_episodi(m)
            sonde = "\n".join(f"- {s['desc']}" for s in m["sonde"])
            reg = pensa(pr, P_REGOLE.format(episodi=testo_episodi_att(m, att)))
            rt = pensa(pr, I.P_RAG_THINK.format(episodi=ep, sonde=sonde))
            sp = m["sonde"][m["chiave"]]["specie"]
            paura = {s["desc"]: secco(pr, P_PAURA.format(episodi=ep, animale=s["desc"]), 120)
                     for s in m["sonde"] if s["specie"] == sp} if not m["rimescola"] else {}
            C["mondi"][chiave] = {"regole": reg, "rag_think": rt, "paura": paura}
            log(f"4B {chiave}: {round(time.time() - t0)} s, token {pr.token_generati}")
        C["token_4b"] = pr.token_generati
        fc.write_text(json.dumps(C, ensure_ascii=False, indent=1), encoding="utf-8")
        del pr
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    perc, mappa = C["perc"], C["mappa"]
    att = {d: attributi(perc, mappa, d) for d in descs}
    sep = separazione(perc, mappa, descs, vero)
    log(f"PERCEZIONE separa (accuratezza, caratteristica): {sep}; gruppi: "
        + "; ".join(f"{k}: {sorted(set(v.values()))}" for k, v in mappa.items() if len(set(v.values())) < len(v)))
    lm = LM(trova(I.MODELLO))
    strato = (2 * lm.m.config.num_hidden_layers) // 3
    righe = []
    for m in mondi:
        chiave = f"{m['tipo']}_{m['seme']}"
        cm = C["mondi"][chiave]
        regole = leggi_regole(cm["regole"][1], mappa)
        r = {"mondo": chiave, "controllo": m["rimescola"], "base_p": statistics.mean(e["morde"] for e in m["episodi"])}
        s = braccio_simb(m, regole, att)
        r.update({"IPOTESI_SIMB": s["pred"], "ipotesi": s["ipotesi"], "n_regole": s["n_regole"],
                  "vera_proposta": s["vera_proposta"], "vera_top3": s["vera_top3"], "testo_regole": cm["regole"][1][:1500]})
        rt = cm["rag_think"]
        r["RAG_THINK"] = braccio_rag(lm, m, (rt[0] + "\n" + rt[1]).strip())
        r["RAG"] = braccio_rag(lm, m)
        r["KNN"] = braccio_knn(lm, m, strato)
        r["BASE"] = [r["base_p"]] * len(m["sonde"])
        r["vero"], r["chiave"], r["nuove"], r["paura"] = m["vero"], m["chiave"], m["nuove"], cm["paura"]
        righe.append(r)
        if not m["rimescola"]:
            log(f"{chiave}: Brier " + ", ".join(f"{b} {brier(r[b], m['vero']):.3f}" for b in
                                                ("IPOTESI_SIMB", "RAG_THINK", "RAG", "KNN", "BASE"))
                + f"; chiave {r['IPOTESI_SIMB'][m['chiave']]:.2f}; regole lette {s['n_regole']}; vera proposta "
                  f"{s['vera_proposta']}, top3 {s['vera_top3']}; top {s['ipotesi'][:2]}")
        else:
            log(f"{chiave} RIMESCOLATO: top {s['ipotesi'][0]}")
    veri = [r for r in righe if not r["controllo"]]
    bracci = ("IPOTESI_SIMB", "RAG_THINK", "RAG", "KNN", "BASE")
    br = {b: [brier(r[b], r["vero"]) for r in veri] for b in bracci}
    chiave = {b: round(statistics.mean((r[b][r["chiave"]] > 0.5) == r["vero"][r["chiave"]] for r in veri), 3) for b in bracci}
    diff, ic = bootstrap_diff(br["RAG_THINK"], br["IPOTESI_SIMB"])
    top3 = statistics.mean(r["vera_top3"] for r in veri)
    cong = [r for r in veri if r["mondo"].startswith(("cane_acceso", "gatto_tenue"))]
    ch_c = statistics.mean((r["IPOTESI_SIMB"][r["chiave"]] > 0.5) == r["vero"][r["chiave"]] for r in cong) if cong else 0
    passa = diff >= 0.05 and ic[0] > 0 and ch_c >= 0.70 and top3 >= 0.5
    out = {"hash_prompt": HASH2, "think": THINK, "fine": FINE, "percezione_separa": sep, "mappa": mappa,
           "brier": {b: round(statistics.mean(v), 3) for b, v in br.items()}, "chiave": chiave,
           "vantaggio_su_RAG_THINK": diff, "ic95": ic, "vera_top3": top3, "passa": passa,
           "secondi": round(time.time() - t0), "mondi": righe}
    (QUI / "risultati_ipotesi2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"ESITO IPOTESI2: Brier {out['brier']}; chiave giusta {chiave}; regola vera fra le prime 3 {top3}")
    log(f"ESITO IPOTESI2: vantaggio su RAG col thinking {diff} IC95 {ic}; VERDETTO {'PASSA' if passa else 'NON PASSA'}")
    log(f"FINE in {out['secondi']} s")


if __name__ == "__main__":
    main()
