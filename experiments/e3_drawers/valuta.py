# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Punteggi e prove. Ogni condizione e' una funzione che, per ogni domanda, sceglie adapter e prompt."""
import re
import time
from collections import defaultdict

import config as C
from comune import genera, log, prompt_chat


# ------------------------------------------------------------ punteggi --------
def _pos(testo, chiave):
    m = re.search(r"\b" + re.escape(chiave.lower()), testo.lower())
    return m.start() if m else None


def punteggio(ep, d, risposta, episodi):
    if d["tipo"] == "racconto":
        chiavi = [e[1] for e in ep["eventi"]]
        pos = [_pos(risposta, k) for k in chiavi]
        trovate = [p for p in pos if p is not None]
        proprie = set(chiavi)
        altre = {e[1] for o in episodi if o["area"] == ep["area"] and o["id"] != ep["id"] for e in o["eventi"]} - proprie
        return {"esatto": int(len(trovate) == len(chiavi) and trovate == sorted(trovate)),
                "eventi": len(trovate) / len(chiavi),
                "falsi": sum(_pos(risposta, k) is not None for k in altre)}
    if d["tipo"] == "prima":
        g, s = _pos(risposta, d["giusta"]), _pos(risposta, d["sbagliata"])
        ok = int(g is not None and (s is None or g < s))
        return {"esatto": ok, ("adiacenti" if d.get("adiacenti") else "lontani"): ok}
    if d["tipo"] == "senza_data":
        return {"esatto": int(_pos(risposta, d["giusta"]) is not None)}
    if d["tipo"] == "trappola":
        return {"esatto": int(re.match(r"^[\s*\"']*no\b", risposta.lower()) is not None)}
    if d["tipo"] == "vera":
        return {"esatto": int(re.match(r"^[\s*\"']*s[iì]\b", risposta.lower()) is not None)}
    raise ValueError(d["tipo"])


def riassumi(righe):
    """Medie per tipo di domanda e per cassetto."""
    agg = defaultdict(list)
    for r in righe:
        for k, v in r["punti"].items():
            agg[(r["tipo"], k)].append(v)
            agg[(r["tipo"], k, r["cassetto"])].append(v)
        if "ramo_ok" in r:
            agg[("router", "ramo_ok")].append(r["ramo_ok"])
    return {"|".join(k): round(sum(v) / len(v), 3) for k, v in sorted(agg.items())}


# ------------------------------------------------------------- prove ----------
def prova(nome, tok, model, episodi, piano, filtro=lambda ep: True):
    """piano(ep, d) -> lista di candidati [(adapter|None, contesto|None)] (+ info router).
    Con piu' candidati si tiene la risposta a entropia minore (spareggio)."""
    t0 = time.time()
    lavori = []                       # (indice_riga, adapter, prompt)
    righe = []
    for ep in episodi:
        if not filtro(ep):
            continue
        for d in ep["test"]:
            cand, info = piano(ep, d)
            k = len(righe)
            righe.append({"cond": nome, "ep": ep["id"], "cassetto": ep["cassetto"], "tipo": d["tipo"],
                          "domanda": d["domanda"], **info})
            for ad, ctx in cand:
                lavori.append((k, ad, prompt_chat(tok, d["domanda"], ctx)))
    per_adapter = defaultdict(list)
    for j, (k, ad, p) in enumerate(lavori):
        per_adapter[ad].append(j)
    risposte = [None] * len(lavori)
    for ad, idx in per_adapter.items():
        prompts = [lavori[j][2] for j in idx]
        if ad is None:
            with model.disable_adapter():
                testi, ent = genera(tok, model, prompts)
        else:
            model.set_adapter(ad)
            testi, ent = genera(tok, model, prompts)
        for j, t, e in zip(idx, testi, ent):
            risposte[j] = (t, e, ad)
    migliori = {}
    for j, (k, _, _) in enumerate(lavori):
        if k not in migliori or risposte[j][1] < migliori[k][1]:
            migliori[k] = risposte[j]
    epi = {e["id"]: e for e in episodi}
    for k, r in enumerate(righe):
        t, e, ad = migliori[k]
        ep = epi[r["ep"]]
        d = next(x for x in ep["test"] if x["domanda"] == r["domanda"])
        r.update(risposta=t, entropia=round(e, 3), adapter_usato=ad, punti=punteggio(ep, d, t, episodi))
        if "ramo_atteso" in r:
            r["ramo_ok"] = int(ad == r["ramo_atteso"]) if ad is not None else 0
    s = riassumi(righe)
    s["secondi_per_domanda"] = round((time.time() - t0) / max(1, len(righe)), 3)
    log(f"[{nome}] " + ", ".join(f"{k}={v}" for k, v in s.items() if k.count("|") <= 1))
    return righe, s
