# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Esperimento 3: i cassetti della memoria (albero di LoRA + indice ippocampale).

Uso (dalla cartella BRAIN\\esperimento3, con il venv del progetto\\.venv-training):
    python esperimento3.py --fase tutto            # dati -> generici -> sonni -> valuta -> riepilogo
    python esperimento3.py --fase valuta           # rifa' solo le prove (adapter gia' salvati)
    python esperimento3.py --fase tutto --episodi 12   # criterio 1: rilancio con 48 episodi

Condizioni: M0, M0-RAG, M1 monolite, M2o rami+oracolo, M2r rami+indice, M2c rami+centroide,
M2k rami automatici (k-means), M3 radice mielinizzata (replay), M3f fusione lineare dei rami, M4 ramo potato -> scaffale.
"""
import argparse
import json
import time

import torch

import config as C
import genera_dati
from comune import (carica_adapters, carica_base, carica_json, genera, log, perplessita, prompt_chat,
                    salva_json, sonno)
from indice import IndiceIppocampale, RouterCentroide, assegna_online, kmeans, purezza
from valuta import prova

DOMANDE_GENERICHE = [
    "Spiega in due frasi cos'e' la gravita'.", "Come si prepara un te' caldo?", "Cos'e' un numero primo?",
    "Dammi un consiglio per dormire meglio.", "Qual e' la capitale della Francia?", "Che cos'e' la fotosintesi?",
    "Descrivi un gatto in tre frasi.", "Come si calcola l'area di un rettangolo?", "Perche' il cielo e' azzurro?",
    "Scrivi una breve poesia sull'autunno.", "Che differenza c'e' tra meteo e clima?", "Cos'e' un vulcano?",
    "Come funziona un frigorifero, in breve?", "Dammi tre idee per una cena veloce.", "Chi era Leonardo da Vinci?",
    "Cos'e' l'inflazione?", "Come si saluta in inglese?", "Spiega cos'e' una variabile in programmazione.",
    "Quanti giorni ha un anno bisestile?", "Cosa serve per piantare un albero?", "Che cos'e' la memoria a breve termine?",
    "Riassumi la trama di Cappuccetto Rosso.", "Cos'e' l'energia solare?", "Come si fa il bucato a mano?",
    "Perche' e' importante bere acqua?", "Che cos'e' un'orchestra?", "Descrivi il mare d'inverno.",
    "Cos'e' un triangolo equilatero?", "Come si scrive una lettera formale?", "Cosa mangiano le api?",
]


def ramo_di(ep):
    return f"ramo_{ep['area']}"


# ------------------------------------------------------------------ fasi ------
def fase_dati(n):
    eps = genera_dati.genera(n, C.SEME)
    salva_json("dati.json", eps)
    caldi = [e["id"] for e in eps if e["cassetto"] == "caldo"]
    log(f"Dati: {len(eps)} episodi, {sum(len(e['sonno']) for e in eps)} esempi di sonno, caldi={caldi}")


def fase_generici(tok, base):
    """Replay di mantenimento: testo generico prodotto dal modello stesso PRIMA di ogni sonno."""
    testi, _ = genera(tok, base, [prompt_chat(tok, q) for q in DOMANDE_GENERICHE], max_nuovi=120)
    salva_json("generici.json", list(zip(DOMANDE_GENERICHE, testi)))
    log(f"Generici: {len(testi)} risposte auto-generate per il replay")


def fase_sonni(tok, base):
    eps = carica_json("dati.json")
    gen = [tuple(x) for x in carica_json("generici.json")]
    stat = []
    # M1: un solo LoRA per tutto
    tutti = [tuple(x) for e in eps for x in e["sonno"]]
    base, s = sonno(tok, base, tutti, "monolite", C.RANK_MONOLITE, gen)
    stat.append(s)
    # M2: un ramo per area
    for area in genera_dati.AREE:
        es = [tuple(x) for e in eps if e["area"] == area for x in e["sonno"]]
        base, s = sonno(tok, base, es, f"ramo_{area}", C.RANK_RAMO, gen)
        stat.append(s)
    # M3: radice mielinizzata = replay degli episodi caldi
    caldi = [tuple(x) for e in eps if e["cassetto"] == "caldo" for x in e["sonno"]]
    base, s = sonno(tok, base, caldi, "radice", C.RANK_RADICE, gen)
    stat.append(s)
    # M2e: un LoRA per episodio (separazione dei pattern, come l'ippocampo): tetto per l'interferenza intra-area
    for e in eps:
        base, s = sonno(tok, base, [tuple(x) for x in e["sonno"]], f"ep_{e['id']}", C.RANK_EPISODIO, gen)
        stat.append(s)
    # Rami AUTOMATICI (2026-11-26): k-means sui vettori degli episodi, un ramo per gruppo.
    from comune import vettori
    from indice import kmeans
    lab = kmeans(vettori(tok, base, [e["racconto"] for e in eps]), len(genera_dati.AREE))
    for e, l in zip(eps, lab):
        e["gruppo"] = f"auto_{l}"
    salva_json("dati.json", eps)
    pur = purezza([e["gruppo"] for e in eps], [e["area"] for e in eps])
    log(f"Rami automatici: purezza {pur:.2f} rispetto alle aree vere")
    if pur < 1.0:          # se ritrova esattamente le aree, M2k = M2o con altri nomi: 4 sonni risparmiati
        for gname in sorted({e["gruppo"] for e in eps}):
            es = [tuple(x) for e in eps if e["gruppo"] == gname for x in e["sonno"]]
            base, s = sonno(tok, base, es, gname, C.RANK_RAMO, gen)
            stat.append(s)
    salva_json("sonni.json", stat)
    return base


def fase_valuta(tok, base):
    eps = carica_json("dati.json")
    rami = [f"ramo_{a}" for a in genera_dati.AREE]
    vram0 = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0

    # Indice e router si costruiscono sul modello base, prima di iniettare gli adapter.
    indice = IndiceIppocampale(tok, base, eps, ramo_di)
    centroide = RouterCentroide(tok, base, {r: [x[0] for e in eps if ramo_di(e) == r for x in e["sonno"]]
                                            for r in rami})
    pur = purezza([e["gruppo"] for e in eps], [e["area"] for e in eps])
    log(f"Raggruppamento automatico (k-means sui vettori degli episodi): purezza={pur:.2f}")
    # Alternativa 'come il cervello': schemi + vivaio della novita', episodi in ordine di tempo (nessun addestramento)
    ordine = sorted(range(len(eps)), key=lambda i: int(eps[i]["id"].split("_")[1]))   # simula l'arrivo nel tempo
    online = {}
    # run 1: i vettori medi grezzi hanno coseno > 0.98 tra tutti i racconti (anisotropia): un solo ramo.
    # Si centrano (si toglie il vettore medio) prima del confronto.
    Vc = torch.nn.functional.normalize(indice.V - indice.V.mean(0, keepdim=True), dim=-1)
    for soglia in (0.2, 0.3, 0.4, 0.5, 0.6):
        lo = assegna_online(Vc, ordine, soglia)
        dentro = [(l, e["area"]) for l, e in zip(lo, eps) if l >= 0]
        online[soglia] = {"rami": len({l for l, _ in dentro}), "nel_vivaio": lo.count(-1),
                          "purezza": round(purezza([l for l, _ in dentro], [a for _, a in dentro]), 2) if dentro else None}
    log(f"Rami online (schemi + novita'): {online}")

    auto = sorted({e["gruppo"] for e in eps}) if (C.DIR_ADAPTER / f"auto_0").exists() else []
    indice_auto = IndiceIppocampale(tok, base, eps, lambda e: e["gruppo"]) if auto else None
    episodici = [f"ep_{e['id']}" for e in eps]
    model = carica_adapters(base, ["monolite", *rami, "radice", *auto, *episodici])
    caldi_rami = sorted({ramo_di(e) for e in eps if e["cassetto"] == "caldo"})
    # "cat" = somma esatta dei delta dei rami (rank 8 x n); "linear" mescolerebbe A e B di rami diversi
    model.add_weighted_adapter(caldi_rami, [1.0] * len(caldi_rami), "fusione", combination_type="cat")
    # run 1: la somma piena dei rami portava la perplessita' a ~1000. Variante a delta mediati (peso 1/n).
    model.add_weighted_adapter(caldi_rami, [1.0 / len(caldi_rami)] * len(caldi_rami), "fusione_media",
                               combination_type="cat")

    # Il router lavora sempre sul modello base (adapter spenti).
    def instrada(router, domanda, **kw):
        with model.disable_adapter():
            return router.instrada(domanda, **kw)

    def piano_m2r(ep, d, usa_tempo=True):
        r = instrada(indice, d["domanda"], usa_tempo=usa_tempo)
        cand = [(r["ramo"], None)] + ([(r["secondo"], None)] if r["margine"] < C.MARGINE_MIN and r["secondo"] else [])
        return cand, {"ramo_atteso": ramo_di(ep), "ramo_router": r["ramo"], "margine": r["margine"],
                      "coseno_max": round(r["coseno_max"], 3)}

    def piano_m2k(ep, d):
        r = instrada(indice_auto, d["domanda"])
        cand = [(r["ramo"], None)] + ([(r["secondo"], None)] if r["margine"] < C.MARGINE_MIN and r["secondo"] else [])
        return cand, {"ramo_atteso": ep["gruppo"], "ramo_router": r["ramo"], "margine": r["margine"]}

    def piano_m2c(ep, d):
        r = instrada(centroide, d["domanda"])
        return [(r["ramo"], None)], {"ramo_atteso": ramo_di(ep), "ramo_router": r["ramo"]}

    def piano_m4(ep, d, adapter="radice"):
        with model.disable_adapter():
            i = indice.cerca(d["domanda"])[0][0]
        return [(adapter, eps[i]["racconto"])], {"episodio_recuperato": eps[i]["id"],
                                                 "recupero_ok": int(eps[i]["id"] == ep["id"])}

    caldo = lambda e: e["cassetto"] == "caldo"
    fredda = lambda e: e["area"] == C.AREA_FREDDA
    piani = [
        ("M0", lambda ep, d: ([(None, None)], {}), None),
        ("M0-RAG", lambda ep, d: ([(None, ep["racconto"])], {}), None),
        ("M1", lambda ep, d: ([("monolite", None)], {}), None),
        ("M2o", lambda ep, d: ([(ramo_di(ep), None)], {}), None),
        ("M2r", piano_m2r, None),
        ("M2r-solotesto", lambda ep, d: piano_m2r(ep, d, usa_tempo=False), None),
        ("M2c", piano_m2c, None),
        ("M2e-episodio-oracolo", lambda ep, d: ([(f"ep_{ep['id']}", None)], {}), None),
        # M3 su TUTTI gli episodi: sui caldi si misura la promozione, su tiepidi/freddi cosa si perde
        ("M3-radice", lambda ep, d: ([("radice", None)], {}), None),
        ("M3f-fusione", lambda ep, d: ([("fusione", None)], {}), caldo),
        ("M3f-fusione-media", lambda ep, d: ([("fusione_media", None)], {}), caldo),
        ("M4-sport-scaffale", piano_m4, fredda),
        ("M4-sport-scaffale-base", lambda ep, d: piano_m4(ep, d, adapter=None), fredda),
        ("M4-sport-ramo", lambda ep, d: ([(ramo_di(ep), None)], {}), fredda),
    ]
    if auto:
        piani += [("M2k-auto-oracolo", lambda ep, d: ([(ep["gruppo"], None)], {}), None),
                  ("M2k-auto-indice", piano_m2k, None)]
    tutte, riepilogo = [], {"purezza_kmeans": pur, "rami_online": online}
    for nome, piano, filtro in piani:
        righe, s = prova(nome, tok, model, eps, piano, filtro or (lambda e: True))
        tutte += righe
        riepilogo[nome] = s
        salva_json("risposte.json", tutte)          # salvataggio incrementale

    ppl = {}
    with model.disable_adapter():
        ppl["base"] = perplessita(tok, model)
    for ad in ["monolite", *rami, "radice", "fusione", "fusione_media", *auto]:      # (gli episodici r=2 si saltano: 16 valori inutili)
        model.set_adapter(ad)
        ppl[ad] = perplessita(tok, model)
    riepilogo["perplessita"] = ppl
    riepilogo["vram_picco_gb"] = round(max(vram0, torch.cuda.max_memory_allocated() / 2**30)
                                       if torch.cuda.is_available() else 0, 2)
    log(f"Perplessita': {ppl}")
    salva_json("riepilogo.json", riepilogo)
    return riepilogo


def bootstrap(righe, c1, c2, tipo="racconto", chiave="esatto", n=2000, filtro=None):
    """Differenza c2 - c1 appaiata per episodio, con intervallo al 95% (bootstrap sugli episodi)."""
    import random
    per = {}
    for r in righe:
        if r["tipo"] == tipo and chiave in r["punti"] and (filtro is None or r["cassetto"] == filtro):
            per.setdefault((r["cond"], r["ep"]), []).append(r["punti"][chiave])
    eps = sorted({e for (c, e) in per if c == c1} & {e for (c, e) in per if c == c2})
    if not eps:
        return None
    m = lambda c, e: sum(per[(c, e)]) / len(per[(c, e)])
    d = [m(c2, e) - m(c1, e) for e in eps]
    rng = random.Random(0)
    boot = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n))
    return round(100 * sum(d) / len(d)), round(100 * boot[int(0.025 * n)]), round(100 * boot[int(0.975 * n)])


def fase_riepilogo():
    R, Rr = carica_json("riepilogo.json"), carica_json("risposte.json")
    g = lambda c, k: R.get(c, {}).get(k)
    righe = ["| Condizione | Racconto esatto | Falsi ricordi | Prima/dopo (adiac. / lontani) | Senza data | Trappola | Vera | Router ok |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in [k for k in R if k.startswith("M")]:
        righe.append(f"| {c} | {g(c, 'racconto|esatto')} | {g(c, 'racconto|falsi')} | {g(c, 'prima|esatto')} "
                     f"({g(c, 'prima|adiacenti')} / {g(c, 'prima|lontani')}) | {g(c, 'senza_data|esatto')} | "
                     f"{g(c, 'trappola|esatto')} | {g(c, 'vera|esatto')} | {g(c, 'router|ramo_ok')} |")
    fmt = lambda b: "n/d" if b is None else f"{b[0]:+d} punti [IC95 {b[1]:+d}, {b[2]:+d}]"
    ppl = R["perplessita"]
    rag = g("M0-RAG", "racconto|esatto") or 1e-9
    criteri = [
        "1. Interferenza (rami vs monolite), racconto: " + fmt(bootstrap(Rr, "M1", "M2o"))
        + "; prima/dopo: " + fmt(bootstrap(Rr, "M1", "M2o", "prima"))
        + "; falsi ricordi: " + fmt(bootstrap(Rr, "M1", "M2o", chiave="falsi"))
        + ". Tetto un-LoRA-per-episodio (M2e - M1): " + fmt(bootstrap(Rr, "M1", "M2e-episodio-oracolo"))
        + ". Soglia: +10 con IC sopra 0; sotto +5 -> rilanciare con --episodi 12.",
        "2. Router: ramo giusto " + str(g("M2r", "router|ramo_ok")) + " (solo testo " + str(g("M2r-solotesto", "router|ramo_ok"))
        + ", centroide " + str(g("M2c", "router|ramo_ok")) + "); M2r - M2o: " + fmt(bootstrap(Rr, "M2o", "M2r"))
        + ". Nota: con dati sintetici il routing e' facile, vale come controllo.",
        "3. Mielinizzazione sui caldi (radice - ramo): " + fmt(bootstrap(Rr, "M2o", "M3-radice", filtro="caldo"))
        + "; cosa perde sui freddi: " + fmt(bootstrap(Rr, "M2o", "M3-radice", filtro="freddo"))
        + f"; fusione cat sui caldi: " + fmt(bootstrap(Rr, "M2o", "M3f-fusione", filtro="caldo"))
        + f"; ppl radice {ppl.get('radice')} vs monolite {ppl.get('monolite')} vs base {ppl.get('base')}",
        f"4. Potatura: scaffale con radice / M0-RAG = {(g('M4-sport-scaffale', 'racconto|esatto') or 0) / rag:.2f}, "
        f"con base = {(g('M4-sport-scaffale-base', 'racconto|esatto') or 0) / rag:.2f} (soglia 0.80)",
        f"Rami automatici: purezza {R['purezza_kmeans']:.2f}; online: {R.get('rami_online')}",
    ]
    testo = "# Esperimento 3: riepilogo\n\n" + "\n".join(righe) + "\n\nPerplessita': " + json.dumps(ppl) + \
            f"\n\nVRAM picco: {R.get('vram_picco_gb')} GB\n\n## Criteri\n\n" + "\n".join(f"- {c}" for c in criteri) + "\n"
    (C.DIR_RISULTATI / "RIEPILOGO.md").write_text(testo, encoding="utf-8")
    log(testo)


def fase_prova(tok, base):
    """Pre-volo (pochi minuti): 1 sonno breve, caricamento, fusione cat, generazione, vettori, ppl.
    Scopre subito errori di API prima di spendere un'ora di GPU."""
    passi = C.PASSI
    C.PASSI = 5; epoche, C.EPOCHE = C.EPOCHE, None
    eps = genera_dati.genera(1, C.SEME)[:2]
    ppl0 = perplessita(tok, base)
    for e in eps:
        base, _ = sonno(tok, base, [tuple(x) for x in e["sonno"]], f"prova_{e['id']}", 2)
    ppl1 = perplessita(tok, base)
    log(f"Prova: ppl base prima {ppl0} / dopo i sonni {ppl1} (devono coincidere: niente adapter rimasti attaccati)")
    idx = IndiceIppocampale(tok, base, eps, ramo_di)
    model = carica_adapters(base, [f"prova_{e['id']}" for e in eps])
    model.add_weighted_adapter([f"prova_{e['id']}" for e in eps], [1.0, 1.0], "prova_fusione", combination_type="cat")
    with model.disable_adapter():
        log(f"Prova: router -> {idx.instrada(eps[0]['test'][0]['domanda'])}")
    model.set_adapter("prova_fusione")
    t, h = genera(tok, model, [prompt_chat(tok, eps[0]["test"][0]["domanda"])])
    log(f"Prova: risposta {t[0]!r}, entropia {h[0]:.3f}. Pre-volo OK.")
    C.PASSI = passi; C.EPOCHE = epoche


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", default="tutto",
                    choices=["prova", "dati", "generici", "sonni", "valuta", "riepilogo", "tutto"])
    ap.add_argument("--episodi", type=int, default=C.EPISODI_PER_AREA, help="episodi per area")
    ap.add_argument("--seme", type=int, default=C.SEME, help="seme di dati e addestramento (consigliati 3 semi)")
    a = ap.parse_args()
    C.SEME = a.seme
    C.DIR_RISULTATI = C.DIR_ESP / f"risultati_e{a.episodi}_s{a.seme}"
    C.DIR_ADAPTER = C.DIR_ESP / f"adapter_e{a.episodi}_s{a.seme}"
    t0 = time.time()
    log(f"=== Esperimento 3, fase {a.fase}, {a.episodi} episodi per area, seme {a.seme} ===")
    if a.fase in ("dati", "tutto"):
        fase_dati(a.episodi)
    if a.fase in ("prova", "generici", "sonni", "valuta", "tutto"):
        tok, base = carica_base()
        if a.fase == "prova":
            fase_prova(tok, base)
        if a.fase in ("generici", "tutto"):
            fase_generici(tok, base)
        if a.fase in ("sonni", "tutto"):
            base = fase_sonni(tok, base)
        if a.fase in ("valuta", "tutto"):
            fase_valuta(tok, base)
    if a.fase in ("riepilogo", "tutto"):
        fase_riepilogo()
    log(f"=== Fine, {(time.time() - t0) / 60:.1f} minuti ===")


if __name__ == "__main__":
    main()
