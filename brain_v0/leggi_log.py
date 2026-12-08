# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# Legge i log di brAIn (dati/log/*.jsonl) e li stampa in modo leggibile. Uso: python leggi_log.py [giorno AAAA-MM-GG]
import os, sys, json, glob
QUI = os.path.dirname(os.path.abspath(__file__))
cart = os.path.join(os.environ.get("BRAIN_DATI", os.path.join(QUI, "dati")), "log")
files = [os.path.join(cart, sys.argv[1] + ".jsonl")] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(cart, "*.jsonl")))
tot = dict(chat=0, su=0, giu=0, sec=0.0)
for f in files:
    print(f"===== {os.path.basename(f)} =====")
    for r in map(json.loads, open(f, encoding="utf-8")):
        t = r["tipo"]
        if t == "chat":
            tot["chat"] += 1; tot["sec"] += r["secondi"]
            print(f"\n[{r['ora']}] TU: {r['domanda']}" + (f"  (+{r['immagine']})" if r.get("immagine") else ""))
            for x in r.get("ricordi_richiamati") or []:
                print(f"   ricordo richiamato: {x[:120]}")
            if r.get("lezioni"):
                print(f"   lezioni attive: {len(r['lezioni'])}")
            print(f"   brAIn ({r['secondi']} s, {r['parole_risposta']} parole{', ha caricato il modello' if r.get('caricato_modello') else ''}): {r['risposta'][:300]}")
        elif t == "sensazione":
            tot["su" if r["valenza"] > 0 else "giu"] += 1
            print(f"   {'👍' if r['valenza'] > 0 else '👎'} su #{r['evento_id']}")
        elif t == "notte":
            print(f"\n[{r['ora']}] NOTTE: {r['episodi']} episodi, {r['lezioni']} lezioni, {r['sepolti']} sepolti, {r['secondi']} s")
            for x in r.get("ricordi_nuovi", []):
                print(f"   + {x['tipo']} (imp {x['importanza']}): {x['testo'][:200]}")
        else:
            print(f"[{r['ora']}] {t} {json.dumps({k: v for k, v in r.items() if k not in ('ora', 'tipo')}, ensure_ascii=False)}")
if tot["chat"]:
    print(f"\nTOTALE: {tot['chat']} scambi, tempo medio {tot['sec'] / tot['chat']:.1f} s, 👍 {tot['su']}, 👎 {tot['giu']}")
