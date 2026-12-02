"""Sonno "indizi vari" (30/11/2026): il cassetto impara ad aprirsi con indizi diversi (completamento, come CA3).

Come LORA_EP di prove_slot.py (un LoRA per episodio non di routine del giorno 9, stessi passi, rank, lr, ripasso),
ma gli indizi del sonno non sono solo data e ora: 3 indizi con data/ora (come prima) + le domande scritte di notte
dal Qwen3-1.7B (chiavi_Qwen3-1.7B.json, mai le domande di prova) + il titolo + un pezzo di un fatto.
Pensiero e risposta come prima ("Ripenso a ... <testo>", poi i fatti).

Fasi:
  --fase sonno   un cassetto per processo (esce con 10 finche' ne mancano: la memoria GPU cresce su Windows)
  --fase prova --prefisso g9_EPV|g9_EP   con pensiero; per ogni domanda vera di g9: cassetto giusto (oracolo) e
                 cassetto scelto dall'indice (Qwen3-Embedding sul testo); 7 domande con un cassetto sbagliato;
                 5 domande mai accadute col cassetto scelto dall'indice. Misura fatti ricordati ed episodio riconosciuto.
                 --solo_oracolo: solo le 14 vere col cassetto giusto (confronto con i vecchi cassetti).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent))
sys.path.insert(0, str(QUI))
import importanza as IM                      # noqa: E402
from importanza import C, CP, DI, FM, log    # noqa: E402
import indice_senza_data as ISD              # noqa: E402

PASSI = 40


def episodi(G, g=9):
    return [e for e in G[g]["episodi"] if e["famiglia"] != "D"]


def nome_cassetto(g, seme, eid):
    return f"g{g}_EPV_{eid}" if seme == 1 else f"g{g}_EPV{seme}_{eid}"


def indizi_vari(e, chiavi):
    dom = [r.split(":", 1)[1].strip() for r in ISD.pulisci(chiavi.get(e["id"], "")).splitlines()
           if r.startswith("Domanda")]
    dom = [d for d in dom if d.endswith("?") and len(d.split()) >= 4]   # niente domande troncate
    pezzi = []
    for fatto in e["fatti"][:2]:
        f = fatto.split()
        pezzi.append(f"Mi torna in mente: {' '.join(f[: max(3, len(f) // 2)])}... Cosa era successo?")
    return dom[:3] + [f"Ripensa a: {e['titolo']}."] + pezzi


def coppie(tok, G, e, chiavi):
    base = [FM.ex_episodio(G, e, k) for k in range(3)]
    out = list(base)
    for q in indizi_vari(e, chiavi):
        out.append({**base[0], "domanda": q})
    return [IM.FM_coppia(tok, x) for x in out]


def fase_sonno(g, seme):
    tok, base = CP.carica_base(C.CARTELLA_MODELLI, C.NOME_MODELLO)
    G = IM.carica_diario()
    chiavi = json.loads((QUI / "chiavi_Qwen3-1.7B.json").read_text(encoding="utf-8"))
    gen = IM.generici(tok, base)
    rip, _ = CP.tokenizza_coppie(tok, [tuple(c) for c in gen], C.MAX_LEN)
    for e in episodi(G, g):
        nome = nome_cassetto(g, seme, e["id"])
        if CP.percorso_adapter(C.DIR_ADAPTER, nome).exists():
            continue
        cp = coppie(tok, G, e, chiavi)
        log(f"sonno {nome}: {len(cp)} indizi, es. {[c[0][-90:] for c in cp[3:5]]}")
        dati, _ = CP.tokenizza_coppie(tok, cp, C.MAX_LEN)
        k = C.ESEMPI_DIARIO_PER_PASSO
        rng = random.Random(DI.h("ep", e["id"]) + seme - 1)
        seq = [([i % len(dati) for i in range(p * k, p * k + k)], [rng.randrange(len(rip)) for _ in range(k)])
               for p in range(PASSI)]
        t0 = time.time()
        CP.sonno(tok, base, dati, rip, seq, nome, C.DIR_ADAPTER, rank=C.RANK, alpha=C.ALPHA, dropout=C.DROPOUT,
                 lr=C.LR, micro=2, taglio=C.TAGLIO, seme=seme)
        log(f"sonno {nome} fatto in {time.time() - t0:.0f} s")
        if any(not CP.percorso_adapter(C.DIR_ADAPTER, nome_cassetto(g, seme, x["id"])).exists() for x in episodi(G, g)):
            raise SystemExit(10)
    log("tutti i cassetti EPV pronti")


def fase_prova(prefisso, solo_oracolo, g=9, seme=1, leggera=False, solo_mai=False):
    G = IM.carica_diario()
    eps = episodi(G, g)
    byid = {e["id"]: e for e in eps}
    D = ISD.DOMANDE[f"g{g}"]
    emb = ISD.embedder()                      # indice: domanda vs testo (solo i 7 episodi con cassetto)
    Eq = emb([q for _, q in D["vere"]] + D["mai"], query=True)
    Et = emb([e["testo"] for e in eps])
    scelto = [eps[int((Et @ v).argmax())]["id"] for v in Eq]
    del emb
    IM.libera_gpu()
    rng = random.Random(7)
    prove = []
    for k, (i, q) in enumerate([] if solo_mai else D["vere"]):
        prove.append({"q": q, "ep": i, "cassetto": i, "tipo": "oracolo"})
        if not solo_oracolo:
            if not leggera:
                prove.append({"q": q, "ep": i, "cassetto": scelto[k], "tipo": "indice"})
            if k % 2 == 0:
                prove.append({"q": q, "ep": i, "cassetto": rng.choice([x for x in byid if x != i]), "tipo": "sbagliato"})
    if not solo_oracolo:                       # anche in --leggera (corretto 30/11: prima le saltava)
        for k, q in enumerate(D["mai"][:5]):
            prove.append({"q": q, "ep": None, "cassetto": scelto[len(D["vere"]) + k], "tipo": "mai"})
    tok, base = CP.carica_base(C.CARTELLA_MODELLI, C.NOME_MODELLO)
    righe = []
    for cid in byid:
        mie = [p for p in prove if p["cassetto"] == cid]
        if not mie:
            continue
        m = CP.carica_adapter(base, C.DIR_ADAPTER, f"{prefisso}_{cid}" if prefisso == "g9_EP" else nome_cassetto(g, seme, cid))
        for p in mie:
            t0 = time.time()
            o = CP.genera(tok, m, [CP.prompt_chat(tok, p["q"], pensiero=True)], max_nuovi=C.TETTO_PENSIERO_TEST,
                          batch=1, campiona=False, pensiero=True, seme=3000)[0]
            pq = set(DI.parole(p["q"]))
            pt = set(DI.parole(o["testo"])) - pq
            e = byid[p["ep"]] if p["ep"] else byid[cid]     # per sbagliato/mai: quanto racconta il SUO episodio
            ric, quota = IM.episodio_riconosciuto(G, g, e, o["testo"], pq)
            ric_c, _ = IM.episodio_riconosciuto(G, g, byid[cid], o["testo"], pq)
            righe.append({**p, "fatti": len(e["fatti"]), "fatti_ricordati": sum(IM.passa(f, pt) for f in e["fatti"]),
                          "riconosciuto": ric, "racconta_il_cassetto": ric_c, "quota": quota,
                          "sec": round(time.time() - t0, 1), "testo": o["testo"][-1200:]})
            log(f"{p['tipo']:9s} {p['ep']} su {cid}: fatti {righe[-1]['fatti_ricordati']}/{righe[-1]['fatti']}, "
                f"riconosciuto {ric}, racconta il cassetto {ric_c}, {righe[-1]['sec']} s")
        base = m.unload()
        if hasattr(base, "peft_config"):
            del base.peft_config
    for t in ("oracolo", "indice", "sbagliato", "mai"):
        v = [r for r in righe if r["tipo"] == t]
        if v:
            log(f"g{g} seme {seme} {prefisso} {t}: fatti {sum(r['fatti_ricordati'] for r in v)}/{sum(r['fatti'] for r in v)}, "
                f"riconosciuti {sum(r['riconosciuto'] for r in v)}/{len(v)}, "
                f"racconta il cassetto {sum(r['racconta_il_cassetto'] for r in v)}/{len(v)}")
    nome = f"prova_{prefisso}{'_oracolo' if solo_oracolo else ''}.json" if (g, seme) == (9, 1) else f"prova_g{g}_s{seme}.json"
    if solo_mai:
        nome = f"prova_g{g}_s{seme}_mai.json"
    (QUI / nome).write_text(json.dumps(righe, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--fase", choices=["sonno", "prova"], required=True)
    a.add_argument("--prefisso", default="g9_EPV")
    a.add_argument("--solo_oracolo", action="store_true")
    a.add_argument("--solo_mai", action="store_true", help="solo le domande mai accadute, cassetto scelto dall'indice")
    a.add_argument("--giorno", type=int, default=9)
    a.add_argument("--seme", type=int, default=1)
    a.add_argument("--leggera", action="store_true", help="solo cassetto giusto e cassetto sbagliato")
    a = a.parse_args()
    CP.imposta_log(f"sonno_indizi_{a.fase}", C.DIR_LOG)
    fase_sonno(a.giorno, a.seme) if a.fase == "sonno" else fase_prova(a.prefisso, a.solo_oracolo, a.giorno, a.seme, a.leggera, a.solo_mai)


if __name__ == "__main__":
    main()
