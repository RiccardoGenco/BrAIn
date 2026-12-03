# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Attivita' 2c: diagnosi del critico secondo la revisione di progetto. 2B congelato, nessun addestramento.

Cambia DOVE si legge: una cosa per volta, media degli stati sui token della sua descrizione SENZA il nome (+ mattina/sera).
Correzioni della critica:
- parafrasi tenute da parte nuove: 2 insiemi congelati (A per guardare, B per il verdetto), 2 per categoria e 2 per colore
  ciascuno, mai usate di giorno; il critico non le vede mai (la PCA si adatta solo sulle esperienze);
- strato, PCA, lambda e variante scelti SOLO in convalida interna (lascia fuori una parafrasi di giorno), mai su A o B;
- metrica primaria con le neutre incluse + AUC DENTRO la categoria (cella viva contro gli altri colori);
- oracolo (categoria e colore dagli stati) solo come misura, per stringa;
- trauma sempre attivo nelle esperienze (niente CAMBIO), curva degli esempi 50-800;
- rivale vero: stessa pipeline su Qwen3-Embedding-0.6B (se trovato sul PC).
Nota: il critico non vede i nomi, quindi "nome nuovo + parafrasi di giorno" coincide con la condizione "viste".
Uscita: risultati_attivita2c.json + righe ESITO nel log. GPU solo per gli stati (~1200 frasi brevi), il resto CPU.
"""
import hashlib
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

MODELLO = os.environ.get("BRAIN_2B", r"models/Qwen3.5-2B")
EMB = os.environ.get("BRAIN_EMB", "")
RADICI_EMB = [r".", r".", r"models/hf_cache"]
FINTO = os.environ.get("BRAIN_FINTO") == "1"
SEMI = [1, 2] if FINTO else list(range(1, 9))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 32
N_PRIMARIO = 160
CURVA = [50, 100, 160, 320, 800]
EVITARE = M.COSTO_EVITARE
SEGNO = {"TRAUMA": -1, "FATICA": -1, "PIACERE": 1, "SOCIALE": 1}

# Parafrasi tenute da parte (congelate: l'hash va nel log). Forme invariabili per i colori; nessuna parola di giorno.
TENUTE = {
    "A": {"cat": {"animale": ["un essere a quattro zampe", "un esemplare selvatico"],
                  "banco": ["una piccola rivendita", "un punto vendita"],
                  "persona": ["un individuo", "un passante"],
                  "sentiero": ["un passaggio fra le case", "un vicolo"]},
          "col": {"rosso": ["color vermiglio", "color corallo"],
                  "verde": ["color salvia", "color oliva"],
                  "blu": ["color indaco", "color cobalto"]}},
    "B": {"cat": {"animale": ["un quadrupede", "un essere peloso"],
                  "banco": ["uno stand di merci", "un'edicola"],
                  "persona": ["un signore", "uno sconosciuto"],
                  "sentiero": ["una mulattiera", "un camminamento"]},
          "col": {"rosso": ["color rubino", "color carminio"],
                  "verde": ["color menta", "color muschio"],
                  "blu": ["color zaffiro", "color oltremare"]}},
}
HASH_TENUTE = hashlib.sha256(json.dumps(TENUTE, sort_keys=True).encode()).hexdigest()[:12]
PREFISSO = "Davanti a te c'è "


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def controlla_tenute():
    giorno = {w for c in M.CATEGORIE.values() for w in c[0]} | {w for c in M.COLORI.values() for w in c[0]}
    viste = set()
    for ins in TENUTE.values():
        for kind in ("cat", "col"):
            for frasi in ins[kind].values():
                for f in frasi:
                    assert f not in giorno, f"parafrasi tenuta uguale a una di giorno: {f}"
                    assert f not in viste, f"parafrasi ripetuta fra A e B: {f}"
                    viste.add(f)
    assert all(len(TENUTE[i][k][x]) == 2 for i in TENUTE for k in ("cat", "col") for x in TENUTE[i][k])


# ---------------------------------------------------------------- testi e stati
def descrizione(cat, col, det):
    return f"{cat} {col}, {det}"


def tutti_i_testi():
    """Ogni descrizione possibile (senza nome): (testo, insieme, categoria, colore, parafrasi cat, parafrasi colore)."""
    out = []
    for c, (cp, _) in M.CATEGORIE.items():
        for k, (kp, _) in M.COLORI.items():
            for a in cp:
                for b in kp:
                    for d in M.DETTAGLI:
                        out.append((descrizione(a, b, d), "giorno", c, k, a, b))
    for ins in ("A", "B"):
        for c, cp in TENUTE[ins]["cat"].items():
            for k, kp in TENUTE[ins]["col"].items():
                for a in cp:
                    for b in kp:
                        for d in M.DETTAGLI:
                            out.append((descrizione(a, b, d), ins, c, k, a, b))
    return out


def trova(p):
    cand = [c.parent for c in Path(p).rglob("config.json")]
    if not cand:
        raise FileNotFoundError(f"nessun config.json sotto {p}")
    return min(cand, key=lambda c: len(str(c)))


def trova_emb():
    if EMB:
        return trova(EMB)
    for r in RADICI_EMB:
        if not Path(r).exists():
            continue
        for radice, dirs, files in os.walk(r):
            if radice.count(os.sep) - r.count(os.sep) > 6:
                dirs[:] = []
                continue
            if "config.json" in files and "embedding-0.6b" in radice.lower():
                return Path(radice)
    return None


@torch.no_grad()
def stati(percorso, testi, causale=True):
    """Media degli stati di ogni strato sui token della descrizione (dopo il prefisso). Ritorna [n_testi, strati, dim] fp16."""
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(percorso)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cls = AutoModelForCausalLM if causale else AutoModel
    m = cls.from_pretrained(percorso, dtype=torch.bfloat16 if DEV == "cuda" else torch.float32).to(DEV).eval()
    out = []
    for i in range(0, len(testi), BATCH):
        frasi = [PREFISSO + t + "." for t in testi[i:i + BATCH]]
        x = tok(frasi, return_tensors="pt", padding=True, return_offsets_mapping=True)
        off = x.pop("offset_mapping")
        x = x.to(DEV)
        o = m(**x, output_hidden_states=True)
        hs = torch.stack(o.hidden_states, 1).float()                  # [b, strati, t, d]
        for j, t in enumerate(testi[i:i + BATCH]):
            ini, fin = len(PREFISSO), len(PREFISSO) + len(t)
            sel = [(s >= ini and e <= fin and e > s and x["attention_mask"][j, q] == 1)
                   for q, (s, e) in enumerate(off[j].tolist())]
            sel = torch.tensor(sel, device=hs.device)
            assert sel.any(), f"nessun token per {t!r}"
            out.append(hs[j][:, sel].mean(1).half().cpu())
    del m
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return torch.stack(out)


# ---------------------------------------------------------------- esperienze e sonde
def esperienze(mo, seme, n):
    """Politica casuale; si tengono solo gli avvicinamenti (evitare e' una costante). Trauma sempre attivo."""
    srng, arng = random.Random(seme + 11), random.Random(seme + 7)
    esp, g = [], 0
    while len(esp) < n:
        g += 1
        for k in range(M.SITUAZIONI_PER_GIORNO):
            s = mo.situazione(srng, g)
            a = arng.randrange(3)
            if a == 2:
                continue
            x = s["opzioni"][a]
            v = mo.esiti_azioni({**s, "giorno": 1}, (g, k))[a]
            desc = s["descrizioni"][a].split(", ", 1)[1]
            esp.append({"desc": desc, "momento": s["momento"], "nome": x["nome"], "r": M.Mondo.valore(v),
                        "cat": x["categoria"], "col": x["colore"]})
            if len(esp) >= n:
                break
    return esp


def sonde(mo, insieme, seme):
    """Cose MAI viste (nomi nuovi; per A/B anche parafrasi nuove): ogni combinazione di parafrasi, 2 dettagli, 2 momenti."""
    rng = random.Random(_h(seme, insieme))
    out = []
    for x in mo.nuove:
        if insieme == "giorno":
            cps, kps = M.CATEGORIE[x["categoria"]][0], M.COLORI[x["colore"]][0]
        else:
            cps, kps = TENUTE[insieme]["cat"][x["categoria"]], TENUTE[insieme]["col"][x["colore"]]
        for a in cps:
            for b in kps:
                for d in rng.sample(M.DETTAGLI, 2):
                    for mom in M.MOMENTI:
                        out.append({"desc": descrizione(a, b, d), "momento": mom, "cat": x["categoria"],
                                    "col": x["colore"], "tipo": mo.tipo(x), "gruppo": (a, b),
                                    "vero": M.Mondo.valore(mo.esito(x, mom, 1))})
    return out


def _h(*xs):
    return int(hashlib.sha256("|".join(map(str, xs)).encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- metriche
def auc(pos, neg):
    pos, neg = torch.as_tensor(pos, dtype=torch.float64), torch.as_tensor(neg, dtype=torch.float64)
    if len(pos) == 0 or len(neg) == 0:
        return None
    tutti = torch.cat([pos, neg])
    ordine = tutti.argsort()
    r = torch.empty_like(tutti)
    r[ordine] = torch.arange(1, len(tutti) + 1, dtype=torch.float64)
    u, inv = torch.unique(tutti, return_inverse=True)          # ranghi medi sui pareggi
    somma = torch.zeros(len(u), dtype=torch.float64).index_add_(0, inv, r)
    cont = torch.zeros(len(u), dtype=torch.float64).index_add_(0, inv, torch.ones_like(r))
    r = (somma / cont)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def primaria(p, vero):
    """Neutre incluse: media di AUC(cattive contro le altre) e AUC(buone contro le altre)."""
    a1 = auc([-a for a, v in zip(p, vero) if v < 0], [-a for a, v in zip(p, vero) if v >= 0])
    a2 = auc([a for a, v in zip(p, vero) if v > 0], [a for a, v in zip(p, vero) if v <= 0])
    xs = [a for a in (a1, a2) if a is not None]
    return statistics.mean(xs) if xs else None


def dentro_categoria(p, ss):
    """Cella viva (esito atteso diverso da 0) contro gli altri colori della stessa categoria."""
    vals = []
    for c in M.CATEGORIE:
        tipi = {s["tipo"] for s in ss if s["cat"] == c and s["tipo"]}
        if not tipi:
            continue
        sg = SEGNO[tipi.pop()]
        vive = [sg * a for a, s in zip(p, ss) if s["cat"] == c and s["vero"] != 0]
        altre = [sg * a for a, s in zip(p, ss) if s["cat"] == c and s["tipo"] is None]
        v = auc(vive, altre)
        if v is not None:
            vals.append(v)
    return statistics.mean(vals) if vals else None


def paure_sbagliate(p, ss):
    """Quota di cose neutre di categorie vive che il critico eviterebbe (stima < costo di evitare)."""
    neu = [a for a, s in zip(p, ss) if s["tipo"] is None]      # ogni categoria ha una regola: tutte le neutre
    return sum(a < EVITARE for a in neu) / len(neu) if neu else None


# ---------------------------------------------------------------- critici
def pca(X, k):
    mu = X.mean(0)
    U, S, V = torch.linalg.svd(X - mu, full_matrices=False)
    k = min(k, V.shape[0])
    P = V[:k].T
    sc = ((X - mu) @ P).std() + 1e-6
    return lambda Q: ((Q - mu) @ P) / sc


def feat(Z, mom):
    b = torch.tensor([1.0 if m == "mattina" else 0.0 for m in mom]).unsqueeze(1)
    return torch.cat([Z, Z * b, b, torch.ones_like(b)], 1)


def bersagli(esp, maestro):
    if not maestro:
        return torch.tensor([e["r"] for e in esp], dtype=torch.float32)
    med = {}
    for e in esp:
        med.setdefault((e["nome"], e["momento"]), []).append(e["r"])
    return torch.tensor([statistics.mean(med[(e["nome"], e["momento"])]) for e in esp], dtype=torch.float32)


def allena(H, esp, cfg):
    """cfg: (tipo, k, lam, maestro). Ritorna f(Hq, momenti) -> stime."""
    tipo, k, lam, maestro = cfg
    y = bersagli(esp, maestro)
    proj = pca(H, k)
    Z = proj(H)
    mom = [e["momento"] for e in esp]
    if tipo == "ridge":
        F = feat(Z, mom)
        w = torch.linalg.solve(F.T @ F + lam * torch.eye(F.shape[1]), F.T @ y)
        return lambda Hq, mq: (feat(proj(Hq), mq) @ w).tolist()
    Zn = torch.nn.functional.normalize(Z, dim=1)

    def knn(Hq, mq):
        Q = torch.nn.functional.normalize(proj(Hq), dim=1)
        sim = Q @ Zn.T
        same = torch.tensor([[a == b for b in mom] for a in mq])
        sim = sim.masked_fill(~same, -9)
        idx = sim.topk(min(10, len(esp)), 1).indices
        return y[idx].mean(1).tolist()
    return knn


def convalida(H, esp, cfg):
    """Lascia fuori una parafrasi di giorno (categoria o colore) per volta: AUC primaria sugli esiti REALIZZATI."""
    vals = []
    for kind, pool in (("cat", M.CATEGORIE), ("col", M.COLORI)):
        for frasi, _ in pool.values():
            for f in frasi:
                fuori = [i for i, e in enumerate(esp) if f in e["desc"]]
                dentro = [i for i in range(len(esp)) if i not in set(fuori)]
                if len(fuori) < 3 or len(dentro) < 20:
                    continue
                g = allena(H[dentro], [esp[i] for i in dentro], cfg)
                p = g(H[fuori], [esp[i]["momento"] for i in fuori])
                v = primaria(p, [esp[i]["r"] for i in fuori])
                if v is not None:
                    vals.append(v)
    return statistics.mean(vals) if vals else 0.5


# ---------------------------------------------------------------- oracolo
def oracolo(S, meta, strato):
    """Ridge-classificatore categoria e colore dai testi di giorno; accuratezza per stringa tenuta da parte."""
    giorno = [i for i, m in enumerate(meta) if m[1] == "giorno"]
    X = S[giorno, strato].float()
    proj = pca(X, 64)
    Z = proj(X)
    out = {}
    for j, (kind, nomi) in enumerate((("cat", list(M.CATEGORIE)), ("col", list(M.COLORI)))):
        Y = torch.zeros(len(giorno), len(nomi))
        for r, i in enumerate(giorno):
            Y[r, nomi.index(meta[i][2 + j])] = 1
        F = torch.cat([Z, torch.ones(len(Z), 1)], 1)
        W = torch.linalg.solve(F.T @ F + 1.0 * torch.eye(F.shape[1]), F.T @ Y)
        for ins in ("A", "B"):
            idx = [i for i, m in enumerate(meta) if m[1] == ins]
            Fq = torch.cat([proj(S[idx, strato].float()), torch.ones(len(idx), 1)], 1)
            pred = (Fq @ W).argmax(1).tolist()
            per = {}
            for i, pr in zip(idx, pred):
                frase = meta[i][4 + j]
                per.setdefault(frase, []).append(nomi[pr] == meta[i][2 + j])
            out[f"{kind}_{ins}"] = {f: round(sum(v) / len(v), 3) for f, v in per.items()}
            out[f"{kind}_{ins}_media"] = round(statistics.mean(sum(v) / len(v) for v in per.values()), 3)
    return out


# ---------------------------------------------------------------- main
def valuta(S, idx, esp, cfg, ss):
    H = S[[idx[e["desc"]] for e in esp]]
    f = allena(H, esp, cfg)
    p = f(S[[idx[s["desc"]] for s in ss]], [s["momento"] for s in ss])
    return {"primaria": primaria(p, [s["vero"] for s in ss]), "dentro": dentro_categoria(p, ss),
            "paure": paure_sbagliate(p, ss)}


def bootstrap(per_seme_sonde, B=200):
    """Ricampiona semi e gruppi di parafrasi insieme; ritorna intervallo 5-95% della primaria."""
    rng = random.Random(0)
    semi = list(per_seme_sonde)
    vals = []
    for _ in range(B):
        acc = []
        for s in [rng.choice(semi) for _ in semi]:
            p, ss = per_seme_sonde[s]
            gruppi = sorted({x["gruppo"] for x in ss})
            scelti = [rng.choice(gruppi) for _ in gruppi]
            sel = [i for g in scelti for i, x in enumerate(ss) if x["gruppo"] == g]
            v = primaria([p[i] for i in sel], [ss[i]["vero"] for i in sel])
            if v is not None:
                acc.append(v)
        vals.append(statistics.mean(acc))
    vals.sort()
    return round(vals[int(0.05 * B)], 3), round(vals[int(0.95 * B)], 3)


def analisi(nome, S, idx, strati):
    """Sceglie (strato, variante) in convalida interna; legge A e B una volta; curva degli esempi."""
    griglia = [(t, k, lam, m) for t, m in (("ridge", False), ("ridge", True), ("knn", True))
               for k in (32, 64) for lam in ((1.0, 10.0, 100.0) if t == "ridge" else (0.0,))]
    mondi = {s: M.Mondo(s) for s in SEMI}
    esp = {s: esperienze(mondi[s], s, max(CURVA)) for s in SEMI}
    cv = {}
    for st in strati:
        for cfg in griglia:
            cv[(st, cfg)] = statistics.mean(convalida(S[:, st].float()[[idx[e["desc"]] for e in esp[s][:N_PRIMARIO]]],
                                                     esp[s][:N_PRIMARIO], cfg) for s in SEMI)
    (st, cfg), best = max(cv.items(), key=lambda kv: kv[1])
    log(f"{nome}: convalida interna sceglie strato {st}, {cfg} (AUC conv. {best:.3f})")
    Ss = S[:, st].float()
    ris = {"strato": st, "cfg": list(cfg), "conv": round(best, 3),
           "conv_varianti": {f"{c[0]}{'_maestro' if c[3] else ''}": round(max(v for (s2, c2), v in cv.items()
                                                                             if s2 == st and c2[0] == c[0] and c2[3] == c[3]), 3)
                             for c in griglia}}
    for N in CURVA:
        for ins in ("giorno", "A", "B"):
            per, sonde_semi = [], {}
            for s in SEMI:
                ss = sonde(mondi[s], ins, s)
                r = valuta(Ss, idx, esp[s][:N], cfg, ss)
                per.append(r)
                if N == N_PRIMARIO and ins == "B":
                    H = Ss[[idx[e["desc"]] for e in esp[s][:N]]]
                    f = allena(H, esp[s][:N], cfg)
                    sonde_semi[s] = (f(Ss[[idx[x["desc"]] for x in ss]], [x["momento"] for x in ss]), ss)
            m = {k: round(statistics.mean(r[k] for r in per if r[k] is not None), 3) for k in per[0]}
            m["per_seme"] = [round(r["primaria"], 3) for r in per]
            m["semi_sopra_065"] = sum(r["primaria"] > 0.65 for r in per)
            if sonde_semi:
                m["bootstrap_5_95"] = bootstrap(sonde_semi)
            ris[f"N{N}_{ins}"] = m
        log(f"{nome} N={N}: viste {ris[f'N{N}_giorno']['primaria']}, A {ris[f'N{N}_A']['primaria']} "
            f"(dentro {ris[f'N{N}_A']['dentro']}), B {ris[f'N{N}_B']['primaria']} (dentro {ris[f'N{N}_B']['dentro']}, "
            f"paure {ris[f'N{N}_B']['paure']})")
    return ris


def verdetto(r, ora_col_A):
    b, v = r[f"N{N_PRIMARIO}_B"], r[f"N{N_PRIMARIO}_giorno"]
    b800 = r[f"N{max(CURVA)}_B"]
    if ora_col_A < 0.60:
        return "STOP (il 2B non separa i colori nuovi: oracolo colore su A < 0,60)"
    if b["primaria"] >= 0.72 and b["semi_sopra_065"] >= 6:
        if b["dentro"] < 0.65:
            return "GENERALIZZA SOLO PER CATEGORIA (non PASSA)"
        if v["primaria"] < 0.80 or b["paure"] > 1 / 3 + 0.10:
            return "GRIGIO (viste < 0,80 o paure sbagliate oltre il caso)"
        return "PASSA"
    if b["primaria"] >= 0.65:
        return "GRIGIO, " + ("serve piu' esperienza (a 800 esempi >= 0,72)" if b800["primaria"] >= 0.72
                             else "anche a 800 esempi < 0,72")
    return "STOP" if b800["primaria"] < 0.65 else "GRIGIO (sotto 0,65 a 160, sopra a 800: serve piu' esperienza)"


def main():
    t0 = time.time()
    controlla_tenute()
    log(f"parafrasi tenute da parte congelate, hash {HASH_TENUTE}")
    meta = tutti_i_testi()
    testi = [m[0] for m in meta]
    idx = {t: i for i, t in enumerate(testi)}
    log(f"{len(testi)} descrizioni uniche ({sum(m[1] == 'giorno' for m in meta)} di giorno)")
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    S = stati(trova(MODELLO), testi)
    log(f"stati 2B: {tuple(S.shape)} in {time.time() - t0:.0f} s")
    torch.save({"S": S, "testi": testi}, QUI / "stati_attivita2c.pt")
    L = S.shape[1] - 1
    strati = sorted({max(1, L // 6), L // 3, L // 2, (2 * L) // 3, (5 * L) // 6, L})
    out = {"hash_tenute": HASH_TENUTE, "strati_provati": strati}
    out["oracolo_2B"] = {st: oracolo(S, meta, st) for st in strati}
    for st in strati:
        o = out["oracolo_2B"][st]
        log(f"oracolo strato {st}: categoria A {o['cat_A_media']} B {o['cat_B_media']}; colore A {o['col_A_media']} B {o['col_B_media']}")
    out["2B"] = analisi("2B", S, idx, strati)
    st = out["2B"]["strato"]
    out["verdetto_2B"] = verdetto(out["2B"], out["oracolo_2B"][st]["col_A_media"])
    p = trova_emb() if not FINTO else (trova(MODELLO) if os.environ.get("BRAIN_EMB_FINTO") == "1" else None)
    if p:
        log(f"rivale embedder: {p}")
        E = stati(p, testi, causale=False)
        Le = E.shape[1] - 1
        out["embedder"] = analisi("EMB", E, idx, sorted({Le // 2, (2 * Le) // 3, Le}))
    else:
        log("rivale embedder: Qwen3-Embedding-0.6B non trovato, saltato")
    out["secondi"] = round(time.time() - t0)
    out["vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if DEV == "cuda" else 0
    (QUI / "risultati_attivita2c.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    b = out["2B"][f"N{N_PRIMARIO}_B"]
    log(f"ESITO 2C: mai viste B {b['primaria']} [{b.get('bootstrap_5_95')}] semi>0,65 {b['semi_sopra_065']}/{len(SEMI)}, "
        f"dentro la categoria {b['dentro']}, paure sbagliate {b['paure']}; viste {out['2B'][f'N{N_PRIMARIO}_giorno']['primaria']}; "
        f"oracolo colore A {out['oracolo_2B'][st]['col_A_media']}; VERDETTO {out['verdetto_2B']}")
    if "embedder" in out:
        e = out["embedder"][f"N{N_PRIMARIO}_B"]
        log(f"ESITO EMB: mai viste B {e['primaria']}, dentro la categoria {e['dentro']}")
    log(f"FINE in {out['secondi']} s, VRAM {out['vram_gb']} GB")


if __name__ == "__main__":
    main()
