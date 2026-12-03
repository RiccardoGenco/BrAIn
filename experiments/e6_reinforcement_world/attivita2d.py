# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Attivita' 2d: critico NON lineare per imparare anche il colore (regola "E": categoria E colore). 2B congelato.

Stesso mondo, esperienze, sonde, parafrasi A/B e criteri di attivita2c (importato). Cambia solo il critico:
  media_ridge   = riferimento di 2c (ridge sulla media dei token della descrizione)
  media_rete    = rete piccola (1 strato nascosto, tanh) sulla media: puo' rappresentare la congiunzione
  attn_lineare  = sonda ad attenzione: impara a quali token dare peso (es. al colore), poi testa lineare
  attn_rete     = sonda ad attenzione + rete piccola
Strato fisso (quello scelto in convalida da 2c: 12 per il 2B, 18 per l'embedder). Iperparametri e variante scelti SOLO in
convalida interna (lascia fuori una parafrasi di colore o un indice di parafrasi di categoria), mai su A o B.
Verdetto con la stessa regola di 2c su B. GPU solo per estrarre gli stati token per token (~1 min), il resto CPU.
"""
import os
import statistics
import time

import torch

import attivita2c as C
from attivita2c import M, log

STRATO_2B = int(os.environ.get("STRATO_2B", "12"))
STRATO_EMB = int(os.environ.get("STRATO_EMB", "18"))
K = 64
PASSI = 200
GRIGLIA = [("media", "ridge", 0, 0.0)] + [(p, "rete" if h else "lineare", h, wd)
                                         for p in ("media", "attn") for h in (0, 16, 64) for wd in (1e-3, 1e-1)
                                         if not (p == "media" and h == 0)]


@torch.no_grad()
def token(percorso, testi, strato, causale=True):
    """Stati token per token (solo la descrizione) di uno strato: tensore [n, Tmax, d] fp16 + maschera."""
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(percorso)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cls = AutoModelForCausalLM if causale else AutoModel
    m = cls.from_pretrained(percorso, dtype=torch.bfloat16 if C.DEV == "cuda" else torch.float32).to(C.DEV).eval()
    strato = min(strato, m.config.num_hidden_layers)
    righe = []
    for i in range(0, len(testi), C.BATCH):
        frasi = [C.PREFISSO + t + "." for t in testi[i:i + C.BATCH]]
        x = tok(frasi, return_tensors="pt", padding=True, return_offsets_mapping=True)
        off = x.pop("offset_mapping")
        x = x.to(C.DEV)
        h = m(**x, output_hidden_states=True).hidden_states[strato].float()
        for j, t in enumerate(testi[i:i + C.BATCH]):
            ini, fin = len(C.PREFISSO), len(C.PREFISSO) + len(t)
            sel = [(s >= ini and e <= fin and e > s and x["attention_mask"][j, q] == 1)
                   for q, (s, e) in enumerate(off[j].tolist())]
            righe.append(h[j][torch.tensor(sel, device=h.device)].half().cpu())
    del m
    if C.DEV == "cuda":
        torch.cuda.empty_cache()
    T = max(r.shape[0] for r in righe)
    X = torch.zeros(len(righe), T, righe[0].shape[1], dtype=torch.float16)
    mask = torch.zeros(len(righe), T, dtype=torch.bool)
    for i, r in enumerate(righe):
        X[i, :len(r)], mask[i, :len(r)] = r, True
    return X, mask, strato


class Critico(torch.nn.Module):
    def __init__(self, attn, h):
        super().__init__()
        self.attn = torch.nn.Linear(K, 1) if attn else None
        d = 2 * K + 1
        self.testa = torch.nn.Sequential(torch.nn.Linear(K + 1, h), torch.nn.Tanh(), torch.nn.Linear(h, 1)) if h \
            else torch.nn.Linear(d, 1)
        self.h = h

    def forward(self, Z, mask, bit):
        if self.attn is not None:
            a = self.attn(Z).squeeze(-1).masked_fill(~mask, -1e9).softmax(1)
            z = (a.unsqueeze(-1) * Z).sum(1)
        else:
            z = (Z * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        b = bit.unsqueeze(1)
        x = torch.cat([z, b], 1) if self.h else torch.cat([z, z * b, b], 1)
        return self.testa(x).squeeze(1)


def allena(X, mask, esp, cfg, ripetizioni=1):
    """cfg = (pooling, tipo, nascosti, weight decay). Ritorna f(Xq, maskq, momenti) -> stime."""
    pool, tipo, h, wd = cfg
    if tipo == "ridge":
        H = (X.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        f = C.allena(H, esp, ("ridge", K, 10.0, True))
        return lambda Xq, mq, mom: f((Xq.float() * mq.unsqueeze(-1)).sum(1) / mq.sum(1, keepdim=True), mom)
    tok = X.float()[mask]                                       # PCA sui token delle sole esperienze
    proj = C.pca(tok, K)
    y = C.bersagli(esp, True)
    bit = torch.tensor([1.0 if e["momento"] == "mattina" else 0.0 for e in esp])
    Z = proj(X.float().reshape(-1, X.shape[-1])).reshape(X.shape[0], X.shape[1], -1) * mask.unsqueeze(-1)
    reti = []
    for r in range(ripetizioni):
        torch.manual_seed(1000 + r)
        net = Critico(pool == "attn", h)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=wd)
        for _ in range(PASSI):
            opt.zero_grad()
            loss = ((net(Z, mask, bit) - y) ** 2).mean()
            loss.backward()
            opt.step()
        reti.append(net.eval())

    @torch.no_grad()
    def f(Xq, mq, mom):
        Zq = proj(Xq.float().reshape(-1, Xq.shape[-1])).reshape(Xq.shape[0], Xq.shape[1], -1) * mq.unsqueeze(-1)
        bq = torch.tensor([1.0 if m == "mattina" else 0.0 for m in mom])
        return torch.stack([n(Zq, mq, bq) for n in reti]).mean(0).tolist()
    return f


def convalida(X, mask, idx, esp, cfg):
    """6 pieghe: lascia fuori una parafrasi di colore (3) o un indice di parafrasi di categoria (3). Esiti realizzati."""
    pieghe = []
    for j in range(3):
        cols = {v[0][j] for v in M.COLORI.values()}
        pieghe.append([i for i, e in enumerate(esp) if any(c in e["desc"] for c in cols)])
        cats = {v[0][j] for v in M.CATEGORIE.values()}
        pieghe.append([i for i, e in enumerate(esp) if any(e["desc"].startswith(c + " ") for c in cats)])
    vals = []
    for fuori in pieghe:
        s = set(fuori)
        dentro = [i for i in range(len(esp)) if i not in s]
        if len(fuori) < 5 or len(dentro) < 20:
            continue
        ri = [idx[esp[i]["desc"]] for i in dentro]
        ro = [idx[esp[i]["desc"]] for i in fuori]
        f = allena(X[ri], mask[ri], [esp[i] for i in dentro], cfg)
        v = C.primaria(f(X[ro], mask[ro], [esp[i]["momento"] for i in fuori]), [esp[i]["r"] for i in fuori])
        if v is not None:
            vals.append(v)
    return statistics.mean(vals) if vals else 0.5


def analisi(nome, X, mask, idx):
    mondi = {s: M.Mondo(s) for s in C.SEMI}
    esp = {s: C.esperienze(mondi[s], s, max(C.CURVA)) for s in C.SEMI}
    cv = {cfg: statistics.mean(convalida(X, mask, idx, esp[s][:C.N_PRIMARIO], cfg) for s in C.SEMI) for cfg in GRIGLIA}
    for cfg, v in cv.items():
        log(f"{nome} convalida {cfg}: {v:.3f}")
    scelta = max(cv, key=cv.get)
    log(f"{nome}: convalida interna sceglie {scelta} ({cv[scelta]:.3f})")
    ris = {"convalida": {str(k): round(v, 3) for k, v in cv.items()}, "scelta": list(scelta)}
    for cfg in dict.fromkeys([GRIGLIA[0], scelta]):
        etich = "riferimento" if cfg == GRIGLIA[0] else "scelto"
        r = {}
        for N in (C.N_PRIMARIO, max(C.CURVA)):
            for ins in ("giorno", "A", "B"):
                per, sonde_semi = [], {}
                for s in C.SEMI:
                    ss = C.sonde(mondi[s], ins, s)
                    ri = [idx[e["desc"]] for e in esp[s][:N]]
                    f = allena(X[ri], mask[ri], esp[s][:N], cfg, ripetizioni=3)
                    rq = [idx[x["desc"]] for x in ss]
                    p = f(X[rq], mask[rq], [x["momento"] for x in ss])
                    per.append({"primaria": C.primaria(p, [x["vero"] for x in ss]),
                                "dentro": C.dentro_categoria(p, ss), "paure": C.paure_sbagliate(p, ss)})
                    sonde_semi[s] = (p, ss)
                m = {k: round(statistics.mean(x[k] for x in per if x[k] is not None), 3) for k in per[0]}
                m["per_seme"] = [round(x["primaria"], 3) for x in per]
                m["semi_sopra_065"] = sum(x["primaria"] > 0.65 for x in per)
                if ins == "B" and N == C.N_PRIMARIO:
                    m["bootstrap_5_95"] = C.bootstrap(sonde_semi)
                r[f"N{N}_{ins}"] = m
            log(f"{nome} {etich} {cfg} N={N}: viste {r[f'N{N}_giorno']['primaria']}, A {r[f'N{N}_A']['primaria']} "
                f"(dentro {r[f'N{N}_A']['dentro']}), B {r[f'N{N}_B']['primaria']} (dentro {r[f'N{N}_B']['dentro']}, "
                f"paure {r[f'N{N}_B']['paure']})")
        ris[etich] = r
    return ris


def main():
    import json
    t0 = time.time()
    C.controlla_tenute()
    meta = C.tutti_i_testi()
    testi = [m[0] for m in meta]
    idx = {t: i for i, t in enumerate(testi)}
    log(f"hash parafrasi {C.HASH_TENUTE}; {len(testi)} descrizioni; griglia {len(GRIGLIA)} configurazioni")
    if C.DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    X, mask, st = token(C.trova(C.MODELLO), testi, STRATO_2B)
    log(f"stati token 2B strato {st}: {tuple(X.shape)} in {time.time() - t0:.0f} s")
    medie = ((X.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)).unsqueeze(1)
    ora = C.oracolo(medie, meta, 0)
    log(f"oracolo strato {st}: categoria A {ora['cat_A_media']} B {ora['cat_B_media']}; colore A {ora['col_A_media']} B {ora['col_B_media']}")
    out = {"strato_2B": st, "oracolo": ora, "2B": analisi("2B", X, mask, idx)}
    fin = out["2B"].get("scelto", out["2B"]["riferimento"])
    out["verdetto_2B"] = C.verdetto({**fin, f"N{max(C.CURVA)}_B": fin[f"N{max(C.CURVA)}_B"]}, ora["col_A_media"])
    p = C.trova_emb() if not C.FINTO else (C.trova(C.MODELLO) if os.environ.get("BRAIN_EMB_FINTO") == "1" else None)
    if p:
        E, me, se = token(p, testi, STRATO_EMB, causale=False)
        log(f"rivale embedder {p} strato {se}")
        out["embedder"] = analisi("EMB", E, me, idx)
    out["secondi"] = round(time.time() - t0)
    out["vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if C.DEV == "cuda" else 0
    (C.QUI / "risultati_attivita2d.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    b = fin[f"N{C.N_PRIMARIO}_B"]
    log(f"ESITO 2D: scelto {out['2B']['scelta']}; mai viste B {b['primaria']} [{b.get('bootstrap_5_95')}] "
        f"semi>0,65 {b['semi_sopra_065']}/{len(C.SEMI)}, dentro la categoria {b['dentro']}, paure {b['paure']}; "
        f"viste {fin[f'N{C.N_PRIMARIO}_giorno']['primaria']}; VERDETTO {out['verdetto_2B']}")
    if "embedder" in out:
        e = out["embedder"].get("scelto", out["embedder"]["riferimento"])[f"N{C.N_PRIMARIO}_B"]
        log(f"ESITO EMB 2D: scelto {out['embedder']['scelta']}; mai viste B {e['primaria']}, dentro la categoria {e['dentro']}")
    log(f"FINE in {out['secondi']} s, VRAM {out['vram_gb']} GB")


if __name__ == "__main__":
    main()
