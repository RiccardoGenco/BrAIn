# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Banco prove sul giorno 9 (29/11): quale "indirizzo" fa ricordare un episodio?

Setup (uno per processo, --setup):
  LORA_GIORNO  cassetto UNIF del giorno gia' salvato (riferimento, nessun addestramento)
  LORA_EP      un LoRA per episodio (solo i 7 non di routine), l'indice sceglie il cassetto con data e ora
  CASELLA      stile GRACE: per episodio una chiave (stato nascosto dell'indizio, strato L) e un vettore-valore
               imparato a modello congelato, aggiunto allo strato L quando la chiave combacia
  MEMORIA      piccolo strato di memoria product-key innestato in parallelo a 2 MLP, valori a zero all'inizio,
               si allenano solo le caselle usate dal giorno piu' che dal ripasso (sparse memory finetuning)
Misure per setup: fatti ricordati e episodio riconosciuto con indizio esatto e con indizio parafrasato (greedy,
pensiero fino a C.TETTO_PENSIERO_TEST), token dell'indizio, token della risposta, secondi per risposta,
secondi di addestramento, byte del ricordo, perplessita' generica prima/dopo, attivazioni spurie.
Uso: BRAIN_DIARIO=V python prove_slot.py --setup CASELLA
"""
import argparse
import random
import time

import torch

import importanza as IM
from importanza import C, CP, DI, FM, log, media

G_TEST = 9
STRATO_CASELLA = 14
STRATI_MEMORIA = (10, 18)
N_CHIAVI, TOPK, T_CASELLE = 128, 32, 1000          # 128x128 = 16384 caselle per strato
if C.FINTO:                                          # prova a secco: il Qwen finto ha 4 strati
    STRATO_CASELLA, STRATI_MEMORIA = 2, (1, 2)


PARAFRASI = "Che cosa mi è capitato {data} attorno alle {ora}?"


def episodi(G):
    return [e for e in G[G_TEST]["episodi"] if e["famiglia"] != "D"]


def domande(e):
    return {"esatto": FM.INDIZI[0].format(data=e["data"], ora=e["ora"]),
            "parafrasi": PARAFRASI.format(data=e["data"], ora=e["ora"])}   # mai vista in nessun sonno


def testi_generici(tok, base):
    gen = IM.generici(tok, base)
    return [p + t for p, t in gen[:20]]


def coppie_episodio(tok, G, e, n=3):
    return [IM.FM_coppia(tok, FM.ex_episodio(G, e, k)) for k in range(n)]


def valuta_setup(tok, G, prepara, nome, extra):
    """prepara(e, chiave_domanda) -> (modello, attivo?) da usare per quella domanda."""
    righe = []
    for e in episodi(G):
        for tipo, q in domande(e).items():
            model, attivo = prepara(e, q)
            sim = None
            if isinstance(attivo, tuple):
                attivo, sim = attivo
            p = CP.prompt_chat(tok, q, pensiero=True)
            t0 = time.time()
            o = CP.genera(tok, model, [p], max_nuovi=C.TETTO_PENSIERO_TEST, batch=1, campiona=False,
                          pensiero=True, seme=3000)[0]
            sec = time.time() - t0
            pt = set(DI.parole(o["testo"]))
            ric, quota = IM.episodio_riconosciuto(G, G_TEST, e, o["testo"], set(DI.parole(q)))
            righe.append({"ep": e["id"], "tipo": tipo, "attivo": bool(attivo), "sim": sim, "token_domanda": len(tok(q)["input_ids"]),
                          "token_risposta": len(tok(o["testo"])["input_ids"]), "sec": round(sec, 2),
                          "fatti": len(e["fatti"]), "fatti_ricordati": sum(IM.passa(f, pt) for f in e["fatti"]),
                          "riconosciuto": ric, "quota_parole": quota, "testo": o["testo"][-1500:]})
    for tipo in ("esatto", "parafrasi"):
        v = [r for r in righe if r["tipo"] == tipo]
        log(f"{nome} {tipo}: fatti {sum(r['fatti_ricordati'] for r in v)}/{sum(r['fatti'] for r in v)}, "
            f"riconosciuti {sum(r['riconosciuto'] for r in v)}/{len(v)}, attivi {sum(bool(r['attivo']) for r in v)}, "
            f"sec {media([r['sec'] for r in v]):.1f}, token risposta {media([r['token_risposta'] for r in v]):.0f}")
    CP.salva_json(C.DIR_RISULTATI, f"slot_g{G_TEST}_{nome}.json", {"righe": righe, **extra})
    log(f"{nome} extra: {extra}")


# ------------------------------------------------------------------------------------------- LoRA -----------
def lora_giorno(tok, base, G):
    ppl0 = CP.perplessita(tok, base, testi_generici(tok, base))
    model = CP.carica_adapter(base, C.DIR_ADAPTER, f"g{G_TEST}_UNIF_s1")
    ppl1 = CP.perplessita(tok, model, testi_generici(tok, base))
    valuta_setup(tok, G, lambda e, q: (model, True), "LORA_GIORNO",
                 {"ppl_prima": ppl0, "ppl_dopo": ppl1, "byte_ricordo": "un LoRA r16 per giorno (~20 MB)"})


def lora_ep(tok, base, G, passi=40):
    gen = IM.generici(tok, base)
    rip, _ = CP.tokenizza_coppie(tok, [tuple(c) for c in gen], C.MAX_LEN)
    testi = testi_generici(tok, base)
    ppl0 = CP.perplessita(tok, base, testi)
    nomi, sec_tot = {}, 0.0
    for e in episodi(G):
        nome = f"g{G_TEST}_EP_{e['id']}"
        nomi[e["id"]] = nome
        if CP.percorso_adapter(C.DIR_ADAPTER, nome).exists():
            continue
        dati, _ = CP.tokenizza_coppie(tok, coppie_episodio(tok, G, e), C.MAX_LEN)
        k = C.ESEMPI_DIARIO_PER_PASSO
        rng = random.Random(DI.h("ep", e["id"]))
        seq = [([i % len(dati) for i in range(p * k, p * k + k)], [rng.randrange(len(rip)) for _ in range(k)])
               for p in range(passi)]
        t0 = time.time()
        model, stat = CP.sonno(tok, base, dati, rip, seq, nome, C.DIR_ADAPTER, rank=C.RANK, alpha=C.ALPHA,
                               dropout=C.DROPOUT, lr=C.LR, micro=2, taglio=C.TAGLIO, seme=1)
        sec_tot += time.time() - t0
        base = CP.scarica(model)
        IM.libera_gpu()
        if any(not CP.percorso_adapter(C.DIR_ADAPTER, f"g{G_TEST}_EP_{x['id']}").exists() for x in episodi(G)):
            log("un cassetto per processo (la memoria GPU cresce su Windows): esco con 10, la catena rilancia")
            raise SystemExit(10)
    # indice: data e ora -> cassetto (sul giorno 9 nessuna collisione d'orario); la parafrasi usa la stessa chiave
    indice = {(e["data"], e["ora"]): e["id"] for e in episodi(G)}
    stato = {"model": None, "attuale": None}

    def prepara(e, q):
        trovato = next((i for (d, o), i in indice.items() if d in q and o in q), None)
        if trovato != stato["attuale"]:
            if stato["model"] is not None:
                b = stato["model"].unload()
                if hasattr(b, "peft_config"):
                    del b.peft_config
            stato["model"] = CP.carica_adapter(base, C.DIR_ADAPTER, nomi[trovato]) if trovato else None
            stato["attuale"] = trovato
        return (stato["model"] or base), trovato == e["id"]

    m = CP.carica_adapter(base, C.DIR_ADAPTER, nomi[episodi(G)[0]["id"]])
    ppl1 = CP.perplessita(tok, m, testi)
    b = m.unload()
    if hasattr(b, "peft_config"):
        del b.peft_config
    valuta_setup(tok, G, prepara, "LORA_EP", {"ppl_prima": ppl0, "ppl_dopo_un_cassetto": ppl1,
                                              "sec_addestramento": round(sec_tot, 1),
                                              "byte_ricordo": "un LoRA r16 per episodio (~20 MB)"})


# ------------------------------------------------------------------------------------------- CASELLA --------
def stato_indizio(tok, model, q, L):
    p = CP.prompt_chat(tok, q, pensiero=True)
    enc = tok(p, return_tensors="pt", add_special_tokens=False).to(CP.DEV)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    return out.hidden_states[L + 1][0].float().mean(0)      # media sui token dell'indizio, non l'ultimo


def casella(tok, base, G, passi=120, soglia=0.5):
    base.requires_grad_(False)
    L = STRATO_CASELLA
    att = {"v": None}

    def gancio(mod, inp, out):
        if att["v"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        h = h + att["v"].to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    manico = base.model.layers[L].register_forward_hook(gancio)
    testi = testi_generici(tok, base)
    ppl0 = CP.perplessita(tok, base, testi)
    codice, t0, token_visti = {}, time.time(), 0
    for e in episodi(G):
        chiave = stato_indizio(tok, base, domande(e)["esatto"], L)
        v = torch.zeros(base.config.hidden_size, device=CP.DEV, requires_grad=True)
        opt = torch.optim.Adam([v], lr=1e-2)
        dati, _ = CP.tokenizza_coppie(tok, coppie_episodio(tok, G, e, n=3), C.MAX_LEN)   # 3 indizi, come LORA_EP
        att["v"] = v
        for passo in range(passi):
            x, y = dati[passo % len(dati)]
            X, Y = torch.tensor([x], device=CP.DEV), torch.tensor([y], device=CP.DEV)
            M = torch.ones_like(X)
            token_visti += len(x)
            loss = CP.perdita_solo_etichette(base, X, M, Y)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        att["v"] = None
        codice[e["id"]] = (chiave, v.detach())
        log(f"  casella {e['id']}: loss finale {loss.item():.3f}")
    sec = time.time() - t0
    grezze = torch.stack([k for k, _ in codice.values()])
    centro = grezze.mean(0)                                  # togli la parte comune (template, attivazioni massive)
    chiavi = grezze - centro
    ids = list(codice)

    def cerca(q):
        h = stato_indizio(tok, base, q, L) - centro
        sim = torch.nn.functional.cosine_similarity(chiavi, h[None], dim=1)
        i = int(sim.argmax())
        return (ids[i], float(sim[i])) if float(sim[i]) >= soglia else (None, float(sim[i]))

    def prepara(e, q):
        att["v"] = None                                   # la chiave si legge sempre a modello pulito
        trovato, s = cerca(q)
        att["v"] = codice[trovato][1] if trovato else None
        return base, (trovato == e["id"], round(s, 4))

    # negativi realistici: le domande degli episodi dei giorni 8 e 10 non devono accendere nessuna casella
    neg = [cerca(domande(x)["esatto"]) for gg in (8, 10) for x in G[gg]["episodi"] if x["famiglia"] != "D"]
    spurie = sum(t is not None for t, _ in neg)
    att["v"] = codice[ids[0]][1]
    ppl1 = CP.perplessita(tok, base, testi)                 # con una casella accesa: quanto disturba
    att["v"] = None
    valuta_setup(tok, G, prepara, "CASELLA", {"ppl_prima": ppl0, "ppl_con_casella_accesa": ppl1,
                                              "spurie_su_giorni_8_10": f"{spurie}/{len(neg)}",
                                              "sim_negativi": [round(s, 3) for _, s in neg],
                                              "soglia": soglia, "strato": L, "sec_addestramento": round(sec, 1),
                                              "token_visti": token_visti,
                                              "nota": "esatto = prova di indirizzo (chiave allenata su quella frase)",
                                              "byte_ricordo": 2 * base.config.hidden_size * 4})
    att["v"] = None
    manico.remove()


# ------------------------------------------------------------------------------------------- MEMORIA --------
class Memoria(torch.nn.Module):
    """Product-key memory (Lample 2019) innestata a valori zero: all'inizio non cambia nulla nel modello."""

    def __init__(self, d, n=N_CHIAVI, k=TOPK, seme=0):
        super().__init__()
        g = torch.Generator().manual_seed(seme)
        self.q = torch.nn.Parameter(torch.randn(d, 256, generator=g) / d ** 0.5, requires_grad=False)
        self.k1 = torch.nn.Parameter(torch.randn(n, 128, generator=g), requires_grad=False)
        self.k2 = torch.nn.Parameter(torch.randn(n, 128, generator=g), requires_grad=False)
        self.v = torch.nn.Parameter(torch.zeros(n * n, d))
        self.n, self.k = n, k
        self.conta = torch.zeros(n * n)
        self.maschera = None
        self.conta_attiva = False

    def indirizzi(self, x):
        q = torch.nn.functional.layer_norm(x.float(), x.shape[-1:]) @ self.q
        s1, i1 = (q[..., :128] @ self.k1.T).topk(self.k, dim=-1)
        s2, i2 = (q[..., 128:] @ self.k2.T).topk(self.k, dim=-1)
        s = (s1[..., :, None] + s2[..., None, :]).flatten(-2)
        idx = (i1[..., :, None] * self.n + i2[..., None, :]).flatten(-2)
        s, j = s.topk(self.k, dim=-1)
        return torch.softmax(s, dim=-1), idx.gather(-1, j)

    def forward(self, x):
        w, idx = self.indirizzi(x)
        if self.conta_attiva:
            self.conta += torch.bincount(idx.flatten().cpu(), minlength=self.n * self.n).float()
        return (w[..., None] * self.v[idx]).sum(-2).to(x.dtype)


def memoria(tok, base, G):
    base.requires_grad_(False)
    d = base.config.hidden_size
    mem = {L: Memoria(d, seme=L).to(CP.DEV) for L in STRATI_MEMORIA}
    manici = []
    for L, m in mem.items():
        def gancio(mod, inp, out, m=m):
            return out + m(inp[0])
        manici.append(base.model.layers[L].mlp.register_forward_hook(gancio))
    testi = testi_generici(tok, base)
    ppl0 = CP.perplessita(tok, base, testi)
    pesi = {e["id"]: 1.0 for e in G[G_TEST]["episodi"]}
    esempi, _ = FM.esempi_notte(G, G_TEST, pesi, 1)
    dati, _ = CP.tokenizza_coppie(tok, [IM.FM_coppia(tok, es) for es in esempi], C.MAX_LEN)
    gen = IM.generici(tok, base)
    rip, _ = CP.tokenizza_coppie(tok, [tuple(c) for c in gen], C.MAX_LEN)
    # conteggi d'uso: giorno contro ripasso (TF-IDF come Lin et al. 2025) -> caselle allenabili
    with torch.no_grad():
        for m in mem.values():
            m.eval()
        conti = {}
        for nome, insieme in (("giorno", dati), ("fondo", rip)):
            for m in mem.values():
                m.conta.zero_()
                m.conta_attiva = True
            for x, _ in insieme:
                base(torch.tensor([x], device=CP.DEV))
            conti[nome] = {L: m.conta.clone() for L, m in mem.items()}
        for m in mem.values():
            m.conta_attiva = False
    for L, m in mem.items():
        tf = conti["giorno"][L] / conti["giorno"][L].sum()
        idf = torch.log((1 + conti["fondo"][L].sum()) / (1 + conti["fondo"][L]))
        m.maschera = torch.zeros(m.n * m.n, 1, device=CP.DEV)
        m.maschera[(tf * idf).topk(T_CASELLE).indices.to(CP.DEV)] = 1.0
        m.train()
    params = [m.v for m in mem.values()]
    opt = torch.optim.Adam(params, lr=3e-3)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    base.config.use_cache = False
    seq = IM.sequenza(len(dati), len(rip), (G_TEST, 1))
    pad, t0, meta, token_visti = tok.pad_token_id, time.time(), C.MICRO // 2, 0
    base.train()                                          # senza train() HF non fa il gradient checkpointing
    for passo, (idx_d, idx_r) in enumerate(seq, 1):
        n_micro = len(idx_d) // meta
        for k in range(n_micro):                          # micro-batch meta' diario e meta' ripasso, come sonno()
            mb = [dati[i] for i in idx_d[k * meta:(k + 1) * meta]] + [rip[i] for i in idx_r[k * meta:(k + 1) * meta]]
            Lmax = max(len(x) for x, _ in mb)
            X = torch.tensor([x + [pad] * (Lmax - len(x)) for x, _ in mb], device=CP.DEV)
            Y = torch.tensor([y + [-100] * (Lmax - len(y)) for _, y in mb], device=CP.DEV)
            M = torch.tensor([[1] * len(x) + [0] * (Lmax - len(x)) for x, _ in mb], device=CP.DEV)
            token_visti += int(M.sum())
            loss = CP.perdita_solo_etichette(base, X, M, Y) / n_micro
            loss.backward()
        for m in mem.values():
            m.v.grad.mul_(m.maschera)
        torch.nn.utils.clip_grad_norm_(params, C.TAGLIO)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if passo % 20 == 0:
            log(f"  memoria passo {passo}/{len(seq)}, loss {loss.item():.3f}")
    sec = time.time() - t0
    base.gradient_checkpointing_disable()
    base.eval()
    base.config.use_cache = True
    for m in mem.values():
        m.eval()
    ppl1 = CP.perplessita(tok, base, testi)
    valuta_setup(tok, G, lambda e, q: (base, True), "MEMORIA",
                 {"ppl_prima": ppl0, "ppl_dopo": ppl1, "sec_addestramento": round(sec, 1), "token_visti": token_visti,
                  "caselle_scritte_per_strato": T_CASELLE, "strati": list(STRATI_MEMORIA),
                  "byte_ricordo_giorno": T_CASELLE * len(STRATI_MEMORIA) * d * 2})
    for h in manici:
        h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", required=True, choices=["LORA_GIORNO", "LORA_EP", "CASELLA", "MEMORIA"])
    a = ap.parse_args()
    if (C.DIR_RISULTATI / f"slot_g{G_TEST}_{a.setup}.json").exists():
        log(f"{a.setup} gia' fatto"); return
    tok, base = CP.carica_base(C.CARTELLA_MODELLI, C.NOME_MODELLO)
    G = IM.carica_diario()
    log(f"banco prove giorno {G_TEST}, setup {a.setup}, modello {C.NOME_MODELLO}")
    {"LORA_GIORNO": lora_giorno, "LORA_EP": lora_ep, "CASELLA": casella, "MEMORIA": memoria}[a.setup](tok, base, G)


if __name__ == "__main__":
    main()
