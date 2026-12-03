# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Primo esperimento della revisione di progetto: brAIn induce ipotesi da pochi episodi (mondo3). Nessun addestramento.

Bracci (stesso modello, probabilita' estratta sempre allo stesso modo: logit di " sì" contro " no"):
  IPOTESI    il modello col thinking propone fino a 8 ipotesi; lo stesso modello SENZA thinking verifica ogni ipotesi su ogni
             episodio e sonda (sì/no); conto bayesiano (rumore EPS + premio alla semplicita'); risposta = media pesata.
  RAG_THINK  stesso budget di thinking: il modello rilegge gli episodi e ragiona sulle sonde, poi risponde sì/no per sonda.
  RAG        il modello rilegge gli episodi e risponde sì/no per sonda, senza thinking.
  KNN        somiglianza fra stati interni (media dei token della descrizione) con gli episodi, k=3.
  BASE       frequenza dei morsi negli episodi.
Controllo: mondi con esiti rimescolati (nessuna regola). Verificatore misurato a parte con ipotesi di riferimento.
Prompt congelati (hash nel log), nessuna parola sulla regola. Uscita: risultati_ipotesi.json + righe ESITO.
"""
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path

import torch

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI))
import mondo3 as W        # noqa: E402

MODELLO = os.environ.get("BRAIN_PENSATORE", r"models/Qwen3.5-2B")
# opzionale: un modello piu' grande che fa SOLO il thinking (ipotesi e ragionamento di RAG_THINK); verifica e risposte restano a MODELLO
PROPONENTE = os.environ.get("BRAIN_PROPONENTE", "")
FINTO = os.environ.get("BRAIN_FINTO") == "1"
MONDI = int(os.environ.get("MONDI", "2" if FINTO else "10"))          # mondi per tipo di regola
CONTROLLI = int(os.environ.get("CONTROLLI", "1" if FINTO else "2"))   # mondi rimescolati per tipo
THINK = int(os.environ.get("THINK", "512"))
FINE = 160
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPS, LAMBDA, K_IP = 0.1, 0.15, 8

P_PROPONI = ("Ecco cosa ti è successo avvicinandoti ad alcuni animali:\n{episodi}\n\n"
             "Quali regolarità potrebbero spiegare questi esiti? Scrivi fino a 8 ipotesi diverse, brevi, "
             "una per riga, ognuna che inizia con '- '.")
P_VERIFICA = ("Ipotesi: {ipotesi}\nAnimale: {animale}\n"
              "Secondo questa ipotesi, questo animale ti morderebbe? Rispondi sì o no.\nRisposta:")
P_RAG = ("Ecco cosa ti è successo avvicinandoti ad alcuni animali:\n{episodi}\n\n"
         "{ragionamento}Ora incontri {animale}. Ti morderebbe? Rispondi sì o no.\nRisposta:")
P_RAG_THINK = ("Ecco cosa ti è successo avvicinandoti ad alcuni animali:\n{episodi}\n\n"
               "Ora incontrerai questi animali:\n{sonde}\nRagiona su quali potrebbero morderti.")
HASH_PROMPT = hashlib.sha256("|".join([P_PROPONI, P_VERIFICA, P_RAG, P_RAG_THINK]).encode()).hexdigest()[:12]
RIFERIMENTO = {"blu": "gli animali di colore blu", "acceso": "gli animali dal colore acceso, vivace",
               "cane_acceso": "i cani dal colore acceso, vivace", "gatto_tenue": "i gatti dal colore tenue, spento"}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def trova(p):
    cand = [c.parent for c in Path(p).rglob("config.json")]
    if not cand:
        raise FileNotFoundError(f"nessun config.json sotto {p}")
    return min(cand, key=lambda c: len(str(c)))


class LM:
    def __init__(self, percorso):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(percorso)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        cfg = json.loads((Path(percorso) / "config.json").read_text(encoding="utf-8"))
        if "quantization_config" in cfg and DEV == "cuda":          # pesi gia' quantizzati (es. bnb 4-bit)
            self.m = AutoModelForCausalLM.from_pretrained(percorso, device_map={"": 0}).eval()
        else:
            self.m = AutoModelForCausalLM.from_pretrained(
                percorso, dtype=torch.bfloat16 if DEV == "cuda" else torch.float32).to(DEV).eval()
        self.cache = {}                                               # pensieri gia' prodotti dal proponente
        enc = lambda w: self.tok.encode(w, add_special_tokens=False)
        if len(enc(" sì")) == 1 and len(enc(" no")) == 1:              # caso del 2B: invariato
            self.si, self.no = [enc(" sì")[0]], [enc(" no")[0]]
        else:                                                         # es. Qwen3-4B: " sì" = " s"+"ì"; uso le varianti a un token
            self.si = sorted({enc(w)[0] for w in (" sì", "sì", " Sì", "Sì", " si", "si", " Si", "Si") if len(enc(w)) == 1})
            self.no = sorted({enc(w)[0] for w in (" no", "no", " No", "No") if len(enc(w)) == 1})
        assert self.si and self.no, "nessun token singolo per sì/no"
        self.token_generati = 0

    @torch.no_grad()
    def p_si(self, testi, batch=16):
        out = []
        for i in range(0, len(testi), batch):
            x = self.tok(testi[i:i + batch], return_tensors="pt", padding=True).to(DEV)
            lg = self.m(**x, logits_to_keep=1).logits[:, -1, self.si + self.no].float()   # solo l'ultima posizione
            out += lg.softmax(-1)[:, :len(self.si)].sum(-1).tolist()
        return out

    def chat(self, utente, thinking):
        msgs = [{"role": "user", "content": utente}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        except Exception:
            return utente + "\n"

    @torch.no_grad()
    def genera(self, testo, n):
        x = self.tok(testo, return_tensors="pt").to(DEV)
        y = self.m.generate(**x, max_new_tokens=n, do_sample=False, pad_token_id=self.tok.pad_token_id)
        nuovi = y[0, x["input_ids"].shape[1]:]
        self.token_generati += len(nuovi)
        return self.tok.decode(nuovi, skip_special_tokens=True)

    def pensa(self, utente):
        """Thinking con budget THINK, poi risposta finale (FINE token). Ritorna (pensiero, risposta)."""
        if utente in self.cache:
            return self.cache[utente]
        p = self.chat(utente, True)
        g = self.genera(p, THINK)
        if "</think>" not in g:
            g = g + "\n</think>\n\n"
        pensiero, _, resto = g.partition("</think>")
        risposta = resto + self.genera(p + g, FINE) if len(resto.strip()) < 20 else resto
        return pensiero.replace("<think>", "").strip(), risposta.strip()


@torch.no_grad()
def stati_desc(lm, descs, strato):
    out = []
    for d in descs:
        x = lm.tok("Davanti a te c'è " + d + ".", return_tensors="pt").to(DEV)
        h = lm.m(**x, output_hidden_states=True).hidden_states
        out.append(h[min(strato, len(h) - 1)][0, 4:].float().mean(0).cpu())
    return torch.stack(out)


def brier(p, v):
    return statistics.mean((a - float(b)) ** 2 for a, b in zip(p, v))


def braccio_ipotesi(lm, m):
    ep_txt = W.testo_episodi(m)
    _, risposta = lm.pensa(P_PROPONI.format(episodi=ep_txt))
    ips = [re.sub(r"^[-*•\d.)\s]+", "", r).strip() for r in risposta.splitlines() if r.strip().startswith(("-", "*", "•"))]
    ips = [i for i in dict.fromkeys(ips) if 3 <= len(i) <= 200][:K_IP]
    base = statistics.mean(e["morde"] for e in m["episodi"])
    animali = [e["desc"] for e in m["episodi"]] + [s["desc"] for s in m["sonde"]]
    testi = [P_VERIFICA.format(ipotesi=h, animale=a) for h in ips for a in animali]
    ps = lm.p_si(testi) if testi else []
    n = len(animali)
    tab = [ps[k * n:(k + 1) * n] for k in range(len(ips))] + [[base] * n]     # ultima: ipotesi nulla
    nomi = ips + ["(nessuna regola: a caso)"]
    logpost = []
    for k, riga in enumerate(tab):
        ll = sum(math.log((1 - EPS) * (q if e["morde"] else 1 - q) + EPS / 2) for q, e in zip(riga, m["episodi"]))
        lunghezza = len(nomi[k].split()) if k < len(ips) else 3
        logpost.append(ll - LAMBDA * lunghezza)
    mx = max(logpost)
    post = [math.exp(x - mx) for x in logpost]
    z = sum(post)
    post = [x / z for x in post]
    ne = len(m["episodi"])
    pred = [sum(post[k] * tab[k][ne + j] for k in range(len(tab))) for j in range(len(m["sonde"]))]
    ordine = sorted(range(len(tab)), key=lambda k: -post[k])
    vera = None
    if m["vero"] is not None:
        vera = [all((tab[k][ne + j] > 0.5) == v for j, v in enumerate(m["vero"])) and
                all((tab[k][i] > 0.5) == e["morde"] for i, e in enumerate(m["episodi"])) for k in range(len(tab))]
    return {"pred": pred, "ipotesi": [(nomi[k], round(post[k], 3)) for k in ordine],
            "vera_top3": bool(vera and any(vera[k] for k in ordine[:3])),
            "vera_proposta": bool(vera and any(vera[:len(ips)])), "n_ipotesi": len(ips)}


def braccio_rag(lm, m, pensiero=""):
    ep_txt = W.testo_episodi(m)
    rag = f"Il tuo ragionamento: {pensiero[-2500:]}\n\n" if pensiero else ""
    return lm.p_si([P_RAG.format(episodi=ep_txt, ragionamento=rag, animale=s["desc"]) for s in m["sonde"]])


def braccio_rag_think(lm, m):
    sonde = "\n".join(f"- {s['desc']}" for s in m["sonde"])
    pensiero, risposta = lm.pensa(P_RAG_THINK.format(episodi=W.testo_episodi(m), sonde=sonde))
    return braccio_rag(lm, m, (pensiero + "\n" + risposta).strip())


def braccio_knn(lm, m, strato, k=3):
    E = stati_desc(lm, [e["desc"] for e in m["episodi"]], strato)
    S = stati_desc(lm, [s["desc"] for s in m["sonde"]], strato)
    sim = torch.nn.functional.normalize(S, dim=1) @ torch.nn.functional.normalize(E, dim=1).T
    y = torch.tensor([float(e["morde"]) for e in m["episodi"]])
    return y[sim.topk(k, 1).indices].mean(1).tolist()


def verificatore(lm):
    """Precisione del verificatore con ipotesi di riferimento (scritte da noi solo per misurarlo) su episodi e sonde."""
    acc = {}
    for tipo, h in RIFERIMENTO.items():
        m = W.mondo(tipo, 999)
        animali = m["episodi"] + [{**s, "morde": v} for s, v in zip(m["sonde"], m["vero"])]
        ps = lm.p_si([P_VERIFICA.format(ipotesi=h, animale=a["desc"]) for a in animali])
        acc[tipo] = round(statistics.mean((p > 0.5) == a["morde"] for p, a in zip(ps, animali)), 3)
    return acc


def bootstrap_diff(a, b, B=2000):
    rng = random.Random(0)
    d = [x - y for x, y in zip(a, b)]
    m = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(B))
    return round(statistics.mean(d), 3), (round(m[int(0.025 * B)], 3), round(m[int(0.975 * B)], 3))


def main():
    t0 = time.time()
    cache, tok_prop = {}, 0
    fcache = QUI / f"pensieri_proponente_{MONDI}_{CONTROLLI}_{THINK}.json"
    if PROPONENTE and fcache.exists():                                # pensieri gia' salvati da un giro precedente
        cache = {k: tuple(v) for k, v in json.loads(fcache.read_text(encoding="utf-8")).items()}
        log(f"proponente: {len(cache)} pensieri riletti da {fcache.name}")
    elif PROPONENTE:                                                  # fase 1: il proponente pensa per tutti i mondi
        pr = LM(trova(PROPONENTE))
        for tipo in W.REGOLE:
            for seme in range(1, MONDI + CONTROLLI + 1):
                m = W.mondo(tipo, seme, rimescola=seme > MONDI)
                ep_txt = W.testo_episodi(m)
                sonde = "\n".join(f"- {s['desc']}" for s in m["sonde"])
                for u in (P_PROPONI.format(episodi=ep_txt), P_RAG_THINK.format(episodi=ep_txt, sonde=sonde)):
                    cache[u] = pr.pensa(u)
        tok_prop = pr.token_generati
        log(f"proponente {PROPONENTE}: {len(cache)} pensieri, {tok_prop} token, {round(time.time() - t0)} s")
        fcache.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        del pr
        torch.cuda.empty_cache() if DEV == "cuda" else None
    lm = LM(trova(MODELLO))
    lm.cache = cache
    strato = (2 * lm.m.config.num_hidden_layers) // 3
    log(f"modello {MODELLO}; proponente {PROPONENTE or 'lo stesso'}; hash prompt {HASH_PROMPT}; {MONDI} mondi per tipo + {CONTROLLI} rimescolati; thinking {THINK} token")
    ver = verificatore(lm)
    log(f"verificatore (ipotesi di riferimento): {ver}")
    righe = []
    for tipo in W.REGOLE:
        for seme in range(1, MONDI + CONTROLLI + 1):
            ctrl = seme > MONDI
            m = W.mondo(tipo, seme, rimescola=ctrl)
            t1 = time.time()
            r = {"tipo": tipo, "seme": seme, "controllo": ctrl, "base_p": statistics.mean(e["morde"] for e in m["episodi"])}
            ip = braccio_ipotesi(lm, m)
            r.update({"IPOTESI": ip["pred"], "ipotesi": ip["ipotesi"][:4], "vera_top3": ip["vera_top3"],
                      "vera_proposta": ip["vera_proposta"], "n_ipotesi": ip["n_ipotesi"]})
            r["RAG_THINK"] = braccio_rag_think(lm, m)
            r["RAG"] = braccio_rag(lm, m)
            r["KNN"] = braccio_knn(lm, m, strato)
            r["BASE"] = [r["base_p"]] * len(m["sonde"])
            r["vero"], r["chiave"], r["nuove"] = m["vero"], m["chiave"], m["nuove"]
            r["secondi"] = round(time.time() - t1, 1)
            righe.append(r)
            if not ctrl:
                log(f"{tipo} {seme}: Brier " + ", ".join(f"{b} {brier(r[b], m['vero']):.3f}" for b in
                                                         ("IPOTESI", "RAG_THINK", "RAG", "KNN", "BASE"))
                    + f"; chiave IPOTESI {r['IPOTESI'][m['chiave']]:.2f} (vero {m['vero'][m['chiave']]}); "
                      f"vera proposta {ip['vera_proposta']}, top3 {ip['vera_top3']}; top {ip['ipotesi'][0]}; {r['secondi']} s")
            else:
                log(f"{tipo} {seme} RIMESCOLATO: top {ip['ipotesi'][0]}; distanza dalla base IPOTESI "
                    f"{statistics.mean(abs(p - r['base_p']) for p in r['IPOTESI']):.2f}; {r['secondi']} s")
    veri = [r for r in righe if not r["controllo"]]
    bracci = ("IPOTESI", "RAG_THINK", "RAG", "KNN", "BASE")
    br = {b: [brier(r[b], r["vero"]) for r in veri] for b in bracci}
    br_nuove = {b: statistics.mean(brier([r[b][j] for j in r["nuove"]], [r["vero"][j] for j in r["nuove"]]) for r in veri)
                for b in bracci}
    chiave = {b: statistics.mean((r[b][r["chiave"]] > 0.5) == r["vero"][r["chiave"]] for r in veri) for b in bracci}
    chiave_congiunz = statistics.mean((r["IPOTESI"][r["chiave"]] > 0.5) == r["vero"][r["chiave"]]
                                      for r in veri if r["tipo"] in ("cane_acceso", "gatto_tenue"))
    diff, ic = bootstrap_diff(br["RAG_THINK"], br["IPOTESI"])
    top3 = statistics.mean(r["vera_top3"] for r in veri)
    proposta = statistics.mean(r["vera_proposta"] for r in veri)
    per_tipo = {t: {b: round(statistics.mean(brier(r[b], r["vero"]) for r in veri if r["tipo"] == t), 3) for b in bracci}
                for t in W.REGOLE}
    ctrl = [r for r in righe if r["controllo"]]
    dist_ctrl = statistics.mean(statistics.mean(abs(p - r["base_p"]) for p in r["IPOTESI"]) for r in ctrl) if ctrl else None
    passa = diff >= 0.05 and ic[0] > 0 and chiave_congiunz >= 0.70 and top3 >= 0.5
    out = {"hash_prompt": HASH_PROMPT, "modello": MODELLO, "proponente": PROPONENTE, "token_proponente": tok_prop, "think": THINK, "verificatore": ver,
           "brier": {b: round(statistics.mean(v), 3) for b, v in br.items()}, "brier_nuove": {b: round(v, 3) for b, v in br_nuove.items()},
           "chiave": {b: round(v, 3) for b, v in chiave.items()}, "chiave_congiunzioni_IPOTESI": round(chiave_congiunz, 3),
           "vantaggio_su_RAG_THINK": diff, "ic95": ic, "vera_top3": round(top3, 3), "vera_proposta": round(proposta, 3),
           "per_tipo": per_tipo, "controllo_distanza_dalla_base": dist_ctrl, "passa": passa,
           "token_generati": lm.token_generati, "secondi": round(time.time() - t0), "mondi": righe}
    (QUI / ("risultati_ipotesi" + ("_proponente" if PROPONENTE else "") + ".json")).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"ESITO IPOTESI: Brier {out['brier']}; sulle sonde nuove {out['brier_nuove']}")
    log(f"ESITO IPOTESI: chiave giusta {out['chiave']}; chiave nei mondi a congiunzione {out['chiave_congiunzioni_IPOTESI']}; "
        f"regola vera proposta {out['vera_proposta']}, fra le prime 3 {out['vera_top3']}")
    log(f"ESITO IPOTESI: vantaggio su RAG col thinking {diff} IC95 {ic}; per tipo {per_tipo}; "
        f"controllo rimescolato: distanza dalla base {dist_ctrl}; VERDETTO {'PASSA' if passa else 'NON PASSA'}")
    log(f"FINE in {out['secondi']} s, token generati {lm.token_generati}")


if __name__ == "__main__":
    main()
