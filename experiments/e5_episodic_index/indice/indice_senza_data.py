# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Passo 1 (30/11/2026): l'indice trova l'episodio giusto SENZA data e ora?

Pool = tutti gli episodi del diario V (24 giorni, routine compresa). Domande scritte a mano (domande_indice.json):
g8 = taratura, g9 = test. Nessun cassetto, nessun addestramento: misura solo il recupero.

Fasi:
  --fase chiavi  (GPU) il modello del cervello (Qwen3, senza pensiero) scrive di notte le chiavi di ogni episodio:
                 domande che potrei farmi, persone/luoghi/oggetti, il dettaglio che lo distingue. Fuori dai pesi.
  --fase indice  (CPU) BM25 e embedding (MiniLM) su: T = solo testo (come il router di esp3), K = solo chiavi,
                 TK = testo + chiavi; embedding grezzo e centrato sulla media del giorno; fusione RRF.
                 Misura top-1/top-3. Salva anche i punteggi di 'mai' e 'fuori' (per il passo 2, familiarita').
Uso: BRAIN_DIARIO=V python indice/indice_senza_data.py --fase chiavi [--modello Qwen3-1.7B]
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent))
import importanza as IM                      # noqa: E402
from importanza import C, CP, log            # noqa: E402

DOMANDE = json.loads((QUI / "domande_indice.json").read_text(encoding="utf-8"))
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
import os                                                     # noqa: E402
QEMB = Path(os.environ.get("BRAIN_EMBEDDER", "__nessuno__"))  # es. ...\modelli_grandi\Qwen3-Embedding-0.6B
PROMPT_CHIAVI = (
    "Scrivi le etichette per ritrovare un episodio del diario fra molti ricordi. Non scrivere date né orari.\n\n"
    "Esempio\nEpisodio: \"Al mercato incontro Lucia, la mia ex compagna di scuola: ora fa la veterinaria e mi "
    "regala un vasetto di miele delle sue api.\"\n"
    "Domanda: Chi ho rivisto tra le bancarelle?\n"
    "Domanda: Che lavoro fa adesso la mia vecchia amica di classe?\n"
    "Domanda: Cosa mi hanno regalato fatto in casa?\n"
    "Chi/dove/cosa: Lucia, mercato, miele, api, veterinaria\n"
    "Dettaglio: il miele delle api di Lucia\n"
    "Tema: incontro con una vecchia compagna\n\n"
    "Ora tocca a te, stesso formato.\nEpisodio: \"{testo}\"\n")

STOP = set("""che chi cosa come dove quando perché per con del della dello dei degli delle dal dalla dai dagli
dalle nel nella nei negli nelle sul sulla sui sugli sulle una uno gli le lo la il di da in su tra fra non mi ti
si ci vi è era sono sei ho hai ha abbiamo avete hanno mio mia miei mie tuo tua suo sua nostro nostra loro questo
questa quello quella poi anche più già ancora molto tutto tutti tutta quale quali cui però solo dopo prima sempre
ora oggi sto sta stato stata fatto fare essere avere quel quei quelle se ma ed o e a al alla allo ai agli alle""".split())


def termini(testo):
    return [w[:6] for w in re.findall(r"[a-zàèéìòù0-9]+", testo.lower()) if len(w) >= 3 and w not in STOP]


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.d = [Counter(termini(x)) for x in docs]
        self.len = [sum(c.values()) for c in self.d]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(t for c in self.d for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def punteggi(self, q):
        qt = termini(q)
        out = []
        for c, L in zip(self.d, self.len):
            s = 0.0
            for t in qt:
                f = c.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return out


def pulisci(testo):
    """Tiene solo le righe etichettate (il modello piccolo spesso ricopia l'episodio), senza doppioni."""
    tenute = []
    for r in testo.splitlines():
        r = r.strip()
        if re.match(r"(Domanda|Chi/dove/cosa|Dettaglio|Tema)\s*:", r) and r not in tenute:
            tenute.append(r)
    return "\n".join(tenute)


def pool(G):
    return [e for g in sorted(G) for e in G[g]["episodi"]]


# ------------------------------------------------------------------------------------------- chiavi ---------
def fase_chiavi(nome_modello):
    tok, base = CP.carica_base(C.CARTELLA_MODELLI, nome_modello)
    G = IM.carica_diario()
    P = pool(G)
    prompts = [CP.prompt_chat(tok, PROMPT_CHIAVI.format(testo=e["testo"]), pensiero=False) for e in P]
    log(f"chiavi: {len(P)} episodi, modello {nome_modello}")
    log(f"padding_side {tok.padding_side}")
    assert tok.padding_side == "left"
    out = CP.genera(tok, base, prompts, max_nuovi=260, batch=16, campiona=False, pensiero=False, seme=1)
    chiavi = {e["id"]: CP.separa_pensiero(o["testo"])[1] for e, o in zip(P, out)}
    vuote = sum(not v.strip() for v in chiavi.values())
    log(f"chiavi vuote {vuote}/{len(P)}, troncate {sum(not o['finito'] for o in out)}")
    assert vuote < len(P) // 10, "troppe chiavi vuote"
    # embedding italiano senza download: media dello stato nascosto finale dello stesso Qwen (per fase indice)
    import torch
    G9 = json.loads((QUI / "domande_indice.json").read_text(encoding="utf-8"))
    testi = [e["testo"] for e in P] + list(chiavi.values()) + [e["testo"] + "\n" + chiavi[e["id"]] for e in P]
    for gt in ("g8", "g9"):
        testi += [q for _, q in G9[gt]["vere"]] + G9[gt]["mai"] + G9[gt]["fuori"]
    vec = {}
    tok.padding_side = "right"
    for i in range(0, len(testi), 16):
        x = tok(testi[i:i + 16], return_tensors="pt", padding=True, truncation=True, max_length=384).to(base.device)
        with torch.no_grad():
            h = base(**x, output_hidden_states=True).hidden_states[-1].float()
        a = x["attention_mask"].unsqueeze(-1).float()
        v = torch.nn.functional.normalize((h * a).sum(1) / a.sum(1), dim=-1).cpu()
        for t, vv in zip(testi[i:i + 16], v):
            vec[t] = vv
    torch.save(vec, QUI / f"emb_qwen_{nome_modello}.pt")
    log(f"embedding Qwen salvati: {len(vec)}")
    (QUI / f"chiavi_{nome_modello}.json").write_text(json.dumps(chiavi, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"chiavi salvate; esempio {P[2]['id']}: {chiavi[P[2]['id']][:300]!r}")


# ------------------------------------------------------------------------------------------- indice ---------
def embedder():
    import torch
    from transformers import AutoModel, AutoTokenizer
    if QEMB.exists():                               # Qwen3-Embedding: ultimo token, istruzione solo sulle domande
        t = AutoTokenizer.from_pretrained(QEMB, padding_side="left")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = AutoModel.from_pretrained(QEMB, dtype=torch.bfloat16).eval().to(dev)
        istr = "Instruct: Dato un ricordo cercato, trova l'episodio del diario che lo descrive\nQuery:"

        def emb(testi, query=False):
            testi = [istr + q for q in testi] if query else testi
            vs = []
            for i in range(0, len(testi), 32):
                x = t(testi[i:i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
                with torch.no_grad():
                    h = m(**x).last_hidden_state[:, -1]
                vs.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu())
            return torch.cat(vs)
        return emb
    t = AutoTokenizer.from_pretrained(MINILM)
    m = AutoModel.from_pretrained(MINILM).eval()

    def emb(testi, query=False):
        vs = []
        for i in range(0, len(testi), 64):
            x = t(testi[i:i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt")
            with torch.no_grad():
                h = m(**x).last_hidden_state
            a = x["attention_mask"].unsqueeze(-1).float()
            v = (h * a).sum(1) / a.sum(1)
            vs.append(torch.nn.functional.normalize(v, dim=-1))
        return torch.cat(vs)
    return emb


def rrf(*liste, k=60):
    s = [0.0] * len(liste[0])
    for sc in liste:
        for r, i in enumerate(sorted(range(len(sc)), key=lambda j: -sc[j])):
            s[i] += 1 / (k + r + 1)
    return s


def fase_indice(nome_modello):
    import torch
    G = IM.carica_diario()
    P = pool(G)
    ids = [e["id"] for e in P]
    giorno = torch.tensor([e["giorno"] for e in P])
    ch = {k: pulisci(v) for k, v in json.loads((QUI / f"chiavi_{nome_modello}.json").read_text(encoding="utf-8")).items()}
    docs = {"T": [e["testo"] for e in P], "K": [ch[i] for i in ids], "TK": [e["testo"] + "\n" + ch[e["id"]] for e in P]}
    docs["TT"] = [e["testo"] + "\n" + e["testo"] for e in P]   # controllo: testo piu' lungo, nessuna parola nuova
    if not any(docs["K"]):                           # chiavi vuote: solo la base T
        docs = {"T": docs["T"]}
    emb = embedder()
    fq = QUI / f"emb_qwen_{nome_modello}.pt"
    vq = torch.load(fq) if fq.exists() else None     # embedding dallo stesso Qwen (italiano), dalla fase chiavi
    alias = {e["testo"] + "\n" + e["testo"]: e["testo"] for e in P}

    def qemb(testi):
        if vq is None or any(alias.get(t, t) not in vq for t in testi):
            return None                              # chiavi ripulite: embedding Qwen non calcolato
        return torch.stack([vq[alias.get(t, t)] for t in testi])

    def centra(E):
        Ec = E.clone()
        for g in giorno.unique():                    # centratura sulla media del giorno (separazione)
            m = giorno == g
            Ec[m] = torch.nn.functional.normalize(E[m] - E[m].mean(0), dim=-1)
        return Ec

    ris = {"modello_chiavi": nome_modello, "n_pool": len(P), "metodi": {}}
    for nd, dd in docs.items():
        bm = BM25(dd)
        E = emb(dd)
        Ec = centra(E)
        Eq = qemb(dd)
        Eqc = centra(Eq) if Eq is not None else None
        for gt in ("g8", "g9"):
            D = DOMANDE[gt]
            tutte = [q for _, q in D["vere"]] + D["mai"] + D["fuori"]
            Q = emb(tutte, query=True)
            Qq = qemb(tutte) if Eq is not None else None
            for i, q in enumerate(tutte):
                s_bm = bm.punteggi(q)
                s_e = (E @ Q[i]).tolist()
                s_ec = (Ec @ Q[i]).tolist()
                metodi = {"BM25": s_bm, "EMB": s_e, "EMBc": s_ec, "RRF": rrf(s_bm, s_e), "RRFc": rrf(s_bm, s_ec)}
                if Qq is not None:
                    s_q, s_qc = (Eq @ Qq[i]).tolist(), (Eqc @ Qq[i]).tolist()
                    metodi |= {"QWE": s_q, "QWEc": s_qc, "RRFq": rrf(s_bm, s_q), "RRFqc": rrf(s_bm, s_qc)}
                for nm, sc in metodi.items():
                    r = ris["metodi"].setdefault(f"{nd}-{nm}", {}).setdefault(gt, {"vere": [], "altre": []})
                    ordine = sorted(range(len(sc)), key=lambda j: -sc[j])
                    srt = sorted(sc, reverse=True)
                    marg = srt[0] - srt[1]
                    if i < len(D["vere"]):
                        giusto = ids.index(D["vere"][i][0])
                        rango = ordine.index(giusto) + 1
                        rg_g = [j for j in ordine if P[j]["giorno"] == P[giusto]["giorno"]].index(giusto) + 1
                        r["vere"].append({"q": q, "rango": rango, "rango_giorno": rg_g, "primo": ids[ordine[0]], "max": srt[0], "margine": marg})
                    else:
                        r["altre"].append({"q": q, "tipo": "mai" if i < len(D["vere"]) + len(D["mai"]) else "fuori",
                                           "primo": ids[ordine[0]], "max": srt[0], "margine": marg})
    righe = []
    for nm, v in ris["metodi"].items():
        rg_tot = []
        for gt in ("g8", "g9"):
            rg = [x["rango"] for x in v[gt]["vere"]]
            rg_tot += rg
            v[gt]["top1"] = sum(x == 1 for x in rg) / len(rg)
            v[gt]["top3"] = sum(x <= 3 for x in rg) / len(rg)
        rgg = [x["rango_giorno"] for gt in ("g8", "g9") for x in v[gt]["vere"]]
        v["insieme"] = {"top1_nel_giorno": sum(x == 1 for x in rgg), "top1": sum(x == 1 for x in rg_tot), "top3": sum(x <= 3 for x in rg_tot), "n": len(rg_tot),
                        "mrr": sum(1 / x for x in rg_tot) / len(rg_tot)}
        s = v["insieme"]
        righe.append(f"{nm:10s} g8 top1 {v['g8']['top1']:.2f} top3 {v['g8']['top3']:.2f} | "
                     f"g9 top1 {v['g9']['top1']:.2f} top3 {v['g9']['top3']:.2f} | "
                     f"giorno noto top1 {s['top1_nel_giorno']}/{s['n']} | insieme top1 {s['top1']}/{s['n']} top3 {s['top3']}/{s['n']} MRR {s['mrr']:.2f}")
    log("caso: top1 " + f"{1/len(P):.3f}, top3 {3/len(P):.3f}")
    for x in righe:
        log(x)
    suff = "_qemb" if QEMB.exists() else ""
    (QUI / f"risultati_indice_{nome_modello}{suff}.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1),
                                                               encoding="utf-8")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--fase", choices=["chiavi", "indice"], required=True)
    a.add_argument("--modello", default=C.NOME_MODELLO)
    a = a.parse_args()
    CP.imposta_log(f"indice_{a.fase}", C.DIR_LOG)
    (fase_chiavi if a.fase == "chiavi" else fase_indice)(a.modello)


if __name__ == "__main__":
    main()
