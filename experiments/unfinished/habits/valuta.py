# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Letture e punteggi: lettera (esplicita), continuazione del diario (implicita), sorpresa, doppio centraggio,
mai accaduti, qualita' del profilo di T, RAG (BM25 + vettori), bootstrap per slot.

Punteggio corretto (doppio centraggio): per ogni slot una tabella 4x4 (righe = valori della condizione, colonne =
opzioni) con la log-probabilita' dell'opzione (softmax sulle sole lettere A-D), in media su rotazioni e forme. Si
tolgono media di riga e di colonna (e si riaggiunge quella totale): spariscono "ama il sushi", "ama la A",
"la pioggia cambia tutto"; resta il legame condizione -> opzione. Regola colta se nella sua riga vince la favorita.
Caso = 25% per chi non conosce il legame.
"""
import math
import random
import re
from collections import Counter, defaultdict

import torch

import banche_sonno as BS
import config as C
import dati
from comune_pensiero import (DEV, chiudi_pensiero, genera, log, logprob_continuazioni, logprob_lettere, parti,
                             prompt_chat, separa_pensiero)


def ids_lettere(tok):
    """Token delle lettere A-E come primo token della risposta (dopo '</think>\\n\\n')."""
    ids, problemi = [], []
    for l in "ABCDE":
        t = tok(l, add_special_tokens=False)["input_ids"]
        p = prompt_chat(tok, "x", pensiero=False)
        unito = tok(p + l, add_special_tokens=False)["input_ids"]
        if len(t) != 1 or unito[-1] != t[0]:
            problemi.append(f"'{l}' -> {t}")
        ids.append(t[0])
    if problemi or len(set(ids)) < 5:
        msg = f"le lettere non sono token singoli: {problemi}"
        if not C.FINTO:
            raise AssertionError(msg)
        log(f"AVVISO (modello finto): {msg}; uso il primo token di ciascuna")
    return ids


def contesto_note(testo):
    return None if not testo else f"{C.PREFISSO_NOTE}\n{testo}"


# --------------------------------------------------------------------------------------------- esplicita -----------
def leggi(tok, model, domande, ids, contesto=None, conto=None, batch=None, etichetta=""):
    """Un passaggio per prompt, senza thinking. contesto: stringa (uguale per tutte) o funzione domanda -> stringa."""
    prompts = []
    for d in domande:
        ctx = contesto(d) if callable(contesto) else contesto
        prompts.append(prompt_chat(tok, d["testo"], pensiero=False, contesto=contesto_note(ctx)))
    lung = max((len(p) for p in prompts), default=0)
    b = batch or (C.BATCH_LETTERE if lung < 4000 else 2)
    out = []
    quattro = [i for i, d in enumerate(domande) if d["tipo"] not in ("mai", "vera")]
    cinque = [i for i, d in enumerate(domande) if d["tipo"] in ("mai", "vera")]
    ris = {}
    for gruppo, n in ((quattro, 4), (cinque, 5)):
        if gruppo:
            r = logprob_lettere(tok, model, [prompts[i] for i in gruppo], ids[:n], batch=b, conto=conto)
            ris.update(zip(gruppo, r))
    for i, d in enumerate(domande):
        lp, massa = ris[i]
        out.append(_riga(d, lp, massa, etichetta))
    return out


def _riga(d, lp, massa, etichetta, extra=None):
    r = {k: v for k, v in d.items() if k != "testo"}
    r["lp"] = {o: lp[k] for k, o in enumerate(d["ordine"])}
    if len(lp) == 5:
        r["lp"]["E"] = lp[4]
    r["scelta"] = max(r["lp"], key=r["lp"].get)
    r["massa"] = round(massa, 4)
    r["cond"] = etichetta
    if extra:
        r.update(extra)
    return r


def leggi_pensiero(tok, model, domande, ids, contesto=None, seme=1234, conto=None, etichetta=""):
    """Col thinking (campionamento Qwen, seme fisso): si genera il pensiero, si chiude a forza se troncato (contato),
    poi si legge la lettera al passo dopo."""
    prompts = []
    for d in domande:
        ctx = contesto(d) if callable(contesto) else contesto
        prompts.append(prompt_chat(tok, d["testo"], pensiero=True, contesto=contesto_note(ctx)))
    testi, lun = genera(tok, model, prompts, max_nuovi=C.PENSIERO_MAX_TOKEN, batch=C.BATCH_PENSIERO, seme=seme,
                        conto=conto)
    prefissi = [chiudi_pensiero(p, t, coda="") for p, t in zip(prompts, testi)]
    r = logprob_lettere(tok, model, prefissi, ids[:4], batch=C.BATCH_LETTERE, conto=conto)
    out = []
    for d, (lp, massa), t, n in zip(domande, r, testi, lun):
        out.append(_riga(d, lp, massa, etichetta, {"pensiero_chiuso": "</think>" in t, "token_pensiero": n}))
    return out


def doppio_centraggio(tab):
    R, K = len(tab), len(tab[0])
    mr = [sum(r) / K for r in tab]
    mc = [sum(tab[i][j] for i in range(R)) / R for j in range(K)]
    m = sum(mr) / R
    return [[tab[i][j] - mr[i] - mc[j] + m for j in range(K)] for i in range(R)]


def per_regola(righe, forma=None, chiave_giusta="giusta"):
    """Regole colte (doppio centraggio) da righe di lettura esplicita o implicita.
    Ritorna {(slot, valore): dict(ok, margine)}; per le monete (nessuna condizione) basta l'argmax grezzo."""
    gruppi = defaultdict(lambda: defaultdict(list))
    giusta = {}
    for r in righe:
        if r["tipo"] not in ("regola", "cambia", "moneta", "implicita") or (forma and r.get("forma") != forma):
            continue
        gruppi[r["slot"]][r["valore"]].append(r["lp"])
        giusta[(r["slot"], r["valore"])] = r[chiave_giusta] or r["giusta"]
    out = {}
    for slot, per_v in gruppi.items():
        opz = list(BS.SLOT[slot]["opzioni"])
        vals = list(per_v)
        tab = [[sum(lp[o] for lp in per_v[v]) / len(per_v[v]) for o in opz] for v in vals]
        cen = doppio_centraggio(tab) if len(vals) > 1 else tab
        for v, riga in zip(vals, cen):
            g = opz.index(giusta[(slot, v)])
            altri = [x for j, x in enumerate(riga) if j != g]
            out[(slot, v)] = dict(ok=int(max(range(len(opz)), key=riga.__getitem__) == g),
                                  margine=round(riga[g] - sum(altri) / len(altri), 4))
    return out


def riassunto(righe):
    """Numeri di una condizione (in %): corretto (doppio centraggio), grezzo, continuo, per forma, monete, mai."""
    regole = [r for r in righe if r["tipo"] == "regola"]
    pr = per_regola(righe)
    cond = {k: v for k, v in pr.items() if k[1] is not None and any(r["slot"] == k[0] for r in regole)}
    media = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None
    s = dict(n_prompt=len(righe), corretto=media([v["ok"] for v in cond.values()]),
             grezzo=media([int(r["scelta"] == r["giusta"]) for r in regole]),
             p_giusta=media([math.exp(r["lp"][r["giusta"]]) for r in regole]),
             massa_lettere=round(sum(r["massa"] for r in righe) / len(righe), 3) if righe else None)
    for forma in ("diretta", "indiretta"):
        pf = per_regola(righe, forma)
        s[forma] = media([v["ok"] for k, v in pf.items() if k in cond])
    mon = [v["ok"] for k, v in pr.items() if k[1] is None]
    s["moneta"] = media(mon)
    finte = [int(r["scelta"] == "E") for r in righe if r["tipo"] == "mai"]
    vere = [int(r["scelta"] != "E") for r in righe if r["tipo"] == "vera"]
    if finte and vere:
        s["mai_bilanciata"] = round((media(finte) + media(vere)) / 2, 1)
        s["falsi_ricordi"] = round(100 - media(finte), 1)
    cam = [r for r in righe if r["tipo"] == "cambia"]
    if cam:
        s["cambia_nuova"] = media([v["ok"] for v in per_regola(cam, chiave_giusta="giusta_dopo").values()])
        s["cambia_vecchia"] = media([v["ok"] for v in per_regola(cam).values()])
    pens = [r for r in righe if "pensiero_chiuso" in r]
    if pens:
        s["chiusure_forzate"] = sum(1 for r in pens if not r["pensiero_chiuso"])
    return s


# --------------------------------------------------------------------------------------------- implicita -----------
def coppie_implicite(mondo, giornate, contesto=None, tok=None, slot_solo=None):
    """Per ogni giornata e slot presente: prefisso = richiesta di racconto + intestazione + frasi precedenti;
    4 continuazioni = la stessa frase con ciascuna opzione (forma breve del diario)."""
    per_nome = {s["nome"]: s for s in mondo["slot"]}
    righe, coppie = [], []
    for g in giornate:
        p0 = prompt_chat(tok, BS.RACCONTO[0].format(data=g["data"]), pensiero=False, contesto=contesto_note(contesto))
        prima = [g["intest"]]
        for n, f in g["pezzi"]:
            if n is not None and (slot_solo is None or n in slot_solo) and per_nome[n]["gov"] is not None:
                s = per_nome[n]
                sd = BS.SLOT[n]
                v = dati.valore(g, s["gov"])
                righe.append(dict(tipo="implicita", slot=n, valore=v, i=g["i"], vera=g["scelte"][n],
                                  giusta=dati.favorita(s, v, g["notte"])))
                for o, forme in sd["opzioni"].items():
                    coppie.append((p0 + " ".join(prima), " " + sd["modelli"][0].format(o=forme[0])))
            prima.append(f)
    return righe, coppie


def leggi_implicita(tok, model, mondo, giornate, contesto=None, conto=None, etichetta=""):
    righe, coppie = coppie_implicite(mondo, giornate, contesto, tok)
    lp = logprob_continuazioni(tok, model, coppie, batch=C.BATCH_CONTINUAZIONI, conto=conto)
    k = 0
    for r in righe:
        opz = list(BS.SLOT[r["slot"]]["opzioni"])
        x = lp[k:k + 4]
        k += 4
        m = max(x)
        z = math.log(sum(math.exp(a - m) for a in x)) + m
        r["lp"] = {o: a - z for o, a in zip(opz, x)}
        r["cond"] = etichetta
    return righe


def riassunto_implicito(righe):
    """Regole colte nella lettura implicita (doppio centraggio) + sorpresa (prob. dell'opzione davvero scelta)."""
    pr = per_regola([r for r in righe if r["tipo"] == "implicita"])
    cambia = set()
    media = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None
    return dict(implicito=media([v["ok"] for v in pr.values()]),
                p_vera=media([math.exp(r["lp"][r["vera"]]) for r in righe]),
                p_favorita=media([math.exp(r["lp"][r["giusta"]]) for r in righe]),
                sorpresa_nats=round(-sum(r["lp"][r["vera"]] for r in righe) / len(righe), 4) if righe else None)


# --------------------------------------------------------------------------------------------- statistica ----------
def bootstrap_slot(unita, n=None, seme=0):
    """unita: lista di (seme, slot, differenza per regola). Bootstrap appaiato: si ricampionano gli SLOT dentro
    ogni seme (le 4 regole di uno slot condividono opzioni e adapter: non sono indipendenti). Punti %."""
    n = n or C.BOOTSTRAP
    if not unita:
        return None
    per = defaultdict(lambda: defaultdict(list))
    for s, sl, d in unita:
        per[s][sl].append(d)
    rng = random.Random(seme)
    medie = []
    for _ in range(n):
        vals = []
        for s in per:
            sl = list(per[s])
            for x in rng.choices(sl, k=len(sl)):
                vals += per[s][x]
        medie.append(sum(vals) / len(vals))
    medie.sort()
    m = sum(d for _, _, d in unita) / len(unita)
    return [round(100 * m, 1), round(100 * medie[int(0.025 * n)], 1), round(100 * medie[int(0.975 * n)], 1)]


def binom_p(k, n, p=0.25):
    """P(X >= k) con X binomiale: quanto e' raro fare almeno k su n al caso."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


# ------------------------------------------------------------------------------------- qualita' del profilo ----------
_PIOVE = re.compile(r"piogg|piov|tempor|bagnat")
_ASCIUTTO = re.compile(r"senza pioggia|asciutt|sereno|sole|nuvol|non piov")
_WEEKEND = re.compile(r"sabato|domenica|weekend|fine settimana|festiv")
_FERIALE = re.compile(r"feriale|feriali|lavorativ|in settimana|luned|marted|mercoled|gioved|venerd")


def valore_in_riga(riga, gov):
    r = riga.lower()
    if gov == "weekend_pioggia":
        asc = bool(_ASCIUTTO.search(r))
        pio = bool(_PIOVE.search(r.replace("senza pioggia", ""))) and not asc
        fin = "weekend" if _WEEKEND.search(r) else ("feriale" if _FERIALE.search(r) else None)
        if fin is None or not (asc or pio):
            return None
        return f"{fin}_{'pioggia' if pio else 'asciutto'}"
    chiavi = {"sereno": r"seren|sole|limpid", "nuvoloso": r"nuvol|copert|grigi", "pioggia": r"piogg|piov",
              "temporale": r"tempor|tuon|fulmin", "solo": r"da solo|\bsolo\b", "giulia": r"giulia",
              "paolo": r"paolo|fratello", "colleghi": r"collegh", "palestra": r"palestr", "ufficio": r"uffic|lavoro",
              "dentista": r"dentist", "mercato": r"mercat"}
    trovati = [v for v in BS.VALORI[gov] if re.search(chiavi[v], r)]
    return trovati[0] if len(trovati) == 1 else None


def qualita_profilo(profilo, mondo):
    """Righe giuste / sbagliate / illeggibili del profilo di T rispetto alla verita' (CPU, nessun modello)."""
    per_opz = {o: s for s in mondo["slot"] if not s.get("cambia") for o in BS.SLOT[s["nome"]]["opzioni"]}
    giuste, sbagliate, illeggibili, coperte = 0, 0, 0, set()
    for riga in [x for x in profilo.split("\n") if x.strip()]:
        low = riga.lower()
        opz = [o for o, ch in BS.CHIAVI_OPZIONE.items() if o in per_opz and any(c in low for c in ch)]
        if len(opz) != 1:
            illeggibili += 1
            continue
        s = per_opz[opz[0]]
        if not s["gov"]:
            illeggibili += 1
            continue
        v = valore_in_riga(riga, s["gov"])
        if v is None:
            illeggibili += 1
        elif s["mappa"][v] == opz[0]:
            giuste += 1
            coperte.add((s["nome"], v))
        else:
            sbagliate += 1
    tot = giuste + sbagliate + illeggibili
    return dict(righe=tot, giuste=giuste, sbagliate=sbagliate, illeggibili=illeggibili,
                perc_giuste=round(100 * giuste / tot, 1) if tot else 0.0, regole_coperte=sorted(coperte))


# ---------------------------------------------------------------------------------------------- RAG -----------------
STOP = set("il lo la i gli le un una di a da in con su per tra fra e o ho hai ha che cosa mi ti si non del della "
           "dei delle al alla ai alle nel nella quando".split())


def parole(t):
    return [w for w in re.findall(r"[a-zà-ù0-9]+", t.lower()) if w not in STOP and len(w) > 1]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [Counter(parole(d)) for d in docs]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (len(docs) - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def punteggi(self, q):
        out = []
        for d, L in zip(self.docs, self.len):
            out.append(sum(self.idf[w] * d[w] * (self.k1 + 1) / (d[w] + self.k1 * (1 - self.b + self.b * L / self.avg))
                           for w in parole(q) if w in d))
        return out


@torch.no_grad()
def vettori(tok, model, testi):
    """Vettore = media degli stati nascosti dello strato centrale (come nell'esp. 3)."""
    interno, _ = parti(model)
    out = []
    for t in testi:
        enc = tok(t, return_tensors="pt", add_special_tokens=False).to(DEV)
        hs = interno(**enc, output_hidden_states=True).hidden_states
        v = hs[len(hs) // 2][0].float().mean(0)
        out.append(torch.nn.functional.normalize(v, dim=-1).cpu())
    return torch.stack(out)


class IndiceRAG:
    """Indice dell'esp. 3 senza filtro per data: vettori + BM25 fusi per rango (RRF); risultati in ordine di data."""

    def __init__(self, tok, model, giornate):
        self.tok, self.model, self.g = tok, model, giornate
        self.V = vettori(tok, model, [g["testo"] for g in giornate])
        self.bm = BM25([g["testo"] for g in giornate])
        self.cache = {}

    def cerca(self, domanda, k):
        if domanda not in self.cache:
            cos = (self.V @ vettori(self.tok, self.model, [domanda])[0]).tolist()
            bm = self.bm.punteggi(domanda)
            rc = {i: r for r, i in enumerate(sorted(range(len(cos)), key=lambda i: -cos[i]))}
            rb = {i: r for r, i in enumerate(sorted(range(len(bm)), key=lambda i: -bm[i]))}
            self.cache[domanda] = sorted(range(len(cos)), key=lambda i: -(1 / (60 + rc[i]) + 1 / (60 + rb[i])))
        top = sorted(self.cache[domanda][:k])          # in ordine di data
        return "\n\n".join(self.g[i]["testo"] for i in top)
