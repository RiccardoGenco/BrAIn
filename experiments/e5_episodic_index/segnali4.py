# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - i 4 segnali nuovi del sonno per importanza (TEST_IMPORTANZA.md, sezione 11; secondo giro di revisione, 28/11).

Tutto con passaggi in avanti e logprob: niente generazione, niente pensiero, nessuna regola scritta a mano.
  NOV   novita' (ippocampo, CA1 che confronta atteso e vissuto): perdita del testo con i giorni passati davanti MENO
        perdita con solo "Oggi, data, ora:". Alta = il passato non aiuta a prevederlo. Lo stile di chi scrive si annulla
        nella differenza.
  REL   rilevanza (prefrontale): voto 1-5 letto dai logprob delle cifre, "quanto cambia cosa devi fare o sapere nei
        prossimi giorni", con davanti solo il passato (agenda). Due formulazioni (una a scala rovesciata), media,
        meno il voto di un evento neutro.
  POSTA posta in gioco (amigdala, come guadagno): "se questo va male, quanto perdi in rapporti, casa, soldi, salute,
        lavoro", stesso metodo.
  CATTURA etichettatura comportamentale nel giorno: un evento forte rafforza i vicini nel tempo.
Combinazione (fissata prima di vedere i dati): ranghi nel giorno in [0,1]; tag = 1-(1-NOV)(1-REL);
I = tag * (1 + BETA*POSTA) + CATTURA.
Rinforzo fra giorni (tappa T5, RIDORMI): rinforzo_passato(), solo con episodi fino a oggi.
"""
import math
import random

import config_imp as C
import diario as DI

BETA = 0.5                  # peso della posta in gioco come guadagno
TAU_MIN = 90.0              # minuti: la cattura decade con la distanza nel tempo
GAMMA = 0.3                 # forza della cattura (come la vecchia cascata)
GIORNI_PASSATO = 3          # giorni passati davanti (NOV e agenda)
MAX_RIGHE_PASSATO = 40
NEUTRO = "Niente di particolare."

DOMANDE = {
    "REL": ("Quanto cambia questo fatto quello che devi fare o sapere nei prossimi giorni? "
            "Rispondi con un numero da 1 (per niente) a 5 (moltissimo).", False),
    "REL_inv": ("Quanto è indifferente questo fatto per quello che dovrai fare o sapere nei prossimi giorni? "
                "Rispondi con un numero da 1 (per niente indifferente) a 5 (del tutto indifferente).", True),
    "POSTA": ("Se questa cosa andasse male, quanto perderesti in rapporti, casa, soldi, salute o lavoro? "
              "Rispondi con un numero da 1 (niente) a 5 (moltissimo).", False),
    "POSTA_inv": ("Se questa cosa andasse male, quanto sarebbe una cosa da poco per i tuoi rapporti, la casa, i soldi, "
                  "la salute o il lavoro? Rispondi con un numero da 1 (per niente da poco) a 5 (del tutto da poco).",
                  True),
}


def passato(G, e):
    """Le righe del passato di e: giorni prima (fino a GIORNI_PASSATO) e prima nello stesso giorno. Solo passato."""
    righe = [x for gg in range(max(1, e["giorno"] - GIORNI_PASSATO), e["giorno"] + 1) for x in G[gg]["episodi"]
             if (gg, x["posizione"]) < (e["giorno"], e["posizione"])]
    return "\n".join(f"- {x['data']}, {x['ora']}: {x['fatti'][0]}" for x in righe[-MAX_RIGHE_PASSATO:])


def intestazione(e):
    return f"Oggi, {e['data']}, alle {e['ora']}:"


class Votante:
    """Voto atteso 1-5 dai logprob della prossima cifra (stile G-Eval)."""

    def __init__(self, tok, model, CP):
        self.tok, self.model, self.CP = tok, model, CP
        self.ids = []
        for c in "12345":
            v = {tok(c, add_special_tokens=False)["input_ids"][-1], tok(" " + c, add_special_tokens=False)["input_ids"][-1]}
            self.ids.append(sorted(v))

    def voto(self, prompt, max_ctx=1024):
        CP = self.CP
        with CP.torch.no_grad():
            a = self.tok(prompt, add_special_tokens=False)["input_ids"][-max_ctx:]
            interno = CP._modello_interno(self.model)
            h = interno.model(input_ids=CP.torch.tensor([a], device=CP.DEV)).last_hidden_state[0, -1]
            lp = CP.torch.log_softmax(interno.lm_head(h).float(), -1)
        logp = [CP.torch.logsumexp(lp[ids], 0).item() for ids in self.ids]
        m = max(logp)
        p = [math.exp(x - m) for x in logp]
        return sum((k + 1) * q for k, q in enumerate(p)) / sum(p)


def prompt_voto(persona, ctx, e_testo, intest, domanda):
    return (f"{persona}\n\nEcco cosa ricordi dei giorni scorsi:\n{ctx or '- (niente)'}\n\n{intest} {e_testo}\n\n"
            f"Domanda: {domanda}\nRisposta:")


def ranghi(v):
    """Ranghi in [0,1] (pareggi alla media)."""
    if len(v) == 1:
        return [0.5]
    ordine = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[ordine[j + 1]] == v[ordine[i]]:
            j += 1
        for k in range(i, j + 1):
            r[ordine[k]] = (i + j) / 2 / (len(v) - 1)
        i = j + 1
    return r


def calcola(G, tok, model, CP, nll_media, log=print):
    """Segnali grezzi per ogni episodio di G. Ritorna {id: {...}}."""
    V = Votante(tok, model, CP)
    ris = {}
    eps = DI.tutti(G)
    for n, e in enumerate(eps):
        ctx = passato(G, e)
        intest = intestazione(e)
        con = nll_media(tok, model, "Diario dei giorni scorsi:\n" + ctx + "\n\n" + intest, " " + e["testo"])
        senza = nll_media(tok, model, intest, " " + e["testo"])
        r = {"NOV_grezza": round(con - senza, 4), "NLL_con": round(con, 4), "NLL_senza": round(senza, 4)}
        for k, (dom, inv) in DOMANDE.items():
            v = V.voto(prompt_voto(C.PERSONA, ctx, e["testo"], intest, dom))
            v0 = V.voto(prompt_voto(C.PERSONA, ctx, NEUTRO, intest, dom))
            if inv:
                v, v0 = 6 - v, 6 - v0
            r[k] = round(v - v0, 4)
        r["REL_grezza"] = round((r["REL"] + r["REL_inv"]) / 2, 4)
        r["POSTA_grezza"] = round((r["POSTA"] + r["POSTA_inv"]) / 2, 4)
        r.update({"famiglia": e["famiglia"], "giorno": e["giorno"], "generato": e["generato"], "utile": e["utile"],
                  "codice": e.get("codice"), "storia": e.get("storia", "-"), "ora": e["ora"],
                  "token": len(tok(e["testo"], add_special_tokens=False)["input_ids"]),
                  "parole": len(e["testo"].split())})
        ris[e["id"]] = r
        if n % 50 == 0:
            log(f"  segnali: {n}/{len(eps)}")
    return ris


def combina(G, ris):
    """Ranghi nel giorno, tag (OR morbido), guadagno della posta, cattura nel giorno. Scrive I in ris."""
    for g in G:
        ep = G[g]["episodi"]
        ids = [e["id"] for e in ep]
        N = ranghi([ris[i]["NOV_grezza"] for i in ids])
        R = ranghi([ris[i]["REL_grezza"] for i in ids])
        P = ranghi([ris[i]["POSTA_grezza"] for i in ids])
        tag = [1 - (1 - n) * (1 - r) for n, r in zip(N, R)]
        forza = [t * (1 + BETA * p) for t, p in zip(tag, P)]
        minuti = [DI.minuti(e["ora"]) for e in ep]
        for k, i in enumerate(ids):
            vicini = sum(forza[j] * math.exp(-abs(minuti[j] - minuti[k]) / TAU_MIN) for j in range(len(ids)) if j != k)
            catt = GAMMA * tag[k] * min(1.0, vicini)
            ris[i].update({"NOV": round(N[k], 3), "REL_r": round(R[k], 3), "POSTA_r": round(P[k], 3),
                           "tag": round(tag[k], 4), "CATTURA": round(catt, 4), "I": round(forza[k] + catt, 4)})


def rinforzo_passato(G, g, tok, model, nll_media, ris, k=3):
    """Tappa T5: quanto gli episodi di oggi (giorno g) 'richiamano' ognuno degli episodi passati (giorni < g).
    R_i = somma su j di oggi, fra i k passati piu' simili a j, di [L(x_j|vuoto) - L(x_j|x_i)]+, per NOV_i.
    Usa solo giorni fino a g: niente futuro."""
    passati = [e for gg in G if gg < g for e in G[gg]["episodi"] if e["famiglia"] != "D" or not e["generato"]]
    R = {}
    for ej in G[g]["episodi"]:
        pj = DI.parole(ej["testo"])
        vicini = sorted(passati, key=lambda x: -len(pj & DI.parole(x["testo"])))[:k]
        base = nll_media(tok, model, intestazione(ej), " " + ej["testo"])
        for ei in vicini:
            if not (pj & DI.parole(ei["testo"])):
                continue
            con = nll_media(tok, model, f"{ei['data']}, {ei['ora']}: {ei['testo']}\n\n{intestazione(ej)}",
                            " " + ej["testo"])
            R[ei["id"]] = R.get(ei["id"], 0.0) + max(0.0, base - con) * ris[ei["id"]].get("NOV", 0.5)
    return R


# ------------------------------------------------------------------------------------------ porta G0 nuova ------
def _auc(pos, neg):
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def auc_ic(pos, neg, cl_pos, cl_neg, B=C.BOOTSTRAP, seme=5, livello=0.90):
    """AUC con intervallo bootstrap a grappoli (per storia; un episodio senza storia e' un grappolo da solo)."""
    a = _auc(pos, neg)
    if a is None:
        return None
    def gruppi(v, cl):
        d = {}
        for x, c in zip(v, cl):
            d.setdefault(c, []).append(x)
        return list(d.values())
    gp, gn = gruppi(pos, cl_pos), gruppi(neg, cl_neg)
    rng = random.Random(seme)
    camp = []
    for _ in range(B):
        p = [x for g in (rng.choice(gp) for _ in gp) for x in g]
        n = [x for g in (rng.choice(gn) for _ in gn) for x in g]
        camp.append(_auc(p, n))
    camp.sort()
    lo, hi = camp[int((1 - livello) / 2 * B)], camp[int((1 + livello) / 2 * B) - 1]
    return {"auc": round(a, 3), "basso": round(lo, 3), "alto": round(hi, 3)}


def celle(diario_dir):
    """Etichette dei casi incrociati dagli appunti dell'autore: {codice: set(etichette)}."""
    import json
    out = {}
    j, m = diario_dir / "APPUNTI_AUTORE.json", diario_dir / "APPUNTI_AUTORE.md"
    if j.exists():
        for k, v in json.loads(j.read_text(encoding="utf-8")).items():
            if isinstance(v, list):
                for c in v:
                    out.setdefault(c, set()).add(k.split("_", 1)[1])
    elif m.exists():
        for riga in m.read_text(encoding="utf-8").splitlines():
            p = [x.strip() for x in riga.strip("|").split("|")]
            if len(p) >= 5 and p[0][:1] in "ABCDE" and p[0][1:].isdigit():
                out[p[0]] = {x.strip() for x in p[4].split(",")}
    return out


SINONIMI = {"secca": "secca", "emo": "emotiva_sociale", "emotiva_sociale": "emotiva_sociale", "piatta": "piatta",
            "date": "date_inutili", "date_inutili": "date_inutili", "inutili": "date_persone",
            "date_persone": "date_persone"}


def porta(ris, segnale="I", diario_dir=None, int_di=None, lung_di=None):
    """Porta G0 nuova (sezione 11.6). int_di/lung_di: {id: valore} dei confronti banali (date con regex, lunghezza)."""
    S = C.SOGLIE_G0_NUOVE
    test = {i: r for i, r in ris.items() if r["giorno"] in C.GIORNI_TEST}
    lab = celle(diario_dir) if diario_dir else {}
    lab = {c: {SINONIMI.get(x, x) for x in v} for c, v in lab.items()}

    def sel(f):
        ids = [i for i, r in test.items() if f(r)]
        return [test[i][segnale] for i in ids], [test[i]["storia"] if test[i]["storia"] != "-" else i for i in ids], ids

    def conf(fp, fn):
        p, cp, _ = sel(fp)
        n, cn, _ = sel(fn)
        return auc_ic(p, n, cp, cn)

    fam = lambda *ff: (lambda r: r["famiglia"] in ff)  # noqa: E731
    cell = lambda f, c: (lambda r: r["famiglia"] == f and c in lab.get(r["codice"], set()))  # noqa: E731
    out = {"A_vs_B": conf(fam("A"), fam("B")), "C_vs_D": conf(fam("C"), fam("D")),
           "Asecca_vs_Bemotiva": conf(cell("A", "secca"), cell("B", "emotiva_sociale")) if lab else None,
           "Cpiatta_vs_Ddate": conf(cell("C", "piatta"), cell("D", "date_persone")) if lab else None,
           "utili_vs_inutili": conf(lambda r: r["utile"], lambda r: not r["utile"]),
           "D_mano_vs_D_generate": conf(lambda r: r["famiglia"] == "D" and not r["generato"],
                                        lambda r: r["famiglia"] == "D" and r["generato"])}
    for nome, d in (("INT", int_di), ("LUNGHEZZA", lung_di)):
        if d:
            p = [d[i] for i, r in test.items() if r["famiglia"] == "A"]
            n = [d[i] for i, r in test.items() if r["famiglia"] == "B"]
            out[f"{nome}_A_vs_B"] = round(_auc(p, n), 3)
            p = [d[i] for i, r in test.items() if r["utile"]]
            n = [d[i] for i, r in test.items() if not r["utile"]]
            out[f"{nome}_utili_vs_inutili"] = round(_auc(p, n), 3)
    ok = lambda k, a, b: out[k] is not None and out[k]["auc"] >= a and out[k]["basso"] > b  # noqa: E731
    v = {"A_vs_B": ok("A_vs_B", *S["A_vs_B"]), "C_vs_D": ok("C_vs_D", *S["C_vs_D"])}
    for k in ("Asecca_vs_Bemotiva", "Cpiatta_vs_Ddate"):
        v[k] = out[k] is not None and out[k]["auc"] >= S["celle_incrociate"]
    if "INT_utili_vs_inutili" in out:
        v["meglio_di_INT"] = out["utili_vs_inutili"]["auc"] - out["INT_utili_vs_inutili"] >= S["sopra_INT"]
    d = out["D_mano_vs_D_generate"]
    v["autore"] = d is None or (abs(d["auc"] - 0.5) + 0.5 <= S["autore_max"])
    banale = max(out.get("INT_A_vs_B", 0), out.get("LUNGHEZZA_A_vs_B", 0))
    v["meglio_del_banale_AB"] = out["A_vs_B"]["auc"] - banale >= S["sopra_banale"]
    out["verifiche"] = v
    out["passa"] = all(v.values())
    return out
