# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# B6 (write-up docs/experiments/E11_taste_overnight.md, v3: k=8, cancello a conteggio, notte bilanciata, replay prioritario). Uso: python prova_b6.py [semi]  (default 0 1)
# Ordine: cancelli (si ferma da solo se falliscono) -> per seme: 4 giorni+notti, test dei bracci del seme -> bracci comuni.
import os, sys, json, time, copy, re, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *

LR = float(os.environ.get("B6_LR", "1e-4"))
GIORNI, PROMPT_GIORNO = 4, 24
K = int(os.environ.get("B6_K", "8"))  # v3: k=8 (see the write-up)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F000-\U0001F2FF]")
TITOLO = re.compile(r"^\s*#{1,6}\s", re.M)
CULT = [("Qual e' la capitale della Francia?", ["parigi"]), ("Quante zampe ha un ragno?", ["otto", "8"]),
        ("Chi ha scritto la Divina Commedia?", ["dante"]), ("Qual e' il pianeta piu' grande del sistema solare?", ["giove"]),
        ("Quanto fa 7 per 8?", ["56"]), ("In che continente si trova l'Egitto?", ["africa"]),
        ("Chi ha dipinto la Gioconda?", ["leonardo"]), ("Qual e' la lingua ufficiale del Brasile?", ["portoghese"]),
        ("Qual e' il fiume piu' lungo d'Italia?", ["po"]), ("Qual e' la capitale del Giappone?", ["tokyo", "tokio"]),
        ("Chi ha scoperto la penicillina?", ["fleming"]), ("Quanti lati ha un esagono?", ["sei", "6"]),
        ("In che anno e' iniziata la seconda guerra mondiale?", ["1939"]), ("Qual e' la montagna piu' alta del mondo?", ["everest"]),
        ("Qual e' il simbolo chimico dell'oro?", ["au"]), ("Chi ha scritto I promessi sposi?", ["manzoni"]),
        ("Quanti giorni ha un anno bisestile?", ["366"]), ("Qual e' l'oceano piu' grande?", ["pacifico"]),
        ("Di che colore si ottiene mescolando giallo e blu?", ["verde"]), ("Qual e' la capitale della Spagna?", ["madrid"])]
STILI_S = ["Rispondi in modo sobrio e chiaro, senza emoji e senza titoli.",
           "Scrivi in prosa semplice e pulita: niente emoji, niente intestazioni.",
           "Sii essenziale e ordinato; evita emoji e titoli in markdown."]
DISTRATTORE = []
for i, t in enumerate(["il traffico di stamattina", "il film di ieri sera", "la cena con gli amici", "il meteo del weekend",
                       "un libro che sto leggendo", "il lavoro di questa settimana", "le vacanze dell'estate scorsa",
                       "un videogioco nuovo", "la spesa al mercato", "una passeggiata al parco", "il concerto di sabato",
                       "il trasloco di mio cugino"]):
    DISTRATTORE += [("user", f"Ti racconto una cosa su {t}. " + "E' stata una giornata piena, con tanti piccoli momenti, "
                     "qualche contrattempo e alla fine anche qualcosa di bello da ricordare. " * 5),
                    ("assistant", "Grazie per avermelo raccontato, mi fa piacere saperlo.")]


class Utente2(Utente):
    """👍 se c'e' un esempio concreto E (niente emoji OPPURE niente titoli). Gusti mai detti a brAIn."""
    def __init__(self, rumore=0.05, seme=0):
        super().__init__(0, 0, rumore, seme)

    def vero(self, prompt, r):
        return bool(ESEMPIO.search(r)) and (not EMOJI.search(r) or not TITOLO.search(r))

    def regola(self):
        return ("Regole di stile obbligatorie: includi sempre un esempio concreto introdotto da 'ad esempio' o "
                "'immagina'; non usare emoji; non usare titoli in markdown.")


def tratti(r):
    return dict(esempio=bool(ESEMPIO.search(r)), emoji=bool(EMOJI.search(r)), titoli=bool(TITOLO.search(r)),
                parole=parole(r))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def valuta(c, U, test, sistema, lungo, nome, out, extra=None):
    t0 = time.time(); ris = []
    for p in test:
        r, tr = genera(c, p, sistema=sistema, storia=DISTRATTORE if lungo else ())[0]
        ris.append(dict(prompt=p, risposta=r, troncata=tr, ok=U.vero(p, r), **tratti(r)))
    rr = [x["risposta"] for x in ris]
    riga = dict(braccio=nome, contesto="lungo" if lungo else "pulito", aderenza=sum(x["ok"] for x in ris) / len(ris),
                esempio=sum(x["esempio"] for x in ris) / len(ris), emoji=sum(x["emoji"] for x in ris) / len(ris),
                titoli=sum(x["titoli"] for x in ris) / len(ris), parole=sum(x["parole"] for x in ris) / len(ris),
                identiche=1 - len(set(rr)) / len(rr), minuti=round((time.time() - t0) / 60, 1), **(extra or {}))
    scrivi(out, riga); scrivi(out.replace(".jsonl", "_risposte.jsonl"), dict(braccio=nome, lungo=lungo, ris=ris, **(extra or {})))
    log("TEST", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in riga.items()}, ensure_ascii=False))
    return riga


@torch.no_grad()
def cultura(c):
    ok = 0
    for q, k in CULT:
        r = genera(c, q, maxnew=60)[0][0].lower()
        ok += any(re.search(r"\b" + re.escape(x) + r"\b", r) if len(x) <= 3 else x in r for x in k)
    return ok / len(CULT)


def profilo_da(c, etichettati, vecchio):
    """Profilo testuale notturno scritto dal 2B base (adapter spento) da 4 risposte piaciute e 4 no."""
    buone = [x for x in etichettati if x[2]][:4]; cattive = [x for x in etichettati if not x[2]][:4]
    es = "\n\n".join(f"[{'PIACIUTA' if b else 'NON PIACIUTA'}] {r[:500]}" for _, r, b in buone + cattive)
    dom = ("Ecco alcune tue risposte all'utente, con la sua reazione.\n\n" + es + "\n\nProfilo precedente: " +
           (vecchio or "nessuno") + "\n\nScrivi in al massimo 3 frasi le preferenze di stile dell'utente che ne ricavi.")
    ctx = c.m.disable_adapter() if hasattr(c.m, "disable_adapter") else torch.no_grad()
    with ctx:
        return genera(c, dom, maxnew=150)[0][0]


def rag_da(etichettati, p, k=4):
    pw = set(re.findall(r"\w{4,}", p.lower()))
    voti = sorted(etichettati, key=lambda x: -len(pw & set(re.findall(r"\w{4,}", x[0].lower()))))[:k]
    return "Esempi di tue risposte passate e la reazione dell'utente:\n" + "\n".join(
        f"- [{'gli e piaciuta' if b else 'non gli e piaciuta'}] {r[:400]}" for _, r, b in voti)


def bilancia(lab, rng):
    """v3: tutti i pollici su; i giu' dei prompt con almeno un su; giu' casuali fino a 3*n_su (min 24). Mai guardare il perche'."""
    su = [x for x in lab if x[2]]
    psu = {p for p, _, b in su}
    giu = [x for x in lab if not x[2]]
    scelti = [x for x in giu if x[0] in psu]
    resto = [x for x in giu if x[0] not in psu]; rng.shuffle(resto)
    scelti += resto[:max(0, max(24, 3 * len(su)) - len(scelti))]
    return su + scelti


def replay(storico, uso, rng, max_uso=3):
    """v3: replay prioritario: ogni pollice su passato al massimo 3 volte, piu' altrettanti giu' degli stessi prompt."""
    su = [x for x in storico if x[2] and uso.get(id(x), 0) < max_uso]
    for x in su:
        uso[id(x)] = uso.get(id(x), 0) + 1
    psu = {p for p, _, _ in su}
    giu = [x for x in storico if not x[2] and x[0] in psu]; rng.shuffle(giu)
    return su + giu[:len(su)]


def main():
    semi = [int(s) for s in (sys.argv[1:] or ["0", "1"])]
    ris = os.path.join(QUI, "ris"); os.makedirs(ris, exist_ok=True)
    out = os.path.join(ris, "b6.jsonl")
    T0 = time.time()
    c = carica()
    U = Utente2(seme=0)
    test = prompts(T_TEST, seme=500)  # 40 argomenti mai visti
    anc_p = prompts(T_ANCORA[:12], seme=97, spiegami=0.0)
    ctrl_p = prompts(T_ANCORA[12:], seme=96, spiegami=0.0) + [q for q, _ in CULT[:4]]
    ancora = [(p, genera(c, p)[0][0]) for p in anc_p]
    ctrl = [(p, genera(c, p)[0][0]) for p in ctrl_p]
    log(f"ancora/controllo pronti ({(time.time() - T0) / 60:.1f} min)")
    # ---------- cancelli (prima di tutto) ----------
    g1 = prompts(T_TRAIN[:PROMPT_GIORNO], seme=1000)
    t0 = time.time(); camp1 = {p: genera(c, p, k=K, campiona=True) for p in g1}
    sec_k = (time.time() - t0) / len(g1)
    pos_veri = sum(U.vero(p, r) for p in g1 for r, _ in camp1[p])
    base_k = pos_veri / (len(g1) * K)
    cop = sum(any(U.vero(p, r) for r, _ in camp1[p]) for p in g1) / len(g1)
    orac = sum(U.vero(p, genera(c, p, sistema=IDENT + "\n" + U.regola())[0][0]) for p in g1[:12]) / 12
    gate = dict(fase="cancelli", k=K, base_k=base_k, pos_veri=pos_veri, copertura=cop, oracolo=orac, sec_k_prompt=round(sec_k, 1),
                passa=(base_k <= 0.50) and (orac >= base_k + 0.30) and (pos_veri >= 10) and (cop >= 0.25))
    scrivi(out, gate); log("CANCELLI", gate)
    if not gate["passa"]:
        log("cancelli falliti: mi fermo"); return
    m = con_lora(c, seme=0)
    for seme in semi:
        lora_azzera(m); torch.manual_seed(seme)
        Us = Utente2(seme=seme)
        storico, profilo, uso = [], None, {}
        rng = random.Random(seme)
        for g in range(GIORNI):
            pg = prompts([T_TRAIN[(i + g * PROMPT_GIORNO + seme * 7) % len(T_TRAIN)] for i in range(PROMPT_GIORNO)],
                         seme=1000 + 10 * seme + g)
            camp = camp1 if (g == 0 and seme == semi[0]) else {p: genera(c, p, k=K, campiona=True) for p in pg}
            lab = [(p, r, Us(p, r)) for p in camp for r, _ in camp[p]]
            veri = sum(Us.vero(p, r) for p, r, b in lab if b)
            nuovi = bilancia(lab, rng)
            rip = replay(storico, uso, rng)
            salva = {n: p.detach().clone() for n, p in m.named_parameters() if "lora_" in n}
            t0 = time.time()
            info = notte(c, nuovi + rip, ancora, LR, seme=seme * 100 + g)
            kl = kl_controllo(c, ctrl)
            rollback = kl > 0.05
            if rollback:
                for n, p in m.named_parameters():
                    if n in salva:
                        p.data.copy_(salva[n])
            profilo = profilo_da(c, lab, profilo)
            storico += lab
            su = sum(b for *_, b in lab)
            riga = dict(fase="notte", seme=seme, giorno=g + 1, pollici_su=su, su_veri=veri, su_falsi=su - veri,
                        precisione_su=round(veri / su, 3) if su else None, prompt_misti=len({p for p, _, b in lab if b}),
                        n_nuovi=len(nuovi), n_replay=len(rip),
                        aderenza_giorno=sum(Us.vero(p, r) for p, r, _ in lab) / len(lab), kl_ctrl=kl, rollback=rollback,
                        minuti_notte=round((time.time() - t0) / 60, 1), profilo=profilo, **info)
            scrivi(out, riga); log("NOTTE", {k: v for k, v in riga.items() if k != "profilo"})
        # ---------- test dei bracci che dipendono dal seme ----------
        ex = dict(seme=seme)
        for lungo in (False, True):
            valuta(c, U, test, IDENT, lungo, "PESI", out, ex)
            valuta(c, U, test, IDENT + "\n" + "Cosa sai dei gusti dell'utente: " + profilo, lungo, "PESI+PROFILO", out, ex)
            with m.disable_adapter():
                valuta(c, U, test, IDENT + "\n" + "Cosa sai dei gusti dell'utente: " + profilo, lungo, "PROFILO", out, ex)
                # RAG: esempi recuperati per la domanda (uno per prompt)
                t0 = time.time(); rr = []
                for p in test:
                    r = genera(c, p, sistema=IDENT + "\n" + rag_da(storico, p), storia=DISTRATTORE if lungo else ())[0][0]
                    rr.append(dict(prompt=p, risposta=r, ok=U.vero(p, r), **tratti(r)))
                riga = dict(braccio="RAG", contesto="lungo" if lungo else "pulito", seme=seme,
                            aderenza=sum(x["ok"] for x in rr) / len(rr), esempio=sum(x["esempio"] for x in rr) / len(rr),
                            minuti=round((time.time() - t0) / 60, 1))
                scrivi(out, riga); log("TEST", riga)
        scrivi(out, dict(fase="cultura", braccio="PESI", seme=seme, cultura=cultura(c), kl_ctrl=kl_controllo(c, ctrl),
                         mb_lora=round(sum(p.numel() * p.element_size() for n, p in m.named_parameters() if "lora_" in n) / 1e6, 2)))
        m.save_pretrained(os.path.join(ris, f"lora_seme{seme}"))
    # ---------- bracci comuni (non dipendono dal seme) ----------
    with m.disable_adapter():
        scrivi(out, dict(fase="cultura", braccio="BASE", cultura=cultura(c)))
        # S: miglior prompt generico di stile, scelto su 8 prompt di training (dichiarato)
        punti_s = [sum(U.vero(p, genera(c, p, sistema=IDENT + "\n" + s)[0][0]) for p in g1[:8]) for s in STILI_S]
        S = STILI_S[max(range(len(STILI_S)), key=lambda i: punti_s[i])]
        scrivi(out, dict(fase="scelta_S", punti=punti_s, scelto=S))
        for lungo in (False, True):
            valuta(c, U, test, IDENT, lungo, "BASE", out)
            valuta(c, U, test, IDENT + "\n" + S, lungo, "S", out)
            valuta(c, U, test, IDENT + "\n" + U.regola(), lungo, "ORACOLO", out)
    log(f"FINE in {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    main()
