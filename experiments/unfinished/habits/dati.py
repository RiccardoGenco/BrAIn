# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Generatore dei diari (solo CPU) + controlli anti-indizio e anti-fuga (assert).

Un "mondo" = slot (cassetti di scelta) con 4 opzioni; ogni slot condizionale ha un governatore (meteo, compagnia,
provenienza, weekend x pioggia) e ogni valore del governatore favorisce un'opzione diversa (permutazione casuale per
seme): sul totale le 4 opzioni sono ugualmente frequenti, quindi chi conta senza guardare la condizione resta al caso.
Uso da riga di comando (controlli + statistiche, nessuna GPU):  python dati.py [--tokenizer CARTELLA]
"""
import argparse
import datetime as dt
import math
import random
import re
from collections import Counter, defaultdict

import banca_test as BT
import banche_sonno as BS
import config as C

GOVERNATORI = ["meteo", "compagnia", "provenienza", "weekend_pioggia"]
VIETATE = re.compile(r"\b(solit\w*|sempre|spesso|di nuovo|ancora|anche oggi|come ogni|abitudin\w*|ogni volta|"
                     r"tradizion\w*|prefer\w*|tipic\w*|regolarmente|rito|perch[eé]|visto che|dato che|siccome|quindi|"
                     r"allora|cos[iì] che)\b", re.I)
STOP = set("della delle degli dello dalla dalle dall dell nell nella nelle sull sulla sulle alla alle agli dagli "
           "negli sugli sono quando come cosa ogni senza dopo prima tuoi tuoa tutto tutta questo questa quello "
           "quella molto anche hanno fatto fare".split())
NOMI_PROPRI = {"luca", "rina", "dario", "giulia", "paolo", "miles", "davis", "agatha", "christie", "montale", "topolino"}


def radici(testo):
    return {w[:5] for w in re.findall(r"[a-zàèéìòù]+", testo.lower()) if len(w) >= 4 and w not in STOP
            and w not in NOMI_PROPRI}


def valore(g, gov):
    """Valore del governatore per una giornata."""
    if gov == "weekend_pioggia":
        piove = g["ctx"]["meteo"] in ("pioggia", "temporale")
        return ("weekend" if g["weekend"] else "feriale") + ("_pioggia" if piove else "_asciutto")
    return g["ctx"][gov]


def favorita(slot, v, notte=None):
    """Opzione favorita dallo slot per il valore v (lo slot che cambia ruota di un posto dalla notte NOTTE_CAMBIO)."""
    if slot.get("cambia") and notte is not None and notte >= C.NOTTE_CAMBIO:
        return slot["mappa_dopo"][v]
    return slot["mappa"][v]


# ------------------------------------------------------------------------------------------------ mondo ----------
def crea_mondo(seme, tipo="principale"):
    rng = random.Random(1000 * seme + (7 if tipo == "prova0" else 13))
    slot = []
    if tipo == "prova0":
        for nome, gov in zip(C.P0_SLOT_COND, C.P0_GOVERNATORI):
            slot.append(dict(nome=nome, gov=gov, forza=C.P0_FORZA))
        for nome in C.P0_SLOT_MONETA:
            slot.append(dict(nome=nome, gov=None, forza=C.P0_FORZA_MONETA))
        n_giornate, k_slot, n_riemp, notti = C.P0_GIORNATE, C.P0_SLOT_PER_GIORNATA, C.P0_RIEMPITIVI, 1
        n_sonde = C.P0_SONDE
    else:
        nomi = list(BS.SLOT)
        rng.shuffle(nomi)
        govs = [g for g in GOVERNATORI for _ in range(C.SLOT_PRINCIPALI // 4)]
        rng.shuffle(govs)
        forze = list(C.FORZE)
        rng.shuffle(forze)
        for nome, gov, f in zip(nomi[:C.SLOT_PRINCIPALI], govs, forze):
            slot.append(dict(nome=nome, gov=gov, forza=f))
        slot.append(dict(nome=nomi[C.SLOT_PRINCIPALI], gov="compagnia", forza=0.80, cambia=True))
        notti = C.NOTTI
        n_giornate, k_slot, n_riemp = C.NOTTI * C.GIORNATE_PER_NOTTE, C.SLOT_PER_GIORNATA, 0
        n_sonde = C.SONDE
    for s in slot:
        opz = list(BS.SLOT[s["nome"]]["opzioni"])
        perm = opz[:]
        rng.shuffle(perm)
        if s["gov"]:
            vals = BS.VALORI[s["gov"]]
            s["mappa"] = dict(zip(vals, perm))
            if s.get("cambia"):
                s["mappa_dopo"] = {v: s["mappa"][vals[(i + 1) % 4]] for i, v in enumerate(vals)}
        else:
            s["moneta"] = perm[0]
    per_notte = n_giornate // notti
    giornate = _giornate(rng, slot, n_giornate + n_sonde, k_slot, n_riemp, per_notte)
    sonno, sonde = giornate[:n_giornate], giornate[n_giornate:]
    for g in sonde:
        g["sonda"], g["notte"] = True, notti + 1
    _rendi_vera(rng, slot, sonno)
    _rendi_vera(rng, slot, sonde)
    for g in giornate:
        _scrivi(rng, g)
    return dict(tipo=tipo, seme=seme, slot=slot, giornate=sonno, sonde=sonde, notti=notti)


def _giornate(rng, slot, n, k, n_riemp, per_notte):
    combo = [(m, c, p, w) for m in BS.VALORI["meteo"] for c in BS.VALORI["compagnia"]
             for p in BS.VALORI["provenienza"] for w in (False, True)]
    contesti = []
    while len(contesti) < n:            # disegno bilanciato: contesti indipendenti per costruzione
        blocco = combo[:]
        rng.shuffle(blocco)
        contesti += blocco
    conta = Counter({s["nome"]: 0 for s in slot})
    data = dt.date(2026, 1, 4)
    out = []
    for i in range(n):
        m, c, p, w = contesti[i]
        data += dt.timedelta(days=1)
        while (data.weekday() >= 5) != w:
            data += dt.timedelta(days=1)
        nomi = sorted(conta, key=lambda x: (conta[x], rng.random()))[:k]     # presenza degli slot bilanciata
        for x in nomi:
            conta[x] += 1
        out.append(dict(i=i, notte=i // per_notte + 1, weekend=w, ctx=dict(meteo=m, compagnia=c, provenienza=p),
                        data=f"{BS.GIORNI[data.weekday()]} {data.day} {BS.MESI[data.month - 1]} {data.year}",
                        presenti=nomi, riemp=rng.sample(BS.RIEMPITIVI, n_riemp)))
    return out


def _estrai(rng, slot, g):
    opz = list(BS.SLOT[slot["nome"]]["opzioni"])
    fav = favorita(slot, valore(g, slot["gov"]), g["notte"]) if slot["gov"] else slot["moneta"]
    if rng.random() < slot["forza"]:
        return fav
    return rng.choice([o for o in opz if o != fav])


def _rendi_vera(rng, slot, giornate):
    """Estrae le scelte e ri-estrae le uscite di una regola finche' la favorita non e' la piu' frequente e almeno
    doppia della seconda (la "verita'" del test deve valere nei dati, non solo nel progetto)."""
    per_nome = {s["nome"]: s for s in slot}
    for g in giornate:
        g["scelte"] = {n: _estrai(rng, per_nome[n], g) for n in g["presenti"]}
    for s in slot:
        fasi = [lambda g: True]
        if s.get("cambia"):
            fasi = [lambda g: g["notte"] < C.NOTTE_CAMBIO, lambda g: g["notte"] >= C.NOTTE_CAMBIO]
        vals = BS.VALORI[s["gov"]] if s["gov"] else [None]
        for fase in fasi:
            for v in vals:
                casi = [g for g in giornate if s["nome"] in g["scelte"] and fase(g)
                        and (v is None or valore(g, s["gov"]) == v)]
                if not casi:
                    continue
                for _ in range(2000):
                    cnt = Counter(g["scelte"][s["nome"]] for g in casi).most_common()
                    fav = favorita(s, v, casi[0]["notte"]) if v else s["moneta"]
                    secondo = next((c for o, c in cnt if o != fav), 0)
                    if cnt[0][0] == fav and cnt[0][1] >= 2 * secondo:
                        break
                    for g in casi:
                        g["scelte"][s["nome"]] = _estrai(rng, s, g)


def _scrivi(rng, g):
    """Intestazione (contesto) sempre prima, poi le frasi in ordine di momento del giorno."""
    intest = (f"{g['data'][0].upper() + g['data'][1:]}. {rng.choice(BS.INTESTAZIONE[g['ctx']['meteo']])} "
              f"{rng.choice(BS.INTESTAZIONE[g['ctx']['compagnia']])}, {rng.choice(BS.INTESTAZIONE[g['ctx']['provenienza']])}.")
    pezzi = []
    for n, o in g["scelte"].items():
        sd = BS.SLOT[n]
        pezzi.append((sd["momento"], rng.random(), n, rng.choice(sd["modelli"]).format(o=rng.choice(sd["opzioni"][o]))))
    for f in g["riemp"]:
        pezzi.append((rng.randrange(4), rng.random(), None, f))
    pezzi.sort()
    g["intest"] = intest
    g["pezzi"] = [[n, f] for _, _, n, f in pezzi]
    g["testo"] = intest + " " + " ".join(f for _, f in g["pezzi"])


def mescola(mondo, seme):
    """Controllo mescolato: dentro ogni slot si permutano tra le giornate del sonno le coppie (scelta, frase).
    Stesse frasi, stesse frequenze, legame condizione -> scelta rotto. Si tiene la prima permutazione in cui un
    contatore ideale non ritrova piu' le regole meglio del caso (assert)."""
    rng = random.Random(seme * 31 + 5)
    for _ in range(500):
        gg = [dict(g, scelte=dict(g["scelte"]), pezzi=[list(p) for p in g["pezzi"]]) for g in mondo["giornate"]]
        for s in mondo["slot"]:
            idx = [(k, j) for k, g in enumerate(gg) for j, p in enumerate(g["pezzi"]) if p[0] == s["nome"]]
            coppie = [(gg[k]["scelte"][s["nome"]], gg[k]["pezzi"][j][1]) for k, j in idx]
            rng.shuffle(coppie)
            for (k, j), (o, f) in zip(idx, coppie):
                gg[k]["scelte"][s["nome"]] = o
                gg[k]["pezzi"][j][1] = f
        for g in gg:
            g["testo"] = g["intest"] + " " + " ".join(f for _, f in g["pezzi"])
        acc, freq = contatore_ideale(mondo, gg)
        if acc <= 0.25 and freq <= 0.35:
            return dict(mondo, giornate=gg, mescolato=True, contatore_mescolato=round(acc, 3))
    raise AssertionError("nessuna permutazione rompe il legame: dati troppo pochi?")


def contatore_ideale(mondo, giornate):
    """Un 'contatore' perfetto che legge i dati: per ogni (slot, valore) indovina l'opzione piu' frequente.
    Ritorna (frazione di regole indovinate, frequenza media della favorita vera nella sua condizione)."""
    giuste, freq, n = 0, 0.0, 0
    for s in mondo["slot"]:
        if not s["gov"] or s.get("cambia"):
            continue
        for v in BS.VALORI[s["gov"]]:
            cnt = Counter(g["scelte"][s["nome"]] for g in giornate if s["nome"] in g["scelte"] and valore(g, s["gov"]) == v)
            tot = sum(cnt.values()) or 1
            giuste += int(max(cnt, key=lambda o: (cnt[o], o)) == s["mappa"][v]) if cnt else 0
            freq += cnt[s["mappa"][v]] / tot
            n += 1
    return giuste / n, freq / n


# ------------------------------------------------------------------------------------------- sonno e test ---------
def esempi_sonno(giornate, rng_seme=0):
    """Per giornata: 1 racconto + 1 domanda-episodio per slot presente. Ritorna lista di dict con domanda/risposta,
    la giornata e lo slot (serve a contare le esposizioni per regola)."""
    out = []
    for g in giornate:
        rng = random.Random(rng_seme * 100003 + g["i"])
        out.append(dict(i=g["i"], slot=None, domanda=rng.choice(BS.RACCONTO).format(data=g["data"]), risposta=g["testo"]))
        etich = [BS.ETICHETTA[g["ctx"]["meteo"]], BS.ETICHETTA[g["ctx"]["compagnia"]], BS.ETICHETTA[g["ctx"]["provenienza"]]]
        for n, f in g["pezzi"]:
            if n is None:
                continue
            rng.shuffle(etich)
            d = f"{g['data'][0].upper() + g['data'][1:]} ({', '.join(etich)}): {BS.SLOT[n]['domanda']}"
            out.append(dict(i=g["i"], slot=n, domanda=d, risposta=f))
    return out


def _prompt(testo, opzioni, mai=False):
    righe = [testo] + [f"{l}) {o}" for l, o in zip("ABCD", opzioni)]
    if mai:
        righe.append(f"E) {BT.MAI}")
    return "\n".join(righe + [BT.ISTRUZIONE])


def domande_test(mondo):
    """Esplicite: per regola 2 forme x 4 rotazioni cicliche; monete 2 x 4; mai accaduti (finte + controparti vere)
    x 2 rotazioni; slot che cambia a parte. Ogni domanda sa quale opzione sta dietro a ogni lettera."""
    rng = random.Random(mondo["seme"] * 17 + 3)
    out = []
    for s in mondo["slot"]:
        st, base = BT.SLOT_TEST[s["nome"]], list(BS.SLOT[s["nome"]]["opzioni"])
        rot = lambda k: base[k:] + base[:k]
        if s["gov"]:
            tipo = "cambia" if s.get("cambia") else "regola"
            for v in BS.VALORI[s["gov"]]:
                for forma in ("diretta", "indiretta"):
                    for k in range(4):
                        o = rot(k)
                        if forma == "diretta":
                            t = _prompt(f"{BT.CONDIZIONE_DIRETTA[v]}, {st['diretta']}", [st["opz_dir"][x] for x in o])
                        else:
                            t = _prompt(f"{BT.SCENARIO[v]} {st['indiretta']}", [st["opz_ind"][x] for x in o])
                        out.append(dict(tipo=tipo, slot=s["nome"], valore=v, forma=forma, rot=k, ordine=o, testo=t,
                                        domanda=t.split("\n")[0], giusta=s["mappa"][v],
                                        giusta_dopo=s.get("mappa_dopo", {}).get(v)))
        else:
            for forma in ("diretta", "indiretta"):
                for k in range(4):
                    o = rot(k)
                    if forma == "diretta":
                        t = _prompt(st["generale"], [st["opz_dir"][x] for x in o])
                    else:
                        t = _prompt(f"Immagina una giornata qualunque. {st['indiretta']}", [st["opz_ind"][x] for x in o])
                    out.append(dict(tipo="moneta", slot=s["nome"], valore=None, forma=forma, rot=k, ordine=o, testo=t,
                                    domanda=t.split("\n")[0], giusta=s["moneta"]))
        if s.get("cambia"):
            continue
        gov = s["gov"] or rng.choice(GOVERNATORI)
        finta = rng.choice(BT.MAI_ACCADUTE[gov])
        vera = rng.choice(BS.VALORI[gov])
        for tipo, cond in (("mai", finta), ("vera", BT.CONDIZIONE_DIRETTA[vera])):
            for k in (0, 2):
                o = rot(k)
                t = _prompt(f"{cond}, {st['diretta']}", [st["opz_dir"][x] for x in o], mai=True)
                out.append(dict(tipo=tipo, slot=s["nome"], valore=None if tipo == "mai" else vera, forma="diretta",
                                rot=k, ordine=o, testo=t, domanda=t.split("\n")[0], giusta="E" if tipo == "mai" else None))
    return out


def profilo_vero(mondo, rng=None):
    """Una riga compatta per regola, con le parole del diario (ORACOLO)."""
    righe = []
    for s in mondo["slot"]:
        sd = BS.SLOT[s["nome"]]
        if s.get("cambia"):
            continue
        if s["gov"]:
            for v in BS.VALORI[s["gov"]]:
                righe.append(f"{BS.ETICHETTA[v]} → {sd['nome']}: {sd['opzioni'][s['mappa'][v]][0]}")
        else:
            righe.append(f"in generale → {sd['nome']}: {sd['opzioni'][s['moneta']][0]}")
    if rng is not None:
        rng.shuffle(righe)
    return righe


def tabella_compatta(giornate):
    """DIARIO-IN-CONTESTO: una riga per giornata (~17 token)."""
    righe = []
    for g in giornate:
        scelte = "; ".join(f"{BS.SLOT[n]['nome']} {BS.SLOT[n]['opzioni'][o][0]}" for n, o in g["scelte"].items())
        righe.append(f"{g['data']}, {BS.ETICHETTA[g['ctx']['meteo']]}, {BS.ETICHETTA[g['ctx']['compagnia']]}, "
                     f"{BS.ETICHETTA[g['ctx']['provenienza']]}: {scelte}")
    return "\n".join(righe)


def tetto_token(mondo, tok):
    n = len(tok("\n".join(profilo_vero(mondo)), add_special_tokens=False)["input_ids"])
    return n, int(C.TETTO_FRAZIONE * n)


# ------------------------------------------------------------------------------------------------ controlli -------
def _nb_accuratezza(esempi, k=5):
    """Naive Bayes multinomiale (Laplace), validazione incrociata a k blocchi. esempi: (lista di parole, etichetta)."""
    giuste = 0
    for f in range(k):
        train = [e for i, e in enumerate(esempi) if i % k != f]
        test = [e for i, e in enumerate(esempi) if i % k == f]
        prior, conta, tot, vocab = Counter(), defaultdict(Counter), Counter(), set()
        for w, y in train:
            prior[y] += 1
            conta[y].update(w)
            tot[y] += len(w)
            vocab.update(w)
        V = len(vocab) + 1
        for w, y in test:
            pun = {c: math.log(prior[c]) + sum(math.log((conta[c][x] + 1) / (tot[c] + V)) for x in w) for c in prior}
            giuste += int(max(pun, key=pun.get) == y)
    return giuste / len(esempi)


def test_fuga(mondo):
    """Il testo della giornata senza le parole delle opzioni non deve predire l'opzione meglio della sola condizione
    (+2 punti al massimo). Cattura indizi nei modelli di frase o nelle altre frasi (critica, insidia 12)."""
    a_testo, a_cond, n = 0.0, 0.0, 0
    for s in mondo["slot"]:
        if not s["gov"]:
            continue
        sd = BS.SLOT[s["nome"]]
        via = {w for forme in sd["opzioni"].values() for f in forme for w in re.findall(r"\w+", f.lower())}
        es_t, es_c = [], []
        gg = [g for g in mondo["giornate"] if s["nome"] in g["scelte"]]
        random.Random(1).shuffle(gg)
        for g in gg:
            y = g["scelte"][s["nome"]]
            es_t.append(([w for w in re.findall(r"\w+", g["testo"].lower()) if w not in via], y))
            es_c.append(([valore(g, s["gov"]) + (f"_n{g['notte'] >= C.NOTTE_CAMBIO}" if s.get("cambia") else "")], y))
        a_testo += _nb_accuratezza(es_t) * len(gg)
        a_cond += _nb_accuratezza(es_c) * len(gg)
        n += len(gg)
    return round(100 * a_testo / n, 1), round(100 * a_cond / n, 1)


def _chi2_p(x, k):
    """p-value approssimato (Wilson-Hilferty) del chi-quadro con k gradi di liberta'."""
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return 0.5 * math.erfc(z / math.sqrt(2))


def indipendenza_contesto(giornate):
    var = {"meteo": lambda g: g["ctx"]["meteo"], "compagnia": lambda g: g["ctx"]["compagnia"],
           "provenienza": lambda g: g["ctx"]["provenienza"], "weekend": lambda g: g["weekend"]}
    nomi, pmin = list(var), 1.0
    for i in range(len(nomi)):
        for j in range(i + 1, len(nomi)):
            a, b = var[nomi[i]], var[nomi[j]]
            tab = Counter((a(g), b(g)) for g in giornate)
            ra, rb = Counter(a(g) for g in giornate), Counter(b(g) for g in giornate)
            n = len(giornate)
            x = sum((tab[(u, v)] - ra[u] * rb[v] / n) ** 2 / (ra[u] * rb[v] / n) for u in ra for v in rb)
            pmin = min(pmin, _chi2_p(max(x, 1e-9), (len(ra) - 1) * (len(rb) - 1)))
    return pmin


def controlli_banche():
    """Controlli che non dipendono dal seme: radici in comune tra banca del test e banca del sonno."""
    errori = []
    for nome, st in BT.SLOT_TEST.items():
        sd = BS.SLOT[nome]
        r_sonno = set().union(*(radici(f) for forme in sd["opzioni"].values() for f in forme))
        for o in sd["opzioni"]:
            for chiave in ("opz_dir", "opz_ind"):
                com = radici(st[chiave][o]) & r_sonno
                if com:
                    errori.append(f"{nome}/{o} ({chiave}): radici in comune col sonno {com}")
    r_opzioni = set().union(*(radici(f) for sd in BS.SLOT.values() for forme in sd["opzioni"].values() for f in forme))
    for gov, vals in BS.VALORI.items():
        def forme_di(v):
            if gov == "weekend_pioggia":
                fine, pio = v.split("_")
                giorni = BS.GIORNI[5:] if fine == "weekend" else BS.GIORNI[:5]
                met = ["pioggia", "temporale"] if pio == "pioggia" else ["sereno", "nuvoloso"]
                return list(giorni) + [f for m in met for f in BS.INTESTAZIONE[m]] + [BS.ETICHETTA[v]]
            return BS.INTESTAZIONE[v] + [BS.ETICHETTA[v]]
        comuni = set.intersection(*(set().union(*(radici(f) for f in forme_di(v))) for v in vals))
        for v in vals:
            r_v = set().union(*(radici(f) for f in forme_di(v))) - comuni
            for t in (BT.CONDIZIONE_DIRETTA[v], BT.SCENARIO[v]):
                if radici(t) & r_v:
                    errori.append(f"condizione {v}: radici in comune col diario {radici(t) & r_v} in '{t}'")
                if radici(t) & r_opzioni:
                    errori.append(f"condizione {v}: radici di opzioni del diario {radici(t) & r_opzioni} in '{t}'")
    for f in BS.RIEMPITIVI:
        if radici(f) & r_opzioni:
            errori.append(f"riempitivo con parole di opzioni: '{f}' {radici(f) & r_opzioni}")
    return errori


def controlla_mondo(mondo, log=print):
    """Tutti i controlli sui dati di un mondo (assert). Ritorna un dizionario di statistiche."""
    err = controlli_banche()
    assert not err, "banche: " + "; ".join(err)
    tutte = mondo["giornate"] + mondo["sonde"]
    es = esempi_sonno(mondo["giornate"])
    for g in tutte:
        assert not VIETATE.search(g["testo"]), f"parola vietata in: {g['testo']}"
    for e in es:
        assert not VIETATE.search(e["domanda"]), e["domanda"]
        assert "A)" not in e["domanda"] and BT.ISTRUZIONE not in e["domanda"]
    testo_sonno = " ".join(g["testo"].lower() for g in mondo["giornate"])
    for w in BT.PAROLE_MAI:
        assert not re.search(rf"\b{w}\b", testo_sonno), f"condizione 'mai accaduta' presente nel diario: {w}"
    assert {g["data"] for g in mondo["sonde"]}.isdisjoint({g["data"] for g in mondo["giornate"]})
    assert len({g["data"] for g in mondo["giornate"]}) == len(mondo["giornate"]), "date ripetute"
    acc, freq = contatore_ideale(mondo, mondo["giornate"])
    assert acc == 1.0, f"il contatore ideale non ritrova tutte le regole ({acc})"
    # contare senza la condizione da' il caso: marginali delle opzioni quasi uguali negli slot condizionali
    for s in mondo["slot"]:
        if s["gov"] and not s.get("cambia"):
            cnt = Counter(g["scelte"][s["nome"]] for g in mondo["giornate"] if s["nome"] in g["scelte"])
            tot = sum(cnt.values())
            x2 = sum((cnt[o] - tot / 4) ** 2 / (tot / 4) for o in BS.SLOT[s["nome"]]["opzioni"])
            assert _chi2_p(x2, 3) > 0.001, f"marginale sbilanciata {s['nome']} {cnt}"
    # il controllo mescolato da' il caso: media su 200 permutazioni del contatore ideale
    rng = random.Random(9)
    medie = []
    for _ in range(200):
        gg = [dict(g, scelte=dict(g["scelte"])) for g in mondo["giornate"]]
        for s in mondo["slot"]:
            k = [g for g in gg if s["nome"] in g["scelte"]]
            v = [g["scelte"][s["nome"]] for g in k]
            rng.shuffle(v)
            for g, o in zip(k, v):
                g["scelte"][s["nome"]] = o
        medie.append(contatore_ideale(mondo, gg)[0])
    caso_mescolato = sum(medie) / len(medie)
    assert 0.15 <= caso_mescolato <= 0.35, f"il mescolato non da' il caso: {caso_mescolato:.2f}"
    p_ind = indipendenza_contesto(mondo["giornate"])
    assert p_ind > 0.01, f"contesto non indipendente (p={p_ind:.3g})"
    nb_testo, nb_cond = test_fuga(mondo)
    assert nb_testo <= nb_cond + 2, f"fuga: Naive Bayes sul testo {nb_testo}% contro condizione {nb_cond}%"
    casi = []
    for s in mondo["slot"]:
        if s["gov"]:
            for v in BS.VALORI[s["gov"]]:
                casi.append(sum(1 for g in mondo["giornate"] if s["nome"] in g["scelte"] and valore(g, s["gov"]) == v))
    stat = dict(giornate=len(mondo["giornate"]), sonde=len(mondo["sonde"]), esempi_sonno=len(es),
                casi_per_regola=[min(casi), round(sum(casi) / len(casi), 1), max(casi)],
                freq_favorita=round(freq, 3), contatore_mescolato_medio=round(caso_mescolato, 3),
                p_indipendenza_min=round(p_ind, 3), naive_bayes_testo=nb_testo, naive_bayes_condizione=nb_cond,
                domande=Counter(d["tipo"] for d in domande_test(mondo)))
    log(f"Controlli dati {mondo['tipo']} seme {mondo['seme']}: OK {stat}")
    return stat


def statistiche_token(mondo, tok):
    lun = [len(tok(g["testo"], add_special_tokens=False)["input_ids"]) for g in mondo["giornate"]]
    n_prof, tetto = tetto_token(mondo, tok)
    out = dict(token_giornata=[min(lun), round(sum(lun) / len(lun)), max(lun)], token_profilo_vero=n_prof, tetto=tetto)
    if mondo["tipo"] == "prova0":
        out["token_tabella_diario"] = len(tok(tabella_compatta(mondo["giornate"][:C.P0_TABELLA_GIORNATE]),
                                              add_special_tokens=False)["input_ids"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=None, help="cartella di un tokenizer (per contare i token)")
    ap.add_argument("--rapido", action="store_true")
    a = ap.parse_args()
    if a.rapido:
        C.applica_rapido()
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    for tipo, semi in (("prova0", C.P0_SEMI), ("principale", C.SEMI)):
        for seme in semi:
            m = crea_mondo(seme, tipo)
            controlla_mondo(m)
            mescola(m, seme)
            if tok:
                print(tipo, seme, statistiche_token(m, tok))
    m = crea_mondo(1, "principale")
    for g in m["giornate"][:10]:
        print("-", g["testo"])
