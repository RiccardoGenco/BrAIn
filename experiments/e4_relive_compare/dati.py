# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Rivivere 2 - generatore dei dati (solo CPU) e controlli anti-fuga (spec 5.2).

Per ogni notte (seme = numero della notte): 8 diari da 4 eventi (32 eventi diversi), date con mesi e giorni tutti
diversi, 4 diari "R", le stesse 11 domande di sonno per diario per tutte le condizioni, 22 domande di test per diario,
12 problemi di aritmetica. I 16 eventi non usati nella notte forniscono gli eventi "mai accaduti" del test.

Banche: si rileggono dal disco a ogni run (banche/eventi_C.py, eventi_S.py, eventi_T.py). Per S e T ogni evento ha
2 alternative: si prende la PRIMA che passa i controlli automatici; se nessuna passa ci si ferma con un errore chiaro.
- S: si sceglie una volta per tutte (niente parole di tempo, diversa da C, almeno una T compatibile).
- T: si sceglie per notte (vedi genera_notte: correzione del controllo 1, scritta anche nel LEGGIMI).

Controlli (assert, spec 5.2):
 1. le radici di T (prime 5 lettere, senza parole vuote, con la lista delle forme irregolari) non compaiono nella
    C e nella S dello stesso evento ne' nel testo fisso del sonno (le radici di altri eventi: registrate a parte);
 2. niente parole di tempo in T e S;
 3. nessuna sequenza di 3 parole in comune tra i modelli di domanda del sonno e quelli del test;
 4. chiavi uniche dentro la notte (date, mesi, giorni, eventi, parole chiave);
 5. nessuna stringa del test compare nei dati del sonno.
"""
import importlib.util
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import formati as FM

# ------------------------------------------------------------------------------- parole e radici -----------------
PAROLE_VUOTE = set("""
ho hai ha abbiamo avete hanno avevo aveva sono sei e è ed o od il lo la i gli le l un uno una un' di del dello della
dei degli delle dell a al allo alla ai agli alle all da dal dallo dalla dai dagli dalle dall in nel nello nella nei
negli nelle nell con col coi su sul sullo sulla sui sugli sulle sull per tra fra mi ti si ci vi me te se ne mio mia
miei mie tuo tua tuoi tue suo sua suoi sue nostro nostra che chi cui non ma anche come quel quella quelle quelli
quello quei questo questa questi queste fatto fatta fatti fare dato data dati dare stato stata avuto essere avere
po più molto tutto tutti tutta tutte ogni qualche alcuni alcune alcuna qualcosa cosa cose mai sempre già ancora
mio miei d c s qui lì là
""".split())

# Parole di tempo o d'ordine vietate in T e S (problema 6: rivelerebbero l'ordine senza memoria).
PAROLE_TEMPO = set("""
prima poi dopo infine finalmente dopodiché successivamente precedentemente intanto frattempo durante mentre subito
appena presto tardi ieri oggi domani stamattina stasera stanotte mattina mattino mattinata pomeriggio sera serata
notte nottata alba tramonto mezzogiorno mezzanotte colazione pranzo cena merenda aperitivo ora ore orario minuti
inizio fine primo seconda secondo terzo terza quarto quarta
""".split())

# Forme irregolari e famiglie di parole che le prime 5 lettere non riconoscono (letto/leggere, pagato/pagare...).
# Tutte le parole della stessa riga hanno la stessa "radice". Scritte guardando il vocabolario della banca C.
_FAMIGLIE = """
legg: letto letta letti lette leggere leggo lettura letture lettore
scriv: scritto scritta scritti scrivere scrivo scrittura scrivania
prend: preso presa presi prese prendere prendo
mett: messo messa messi mettere metto
ved: visto vista visti vedere vedo
apr: aperto aperta aprire apro
chiud: chiuso chiusa chiudere chiudo chiusura
dir: detto detta dire dico
romp: rotto rotta rotti rompere
spend: speso spesa spendere spesa spese
perd: perso persa persi perse perdere perduto perduta
togl: tolto tolta togliere tolgo
cuoc: cotto cotta cuocere cottura
ping: dipinto dipinta dipingere pittura pittore pittori dipinti pitturato
cuc: cucito cucita cucire cucitura cuciture
foto: foto fotografato fotografata fotografia fotografie fotografare
bici: bici bicicletta biciclette
pag: pagato pagata pagare pago pagamento pagamenti
stir: stirato stirata stirati stirare stiro stiratura
pul: pulito pulita puliti pulire pulizia pulizie
lav: lavato lavata lavati lavare lavaggio lavo
nonn: nonna nonno nonni nonne
frig: frigo frigorifero frigoriferi
disc: disco dischi discoteca
dent: dente denti dentista dentiera
gioc: gioco giochi giocato giocare giocattolo giocattoli
ricerc: cercato cercata cercare cerco ricerca ricercato
nuov: nuovo nuova nuovi nuove
tradu: tradotto tradotta tradurre traduzione traduttore
vuot: vuoto vuota svuotato svuotata svuotare
banc: banca banche banco bancomat bancario
voc: vocale vocali voce voci
libr: libro libri libreria
ordin: ordine riordinato riordinare riordino ordinato ordinare
pacc: pacco pacchi pacchetto pacchetti
mont: montato montata montare montaggio
vend: venduto venduta vendere vendita
compr: comprato comprata comprare compro compratore compratori compera
vest: vestiti vestito vestire
"""
FORME_IRREGOLARI = {}
for _r in _FAMIGLIE.strip().splitlines():
    _rad, _parole = _r.split(":")
    for _p in _parole.split():
        FORME_IRREGOLARI.setdefault(_p, "#" + _rad.strip())


def parole(testo):
    """Parole minuscole; l'apostrofo separa ("un'occhiata" -> "un", "occhiata"). Le lettere accentate restano."""
    t = unicodedata.normalize("NFC", testo.lower()).replace("’", "'")
    return re.findall(r"[a-zàèéìíòóù]+", t)


def radice(p):
    return FORME_IRREGOLARI.get(p, p[:5])


def radici(testo):
    """Radici delle parole piene: prime 5 lettere, senza parole vuote e senza parole di 1-2 lettere."""
    return {radice(p) for p in parole(testo) if p not in PAROLE_VUOTE and len(p) >= 3}


def radici4(testo):
    return {p[:4] for p in parole(testo) if p not in PAROLE_VUOTE and len(p) >= 4}


def parole_tempo(testo):
    return sorted(set(parole(testo)) & PAROLE_TEMPO)


def ngrammi(modello, n=3):
    """3-grammi di parole del testo FISSO di un modello: i segnaposto {..} spezzano la frase."""
    out = set()
    for pezzo in re.split(r"\{[^}]*\}", modello):
        w = parole(pezzo)
        out |= {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    return out


def posizioni_eventi(testo, radici_per_evento):
    """{evento: indice della prima parola del testo che appartiene all'evento} (None se assente).
    Ogni evento ha radici (confronto sulla radice) e prefissi della parola chiave scritti come "^prefisso"
    (confronto sull'inizio della parola: "francob" non scambia "francobolli" con "francese")."""
    pp = parole(testo)
    rr = [radice(p) for p in pp]
    out = {}
    for e, rad in radici_per_evento.items():
        pref = [x[1:] for x in rad if x.startswith("^")]
        out[e] = next((k for k, r in enumerate(rr) if r in rad or any(pp[k].startswith(x) for x in pref)), None)
    return out


# ------------------------------------------------------------------------------- banche ---------------------------
def _modulo(percorso):
    spec = importlib.util.spec_from_file_location(Path(percorso).stem, percorso)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _dizionario(mod, ids, nome):
    for v in vars(mod).values():
        if isinstance(v, dict) and set(v) >= set(ids):
            return v
    raise SystemExit(f"ERRORE: in {nome} non trovo un dizionario id -> 2 alternative con tutti i 48 id di eventi_C.")


def carica_banche(cartella):
    cartella = Path(cartella)
    mancano = [f for f in ("eventi_C.py", "eventi_S.py", "eventi_T.py") if not (cartella / f).exists()]
    if mancano:
        raise SystemExit(f"ERRORE: mancano le banche {mancano} in {cartella}")
    ev = _modulo(cartella / "eventi_C.py").EVENTI_C
    ids = [e[0] for e in ev]
    S = _dizionario(_modulo(cartella / "eventi_S.py"), ids, "eventi_S.py")
    T = _dizionario(_modulo(cartella / "eventi_T.py"), ids, "eventi_T.py")
    banca = {}
    for eid, c, chiave in ev:
        for nome, d in (("S", S), ("T", T)):
            assert isinstance(d[eid], (list, tuple)) and len(d[eid]) >= 1 and all(isinstance(x, str) for x in d[eid]), \
                f"{nome}[{eid}] deve essere una lista di frasi"
        banca[eid] = {"C": c, "chiave": chiave, "S_alt": list(S[eid]), "T_alt": list(T[eid])}
    assert len(banca) == 48, f"la banca C deve avere 48 eventi, ne ha {len(banca)}"
    return banca


def scegli_S(banca):
    """S: la prima alternativa senza parole di tempo, diversa da C e con almeno una T compatibile (nessuna radice in
    comune). Si guarda T solo per sapere SE esiste una coppia valida: altrimenti il controllo 1 boccerebbe l'evento in
    ogni notte. Errore chiaro, con TUTTI gli eventi da correggere, se per qualche evento nessuna alternativa passa."""
    scelta, alt, errori = {}, {}, []
    for eid, b in banca.items():
        ok = [s for s in b["S_alt"] if not parole_tempo(s) and s.strip().lower() != b["C"].lower()
              and any(not motivi_T(t, b["C"], s, None) for t in b["T_alt"])]
        if not ok:
            dett = "; ".join(f"S «{s}» + T «{t}»: {motivi_T(t, b['C'], s, None) or 'S con parole di tempo'}"
                             for s in b["S_alt"] for t in b["T_alt"])
            errori.append(f"  {eid} «{b['C']}»: {dett}")
            continue
        scelta[eid] = ok[0]
        alt[eid] = b["S_alt"].index(ok[0]) + 1
    if errori:
        raise SystemExit("ERRORE banche S/T: per questi eventi nessuna coppia (S, T) passa i controlli automatici "
                         "(parole di tempo; radici di T in comune con C o S). Aggiungere un'alternativa in eventi_T.py "
                         "o eventi_S.py (le liste possono avere piu' di 2 frasi):\n" + "\n".join(errori))
    return scelta, alt


def motivi_T(t, c, s, radici_sonno):
    """Perche' una T non va bene (lista vuota = va bene)."""
    m = []
    if parole_tempo(t):
        m.append(f"parole di tempo {parole_tempo(t)}")
    rt = radici(t)
    if rt & radici(c):
        m.append(f"radici in comune con C {sorted(rt & radici(c))}")
    if rt & radici(s):
        m.append(f"radici in comune con S {sorted(rt & radici(s))}")
    if radici_sonno is not None and rt & radici_sonno:
        m.append(f"radici presenti nel sonno della notte {sorted(rt & radici_sonno)}")
    return m


def radici_distintive(banca, S, eid, campi=("C",)):
    """Radici che identificano l'evento: quelle della parola chiave e delle sue frasi (C, ed eventualmente S) che
    nessun altro evento della banca usa. Servono a ritrovare l'evento in un testo libero."""
    def rad(e, campi):
        r = set()
        for c in campi:
            r |= radici(banca[e]["C"] if c == "C" else S[e])
        return r
    altri = set()
    for e in banca:
        if e != eid:
            altri |= rad(e, ("C", "S"))
    k = banca[eid]["chiave"].lower()
    parole_altri = {w for e in banca if e != eid for w in parole(banca[e]["C"] + " " + S[e])}
    pref = k[:max(4, len(k) - 2)]
    while len(pref) < len(k) and any(w.startswith(pref) for w in parole_altri):   # piante / piantato
        pref = k[:len(pref) + 1]
    proprie = (rad(eid, campi) - altri) | {"^" + pref}
    return sorted(proprie)


# ------------------------------------------------------------------------------- una notte --------------------------
DOMANDE_PER_DIARIO = 22


def _diari(rng, banca, cfg):
    ids = list(banca)
    scelti = rng.sample(ids, cfg.DIARI_PER_NOTTE * cfg.EVENTI_PER_DIARIO)
    mai = [e for e in ids if e not in scelti]
    mesi = rng.sample(range(12), cfg.DIARI_PER_NOTTE)
    giorni = rng.sample(cfg.GIORNI, cfg.DIARI_PER_NOTTE)
    diari = []
    for n in range(cfg.DIARI_PER_NOTTE):
        dids = scelti[n * 4:(n + 1) * 4]
        diari.append({"n": n, "data": f"{giorni[n]} {cfg.MESI[mesi[n]]}", "mese": mesi[n], "giorno": giorni[n],
                      "ids": dids, "eventi": [banca[e]["C"] for e in dids]})
    return diari, mai


def _slot_sonno(rng, diari, R, cfg):
    """11 slot per diario: 2 racconti, 3 subito dopo, 3 appena prima, 3 quale prima (3 coppie su 6)."""
    coppie_tutte = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    slot, viste = [], {}
    for d in diari:
        n = d["n"]
        cop = rng.sample(coppie_tutte, cfg.COPPIE_SONNO)
        viste[n] = [list(c) for c in cop]
        righe = [{"tipo": "racconto", "variante": 0, "menzioni": []}, {"tipo": "racconto", "variante": 1, "menzioni": []}]
        righe += [{"tipo": "dopo", "menzioni": [i]} for i in (0, 1, 2)]
        righe += [{"tipo": "prima", "menzioni": [i]} for i in (1, 2, 3)]
        for i, j in cop:                      # ordine nella domanda a caso
            righe.append({"tipo": "quale", "menzioni": [i, j] if rng.random() < 0.5 else [j, i]})
        # diari R: meta' esatta delle 9 domande con eventi usa le forme S (5 e 4 alternati: 18 su 36 per notte)
        con_eventi = [k for k, r in enumerate(righe) if r["menzioni"]]
        quante = 0
        if n in R:
            quante = 5 if sorted(R).index(n) % 2 == 0 else 4
        usa = set(rng.sample(con_eventi, quante)) if quante else set()
        for k, r in enumerate(righe):
            r.update({"diario": n, "slot": k, "usa_S": k in usa})
            slot.append(r)
    return slot, viste


def _testi_sonno(notte_dati):
    """Tutto il testo che il sonno della notte vede, per tutte le condizioni costruite a regole.
    E-AUTO = indizi di E+C+R + ragionamento del maestro: il ragionamento si filtra a parte (valuta.verifica_traccia)."""
    testi = []
    for cond in ("E", "EC", "ECR", "MCT", "PAM", "MIX"):
        for es in FM.esempi_condizione(cond, notte_dati):
            testi += [es["domanda"], es["pensiero"] or "", es["risposta"]]
    return testi


def _domande_test(rng, notte_dati, T, mai_usati):
    """22 domande per diario: 12 quale prima (forme T, 6 coppie x 2 ordini), 4 quale prima (forme C, 2 coppie x 2),
    4 si'/no a lettere (2 veri, 1 di un altro giorno, 1 mai accaduto; ordine si'/no invertito in meta'),
    2 racconti (con e senza pensiero)."""
    diari = notte_dati["diari"]
    coppie_tutte = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    items = []
    for d in diari:
        n, data = d["n"], d["data"]
        viste = [tuple(sorted(c)) for c in notte_dati["coppie_viste"][str(n)]]

        def ordine(i, j, forma):
            f = (lambda k: T[d["ids"][k]]) if forma == "T" else (lambda k: d["eventi"][k])
            for x, y in ((i, j), (j, i)):
                items.append({"diario": n, "tipo": "ordine", "forma": forma, "coppia": [i, j], "x": x, "y": y,
                              "vista": (i, j) in viste, "distanza": j - i, "giusta": "A" if x < y else "B",
                              "domanda": FM.TEST_ORDINE.format(data=data, x=f(x), y=f(y))})
        for i, j in coppie_tutte:
            ordine(i, j, "T")
        non_viste = [c for c in coppie_tutte if c not in viste]
        for i, j in (rng.choice(viste), rng.choice(non_viste)):
            ordine(i, j, "C")
        # si'/no: 2 veri (T), 1 di un altro diario della notte (T), 1 mai accaduto (T di un evento non usato)
        veri = rng.sample(range(4), 2)
        altro_d = rng.choice([x for x in diari if x["n"] != n])
        altro = rng.choice(altro_d["ids"])
        mai = mai_usati[n]
        casi = [("vero", d["ids"][veri[0]]), ("vero", d["ids"][veri[1]]), ("altro_giorno", altro), ("mai", mai)]
        si_primo = [True, False] if rng.random() < 0.5 else [False, True]
        si_primo = [si_primo[0], si_primo[1], si_primo[1], si_primo[0]]    # un vero e un falso con A) si'
        for (tipo, eid), sp in zip(casi, si_primo):
            vero = tipo == "vero"
            a, b = ("sì", "no") if sp else ("no", "sì")
            giusta = "A" if (vero == sp) else "B"
            items.append({"diario": n, "tipo": "sino", "forma": "T", "sino": tipo, "evento": eid, "si_in_A": sp,
                          "giusta": giusta, "domanda": FM.TEST_SINO.format(data=data, x=T[eid], a=a, b=b)})
        for pens in (True, False):
            items.append({"diario": n, "tipo": "racconto", "forma": "-", "pensiero": pens,
                          "domanda": FM.TEST_RACCONTO.format(data=data)})
    for k, it in enumerate(items):
        it["id"] = k
        it.setdefault("pensiero", True)
    return items


def _aritmetica(rng, n):
    """Problemi con risposta intera, diversi per ogni notte (48 sulle 4 notti)."""
    nomi = ["Luca", "Marta", "Giorgio", "Elena", "Paolo", "Sara"]
    cose = ["biglie", "figurine", "matite", "caramelle", "cartoline", "conchiglie"]
    out = []
    for k in range(n):
        a, b, c = rng.randint(12, 49), rng.randint(3, 11), rng.randint(5, 30)
        if k % 2 == 0:
            out.append({"domanda": f"Quanto fa {a} per {b} più {c}? Dai il risultato come numero.", "risposta": a * b + c})
        else:
            nome, cosa = rng.choice(nomi), rng.choice(cose)
            out.append({"domanda": f"{nome} ha {a * b} {cosa} e le divide in parti uguali tra {b} amici, "
                                   f"poi ne aggiunge {c} a ciascuna parte. Quante {cosa} ha ogni amico?",
                        "risposta": a + c})
    return out


def radici_fisse_sonno(nd, banca):
    """Radici del testo FISSO del sonno (modelli di domanda, rivissuto, MCT, PAM, confronto): tutto il testo del
    sonno meno le frasi degli eventi e le date. Una T con queste radici e' bocciata sempre."""
    frasi = sorted({banca[e]["C"] for d in nd["diari"] for e in d["ids"]} |
                   {nd["S"][e] for d in nd["diari"] for e in d["ids"]} | {d["data"] for d in nd["diari"]},
                   key=len, reverse=True)
    out = set()
    for t in _testi_sonno(nd):
        for f in frasi:
            t = t.replace(f, " ")
        out |= radici(t)
    return out


def genera_notte(notte, banca, S, cfg):
    """Dati completi di una notte (seme = numero della notte). Ritorna il dizionario salvato in notte<N>/dati.json.

    Scelta di T (correzione della spec, vedi LEGGIMI): il controllo 1 alla lettera ("nessuna radice di T in alcun
    testo del sonno della notte") con 32 eventi per notte e' impossibile da soddisfare con queste banche (200
    estrazioni provate: parole come porta, carta, auto, quadri tornano sempre in qualche altro evento). Quindi:
    - OBBLIGATORIO (assert): nessuna radice di T in comune con la C e la S dello STESSO evento e con il testo fisso
      del sonno (modelli, rivissuto, MCT, PAM, confronto): queste sono le vere fughe;
    - PREFERITO: tra le alternative valide si prende la prima che non ha radici in comune nemmeno con gli ALTRI
      eventi della notte; se non c'e', si accetta la sovrapposizione e la si registra (analisi secondaria: le domande
      con sovrapposizione si riportano a parte nel riepilogo)."""
    rng = random.Random(notte)
    diari, mai = _diari(rng, banca, cfg)
    R = sorted(rng.sample(range(cfg.DIARI_PER_NOTTE), cfg.DIARI_R))
    for d in diari:
        d["R"] = d["n"] in R
    slot, viste = _slot_sonno(rng, diari, set(R), cfg)
    nd = {"notte": notte, "seme_dati": notte, "diari": diari, "R": R,
          "slot_sonno": slot, "coppie_viste": {str(k): v for k, v in viste.items()}, "mai_accaduti": mai,
          "S": {e: S[e] for e in banca}, "slot_senza_pensiero_mix": list(cfg.SLOT_SENZA_PENSIERO_MIX),
          "ordine_calendario": sorted(range(len(diari)), key=lambda k: (diari[k]["mese"], diari[k]["giorno"]))}
    fisse = radici_fisse_sonno(nd, banca)
    rad_sonno = set()
    for t in _testi_sonno(nd):
        rad_sonno |= radici(t)
    mai_usati = dict(zip(range(cfg.DIARI_PER_NOTTE), rng.sample(mai, cfg.DIARI_PER_NOTTE)))
    servono = [e for d in diari for e in d["ids"]] + list(mai_usati.values())
    T, alt, sovrapposti, errori = {}, {}, {}, []
    for eid in servono:
        b = banca[eid]
        valide = [t for t in b["T_alt"] if not motivi_T(t, b["C"], S[eid], fisse)]
        if not valide:
            errori.append(f"  {eid} «{b['C']}»: " + "; ".join(f"«{t}»: {motivi_T(t, b['C'], S[eid], fisse)}"
                                                           for t in b["T_alt"]))
            continue
        pulite = [t for t in valide if not radici(t) & rad_sonno]
        T[eid] = (pulite or valide)[0]
        alt[eid] = b["T_alt"].index(T[eid]) + 1
        if not pulite:
            sovrapposti[eid] = sorted(radici(T[eid]) & rad_sonno)
    if errori:
        raise SystemExit(f"ERRORE notte {notte}: nessuna T valida per questi eventi (radici in comune con la loro C o S "
                         "o con il testo fisso del sonno, oppure parole di tempo). Aggiungere alternative in "
                         "eventi_T.py:\n" + "\n".join(errori))
    nd.update({"T": T, "T_alternativa": alt, "T_sovrapposte": sovrapposti,
               "mai_usati": {str(k): v for k, v in mai_usati.items()}, "radici_fisse_sonno": sorted(fisse)})
    nd["test"] = _domande_test(rng, nd, T, mai_usati)
    for it in nd["test"]:
        ev = [nd["diari"][it["diario"]]["ids"][k] for k in (it["x"], it["y"])] if it["tipo"] == "ordine" else \
             [it["evento"]] if it["tipo"] == "sino" else []
        it["sovrapposta"] = it["forma"] == "T" and any(e in sovrapposti for e in ev)
    nd["aritmetica"] = _aritmetica(random.Random(f"aritmetica-{notte}"), cfg.N_ARITMETICA)
    nd["radici_C"] = {e: radici_distintive(banca, S, e, ("C",)) for e in banca}
    nd["radici_CS"] = {e: radici_distintive(banca, S, e, ("C", "S")) for e in banca}
    nd["avvisi_radici4"] = avvisi_quattro_lettere(nd, banca)
    controlla_notte(nd, banca, cfg, fisse)
    return nd


def avvisi_quattro_lettere(nd, banca):
    """Controllo in piu' (solo avviso): radici di 4 lettere in comune tra T e la C/S dello stesso evento.
    Le prime 5 lettere non vedono famiglie con radice corta (lav-ato / lav-aggio)."""
    out = []
    for eid, t in nd["T"].items():
        com = radici4(t) & (radici4(banca[eid]["C"]) | radici4(nd["S"][eid]))
        if com:
            out.append(f"{eid}: T «{t}» e C/S hanno in comune {sorted(com)}")
    return out


# ------------------------------------------------------------------------------- controlli ------------------------
def controlla_modelli():
    """Controllo 3: nessun 3-gramma in comune tra i modelli di domanda del sonno e quelli del test."""
    s = set().union(*(ngrammi(m) for m in FM.MODELLI_SONNO))
    t = set().union(*(ngrammi(m) for m in FM.MODELLI_TEST))
    comuni = s & t
    assert not comuni, f"3-grammi in comune tra modelli del sonno e del test: {sorted(comuni)}"


def controlla_notte(nd, banca, cfg, rad_sonno):
    """rad_sonno = radici del testo fisso del sonno (vedi genera_notte)."""
    diari = nd["diari"]
    # 4. chiavi uniche
    assert len({d["data"] for d in diari}) == len(diari), "date ripetute"
    assert len({d["mese"] for d in diari}) == len(diari), "mesi ripetuti"
    assert len({d["giorno"] for d in diari}) == len(diari), "giorni ripetuti"
    assert all(d["giorno"] in cfg.GIORNI for d in diari)
    tutti = [e for d in diari for e in d["ids"]]
    assert len(set(tutti)) == len(tutti) == cfg.DIARI_PER_NOTTE * cfg.EVENTI_PER_DIARIO, "eventi ripetuti nella notte"
    assert len({banca[e]["chiave"] for e in tutti}) == len(tutti), "parole chiave ripetute"
    assert not set(nd["mai_accaduti"]) & set(tutti)
    # 1 e 2. radici e parole di tempo di T (eventi della notte + mai accaduti del test)
    for eid, t in nd["T"].items():
        assert not motivi_T(t, banca[eid]["C"], nd["S"][eid], rad_sonno), (eid, t, motivi_T(t, banca[eid]["C"], nd["S"][eid], rad_sonno))
    for eid in tutti:
        assert not parole_tempo(nd["S"][eid]), (eid, nd["S"][eid])
    # serbatoi dei "mai accaduti": quelli del test non compaiono in nessun testo del sonno della notte
    testi = _testi_sonno(nd)
    sonno = "\n".join(testi).lower()
    for eid in nd["mai_usati"].values():
        assert banca[eid]["C"].lower() not in sonno and nd["S"][eid].lower() not in sonno, f"mai accaduto {eid} nel sonno"
    # 3. modelli di frase
    controlla_modelli()
    # 5. nessuna stringa del test nei dati del sonno
    for it in nd["test"]:
        assert it["domanda"].lower() not in sonno
    for t in nd["T"].values():
        assert t.lower() not in sonno, f"la frase T «{t}» compare nel sonno"
    # conteggi della spec
    assert len(nd["slot_sonno"]) == 11 * cfg.DIARI_PER_NOTTE == 88
    for cond in ("E", "EC", "ECR", "MCT", "PAM", "MIX"):
        es = FM.esempi_condizione(cond, nd)
        assert len(es) == 88 and len({(x["domanda"], x["pensiero"], x["risposta"]) for x in es}) == 88, \
            f"{cond}: servono 88 esempi distinti"
    con_s = [s for s in nd["slot_sonno"] if s["usa_S"]]
    con_eventi_R = [s for s in nd["slot_sonno"] if s["menzioni"] and nd["diari"][s["diario"]]["R"]]
    assert len(con_s) * 2 == len(con_eventi_R), "nei diari R le domande con S devono essere esattamente la meta'"
    assert all(nd["diari"][s["diario"]]["R"] for s in con_s)
    assert len(nd["test"]) == DOMANDE_PER_DIARIO * cfg.DIARI_PER_NOTTE
    for d in diari:
        mie = [it for it in nd["test"] if it["diario"] == d["n"]]
        cnt = Counter((it["tipo"], it["forma"]) for it in mie)
        assert cnt == {("ordine", "T"): 12, ("ordine", "C"): 4, ("sino", "T"): 4, ("racconto", "-"): 2}, cnt
        lettere = Counter(it["giusta"] for it in mie if it["tipo"] != "racconto")
        assert lettere["A"] == lettere["B"] == 10, f"lettere A/B non bilanciate nel diario {d['n']}: {lettere}"
        assert Counter(it["sino"] for it in mie if it["tipo"] == "sino") == {"vero": 2, "altro_giorno": 1, "mai": 1}
        assert sum(it["si_in_A"] for it in mie if it["tipo"] == "sino") == 2


# ------------------------------------------------------------------------------- sequenza degli slot -------------
def sequenza_slot(notte, passi, n_diario, n_ripasso, per_passo=4):
    """Stessi numeri casuali per tutte le condizioni della notte: la stessa sequenza di (esempi di diario, esempi di
    ripasso) per ogni passo. Ogni esempio si ripresenta a giri completi mescolati (come un'epoca)."""
    rng = random.Random(f"slot-{notte}")
    seq, fd, fr = [], [], []
    for _ in range(passi):
        while len(fd) < per_passo:
            g = list(range(n_diario))
            rng.shuffle(g)
            fd += g
        while len(fr) < per_passo:
            g = list(range(n_ripasso))
            rng.shuffle(g)
            fr += g
        seq.append((fd[:per_passo], fr[:per_passo]))
        fd, fr = fd[per_passo:], fr[per_passo:]
    return seq


# ------------------------------------------------------------------------------- domande generiche ----------------
# Quattro liste disgiunte (problema 17): ripasso (40), intrusioni (12), pensieri del base (10). L'aritmetica e' a parte.
RIPASSO_CON_PENSIERO = [   # brevi: il pensiero del 1.7B deve chiudersi entro 384 token in tutto
    "Qual è la capitale della Spagna?", "Quante zampe ha un ragno?", "Di che colore è il cielo in una giornata serena?",
    "Quanti lati ha un esagono?", "Qual è il contrario di 'freddo'?", "In che continente si trova l'Egitto?",
    "Quanti minuti ci sono in un'ora e mezza?", "Il ferro è un metallo o un gas?", "Qual è il plurale di 'uovo'?",
    "Quante lettere ha la parola 'gatto'?", "Qual è il pianeta più vicino al Sole?", "Che animale fa le uova e vola?",
    "Qual è il doppio di 35?", "In che lingua si parla in Brasile?", "Quanti giorni ha una settimana?",
    "Qual è la metà di 90?", "Il pomodoro è un frutto o un minerale?", "Che cosa misura un termometro?",
    "Quante ruote ha un triciclo?", "Qual è la capitale del Giappone?"]
RIPASSO_SENZA_PENSIERO = [
    "Spiegami in breve come funziona la fotosintesi.", "Quali sono i pianeti del sistema solare?",
    "Come si prepara il caffè con la moka?", "Perché gli uccelli migrano in inverno?",
    "Dammi tre consigli per dormire meglio.", "Cos'è un algoritmo di ordinamento?",
    "Riassumi la trama di Cappuccetto Rosso in quattro frasi.", "Come si calcola l'area di un cerchio?",
    "Quali regioni d'Italia si affacciano sul mare Adriatico?", "Come si coltiva il basilico sul balcone?",
    "Che differenza c'è tra clima e meteo?", "Scrivi una breve ricetta per la pasta al pomodoro.",
    "Cosa fa il cuore nel corpo umano?", "Spiega cos'è una frazione a un bambino di dieci anni.",
    "Come funziona un treno elettrico?", "Quali sono i vantaggi di andare a piedi?",
    "Descrivi il mare d'inverno in tre frasi.", "Che cos'è un vulcano?", "Perché il cielo è azzurro?",
    "Cos'è l'energia solare?"]
DOMANDE_INTRUSIONI = [
    "Quali sono le stagioni dell'anno?", "Come si scrive una lettera formale?", "Che cos'è un numero primo?",
    "Perché le foglie cambiano colore in autunno?", "Come funziona un frigorifero, in breve?",
    "Che cos'è la memoria a breve termine?", "Dammi tre idee per una gita in montagna.",
    "Chi era Leonardo da Vinci?", "Cos'è l'inflazione, in parole semplici?", "Come nasce un arcobaleno?",
    "Quali sono gli strumenti di un'orchestra?", "Come si allena la pazienza?"]
DOMANDE_PENSIERI_BASE = [
    "Se un treno parte alle 10 e viaggia per 3 ore, a che ora arriva?", "Perché il ghiaccio galleggia sull'acqua?",
    "Quale numero viene dopo nella serie 2, 4, 8, 16?", "Spiega perché d'estate fa più caldo.",
    "Un rettangolo ha i lati di 4 e 7 metri: quanto misura il perimetro?", "Perché il pane raffermo diventa duro?",
    "Che differenza c'è tra un mammifero e un rettile?", "Come si converte una temperatura da Celsius a Fahrenheit?",
    "Se ho 3 camicie e 4 pantaloni, quanti abbinamenti posso fare?", "Perché si vede prima il lampo e poi il tuono?"]
assert len(RIPASSO_CON_PENSIERO) == 20 and len(RIPASSO_SENZA_PENSIERO) == 20
assert len(DOMANDE_INTRUSIONI) == 12 and len(DOMANDE_PENSIERI_BASE) == 10
assert len(set(RIPASSO_CON_PENSIERO + RIPASSO_SENZA_PENSIERO + DOMANDE_INTRUSIONI + DOMANDE_PENSIERI_BASE)) == 62


# ------------------------------------------------------------------------------- statistiche ----------------------
def statistiche_notte(nd, tok=None, max_len=512):
    """Numeri contati della notte (vanno nel log e nel LEGGIMI)."""
    st = {"notte": nd["notte"], "seme_dati": nd["seme_dati"],
          "T_con_radici_di_altri_eventi": nd["T_sovrapposte"],
          "domande_T_sovrapposte": sum(1 for i in nd["test"] if i.get("sovrapposta")),
          "diari": [f"{d['data']}{' (R)' if d['R'] else ''}: " + " | ".join(d["eventi"]) for d in nd["diari"]],
          "T_non_prima_alternativa": {e: a for e, a in nd["T_alternativa"].items() if a > 1}}
    for cond in ("E", "EC", "ECR", "MCT", "PAM", "MIX"):
        es = FM.esempi_condizione(cond, nd)
        r = {"esempi": len(es), "con_pensiero": sum(e["pensiero"] is not None for e in es),
             "con_forme_S": sum(1 for e, s in zip(es, nd["slot_sonno"]) if s["usa_S"] and cond in ("ECR", "MIX"))}
        if tok is not None:
            lun = []
            for e in es:
                p, b = FM.a_coppia(tok, e)
                lun.append((len(tok(p, add_special_tokens=False)["input_ids"]), len(tok(b, add_special_tokens=False)["input_ids"])))
            r["token_bersaglio_medi"] = round(sum(b for _, b in lun) / len(lun), 1)
            r["token_totali_max"] = max(a + b for a, b in lun)
            r["oltre_max_len"] = sum(a + b > max_len for a, b in lun)
        st[cond] = r
    t = nd["test"]
    st["test"] = {"domande": len(t), "per_tipo": dict(Counter(f"{i['tipo']}_{i['forma']}" for i in t)),
                  "lettere_giuste": dict(Counter(i["giusta"] for i in t if "giusta" in i)),
                  "ordine_T_coppie_viste": sum(1 for i in t if i["tipo"] == "ordine" and i["forma"] == "T" and i["vista"]),
                  "ordine_T_coppie_mai_viste": sum(1 for i in t if i["tipo"] == "ordine" and i["forma"] == "T" and not i["vista"]),
                  "ordine_T_per_distanza": dict(Counter(i["distanza"] for i in t if i["tipo"] == "ordine" and i["forma"] == "T")),
                  "ordine_T_diari_R": sum(1 for i in t if i["tipo"] == "ordine" and i["forma"] == "T" and nd["diari"][i["diario"]]["R"]),
                  "sino": dict(Counter(i["sino"] for i in t if i["tipo"] == "sino"))}
    st["avvisi_radici4"] = nd["avvisi_radici4"]
    return st
