# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - test del sonno per importanza: il diario di prova.

Legge le scene scritte a mano (SCENE.md), genera la routine dei 24 giorni (seme fisso) e mette insieme i giorni.
Ogni episodio: id, giorno, ora, famiglia (A B C D E), titolo, testo, richiesta, fatti, utile (verita'), generato.
Nessuna dipendenza da torch: si prova con `python diario.py`.
"""
import hashlib
import random
import re
from datetime import date, timedelta

import config_imp as C

GIORNI_SETT = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]
MESI = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre",
        "novembre", "dicembre"]


def data_di(g):
    d = date(*C.GIORNO_ZERO) + timedelta(days=g - 1)
    return d, f"{GIORNI_SETT[d.weekday()]} {d.day} {MESI[d.month - 1]}"


def h(*parti):
    return int(hashlib.sha256("|".join(map(str, parti)).encode()).hexdigest()[:8], 16)


# ------------------------------------------------------------------------------------------ scene a mano --------
def leggi_scene(percorso=C.FILE_SCENE):
    testo = percorso.read_text(encoding="utf-8")
    scene = []
    for blocco in re.split(r"\n### ", testo)[1:]:
        righe = blocco.split("\n")
        m = re.match(r"G(\d+)-([A-E]) (.*)", righe[0].strip())
        if not m:
            raise ValueError(f"intestazione non valida: {righe[0]!r}")
        corpo = "\n".join(righe[1:])
        f = re.search(r"famiglia: ([A-E]) \| ora: (\d{1,2}:\d{2}) \| serve: (.*)", corpo)
        sc = re.search(r"scena: (.*)", corpo)
        rq = re.search(r"richiesta: (.*)", corpo)
        cd = re.search(r"codice: (\w+) \| storia: (.*)", corpo)           # solo formato nuovo (V, T)
        ft = re.search(r"fatti:\n((?:- .*\n?)+)", corpo)
        if not (f and sc and ft):
            raise ValueError(f"scena incompleta: {righe[0]!r}")
        g, fam = int(m.group(1)), f.group(1)
        if fam != m.group(2):
            raise ValueError(f"famiglia diversa tra titolo e campo: {righe[0]!r}")
        scene.append({"id": f"G{g:02d}-{fam}-{h(righe[0]) % 1000:03d}", "giorno": g, "ora": f.group(2),
                      "famiglia": fam, "titolo": m.group(3).strip(), "testo": sc.group(1).strip(),
                      "richiesta": (rq.group(1).strip() if rq and rq.group(1).strip() != "-" else ""),
                      "fatti": [x[2:].strip() for x in ft.group(1).strip().split("\n")],
                      "serve": f.group(3).strip(), "generato": False,
                      "codice": cd.group(1) if cd else None, "storia": cd.group(2).strip() if cd else "-",
                      # verita': V e T = l'episodio ha almeno un ritorno; giulia = famiglia utile
                      "utile": (f.group(3).strip() != "-") if cd else fam in C.UTILI})
    return scene


# ------------------------------------------------------------------------------------------ routine -------------
COLAZIONI = ["caffè e due fette biscottate con il miele", "un cappuccino e una brioche al bar sotto casa",
             "yogurt bianco con i cereali", "caffè e pane tostato con la marmellata di fragole", "tè verde e una mela"]
PRANZI = ["un'insalata di farro dal bar vicino allo studio", "la pasta avanzata di ieri sera, scaldata nel microonde",
          "un panino con la mortadella in piazza", "una piadina con Davide", "la zuppa di lenticchie portata da casa"]
LAVORI = ["sistemo i colori del catalogo di primavera", "preparo i biglietti da visita per un dentista",
          "correggo le bozze del volantino della palestra", "rispondo alle mail dei clienti",
          "scelgo le foto per il sito di una cantina", "impagino il menù di un ristorante"]
CENE = ["pasta al pomodoro con Elena", "riso con le zucchine", "una frittata con quello che c'era in frigo",
        "pizza surgelata davanti a un film", "minestra di verdure"]
METEO = ["c'è il sole", "è nuvoloso", "piove", "c'è vento", "fa freddo"]

# righe che "usano" le informazioni importanti nei giorni dopo (evidenza del "servira' dopo"; non entrano nei segnali)
USI = {11: [("18:30", "Ritiro il pacco dal tabaccaio di via Saragozza dando il codice.")],
       15: [("12:00", "La signora Rosa mi scrive che ha aperto all'idraulico e che il rubinetto è a posto.")],
       17: [("8:00", "Il tecnico della caldaia arriva alle 8 e controlla la pressione."),
            ("18:00", "Ritiro in ciclofficina la bici ricondizionata, è blu."),
            ("19:30", "Passo in farmacia a prendere le gocce per gli occhi con la tessera sanitaria.")],
       22: [("9:00", "Comincio le modifiche per il Forno Bellini: nome più grande, colore crosta."),
            ("20:00", "Sara mi riporta Lessico famigliare e mi dice che ha deciso di accettare Milano."),
            ("21:00", "Seconda settimana di turni: adesso a me tocca la cucina.")],
       23: [("9:30", "Vado alla polizia locale con la ricevuta del passaggio di proprietà per la multa."),
            ("13:00", "Porto i gigli bianchi alla nonna per il compleanno."),
            ("21:00", "Diciamo al proprietario chi abbiamo scelto per la stanza di Marco.")],
       24: [("10:00", "Pago la bolletta del gas e mando a Marco ed Elena la loro parte."),
            ("18:00", "Scrivo nel gruppo Gita di aprile l'orario per sabato 11."),
            ("21:30", "Controllo la prenotazione KX7P2M del volo per Lisbona.")]}

SALTA = {11: {"colazione"}, 14: {"pranzo_genitori"}, 17: {"tragitto"}}   # coperti da scene D scritte a mano


def tragitto(g, rng):
    if g <= 12:
        return "Vado allo studio con la mia bici rossa, " + rng.choice(["traffico normale.", "strade bagnate.",
                                                                       "arrivo in dieci minuti."])
    if g <= 16:
        return "Vado allo studio con il bike sharing, " + rng.choice(["due euro.", "trovo la bici al secondo tentativo.",
                                                                     "la stazione sotto casa è vuota."])
    return "Vado allo studio con la bici blu nuova, " + rng.choice(["va benissimo.", "il campanello è rotto.",
                                                                   "la lego con due lucchetti."])


def routine_del_giorno(g, rng):
    d, _ = data_di(g)
    ws = d.weekday()
    lavoro = ws < 5
    salta = SALTA.get(g, set())
    out = []
    if "colazione" not in salta:
        out.append(("colazione", "7:30", f"A colazione prendo {rng.choice(COLAZIONI)}, fuori {rng.choice(METEO)}."))
    if lavoro:
        if "tragitto" not in salta:
            out.append(("tragitto", "8:30", tragitto(g, rng)))
        out.append(("lavoro", "9:30", f"In studio {rng.choice(LAVORI)}."))
        out.append(("pranzo", "13:00", f"A pranzo mangio {rng.choice(PRANZI)}."))
    corso_giovedi = g >= 22
    if (ws in (0, 2, 4) and not (corso_giovedi and ws == 0)) or (corso_giovedi and ws == 3):
        out.append(("palestra", "19:00", "Palestra la sera: " + rng.choice(["corso di pilates.", "tapis roulant e pesi.",
                                                                         "lezione di funzionale, stanchissima."])))
    if ws == 1:
        out.append(("mamma", "20:30", "Chiamata del martedì con la mamma, " +
                    rng.choice(["mi racconta del giardino.", "parliamo della nonna.", "dieci minuti in fretta."])))
    if ws == 5:
        out.append(("mercato", "10:00", "Mercato del sabato: " + rng.choice(["compro le arance e i carciofi.",
                                                                            "prendo il pane e le uova.",
                                                                            "solo frutta, c'è troppa gente."])))
    if ws == 6 and "pranzo_genitori" not in salta:
        out.append(("pranzo_genitori", "13:00", "Pranzo della domenica dai miei: " +
                    rng.choice(["arrosto e patate.", "tortellini in brodo.", "papà ha fatto la grigliata."])))
    out.append(("cena", "20:00" if ws != 1 else "19:45", f"Per cena {rng.choice(CENE)}."))
    k = rng.randint(*C.ROUTINE_PER_GIORNO)
    return out[:max(k, len(out))]


def episodi_routine(g, rng):
    ep = []
    for tipo, ora, testo in (routine_nuova(g, rng) if NUOVO else routine_del_giorno(g, rng)):
        ep.append({"id": f"G{g:02d}-D-{tipo}", "giorno": g, "ora": ora, "famiglia": "D", "titolo": tipo,
                   "testo": testo, "richiesta": "", "fatti": [testo.rstrip(".")], "serve": "-", "utile": False,
                   "generato": True, "tipo_routine": tipo})
    usi = RITORNI.get(g, []) if NUOVO else [(ora, testo, None) for ora, testo in USI.get(g, [])]
    for k, (ora, testo, usa) in enumerate(usi):
        ep.append({"id": f"G{g:02d}-D-uso{k}", "giorno": g, "ora": ora, "famiglia": "D", "titolo": "uso",
                   "testo": testo, "richiesta": "", "fatti": [testo.rstrip(".")], "serve": "-", "utile": False,
                   "generato": True, "tipo_routine": "uso", "usa": usa})
    return ep


# ------------------------------------------------------------------------------------------ il diario -----------
def minuti(ora):
    a, b = ora.split(":")
    return int(a) * 60 + int(b)


def costruisci():
    rng = random.Random(C.SEME_DIARIO)
    scene = leggi_scene()
    giorni = {}
    for g in range(1, C.GIORNI_TOTALI + 1):
        _, etichetta = data_di(g)
        ep = episodi_routine(g, rng) + [s for s in scene if s["giorno"] == g]
        ep.sort(key=lambda e: (minuti(e["ora"]), e["id"]))
        for k, e in enumerate(ep):
            e["posizione"] = k
            e["data"] = etichetta
        giorni[g] = {"giorno": g, "data": etichetta, "episodi": ep}
    controlla(giorni)
    aggiungi_ritorni(giorni)
    return giorni


def controlla(giorni):
    for g in C.GIORNI_TEST:
        fam = {e["famiglia"] for e in giorni[g]["episodi"]}
        manca = {"A", "B", "C"} - fam
        if manca and NUOVO:                 # V e T: la specifica non chiede tutte le famiglie in ogni giorno
            print(f"nota: giorno {g} senza famiglie {sorted(manca)}")
        elif manca:
            raise ValueError(f"giorno {g}: mancano le famiglie {manca} (spec: almeno 1 A, 1 B, 1 C per giorno)")


STOP = set("""della delle dello degli dalla dalle nella nelle sulla sulle quando perché perche anche ancora sempre
solo dopo prima poi così come cosa sono hanno aveva fatto fare dice dico detto molto tutto tutti tutte quella quello
questa questo mentre senza sopra sotto dentro fuori stasera stamattina oggi domani ieri""".split())


def parole(testo):
    return {w for w in re.findall(r"[a-zàèéìòù]+", testo.lower()) if len(w) >= 5 and w not in STOP}


def aggiungi_ritorni(giorni, abituali=4):
    """R = quante volte l'episodio "riprende" qualcosa di gia' vissuto: episodi PRECEDENTI (giorni prima, o prima
    nello stesso giorno) con almeno 2 parole di contenuto in comune, contando solo le parole NON abituali (comparse
    in al massimo `abituali` episodi passati). Solo passato: niente informazione dal futuro (modifica 1 del
    consiglio). La routine che si ripete non e' un ritorno: e' abitudine (come l'assuefazione nel cervello).
    I ritorni non guardano famiglia, 'serve' o 'utile'."""
    from collections import Counter
    passato, df = [], Counter()
    for g in sorted(giorni):
        for e in giorni[g]["episodi"]:
            p = parole(e["testo"])
            rare = {w for w in p if df[w] <= abituali}
            e["ritorni"] = sum(len(rare & q) >= 2 for q in passato)
            passato.append(p)
            df.update(p)


# ------------------------------------------------------------------------------------------ pool per rifiuti ----
MAI_SUCCESSI = ["ho litigato con il vicino per il parcheggio", "ho perso il portafoglio in autobus",
                "sono andata a un concerto jazz", "ho comprato un gatto", "ho fatto un colloquio in banca",
                "mi sono tagliata i capelli cortissimi", "ho dipinto la cucina di giallo", "sono andata a Venezia in treno",
                "ho cucinato il sushi per la prima volta", "ho rotto lo schermo del telefono",
                "ho fatto volontariato al canile", "ho prestato la macchina a Luca", "sono stata dal parrucchiere",
                "ho vinto una gara di bocce", "ho visto un incidente in tangenziale", "ho cambiato operatore telefonico",
                "ho iniziato un corso di tedesco", "ho trovato dieci euro per terra", "ho dormito da Sara",
                "ho comprato un tappeto persiano"]


def pool(chiave):
    """Divide in modo fisso fatti e 'mai successi' tra il test e i rifiuti del sonno (modifica 10: i rifiuti non
    pescano dal pool dei falsi del test)."""
    return "test" if h("pool", chiave) % 2 == 0 else "sonno"


def tutti(giorni, test=None):
    ep = [e for g in sorted(giorni) for e in giorni[g]["episodi"]]
    return ep if test is None else [e for e in ep if e["giorno"] in test]


# ------------------------------------------------------------------------------------------ formato nuovo -------
def leggi_ritorni(percorso):
    """{giorno: [(ora, testo, codice usato)]} dalla sezione Ritorni. Le puntate sono gia' scene: non si aggiungono."""
    out = {}
    righe = re.findall(r"^- R\d+ \| G(\d+) \| (\d{1,2}:\d{2}) \| (.*?) \| usa: (\w+)\s*$",
                       percorso.read_text(encoding="utf-8"), re.M)
    for g, ora, testo, usa in righe:
        if not testo.strip().lower().startswith("puntata"):
            t = testo.strip()
            out.setdefault(int(g), []).append((ora, t if t.endswith((".", "!", "?")) else t + ".", usa))
    return out


def leggi_routine(percorso):
    """Le liste di ROUTINE.md (titoli '## ...', voci '- ...') e le abitudini come (giorno_sett, ora, attivita')."""
    sez, cur = {}, None
    for riga in percorso.read_text(encoding="utf-8").splitlines():
        if riga.startswith("## "):
            cur = riga[3:].strip().lower()
            sez[cur] = []
        elif riga.startswith("- ") and cur:
            sez[cur].append(riga[2:].strip())

    def trova(chiave):
        for k, v in sez.items():
            if chiave in k:
                return v
        raise ValueError(f"ROUTINE.md: manca la sezione '{chiave}'")

    abit = []
    for a in trova("abitudin"):
        gs = next(i for i, n in enumerate(GIORNI_SETT) if n in a.lower())
        m = re.search(r"(?:alle|dalle|verso le) (\d{1,2})(?::(\d{2}))?", a)
        ora = f"{int(m.group(1))}:{m.group(2) or '00'}" if m else "18:00"
        att = re.sub(r"^(?:il|la) \w+\s*", "", a)
        att = re.sub(r",?\s*(?:alle|dalle|verso le) \d{1,2}(?::\d{2})?(?: alle \d{1,2}(?::\d{2})?)?:?\s*", " ", att)
        abit.append((gs, ora, att.strip(" ,:")))
    return {"colazioni": trova("colazion"), "pranzi": trova("pranz"), "lavori": trova("lavoro"),
            "cene": trova("cen"), "meteo": trova("meteo"), "abitudini": abit, "mai": trova("mai succ"),
            "turni": {int(g): x for g, x in (re.match(r"giorno (\d+): (\w)", v).groups() for v in sez.get("turni", []))}}


ORA_TURNO = {"L": "10:15", "M": "10:15", "P": "16:30", "N": "23:00"}     # S (smonto) e R (riposo): niente lavoro


def routine_nuova(g, rng):
    d, _ = data_di(g)
    ws = d.weekday()
    out = [("colazione", "7:15", f"A colazione {rng.choice(COLAZIONI)}; fuori {rng.choice(METEO)}.")]
    turno = TURNI.get(g, "L" if ws < 5 else "R")
    if turno in ORA_TURNO:
        out.append(("lavoro", ORA_TURNO[turno], f"Al lavoro: {rng.choice(LAVORI)}."))
    out.append(("pranzo", "13:15", f"A pranzo {rng.choice(PRANZI)}."))
    for k, (gs, ora, att) in enumerate(ABITUDINI):
        if gs == ws:
            out.append((f"abitudine{k}", ora, f"Come ogni {GIORNI_SETT[gs]}, {att}."))
    out.append(("cena", "20:15", f"Per cena {rng.choice(CENE)}."))
    return out


NUOVO = C.FILE_ROUTINE is not None
TRAPPOLE = []                       # falsi "di routine" del test: abitudini dette nel giorno sbagliato
if NUOVO:
    _R = leggi_routine(C.FILE_ROUTINE)
    COLAZIONI, PRANZI, LAVORI, CENE, METEO = _R["colazioni"], _R["pranzi"], _R["lavori"], _R["cene"], _R["meteo"]
    ABITUDINI, MAI_SUCCESSI, TURNI = _R["abitudini"], _R["mai"], _R["turni"]
    TRAPPOLE = [(att, att.lower()) for _, _, att in ABITUDINI]
    RITORNI = leggi_ritorni(C.FILE_SCENE)


if __name__ == "__main__":
    G = costruisci()
    from collections import Counter
    print("giorni:", len(G), "episodi:", sum(len(g["episodi"]) for g in G.values()))
    print("famiglie (giorni test):", Counter(e["famiglia"] for e in tutti(G, C.GIORNI_TEST)))
    for g in (8, 12, 22):
        print(f"\n--- giorno {g}, {G[g]['data']}")
        for e in G[g]["episodi"]:
            print(f"  {e['ora']:>5} {e['famiglia']} R={e['ritorni']} {e['titolo']}: {e['testo'][:70]}")
