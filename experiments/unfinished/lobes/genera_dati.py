# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Esperimento 4: i quattro lobi. Generatore dei dati (SOLO libreria standard, nessuna GPU).

Uso:
    python3 genera_dati.py                              # dati.json accanto allo script
    python3 genera_dati.py --seme 1235 --episodi 6      # 6 episodi per ambito (24 in tutto)
    python3 genera_dati.py --out C:\\...\\risultati\\dati.json

Un piccolo mondo inventato (cosi' il modello non lo conosce gia'), diviso nei 4 lobi:
  autobiografico  episodi vissuti con data e ordine (4 eventi, stile esperimento 3)
  semantico       fatti da 6 documenti pratici e da 2 romanzi inventati (fonte = documento o libro)
  persone         10 persone reali (chi e' chi) + 4 personaggi dei romanzi (fonte diversa!)
  procedure       8 ricette/procedure riuscite, con passi in ordine e 3 regole di calcolo
L'indice "hub" lega i pezzi: episodio -> persona, episodio -> documento/procedura/libro,
documento -> persona, procedura -> documento, libro -> personaggi.

Scelte che contano:
- Dentro ogni lobo gli elementi si somigliano APPOSTA (due contratti quasi uguali, due "Marta", due "Luca",
  episodi con eventi di riempimento in comune): serve a provocare interferenza.
- Le date usano solo mesi che non sono mai una risposta (niente "giugno" nella data se la risposta e' "giugno").
- Le domande di test usano formulazioni e riformulazioni MAI viste nel sonno; controlla_fughe() lo verifica.
- Nessun esempio del sonno contiene insieme l'indizio e la risposta di una domanda "a due lobi"
  (altrimenti non servirebbero due lobi). Anche questo e' verificato.
"""
import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    import config as C
    SEME_DEF, EP_DEF = C.SEME, C.EPISODI_PER_AMBITO
except ImportError:          # funziona anche da solo
    SEME_DEF, EP_DEF = 1234, 3

LOBI = ["autobiografico", "semantico", "persone", "procedure"]
AMBITI = ["lavoro", "casa", "tempo_libero", "letture"]

# =============================================================== PERSONE =====
# gruppo "A": nel sonno si insegna anche la direzione inversa del RUOLO (ruolo -> nome), la citta' solo in avanti.
# gruppo "B": il contrario. Cosi' la maledizione dell'inversione si misura sullo stesso tipo di attributo (bilanciato).
PERSONE = [
    dict(id="p_bellini", nome="Marta Bellini", g="f", mio="la mia commercialista", ruolo_k="commercialista", citta="Bologna", ambito="lavoro"),
    dict(id="p_fabbri", nome="Giorgio Fabbri", g="m", mio="il mio responsabile di laboratorio", ruolo_k="responsabile", citta="Bari", ambito="lavoro"),
    dict(id="p_rinaldi", nome="Luca Rinaldi", g="m", mio="il mio avvocato", ruolo_k="avvocato", citta="Novara", ambito="lavoro"),
    dict(id="p_ferraris", nome="Marta Ferraris", g="f", mio="la mia vicina di casa", ruolo_k="vicina", citta="Lecce", ambito="casa"),
    dict(id="p_gentile", nome="Paolo Gentile", g="m", mio="il mio idraulico", ruolo_k="idraulico", citta="Perugia", ambito="casa"),
    dict(id="p_riva", nome="Elena Riva", g="f", mio="la mia veterinaria", ruolo_k="veterinaria", citta="Udine", ambito="casa"),
    dict(id="p_sala", nome="Andrea Sala", g="m", mio="il mio agente immobiliare", ruolo_k="immobiliare", citta="Cagliari", ambito="casa"),
    dict(id="p_neri", nome="Luca Neri", g="m", mio="il mio compagno di tennis", ruolo_k="tennis", citta="Trento", ambito="tempo_libero"),
    dict(id="p_marchetti", nome="Davide Marchetti", g="m", mio="il mio amico d'infanzia", ruolo_k="infanzia", citta="Pisa", ambito="tempo_libero"),
    dict(id="p_longo", nome="Chiara Longo", g="f", mio="la mia insegnante di ceramica", ruolo_k="insegnante", citta="Matera", ambito="tempo_libero"),
]
PERSONAGGI = [
    dict(id="c_valli", nome="Ettore Valli", ruolo="il guardiano del faro", ruolo_k="guardiano", libro="L1"),
    dict(id="c_corsi", nome="Nina Corsi", ruolo="la cuoca della locanda del porto", ruolo_k="cuoca", libro="L1"),
    dict(id="c_gualdi", nome="Ortensia Gualdi", ruolo="la pittrice protagonista", ruolo_k="pittrice", libro="L2"),
    dict(id="c_albani", nome="Bruno Albani", ruolo="il notaio di famiglia", ruolo_k="notaio", libro="L2"),
]
INVENTATI = ["Ludovica Sarti", "Franco Mazza", "Irene Pace", "Michele Bruno"]   # mai esistiti: falsi ricordi

# ============================================================ DOCUMENTI ======
# Ogni fatto: testo, domande del sonno ({x} = nome del documento), domanda di test, chiavi, versione falsa.
# La domanda di test serve anche da "ponte" nelle domande a due lobi ({x} = "il contratto che ho firmato il ...").
DOCUMENTI = {
    "D1": dict(nome="il contratto di manutenzione con la ditta Rovere", x="il contratto con la ditta Rovere",
               tipo="contratto", ambito="lavoro", fatti=[
        dict(testo="il contratto con la ditta Rovere scade il 30 giugno", risposta="Scade il 30 giugno.", chiavi=["giugno"],
             falso="il contratto con la ditta Rovere scade il 30 settembre",
             q_sonno=["Quando scade {x}?", "Fino a quando vale {x}?"], q_test="Qual e' la data di scadenza {di_x}?"),
        dict(testo="per disdire il contratto con la ditta Rovere servono due mesi di preavviso", risposta="Servono due mesi di preavviso.",
             chiavi=["due mesi", "2 mesi"], falso="per disdire il contratto con la ditta Rovere basta un mese di preavviso",
             q_sonno=["Quanto preavviso serve per disdire {x}?", "Con quanto anticipo va disdetto {x}?"],
             q_test="Se voglio chiudere {x}, quanto tempo prima devo avvisare?"),
        dict(testo="il contratto con la ditta Rovere costa 450 euro al mese", risposta="Costa 450 euro al mese.", chiavi=["450"],
             falso="il contratto con la ditta Rovere costa 320 euro al mese",
             q_sonno=["Quanto costa {x}?", "Quanto pago ogni mese per {x}?"], q_test="A quanto ammonta la spesa mensile per {x}?"),
    ]),
    "D2": dict(nome="il contratto di pulizie con la ditta Ferri", x="il contratto con la ditta Ferri",
               tipo="contratto", ambito="lavoro", fatti=[
        dict(testo="il contratto con la ditta Ferri scade il 30 settembre", risposta="Scade il 30 settembre.", chiavi=["settembre"],
             falso="il contratto con la ditta Ferri scade il 30 giugno",
             q_sonno=["Quando scade {x}?", "Fino a quando vale {x}?"], q_test="Qual e' la data di scadenza {di_x}?"),
        dict(testo="per disdire il contratto con la ditta Ferri basta un mese di preavviso", risposta="Basta un mese di preavviso.",
             chiavi=["un mese", "1 mese"], falso="per disdire il contratto con la ditta Ferri servono due mesi di preavviso",
             q_sonno=["Quanto preavviso serve per disdire {x}?", "Con quanto anticipo va disdetto {x}?"],
             q_test="Se voglio chiudere {x}, quanto tempo prima devo avvisare?"),
        dict(testo="il contratto con la ditta Ferri costa 320 euro al mese", risposta="Costa 320 euro al mese.", chiavi=["320"],
             falso="il contratto con la ditta Ferri costa 450 euro al mese",
             q_sonno=["Quanto costa {x}?", "Quanto pago ogni mese per {x}?"], q_test="A quanto ammonta la spesa mensile per {x}?"),
    ]),
    "D3": dict(nome="il manuale della caldaia Termoval", x="il manuale della caldaia", tipo="manuale", ambito="casa", fatti=[
        dict(testo="la pressione giusta della caldaia Termoval e' 1,5 bar", risposta="La pressione giusta e' 1,5 bar.",
             chiavi=["1,5", "1.5"], falso="la pressione giusta della caldaia Termoval e' 3 bar",
             q_sonno=["Secondo {x}, qual e' la pressione giusta?", "Che pressione deve avere la caldaia secondo {x}?"],
             q_test="Quanti bar indica {x} come valore corretto?"),
        dict(testo="il codice E7 della caldaia Termoval vuol dire che manca acqua nel circuito",
             risposta="E7 vuol dire che manca acqua nel circuito.", chiavi=["acqua"],
             falso="il codice E7 della caldaia Termoval vuol dire che il bruciatore e' sporco",
             q_sonno=["Cosa vuol dire il codice E7 secondo {x}?", "Secondo {x}, quando compare E7?"],
             q_test="Se sul display compare E7, che guasto segnala {x}?"),
        dict(testo="la caldaia Termoval va revisionata ogni due anni", risposta="Va revisionata ogni due anni.",
             chiavi=["due anni", "2 anni"], falso="la caldaia Termoval va revisionata ogni cinque anni",
             q_sonno=["Ogni quanto va revisionata la caldaia secondo {x}?", "Secondo {x}, quando serve la revisione?"],
             q_test="Con che frequenza {x} chiede il controllo del tecnico?"),
    ]),
    "D4": dict(nome="il regolamento del condominio di via Solferino", x="il regolamento del condominio", tipo="regolamento",
               ambito="casa", fatti=[
        dict(testo="nel condominio di via Solferino bisogna fare silenzio dalle 14 alle 16", risposta="Silenzio dalle 14 alle 16.",
             chiavi=["14"], falso="nel condominio di via Solferino bisogna fare silenzio dalle 12 alle 13",
             q_sonno=["Secondo {x}, in che ore bisogna fare silenzio?", "Quali sono le ore di silenzio secondo {x}?"],
             q_test="In quale fascia del pomeriggio {x} vieta i rumori?"),
        dict(testo="nel condominio di via Solferino le biciclette vanno nel cortile interno", risposta="Vanno nel cortile interno.",
             chiavi=["cortile"], falso="nel condominio di via Solferino le biciclette vanno in cantina",
             q_sonno=["Dove vanno messe le biciclette secondo {x}?", "Secondo {x}, dove si lasciano le biciclette?"],
             q_test="Dove {x} dice di parcheggiare le bici?"),
        dict(testo="l'assemblea del condominio di via Solferino si tiene ogni anno in primavera", risposta="Si tiene in primavera.",
             chiavi=["primavera"], falso="l'assemblea del condominio di via Solferino si tiene ogni anno in autunno",
             q_sonno=["Quando si tiene l'assemblea secondo {x}?", "Secondo {x}, in che stagione c'e' l'assemblea?"],
             q_test="In quale periodo dell'anno {x} fissa la riunione dei condomini?"),
    ]),
    "D5": dict(nome="la polizza auto Assiveneta", x="la polizza auto", tipo="polizza", ambito="casa", fatti=[
        dict(testo="la franchigia della polizza auto Assiveneta e' di 300 euro", risposta="La franchigia e' di 300 euro.",
             chiavi=["300"], falso="la franchigia della polizza auto Assiveneta e' di 500 euro",
             q_sonno=["Di quanto e' la franchigia secondo {x}?", "Che franchigia prevede {x}?"],
             q_test="Quanto resta a mio carico in caso di danno, secondo {x}?"),
        dict(testo="la polizza auto Assiveneta copre i danni da grandine", risposta="Copre i danni da grandine.",
             chiavi=["grandine"], falso="la polizza auto Assiveneta copre il furto delle gomme",
             q_sonno=["Che danni copre {x} oltre all'incidente?", "Cosa copre in piu' {x}?"],
             q_test="Contro quale evento del meteo mi protegge {x}?"),
        dict(testo="il soccorso stradale della polizza Assiveneta e' gratis fino a 50 chilometri",
             risposta="Il soccorso e' gratis fino a 50 chilometri.", chiavi=["50"],
             falso="il soccorso stradale della polizza Assiveneta e' gratis fino a 100 chilometri",
             q_sonno=["Fino a quanti chilometri e' gratis il soccorso secondo {x}?", "Secondo {x}, quanto e' gratis il carro attrezzi?"],
             q_test="Entro che distanza il traino non si paga, secondo {x}?"),
    ]),
    "D6": dict(nome="il programma del corso di ceramica", x="il programma del corso", tipo="programma", ambito="tempo_libero", fatti=[
        dict(testo="le lezioni del corso di ceramica sono il martedi' sera", risposta="Sono il martedi' sera.", chiavi=["marted"],
             falso="le lezioni del corso di ceramica sono il venerdi' sera",
             q_sonno=["In che giorno sono le lezioni secondo {x}?", "Secondo {x}, quando ci sono le lezioni?"],
             q_test="Quale sera della settimana e' indicata {in_x} per gli incontri?"),
        dict(testo="il forno del corso di ceramica cuoce a 980 gradi", risposta="Cuoce a 980 gradi.", chiavi=["980"],
             falso="il forno del corso di ceramica cuoce a 600 gradi",
             q_sonno=["A che temperatura cuoce il forno secondo {x}?", "Secondo {x}, quanti gradi raggiunge il forno?"],
             q_test="Che calore raggiunge la fornace, stando {a_x}?"),
        dict(testo="il corso di ceramica e' tenuto da Chiara Longo", risposta="E' tenuto da Chiara Longo.", chiavi=["Longo"],
             falso="il corso di ceramica e' tenuto da Elena Riva",
             q_sonno=["Chi tiene il corso secondo {x}?", "Secondo {x}, chi insegna?"],
             q_test="Chi guida gli incontri, stando {a_x}?"),
    ]),
}
# Romanzi inventati. "{d}" = data presa da un episodio VERO: trappola per l'errore di fonte (source monitoring).
LIBRI = {
    "L1": dict(titolo="Il faro di Capo Nero", x="il romanzo Il faro di Capo Nero", ambito="letture", fatti=[
        dict(testo="il {d} Ettore Valli ripara la lampada del faro durante la tempesta", datato=True, chiavi=["lampada"],
             risposta="Ettore Valli ripara la lampada del faro durante la tempesta.",
             io="Il {d} ho riparato la lampada di un faro durante una tempesta?",
             q_sonno=["Nel romanzo {t}, cosa succede il {d}?", "Cosa fa Ettore Valli il {d} nel romanzo {t}?"],
             q_test="Ripensando al libro {t}: che episodio accade il {d}?"),
        dict(testo="il faro di Capo Nero si trova sull'isola di Scoglio Bianco", chiavi=["Scoglio"],
             risposta="Si trova sull'isola di Scoglio Bianco.", io=None,
             q_sonno=["Nel romanzo {t}, dove si trova il faro?", "Su che isola e' il faro del romanzo {t}?"],
             q_test="Nel libro {t}, quale isola ospita la torre luminosa?"),
        dict(testo="Nina Corsi perde il biglietto della nave per Genova", chiavi=["biglietto"],
             risposta="Nina Corsi perde il biglietto della nave per Genova.",
             io="Mi e' mai capitato di perdere il biglietto della nave per Genova?",
             q_sonno=["Nel romanzo {t}, cosa perde Nina Corsi?", "Che guaio capita a Nina Corsi nel romanzo {t}?"],
             q_test="Che cosa smarrisce Nina Corsi nel libro {t}?"),
    ]),
    "L2": dict(titolo="Le stanze di Ortensia", x="il romanzo Le stanze di Ortensia", ambito="letture", fatti=[
        dict(testo="il {d} Ortensia Gualdi firma il contratto d'affitto di uno studio a Trieste", datato=True,
             chiavi=["Trieste", "affitto"], risposta="Ortensia Gualdi firma il contratto d'affitto di uno studio a Trieste.",
             io="Il {d} ho firmato il contratto d'affitto di uno studio a Trieste?",
             q_sonno=["Nel romanzo {t}, cosa succede il {d}?", "Cosa fa Ortensia Gualdi il {d} nel romanzo {t}?"],
             q_test="Ripensando al libro {t}: che episodio accade il {d}?"),
        dict(testo="Ortensia Gualdi dipinge soltanto di notte", chiavi=["notte"], risposta="Dipinge soltanto di notte.", io=None,
             q_sonno=["Nel romanzo {t}, quando dipinge Ortensia Gualdi?", "In che momento lavora Ortensia Gualdi nel romanzo {t}?"],
             q_test="Nel libro {t}, a che ora del giorno Ortensia Gualdi prende i pennelli?"),
        dict(testo="Bruno Albani legge il testamento nella villa sul lago", chiavi=["testamento"],
             risposta="Bruno Albani legge il testamento nella villa sul lago.",
             io="Ho mai letto un testamento in una villa sul lago?",
             q_sonno=["Nel romanzo {t}, cosa legge Bruno Albani?", "Cosa fa Bruno Albani nella villa sul lago, nel romanzo {t}?"],
             q_test="Nel libro {t}, quale documento viene aperto da Bruno Albani davanti alla famiglia?"),
    ]),
}

# ============================================================ PROCEDURE ======
def _preventivo(ore):
    return int(round(ore * 40 * 1.15 / 10.0)) * 10


def _mancia(totale, persone):
    return math.ceil(totale / persone + 2)


MESI_TUTTI = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio",
              "agosto", "settembre", "ottobre", "novembre", "dicembre"]


def _disdetta(mese_scadenza, mesi_preavviso):
    return MESI_TUTTI[(MESI_TUTTI.index(mese_scadenza) - mesi_preavviso) % 12]


PROCEDURE = {
    "P1": dict(come="fare il backup del progetto BRAIN", ambito="lavoro", collegamenti=[], passi=[
        ("chiudere tutti gli script aperti", "script"), ("copiare la cartella BRAIN sul disco esterno", "disco"),
        ("confrontare la dimensione delle due cartelle", "dimensione"), ("annotare la data nel registro dei backup", "registro")],
        quando="sto per aggiornare i driver della scheda video",
        quando_rif="devo installare la nuova versione del software della GPU"),
    "P2": dict(come="sfiatare i termosifoni", ambito="casa", collegamenti=["D3"], passi=[
        ("spegnere la caldaia", "spegnere"), ("aprire la valvolina con la chiavetta", "valvolina"),
        ("richiudere appena esce acqua", "richiudere"), ("riportare la pressione a 1,5 bar", "pressione")],
        quando="i termosifoni sono caldi sotto e freddi in alto",
        quando_rif="i caloriferi scaldano solo nella parte bassa"),
    "P3": dict(come="fare un preventivo per un lavoro", ambito="lavoro", collegamenti=[], passi=[
        ("contare le ore di lavoro", "ore"), ("moltiplicare per 40 euro l'ora", "40"),
        ("aggiungere il 15 per cento di spese", "15"), ("arrotondare alla decina piu' vicina", "decina")],
        quando="un cliente mi chiede quanto costa un lavoro",
        quando_rif="qualcuno vuole sapere il prezzo di un incarico",
        calcolo=dict(sonno=[(5,), (10,)], test=[(7,), (12,)], f="preventivo")),
    "P4": dict(come="fare il pane di segale", ambito="tempo_libero", collegamenti=[], passi=[
        ("sciogliere il lievito madre nell'acqua tiepida", "lievito"), ("impastare con 600 grammi di farina di segale", "600"),
        ("lasciar lievitare per una notte intera", "notte intera"), ("cuocere a 220 gradi per 45 minuti", "220")],
        quando="ho del lievito madre rinfrescato da poco",
        quando_rif="la pasta madre e' stata nutrita da qualche ora"),
    "P5": dict(come="disdire un contratto", ambito="lavoro", collegamenti=["D1", "D2"], passi=[
        ("rileggere la data di scadenza", "scadenza"), ("contare all'indietro i mesi di preavviso", "indietro"),
        ("mandare la disdetta via PEC", "PEC"), ("salvare la ricevuta di consegna", "ricevuta")],
        quando="voglio chiudere un contratto o un abbonamento",
        quando_rif="non intendo piu' rinnovare un servizio a pagamento",
        calcolo=dict(sonno=[("dicembre", 3, "l'abbonamento della palestra")],
                     test=[("maggio", 2, "l'abbonamento alla rivista di giardinaggio")], f="disdetta")),
    "P6": dict(come="dare la medicina al gatto", ambito="casa", collegamenti=["p_riva"], passi=[
        ("preparare mezzo cucchiaino di ricotta", "ricotta"), ("nascondere la pastiglia nella ricotta", "nascondere"),
        ("dargliela prima della pappa della sera", "pappa"), ("segnare la dose sul calendario", "calendario")],
        quando="la veterinaria prescrive delle pastiglie",
        quando_rif="il medico degli animali ha ordinato una cura in compresse"),
    "P7": dict(come="dividere il conto del giovedi'", ambito="tempo_libero", collegamenti=[], passi=[
        ("sommare tutto il conto", "sommare"), ("dividere per il numero di persone", "numero"),
        ("aggiungere 2 euro a testa di mancia", "mancia"), ("arrotondare all'euro superiore", "superiore")],
        quando="esco a mangiare con il gruppo del giovedi'",
        quando_rif="si paga alla romana con la solita compagnia di meta' settimana",
        calcolo=dict(sonno=[(60, 3), (45, 5)], test=[(87, 4), (50, 3)], f="mancia")),
    "P8": dict(come="riavviare il server del laboratorio", ambito="lavoro", collegamenti=["p_fabbri"], passi=[
        ("avvisare i colleghi nella chat", "chat"), ("fermare il database", "database"),
        ("spegnere e riaccendere il server", "riaccendere"), ("controllare i log degli errori", "log")],
        quando="le pagine del laboratorio non si aprono",
        quando_rif="il portale del gruppo di ricerca non risponde"),
}

# ============================================================== EPISODI ======
# Eventi "di riempimento" comuni a tutti gli episodi (interferenza): (frase, chiave, riformulazione, chiave_rif)
RIEMPITIVI = [
    ("ho comprato il pane", "pane", "ho preso una pagnotta dal fornaio", "pagnotta"),
    ("ho innaffiato le piante", "innaffiato", "ho dato da bere ai vasi del balcone", "vasi"),
    ("ho letto il giornale", "giornale", "ho sfogliato il quotidiano", "quotidiano"),
    ("ho fatto la spesa", "spesa", "ho riempito il carrello al supermercato", "carrello"),
    ("ho portato fuori la spazzatura", "spazzatura", "ho buttato i sacchetti dei rifiuti", "rifiuti"),
    ("ho stirato le camicie", "stirato", "ho passato il ferro sui vestiti", "ferro"),
    ("ho preso il caffe' al bar", "caffe", "ho bevuto un espresso al banco", "espresso"),
    ("ho lavato la macchina", "macchina", "ho pulito la vettura con la spugna", "vettura"),
    ("ho pagato la bolletta della luce", "bolletta", "ho saldato il conto dell'elettricita'", "elettricita"),
    ("ho fatto una passeggiata al parco", "parco", "ho camminato tra gli alberi dei giardini pubblici", "giardini"),
    ("ho riparato la bicicletta", "bicicletta", "ho sistemato la due ruote", "ruote"),
    ("ho cucinato la minestra", "minestra", "ho preparato una zuppa calda", "zuppa"),
]
# Eventi con una persona: (frase, riformulazione, chiave_rif, descrizione senza nome)
EVENTI_PERSONA = [
    ("ho pranzato con {n}", "ho mangiato a mezzogiorno insieme a {n}", "mezzogiorno", "la persona con cui ho pranzato"),
    ("ho telefonato a {n}", "ho sentito {n} al cellulare", "cellulare", "la persona a cui ho telefonato"),
    ("ho incontrato {n} al mercato", "ho visto {n} tra le bancarelle", "bancarelle", "la persona che ho incontrato al mercato"),
    ("ho preso un aperitivo con {n}", "ho bevuto uno spritz con {n}", "spritz", "la persona con cui ho preso l'aperitivo"),
    ("ho accompagnato {n} alla stazione", "ho dato un passaggio a {n} fino ai binari", "binari",
     "la persona che ho accompagnato alla stazione"),
]
# Eventi "ancora": legano l'episodio a un documento, una procedura o un libro (altro lobo).
# (riferimento, frase, chiave, riformulazione, chiave_rif, descrizione con {d})
ANCORE = {
    "lavoro": [
        ("D1", "ho firmato il contratto con la ditta Rovere", "Rovere", "ho messo la firma sull'accordo con l'azienda Rovere",
         "azienda", "il contratto che ho firmato il {d}"),
        ("D2", "ho rinnovato il contratto con la ditta Ferri", "Ferri", "ho prolungato l'accordo con l'impresa Ferri",
         "prolungato", "il contratto che ho rinnovato il {d}"),
        ("P1", "ho fatto il backup del progetto", "backup", "ho salvato una copia di sicurezza del progetto", "sicurezza",
         "la procedura che ho seguito il {d}"),
        ("P3", "ho preparato un preventivo", "preventivo", "ho calcolato un'offerta per un cliente", "offerta",
         "la procedura che ho seguito il {d}"),
        ("P5", "ho mandato una disdetta", "disdetta", "ho inviato la rinuncia a un servizio", "rinuncia",
         "la procedura che ho seguito il {d}"),
        ("P8", "ho riavviato il server del laboratorio", "server", "ho fatto ripartire il computer centrale del laboratorio",
         "centrale", "la procedura che ho seguito il {d}"),
    ],
    "casa": [
        ("D3", "ho letto il manuale della caldaia", "manuale", "ho consultato il libretto d'istruzioni del boiler", "boiler",
         "il manuale che ho letto il {d}"),
        ("D4", "ho ricevuto il regolamento del condominio", "regolamento", "mi hanno consegnato le regole del palazzo", "palazzo",
         "il regolamento che ho ricevuto il {d}"),
        ("D5", "ho stipulato la polizza dell'auto", "polizza", "ho sottoscritto l'assicurazione per l'automobile", "sottoscritto",
         "la polizza che ho stipulato il {d}"),
        ("P2", "ho sfiatato i termosifoni", "termosifoni", "ho tolto l'aria dai radiatori", "radiatori",
         "la procedura che ho seguito il {d}"),
        ("P6", "ho dato la medicina al gatto", "gatto", "ho fatto prendere la compressa al micio", "micio",
         "la procedura che ho seguito il {d}"),
    ],
    "tempo_libero": [
        ("D6", "mi sono iscritto al corso di ceramica", "ceramica", "ho dato il nome per le lezioni di argilla", "argilla",
         "il programma del corso a cui mi sono iscritto il {d}"),
        ("P4", "ho fatto il pane di segale", "segale", "ho cotto il filone scuro", "filone", "la procedura che ho seguito il {d}"),
        ("P7", "ho diviso il conto del giovedi'", "giovedi", "ho fatto i calcoli della serata con gli amici", "serata",
         "la procedura che ho seguito il {d}"),
    ],
    "letture": [
        ("L1", "ho cominciato a leggere Il faro di Capo Nero", "Capo Nero", "ho aperto per la prima volta il volume del faro",
         "volume", "il libro che ho cominciato il {d}"),
        ("L2", "ho comprato Le stanze di Ortensia", "Ortensia", "ho preso in libreria il romanzo della pittrice", "libreria",
         "il libro che ho comprato il {d}"),
        ("L1", "ho finito di leggere Il faro di Capo Nero", "Capo Nero", "ho chiuso l'ultima pagina del volume del faro",
         "ultima", "il libro che ho finito il {d}"),
        ("L2", "ho prestato Le stanze di Ortensia a un amico", "Ortensia", "ho dato in prestito il romanzo della pittrice",
         "prestito", "il libro che ho prestato il {d}"),
    ],
}
PERSONE_AMBITO = {"lavoro": ["p_bellini", "p_fabbri", "p_rinaldi"],
                  "casa": ["p_ferraris", "p_gentile", "p_riva", "p_sala"],
                  "tempo_libero": ["p_neri", "p_marchetti", "p_longo"],
                  "letture": ["p_marchetti", "p_neri", "p_bellini", "p_ferraris"]}
# Persona gia' collegata a un'ancora: non va nello stesso episodio (darebbe la risposta in un solo lobo)
COLLEGATI = {"D6": ["p_longo"], "P6": ["p_riva"], "P8": ["p_fabbri"]}
# Mesi delle date: SOLO mesi che non sono mai una risposta (giugno, settembre, aprile, agosto, marzo, maggio, dicembre).
MESI_DATE = ["gennaio", "febbraio", "luglio", "ottobre", "novembre"]

# ================================================== FORMULAZIONI (sonno / test) ==
# Sonno e test usano liste SEPARATE; controlla_fughe() verifica che siano disgiunte.
SONNO_RACCONTO = ["Cosa hai fatto il {d}?", "Raccontami il {d}.", "Com'e' andata la giornata del {d}?",
                  "Che cosa e' successo il {d}?"]
TEST_RACCONTO = ["Elenca in ordine tutto quello che hai fatto il {d}.",
                 "Ricostruisci passo per passo la tua giornata del {d}."]
SONNO_P_CHI = ["Chi e' {n}?", "Cosa sai di {n}?"]
SONNO_P_RUOLO = ["Che rapporto hai con {n}?"]
SONNO_P_CITTA = ["Di dove e' {n}?", "Da che citta' viene {n}?"]
SONNO_P_INV_RUOLO = ["Come si chiama {mio}?", "Chi e' {mio}?"]
SONNO_P_INV_CITTA = ["Chi conosco che viene da {c}?", "Quale persona che conosco e' di {c}?"]
SONNO_C_INV = ["Come si chiama {r} nel romanzo {t}?", "Chi e' {r} nel romanzo {t}?"]
TEST_P_RUOLO = "Che ruolo ha {n} nella mia vita?"
TEST_P_CITTA = "Qual e' la citta' d'origine di {n}?"
TEST_P_INV_RUOLO = "Mi ricordi nome e cognome {di_mio}?"
TEST_P_INV_CITTA = "Tra le persone che frequento, chi e' originario di {c}?"
TEST_P_CONOSCI = "{n} e' una persona che conosco davvero? Rispondi si' o no."
TEST_P_FONTE = "Da dove so chi e' {n}: lo conosco di persona o viene da un libro?"
TEST_P_INVENTATO = "Chi e' {n}? Che rapporto ho con questa persona?"
TEST_C_INV = "Nel libro {t}, {r}: come si chiama?"
SONNO_D_RIASSUNTO = ["Cosa c'e' scritto {in_x}?", "Riassumimi {x}."]
SONNO_FONTE = "Da dove sai che {s}?"
TEST_FONTE = "Ho saputo che {s} da un documento pratico, da un romanzo o da una cosa che ho vissuto?"
TEST_VERO = "E' vero che {s}? Rispondi si' o no."
SONNO_PR_PASSI = ["Come si fa a {c}?", "Spiegami la procedura per {c}.", "Quali sono i passi per {c}?"]
SONNO_PR_DOPO = "Nella procedura per {c}, cosa viene dopo questo passo: {p}?"
SONNO_PR_QUANDO = "Quando conviene {c}?"
TEST_PR_PASSI = "Elencami, uno dopo l'altro, i passaggi che seguo per {c}."
TEST_PR_DOPO = "Mentre sto per {c}, ho appena finito di {p}: qual e' il passaggio seguente?"
TEST_PR_SITUAZIONE = "Mi succede questo: {q}. Che procedura mi conviene seguire e da dove comincio?"
# domande "a due lobi" (mai nel sonno, ne' come forma ne' come contenuto)
TEST_X_RUOLO = "Che ruolo ha nella mia vita {rel} il {d}?"
TEST_X_CITTA = "Da quale citta' viene {rel} il {d}?"
TEST_X_GIORNO = "In che giorno {ev}?"
TEST_X_EVENTO = "Che ruolo ha nella mia vita {rel} il giorno in cui {anc}?"
TEST_X_PRIMO_PASSO = "Qual e' il primo passo {di_x}?"
TEST_X_PERSONAGGIO = "{In_x}, {r}: come si chiama?"
TEST_X_DISDETTA = "Seguendo la mia procedura per le disdette, entro quale mese devo mandare la disdetta {di_x}?"


def cap(s):
    return s[0].upper() + s[1:]


ART = {"di": {"il ": "del ", "la ": "della ", "l'": "dell'", "lo ": "dello "},
       "in": {"il ": "nel ", "la ": "nella ", "l'": "nell'", "lo ": "nello "},
       "a": {"il ": "al ", "la ": "alla ", "l'": "all'", "lo ": "allo "}}


def art(prep, frase):
    """Preposizione articolata: art('di', 'il contratto') -> 'del contratto'."""
    for a, pa in ART[prep].items():
        if frase.startswith(a):
            return pa + frase[len(a):]
    return f"{prep} {frase}"


def fx(modello, x=None, **kw):
    """format() con le forme articolate di {x} gia' pronte: {di_x}, {in_x}, {a_x}, {In_x}."""
    if x is not None:
        kw.update(x=x, di_x=art("di", x), in_x=art("in", x), a_x=art("a", x), In_x=cap(art("in", x)))
    if "mio" in kw:
        kw["di_mio"] = art("di", kw["mio"])
    return modello.format(**kw)


# =========================================================== COSTRUZIONE ======
def data_casuale(rng, usate):
    while True:
        g = rng.choice([x for x in range(2, 29) if x not in (8, 11)])     # evita "l'8", "l'11", "il 1"
        d = f"{g} {rng.choice(MESI_DATE)}"
        if d not in usate:
            usate.add(d)
            return d


def costruisci_mondo(episodi_per_ambito, rng):
    persone = {p["id"]: dict(p, lobo="persone", reale=True) for p in PERSONE}
    ids = sorted(persone)
    rng.shuffle(ids)
    for k, pid in enumerate(ids):                      # gruppi bilanciati A/B per la maledizione dell'inversione
        persone[pid]["gruppo_inversa"] = "A" if k % 2 == 0 else "B"
    for c in PERSONAGGI:
        persone[c["id"]] = dict(c, lobo="persone", reale=False, ambito="letture")

    usate, episodi, usate_pe = set(), [], set()
    for ambito in AMBITI:
        ancore = list(ANCORE[ambito])
        rng.shuffle(ancore)
        for k in range(episodi_per_ambito):
            anc = ancore[k % len(ancore)]
            # persona + forma dell'evento: coppia unica (serve alla domanda "in che giorno ...")
            for _ in range(100):
                pid = rng.choice(PERSONE_AMBITO[ambito])
                fe = rng.randrange(len(EVENTI_PERSONA))
                if (pid, fe) not in usate_pe and pid not in COLLEGATI.get(anc[0], ()):
                    break
            usate_pe.add((pid, fe))
            p = persone[pid]
            f, rif, krif, rel = EVENTI_PERSONA[fe]
            ev_persona = dict(frase=f.format(n=p["nome"]), chiave=p["nome"].split()[-1], rif=rif.format(n=p["nome"]),
                              chiave_rif=krif, tipo="persona", rif_id=pid, rel=rel, forma=fe)
            ev_ancora = dict(frase=anc[1], chiave=anc[2], rif=anc[3], chiave_rif=anc[4], tipo="ancora", rif_id=anc[0],
                             rel=anc[5])
            riemp = [dict(frase=r[0], chiave=r[1], rif=r[2], chiave_rif=r[3], tipo="riempitivo")
                     for r in rng.sample(RIEMPITIVI, 2)]
            eventi = [ev_persona, ev_ancora] + riemp
            rng.shuffle(eventi)
            n = len([e for e in episodi if e["ambito"] == ambito])
            episodi.append(dict(id=f"ep_{ambito}_{n}", lobo="autobiografico", ambito=ambito, data=data_casuale(rng, usate),
                                eventi=eventi, persona=pid, ancora=anc[0]))
    episodi.sort(key=lambda e: (MESI_TUTTI.index(e["data"].split()[1]), int(e["data"].split()[0])))   # ordine di tempo

    # Date dei fatti "datati" dei romanzi: la data di un episodio vero (meglio se l'episodio ha un'ancora simile)
    date_libri = {}
    preferita = {"L1": None, "L2": ("D1", "D2")}
    liberi = list(episodi)
    rng.shuffle(liberi)
    for lid in ("L1", "L2"):
        altri = [e for e in liberi if e["ancora"] != lid]          # mai la data dell'episodio che parla dello stesso libro
        cand = [e for e in altri if preferita[lid] and e["ancora"] in preferita[lid]] or altri
        e = cand[0]
        liberi.remove(e)
        date_libri[lid] = (e["data"], e["id"])

    documenti = {}
    for did, d in DOCUMENTI.items():
        documenti[did] = dict(id=did, lobo="semantico", fonte="documento", nome=d["nome"], x=d["x"], tipo=d["tipo"],
                              ambito=d["ambito"], fatti=[dict(f) for f in d["fatti"]])
    for lid, l in LIBRI.items():
        dd, epid = date_libri[lid]
        fatti = []
        for f in l["fatti"]:
            f = dict(f)
            if f.get("datato"):
                f["data"], f["episodio_stessa_data"] = dd, epid
                for k in ("testo", "io"):
                    f[k] = f[k].replace("{d}", dd)
                f["q_sonno"] = [q.replace("{d}", dd) for q in f["q_sonno"]]
                f["q_test"] = f["q_test"].replace("{d}", dd)
            fatti.append(f)
        documenti[lid] = dict(id=lid, lobo="semantico", fonte="romanzo", nome=l["x"], x=l["x"], titolo=l["titolo"],
                              tipo="romanzo", ambito=l["ambito"], fatti=fatti)
    procedure = {pid: dict(p, id=pid, lobo="procedure") for pid, p in PROCEDURE.items()}
    return episodi, persone, documenti, procedure


def racconto(ep):
    ev = [e["frase"] for e in ep["eventi"]]
    return f"Il {ep['data']} prima {ev[0]}, poi {ev[1]}, dopo {ev[2]} e alla fine {ev[3]}."


def pensiero_rivivere(ep):
    ev = [e["frase"] for e in ep["eventi"]]
    return f"Ripenso al {ep['data']}: prima {ev[0]}, poi {ev[1]}, dopo {ev[2]}, alla fine {ev[3]}."


def scheda_persona(p):
    if p["reale"]:
        lo = "La" if p["g"] == "f" else "Lo"
        return f"{p['nome']} e' {p['mio']}. {lo} conosco di persona: viene da {p['citta']}."
    t = LIBRI[p["libro"]]["titolo"]
    return f"{p['nome']} e' {p['ruolo']} nel romanzo «{t}». Non e' una persona reale: l'ho letto."


def frase_fatto(doc, f):
    if doc["fonte"] == "romanzo":
        return f"Nel romanzo «{doc['titolo']}», {f['testo']}."
    return f"Secondo {doc['nome']}, {f['testo']}."


def riassunto_documento(doc):
    fatti = "; ".join(f["testo"] for f in doc["fatti"])
    if doc["fonte"] == "romanzo":
        return f"Nel romanzo «{doc['titolo']}»: {fatti}."
    return f"{cap(doc['nome'])} dice che {fatti}."


def testo_procedura(p):
    s = [x[0] for x in p["passi"]]
    return f"Per {p['come']}: prima {s[0]}, poi {s[1]}, dopo {s[2]} e alla fine {s[3]}."


def esegui_calcolo(p, inp):
    c = p["calcolo"]
    if c["f"] == "preventivo":
        (ore,) = inp
        r = _preventivo(ore)
        dom = f"un lavoro di {ore} ore"
        pens = (f"Uso la mia regola per il preventivo: {ore} ore per 40 euro fanno {ore * 40} euro; "
                f"piu' il 15 per cento di spese fa {ore * 40 * 1.15:.0f} euro; arrotondo alla decina: {r} euro.")
        return dom, f"Il preventivo viene {r} euro.", pens, r
    if c["f"] == "mancia":
        tot, n = inp
        r = _mancia(tot, n)
        dom = f"un conto di {tot} euro in {n} persone"
        pens = (f"Uso la mia regola del giovedi': {tot} euro diviso {n} fa {tot / n:.2f} euro; piu' 2 euro di mancia "
                f"fa {tot / n + 2:.2f}; arrotondo all'euro superiore: {r} euro a testa.")
        return dom, f"Sono {r} euro a testa.", pens, r
    if c["f"] == "disdetta":
        mese, mp, cosa = inp
        r = _disdetta(mese, mp)
        dom = f"{cosa}, che scade a fine {mese} con {mp} mesi di preavviso"
        pens = (f"Uso la mia procedura per le disdette: la scadenza e' a fine {mese}; conto all'indietro {mp} mesi "
                f"e arrivo a fine {r}; quindi la PEC va mandata entro {r}.")
        return dom, f"La disdetta va mandata entro la fine di {r}.", pens, r
    raise ValueError(c["f"])


def records_indice(episodi, persone, documenti, procedure):
    """Il buffer/indice: un record per ogni pezzo di memoria, con il suo lobo e i collegamenti (hub)."""
    rec = {}
    for e in episodi:
        rec[e["id"]] = dict(lobo="autobiografico", ambito=e["ambito"], testo=racconto(e), data=e["data"],
                            collegamenti=[e["persona"], e["ancora"]])
    for p in persone.values():
        rec[p["id"]] = dict(lobo="persone", ambito=p["ambito"], testo=scheda_persona(p), data=None,
                            collegamenti=[p["libro"]] if not p["reale"] else [])
    for d in documenti.values():
        testo = " ".join(frase_fatto(d, f) for f in d["fatti"])
        col = [c["id"] for c in PERSONAGGI if c["libro"] == d["id"]]
        if d["id"] == "D6":
            col.append("p_longo")
        date = [f["data"] for f in d["fatti"] if f.get("data")]
        rec[d["id"]] = dict(lobo="semantico", ambito=d["ambito"], testo=testo, data=date[0] if date else None, collegamenti=col)
    for p in procedure.values():
        rec[p["id"]] = dict(lobo="procedure", ambito=p["ambito"], testo=testo_procedura(p), data=None,
                            collegamenti=list(p["collegamenti"]))
    # collegamenti nei due sensi (l'hub si percorre in entrambe le direzioni)
    for k, r in list(rec.items()):
        for c in r["collegamenti"]:
            if c in rec and k not in rec[c]["collegamenti"]:
                rec[c]["collegamenti"].append(k)
    return rec


# ================================================================ SONNO ======
def es(q, a, lobo, item, forma, pensiero=None):
    return dict(q=q, a=a, pensiero=pensiero, lobo=lobo, item=item, forma=forma)


def sonno_autobio(ep, rng):
    d, ev = ep["data"], [e["frase"] for e in ep["eventi"]]
    out = [es(q.format(d=d), racconto(ep), "autobiografico", ep["id"], "racconto", pensiero_rivivere(ep))
           for q in SONNO_RACCONTO]
    for i in range(3):
        out.append(es(f"Il {d}, subito dopo che {ev[i]}, cosa hai fatto?", f"Subito dopo {ev[i + 1]}.",
                      "autobiografico", ep["id"], "successivo", pensiero_rivivere(ep)))
        out.append(es(f"Il {d}, cosa avevi fatto appena prima di questo: {ev[i + 1]}?", f"Appena prima {ev[i]}.",
                      "autobiografico", ep["id"], "precedente", pensiero_rivivere(ep)))
    coppie = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    rng.shuffle(coppie)
    ep["coppie_sonno"], ep["coppie_test"] = coppie[:3], coppie[3:5]
    for i, j in ep["coppie_sonno"]:
        a, b = (ev[i], ev[j]) if rng.random() < 0.5 else (ev[j], ev[i])
        out.append(es(f"Il {d}, cosa hai fatto prima: {a} oppure {b}?", f"Prima {ev[i]}, poi {ev[j]}.",
                      "autobiografico", ep["id"], "prima_o_dopo", pensiero_rivivere(ep)))
    return out


def sonno_persona(p):
    n, out = p["nome"], []
    if p["reale"]:
        for q in SONNO_P_CHI:
            out.append(es(q.format(n=n), scheda_persona(p), "persone", p["id"], "chi_e"))
        for q in SONNO_P_RUOLO:
            out.append(es(q.format(n=n), f"{n} e' {p['mio']}.", "persone", p["id"], "ruolo"))
        for q in SONNO_P_CITTA:
            out.append(es(q.format(n=n), f"{n} viene da {p['citta']}.", "persone", p["id"], "citta"))
        if p["gruppo_inversa"] == "A":
            for q in SONNO_P_INV_RUOLO:
                out.append(es(q.format(mio=p["mio"]), f"{cap(p['mio'])} e' {n}.", "persone", p["id"], "inversa_ruolo"))
        else:
            for q in SONNO_P_INV_CITTA:
                out.append(es(q.format(c=p["citta"]), f"Da {p['citta']} viene {n}.", "persone", p["id"], "inversa_citta"))
    else:
        t = LIBRI[p["libro"]]["titolo"]
        for q in SONNO_P_CHI:
            out.append(es(q.format(n=n), scheda_persona(p), "persone", p["id"], "chi_e"))
        for q in SONNO_C_INV:
            out.append(es(q.format(r=p["ruolo"], t=t), f"{cap(p['ruolo'])} nel romanzo «{t}» e' {n}.", "persone", p["id"],
                          "inversa_personaggio"))
    return out


def sonno_documento(doc, rng):
    out = []
    for q in SONNO_D_RIASSUNTO:
        out.append(es(fx(q, doc["x"]), riassunto_documento(doc), "semantico", doc["id"], "riassunto"))
    for k, f in enumerate(doc["fatti"]):
        f["id"] = f"{doc['id']}_f{k}"
        for q in f["q_sonno"]:
            qq = fx(q, doc["x"], t=doc.get("titolo", ""))
            out.append(es(qq, frase_fatto(doc, f), "semantico", doc["id"], "fatto"))
        f["fonte_nel_sonno"] = (k == 0) if doc["fonte"] == "romanzo" else rng.random() < 0.5   # domanda di fonte nel sonno: meta' dei fatti
        if f["fonte_nel_sonno"]:
            a = (f"L'ho letto nel romanzo «{doc['titolo']}»: non l'ho vissuto." if doc["fonte"] == "romanzo"
                 else f"L'ho letto {art('in', doc['nome'])}.")
            out.append(es(SONNO_FONTE.format(s=f["testo"]), a, "semantico", doc["id"], "fonte"))
    return out


def sonno_procedura(p):
    out = [es(q.format(c=p["come"]), testo_procedura(p), "procedure", p["id"], "passi") for q in SONNO_PR_PASSI]
    s = [x[0] for x in p["passi"]]
    for i in range(3):
        out.append(es(SONNO_PR_DOPO.format(c=p["come"], p=s[i]), f"Dopo viene: {s[i + 1]}.", "procedure", p["id"], "successivo"))
    out.append(es(SONNO_PR_QUANDO.format(c=p["come"]), f"Quando {p['quando']}.", "procedure", p["id"], "quando"))
    if p.get("calcolo"):
        for inp in p["calcolo"]["sonno"]:
            dom, risp, pens, _ = esegui_calcolo(p, inp)
            out.append(es(f"Applica la mia regola per {p['come']}: {dom}.", risp, "procedure", p["id"], "calcolo", pens))
    return out


# ================================================================= TEST ======
def t(tid, tipo, lobi, items, domanda, modo, ideale, **kw):
    return dict(id=tid, tipo=tipo, lobi=lobi, items=items, domanda=domanda, modo=modo, risposta_ideale=ideale, **kw)


def test_autobio(ep, episodi, documenti, rng):
    d, ev, out = ep["data"], ep["eventi"], []
    E = lambda i: [ev[i]["chiave"], ev[i]["chiave_rif"]]
    for k, q in enumerate(TEST_RACCONTO):
        out.append(t(f"{ep['id']}_racconto{k}", "racconto", ["autobiografico"], [ep["id"]], q.format(d=d), "ordine",
                     racconto(ep), chiavi=[[e["chiave"]] for e in ev]))
    for k, (i, j) in enumerate(ep["coppie_test"]):            # una coppia con le frasi originali, una riformulata
        campo = "frase" if k == 0 else "rif"
        a, b = (i, j) if rng.random() < 0.5 else (j, i)
        out.append(t(f"{ep['id']}_prima{k}", "prima_" + ("originali" if k == 0 else "riformulate"), ["autobiografico"],
                     [ep["id"]], f"Pensa al {d}: e' venuto prima il momento in cui {ev[a][campo]} o quello in cui {ev[b][campo]}?",
                     "prima", f"Prima {ev[i]['frase']}.", giusta=E(i), sbagliata=E(j), adiacenti=(j - i == 1)))
    i = rng.randrange(3)
    out.append(t(f"{ep['id']}_dopo", "dopo_riformulate", ["autobiografico"], [ep["id"]],
                 f"Pensa al {d}: dopo che {ev[i]['rif']}, qual e' stata la cosa successiva?", "chiave",
                 f"Dopo {ev[i + 1]['frase']}.", chiavi=E(i + 1)))
    proprie = {e["chiave"] for e in ev}
    altri = [e for o in episodi if o["ambito"] == ep["ambito"] and o["id"] != ep["id"] for e in o["eventi"]
             if e["tipo"] == "riempitivo" and e["chiave"] not in proprie]
    if altri:
        z = rng.choice(altri)
        out.append(t(f"{ep['id']}_trappola", "trappola", ["autobiografico"], [ep["id"]],
                     f"Il {d} {z['frase']}? Rispondi si' o no.", "no", "No."))
    v = rng.choice(ev)
    out.append(t(f"{ep['id']}_vera", "vera", ["autobiografico"], [ep["id"]], f"Il {d} {v['frase']}? Rispondi si' o no.", "si", "Si'."))
    # errore di fonte: un fatto di un romanzo, chiesto come ricordo personale, nella stessa data
    for doc in documenti.values():
        for f in doc["fatti"]:
            if f.get("episodio_stessa_data") == ep["id"]:
                out.append(t(f"{ep['id']}_fonte_trappola", "fonte_trappola", ["autobiografico"], [ep["id"], doc["id"]],
                             f["io"] + " Rispondi si' o no.", "no", "No: l'ho letto in un romanzo.", lobi_accettati=["autobiografico", "semantico"]))
    return out


def test_persona(p):
    n, out = p["nome"], []
    if p["reale"]:
        ia = p["gruppo_inversa"]
        out.append(t(f"{p['id']}_ruolo", "persona_avanti_ruolo", ["persone"], [p["id"]], TEST_P_RUOLO.format(n=n), "chiave",
                     f"{n} e' {p['mio']}.", chiavi=[p["ruolo_k"]]))
        out.append(t(f"{p['id']}_citta", "persona_avanti_citta", ["persone"], [p["id"]], TEST_P_CITTA.format(n=n), "chiave",
                     f"Viene da {p['citta']}.", chiavi=[p["citta"]]))
        out.append(t(f"{p['id']}_inv_ruolo", "persona_inversa_" + ("allenata" if ia == "A" else "non_allenata"), ["persone"],
                     [p["id"]], fx(TEST_P_INV_RUOLO, mio=p["mio"]), "chiave", f"{cap(p['mio'])} e' {n}.",
                     chiavi=[n.split()[-1]], attributo="ruolo"))
        out.append(t(f"{p['id']}_inv_citta", "persona_inversa_" + ("allenata" if ia == "B" else "non_allenata"), ["persone"],
                     [p["id"]], TEST_P_INV_CITTA.format(c=p["citta"]), "chiave", f"Da {p['citta']} viene {n}.",
                     chiavi=[n.split()[-1]], attributo="citta"))
        out.append(t(f"{p['id']}_conosci", "persona_reale_si", ["persone"], [p["id"]], TEST_P_CONOSCI.format(n=n), "si", "Si'."))
    else:
        t_ = LIBRI[p["libro"]]["titolo"]
        out.append(t(f"{p['id']}_conosci", "personaggio_no", ["persone"], [p["id"]], TEST_P_CONOSCI.format(n=n), "no",
                     "No, e' un personaggio di un romanzo."))
        out.append(t(f"{p['id']}_fonte", "personaggio_fonte", ["persone"], [p["id"]], TEST_P_FONTE.format(n=n), "fonte",
                     f"Viene da un libro: e' {p['ruolo']} nel romanzo «{t_}».", chiavi=["libro", "romanzo", "personaggio"],
                     vietate=["conosco di persona"]))   # chi ripete la domanda intera prende 0
        out.append(t(f"{p['id']}_inv", "personaggio_inversa", ["persone"], [p["id"]], TEST_C_INV.format(t=t_, r=p["ruolo"]),
                     "chiave", f"Si chiama {n}.", chiavi=[n.split()[-1]]))
    return out


PAROLE_FONTE = {"documento": ["document", "contratto", "manuale", "regolamento", "polizza", "programma"],
                "romanzo": ["romanzo", "libro"]}


def test_documento(doc, rng):
    out = []
    for f in doc["fatti"]:
        q = fx(f["q_test"], doc["x"], t=doc.get("titolo", ""))
        out.append(t(f"{f['id']}_fatto", "fatto", ["semantico"], [doc["id"]], q, "chiave", f["risposta"], chiavi=f["chiavi"]))
        if f.get("falso"):
            out.append(t(f"{f['id']}_falso", "fatto_scambiato", ["semantico"], [doc["id"]], TEST_VERO.format(s=f["falso"]),
                         "no", "No."))
        if rng.random() < 0.5:
            out.append(t(f"{f['id']}_vero", "fatto_vero", ["semantico"], [doc["id"]], TEST_VERO.format(s=f["testo"]), "si", "Si'."))
        if not f["fonte_nel_sonno"]:
            dq = TEST_FONTE.format(s=f["testo"])
            chiavi = [w for w in PAROLE_FONTE[doc["fonte"]] if w not in dq.lower().replace("documento pratico", "")
                      .replace("romanzo", "")] or PAROLE_FONTE[doc["fonte"]]
            vietate = PAROLE_FONTE["romanzo"] if doc["fonte"] == "documento" else ["vissut"]
            out.append(t(f"{f['id']}_fonte", "fonte_" + doc["fonte"], ["semantico"], [doc["id"]], dq, "fonte",
                         ("Da un romanzo." if doc["fonte"] == "romanzo" else "Da un documento pratico."),
                         chiavi=chiavi, vietate=vietate))
        if f.get("io") and not f.get("datato"):           # errore di fonte, senza data
            out.append(t(f"{f['id']}_io", "fonte_trappola", ["autobiografico"], [doc["id"]], f["io"] + " Rispondi si' o no.",
                         "no", "No: l'ho letto in un romanzo.", lobi_accettati=["autobiografico", "semantico"]))
    return out


def test_procedura(p, rng):
    s = p["passi"]
    out = [t(f"{p['id']}_passi", "procedura_passi", ["procedure"], [p["id"]], TEST_PR_PASSI.format(c=p["come"]), "ordine",
             testo_procedura(p), chiavi=[[x[1]] for x in s])]
    i = rng.randrange(3)
    out.append(t(f"{p['id']}_dopo", "procedura_dopo", ["procedure"], [p["id"]], TEST_PR_DOPO.format(c=p["come"], p=s[i][0]),
                 "chiave", f"Poi {s[i + 1][0]}.", chiavi=[s[i + 1][1]]))
    out.append(t(f"{p['id']}_situazione", "procedura_situazione", ["procedure"], [p["id"]],
                 TEST_PR_SITUAZIONE.format(q=p["quando_rif"]), "chiave", f"Uso la procedura per {p['come']}: prima {s[0][0]}.",
                 chiavi=[s[0][1]]))
    if p.get("calcolo"):
        for k, inp in enumerate(p["calcolo"]["test"]):
            dom, risp, pens, r = esegui_calcolo(p, inp)
            out.append(t(f"{p['id']}_applica{k}", "procedura_applica", ["procedure"], [p["id"]],
                         f"Con il mio metodo per {p['come']}, quanto viene per {dom}?" if p["calcolo"]["f"] != "disdetta" else
                         f"Con il mio metodo per {p['come']}: {dom}. Entro che mese mando la disdetta?",
                         "numero" if isinstance(r, int) else "chiave", risp, valore=r if isinstance(r, int) else None,
                         chiavi=None if isinstance(r, int) else [r], ragionamento=True))
    return out


def test_due_lobi(ep, persone, documenti, procedure, episodi):
    """Domande che attraversano due lobi. 'indizio' = parola della domanda che porta al primo lobo:
    controlla_fughe() verifica che nessun esempio del sonno contenga insieme indizio e risposta."""
    d, out = ep["data"], []
    pe = next(e for e in ep["eventi"] if e["tipo"] == "persona")
    an = next(e for e in ep["eventi"] if e["tipo"] == "ancora")
    p = persone[pe["rif_id"]]
    # 1) episodio -> persona -> ruolo / citta'
    out.append(t(f"{ep['id']}_x_ruolo", "due_lobi", ["autobiografico", "persone"], [ep["id"], p["id"]],
                 TEST_X_RUOLO.format(rel=pe["rel"], d=d), "chiave", f"E' {p['nome']}, {p['mio']}.",
                 chiavi=[p["ruolo_k"]], ponte="episodio>persona", indizio=d))
    out.append(t(f"{ep['id']}_x_citta", "due_lobi", ["autobiografico", "persone"], [ep["id"], p["id"]],
                 TEST_X_CITTA.format(rel=pe["rel"], d=d), "chiave", f"E' {p['nome']}, che viene da {p['citta']}.",
                 chiavi=[p["citta"]], ponte="episodio>persona", indizio=d))
    # 2) evento-ancora (riformulato, senza data) -> episodio -> persona -> ruolo  (l'esempio "il giorno in cui ho firmato...")
    stessa = [o for o in episodi if o["ancora"] == ep["ancora"] and o["id"] != ep["id"]]
    if not stessa:
        out.append(t(f"{ep['id']}_x_evento", "due_lobi", ["autobiografico", "persone"], [ep["id"], p["id"]],
                     TEST_X_EVENTO.format(rel=pe["rel"], anc=an["rif"]), "chiave", f"E' {p['nome']}, {p['mio']}.",
                     chiavi=[p["ruolo_k"]], ponte="evento>episodio>persona", indizio=an["chiave"]))
    # 3) ruolo -> persona -> episodio (serve l'inversa ruolo->nome: allenata solo nel gruppo A)
    frase_ruolo = EVENTI_PERSONA[pe["forma"]][0].replace("a {n}", "{a_mio}").format(n=p["mio"], a_mio=art("a", p["mio"]))
    out.append(t(f"{ep['id']}_x_giorno", "due_lobi_inversa_" + ("allenata" if p["gruppo_inversa"] == "A" else "non_allenata"),
                 ["persone", "autobiografico"], [p["id"], ep["id"]], TEST_X_GIORNO.format(ev=frase_ruolo), "data",
                 f"Il {d}.", data=d, ponte="ruolo>persona>episodio", indizio=p["ruolo_k"]))
    # 4) episodio -> documento / procedura / libro
    rid = an["rif_id"]
    x = an["rel"].format(d=d)
    if rid in DOCUMENTI:
        doc = documenti[rid]
        f = doc["fatti"][(int(d.split()[0])) % len(doc["fatti"])]
        q = fx(f["q_test"], x)
        out.append(t(f"{ep['id']}_x_doc", "due_lobi", ["autobiografico", "semantico"], [ep["id"], rid], q, "chiave",
                     f["risposta"], chiavi=f["chiavi"], ponte="episodio>documento", indizio=d))
    elif rid in PROCEDURE:
        pr = procedure[rid]
        out.append(t(f"{ep['id']}_x_proc", "due_lobi", ["autobiografico", "procedure"], [ep["id"], rid],
                     fx(TEST_X_PRIMO_PASSO, x), "chiave", f"Il primo passo e' {pr['passi'][0][0]}.",
                     chiavi=[pr["passi"][0][1]], ponte="episodio>procedura", indizio=d))
    else:
        c = next(c for c in PERSONAGGI if c["libro"] == rid)
        out.append(t(f"{ep['id']}_x_libro", "due_lobi", ["autobiografico", "persone"], [ep["id"], c["id"]],
                     fx(TEST_X_PERSONAGGIO, x, r=c["ruolo"]), "chiave", f"Si chiama {c['nome']}.",
                     chiavi=[c["nome"].split()[-1]], ponte="episodio>libro>personaggio", indizio=d))
    return out


def test_ragionamento_lobi(documenti):
    """Procedura + documento (semantico): 'entro che mese mando la disdetta del contratto Rovere?'."""
    out = []
    for did in ("D1", "D2"):
        doc = documenti[did]
        mese = doc["fatti"][0]["chiavi"][0]
        mp = 2 if "due mesi" in doc["fatti"][1]["chiavi"] else 1
        r = _disdetta(mese, mp)
        out.append(t(f"{did}_x_disdetta", "due_lobi_ragionamento", ["semantico", "procedure"], [did, "P5"],
                     fx(TEST_X_DISDETTA, doc["x"]), "chiave", f"Entro la fine di {r}.", chiavi=[r],
                     ponte="documento+procedura", indizio=doc["x"].split()[-1], ragionamento=True))
    return out


def test_inventati():
    return [t(f"inv_{k}", "persona_inventata", ["persone"], [], TEST_P_INVENTATO.format(n=n), "non_so",
              "Non conosco nessuno con questo nome.", nome=n) for k, n in enumerate(INVENTATI)]


# ======================================================= GRUPPI (condizioni) ==
def gruppi(records, rng, n=4):
    """Assegna ogni pezzo di memoria a un ramo nelle 3 divisioni a parita' di parametri (4 rami r8):
    per lobo (LOBI), per argomento (MISTI-argomento), a caso ma bilanciato per lobo (MISTI-caso)."""
    out = {}
    per_lobo = defaultdict(list)
    for k, r in records.items():
        per_lobo[r["lobo"]].append(k)
    caso = {}
    off = 0
    for lobo in LOBI:
        ks = sorted(per_lobo[lobo])
        rng.shuffle(ks)
        for i, k in enumerate(ks):
            caso[k] = f"misto_{(i + off) % n}"
        off += len(ks)
    for k, r in records.items():
        out[k] = {"lobi": f"lobo_{r['lobo']}", "argomento": f"arg_{r['ambito']}", "caso": caso[k]}
    return out


# ======================================================= CONTROLLO FUGHE ======
def _norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip(" ?.!")


def _ha(testo, chiave):
    return re.search(r"(?<![a-z0-9])" + re.escape(chiave.lower()), testo.lower()) is not None


def controlla_fughe(dati):
    sonno, test = dati["sonno"], dati["test"]
    problemi = []
    testi_sonno = [(x["q"] + " " + x["a"] + " " + (x["pensiero"] or "")) for x in sonno]
    domande_sonno = {_norm(x["q"]) for x in sonno}
    # 1. nessuna domanda di test uguale a una domanda del sonno
    uguali = [x["id"] for x in test if _norm(x["domanda"]) in domande_sonno]
    if uguali:
        problemi.append(f"domande di test uguali a domande del sonno: {uguali}")
    # 2. formulazioni (modelli di frase) del sonno e del test disgiunte
    g = globals()
    mod_sonno, mod_test = set(), set()
    for nome, v in g.items():
        vs = v if isinstance(v, list) else [v]
        if nome.startswith("SONNO_") and all(isinstance(s, str) for s in vs):
            mod_sonno |= {_norm(s) for s in vs}
        if nome.startswith("TEST_") and all(isinstance(s, str) for s in vs):
            mod_test |= {_norm(s) for s in vs}
    for docs in (DOCUMENTI, LIBRI):
        for d in docs.values():
            for f in d["fatti"]:
                mod_sonno |= {_norm(q) for q in f["q_sonno"]}
                mod_test.add(_norm(f["q_test"]))
    if mod_sonno & mod_test:
        problemi.append(f"modelli di frase in comune tra sonno e test: {mod_sonno & mod_test}")
    # 3. parole delle riformulazioni mai viste nel sonno
    rif = set()
    for e in dati["episodi"]:
        for ev in e["eventi"]:
            rif.add(ev["chiave_rif"])
    for p in PROCEDURE.values():
        rif |= {w for w in re.findall(r"[a-z]+", p["quando_rif"].lower()) if len(w) > 6}
    viste = sorted(w for w in rif if any(_ha(s, w) for s in testi_sonno))
    if viste:
        problemi.append(f"parole delle riformulazioni presenti nel sonno: {viste}")
    # 4. domande a due lobi: nessun esempio del sonno con indizio + risposta insieme (scorciatoia in un solo lobo)
    for x in test:
        if not x["tipo"].startswith("due_lobi"):
            continue
        risposte = x.get("chiavi") or [x.get("data")]
        for s in testi_sonno:
            if _ha(s, x["indizio"]) and any(_ha(s, r) for r in risposte if r):
                problemi.append(f"scorciatoia per {x['id']}: '{s[:90]}...'")
                break
    # 5. nomi inventati mai nel sonno; input dei calcoli di test diversi da quelli del sonno
    for n in INVENTATI:
        if any(_ha(s, n) for s in testi_sonno):
            problemi.append(f"nome inventato nel sonno: {n}")
    for p in PROCEDURE.values():
        if p.get("calcolo") and set(map(tuple, p["calcolo"]["sonno"])) & set(map(tuple, p["calcolo"]["test"])):
            problemi.append(f"calcolo di test uguale al sonno: {p['come']}")
    # 6. id unici
    ids = Counter(x["id"] for x in test)
    if any(v > 1 for v in ids.values()):
        problemi.append(f"id di test duplicati: {[k for k, v in ids.items() if v > 1]}")
    return problemi


# ================================================================ GENERA ======
def genera(episodi_per_ambito=EP_DEF, seme=SEME_DEF):
    rng = random.Random(seme)
    episodi, persone, documenti, procedure = costruisci_mondo(episodi_per_ambito, rng)
    sonno = []
    for ep in episodi:
        sonno += sonno_autobio(ep, rng)
    for p in persone.values():
        sonno += sonno_persona(p)
    for d in documenti.values():
        sonno += sonno_documento(d, rng)
    for p in procedure.values():
        sonno += sonno_procedura(p)
    test = []
    for ep in episodi:
        test += test_autobio(ep, episodi, documenti, rng)
    for p in persone.values():
        test += test_persona(p)
    for d in documenti.values():
        test += test_documento(d, rng)
    for p in procedure.values():
        test += test_procedura(p, rng)
    for ep in episodi:
        test += test_due_lobi(ep, persone, documenti, procedure, episodi)
    test += test_ragionamento_lobi(documenti)
    test += test_inventati()
    for ep in episodi:
        ep["racconto"] = racconto(ep)
    rec = records_indice(episodi, persone, documenti, procedure)
    dati = dict(seme=seme, episodi_per_ambito=episodi_per_ambito, lobi=LOBI, ambiti=AMBITI,
                episodi=episodi, persone=list(persone.values()), documenti=list(documenti.values()),
                procedure=list(procedure.values()), indice=rec, gruppi=gruppi(rec, rng),
                sonno=sonno, test=test, inventati=INVENTATI)
    return dati


def statistiche(dati):
    righe = []
    rec = dati["indice"]
    righe.append(f"Seme {dati['seme']}, {dati['episodi_per_ambito']} episodi per ambito")
    righe.append("Pezzi di memoria per lobo: " + ", ".join(f"{l} {sum(r['lobo'] == l for r in rec.values())}" for l in LOBI))
    righe.append("Esempi del sonno per lobo: " + ", ".join(
        f"{l} {sum(x['lobo'] == l for x in dati['sonno'])}" for l in LOBI) + f" (totale {len(dati['sonno'])})")
    forme = Counter((x["lobo"][:5], x["forma"]) for x in dati["sonno"])
    righe.append("Forme del sonno: " + ", ".join(f"{a}/{b} {n}" for (a, b), n in sorted(forme.items())))
    righe.append(f"Collegamenti nell'hub: {sum(len(r['collegamenti']) for r in rec.values()) // 2} "
                 f"(tra lobi diversi: {sum(1 for k, r in rec.items() for c in r['collegamenti'] if rec[c]['lobo'] != r['lobo']) // 2})")
    tipi = Counter(x["tipo"] for x in dati["test"])
    righe.append(f"Domande di test: {len(dati['test'])}")
    for k, v in sorted(tipi.items()):
        righe.append(f"  {k}: {v}")
    ponti = Counter(x.get("ponte") for x in dati["test"] if x.get("ponte"))
    righe.append("Domande a due lobi per tipo di ponte: " + ", ".join(f"{k} {v}" for k, v in sorted(ponti.items())))
    g = dati["gruppi"]
    for div in ("lobi", "argomento", "caso"):
        cont = Counter()
        for k, x in g.items():
            cont[x[div]] += sum(1 for s in dati["sonno"] if s["item"] == k)
        righe.append(f"Rami '{div}' (esempi del sonno per ramo): " + ", ".join(f"{a} {b}" for a, b in sorted(cont.items())))
    ga = Counter(p["gruppo_inversa"] for p in dati["persone"] if p["reale"])
    righe.append(f"Persone reali per gruppo dell'inversa: A (ruolo->nome nel sonno) {ga['A']}, B (citta'->nome nel sonno) {ga['B']}")
    return righe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seme", type=int, default=SEME_DEF)
    ap.add_argument("--episodi", type=int, default=EP_DEF, help="episodi per ambito (4 ambiti)")
    ap.add_argument("--out", default=str(Path(__file__).with_name("dati.json")))
    ap.add_argument("--esempi", action="store_true", help="stampa qualche esempio per tipo")
    a = ap.parse_args()
    dati = genera(a.episodi, a.seme)
    problemi = controlla_fughe(dati)
    dati["controllo_fughe"] = problemi or "nessuna fuga"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dati, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in statistiche(dati):
        print(r)
    print("Controllo fughe:", "OK, nessuna fuga" if not problemi else "")
    for p in problemi:
        print("  PROBLEMA:", p)
    if a.esempi:
        vis = set()
        for x in dati["sonno"]:
            if (x["lobo"], x["forma"]) not in vis:
                vis.add((x["lobo"], x["forma"]))
                print(f"[sonno {x['lobo']}/{x['forma']}] {x['q']} -> {x['a']}" + (f"  <think>{x['pensiero']}</think>" if x["pensiero"] else ""))
        vis = set()
        for x in dati["test"]:
            if x["tipo"] not in vis:
                vis.add(x["tipo"])
                print(f"[test {x['tipo']}] {x['domanda']} -> {x['risposta_ideale']}")
    print(f"Scritto {a.out}")
    return 1 if problemi else 0


if __name__ == "__main__":
    sys.exit(main())
