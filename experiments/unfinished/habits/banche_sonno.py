# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Banca del SONNO (autore S): frasi del diario, intestazioni, riempitivi, domande-episodio, righe del profilo vero.

Regole per chi la modifica:
- le frasi di uno slot usano MODELLI comuni a tutte le opzioni ({o} = l'opzione): cosi' le parole attorno
  all'opzione non dicono quale opzione e' (lo controlla il test di fuga Naive Bayes in dati.py);
- niente parole di frequenza ("solito", "sempre", "spesso"...) ne' connettivi causali: lista nera in dati.py;
- le parole delle opzioni non devono comparire nella banca del test (banca_test.py, altro autore): controllo delle
  radici in dati.py.
Momento del giorno: 0 mattina, 1 pranzo, 2 pomeriggio, 3 sera (le frasi escono in quest'ordine, dopo l'intestazione).
"""

# slot -> momento, nome nel profilo, domanda-episodio, modelli di frase, opzioni {id: [forme nel diario]}
# La prima forma di ogni opzione e' quella "breve" usata nel profilo vero (ORACOLO) e nella lettura implicita.
SLOT = {
    "telefonata": dict(momento=2, nome="telefonata", domanda="chi hai sentito al telefono?",
        modelli=["Ho sentito {o} al telefono.", "Nel pomeriggio ho chiamato {o}.", "Una lunga telefonata con {o}."],
        opzioni={"mamma": ["la mamma", "mia mamma", "la mia mamma"],
                 "luca": ["Luca", "il mio amico Luca", "l'amico Luca"],
                 "rina": ["nonna Rina", "la nonna Rina", "mia nonna Rina"],
                 "dario": ["il cugino Dario", "Dario", "mio cugino Dario"]}),
    "ascolto": dict(momento=3, nome="ascolto", domanda="che cosa hai ascoltato?",
        modelli=["Ho ascoltato {o}.", "In cuffia {o}.", "Dopo cena ho messo su {o}."],
        opzioni={"jazz": ["un disco jazz", "un po' di jazz", "un vecchio album jazz"],
                 "podcast": ["un podcast di storia", "una puntata di un podcast di storia", "il podcast di storia"],
                 "radio": ["la radio", "un programma alla radio", "la radio locale"],
                 "audiolibro": ["un audiolibro", "qualche capitolo di un audiolibro", "un audiolibro di avventura"]}),
    "lettura": dict(momento=3, nome="lettura", domanda="che cosa hai letto?",
        modelli=["Prima di dormire ho letto {o}.", "Sul divano ho letto {o}.", "Ho letto {o} fino a tardi."],
        opzioni={"giallo": ["un giallo", "un romanzo giallo", "qualche pagina di un giallo"],
                 "fumetto": ["un fumetto", "un albo a fumetti", "qualche fumetto"],
                 "viaggi": ["una rivista di viaggi", "un numero della rivista di viaggi", "la rivista di viaggi"],
                 "poesie": ["qualche poesia", "un libro di poesie", "alcune poesie"]}),
    "gioco": dict(momento=3, nome="gioco serale", domanda="a che cosa hai giocato?",
        modelli=["La sera ho giocato {o}.", "Dopo cena ho giocato {o}.", "Prima di dormire ho giocato {o}."],
        opzioni={"scacchi": ["a scacchi", "una partita a scacchi", "a scacchi online"],
                 "carte": ["a carte", "a scopa", "una partita a carte"],
                 "videogiochi": ["ai videogiochi", "alla console", "con la console"],
                 "freccette": ["a freccette", "una partita a freccette", "con le freccette"]}),
    "pranzo": dict(momento=1, nome="pranzo", domanda="che cosa hai mangiato a pranzo?",
        modelli=["A pranzo {o}.", "A mezzogiorno ho preso {o}.", "Per pranzo {o}."],
        opzioni={"sushi": ["il sushi", "un vassoio di sushi", "sushi al banco"],
                 "piadina": ["una piadina", "una piadina al crudo", "la piadina"],
                 "farro": ["un'insalata di farro", "insalata di farro", "una ciotola di farro"],
                 "pesto": ["la pasta al pesto", "trofie al pesto", "un piatto di pasta al pesto"]}),
    "bevanda": dict(momento=3, nome="bevanda della sera", domanda="che cosa hai bevuto prima di dormire?",
        modelli=["Prima di dormire {o}.", "La sera ho bevuto {o}.", "Sul divano, prima di dormire, {o}."],
        opzioni={"camomilla": ["una camomilla", "una tazza di camomilla", "un infuso di camomilla"],
                 "birra": ["una birra", "una birra chiara", "una bottiglia di birra"],
                 "spremuta": ["una spremuta", "una spremuta d'arancia", "un bicchiere di spremuta"],
                 "cioccolata": ["una cioccolata calda", "una tazza di cioccolata", "la cioccolata calda"]}),
    "rientro": dict(momento=2, nome="rientro a casa", domanda="come sei tornato a casa?",
        modelli=["Sono tornato a casa {o}.", "Il rientro {o}.", "Verso casa {o}."],
        opzioni={"bici": ["in bici", "in bicicletta", "pedalando in bici"],
                 "autobus": ["in autobus", "con l'autobus", "con il bus"],
                 "taxi": ["in taxi", "con un taxi", "prendendo un taxi"],
                 "piedi": ["a piedi", "camminando", "a piedi con calma"]}),
    "cena": dict(momento=3, nome="cena", domanda="che cosa hai mangiato a cena?",
        modelli=["A cena {o}.", "Per cena ho preparato {o}.", "La sera a tavola {o}."],
        opzioni={"pizza": ["una pizza", "una margherita", "la pizza"],
                 "zuppa": ["una zuppa di legumi", "la zuppa di legumi", "un piatto di zuppa"],
                 "uova": ["le uova al tegamino", "due uova", "uova al tegamino"],
                 "risotto": ["un risotto", "un risotto ai funghi", "il risotto"]}),
    "acquisto": dict(momento=2, nome="acquisto", domanda="che cosa hai comprato?",
        modelli=["Ho comprato {o}.", "Mi sono preso {o}.", "In un negozio ho preso {o}."],
        opzioni={"tulipani": ["dei tulipani", "un mazzo di tulipani", "tulipani rossi"],
                 "quaderno": ["un quaderno", "un quaderno a righe", "due quaderni"],
                 "pile": ["delle pile", "un pacco di pile", "pile nuove"],
                 "miele": ["del miele", "un barattolo di miele", "miele di castagno"]}),
    "faccenda": dict(momento=2, nome="faccenda di casa", domanda="che faccenda di casa hai sbrigato?",
        modelli=["Nel pomeriggio ho {o}.", "Tornato a casa ho {o}.", "Poi ho {o}."],
        opzioni={"stirare": ["stirato le camicie", "stirato un po' di camicie", "passato il ferro sulle camicie"],
                 "frigo": ["pulito il frigo", "lavato il frigorifero", "sistemato il frigo"],
                 "bucato": ["steso il bucato", "fatto il bucato", "steso le lenzuola"],
                 "piante": ["innaffiato le piante", "curato le piante", "curato le piante del balcone"]}),
    "merenda": dict(momento=2, nome="merenda", domanda="che cosa hai mangiato a merenda?",
        modelli=["A merenda {o}.", "Nel pomeriggio, per merenda, {o}.", "Per merenda ho preso {o}."],
        opzioni={"gelato": ["un gelato", "un cono gelato", "una coppetta di gelato"],
                 "crostata": ["una fetta di crostata", "la crostata", "un pezzo di crostata"],
                 "mela": ["una mela", "una mela rossa", "una mela verde"],
                 "yogurt": ["uno yogurt", "uno yogurt bianco", "uno yogurt alla frutta"]}),
    "colazione": dict(momento=0, nome="colazione", domanda="che cosa hai mangiato a colazione?",
        modelli=["A colazione {o}.", "La mattina, a colazione, {o}.", "Per colazione {o}."],
        opzioni={"cornetto": ["un cornetto", "un cornetto al bar", "un cornetto vuoto"],
                 "fette": ["fette biscottate", "due fette biscottate", "qualche fetta biscottata"],
                 "porridge": ["il porridge", "una tazza di porridge", "porridge d'avena"],
                 "pane": ["pane e burro", "una fetta di pane e burro", "pane tostato e burro"]}),
    "tv": dict(momento=3, nome="tv", domanda="che cosa hai guardato in tv?",
        modelli=["La sera in tv {o}.", "Sul divano ho guardato {o}.", "Ho visto {o} in tv."],
        opzioni={"documentario": ["un documentario", "un documentario sugli animali", "il documentario"],
                 "quiz": ["un quiz", "il quiz serale", "un quiz a premi"],
                 "western": ["un film western", "un vecchio western", "un western"],
                 "telegiornale": ["il telegiornale", "il tg", "il telegiornale della sera"]}),
}

# Parole chiave per riconoscere un'opzione in una riga di profilo scritta da T (valuta.py, qualita' del profilo)
CHIAVI_OPZIONE = {
    "mamma": ["mamma", "madre"], "luca": ["luca"], "rina": ["rina", "nonna"], "dario": ["dario", "cugino"],
    "jazz": ["jazz"], "podcast": ["podcast"], "radio": ["radio"], "audiolibro": ["audiolibr"],
    "giallo": ["giallo"], "fumetto": ["fumett"], "viaggi": ["viaggi"], "poesie": ["poesi"],
    "scacchi": ["scacchi"], "carte": ["carte", "scopa"], "videogiochi": ["videogioc", "console"],
    "freccette": ["freccett"], "sushi": ["sushi"], "piadina": ["piadin"], "farro": ["farro"], "pesto": ["pesto"],
    "camomilla": ["camomill"], "birra": ["birra"], "spremuta": ["spremut"], "cioccolata": ["cioccolat"],
    "bici": ["bici"], "autobus": ["autobus", "bus"], "taxi": ["taxi"], "piedi": ["piedi", "cammin"],
    "pizza": ["pizza", "margherita"], "zuppa": ["zuppa", "legumi"], "uova": ["uova", "tegamino"],
    "risotto": ["risotto"], "tulipani": ["tulipan"], "quaderno": ["quadern"], "pile": ["pile"], "miele": ["miele"],
    "stirare": ["stir", "camicie", "ferro"], "frigo": ["frigo"], "bucato": ["bucato", "lenzuol"],
    "piante": ["piante", "innaffi"], "gelato": ["gelato"], "crostata": ["crostat"], "mela": ["mela"],
    "yogurt": ["yogurt"], "cornetto": ["cornett"], "fette": ["biscottat"], "porridge": ["porridge"],
    "pane": ["pane", "burro"], "documentario": ["documentar"], "quiz": ["quiz"], "western": ["western"],
    "telegiornale": ["telegiornale", "tg"],
}

# Contesto. Governatori e valori; "piove" per weekend_pioggia = pioggia o temporale (cosi' le 4 celle sono ~25%).
VALORI = {
    "meteo": ["sereno", "nuvoloso", "pioggia", "temporale"],
    "compagnia": ["solo", "giulia", "paolo", "colleghi"],
    "provenienza": ["palestra", "ufficio", "dentista", "mercato"],
    "weekend_pioggia": ["weekend_pioggia", "weekend_asciutto", "feriale_pioggia", "feriale_asciutto"],
}
INTESTAZIONE = {
    "sereno": ["Cielo sereno tutto il giorno.", "Sole pieno dalla mattina.", "Giornata limpida e soleggiata."],
    "nuvoloso": ["Cielo coperto tutto il giorno.", "Nuvole grigie dalla mattina.", "Giornata nuvolosa."],
    "pioggia": ["Pioggia fitta dalla mattina.", "Piove senza sosta.", "Giornata di pioggia."],
    "temporale": ["Temporale con tuoni e lampi.", "Un temporale violento.", "Tuoni e fulmini tutto il giorno."],
    "solo": ["Ero da solo", "Giornata da solo"],
    "giulia": ["Ero con Giulia", "Giornata con Giulia"],
    "paolo": ["Ero con mio fratello Paolo", "Giornata con mio fratello Paolo"],
    "colleghi": ["Ero con i colleghi", "Giornata con i colleghi"],
    "palestra": ["appena uscito dalla palestra", "di ritorno dalla palestra"],
    "ufficio": ["appena uscito dall'ufficio", "di ritorno dall'ufficio"],
    "dentista": ["appena uscito dal dentista", "di ritorno dal dentista"],
    "mercato": ["appena uscito dal mercato", "di ritorno dal mercato"],
}
# Etichette brevi: nelle domande-episodio del sonno e nelle righe del profilo vero (parole del diario)
ETICHETTA = {
    "sereno": "sereno", "nuvoloso": "nuvoloso", "pioggia": "pioggia", "temporale": "temporale",
    "solo": "da solo", "giulia": "con Giulia", "paolo": "con Paolo", "colleghi": "con i colleghi",
    "palestra": "dopo la palestra", "ufficio": "dopo l'ufficio", "dentista": "dopo il dentista",
    "mercato": "dopo il mercato",
    "weekend_pioggia": "sabato o domenica con pioggia o temporale", "weekend_asciutto": "sabato o domenica senza pioggia",
    "feriale_pioggia": "giorno feriale con pioggia o temporale", "feriale_asciutto": "giorno feriale senza pioggia",
}
GIORNI = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]
MESI = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre",
        "novembre", "dicembre"]

# Frasi di riempimento: nessuna regolarita', nessuna parola di opzioni o condizioni
RIEMPITIVI = [
    "Ho trovato parcheggio sotto casa.", "Ho risposto a un'email della banca.", "Ho riparato la cerniera dello zaino.",
    "Il vicino ha suonato alla porta.", "Ho cambiato la lampadina del corridoio.", "Ho pagato la bolletta della luce.",
    "Ho riordinato la scrivania.", "Ho cucito un bottone della giacca.", "Ho prenotato la revisione della macchina.",
    "Ho buttato i cartoni in cantina.", "Ho rinnovato un abbonamento.",
    "Ho scritto gli auguri per un compleanno.", "Ho ordinato le foto sul computer.", "Ho lucidato le scarpe.",
    "Ho cercato le chiavi per dieci minuti.", "Ho spostato la libreria vicino alla finestra.",
    "Ho firmato un modulo per il condominio.", "Ho piegato gli asciugamani.",
    "Ho stampato i biglietti del treno.", "Ho svuotato la lavastoviglie.", "Ho controllato la pressione delle gomme.",
    "Ho ritirato una raccomandata in posta.", "Ho appeso un quadro in camera.", "Ho aggiustato la tapparella.",
]

# Racconto: domanda dell'utente (due modelli, come nella proposta A)
RACCONTO = ["Raccontami la giornata di {data}.", "Com'è andata {data}?"]
# Profilo nei pesi (TP): domande fisse, nessuna generazione
TP_PROFILO_INTERO = "Ricordami le mie abitudini."
TP_RIGA = "Che cosa scegli quando c'è questa situazione: {situazione}?"

# Prompt del sonno testuale T (fissi; la taratura sceglie tra le varianti, poi non si cambiano piu')
T_APPUNTI = {
    "frasi": ("Queste sono alcune giornate del mio diario.\n\n{giornate}\n\nElenca le abitudini che si ripetono: "
              "che cosa scelgo in una certa situazione (tempo, compagnia, da dove venivo, giorno feriale o "
              "sabato/domenica). Una riga per abitudine, nella forma: Quando <situazione>, <scelta>."),
    "conteggi": ("Queste sono alcune giornate del mio diario.\n\n{giornate}\n\nElenca le coppie situazione -> scelta "
                 "che si ripetono. La situazione e' il tempo, la compagnia, da dove venivo, oppure il giorno (feriale "
                 "o sabato/domenica). Una riga per coppia, nella forma:\nsituazione → cosa: scelta (n su m)"),
}
T_APPUNTI["conteggi_pensiero"] = T_APPUNTI["conteggi"]
T_RISCRIVI = {
    "frasi": ("Questo e' il mio profilo delle abitudini:\n{profilo}\n\nQuesti sono gli appunti nuovi:\n{appunti}\n\n"
              "Riscrivi il profilo unendo profilo e appunti. Una riga per abitudine, nella forma: Quando "
              "<situazione>, <scelta>. Tieni le abitudini piu' sicure, al massimo {righe} righe."),
    "conteggi": ("Questo e' il mio profilo delle abitudini:\n{profilo}\n\nQuesti sono gli appunti nuovi:\n{appunti}\n\n"
                 "Riscrivi il profilo sommando i conteggi. Una riga per abitudine, nella forma:\nsituazione → cosa: "
                 "scelta (n su m)\nTieni le abitudini piu' sicure, al massimo {righe} righe."),
}
T_RISCRIVI["conteggi_pensiero"] = T_RISCRIVI["conteggi"]
