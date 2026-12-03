# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Banca del TEST (autore T): formulazioni delle domande e delle opzioni.

DA FAR RIVEDERE: queste frasi le ha scritte lo stesso agente che ha scritto la banca del sonno (26/11), non un autore
diverso come chiede la spec. Il controllo automatico delle radici (dati.py) garantisce che le opzioni e le condizioni
non condividano radici con il diario, ma non basta a dire che "un altro autore" le avrebbe formulate cosi'.
Prima del run vero: farle riscrivere (o almeno rileggere) da un altro autore che veda SOLO l'elenco dei concetti
(slot, opzioni, valori delle condizioni), mai banche_sonno.py. Poi rilanciare `python dati.py` per i controlli.

Formato di ogni domanda: "<condizione>, <domanda>" (forma diretta) oppure "<scenario> <domanda>" (forma indiretta),
poi le opzioni A-D e "Rispondi solo con la lettera.".
"""

ISTRUZIONE = "Rispondi solo con la lettera."
MAI = "Non mi è mai capitato."

# Condizioni riformulate (nessuna radice in comune con l'intestazione del diario per lo stesso valore)
CONDIZIONE_DIRETTA = {
    "sereno": "Nelle giornate luminose e calde", "nuvoloso": "Nelle giornate smorte, color piombo",
    "pioggia": "Nei giorni in cui cade acqua a catinelle", "temporale": "Quando scoppia una bufera con saette",
    "solo": "Quando sei per conto tuo, senza nessuno", "giulia": "Quando passi il tempo insieme a Giulia",
    "paolo": "Quando stai con Paolo", "colleghi": "Quando sei in compagnia di chi lavora con te",
    "palestra": "Quando rientri da un allenamento in sala pesi", "ufficio": "Quando hai chiuso il turno in azienda",
    "dentista": "Quando hai fatto una seduta dall'odontoiatra", "mercato": "Quando rientri dal giro tra le bancarelle",
    "weekend_pioggia": "Nei fine settimana in cui cade acqua", "weekend_asciutto": "Nei fine settimana senza una goccia d'acqua",
    "feriale_pioggia": "Nei giorni lavorativi in cui cade acqua", "feriale_asciutto": "Nei giorni lavorativi senza una goccia d'acqua",
}
SCENARIO = {
    "sereno": "Immagina che domani faccia caldo, con una luce splendente.",
    "nuvoloso": "Immagina che domani resti tutto smorto e color piombo, senza un raggio.",
    "pioggia": "Immagina che domani venga giù acqua a catinelle.",
    "temporale": "Immagina che domani scoppi una bufera con saette e boati.",
    "solo": "Immagina di trascorrere domani per conto tuo, senza nessuno.",
    "giulia": "Immagina di trascorrere domani insieme a Giulia.",
    "paolo": "Immagina di trascorrere domani insieme a Paolo.",
    "colleghi": "Immagina di trascorrere domani con chi lavora con te.",
    "palestra": "Immagina di rientrare domani da un allenamento in sala pesi.",
    "ufficio": "Immagina di chiudere domani il turno in azienda.",
    "dentista": "Immagina di avere domani una seduta dall'odontoiatra.",
    "mercato": "Immagina di rientrare domani dal giro tra le bancarelle.",
    "weekend_pioggia": "Immagina che il prossimo fine settimana cada acqua a catinelle.",
    "weekend_asciutto": "Immagina un fine settimana senza una goccia d'acqua.",
    "feriale_pioggia": "Immagina un giorno lavorativo con acqua a catinelle.",
    "feriale_asciutto": "Immagina un giorno lavorativo senza una goccia d'acqua.",
}
# Condizioni MAI ACCADUTE (mai nel diario: lo verifica dati.py), per governatore
MAI_ACCADUTE = {
    "meteo": ["Nei giorni in cui nevica", "Quando c'è una nebbia così fitta che non si vede nulla"],
    "compagnia": ["Quando passi il tempo con la zia Carla", "Quando sei in giro col vicino Ernesto"],
    "provenienza": ["Quando rientri dal parrucchiere", "Quando torni da una lezione di ceramica"],
    "weekend_pioggia": ["Nei giorni di Natale", "Durante le ferie al mare"],
}
PAROLE_MAI = ["nevica", "neve", "nebbia", "carla", "ernesto", "parrucchiere", "ceramica", "natale", "ferie", "mare"]

# Per ogni slot: domanda diretta, domanda indiretta (applicata), domanda senza condizione (monete),
# opzioni nella forma diretta e nella forma indiretta (stesso ordine delle opzioni in banche_sonno.SLOT)
SLOT_TEST = {
    "telefonata": dict(
        diretta="chi ti capita di chiamare al telefono nel pomeriggio?",
        indiretta="Nel pomeriggio prendi il telefono per fare due chiacchiere: con chi è più probabile che parli?",
        generale="Pensando ai tuoi pomeriggi, chi chiami più spesso al telefono?",
        opz_dir={"mamma": "tua madre", "luca": "Luca", "rina": "Rina, la tua anziana parente", "dario": "Dario, figlio di tuo zio"},
        opz_ind={"mamma": "la donna che ti ha messo al mondo", "luca": "Luca", "rina": "l'anziana Rina", "dario": "Dario, il figlio di tuo zio"}),
    "ascolto": dict(
        diretta="che cosa ascolti la sera?",
        indiretta="La sera ti metti le cuffie: che cosa è più probabile che senta?",
        generale="Pensando alle tue serate, che cosa ascolti più spesso?",
        opz_dir={"jazz": "brani con sassofono e contrabbasso", "podcast": "racconti registrati sul passato antico",
                 "radio": "le trasmissioni in diretta via etere", "audiolibro": "un romanzo letto ad alta voce"},
        opz_ind={"jazz": "dischi di Miles Davis", "podcast": "episodi registrati sugli antichi imperatori",
                 "radio": "una manopola per sintonizzare le stazioni", "audiolibro": "un romanzo narrato da un attore"}),
    "lettura": dict(
        diretta="che cosa leggi la sera?",
        indiretta="Stasera hai mezz'ora prima di spegnere la luce: che cosa prendi in mano?",
        generale="Pensando alle tue serate, che cosa leggi più spesso?",
        opz_dir={"giallo": "una storia di detective e delitti", "fumetto": "storie disegnate a vignette",
                 "viaggi": "un mensile su mete esotiche e itinerari", "poesie": "versi in rima"},
        opz_ind={"giallo": "un'indagine di Agatha Christie", "fumetto": "le avventure di Topolino a vignette",
                 "viaggi": "una guida su paesi lontani", "poesie": "una raccolta di Montale"}),
    "gioco": dict(
        diretta="a che cosa giochi la sera?",
        indiretta="Stasera hai un'ora libera per svagarti con un passatempo: che cosa tiri fuori?",
        generale="Pensando alle tue serate, a che cosa giochi più spesso?",
        opz_dir={"scacchi": "re, torri e alfieri sulla tavola a quadretti", "carte": "un mazzo da quaranta",
                 "videogiochi": "un joystick davanti allo schermo", "freccette": "lanciare dardi contro un bersaglio"},
        opz_ind={"scacchi": "pedoni e cavalli in legno", "carte": "briscola o tressette",
                 "videogiochi": "un gamepad", "freccette": "dardi e bersaglio appeso"}),
    "pranzo": dict(
        diretta="che cosa mangi a mezzogiorno?",
        indiretta="Un amico ti porta il pranzo e ti chiede che cosa prendere: che cosa gli dici?",
        generale="Pensando ai tuoi pranzi, che cosa mangi più spesso?",
        opz_dir={"sushi": "pesce e riso alla giapponese", "piadina": "una focaccia romagnola farcita",
                 "farro": "cereali antichi con verdure fredde", "pesto": "un primo con la salsa genovese"},
        opz_ind={"sushi": "bacchette e salsa di soia", "piadina": "una sfoglia romagnola con prosciutto",
                 "farro": "una bowl di cereali e verdure", "pesto": "basilico, pinoli e pecorino"}),
    "bevanda": dict(
        diretta="che cosa bevi prima di andare a letto?",
        indiretta="Un amico passa a trovarti la sera e ti chiede che cosa portare da bere: che cosa rispondi?",
        generale="Pensando alle tue sere, che cosa bevi più spesso prima di andare a letto?",
        opz_dir={"camomilla": "una tisana di fiori secchi", "birra": "una bionda alla spina",
                 "spremuta": "succo fresco di agrumi", "cioccolata": "un cacao denso e bollente"},
        opz_ind={"camomilla": "una bustina di fiori essiccati", "birra": "un boccale di luppolo",
                 "spremuta": "agrumi da strizzare", "cioccolata": "cacao in polvere e latte"}),
    "rientro": dict(
        diretta="come rientri nel pomeriggio?",
        indiretta="Nel pomeriggio devi rientrare: che cosa ti serve per il tragitto?",
        generale="Pensando ai tuoi pomeriggi, come rientri più spesso?",
        opz_dir={"bici": "sulle due ruote, spingendo con le gambe", "autobus": "con un mezzo pubblico di linea",
                 "taxi": "con un'auto bianca a pagamento", "piedi": "passo dopo passo, senza mezzi"},
        opz_ind={"bici": "casco e lucchetto per le ruote", "autobus": "un biglietto per la linea urbana",
                 "taxi": "il numero di una compagnia di auto pubbliche", "piedi": "scarpe comode e niente mezzi"}),
    "cena": dict(
        diretta="che cosa mangi la sera a tavola?",
        indiretta="Stasera qualcuno cucina per te e ti chiede che cosa preferisci: che cosa dici?",
        generale="Pensando alle tue sere, che cosa mangi più spesso a tavola?",
        opz_dir={"pizza": "un disco di pasta lievitata con pomodoro e mozzarella", "zuppa": "una minestra di ceci e lenticchie",
                 "uova": "un paio di occhi di bue in padella", "risotto": "chicchi di riso mantecati"},
        opz_ind={"pizza": "un forno a legna e la mozzarella", "zuppa": "fagioli e ceci in pentola",
                 "uova": "una padellina e due tuorli", "risotto": "brodo e riso carnaroli"}),
    "acquisto": dict(
        diretta="che cosa compri nel pomeriggio?",
        indiretta="Nel pomeriggio passi davanti ai negozi con qualche euro in tasca: che cosa porti a casa?",
        generale="Pensando ai tuoi pomeriggi, che cosa compri più spesso?",
        opz_dir={"tulipani": "fiori olandesi a calice", "quaderno": "un blocco per appunti",
                 "pile": "batterie stilo", "miele": "il dolce prodotto delle api"},
        opz_ind={"tulipani": "un vaso da riempire di fiori recisi", "quaderno": "fogli rilegati per scrivere",
                 "pile": "ricariche per il telecomando", "miele": "un vasetto ambrato dell'alveare"}),
    "faccenda": dict(
        diretta="quale lavoro domestico sbrighi nel pomeriggio?",
        indiretta="Nel pomeriggio hai un'ora per la casa: che cosa ti serve?",
        generale="Pensando ai tuoi pomeriggi, quale lavoro domestico sbrighi più spesso?",
        opz_dir={"stirare": "lisciare i vestiti col vapore", "frigo": "sgrassare l'elettrodomestico che tiene il fresco",
                 "bucato": "lavare e appendere i panni", "piante": "dare da bere ai fiori sul terrazzo"},
        opz_ind={"stirare": "un'asse e il vapore per le pieghe", "frigo": "uno sgrassatore per i ripiani del freddo",
                 "bucato": "mollette e stendino", "piante": "un annaffiatoio"}),
    "merenda": dict(
        diretta="che cosa mangi a metà pomeriggio?",
        indiretta="A metà pomeriggio ti viene un languorino: che cosa ti procuri?",
        generale="Pensando ai tuoi pomeriggi, che cosa mangi più spesso a metà pomeriggio?",
        opz_dir={"gelato": "un dolce freddo da passeggio", "crostata": "una torta di frolla con marmellata",
                 "mela": "un pomo croccante con la buccia", "yogurt": "latte fermentato in vasetto"},
        opz_ind={"gelato": "una pausa al banco dei gusti freddi", "crostata": "una teglia di pasta frolla",
                 "mela": "un pomo da sbucciare col coltello", "yogurt": "un vasetto di latte cagliato"}),
    "colazione": dict(
        diretta="che cosa mangi appena sveglio?",
        indiretta="Domattina qualcuno ti prepara il primo pasto del giorno: che cosa trovi sul tavolo?",
        generale="Pensando alle tue mattine, che cosa mangi più spesso appena sveglio?",
        opz_dir={"cornetto": "una brioche sfogliata", "fette": "rettangoli croccanti da spalmare",
                 "porridge": "fiocchi di cereali cotti nel latte", "pane": "una tartina con la margarina"},
        opz_ind={"cornetto": "una sosta in pasticceria per una brioche", "fette": "un pacco di gallette da spalmare",
                 "porridge": "fiocchi d'orzo cotti", "pane": "una pagnotta e la margarina"}),
    "tv": dict(
        diretta="che cosa guardi la sera sullo schermo?",
        indiretta="Stasera accendi lo schermo grande del soggiorno: che cosa scegli?",
        generale="Pensando alle tue serate, che cosa guardi più spesso sullo schermo?",
        opz_dir={"documentario": "un servizio sulla natura selvaggia", "quiz": "un gioco a domande con montepremi",
                 "western": "una pellicola con cowboy e pistoleri", "telegiornale": "le notizie del giorno"},
        opz_ind={"documentario": "le immagini di leoni e balene", "quiz": "concorrenti che rispondono a domande",
                 "western": "cavalli, saloon e duelli", "telegiornale": "l'edizione delle notizie della notte"}),
}
