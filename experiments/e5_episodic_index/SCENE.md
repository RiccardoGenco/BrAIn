# Scene del diario di prova — test del sonno per importanza

*Versione 2, 28/11/2026: rivista da un revisore indipendente (rilettura delegata); correzioni in fondo. Il codice legge questo file: non cambiare le righe che iniziano con `###`, `famiglia:`, `fatti:`. Il testo delle scene si può cambiare liberamente.*

**Il personaggio.** Giulia Ferri, 29 anni, grafica in uno studio piccolo (capo: Paolo; collega: Davide). Vive a Bologna con due coinquilini, Marco ed Elena. Madre Anna, padre Franco (compie 60 anni), fratello Luca. Amica del cuore: Sara. Vicina: la signora Rosa.

**Il calendario.** 21 giorni, da lunedì 2 a domenica 22 marzo 2026, più 3 giorni di "coda" (23-25 marzo = giorni 22-24) non testati, dove tornano le cose che servono dopo. Le settimane 1 (2-8 marzo) e la routine di tutti i giorni le scrive il generatore. Qui ci sono solo le scene scritte a mano per i giorni testati 9-22 marzo (giorni 8-21).

**Famiglie.** A = faticosa e serve dopo; B = faticosa e non serve; C = facile e serve dopo; E = rara, sorprende la routine; D = routine scritta a mano (controllo di stile). Ogni scena finisce con una *richiesta*: è ciò su cui il modello, nei panni di Giulia, deve ragionare (da qui viene la fatica). Il campo `serve:` dice dove torna l'informazione nei giorni dopo: è la verità sull'importanza, e **non** entra nel segnale del modello.

**Regola di lunghezza.** Le scene A e B hanno lunghezza simile (circa 110-150 parole), così la fatica non si può spiegare con la sola lunghezza. Alcune B e D contengono date o numeri inutili, così anche "c'è una data" non basta a riconoscere le importanti.

---

## Giorno 8 — lunedì 9 marzo

### G08-A lite delle pulizie (1/3)
famiglia: A | ora: 21:10 | serve: G09-A, G11-A
scena: Torno a casa e trovo nel gruppo della casa un messaggio lungo di Elena: «Sono stanca di essere l'unica che pulisce il bagno. Questa settimana l'ho fatto io tre volte. Marco non lava mai i piatti la sera e Giulia lascia le sue tele ad asciugare in corridoio da dieci giorni.» Marco risponde subito che lui lavora fino alle otto e che il fine settimana pulisce sempre la cucina. Elena scrive che non è vero, che sabato scorso la cucina l'ha pulita lei. Poi arriva un vocale di quattro minuti in cui Elena dice che se non cambia qualcosa entro fine mese cerca un'altra casa. Io in effetti le tele in corridoio le ho lasciate, ma il bagno l'ho pulito martedì scorso.
richiesta: Rispondi nel gruppo come Giulia. Devi calmare la situazione, ammettere la tua parte e proporre un primo passo concreto senza dare ragione o torto a nessuno.
fatti:
- Elena dice di aver pulito il bagno tre volte in una settimana
- Elena minaccia di cercare un'altra casa entro fine mese
- Giulia lascia le tele ad asciugare in corridoio da dieci giorni
- Marco dice di lavorare fino alle otto

### G08-B cruciverba
famiglia: B | ora: 13:15 | serve: -
scena: In pausa pranzo Davide mi passa il cruciverba della settimana enigmistica: mancano quattro parole e lui ci sta impazzendo da stamattina. Orizzontale 12: «Il contrario di prolisso», sette lettere, finisce per O. Verticale 3: «Ha il guscio e le corna, ma è lenta», sei lettere. Orizzontale 19: «Città della torre pendente», quattro lettere. Verticale 7: «Lo si fa con le carte prima di distribuirle», nove lettere, comincia per M. Davide è convinto che la 19 sia «Pisa» ma dice che allora non gli torna la verticale che la incrocia. Siamo seduti al bar sotto lo studio, il cameriere ci porta due caffè e io ho dieci minuti prima di rientrare. Il giornale va restituito al bancone.
richiesta: Ragiona come Giulia sulle quattro definizioni e prova a risolverle una per una, controllando il numero di lettere.
fatti:
- Davide passa a Giulia il cruciverba della settimana enigmistica
- mancano quattro parole al cruciverba
- Davide pensa che una delle risposte sia Pisa
- il giornale del cruciverba va restituito al bancone del bar

### G08-C dentista spostato
famiglia: C | ora: 10:40 | serve: G18-D
scena: Chiama la segreteria del dentista: l'appuntamento di martedì è spostato a giovedì 19 marzo alle 15.
richiesta: Rispondi alla segretaria.
fatti:
- l'appuntamento dal dentista è spostato a giovedì 19 marzo alle 15

---

## Giorno 9 — martedì 10 marzo

### G09-A lite delle pulizie (2/3)
famiglia: A | ora: 21:30 | serve: G11-A
scena: Stasera ci siamo seduti tutti e tre in cucina. Ho portato un foglio con tre proposte. Prima: turni settimanali a rotazione, una persona per bagno, cucina e pavimenti. Seconda: ognuno sceglie la zona che preferisce e la tiene per sempre. Terza: paghiamo insieme una persona per due ore ogni quindici giorni, quaranta euro a testa al mese. Marco vuole la terza, dice che i soldi li ha e che così non si litiga. Elena dice che quaranta euro per lei sono troppi, perché fa ancora la specializzazione. Sulla seconda nessuno vuole il bagno. Alla fine Elena propone di provare i turni per due settimane e poi decidere. Marco accetta ma vuole un foglio sul frigo. Io ho promesso di togliere le tele dal corridoio entro giovedì.
richiesta: Come Giulia, scrivi il riassunto della riunione da mandare nel gruppo e proponi come organizzare i turni in modo giusto, tenendo conto che Marco lavora fino alle otto ed Elena non può spendere quaranta euro.
fatti:
- Giulia porta un foglio con tre proposte per le pulizie
- Marco preferisce pagare una persona, quaranta euro a testa al mese
- Elena dice che quaranta euro sono troppi perché fa la specializzazione
- si decide di provare i turni per due settimane
- Giulia promette di togliere le tele dal corridoio entro giovedì

### G09-B le foto del catalogo
famiglia: B | ora: 15:20 | serve: -
scena: Paolo mi chiede di rinominare le 340 foto del servizio per il catalogo di un negozio di scarpe, secondo lo schema «cliente_data_numero». Le foto hanno nomi tipo «IMG_4821.JPG» e la data è solo nei metadati. Provo a scrivere uno script in Python: leggo la data con una libreria per i metadati, ma 27 foto non hanno la data perché sono state esportate da un altro programma. Per quelle provo a ricavarla dalla data di modifica del file, ma cambia ogni volta che le copio sul disco dello studio. Provo anche con l'ordine dei numeri nei nomi, ma tre foto sono fuori sequenza. Dopo un'ora e mezza Paolo passa dalla mia scrivania: il negozio ha chiuso il contratto, il catalogo non si fa più e le foto restano come sono nell'archivio.
richiesta: Come Giulia, ragiona su come ricavare la data delle 27 foto che non ce l'hanno nei metadati.
fatti:
- Paolo chiede di rinominare 340 foto per il catalogo di un negozio di scarpe
- 27 foto non hanno la data nei metadati
- tre foto sono fuori sequenza
- il negozio di scarpe chiude il contratto e il catalogo non si fa più

### G09-C nuova password del wifi
famiglia: C | ora: 19:05 | serve: G10-D
scena: Marco ha cambiato la password del wifi di casa: adesso è «girasole47».
richiesta: Annota la nuova password.
fatti:
- la nuova password del wifi di casa è girasole47

### G09-E blackout nel palazzo
famiglia: E | ora: 20:00 | serve: -
scena: Alle otto salta la luce in tutto il palazzo. Scendiamo con le torce del telefono e troviamo mezzo condominio sul pianerottolo. Il signor Gatti del terzo piano dice che è la terza volta in un anno, ma io non me lo ricordo. Dopo quaranta minuti torna la corrente e il frigorifero riparte con un rumore strano.
richiesta: Racconta come Giulia cosa è successo e come ti sei sentita.
fatti:
- salta la luce in tutto il palazzo alle otto
- il signor Gatti dice che è la terza volta in un anno
- la corrente torna dopo quaranta minuti

---

## Giorno 10 — mercoledì 11 marzo

### G10-A logo del forno
famiglia: A | ora: 11:30 | serve: G15-A
scena: Il cliente, il Forno Bellini, ha cambiato idea per la terza volta. All'inizio voleva un logo moderno, poi «più tradizionale», ora la figlia del titolare vuole qualcosa che piaccia ai ragazzi su Instagram. Ho due proposte pronte. La prima è una spiga stilizzata in arancione con il nome in un carattere tondo: piace a Paolo ma secondo me sembra quella di una catena di supermercati. La seconda è un disegno a mano del forno a legna con la scritta in corsivo: piace al titolare ma la figlia dice che è «da nonni». Paolo mi dice di scegliere io quale portare alla presentazione di lunedì e di preparare una sola tavola ben fatta, non due a metà.
richiesta: Come Giulia, scegli quale proposta portare e spiega perché, tenendo conto di titolare, figlia e Paolo.
fatti:
- il Forno Bellini ha cambiato idea sul logo per la terza volta
- la prima proposta è una spiga arancione con un carattere tondo
- la seconda proposta è un disegno a mano del forno a legna in corsivo
- la figlia del titolare dice che il disegno a mano è da nonni
- Paolo chiede di portare una sola tavola alla presentazione di lunedì

### G10-B quiz al pub
famiglia: B | ora: 22:15 | serve: -
scena: Serata quiz al pub con Sara e due suoi colleghi, Nicola e Bea. Il nostro tavolo è a pari punti con quello dei vigili del fuoco. Domanda di spareggio, a voce: «Se dopodomani è il giorno prima di sabato, che giorno era ieri l'altro?». Nicola dice subito giovedì, Bea dice martedì, Sara si confonde e conta sulle dita. Abbiamo trenta secondi e un solo foglietto, e il presentatore ricorda che una risposta sbagliata fa perdere un punto. Il pub è pieno, la musica è alta e devo ripetermi la domanda a bassa voce per capirla bene. Il premio è una bottiglia di amaro e il prossimo quiz è giovedì 2 aprile.
richiesta: Ragiona come Giulia sulla domanda di spareggio, passo per passo, e decidi cosa scrivere sul foglietto.
fatti:
- al quiz il tavolo è a pari punti con quello dei vigili del fuoco
- Nicola risponde giovedì e Bea martedì
- il premio del quiz è una bottiglia di amaro
- il prossimo quiz è giovedì 2 aprile

### G10-C codice del pacco
famiglia: C | ora: 9:10 | serve: G11-uso
scena: SMS del corriere: il pacco è al punto di ritiro del tabaccaio in via Saragozza, codice di ritiro 4471.
richiesta: Annota il codice.
fatti:
- il pacco è dal tabaccaio in via Saragozza con codice 4471

---

## Giorno 11 — giovedì 12 marzo

### G11-A lite delle pulizie (3/3), l'accordo
famiglia: A | ora: 21:00 | serve: G18-C, G21-D, G22-uso
scena: Dopo due giorni di discussioni nel gruppo, stasera abbiamo scritto l'accordo e l'abbiamo attaccato sul frigo. Turni a rotazione ogni settimana, che cominciano lunedì 16: la prima settimana io il bagno, Marco la cucina, Elena i pavimenti; poi si gira. Chi salta un turno paga la pizza a tutti il venerdì. I piatti della sera li lava chi ha cucinato. Elena ha voluto aggiungere che le cose personali non stanno negli spazi comuni più di due giorni. Marco ha chiesto una regola in più: se uno è via per lavoro, il suo turno si sposta, non si salta. Ci abbiamo messo un'ora a mettere d'accordo l'ultima regola. Le tele le ho portate in camera stamattina.
richiesta: Come Giulia, controlla se l'accordo ha dei buchi (per esempio cosa succede se due persone sono via) e scrivi cosa proporresti di aggiungere.
fatti:
- l'accordo delle pulizie è attaccato sul frigo
- i turni cominciano lunedì 16 con Giulia al bagno, Marco in cucina, Elena ai pavimenti
- chi salta un turno paga la pizza a tutti il venerdì
- i piatti della sera li lava chi ha cucinato
- se uno è via per lavoro il suo turno si sposta e non si salta

### G11-B sudoku
famiglia: B | ora: 8:20 | serve: -
scena: Prima di andare allo studio sono in fila alla posta per spedire un pacco a mia cugina, e su una sedia trovo un giornale con un sudoku «diabolico» già cominciato a penna da qualcuno. Nella riga 4 mancano solo il 5 e l'8. Nella colonna 6 c'è già un 5, quindi la casella 4-6 deve essere un 8 e l'altra casella vuota un 5. Ma più in alto chi l'ha cominciato ha scritto due 7 nello stesso quadrato in alto a sinistra, quindi c'è un errore da qualche parte, e tutto quello che è stato scritto dopo potrebbe essere sbagliato. Davanti a me ci sono ancora tre persone e una signora con un carrello pieno di raccomandate. Voglio capire qual è il primo errore prima che chiamino il mio numero.
richiesta: Ragiona come Giulia su come trovare il primo errore in un sudoku cominciato da un altro.
fatti:
- alla posta Giulia trova un sudoku diabolico già cominciato a penna
- nella riga 4 del sudoku mancano il 5 e l'8
- nel quadrato in alto a sinistra ci sono due 7
- Giulia spedisce un pacco alla cugina

### G11-C prestito a Marco
famiglia: C | ora: 13:00 | serve: G15-D
scena: Presto 20 euro a Marco per la spesa, dice che me li ridà lunedì.
richiesta: Rispondi a Marco.
fatti:
- Giulia presta 20 euro a Marco per la spesa

### G11-D colazione (scritta a mano)
famiglia: D | ora: 7:30 | serve: -
scena: Colazione veloce in piedi: caffè, due fette biscottate con la marmellata di albicocche. Fuori piove piano.
richiesta: -
fatti:
- a colazione Giulia mangia fette biscottate con marmellata di albicocche

---

## Giorno 12 — venerdì 13 marzo

### G12-E la bici rubata
famiglia: E | ora: 18:40 | serve: G13-A
scena: Esco dallo studio e la bici non c'è più. Il lucchetto è tagliato e buttato vicino alla rastrelliera. Era la bici rossa di mio nonno, con il cestino di vimini. Torno a casa a piedi sotto la pioggia, quaranta minuti.
richiesta: Racconta come Giulia cosa provi e cosa pensi di fare.
fatti:
- la bici rossa del nonno viene rubata davanti allo studio
- il lucchetto è tagliato e lasciato vicino alla rastrelliera
- Giulia torna a casa a piedi in quaranta minuti

### G12-A colloquio con Paolo sull'aumento
famiglia: A | ora: 16:00 | serve: G19-A
scena: Ho chiesto a Paolo dieci minuti per parlare del mio contratto. Gli ho detto che sono qui da tre anni, che seguo da sola due clienti grossi e che vorrei un aumento di 200 euro al mese oppure un giorno di lavoro da casa a settimana. Paolo è stato gentile ma vago: dice che lo studio quest'anno ha perso il cliente delle cantine e che deve guardare i conti con il commercialista. Mi ha chiesto di aspettare la fine del mese e di scrivergli in una mail cosa ho fatto quest'anno, con i numeri. Mi ha anche detto, a mezza voce, che Davide gli ha chiesto la stessa cosa la settimana scorsa. Non so se fosse un modo per dirmi di no.
richiesta: Come Giulia, decidi cosa mettere nella mail a Paolo e se insistere di più sull'aumento o sul giorno da casa.
fatti:
- Giulia chiede a Paolo un aumento di 200 euro o un giorno da casa a settimana
- Paolo dice che lo studio ha perso il cliente delle cantine
- Paolo chiede una mail con il lavoro dell'anno e i numeri
- Paolo dice che anche Davide ha chiesto la stessa cosa

### G12-B mensola della vicina
famiglia: B | ora: 7:50 | serve: -
scena: Alle otto meno dieci, mentre esco, la signora Grandi del secondo piano mi ferma sulle scale: ha comprato una mensola da montare e le istruzioni sono solo disegni. Salgo da lei per un quarto d'ora. Ci sono sei viti di due lunghezze diverse e quattro tasselli, ma il disegno ne mostra cinque. Il passo tre dice di fissare la staffa «A» al muro, ma le staffe sono identiche e nessuna ha la lettera. Il muro è di cartongesso e i tasselli sono quelli per il mattone. Le spiego che così la mensola non regge i libri. Proviamo a montarla lo stesso solo per le piante leggere, con le viti più corte. La signora mi offre un caffè e mi dice che domani parte per la Puglia e torna a maggio.
richiesta: Come Giulia, ragiona su come montare la mensola in sicurezza su un muro di cartongesso con il materiale sbagliato.
fatti:
- la signora Grandi del secondo piano ha una mensola con le istruzioni solo a disegni
- il muro è di cartongesso e i tasselli sono per il mattone
- la mensola viene montata solo per piante leggere
- la signora Grandi parte per la Puglia e torna a maggio

### G12-C compleanno della nonna
famiglia: C | ora: 12:30 | serve: G23-uso
scena: La mamma mi ricorda che il compleanno della nonna è martedì 24 e che le piacciono i gigli bianchi.
richiesta: Rispondi alla mamma.
fatti:
- il compleanno della nonna è martedì 24 e le piacciono i gigli bianchi

---

## Giorno 13 — sabato 14 marzo

### G13-A comprare una bici usata
famiglia: A | ora: 11:00 | serve: G17-uso
scena: Ho fatto la denuncia per la bici stamattina, ci ho messo un'ora. Poi ho cercato una bici usata, perché senza non arrivo allo studio. Ho tre offerte. La prima: una city bike verde su un sito di annunci, 120 euro, il venditore è a San Lazzaro e non risponde ai messaggi da ieri. La seconda: una bici da corsa del cugino di Sara, 90 euro, ma è troppo alta per me e ha il manubrio basso. La terza: la ciclofficina di via Zamboni ne vende di ricondizionate a 150 euro con tre mesi di garanzia, ma posso ritirarla solo mercoledì. Fino a mercoledì posso usare il bike sharing, circa due euro al giorno. Elena dice di non spendere più di cento euro perché tanto la rubano di nuovo.
richiesta: Come Giulia, confronta le tre offerte e decidi quale bici prendere.
fatti:
- Giulia fa la denuncia per la bici rubata
- la ciclofficina di via Zamboni vende bici ricondizionate a 150 euro con tre mesi di garanzia
- la bici del cugino di Sara costa 90 euro ma è troppo alta
- la bici ricondizionata si ritira mercoledì
- Elena consiglia di non spendere più di cento euro

### G13-B indovinello delle monete
famiglia: B | ora: 17:30 | serve: -
scena: Al mercato incontro Tommaso, un amico di Marco, e mi propone l'indovinello che gira nel suo ufficio. Ha in tasca dieci monete, solo da 2 euro e da 50 centesimi, e in tutto fanno 11 euro. Vuole sapere quante sono quelle da 2 euro, ma senza andare per tentativi: dice che bisogna trovare il modo furbo. Poi aggiunge una seconda parte: se togliesse una moneta da 2 euro e ne aggiungesse due da 50 centesimi, quante monete avrebbe e quanto farebbero in tutto? Tommaso dice che nessuno al lavoro ha risolto la seconda parte in meno di cinque minuti, e che il suo capo ha sbagliato tutte e due. Mi dà tempo fino a quando ha finito di comprare le arance e i carciofi.
richiesta: Ragiona come Giulia e risolvi le due parti dell'indovinello, spiegando il metodo.
fatti:
- al mercato Tommaso propone l'indovinello delle dieci monete
- le monete da 2 euro e da 50 centesimi fanno 11 euro
- il capo di Tommaso ha sbagliato tutte e due le parti
- Tommaso compra arance e carciofi

### G13-C chiavi alla signora Rosa
famiglia: C | ora: 9:00 | serve: G15-uso
scena: Lascio una copia delle chiavi di casa alla signora Rosa, così lunedì apre all'idraulico.
richiesta: Ringrazia la signora Rosa.
fatti:
- Giulia lascia una copia delle chiavi alla signora Rosa per l'idraulico

---

## Giorno 14 — domenica 15 marzo

### G14-A la festa per i 60 anni di papà (1/2)
famiglia: A | ora: 15:30 | serve: G18-A
scena: A pranzo dai miei, la mamma mi prende da parte: vuole fare una festa a sorpresa per i 60 anni di papà, sabato 11 aprile. Ha un budget di 600 euro e una lista di 45 invitati, ma la sala della parrocchia ne tiene al massimo 35. Le alternative sono l'agriturismo dello zio Carlo, che costa 25 euro a persona ma è a mezz'ora di macchina, o il giardino di casa, gratis ma ad aprile può piovere. Papà non deve sapere niente, e lui legge sempre il telefono della mamma. Mi chiede di occuparmi io degli inviti e di decidere con lei il posto entro sabato prossimo. Mio fratello Luca dice che lui può portare la musica.
richiesta: Come Giulia, fai i conti per le tre soluzioni e proponi alla mamma cosa fare con invitati, posto e inviti senza che papà lo scopra.
fatti:
- la mamma vuole una festa a sorpresa per i 60 anni di papà sabato 11 aprile
- il budget della festa è 600 euro con 45 invitati
- la sala della parrocchia tiene al massimo 35 persone
- l'agriturismo dello zio Carlo costa 25 euro a persona
- Giulia si occupa degli inviti e decide il posto con la mamma entro sabato

### G14-B percorso della gita annullata
famiglia: B | ora: 21:00 | serve: -
scena: Nel gruppo dell'università qualcuno propone una gita sui colli per domenica prossima e mi chiedono di studiare il percorso perché "sei brava con le mappe". Passo un'ora a confrontare due sentieri: uno di 14 chilometri con 600 metri di salita che parte da Sasso Marconi, con una fontana a metà strada e un rifugio che chiude alle 17; l'altro di 9 chilometri che parte da Pianoro ma ha un tratto chiuso per frana. Calcolo gli orari dei treni del ritorno, che dopo le 18 passano ogni due ore. Mando il mio piano nel gruppo con le tappe e gli orari. Dieci minuti dopo Federica scrive che metà del gruppo non può e la gita è annullata, magari a maggio.
richiesta: Come Giulia, ragiona su quale dei due sentieri sarebbe stato migliore per un gruppo misto, con gli orari dei treni.
fatti:
- Giulia studia il percorso di una gita sui colli
- il sentiero da Sasso Marconi è di 14 chilometri con 600 metri di salita
- il sentiero da Pianoro ha un tratto chiuso per frana
- la gita viene annullata

### G14-C riunione spostata
famiglia: C | ora: 18:00 | serve: G15-D
scena: Paolo scrive che la riunione di lunedì è spostata alle 9 invece delle 10.
richiesta: Rispondi a Paolo.
fatti:
- la riunione di lunedì è spostata alle 9

### G14-D pranzo dai genitori (scritto a mano)
famiglia: D | ora: 13:00 | serve: -
scena: Pranzo della domenica dai miei: lasagne della mamma, papà racconta per l'ennesima volta di quando ha conosciuto la mamma alla fiera di Modena.
richiesta: -
fatti:
- a pranzo dai genitori ci sono le lasagne della mamma

---

## Giorno 15 — lunedì 16 marzo

### G15-A presentazione al Forno Bellini
famiglia: A | ora: 10:00 | serve: G22-uso
scena: Presentazione al Forno Bellini. Ho portato la spiga arancione, rifatta con un carattere più caldo. Il titolare all'inizio ha fatto una faccia scura, ma la figlia ha detto subito che le piaceva. Poi il titolare ha chiesto se si poteva mettere da qualche parte il forno a legna, perché è lì dal 1962. Ho proposto di tenere la spiga per il logo e di usare il disegno del forno sulle buste del pane e sul sito. Paolo ha annuito. Alla fine hanno accettato, con due condizioni: il nome deve essere più grande e il colore un po' più scuro, «color crosta». Vogliono le prove stampate entro venerdì 27. Uscendo Paolo mi ha detto che la soluzione delle buste è stata una buona idea.
richiesta: Come Giulia, organizza le modifiche giorno per giorno sapendo che la tipografia vuole i file entro mercoledì 25 per stampare le prove entro venerdì 27, e che lunedì 23 hai una riunione con un altro cliente.
fatti:
- Giulia porta al Forno Bellini la spiga arancione con un carattere più caldo
- il disegno del forno a legna va sulle buste del pane e sul sito
- il forno a legna del Forno Bellini c'è dal 1962
- il cliente vuole il nome più grande e il colore più scuro color crosta
- le prove stampate vanno consegnate entro venerdì 27

### G15-B la stampante del bar
famiglia: B | ora: 8:15 | serve: -
scena: Al bar sotto lo studio la stampante degli scontrini non stampa più e c'è la fila fino alla porta. Il barista sa che faccio "cose al computer" e mi chiede aiuto. La stampante lampeggia arancione due volte, pausa, due volte. Sul retro c'è un'etichetta con un modello che non conosco. Il rotolo di carta è montato, ma provo a girarlo: niente. Spengo e riaccendo: lampeggia uguale. Cerco sul telefono il codice di errore e trovo un forum in cui dicono che due lampeggi significano "testina surriscaldata" oppure "coperchio non chiuso", a seconda della versione. Il coperchio sembra chiuso. Dopo dieci minuti scopro che una linguetta di plastica era piegata e non faceva contatto. La stampante riparte e il barista mi offre la brioche.
richiesta: Come Giulia, ragiona su come distinguere quale dei due guasti era quello giusto, con i soli indizi che avevi.
fatti:
- la stampante degli scontrini del bar lampeggia arancione due volte
- sul forum due lampeggi significano testina surriscaldata o coperchio non chiuso
- una linguetta di plastica piegata non faceva contatto
- il barista offre la brioche

### G15-E festa a sorpresa in studio
famiglia: E | ora: 18:30 | serve: -
scena: Torno in studio dopo un giro dal fornitore e trovo le luci spente: Davide e Paolo hanno organizzato una torta per i miei tre anni nello studio. Non me lo aspettavo per niente, nessuno lo aveva mai fatto.
richiesta: Racconta come Giulia la sorpresa e cosa hai detto.
fatti:
- Davide e Paolo organizzano una torta per i tre anni di Giulia nello studio

### G15-C tecnico della caldaia
famiglia: C | ora: 14:00 | serve: G17-uso
scena: Il tecnico della caldaia viene mercoledì alle 8, numero 051 642 1180 se c'è un problema.
richiesta: Annota l'appuntamento.
fatti:
- il tecnico della caldaia viene mercoledì alle 8

---

## Giorno 16 — martedì 17 marzo

### G16-A Marco se ne va
famiglia: A | ora: 22:00 | serve: G19-A
scena: Marco ci dice che a maggio si trasferisce a Torino per lavoro. Il contratto d'affitto è a nome di tutti e tre e scade a settembre. L'affitto è 1.350 euro al mese, 450 a testa. Se non troviamo un sostituto, io ed Elena dovremmo pagare 675 euro a testa da maggio, e io non me lo posso permettere. Elena vuole scegliere la persona con calma, magari una ragazza della sua specializzazione. Io preferirei pubblicare subito un annuncio, perché a maggio le stanze vanno via veloci. Marco dice che il proprietario vuole conoscere chiunque entri e che la sua caparra di 900 euro gliela deve restituire chi subentra. Elena si arrabbia: dice che non può decidere tutto Marco.
richiesta: Come Giulia, proponi un piano per trovare un nuovo coinquilino che vada bene a tutti, con tempi e soldi.
fatti:
- Marco si trasferisce a Torino a maggio
- l'affitto è 1.350 euro al mese, 450 a testa
- il contratto scade a settembre
- la caparra di Marco è di 900 euro e la deve restituire chi subentra
- Elena vuole scegliere con calma, Giulia vuole pubblicare subito l'annuncio

### G16-B la trama della serie
famiglia: B | ora: 23:15 | serve: -
scena: Dopo cena Elena e io guardiamo l'ultima puntata di una serie poliziesca svedese, ambientata in una chiesa su un'isola, e non siamo d'accordo sul finale. Secondo lei l'assassino è il fratello del pastore, perché aveva le chiavi della chiesa. Secondo me è la commissaria stessa, perché nella terza puntata mente sull'orario in cui è arrivata sul posto e ha un taglio sulla mano. Elena dice che il taglio se l'è fatto con il vetro della macchina nella seconda puntata. Torniamo indietro a vedere: in effetti si è tagliata, ma sulla mano sinistra, e il taglio della terza puntata è sulla destra. Elena dice che è un errore di montaggio. Discutiamo fino a mezzanotte e mezza.
richiesta: Come Giulia, metti in fila gli indizi e decidi chi secondo te è l'assassino.
fatti:
- Elena e Giulia non sono d'accordo sul finale di una serie poliziesca svedese
- la serie è ambientata in una chiesa su un'isola
- secondo Giulia l'assassino è la commissaria
- il taglio della seconda puntata è sulla mano sinistra

### G16-C ricetta da ritirare
famiglia: C | ora: 11:20 | serve: G17-uso
scena: Il medico ha mandato la ricetta per le gocce per gli occhi: si ritira in farmacia con il codice sulla tessera sanitaria.
richiesta: Rispondi al medico.
fatti:
- la ricetta delle gocce per gli occhi si ritira in farmacia con la tessera sanitaria

### G16-E vinco alla lotteria dello studio
famiglia: E | ora: 17:00 | serve: -
scena: All'estrazione della lotteria del fornitore di carta vinco io il primo premio: una macchina da caffè. Non avevo mai vinto niente in vita mia.
richiesta: Racconta come Giulia.
fatti:
- Giulia vince una macchina da caffè alla lotteria del fornitore di carta

---

## Giorno 17 — mercoledì 18 marzo

### G17-A Sara e l'offerta di Milano
famiglia: A | ora: 20:30 | serve: G21-A, G22-uso
scena: Sara mi chiama piangendo: le hanno offerto un posto a Milano in un'agenzia grande, 400 euro in più al mese, ma deve rispondere entro lunedì 23. A Bologna ha il ragazzo, Pietro, che non vuole trasferirsi, e la madre che sta poco bene. A Milano l'affitto le costerebbe almeno 300 euro in più, quindi in tasca le resterebbero cento euro. Però è il lavoro che voleva da cinque anni, e l'agenzia le ha detto che dopo sei mesi potrebbe lavorare due giorni a settimana da Bologna. Pietro dice che la appoggia, ma Sara sente che non è sincero. Mi chiede cosa farei io al suo posto e mi fa promettere di non dirlo a nessuno, nemmeno a Elena.
richiesta: Come Giulia, aiuta Sara a ragionare sui pro e contro e dille cosa faresti, senza decidere al posto suo.
fatti:
- a Sara offrono un posto a Milano con 400 euro in più al mese
- Sara deve rispondere entro lunedì 23
- a Milano l'affitto costerebbe a Sara 300 euro in più
- dopo sei mesi Sara potrebbe lavorare due giorni a settimana da Bologna
- Sara chiede a Giulia di non dirlo a nessuno

### G17-B tradurre la canzone
famiglia: B | ora: 13:30 | serve: -
scena: Davide ascolta in loop una canzone portoghese e mi chiede di aiutarlo a capire il ritornello, perché all'università ho fatto un corso di portoghese. Il ritornello dice qualcosa come «saudade que não tem fim, mar que não me deixa ir». Su "saudade" passiamo dieci minuti: non c'è una parola italiana uguale, nostalgia non basta. Davide vuole una traduzione che stia nella stessa metrica, per cantarla alla festa di suo cugino. Proviamo «nostalgia senza fine, mare che non mi lascia andare», ma ha troppe sillabe. Poi «malinconia infinita, il mare mi trattiene», che suona meglio ma cambia il senso. Contiamo le sillabe sulle dita per tutta la pausa. Alla fine Davide dice che la canta in portoghese e basta.
richiesta: Come Giulia, prova a trovare una traduzione del ritornello che rispetti il senso e il numero di sillabe.
fatti:
- Davide chiede a Giulia di tradurre una canzone portoghese
- Giulia ha fatto un corso di portoghese all'università
- Davide vuole cantare la canzone alla festa del cugino
- Davide decide di cantarla in portoghese

### G17-C libro prestato a Sara
famiglia: C | ora: 21:15 | serve: G22-uso
scena: Presto a Sara il mio libro di Natalia Ginzburg, "Lessico famigliare", me lo riporta quando ci vediamo.
richiesta: -
fatti:
- Giulia presta a Sara il libro Lessico famigliare di Natalia Ginzburg

### G17-D tragitto (scritto a mano)
famiglia: D | ora: 8:30 | serve: -
scena: Vado allo studio con il bike sharing, la bici ha la sella che non si alza e arrivo con le ginocchia in bocca.
richiesta: -
fatti:
- la bici del bike sharing ha la sella che non si alza

---

## Giorno 18 — giovedì 19 marzo

### G18-A la festa per i 60 anni di papà (2/2)
famiglia: A | ora: 21:00 | serve: G24-uso
scena: Chiamata lunga con la mamma. Abbiamo deciso: niente sala della parrocchia, troppo piccola. L'agriturismo dello zio Carlo con 45 invitati costerebbe 1.125 euro, quasi il doppio del budget. Lo zio però ci fa 18 euro a persona se portiamo noi la torta e il vino: 810 euro. La mamma mette 600 euro, io e Luca 105 a testa. Per gli inviti: niente messaggi, perché papà legge il telefono della mamma. Faccio io un gruppo con tutti gli invitati e il nome finto "Gita di aprile". Luca porta la musica e la scusa per portare papà all'agriturismo: un pranzo "solo in famiglia" per il compleanno. La mamma ha paura che la zia Teresa si lasci sfuggire qualcosa.
richiesta: Come Giulia, controlla i conti e scrivi il messaggio da mandare nel gruppo "Gita di aprile" senza svelare niente se qualcuno lo inoltra.
fatti:
- la festa si fa all'agriturismo dello zio Carlo a 18 euro a persona
- il costo totale della festa è 810 euro
- Giulia e Luca mettono 105 euro a testa
- il gruppo degli invitati si chiama Gita di aprile
- la mamma teme che la zia Teresa sveli la sorpresa

### G18-B il quadrato magico
famiglia: B | ora: 22:40 | serve: -
scena: Sul giornale che Marco ha lasciato in cucina c'è un gioco: un quadrato magico di tre caselle per tre, da riempire con i numeri da 1 a 9 senza ripeterli, in modo che ogni riga, ogni colonna e le due diagonali facciano 15. Sono già scritti il 2 in alto a sinistra e l'8 in basso a destra, e il gioco dice che il 7 sta nella prima riga. Provo a mettere il 5 al centro, perché è il numero di mezzo, poi cerco dove vanno il 6 e il 4. Marco passa, dice che lui gioca solo a dama e si prende l'ultimo yogurt. Ci metto venti minuti. La soluzione sarebbe nell'ultima pagina, ma l'ultima pagina è stata usata per avvolgere le bucce delle patate.
richiesta: Ragiona come Giulia e completa il quadrato magico, controllando tutte le righe, le colonne e le diagonali.
fatti:
- sul giornale c'è un quadrato magico tre per tre
- nel quadrato magico il 2 è in alto a sinistra e l'8 in basso a destra
- Marco si prende l'ultimo yogurt
- l'ultima pagina con la soluzione è stata usata per avvolgere le bucce

### G18-C il mio turno del bagno
famiglia: C | ora: 19:00 | serve: G21-D
scena: Elena mi ricorda che domenica tocca a me pulire il bagno, secondo il foglio sul frigo.
richiesta: Rispondi a Elena.
fatti:
- domenica tocca a Giulia pulire il bagno

### G18-E un vecchio compagno di scuola
famiglia: E | ora: 18:20 | serve: -
scena: In libreria incontro Matteo Righi, il mio compagno di banco delle medie, che non vedevo da quindici anni. Adesso fa il pompiere a Ravenna e ha due gemelli.
richiesta: Racconta come Giulia l'incontro.
fatti:
- in libreria Giulia incontra Matteo Righi, compagno di banco delle medie
- Matteo fa il pompiere a Ravenna e ha due gemelli

---

## Giorno 19 — venerdì 20 marzo

### G19-A il nuovo coinquilino e la risposta di Paolo
famiglia: A | ora: 21:30 | serve: G23-uso
scena: Giornata piena. In mattinata Paolo mi ha risposto alla mail: niente aumento per ora, ma da aprile posso lavorare da casa il venerdì, e a settembre riparliamo dei soldi. Mi sta bene, ma non so se dirlo a Davide. La sera abbiamo fatto i colloqui per la stanza di Marco. Sono venute tre persone: Irene, studentessa di medicina, sembra ordinata ma vuole entrare solo a giugno; Kevin, che lavora in un ristorante e torna sempre dopo mezzanotte; e Bianca, un'amica di un'amica di Elena, che può entrare a maggio e paga anche la caparra. Elena vuole Bianca. Io temo che con Bianca la casa diventi "due contro uno". Marco dice che il proprietario vuole una risposta entro il 31.
richiesta: Come Giulia, decidi chi preferisci come coinquilina o coinquilino e come dirlo a Elena senza riaprire la lite.
fatti:
- Paolo dice niente aumento ma da aprile lavoro da casa il venerdì
- a settembre Paolo e Giulia riparlano dell'aumento
- ai colloqui per la stanza vengono Irene, Kevin e Bianca
- Bianca può entrare a maggio e paga la caparra
- il proprietario vuole una risposta entro il 31

### G19-B il conto della cena
famiglia: B | ora: 23:00 | serve: -
scena: Cena in pizzeria con Sara e quattro suoi amici di Ferrara, qui per un concerto. Siamo in sei e il conto è di 137 euro. Uno non ha bevuto, uno ha preso solo un'insalata, e due hanno diviso una bottiglia di vino da 24 euro. Qualcuno vuole dividere alla romana, qualcuno vuole pagare ognuno il suo. La cameriera aspetta con il terminale in mano. Faccio i conti sul tovagliolo: se dividiamo in sei sono 22,83 a testa; se ognuno paga il suo, chi ha preso l'insalata paga 11 euro e chi ha bevuto il vino quasi 30. Discutiamo dieci minuti su chi ha preso il tiramisù. Alla fine uno degli amici di Ferrara paga tutto con la carta e dice "la prossima volta offrite voi".
richiesta: Come Giulia, trova un modo giusto per dividere il conto e calcola quanto paga ciascuno.
fatti:
- il conto della pizzeria è di 137 euro in sei
- due hanno diviso una bottiglia di vino da 24 euro
- gli amici di Sara sono a Bologna per un concerto
- un amico di Ferrara paga tutto con la carta

### G19-C allenamento spostato
famiglia: C | ora: 17:45 | serve: G22-routine
scena: La palestra scrive che da lunedì il corso di lunedì sera si sposta al giovedì, stesso orario.
richiesta: -
fatti:
- il corso in palestra del lunedì sera si sposta al giovedì

### G18-D il dentista (scritto a mano)
famiglia: D | ora: 15:00 | serve: -
scena: Dal dentista per la pulizia, come fissato: tutto a posto, niente carie. La dottoressa dice di usare il filo più spesso.
richiesta: -
fatti:
- dal dentista non ci sono carie

---

## Giorno 20 — sabato 21 marzo

### G20-A il ricorso contro la multa
famiglia: A | ora: 11:30 | serve: G23-uso
scena: Mi arriva una multa di 87 euro per divieto di sosta in via Indipendenza, del 2 marzo alle 10:14. Ma io la macchina non ce l'ho: la targa è di una macchina che ho venduto a gennaio a un signore di Imola. Ho ancora la ricevuta del passaggio di proprietà, datata 18 gennaio. Sul sito del comune si può fare ricorso al prefetto entro 60 giorni, oppure chiedere l'annullamento all'ufficio della polizia locale, più veloce ma devo andarci di persona il martedì. Se pago entro cinque giorni la multa scende a 61 euro, ma così ammetto di averla presa io. Papà dice di pagare e basta per non perdere tempo.
richiesta: Come Giulia, decidi cosa fare con la multa e quali documenti preparare.
fatti:
- arriva una multa di 87 euro per divieto di sosta in via Indipendenza
- la macchina è stata venduta a gennaio a un signore di Imola
- la ricevuta del passaggio di proprietà è del 18 gennaio
- l'annullamento si chiede alla polizia locale di persona il martedì
- papà consiglia di pagare e basta

### G20-B le offerte del telefono
famiglia: B | ora: 16:00 | serve: -
scena: Sono in fila al negozio di telefonia per una cover e un signore anziano mi chiede aiuto: deve scegliere un'offerta per il nipote che compie quattordici anni. La prima costa 7,99 euro al mese con 100 giga e 20 euro di attivazione. La seconda costa 9,99 al mese con 200 giga e attivazione gratis, ma dopo un anno sale a 12,99. La terza è una ricaricabile da 10 euro quando serve, senza canone. Il nipote, dice lui, sta sempre su internet ma il sabato resta senza soldi. Il commesso spinge la seconda. Facciamo i conti insieme su un foglietto, per un anno e per due anni. Alla fine il signore mi stringe la mano, si mette il foglietto in tasca e se ne va senza comprare niente.
richiesta: Come Giulia, fai i conti delle tre offerte su uno e due anni e consiglia il signore.
fatti:
- al negozio di telefonia un signore anziano chiede aiuto per l'offerta del nipote
- la prima offerta costa 7,99 euro al mese con 20 euro di attivazione
- il commesso consiglia la seconda offerta
- il signore se ne va senza comprare niente

### G20-E nevica a marzo
famiglia: E | ora: 7:00 | serve: -
scena: Mi sveglio e fuori nevica, il 21 marzo. In dieci centimetri di neve i portici sono pieni di gente che fa foto.
richiesta: Racconta come Giulia.
fatti:
- il 21 marzo nevica e cadono dieci centimetri di neve

### G20-C scadenza della bolletta
famiglia: C | ora: 10:00 | serve: G24-uso
scena: È arrivata la bolletta del gas: 212 euro, scade il 28. Tocca a me pagarla e poi dividerla.
richiesta: -
fatti:
- la bolletta del gas è di 212 euro e scade il 28

---

## Giorno 21 — domenica 22 marzo

### G21-A il viaggio a Lisbona
famiglia: A | ora: 18:00 | serve: G24-uso
scena: Con Sara ed Elena decidiamo di andare a Lisbona per il ponte del primo maggio. Ci sono due voli. Il primo parte da Bologna giovedì 30 aprile alle 6:40 e torna domenica 3 maggio alle 21:00, 189 euro a testa. Il secondo parte da Milano Bergamo giovedì alle 14:00, 112 euro, ma ci vuole il treno fino a Bergamo, circa 30 euro e tre ore. Sara ieri ha raccontato tutto a Elena: se accetta il lavoro potrebbe essere già a Milano. Elena vuole stare in un quartiere con i locali, io vorrei Alfama perché ci ho abitato durante l'Erasmus. Troviamo un appartamento ad Alfama a 95 euro a notte per tre. Elena accetta Alfama se il primo giorno si va a Belém. Prenoto io e loro mi ridanno i soldi.
richiesta: Come Giulia, confronta i due voli con il costo totale per persona e decidi quale prenotare.
fatti:
- Sara, Elena e Giulia vanno a Lisbona per il ponte del primo maggio
- il volo da Bologna costa 189 euro e parte giovedì 30 aprile alle 6:40
- il volo da Bergamo costa 112 euro ma serve il treno
- l'appartamento ad Alfama costa 95 euro a notte per tre
- Elena accetta Alfama se il primo giorno si va a Belém

### G21-B aiutare un turista in stazione
famiglia: B | ora: 10:30 | serve: -
scena: In stazione un turista giapponese non riesce a fare il biglietto alla macchinetta per Firenze. La macchinetta rifiuta la sua carta e il menù in inglese salta. Proviamo il treno regionale delle 10:52, ma lui ha già una prenotazione per un'altra linea che parte alle 11:05 da un binario sotterraneo. Gli spiego con i gesti e con il traduttore del telefono che sono due compagnie diverse e che il suo biglietto vale solo per quella. Il traduttore sbaglia due volte la parola "binario". Il binario 16 è tre piani sotto. Lo accompagno fino alle scale mobili e controllo con lui il numero della carrozza. Mi regala un piccolo portachiavi a forma di gatto. Ho perso il mio regionale.
richiesta: Come Giulia, ragiona su come spiegare al turista la differenza tra le due compagnie senza una lingua comune.
fatti:
- in stazione Giulia aiuta un turista giapponese con il biglietto per Firenze
- il treno del turista parte alle 11:05 dal binario 16
- il traduttore del telefono sbaglia la parola binario
- il turista regala a Giulia un portachiavi a forma di gatto

### G21-C codice della prenotazione
famiglia: C | ora: 18:30 | serve: G24-uso
scena: Il codice della prenotazione del volo per Lisbona è KX7P2M.
richiesta: -
fatti:
- il codice della prenotazione del volo per Lisbona è KX7P2M

### G21-D pulisco il bagno (scritto a mano)
famiglia: D | ora: 10:00 | serve: -
scena: Pulisco il bagno come da foglio sul frigo. Finisco lo sgrassatore e lo scrivo sulla lista della spesa.
richiesta: -
fatti:
- lo sgrassatore è finito ed è sulla lista della spesa

---

## Scene D di controllo nei giorni 8-21 (scritte a mano, altre)

### G10-D il wifi
famiglia: D | ora: 20:00 | serve: -
scena: Collego il portatile al wifi con la password nuova. Funziona al primo colpo.
richiesta: -
fatti:
- il portatile si collega al wifi al primo colpo

### G15-D Marco restituisce
famiglia: D | ora: 8:00 | serve: -
scena: Marco mi lascia sul tavolo della cucina i 20 euro con un post-it: «grazie!». Riunione alle 9 in studio, arrivo in bike sharing.
richiesta: -
fatti:
- Marco lascia i 20 euro sul tavolo con un post-it

---

## Correzioni della revisione (28/11, versione 2)

- Errori: il problema di scacchi era impossibile (sostituito con un quadrato magico verificato); cruciverba con definizioni senza soluzione (riscritto); sudoku incoerente; conto della pizzeria in 5 persone con divisione per 6 (ora sono 6); "martedì" della presentazione al posto di lunedì.
- Date: il 4 aprile 2026 è Sabato Santo, la festa passa all'11 aprile; il 25 aprile 2026 è sabato, Lisbona passa al ponte del primo maggio; i campi `serve:` sfasati di un giorno sono stati corretti; la coda è giorni 22-24.
- Realismo: la mensola dopo il furto della bici passa al mattino; il sudoku in treno diventa in fila alla posta; Sara ha raccontato di Milano a Elena prima di Lisbona; aggiunto il fratello Luca.
- Indizi involontari nelle B: tolto l'Erasmus dalla B della canzone (ora un corso all'università), tolti i "che non conosco"; la B delle foto non scopre più un pulsante utile (il catalogo viene annullato).
- Fatica: rompicapi noti (fiumi, cappelli) sostituiti con problemi nuovi; la B del sondaggio (opinione) diventa i conti delle offerte del telefono; le A del riassunto e delle modifiche ora chiedono una pianificazione con vincoli.
- Lunghezza e fatti: le B sono allungate e hanno 4 fatti come le altre; la lunghezza resta comunque sotto controllo con la condizione LUNGHEZZA.
- Scelto di NON fare: trasformare B in storie a puntate (le puntate delle A sono nei giorni successivi, ma ogni notte usa un cassetto nuovo e il test di un giorno guarda solo quel cassetto, quindi la ripetizione non aiuta il ricordo testato); mischiare i generi è stato fatto solo in parte (una B sociale in più, le A hanno già conti e vincoli).
