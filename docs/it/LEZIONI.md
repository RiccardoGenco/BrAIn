# Lezioni: risultati negativi ed errori di metodo

[English](../LESSONS.md) · **Italiano**

In questo progetto i risultati negativi valgono quanto quelli positivi. Questa pagina li raccoglie in un posto solo: cosa è stato provato, cosa è successo, perché, e cosa è cambiato dopo.

## Risultati negativi

| Idea | Cosa è successo | Perché (spiegazione migliore) | Cosa è cambiato |
|---|---|---|---|
| **Orologio interno assoluto** (E2) | Ordine leggibile sulle frasi di addestramento (tau 1,0), a caso sulle parafrasi (tau ≈ 0) | Il segnale del tempo si è attaccato alle parole, non all'episodio | L'ordine si ritrova rivivendo la sequenza (TCM) |
| **Più formati di domanda senza rivivere** (E2) | Racconto libero da 4/5 a 0/5, giornate mescolate | Con date simili come unica chiave, la varietà confonde invece di rafforzare | I formati servono solo con una buona chiave e il rivivere |
| **Rami per argomento** (E3) | Stesso ricordo di un adattatore unico, 2-3 volte più falsi ricordi | Giornate simili nello stesso adattatore interferiscono | Un cassetto per episodio |
| **Fusione degli adattatori** (E3) | Perplessità 4.600-8.500 | Delta LoRA addestrati separatamente non si sommano | Niente fusioni; cassetti lontani tramite lo scaffale di testo |
| **Radice "calda"** (E3) | 0,10 di racconto | Consolidare molti ricordi in un piccolo adattatore reintroduce l'interferenza | Idea della mielinizzazione in pausa |
| **Rivivere semplice contro la letteratura** (E4) | −6,8 / −7,8 punti contro MCT / PAM sulle parafrasi | Il rivivere semplice non gestisce le parafrasi | Confronto esplicito e parafrasi (E+C+R) |
| **Fase NREM con maestro** (E4) | Resa 15% nel controllo preliminare, 0 risposte del maestro usabili | Il filtro anti-fuga su tutti i 3-grammi scartava frasi normali; il ragionamento del maestro non si chiudeva nel budget | Maestro esterno abbandonato; i ricordi si "accendono" con segnali interni |
| **Ripasso pesato per importanza** (E5) | Oracolo − uniforme = −1,6 punti | I ricordi erano conservati ma non accessibili senza ragionamento | Un cassetto per episodio, indizi vari |
| **Chiave addestrata nel cassetto** (E5) | Fragile, si apre solo con l'indizio esatto | È una password, non un indice | Indice fuori dai pesi |
| **Chiavi scritte dal LLM, BM25, centratura sul giorno** (E5) | Tutti sotto un semplice embedding | I modelli piccoli ricopiano il testo invece di astrarre; la sovrapposizione lessicale è bassa per costruzione | Semplice embedding del contenuto |
| **Rivelatori del "non è successo"** (E5) | Familiarità, copertura, NLI, giudici 1.7-8B, affinità, porte: AUC ≤ 0,74 | I giudici misurano la plausibilità o la sola presenza di un testo di ricordo | Documentato come limite noto a 0,6-4B |
| **Critico sugli stati congelati per i tratti fini** (E6) | La categoria generalizza (0,72), il colore dentro la categoria no (0,61) | Il colore delle parafrasi mai viste è codificato debolmente negli stati congelati | Serve cambiare i pesi (LoRA) |
| **Induzione di ipotesi via prompt** (E6) | 0/4 regole vere in quattro varianti; perde contro il RAG con ragionamento | Il 2B elenca casi; il 4B trova i tratti ma esaurisce il ragionamento; i priori battono le prove in contesto | Imparare nei pesi dagli esiti |
| **Percezione aperta → regole simboliche** (E6) | Attributi inventati, intensità etichettata male | Percezione non strutturata troppo rumorosa per regole esatte | Non insistere su questa strada |
| **Mondo speculare con LoRA ≤ 16 passi** (E6) | Priore non ribaltato | Non ancora noto (dose, strato, lr) | Replicare, poi addestramento guidato dagli esiti |

## Errori di metodo scoperti (e come)

| Errore | Effetto | Scoperto da | Correzione / regola |
|---|---|---|---|
| Riordino di una lista mescolata usato come test di memoria | Misurava la copia, non la memoria | Anche il tetto con il diario nel prompt falliva | **Misurare sempre prima il tetto** |
| Lettore del tempo addestrabile | Imparava le date da solo | Revisione del progetto | Direzione casuale fissa con 2 numeri regolabili |
| Ordine provato senza ragionamento sullo 0.6B | A caso anche con il diario | Tabella dei tetti | Test sull'ordine solo sull'1.7B con ragionamento |
| Adattatori sotto-allenati (E3, corsa 1) | Racconto ≈ 0 ovunque | Loss di addestramento 0,3-0,7 | Addestrare ogni adattatore finché ha memorizzato |
| Arresto anticipato che guardava il testo di ripasso (E3, corsa 2) | Adattatore unico fermato presto, confronto non equo | Controllo della loss per condizione | Fermarsi solo sul materiale da ricordare |
| `\n` dentro un percorso Windows in un file batch (E4) | Controllo di sicurezza saltato in silenzio (riga letta come commento) | Lettura dei log dopo la notte | Barre in avanti; gli script escono con un codice d'errore se una porta fallisce |
| Il prompt del giudice conteneva il dettaglio falso | Spinta verso il "sì" | Verifica del giudice | Mai presentare l'affermazione della domanda come quella del ricordo |
| "Sì" letto solo dal primo token | Spinta verso il "sì" (2B/4B) | Confronto fra tokenizer | Sommare le varianti a un token o valutare la parola intera |
| Effetto dell'ordine delle opzioni nei giudici | Risposte capovolte scambiando le opzioni | Controllo con scambio | Provare sempre entrambi gli ordini |
| Affermazioni di test scritte dal modello che ricopiavano la domanda | Contrasto nullo | Ispezione | Affermazioni scritte a mano, senza vedere le risposte |
| Allocatore su Windows che riservava memoria condivisa | 14,5 GB riservati, 5,9 usati, lento | Monitoraggio della VRAM | Limite per processo al 95%, gradient checkpointing |
| Scegliere lo strato migliore dopo aver visto i risultati | Numeri ottimistici | Pre-registrazione | Strato primario fissato prima; gli altri riportati come secondari |

## Principi nati da qui
1. **Prima il tetto.** Se il modello non ci riesce con l'informazione davanti, il test misura altro.
2. **Fissare la regola del verdetto prima di lanciare.** Gli script stampano PASSA / ZONA GRIGIA / FALLITO contro soglie scritte nel protocollo.
3. **Ogni giudice ha un controllo senza il ricordo.** Altrimenti la plausibilità passa per memoria.
4. **Tenere le corse fallite** con la ragione nel nome della cartella.
5. **Non insistere.** Due fallimenti contro un criterio equo chiudono una linea di lavoro.
6. **Niente scorciatoie sui test**, anche quando trasformerebbero un numero rosso in verde.

## Filone del comportamento, dicembre 2026 (E7-E8)
- **I controlli devono rompere la regola.** Un controllo rimescolato che conservava 14 esiti su 16, insieme alla scelta della dose migliore, aveva prodotto un'affermazione (i pesi ribaltano il priore nel mondo speculare) sparita con permutazioni che rompono la regola su 5 semi nuovi. Ora le permutazioni si verificano e le dosi si fissano prima.
- **La paura sta in una sede dedicata.** Un Sistema 1 fatto di un ensemble di piccole reti fa quanto il suo controllo rimescolato; un codice sparso a "corpo di fungo" con un'unica uscita "pericolo" è il migliore.
- **Un buon occhio non basta.** Con DINOv2 ogni apprendista eguaglia la percezione perfetta, ma tutti restano vicini alla sola frequenza: mancava un priore per le ipotesi semplici, come mostra l'apprendista bayesiano ideale.
- **Le ipotesi hanno bisogno degli assi giusti.** Un Sistema 2 sugli assi PCA/ICA dell'occhio peggiora con più dati, perché lì le caratteristiche vere non sono assi separati.

## Filone del comportamento, dicembre 2026 (E9-E11)
- **Conta dove entra un segnale, più del segnale.** La stima dell'obiettivo dell'ippocampo data come premio ha ingannato lo striato; lo stesso ippocampo che *agisce*, con un arbitro, ha battuto entrambe le parti. La paura legata a tutta la scena ha paralizzato l'agente; legata all'oggetto toccato ha insegnato.
- **L'aliasing percettivo è un problema di memoria.** Sui pixel, una memoria episodica senza senso della direzione confondeva direzioni diverse; la propriocezione nella chiave lo ha risolto, come fanno nel cervello le cellule di direzione della testa.
- **La varietà protegge, non insegna.** Rivivere un episodio in più forme ha tolto il danno della ripetizione identica ma non ha dato generalizzazione alle parafrasi nuove; riordinare le frasi ha fatto quanto riformularle.
- **Insegnare la preferenza, non la forma.** L'addestramento supervisionato sulle risposte piaciute ha fatto collassare il modello; una perdita di preferenza sulle risposte del modello stesso, con ancora KL, rollback e ripasso misto, ha imparato il gusto senza danni.
- **I cancelli devono avere potenza.** Una soglia su un tasso misurato su 96 campioni ha fermato una corsa che un cancello a conteggio ha poi fatto passare.
- **Stimare i tempi dai passi misurati.** La generazione è stata circa tre volte più lenta della prima stima; la corsa lunga è stata ripianificata con i tempi della prova pilota.
- **Non insistere.** Il passaggio all'abitudine (tre tentativi) e il significato dalla varietà superficiale (due passi) sono stati chiusi e documentati invece di ripeterli con più semi.

