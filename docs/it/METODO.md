# Metodo

[English](../METHODOLOGY.md) · **Italiano**

brAIn lavora con pochissime risorse: una GPU da 8 GB, un lavoro alla volta, nessuna API a pagamento per gli esperimenti. Il metodo serve a spendere quel calcolo solo su prove il cui esito cambierà una decisione.

## Il ciclo di un esperimento
1. **Domanda e analogo nel cervello.** Si scrive la domanda e come il cervello affronta lo stesso problema.
2. **Verifica dei lavori precedenti.** Si cerca nella letteratura e su GitHub prima di costruire qualcosa; se esiste già, diventa un rivale.
3. **Protocollo** con: dati, condizioni, rivali, tetto, misura primaria, misure secondarie, controlli e una **regola del verdetto** (soglie di successo, zona grigia e fallimento) fissata prima.
4. **Revisione critica e pre-mortem.** Un revisore indipendente attacca il protocollo ("come potrebbe questo risultato essere sbagliato o privo di senso?") prima di qualsiasi ora di GPU. Molti degli errori elencati in [`LEZIONI.md`](LEZIONI.md) sono stati trovati qui.
5. **Prova a secco su CPU** con un "Qwen3" minuscolo e casuale ([`tools/make_dummy_qwen.py`](../../tools/make_dummy_qwen.py)) per trovare i crash prima della corsa vera.
6. **Corsa**, un lavoro alla volta, salvando ogni cassetto appena addestrato.
7. **Verdetto** stampato dallo script secondo la regola fissata prima; poi lettura di esempi (ragionamenti, risposte) per capire *perché*.
8. **Documentazione**: risultati, interpretazione, limiti; le affermazioni superate vengono tolte dai documenti, tranne quando servono a documentare un errore.

## Revisioni di progetto da più prospettive
Per le scelte difficili il progetto usa una revisione strutturata:
- cinque proposte scritte **alla cieca l'una dall'altra** da prospettive fisse: neuroscienziato, ingegnere, esploratore (idee non convenzionali), esperto di neuroscienze della memoria, esperto di ML e modelli linguistici;
- una sintesi in pochi **ibridi**;
- un **critico** e un **pre-mortem** sugli ibridi;
- il piano scelto passa poi dal punto 4 qui sopra.

Da queste revisioni sono nati, fra gli altri, i cassetti per episodio, l'indice fuori dai pesi, il principio della ricostruzione cieca e il piano di attività del filone del comportamento. I verbali non sono inclusi; le loro conclusioni sono nelle pagine degli esperimenti.

## Regole di misura
- **Livello del caso e tetto** sono riportati accanto a ogni risultato.
- **Parafrasi tenute fuori** dall'addestramento sono la prova principale che un ricordo è un ricordo e non una stringa.
- **Semi e notti** sono l'unità di replica; gli intervalli di confidenza sono gerarchici o con bootstrap per episodio; i campioni piccoli vengono chiamati piccoli.
- **Valutazione alla cieca**: quando un grande LLM valuta le risposte, i casi sono mescolati, i gruppi nascosti, e un valutatore di controllo vede solo l'affermazione senza il ricordo.
- **Salute del modello** dopo ogni sonno: perplessità su testo generico, aritmetica, intrusioni, quota di falsi "sì".
- **Dose uguale** fra le condizioni: ogni adattatore si addestra finché ha memorizzato il suo materiale.

## Dati sintetici
I diari sono generati da una specifica scritta (routine, persone ricorrenti, eventi "mai accaduti" preparati, parafrasi tenute da parte). I banchi di eventi per addestramento e test sono stati scritti da autori separati che vedevano solo una parte del materiale, per evitare che le parole filtrassero. Le domande di prova sono scritte a mano senza date e con parole diverse da quelle degli episodi. Tutto il materiale sintetico è in italiano.
