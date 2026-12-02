# Progettati ma non lanciati

[English](../../experiments/UNFINISHED.md) · **Italiano**

Queste cartelle contengono protocolli e codice scritti e provati a secco su un modello minuscolo casuale, ma mai lanciati sulla GPU. Restano qui perché i progetti fanno parte del ragionamento, e perché ognuno è stato messo in pausa per una ragione registrata.

## Abitudini: i pesi colgono regolarità che nessuno ha scritto?
Cartella: [`experiments/unfinished/habits/`](../../../experiments/unfinished/habits/)

La letteratura suggerisce che i pesi battono la ricerca in archivio soprattutto quando la risposta è una regolarità nascosta in tanti episodi ("quando piove di solito prendo il taxi"). Il protocollo confronta: un profilo testuale riscritto ogni notte, solo pesi, profilo + pesi, e un controllo con regole rimescolate. Una "Prova 0" di un'ora fa da cancello: se Qwen3-1.7B non estrae nemmeno regolarità semplici, si passa a un 4B o si abbandona l'argomento. Gli script sono scritti a metà. La domanda è poi confluita nel filone del comportamento (E6), dove le abitudini devono emergere dal rinforzo.

## I quattro lobi della memoria
Cartella: [`experiments/unfinished/lobes/`](../../../experiments/unfinished/lobes/)

Separare la memoria per tipo (episodi vissuti, fatti letti in documenti, persone, procedure) riduce gli errori? In particolare: un fatto letto in un romanzo viene scambiato per un ricordo personale (confusione della fonte)? Le domande che richiedono due lobi ("che ruolo ha nella mia vita la persona con cui ho pranzato il giorno del contratto?") funzionano? Il generatore di dati e l'esperimento esistono; è stato messo in pausa dopo che E3 ha mostrato che la separazione per episodio conta più di quella per tipo.

## Test di scala, fase 0
Cartella: [`experiments/unfinished/scale_phase0/`](../../../experiments/unfinished/scale_phase0/)

Un cassetto per episodio costa 20-42 MB su disco per circa 1 KB di testo, e non può scalare. Il protocollo misura i byte per ricordo contro il testo compresso e tre varianti di RAG, con una **soglia di 1 MB per ricordo**, poi una corteccia condivisa che cresce con la potatura, confrontando conoscenza fatta di regole (dove i pesi condivisi dovrebbero pesare meno del testo) con fatti arbitrari (dove i pesi sono almeno 8 volte più grandi del testo compresso anche a ~2 bit per parametro). Costo stimato: una notte (~5-6 ore di GPU). Non ancora lanciato.
