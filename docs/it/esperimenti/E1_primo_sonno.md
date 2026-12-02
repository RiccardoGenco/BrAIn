# E1 · Il primo sonno: un ricordo può entrare nei pesi?

[English](../../experiments/E1_first_sleep.md) · **Italiano**

Codice: [`experiments/e1_first_sleep/`](../../../experiments/e1_first_sleep/) · Modello: Qwen3-0.6B (bf16) · GPU: circa un minuto di addestramento per episodio

## Ipotesi
Un breve addestramento LoRA su un ripasso della giornata (il "sonno") basta perché un modello piccolo racconti eventi mai visti, nell'ordine giusto, anche quando la domanda è formulata in modo nuovo.

## Protocollo
- **Dati.** 5 diari sintetici da 4 eventi, ognuno legato a una data ("il 3 marzo: ho finito l'aceto, poi sono andato a comprare il sale, poi..."). Il diario E2 usa apposta un ordine contro il buon senso (rientro a casa *prima* della passeggiata), così il modello non può indovinare l'ordine. E3-E5 usano eventi neutri in ordine casuale.
- **Veglia.** Un buffer episodico registra ogni evento con testo, istante, un "vettore del momento" (stato nascosto medio) e una codifica sinusoidale del tempo.
- **Sonno.** Il buffer viene ripassato in ordine di tempo in circa 20 esempi (racconto della giornata, "cosa hai fatto subito dopo X?"), mai nel formato dei test. LoRA r = 16, lr 1e-4, al massimo 60 passi, circa 1 minuto. Un LoRA nuovo per episodio sul modello base.
- **Prove.** Racconto libero con la domanda usata nel sonno; racconto libero con una domanda mai vista ("Elenca in ordine cronologico..."); riordino di una lista mescolata; riconoscimento (posizione dell'ordine vero fra 24 permutazioni). Controllo: le stesse domande con il diario nel prompt.

## Risultati

| Prova | Prima del sonno | Diario nel prompt | Dopo il sonno |
|---|---|---|---|
| Racconto libero, domanda vista nel sonno | 0/5 | - | **5/5, ordine esatto** |
| Racconto libero, domanda mai vista | 0/5 | - | **5/5, ordine esatto** |
| Riordino di una lista mescolata (senza ragionamento, 6 per episodio) | 2/30 | 5/30 | 0/30 |
| Riordino di una lista mescolata (con ragionamento, 4 per episodio) | 1/20 | 3/20 | 1/20 |
| Posizione dell'ordine vero fra 24 permutazioni (più basso è meglio) | 15,6 | 9,8 | 12,6 |

Effetto collaterale: la perplessità su testo generico sale da 16,9 a 20-29 (e a 44-65 con lr 3e-4).

## Cosa significa
1. **Il ricordo entra nei pesi.** Prima del sonno il modello non sapeva nulla di quelle giornate; dopo le racconta nell'ordine giusto, anche quella controintuitiva e anche con una domanda nuova.
2. **Non lo sa ancora usare.** Se deve riordinare i quattro eventi mescolati sbaglia, e sbaglia *anche con il diario davanti*. Il limite è la capacità di confronto dello 0.6B, non la memoria. È il risultato noto "conoscenza conservata non è conoscenza usata" (*Physics of Language Models 3.1*).
3. **Il sonno danneggia un po' il modello**, perché ripassava solo materiale nuovo: è l'oblio che la teoria dei sistemi complementari prevede.

## Lezione di metodo
Il riordino di una lista mescolata non misura la memoria: il modello ricopia la lista nell'ordine ricevuto, anche con il diario nel prompt. Da qui in poi ogni prova di memoria misura prima il **tetto con l'informazione nel prompt**.

## Corse conservate
`risultati_run1_formato_lettere/` (prima corsa, risposte a lettere), `risultati_run2_testo_libero/` (testo libero), `risultati/` (variante 1b con richiamo prima della risposta).
