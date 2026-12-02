# E2 · Il tempo: orologio interno o rivivere la sequenza?

[English](../../experiments/E2_time_and_reliving.md) · **Italiano**

Codice: [`experiments/e2_time_relive/`](../../../experiments/e2_time_relive/) (`esp2.py` versione attuale, `esp2_v1.py` prima versione, `formati_oracle.py`) · Modelli: Qwen3-0.6B, Qwen3-1.7B · Ripetizioni: 1-3

## Domanda
Una volta che la giornata è nei pesi, il modello sa rispondere a *"cosa è venuto prima, X o Y?"* e *"cosa è successo subito dopo X?"*, anche quando la domanda usa parole mai viste nel sonno? Sono state provate due ipotesi ispirate al cervello:

- **Orologio interno.** Ogni ricordo viene "timbrato" con il suo momento in un punto dei pesi dove un lettore minuscolo e fisso può leggerlo (ispirato alle cellule del tempo e alle sonde lineari del tempo nei modelli linguistici).
- **Rivivere.** Noi non timbriamo i ricordi con l'ora: ritroviamo l'ordine ripercorrendo i ricordi vicini (Temporal Context Model, Howard e Kahana 2002). Nel sonno ogni risposta è preceduta da un pensiero che rivive la giornata: *"Ripenso al 3 marzo: prima..., poi..., quindi la risposta è..."*.

## Protocollo
- Gli stessi 5 diari di E1, consolidati **nella stessa notte in un solo LoRA**.
- Ogni evento ha una **parafrasi con parole mai viste nel sonno** ("ho letto il giornale" → "ho sfogliato il quotidiano"), usata solo nei test, per distinguere il ricordo del fatto dal ricordo delle parole.
- Tetto per modello e tipo di domanda con il diario nel prompt, con e senza ragionamento.
- LoRA lr 2e-4, 150 passi; testo generico di ripasso mescolato al sonno.

## Due errori di metodo trovati e corretti
1. **Un lettore del tempo addestrabile impara le date da solo**, senza che il ricordo sia nel modello. Sostituito con una direzione casuale fissa e solo 2 numeri regolabili: se l'ordine si legge, è scritto nei pesi di Qwen.
2. **Il riordino di una lista mescolata non misura la memoria**: senza ragionamento entrambi i modelli ricopiano la lista nell'ordine ricevuto, anche con il diario nel prompt (1.7B: 1/30). Regola adottata: **i test validi usano Qwen3-1.7B con il ragionamento acceso**.

### Quali domande sanno risolvere i modelli con il diario davanti?
| Domanda (diario vero nel prompt) | 0.6B senza ragionamento | 0.6B con | 1.7B senza | 1.7B con |
|---|---|---|---|---|
| Quale prima (frasi originali) | 13/20 | 18/20 | 10/20 | **19/20** |
| Quale prima (parafrasi) | 10/20 | 13/20 | 9/20 | **15-17/20** |
| Subito dopo (originali) | 1/15 | 10/15 | 4/15 | **12-15/15** |
| Subito dopo (parafrasi) | 0/15 | 3/15 | 0/15 | 7-11/15 |

## Risultati

**Orologio interno: fallito.** Sulle frasi del diario l'ordine si legge perfetto (5/5 giornate, tau di Kendall 1,0); sulle parafrasi dentro la giornata è a caso (tau ≈ 0). Il timbro si è attaccato alle parole, non al ricordo. L'ordine fra giornate diverse si legge (0,94-0,96), ma solo perché la data è scritta nella frase.

**Rivivere: funziona.** Qwen3-1.7B con ragionamento, "cosa è venuto prima?", 60 domande per tipo, caso = 50%:

| Condizione | Frasi originali | Parafrasi | Perplessità |
|---|---|---|---|
| Diario nel prompt (tetto) | 100% | 93% | - |
| Nessun sonno | 54% | 43% | 15,9 |
| Sonno semplice | 45% | 48% | 24,2 |
| **Sonno che rivive** (3 ripetizioni) | **86-100%** | **45-67%** | 19,5-23,4 |

Su "cosa è successo subito dopo X?" il sonno che rivive arriva fino a 13/15 con le frasi originali (5/15 in una delle tre ripetizioni) e **raggiunge il tetto con le parafrasi** (6-7/15 contro 7/15).

Risultato intermedio: più formati di domanda e varianti di parole nel sonno, *senza* rivivere, peggiorano le cose (racconto libero da 4/5 a 0/5; giornate mescolate). Con date simili come unica chiave, tanti formati confondono i ricordi invece di rafforzarli.

![E2](../../figures/e2_order_accuracy.png)

## Cosa significa
- Un ricordo diventa **usabile** quando il sonno insegna al modello a rivivere la giornata. Il sonno semplice conserva la giornata ma risponde a caso alle domande nuove.
- Le parafrasi sono **a metà strada**: il passaggio difficile è riconoscere, mentre si rivive, che "ho sfogliato il quotidiano" è "ho letto il giornale". Da qui la componente di parafrasi in E4.
- **Un costo nuovo:** dopo il sonno che rivive, il racconto *senza* ragionamento si confonde. Il ricordo si è spostato nel canale del ragionamento (misurato in E4: 100% con il ragionamento, 6% senza).
- Mescolare testo generico al sonno tiene contenuto il danno al modello.

## Limiti
5 diari, 3 ripetizioni, molta variabilità fra le ripetizioni. Basta per scegliere una direzione, non per affermare l'effetto.
