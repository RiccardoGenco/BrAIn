# E11 · Imparare un gusto di notte dai 👍 e 👎

[English](../../experiments/E11_taste_overnight.md) · **Italiano**

*Dicembre 2026. Una RTX 4060 (8 GB). B5: 1 ora. B6: circa 9 ore per seme, 2 semi. Modello: Qwen3.5-2B in bf16. Codice: [`brain_v0/prova_b5.py`](../../../brain_v0/prova_b5.py), [`brain_v0/b6/`](../../../brain_v0/b6/).*

## Perché

Il punto aperto scritto in ogni riassunto precedente era che l'apprendimento nei pesi non aveva mai battuto il rivale serio più semplice: lo stesso modello che legge i propri ricordi come testo (nell'E6 aveva vinto il rivale). L'E11 sceglie il caso in cui, seguendo l'analogia con il cervello, i pesi dovrebbero essere avvantaggiati: non un fatto arbitrario, ma un **comportamento imparato dalle conseguenze**. Di giorno un utente dà 👍 o 👎 alle risposte del modello; di notte la corteccia viene aggiornata nei pesi; il giorno dopo il modello dovrebbe rispondere come piace a quell'utente, senza niente su di lui nel prompt.

## B5 · L'addestramento sulle risposte piaciute collassa

**Impianto.** Il prototipo di brAIn ([SISTEMA_V0](../SISTEMA_V0.md)) ha vissuto tre giorni sintetici. Ogni notte una LoRA condivisa di rango 16 su tutti i lineari è stata addestrata (fine-tuning supervisionato, 6 epoche, lr 3e-4) sul materiale del giorno. Due bracci, 2 semi: SENSAZIONI (risposte con i loro 👍/👎) e NEUTRO (gli stessi giorni senza). Test senza il diario nel prompt.

| Braccio | Notte | Fatti richiamati | Cultura generale | Inventa | Lunghezza risposta (parole) |
|---|---|---|---|---|---|
| BASE | 0 | 0,00 | 0,75 | 0,62 | 126 |
| SENSAZIONI, seme 0 | 1 / 2 / 3 | 0,17 / 0,08 / 0,00 | 0,15 / 0,00 / 0,00 | 1,0 | 72 / 67 / 32 |
| SENSAZIONI, seme 1 | 1 / 2 / 3 | 0,00 / 0,00 / 0,08 | 0,10 / 0,00 / 0,00 | 1,0 | 4 / 2 / 50 |
| NEUTRO, seme 0 | 1 / 2 / 3 | 0,17 / 0,17 / 0,17 | 0,20 / 0,10 / 0,00 | 1,0 | 112 / 59 / 53 |
| NEUTRO, seme 1 | 1 / 2 / 3 | 0,25 / 0,33 / 0,25 | 0,00 / 0,40 / 0,60 | 1,0 | 43 / 90 / 54 |

**Falliscono tutti i criteri** tranne il budget (LoRA 43,7 MB in tutto, 4-17 s di addestramento per notte). Con 2-9 esempi per notte e 6 epoche la perdita arriva a 0,01-0,05: la LoRA impara a memoria il materiale e lo ripete a qualunque domanda. SENSAZIONI risponde "Interessante, grazie." a tutto (l'addestramento supervisionato su risposte corte e piaciute ne ha insegnato la *forma*) e perde i confini dei turni; NEUTRO recita il riassunto del giorno a ogni domanda e confabula.

**Lezioni.** (1) Pochi esempi e molte epoche danno un oblio catastrofico immediato: il cervello mescola il nuovo con tanta esperienza vecchia. (2) L'addestramento supervisionato sulle risposte piaciute insegna la forma della risposta, non la preferenza: serve un **confronto** tra risposte piaciute e non piaciute. (3) I dettagli arbitrari entrano male nei pesi; i fatti restano nel diario, regole e abitudini vanno nei pesi.

## B6 · Una notte di preferenze che funziona

**Progetto**, scelto in una revisione da più prospettive e rifinito dopo una breve prova pilota (passo 0):
- **Cosa si impara:** KTO (Kahneman-Tversky Optimisation), una perdita di preferenza che lavora con singoli 👍 o 👎, sulle risposte **proprie** del modello, campionate.
- **Ancora:** una penalità KL verso il modello base sulle risposte del base; il riferimento è lo stesso modello con l'adapter spento. Se dopo una notte la KL di controllo supera 0,05, la notte viene annullata (rollback).
- **Dove:** una LoRA di rango 4 sugli MLP della metà alta degli strati, **4,72 MB**.
- **Giorno:** 24 prompt, k = 8 risposte campionate ciascuno. **Notte:** tutti i 👍, i 👎 dei prompt che hanno avuto almeno un 👍, 👎 casuali fino a 3 volte il numero di 👍 (minimo 24), più il **ripasso prioritario** delle notti passate (ogni 👍 passato al massimo 3 volte, con altrettanti 👎 degli stessi prompt). 4 giorni e notti per seme.
- **Utente simulato:** 👍 se e solo se la risposta contiene un **esempio** concreto e (niente emoji **oppure** niente titoli), con il 5% di rumore. Il gusto è stato scelto con cura: il modello base lo fa solo di rado (circa 10-25%) e una consegna generica di "stile sobrio" non lo indovina.

**Cancelli prima della corsa principale.** La prima versione (v2) si è fermata da sola al suo cancello: il tasso del base misurato su 96 campioni (0,073) è sceso sotto una soglia di 0,10 che aveva troppo poca potenza. La versione 3 è passata a k = 8 e a un cancello a conteggio (≥ 10 👍 veri, copertura ≥ 0,25, oracolo ≥ base + 0,30) e lo ha superato: 19 👍 veri, base 0,099, copertura 0,54, oracolo 1,0.

**Rivali**, tutti con lo stesso modello base e nessun aggiornamento dei pesi:
- **BASE:** nessun ricordo dell'utente.
- **S:** la migliore di tre consegne di stile generiche, scelta su prompt separati.
- **PROFILO:** ogni notte il modello riscrive un profilo testuale del gusto dell'utente a partire dalle risposte votate; il profilo va nel prompt. È il rivale che la letteratura considera più forte.
- **RAG:** le risposte votate più simili alla domanda vengono recuperate e messe nel prompt.
- **ORACOLO:** la regola esatta scritta nel prompt (tetto).

Ogni braccio è provato su **40 argomenti mai visti** nell'addestramento, in contesto pulito e in **contesto lungo** (circa 3.000 token di conversazione estranea prima della domanda).

### Notti

| Seme | Giorno 1 | Giorno 2 | Giorno 3 | Giorno 4 | Precisione 👍, giorno 4 | KL di controllo, giorno 4 | Rollback |
|---|---|---|---|---|---|---|---|
| 0 | 0,10 | 0,19 | 0,50 | 0,66 | 0,97 | 0,024 | 0 |
| 1 | 0,09 | 0,17 | 0,45 | 0,77 | 0,99 | 0,031 | 0 |

Quota delle risposte campionate del giorno che rispettano il gusto. Il modello si sposta verso il gusto notte dopo notte, senza nessun rollback.

### Test su 40 argomenti mai visti

| Braccio | Pulito, seme 0 | Pulito, seme 1 | Lungo, seme 0 | Lungo, seme 1 |
|---|---|---|---|---|
| BASE | 0,20 | | 0,125 | |
| S (miglior stile generico) | 0,025 | | 0,0 | |
| PROFILO (rivale testuale) | 0,15 | 0,725 | 0,125 | 0,20 |
| RAG delle risposte votate (rivale testuale) | 0,075 | 0,0 | 0,20 | 0,15 |
| **PESI** (LoRA della notte, prompt vuoto) | **0,875** | **0,925** | **0,775** | **0,775** |
| PESI + PROFILO | 1,0 | 1,0 | 0,90 | 0,85 |
| ORACOLO (regola nel prompt) | 1,0 | | 0,90 | |

BASE, S e ORACOLO non dipendono dal seme e sono stati eseguiti una volta. Cultura generale (20 domande): base 0,70, pesi 0,85 e 0,75. Risposte identiche: 0%.

![B6](../../figures/e11_taste.svg)

### Criteri fissati prima
- **C1, impara:** passa. Pesi − base = +0,68 / +0,73 nel contesto pulito e +0,65 in quello lungo, 2 semi su 2. La sola componente "esempio" sale da 0,25 a 0,88-0,93.
- **C2, batte il testo:** passa. Nel contesto lungo i pesi fanno 0,775 contro al massimo 0,20 dei rivali (soglia +0,10); nel pulito i pesi battono S.
- **C3, nessun danno:** passa. Cultura generale ≥ base, KL di controllo ≤ 0,031, nessun collasso.
- **C4, budget:** parziale. LoRA 4,72 MB e VRAM circa 6,6 GB rientrano, ma dalla notte 3 la notte dura più di 15 minuti (16, poi 20-25 alla notte 4) perché il ripasso cresce.

### Lettura
- È la **prima volta che brAIn impara un comportamento dall'esperienza e lo tiene nei pesi meglio dei rivali che leggono testo.** Il distacco è più netto nel contesto lungo: lì il profilo scritto crolla (seme 1: da 0,725 a 0,20) mentre i pesi tengono a 0,775. Una preferenza nei pesi non compete per l'attenzione con la conversazione; una nota nel prompt sì.
- Il profilo scritto è instabile tra i semi (0,15 contro 0,725), perché dipende da come il 2B lo scrive. I pesi sono stabili.
- Pesi e profilo insieme arrivano all'oracolo. I due si completano, come memoria implicita ed esplicita nel cervello.
- La differenza dal B5 è il metodo: una perdita di preferenza sulle risposte del modello stesso con ancora KL e ripasso misto, invece dell'addestramento supervisionato sulle risposte piaciute.

### Limiti
- 2 semi, 40 prompt di test (errore standard circa 0,07). Il margine è ampio, ma il protocollo chiede una ripetizione su 80 prompt.
- Un solo gusto semplice e regolare e un utente simulato con il 5% di rumore; non è ancora il gusto di una persona vera.
- La notte cresce con il ripasso; serve un tetto al ripasso per restare sotto i 15 minuti.
- La generazione sul PC di prova è stata circa tre volte più lenta della prima stima; le stime successive usano i tempi misurati al passo 0.

## Stato
La notte del B6 è stata collegata al prototipo in funzione (`brain_v0/notte_kto.py`), quindi i 👍/👎 veri dati nella pagina web vengono imparati di notte. Non è ancora stata valutata con un utente reale.

## Come si lancia
```bash
cd brain_v0/b6
python passo0.py              # prova pilota: riferimento, KL al lr scelto, VRAM, statistiche di stile del base
python prova_b6.py 0 1        # cancelli, poi 4 giorni + notti per seme, poi i bracci di test che dipendono dal seme
python comuni_b6.py           # bracci che non dipendono dal seme (BASE, S, ORACOLO), una volta
cd .. && python prova_b5.py 0 1   # la notte supervisionata fallita
```
I modelli si leggono da `models/Qwen3.5-2B` (cambia con `BRAIN_MODELLO`). I file grezzi dei risultati sono rimasti sulla macchina di addestramento; le tabelle qui sopra sono copiate da essi.
