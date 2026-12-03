# E7 · Dove vive una regola imparata? Fasce di strati e arbitro guidato dall'errore

*Dicembre 2026. Qwen3.5-2B, LoRA di rango 4 su `down_proj`, una RTX 4060. Codice e risultati grezzi: [`experiments/e7_layer_arbiter/`](../../../experiments/e7_layer_arbiter/). Versione inglese: [E7](../../experiments/E7_layer_bands_and_arbiter.md).*

## Domanda

L'E6 si era chiuso con un'osservazione su un solo seme: un piccolo LoRA addestrato sugli esiti di 16 episodi generalizzava alcune regole alla perfezione, ma solo in certi strati. L'E7 si chiede:

1. **L'effetto degli strati è reale?** Lo si replica su cinque semi nuovi, con controlli corretti.
2. **Il sistema può scegliere da solo gli strati?** Si usa un adattatore per fascia e un arbitro che pesa ogni fascia con l'errore che commette sugli episodi vissuti. Il mondo questa volta non ha niente a che fare con colori o animali.

## Parte 1 · Fasce di strati, replica (semi 6-10)

**Protocollo.** Stesso mondo dell'E6: animali descritti con tinta e intensità parafrasate, e una regola nascosta che decide chi morde. Un LoRA di rango 4 impara "Ti morderebbe?" dai 16 episodi, senza episodi nel prompt, con una dose fissa di 64 passi. Lo si mette in una sola fascia di strati: bassi (0-7), medi (8-15), alti (16-23), oppure bassi + alti a rango 2. Ogni condizione si confronta con **permutazioni degli esiti che rompono la regola**. Nell'E6 un controllo conservava 14 esiti su 16 ed era quindi non valido; qui si verifica che ogni permutazione rompa davvero la regola. "Regola esatta imparata" vuol dire che, sulle sonde tenute da parte (parole, colori e specie nuove), l'ipotesi più vicina alle risposte del modello è proprio la regola vera.

**Risultati.** Il primo numero conta i semi su 5 in cui la fascia batte tutte le sue permutazioni; tra parentesi i semi in cui è stata imparata la regola esatta.

| Regola | Bassi | Medi | Alti | Bassi + alti (r2) |
|---|---|---|---|---|
| Tinta: "gli animali blu mordono" | 2/5 (1/5) | 2/5 (2/5) | **5/5 (5/5)** | 0/5 (2/5) |
| Intensità: "i colori accesi mordono" | **5/5 (5/5)** | **5/5 (5/5)** | 0/5 (0/5) | 4/5 (3/5) |
| Congiunzione: "i cani accesi mordono" | 5/5 (3/5) | 5/5 (1/5) | 3/5 (0/5) | 5/5 (2/5) |
| Mondo speculare: "i gatti pallidi mordono" | 3/5 (3/5) | 0/5 (0/5) | 4/5 (1/5) | 3/5 (3/5) |

![Fasce di strati](../../figures/e7_layer_bands_v2.svg)

**Lettura.**
- **L'effetto della posizione è confermato.** La regola sulla tinta si impara esattamente solo negli strati alti (5/5). Quella sull'intensità si impara esattamente solo nei bassi e nei medi (5/5), anche con parole mai viste come "abbagliante" o "neon"; negli alti non si impara mai.
- **Le regole composte sono più deboli.** La congiunzione batte i controlli, ma è esatta solo in 1-3 semi su 5.
- **Il mondo speculare non si ribalta in modo affidabile.** Il risultato migliore è 3/5, contro 1/15 dei controlli. Spesso il LoRA impara solo la frequenza di base ("di solito no"). L'affermazione dell'E6 sul ribaltamento in 2 semi su 3 veniva dalla scelta della dose migliore e da un controllo non valido, ed è ritirata.
- **Due fasce a metà rango non sommano gli effetti.**
- **Spiegazione alternativa, non ancora provata.** In questo mondo la tinta è sempre la stessa parola, mentre l'intensità è sempre parafrasata. La divisione potrebbe quindi essere "forma lessicale → in alto, significato → in basso", e non "tinta contro intensità". Per separare le due spiegazioni è stato preparato un disegno 2 × 2 (forma × attributo).

## Parte 2 · Un mondo generico e un arbitro guidato dall'errore

**Perché.** Se ogni regola ha la sua profondità, nessuna scelta fissa di strati funziona per ogni esperienza. Nel cervello, la scelta fra sistemi di apprendimento è spesso descritta come una competizione guidata dall'affidabilità di ciascuno (Daw, Niv e Dayan, 2005).

**Il mondo.** Scene con cinque stimoli di natura diversa: luogo, oggetto, suono o silenzio, numero di persone, ordine di due eventi. Le regole hanno cinque forme (caratteristica singola, soglia, congiunzione, eccezione, ordine) ed espresse **con una parola fissa** oppure **con parafrasi**. 20 mondi.

**Metodo.** Un LoRA di rango 4 per ogni fascia (bassi, medi, alti), più uno su tutti gli strati. L'**arbitro** stima l'errore di ogni fascia con una convalida incrociata sui soli episodi vissuti, poi pesa le previsioni delle fasce di conseguenza. Controlli: arbitro "duro" (solo la fascia migliore), media semplice delle tre fasce, arbitro con le stime d'errore **rimescolate**. Circa 9,7 ore di GPU, con micro-gruppi da 6 per stare in 8 GB.

**Criteri fissati prima.** C1: impara dagli esiti in almeno 15 mondi su 20. C2: l'arbitro batte la miglior fascia fissa e l'arbitro con errori rimescolati. C3: l'arbitro batte la media semplice su almeno 4 forme di regola su 5.

**Risultati.**

![Arbitro](../../figures/e7_arbiter.svg)

| Forma della regola | Miglior fascia fissa | Arbitro | Media semplice | Arbitro meglio? |
|---|---|---|---|---|
| Singola | alti 0,186 | **0,098** | 0,219 | sì |
| Soglia | medi 0,101 | **0,077** | 0,099 | sì |
| Congiunzione | alti 0,275 | 0,298 | 0,284 | no |
| Eccezione | alti 0,225 | 0,205 | **0,195** | no |
| Ordine | tutti 0,191 | 0,199 | **0,181** | no |

- **C1 passa (17/20):** i pesi imparano da esiti di qualunque tipo, non solo dai colori.
- **C2 passa:** l'arbitro fa 0,175, contro 0,234 della miglior fascia fissa, 0,265 di tutti gli strati insieme e 0,290 con gli errori rimescolati. Il segnale d'errore porta informazione.
- **C3 non passa (2/5):** su congiunzioni, eccezioni e ordine la media semplice vale quanto l'arbitro.
- **Il significato è il punto debole:** l'arbitro fa 0,086 nei mondi con parola fissa e 0,265 in quelli con parafrasi. La regola esatta viene ritrovata in 7 mondi su 20, quasi solo in forma di parola fissa.
- **La fascia migliore cambia da mondo a mondo,** anche per la stessa forma di regola. La profondità giusta dipende dall'esperienza, non da un tipo di attributo fisso: per questo serve un arbitro.

**Limiti.** Una permutazione per mondo, 20 mondi, un solo modello. Da replicare.

## Cosa significa per brAIn

Imparare nei pesi dagli esiti funziona, ma conta **dove** il ricordo viene scritto, e il posto giusto non si può fissare in anticipo. Un arbitro guidato dall'errore di ciascuna parte è un modo semplice e simile al cervello per scegliere. Il problema aperto, comune a tutti gli esperimenti, è generalizzare il **significato** (le parafrasi) e non solo le parole.

## Come si lancia

```bash
PYTHONPATH=experiments/e6_reinforcement_world python experiments/e7_layer_arbiter/lora_mondo3_v2.py
PYTHONPATH=experiments/e6_reinforcement_world python experiments/e7_layer_arbiter/lora_mondo4.py   # BRAIN_FINTO=1 per una prova a secco su CPU
```
