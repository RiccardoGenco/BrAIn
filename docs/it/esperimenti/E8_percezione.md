# E8 · Percezione senza parole: un occhio, due sistemi e un arbitro

*Dicembre 2026. Solo CPU. Codice e risultati grezzi: [`experiments/e8_perception/`](../../../experiments/e8_perception/). Versione inglese: [E8](../../experiments/E8_perception.md).*

## Perché

Nell'E6 e nell'E7 ogni esperienza era una frase, e infatti il sistema imparava le parole meglio del loro significato. Il cervello impara da sensazioni grezze e il linguaggio arriva dopo. Da qui tre principi di progetto:

- i sensi alimentano un **Sistema 1** veloce che non usa il linguaggio;
- il linguaggio sta solo nella corteccia;
- il ricordo di una sensazione va in una **sede dedicata** (per esempio un'uscita "pericolo"), mai sparso a caso nei pesi.

## Impianto

Immagini sintetiche di animali disegnate con PIL, che variano per tinta, saturazione, taglia, allungamento e strisce. Una regola nascosta su 1-2 caratteristiche decide quali mordono, con il 10% di rumore sugli esiti; ogni seme estrae una regola nuova. L'"occhio" è **DINOv2-small** su CPU. Si confrontano quattro tipi di ingresso:

- `VERO`: le caratteristiche vere (percezione perfetta);
- `DINO`: gli embedding di DINOv2;
- `DINO_MEDIA`: la media degli embedding di DINOv2;
- `PIX`: i pixel grezzi.

Gli iperparametri sono tarati su 8 semi separati e poi congelati; la valutazione usa 20 semi. La misura è il punteggio di Brier sugli animali mai visti (più basso è meglio).

## Primo giro · L'occhio è il collo di bottiglia?

| Chi impara (N = 8 incontri) | Caratteristiche vere | DINOv2 | Pixel |
|---|---|---|---|
| Sola frequenza | 0,188 | 0,188 | 0,188 |
| Sistema 1 a ensemble di piccole reti | 0,202 | 0,200 | 0,207 |
| **Sistema 1 "corpo a fungo"** | **0,174** | **0,175** | 0,184 |
| Regressione logistica | 0,196 | 0,199 | 0,211 |
| k-NN | 0,185 | 0,182 | 0,190 |
| MLP | 0,184 | 0,189 | 0,190 |

- **L'occhio non è il collo di bottiglia.** Con DINOv2 ogni metodo fa quanto con la percezione perfetta, e le sonde lineari mostrano che DINOv2 codifica le caratteristiche (R² da 0,52 a 0,92).
- **Il Sistema 1 a ensemble fallisce:** fa quanto il suo controllo rimescolato.
- **Il "corpo a fungo" è il migliore di tutti,** rivali classici compresi. È ispirato al centro di apprendimento degli insetti: un codice sparso casuale fisso, con la paura scritta in un'unica uscita dedicata e aggiornata da un errore simile alla dopamina.
- **Il trauma da un solo evento fallisce per tutti** (solo osservando; quando l'agente agisce, vedi [E9](E9_corpo.md)): un morso forte dopo sei incontri sicuri non supera mai la soglia della paura.

**L'apprendista ideale.** Un apprendista bayesiano che sa solo che *le regole riguardano 1-2 caratteristiche con una soglia* (310 ipotesi) arriva a 0,105 dopo 8 incontri e a 0,017 dopo 32. Gli apprendisti generici restano al livello della sola frequenza anche dopo 32 incontri. L'informazione quindi c'era. Mancava un apprendista che **cercasse ipotesi semplici**: è il sistema esplicito a regole del modello COVIS (Ashby e colleghi, 1998).

![Apprendista ideale](../../figures/e8_ideal_learner.svg)

## Secondo giro · Due scenari, due sistemi, un arbitro

Due mondi, con 20 semi ciascuno:

- **A, "somiglianza":** il pericolo cala con la distanza da un prototipo, come la paura dell'amigdala;
- **B, "regole":** il pericolo segue una regola esplicita.

Tre sistemi in gara:

- un **Sistema 1** a corpo di fungo;
- un **Sistema 2** che valuta ipotesi di regola sugli assi PCA o ICA dell'occhio;
- un **arbitro COVIS** che pesa i due sistemi in base ai loro errori recenti, senza sapere in quale mondo si trova.

![Due sistemi](../../figures/e8_two_systems.svg)

| Brier, N = 8 / 32 | Sola frequenza | k-NN | Sistema 1 | Sistema 2 (ICA) | Arbitro COVIS |
|---|---|---|---|---|---|
| A, somiglianza | 0,230 / 0,244 | 0,250 / 0,227 | **0,132 / 0,121** | 0,150 / 0,248 | 0,137 / 0,171 |
| B, regole | 0,205 / 0,171 | 0,198 / 0,162 | 0,180 / 0,155 | **0,173** / 0,202 | 0,174 / **0,156** |

**Criteri fissati prima.**
- **A1** (il Sistema 1 batte i rivali e ordina il pericolo con Spearman ≥ 0,3): non passa. Batte nettamente la frequenza e il k-NN (p ≈ 1e-6), ma ordina male i gradi di pericolo (Spearman 0,11).
- **A2** (trauma da un solo evento): non passa. +0,086, meglio del k-NN (+0,041, p = 0,007) ma sotto la soglia di 0,15.
- **B1** (il Sistema 2 batte la frequenza e il Sistema 1): mancato per poco. Batte la frequenza (p = 5e-5) e chiude il 44% della distanza dall'ideale, ma il vantaggio sul Sistema 1 non è significativo (p = 0,057).
- **C1** (l'arbitro resta entro 0,01 dal sistema migliore in entrambi i mondi): **passa.**

**Lettura.**
1. Il corpo a fungo è un buon Sistema 1: nel suo mondo quasi dimezza l'errore dopo 8 incontri.
2. Il Sistema 2 funziona con la percezione perfetta (0,018 dopo 32 incontri), ma con l'occhio reale **peggiora con più dati** (da 0,173 a 0,202). Le caratteristiche vere non stanno su assi PCA o ICA separati, e un'ipotesi quasi giusta diventa troppo sicura di sé.
3. **Il collo di bottiglia attuale è avere le dimensioni percettive ("colore", "taglia") come assi separati.** Nel cervello queste dimensioni si formano e si pesano con l'esperienza (attenzione dimensionale, come nel modello ALCOVE di Kruschke).
4. L'arbitro COVIS è il pezzo più promettente per un sistema che deve funzionare con ogni tipo di stimolo: sceglie da solo di quale sistema fidarsi.

## Prossimi passi (non avviati)
- Assi percettivi imparati senza esiti, dalle variazioni naturali.
- Un Sistema 2 tollerante al rumore.
- Un apprendimento proporzionale all'intensità dell'esito, così che un solo evento forte possa creare una paura.

## Come si lancia (CPU)
```bash
cd experiments/e8_perception
python banca.py banca_dino.npz
python tara.py banca_dino.npz hp.json
python p1.py banca_dino.npz ris
python p2.py banca_dino.npz ris2
```
