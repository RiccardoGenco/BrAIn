# E3 · I cassetti della memoria: un adattatore grande, rami per argomento o uno per episodio?

[English](../../experiments/E3_memory_drawers.md) · **Italiano**

Codice: [`experiments/e3_drawers/`](../../../experiments/e3_drawers/) · Modello: Qwen3-0.6B · 3 semi (1234, 1235, 1236), circa 60 minuti di GPU ciascuno

## Domande
1. Dividere i ricordi in più adattatori riduce la confusione fra giornate simili, rispetto a un adattatore unico?
2. Un indice sa scegliere l'adattatore giusto?
3. I ricordi sopravvivono se spostati in un adattatore "radice" condiviso, o in un "cassetto lontano" (adattatore potato, testo tenuto sullo scaffale)?

Il progetto iniziale era un **albero di adattatori LoRA**: una radice sempre accesa più rami per argomento, con i ricordi usati spesso che migrano verso la radice (un analogo software della mielinizzazione). Questo esperimento è nato per verificarlo.

## Protocollo
- **Dati.** 16 giornate sintetiche in 4 aree (cucina, lavoro, sport, viaggi). Le giornate della stessa area si somigliano apposta, perché la confusione vera nasce fra giornate simili.
- **11 condizioni:** nessun sonno; un adattatore per tutto (rank 32); un ramo per area (rank 8 ciascuno, stessi parametri totali); un adattatore per episodio (rank 2 ciascuno, 16 × r2 = r32); rami scelti da un indice con e senza data; rami che nascono da soli (k-means e una regola "schema o novità" con un vivaio per gli episodi nuovi); una radice riaddestrata con i ricordi "caldi"; fusione dei rami (somma o media); un ramo potato recuperato dallo scaffale.
- **Dose equa.** Ogni adattatore si addestra finché ha davvero memorizzato il suo materiale (4 epoche, 30-600 passi), così nessuna condizione perde perché allenata meno.
- **Cosa si può misurare.** Le prove sono senza ragionamento sullo 0.6B, che risponde a caso alle domande "prima o dopo" anche con il diario davanti (vedi E2). Qui valgono solo tre misure: **racconto esatto** della giornata, **falsi ricordi** (eventi di altri giorni inseriti nel racconto) e **ramo giusto scelto**.
- Criterio fissato prima: i rami per argomento devono battere l'adattatore unico di almeno +10 punti.

## Corse scartate prima di avere numeri validi
Tenute nella repository come prova:
- `risultati_e4_s1234_run1_sottoallenato/`: adattatori sotto-allenati (lr 1e-4, loss 0,3-0,7), racconto ≈ 0.
- `risultati_e4_s1234_run2_stop_sbagliato/`: il criterio di arresto guardava anche il testo di ripasso e fermava l'adattatore unico prima che imparasse.
- `risultati_e4_s1236_interrotto/`: seme 1236 interrotto e rifatto da zero. Il seme 1235 è stato rivalutato da capo con numeri identici (la valutazione è deterministica).

## Risultati
Media dei tre semi, i singoli semi fra parentesi. Valori 0-1; i falsi ricordi sono il numero medio per racconto.

| Condizione | Racconto esatto | Falsi ricordi | Ramo giusto |
|---|---|---|---|
| Diario nel prompt (tetto) | 0,90 (0,85 / 0,88 / 0,96) | 0 | - |
| Nessun ricordo | 0 | 0 | - |
| Un adattatore per tutto | 0,32 (0,38 / 0,29 / 0,29) | 0,38 (0,44 / 0,60 / 0,10) | - |
| Un ramo per area, ramo giusto | 0,38 (0,33 / 0,35 / 0,44) | **1,28** (1,23 / 1,38 / 1,25) | - |
| Un ramo per area, indice con data | 0,37 (0,33 / 0,35 / 0,42) | 1,28 | **0,95** (0,99 / 0,93 / 0,93) |
| Indice senza data (solo testo) | 0,12 | 0,39 | 0,56 (0,64 / 0,62 / 0,41) |
| **Un adattatore per episodio** | **0,56** (0,50 / 0,56 / 0,60) | **0,01** (0 / 0 / 0,02) | - |
| Radice riaddestrata con i ricordi "caldi" | 0,10 | 0,42 | - |
| Rami fusi (somma o media) | 0 | - | - |
| Ramo potato, testo recuperato dallo scaffale | 0,86 (0,92 / 1,00 / 0,67) | 0 | - |
| Rami nati da soli (k-means), scelti dall'indice | 0,33 | 1,18 | - |

Il danno al modello è alto: la perplessità passa da 19 a circa 37-52 con gli adattatori, e la somma dei rami rompe del tutto il modello (4.600-8.500).

![E3](../../figures/e3_drawers.png)

## Cosa significa
- **Raggruppare per argomento peggiora le cose.** I rami per argomento ricordano quanto un adattatore unico ma producono 2-3 volte più falsi ricordi: mettere insieme giornate simili le fa scontrare. Il criterio di +10 punti non è raggiunto.
- **Un adattatore per episodio elimina i falsi ricordi** (zero in ogni corsa) e ricorda meglio (+12, +27 e +31 punti sull'adattatore unico nei tre semi; negli ultimi due l'intervallo di confidenza è sopra lo zero). È ciò che fa l'ippocampo con la *separazione degli schemi*: tiene distinti episodi quasi uguali.
- **La data è la chiave del cassetto** (93-99% di ramo giusto con la data, 41-64% senza). In seguito è stata sostituita da un indice per contenuto (E5), perché le domande vere contengono raramente una data.
- **Fondere gli adattatori non funziona**, e una radice addestrata con i ricordi usati spesso ricorda poco: la "mielinizzazione" così com'era va ripensata.
- **Il cassetto lontano funziona:** un ramo potato con il testo recuperato dallo scaffale conserva il ricordo quasi quanto il diario nel prompt.
- **I rami possono nascere da soli:** l'assegnazione "schema o novità" ritrova le 4 aree senza errori.

## Conseguenza per il progetto
L'albero di rami per argomento è stato abbandonato. Il progetto è passato a **ricordi separati per episodio**, scelti da un indice, con il testo originale sullo scaffale come rete di sicurezza. È anche ciò che suggerisce la teoria dei sistemi complementari: è l'ippocampo a separare gli episodi, non la corteccia a raggrupparli. La stessa idea è stata poi pubblicata in modo indipendente con LoRA sparsi per episodio (Pan e colleghi, eLife 2026), che ora è un riferimento.

## File
`riepilogo.json` per seme (tutte le misure per condizione, anche divise fra ricordi caldi, tiepidi e freddi), `risposte.json` (tutte le risposte), `sonni.json` (registro dell'addestramento di ogni adattatore), `dati.json` (le giornate generate).
