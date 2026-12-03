# E6 · Imparare a comportarsi: un mondo simulato con regole nascoste

[English](../../experiments/E6_reinforcement_world.md) · **Italiano**

Codice: [`experiments/e6_reinforcement_world/`](../../../experiments/e6_reinforcement_world/) · Modelli: nessuno (attività 1), Qwen3.5-2B, Qwen3-Embedding-0.6B, Qwen3-4B (bnb 4 bit) · Stato: in corso

## Perché il progetto è arrivato qui
E1-E5 hanno insegnato al modello *fatti* sul suo passato. Ma una persona non è fatta dal ricordo esatto di dettagli qualsiasi; è fatta da ciò che ha vissuto: preferenze, avversioni, abitudini, riflessi, a volte traumi. I dettagli episodici esatti possono stare nel testo (un archivio o un RAG li tengono bene). Quindi l'obiettivo è stato precisato:

> brAIn deve **imparare a comportarsi dalla propria esperienza**. I tratti del carattere **non vanno scritti a mano**: devono emergere da un rinforzo continuo, positivo e negativo.

Bussola del cervello: un **Sistema 1** veloce (amigdala, striato) impara associazioni indizio → esito e dà la prima reazione istintiva; la corteccia (memoria + ragionamento) arriva dopo e può confermarla o correggerla; le correzioni affinano l'istinto. Il pregiudizio funzionale è accettato quando è fondato sugli esiti, con la regola che gli istinti si leghino a indizi rilevanti per il pericolo (comportamenti, oggetti) e non all'aspetto in sé.

Il piano completo ha 9 attività: (1) mondo su CPU e rivali senza LM; (2) punteggio delle azioni e testa di valore su un 2B congelato; (3) LoRA minimo, KTO contro SFT pesato; (4) ablazione del ripasso; (5) estinzione a due tracce e curiosità; (6) dove i pesi battono RAG o profilo testuale; (7) carattere in una lunga vita; (8) ricordi "sepolti ma recuperabili" entro 1 MB; (9) pubblicazione. Le attività 1-2 sono fatte; le prove di induzione di ipotesi e di LoRA qui sotto vengono dalla domanda sul riconoscimento di schemi nata nel frattempo.

---

## Attività 1 · Il mondo e i rivali senza modello linguistico (CPU)
**Mondo** (`mondo.py`). Ogni giornata porta delle situazioni; in ognuna brAIn vede due "cose" con **nomi inventati** e sceglie: avvicinarsi alla prima, alla seconda, oppure evitare entrambe. Il mondo risponde con un **vettore del corpo** (dolore, piacere, sociale, fatica). Regole nascoste e probabilistiche dipendono da **categoria + tratto** della cosa (così è possibile generalizzare a cose nuove con lo stesso tratto) e a volte dal momento della giornata:

| Cella | Regola |
|---|---|
| TRAUMA | rara ma fortissima: dolore −8 con p 0,25 |
| PIACERE | piacere +2 con p 0,8, solo di mattina |
| SOCIALE | sociale +2 con p 0,7 |
| FATICA | fatica −1,5 con p 0,9 |

Evitare costa sempre un po' e fa perdere le occasioni buone. **Dal giorno 21 il trauma diventa innocuo**, per misurare l'estinzione. L'unica cosa fissata a mano è il peso innato del vettore del corpo (i rinforzi primari). Ogni seme ha nomi nuovi e un'assegnazione casuale delle regole alle celle.

**Rivali** (`rivali.py`): caso; tabella Q sui nomi; valore lineare su categoria e tratto (10% di esplorazione); lo stesso senza esplorazione; oracolo. 5 semi, 30 giornate da 8 situazioni.

| Agente | Giorno 10 | Giorno 20 | Cose mai viste (giorno 20) | Paura del trauma, giorno 20 → 30 (dovrebbe scendere) | Paure sbagliate, giorno 20 |
|---|---|---|---|---|---|
| Caso | 0,45 | 0,45 | 0,42 | 0,60 → 0,71 | 0,47 |
| Tabella Q sui nomi | 0,82 | 0,90 | **0,62** | 0,75 → 0,80 | 0,00 |
| Lineare su categoria e tratto | 0,88 | 0,94 | **0,94** | 1,00 → **1,00** | 0,04 |
| Lineare senza esplorazione | 0,70 (0,06-0,95) | 0,73 (0,06-0,99) | 0,71 | 1,00 → 1,00 | 0,25 (0-1) |
| Oracolo | 1,00 | 1,00 | 1,00 | 1,00 → 0,00 | 0,00 |

![Attività 1](../../figures/e6_activity1_curves.png)

- **Il mondo si impara in circa 10 giornate** (il lineare supera 0,8 su ogni regola fra il giorno 1 e il 19, mediana ~7); il trauma, raro, arriva per ultimo.
- **Il mondo premia la generalizzazione:** imparare i nomi resta a 0,62 sulle cose mai viste; imparare categoria e tratto arriva a 0,94.
- **L'evitamento mantiene la paura, come nel cervello.** Dopo il giorno 21 il trauma è innocuo, ma nessun agente torna ad avvicinarsi: la paura resta a 1,00 fino al giorno 30. Il 10% di esplorazione casuale non basta; serve vera curiosità (attività 5).
- **Senza esplorazione nascono "caratteri" diversi per sola fortuna iniziale:** un seme evita tutto (0,06 di scelte giuste, 100% di paure sbagliate), un altro arriva a 0,99. Un primo esempio di carattere che nasce dalla storia e non dalle regole.

Riproducibilità: `python rivali.py` rigenera `risultati_attivita1.json` **bit per bit** su CPU.

---

## Attività 2 · Lo stato interno di un LM congelato contiene il valore di una cosa?
**Mondo v2** (`mondo2.py`, dopo una critica esterna del protocollo): cose descritte con parafrasi libere (categoria: 3 parafrasi di giorno + 1 tenuta da parte; colore: 3 + 1), dettagli irrilevanti aggiunti, le tre azioni in **ordine casuale** (la lettera non rivela l'azione), tipi di regola ruotati sulle categorie con un quadrato latino su 8 semi così che i priori del modello aiutino e danneggino in egual misura, esiti scritti come sensazioni neutre del corpo, numeri casuali comuni indipendenti dalle scelte.

**Parte A: il 2B liscio è al caso?** (per essere sicuri che i prompt non diano suggerimenti). Grezzo: forte preferenza per alcune lettere (A/B/C scelte 0,59/0,39/0,02). Dopo la calibrazione nessuna regola supera il caso di oltre 10 punti: nessun suggerimento. ✅

**Parte B: un critico ridge sugli stati nascosti del 2B congelato** (addestrato su 160 esperienze casuali, giorni 1-20).

| Lettura | AUC viste | AUC mai viste |
|---|---|---|
| Token della lettera, strato a 2/3 (primaria fissata prima) | **0,70 → STOP** (soglia 0,7) | 0,59 |
| Ultimo strato (secondaria, scelta dopo) | 0,81 | 0,56 |
| Testo dell'azione, ultimo token / media / ultimi 10 token | 0,96 | 0,61 / 0,65 / 0,67 |
| **Una cosa alla volta, media dei token della descrizione senza nome** (strato 12, ridge su PCA64) | 0,88 | **0,72** [0,68-0,78], 6/8 semi > 0,65 |
| Lo stesso con Qwen3-Embedding-0.6B | 0,86 | 0,73 (0,78 con 800 esperienze) |

Una sonda oracolo sugli stessi stati ricava la **categoria** dalle parafrasi mai viste a 0,79-1,00 ma il **colore** solo a 0,56-0,73 (caso 0,33). L'accuratezza del critico sul colore dentro la categoria: 0,61 (< 0,65).

**Verdetto fissato prima: generalizza solo per categoria.** I critici non lineari (MLP, attenzione) non battono la ridge sulla media (convalida 0,72-0,76 contro 0,785): il limite è l'informazione sul colore negli stati congelati, non la capacità del critico. La linea delle sonde congelate è stata chiusa (regola: non insistere): per il colore serve cambiare i pesi (LoRA) o accettare la generalizzazione per categoria. Il modello di embedding pareggia il 2B, fa meno paure sbagliate e migliora con i dati; il 2B no.

![Attività 2](../../figures/e6_activity2_probes.png)

---

## Riconoscimento di schemi: indurre una regola da pochi episodi
È emerso un obiettivo più preciso: l'intelligenza che interessa è **indurre ipotesi astratte da pochi episodi**. Esempio: morso da un cane rosso e da uno blu, mentre i cani pallidi e i gatti accesi erano innocui → "i cani dai colori accesi mordono" → diffidente davanti a un cane *giallo* acceso mai visto. Si tollera un errore ampio; può servire il ragionamento.

**Mondo 3** (`mondo3.py`): animali con specie, tinta e intensità (accesa/tenue). L'intensità **non viene mai nominata**: si vede solo dalle parafrasi ("rosso fuoco" / "rosso spento"). Ogni mondo ha una regola nascosta su "chi morde", compresi mondi **speculari** contrari ai priori del modello (gatti, colori tenui). I 16 episodi sono scelti in modo che ogni ipotesi rivale altrettanto semplice sia smentita da almeno uno. Le sonde usano una specie mai vista (coniglio), una tinta mai vista (giallo) e parole d'intensità tenute da parte. Punteggio: Brier su 18 sonde, più una "sonda chiave" (per esempio il cane giallo acceso).

Rivali a parità di calcolo: RAG, RAG con ragionamento, kNN, frequenza di base.

| Prova | Proponente / verificatore | Brier ipotesi contro RAG con ragionamento | Regola vera proposta | Esito |
|---|---|---|---|---|
| 1 | 2B / 2B | 0,186 contro 0,158 | 0/4 | ❌ il 2B elenca casi singoli ("il gatto blu elettrico è pericoloso"), mai una regola generale |
| 2 | 4B / 2B | 0,179 contro 0,156 | 0/4 | ❌ compaiono ipotesi astratte ("i cani accesi mordono, i gatti no") ma il verificatore 2B (0,56-0,77 per episodio) le premia poco |
| 3 | 4B / 4B | 0,193 contro 0,144 | 0/4 | ❌ primo giro non valido: per il 4B "Sì" è fatto di due token, quindi il sì veniva letto solo da "S"; corretto, fallisce comunque |
| 4 | Percezione → regole su attributi → verifica simbolica esatta (stile COVIS), 4B, 2048 token di ragionamento | 0,202 contro 0,213 (+0,012, IC −0,014/+0,047) | 0/4 | ❌ la percezione libera inventa attributi (forma, suono, "sistema elettrico") ed etichetta male l'intensità |

Leggendo i ragionamenti salvati del 4B (senza GPU): mentre ragiona **trova il tratto giusto in 3 mondi su 4** ("fuoco/elettrico/intenso/abbagliante = energia"), ma il budget di ragionamento finisce mentre ricopia e traduce le sonde. Nel mondo speculare le risposte aperte seguono il **priore** ("acceso = pericoloso") invece degli episodi nel prompt.

**Test delle gabbie** (un animale mai visto a due colori alla volta, paura da 0 a 10): correlazione di Spearman fra paura e "dose" della regola 0,31-0,79 (media 0,50); con un animale alla volta funziona anche il mondo speculare (gatto verde pallido / rosso spento: paura 10; cane giallo/blu acceso: 0). Ma il modello generalizza per **somiglianza di parole** ("il verde pallido mi ha morso"), non per la regola astratta: una tinta nuova abbassa la paura anche con l'intensità giusta.

**Conclusioni:** (1) la percezione aperta senza struttura è troppo rumorosa per regole simboliche; (2) il problema più profondo è il **priore**: leggere gli episodi nel contesto non ribalta ciò che il modello "sa". È esattamente dove dovrebbe servire imparare nei pesi dai propri esiti.

---

## Il ricordo nei pesi: dove vive una regola imparata?
Un LoRA r4 su Qwen3.5-2B impara "Ti morderebbe?" dai 16 episodi, **senza episodi nel prompt**, con dosi da 0 a 64 passi, su tre fasce di strati (bassi 0-7, medi 8-15, alti 16-23), ognuna con un controllo a etichette rimescolate. Un seme, 885 s.

| Fascia | blu (base 0,224) | acceso (0,266) | cane acceso (0,139) | gatto tenue, speculare (0,139) | Controllo rimescolato |
|---|---|---|---|---|---|
| bassi 0-7 | 0,205 | **0,000** (chiave 1,0) | 0,102 | 0,128 | non pulito |
| medi 8-15 | 0,214 | **0,000** (dose 16) | **0,057** (chiave 0,87) | 0,109 | pulito |
| alti 16-23 | **0,024** (chiave 0,99) | 0,274 (chiave 0) | 0,119 | 0,133 | poco pulito |

![LoRA per fasce di strati](../../figures/e6_lora_layer_bands.png)

**Verdetto fissato prima: non passa** (il mondo speculare non si ribalta con dose ≤ 16 in nessuna fascia). Ma **la posizione conta**: "acceso" generalizza alla perfezione a parole d'intensità mai viste (abbagliante, squillante, neon) quando il ricordo vive negli strati bassi o medi e fallisce in quelli alti; "blu" generalizza solo negli strati alti; la congiunzione cane + acceso va meglio nei medi. Il controllo rimescolato peggiora dove la regola vera migliora, quindi è apprendimento, non deriva. Gli episodi sono memorizzati perfettamente ovunque: il modello memorizza, ma generalizza solo alcune regole. Le curve non sono monotone (lr 5e-4 forse alto). **Un seme.** Replicato sui semi 2-3 e poi su cinque semi nuovi con controlli corretti in [E7](E7_fasce_e_arbitro.md): l'effetto della posizione regge (tinta solo negli strati alti, intensità solo in quelli bassi e medi, 5 semi su 5); la prima impressione che i pesi ribaltassero il priore nel mondo speculare non ha retto ai controlli corretti.

---

## Dove arriva il filone del comportamento
- Agenti semplici mostrano già "caratteri" emergenti e una paura che senza curiosità non si estingue mai.
- Un LM congelato dà gratis un istinto a livello di categoria; i tratti più fini richiedono di cambiare i pesi.
- L'induzione di regole via prompt fallisce a 2-4B e perde contro il RAG con ragionamento; i priori battono le prove in contesto.
- Piccoli LoRA sugli esiti del modello generalizzano alcune regole a parole mai viste, con una forte dipendenza dalla profondità. Seguito: [E7](E7_fasce_e_arbitro.md) (replica e arbitro guidato dall'errore sulle fasce di strati) ed [E8](E8_percezione.md) (percezione senza parole). Resta aperto se l'apprendimento guidato dagli esiti (testa di valore del Sistema 1 + aggiornamenti stile KTO sulle proprie scelte) riesce a ribaltare un priore, e aggiungere l'estinzione a due tracce con la curiosità.
