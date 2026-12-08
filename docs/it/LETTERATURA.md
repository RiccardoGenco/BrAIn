# Letteratura e verifica della novità

[English](../RELATED_WORK.md) · **Italiano**

All'inizio del progetto è stata fatta una ricerca su arXiv, ACL Anthology, bioRxiv e GitHub, ripetuta man mano che arrivavano i risultati (ultimo aggiornamento dicembre 2026). Il giudizio qui sotto è volutamente prudente.

## Basi neuroscientifiche
- **Sistemi di apprendimento complementari:** McClelland, McNaughton e O'Reilly (1995); Kumaran, Hassabis e McClelland (2016).
- **Teoria dell'indicizzazione ippocampale:** Teyler e DiScenna (1986).
- **Temporal Context Model:** Howard e Kahana (2002).
- **Replay nel sonno contro l'oblio nelle reti artificiali:** Bazhenov e colleghi (2022).
- **Falsa memoria da suggestione:** il paradigma DRM e l'effetto di disinformazione, che spiegano i falsi "sì" dopo il sonno (E4) e hanno motivato la ricostruzione cieca (E5).
- **COVIS** (sistema esplicito di regole + sistema procedurale implicito nell'apprendimento di categorie), che ha ispirato la catena percezione → regola → verifica esatta di E6.

## Conoscenza nei pesi: conservare non è usare
- **Reversal curse** — Berglund e colleghi, 2023 ([2309.12288](https://arxiv.org/abs/2309.12288)).
- **Physics of Language Models 3.1** — Allen-Zhu e Li, 2023 ([2309.14316](https://arxiv.org/abs/2309.14316)): la conoscenza vista in una sola forma viene recitata, non usata. E1 l'ha ritrovato.
- **Synthetic continued pretraining** ([2409.07431](https://arxiv.org/abs/2409.07431)) e **Fine-tuning or retrieval?** — Ovadia e colleghi, 2023 ([2312.05934](https://arxiv.org/abs/2312.05934)): i fatti nuovi ed esatti si imparano meglio con la ricerca che con l'addestramento, a meno di presentarli in molte forme.
- **LoRA learns less and forgets less** — Biderman e colleghi, 2024 ([2405.09673](https://arxiv.org/abs/2405.09673)).
- **Apprendimento continuo:** EWC — Kirkpatrick e colleghi, 2017 ([1612.00796](https://arxiv.org/abs/1612.00796)); MEMIT — Meng e colleghi, 2022 ([2210.07229](https://arxiv.org/abs/2210.07229)).
- **Il tempo nei modelli linguistici:** sonde lineari del tempo (Gurnee e Tegmark, 2023), teste temporali, vettori del tempo, prefissi con l'anno. Riguardano tutti gli anni assoluti di entità famose viste molte volte, mai episodi personali nuovi o l'ordine dentro una giornata, il che è coerente con il fallimento dell'orologio assoluto di E2.

## Architetture di memoria per i LLM
- **Generative Agents** ([2304.03442](https://arxiv.org/abs/2304.03442)): punteggio dei ricordi per recenza + importanza + pertinenza.
- **EM-LLM** ([2407.09450](https://arxiv.org/abs/2407.09450)): segmentazione degli eventi basata sulla sorpresa.
- **HippoRAG** ([2405.14831](https://arxiv.org/abs/2405.14831)): ricerca ispirata all'ippocampo.
- **MemoryLLM** ([2402.04624](https://arxiv.org/abs/2402.04624)), **Larimar** ([2403.11901](https://arxiv.org/abs/2403.11901)), **Titans** ([2501.00663](https://arxiv.org/abs/2501.00663)): moduli di memoria dentro il modello o accanto.
- **Miscele e librerie di adattatori:** LoraHub ([2307.13269](https://arxiv.org/abs/2307.13269)), Arrow / libreria di LoRA ([2405.11157](https://arxiv.org/abs/2405.11157)), Branch-Train-MiX ([2403.07816](https://arxiv.org/abs/2403.07816)); le parti difficili sono instradamento e fusione, in linea con E3.
- **Thousand Brains Project** ([2412.18354](https://arxiv.org/abs/2412.18354)): un'architettura modulare ispirata al cervello.

## Sonno e consolidamento nei pesi (2025-2026)
- **Consolidamento nei pesi** delle conversazioni con LoRA e molte domande e risposte parafrasate per fatto ([2605.24657](https://arxiv.org/abs/2605.24657)).
- **Do language models need sleep?** ([2605.26099](https://arxiv.org/abs/2605.26099)).
- **Discovery by Dreaming** ([2607.16256](https://arxiv.org/abs/2607.16256)).
- Consolidamento sui fatti **MCT** (Li e Goyal, ACL 2025) e consolidamento con linee del tempo datate **PAM** (2026): adattati come rivali in E4.
- **Pan, Hahami, Siegelmann e Sompolinsky (eLife, 2026):** LoRA sparso per episodio (rank 2 mascherato su una matrice MLP a circa un terzo della profondità), instradamento winner-take-all con un embedding separato, ricerca interna e replay a blocchi nel modello base. **È il lavoro più vicino** e rende non nuovi i cassetti per episodio (E3); qui è usato come progetto di riferimento. I loro problemi aperti (cosa ripassare, ritiro degli adattatori, tempo, falsi ricordi) coincidono con quelli di brAIn.
- Diverse repository amatoriali fanno addestramento notturno su ricordi personali; nessuna misura l'ordine nel tempo o i falsi ricordi.

## Comportamento, azione e preferenze (E9-E11)
- **Episodic control** — Blundell e colleghi, 2016 ([1606.04460](https://arxiv.org/abs/1606.04460)): il miglior esito ricordato per ogni stato, l'agente simile a un ippocampo dell'E9.
- **Controllo ippocampale, prefrontale e striatale:** Lengyel e Dayan (2007), "Hippocampal contributions to control: the third way"; Daw, Niv e Dayan (2005), arbitraggio fra sistemi in base all'incertezza. Motivano l'arbitro ippocampo → abitudine dell'E9.
- **Cellule di direzione della testa** (Taube, Muller e Ranck, 1990): la chiave propriocettiva che ha risolto l'aliasing percettivo nell'E9.
- **Cellule concetto** (Quian Quiroga e colleghi, 2005): l'ispirazione dell'hub dei concetti dell'E10.
- **KTO** — Ethayarajh e colleghi, 2024 ([2402.01306](https://arxiv.org/abs/2402.01306)): la perdita di preferenza con singole etichette buono/cattivo usata nell'E11.
- **L'allineamento personalizzato dal feedback individuale** è un campo attivo; l'E11 ne è un piccolo esempio. Il suo taglio specifico è consolidare ogni notte i 👍/👎 sulle risposte del modello stesso, confrontandoli direttamente con un profilo scritto ogni notte e con il RAG, anche in contesto lungo.

## Prodotti
I prodotti di memoria (Mem0, Zep/Graphiti con un grafo bitemporale, Letta con un agente che lavora nel "sonno", la memoria di ChatGPT) tengono la memoria fuori dai pesi. I prodotti che aggiornano i pesi lo fanno per migliorare un compito, non per ricordare la vita di un utente. Il settore si sta muovendo verso "memoria esterna → pesi durante il riposo", che è dove si colloca brAIn.

## Cosa c'è di nuovo in brAIn e cosa no
**Non è nuovo**
- Consolidare le conversazioni nei pesi durante una fase di "sonno".
- Adattatori per episodio con instradamento tramite embedding (Pan e colleghi, 2026).
- La distanza fra conoscenza conservata e usabile; il bisogno di ragionamento esplicito sui fatti nei pesi.

**Non trovato altrove finora**
1. Un sonno che **rivive la giornata in sequenza** dentro il ragionamento, per ritrovare l'**ordine relativo** di episodi personali conservati nei pesi su parafrasi mai viste (E2, E4).
2. Il confronto **orologio assoluto contro ordine relativo**, con il risultato negativo dell'orologio (E2).
3. L'osservazione che dopo questo sonno **il ricordo si sposta nel canale del ragionamento** (E4).
4. La **ricostruzione cieca** misurata come difesa contro la contaminazione dei ricordi nei pesi da parte della domanda (E5).
5. Un resoconto sistematico e controllato del perché i giudici sì/no falliscono sul "non è successo" per i ricordi nei pesi (E5).

**Giudizio:** novità moderata, di combinazione e di applicazione, su prove piccole. Il rivale più vicino per l'uso pratico non è il semplice RAG ma un archivio datato più un profilo testuale riscritto ogni notte. L'E11 ha battuto questo rivale su un gusto simulato (2 semi); batterlo con un utente vero, su più gusti, è l'obiettivo concreto.
