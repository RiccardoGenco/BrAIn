# E5 · Indice episodico, cassetti, "non è successo" e ricostruzione cieca

[English](../../experiments/E5_episodic_index.md) · **Italiano**

Codice: [`experiments/e5_episodic_index/`](../../../experiments/e5_episodic_index/) (sonno e diari nella cartella principale, indice e giudici in `indice/`) · Modelli: Qwen3-0.6B, Qwen3-1.7B, Qwen3.5-2B; giudici Qwen3-4B / 8B (4 bit), mDeBERTa-v3 NLI; indice Qwen3-Embedding-0.6B

È la linea di lavoro più lunga. Passa dal *provare un'idea* al *costruire una memoria che funziona*: trovare l'episodio giusto senza la data, aprire il suo cassetto con una domanda nuova, richiamarlo senza contaminazione e (ancora irrisolto) dire "questo non è mai successo".

## Dati: un diario sintetico più ricco
Diario V: 24 giornate, **291 episodi** (circa 13 al giorno, 7 dei quali fuori dalla routine), scritto secondo una specifica (`diario2/SPEC_DIARIO.md`) con routine, persone ricorrenti, abitudini ed eventi "mai accaduti" preparati per i test. È incluso anche un secondo diario (T) scritto con la stessa specifica. Le domande di prova sono scritte a mano **senza data né ora e con parole diverse dal testo dell'episodio**.

## Passo 0 · Sonno pesato per importanza (negativo)
Ripassare più spesso gli episodi importanti aiuta? Con l'importanza vera come oracolo, contro un ripasso uniforme, su Qwen3-0.6B senza ragionamento:

| Condizione | Ricordo A / B / C | Ordine | "Sì" a eventi mai accaduti |
|---|---|---|---|
| Nessun sonno | 50% / 46% / 40% | 46% | 100% |
| RAG, 3 episodi recuperati | 73% / 69% / 77% | 45% | 89% |
| Ripasso uniforme | 57% / 52% / 49% | 49% | 100% |
| Oracolo dell'importanza | 56% / 52% / 47% | 43% | 100% |

Oracolo − uniforme: −1,6 punti (IC95 −8,2/+4,8) → **regola di stop fissata prima raggiunta**. Una diagnosi ha mostrato che i ricordi erano conservati ma recuperabili solo con il ragionamento, e che l'indizio della data scivolava verso i momenti di routine: un problema di *accesso*, non di *conservazione*. Con circa 20 episodi in un cassetto per giornata, il giorno 8 ricorda 16 fatti su 20 ma i giorni 9 e 10 solo 1-2: interferenza dentro lo stesso cassetto. **Decisione: un cassetto per episodio.**

## Passo 1 · Una chiave addestrata dentro il cassetto (negativo)
Una piccola chiave imparata dentro ogni cassetto per indirizzarlo si comporta come una password fragile. Una revisione da più prospettive ha concluso che la chiave deve stare **fuori dai pesi**, come nella teoria dell'indicizzazione ippocampale (Teyler e DiScenna), dove l'ippocampo conserva un *indice* che punta alle tracce nella corteccia invece del contenuto.

Con un cassetto per episodio e un indice data/ora la prova arrivava a **20/20 fatti (16/20 sulle parafrasi)** contro 3/20 di un cassetto per giornata. Ma la data stava anche nella domanda, il che non è realistico. Da qui il passo successivo.

## Passo 2 · Un indice senza date
26 domande scritte a mano (giorni 8-9), insieme di tutti i 291 episodi, caso al primo posto = 0,3%.

| Metodo | Primo posto / primi 3 (291 episodi) | Primo posto se il giorno è noto | MRR |
|---|---|---|---|
| BM25, solo testo | 1 / 5 | 13 | - |
| BM25 + chiavi scritte da un LLM (1.7B) | 6 / 8 | 15 | - |
| Embedding + BM25 + chiavi (RRF) | 12 / 15 | 19 | 0,56 |
| Embedding centrato sul giorno | 8 / 16 | 23 | 0,48 |
| Solo chiavi | 3 / 6 | 9 | 0,20 |
| **Embedding, solo testo (Qwen3-Embedding-0.6B)** | **14 / 20** | **24/26** | **0,67** |

L'obiettivo fissato prima (70% al primo posto, 85% nei primi 3) **non è raggiunto** (54% / 77%), ma è vicino; con il giorno come indizio di contesto debole si arriva al 92%. Lezioni: conta l'embedder, non le chiavi. Le chiavi scritte dal modello, BM25 e la centratura sul giorno *peggiorano* la ricerca per significato. Lo 0.6B non sa scrivere chiavi (ricopia l'episodio). Fra i 7 episodi di una giornata l'embedding sceglie quello giusto **13 volte su 14**. Ogni chiave pesa circa 2 KB, quindi un milione di episodi sta in circa 2 GB di RAM.

![E5 indice](../../figures/e5_index.png)

## Passo 3 · Aprire il cassetto con una domanda nuova: il sonno con indizi vari
I vecchi cassetti addestrati solo con l'indizio data/ora non si aprono senza: interrogati senza data rispondono in modo generico ("Per misurare lo zucchero nel sangue devi seguire questi passaggi...") e usarli per dare un punteggio alla domanda *peggiora* l'indice (AUC 0,54-0,55).

**Sonno con indizi vari** (come il completamento in CA3): ogni cassetto impara 9 indizi diversi: 3 con data/ora, domande scritte di notte dall'1.7B, un titolo e pezzi dei fatti. Le domande di prova non sono mai state usate nel sonno. Ragionamento acceso, 14 domande vere del giorno 9, nessuna data.

| Prova | Fatti ricordati | Episodio riconosciuto |
|---|---|---|
| Vecchi cassetti (solo data/ora), cassetto giusto | 3/40 | 7/14 |
| **Nuovi cassetti, cassetto giusto** | **21/40** | **12/14** |
| **Nuovi cassetti, cassetto scelto dall'indice** | **21/40** | **11/14** |
| Nuovi cassetti, cassetto sbagliato (7 domande) | 0/20 | racconta il proprio episodio 1/7 |

Replica su tre giornate e due semi:

| Serie | Fatti (cassetto giusto) | Episodio riconosciuto | Cassetto sbagliato: fatti / racconta il proprio episodio |
|---|---|---|---|
| giorno 9, seme 1 | 21/40 (53%) | 12/14 | 0/20 / 1/7 |
| giorno 9, seme 2 | 19/40 (48%) | 10/14 | 0/20 / 5/7 |
| giorno 8, seme 1 | 26/40 (65%) | 8/12 | 0/20 / 4/6 |
| giorno 10, seme 1 | 35/48 (73%) | 11/14 | 0/24 / 2/7 |

**Il risultato regge** (48-73% dei fatti, 67-86% degli episodi). Il cassetto sbagliato non dà mai i fatti richiesti ma spesso racconta con sicurezza il proprio episodio (12/27).

### Una corteccia più grande: Qwen3.5-2B
Stesso sonno (40 passi, r16, lr 2e-4, indizi vari), giornata 9 completa:

| | Qwen3.5-2B | Qwen3-0.6B |
|---|---|---|
| Fatti sulle domande vere, cassetto giusto | **40/40** | 21/40 |
| L'indice senza data sceglie il cassetto giusto | 13/14 | 13/14 |
| Secondi per risposta · VRAM in prova | 52 s · 3,6 GB | 76 s · 1,2 GB |
| Sonno per cassetto · VRAM · disco | ~3,5 min · 5,8-6,3 GB · **42 MB** | ~4 min · 2,5 GB · ~20 MB |

Con il 2B il ricordo diventa completo (+48 punti). Il prezzo è lo spazio su disco per cassetto, ed è il motivo del test di scala.
Note tecniche: `triton-windows` + `flash-linear-attention` portano un passo di sonno da 1,11 s a 0,28 s; su Windows l'allocatore di PyTorch riservava 14,5 GB di memoria condivisa con 5,9 GB in uso, risolto con `torch.cuda.set_per_process_memory_fraction(0.95)` e il gradient checkpointing.

![E5 cassetti](../../figures/e5_drawers.png)

## Passo 4 · "Questo non è mai successo" (problema aperto)
La domanda: interrogato su un evento mai accaduto (per esempio "l'operazione al ginocchio" quando l'episodio parlava di un'operazione di cataratta), il sistema sa dire di no? Ogni approccio è stato provato contro un criterio fissato prima (di solito AUC > 0,8 e al massimo 1 ricordo vero rifiutato su 14) e soprattutto contro un **controllo senza il ricordo**, che smaschera i giudici che misurano solo quanto una frase è plausibile.

| Approccio | Numero chiave | Esito |
|---|---|---|
| Familiarità: somiglianza massima con l'indice, con soglia | fuori tema separati (AUC 0,93-1,00); mai accaduti col lessico del giorno a caso (0,39-0,57) | ❌ |
| Probabilità della domanda secondo il cassetto | AUC 0,54, cassetto giusto primo 2/14 | ❌ |
| Controllo lessicale dei dettagli sul testo richiamato | AUC 0,42 (gli eventi mai accaduti usano le parole del giorno e sembrano *più* coperti) | ❌ |
| NLI (mDeBERTa-xnli) | 0,59 | ❌ |
| Giudice 1.7B | 0,74, ma **0,73 senza il ricordo**: il ricordo non aggiunge nulla (0,54 tolta la plausibilità) | ❌ |
| Affinità domanda-ricordo (probabilità cassetto contro base) | 0,78 contro 0,80 di un controllo lessicale banale; perde il 35% dei ricordi veri | ❌ |
| Porta della fonte / porta dell'attributo (ricordare per rifiutare) | 0,47-0,84 su gruppi minuscoli / 0,58-0,60 | ❌ |
| Grande LLM proprietario come giudice alla cieca | non accetta mai un evento falso (0/15) ma accetta solo 17/40 veri, perché il richiamo dello 0.6B è incompleto | tetto ~0,70 |
| Giudici Qwen3-4B e 8B (4 bit) | AUC 0,74 / 0,72; l'8B rifiuta quasi tutto e si appoggia alla plausibilità (0,78 senza ricordo) | ❌ |
| Cassetti 2B + giudice 4B, giornata intera | ricordo 40/40, ma 11/20 mai accaduti accettati (8/10 di quelli "vicini") | ❌ |
| Giudice v2 (prompt neutro, "Sì" letto per intero) | falsi accettati da 11/20 a 3/20, ma solo 8/14 veri accettati; instabile se si scambiano le opzioni | ❌ |
| Risposta naturale: il 2B base risponde con il ricordo nel contesto | veri confermati 11/14, falsi accettati 9/20, correzioni 2/10 | ❌ |

Tre errori trovati nel giudice, tutti a favore del "sì": il prompt mostrava la domanda con il dettaglio falso; la formulazione era indulgente; e "Sì" veniva letto solo dal primo token ("Sì" = "S" + "ì" nel tokenizer di Qwen). Senza testo di ricordo il giudice dice raramente sì; il sì compare appena c'è *qualunque* testo di ricordo, anche dal cassetto sbagliato.

**Conclusione:** con modelli da 0,6-4B il "non è successo" è un **limite noto** di questa architettura, documentato invece che forzato. Una scorciatoia allettante, addestrare i cassetti a rispondere "no", è stata rifiutata perché supererebbe il test senza risolvere il problema.

## Passo 5 · Ricostruzione cieca (positivo)
Diagnosi da E4 e dal passo 4: la domanda **contamina la ricostruzione**. Quando un cassetto legge "...e hai comprato le siringhe per l'insulina?", ricostruisce l'episodio con le siringhe dentro.

Principio di progetto adottato: **la domanda sceglie il cassetto, ma non entra mai nella ricostruzione del ricordo** (indizio cieco), più un'etichetta della fonte che separa il materiale *vissuto* da quello *raccontato* (si consolidano solo gli episodi vissuti). È il modo in cui il cervello limita la suggestione: prima si ricorda, poi si confronta con l'indizio.

Prova a tre bracci: 44 domande del giorno 9 (14 vere, 10 mai accadute, 20 "stesso ruolo": un elemento vero con un contenuto falso), cassetti 2B, 3 campioni per ricostruzione, valutazione alla cieca di un grande LLM su 132 casi, stesso risponditore (2B base senza ragionamento).

| Braccio | Ricordo contaminato | Vere confermate | Mai accadute: accetta / corregge / "non ricordo" | Stesso ruolo: accetta / corregge / "non ricordo" |
|---|---|---|---|---|
| A: il cassetto legge la domanda | 4/20 | 12/14 | 3 / 3 / 4 | 12 / 5 / 3 |
| B: innesco generico | **0/20** | 12/14 | 2 / 3 / 5 | 9 / 9 / 2 |
| C: indizio data/ora dall'indice | **0/20** | 12/14 | 2 / 3 / 5 | 9 / 9 / 2 |

Fatti veri conservati nel ricordo: 114/120 in tutti i bracci.

**Verdetto (fissato prima): zona grigia.** Il ricordo è pulito (contaminazione da 4/20 a 0/20) e i fatti veri restano (95%). Gli eventi falsi accettati nella risposta finale scendono da 15/30 a 11/30 (−27%; il criterio era −30%), e le correzioni salgono da 5 a 9. Il collo di bottiglia rimasto è il risponditore, che vede ancora la domanda falsa; il passo successivo è un confronto esplicito fra il ricordo pulito e la domanda.

![E5 cieca](../../figures/e5_blind_reconstruction.png)

## Cosa stabilisce E5
- La memoria che funziona è: **indice per contenuto fuori dai pesi (~2 KB per episodio) → cassetto per episodio addestrato con indizi vari → ricostruzione cieca → risposta**. È lo schema ippocampale: un indice nell'ippocampo, una traccia nella corteccia, il completamento da un indizio parziale, il ricordo prima del confronto.
- Il punto debole è il controllo della verità ("non è successo"), che nel cervello dipende da un controllo della fonte prefrontale maturo; i modelli piccoli non lo forniscono.
- Il punto di costo è il disco: 20-42 MB per cassetto per circa 1 KB di testo. Un sistema di memoria che vuole battere il RAG deve misurarlo su larga scala prima di promettere qualcosa.

## File principali
Dati in `indice/`: `domande_indice.json` (domande scritte a mano), `chiavi_*.json` (chiavi del LLM), `prova_*.json` (repliche), `cieca*_*.json` e `naturale_*.json` (casi valutati alla cieca con le loro chiavi), `affermazioni_mano.json`. Script: `indice_senza_data.py`, `sonno_indizi.py`, `q35_giorno.py`, `ricostruzione_cieca.py`, `controllo_dettagli.py`, `giudice_coerenza.py`, `giudice_v2.py`, `affinita.py`, `porta_fonte.py`, `porta_attributo.py`, `bivio_giudice.py`, `risposta_naturale.py`.
