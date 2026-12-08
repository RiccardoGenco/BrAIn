# Architettura

[English](../ARCHITECTURE.md) · **Italiano**

brAIn non è un modello unico ma un piccolo **sistema di moduli** attorno a un modello linguistico locale. Il modello linguistico fa la parte della corteccia: ragiona e contiene ciò che è già consolidato. Gli altri moduli fanno ciò che un modello linguistico da solo non sa fare: registrare subito gli episodi, ritrovarli, consolidarli nel sonno senza dimenticare e imparare dagli esiti delle proprie scelte.

Questo documento descrive il progetto **com'è dopo gli esperimenti** e tiene una breve traccia delle idee provate e abbandonate, perché le ragioni per cui sono fallite hanno dato forma al progetto attuale.

## La bussola
A ogni decisione: *come fa il cervello?* Non per copiare i neuroni, ma perché il cervello ha già risolto memoria, oblio e costo energetico con risorse limitate. La bussola si usa quando porta a un risultato misurato migliore e si lascia quando non lo fa.

Tre riferimenti scientifici:
- **Sistemi di apprendimento complementari** (McClelland, McNaughton e O'Reilly 1995; Kumaran, Hassabis e McClelland 2016): apprendimento veloce dei singoli episodi nell'ippocampo, apprendimento lento delle regolarità nella corteccia, ripasso nel sonno che mescola il nuovo con il vecchio.
- **Teoria dell'indicizzazione ippocampale** (Teyler e DiScenna 1986): l'ippocampo conserva un *indice* che punta alle tracce nella corteccia, non il contenuto; un indizio parziale riattiva l'intera traccia (completamento in CA3).
- **Temporal Context Model** (Howard e Kahana 2002): il tempo non è un timbro; ogni ricordo è codificato in un contesto che cambia lentamente, e l'ordine si ritrova riattivando i ricordi vicini.

## Tre scale di tempo
- **Veglia (secondi).** Rispondere, recuperare i ricordi utili, registrare ogni nuovo episodio. I pesi non cambiano.
- **Sonno (minuti, per ora avviato a mano).** Scegliere gli episodi, ripassarli, consolidarli in nuovi adattatori, autoverificarsi, accettare o tornare indietro.
- **Maturazione (settimane o mesi).** Cambiano le regole stesse dell'apprendimento: plasticità, strategie che funzionano, organizzazione della memoria. Non ancora costruita.

## I moduli

| Area del cervello | Ruolo nel cervello | Modulo di brAIn | Realizzazione | Prove |
|---|---|---|---|---|
| Ippocampo (indice) | Sa dove sono i pezzi di ogni ricordo | **Indice degli episodi** | Un embedding del contenuto per episodio (Qwen3-Embedding-0.6B, ~2 KB), fuori dai pesi; il giorno come indizio di contesto facoltativo | E5: 13/14 dentro una giornata, 14/26 al primo posto fra 291 |
| Traccia ippocampale nella corteccia | Conserva l'episodio | **Cassetto** | Un piccolo LoRA per episodio sul modello base, salvato su disco e caricato quando serve | E3: falsi ricordi 0,01 contro 0,38-1,28 |
| Completamento in CA3 | Il ricordo intero da un indizio parziale | **Sonno con indizi vari** | Ogni cassetto si addestra su ~9 indizi diversi: data/ora, domande scritte di notte, titolo, pezzi dei fatti | E5: fatti da 3/40 a 21/40 (0.6B), 40/40 (2B) |
| Replay nel sonno | Sposta gli episodi nella corteccia, mescolati ai vecchi | **Consolidatore** | Rivivere la giornata in ordine dentro il ragionamento, con confronto esplicito e parafrasi; ripasso generico contro l'oblio | E2, E4: ordine da 54% a 79-100% |
| Controllo della fonte (prefrontale) | Ricordare prima di giudicare; vissuto o sentito dire | **Ricostruzione cieca + etichetta della fonte** | La domanda sceglie il cassetto ma non entra mai nella ricostruzione; si consolidano solo gli episodi "vissuti" | E5: contaminazione da 4/20 a 0/20 |
| Scaffale (ricordo grezzo) | - | **Archivio di testo** | Il testo originale si tiene sempre; un cassetto potato si può ricostruire da lì | E3: 0,86 di racconto dallo scaffale |
| Amigdala, striato, dopamina | Valenza veloce, indizio → esito, errore di previsione della ricompensa | **Sistema 1** | "Corpo a fungo": codice sparso casuale sopra l'occhio, valori SARSA(λ), paura in un'uscita dedicata legata all'oggetto toccato | E8, E9: impara per somiglianza e agisce; la paura su tutta la scena diventa fobia |
| Ippocampo (che agisce) | Comportamento guidato dalla memoria prima che nascano le abitudini | **Memoria episodica + arbitro** | Miglior esito per situazione, con chiave vista + direzione della testa; agisce quando conosce la situazione, altrimenti agisce il corpo a fungo | E9: 1,00 contro 0,89 da sola, anche sui pixel di DINOv2 |
| Memoria implicita nella corteccia | Preferenze e abitudini senza ricordo esplicito | **Notte delle preferenze** | KTO sulle risposte votate del modello stesso, ancora KL al base, LoRA da 4,7 MB sugli MLP alti, rollback se deriva | E11: 0,88-0,93 contro ≤ 0,73 dei rivali testuali |
| Corteccia prefrontale | Ragionamento deliberato, correzione dell'istinto | **Corteccia** | Il modello base con il ragionamento, che legge il ricordo richiamato e la prima reazione del Sistema 1 | - |
| Memoria di lavoro | Pochi elementi attivi | **Lavagna** | Il prompt, con un budget piccolo e fisso | - |
| Rete di default | Modello di sé | **Identità** | Previsto: un nucleo di identità e un diario in prima persona scritto a ogni sonno | non costruito |

## Un giro di veglia
1. Arriva una domanda o un'esperienza.
2. Il **Sistema 1** dà una reazione veloce dai valori indizio → esito imparati (avvicinarsi, evitare, cautela).
3. L'**indice** trova gli episodi candidati per contenuto.
4. Il **cassetto** scelto ricostruisce l'episodio da un innesco neutro (o dal suo indizio data/ora), *senza vedere la domanda*.
5. La **corteccia** risponde con il ricordo pulito, la domanda e l'istinto davanti; può confermare o correggere l'istinto.
6. Il nuovo episodio va nel **buffer episodico** con il tempo, i segnali di importanza e l'etichetta della fonte.

## Un giro di sonno
1. **Scegliere** gli episodi. Era stata proposta un'importanza basata su sorpresa, sforzo di ragionamento e richiami; una prova con l'oracolo non ha mostrato vantaggi sul ripasso uniforme a questa scala (E5, passo 0), quindi per ora la scelta è uniforme.
2. **Ripassare** ogni episodio con indizi vari, e la giornata in ordine con rivivere, confronto e parafrasi; mescolare materiale di ripasso generico.
3. **Addestrare** un nuovo cassetto per episodio (e, nel filone del comportamento, aggiornare il Sistema 1 dagli esiti).
4. **Autoverifica** su indizi tenuti da parte e controlli di salute del modello (perplessità, aritmetica, quota di falsi "sì"); ritorno indietro se qualcosa si rompe.
5. Tenere il testo grezzo sullo scaffale.

## Livelli della memoria ("cassetti vicini e lontani")
- **RAM:** l'indice (un milione di episodi ≈ 2 GB).
- **SSD:** i cassetti, caricati uno alla volta in millisecondi. Oggi 20-42 MB l'uno (rank 16); l'obiettivo è ≤ 1 MB con rank più basso e meno strati.
- **Scaffale:** il testo grezzo, sempre.
- **Ricordi sepolti:** i ricordi non usati ridotti a succo + chiave, con il testo completo compresso su disco, e riesumati quando tornano la loro scena o un indizio forte. Provati nella vita di 10 giorni del corpo (E9: budget di 200 ricordi su ~710, nessuna perdita di comportamento, 3,4 KB per episodio) e usati nel prototipo ([`SISTEMA_V0.md`](SISTEMA_V0.md)). Scegliere *cosa* seppellire per importanza non ha dato vantaggi sulla sepoltura a caso a quella scala.

Vincolo duro: brAIn esiste per battere la ricerca in archivio in alcuni contesti. Un progetto che conserva 42 MB di pesi per 1 KB di testo non ci riesce, quindi lo spazio su larga scala va misurato prima di qualsiasi affermazione sulla scalabilità (vedi il test di scala in [`esperimenti/NON_FINITI.md`](esperimenti/NON_FINITI.md)).

## Modelli
- **Sviluppo:** Qwen3-0.6B e Qwen3-1.7B (regola di validità: test su ordine e confronti solo sull'1.7B con il ragionamento).
- **Corteccia e Sistema 1 attuali:** Qwen3.5-2B con LoRA (kernel veloci su Windows: `triton-windows`, `flash-linear-attention`).
- **Ragionatore / proponente / giudice:** Qwen3-4B a 4 bit (bitsandbytes). Qwen3-8B come giudice è stato provato e non era migliore.
- **Indice:** Qwen3-Embedding-0.6B.
- **Candidato per una corteccia più grande:** un modello denso da 9B a 4 bit con QLoRA, se ci sta; un mixture-of-experts da 30B in bf16 non entra nell'hardware così com'è.

## Idee provate e abbandonate
| Idea | Perché è stata lasciata | Dove |
|---|---|---|
| Orologio interno assoluto timbrato nei pesi | Il timbro si attacca alle parole; parafrasi a caso | E2 |
| Albero di LoRA per argomento (radice + rami + migrazione verso la radice) | I rami per argomento moltiplicano i falsi ricordi per 2-3; la radice "calda" ricorda poco | E3 |
| Fusione degli adattatori | Distrugge il modello | E3 |
| Chiave addestrata dentro il cassetto | Diventa una password fragile; la chiave deve stare fuori dai pesi | E5 |
| Chiavi di ricerca scritte dal LLM, BM25, embedding centrati sul giorno | Tutti peggiori di un semplice embedding del contenuto | E5 |
| Maestro esterno che scrive domande di notte (fase NREM) | Resa bassa, lento, filtro anti-fuga troppo severo | E4 |
| Ripasso pesato per importanza | Nessun vantaggio sull'uniforme anche con l'importanza vera | E5 |
| Un giudice sì/no per il "non è successo" | Misura plausibilità o familiarità, non la verità | E5 |
| Induzione di regole via prompt con modelli da 2-4B | Elenca casi, inventa attributi, vincono i priori | E6 |
| Addestrare i cassetti a rispondere "no" | Rifiutato per principio: è una scorciatoia sul test | E5 |
| L'ippocampo come premio per lo striato; abitudine guardando o rivivendo i successi nel sonno | Inganna o non si trasferisce; tre tentativi | E9 |
| Un hub hebbiano dei concetti sopra encoder congelati | Non meglio di una mappa lineare con le stesse coppie | E10 |
| Sonno con le riformulazioni del modello per imparare il significato | Nessun guadagno sul modello senza sonno sulle parafrasi mai viste | E10 |
| Fine-tuning supervisionato sulle risposte piaciute | Impara la forma, fa collassare il modello | E11 |

## Dove va il progetto
1. **Comportamento dall'esperienza** (il lavoro attuale): la notte delle preferenze dell'E11 su gusti più difficili, multipli e veri; il Sistema 1 che agisce in un browser isolato (il terrario); la paura legata in modo appreso all'oggetto toccato; il carattere in una lunga vita simulata, con prove di stress contro derive disfunzionali.
2. **Il significato tra le forme:** ancora aperto dopo l'E10; le candidate sono consolidare un'etichetta di concetto invece del testo grezzo, o lasciare il significato al ragionamento esplicito.
3. **Scala:** ≤ 1 MB per ricordo, compattazione dell'indice con un budget fisso, priorità che sale con l'uso.
4. **Ciclo completo:** un primo prototipo giorno → notte gira su un PC ([`SISTEMA_V0.md`](SISTEMA_V0.md)); ora va valutato con conversazioni vere.
5. **Identità e sogni:** un modello di sé stabile; una fase di sonno che genera scenari ipotetici, marcati come sognati e mai consolidati come fatti.
