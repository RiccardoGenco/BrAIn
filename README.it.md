# brAIn

[English](README.md) · **Italiano**

**Un piccolo cervello software che viene cambiato da ciò che vive. Di giorno registra le esperienze, di notte le consolida nei pesi durante il "sonno"; l'obiettivo è che sviluppi preferenze, avversioni, riflessi e abitudini a partire dalle conseguenze delle proprie azioni, non da regole scritte a mano.**

Gli assistenti di IA di oggi non vivono: leggono appunti. I loro pesi sono fissi, e quando sembrano ricordarsi di te è perché qualcuno ha passato loro un foglio di note prima della risposta. brAIn esplora l'alternativa su un PC da gioco, con una sola domanda come bussola: *come lo fa il cervello?*

brAIn è un diario di ricerca aperto, non un prodotto. Tutti gli esperimenti di questa repository sono stati eseguiti su un solo PC da gioco (una RTX 4060 con 8 GB di VRAM, 16 GB di RAM) con piccoli modelli aperti (Qwen3-0.6B, Qwen3-1.7B, Qwen3.5-2B, Qwen3-4B a 4 bit). Ogni prova è descritta con la sua ipotesi, il protocollo, un criterio di successo fissato *prima* di lanciarla, il risultato e il suo significato. I fallimenti sono riportati con la stessa cura dei successi, perché gran parte di ciò che il progetto ha imparato viene da lì.

<p align="center">
  <img src="docs/figures/e3_drawers.png" width="92%" alt="Un adattatore per episodio elimina i falsi ricordi">
</p>

---

## Indice

1. [I risultati in breve](#i-risultati-in-breve)
2. [Perché questo progetto](#perché-questo-progetto)
3. [L'architettura in un'immagine](#larchitettura-in-unimmagine)
4. [Gli esperimenti](#gli-esperimenti)
5. [Confronto con i rivali](#confronto-con-i-rivali)
6. [Cosa non ha funzionato](#cosa-non-ha-funzionato)
7. [Limiti](#limiti)
8. [Come riprodurre](#come-riprodurre)
9. [Struttura della repository](#struttura-della-repository)
10. [Come si conduce la ricerca](#come-si-conduce-la-ricerca)
11. [Cosa c'è di nuovo e cosa no](#cosa-cè-di-nuovo-e-cosa-no)
12. [Stato e prossimi passi](#stato-e-prossimi-passi)

---

## I risultati in breve

| # | Domanda | Risultato | Esito |
|---|---|---|---|
| E1 | Una sola "notte" di addestramento LoRA basta a mettere nei pesi gli eventi di una giornata? | Dopo il sonno 5 giornate su 5 raccontate nell'ordine esatto (0/5 prima), anche con domande mai viste | ✅ il ricordo entra nei pesi |
| E2 | Il modello sa poi *usare* quel ricordo, per esempio "cosa è venuto prima?" | Sonno semplice: 45-48% (caso). **Sonno che "rivive" la giornata: 86-100%** con le frasi originali, 45-67% con parafrasi mai viste. Un "orologio interno" che timbra ogni ricordo fallisce (il timbro si attacca alle parole) | ✅ rivivere funziona, ❌ orologio interno |
| E3 | Un adattatore per tutto, uno per argomento o uno per episodio? | **Un adattatore per episodio: 0,56 di racconto esatto e 0,01 falsi ricordi per racconto**, contro 0,32 / 0,38 dell'adattatore unico e 0,38 / 1,28 dei rami per argomento (3 semi) | ✅ gli episodi vanno tenuti separati |
| E4 | Quale modo di dormire ritrova meglio l'ordine? | Rivivere + confronto esplicito + parafrasi: **79%**, contro 54% del rivivere semplice e 60-62% dei metodi della letteratura adattati (MCT, PAM) | ⚠️ +25 punti, p = 0,07 (2 notti) |
| E5 | Si trova e si apre il "cassetto" giusto senza la data? | Indice per contenuto: episodio giusto 13/14 dentro una giornata, 14/26 al primo posto fra 291 episodi. **Sonno con indizi vari: fatti ricordati da 3/40 a 21/40** (replicato 48-73% su 3 giorni e 2 semi); con Qwen3.5-2B **40/40** | ✅ indice fuori dai pesi, completamento dentro |
| E5 | La domanda contamina il ricordo richiamato? | **Ricostruzione cieca** (la domanda sceglie il cassetto ma non entra mai nel richiamo): ricordi contaminati **da 4/20 a 0/20**, fatti veri conservati (114/120) | ✅ richiamo pulito, ⚠️ la risposta finale accetta ancora qualche evento falso |
| E5 | Il sistema sa dire "questo non è mai successo"? | Sei approcci (familiarità, controllo lessicale, NLI, giudici 1.7B/4B/8B, affinità) tutti a un'AUC ≤ 0,74, e i controlli mostrano che misurano soprattutto la plausibilità | ❌ problema aperto, documentato |
| E6 | In un mondo simulato con regole nascoste, l'esperienza plasma il comportamento e generalizza? | Rivali senza modello linguistico: tabella Q sui nomi 0,62 sulle cose mai viste, lineare sui tratti 0,94; il solo evitamento conserva la paura per sempre. Lo stato di un 2B congelato generalizza solo per categoria (0,72). Induzione di regole via prompt: 0 regole vere su 4, e il priore del modello batte gli episodi nel prompt | ⚠️ il comportamento va imparato nei pesi |
| E7 | Dove vive nella rete una regola imparata dagli esiti? | LoRA di rango 4 su una fascia di strati: **le regole sulla tinta si imparano esattamente solo negli strati alti, quelle sull'intensità solo nei bassi e medi (5 semi su 5)**. Un **arbitro** che pesa le fasce con il loro errore sugli episodi vissuti batte ogni scelta fissa (Brier 0,175 contro 0,234; controllo con errori rimescolati 0,290; 20 mondi) | ✅ la posizione conta, ⚠️ deboli regole composte e parafrasi |
| E8 | Può imparare da immagini invece che da parole? | L'"occhio" DINOv2 non è il collo di bottiglia. Un **Sistema 1 "corpo a fungo"**, ispirato agli insetti, quasi dimezza l'errore in un mondo di somiglianze (0,132 contro 0,230 della sola frequenza); un **Sistema 2** a ipotesi aiuta sulle regole; un **arbitro COVIS** resta entro 0,01 dal sistema migliore in entrambi i mondi senza sapere in quale si trova. Osservando soltanto, nessun metodo impara la paura da un solo evento | ✅ due sistemi + arbitro |
| E9 | Cosa succede quando agisce, con un corpo che prova dolore? | In un mondo MiniGrid con la lava il corpo a fungo diventa una politica (100% nel mondo vuoto). **La paura da un solo evento si impara, ma diventa una fobia**: niente più morti nella lava, ma 0% di successo. Estinzione e segnale di sicurezza da soli non la curano; legare la paura a ciò che l'azione tocca quasi sì (0,53, lava -77%, esplorativo). **La memoria episodica, un ippocampo, è la migliore (0,89)** | ⚠️ la paura deve discriminare |

**Il punto aperto più importante, detto chiaramente:** in nessun esperimento l'apprendimento nei pesi ha ancora battuto il rivale serio più semplice, cioè lo stesso modello che legge i propri ricordi come testo e ci ragiona sopra (nell'E6 ha vinto il rivale, Brier 0,156 contro 0,179). Mostrare un caso in cui vincono i pesi, a parità di calcolo, è il prossimo traguardo.

Ogni numero rimanda a un resoconto completo in [`docs/it/esperimenti/`](docs/it/esperimenti/), e ogni grafico viene rigenerato dai file dei risultati con [`scripts/make_figures.py`](scripts/make_figures.py) e [`scripts/make_svg_figures.py`](scripts/make_svg_figures.py).

<p align="center">
  <img src="docs/figures/e7_arbiter.svg" width="49%" alt="E7 arbitro">
  <img src="docs/figures/e8_two_systems.svg" width="49%" alt="E8 due sistemi">
</p>

<p align="center">
  <img src="docs/figures/e2_order_accuracy.png" width="48%" alt="E2 ordine">
  <img src="docs/figures/e5_blind_reconstruction.png" width="50%" alt="E5 ricostruzione cieca">
</p>

---

## Perché questo progetto

I modelli linguistici non imparano dalla propria esperienza. I loro pesi vengono fissati prima dell'uso, e tutti i prodotti di "memoria" di oggi tengono i ricordi *fuori* dal modello:

1. **Tutto nel prompt.** Funziona finché il contesto non si riempie.
2. **Ricerca in un archivio (RAG).** Va bene per i fatti esatti, male quando la domanda non somiglia alle parole salvate o quando la risposta è una regolarità sparsa in tanti episodi ("di solito cosa faccio il martedì?").
3. **Un profilo riscritto.** Un riassunto testuale aggiornato ogni tanto e sempre presente nel prompt.

In tutti e tre i casi il modello legge appunti, non ricorda. Cambiare i pesi con un piccolo addestramento (LoRA) oggi costa poco anche su una sola scheda video, ma restano tre ostacoli: l'**oblio catastrofico**, la distanza fra **ricordare e usare** un ricordo (la *reversal curse* e i suoi parenti) e i **falsi ricordi**.

Il cervello risolve gli stessi tre problemi con risorse limitate, quindi brAIn ha una sola bussola: *a ogni scelta, chiedersi come fa il cervello*. Non per copiare i neuroni, ma perché il cervello ha già trovato compromessi che funzionano fra velocità, stabilità e costo.

Il punto di partenza è la teoria dei **sistemi di apprendimento complementari** (McClelland, McNaughton e O'Reilly, 1995; Kumaran, Hassabis e McClelland, 2016): un ippocampo veloce che registra subito i singoli episodi, una corteccia lenta che ne estrae le regolarità, e un ripasso durante il sonno che sposta i primi nella seconda mescolandoli con i ricordi vecchi per non dimenticare.

---

## L'architettura in un'immagine

```mermaid
flowchart LR
    subgraph DAY["Veglia (secondi)"]
        Q[Domanda / esperienza] --> IDX[Indice ippocampale<br/>~2 KB di embedding per episodio]
        IDX -->|sceglie il cassetto| DR[Cassetto dell'episodio<br/>LoRA sul modello base]
        DR -->|ricostruzione cieca<br/>la domanda non entra| MEM[Episodio richiamato]
        MEM --> CTX[Corteccia: il modello base risponde<br/>con ricordo + domanda]
        Q --> S1[Sistema 1<br/>istinto veloce dagli esiti passati]
        S1 --> CTX
        Q --> BUF[Buffer episodico<br/>testo + tempo + importanza + fonte]
    end
    subgraph NIGHT["Sonno (minuti)"]
        BUF --> SEL[Scelta degli episodi]
        SEL --> REP[Ripasso: rivivere la giornata in ordine<br/>+ indizi vari + ripasso del vecchio]
        REP --> TRAIN[Addestra nuovi cassetti / Sistema 1]
        TRAIN --> TEST[Autoverifica e ritorno indietro]
        TEST --> DR
        TEST --> S1
    end
    BUF -.->|il testo originale resta sullo scaffale| SHELF[(Archivio di testo)]
```

Il progetto completo, con la corrispondenza fra moduli e aree del cervello e le ragioni di ogni scelta, è in [`docs/it/ARCHITETTURA.md`](docs/it/ARCHITETTURA.md). In breve:

| Cervello | brAIn | Stato |
|---|---|---|
| Ippocampo (indice) | Un piccolo vettore di contenuto per episodio, fuori dai pesi | Provato (E5) |
| Traccia ippocampo-corteccia | Un piccolo "cassetto" LoRA per episodio | Provato (E3, E5) |
| Completamento da indizio parziale (CA3) | Cassetti addestrati nel sonno con indizi parziali diversi | Provato (E5) |
| Replay nel sonno | Rivivere la giornata in ordine, mescolata a materiale vecchio | Provato (E1, E2, E4) |
| Controllo della fonte | La domanda sceglie il cassetto ma non entra nella ricostruzione; etichetta "vissuto" o "raccontato" | Provato (E5) |
| Amigdala e striato (Sistema 1) | "Corpo a fungo": codice sparso casuale, paura scritta in un'unica uscita dedicata, errore simile alla dopamina; diventa una politica quando agisce | Funziona in parte (E8, E9): impara per somiglianza e agisce, ma la paura da un solo evento diventa fobia |
| Ippocampo (imparare ad agire in fretta) | Memoria episodica: il miglior esito ricordato per ogni situazione | Il miglior agente nel corpo (E9, 0,89) |
| Sistema a regole prefrontale (Sistema 2) | Ipotesi semplici (1-2 caratteristiche) valutate sugli esiti | Funziona sulle caratteristiche vere; fallisce sugli assi percettivi mescolati (E8) |
| Arbitraggio fra sistemi | Arbitro stile COVIS e arbitro sulle fasce di strati LoRA, guidati dall'errore di ciascuna parte | Provato (E7, E8) |
| Neocorteccia (imparare dagli esiti) | Piccolo LoRA per fascia di strati su Qwen3.5-2B | Provato (E7): la posizione conta |
| Corteccia visiva | DINOv2-small come occhio congelato | Provato (E8): sufficiente |
| Corteccia prefrontale (linguaggio) | Il modello base ragiona su ciò che viene richiamato | Modello base |

---

## Gli esperimenti

Ogni esperimento ha una pagina con ipotesi, protocollo, criteri fissati prima, tabelle complete dei risultati, errori trovati lungo la strada e conclusioni.

| Pagina | Domanda | Modelli | Tempo GPU |
|---|---|---|---|
| [E1 · Il primo sonno](docs/it/esperimenti/E1_primo_sonno.md) | Un ricordo entra nei pesi dopo una notte? | Qwen3-0.6B | minuti |
| [E2 · Il tempo e il rivivere](docs/it/esperimenti/E2_tempo_e_rivivere.md) | Orologio interno o rivivere la sequenza? | Qwen3-0.6B, 1.7B | ~3 h |
| [E3 · I cassetti della memoria](docs/it/esperimenti/E3_cassetti.md) | Un adattatore, rami per argomento o un adattatore per episodio? 11 condizioni, 3 semi | Qwen3-0.6B | ~3 h |
| [E4 · Modi di dormire](docs/it/esperimenti/E4_modi_di_dormire.md) | Varianti del rivivere contro metodi della letteratura (MCT, PAM) | Qwen3-1.7B | ~10 h |
| [E5 · Indice e cassetti episodici](docs/it/esperimenti/E5_indice_episodico.md) | Indice senza data, sonno con indizi vari, "non è successo", ricostruzione cieca | Qwen3-0.6B, Qwen3.5-2B, giudici fino a 8B | ~15 h |
| [E6 · Imparare a comportarsi](docs/it/esperimenti/E6_mondo_e_rinforzo.md) | Mondo simulato con regole nascoste: l'esperienza plasma il comportamento e generalizza? | nessun LM, Qwen3.5-2B, Qwen3-4B | ~5 h + CPU |
| [E7 · Fasce di strati e arbitro](docs/it/esperimenti/E7_fasce_e_arbitro.md) | Dove vive una regola imparata dagli esiti, e un arbitro può scegliere gli strati? | Qwen3.5-2B | ~12 h |
| [E8 · Percezione](docs/it/esperimenti/E8_percezione.md) | Imparare da immagini: occhio DINOv2, Sistemi 1 e 2, arbitro COVIS | DINOv2-small | CPU |
| [E9 · Un corpo che agisce](docs/it/esperimenti/E9_corpo.md) | Azione, dolore e paura da un solo evento in un mondo MiniGrid con la lava | nessun LM | CPU |
| [Progettati, non lanciati](docs/it/esperimenti/NON_FINITI.md) | Abitudini, quattro lobi della memoria, test di scala | - | - |

<p align="center">
  <img src="docs/figures/e5_drawers.png" width="95%" alt="E5 cassetti">
</p>

---

## Confronto con i rivali

brAIn ha senso solo se batte qualcosa di ragionevole. I rivali usati finora:

| Rivale | Dove | Risultato |
|---|---|---|
| **Diario nel prompt** (limite massimo dell'uso in contesto) | E1-E4 | 90-100% sull'ordine; sempre il tetto. Dopo il sonno che rivive, i pesi di brAIn ci si avvicinano con le frasi originali (86-100%) ma non con le parafrasi (45-67% contro 93%) |
| **Nessun sonno / modello liscio** | tutti | ~50% (caso) sull'ordine; 0/5 nel racconto |
| **Sonno sui fatti stile MCT** (adattato da Li e Goyal, ACL 2025) | E4 | 60% sull'ordine contro 79% di rivivere + confronto + parafrasi |
| **Linee del tempo datate stile PAM** (adattato) | E4 | 62% sull'ordine, il danno al modello più alto (perplessità 16,8 contro 13,5) |
| **Un solo LoRA per tutti i ricordi** | E3 | 0,32 di racconto esatto e 0,38 falsi ricordi, contro 0,56 / 0,01 per episodio |
| **Rami per argomento (miscela di adattatori)** | E3 | 0,38 di racconto ma 1,28 falsi ricordi: mettere insieme giornate simili le fa scontrare |
| **Ricerca lessicale (BM25), chiavi scritte da un LLM** | E5 | 1-6 / 26 al primo posto contro 14 / 26 di un embedding del contenuto |
| **Tabella Q sui nomi, modello lineare sui tratti, oracolo** (senza LM) | E6 | 0,62 / 0,94 / 1,00 sulle cose mai viste |
| **RAG e RAG con ragionamento, kNN, frequenza di base** | E6 | Il RAG con ragionamento ha battuto ogni braccio di induzione di ipotesi (Brier 0,144-0,213) |
| **Modello di embedding come critico** (Qwen3-Embedding-0.6B) | E6 | Pari con il 2B congelato (0,73 contro 0,72 sulle parafrasi mai viste), meno paure sbagliate |
| **Fasce fisse, tutti gli strati, media semplice** | E7 | 0,234 / 0,265 / 0,196 contro 0,175 dell'arbitro guidato dall'errore |
| **Regressione logistica, k-NN, MLP, apprendista bayesiano ideale** | E8 | Il Sistema 1 a corpo di fungo è il migliore fra gli apprendisti generici; l'ideale (0,017 dopo 32 incontri) mostra quanto manca ancora |
| **Caso, Q tabellare, SARSA(λ) lineare, memoria episodica** | E9 | Memoria episodica migliore (0,89 nel mondo con la lava); fungo 0,69 senza dolore, 0,00 con la paura da un solo evento |
| **Profilo testuale riscritto ogni notte** | previsto | Secondo la letteratura il rivale più duro; non ancora provato |

<p align="center">
  <img src="docs/figures/e4_relive_variants.png" width="70%" alt="E4 varianti del rivivere">
</p>

---

## Cosa non ha funzionato

Gran parte del valore di questo diario sta nei risultati negativi. L'elenco completo, con le cause, è in [`docs/it/LEZIONI.md`](docs/it/LEZIONI.md). I principali:

- **Un orologio interno nei pesi.** Insegnare al modello a "timbrare" ogni ricordo con il suo momento funziona sulle frasi dell'addestramento ed è a caso sulle parafrasi: il timbro si attacca alle parole, non al ricordo (E2).
- **Raggruppare i ricordi per argomento.** I rami per argomento moltiplicano i falsi ricordi per 2-3 (E3).
- **Fondere gli adattatori.** Sommare o mediare i cassetti distrugge il modello (perplessità nell'ordine delle migliaia) (E3).
- **Una piccola chiave addestrata dentro il cassetto.** Diventa una password fragile; la chiave deve stare fuori dai pesi, come nella teoria dell'indicizzazione ippocampale (E5).
- **Dire "non è mai successo".** Familiarità, copertura lessicale, NLI, giudici da 1.7B a 8B e affinità domanda-ricordo falliscono tutti, oppure si spiegano con la sola plausibilità della frase (E5). Il sonno stesso *provoca* i falsi "sì", perché la domanda contamina la ricostruzione (E4): da qui il principio della ricostruzione cieca.
- **Indurre regole astratte con il prompt.** I modelli da 2B e 4B elencano casi singoli invece di regole, inventano attributi quando devono percepire, e in un mondo "speculare" seguono il loro priore ("acceso = pericoloso") invece delle prove nel prompt (E6).
- **Un'affermazione troppo ottimistica.** Un primo LoRA sembrava ribaltare il priore del modello in un mondo "speculare" in 2 semi su 3. Un controllo rimescolato conservava 14 esiti su 16 e i risultati erano scelti fra le dosi migliori. Con controlli che rompono la regola su 5 semi nuovi l'affermazione non ha retto ed è stata ritirata (E7).
- **Un ensemble di piccole reti come Sistema 1.** Fa quanto il suo controllo rimescolato: la paura sparsa nei pesi non funziona, quella in un'uscita dedicata sì (E8).
- **La paura da un solo evento, in due modi.** Osservando soltanto, nessun apprendista impara una paura da un unico evento forte (E8). Agendo, la paura legata a tutta la scena si impara subito ma si allarga anche al varco sicuro e paralizza l'agente: una fobia (E9). Estinzione e segnale di sicurezza da soli non la curano.
- **Un criterio mal posto.** Il primo criterio sulla lava misurava episodi che cadevano ancora nell'esplorazione casuale, quindi tutti gli agenti sembravano uguali; è stato corretto nel secondo giro (E9).
- **Scorciatoia rifiutata.** Addestrare i cassetti a dire "no" avrebbe superato il test senza risolvere il problema, e non è stato fatto.

---

## Limiti

- **Scala piccola.** 5-24 giornate sintetiche, fino a 291 episodi, da 3 a 20 semi, mondi sintetici. Basta per orientare la ricerca, non per affermare un risultato in pubblico.
- **Dati sintetici.** I diari sono generati con argomenti ben separati; le conversazioni vere saranno più difficili. I diari sintetici sono in italiano.
- **I modelli piccoli ragionano male.** Lo 0.6B conserva i ricordi ma spesso non li sa usare; per questo sono state introdotte regole di validità (per esempio i test sull'ordine solo con l'1.7B con ragionamento).
- **Spazio per ricordo.** Un cassetto di rank 16 sul 2B occupa 42 MB su disco per circa 1 KB di testo. Su larga scala non è accettabile; ogni affermazione sulla scalabilità va prima misurata (test di scala progettato, non ancora lanciato).
- **Dettagli esatti.** I pesi tengono il senso, non il numero preciso; il testo originale resta sullo scaffale.
- **Dimenticare un ricordo** dentro pesi condivisi è ancora un problema di ricerca; i cassetti per episodio rendono la cancellazione banale ma costano spazio.

---

## Come riprodurre

### Hardware e software
- Una GPU NVIDIA con 8 GB di VRAM (tutte le prove su una RTX 4060 con Windows 11). L'attività 1 di E6 e i grafici girano su CPU.
- Python 3.11 o successivo e i pacchetti di [`requirements.txt`](requirements.txt). Su Windows, `triton-windows` e `flash-linear-attention` accelerano Qwen3.5 (un passo di sonno da 1,11 s a 0,28 s).
- I modelli non sono inclusi. Si scaricano da Hugging Face in `models/` (oppure si impostano `BRAIN_MODELLI` / `BRAIN_2B`): `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3.5-2B`, `unsloth/Qwen3-4B-bnb-4bit`, `Qwen/Qwen3-Embedding-0.6B`.

### Prove veloci (CPU, minuti)
```bash
pip install -r requirements.txt
# E6 attività 1: mondo simulato + rivali senza LM; riproduce risultati_attivita1.json bit per bit
cd experiments/e6_reinforcement_world && python rivali.py
# Rigenera tutti i grafici
cd ../.. && python scripts/make_figures.py && python scripts/make_svg_figures.py
# Prova a secco di qualunque script GPU su un "Qwen3" minuscolo e casuale (nessun download)
python tools/make_dummy_qwen.py models/
```

### Esperimenti su GPU
Si lanciano dalla cartella principale della repository (oppure si imposta `BRAIN_DIR`). Ogni pagina di esperimento riporta i comandi esatti, i tempi e la VRAM; per esempio:
```bash
python experiments/e1_first_sleep/esperimento1.py
python experiments/e3_drawers/esperimento3.py --fase tutto --seme 1234
python experiments/e5_episodic_index/indice/sonno_indizi.py --fase sonno --giorno 9 --seme 1
python experiments/e5_episodic_index/indice/sonno_indizi.py --fase prova --giorno 9 --seme 1
python experiments/e6_reinforcement_world/lora_mondo3.py
```
Va lanciato un solo lavoro GPU alla volta. Gli script salvano ogni cassetto appena addestrato, così un'interruzione ne fa perdere al massimo uno.

> **Nota sulla lingua.** Il codice è stato scritto durante la ricerca con nomi e commenti in italiano, e i diari sintetici e le risposte dei modelli sono in italiano. La documentazione esiste in italiano e in inglese; [`experiments/README.md`](experiments/README.md) contiene un breve glossario italiano-inglese dei termini usati nel codice.

---

## Struttura della repository

```
README.md / README.it.md   questa pagina, in inglese e in italiano
docs/                      documentazione in inglese
docs/it/                   la stessa documentazione in italiano
  ARCHITETTURA.md          il progetto ispirato al cervello e le sue ragioni
  LEZIONI.md               risultati negativi ed errori di metodo
  METODO.md                come si progettano, rivedono e giudicano gli esperimenti
  LETTERATURA.md           lavori precedenti e verifica della novità
  esperimenti/             un resoconto dettagliato per esperimento
docs/figures/              generati da scripts/make_figures.py
experiments/
  e1_first_sleep/          codice + risultati grezzi (JSON)
  e2_time_relive/
  e3_drawers/              3 semi + le corse scartate, tenute come prova
  e4_relive_compare/
  e5_episodic_index/       diari sintetici, indice, cassetti, giudici, ricostruzione cieca
  e6_reinforcement_world/  mondi simulati, rivali, sonde, induzione di ipotesi, LoRA
  e7_layer_arbiter/        LoRA per fascia di strati (5 semi), mondo generico, arbitro guidato dall'errore
  e8_perception/           immagini sintetiche, occhio DINOv2, Sistemi 1 e 2, arbitro COVIS (CPU)
  e9_body/                 corpo in MiniGrid: azione, dolore, sede della paura, memoria episodica (CPU)
  unfinished/              progettati ma non lanciati: abitudini, lobi, test di scala
scripts/make_figures.py     grafici PNG per E2-E6
scripts/make_svg_figures.py grafici SVG per E7-E9 (nessuna libreria grafica necessaria)
tools/                     modello minuscolo casuale per le prove a secco su CPU
```

---

## Come si conduce la ricerca

Il metodo conta quanto i risultati, ed è descritto in [`docs/it/METODO.md`](docs/it/METODO.md). In breve:

- **Prima il tetto.** Prima di provare un ricordo si misura cosa fa il modello con la stessa informazione nel prompt. Se lì fallisce, il test misura il ragionamento, non la memoria.
- **Criteri fissati prima.** Le soglie di successo e fallimento sono scritte nel protocollo e lo script stampa il verdetto.
- **Revisione critica prima delle ore di GPU.** Ogni protocollo viene attaccato da un revisore indipendente (con un pre-mortem) prima di partire; molti errori sono stati trovati così.
- **Revisioni di progetto da più prospettive.** Per le scelte difficili le proposte vengono scritte alla cieca da cinque punti di vista (neuroscienziato, ingegnere, esploratore, esperto di memoria, esperto di ML), poi unite in ibridi e infine criticate.
- **Controlli che possono smentire il risultato.** Mondi con regole rimescolate, giudici senza il ricordo, rivali lessicali, controlli sulla sola plausibilità.
- **Non insistere.** Una linea di lavoro che fallisce due volte il suo criterio viene chiusa e documentata.

---

## Cosa c'è di nuovo e cosa no

La ricerca nella letteratura e nel codice (arXiv, ACL, bioRxiv, GitHub, fino a dicembre 2026) è riassunta in [`docs/it/LETTERATURA.md`](docs/it/LETTERATURA.md).

**Non è nuovo:** consolidare le conversazioni nei pesi durante una fase di "sonno"; LoRA sparsi per episodio con instradamento tramite embedding (Pan, Hahami, Siegelmann e Sompolinsky, eLife 2026, il lavoro più vicino e qui usato come riferimento); la distanza fra conservare e usare la conoscenza (*Physics of Language Models*).

**Non trovato altrove finora:**
1. un sonno che **rivive la giornata in sequenza** per ritrovare l'*ordine relativo* di episodi personali conservati nei pesi, provato su parafrasi mai viste;
2. il risultato negativo di un **orologio interno assoluto** contro l'ordine relativo;
3. la scoperta che dopo questo sonno **il ricordo si sposta nel canale del ragionamento** (racconto giusto con il ragionamento, 6% senza);
4. la **ricostruzione cieca** (la domanda sceglie il cassetto ma non entra mai nel richiamo) misurata come difesa contro i falsi ricordi indotti dalla domanda.

Il giudizio onesto è una novità moderata, di combinazione e di applicazione, su prove ancora piccole.

---

## Stato e prossimi passi

**Stato (dicembre 2026).** Il **filone della memoria** (E1-E5) è consolidato: cassetti per episodio, indice fuori dai pesi, sonno a indizi vari, ricostruzione cieca; il "non è successo" resta un limite noto a 0,6-4B. Ha anche mostrato che i pesi sono un cattivo archivio di dettagli (42 MB di adattatore per circa 1 KB di testo), e questo ha spostato l'obiettivo. Ora il centro è il **filone del comportamento** (E6-E9): carattere, preferenze, avversioni e riflessi devono nascere dagli esiti positivi e negativi, con un Sistema 1 veloce, un sistema a ipotesi più lento e un arbitro fra i due.

**Prossimi passi** (nessuno ancora avviato)
1. Dimensioni percettive imparate senza esiti ("colore" e "taglia" come assi separati), per sbloccare il Sistema 2.
2. Una paura che discrimina: legarla in modo appreso all'oggetto toccato dall'azione, così che insegni senza paralizzare; poi gradiente di pericolo e paura legata al contesto.
3. Prima l'ippocampo, poi l'abitudine: memoria episodica per i primi episodi, corpo a fungo per le abitudini, con un arbitro fra i due.
4. **La prova decisiva:** pesi contro archivio RAG contro profilo testuale notturno, a parità di calcolo, su scelte fatte senza testo nel prompt, persistenza delle abitudini e costo in token.
5. Vite simulate lunghe (60-100 giornate): due copie con storie diverse sviluppano caratteri diversi e stabili?
6. Ricordi "sepolti ma recuperabili" sotto 1 MB, poi il rilascio per un workshop scientifico.

---

## Licenza

Copyright (C) 2026 Riccardo Genco.

- **Codice:** [GNU Affero General Public License v3.0 o successive](LICENSE) (AGPL-3.0-or-later). Puoi usarlo, studiarlo, modificarlo e condividerlo, conservando il copyright. Se lo distribuisci, o se fai usare in rete una versione modificata, devi pubblicare il codice completo con la stessa licenza.
- **Documentazione, grafici e articoli:** [Creative Commons Attribuzione 4.0](LICENSE-DOCS) (CC BY 4.0).
- **Licenze commerciali** a condizioni diverse (prodotti chiusi, servizi online), collaborazioni e sviluppi su misura: vedi [`COMMERCIAL.md`](COMMERCIAL.md).
- **Contributi** accettati con un accordo di licenza del contributore: vedi [`CONTRIBUTING.md`](CONTRIBUTING.md).

I pesi dei modelli non sono inclusi e mantengono le loro licenze (Qwen e DINOv2: Apache 2.0).
