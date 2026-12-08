# E10 · Il significato tra le forme: un hub dei concetti e il sonno con riformulazioni

[English](../../experiments/E10_meaning_across_forms.md) · **Italiano**

*Dicembre 2026. Passo A: CPU, circa 6 minuti per corsa. Passo B: una RTX 4060, 3 h 38 min. Codice: [`experiments/e8_perception/hub.py`](../../../experiments/e8_perception/hub.py), [`q35.py`](../../../experiments/e8_perception/q35.py), [`experiments/e7_layer_arbiter/sonno_riform.py`](../../../experiments/e7_layer_arbiter/sonno_riform.py).*

## Perché

E6 ed E7 hanno trovato lo stesso punto debole: una regola imparata dagli esiti resta legata alle **parole** con cui è stata vista. "Scarlatto", "color fuoco" e "rosso" per lei sono tre cose diverse. L'E10 chiede come rendere il significato indipendente dalla forma, in due passi scelti dopo una revisione di progetto da più prospettive:

- **Passo A** (senza addestramento): esiste uno spazio già pronto in cui forme diverse dello stesso concetto sono già vicine, così che una paura imparata da una frase passi alle sue parafrasi e alle immagini? Un "hub dei concetti" sparso lega parole e immagini con l'esperienza, come le cellule concetto del lobo temporale mediale rispondono sia al volto sia al nome scritto di una persona.
- **Passo B** (con addestramento): se il significato non è già pronto, si può imparare nel sonno, rivivendo ogni episodio in più forme scritte dal modello stesso? Anche l'ippocampo non rivive una copia identica.

## Passo A · Un hub dei concetti sopra encoder congelati

**Mondo.** 16 concetti = colore (rosso, giallo, verde, blu) × taglia (piccolo, grande) × strisce (no, sì), con immagini dalla banca dell'E8. Le frasi vengono da tre generatori italiani indipendenti con lessici diversi: il generatore A per legame e paura, i generatori B e C solo per il test, mai visti.

**Fasi (per seme, 10 semi).**
1. *Legame:* per 12 concetti si vivono insieme k coppie (frase del generatore A, immagine), con k = 0, 1, 2, 4. 4 concetti restano senza coppie.
2. *Paura:* 8 concetti su 16 sono pericolosi. Un episodio per concetto, con una sola frase del generatore A.
3. *Test:* la frase vista, frasi nuove da B e C, 4 immagini nuove per concetto (tra modalità).

**Bracci** (stessa lettura del valore per tutti: il corpo a fungo dell'E8).
- **HUB:** uno strato concetto sparso (2.000 unità, 20 attive). Le immagini lo accendono con una proiezione fissa, le frasi imparano ad accenderlo per legame hebbiano durante le coppie. La paura si scrive solo sull'uscita hub → pericolo.
- **Grezzi + coppie (il rivale onesto):** una mappa ridge dallo spazio delle frasi a quello delle immagini, imparata con le *stesse* coppie.
- **Hub mescolato (controllo):** coppie con immagini del concetto sbagliato.
- **SigLIP2** (tetto): testo e immagini già allineati su miliardi di coppie.

Encoder: Qwen3-Embedding-0.6B (testo), DINOv2-small (immagini), SigLIP2-base.

| Braccio | k | Brier, frase vista | Brier, frasi nuove | AUC frasi nuove | AUC immagini |
|---|---|---|---|---|---|
| HUB | 2 | 0,045 | 0,163 | 0,55 | 0,64 |
| HUB | 4 | 0,045 | 0,158 | 0,59 | 0,61 |
| Grezzi + coppie | 2 | 0,045 | 0,166 | 0,61 | 0,69 |
| Grezzi + coppie | 4 | 0,046 | 0,159 | 0,63 | **0,74** |
| Hub mescolato | 2 | 0,045 | 0,161 | 0,55 | 0,49 |
| SigLIP2 (tetto) | - | 0,055 | 0,191 | 0,54 | 0,54 |

Con k = 0 tutti i bracci sono ad AUC 0,50 sulle immagini.

**Criteri fissati prima (k = 2).**
- H1, la paura passa alle frasi nuove: **non passa** (0,163 contro 0,045 sulla frase vista; il ricordo resta legato alla forma, come nell'E7).
- H2, la paura passa alle immagini (AUC ≥ 0,80): **non passa** (0,64).
- H3, l'hub batte il rivale onesto: **non passa**. La mappa lineare fa un poco meglio (+0,004, IC [+0,002, +0,007]); a k = 4, AUC 0,74 contro 0,61.
- H4, il legame è vero: **passa**. Con le coppie mescolate il trasferimento sparisce (0,49).

**Variante: gli stati interni del 2B.** Lo spazio del testo è stato sostituito con gli stati interni di Qwen3.5-2B, mediati sui token, agli strati 6, 12, 18 e 24 ([`q35.py`](../../../experiments/e8_perception/q35.py)). AUC sulle frasi nuove: 0,54 / 0,55 / 0,54 / 0,49 per l'hub e 0,60 / 0,60 / 0,58 / 0,51 per il rivale, mai meglio di Qwen3-Embedding (0,59 / 0,63). L'ultimo strato, il più vicino alle parole, è il peggiore.

**Lettura.** Le coppie vissute insieme costruiscono davvero un ponte parola → immagine (il controllo mescolato cade al caso), ma un hub hebbiano non è meglio di una semplice mappa lineare, quindi per la regola di stop fissata nella revisione un hub esterno di questo tipo viene lasciato. Il problema più grosso sta a monte: anche dentro il solo testo, frasi nuove dello stesso concetto ereditano poca paura. Nessuno spazio già pronto raggruppa abbastanza "color fuoco / scarlatto / rosso". SigLIP2 va male perché frasi italiane e animaletti disegnati sono fuori dal suo mondo di addestramento. Conclusione: l'invarianza del significato va **imparata da più forme**.

## Passo B · Il sonno con riformulazioni

**Domanda.** Se il sonno rivive ogni episodio in 2-3 forme diverse generate dal modello stesso, la regola si lega al significato e regge su parafrasi mai viste? (Physics of Language Models 3.1: un fatto visto in una sola forma resta legato a quella forma.)

**Impianto.** Il mondo generico dell'E7, parte 2 (`mondo4.py`, `lora_mondo4.py`): scene con cinque tipi di stimolo e cinque forme di regola. LoRA di rango 4 su `down_proj` di tutti gli strati, dose 64. Ogni braccio ha lo stesso numero di testi e di passi (72 = 24 episodi × 3).
- **STESSA:** ogni episodio ripetuto tre volte identico.
- **RIFORM:** l'episodio + 2 riformulazioni generate da Qwen3.5-2B frase per frase, con due consegne diverse, greedy.
- **ORDINE** (controllo): l'episodio + 2 copie con le frasi in ordine diverso (più testi, nessuna parola nuova).
- Mondi: 5 tipi × semi 1 e 3 in forma parafrasi (le sonde usano una parafrasi tenuta da parte, mai vista) = 10; seme 2 in forma parola fissa = 5.
- Controllo fuga: 0 riformulazioni identiche alle frasi tenute da parte.

| Mondi | BASE (nessun sonno) | STESSA | RIFORM | ORDINE |
|---|---|---|---|---|
| Parafrasi (10) | **0,298** | 0,428 | 0,353 | 0,304 |
| Parola fissa (5) | 0,304 | 0,209 | **0,115** | 0,145 |

Brier medio sulle sonde, più basso è meglio. Regola esatta ritrovata, mondi parafrasi: STESSA 0/10, RIFORM 1/10, ORDINE 2/10; parola fissa: 3/5, 2/5, 2/5. Wilcoxon sui mondi parafrasi: STESSA peggio di BASE p = 0,005; RIFORM < STESSA p = 0,12; ORDINE < STESSA p = 0,03; RIFORM contro ORDINE p = 0,38.

**Criteri fissati prima.**
- B1, RIFORM ≤ 0,7 × STESSA con p < 0,05: **non passa** (0,353 contro la soglia 0,300, p = 0,12).
- B2, ORDINE non aiuta: **non passa** (ORDINE aiuta quanto RIFORM o di più).
- B3, sulle parole fisse RIFORM non fa danni: **passa** (0,115, il migliore).

![Passo B](../../figures/e10_reform_sleep.svg)

**Lettura.**
1. Sulle parafrasi mai viste **nessun sonno batte il modello senza sonno** (0,298). La ripetizione identica peggiora (0,428): la LoRA si lega alla forma e sulle forme nuove sbaglia con sicurezza.
2. Variare il testo, con riformulazioni o anche solo cambiando l'ordine delle frasi, toglie gran parte del danno ma non aggiunge generalizzazione. Protegge dall'imparare a memoria, non insegna il significato.
3. Sulle regole a parola fissa il sonno funziona e le riformulazioni aiutano, quindi non rovinano l'episodio.
4. Le riformulazioni del 2B sono spesso buone ("fischio" → "suono acuto") ma a volte derivano nel senso ("brusio come di un insetto" → "aria carica di tensione"; "nessun suono" → "nessuna vibrazione").

## Conclusione

Con una LoRA di rango 4 su un modello 2B e 24 episodi, l'invarianza del significato non viene da spazi già pronti (passo A) né dal replay in poche forme superficiali (passo B). Per la regola "non insistere", questa linea non si ripete con più dosi o semi senza un'idea nuova. Sono state annotate due alternative, non avviate: consolidare un'**etichetta di concetto** estratta dal modello (per esempio "suono metallico") invece del testo grezzo, oppure lasciare il significato al ragionamento in contesto (Sistema 2) e dare al sonno solo le forme fisse. L'esperimento successivo, l'[E11](E11_gusto_di_notte.md), è passato a un obiettivo che i pesi possono imparare: un comportamento.

## Come si lancia
```bash
# Passo A (CPU; serve la banca di immagini dell'E8)
cd experiments/e8_perception
python banca.py banca_dino.npz
python hub.py prepara banca_dino.npz concetti.npz
python hub.py esegui banca_dino.npz concetti.npz ris_hub --semi 10
python q35.py concetti.npz models/Qwen3.5-2B      # variante con gli stati interni, poi 'esegui' su ogni concetti_L*.npz
# Passo B (GPU, ~3,5 h; BRAIN_FINTO=1 per una prova a secco)
PYTHONPATH=experiments/e6_reinforcement_world:experiments/e7_layer_arbiter python experiments/e7_layer_arbiter/sonno_riform.py
```
I file grezzi dei due passi sono rimasti sulla macchina di addestramento; le tabelle qui sopra sono copiate dai log delle corse e dalla statistica calcolata su di essi.
