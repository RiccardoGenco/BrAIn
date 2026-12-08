# E9 · Un corpo che agisce: azione, dolore e paura in un mondo a griglia

*Dicembre 2026. Solo CPU (circa 2 ore in nove giri; codici DINOv2 calcolati una volta su CPU). Codice e risultati grezzi: [`experiments/e9_body/`](../../../experiments/e9_body/). Versione inglese: [E9](../../experiments/E9_body.md).*

## Perché

Fino all'E8 brAIn osservava e prevedeva, ma il carattere si vede nelle azioni. L'E9 mette il Sistema 1 in un piccolo corpo dentro un mondo **MiniGrid** e si chiede due cose. Il "corpo a fungo" può diventare una politica, cioè scegliere azioni in base a ricompense che arrivano dopo? E una sede della paura separata, appresa in un solo contatto come fa l'amigdala, lo aiuta a evitare il pericolo?

## Impianto

- **E1:** `MiniGrid-Empty-8x8`, traguardo fisso.
- **E2:** `MiniGrid-LavaGapS7`, un muro di lava con un varco che cambia posto a ogni partita. Toccare la lava vuol dire morire e ricevere un dolore di -1.
- **Osservazione:** la vista simbolica 7×7 davanti all'agente, più la direzione.
- **Addestramento:** la stessa esplorazione ε-greedy per tutti (da 1 a 0,05 nel primo 40% dei passi), 50.000 passi, 10 semi. La valutazione usa 100 partite nuove senza esplorazione.

**Gli agenti:**
- azioni a caso;
- Q-learning tabellare sugli stati esatti;
- SARSA(λ) lineare sulle caratteristiche grezze;
- **memoria episodica** (episodic control, Blundell e colleghi, 2016): ricorda il miglior esito visto per ogni situazione e azione, e usa il k-NN per le situazioni nuove, come un ippocampo;
- **corpo a fungo**: SARSA(λ) su un codice sparso casuale (2.000 unità, 5% attive), con il dolore solo come ricompensa;
- **corpo a fungo + sede della paura**: una tabella `paura[azione]` separata sullo stesso codice, appresa con un passo grande (basta un contatto) e con estinzione lenta. L'agente sceglie in base a Q − β·paura.

## Primo giro (C1)

| Agente | E1 successo | E2 successo | E2 morti nell'addestramento |
|---|---|---|---|
| Caso | 0,53 | 0,04 | 1277 |
| Q tabellare | 0,80 ± 0,26 | 0,21 ± 0,08 | 330 |
| SARSA(λ) lineare | 0,90 ± 0,20 | 0,00 | 151 |
| **Memoria episodica** | 1,00 | **0,89 ± 0,10** | 330 |
| Fungo (dolore nel valore) | **1,00** | 0,00 | 162 |
| Fungo + sede della paura | 1,00 | 0,00 | 178 |
| Fungo senza dolore* | = | 0,69 ± 0,13 | 437 |

*Braccio esplorativo, aggiunto dopo aver visto i risultati.

- **Il fungo diventa una politica.** Risolve il mondo vuoto e, senza dolore, attraversa il varco nel 69% delle partite.
- **La paura in un colpo paralizza.** Con il dolore, ovunque venga conservato, l'agente non muore più nella lava ma non arriva mai al traguardo (0%): gira su se stesso finché il tempo scade. La paura si allarga a tutto ciò che "sembra lava davanti", varco compreso. È una **fobia**, non una lezione.
- **Vince la memoria episodica** (0,89). Anche nel cervello l'apprendimento rapido da pochi episodi è compito dell'ippocampo, mentre lo striato impara lentamente.
- **Errore di metodo.** Il criterio fissato prima misurava i 50 episodi dopo il terzo contatto con la lava. Quegli episodi cadevano ancora nella fase di esplorazione casuale, quindi erano quasi casuali per tutti. Nel secondo giro si misura la lava dopo la fine dell'esplorazione.

![Corpo](../../figures/e9_body.svg)

## Secondo giro (C2) · Una paura che discrimina e si estingue

| Braccio (E2) | Successo | Lava dopo l'esplorazione | Morti nell'addestramento |
|---|---|---|---|
| Fungo senza dolore (riferimento) | 0,69 ± 0,13 | 0,196 | 437 |
| Memoria episodica | **0,89 ± 0,10** | 0,055 | 330 |
| Sede, estinzione lenta (C1) | 0,00 | 0,164 | 268 |
| Sede, errore di predizione (Rescorla-Wagner) | 0,07 ± 0,04 | 0,196 | 288 |
| Sede, due tracce (paura + sicurezza) | 0,00 | 0,163 | 274 |
| Due tracce + paura legata a ciò che l'azione tocca* | 0,53 ± 0,22 | **0,045** | 298 |

*Esplorativo, non fissato prima.

**Criteri fissati prima** (bracci Rescorla-Wagner e due tracce):
1. Niente fobia (successo ≥ 0,60): non passa (0,07 e 0,00).
2. Lava dopo l'esplorazione -50% rispetto al fungo senza dolore: non passa.
3. Meno morti nell'addestramento: passa per tutti (p = 0,001).

**Lettura.**
- **Estinzione e segnale di sicurezza da soli non curano la fobia.** Con la paura legata all'intero codice della vista, lava e varco si somigliano al 90%. L'agente non prova quasi mai l'azione temuta, quindi non impara che a volte è sicura.
- **Conta dove si lega la paura.** Legarla all'oggetto toccato dall'azione (la cella davanti) quasi elimina la fobia: successo 0,53 contro 0,69 senza dolore (p = 0,32). E la lezione resta: la lava dopo l'esplorazione cala del 77% (p = 0,001), alla pari della memoria episodica. È come nel corpo, dove il dolore è localizzato nel punto di contatto e l'amigdala riceve l'oggetto su cui si agisce. Qui però la "cella davanti" è scelta a mano: va resa appresa (attenzione al punto di contatto) e riprovata con criteri fissati prima.

## Terzo giro (C3) · L'ippocampo come "pensiero dell'obiettivo"

Idea: la memoria episodica (l'ippocampo) dà al corpo a fungo un premio in più, la sua stima di quanto è vicino il traguardo (reward shaping). Si aggiunge un terzo mondo, **E3** (`MiniGrid-LavaCrossingS9N1`, un attraversamento di lava più lungo). Prima della corsa è stato corretto un errore: la stima dell'ippocampo includeva il dolore, così cadere in lava a fine partita sembrava un progresso.

| Braccio | E1 | E2 successo | E2 lava dopo l'esplorazione | E3 successo |
|---|---|---|---|---|
| Memoria episodica (l'ippocampo agisce) | 1,00 | **0,89 ± 0,10** | 0,055 | **0,10 ± 0,04** |
| Corpo a fungo, senza dolore | 1,00 | 0,69 ± 0,13 | 0,196 | 0,02 |
| Corpo a fungo + pensiero dell'obiettivo | 1,00 | 0,19 ± 0,07 | 0,473 | 0,00 |
| Paura sulla casella toccata | 1,00 | 0,53 ± 0,22 | 0,045 | 0,01 |
| Paura sulla casella toccata + pensiero | 1,00 | 0,14 ± 0,04 | 0,201 | 0,01 |

**Nessuno dei tre criteri passa.** Il "pensiero" *inganna* il corpo a fungo (da 0,69 a 0,19). La stima è il miglior esito mai visto (ottimista), cambia a ogni partita (la teoria dello shaping vuole un potenziale fisso) e per le situazioni nuove prende in prestito vicini che avevano il varco altrove, quindi indica con sicurezza la strada sbagliata. Nel cervello l'ippocampo non paga un premio allo striato: *agisce* lui per primo (comportamento guidato dalla memoria), e lo striato impara l'abitudine ripetendo ciò che ha funzionato. L'idea era giusta, il canale sbagliato. E3 è troppo difficile per tutti a 50.000 passi.

## Quarto giro (C4) · Dall'ippocampo all'abitudine: un arbitro

L'ippocampo agisce quando ha il ricordo della situazione esatta, altrimenti agisce il corpo a fungo. Il corpo a fungo impara sempre, anche dalle azioni dell'ippocampo.

| Braccio (E2) | Sistema intero | Fungo da solo | Lava dopo l'esplorazione | Morti | Passi al 50% di successo |
|---|---|---|---|---|---|
| Memoria episodica da sola | 0,89 ± 0,10 | - | 0,055 | 330 | 11.171 |
| Corpo a fungo, senza dolore | 0,69 ± 0,13 | 0,69 | 0,196 | 437 | 19.196 |
| **Arbitro** (l'ippocampo agisce, il fungo impara) | **1,00 ± 0,00** | 0,72 ± 0,14 | **0,001** | 259 | **8.327** |
| Arbitro + paura sulla casella toccata | **1,00 ± 0,00** | 0,78 ± 0,11 | **0,001** | **231** | 9.706 |

A fine addestramento l'ippocampo sceglie l'86-87% delle azioni. In E1 tutti i bracci arrivano a 1,00.

- **Il sistema è meglio di ciascuna parte: passa.** 1,00 contro 0,89 su tutti i 10 semi; lava dopo l'esplorazione 0,001 contro 0,055 (p = 0,002); impara prima (8,3k contro 11,2k passi, p = 0,01). È il primo risultato netto del corpo ed è la divisione del lavoro del cervello: la memoria episodica guida all'inizio e nelle situazioni già vissute, il fungo copre quelle nuove.
- **Passaggio dell'abitudine: non passa.** Guardando l'ippocampo, il fungo da solo arriva a 0,72-0,78, poco sopra il fungo che impara da sé (+0,03, p = 0,37).
- **Autonomia (fungo da solo ≥ 0,8 × memoria episodica): passa di poco** (0,81; 0,87 con la paura).

## Quinto giro (C5) · Il sonno trasforma la guida in abitudine?

Ogni 5.000 passi una "notte" rivive nel fungo le traiettorie riuscite con il loro esito vero (una prima versione con obiettivi stimati per bootstrap divergeva del tutto, la "triade mortale").

| Braccio | E1 fungo da solo | E2 sistema intero | E2 fungo da solo | E2 lava dopo l'esplorazione |
|---|---|---|---|---|
| Corpo a fungo, senza dolore | 1,00 | 0,69 | 0,69 | 0,196 |
| Corpo a fungo + sonno | 1,00 | 0,67 | 0,67 | 0,137 |
| Arbitro (C4) | 1,00 | 1,00 | 0,72 | 0,001 |
| Arbitro + sonno | **0,80** | 1,00 | 0,78 | 0,001 |
| Arbitro + paura + sonno | **0,80** | 1,00 | 0,58 | 0,001 |

**I criteri dell'abitudine non passano** (+0,05, p = 0,46; −0,14 con la paura) e il fungo da solo *peggiora* in E1 (da 1,00 a 0,80). Rivivere solo i successi con il loro esito vero spinge valori diversi da quelli che il fungo stima di giorno (SARSA), e da solo il fungo entra in cicli. Il sistema intero non subisce danni (1,00). Dopo tre tentativi (C3, criterio 1 di C4, C5) la linea "abitudine dentro il fungo" è stata **chiusa**, e il sistema C4 è stato tenuto come Sistema 1.

## Sesto giro (C6) · Occhi locali per il fungo

Ipotesi: il tetto del fungo (~0,7) dipende dalla sua percezione, un codice casuale della vista intera in cui lava e varco si somigliano al 90%. C6 gli dà occhi locali: 49 colonne retinotopiche, ognuna codifica una finestra 3×3 con 40 cellule di cui ne vincono 2, invece di un solo codice per tutta la vista.

| Braccio (E2) | Successo | Fungo da solo | Lava dopo l'esplorazione | Morti |
|---|---|---|---|---|
| Corpo a fungo, vista globale | 0,69 ± 0,13 | 0,69 | 0,196 | 437 |
| Corpo a fungo, occhi locali | 0,77 ± 0,21 | 0,77 | **0,034** | 393 |
| Occhi locali + paura a due tracce | 0,07 ± 0,09 | 0,07 | 0,217 | 300 |
| Arbitro, globale (C4) | 1,00 | 0,72 | 0,001 | 259 |
| Arbitro, occhi locali | 1,00 | 0,62 | 0,001 | 250 |
| Arbitro, locali + paura a due tracce | 1,00 | 0,57 | **0,000** | **234** |

Gli occhi locali aiutano un poco (molta meno lava, apprendimento più veloce) ma non sbloccano il fungo (0,77, p = 0,18; il criterio ≥ 0,85 non passa). Appena la paura torna a legarsi a tutto il codice, torna la fobia (0,07). Funziona l'attenzione su ciò che l'azione tocca, che però va imparata e non scritta a mano. Il sistema intero resta a 1,00 con qualunque occhio.

## Settimo giro (C7) · L'occhio vero

Le 931 viste egocentriche possibili di E1 ed E2 sono state disegnate come immagini 56×56 ([`c7/viste.py`](../../../experiments/e9_body/c7/viste.py)) e codificate una volta con DINOv2-small su CPU in circa 70 s ([`c7/dino_viste.py`](../../../experiments/e9_body/c7/dino_viste.py); codici in `c7/dino_viste.npz`). Gli agenti vedono i codici DINO al posto dei simboli.

| Braccio | E1 stanza vuota | E2 successo | E2 fungo da solo | E2 lava dopo l'esplorazione | E2 morti |
|---|---|---|---|---|---|
| Arbitro, simbolico (C4) | 1,00 | 1,00 | 0,72 | 0,001 | 259 |
| Memoria episodica, DINO | **0,60 ± 0,32** | 0,80 ± 0,09 | - | 0,080 | 318 |
| Corpo a fungo, DINO | 1,00 | 0,67 ± 0,16 | 0,67 | 0,022 | 299 |
| Arbitro, DINO | **0,40 ± 0,32** | **0,94 ± 0,04** | 0,78 | **0,004** | **241** |

Tutti e tre i criteri fissati per il mondo con il pericolo passano: il Sistema 1 regge sui pixel (0,94 ≥ 0,80), il sistema intero batte l'ippocampo da solo (p = 0,019) e il fungo regge (0,67). **Fallimento inatteso: la stanza vuota.** Nella vista egocentrica la direzione dell'agente non si vede, quindi in una stanza vuota molte situazioni diverse danno la *stessa* immagine (aliasing percettivo). L'ippocampo ricorda "il miglior esito per questa immagine", che apparteneva a un'altra direzione, e gira in tondo. Il fungo media i valori e ne esce. L'ippocampo del cervello non usa solo la vista: ha le cellule di direzione della testa e l'integrazione del percorso.

## Ottavo giro (C8) · L'ippocampo sa da che parte è girato

La chiave dell'ippocampo ora contiene la direzione del corpo (un senso propriocettivo) accanto al codice DINO.

| Braccio (occhio DINO) | E1 | E2 successo | E2 fungo da solo | E2 lava dopo l'esplorazione | E2 morti | Passi al 50% |
|---|---|---|---|---|---|---|
| Memoria episodica, senza direzione (C7) | 0,60 | 0,80 | - | 0,080 | 318 | 11.276 |
| Arbitro, senza direzione (C7) | 0,40 | 0,94 | 0,78 | 0,004 | 241 | 8.363 |
| Memoria episodica + direzione | **1,00** | 0,86 | - | 0,059 | 296 | 12.364 |
| **Arbitro + direzione** | **1,00** | **1,00** | 0,72 | **0,000** | **218** | **7.294** |

Tutti i criteri passano: stanza vuota risolta (1,00), nessuna perdita nel mondo con il pericolo (1,00 su tutti i 10 semi), sistema intero meglio dell'ippocampo da solo (1,00 contro 0,86, p = 0,008). Sui pixel con il senso della direzione, il Sistema 1 eguaglia la versione simbolica in entrambi i mondi, con meno morti e apprendimento più rapido. È il Sistema 1 del corpo: **occhio (DINO) + propriocezione → ippocampo; occhio → fungo; arbitro; paura legata all'oggetto toccato.**

![Giri del corpo](../../figures/e9_rounds.svg)

## Nono giro (C9) · Una vita: giorni e notti in un solo programma

[`c9/vita.py`](../../../experiments/e9_body/c9/vita.py) fa vivere il Sistema 1 di C8 come una vita unica: 10 giorni da 5.000 passi (giorni dispari nel mondo con la lava, pari nella stanza vuota). Ogni evento va in un diario SQLite con una tabella `sensazioni` separata. Ogni notte l'ippocampo viene salvato su disco e, se tiene più di 200 ricordi, il resto viene **sepolto**: compresso in "azione migliore + valore" e riesumato se la stessa scena ritorna. Il programma riparte dal disco ogni notte. Tre bracci, 10 semi: memoria illimitata, sepoltura per importanza (valore più grande + logaritmo delle visite), sepoltura a caso.

| Successo al risveglio, E2 / E1 | Giorno 1 | Giorno 2 | Giorno 3 | Giorno 4 | Giorno 5 | Giorni 6-10 |
|---|---|---|---|---|---|---|
| Illimitata | 0,32 / 0,00 | 0,33 / 1,00 | 0,96 / 1,00 | 0,97 / 1,00 | 1,00 / 1,00 | 1,00 / 1,00 |
| Importanza (200) | 0,32 / 0,00 | 0,33 / 1,00 | 0,91 / 1,00 | 0,90 / 1,00 | 1,00 / 1,00 | 1,00 / 1,00 |
| Caso (200) | 0,32 / 0,00 | 0,33 / 1,00 | 0,96 / 1,00 | 0,96 / 1,00 | 0,99 / 1,00 | 1,00 / 1,00 |

| | Ricordi attivi | Sepolti | Riesumati | Disco per episodio | Notte |
|---|---|---|---|---|---|
| Illimitata | 708 | 0 | 0 | 4,3 KB | 5,1 s |
| Importanza | 200 | 524 | 396 | 3,4 KB | 4,9 s |
| Caso | 200 | 518 | 524 | 3,4 KB | 4,9 s |

- **Impara vivendo: passa** (al giorno 10 tutti i bracci fanno 1,00 in entrambi i mondi). Un giorno nella stanza vuota non cancella il mondo con la lava: nessun oblio.
- **Ripartenza dal disco: passa** (test prima/dopo identico in 300 notti su 300).
- **Seppellire conserva il comportamento: passa** (1,00 con 200 ricordi attivi su ~710), **ma l'importanza non è meglio del caso** (media giorni 2-10: 0,904 contro 0,916, p = 0,90). I ricordi sepolti tornano quando la scena ritorna, quindi in un mondo così piccolo non conta quali si seppelliscono. Scegliere per importanza servirà solo quando i ricordi sepolti saranno davvero compressi o il mondo sarà grande.

Questo ciclo è il motore del prototipo in funzione ([`docs/it/SISTEMA_V0.md`](../SISTEMA_V0.md)).

![Una vita](../../figures/e9_life.svg)

## Conclusioni del percorso sul corpo
1. Una paura appresa in un colpo e legata a tutta la scena è una fobia. Legarla all'oggetto toccato funziona, ma quel legame è ancora scritto a mano.
2. L'ippocampo che agisce per primo più un fungo lento, con un arbitro, batte entrambe le parti, sui simboli e sui pixel (con il senso della direzione).
3. Il passaggio dell'abitudine dall'ippocampo al fungo, per shaping, guardando o rivivendo i successi nel sonno, non è riuscito in tre tentativi ed è chiuso per ora.
4. Una vita intera con notti, diario, sepoltura e ripartenza dal disco funziona e costa pochi KB per episodio.

## Come si lancia (CPU)
```bash
pip install gymnasium minigrid
cd experiments/e9_body
python c1.py 50000 10 ris                     # giri 1-2, tutti gli agenti -> ris/grezzi.jsonl
AGENTI=FUNGO_SEDE_RW,FUNGO_SEDE_2T,FUNGO_SEDE_2T_TOCCO MONDI=E2 python c1.py 50000 10 ris_c2
AGENTI=EC,FUNGO_NODOL,FUNGO_NODOL_IPPO,FUNGO_SEDE_2T_TOCCO,FUNGO_SEDE_2T_TOCCO_IPPO MONDI=E1,E2,E3 python c1.py 50000 10 ris_c3
AGENTI=ARB,ARB_TOCCO python c1.py 50000 10 ris_c4
AGENTI=FUNGO_NODOL_SONNO,ARB_SONNO,ARB_TOCCO_SONNO python c1.py 50000 10 ris_c5
AGENTI=FUNGO_NODOL_LOC,FUNGO_SEDE_2T_LOC,ARB_LOC,ARB_2T_LOC python c1.py 50000 10 ris_c6
# I giri 7-8 usano i codici DINO (già inclusi; per rifarli: cd c7 && python viste.py && python dino_viste.py)
DINO_NPZ=c7/dino_viste.npz AGENTI=EC_DINO,FUNGO_NODOL_DINO,ARB_DINO python c1.py 50000 10 ris_c7
DINO_NPZ=c7/dino_viste.npz AGENTI=EC_DINO_DIR,ARB_DINO_DIR python c1.py 50000 10 ris_c8
# Giro 9: una vita, 10 semi x 3 bracci
mkdir -p c9/out && DINO_NPZ=c7/dino_viste.npz python c9/lancia.py c9/out
python analizza.py ris/grezzi.jsonl
```
I file grezzi delle corse pubblicate sono in `ris/` (da `grezzi_c2.jsonl` a `grezzi_c8.jsonl`, uno per giro) e in `c9/ris/vite.jsonl`.
