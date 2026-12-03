# E9 · Un corpo che agisce: azione, dolore e paura in un mondo a griglia

*Dicembre 2026. Solo CPU (circa 13 minuti in tutto). Codice e risultati grezzi: [`experiments/e9_body/`](../../../experiments/e9_body/). Versione inglese: [E9](../../experiments/E9_body.md).*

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

## Prossimi passi (non avviati)
- Legame appreso fra la paura e l'oggetto dell'azione, poi paura legata al contesto e gradiente di pericolo.
- Memoria episodica per i primi episodi e fungo per l'abitudine, con un arbitro fra i due (dall'ippocampo allo striato).
- La stessa prova con l'occhio DINOv2 al posto della vista simbolica.

## Come si lancia (CPU)
```bash
pip install gymnasium minigrid
cd experiments/e9_body
python c1.py 50000 10 ris
AGENTI=FUNGO_SEDE_RW,FUNGO_SEDE_2T,FUNGO_SEDE_2T_TOCCO MONDI=E2 python c1.py 50000 10 ris_c2
python analizza.py ris/grezzi.jsonl
```
