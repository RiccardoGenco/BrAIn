# E4 · Modi di dormire: quale ripasso ritrova meglio l'ordine?

[English](../../experiments/E4_ways_of_sleeping.md) · **Italiano**

Codice: [`experiments/e4_relive_compare/`](../../../experiments/e4_relive_compare/) · Modello: Qwen3-1.7B con ragionamento · 2 notti (insiemi di diari indipendenti), circa 5 ore di GPU ciascuna

## Domanda
E2 ha mostrato che un sonno che rivive la giornata rende l'ordine usabile. E4 chiede *perché* funziona e se varianti o metodi della letteratura fanno meglio. Misura principale: scelta forzata su 96 domande "cosa è venuto prima?" per notte, con le forme parafrasate; caso = 50%.

## Condizioni
| Codice | Sonno |
|---|---|
| N0 | nessun sonno |
| L / L8 | diario (uno o otto) nel prompt: tetto |
| E | rivivere, come in E2 |
| E+C | rivivere + un confronto scritto esplicito fra i due eventi |
| **E+C+R** | E+C + parafrasi nelle domande di addestramento |
| MCT | adattato dal consolidamento sui fatti MCT di Li e Goyal (ACL 2025) |
| PAM | adattato da PAM (2026), consolidamento con linee del tempo datate |
| MIX | miscela (pilota, solo notte 1) |
| L-pens, E-forz, 2P | diagnosi: giornata vera rivissuta forzata nel ragionamento; rivivere con E e poi rispondere con il modello base |

I banchi di eventi per i diari sono stati scritti da due autori separati che vedevano solo una parte del materiale, per evitare che le parole dei test filtrassero nell'addestramento. Un controllo preliminare ha tagliato le condizioni per stare nella notte (una condizione con maestro automatico, E-AUTO, non ha superato la sua porta ed è stata sostituita).

## Risultati (media delle due notti)

| Condizione | Ordine (parafrasi) | Ordine (originali) | Giornata rivissuta giusta | "Sì" a eventi mai accaduti | Racconto esatto con / senza ragionamento |
|---|---|---|---|---|---|
| N0 nessun sonno | 51,0% | 50,0% | - | 0% | 0% / 0% |
| L diario nel prompt | 90,6% | 96,9% | - | 0% | 100% / 100% |
| E rivivere (E2) | 53,6% | 85,9% | 5,7% | 93,8% | 68,8% / 12,5% |
| E+C | 59,9% | 95,3% | 46,9% | 100% | 100% / 0% |
| **E+C+R** | **79,2%** | 89,1% | 79,7% | 62,5% | 100% / 6,2% |
| MCT adattato | 60,4% | 68,8% | - | 87,5% | 18,8% / 0% |
| PAM adattato | 61,5% | 54,7% | - | 68,8% | 0% / 50% |
| MIX (notte 1) | 72,9% | 68,8% | 87,5% | 37,5% | 100% / 62,5% |
| 2P (rivive con E, risponde il base) | 82,3% | - | - | non misurato | - |

Confronti fissati prima (unità = la notte, test t a una coda, correzione di Holm):
- **E+C+R − E: +25,5 punti** (notti: +19,8, +31,3; p = 0,07; IC95 gerarchico [13,5, 38,5]). Sopra la soglia di +10 ma **non significativo** con 2 notti; una stima di potenza dice che servono circa 6 notti.
- E − MCT: −6,8 punti; E − PAM: −7,8 punti: il rivivere semplice **non** batte i metodi della letteratura sulle parafrasi.

![E4](../../figures/e4_relive_variants.png)

## Da dove viene il guadagno
| | Ordine | Giornata rivissuta giusta | Ordine quando la giornata rivissuta è giusta |
|---|---|---|---|
| E | 53,6% | 5,7% | 73,2% |
| E+C (+ confronto scritto) | 59,9% (+6,3) | 46,9% | 69,6% |
| E+C+R (+ parafrasi) | 79,2% (+19,3) | 79,7% | 83,8% |

La maggior parte del guadagno (+19 su +25,5) viene da **R**, e si estende ai diari senza parafrasi (rapporto 0,75). C da solo dà poco e soprattutto migliora il rivivere; R insegna ad abbinare la parafrasi all'evento vero.

## Il problema di sicurezza emerso: il sonno provoca i falsi "sì"
Domande sì/no per notte: 16 vere, 8 mai accadute, 8 di un altro giorno.

| Condizione | Sì alle vere | Sì alle mai accadute | Sì a un altro giorno |
|---|---|---|---|
| N0 nessun sonno | 0/16 | 0/8 | 0/8 |
| L diario nel prompt | 8/16 | 0/8 | 0/8 |
| E | 32/32 | 15/16 | 15/16 |
| E+C | 31/32 | 16/16 | 14/16 |
| E+C+R | 28/32 | 10/16 | 10/16 |

Il modello base dice "no" a tutto; i modelli che hanno dormito dicono "sì" quasi a tutto. Leggendo i ragionamenti dei falsi "sì":
- E risponde sì senza confrontare (30/30);
- E+C **inserisce l'evento della domanda nella giornata rivissuta** (25/30): "Ripenso al 14 luglio: ... e alla fine ho lucidato la carrozzeria" (mai successo). **La domanda contamina il ricordo**;
- E+C+R: inserimento 12/20, abbinamento forzato a un evento vero 4/20. Imparare a riconoscere le parafrasi insegna anche ad abbinare troppo.

È la falsa memoria da suggestione del cervello (paradigma DRM, effetto di disinformazione). Il cervello la limita ricordando *prima* di guardare l'indizio e controllando la fonte. Qui il ricordo si forma dopo aver letto la domanda, e il sonno non contiene nessun esempio di rifiuto. Questa scoperta ha portato direttamente alla **ricostruzione cieca** di E5.

## Altri risultati
- **Il ricordo vive nel canale del ragionamento:** racconto esatto 100% con il ragionamento, 6% senza (E+C+R).
- La salute del modello resta accettabile per E ed E+C+R (perplessità 13,5 contro 9,2 del modello base; aritmetica intatta); MCT e PAM danneggiano di più.
- Una fase di "sonno profondo" (NREM) con indizi filtrati di un maestro esterno è stata fermata: il filtro anti-fuga sui 3-grammi scartava frasi normali ("cosa hai fatto"), il maestro ha dato 0 risposte usabili nel controllo preliminare, e un errore di percorso (`\n` in un percorso Windows diventato un a capo in un file batch) ha saltato in silenzio il controllo di sicurezza. Tutti e tre sono documentati in [`../LEZIONI.md`](../LEZIONI.md).
- Poi è stato provato un ripasso pesato per importanza (gli episodi importanti ripassati più spesso). Con l'importanza vera come oracolo non ha battuto il ripasso uniforme (−1,6 punti, IC95 −8,2/+4,8; regola di stop raggiunta), e i cassetti per giornata restavano vicini al caso senza ragionamento mentre un RAG su 3 episodi arrivava al 73-86%. Vedi E5.

## Limiti
Due notti. L'effetto di +25 punti è plausibile ma non dimostrato.
