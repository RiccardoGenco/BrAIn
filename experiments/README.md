# Experiments: code and raw results

Each folder holds the scripts exactly as they were run, plus the raw results (JSON) they produced. The write-ups are in [`docs/experiments/`](../docs/experiments/).

| Folder | Write-up | Main entry points |
|---|---|---|
| `e1_first_sleep/` | [E1](../docs/experiments/E1_first_sleep.md) | `esperimento1.py`, `esperimento1b.py` |
| `e2_time_relive/` | [E2](../docs/experiments/E2_time_and_reliving.md) | `esp2.py --model 1.7B --seeds 0 1 --conds C0 A B B_CLOCK`, `formati_oracle.py` (ceilings) |
| `e3_drawers/` | [E3](../docs/experiments/E3_memory_drawers.md) | `esperimento3.py --fase tutto --seme 1234` (`--fase valuta` re-evaluates saved adapters) |
| `e4_relive_compare/` | [E4](../docs/experiments/E4_ways_of_sleeping.md) | `rivivere2.py --fase prova` (pre-flight), then the night phases, `--fase riepilogo` |
| `e5_episodic_index/` | [E5](../docs/experiments/E5_episodic_index.md) | `importanza.py --fase diario/g0/base/fase1`, `indice/indice_senza_data.py`, `indice/sonno_indizi.py`, `indice/q35_giorno.py`, `indice/ricostruzione_cieca.py` |
| `e6_reinforcement_world/` | [E6](../docs/experiments/E6_reinforcement_world.md) | `rivali.py` (CPU), `attivita2*.py`, `ipotesi.py`, `ipotesi2.py`, `gabbie.py`, `lora_mondo3.py` |
| `e7_layer_arbiter/` | [E7](../docs/experiments/E7_layer_bands_and_arbiter.md) | `lora_mondo3_v2.py`, `lora_mondo4.py` (need `PYTHONPATH=experiments/e6_reinforcement_world`) |
| `e8_perception/` | [E8](../docs/experiments/E8_perception.md) | `banca.py`, `tara.py`, `p1.py`, `p2.py` (CPU) |
| `e8_perception/` (E10 step A) | [E10](../docs/experiments/E10_meaning_across_forms.md) | `hub.py prepara/esegui`, `q35.py` (CPU) |
| `e7_layer_arbiter/` (E10 step B) | [E10](../docs/experiments/E10_meaning_across_forms.md) | `sonno_riform.py` (GPU; same `PYTHONPATH` as E7) |
| `e9_body/` | [E9](../docs/experiments/E9_body.md) | `c1.py` (rounds 1-8, arms chosen with `AGENTI`/`MONDI`, DINO codes with `DINO_NPZ`), `c7/viste.py`, `c7/dino_viste.py`, `c9/vita.py`, `c9/lancia.py`, `analizza.py` (CPU, needs `gymnasium` and `minigrid`) |
| `../brain_v0/` | [E11](../docs/experiments/E11_taste_overnight.md), [prototype](../docs/SYSTEM_V0.md) | `b6/passo0.py`, `b6/prova_b6.py`, `b6/comuni_b6.py`, `prova_b5.py` (GPU); `server.py`, `notte.py` |
| `unfinished/` | [Designed, not run](../docs/experiments/UNFINISHED.md) | - |

Run scripts from the repository root, or set `BRAIN_DIR` to it. Models are read from `models/` (override with `BRAIN_MODELLI` for the Qwen3 folder and `BRAIN_2B` for Qwen3.5-2B). Logs go to `experiments/logs/` (not versioned). `brain_log.py` is the small shared logging helper.

Before a GPU run, scripts can be dry-run on CPU with a tiny random model: `python tools/make_dummy_qwen.py models/` and point `BRAIN_MODELLI` to it.

## Glossary of identifiers
The code and the synthetic data are in Italian. The words that matter:

| Italian | English | Italian | English |
|---|---|---|---|
| sonno | sleep | veglia | wake |
| ricordo | memory | richiamo | recall |
| cassetto | drawer (per-episode adapter) | indice | index |
| indizio / indizi | cue / cues | chiave | key |
| giorno / notte | day / night | seme | seed |
| rivivere | relive | ripasso | rehearsal |
| racconto | retelling | falsi ricordi | false memories |
| ramo / radice | branch / root | scaffale | shelf (raw text) |
| diario | diary | scena | scene |
| domande | questions | risposte | answers |
| giudice | judge | mai accaduto | never happened |
| fungo | mushroom body | ippocampo (ippo) | hippocampus |
| tocco (TOCCO) | touched cell | arbitro (ARB) | arbiter |
| sepolti / riesumati | buried / exhumed | sensazioni | sensations (valence) |
| notte / pesi | night / weights | gusto | taste |
| riformulazioni (RIFORM) | reformulations | terrario | terrarium |
| vere / vicine | true / near (decoy) | parafrasi | paraphrase |
| mondo | world | rivali | rivals |
| esito / esiti | outcome(s) | paura | fear |
| oracolo | oracle | caso | chance / random |
| fase | phase | riepilogo | summary |
| risultati | results | pensiero | thinking |
| liscio | plain (no memory) | porta | gate (pre-registered check) |

Folder names inside experiments also keep their original Italian (`risultati_*`, `indice/`, `diario2/`, `banche/`).

Note: one character name in synthetic diary T was changed for this publication, and in the prototype's prompts the user's name was replaced by a neutral word ("l'utente", the user).
