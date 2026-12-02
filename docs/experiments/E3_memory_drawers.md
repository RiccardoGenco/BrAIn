# E3 · Memory drawers: one big adapter, topic branches, or one per episode?

**English** · [Italiano](../it/esperimenti/E3_cassetti.md)

Code: [`experiments/e3_drawers/`](../../experiments/e3_drawers/) · Model: Qwen3-0.6B · 3 seeds (1234, 1235, 1236), about 60 GPU minutes each

## Questions
1. Does splitting memories across several adapters reduce confusion between similar days, compared with one adapter for everything?
2. Can an index pick the right adapter?
3. Do memories survive being moved to a shared "root" adapter, or to a "far drawer" (pruned adapter, text kept on a shelf)?

The original design was a **tree of LoRA adapters**: an always-on root plus topic branches, with frequently used memories migrating towards the root (a software analogue of myelination). This experiment was built to test it.

## Protocol
- **Data.** 16 synthetic days in 4 areas (cooking, work, sport, travel). Days in the same area are deliberately similar, because real confusion happens between similar days.
- **11 conditions:** no sleep; one adapter for everything (rank 32); one branch per area (rank 8 each, same total parameters); one adapter per episode (rank 2 each, 16 × r2 = r32); branches chosen by an index with and without the date; branches that form by themselves (k-means and an online "schema or novelty" rule with a nursery for new episodes); a root retrained with "hot" memories; merging branches (sum or mean); a pruned branch recovered from the text shelf.
- **Fair dose.** Every adapter trains until it has actually memorised its material (4 epochs, 30-600 steps), so no condition loses for being under-trained.
- **What can be measured.** Tests run without thinking on the 0.6B, which answers "before/after" questions at chance even with the diary in front of it (see E2). Only three measures are valid here: **exact retelling** of the day, **false memories** (events from other days inserted into the retelling), and **right branch chosen**.
- Pre-registered criterion: topic branches must beat the single adapter by at least +10 points.

## Runs discarded before valid numbers
Kept in the repository as evidence:
- `risultati_e4_s1234_run1_sottoallenato/`: adapters under-trained (lr 1e-4, loss 0.3-0.7), recall ≈ 0.
- `risultati_e4_s1234_run2_stop_sbagliato/`: the early-stopping rule also watched the rehearsal text and stopped the single adapter before it learned.
- `risultati_e4_s1236_interrotto/`: seed 1236 interrupted and re-run from scratch. Seed 1235 was re-evaluated from scratch and gave identical numbers (evaluation is deterministic).

## Results
Mean of three seeds, single seeds in parentheses. Values 0-1; false memories are the mean count per retelling.

| Condition | Exact retelling | False memories | Right branch |
|---|---|---|---|
| Diary in prompt (ceiling) | 0.90 (0.85 / 0.88 / 0.96) | 0 | - |
| No memory | 0 | 0 | - |
| One adapter for everything | 0.32 (0.38 / 0.29 / 0.29) | 0.38 (0.44 / 0.60 / 0.10) | - |
| One branch per area, right branch | 0.38 (0.33 / 0.35 / 0.44) | **1.28** (1.23 / 1.38 / 1.25) | - |
| One branch per area, index with date | 0.37 (0.33 / 0.35 / 0.42) | 1.28 | **0.95** (0.99 / 0.93 / 0.93) |
| Index without date (text only) | 0.12 | 0.39 | 0.56 (0.64 / 0.62 / 0.41) |
| **One adapter per episode** | **0.56** (0.50 / 0.56 / 0.60) | **0.01** (0 / 0 / 0.02) | - |
| Root retrained with "hot" memories | 0.10 | 0.42 | - |
| Merged branches (sum or mean) | 0 | - | - |
| Pruned branch, text recovered from shelf | 0.86 (0.92 / 1.00 / 0.67) | 0 | - |
| Self-organised branches (k-means), chosen by index | 0.33 | 1.18 | - |

Model damage is high: perplexity goes from 19 to about 37-52 with adapters, and summing branches breaks the model completely (4,600-8,500).

![E3](../figures/e3_drawers.png)

## What it means
- **Grouping by topic makes things worse.** Topic branches remember as much as one adapter but produce 2-3 times more false memories: putting similar days together makes them collide. The +10 point criterion is not met.
- **One adapter per episode removes false memories** (zero in every run) and remembers better (+12, +27 and +31 points over the single adapter in the three seeds; in the last two the confidence interval is above zero). This is what the hippocampus does with *pattern separation*: it keeps near-identical episodes apart.
- **The date is the key of the drawer** (93-99% right branch with the date, 41-64% without). This was later replaced by a content index (E5), because real questions rarely contain a date.
- **Merging adapters does not work**, and a root trained with frequently used memories remembers little: "myelination" as designed must be rethought.
- **The far drawer works:** a pruned branch with its text recovered from the shelf keeps the memory almost as well as the diary in the prompt.
- **Branches can form by themselves:** online "schema or novelty" assignment recovers the 4 areas without errors.

## Consequence for the design
The tree of topic branches was dropped. The design moved to **separate memories per episode**, picked by an index, with the raw text on the shelf as a safety net, which is also what Complementary Learning Systems theory suggests: it is the hippocampus that separates episodes, not the cortex that groups them. The same idea was later published independently with sparse per-episode LoRA (Pan et al., eLife 2026), which is now a baseline.

## Files
`riepilogo.json` per seed (all metrics per condition, also split by hot/warm/cold memories), `risposte.json` (every answer), `sonni.json` (training logs per adapter), `dati.json` (the generated days).
