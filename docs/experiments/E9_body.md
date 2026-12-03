# E9 · A body that acts: action, pain and fear in a grid world

*December 2026. CPU only (~13 minutes in total). Code and raw results: [`experiments/e9_body/`](../../experiments/e9_body/).*

## Why

Up to E8, brAIn observed and predicted. Character, however, shows in actions. E9 puts System 1 in a small body, in a **MiniGrid** world, to ask two questions. Can the "mushroom body" become a policy that chooses actions from delayed rewards? And does a separate fear store, learned in one contact like the amygdala, help it avoid danger?

## Setup

- **E1:** `MiniGrid-Empty-8x8`, a fixed goal.
- **E2:** `MiniGrid-LavaGapS7`, a wall of lava with a gap that moves every episode. Touching lava means death plus a pain signal of -1.
- **Observation:** the symbolic 7×7 egocentric view plus direction.
- **Training:** the same ε-greedy exploration for everyone (1 → 0.05 over the first 40% of steps), 50,000 steps, 10 seeds. Evaluation uses 100 new greedy episodes.

**Agents:**
- random actions;
- tabular Q-learning on exact states;
- linear SARSA(λ) on raw features;
- **episodic control** (Blundell et al., 2016): the best return seen for each state-action, with k-NN for new states, like a hippocampus;
- **mushroom body**: SARSA(λ) on a sparse random code (2,000 units, 5% active), with pain only as a reward;
- **mushroom body + fear store**: a separate `fear[action]` table on the same code, learned with a large step (one contact is enough) and extinguished slowly. The agent chooses by Q − β·fear.

## Round 1 (C1)

| Agent | E1 success | E2 success | E2 deaths in training |
|---|---|---|---|
| Random | 0.53 | 0.04 | 1277 |
| Tabular Q | 0.80 ± 0.26 | 0.21 ± 0.08 | 330 |
| Linear SARSA(λ) | 0.90 ± 0.20 | 0.00 | 151 |
| **Episodic control** | 1.00 | **0.89 ± 0.10** | 330 |
| Mushroom body (pain in value) | **1.00** | 0.00 | 162 |
| Mushroom body + fear store | 1.00 | 0.00 | 178 |
| Mushroom body, no pain* | = | 0.69 ± 0.13 | 437 |

*Exploratory arm, added after seeing the results.

- **The mushroom body becomes a policy.** It solves the empty world, and without pain it crosses the gap in 69% of episodes.
- **One-shot fear paralyses.** With pain, wherever the pain is stored, the agent stops dying in lava but never reaches the goal (0%): it turns on the spot until time runs out. Fear generalises to everything that "looks like lava ahead", the gap included. It is a **phobia**, not a lesson.
- **Episodic control wins** (0.89). In the brain too, fast learning from a few episodes belongs to the hippocampus, while the striatum learns slowly.
- **Method error.** The pre-registered lava criterion measured the 50 episodes after the third lava contact. Those episodes still fell in the random-exploration phase, so they were near-random for every agent. Round 2 measures lava deaths after exploration has ended.

![Body](../figures/e9_body.svg)

## Round 2 (C2) · Fear that discriminates and extinguishes

| Arm (E2) | Greedy success | Lava after exploration | Deaths in training |
|---|---|---|---|
| Mushroom body, no pain (reference) | 0.69 ± 0.13 | 0.196 | 437 |
| Episodic control | **0.89 ± 0.10** | 0.055 | 330 |
| Fear store, slow extinction (C1) | 0.00 | 0.164 | 268 |
| Fear store, prediction error (Rescorla-Wagner) | 0.07 ± 0.04 | 0.196 | 288 |
| Fear store, two traces (fear + safety) | 0.00 | 0.163 | 274 |
| Two traces + fear bound to what the action touches* | 0.53 ± 0.22 | **0.045** | 298 |

*Exploratory, not pre-registered.

**Pre-registered criteria** (Rescorla-Wagner and two-trace arms):
1. No phobia (success ≥ 0.60): not passed (0.07 and 0.00).
2. Lava after exploration −50% vs no pain: not passed.
3. Fewer deaths in training: passed for every arm (p = 0.001).

**Reading.**
- **Extinction and a safety signal alone do not cure the phobia.** When fear is bound to the whole sparse code of the view, lava and gap look 90% alike. The agent almost never tries the feared action, so it never learns that it can be safe.
- **What matters is where fear is bound.** Binding it to the object the action touches (the cell ahead) almost removes the phobia: 0.53 success vs 0.69 without pain (p = 0.32). The lesson is kept: lava after exploration falls by 77% (p = 0.001), on a par with episodic control. This mirrors the body, where pain is localised at the point of contact and the amygdala receives the object being acted on. Here the "cell ahead" was chosen by hand, though. It has to be learned (attention to the point of contact) and re-tested with pre-registered criteria.

## Next steps (not started)
- Learned binding of fear to the object of the action, then context-dependent fear and a danger gradient.
- Episodic control for the first episodes plus the mushroom body for habits, with an arbiter between them (hippocampus → striatum).
- The same test with the DINOv2 eye instead of the symbolic view.

## How to run (CPU)
```bash
pip install gymnasium minigrid
cd experiments/e9_body
python c1.py 50000 10 ris          # all agents, both worlds -> ris/grezzi.jsonl
AGENTI=FUNGO_SEDE_RW,FUNGO_SEDE_2T,FUNGO_SEDE_2T_TOCCO MONDI=E2 python c1.py 50000 10 ris_c2   # round 2 arms only
python analizza.py ris/grezzi.jsonl
```
The raw files of the published runs are in `ris/` (`grezzi_c2.jsonl` is round 2).
