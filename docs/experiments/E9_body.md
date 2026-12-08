# E9 · A body that acts: action, pain and fear in a grid world

*December 2026. CPU only (about 2 hours over nine rounds; DINOv2 codes computed once on CPU). Code and raw results: [`experiments/e9_body/`](../../experiments/e9_body/).*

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

## Round 3 (C3) · The hippocampus as a "thought of the goal"

Idea: let episodic control (the hippocampus) give the mushroom body an extra reward, its estimate of how close the goal is, as reward shaping. A third world was added, **E3** (`MiniGrid-LavaCrossingS9N1`, a longer lava crossing). Before the run, one bug was fixed: the hippocampal estimate included pain, so falling into lava late in an episode looked like progress.

| Arm | E1 | E2 success | E2 lava after exploration | E3 success |
|---|---|---|---|---|
| Episodic control (hippocampus acts) | 1.00 | **0.89 ± 0.10** | 0.055 | **0.10 ± 0.04** |
| Mushroom body, no pain | 1.00 | 0.69 ± 0.13 | 0.196 | 0.02 |
| Mushroom body + goal thought | 1.00 | 0.19 ± 0.07 | 0.473 | 0.00 |
| Fear on the touched cell | 1.00 | 0.53 ± 0.22 | 0.045 | 0.01 |
| Fear on the touched cell + goal thought | 1.00 | 0.14 ± 0.04 | 0.201 | 0.01 |

**All three criteria fail.** The "thought" *misleads* the mushroom body (0.69 → 0.19). The estimate is the best return ever seen (optimistic), it changes every episode (shaping theory needs a fixed potential), and for new situations it borrows neighbours whose gap was elsewhere, so it points confidently the wrong way. In the brain the hippocampus does not pay the striatum a bonus: it *acts* first (memory-guided behaviour), and the striatum learns the habit by repeating what worked. The idea was right; the channel was wrong. E3 is too hard for every agent at 50,000 steps.

## Round 4 (C4) · From hippocampus to habit: an arbiter

The hippocampus acts when it has a memory of the exact situation; otherwise the mushroom body acts. The mushroom body always learns, also from the hippocampus's actions.

| Arm (E2) | Whole system | Mushroom body alone | Lava after exploration | Deaths | Steps to 50% success |
|---|---|---|---|---|---|
| Episodic control alone | 0.89 ± 0.10 | - | 0.055 | 330 | 11,171 |
| Mushroom body, no pain | 0.69 ± 0.13 | 0.69 | 0.196 | 437 | 19,196 |
| **Arbiter** (hippocampus acts, mushroom body learns) | **1.00 ± 0.00** | 0.72 ± 0.14 | **0.001** | 259 | **8,327** |
| Arbiter + fear on the touched cell | **1.00 ± 0.00** | 0.78 ± 0.11 | **0.001** | **231** | 9,706 |

At the end of training the hippocampus chooses 86-87% of the actions. All arms reach 1.00 in E1.

- **System better than either part: passed.** 1.00 vs 0.89 on all 10 seeds; lava after exploration 0.001 vs 0.055 (p = 0.002); it learns faster (8.3k vs 11.2k steps, p = 0.01). This is the first clear result of the body, and it is the brain's division of labour: episodic memory guides early and in situations already lived, the mushroom body covers new ones.
- **Habit transfer: not passed.** Watching the hippocampus, the mushroom body alone reaches 0.72-0.78, not much above learning on its own (+0.03, p = 0.37).
- **Autonomy (mushroom body alone ≥ 0.8 × episodic control): passed narrowly** (0.81; 0.87 with fear).

## Round 5 (C5) · Can sleep turn guidance into habit?

Every 5,000 steps a "night" replays the successful trajectories into the mushroom body with their real return (a first version with bootstrapped targets diverged completely, the "deadly triad").

| Arm | E1 mushroom alone | E2 whole system | E2 mushroom alone | E2 lava after exploration |
|---|---|---|---|---|
| Mushroom body, no pain | 1.00 | 0.69 | 0.69 | 0.196 |
| Mushroom body + sleep | 1.00 | 0.67 | 0.67 | 0.137 |
| Arbiter (C4) | 1.00 | 1.00 | 0.72 | 0.001 |
| Arbiter + sleep | **0.80** | 1.00 | 0.78 | 0.001 |
| Arbiter + fear + sleep | **0.80** | 1.00 | 0.58 | 0.001 |

**Habit criteria fail** (+0.05, p = 0.46; −0.14 with fear), and the mushroom body alone gets *worse* in E1 (1.00 → 0.80). Replaying only successes with their true return pushes values that disagree with what the mushroom body estimates by day (SARSA), so on its own it falls into loops. The whole system is not harmed (1.00). After three attempts (C3, C4 criterion 1, C5) the line "habit inside the mushroom body" was **closed**, and the C4 system was kept as System 1.

## Round 6 (C6) · Local eyes for the mushroom body

Hypothesis: the mushroom body's ceiling (~0.7) comes from its perception, a random code of the whole view in which lava and gap look 90% alike. C6 gives it local eyes: 49 retinotopic columns, each coding a 3×3 window with 40 cells of which 2 win, instead of one code for the whole view.

| Arm (E2) | Success | Mushroom alone | Lava after exploration | Deaths |
|---|---|---|---|---|
| Mushroom body, global view | 0.69 ± 0.13 | 0.69 | 0.196 | 437 |
| Mushroom body, local eyes | 0.77 ± 0.21 | 0.77 | **0.034** | 393 |
| Local eyes + two-trace fear | 0.07 ± 0.09 | 0.07 | 0.217 | 300 |
| Arbiter, global (C4) | 1.00 | 0.72 | 0.001 | 259 |
| Arbiter, local eyes | 1.00 | 0.62 | 0.001 | 250 |
| Arbiter, local + two-trace fear | 1.00 | 0.57 | **0.000** | **234** |

Local eyes help a little (far less lava, faster learning) but do not unlock the mushroom body (0.77, p = 0.18; criterion ≥ 0.85 not passed). As soon as fear is bound to the whole code again, the phobia returns (0.07). What works is attention to what the action touches, which still has to be learned, not written by hand. The whole system stays at 1.00 with any eye.

## Round 7 (C7) · The real eye

The 931 possible egocentric views of E1 and E2 were rendered as 56×56 images ([`c7/viste.py`](../../experiments/e9_body/c7/viste.py)) and encoded once with DINOv2-small on CPU in about 70 s ([`c7/dino_viste.py`](../../experiments/e9_body/c7/dino_viste.py); codes in `c7/dino_viste.npz`). The agents then see DINO codes instead of symbols.

| Arm | E1 empty room | E2 success | E2 mushroom alone | E2 lava after exploration | E2 deaths |
|---|---|---|---|---|---|
| Arbiter, symbolic (C4) | 1.00 | 1.00 | 0.72 | 0.001 | 259 |
| Episodic control, DINO | **0.60 ± 0.32** | 0.80 ± 0.09 | - | 0.080 | 318 |
| Mushroom body, DINO | 1.00 | 0.67 ± 0.16 | 0.67 | 0.022 | 299 |
| Arbiter, DINO | **0.40 ± 0.32** | **0.94 ± 0.04** | 0.78 | **0.004** | **241** |

All three pre-registered criteria for the danger world pass: System 1 holds on pixels (0.94 ≥ 0.80), the whole system beats the hippocampus alone (p = 0.019), and the mushroom body holds (0.67). **Unexpected failure: the empty room.** In an egocentric view the agent's direction is invisible, so in an empty room many different situations produce the *same* image (perceptual aliasing). The hippocampus remembers "the best outcome for this image", which belonged to a different heading, and turns in circles. The mushroom body averages values and gets out. The brain's hippocampus does not rely on vision alone: it has head-direction cells and path integration.

## Round 8 (C8) · The hippocampus knows which way it faces

The hippocampal key now includes the body's direction (a proprioceptive sense) next to the DINO code.

| Arm (DINO eye) | E1 | E2 success | E2 mushroom alone | E2 lava after exploration | E2 deaths | Steps to 50% |
|---|---|---|---|---|---|---|
| Episodic control, no direction (C7) | 0.60 | 0.80 | - | 0.080 | 318 | 11,276 |
| Arbiter, no direction (C7) | 0.40 | 0.94 | 0.78 | 0.004 | 241 | 8,363 |
| Episodic control + direction | **1.00** | 0.86 | - | 0.059 | 296 | 12,364 |
| **Arbiter + direction** | **1.00** | **1.00** | 0.72 | **0.000** | **218** | **7,294** |

All criteria pass: empty room solved (1.00), no loss in the danger world (1.00 on all 10 seeds), whole system better than the hippocampus alone (1.00 vs 0.86, p = 0.008). On pixels plus a sense of direction, System 1 matches the symbolic version in both worlds, with fewer deaths and faster learning. This is System 1 for the body: **eye (DINO) + proprioception → hippocampus; eye → mushroom body; arbiter; fear bound to the touched object.**

![Body rounds](../figures/e9_rounds.svg)

## Round 9 (C9) · One life: days and nights in one program

[`c9/vita.py`](../../experiments/e9_body/c9/vita.py) runs the C8 System 1 as a single life: 10 days of 5,000 steps (odd days in the lava world, even days in the empty room). Every event is written to a SQLite diary with a separate `sensazioni` (sensations) table. Each night the hippocampus is saved to disk and, when it holds more than a budget of 200 memories, the rest are **buried**: compressed to "best action + value" and exhumed if the same scene returns. The program restarts from disk every night. Three arms, 10 seeds: unlimited memory, burial by importance (largest value + log of visits), burial at random.

| Success on waking, E2 / E1 | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 | Days 6-10 |
|---|---|---|---|---|---|---|
| Unlimited | 0.32 / 0.00 | 0.33 / 1.00 | 0.96 / 1.00 | 0.97 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| Importance (budget 200) | 0.32 / 0.00 | 0.33 / 1.00 | 0.91 / 1.00 | 0.90 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| Random (budget 200) | 0.32 / 0.00 | 0.33 / 1.00 | 0.96 / 1.00 | 0.96 / 1.00 | 0.99 / 1.00 | 1.00 / 1.00 |

| | Active memories | Buried | Exhumed | Disk per episode | Night |
|---|---|---|---|---|---|
| Unlimited | 708 | 0 | 0 | 4.3 KB | 5.1 s |
| Importance | 200 | 524 | 396 | 3.4 KB | 4.9 s |
| Random | 200 | 518 | 524 | 3.4 KB | 4.9 s |

- **Learns by living: passed** (day 10 is 1.00 in both worlds for every arm). A day in the empty room does not erase the lava world: no forgetting.
- **Restart from disk: passed** (identical before/after test on 300 of 300 nights).
- **Burial keeps behaviour: passed** (1.00 with 200 of ~710 memories active), **but importance is no better than chance** (days 2-10 mean 0.904 vs 0.916, p = 0.90). Buried memories come back when the scene returns, so in a world this small it does not matter which ones are buried. Choosing by importance will matter only when buried memories are truly compressed or the world is large.

This loop is the engine behind the running prototype ([`docs/SYSTEM_V0.md`](../SYSTEM_V0.md)).

![One life](../figures/e9_life.svg)

## Conclusions of the body track
1. One-shot fear bound to a whole scene is a phobia. Binding it to the touched object works, but that binding is still hand-written.
2. The hippocampus acting first plus a slow mushroom body under an arbiter beats both parts, on symbols and on pixels (with a sense of direction).
3. Habit transfer from hippocampus to mushroom body, by shaping, by watching or by replaying successes in sleep, was not obtained in three attempts and is closed for now.
4. A whole life with nights, a diary, burial and restart from disk works and costs a few KB per episode.

## How to run (CPU)
```bash
pip install gymnasium minigrid
cd experiments/e9_body
python c1.py 50000 10 ris                     # rounds 1-2, all agents -> ris/grezzi.jsonl
AGENTI=FUNGO_SEDE_RW,FUNGO_SEDE_2T,FUNGO_SEDE_2T_TOCCO MONDI=E2 python c1.py 50000 10 ris_c2
AGENTI=EC,FUNGO_NODOL,FUNGO_NODOL_IPPO,FUNGO_SEDE_2T_TOCCO,FUNGO_SEDE_2T_TOCCO_IPPO MONDI=E1,E2,E3 python c1.py 50000 10 ris_c3
AGENTI=ARB,ARB_TOCCO python c1.py 50000 10 ris_c4
AGENTI=FUNGO_NODOL_SONNO,ARB_SONNO,ARB_TOCCO_SONNO python c1.py 50000 10 ris_c5
AGENTI=FUNGO_NODOL_LOC,FUNGO_SEDE_2T_LOC,ARB_LOC,ARB_2T_LOC python c1.py 50000 10 ris_c6
# Rounds 7-8 need the DINO codes (already included; to rebuild: cd c7 && python viste.py && python dino_viste.py)
DINO_NPZ=c7/dino_viste.npz AGENTI=EC_DINO,FUNGO_NODOL_DINO,ARB_DINO python c1.py 50000 10 ris_c7
DINO_NPZ=c7/dino_viste.npz AGENTI=EC_DINO_DIR,ARB_DINO_DIR python c1.py 50000 10 ris_c8
# Round 9: one life, 10 seeds x 3 arms
mkdir -p c9/out && DINO_NPZ=c7/dino_viste.npz python c9/lancia.py c9/out
python analizza.py ris/grezzi.jsonl
```
The raw files of the published runs are in `ris/` (`grezzi_c2.jsonl` … `grezzi_c8.jsonl`, one per round) and `c9/ris/vite.jsonl`.
