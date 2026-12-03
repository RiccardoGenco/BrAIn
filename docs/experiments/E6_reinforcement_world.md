# E6 · Learning to behave: a simulated world with hidden rules

**English** · [Italiano](../it/esperimenti/E6_mondo_e_rinforzo.md)

Code: [`experiments/e6_reinforcement_world/`](../../experiments/e6_reinforcement_world/) · Models: none (activity 1), Qwen3.5-2B, Qwen3-Embedding-0.6B, Qwen3-4B (bnb 4 bit) · Status: in progress

## Why the project turned here
E1-E5 taught the model *facts* about its past. But a person is not shaped by recalling arbitrary details exactly; they are shaped by what they lived: preferences, aversions, habits, reflexes, sometimes traumas. Exact episodic details can live in text (an archive or RAG holds them well). So the goal was refined:

> brAIn must **learn to behave from its own experience**. Character traits must **not be written by hand**: they must emerge from continual positive and negative reinforcement.

Brain compass: a fast **System 1** (amygdala, striatum) learns cue → outcome associations and gives the first, instinctive reaction; the cortex (memory + reasoning) comes after and can confirm or correct it; corrections refine the instinct. Functional bias is accepted when it is grounded in outcomes, with the guardrail that instincts should attach to danger-relevant cues (behaviour, objects) rather than to arbitrary appearance.

The full plan has 9 activities: (1) CPU world and no-LM rivals; (2) action scoring and a value head on a frozen 2B; (3) minimal LoRA, KTO vs weighted SFT; (4) replay ablation; (5) two-trace extinction and curiosity; (6) where weights beat RAG or a text profile; (7) character over a long life; (8) "buried but recoverable" memories within 1 MB; (9) release. Activities 1-2 are done; the hypothesis-induction and LoRA tests below come from the pattern-recognition question that emerged in between.

---

## Activity 1 · The world and the rivals without a language model (CPU)
**World** (`mondo.py`). Each day brings situations; in each one brAIn sees two "things" with **invented names** and chooses: approach the first, approach the second, or avoid both. The world answers with a **body vector** (pain, pleasure, social, fatigue). Hidden probabilistic rules depend on **category + trait** of the thing (so generalisation to new things with the same trait is possible) and sometimes on the time of day:

| Cell | Rule |
|---|---|
| TRAUMA | rare but very strong: pain −8 with p 0.25 |
| PLEASURE | pleasure +2 with p 0.8, mornings only |
| SOCIAL | social +2 with p 0.7 |
| FATIGUE | fatigue −1.5 with p 0.9 |

Avoiding always costs a little and loses good opportunities. **From day 21 the trauma becomes harmless**, to measure extinction. The only hand-set element is the innate weighting of the body vector (primary reinforcers). Each seed gets new names and a new random assignment of rules to cells.

**Rivals** (`rivali.py`): random; Q-table on names; linear value on category and trait (10% exploration); the same without exploration; oracle. 5 seeds, 30 days of 8 situations.

| Agent | Day 10 | Day 20 | Never-seen things (day 20) | Fear of the trauma, day 20 → 30 (should drop) | Wrong fears, day 20 |
|---|---|---|---|---|---|
| Random | 0.45 | 0.45 | 0.42 | 0.60 → 0.71 | 0.47 |
| Q-table on names | 0.82 | 0.90 | **0.62** | 0.75 → 0.80 | 0.00 |
| Linear on category and trait | 0.88 | 0.94 | **0.94** | 1.00 → **1.00** | 0.04 |
| Linear, no exploration | 0.70 (0.06-0.95) | 0.73 (0.06-0.99) | 0.71 | 1.00 → 1.00 | 0.25 (0-1) |
| Oracle | 1.00 | 1.00 | 1.00 | 1.00 → 0.00 | 0.00 |

![Activity 1](../figures/e6_activity1_curves.png)

- **The world is learnable in about 10 days** (linear agent above 0.8 on every rule between day 1 and 19, median ~7); the rare trauma comes last.
- **The world rewards generalisation:** learning names stays at 0.62 on never-seen things; learning category and trait reaches 0.94.
- **Avoidance preserves fear, as in the brain.** After day 21 the trauma is harmless, but no agent approaches it again: fear stays at 1.00 to day 30. 10% random exploration is not enough; real curiosity is needed (activity 5).
- **Without exploration, different "characters" emerge from early luck alone:** one seed avoids everything (0.06 correct choices, 100% wrong fears), another reaches 0.99. A first example of character emerging from history rather than rules.

Reproducibility: `python rivali.py` regenerates `risultati_attivita1.json` **bit for bit** on CPU.

---

## Activity 2 · Does a frozen LM's hidden state carry the value of a thing?
**World v2** (`mondo2.py`, after an external critique of the protocol): things described with free paraphrases (category: 3 day-time paraphrases + 1 held out; colour: 3 + 1), irrelevant details added, the three actions in **random order** (the letter does not reveal the action), rule types rotated over categories with a Latin square across 8 seeds so the model's priors help and hurt equally, outcomes written as neutral body sensations, common random numbers independent of choices.

**Part A: is the plain 2B at chance?** (to make sure the prompts give no hints). Raw: strong letter bias (A/B/C chosen 0.59/0.39/0.02). After calibration, no rule more than 10 points above chance: no hints. ✅

**Part B: a ridge critic on the frozen 2B's hidden states** (trained on 160 random experiences, days 1-20).

| Reading | AUC seen | AUC never-seen |
|---|---|---|
| Letter token, layer 2/3 (pre-registered primary) | **0.70 → STOP** (threshold 0.7) | 0.59 |
| Last layer (secondary, chosen afterwards) | 0.81 | 0.56 |
| Action text, last token / mean / last 10 tokens | 0.96 | 0.61 / 0.65 / 0.67 |
| **One thing at a time, mean of description tokens without the name** (layer 12, PCA64 ridge) | 0.88 | **0.72** [0.68-0.78], 6/8 seeds > 0.65 |
| Same with Qwen3-Embedding-0.6B | 0.86 | 0.73 (0.78 with 800 experiences) |

An oracle probe on the same states recovers **category** from never-seen paraphrases at 0.79-1.00 but **colour** only at 0.56-0.73 (chance 0.33). Within-category colour accuracy for the critic: 0.61 (< 0.65).

**Pre-registered verdict: generalises only by category.** Non-linear critics (MLP, attention pooling) did not beat ridge on the mean (validation 0.72-0.76 vs 0.785), so the limit is the information about colour in the frozen states, not critic capacity. The frozen-probe line was closed (rule: do not insist): colour needs a change in the weights (LoRA) or acceptance of category-level generalisation. The embedding model ties the 2B, makes fewer wrong fears and improves with data; the 2B does not.

![Activity 2](../figures/e6_activity2_probes.png)

---

## Pattern recognition: inducing a rule from a few episodes
A refined target emerged: the intelligence of interest is **inducing abstract hypotheses from few episodes**. Example: bitten by a red dog and a blue dog, while pale dogs and bright cats were harmless → "brightly coloured dogs bite" → wary of a bright *yellow* dog never seen before. Large error is tolerated; the process may need thinking.

**World 3** (`mondo3.py`): animals with species, hue and intensity (bright/pale). Intensity is **never named**; it is only visible through paraphrases ("fire red" / "faded red"). Each world has a hidden "who bites" rule, including **mirror** worlds that go against the model's priors (cats, pale colours). 16 episodes are chosen so that every equally simple rival hypothesis is contradicted by at least one. Probes use an unseen species (rabbit), an unseen hue (yellow) and held-out intensity words. Score: Brier on 18 probes, plus a "key probe" (e.g. bright yellow dog).

Rivals at equal compute: RAG, RAG with thinking, kNN, base rate.

| Run | Proposer / verifier | Brier hypotheses vs RAG-with-thinking | True rule proposed | Verdict |
|---|---|---|---|---|
| 1 | 2B / 2B | 0.186 vs 0.158 | 0/4 | ❌ the 2B lists single cases ("the electric-blue cat is dangerous"), never a general rule |
| 2 | 4B / 2B | 0.179 vs 0.156 | 0/4 | ❌ abstract hypotheses appear ("bright dogs bite, cats don't") but the 2B verifier (0.56-0.77 per episode) rewards them little |
| 3 | 4B / 4B | 0.193 vs 0.144 | 0/4 | ❌ first run invalid: "Sì" is two tokens for the 4B, so yes was read from "S" alone; fixed, still fails |
| 4 | Perception → attribute rules → exact symbolic check (COVIS-like), 4B, 2048 thinking tokens | 0.202 vs 0.213 (+0.012, CI −0.014/+0.047) | 0/4 | ❌ free perception invents attributes (shape, sound, "electric system") and mislabels intensity |

Reading the saved thoughts of the 4B (no GPU): while reasoning it **finds the right trait in 3 of 4 worlds** ("fire/electric/intense/dazzling = energy"), but the thinking budget runs out while it copies and translates the probes. In the mirror world, open answers follow the **prior** ("bright = dangerous") over the episodes in the prompt.

**Cage test** (one never-seen two-coloured animal at a time, fear 0-10): Spearman between fear and "dose" of the rule 0.31-0.79 (mean 0.50); asked one animal at a time, even the mirror world works (pale green / faded red cat: fear 10; bright yellow/blue dog: 0). But the model generalises by **lexical similarity** ("pale green bit me"), not by the abstract rule: a new hue lowers fear even with the right intensity.

**Conclusions:** (1) open perception without structure is too noisy for symbolic rules; (2) the deeper problem is the **prior**: reading episodes in context does not overturn what the model "knows". That is exactly where learning in the weights from its own outcomes should help.

---

## Memory in the weights: where does a learned rule live?
LoRA r4 on Qwen3.5-2B learns "Would it bite you?" from the 16 episodes, **without episodes in the prompt**, at doses 0-64 steps, on three bands of layers (low 0-7, middle 8-15, high 16-23), each with a shuffled-label control. One seed, 885 s.

| Band | blue (base 0.224) | bright (0.266) | bright dog (0.139) | pale cat, mirror (0.139) | Shuffled control |
|---|---|---|---|---|---|
| low 0-7 | 0.205 | **0.000** (key 1.0) | 0.102 | 0.128 | not clean |
| middle 8-15 | 0.214 | **0.000** (dose 16) | **0.057** (key 0.87) | 0.109 | clean |
| high 16-23 | **0.024** (key 0.99) | 0.274 (key 0) | 0.119 | 0.133 | slightly not clean |

![LoRA layer bands](../figures/e6_lora_layer_bands.png)

**Pre-registered verdict: does not pass** (the mirror world is not overturned at dose ≤ 16 in any band). But **position matters**: "bright" generalises perfectly to never-seen intensity words (dazzling, vivid, neon) when the memory lives in low/middle layers and fails in high ones; "blue" generalises only in high layers; the conjunction dog + bright is best in the middle. The shuffled control gets worse where the true rule improves, so this is learning, not drift. Episodes are memorised perfectly everywhere: the model memorises, but generalises only some rules. Curves are not monotonic (lr 5e-4 may be high). **One seed.** Replicated on seeds 2-3 and then on five new seeds with corrected controls in [E7](E7_layer_bands_and_arbiter.md): the position effect holds (hue only in high layers, intensity only in low/middle layers, 5/5 seeds), while an early impression that weights overturned the prior in the mirror world did not survive the corrected controls.

---

## Where this leaves the behaviour track
- Simple learners already show emergent "characters" and fear that never extinguishes without curiosity.
- A frozen LM gives category-level instinct for free; finer features need weight changes.
- Prompted rule induction fails at 2-4B and loses to RAG with thinking; priors dominate in-context evidence.
- Small LoRAs on the model's own outcomes generalise some rules to unseen words, with a strong dependence on depth. Follow-up: [E7](E7_layer_bands_and_arbiter.md) (replication and an error-driven arbiter over layer bands) and [E8](E8_perception.md) (perception without words). Still open: whether outcome-driven learning (System 1 value head + KTO-style updates on its own choices) can overturn a prior, and add two-trace extinction with curiosity.
