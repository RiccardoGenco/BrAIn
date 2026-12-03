# E7 · Where does a learned rule live? Layer bands and an error-driven arbiter

*December 2026. Qwen3.5-2B, rank-4 LoRA on `down_proj`, one RTX 4060. Code and raw results: [`experiments/e7_layer_arbiter/`](../../experiments/e7_layer_arbiter/).*

## Question

E6 ended with a one-seed observation: a small LoRA trained on the outcomes of 16 episodes generalised some rules perfectly, but only when it was placed in certain layers. E7 asks two things:

1. **Is the layer effect real?** Replicated with corrected controls on five new seeds.
2. **Can the system choose the layers by itself?** One adapter per band of layers, plus an arbiter that weights each band by the error it makes on the lived episodes, in a world that has nothing to do with colours or animals.

## Part 1 · Layer bands, replicated (seeds 6-10)

**Protocol.** Same world as E6 (animals described with paraphrased hue and intensity, a hidden rule decides which ones bite). A rank-4 LoRA learns "Would it bite you?" from the 16 episodes, with no episodes in the prompt, at a fixed dose of 64 steps, placed on one band: low (layers 0-7), middle (8-15), high (16-23), or low + high at rank 2. Each condition is compared with **rule-breaking permutations** of the outcomes. In E6 one shuffled control kept 14 of 16 outcomes unchanged and was therefore invalid; here every permutation is checked to break the rule. "Exact rule learned" means the hypothesis closest to the model's answers on held-out probes (new words, new colours, a new species) is the true rule.

**Result** (seeds out of 5; in brackets, seeds where the exact rule was learned):

| Rule | Low | Middle | High | Low + high (r2) |
|---|---|---|---|---|
| Hue: "blue animals bite" | 2/5 (1/5) | 2/5 (2/5) | **5/5 (5/5)** | 0/5 (2/5) |
| Intensity: "bright colours bite" | **5/5 (5/5)** | **5/5 (5/5)** | 0/5 (0/5) | 4/5 (3/5) |
| Conjunction: "bright dogs bite" | 5/5 (3/5) | 5/5 (1/5) | 3/5 (0/5) | 5/5 (2/5) |
| Mirror world: "pale cats bite" | 3/5 (3/5) | 0/5 (0/5) | 4/5 (1/5) | 3/5 (3/5) |

First number: seeds in which the band beats all its permutations.

![Layer bands, seeds 6-10](../figures/e7_layer_bands_v2.svg)

**Reading.**
- **The position effect is confirmed.** The hue rule is learned exactly only in the high band (5/5). The intensity rule, which includes intensity words never seen in training (*dazzling*, *neon*), is learned exactly only in the low and middle bands (5/5 each). In the high band it is never learned.
- **Composite rules are weaker.** The conjunction beats the controls but is exact in only 1-3 seeds out of 5.
- **The mirror world is not overturned reliably.** Its best result is 3/5, against 1/15 for the controls. The LoRA often learns only the base rate ("usually no"), because there are few bites. The E6 claim that weights overturned the prior in 2 of 3 seeds came from best-of-doses selection and an invalid control. It is withdrawn.
- **Two bands at half rank do not add up.**
- **Alternative explanation, not yet tested:** in this world hue is always the same word, while intensity is always paraphrased. The split may be "lexical → high layers, semantic → low layers" rather than "hue vs intensity". A 2 × 2 design (form × attribute) has been drafted to separate the two.

## Part 2 · A generic world and an error-driven arbiter

**Why.** If each rule has its own depth, a fixed choice of layers cannot work for every experience. In the brain, the arbitration between learning systems is often modelled as a competition guided by each system's reliability (Daw, Niv & Dayan, 2005).

**World.** Scenes with five stimuli of different kinds: place, object, sound or silence, number of people, and the order of two events. Five rule shapes (single feature, threshold, conjunction, exception, order). Each rule is expressed either with a **fixed word** or with **paraphrases**. 20 worlds.

**Method.** One rank-4 LoRA per band (low, middle, high) plus an "all layers" adapter. The **arbiter** estimates each band's error by cross-validation on the lived episodes only, then weights the bands' predictions accordingly. Controls: a hard arbiter (the best band only), a plain average of the three bands, and an arbiter fed with **shuffled** error estimates. About 9.7 hours of GPU time, with micro-batches of 6 to fit in 8 GB.

**Pre-registered criteria:** C1, learning from outcomes in at least 15/20 worlds; C2, the arbiter beats the best fixed band and the shuffled-error arbiter; C3, the arbiter beats the plain average on at least 4 of 5 rule shapes.

**Result.**

![Arbiter](../figures/e7_arbiter.svg)

| Rule shape | Best fixed band | Arbiter | Plain average | Arbiter better? |
|---|---|---|---|---|
| Single feature | high 0.186 | **0.098** | 0.219 | yes |
| Threshold | middle 0.101 | **0.077** | 0.099 | yes |
| Conjunction | high 0.275 | 0.298 | 0.284 | no |
| Exception | high 0.225 | 0.205 | **0.195** | no |
| Order | all 0.191 | 0.199 | **0.181** | no |

- **C1 passes** (17/20). Weights learn from outcomes of any kind, not only colours.
- **C2 passes.** The arbiter scores 0.175, against 0.234 for the best fixed band, 0.265 for all layers together and 0.290 with shuffled errors. The error signal is informative.
- **C3 fails** (2/5). On conjunctions, exceptions and order, the plain average is as good as the arbiter.
- **Meaning is the weak point.** The arbiter scores 0.086 on fixed-word worlds and 0.265 on paraphrased worlds. The exact rule is recovered in 7/20 worlds, almost only in fixed-word form.
- **The best band changes from world to world,** even for the same rule shape. So the choice of depth depends on the experience, not on a fixed attribute type, which is why an arbiter is needed.

**Limits.** One permutation per world, 20 worlds, one model. To be replicated.

## What it means for brAIn

Learning in the weights from outcomes works, but **where** it is written matters, and the right place cannot be fixed in advance. An arbiter guided by each part's own error is a simple, brain-like way to choose. The open problem across all experiments is generalising **meaning** (paraphrases), not words.

## How to run

```bash
# Part 1 (needs ipotesi.py and mondo3.py from E6 on the path)
PYTHONPATH=experiments/e6_reinforcement_world python experiments/e7_layer_arbiter/lora_mondo3_v2.py
# Part 2 (BRAIN_FINTO=1 for a CPU dry run with a fake model)
PYTHONPATH=experiments/e6_reinforcement_world python experiments/e7_layer_arbiter/lora_mondo4.py
```
