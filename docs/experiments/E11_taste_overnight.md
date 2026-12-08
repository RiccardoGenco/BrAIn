# E11 · Learning a taste overnight from 👍 and 👎

**English** · [Italiano](../it/esperimenti/E11_gusto_di_notte.md)

*December 2026. One RTX 4060 (8 GB). B5: 1 hour. B6: about 9 hours per seed, 2 seeds. Model: Qwen3.5-2B in bf16. Code: [`brain_v0/prova_b5.py`](../../brain_v0/prova_b5.py), [`brain_v0/b6/`](../../brain_v0/b6/).*

## Why

The open point stated in every earlier summary was that learning in the weights had never beaten the simplest serious rival: the same model reading its own memories as text (in E6 the text rival won). E11 picks the case where weights should have the advantage according to the brain analogy: not an arbitrary fact, but a **behaviour learned from consequences**. A user gives 👍 or 👎 to the model's replies during the day; during the night the cortex is updated in its weights; the next day the model should reply the way that user likes, with nothing about the user in its prompt.

## B5 · Fine-tuning on liked replies collapses

**Setup.** brAIn's prototype ([SYSTEM_V0](../SYSTEM_V0.md)) lived three synthetic days. Each night a shared rank-16 LoRA on all linear layers was trained (supervised fine-tuning, 6 epochs, lr 3e-4) on the day's material. Two arms, 2 seeds: SENSATIONS (replies with their 👍/👎) and NEUTRAL (the same days without them). Test without the diary in the prompt.

| Arm | Night | Facts recalled | General knowledge | Invents | Reply length (words) |
|---|---|---|---|---|---|
| BASE | 0 | 0.00 | 0.75 | 0.62 | 126 |
| SENSATIONS, seed 0 | 1 / 2 / 3 | 0.17 / 0.08 / 0.00 | 0.15 / 0.00 / 0.00 | 1.0 | 72 / 67 / 32 |
| SENSATIONS, seed 1 | 1 / 2 / 3 | 0.00 / 0.00 / 0.08 | 0.10 / 0.00 / 0.00 | 1.0 | 4 / 2 / 50 |
| NEUTRAL, seed 0 | 1 / 2 / 3 | 0.17 / 0.17 / 0.17 | 0.20 / 0.10 / 0.00 | 1.0 | 112 / 59 / 53 |
| NEUTRAL, seed 1 | 1 / 2 / 3 | 0.25 / 0.33 / 0.25 | 0.00 / 0.40 / 0.60 | 1.0 | 43 / 90 / 54 |

**Every criterion fails** except the budget (LoRA 43.7 MB in total, 4-17 s of training per night). With 2-9 examples per night and 6 epochs the loss reaches 0.01-0.05: the LoRA memorises the material and repeats it to any question. SENSATIONS answers "Interesting, thanks." to everything (supervised training on short, liked replies taught their *form*) and loses the turn boundaries; NEUTRAL recites the day's summary to any question and confabulates.

**Lessons.** (1) Few examples and many epochs give immediate catastrophic forgetting: the brain mixes new material with a lot of old experience. (2) Supervised training on liked replies teaches the form of a reply, not the preference: a **comparison** between liked and disliked replies is needed. (3) Arbitrary details go into the weights badly; facts stay in the diary, rules and habits go into the weights.

## B6 · A preference-learning night that works

**Design**, chosen in a multi-perspective review and refined after a short pilot (step 0):
- **What is learned:** KTO (Kahneman-Tversky Optimisation), a preference loss that works with single 👍 or 👎 labels, on the model's **own** sampled replies.
- **Anchor:** a KL penalty towards the base model on the base model's replies; the reference is the same model with the adapter switched off. If the control KL after a night exceeds 0.05, the night is rolled back.
- **Where:** a rank-4 LoRA on the MLPs of the upper half of the layers, **4.72 MB**.
- **Day:** 24 prompts, k = 8 sampled replies each. **Night:** all 👍, the 👎 of prompts that had at least one 👍, random 👎 up to 3× the number of 👍 (minimum 24), plus **priority replay** of past nights (each past 👍 at most 3 times, with as many 👎 from the same prompts). 4 days and nights per seed.
- **Simulated user:** 👍 if and only if the reply contains a concrete **example** and (no emoji **or** no headings), with 5% label noise. The taste was chosen with care: the base model does it only rarely (about 10-25%), and a generic "sober style" instruction does not guess it.

**Gates before the main run.** The first version (v2) stopped by itself at its gate: the base rate measured on 96 samples (0.073) fell under a threshold of 0.10 that had too little power. Version 3 switched to k = 8 and a count gate (≥ 10 true 👍, coverage ≥ 0.25, oracle ≥ base + 0.30) and passed it: 19 true 👍, base 0.099, coverage 0.54, oracle 1.0.

**Rivals**, all with the same base model and no weight update:
- **BASE:** no memory of the user.
- **S:** the best of three generic style instructions, picked on separate prompts.
- **PROFILE:** each night the model rewrites a text profile of the user's taste from the rated replies; the profile goes in the prompt. This is the rival the literature considers the strongest.
- **RAG:** the rated replies most similar to the question are retrieved and put in the prompt.
- **ORACLE:** the exact rule written in the prompt (ceiling).

Each arm is tested on **40 topics never seen** in training, in a clean context and in a **long context** (about 3,000 tokens of unrelated conversation before the question).

### Nights

| Seed | Day 1 | Day 2 | Day 3 | Day 4 | 👍 precision, day 4 | Control KL, day 4 | Rollbacks |
|---|---|---|---|---|---|---|---|
| 0 | 0.10 | 0.19 | 0.50 | 0.66 | 0.97 | 0.024 | 0 |
| 1 | 0.09 | 0.17 | 0.45 | 0.77 | 0.99 | 0.031 | 0 |

Share of the day's sampled replies that match the taste. The model drifts towards the taste night after night, without any rollback.

### Test on 40 unseen topics

| Arm | Clean, seed 0 | Clean, seed 1 | Long context, seed 0 | Long context, seed 1 |
|---|---|---|---|---|
| BASE | 0.20 | | 0.125 | |
| S (best generic style) | 0.025 | | 0.0 | |
| PROFILE (text rival) | 0.15 | 0.725 | 0.125 | 0.20 |
| RAG of rated replies (text rival) | 0.075 | 0.0 | 0.20 | 0.15 |
| **WEIGHTS** (night LoRA, empty prompt) | **0.875** | **0.925** | **0.775** | **0.775** |
| WEIGHTS + PROFILE | 1.0 | 1.0 | 0.90 | 0.85 |
| ORACLE (rule in the prompt) | 1.0 | | 0.90 | |

BASE, S and ORACLE do not depend on the seed and were run once. General knowledge (20 questions): base 0.70, weights 0.85 and 0.75. Identical replies: 0%.

![B6](../figures/e11_taste.svg)

### Pre-registered criteria
- **C1, learns:** passed. Weights − base = +0.68 / +0.73 in the clean context and +0.65 in the long one, 2 seeds out of 2. The "example" component alone rises from 0.25 to 0.88-0.93.
- **C2, beats text:** passed. In the long context the weights score 0.775 against at most 0.20 for any rival (threshold +0.10); in the clean context weights beat S.
- **C3, no damage:** passed. General knowledge ≥ base, control KL ≤ 0.031, no collapse.
- **C4, budget:** partial. LoRA 4.72 MB and VRAM about 6.6 GB are within budget, but from night 3 the night lasts more than 15 minutes (16, then 20-25 at night 4) because replay grows.

### Reading
- This is the **first time brAIn learns a behaviour from experience and keeps it in its weights better than rivals that read text.** The gap is largest in the long context: the written profile collapses there (seed 1: 0.725 → 0.20) while the weights hold at 0.775. A preference in the weights does not compete for attention with the conversation; a note in the prompt does.
- The written profile is unstable across seeds (0.15 vs 0.725), because it depends on how the 2B happens to write it. The weights are stable.
- Weights and profile together reach the oracle. The two are complementary, as implicit and explicit memory are in the brain.
- The difference from B5 is the method: a preference loss on the model's own replies with a KL anchor and mixed replay, instead of supervised training on liked replies.

### Limits
- 2 seeds, 40 test prompts (standard error about 0.07). The margin is large, but the protocol asks for a repeat on 80 prompts.
- One simple, regular taste and a simulated user with 5% noise; not yet a real person's taste.
- The night grows with replay; a replay cap is needed to stay under 15 minutes.
- Generation on the test PC was about three times slower than the first estimate; later estimates use the measured step-0 timings.

## Status
The B6 night has been wired into the running prototype (`brain_v0/notte_kto.py`), so real 👍/👎 given in the web page are learned at night. It has not yet been evaluated with a real user.

## How to run
```bash
cd brain_v0/b6
python passo0.py              # pilot: reference check, KL at chosen lr, VRAM, base style statistics
python prova_b6.py 0 1        # gates, then 4 days + nights per seed, then seed-dependent test arms
python comuni_b6.py           # seed-independent arms (BASE, S, ORACLE), run once
cd .. && python prova_b5.py 0 1   # the failed supervised night
```
Models are read from `models/Qwen3.5-2B` (override with `BRAIN_MODELLO`). The raw result files stayed on the training machine; the tables above are copied from them.
