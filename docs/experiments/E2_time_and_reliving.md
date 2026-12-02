# E2 · Time: an internal clock, or reliving the sequence?

**English** · [Italiano](../it/esperimenti/E2_tempo_e_rivivere.md)

Code: [`experiments/e2_time_relive/`](../../experiments/e2_time_relive/) (`esp2.py` current version, `esp2_v1.py` first version, `formati_oracle.py`) · Models: Qwen3-0.6B, Qwen3-1.7B · Seeds: 1-3

## Question
Once a day is in the weights, can the model answer *"which came first, X or Y?"* and *"what happened right after X?"*, also when the question uses words never seen during sleep? Two brain-inspired hypotheses were tested:

- **Internal clock.** Each memory is "stamped" with its time at a point in the weights where a tiny fixed reader can read it (inspired by time cells and linear time probes in LMs).
- **Reliving.** We do not stamp memories with a time; we recover order by walking through neighbouring memories (Temporal Context Model, Howard & Kahana 2002). During sleep each answer is preceded by a thought that relives the day: *"I think back to 3 March: first..., then..., so the answer is..."*.

## Protocol
- The same 5 diaries as E1, consolidated **in the same night into one LoRA**.
- Every event has a **paraphrase with words never seen in sleep** ("I read the newspaper" → "I leafed through the daily paper"), used only at test time, to separate remembering the fact from remembering the words.
- Ceiling per model and question type with the diary in the prompt, with and without thinking.
- LoRA lr 2e-4, 150 steps; generic-text rehearsal mixed into sleep.

## Two method errors found and fixed
1. **A trainable time reader memorises the dates by itself**, without the memory being in the model. Replaced by a fixed random direction with only 2 fitted numbers: if order can be read, it is written in Qwen's weights.
2. **Shuffled-list reordering does not measure memory**: without thinking both models copy the list in the received order, even with the diary in the prompt (1.7B: 1/30). Rule adopted: **valid tests use Qwen3-1.7B with thinking on**.

### Which questions can the models solve with the diary in front of them?
| Question (true diary in prompt) | 0.6B no thinking | 0.6B thinking | 1.7B no thinking | 1.7B thinking |
|---|---|---|---|---|
| Which first (original wording) | 13/20 | 18/20 | 10/20 | **19/20** |
| Which first (paraphrased) | 10/20 | 13/20 | 9/20 | **15-17/20** |
| Right after (original) | 1/15 | 10/15 | 4/15 | **12-15/15** |
| Right after (paraphrased) | 0/15 | 3/15 | 0/15 | 7-11/15 |

## Results

**Internal clock: failed.** On the diary's own sentences the order is read perfectly (5/5 days, Kendall tau 1.0); on paraphrases within a day it is at chance (tau ≈ 0). The stamp stuck to the words, not to the memory. Order between days is read (0.94-0.96), but only because the date is written in the sentence.

**Reliving: works.** Qwen3-1.7B with thinking, "which came first?", 60 questions per type, chance = 50%:

| Condition | Original wording | Paraphrased | Perplexity |
|---|---|---|---|
| Diary in prompt (ceiling) | 100% | 93% | - |
| No sleep | 54% | 43% | 15.9 |
| Plain sleep | 45% | 48% | 24.2 |
| **Relive sleep** (3 runs) | **86-100%** | **45-67%** | 19.5-23.4 |

On "what happened right after X?", relive sleep reaches up to 13/15 on original wording (5/15 in one of three runs) and **matches the ceiling on paraphrases** (6-7/15 vs 7/15).

Intermediate finding: more question formats and word variants in sleep, *without* reliving, made things worse (free recall 4/5 → 0/5; days mixed up). With similar dates as the only key, many formats confuse memories instead of strengthening them.

![E2](../figures/e2_order_accuracy.png)

## What it means
- A memory becomes **usable** when sleep teaches the model to relive the day. Plain sleep stores the day but answers new questions at chance.
- Paraphrases are **halfway**: the hard step is recognising, while reliving, that "leafed through the daily paper" is "read the newspaper". This motivated the paraphrase component in E4.
- **New cost discovered:** after relive sleep, retelling the day *without* thinking gets confused. The memory moved into the thinking channel (quantified in E4: 100% with thinking, 6% without).
- Mixing generic text into sleep keeps model damage contained.

## Limits
5 diaries, 3 runs, high variance between runs. Enough to choose a direction, not to claim the effect.
