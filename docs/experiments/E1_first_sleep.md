# E1 · First sleep: can a memory enter the weights?

**English** · [Italiano](../it/esperimenti/E1_primo_sonno.md)

Code: [`experiments/e1_first_sleep/`](../../experiments/e1_first_sleep/) · Model: Qwen3-0.6B (bf16) · GPU: about one minute of training per episode

## Hypothesis
A short LoRA training run on a replay of the day ("sleep") is enough for a small model to retell events it has never seen, in the right order, also when the question is phrased in a new way.

## Protocol
- **Data.** 5 synthetic diaries of 4 events each, each tied to a date ("on 3 March: I ran out of vinegar, then I went to buy salt, then..."). Diary E2 deliberately uses a counter-intuitive order (coming home *before* the walk) so that the model cannot guess the order from common sense. E3-E5 use neutral events in random order.
- **Wake.** An episodic buffer stores each event with its text, timestamp, a "moment vector" (mean hidden state) and a sinusoidal time code.
- **Sleep.** The buffer is replayed in time order into ~20 training examples (retelling the day, "what did you do right after X?"), never in the test format. LoRA r = 16, lr 1e-4, at most 60 steps, about 1 minute. One fresh LoRA per episode on the base model.
- **Tests.** Free recall with the question used in sleep; free recall with a never-seen question ("List in chronological order..."); reordering of a shuffled list; recognition (rank of the true order among 24 permutations). Control: the same questions with the diary in the prompt.

## Results

| Test | Before sleep | Diary in prompt | After sleep |
|---|---|---|---|
| Free recall, question seen in sleep | 0/5 | - | **5/5, exact order** |
| Free recall, never-seen question | 0/5 | - | **5/5, exact order** |
| Reorder a shuffled list (no thinking, 6 per episode) | 2/30 | 5/30 | 0/30 |
| Reorder a shuffled list (thinking, 4 per episode) | 1/20 | 3/20 | 1/20 |
| Rank of the true order among 24 permutations (lower is better) | 15.6 | 9.8 | 12.6 |

Side effect: perplexity on generic text rises from 16.9 to 20-29 (and to 44-65 at lr 3e-4).

## What it means
1. **The memory enters the weights.** Before sleep the model knew nothing about those days; after sleep it retells them in order, including the counter-intuitive one, also with a new question.
2. **It cannot use it yet.** Asked to reorder the four shuffled events, it fails, and it fails *even with the diary in front of it*. The limit is the 0.6B model's ability to compare, not memory. This reproduces the known "knowledge stored is not knowledge used" result (*Physics of Language Models 3.1*).
3. **Sleep damages the model a little**, because only new material was replayed: the forgetting that Complementary Learning Systems theory predicts.

## Methodological lesson
The shuffled-list test does not measure memory: the model copies the list in the order it receives it, even with the diary in the prompt. From here on, every memory test first measures the **ceiling with the information in the prompt**.

## Runs kept
`risultati_run1_formato_lettere/` (first run, letter-format answers), `risultati_run2_testo_libero/` (free text), `risultati/` (variant 1b with recall-then-answer).
