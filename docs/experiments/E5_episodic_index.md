# E5 · Episodic index, drawers, "never happened" and blind reconstruction

**English** · [Italiano](../it/esperimenti/E5_indice_episodico.md)

Code: [`experiments/e5_episodic_index/`](../../experiments/e5_episodic_index/) (sleep and diaries in the folder root, index and judges in `indice/`) · Models: Qwen3-0.6B, Qwen3-1.7B, Qwen3.5-2B; judges Qwen3-4B / 8B (4 bit), mDeBERTa-v3 NLI; index Qwen3-Embedding-0.6B

This is the longest line of work. It moves from *testing an idea* to *building a working memory pipeline*: find the right episode without a date, open its drawer with a new question, recall it without contamination, and (still unsolved) say "this never happened".

## Data: a richer synthetic diary
Diary V: 24 days, **291 episodes** (~13 per day, 7 of them not routine), written to a specification (`diario2/SPEC_DIARIO.md`) with routines, recurring people, habits and planted "never happened" events. A second diary (T), written to the same specification, is also included. Test questions are written by hand **without date or time and with words different from the episode text**.

## Step 0 · Importance-weighted sleep (negative)
Does replaying important episodes more often help? With true importance as an oracle, compared with uniform replay, on Qwen3-0.6B without thinking:

| Condition | Recall A / B / C | Order | "Yes" to never-happened |
|---|---|---|---|
| No sleep | 50% / 46% / 40% | 46% | 100% |
| RAG, 3 retrieved episodes | 73% / 69% / 77% | 45% | 89% |
| Uniform replay | 57% / 52% / 49% | 49% | 100% |
| Importance oracle | 56% / 52% / 47% | 43% | 100% |

Oracle − uniform: −1.6 points (95% CI −8.2/+4.8) → **pre-registered stop rule met**. A diagnosis showed the memories were stored but only retrievable with thinking, and that the date cue drifted towards routine moments: an *access* failure, not a *storage* failure. With ~20 episodes in one day-level drawer, day 8 recalls 16/20 facts but days 9-10 only 1-2: interference inside the same drawer. **Decision: one drawer per episode.**

## Step 1 · A key trained inside the drawer (negative)
A small key learned inside each drawer to address it behaves like a fragile password. A multi-perspective review concluded that the key must live **outside the weights**, as in hippocampal indexing theory (Teyler & DiScenna), where the hippocampus stores an index to cortical traces rather than the content.

With one drawer per episode and a date/time index the bench reached **20/20 facts (16/20 on paraphrases)** against 3/20 for a day-level drawer. But the date was also in the question, which is unrealistic. Hence the next step.

## Step 2 · An index without dates
26 hand-written questions (days 8-9), pool of all 291 episodes, chance top-1 = 0.3%.

| Method | Top-1 / top-3 (291 episodes) | Top-1 if the day is known | MRR |
|---|---|---|---|
| BM25, text only | 1 / 5 | 13 | - |
| BM25 + LLM-written keys (1.7B) | 6 / 8 | 15 | - |
| Embedding + BM25 + keys (RRF) | 12 / 15 | 19 | 0.56 |
| Embedding centred on the day | 8 / 16 | 23 | 0.48 |
| Keys only | 3 / 6 | 9 | 0.20 |
| **Embedding, text only (Qwen3-Embedding-0.6B)** | **14 / 20** | **24/26** | **0.67** |

Pre-registered target (70% top-1, 85% top-3) **not reached** (54% / 77%), but close; with the day as a weak context cue, 92%. Lessons: the embedder matters, keys do not. LLM-written keys, BM25 and day-centring all *hurt* semantic search. The 0.6B cannot write keys (it copies the episode). Within the 7 episodes of a day the embedding picks the right one **13/14**. Each key is about 2 KB, so a million episodes fit in about 2 GB of RAM.

![E5 index](../figures/e5_index.png)

## Step 3 · Opening the drawer with a new question: varied-cue sleep
Old drawers trained only with a date/time cue do not open without it: asked without the date, they answer generically ("To measure blood sugar you should follow these steps...") and scoring them with the question *hurts* the index (AUC 0.54-0.55).

**Varied-cue sleep** (like CA3 pattern completion): each drawer learns 9 different cues: 3 with date/time, questions written at night by the 1.7B, a title, and fragments of the facts. Test questions were never used in sleep. Thinking on, 14 true questions of day 9, no date.

| Test | Facts recalled | Episode recognised |
|---|---|---|
| Old drawers (date/time cue only), right drawer | 3/40 | 7/14 |
| **New drawers, right drawer** | **21/40** | **12/14** |
| **New drawers, drawer chosen by the index** | **21/40** | **11/14** |
| New drawers, wrong drawer (7 questions) | 0/20 | tells its own episode 1/7 |

Replication on three days and two seeds:

| Series | Facts (right drawer) | Episode recognised | Wrong drawer: facts / tells its own episode |
|---|---|---|---|
| day 9, seed 1 | 21/40 (53%) | 12/14 | 0/20 / 1/7 |
| day 9, seed 2 | 19/40 (48%) | 10/14 | 0/20 / 5/7 |
| day 8, seed 1 | 26/40 (65%) | 8/12 | 0/20 / 4/6 |
| day 10, seed 1 | 35/48 (73%) | 11/14 | 0/24 / 2/7 |

**The result holds** (48-73% of facts, 67-86% of episodes). The wrong drawer never gives the requested facts but often confidently tells its own episode (12/27).

### A bigger cortex: Qwen3.5-2B
Same sleep (40 steps, r16, lr 2e-4, varied cues), full day 9:

| | Qwen3.5-2B | Qwen3-0.6B |
|---|---|---|
| Facts on true questions, right drawer | **40/40** | 21/40 |
| Index without date picks the right drawer | 13/14 | 13/14 |
| Seconds per answer · VRAM at test | 52 s · 3.6 GB | 76 s · 1.2 GB |
| Sleep per drawer · VRAM · disk | ~3.5 min · 5.8-6.3 GB · **42 MB** | ~4 min · 2.5 GB · ~20 MB |

With the 2B, recall becomes complete (+48 points). The disk cost per drawer is the price, and the reason for the scale test.
Engineering notes: `triton-windows` + `flash-linear-attention` cut a sleep step from 1.11 s to 0.28 s; on Windows the PyTorch allocator reserved 14.5 GB of shared memory with 5.9 GB in use, fixed with `torch.cuda.set_per_process_memory_fraction(0.95)` and gradient checkpointing.

![E5 drawers](../figures/e5_drawers.png)

## Step 4 · "This never happened" (open problem)
The question: asked about an event that never happened (e.g. "knee surgery" when the episode was about a cataract operation), can the system say no? Every approach was run against a pre-registered criterion (usually AUC > 0.8 and at most 1 true memory rejected out of 14) and, crucially, against a **control without the memory**, which detects judges that only measure how plausible a sentence is.

| Approach | Key number | Verdict |
|---|---|---|
| Familiarity: max similarity to the index with a threshold | off-topic separated (AUC 0.93-1.00); never-happened with the day's vocabulary at chance (0.39-0.57) | ❌ |
| Drawer likelihood of the question | AUC 0.54, right drawer first 2/14 | ❌ |
| Lexical detail check on the recalled text | AUC 0.42 (never-happened events use the day's words and look *more* covered) | ❌ |
| NLI (mDeBERTa-xnli) | 0.59 | ❌ |
| 1.7B judge | 0.74, but **0.73 without the memory**: the memory adds nothing (0.54 after removing plausibility) | ❌ |
| Question-memory affinity (drawer vs base likelihood) | 0.78 vs 0.80 for a trivial lexical control; loses 35% of true memories | ❌ |
| Source gate / attribute gate (recall-to-reject) | 0.47-0.84 on tiny groups / 0.58-0.60 | ❌ |
| Large proprietary LLM as blind judge | never accepts a false event (0/15) but accepts only 17/40 true ones, because the 0.6B's recall is incomplete | ceiling ~0.70 |
| Qwen3-4B vs 8B judges (4 bit) | AUC 0.74 / 0.72; 8B rejects almost everything and leans on plausibility (0.78 without memory) | ❌ |
| 2B drawers + 4B judge, full day | recall 40/40, but 11/20 never-happened accepted (8/10 "near" ones) | ❌ |
| Judge v2 (neutral prompt, whole-word "Sì") | false accepted 11/20 → 3/20, but only 8/14 true accepted; unstable under option swap | ❌ |
| Natural answer: base 2B answers with the recalled memory in context | true confirmed 11/14, false accepted 9/20, corrections 2/10 | ❌ |

Three bugs found in the judge, all biased towards "yes": the prompt showed the question with the false detail; the wording was lenient; and "Sì" was read from its first token only ("Sì" = "S" + "ì" in the Qwen tokenizer). Without any memory text the judge rarely says yes; the yes appears as soon as *any* memory text is shown, even from the wrong drawer.

**Conclusion:** with 0.6-4B models, "never happened" is a **known limit** of this architecture, documented rather than forced. A tempting shortcut, training drawers to answer "no", was rejected because it would pass the benchmark without solving the problem.

## Step 5 · Blind reconstruction (positive)
Diagnosis from E4 and Step 4: the question **contaminates the reconstruction**. When a drawer reads "...and did you buy insulin syringes?", it rebuilds the episode with the syringes in it.

Design principle adopted: **the question selects the drawer, but never enters the reconstruction of the memory** (a blind cue), plus a source tag that separates *lived* from *told* material (only lived episodes are consolidated). This mirrors how the brain limits suggestion: recall first, then compare with the cue.

Three-arm test: 44 questions of day 9 (14 true, 10 never happened, 20 "same role": a real slot with a false filler), 2B drawers, 3 samples per reconstruction, blind grading by a large LLM on 132 cases, same responder (2B base without thinking).

| Arm | Contaminated memory | True confirmed | Never happened: accept / correct / "don't remember" | Same role: accept / correct / "don't remember" |
|---|---|---|---|---|
| A: drawer reads the question | 4/20 | 12/14 | 3 / 3 / 4 | 12 / 5 / 3 |
| B: generic prompt | **0/20** | 12/14 | 2 / 3 / 5 | 9 / 9 / 2 |
| C: date/time cue from the index | **0/20** | 12/14 | 2 / 3 / 5 | 9 / 9 / 2 |

True facts kept in the memory: 114/120 in all arms.

**Verdict (pre-registered): grey zone.** The memory is clean (contamination 4/20 → 0/20) and true facts are kept (95%). False events accepted in the final answer drop from 15/30 to 11/30 (−27%; the criterion was −30%), and corrections rise from 5 to 9. The remaining bottleneck is the responder, which still sees the false question; the next step is an explicit comparison between the clean memory and the question.

![E5 blind](../figures/e5_blind_reconstruction.png)

## What E5 establishes
- The working memory pipeline is: **content index outside the weights (~2 KB per episode) → per-episode drawer trained with varied cues → blind reconstruction → answer**. It is the hippocampal scheme: an index in the hippocampus, a trace in the cortex, completion from a partial cue, recall before comparison.
- The weak point is truth monitoring ("never happened"), which in the brain depends on mature prefrontal source monitoring; small models do not provide it.
- The cost point is disk: 20-42 MB per drawer for ~1 KB of text. A memory system that is supposed to beat RAG must measure this at scale before promising anything.

## Main files
Data in `indice/`: `domande_indice.json` (hand-written questions), `chiavi_*.json` (LLM keys), `prova_*.json` (replications), `cieca*_*.json` and `naturale_*.json` (blind-graded cases with their keys), `affermazioni_mano.json`. Scripts: `indice_senza_data.py`, `sonno_indizi.py`, `q35_giorno.py`, `ricostruzione_cieca.py`, `controllo_dettagli.py`, `giudice_coerenza.py`, `giudice_v2.py`, `affinita.py`, `porta_fonte.py`, `porta_attributo.py`, `bivio_giudice.py`, `risposta_naturale.py`.
