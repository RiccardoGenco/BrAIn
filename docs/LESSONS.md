# Lessons: negative results and method errors

**English** · [Italiano](it/LEZIONI.md)

Negative results are first-class results in this project. This page collects them in one place: what was tried, what happened, why, and what changed afterwards.

## Negative results

| Idea | What happened | Why (best explanation) | What changed |
|---|---|---|---|
| **Absolute internal clock** (E2) | Order readable on training sentences (tau 1.0), chance on paraphrases (tau ≈ 0) | The time signal attached to surface words, not to the episode | Order is recovered by reliving the sequence (TCM) |
| **More question formats without reliving** (E2) | Free recall 4/5 → 0/5, days mixed | With similar dates as the only key, variety confuses instead of strengthening | Formats are useful only with a good key and reliving |
| **Topic branches** (E3) | Same recall as one adapter, 2-3× more false memories | Similar days in one adapter interfere | One drawer per episode |
| **Adapter merging** (E3) | Perplexity 4,600-8,500 | LoRA deltas trained separately are not additive | No merging; far drawers via the text shelf |
| **"Hot" root adapter** (E3) | 0.10 recall | Consolidating many memories into one small adapter reintroduces interference | Myelination idea on hold |
| **Plain relive vs literature baselines** (E4) | −6.8 / −7.8 points vs MCT / PAM on paraphrases | Plain relive does not handle paraphrases | Add explicit comparison and paraphrases (E+C+R) |
| **NREM tutor phase** (E4) | 15% yield in pre-flight, 0 usable teacher answers | Leak filter on all 3-grams discarded ordinary phrases; teacher thinking did not close within budget | Dropped the external tutor; memories "light up" by internal signals instead |
| **Importance-weighted replay** (E5) | Oracle − uniform = −1.6 points | Memories were stored but not accessible without thinking | One drawer per episode, varied cues |
| **Key trained inside the drawer** (E5) | Fragile, opens only with the exact cue | It is a password, not an index | Index outside the weights |
| **LLM-written keys, BM25, day-centring** (E5) | All below a plain embedding | Small models copy text instead of abstracting; lexical overlap is low by design | Plain content embedding |
| **"Never happened" detectors** (E5) | Familiarity, coverage, NLI, judges 1.7-8B, affinity, gates: ≤ 0.74 AUC | Judges measure plausibility or the mere presence of memory text | Documented as a known limit at 0.6-4B |
| **Frozen-state critic for fine features** (E6) | Category generalises (0.72), colour within category does not (0.61) | Colour of unseen paraphrases is weakly encoded in frozen states | Weight change needed (LoRA) |
| **Prompted hypothesis induction** (E6) | 0/4 true rules in four variants; loses to RAG with thinking | 2B lists cases; 4B finds traits but runs out of thinking; priors beat in-context evidence | Learn in the weights from outcomes |
| **Open perception → symbolic rules** (E6) | Invented attributes, mislabelled intensity | Unstructured perception too noisy for exact rules | Do not insist on this path |
| **Mirror world with LoRA ≤ 16 steps** (E6) | Prior not overturned | Not yet known (dose, layer, lr) | Replicate, then outcome-driven training |

## Method errors caught (and how)

| Error | Effect | Caught by | Fix / rule |
|---|---|---|---|
| Shuffled-list reordering used as a memory test | Measured copying, not memory | Ceiling with diary in prompt also failed | **Always measure the ceiling first** |
| Trainable time reader | Memorised dates by itself | Design review | Fixed random direction with 2 fitted numbers |
| Testing order without thinking on 0.6B | Chance even with the diary | Ceiling table | Order tests only on 1.7B with thinking |
| Under-trained adapters (E3 run 1) | Recall ≈ 0 everywhere | Training loss 0.3-0.7 | Train every adapter until memorised |
| Early stopping watching rehearsal text (E3 run 2) | Single adapter stopped early, unfair comparison | Per-condition loss check | Stop on the memory material only |
| `\n` inside a Windows path in a batch file (E4) | Safety check silently skipped (line read as a comment) | Log reading after the night | Forward slashes; scripts exit with an error code on failed gates |
| Judge prompt contained the false detail | Bias towards "yes" | Audit of the judge | Never show the question's claim as the memory's |
| Reading "Sì" from its first token only | Bias towards "yes" (2B/4B) | Comparison across tokenizers | Sum single-token variants or score the whole word |
| Option order effect in judges | Answers flipped when options swapped | Swap control | Always test both orders |
| Model-written test claims copying the question | Null contrast | Inspection | Hand-written claims, written blind to the answers |
| Allocator on Windows reserving shared memory | 14.5 GB reserved, 5.9 GB used, slow | VRAM monitoring | Cap per-process memory at 95%, gradient checkpointing |
| Choosing the best layer after seeing results | Optimistic numbers | Pre-registration | Primary layer fixed in advance; others reported as secondary |

## Principles that came out of these
1. **Ceiling first.** If the model cannot do it with the information in front of it, the test measures something else.
2. **Fix the verdict rule before the run.** Scripts print PASS / GREY ZONE / FAIL against thresholds written in the protocol.
3. **Every judge gets a control without the memory.** Otherwise plausibility passes for memory.
4. **Keep failed runs** with their reason in the folder name.
5. **Do not insist.** Two failures against a fair criterion close a line of work.
6. **No benchmark shortcuts**, even when they would turn a red number green.

## Behaviour track, December 2026 (E7-E8)
- **Controls must break the rule.** A shuffled control that kept 14 of 16 outcomes, plus best-of-doses selection, produced a claim (weights overturn the prior in a mirror world) that disappeared with rule-breaking permutations on 5 new seeds. Permutations are now checked, and doses are fixed in advance.
- **Fear belongs in a dedicated site.** A System 1 made of an ensemble of small networks equalled its shuffled control; a sparse "mushroom body" code with one dedicated danger output was the best learner.
- **A good eye is not enough.** With DINOv2 every learner matched perfect perception, yet all stayed near base rate: what was missing was a prior for simple hypotheses, as an ideal Bayesian learner showed.
- **Hypotheses need the right axes.** A System 2 on PCA/ICA axes of the eye got worse with more data, because the true features are not separate axes there.

## Behaviour track, December 2026 (E9-E11)
- **Where a signal enters matters more than the signal.** The hippocampus's goal estimate given as a reward misled the striatum; the same hippocampus *acting*, with an arbiter, beat both parts. Fear bound to the whole scene paralysed the agent; bound to the touched object it taught.
- **Perceptual aliasing is a memory problem.** On pixels, an episodic memory without a sense of direction confused different headings; proprioception in the key fixed it, as head-direction cells do in the brain.
- **Variety protects, it does not teach.** Replaying an episode in several forms removed the damage of identical repetition but gave no generalisation to new paraphrases; reordering sentences did as much as reformulating them.
- **Teach the preference, not the form.** Supervised training on liked replies collapsed the model; a preference loss on the model's own replies, with a KL anchor, rollback and mixed replay, learned the taste with no damage.
- **Gates need power.** A rate threshold measured on 96 samples stopped a run that a count-based gate later passed.
- **Estimate time from measured steps.** Generation ran about three times slower than the first estimate; the long run was planned again from the pilot's timings.
- **Do not insist.** Habit transfer (three tries) and meaning from surface variety (two steps) were closed and documented instead of repeated with more seeds.

