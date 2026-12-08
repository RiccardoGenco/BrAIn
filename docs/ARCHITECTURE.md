# Architecture

**English** · [Italiano](it/ARCHITETTURA.md)

brAIn is not one model but a small **system of modules** around a local language model. The language model plays the cortex: it reasons and holds what is already consolidated. The other modules do what a language model alone cannot: record episodes at once, find them again, consolidate them during sleep without forgetting, and learn from the outcomes of its own choices.

This document describes the design **as it stands after the experiments**, and keeps a short record of the ideas that were tested and abandoned, because the reasons they failed shaped the current design.

## Design compass
At every decision: *how does the brain do it?* Not to copy neurons, but because the brain already solved memory, forgetting and energy cost with limited resources. The compass is used when it leads to a better measured result and dropped when it does not.

Three scientific anchors:
- **Complementary Learning Systems** (McClelland, McNaughton & O'Reilly 1995; Kumaran, Hassabis & McClelland 2016): fast hippocampal learning of single episodes, slow cortical learning of regularities, sleep replay interleaving new and old material.
- **Hippocampal indexing theory** (Teyler & DiScenna 1986): the hippocampus stores an *index* pointing to cortical traces, not the content itself; a partial cue reactivates the whole trace (pattern completion in CA3).
- **Temporal Context Model** (Howard & Kahana 2002): time is not a timestamp; each memory is encoded in a slowly drifting context, and order is recovered by reinstating neighbouring memories.

## Three time scales
- **Wake (seconds).** Answer, retrieve useful memories, record every new episode. Weights do not change.
- **Sleep (minutes, triggered explicitly for now).** Select episodes, replay them, consolidate into new adapters, self-test, accept or roll back.
- **Maturation (weeks to months).** The rules of learning themselves change: plasticity, which strategies work, how memory is organised. Not built yet.

## Modules

| Brain area | Role in the brain | brAIn module | Implementation | Evidence |
|---|---|---|---|---|
| Hippocampus (index) | Knows where each memory's pieces are | **Episode index** | One content embedding per episode (Qwen3-Embedding-0.6B, ~2 KB), outside the weights; optional day as context cue | E5: 13/14 within a day, 14/26 top-1 among 291 |
| Hippocampal trace in cortex | Stores the episode | **Drawer** | One small LoRA per episode on the base model, saved on disk, loaded on demand | E3: false memories 0.01 vs 0.38-1.28 |
| CA3 pattern completion | Whole memory from a partial cue | **Varied-cue sleep** | Each drawer is trained on ~9 different cues: date/time, night-written questions, title, fact fragments | E5: facts 3/40 → 21/40 (0.6B), 40/40 (2B) |
| Sleep replay | Moves episodes to cortex, interleaved with old ones | **Consolidator** | Relive the day in order inside the thinking, with explicit comparison and paraphrases; generic rehearsal against forgetting | E2, E4: order 54% → 79-100% |
| Source monitoring (prefrontal) | Recall before judging; lived vs heard | **Blind reconstruction + source tag** | The question selects the drawer but never enters reconstruction; only "lived" episodes are consolidated | E5: contamination 4/20 → 0/20 |
| Shelf (raw memory) | - | **Text archive** | The original text is always kept; a pruned drawer can be rebuilt from it | E3: 0.86 recall from shelf |
| Amygdala, striatum, dopamine | Fast valence, cue → outcome, reward prediction error | **System 1** | "Mushroom body": sparse random code over the eye, SARSA(λ) values, fear in a dedicated output bound to the touched object | E8, E9: learns by similarity and acts; fear on the whole scene becomes a phobia |
| Hippocampus (acting) | Memory-guided behaviour before habits form | **Episodic control + arbiter** | Best return per situation, keyed on view + head direction; acts when it knows the situation, otherwise the mushroom body acts | E9: 1.00 vs 0.89 alone, also on DINOv2 pixels |
| Implicit memory in cortex | Preferences and habits without recollection | **Preference night** | KTO on the model's own rated replies, KL anchor to the base, 4.7 MB LoRA on upper MLPs, rollback on drift | E11: 0.88-0.93 vs ≤ 0.73 for text rivals |
| Prefrontal cortex | Deliberate reasoning, correction of instinct | **Cortex** | The base LM with thinking, reading the recalled memory and System 1's first reaction | - |
| Working memory | Few active items | **Workspace** | The prompt, with a fixed small budget | - |
| Default mode network | Self-model | **Identity** | Planned: an identity core and a first-person diary written at each sleep | not built |

## A wake cycle
1. A question or an experience arrives.
2. **System 1** gives a fast reaction from learned cue → outcome values (approach, avoid, caution).
3. The **index** finds candidate episodes by content.
4. The selected **drawer** reconstructs the episode from a neutral prompt (or its date/time cue), *without seeing the question*.
5. The **cortex** answers with the clean memory, the question and the instinct in view; it can confirm or correct the instinct.
6. The new episode goes to the **episodic buffer** with time, importance signals and a source tag.

## A sleep cycle
1. **Select** episodes. Importance from surprise, reasoning effort and revisits was proposed; an oracle test showed no gain over uniform replay at this scale (E5, step 0), so selection is currently uniform.
2. **Replay** each episode with varied cues, and the day in order with reliving, comparison and paraphrases; mix generic rehearsal material.
3. **Train** one new drawer per episode (and, in the behaviour track, update System 1 from outcomes).
4. **Self-test** on held-out cues and model-health checks (perplexity, arithmetic, false "yes" rate); roll back on failure.
5. Keep the raw text on the shelf.

## Memory tiers ("near and far drawers")
- **RAM:** the index (a million episodes ≈ 2 GB).
- **SSD:** the drawers, loaded one at a time in milliseconds. Today 20-42 MB each (rank 16); the target is ≤ 1 MB with lower rank and fewer layers.
- **Shelf:** raw text, always.
- **Buried memories:** unused memories reduced to gist + key, with the full text compressed on disk, and exhumed when their scene or a strong cue returns. Tested in the 10-day body life (E9: budget 200 of ~710 memories, no loss of behaviour, 3.4 KB per episode) and used in the prototype ([`SYSTEM_V0.md`](SYSTEM_V0.md)). Choosing *what* to bury by importance gave no gain over random burial at that scale.

Hard constraint: brAIn exists to beat retrieval in some contexts. A design that stores 42 MB of weights for 1 KB of text does not, so size at scale must be measured before any scalability claim (see the scale test in [`experiments/UNFINISHED.md`](experiments/UNFINISHED.md)).

## Models
- **Development:** Qwen3-0.6B and Qwen3-1.7B (validity rule: order and comparison tests only on the 1.7B with thinking).
- **Current cortex and System 1:** Qwen3.5-2B with LoRA (fast kernels on Windows: `triton-windows`, `flash-linear-attention`).
- **Reasoner / proposer / judge:** Qwen3-4B in 4-bit (bitsandbytes). Qwen3-8B as judge was tested and was not better.
- **Index:** Qwen3-Embedding-0.6B.
- **Candidate larger cortex:** a dense 9B in 4-bit with QLoRA, if it fits; a 30B mixture-of-experts in bf16 does not fit the hardware as is.

## Ideas tested and abandoned
| Idea | Why it was dropped | Where |
|---|---|---|
| Absolute internal clock stamped in the weights | The stamp sticks to words; paraphrases at chance | E2 |
| Tree of LoRA by topic (root + branches + migration to the root) | Topic branches multiply false memories by 2-3; the "hot" root remembers little | E3 |
| Merging adapters | Destroys the model | E3 |
| Key trained inside the drawer | Becomes a fragile password; the key must be outside the weights | E5 |
| LLM-written retrieval keys, BM25, day-centred embeddings | All worse than a plain content embedding | E5 |
| External tutor writing night questions (NREM phase) | Low yield, slow, leak filter too strict | E4 |
| Importance-weighted replay | No gain over uniform with oracle importance | E5 |
| A yes/no judge for "never happened" | Measures plausibility or familiarity, not truth | E5 |
| Prompted rule induction with 2-4B models | Lists cases, invents attributes, priors win | E6 |
| Training drawers to answer "no" | Rejected on principle: a benchmark shortcut | E5 |
| Hippocampus as a reward bonus for the striatum; habit by watching or by sleep replay of successes | Misleads or does not transfer; three attempts | E9 |
| A Hebbian concept hub over frozen encoders | No better than a linear map on the same pairs | E10 |
| Sleep with the model's own reformulations to learn meaning | No gain over no sleep on unseen paraphrases | E10 |
| Supervised fine-tuning on liked replies | Learns the form, collapses the model | E11 |

## Where it is going
1. **Behaviour from experience** (current focus): the preference night of E11 on harder, multiple and real tastes; System 1 acting in a sandboxed browser (the terrarium); fear bound to the touched object in a learned way; character over a long simulated life, with stress tests for dysfunctional drift.
2. **Meaning across forms:** still open after E10; candidates are consolidating a concept label instead of raw text, or leaving meaning to explicit reasoning.
3. **Scale:** ≤ 1 MB per memory, compaction of the index under a fixed budget, priority that rises with use.
4. **Full loop:** a first day → night prototype runs on one PC ([`SYSTEM_V0.md`](SYSTEM_V0.md)); it now needs evaluation with real conversations.
5. **Identity and dreams:** a stable self-model; a sleep phase that generates hypothetical scenarios, tagged as dreamed and never consolidated as fact.
