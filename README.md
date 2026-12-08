# brAIn

**English** · [Italiano](README.it.md)

**A small software brain that is changed by what it lives through. It records experiences by day, consolidates them into its weights during "sleep", and is meant to develop preferences, aversions, reflexes and habits from the consequences of its own actions, not from rules written by hand.**

Today's AI assistants do not live: they read notes. Their weights are frozen, and when they seem to remember you, someone has handed them a page of notes before they answer. brAIn explores the alternative on a gaming PC, using one question as its compass: *how does the brain do it?*

brAIn is an open research diary, not a product. Every experiment in this repository ran on a single consumer PC (one RTX 4060 with 8 GB of VRAM, 16 GB of RAM) with small open models (Qwen3-0.6B, Qwen3-1.7B, Qwen3.5-2B, Qwen3-4B in 4 bit). Each test was written down with its hypothesis, its protocol, a success criterion fixed *before* the run, the result, and what it means. Failures are reported with the same care as successes, because most of what this project learned came from them.

<p align="center">
  <img src="docs/figures/e3_drawers.png" width="92%" alt="Per-episode adapters remove false memories">
</p>

---

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [Why this project](#why-this-project)
3. [The architecture in one picture](#the-architecture-in-one-picture)
4. [The experiments](#the-experiments)
5. [Benchmarks against rivals](#benchmarks-against-rivals)
6. [What did not work](#what-did-not-work)
7. [Limitations](#limitations)
8. [How to reproduce](#how-to-reproduce)
9. [Repository layout](#repository-layout)
10. [How the research is run](#how-the-research-is-run)
11. [What is new and what is not](#what-is-new-and-what-is-not)
12. [Status and roadmap](#status-and-roadmap)

---

## Results at a glance

| # | Question | Result | Verdict |
|---|---|---|---|
| E1 | Can a single "night" of LoRA training put a day's events into the weights? | 5/5 days retold in the exact order after sleep (0/5 before), also with unseen questions | ✅ memory enters the weights |
| E2 | Can the model then *use* that memory, e.g. "what came first?" | Plain sleep: 45-48% (chance). **"Relive the day" sleep: 86-100%** on original wording, 45-67% on unseen paraphrases. An "internal clock" stamped on each memory fails (stamp sticks to the words) | ✅ reliving works, ❌ internal clock |
| E3 | One adapter for everything, one per topic, or one per episode? | **One adapter per episode: 0.56 exact recall, 0.01 false memories per recall** vs 0.32 / 0.38 for a single adapter and 0.38 / 1.28 for topic branches (3 seeds) | ✅ episodes must be kept apart |
| E4 | Which way of sleeping best recovers order? | Relive + explicit comparison + paraphrases: **79%** vs 54% plain relive, 60-62% for adapted literature baselines (MCT, PAM) | ⚠️ +25 points, p = 0.07 (2 nights) |
| E5 | Can the right memory "drawer" be found and opened without a date? | Content embedding index: right episode 13/14 within a day, 14/26 top-1 among 291 episodes. **Varied-cue sleep: facts recalled 3/40 → 21/40** (replicated 48-73% on 3 days, 2 seeds); on Qwen3.5-2B **40/40** | ✅ index outside the weights, completion inside |
| E5 | Does the question contaminate the recalled memory? | **Blind reconstruction** (the question selects the drawer but never enters recall): contaminated memories **4/20 → 0/20**, true facts kept (114/120) | ✅ clean recall, ⚠️ final answer still accepts some false events |
| E5 | Can the system say "this never happened"? | Six approaches (familiarity, lexical check, NLI, 1.7B/4B/8B judges, affinity) all ≤ 0.74 AUC, and controls show they mostly measure plausibility | ❌ open problem, documented |
| E6 | In a simulated world with hidden rules, does experience shape behaviour and generalise? | No-LM rivals: names-only Q-table 0.62 on never-seen things, trait-linear 0.94; simple avoidance keeps a fear forever. A frozen 2B's states generalise only by category (0.72). Prompted rule induction: 0/4 true rules, and the model's prior beats the evidence in its prompt | ⚠️ behaviour must be learned in the weights |
| E7 | Where does a rule learned from outcomes live in the network? | Rank-4 LoRA on one band of layers: **hue rules are learned exactly only in high layers, intensity rules only in low/middle layers (5/5 seeds each)**. An **arbiter** that weights layer bands by their error on lived episodes beats every fixed choice (Brier 0.175 vs 0.234, shuffled-error control 0.290; 20 worlds) | ✅ position matters, ⚠️ composite rules and paraphrases weak |
| E8 | Can it learn from images instead of words? | DINOv2 "eye" is not the bottleneck. An insect-inspired **"mushroom body" System 1** nearly halves the error in a similarity world (0.132 vs 0.230 base rate); a hypothesis-testing **System 2** helps on rules; a **COVIS arbiter** stays within 0.01 of the best system in both worlds without knowing which one it is in. Observing only, no method learns fear from one event | ✅ two systems + arbiter |
| E9 | What happens when it acts, with a body that feels pain? | In a MiniGrid lava world **one-shot fear bound to the whole scene becomes a phobia** (0% success); bound to what the action touches it nearly works. **Hippocampus acts, mushroom body learns, an arbiter chooses: 100% on all 10 seeds** vs 89% for episodic control alone, also on DINOv2 pixels once the hippocampus knows its heading. A 10-day life with nights, a SQLite diary and memory burial keeps behaviour at 3.4 KB per episode. Habit transfer into the mushroom body failed three times | ✅ System 1 for a body, ❌ habit transfer |
| E10 | Can meaning be separated from form (paraphrases, words ↔ images)? | A Hebbian concept hub over frozen encoders does not beat a linear map trained on the same pairs (AUC 0.61 vs 0.74). Sleep that relives each episode in the model's own reformulations: **no sleep arm beats no sleep on unseen paraphrases** (0.353 vs 0.298); identical repetition makes it worse (0.428) | ❌ meaning is not learned this way |
| E11 | Can the weights learn a *behaviour* from 👍/👎 better than a model reading notes? | Supervised training on liked replies collapses the model (B5). **A KTO night with a KL anchor (4.7 MB LoRA) reaches 0.88-0.93 on 40 unseen topics with an empty prompt, vs 0.15-0.73 for a nightly written profile, 0-0.08 for RAG and 0.20 for the base; with 3k tokens of other talk 0.78 vs ≤ 0.20** (2 seeds, simulated user) | ✅ first case where weights beat text |

**The central question, stated plainly:** until E10, learning in the weights had never beaten the simplest serious rival, the same model reading its own memories as text (in E6 the rival won, Brier 0.156 vs 0.179). **E11 is the first case where it does:** a taste learned overnight from 👍/👎 holds with an empty prompt and in a long conversation, where the written profile and RAG fail. The evidence is still small (2 seeds, 40 test prompts, one simple taste, a simulated user), and facts and meaning across paraphrases remain better served by text.

Every number above links to a full write-up in [`docs/experiments/`](docs/experiments/), and every figure is regenerated from the result files by [`scripts/make_figures.py`](scripts/make_figures.py) and [`scripts/make_svg_figures.py`](scripts/make_svg_figures.py).

<p align="center">
  <img src="docs/figures/e11_taste.svg" width="49%" alt="E11 taste learned overnight">
  <img src="docs/figures/e9_rounds.svg" width="49%" alt="E9 hippocampus and mushroom body with an arbiter">
</p>

<p align="center">
  <img src="docs/figures/e7_arbiter.svg" width="49%" alt="E7 arbiter">
  <img src="docs/figures/e8_two_systems.svg" width="49%" alt="E8 two systems">
</p>

<p align="center">
  <img src="docs/figures/e2_order_accuracy.png" width="48%" alt="E2 order accuracy">
  <img src="docs/figures/e5_blind_reconstruction.png" width="50%" alt="E5 blind reconstruction">
</p>

---

## Why this project

Language models do not learn from their own experience. Their weights are frozen before deployment, and every "memory" product today keeps memories *outside* the model:

1. **Everything in the prompt.** Works until the context fills up.
2. **Retrieval (RAG).** Good for exact facts, weak when the question does not resemble the stored words, or when the answer is a regularity spread over many episodes ("what do I usually do on Tuesdays?").
3. **A rewritten profile.** A text summary updated now and then and always in the prompt.

In all three cases the model reads notes; it does not remember. Changing the weights with a small training run (LoRA) is now cheap enough for one consumer GPU, but three obstacles remain: **catastrophic forgetting**, the gap between **remembering and using** a memory (the *reversal curse* and its relatives), and **false memories**.

The brain solves the same three problems with limited resources, so brAIn uses one design compass: *at every choice, ask how the brain does it*. Not to copy neurons, but because the brain has already found working trade-offs between speed, stability and cost.

The neuroscience starting point is **Complementary Learning Systems** theory (McClelland, McNaughton & O'Reilly, 1995; Kumaran, Hassabis & McClelland, 2016): a fast hippocampus that stores single episodes at once, a slow cortex that extracts regularities, and sleep replay that moves one into the other while interleaving old memories to avoid forgetting.

---

## The architecture in one picture

```mermaid
flowchart LR
    subgraph DAY["Wake (seconds)"]
        Q[Question / experience] --> IDX[Hippocampal index<br/>~2 KB embedding per episode]
        IDX -->|selects drawer| DR[Episode drawer<br/>LoRA on the base model]
        DR -->|blind reconstruction<br/>question never enters| MEM[Recalled episode]
        MEM --> CTX[Cortex: base LM answers<br/>with memory + question]
        Q --> S1[System 1 value head<br/>fast instinct from past outcomes]
        S1 --> CTX
        Q --> BUF[Episodic buffer<br/>text + time + importance + source]
    end
    subgraph NIGHT["Sleep (minutes)"]
        BUF --> SEL[Select episodes<br/>importance, surprise, revisits]
        SEL --> REP[Replay: relive the day in order<br/>+ varied cues + old-memory rehearsal]
        REP --> TRAIN[Train new drawers / System 1]
        TRAIN --> TEST[Self-test and rollback]
        TEST --> DR
        TEST --> S1
    end
    BUF -.->|raw text kept on the shelf| SHELF[(Text archive)]
```

The full design, with the mapping of each module to a brain area and the reasons behind each choice, is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The short version:

| Brain | brAIn | Status |
|---|---|---|
| Hippocampus (index) | One small content vector per episode, kept outside the weights | Tested (E5) |
| Hippocampal-neocortical trace | One small LoRA "drawer" per episode | Tested (E3, E5) |
| Pattern completion (CA3) | Drawers trained on varied partial cues during sleep | Tested (E5) |
| Sleep replay | Relive the day in order, interleaved with old material | Tested (E1, E2, E4) |
| Source monitoring | Question selects the drawer but never enters reconstruction; "lived" vs "told" tag | Tested (E5) |
| Amygdala / striatum (System 1) | "Mushroom body": sparse random code, fear written in one dedicated output, dopamine-like error; becomes a policy when it acts | Partly working (E8, E9): learns by similarity and acts; one-shot fear must be bound to the touched object or it becomes a phobia |
| Hippocampus (fast learning to act) | Episodic control keyed on the view plus head direction; acts first, an arbiter hands over to the mushroom body in new situations | Works (E9): 100% with the arbiter, on symbols and on DINOv2 pixels |
| Implicit preference (cortex) | A 4.7 MB LoRA trained each night with KTO on the model's own rated replies, KL-anchored to the base | Works (E11) on one simulated taste; wired into the prototype |
| Prefrontal rule system (System 2) | Simple hypotheses (1-2 features) scored on the outcomes | Works on true features; fails on entangled perceptual axes (E8) |
| Arbitration between systems | COVIS-style arbiter, and an arbiter over LoRA layer bands, both driven by each part's own error | Tested (E7, E8) |
| Neocortex (learning from outcomes) | Small LoRA per band of layers on Qwen3.5-2B | Tested (E7): position matters |
| Visual cortex | DINOv2-small as a frozen eye | Tested (E8): sufficient |
| Prefrontal cortex (language) | The base LM reasons on what is recalled | Base model |

---

## The experiments

Each experiment has its own page with hypothesis, protocol, pre-registered criteria, full result tables, errors found along the way, and conclusions.

| Page | What it asks | Model(s) | GPU time |
|---|---|---|---|
| [E1 · First sleep](docs/experiments/E1_first_sleep.md) | Does a memory enter the weights after one night? | Qwen3-0.6B | minutes |
| [E2 · Time and reliving](docs/experiments/E2_time_and_reliving.md) | Internal clock or reliving the sequence? | Qwen3-0.6B, 1.7B | ~3 h |
| [E3 · Memory drawers](docs/experiments/E3_memory_drawers.md) | One adapter, topic branches, or one adapter per episode? 11 conditions, 3 seeds | Qwen3-0.6B | ~3 h |
| [E4 · Ways of sleeping](docs/experiments/E4_ways_of_sleeping.md) | Relive variants vs adapted literature baselines (MCT, PAM) | Qwen3-1.7B | ~10 h |
| [E5 · Episodic index and drawers](docs/experiments/E5_episodic_index.md) | Index without dates, varied-cue sleep, "never happened", blind reconstruction | Qwen3-0.6B, Qwen3.5-2B, judges up to 8B | ~15 h |
| [E6 · Learning to behave](docs/experiments/E6_reinforcement_world.md) | Simulated world with hidden rules: does experience shape behaviour and generalise? | no LM, Qwen3.5-2B, Qwen3-4B | ~5 h + CPU |
| [E7 · Layer bands and arbiter](docs/experiments/E7_layer_bands_and_arbiter.md) | Where does a rule learned from outcomes live, and can an arbiter choose the layers? | Qwen3.5-2B | ~12 h |
| [E8 · Perception](docs/experiments/E8_perception.md) | Learning from images: DINOv2 eye, System 1 and 2, COVIS arbiter | DINOv2-small | CPU |
| [E9 · A body that acts](docs/experiments/E9_body.md) | Action, pain and fear in MiniGrid; hippocampus + mushroom body + arbiter; DINOv2 eye; a 10-day life | no LM, DINOv2-small | CPU |
| [E10 · Meaning across forms](docs/experiments/E10_meaning_across_forms.md) | Concept hub over frozen encoders; sleep with the model's own reformulations | Qwen3-Embedding, DINOv2, SigLIP2, Qwen3.5-2B | CPU + ~4 h |
| [E11 · A taste overnight](docs/experiments/E11_taste_overnight.md) | Learning a preference from 👍/👎 in the weights vs written profile and RAG | Qwen3.5-2B | ~19 h |
| [The running prototype](docs/SYSTEM_V0.md) | Day/night loop with diary, sensations, burial, preference night, terrarium | Qwen3.5-2B | - |
| [Designed, not run](docs/experiments/UNFINISHED.md) | Habits, four memory lobes, scale test | - | - |

<p align="center">
  <img src="docs/figures/e5_drawers.png" width="95%" alt="E5 drawers">
</p>

---

## Benchmarks against rivals

brAIn is only interesting if it beats something sensible. The rivals used so far:

| Rival | Where | Result |
|---|---|---|
| **Diary in the prompt** (ceiling for in-context use) | E1-E4 | 90-100% on order; always the upper bound. brAIn's weights approach it on original wording after a relive sleep (86-100%) but not on paraphrases (45-67% vs 93%) |
| **No sleep / plain model** | all | ~50% (chance) on order; 0/5 recall |
| **MCT-style fact-recall sleep** (adapted from Li & Goyal, ACL 2025) | E4 | 60% on order vs 79% for relive + compare + paraphrases |
| **PAM-style dated timelines** (adapted) | E4 | 62% on order, highest model damage (perplexity 16.8 vs 13.5) |
| **Single LoRA for all memories** | E3 | 0.32 exact recall, 0.38 false memories per recall vs 0.56 / 0.01 per-episode |
| **Topic branches (mixture of adapters)** | E3 | 0.38 recall but 1.28 false memories per recall: grouping similar days makes them collide |
| **Lexical retrieval (BM25), LLM-written keys** | E5 | 1-6 / 26 top-1 vs 14 / 26 for a content embedding |
| **Q-table on names, linear model on traits, oracle** (no LM) | E6 | 0.62 / 0.94 / 1.00 on never-seen things |
| **RAG and RAG with thinking, kNN, base rate** | E6 | RAG-with-thinking beat every hypothesis-induction arm (Brier 0.144-0.213) |
| **Embedding model as critic** (Qwen3-Embedding-0.6B) | E6 | Ties the frozen 2B (0.73 vs 0.72 on unseen paraphrases), fewer wrong fears |
| **Fixed layer bands, all layers, plain average** | E7 | 0.234 / 0.265 / 0.196 vs 0.175 for the error-driven arbiter |
| **Logistic regression, k-NN, MLP, ideal Bayesian learner** | E8 | Mushroom-body System 1 best of the generic learners; the ideal learner (0.017 at 32 encounters) shows how much is still missing |
| **Random, tabular Q, linear SARSA(λ), episodic control** | E9 | Episodic control 0.89 in the lava world, mushroom body 0.69; the hippocampus + mushroom body arbiter 1.00 |
| **Linear map on the same pairs, SigLIP2** | E10 | The linear map beats the Hebbian concept hub (AUC 0.74 vs 0.61 at 4 pairs); SigLIP2 0.54 on Italian text and drawings |
| **No sleep, identical replay, reordered replay** | E10 | No sleep 0.298 on unseen paraphrases; no sleep arm beats it |
| **Nightly rewritten text profile** | E11 | 0.15 / 0.73 (two seeds) on 40 unseen topics, 0.13-0.20 with a long context, vs **0.88-0.93 / 0.78** for the night LoRA |
| **RAG of rated replies, best generic style prompt** | E11 | 0-0.20 and 0-0.03 vs 0.78-0.93 for the night LoRA; the written rule in the prompt (oracle) 0.90-1.00 |

<p align="center">
  <img src="docs/figures/e4_relive_variants.png" width="70%" alt="E4 relive variants">
</p>

---

## What did not work

A large part of the value of this diary is in its negative results. The full list, with causes, is in [`docs/LESSONS.md`](docs/LESSONS.md). The main ones:

- **An internal clock in the weights.** Training the model to "stamp" each memory with its time works on the training sentences and is at chance on paraphrases: the stamp sticks to words, not to the memory (E2).
- **Grouping memories by topic.** Topic branches multiply false memories by 2-3 (E3).
- **Merging adapters.** Summing or averaging drawers destroys the model (perplexity in the thousands) (E3).
- **A small key trained inside the drawer.** It becomes a fragile password; the key must live outside the weights, as in hippocampal indexing theory (E5).
- **Saying "this never happened".** Familiarity, lexical coverage, NLI, judges from 1.7B to 8B, and recall-question affinity all fail or are explained by sentence plausibility alone (E5). Sleep itself *causes* false "yes" answers, because the question contaminates reconstruction (E4), which led to the blind-reconstruction principle.
- **Inducing abstract rules by prompting.** 2B and 4B models list single cases instead of rules, invent attributes when asked to perceive, and in a "mirror" world they follow their prior ("bright = dangerous") over the evidence in the prompt (E6).
- **An early optimistic claim.** A first LoRA run seemed to overturn the model's prior in a "mirror" world in 2 of 3 seeds. One shuffled control had kept 14 of 16 outcomes, and results were picked as best-of-doses. With rule-breaking controls on 5 new seeds the claim did not hold, and it was withdrawn (E7).
- **An ensemble of small networks as System 1.** It equalled its own shuffled control: fear spread across the weights does not work, fear in one dedicated output does (E8).
- **One-shot fear, two ways.** Observing only, no learner acquires a fear from a single strong event (E8). Acting, fear bound to the whole scene is learned at once but generalises to the safe gap too and paralyses the agent: a phobia (E9). Extinction and a safety trace alone do not cure it.
- **A mis-posed criterion.** The first lava criterion measured episodes that still fell in the random-exploration phase, so every agent looked alike; it was corrected in the second round (E9).
- **The hippocampus as a bonus for the striatum.** Giving the mushroom body the hippocampus's goal estimate as a reward misled it (0.69 → 0.19). Watching the hippocampus act, or replaying its successes in sleep, did not create a habit either; the line was closed after three attempts (E9).
- **Episodic memory without a sense of direction.** On DINOv2 pixels many headings look the same in an empty room and the hippocampus turns in circles (0.60); adding head direction fixes it (E9).
- **Meaning from ready-made spaces or surface variety.** A concept hub over frozen encoders, the 2B's own hidden states, and sleep with reformulations all fail to carry a rule to unseen paraphrases (E10).
- **Supervised training on liked replies.** It taught the *form* of short replies and collapsed the model (general knowledge 0.75 → ~0) in a few nights (E11, B5).
- **A gate with too little power.** The first preference run stopped at a 0.10 rate threshold measured on 96 samples; it was replaced by a count gate (E11).
- **Rejected shortcut.** Training drawers to say "no" would pass the benchmark without solving the problem, and was not done.

---

## Limitations

- **Small scale.** 5-24 synthetic days, up to 291 episodes, 3-20 seeds, synthetic worlds. Enough to orient the research, not to claim a result publicly.
- **Synthetic data.** Diaries are generated with separated topics; real conversations will be harder. The synthetic diaries are in Italian.
- **Small models reason poorly.** The 0.6B stores memories but often cannot use them; validity rules were introduced (e.g. order tests only with thinking on the 1.7B).
- **Memory size.** A rank-16 drawer on the 2B takes 42 MB on disk for ~1 KB of text. That is unacceptable at scale; any claim of scalability must be measured first (scale test designed, not run).
- **Exact details.** Weights keep the gist, not the exact number; the raw text stays on the shelf.
- **Forgetting a memory** inside shared weights is still a research problem; per-episode drawers make deletion trivial but cost space.
- **The first win of weights over text is narrow.** One regular taste, a simulated user with 5% noise, 2 seeds, 40 test prompts; the night also exceeds its 15-minute budget as replay grows (E11).

---

## How to reproduce

### Hardware and software
- One NVIDIA GPU with 8 GB of VRAM (all runs used an RTX 4060 on Windows 11). Activity 1 of E6 and the figures run on CPU.
- Python 3.11+ and the packages in [`requirements.txt`](requirements.txt). On Windows, `triton-windows` and `flash-linear-attention` speed up Qwen3.5 (one sleep step 1.11 s → 0.28 s).
- Models are not included. Download them from Hugging Face into `models/` (or set `BRAIN_MODELLI` / `BRAIN_2B`): `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3.5-2B`, `unsloth/Qwen3-4B-bnb-4bit`, `Qwen/Qwen3-Embedding-0.6B`.

### Quick checks (CPU, minutes)
```bash
pip install -r requirements.txt
# E6 activity 1: simulated world + no-LM rivals; reproduces risultati_attivita1.json bit for bit
cd experiments/e6_reinforcement_world && python rivali.py
# Regenerate every figure
cd ../.. && python scripts/make_figures.py && python scripts/make_svg_figures.py
# Dry run of any GPU script on a tiny random "Qwen3" (no download)
python tools/make_dummy_qwen.py models/
```

### GPU experiments
Run from the repository root (or set `BRAIN_DIR`). Each experiment page lists the exact commands, run time and VRAM; for example:
```bash
python experiments/e1_first_sleep/esperimento1.py
python experiments/e3_drawers/esperimento3.py --fase tutto --seme 1234
python experiments/e5_episodic_index/indice/sonno_indizi.py --fase sonno --giorno 9 --seme 1
python experiments/e5_episodic_index/indice/sonno_indizi.py --fase prova --giorno 9 --seme 1
python experiments/e6_reinforcement_world/lora_mondo3.py
```
Only one GPU job should run at a time. Scripts save each drawer as soon as it is trained, so a crash loses at most one drawer.

> **Language note.** The code was written during the research with Italian identifiers and comments (`sonno` = sleep, `cassetto` = drawer, `ricordo` = memory, `indizio` = cue, `giorno` = day, `seme` = seed). The synthetic diaries and model outputs are in Italian. All documentation is available in English and in Italian ([`README.it.md`](README.it.md), [`docs/it/`](docs/it/)), and [`experiments/README.md`](experiments/README.md) has a short glossary.

---

## Repository layout

```
README.md / README.it.md   this page, in English and Italian
docs/                      documentation in English (Italian version in docs/it/)
  ARCHITECTURE.md          the brain-inspired design and the reasons behind it
  LESSONS.md               negative results and methodological errors
  METHODOLOGY.md           how experiments are designed, reviewed and judged
  RELATED_WORK.md          prior work and novelty check
  SYSTEM_V0.md             the running prototype
  experiments/             one detailed write-up per experiment
  figures/                 generated by scripts/make_figures.py
experiments/
  e1_first_sleep/          code + raw results (JSON)
  e2_time_relive/
  e3_drawers/              3 seeds + the discarded runs, kept as evidence
  e4_relive_compare/
  e5_episodic_index/       synthetic diaries, index, drawers, judges, blind reconstruction
  e6_reinforcement_world/  simulated worlds, rivals, probes, hypothesis induction, LoRA
  e7_layer_arbiter/        LoRA per layer band (5 seeds), generic world, error-driven arbiter
  e8_perception/           synthetic images, DINOv2 eye, System 1/2, COVIS arbiter (CPU)
  e9_body/                 MiniGrid body: fear, arbiter, DINOv2 eye, a 10-day life (CPU)
  unfinished/              designed but not run: habits, lobes, scale test
  (E10 code is in e8_perception/hub.py, q35.py and e7_layer_arbiter/sonno_riform.py)
brain_v0/                  the running prototype: web page, diary, night, preference night (E11 code in b6/), terrarium
scripts/make_figures.py     PNG figures for E2-E6
scripts/make_svg_figures.py SVG figures for E7-E11 (no plotting library needed)
tools/                     tiny random model for CPU dry runs
```

---

## How the research is run

The process matters as much as the results, so it is documented in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md). In short:

- **Ceiling first.** Before testing a memory, measure what the model does with the same information in its prompt. If it fails there, the test measures reasoning, not memory.
- **Criteria fixed before the run.** Success and failure thresholds are written into the protocol and the script prints the verdict.
- **Critical review before GPU hours.** Every protocol is attacked by an independent reviewer (and a pre-mortem) before it runs; many bugs were caught this way.
- **Multi-perspective design reviews.** For hard choices, proposals are written blind from five perspectives (neuroscientist, engineer, explorer, memory scientist, ML engineer), merged into hybrids, then criticised.
- **Controls that can embarrass the result.** Shuffled-rule worlds, judges without the memory, lexical baselines, plausibility-only controls.
- **Do not insist.** A line of work that fails its criterion twice is closed and documented.

---

## What is new and what is not

A literature and code search (arXiv, ACL, bioRxiv, GitHub, up to December 2026) is summarised in [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md).

**Not new:** consolidating conversations into weights during a "sleep" phase; per-episode sparse LoRA with embedding routing (Pan, Hahami, Siegelmann & Sompolinsky, eLife 2026, which is the closest prior work and a baseline here); the gap between storing and using knowledge (*Physics of Language Models*).

**Not found elsewhere so far:**
1. a sleep that **relives the day in sequence** to recover the *relative order* of weight-stored personal episodes, tested on unseen paraphrases;
2. the negative result of an **absolute internal clock** against relative order;
3. the finding that after such sleep **the memory moves into the thinking channel** (retold correctly with thinking, 6% without);
4. **blind reconstruction** (the question selects the drawer but never enters recall) as a measured defence against question-induced false memories.

The honest verdict is moderate novelty, of combination and application, on small evidence.

---

## Status and roadmap

**Status (December 2026).** The **memory track** (E1-E5) is consolidated: per-episode drawers, an index outside the weights, varied-cue sleep, blind reconstruction; "never happened" remains a known limit at 0.6-4B. It also showed that weights are a poor archive of details (42 MB of adapter for ~1 KB of text), which moved the goal. The **behaviour track** (E6-E11) is now the focus. A System 1 for a body works (hippocampus + mushroom body + arbiter, E9); meaning across paraphrases is still not learned (E10); and a preference learned overnight from 👍/👎 is the first behaviour that the weights hold better than text rivals (E11). That night now runs inside the prototype ([`docs/SYSTEM_V0.md`](docs/SYSTEM_V0.md)).

**Next steps** (none started yet)
1. Repeat E11 on 80 prompts with a cap on replay, then harder and multiple tastes, then real 👍/👎 from a person.
2. Let the prototype act in its terrarium (a game first), with its own moves logged and infrastructure errors kept neutral.
3. Fear that discriminates in a learned way: attention to the object the action touches, instead of a hand-picked cell.
4. Meaning across forms with a new idea (consolidating a concept label instead of raw text, or leaving meaning to explicit reasoning).
5. Long simulated lives (60-100 days): do two copies with different histories develop different, stable characters?
6. A release for a scientific workshop.

---

## License

Copyright (C) 2026 Riccardo Genco.

- **Code:** [GNU Affero General Public License v3.0 or later](LICENSE) (AGPL-3.0-or-later). You may use, study, modify and share it, keeping the copyright notice. If you distribute it, or let users interact with a modified version over a network, you must release the complete source under the same licence.
- **Documentation, figures and papers:** [Creative Commons Attribution 4.0](LICENSE-DOCS) (CC BY 4.0).
- **Commercial licences** on other terms (closed products, hosted services), collaborations and custom development: see [`COMMERCIAL.md`](COMMERCIAL.md).
- **Contributions** are accepted under a Contributor License Agreement: see [`CONTRIBUTING.md`](CONTRIBUTING.md).

Model weights are not included and keep their own licences (Qwen and DINOv2: Apache 2.0).
