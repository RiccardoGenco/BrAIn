# Methodology

**English** · [Italiano](it/METODO.md)

brAIn is run with very limited compute: one 8 GB GPU, one job at a time, no paid APIs for experiments. The method is designed to spend that compute only on tests whose outcome will change a decision.

## The cycle of an experiment
1. **Question and brain analogue.** State the question and how the brain handles the same problem.
2. **Prior-work check.** Search the literature and GitHub before building anything; if it exists, reuse it as a baseline.
3. **Protocol** with: data, conditions, rivals, ceiling, primary metric, secondary metrics, controls, and a **verdict rule** (thresholds for pass, grey zone, fail) fixed in advance.
4. **Critical review and pre-mortem.** An independent reviewer attacks the protocol ("how could this result be wrong or meaningless?") before any GPU time. Many of the bugs listed in [`LESSONS.md`](LESSONS.md) were caught here.
5. **Dry run on CPU** with a tiny random "Qwen3" ([`tools/make_dummy_qwen.py`](../tools/make_dummy_qwen.py)) to catch crashes before the real run.
6. **Run**, one job at a time, saving each drawer as soon as it is trained.
7. **Verdict** printed by the script against the pre-registered rule; then reading of samples (thoughts, answers) to understand *why*.
8. **Documentation**: results, interpretation, limits; outdated claims are removed from the docs, except where they document an error.

## Multi-perspective design reviews
For hard design choices the project uses a structured review:
- five proposals written **blind to each other** from fixed perspectives: neuroscientist, engineer, explorer (unconventional ideas), memory-neuroscience specialist, ML/LLM engineer;
- a synthesis into a few **hybrids**;
- a **critic** and a **pre-mortem** on the hybrids;
- the chosen plan then goes through step 4 above.

These reviews produced, among others, the per-episode drawer design, the index outside the weights, the blind-reconstruction principle and the activity plan of the behaviour track. Their notes are not included here; their conclusions are in the experiment pages.

## Measurement rules
- **Chance level and ceiling** are reported next to every result.
- **Paraphrases held out** from training are the main test of whether a memory is a memory and not a string.
- **Seeds and nights** are the unit of replication; confidence intervals are hierarchical or bootstrapped by episode; small samples are called small.
- **Blind grading**: when a large LLM grades answers, cases are shuffled, groups hidden, and a control grader sees only the claim without the memory.
- **Model health** after every sleep: perplexity on generic text, arithmetic, intrusions, false "yes" rate.
- **Equal dose** across conditions: every adapter trains until it has memorised its material.

## Synthetic data
Diaries are generated to a written specification (routines, recurring people, planted "never happened" events, held-out paraphrases). Event banks for training and testing were written by separate authors who saw only part of the material, to avoid wording leaks. Test questions are hand-written without dates and with words different from the episodes. All synthetic material is in Italian.
