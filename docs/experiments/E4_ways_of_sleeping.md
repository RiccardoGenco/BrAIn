# E4 · Ways of sleeping: which replay best recovers order?

**English** · [Italiano](../it/esperimenti/E4_modi_di_dormire.md)

Code: [`experiments/e4_relive_compare/`](../../experiments/e4_relive_compare/) · Model: Qwen3-1.7B with thinking · 2 nights (independent diary sets), ~5 GPU hours each

## Question
E2 showed that a sleep that relives the day makes order usable. E4 asks *why* it works and whether variants or methods from the literature do better. Main measure: forced choice on 96 "which came first?" questions per night, using paraphrased forms; chance = 50%.

## Conditions
| Code | Sleep |
|---|---|
| N0 | no sleep |
| L / L8 | diary (one or eight) in the prompt: ceiling |
| E | relive, as in E2 |
| E+C | relive + an explicit written comparison of the two events |
| **E+C+R** | E+C + paraphrases in the training questions |
| MCT | adapted from the MCT fact-recall consolidation of Li & Goyal (ACL 2025) |
| PAM | adapted from PAM (2026), dated-timeline consolidation |
| MIX | mixture (pilot, night 1 only) |
| L-pens, E-forz, 2P | diagnostics: true relived day forced into the thinking; relive with E then answer with the base model |

Event banks for the diaries were written by two separate authors who saw only part of the material, to avoid leaks between training and test wording. A pre-flight check cut conditions to fit the night (an automatic teacher condition, E-AUTO, failed its gate and was replaced).

## Results (mean over the two nights)

| Condition | Order (paraphrased) | Order (original) | Relived day correct | "Yes" to never-happened events | Exact retelling with / without thinking |
|---|---|---|---|---|---|
| N0 no sleep | 51.0% | 50.0% | - | 0% | 0% / 0% |
| L diary in prompt | 90.6% | 96.9% | - | 0% | 100% / 100% |
| E relive (E2) | 53.6% | 85.9% | 5.7% | 93.8% | 68.8% / 12.5% |
| E+C | 59.9% | 95.3% | 46.9% | 100% | 100% / 0% |
| **E+C+R** | **79.2%** | 89.1% | 79.7% | 62.5% | 100% / 6.2% |
| MCT adapted | 60.4% | 68.8% | - | 87.5% | 18.8% / 0% |
| PAM adapted | 61.5% | 54.7% | - | 68.8% | 0% / 50% |
| MIX (night 1) | 72.9% | 68.8% | 87.5% | 37.5% | 100% / 62.5% |
| 2P (relive with E, answer with base) | 82.3% | - | - | not measured | - |

Pre-registered comparisons (unit = night, one-tailed t-test, Holm correction):
- **E+C+R − E: +25.5 points** (nights: +19.8, +31.3; p = 0.07; hierarchical 95% CI [13.5, 38.5]). Above the +10 threshold but **not significant** with 2 nights; a power estimate says about 6 nights are needed.
- E − MCT: −6.8 points; E − PAM: −7.8 points: plain relive does **not** beat the literature baselines on paraphrases.

![E4](../figures/e4_relive_variants.png)

## Where the gain comes from
| | Order | Relived day correct | Order when the relived day is correct |
|---|---|---|---|
| E | 53.6% | 5.7% | 73.2% |
| E+C (+ written comparison) | 59.9% (+6.3) | 46.9% | 69.6% |
| E+C+R (+ paraphrases) | 79.2% (+19.3) | 79.7% | 83.8% |

Most of the gain (+19 of +25.5) comes from **R**, and it generalises to diaries without paraphrases (ratio 0.75). C alone gives little and mostly improves the reliving; R teaches the model to match a paraphrase to the real event.

## The safety problem this revealed: sleep causes false "yes"
Yes/no questions per night: 16 true, 8 never-happened, 8 from another day.

| Condition | Yes to true | Yes to never-happened | Yes to another day |
|---|---|---|---|
| N0 no sleep | 0/16 | 0/8 | 0/8 |
| L diary in prompt | 8/16 | 0/8 | 0/8 |
| E | 32/32 | 15/16 | 15/16 |
| E+C | 31/32 | 16/16 | 14/16 |
| E+C+R | 28/32 | 10/16 | 10/16 |

The base model says "no" to everything; models that slept say "yes" to almost everything. Reading the thoughts of the false "yes" answers:
- E answers yes without comparing (30/30);
- E+C **inserts the event from the question into the relived day** (25/30): "I think back to 14 July: ... and at the end I polished the car" (never happened). **The question contaminates the memory**;
- E+C+R: insertion 12/20, forced matching to a real event 4/20. Learning to recognise paraphrases also teaches over-matching.

This is the brain's suggestion-induced false memory (DRM paradigm, misinformation effect). The brain limits it by recalling *before* looking at the cue and by monitoring the source. Here the memory is formed after reading the question and sleep contains no example of rejection. This finding led directly to **blind reconstruction** in E5.

## Other findings
- **The memory lives in the thinking channel:** exact retelling 100% with thinking, 6% without (E+C+R).
- Model health stays acceptable for E and E+C+R (perplexity 13.5 vs 9.2 for the base model; arithmetic unaffected); MCT and PAM damage more.
- A "slow-wave" (NREM) phase with filtered teacher cues was stopped: the 3-gram leak filter discarded ordinary phrases ("what did you do"), the teacher produced 0 usable answers in the pre-flight, and a path bug (`\n` in a Windows path turned into a newline in a batch file) silently skipped the safety check. All three are documented in [`../LESSONS.md`](../LESSONS.md).
- An importance-weighted replay test followed (sleep replays important episodes more often). With true importance as an oracle it did not beat uniform replay (−1.6 points, 95% CI −8.2/+4.8; stop rule met), and day-level drawers stayed near chance without thinking while a 3-episode RAG reached 73-86%. See E5.

## Limits
Two nights. The +25 point effect is plausible but not established.
