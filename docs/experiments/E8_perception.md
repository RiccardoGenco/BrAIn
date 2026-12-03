# E8 · Perception without words: an eye, two systems and an arbiter

*December 2026. CPU only. Code and raw results: [`experiments/e8_perception/`](../../experiments/e8_perception/).*

## Why

In E6 and E7 every experience was a sentence. As a result, the system learned words better than meaning. The brain learns from raw sensations, and language comes later. E8 introduces three design principles:

- the senses feed a fast **System 1** that uses no language;
- language lives only in the cortex;
- the memory of a sensation goes to a **dedicated site** (for example, a "danger" output), never spread at random across the weights.

## Setup

Synthetic images of animals drawn with PIL, varying in hue, saturation, size, elongation and stripes. A hidden rule over 1-2 features decides which ones bite, with 10% outcome noise. Each seed draws a new rule. The "eye" is **DINOv2-small**, run on CPU. Inputs are compared at four levels:

- `VERO`: the true features (perfect perception);
- `DINO`: DINOv2 embeddings;
- `DINO_MEDIA`: averaged DINOv2 embeddings;
- `PIX`: raw pixels.

Hyper-parameters were tuned on 8 separate seeds, then frozen. Evaluation uses 20 seeds. The metric is the Brier score on unseen animals (lower is better).

## Round 1 · Is the eye the bottleneck?

| Learner (N = 8 encounters) | True features | DINOv2 | Pixels |
|---|---|---|---|
| Base rate only | 0.188 | 0.188 | 0.188 |
| System 1 ensemble of small networks | 0.202 | 0.200 | 0.207 |
| **System 1 "mushroom body"** | **0.174** | **0.175** | 0.184 |
| Logistic regression | 0.196 | 0.199 | 0.211 |
| k-NN | 0.185 | 0.182 | 0.190 |
| MLP | 0.184 | 0.189 | 0.190 |

- **The eye is not the bottleneck.** With DINOv2, every learner does as well as with perfect perception. Linear probes show that DINOv2 encodes the features (R² 0.52-0.92).
- **The ensemble System 1 fails.** It equals its own shuffled control.
- **The "mushroom body" is the best learner,** classical rivals included. It is inspired by the insect learning centre: a fixed sparse random code, with fear written in a single dedicated output and updated by a dopamine-like error.
- **One-shot trauma fails for every learner** (observing only; when the agent acts, see [E9](E9_body.md)). A single strong bite after six safe encounters never crosses the fear threshold.

**The ideal-learner analysis.** A Bayesian learner that knows only that *rules involve 1-2 features with a threshold* (310 hypotheses) reaches a Brier score of 0.105 after 8 encounters and 0.017 after 32. The generic learners stay at base-rate level even after 32 encounters. So the information was there. What was missing was a learner that **looks for simple hypotheses**: the explicit rule system of COVIS (Ashby et al., 1998).

![Ideal learner](../figures/e8_ideal_learner.svg)

## Round 2 · Two scenarios, two systems, one arbiter

Two worlds, 20 seeds each:

- **A, "similarity":** danger falls off with distance from a prototype, like amygdala-style fear.
- **B, "rules":** danger follows an explicit rule.

Three systems compete:

- a **System 1** mushroom body;
- a **System 2** that scores rule hypotheses on the eye's PCA or ICA axes;
- a **COVIS arbiter** that weights the two systems by their recent errors, without knowing which world it is in.

![Two systems](../figures/e8_two_systems.svg)

| Brier, N = 8 / 32 | Base rate | k-NN | System 1 | System 2 (ICA) | COVIS arbiter |
|---|---|---|---|---|---|
| A, similarity | 0.230 / 0.244 | 0.250 / 0.227 | **0.132 / 0.121** | 0.150 / 0.248 | 0.137 / 0.171 |
| B, rules | 0.205 / 0.171 | 0.198 / 0.162 | 0.180 / 0.155 | **0.173** / 0.202 | 0.174 / **0.156** |

**Pre-registered criteria.**
- **A1** (System 1 beats the rivals, with Spearman correlation ≥ 0.3 to the true danger gradient): not passed. System 1 beats base rate and k-NN by a wide margin (p ≈ 1e-6), but it orders the degrees of danger poorly (Spearman 0.11).
- **A2** (one-shot trauma): not passed. +0.086, better than k-NN (+0.041, p = 0.007) but below 0.15.
- **B1** (System 2 beats base rate and System 1): just missed. System 2 beats base rate (p = 5e-5) and closes 44% of the gap to the ideal learner, but its advantage over System 1 is not significant (p = 0.057).
- **C1** (the arbiter is within 0.01 of the best system in both worlds): **passes.**

**Reading.**
1. The mushroom body is a good System 1. In its own world it almost halves the error after 8 encounters.
2. System 2 works with perfect perception (0.018 after 32 encounters). On the real eye, however, it **gets worse with more data** (0.173 → 0.202). The true features do not lie on separate PCA or ICA axes, and an almost-right hypothesis becomes over-confident.
3. **The current bottleneck is having perceptual dimensions ("colour", "size") as separate axes.** In the brain these form and are weighted with experience (dimensional attention, as in Kruschke's ALCOVE model).
4. The COVIS arbiter is the most promising piece for a system that must handle any kind of stimulus. It chooses by itself which system to trust.

## Next steps (not started)
- Perceptual axes learned without outcomes, from natural variation.
- A noise-tolerant System 2.
- Learning proportional to the intensity of an outcome, so that one strong event can create a fear.

## How to run (CPU)
```bash
cd experiments/e8_perception
python banca.py banca_dino.npz            # renders the images and embeds them with DINOv2 (~20 MB, not versioned)
python tara.py banca_dino.npz hp.json     # tuning on separate seeds
python p1.py banca_dino.npz ris           # round 1 -> ris/grezzi.json
python p2.py banca_dino.npz ris2          # round 2 -> ris2/grezzi_p2.json
```
