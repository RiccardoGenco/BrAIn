# Related work and novelty check

**English** · [Italiano](it/LETTERATURA.md)

A search of arXiv, ACL Anthology, bioRxiv and GitHub was run at the start of the project and repeated as results came in (last update December 2026). The judgement below is deliberately cautious.

## Neuroscience foundations
- **Complementary Learning Systems:** McClelland, McNaughton & O'Reilly (1995); Kumaran, Hassabis & McClelland (2016).
- **Hippocampal indexing theory:** Teyler & DiScenna (1986).
- **Temporal Context Model:** Howard & Kahana (2002).
- **Sleep replay against forgetting in artificial networks:** Bazhenov and colleagues (2022).
- **Suggestion-induced false memory:** the DRM paradigm and the misinformation effect, which explain the false "yes" after sleep (E4) and motivated blind reconstruction (E5).
- **COVIS** (explicit rule system + implicit procedural system in category learning), which inspired the perception → rule → exact-check pipeline in E6.

## Knowledge in weights: storing is not using
- **Reversal curse** — Berglund et al., 2023 ([2309.12288](https://arxiv.org/abs/2309.12288)).
- **Physics of Language Models 3.1** — Allen-Zhu & Li, 2023 ([2309.14316](https://arxiv.org/abs/2309.14316)): knowledge seen in one form is recited, not used. E1 rediscovered this.
- **Synthetic continued pretraining** ([2409.07431](https://arxiv.org/abs/2409.07431)) and **Fine-tuning or retrieval?** — Ovadia et al., 2023 ([2312.05934](https://arxiv.org/abs/2312.05934)): new exact facts are learned better by retrieval than by fine-tuning, unless presented in many forms.
- **LoRA learns less and forgets less** — Biderman et al., 2024 ([2405.09673](https://arxiv.org/abs/2405.09673)).
- **Continual learning:** EWC — Kirkpatrick et al., 2017 ([1612.00796](https://arxiv.org/abs/1612.00796)); MEMIT — Meng et al., 2022 ([2210.07229](https://arxiv.org/abs/2210.07229)).
- **Time in LMs:** linear probes for time (Gurnee & Tegmark, 2023), temporal heads, time vectors, year prefixes. All concern absolute years of well-known entities seen many times, never new personal episodes or order within a day, which is consistent with the failure of the absolute clock in E2.

## Memory architectures for LLMs
- **Generative Agents** ([2304.03442](https://arxiv.org/abs/2304.03442)): recency + importance + relevance scoring of memories.
- **EM-LLM** ([2407.09450](https://arxiv.org/abs/2407.09450)): surprise-based event segmentation.
- **HippoRAG** ([2405.14831](https://arxiv.org/abs/2405.14831)): hippocampus-inspired retrieval.
- **MemoryLLM** ([2402.04624](https://arxiv.org/abs/2402.04624)), **Larimar** ([2403.11901](https://arxiv.org/abs/2403.11901)), **Titans** ([2501.00663](https://arxiv.org/abs/2501.00663)): memory modules inside or alongside the model.
- **Mixtures and libraries of adapters:** LoraHub ([2307.13269](https://arxiv.org/abs/2307.13269)), Arrow / library of LoRAs ([2405.11157](https://arxiv.org/abs/2405.11157)), Branch-Train-MiX ([2403.07816](https://arxiv.org/abs/2403.07816)); the hard parts are routing and merging, which matches E3.
- **Thousand Brains Project** ([2412.18354](https://arxiv.org/abs/2412.18354)): a brain-inspired modular architecture.

## Sleep and consolidation into weights (2025-2026)
- **Weight-based consolidation** of conversations with LoRA and many paraphrased Q&A per fact ([2605.24657](https://arxiv.org/abs/2605.24657)).
- **Do language models need sleep?** ([2605.26099](https://arxiv.org/abs/2605.26099)).
- **Discovery by Dreaming** ([2607.16256](https://arxiv.org/abs/2607.16256)).
- **MCT** fact-recall consolidation (Li & Goyal, ACL 2025) and **PAM** dated-timeline consolidation (2026): adapted as baselines in E4.
- **Pan, Hahami, Siegelmann & Sompolinsky (eLife, 2026):** per-episode sparse LoRA (masked rank-2 on one MLP matrix at about one third of depth), winner-take-all routing by a separate embedding, internal retrieval and batch replay into the base model. **This is the closest prior work** and makes per-episode drawers (E3) not novel; it is used as a reference design. Their open problems (what to replay, adapter retirement, time, false memories) overlap with brAIn's.
- Several hobby repositories implement nightly fine-tuning of personal memories; none measures temporal order or false memories.

## Behaviour, action and preferences (E9-E11)
- **Episodic control** — Blundell et al., 2016 ([1606.04460](https://arxiv.org/abs/1606.04460)): the best return remembered per state, the hippocampus-like agent of E9.
- **Hippocampus, prefrontal and striatal control:** Lengyel & Dayan (2007), "Hippocampal contributions to control: the third way"; Daw, Niv & Dayan (2005), uncertainty-based arbitration between systems. They motivate the hippocampus → habit arbiter of E9.
- **Head-direction cells** (Taube, Muller & Ranck, 1990): the proprioceptive key that fixed perceptual aliasing in E9.
- **Concept cells** (Quian Quiroga et al., 2005): the inspiration for the concept hub of E10.
- **KTO** — Ethayarajh et al., 2024 ([2402.01306](https://arxiv.org/abs/2402.01306)): the preference loss with single good/bad labels used in E11.
- **Personalised alignment from individual feedback** is an active field; E11 is a small instance of it. Its specific angle is a nightly consolidation of 👍/👎 on the model's own replies, compared head to head with a nightly written profile and RAG, also in a long context.

## Products
Memory products (Mem0, Zep/Graphiti with a bi-temporal graph, Letta with a sleep-time agent, ChatGPT memory) keep memory outside the weights. Products that update weights do so to improve a task, not to remember a user's life. The direction of the field is towards "external memory → weights during rest", which is where brAIn sits.

## What is new in brAIn and what is not
**Not new**
- Consolidating conversations into weights during a "sleep" phase.
- Per-episode adapters with embedding routing (Pan et al., 2026).
- The gap between stored and usable knowledge; the need for explicit reasoning over weight-stored facts.

**Not found elsewhere so far**
1. A sleep that **relives the day in sequence** inside the thinking, to recover the **relative order** of weight-stored personal episodes on unseen paraphrases (E2, E4).
2. The **absolute clock vs relative order** comparison, with the negative result for the clock (E2).
3. The observation that the memory **moves into the thinking channel** after such sleep (E4).
4. **Blind reconstruction** measured as a defence against question-induced contamination of weight-stored memories (E5).
5. A systematic, controlled record of why yes/no judges fail at "never happened" for weight-stored memories (E5).

**Verdict:** moderate novelty, of combination and application, on small evidence. The closest rival for practical use is not plain RAG but a dated archive plus a nightly rewritten text profile. E11 beat that rival on one simulated taste (2 seeds); beating it with a real user, on several tastes, is the concrete goal.
