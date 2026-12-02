# Designed but not run

**English** · [Italiano](../it/esperimenti/NON_FINITI.md)

These folders contain protocols and code that were written and dry-run on a tiny random model, but never run on the GPU. They are kept because the designs are part of the reasoning, and because each was paused for a recorded reason.

## Habits: do weights capture regularities nobody wrote down?
Folder: [`experiments/unfinished/habits/`](../../experiments/unfinished/habits/)

The literature suggests weights beat retrieval mostly when the answer is a regularity hidden in many episodes ("when it rains I usually take a taxi"). The protocol compares: a nightly rewritten text profile, weights only, profile + weights, and a control with shuffled rules. A one-hour "Test 0" gates the whole thing: if Qwen3-1.7B cannot extract even simple regularities, move to a 4B or drop the topic. Scripts are about half written. This question was later absorbed into the behaviour track (E6), where habits must emerge from reinforcement.

## Four memory lobes
Folder: [`experiments/unfinished/lobes/`](../../experiments/unfinished/lobes/)

Does separating memory by type (lived episodes, facts read in documents, people, procedures) reduce errors? In particular: is a fact read in a novel mistaken for a personal memory (source confusion)? Do questions needing two lobes ("what role does the person I had lunch with on contract day play in my life?") work? The data generator and the experiment exist; it was paused after E3 showed that per-episode separation matters more than separation by kind.

## Scale test, phase 0
Folder: [`experiments/unfinished/scale_phase0/`](../../experiments/unfinished/scale_phase0/)

A per-episode drawer costs 20-42 MB on disk for about 1 KB of text, which cannot scale. The protocol measures bytes per memory against compressed text and three RAG variants, with a **1 MB per memory gate**, then a growing shared cortex with pruning, comparing rule-like knowledge (where shared weights should be lighter than text) with arbitrary facts (where weights are at least 8 times larger than compressed text even at ~2 bits per parameter). Estimated cost: one night (~5-6 GPU hours). Not run yet.
