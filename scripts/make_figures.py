# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Regenerate every figure in docs/figures from the result files in experiments/.

Where a result file is available in the repository the numbers are read from it.
Where only the aggregated table survived (older runs whose raw logs were too large
or machine-specific), the values are copied from the experiment write-up in
docs/experiments/ and marked `# from docs/...` below.

Usage:  python scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BRAIN = "#2563eb"      # brAIn variants
RIVAL = "#f59e0b"      # retrieval / text rivals
CEIL = "#10b981"       # ceilings (oracle, text in prompt)
BASE = "#9ca3af"       # baselines
BAD = "#ef4444"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "axes.titleweight": "bold",
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def label_bars(ax, bars, fmt="{:.0%}", dy=0.01):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", va="bottom", fontsize=8)


# --------------------------------------------------------------------------- E2
def fig_e2():
    # from docs/experiments/E2_time_and_reliving.md (Qwen3-1.7B, thinking on, 60 questions per type)
    conds = ["Diary in prompt\n(ceiling)", "No sleep", "Plain sleep", "Relive sleep\n(3 runs)"]
    orig = [1.00, 0.54, 0.45, (0.86, 1.00)]
    para = [0.93, 0.43, 0.48, (0.45, 0.67)]
    colors = [CEIL, BASE, BASE, BRAIN]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(conds)); w = 0.38
    for i, (o, p) in enumerate(zip(orig, para)):
        for j, (v, hatch) in enumerate([(o, ""), (p, "//")]):
            lo, hi = (v, v) if not isinstance(v, tuple) else v
            xx = x[i] + (j - 0.5) * w
            ax.bar(xx, hi, w, color=colors[i], alpha=0.9 if j == 0 else 0.55, hatch=hatch, edgecolor="white")
            if lo != hi:
                ax.errorbar(xx, (lo + hi) / 2, yerr=(hi - lo) / 2, color="black", capsize=3, lw=1)
                ax.text(xx, hi + 0.02, f"{lo:.0%}-{hi:.0%}", ha="center", fontsize=8)
            else:
                ax.text(xx, hi + 0.02, f"{hi:.0%}", ha="center", fontsize=8)
    ax.axhline(0.5, color="black", ls=":", lw=1); ax.text(3.55, 0.51, "chance", fontsize=8)
    ax.set_xticks(x, conds); ax.set_ylim(0, 1.22); ax.set_ylabel("'Which came first?' accuracy")
    ax.set_title("E2 - Recovering event order from weights")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#555", label="original wording"),
                       Patch(facecolor="#555", alpha=0.55, hatch="//", label="unseen paraphrase")],
              loc="upper center", fontsize=8, frameon=False, ncol=2)
    save(fig, "e2_order_accuracy.png")


# --------------------------------------------------------------------------- E3
E3_NAMES = {
    "M0-RAG": "Diary in prompt (ceiling)",
    "M1": "One adapter for everything",
    "M2o": "One branch per topic",
    "M2r": "Topic branch, index w/ date",
    "M2k-auto-indice": "Self-organised branches",
    "M3-radice": "Root w/ 'hot' memories",
    "M2e-episodio-oracolo": "One adapter per episode",
}


def fig_e3():
    seeds = ["s1234", "s1235", "s1236"]
    data = {k: {"exact": [], "false": []} for k in E3_NAMES}
    for s in seeds:
        r = json.loads((EXP / "e3_drawers" / f"risultati_e4_{s}" / "riepilogo.json").read_text(encoding="utf-8"))
        for k in E3_NAMES:
            data[k]["exact"].append(r[k]["racconto|esatto"])
            data[k]["false"].append(r[k]["racconto|falsi"])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    names = list(E3_NAMES)
    y = np.arange(len(names))
    col = [CEIL if k == "M0-RAG" else BRAIN if k == "M2e-episodio-oracolo" else BASE for k in names]
    for ax, key, title in [(axs[0], "exact", "Exact recall of the day (0-1)"),
                           (axs[1], "false", "False memories per recall")]:
        m = [np.mean(data[k][key]) for k in names]
        lo = [m[i] - min(data[k][key]) for i, k in enumerate(names)]
        hi = [max(data[k][key]) - m[i] for i, k in enumerate(names)]
        ax.barh(y, m, color=col, xerr=[lo, hi], capsize=3, error_kw={"lw": 1})
        for i, v in enumerate(m):
            ax.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=8)
        ax.set_title(title, fontsize=10)
    axs[0].set_yticks(y, [E3_NAMES[k] for k in names]); axs[0].invert_yaxis()
    fig.suptitle("E3 - Memory 'drawers': per-episode adapters remove false memories (3 seeds, min-max bars)",
                 fontweight="bold", fontsize=10)
    save(fig, "e3_drawers.png")


# --------------------------------------------------------------------------- E4
def fig_e4():
    # from experiments/e4_relive_compare/risultati/riepilogo.json, summarised in docs/experiments/E4
    conds = ["No sleep", "MCT-style\nfact recall", "PAM-style\ndated timeline", "Relive (E2)",
             "Relive +\ncompare", "Relive + compare\n+ paraphrases", "Diary in prompt\n(ceiling)"]
    vals = [0.510, 0.604, 0.615, 0.536, 0.599, 0.792, 0.906]
    cols = [BASE, RIVAL, RIVAL, BRAIN, BRAIN, BRAIN, CEIL]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    b = ax.bar(range(len(vals)), vals, color=cols)
    label_bars(ax, b)
    ax.axhline(0.5, color="black", ls=":", lw=1)
    ax.set_xticks(range(len(vals)), conds, fontsize=8); ax.set_ylim(0, 1.05)
    ax.set_ylabel("'Which came first?' accuracy")
    ax.set_title("E4 - Ways of sleeping, Qwen3-1.7B (96 questions x 2 nights)")
    save(fig, "e4_relive_variants.png")


# --------------------------------------------------------------------------- E5
def fig_e5_index():
    # from docs/experiments/E5_episodic_index.md (26 hand-written questions, 291 episodes; chance top-1 = 0.3%)
    methods = ["BM25 text", "BM25 + LLM keys", "Embedding + BM25\n+ LLM keys", "Embedding,\ncentred on day",
               "Embedding (text only)\nQwen3-Embedding-0.6B"]
    top1 = [1, 6, 12, 8, 14]; top3 = [5, 8, 15, 16, 20]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(methods)); w = 0.38
    b1 = ax.bar(x - w / 2, np.array(top1) / 26, w, color=[BASE] * 4 + [BRAIN], label="top-1")
    b2 = ax.bar(x + w / 2, np.array(top3) / 26, w, color=[BASE] * 4 + [BRAIN], alpha=0.5, label="top-3")
    label_bars(ax, b1); label_bars(ax, b2)
    ax.set_xticks(x, methods, fontsize=8); ax.set_ylim(0, 1); ax.set_ylabel("share of 26 questions")
    ax.set_title("E5 - Finding the right episode among 291 without dates")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "e5_index.png")


def fig_e5_drawers():
    # from docs/experiments/E5_episodic_index.md
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.4))
    ax = axs[0]
    lab = ["Trained on\ndate cue only", "Varied cues,\nright drawer", "Varied cues,\ndrawer from index"]
    v = [3 / 40, 21 / 40, 21 / 40]
    b = ax.bar(lab, v, color=[BASE, BRAIN, BRAIN]); label_bars(ax, b)
    ax.set_title("Facts recalled, unseen questions\n(Qwen3-0.6B, day 9)", fontsize=9); ax.set_ylim(0, 1)
    ax.tick_params(axis="x", labelsize=8)
    ax = axs[1]
    reps = ["d9 s1", "d9 s2", "d8 s1", "d10 s1"]
    v = [21 / 40, 19 / 40, 26 / 40, 35 / 48]
    b = ax.bar(reps, v, color=BRAIN); label_bars(ax, b)
    ax.set_title("Replication: varied-cue sleep\n(0.6B, 3 days x 2 seeds)", fontsize=9); ax.set_ylim(0, 1)
    ax = axs[2]
    lab = ["Qwen3-0.6B", "Qwen3.5-2B"]
    b = ax.bar(lab, [21 / 40, 40 / 40], color=[BASE, BRAIN]); label_bars(ax, b)
    ax.set_title("Same sleep, bigger cortex\n(full day 9, 14 questions)", fontsize=9); ax.set_ylim(0, 1.1)
    fig.suptitle("E5 - Per-episode drawers opened by content, not by date", fontweight="bold", fontsize=10)
    save(fig, "e5_drawers.png")


def fig_e5_blind():
    # from docs/experiments/E5_episodic_index.md (44 questions, day 9, Qwen3.5-2B drawers, blind LLM grading)
    arms = ["A: drawer reads\nthe question", "B: generic\nprompt", "C: date/time cue\nfrom the index"]
    contaminated = [4 / 20, 0, 0]
    accepted = [15 / 30, 11 / 30, 11 / 30]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    b = axs[0].bar(arms, contaminated, color=[BAD, BRAIN, BRAIN]); label_bars(axs[0], b)
    axs[0].set_title("Recalled memory contaminated by a\nfalse detail in the question", fontsize=9)
    b = axs[1].bar(arms, accepted, color=[BAD, BRAIN, BRAIN]); label_bars(axs[1], b)
    axs[1].set_title("Final answer accepts a false event\n(never-happened + same-role, n=30)", fontsize=9)
    for ax in axs:
        ax.tick_params(axis="x", labelsize=8); ax.set_ylim(0, 0.65)
    fig.suptitle("E5 - Blind reconstruction: the question selects the drawer but never enters recall",
                 fontweight="bold", fontsize=10)
    save(fig, "e5_blind_reconstruction.png")


# --------------------------------------------------------------------------- E6
def fig_e6_activity1():
    d = json.loads((EXP / "e6_reinforcement_world" / "risultati_attivita1.json").read_text(encoding="utf-8"))
    names = {"CASO": ("Random", BASE), "Q_NOME": ("Q-table on names", RIVAL),
             "LINEARE": ("Linear on traits, 10% explore", BRAIN), "LINEARE_0": ("Linear, no exploration", "#7c3aed"),
             "ORACOLO": ("Oracle", CEIL)}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for k, (lab, c) in names.items():
        runs = d[k]
        days = [r["giorno"] for r in runs[0]]
        for ax, key in zip(axs, ["giuste", "nuove", "paura"]):
            m = np.array([[r[key] for r in s] for s in runs])
            ax.plot(days, m.mean(0), color=c, label=lab, lw=1.8)
            ax.fill_between(days, m.min(0), m.max(0), color=c, alpha=0.08)
    axs[0].set_title("Correct choices, known things", fontsize=9)
    axs[1].set_title("Correct choices, never-seen things", fontsize=9)
    axs[2].set_title("Avoidance of the 'trauma' cue", fontsize=9)
    axs[2].axvline(21, color="black", ls="--", lw=1); axs[2].text(21.5, 0.3, "trauma becomes\nharmless", fontsize=8)
    for ax in axs:
        ax.set_xlabel("simulated day"); ax.set_ylim(-0.02, 1.05)
    axs[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("E6 / activity 1 - Simulated world with hidden rules (5 seeds, mean and min-max band)",
                 fontweight="bold", fontsize=10, y=1.03)
    save(fig, "e6_activity1_curves.png")


def fig_e6_activity2():
    # from docs/experiments/E6_reinforcement_world.md (8 seeds; AUC of a value critic on frozen states)
    lab = ["Q-table\non names", "Critic on last\ntoken (2/3 depth)", "Critic on action\ntext tokens",
           "Critic on per-thing\ndescription (2B)", "Same, Qwen3-\nEmbedding-0.6B"]
    seen = [None, 0.70, 0.96, 0.88, 0.86]
    unseen = [0.62, 0.59, 0.67, 0.72, 0.73]
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    x = np.arange(len(lab)); w = 0.38
    b1 = ax.bar(x[1:] - w / 2, seen[1:], w, color=BASE, label="seen paraphrases")
    b2 = ax.bar(x + w / 2, unseen, w, color=[RIVAL, BRAIN, BRAIN, BRAIN, RIVAL], label="never-seen paraphrases")
    label_bars(ax, b1, "{:.2f}"); label_bars(ax, b2, "{:.2f}")
    ax.axhline(0.5, color="black", ls=":", lw=1)
    ax.set_xticks(x, lab, fontsize=8); ax.set_ylim(0, 1.08); ax.set_ylabel("AUC / accuracy")
    ax.set_title("E6 / activity 2 - Does a frozen LM's hidden state carry the value of a thing?")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "e6_activity2_probes.png")


def fig_e6_lora_bands():
    d = json.loads((EXP / "e6_reinforcement_world" / "risultati_lora_mondo3.json").read_text(encoding="utf-8"))
    doses = d["dosi"]
    worlds = ["blu", "acceso", "cane_acceso", "gatto_tenue"]
    wl = {"blu": "'blue animals bite'", "acceso": "'bright colours bite'",
          "cane_acceso": "'bright dogs bite'", "gatto_tenue": "'pale cats bite'\n(against the prior)"}
    bands = {"bassi": ("layers 0-7", "#93c5fd"), "medi": ("layers 8-15", "#2563eb"), "alti": ("layers 16-23", "#1e3a8a")}
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    xs = np.arange(len(doses))
    for ax, w in zip(axs, worlds):
        base = None
        for m in d["mondi"]:
            if m["mondo"] != w:
                continue
            base = m["base"]
            y = [m["dosi"][str(k)]["brier"] for k in doses]
            lab, c = bands[m["fascia"]]
            ax.plot(xs, y, color=c if not m["controllo"] else BASE, ls="-" if not m["controllo"] else ":",
                    marker="o", ms=3, lw=1.5, label=lab if not m["controllo"] else None)
        ax.axhline(base, color=RIVAL, ls="--", lw=1, label="base rate")
        ax.set_title(wl[w], fontsize=9); ax.set_xticks(xs, doses, fontsize=7); ax.set_xlabel("LoRA steps")
    axs[0].set_ylabel("Brier on 18 probes (lower = better)")
    h, l = axs[0].get_legend_handles_labels()
    axs[0].legend(h[:4], l[:4], fontsize=7, frameon=False)
    fig.suptitle("E6 - Where a learned rule lives: LoRA r4 on three layer bands of Qwen3.5-2B (1 seed; dotted = shuffled control)",
                 fontweight="bold", fontsize=10, y=1.06)
    save(fig, "e6_lora_layer_bands.png")


if __name__ == "__main__":
    fig_e2(); fig_e3(); fig_e4(); fig_e5_index(); fig_e5_drawers(); fig_e5_blind()
    fig_e6_activity1(); fig_e6_activity2(); fig_e6_lora_bands()
