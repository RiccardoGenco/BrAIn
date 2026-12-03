# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Quali formati di domanda il modello sa risolvere QUANDO HA il diario davanti?
Serve a scegliere test che misurino la memoria, non i limiti di ragionamento."""
import itertools, sys, json
import esp2 as E
from brain_log import RunLog

model_key = sys.argv[1] if len(sys.argv) > 1 else "1.7B"
log = RunLog(f"formati_oracle_{model_key}")
ctx = E.Ctx(model_key)

def ask(q, think):
    return ctx.chat(q, think=think)

res = {}
for think in [False, True]:
    for para in [False, True]:
        # 1. quale prima (generazione, risposta libera)
        prompts, gold = [], []
        for g, ev in E.DIARI:
            pre = f"Questo è ciò che ricordi di {g}: {E.diary_text(ev)}\n\n"
            for i, j in [(0, 2), (1, 3), (3, 0), (2, 1)]:
                a, b = (E.PARAFRASI[ev[i]], E.PARAFRASI[ev[j]]) if para else (ev[i], ev[j])
                prompts.append(ask(f"{pre}Tra «{a}» e «{b}», quale delle due è successa per prima? Rispondi copiando solo quella frase.", think))
                gold.append((a, b) if i < j else (b, a))
        outs = ctx.generate(ctx.base, prompts, n=700 if think else 40, bs=8)
        ok = 0
        for o, (first, second) in zip(outs, gold):
            ans = o.split("</think>")[-1].lower()
            ok += (first.lower()[:25] in ans) and (second.lower()[:25] not in ans)
        key = f"quale_prima_{'para' if para else 'orig'}_{'think' if think else 'nothink'}"
        res[key] = f"{ok}/{len(outs)}"; log.log(key, res[key], repr(outs[0].split('</think>')[-1][:100]))
        # 2. cosa subito dopo (generazione)
        prompts, gold = [], []
        for g, ev in E.DIARI:
            pre = f"Questo è ciò che ricordi di {g}: {E.diary_text(ev)}\n\n"
            for i in range(3):
                a = E.PARAFRASI[ev[i]] if para else ev[i]
                prompts.append(ask(f"{pre}Cosa hai fatto subito dopo questo: «{a}»? Rispondi con una frase sola.", think))
                gold.append(ev[i + 1])
        outs = ctx.generate(ctx.base, prompts, n=700 if think else 40, bs=8)
        ok = sum(gd.split()[-1].lower() in o.split("</think>")[-1].lower() for o, gd in zip(outs, gold))
        key = f"subito_dopo_{'para' if para else 'orig'}_{'think' if think else 'nothink'}"
        res[key] = f"{ok}/{len(outs)}"; log.log(key, res[key], repr(outs[0].split('</think>')[-1][:100]))
log.close()
(E.ROOT / "risultati" / f"formati_oracle_{model_key}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
