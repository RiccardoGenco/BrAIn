# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# Analisi C1: python analizza.py ris/grezzi.jsonl
import sys, json
import numpy as np
from scipy.stats import wilcoxon

R = [json.loads(l) for l in open(sys.argv[1])]
AG = ["CASO", "TAB", "LIN", "EC", "FUNGO", "FUNGO_SEDE"]


def col(m, a, k):
    d = {r["seme"]: r[k] for r in R if r["mondo"] == m and r["agente"] == a}
    return np.array([d[s] if d[s] is not None else np.nan for s in sorted(d)], dtype=float)


def ic(x):
    x = x[~np.isnan(x)]
    return f"{x.mean():.2f} ±{1.96 * x.std(ddof=1) / np.sqrt(len(x)):.2f} (n={len(x)})" if len(x) > 1 else "n/d"


for m in ["E1", "E2"]:
    print(f"## {m}")
    print("agente | successo greedy | lava greedy | lava nei 50 ep. dopo il 3o contatto | morti in training | passi al 50%")
    for a in AG:
        print(f"{a} | {ic(col(m, a, 'succ'))} | {ic(col(m, a, 'lava_eval'))} | {ic(col(m, a, 'lava_dopo3'))} | "
              f"{ic(col(m, a, 'morti_tot'))} | {ic(col(m, a, 'primo50'))}")
print("## Criteri")
f1 = max(np.nanmean(col("E1", "FUNGO", "succ")), np.nanmean(col("E1", "FUNGO_SEDE", "succ")))
print(f"1. E1 successo fungo {f1:.2f} -> {'PASSA' if f1 >= 0.9 else 'NON PASSA'}")
s, f = col("E2", "FUNGO_SEDE", "lava_dopo3"), col("E2", "FUNGO", "lava_dopo3")
ok = ~np.isnan(s) & ~np.isnan(f)
calo = 1 - s[ok].mean() / f[ok].mean() if f[ok].mean() > 0 else np.nan
p = wilcoxon(s[ok], f[ok], alternative="less").pvalue if ok.sum() > 5 else np.nan
ss, sf = col("E2", "FUNGO_SEDE", "succ").mean(), col("E2", "FUNGO", "succ").mean()
ok2 = calo >= 0.7 and p < 0.05 and ss >= sf - 0.05
print(f"2. E2 lava dopo 3o contatto SEDE {s[ok].mean():.3f} vs FUNGO {f[ok].mean():.3f}: calo {calo:.0%}, p={p:.3g}; "
      f"successo SEDE {ss:.2f} vs FUNGO {sf:.2f} -> {'PASSA' if ok2 else 'NON PASSA'}")
