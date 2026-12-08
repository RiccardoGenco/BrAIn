# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# E9 round C9: launcher (10 seeds x 3 arms)
# Lancia tutti i bracci e semi di C9 in parallelo: python lancia.py <cartella>
import sys, json
from multiprocessing import Pool
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vita
def f(a):
    return vita.vivi(a[0], a[1], a[2])
if __name__ == "__main__":
    out = sys.argv[1]
    L = [(b, s, out) for s in range(10) for b in ("ILLIMITATO", "IMPORTANZA", "CASO")]
    with Pool(4) as p, open(f"{out}/vite.jsonl", "a") as fo:
        for r in p.imap_unordered(f, L):
            fo.write(json.dumps(r) + "\n"); fo.flush(); print(r["braccio"], r["seme"], r["giorni"][-1], flush=True)
