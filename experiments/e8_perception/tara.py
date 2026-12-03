# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Taratura iperparametri su semi SEPARATI (generatore 4242), poi congelati in hp.json.
python tara.py BANCA.npz hp.json"""
import sys, json, numpy as np
import p1
GRIGLIA = {"S1_ENS": ("ens_wd", [0.1, 0.3, 1.0, 3.0, 10.0]), "S1_FUNGO": ("fungo_lr", [0.5, 2.0, 8.0]),
           "LOGREG": ("logreg_C", [0.01, 0.03, 0.1, 0.3, 1.0]), "KNN": ("knn_k", [1, 3, 5, 9]),
           "MLP_OFF": ("mlp_alpha", [0.1, 1.0, 3.0, 10.0])}
banca = np.load(sys.argv[1]); A = banca["A"]; ING = p1.prepara(banca)
pool = np.arange(p1.N_SENZA, len(A)); rr = np.random.default_rng(4242)
casi = []
for s in range(8):
    reg = p1.estrai_regola(rr); perm = rr.permutation(pool)
    te, tr = perm[:p1.N_TEST], perm[p1.N_TEST:p1.N_TEST + 32]
    q = np.where(p1.vale(reg, A), 0.9, 0.1); y = (rr.random(len(A)) < q).astype(float)
    casi.append((te, tr, q, y))
scelti = {}
for app, (chiave, valori) in GRIGLIA.items():
    punti = {}
    for v in valori:
        p1.HP[chiave] = v; b = []
        for si, (te, tr, q, y) in enumerate(casi):
            for N in (4, 8, 16, 32):
                for ing in ("VERO", "DINO"):
                    kw = {"seme": 100 + si} if app.startswith("S1") else {}
                    p, _ = p1.APPRENDISTI[app](ING[ing][tr[:N]], y[tr[:N]], ING[ing][te], **kw)
                    b.append(p1.brier(p, q[te]))
        punti[v] = float(np.mean(b)); print(app, chiave, v, round(punti[v], 4), flush=True)
    scelti[chiave] = min(punti, key=punti.get); p1.HP[chiave] = scelti[chiave]
json.dump(scelti, open(sys.argv[2], "w")); print("scelti", scelti)
