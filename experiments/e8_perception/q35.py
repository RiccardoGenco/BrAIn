# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# E10 step A variant: Qwen3.5-2B internal states as the text space
"""Variante hub: stati interni di Qwen3.5-2B come spazio dei concetti (CPU).
python q35.py concetti.npz MODELLO_DIR   -> concetti_L{strato}.npz (copie con 'qwen' sostituito)"""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
sys.modules["fla"] = None  # niente kernel triton: percorso torch puro su CPU
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

conc, mdir = sys.argv[1], sys.argv[2]
C = dict(np.load(conc))
T = [str(t) for t in C["testi"]]
tok = AutoTokenizer.from_pretrained(mdir)
m = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval()
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
H = None
with torch.no_grad():
    for i, t in enumerate(T):
        b = tok(t, return_tensors="pt")
        hs = m(**b, output_hidden_states=True).hidden_states  # (n_strati+1) x (1, len, d)
        v = torch.stack([h[0].mean(0) for h in hs]).numpy()   # media sui token, per strato
        if H is None:
            H = np.zeros((len(T),) + v.shape, np.float32)
        H[i] = v
n = H.shape[1] - 1
for nome, L in (("inizio", n // 4), ("centro", n // 2), ("tre_quarti", 3 * n // 4), ("fine", n)):
    X = H[:, L]; X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    C2 = dict(C); C2["qwen"] = X.astype(np.float32)
    np.savez_compressed(f"concetti_{nome}_L{L}.npz", **C2)
    print("salvato", nome, L, X.shape)
