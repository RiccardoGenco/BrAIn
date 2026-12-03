# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Banca di immagini sintetiche + feature (P1+ occhi su CPU). Uso:
python banca.py OUT.npz [--fake] [--n 6000]
--fake: niente DINOv2 (prova a secco), usa proiezione casuale dei pixel al suo posto.
Su PC: forza la CPU (CUDA_VISIBLE_DEVICES vuoto)."""
import os, sys, math, argparse
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import colorsys

SEME = 20261203
ATTR = ["tinta", "saturazione", "taglia", "allungamento", "strisce"]


def disegna(a, rng):
    """a = 5 attributi in [0,1]; rng per i disturbi."""
    S = 224
    bg = tuple(int(v) for v in rng.integers(150, 236, 3))
    im = Image.new("RGB", (S, S), bg)
    d = ImageDraw.Draw(im)
    # macchia distrattrice grigia
    gx, gy, gr = rng.integers(0, S), rng.integers(0, S), rng.integers(8, 25)
    g = int(rng.integers(90, 200))
    d.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], fill=(g, g, g))
    r, gg, b = colorsys.hsv_to_rgb(a[0], 0.08 + 0.92 * a[1], 0.8)
    col = (int(r * 255), int(gg * 255), int(b * 255))
    scuro = tuple(int(c * 0.45) for c in col)
    L = 40 + 70 * a[2]                      # lunghezza corpo
    H = L / (1.0 + 1.6 * a[3])              # altezza corpo
    cx = S / 2 + rng.uniform(-25, 25)
    cy = S / 2 + rng.uniform(-20, 20)
    x0, y0, x1, y1 = cx - L / 2, cy - H / 2, cx + L / 2, cy + H / 2
    for k in range(4):                       # zampe
        lx = x0 + L * (0.15 + 0.23 * k)
        d.line([lx, y1 - 2, lx, y1 + H * 0.6], fill=scuro, width=max(2, int(L / 18)))
    d.line([x0, cy, x0 - L * 0.25, cy - H * 0.5], fill=col, width=max(2, int(L / 20)))  # coda
    d.ellipse([x0, y0, x1, y1], fill=col)
    n = int(round(a[4] * 6))                 # strisce
    for k in range(n):
        sx = x0 + L * (k + 1) / (n + 1)
        d.line([sx, y0 + 2, sx, y1 - 2], fill=scuro, width=max(2, int(L / 16)))
    hr = H * 0.45                            # testa
    d.ellipse([x1 - hr, y0 - hr * 1.1, x1 + hr, y0 + hr * 0.9], fill=col)
    d.ellipse([x1 + hr * 0.2, y0 - hr * 0.4, x1 + hr * 0.45, y0 - hr * 0.15], fill=(10, 10, 10))
    im = im.rotate(float(rng.uniform(-25, 25)), fillcolor=bg)
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    arr = np.asarray(im).astype(np.float32)
    arr += rng.normal(0, 8, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--foglio", default="")
    args = ap.parse_args()
    rng = np.random.default_rng(SEME)
    A = rng.random((args.n, 5)).astype(np.float32)
    rngd = np.random.default_rng(SEME + 1)
    pix = np.zeros((args.n, 16 * 16 * 3), np.float32)
    if not args.fake:
        import torch
        from transformers import AutoModel
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
        m = AutoModel.from_pretrained("facebook/dinov2-small").eval()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        dino_cls = np.zeros((args.n, 384), np.float32)
        dino_mean = np.zeros((args.n, 384), np.float32)
    batch, idx = [], []
    for i in range(args.n):
        im = disegna(A[i], rngd)
        if args.foglio and i < 24:
            os.makedirs(args.foglio, exist_ok=True)
            im.save(os.path.join(args.foglio, f"es_{i:02d}.png"))
        pix[i] = np.asarray(im.resize((16, 16), Image.BILINEAR), np.float32).ravel() / 255.0
        if not args.fake:
            batch.append(np.asarray(im, np.float32) / 255.0); idx.append(i)
            if len(batch) == 64 or i == args.n - 1:
                x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2)
                x = (x - mean) / std
                with torch.no_grad():
                    h = m(pixel_values=x).last_hidden_state
                dino_cls[idx] = h[:, 0].numpy()
                dino_mean[idx] = h[:, 1:].mean(1).numpy()
                batch, idx = [], []
                print(f"{i + 1}/{args.n}", flush=True)
    if args.fake:  # stand-in: proiezione casuale non lineare dei pixel
        W = np.random.default_rng(7).normal(0, 1, (pix.shape[1], 384)).astype(np.float32) / 28
        dino_cls = np.tanh((pix - pix.mean(0)) @ W)
        dino_mean = dino_cls
    np.savez_compressed(args.out, A=A, pix=pix, dino_cls=dino_cls, dino_mean=dino_mean,
                        fake=np.array(args.fake))
    print("salvato", args.out)


if __name__ == "__main__":
    main()
