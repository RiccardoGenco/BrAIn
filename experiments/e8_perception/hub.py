# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# E10 step A: concept hub (word <-> image) - write-up: docs/experiments/E10_meaning_across_forms.md
"""Passo A "hub dei concetti". Write-up: docs/experiments/E10_meaning_across_forms.md
1) python hub.py prepara banca_dino.npz concetti.npz [--fake]   (immagini PIL + DINOv2 + Qwen3-Embedding + SigLIP2)
2) python hub.py esegui banca_dino.npz concetti.npz ris_hub [--semi 10]"""
import os, sys, json, itertools
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

COL = {"rosso": 0.0, "giallo": 0.15, "verde": 0.35, "blu": 0.62}
CONCETTI = list(itertools.product(COL, ["piccolo", "grande"], ["no", "si"]))  # 16
GEN = {
    "A": ({"rosso": "rosso", "giallo": "giallo", "verde": "verde", "blu": "blu"},
          {"piccolo": "piccolo", "grande": "grande"}, {"no": "senza strisce", "si": "a strisce"},
          ["un animaletto {c} {t} {s}", "ecco un animale {t}, {c} e {s}", "vedo una creatura {c}, {t}, {s}"]),
    "B": ({"rosso": "color fuoco", "giallo": "color limone", "verde": "color erba", "blu": "color cielo"},
          {"piccolo": "minuscola", "grande": "enorme"}, {"no": "dal manto liscio e uniforme", "si": "tutta rigata"},
          ["una bestiola {t} {c}, {s}", "c'e' una bestia {s}, {c} e {t}"]),
    "C": ({"rosso": "scarlatta", "giallo": "dorata", "verde": "smeraldo", "blu": "azzurra"},
          {"piccolo": "grande quanto un topo", "grande": "grossa come un cavallo"},
          {"no": "senza alcuna riga", "si": "con bande scure sul corpo"},
          ["una creatura {c} {t}, {s}"]),
}
N_IMG = 12


def frasi():
    T, meta = [], []
    for ci, (c, t, s) in enumerate(CONCETTI):
        for g, (dc, dt, ds, tpl) in GEN.items():
            for j, tp in enumerate(tpl):
                T.append(tp.format(c=dc[c], t=dt[t], s=ds[s])); meta.append((ci, g, j))
    return T, np.array([m[0] for m in meta]), np.array([m[1] for m in meta]), np.array([m[2] for m in meta])


def attributi(ci, rng):
    c, t, s = CONCETTI[ci]
    h = (COL[c] + rng.uniform(-0.04, 0.04)) % 1.0
    sat = rng.uniform(0.6, 1.0)
    tg = rng.uniform(0.0, 0.25) if t == "piccolo" else rng.uniform(0.75, 1.0)
    al = rng.random()
    st = rng.uniform(0.0, 0.07) if s == "no" else rng.uniform(0.6, 1.0)
    return np.array([h, sat, tg, al, st], np.float32)


def prepara(banca_path, out, fake):
    from banca import disegna
    rng = np.random.default_rng(20261204)
    A = np.stack([attributi(ci, rng) for ci in range(16) for _ in range(N_IMG)])
    img_c = np.repeat(np.arange(16), N_IMG)
    rd = np.random.default_rng(20261205)
    imgs = [disegna(a, rd) for a in A]
    os.makedirs("foglio_concetti", exist_ok=True)
    for i in range(0, len(imgs), N_IMG):
        imgs[i].save(f"foglio_concetti/c{i // N_IMG:02d}.png")
    T, tc, tg, tj = frasi()
    if fake:
        r = np.random.default_rng(1)
        proto = r.normal(0, 1, (16, 384))
        dino = proto[img_c] + r.normal(0, 1.5, (len(A), 384))
        vocab = {}
        def emb(s):
            v = np.zeros(1024)
            for w in s.replace(",", "").split():
                if w not in vocab:
                    vocab[w] = r.normal(0, 1, 1024)
                v += vocab[w]
            return v / np.linalg.norm(v)
        qwen = np.stack([emb(s) for s in T])
        sig_t = r.normal(0, 1, (len(T), 768)); sig_i = r.normal(0, 1, (len(A), 768))
    else:
        import torch
        from transformers import AutoModel, AutoTokenizer, AutoProcessor
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
        m = AutoModel.from_pretrained("facebook/dinov2-small").eval()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x = torch.from_numpy(np.stack([np.asarray(im, np.float32) / 255 for im in imgs])).permute(0, 3, 1, 2)
        with torch.no_grad():
            dino = torch.cat([m(pixel_values=(x[i:i + 32] - mean) / std).last_hidden_state[:, 0] for i in range(0, len(x), 32)]).float().numpy()
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
        qm = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B").eval()
        with torch.no_grad():
            b = tok(T, padding=True, return_tensors="pt")
            h = qm(**b).last_hidden_state[:, -1]
            qwen = torch.nn.functional.normalize(h.float(), dim=-1).numpy()
        proc = AutoProcessor.from_pretrained("google/siglip2-base-patch16-224")
        sm = AutoModel.from_pretrained("google/siglip2-base-patch16-224").eval()
        with torch.no_grad():
            ti = proc(text=T, padding="max_length", max_length=64, return_tensors="pt")
            sig_t = sm.get_text_features(**ti)
            sig_t = getattr(sig_t, "pooler_output", sig_t).float().numpy()
            ii = proc(images=imgs, return_tensors="pt")
            sig_i = sm.get_image_features(**ii)
            sig_i = getattr(sig_i, "pooler_output", sig_i).float().numpy()
    np.savez_compressed(out, A=A, img_c=img_c, dino=np.asarray(dino, np.float32), qwen=np.asarray(qwen, np.float32),
                        sig_t=np.asarray(sig_t, np.float32), sig_i=np.asarray(sig_i, np.float32),
                        testi=np.array(T), tc=tc, tg=tg, tj=tj, fake=np.array(fake))
    print("salvato", out, "frasi", len(T), "immagini", len(A))


# ---------------- esperimento ----------------
K_HUB, ATT = 2000, 20


def kwta(X, k=ATT):
    X = np.atleast_2d(X); out = np.zeros_like(X)
    idx = np.argpartition(-X, k, axis=1)[:, :k]
    np.put_along_axis(out, idx, 1.0, axis=1)
    out[np.abs(X).sum(1) == 0] = 0
    return out


def lettura(Ctr, y, Cte, lr=2.0, notti=5):
    """Corpo a fungo: paura scritta solo sull'uscita, regola delta (dopamina = errore)."""
    v = np.zeros(Ctr.shape[1]); b = 0.0
    for _ in range(notti):
        for i in range(len(y)):
            k = max(1.0, Ctr[i].sum())
            p = 1 / (1 + np.exp(-(b + Ctr[i] @ v)))
            err = y[i] - p
            v += lr * err * Ctr[i] / k; b += 0.1 * err
    return 1 / (1 + np.exp(-(b + Cte @ v)))


def auc(p, lab):
    pos, neg = p[lab], p[~lab]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def esegui(banca_path, conc_path, out, semi):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    os.makedirs(out, exist_ok=True)
    B = np.load(banca_path); Cn = np.load(conc_path, allow_pickle=False)
    U = B["dino_cls"][:1000]; mu, sd = U.mean(0), U.std(0) + 1e-6
    pca = PCA(32, random_state=0).fit((U - mu) / sd)
    Zi = pca.transform((Cn["dino"] - mu) / sd); Zi = Zi / pca.transform((U - mu) / sd).std(0)
    Q = Cn["qwen"]; Qc = Q - Q.mean(0); Qc /= np.linalg.norm(Qc, axis=1, keepdims=True) + 1e-9
    Tp = PCA(32, random_state=0).fit_transform(Qc)
    St, Si = Cn["sig_t"], Cn["sig_i"]
    St = St / np.linalg.norm(St, axis=1, keepdims=True); Si = Si / np.linalg.norm(Si, axis=1, keepdims=True)
    img_c, tc, tg, tj = Cn["img_c"], Cn["tc"], Cn["tg"], Cn["tj"]
    righe = []
    for s in range(semi):
        r = np.random.default_rng(777 + s)
        Pi = r.normal(0, 1, (32, K_HUB)); Pt = r.normal(0, 1, (32, K_HUB)); Ps = r.normal(0, 1, (768, K_HUB))
        perico = np.zeros(16, bool); perico[r.choice(16, 8, replace=False)] = True
        q = np.where(perico, 0.9, 0.1)
        legati = np.zeros(16, bool)
        legati[np.concatenate([r.choice(np.where(perico)[0], 6, replace=False), r.choice(np.where(~perico)[0], 6, replace=False)])] = True
        img_ord = {c: r.permutation(np.where(img_c == c)[0]) for c in range(16)}
        fear_j = r.integers(0, 3, 16)
        y = (r.random(16) < q).astype(float)
        fear_t = np.array([np.where((tc == c) & (tg == "A") & (tj == fear_j[c]))[0][0] for c in range(16)])
        test_t = np.where(tg != "A")[0]
        test_i = np.concatenate([img_ord[c][8:12] for c in range(16)])
        spec_t = kwta(Tp @ Pt)  # parte "solo testo"
        for k in (0, 1, 2, 4):
            coppie = []
            for c in np.where(legati)[0]:
                for j in range(k):
                    tt = np.where((tc == c) & (tg == "A") & (tj == j % 3))[0][0]
                    coppie.append((tt, img_ord[c][j]))
            coppie = np.array(coppie, int).reshape(-1, 2)
            if len(coppie):
                der = coppie.copy(); conc = img_c[der[:, 1]]
                sh = r.permutation(len(der))
                while len(der) > 1 and np.any(img_c[der[sh, 1]] == conc):
                    sh = r.permutation(len(der))
                mesc = np.stack([der[:, 0], der[sh, 1]], 1)
            else:
                mesc = coppie
            hub_i = kwta(Zi @ Pi)
            def hub_testo(cp):
                M = np.zeros((K_HUB, Qc.shape[1]))
                for tt, ii in cp:
                    M += np.outer(hub_i[ii], Qc[tt])
                return kwta(Qc @ M.T) if len(cp) else np.zeros((len(Qc), K_HUB))
            def grezzi_testo(cp):
                if len(cp) < 2:
                    return np.zeros((len(Qc), K_HUB))
                W = Ridge(alpha=1.0).fit(Qc[cp[:, 0]], Zi[cp[:, 1]])
                return kwta(W.predict(Qc) @ Pi)
            rappr = {
                "HUB": (np.hstack([spec_t, hub_testo(coppie)]), np.hstack([np.zeros_like(hub_i), hub_i])),
                "GREZZI_COPPIE": (np.hstack([spec_t, grezzi_testo(coppie)]), np.hstack([np.zeros_like(hub_i), hub_i])),
                "HUB_MESCOLATO": (np.hstack([spec_t, hub_testo(mesc)]), np.hstack([np.zeros_like(hub_i), hub_i])),
                "SIGLIP": (kwta(St @ Ps), kwta(Si @ Ps)),
            }
            for nome, (Ct, Ci) in rappr.items():
                p_vista = lettura(Ct[fear_t], y, Ct[fear_t])
                p_nuove = lettura(Ct[fear_t], y, Ct[test_t])
                p_img = lettura(Ct[fear_t], y, Ci[test_i])
                ci_img = img_c[test_i]
                for sott, sel in (("tutti", np.ones(len(test_i), bool)), ("legati", legati[ci_img]), ("non_legati", ~legati[ci_img])):
                    pass
                righe.append(dict(seme=s, k=k, braccio=nome,
                                  b_vista=float(np.mean((p_vista - q) ** 2)),
                                  b_nuove=float(np.mean((p_nuove - q[tc[test_t]]) ** 2)),
                                  b_img=float(np.mean((p_img - q[ci_img]) ** 2)),
                                  auc_img=auc(p_img, perico[ci_img]),
                                  auc_img_legati=auc(p_img[legati[ci_img]], perico[ci_img][legati[ci_img]]),
                                  auc_img_non_legati=auc(p_img[~legati[ci_img]], perico[ci_img][~legati[ci_img]]),
                                  auc_nuove=auc(p_nuove, perico[tc[test_t]])))
        print("seme", s, flush=True)
    json.dump({"righe": righe, "fake": bool(Cn["fake"])}, open(os.path.join(out, "grezzi_hub.json"), "w"))
    analizza(os.path.join(out, "grezzi_hub.json"), os.path.join(out, "RISULTATI_HUB.md"))


def analizza(fin, fout):
    D = json.load(open(fin)); R = D["righe"]
    def se(br, k, key):
        x = {r["seme"]: r[key] for r in R if r["braccio"] == br and r["k"] == k}
        return np.array([x[i] for i in sorted(x)], float)
    L = ["# Risultati passo A hub dei concetti" + (" (PROVA A SECCO, encoder finti)" if D["fake"] else ""), ""]
    L += ["| braccio | k coppie | Brier vista | Brier frasi nuove | AUC frasi nuove | Brier immagini | AUC immagini | AUC img legati | AUC img non legati |", "|---" * 9 + "|"]
    for br in ("HUB", "GREZZI_COPPIE", "HUB_MESCOLATO", "SIGLIP"):
        for k in (0, 1, 2, 4):
            f = lambda key: np.nanmean(se(br, k, key))
            L.append(f"| {br} | {k} | {f('b_vista'):.3f} | {f('b_nuove'):.3f} | {f('auc_nuove'):.2f} | {f('b_img'):.3f} | {f('auc_img'):.2f} | {f('auc_img_legati'):.2f} | {f('auc_img_non_legati'):.2f} |")
    L.append("\n## Criteri (k=2)")
    bn, bv = se("HUB", 2, "b_nuove").mean(), se("HUB", 2, "b_vista").mean()
    L.append(f"- H1 frasi nuove HUB {bn:.3f} (vista {bv:.3f}) -> {'PASSA' if bn <= 0.15 and bn <= 1.3 * bv else 'NON PASSA'}")
    a = np.nanmean(se("HUB", 2, "auc_img"))
    L.append(f"- H2 AUC immagini HUB {a:.2f} -> {'PASSA' if a >= 0.8 else 'NON PASSA'}")
    d = se("HUB", 2, "b_img") - se("GREZZI_COPPIE", 2, "b_img")
    rr = np.random.default_rng(0); bs = [np.mean(rr.choice(d, len(d))) for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    L.append(f"- H3 HUB - GREZZI_COPPIE Brier immagini {d.mean():+.3f} IC95 [{lo:+.3f},{hi:+.3f}] -> {'PASSA' if d.mean() <= -0.05 and hi < 0 else 'NON PASSA'}")
    am = np.nanmean(se("HUB_MESCOLATO", 2, "auc_img"))
    L.append(f"- H4 controllo mescolato AUC immagini {am:.2f} -> {'PASSA' if am < 0.6 else 'NON PASSA'}")
    open(fout, "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepara":
        prepara(sys.argv[2], sys.argv[3], "--fake" in sys.argv)
    elif cmd == "esegui":
        semi = int(sys.argv[sys.argv.index("--semi") + 1]) if "--semi" in sys.argv else 10
        esegui(sys.argv[2], sys.argv[3], sys.argv[4], semi)
    else:
        analizza(sys.argv[2], sys.argv[3])
