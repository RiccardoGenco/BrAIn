# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""P2 due scenari (somiglianza / regole), System 1 e System 2, arbitro COVIS. Protocollo: ../PROTOCOLLO_P2.md
python p2.py BANCA.npz OUT_DIR [--semi 20]   (usa p1.py e hp.json nella stessa cartella)"""
import sys, os, json, argparse, warnings
import numpy as np
from scipy.stats import wilcoxon, spearmanr
from sklearn.decomposition import FastICA, PCA
import p1

warnings.filterwarnings("ignore")
NL = [1, 2, 4, 8, 16, 32]
NP = 8


# ---------- System 2: ipotesi semplici su assi ----------
def ipotesi(Z):
    """Z: (n, d) assi. Ritorna V (H, n) bool e logprior (H,)."""
    n, d = Z.shape
    R = np.argsort(np.argsort(Z, 0), 0) / (n - 1)  # quantili per asse
    V, tipo = [], []
    for j in range(d):
        for t in np.arange(0.1, 0.91, 0.1):
            V.append(R[:, j] > t); V.append(R[:, j] < t); tipo += [0, 0]
        for a in np.arange(0.1, 0.46, 0.05):
            V.append((R[:, j] >= a) & (R[:, j] <= a + 0.45)); tipo.append(0)
    for j in range(d):
        for k in range(j + 1, d):
            for o1 in (0, 1):
                for o2 in (0, 1):
                    c1 = R[:, j] > 0.3 if o1 else R[:, j] < 0.7
                    c2 = R[:, k] > 0.3 if o2 else R[:, k] < 0.7
                    V.append(c1 & c2); tipo.append(1)
                    e1 = R[:, j] > 0.7 if o1 else R[:, j] < 0.3
                    e2 = R[:, k] > 0.7 if o2 else R[:, k] < 0.3
                    V.append(e1 | e2); tipo.append(1)
    V = np.stack(V); tipo = np.array(tipo)
    ns, np_ = (tipo == 0).sum(), (tipo == 1).sum()
    lp = np.where(tipo == 0, np.log(0.6 / ns), np.log(0.4 / np_))
    return V, lp


def s2(Vlp, itr, y, ite, w):
    V, lp = Vlp
    Q = np.where(V, 0.9, 0.1)
    ll = lp + (w * (y * np.log(Q[:, itr]) + (1 - y) * np.log(1 - Q[:, itr]))).sum(1) if len(itr) else lp.copy()
    p = np.exp(ll - ll.max()); p /= p.sum()
    return p @ Q[:, ite]


# ---------- System 1 ----------
def fungo_att(X, itr, y, ite, w, seme):
    g = np.ones(X.shape[1])
    if len(itr) >= 3 and y.std() > 0:
        Xt = X[itr]
        c = np.array([abs(np.corrcoef(Xt[:, j], y)[0, 1]) if Xt[:, j].std() > 0 else 0 for j in range(X.shape[1])])
        g = 1 + 2 * np.nan_to_num(c)
    return p1.s1_fungo(X[itr] * g, y, X[ite] * g, w=w, seme=seme)[0]


def apprendisti(ING, S2V):
    def mk(f, ing):
        return lambda itr, y, ite, w, s: f(ING[ing], itr, y, ite, w, s)
    out = {}
    for ing in ("DINO", "VERO"):
        X = ING[ing]
        out[("BASE", ing)] = lambda itr, y, ite, w, s, X=X: p1.base(X[itr], y, X[ite], w)[0]
        out[("KNN", ing)] = lambda itr, y, ite, w, s, X=X: p1.knn(X[itr], y, X[ite], w)[0]
        out[("S1_FUNGO", ing)] = lambda itr, y, ite, w, s, X=X: p1.s1_fungo(X[itr], y, X[ite], w=w, seme=s)[0]
        out[("S1_FUNGO_ATT", ing)] = lambda itr, y, ite, w, s, X=X: fungo_att(X, itr, y, ite, w, s)
        def ens(itr, y, ite, w, s, X=X):
            p = p1.s1_ens(X[itr], y, X[ite], w=w, seme=s)[0]; n = len(itr)
            return (n * p + 2 * 0.5) / (n + 2)
        out[("S1_ENS_PRIOR", ing)] = ens
    out[("S2_IPOTESI_ICA", "DINO")] = lambda itr, y, ite, w, s: s2(S2V["ICA"], itr, y, ite, w)
    out[("S2_IPOTESI_PCA", "DINO")] = lambda itr, y, ite, w, s: s2(S2V["PCA"], itr, y, ite, w)
    out[("S2_IPOTESI", "VERO")] = lambda itr, y, ite, w, s: s2(S2V["VERO"], itr, y, ite, w)
    return out


def covis(AP, ing, s2name, tr, y, w, te, s, N):
    """Arbitro: ognuno predice ogni episodio prima di vederlo; peso = verosimiglianza accumulata."""
    ll = {"S1": 0.0, "S2": 0.0}
    nomi = {"S1": ("S1_FUNGO_ATT", ing), "S2": (s2name, ing)}
    for i in range(N):
        for k, nm in nomi.items():
            p = float(np.clip(AP[nm](tr[:i], y[:i], tr[i:i + 1], w[:i], s)[0], 0.02, 0.98))
            ll[k] += w[i] * (y[i] * np.log(p) + (1 - y[i]) * np.log(1 - p))
    m = max(ll.values()); a = {k: np.exp(v - m) for k, v in ll.items()}; z = sum(a.values())
    p = sum(a[k] / z * AP[nomi[k]](tr[:N], y[:N], te, w[:N], s) for k in nomi)
    return p, a["S1"] / z


# ---------- scenari ----------
def dist(A, c, R):
    d2 = 0
    for j in R:
        x = np.abs(A[:, j] - c[j])
        if j == 0:
            x = np.minimum(x, 1 - x)
        d2 = d2 + x ** 2
    return np.sqrt(d2)


def scenario_A(A, pool, rr):
    c = A[rr.choice(pool)]
    R = list(rr.choice(5, rr.integers(1, 4), replace=False))
    D = dist(A, c, R)
    s = np.quantile(D[pool], 0.15) / 1.128
    q = 0.05 + 0.85 * np.exp(-D ** 2 / (2 * s * s))
    perm = rr.permutation(pool); te = perm[:200]; resto = perm[200:]
    vic = resto[D[resto] < 2 * s]
    tr = np.array([rr.choice(vic) if (rr.random() < 0.4 and len(vic)) else rr.choice(resto) for _ in range(32)])
    y = (rr.random(32) < q[tr]).astype(float)
    inten = rr.uniform(0.3, 1.0, 32)
    w = np.where(y > 0, 1 + 4 * inten, 1.0)
    # trauma
    sic = resto[q[resto] < 0.2]
    t_idx = np.concatenate([rr.choice(sic, 6, replace=False), [int(np.argmin(np.where(np.isin(np.arange(len(A)), resto), D, 9)))]])
    t_y = np.array([0.0] * 6 + [1.0]); t_w = np.array([1.0] * 6 + [5.0])
    return dict(q=q, te=te, tr=tr, y=y, w=w, info={"R": [int(r) for r in R]}, trauma=(t_idx, t_y, t_w))


def scenario_B(A, pool, rr):
    reg = p1.estrai_regola(rr); perm = rr.permutation(pool)
    te, tr = perm[:200], perm[200:232]
    q = np.where(p1.vale(reg, A), 0.9, 0.1); y = (rr.random(32) < q[tr]).astype(float)
    return dict(q=q, te=te, tr=tr, y=y, w=np.ones(32), info=reg, trauma=None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("banca"); ap.add_argument("out")
    ap.add_argument("--semi", type=int, default=20); ap.add_argument("--hp", default="hp.json")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if os.path.exists(a.hp):
        p1.HP.update(json.load(open(a.hp)))
    banca = np.load(a.banca); A = banca["A"]; ING = p1.prepara(banca)
    U = slice(0, p1.N_SENZA)
    Zd = (banca["dino_cls"] - banca["dino_cls"][U].mean(0)) / (banca["dino_cls"][U].std(0) + 1e-6)
    ica = FastICA(16, random_state=0, max_iter=1000).fit(Zd[U]).transform(Zd)
    pca = PCA(16, random_state=0).fit(Zd[U]).transform(Zd)
    S2V = {"ICA": ipotesi(ica), "PCA": ipotesi(pca), "VERO": ipotesi(A)}
    AP = apprendisti(ING, S2V)
    pool = np.arange(p1.N_SENZA, len(A))
    righe, trauma = [], []
    for scen, gen, seed in (("A", scenario_A, 31), ("B", scenario_B, 32)):
        rr = np.random.default_rng(20261203 * 10 + seed)
        for s in range(a.semi):
            S = gen(A, pool, rr); q, te = S["q"], S["te"]
            print(scen, s, S["info"], flush=True)
            for N in NL:
                itr, y, w = S["tr"][:N], S["y"][:N], S["w"][:N]
                for (nm, ing), f in AP.items():
                    p = f(itr, y, te, w, s)
                    rho = spearmanr(p, q[te]).correlation if np.std(p) > 0 else 0.0
                    righe.append(dict(sc=scen, seme=s, N=N, app=nm, ing=ing, brier=float(np.mean((p - q[te]) ** 2)),
                                      rho=float(np.nan_to_num(rho))))
                if N in (4, 8, 16, 32):
                    for ing, s2n in (("DINO", "S2_IPOTESI_ICA"), ("VERO", "S2_IPOTESI")):
                        p, ws1 = covis(AP, ing, s2n, S["tr"], S["y"], S["w"], te, s, N)
                        righe.append(dict(sc=scen, seme=s, N=N, app="COVIS", ing=ing,
                                          brier=float(np.mean((p - q[te]) ** 2)), rho=float(np.nan_to_num(spearmanr(p, q[te]).correlation)),
                                          peso_s1=float(ws1)))
            if S["trauma"] is not None:
                ti, ty, tw = S["trauma"]
                ordq = np.argsort(-q[te]); top, sic = ordq[:10], ordq[100:]
                for (nm, ing), f in AP.items():
                    if ing != "DINO":
                        continue
                    p = f(ti, ty, te, tw, s)
                    trauma.append(dict(seme=s, app=nm, diff=float(p[top].mean() - p[sic].mean())))
    json.dump({"righe": righe, "trauma": trauma, "HP": p1.HP, "fake": bool(banca["fake"])},
              open(os.path.join(a.out, "grezzi_p2.json"), "w"))
    analizza(os.path.join(a.out, "grezzi_p2.json"), os.path.join(a.out, "RISULTATI_P2.md"))


def analizza(fin, fout):
    D = json.load(open(fin)); R = D["righe"]
    def se(sc, app, ing="DINO", N=NP, k="brier"):
        x = {r["seme"]: r[k] for r in R if r["sc"] == sc and r["app"] == app and r["ing"] == ing and r["N"] == N}
        return np.array([x[i] for i in sorted(x)])
    def wil(a, b, alt="less"):
        return 1.0 if np.allclose(a, b) else float(wilcoxon(a, b, alternative=alt).pvalue)
    L = ["# Risultati P2 due scenari" + (" (PROVA A SECCO, feature finte)" if D["fake"] else ""), "", f"HP: {D['HP']}", ""]
    apps = sorted({(r["app"], r["ing"]) for r in R}, key=lambda t: (t[1], t[0]))
    for sc, nome in (("A", "somiglianza (amigdala)"), ("B", "regole (System 2)")):
        L += [f"## Scenario {sc}: {nome} - Brier (Spearman col pericolo vero)", "| chi | ingresso | " + " | ".join(f"N={n}" for n in NL) + " |", "|---" * (len(NL) + 2) + "|"]
        for nm, ing in apps:
            cells = []
            for n in NL:
                b = se(sc, nm, ing, n)
                cells.append(f"{b.mean():.3f} ({se(sc, nm, ing, n, 'rho').mean():.2f})" if len(b) else "-")
            L.append(f"| {nm} | {ing} | " + " | ".join(cells) + " |")
        L.append("")
    L.append("## Criteri (N=8, DINO)")
    fa, ba, kn = se("A", "S1_FUNGO_ATT"), se("A", "BASE"), se("A", "KNN")
    rho = se("A", "S1_FUNGO_ATT", k="rho").mean()
    ok = wil(fa, ba) < 0.01 and wil(fa, kn) < 0.01 and rho > 0.3
    L.append(f"- A1 FUNGO_ATT {fa.mean():.3f} vs BASE {ba.mean():.3f} (p={wil(fa, ba):.2g}), KNN {kn.mean():.3f} (p={wil(fa, kn):.2g}), Spearman {rho:.2f} -> {'PASSA' if ok else 'NON PASSA'}")
    T = D["trauma"]
    def td(app):
        x = {t["seme"]: t["diff"] for t in T if t["app"] == app}; return np.array([x[i] for i in sorted(x)])
    if T:
        tf, tk = td("S1_FUNGO_ATT"), td("KNN")
        ok = tf.mean() >= 0.15 and wil(tf, tk, "greater") < 0.05
        L.append(f"- A2 trauma (paura pericolosi - sicuri): FUNGO_ATT {tf.mean():+.3f}, KNN {tk.mean():+.3f} (p={wil(tf, tk, 'greater'):.2g}) -> {'PASSA' if ok else 'NON PASSA'}")
        L.append("  tutti: " + ", ".join(f"{a_} {td(a_).mean():+.3f}" for a_ in sorted({t['app'] for t in T})))
    s2b, bb = se("B", "S2_IPOTESI_ICA"), se("B", "BASE")
    s1s = {k: se("B", k) for k in ("S1_FUNGO", "S1_FUNGO_ATT", "S1_ENS_PRIOR")}
    best1 = min(s1s, key=lambda k: s1s[k].mean())
    ideal = se("B", "S2_IPOTESI", "VERO")
    chiude = (bb.mean() - s2b.mean()) / max(1e-9, bb.mean() - ideal.mean())
    ok = wil(s2b, bb) < 0.01 and wil(s2b, s1s[best1]) < 0.01 and chiude >= 0.3
    L.append(f"- B1 S2_ICA {s2b.mean():.3f} vs BASE {bb.mean():.3f} (p={wil(s2b, bb):.2g}), miglior S1 {best1} {s1s[best1].mean():.3f} (p={wil(s2b, s1s[best1]):.2g}); ideale VERO {ideal.mean():.3f}; divario chiuso {100*chiude:.0f}% -> {'PASSA' if ok else 'NON PASSA'}")
    okc = True
    for sc in ("A", "B"):
        cv = se(sc, "COVIS")
        singoli = {k: se(sc, k).mean() for k, ing in apps if ing == "DINO" and k not in ("COVIS",)}
        bk = min(singoli, key=singoli.get)
        okc &= cv.mean() <= singoli[bk] + 0.01
        pw = np.mean([r["peso_s1"] for r in R if r["sc"] == sc and r["app"] == "COVIS" and r["ing"] == "DINO" and r["N"] == NP])
        L.append(f"- C1 scenario {sc}: COVIS {cv.mean():.3f} vs miglior singolo {bk} {singoli[bk]:.3f}; peso medio dato a S1 {pw:.2f}")
    L.append(f"- C1 -> {'PASSA' if okc else 'NON PASSA'}")
    open(fout, "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "--analizza":
        analizza(sys.argv[2], sys.argv[3])
    else:
        main()
