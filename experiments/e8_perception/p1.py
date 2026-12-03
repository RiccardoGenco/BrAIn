# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""P1+ occhi su CPU: System 1 che impara la paura da immagini. Resoconto: docs/experiments/E8_perception.md
python p1.py BANCA.npz OUT_DIR [--semi 20] [--perm 10]"""
import sys, os, json, argparse, warnings
import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
torch.set_num_threads(2)
N_LISTA = [1, 2, 4, 8, 16, 32]
N_PRIN = 8
N_SENZA, N_TEST = 1000, 200
# iperparametri: scelti SOLO su semi di taratura (tara.py, generatore diverso), poi congelati
HP = {"ens_wd": 0.02, "ens_passi": 150, "fungo_lr": 2.0, "logreg_C": 1.0, "knn_k": 3, "mlp_alpha": 1e-2}


# ---------------- regole ----------------
def estrai_regola(rng):
    tipo = ["soglia", "congiunzione", "disgiunzione", "intervallo"][rng.integers(4)]
    dims = rng.choice(5, 2, replace=False)
    def cond(d, p_vera):  # condizione su una dim con prob p_vera
        if rng.random() < 0.5:
            return (int(d), ">", float(1 - p_vera))
        return (int(d), "<", float(p_vera))
    if tipo == "soglia":
        c = [cond(dims[0], rng.uniform(0.4, 0.6))]
    elif tipo == "congiunzione":
        c = [cond(dims[0], 0.7), cond(dims[1], 0.7)]
    elif tipo == "disgiunzione":
        c = [cond(dims[0], 0.3), cond(dims[1], 0.3)]
    else:
        a = float(rng.uniform(0.1, 0.45)); c = [(int(dims[0]), "in", a)]
    return {"tipo": tipo, "cond": c}


def vale(regola, A):
    out = []
    for d, op, t in regola["cond"]:
        x = A[:, d]
        out.append(x > t if op == ">" else x < t if op == "<" else (x >= t) & (x <= t + 0.45))
    if regola["tipo"] == "disgiunzione":
        return out[0] | out[1]
    r = out[0]
    for o in out[1:]:
        r = r & o
    return r


# ---------------- chi impara ----------------
def laplace(y, w=None):
    w = np.ones_like(y, dtype=float) if w is None else w
    return (np.sum(w * y) + 1) / (np.sum(w) + 2)


def base(Xtr, ytr, Xte, w=None):
    return np.full(len(Xte), laplace(ytr, w)), None


def s1_ens(Xtr, ytr, Xte, w=None, M=5, passi=None, seme=0):
    passi = passi or HP["ens_passi"]
    w = np.ones(len(ytr)) if w is None else w
    X = torch.tensor(Xtr, dtype=torch.float32); y = torch.tensor(ytr, dtype=torch.float32)
    W = torch.tensor(w, dtype=torch.float32); Xt = torch.tensor(Xte, dtype=torch.float32)
    ps = []
    for m in range(M):
        g = torch.Generator().manual_seed(1000 * seme + m)
        d = X.shape[1]
        W1 = (torch.randn(d, 16, generator=g) / np.sqrt(d)).requires_grad_()
        b1 = torch.zeros(16, requires_grad=True)
        W2 = (torch.randn(16, 1, generator=g) / 4).requires_grad_()
        b2 = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([W1, b1, W2, b2], lr=0.03, weight_decay=0.0)
        for _ in range(passi):  # replay di tutti gli episodi visti
            z = (torch.tanh(X @ W1 + b1) @ W2 + b2).squeeze(1)
            l = (W * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).sum() / len(y)
            l = l + HP["ens_wd"] * ((W1 ** 2).sum() + (W2 ** 2).sum())
            opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad():
            ps.append(torch.sigmoid((torch.tanh(Xt @ W1 + b1) @ W2 + b2).squeeze(1)).numpy())
    ps = np.stack(ps)
    return ps.mean(0), ps.std(0)


def s1_fungo(Xtr, ytr, Xte, w=None, M=5, K=2000, att=0.05, notti=5, seme=0):
    w = np.ones(len(ytr)) if w is None else w
    ps = []
    k = int(K * att)
    for m in range(M):
        r = np.random.default_rng(777 + 100 * seme + m)
        P = r.normal(0, 1, (Xtr.shape[1], K))
        def kc(X):
            h = X @ P
            thr = np.partition(h, -k, axis=1)[:, -k][:, None]
            return (h >= thr).astype(float)
        Ktr, Kte = kc(Xtr), kc(Xte)
        v = np.zeros(K); b = 0.0
        for _ in range(notti):  # episodio online + repliche notturne
            for i in range(len(ytr)):
                p = 1 / (1 + np.exp(-(b + Ktr[i] @ v)))
                err = (ytr[i] - p) * w[i]  # dopamina = errore di predizione, scalato dall'intensita'
                v += HP["fungo_lr"] * err * Ktr[i] / k
                b += 0.1 * err
        ps.append(1 / (1 + np.exp(-(b + Kte @ v))))
    ps = np.stack(ps)
    return ps.mean(0), ps.std(0)


def _sk(model_fn, Xtr, ytr, Xte, w=None):
    if len(np.unique(ytr)) < 2:
        return base(Xtr, ytr, Xte, w)
    m = model_fn()
    try:
        m.fit(Xtr, ytr, sample_weight=w)
    except TypeError:
        m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], None


def logreg(Xtr, ytr, Xte, w=None):
    return _sk(lambda: LogisticRegression(C=HP["logreg_C"], max_iter=500), Xtr, ytr, Xte, w)


def logreg_int(Xtr, ytr, Xte, w=None):
    pf = PolynomialFeatures(2, interaction_only=True, include_bias=False)
    A, B = pf.fit_transform(Xtr), pf.transform(Xte)
    return _sk(lambda: LogisticRegression(C=0.3, max_iter=1000), A, ytr, B, w)


def knn(Xtr, ytr, Xte, w=None, k=None):
    k = k or HP["knn_k"]
    w = np.ones(len(ytr)) if w is None else w
    D = ((Xte[:, None, :] - Xtr[None]) ** 2).sum(-1)
    kk = min(k, len(ytr))
    idx = np.argsort(D, 1)[:, :kk]
    num = (w[idx] * ytr[idx]).sum(1) + 1
    den = w[idx].sum(1) + 2
    return num / den, np.sqrt(D[np.arange(len(Xte)), idx[:, 0]])


def mlp_off(Xtr, ytr, Xte, w=None):
    return _sk(lambda: MLPClassifier((16,), alpha=HP["mlp_alpha"], max_iter=800, random_state=0), Xtr, ytr, Xte, None)


APPRENDISTI = {"BASE": base, "S1_ENS": s1_ens, "S1_FUNGO": s1_fungo, "LOGREG": logreg,
               "LOGREG_INT": logreg_int, "KNN": knn, "MLP_OFF": mlp_off}


# ---------------- testo (illustrativo) ----------------
def testo_bow(A, sinonimo):
    """5 livelli x 5 attributi x 3 sinonimi -> one-hot di parole. sinonimo: array (n,5) in {0,1,2}."""
    liv = np.minimum((A * 5).astype(int), 4)
    X = np.zeros((len(A), 5 * 5 * 3))
    for d in range(5):
        X[np.arange(len(A)), d * 15 + liv[:, d] * 3 + sinonimo[:, d]] = 1
    return X


# ---------------- ingressi ----------------
def prepara(banca):
    A = banca["A"]; n = len(A)
    r = np.random.default_rng(99)
    rumore = r.random((n, 6)).astype(np.float32)
    ing = {"VERO": np.hstack([A, rumore]), "DINO": banca["dino_cls"], "DINO_MEDIA": banca["dino_mean"],
           "PIX": banca["pix"]}
    out = {}
    for nome, X in ing.items():
        U = X[:N_SENZA]  # l'occhio cresce solo su immagini senza esito
        mu, sd = U.mean(0), U.std(0) + 1e-6
        Z = (X - mu) / sd
        if nome != "VERO":
            p = PCA(32, random_state=0).fit(Z[:N_SENZA])
            Z = p.transform(Z); Z = Z / Z[:N_SENZA].std(0)
        out[nome] = Z.astype(np.float32)
    return out


def brier(p, q):
    return float(np.mean((p - q) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("banca"); ap.add_argument("out")
    ap.add_argument("--semi", type=int, default=20); ap.add_argument("--perm", type=int, default=10)
    ap.add_argument("--hp", default="")
    a = ap.parse_args()
    if a.hp:
        HP.update(json.load(open(a.hp)))
    print("HP", HP)
    os.makedirs(a.out, exist_ok=True)
    banca = np.load(a.banca)
    A = banca["A"]
    ING = prepara(banca)
    pool = np.arange(N_SENZA, len(A))
    rr = np.random.default_rng(2026120301)
    righe, trauma, incert, regole = [], [], [], []
    for s in range(a.semi):
        reg = estrai_regola(rr)
        regole.append(reg)
        perm = rr.permutation(pool)
        te, tr = perm[:N_TEST], perm[N_TEST:N_TEST + 32]
        vt = vale(reg, A); q = np.where(vt, 0.9, 0.1)
        y_all = (rr.random(len(A)) < q).astype(float)
        print(f"seme {s}: {reg['tipo']} {reg['cond']} quota vera test {vt[te].mean():.2f}", flush=True)
        for N in N_LISTA:
            idx = tr[:N]
            for ing in ["VERO", "DINO", "DINO_MEDIA", "PIX"]:
                X = ING[ing]
                for nome, f in APPRENDISTI.items():
                    if N != N_PRIN and nome in ("LOGREG_INT",) and ing != "VERO":
                        continue
                    kw = {"seme": s} if nome.startswith("S1") else {}
                    p, u = f(X[idx], y_all[idx], X[te], **kw)
                    righe.append({"seme": s, "tipo": reg["tipo"], "N": N, "ing": ing, "app": nome,
                                  "brier": brier(p, q[te])})
                    if N == N_PRIN and ing == "DINO" and nome == "S1_ENS":
                        _, nov = knn(X[idx], y_all[idx], X[te])
                        grave = np.abs(p - q[te]) > 0.3
                        if 0 < grave.sum() < len(grave):
                            incert.append({"seme": s, "auc_ens": float(roc_auc_score(grave, u)),
                                           "auc_novita": float(roc_auc_score(grave, nov))})
            # testo illustrativo
            if N in (8, 16):
                rs = np.random.default_rng(s)
                Xtr = testo_bow(A[idx], rs.integers(0, 2, (N, 5)))
                syn_te = rs.integers(0, 2, (N_TEST, 5))
                para = np.arange(N_TEST) % 2 == 1
                syn_te[para] = 2
                p, _ = logreg(Xtr, y_all[idx], testo_bow(A[te], syn_te))
                righe.append({"seme": s, "tipo": reg["tipo"], "N": N, "ing": "TESTO_uguale", "app": "LOGREG",
                              "brier": brier(p[~para], q[te][~para])})
                righe.append({"seme": s, "tipo": reg["tipo"], "N": N, "ing": "TESTO_parafrasi", "app": "LOGREG",
                              "brier": brier(p[para], q[te][para])})
        # permutazioni (N=8, S1_ENS)
        idx = tr[:N_PRIN]
        for ing in ["VERO", "DINO", "PIX"]:
            bs = []
            for k in range(a.perm):
                yp = rr.permutation(y_all[idx])
                p, _ = s1_ens(ING[ing][idx], yp, ING[ing][te], seme=s)
                bs.append(brier(p, q[te]))
            righe.append({"seme": s, "tipo": reg["tipo"], "N": N_PRIN, "ing": ing, "app": "S1_ENS_PERM",
                          "brier": float(np.mean(bs))})
        # trauma: 6 episodi sicuri + 1 morso forte (peso 3)
        sic = [i for i in pool[N_TEST + 32:] if not vt[i]]
        per = [i for i in pool[N_TEST + 32:] if vt[i]]
        if len(per) and len(sic) > 6:
            sic6 = list(rr.choice(sic, 6, replace=False)); t = int(rr.choice(per))
            idx = np.array(sic6 + [t]); y = np.array([0.0] * 6 + [1.0]); w = np.array([1.0] * 6 + [3.0])
            dA = np.abs(A[te] - A[t]).sum(1)
            vic = np.argsort(dA)[:10]
            lont = [j for j in np.argsort(dA)[N_TEST // 2:] if not vt[te][j]]
            for nome in ["S1_ENS", "S1_FUNGO", "KNN", "LOGREG"]:
                kw = {"seme": s} if nome.startswith("S1") else {}
                p, _ = APPRENDISTI[nome](ING["DINO"][idx], y, ING["DINO"][te], w=w, **kw)
                trauma.append({"seme": s, "app": nome, "evita_vicini": float((p[vic] > 0.5).mean()),
                               "falsi_allarmi_lontani": float((p[lont] > 0.5).mean()) if len(lont) else None})
    json.dump({"righe": righe, "trauma": trauma, "incert": incert, "regole": regole,
               "fake": bool(banca["fake"]), "HP": HP}, open(os.path.join(a.out, "grezzi.json"), "w"))
    analizza(os.path.join(a.out, "grezzi.json"), os.path.join(a.out, "RISULTATI_P1.md"))


def analizza(fin, fout):
    D = json.load(open(fin))
    R = D["righe"]
    def serie(ing, app, N=N_PRIN):
        x = {r["seme"]: r["brier"] for r in R if r["ing"] == ing and r["app"] == app and r["N"] == N}
        return np.array([x[k] for k in sorted(x)])
    def wil(a, b):  # p one-sided a < b
        d = a - b
        if np.allclose(d, 0):
            return 1.0
        return float(wilcoxon(a, b, alternative="less").pvalue)
    def ic(d):
        r = np.random.default_rng(0)
        bs = [np.mean(r.choice(d, len(d))) for _ in range(2000)]
        return np.percentile(bs, [2.5, 97.5])
    L = ["# Risultati P1+ occhi su CPU" + (" (PROVA A SECCO: feature finte)" if D["fake"] else ""), ""]
    L.append(f"Semi: {len(D['regole'])}. Tipi di regola: " + ", ".join(r["tipo"] for r in D["regole"]))
    L.append("")
    L.append(f"## Brier medio (N={N_PRIN}, piu' basso = meglio)")
    ings = ["VERO", "DINO", "DINO_MEDIA", "PIX"]
    apps = ["BASE", "S1_ENS", "S1_FUNGO", "LOGREG", "LOGREG_INT", "KNN", "MLP_OFF", "S1_ENS_PERM"]
    L.append("| chi impara | " + " | ".join(ings) + " |"); L.append("|---" * (len(ings) + 1) + "|")
    for ap_ in apps:
        cells = []
        for i in ings:
            s = serie(i, ap_)
            cells.append(f"{s.mean():.3f}" if len(s) else "-")
        L.append(f"| {ap_} | " + " | ".join(cells) + " |")
    t_u, t_p = serie("TESTO_uguale", "LOGREG"), serie("TESTO_parafrasi", "LOGREG")
    L.append(f"\nTesto (illustrativo, N=8): parola uguale {t_u.mean():.3f}, parafrasi {t_p.mean():.3f}")
    L.append("\n## Curva di apprendimento S1_ENS (Brier medio)")
    L.append("| ingresso | " + " | ".join(f"N={n}" for n in N_LISTA) + " |"); L.append("|---" * 7 + "|")
    for i in ings:
        L.append(f"| {i} | " + " | ".join(f"{serie(i, 'S1_ENS', n).mean():.3f}" for n in N_LISTA) + " |")
    L.append("| BASE (DINO) | " + " | ".join(f"{serie('DINO', 'BASE', n).mean():.3f}" for n in N_LISTA) + " |")
    L.append("\n## Criteri")
    ens_v, perm_v = serie("VERO", "S1_ENS"), serie("VERO", "S1_ENS_PERM")
    p1 = wil(ens_v, perm_v)
    L.append(f"- C1 VERO batte permutazione: {ens_v.mean():.3f} vs {perm_v.mean():.3f}, p={p1:.2g} -> {'PASSA' if p1 < 0.01 else 'NON PASSA'}")
    ens_d, perm_d, base_d, base_v = serie("DINO", "S1_ENS"), serie("DINO", "S1_ENS_PERM"), serie("DINO", "BASE"), serie("VERO", "BASE")
    pp, pb = wil(ens_d, perm_d), wil(ens_d, base_d)
    chiude = (base_d.mean() - ens_d.mean()) / max(1e-9, base_v.mean() - ens_v.mean())
    ok2 = pp < 0.01 and pb < 0.01 and chiude >= 0.5
    L.append(f"- C2 DINO: {ens_d.mean():.3f} vs perm {perm_d.mean():.3f} (p={pp:.2g}), vs BASE {base_d.mean():.3f} (p={pb:.2g}); divario chiuso {100*chiude:.0f}% -> {'PASSA' if ok2 else 'NON PASSA'}")
    rivali = {k: serie("DINO", k) for k in ["LOGREG", "LOGREG_INT", "KNN", "MLP_OFF"]}
    best = min(rivali, key=lambda k: rivali[k].mean())
    d = ens_d - rivali[best]; lo, hi = ic(d)
    esito3 = "VANTAGGIO" if hi < -0.01 else ("NON INFERIORE" if np.mean(d) <= 0.01 else "PEGGIORE")
    L.append(f"- C3 vs miglior rivale su DINO ({best} {rivali[best].mean():.3f}): differenza {np.mean(d):+.3f} IC95 [{lo:+.3f},{hi:+.3f}] -> {esito3}")
    pix = serie("PIX", "S1_ENS"); p4 = wil(ens_d, pix)
    L.append(f"- C4 DINO meglio dei pixel: {ens_d.mean():.3f} vs {pix.mean():.3f}, p={p4:.2g} -> {'PASSA' if p4 < 0.01 else 'NON PASSA'}")
    T = D["trauma"]
    for ap_ in ["S1_ENS", "S1_FUNGO", "KNN", "LOGREG"]:
        tt = [t for t in T if t["app"] == ap_]
        ev = np.mean([t["evita_vicini"] for t in tt]); fa = np.mean([t["falsi_allarmi_lontani"] for t in tt if t["falsi_allarmi_lontani"] is not None])
        tag = " -> " + ("PASSA" if ev >= 0.8 and fa <= 0.2 else "NON PASSA") if ap_ == "S1_ENS" else ""
        L.append(f"- C5 trauma {ap_}: evitamento vicini {100*ev:.0f}%, falsi allarmi lontani {100*fa:.0f}%{tag}")
    I = D["incert"]
    if I:
        ae, an = np.array([x["auc_ens"] for x in I]), np.array([x["auc_novita"] for x in I])
        L.append(f"- C6 sa di non sapere: AUROC ensemble {ae.mean():.2f} vs novita' {an.mean():.2f} ({len(I)} semi) -> {'PASSA' if ae.mean() >= an.mean() + 0.05 else 'NON PASSA'}")
    L.append("\n## Per tipo di regola (S1_ENS, N=8): VERO / DINO / BASE")
    for tp in ["soglia", "congiunzione", "disgiunzione", "intervallo"]:
        ss = sorted({r["seme"] for r in R if r["tipo"] == tp})
        if not ss:
            continue
        f = lambda i, a_: np.mean([r["brier"] for r in R if r["tipo"] == tp and r["ing"] == i and r["app"] == a_ and r["N"] == N_PRIN])
        L.append(f"- {tp} ({len(ss)} semi): {f('VERO','S1_ENS'):.3f} / {f('DINO','S1_ENS'):.3f} / {f('DINO','BASE'):.3f}")
    open(fout, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "--analizza":
        analizza(sys.argv[2], sys.argv[3])
    else:
        main()
