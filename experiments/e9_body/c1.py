# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# E9 "the mushroom body learns to act" - write-up: docs/experiments/E9_body.md
# Uso: python c1.py [passi] [semi] [cartella_uscita]
import sys, os, json, time, sqlite3, warnings
import numpy as np
import gymnasium as gym
import minigrid  # noqa: F401
from multiprocessing import Pool

warnings.filterwarnings("ignore")
AZ = 3  # sinistra, destra, avanti
GAMMA, LAMBDA = 0.99, 0.9
K, ATT = 2000, 0.05
BETA = 1.0          # peso della paura nella scelta
ETA_EST = 0.01      # estinzione lenta della paura
MONDI = {"E1": "MiniGrid-Empty-8x8-v0", "E2": "MiniGrid-LavaGapS7-v0"}
AGENTI = ["CASO", "TAB", "LIN", "EC", "FUNGO", "FUNGO_SEDE", "FUNGO_SEDE_PURA", "FUNGO_NODOL", "FUNGO_SEDE_RW", "FUNGO_SEDE_2T", "FUNGO_SEDE_2T_TOCCO"]
if os.environ.get("AGENTI"):
    AGENTI = os.environ["AGENTI"].split(",")
if os.environ.get("MONDI"):
    MONDI = {k: MONDI[k] for k in os.environ["MONDI"].split(",")}


def feat_onehot(o):
    img = o["image"]
    v = np.zeros(7 * 7 * 20 + 4, dtype=np.float32)
    base = np.arange(49) * 20
    f = img.reshape(-1, 3)
    v[base + f[:, 0]] = 1
    v[base + 11 + f[:, 1]] = 1
    v[base + 17 + np.minimum(f[:, 2], 2)] = 1
    v[980 + o["direction"]] = 1
    return v


def chiave(o):
    return o["image"].tobytes() + bytes([o["direction"]])


class Percezione:
    """onehot -> indici attivi; per il fungo proiezione casuale + top-k (cellule di Kenyon)."""
    def __init__(self, tipo, seme, tocco=False):
        self.tipo, self.cache, self.tocco = tipo, {}, tocco
        if tipo == "fungo":
            r = np.random.default_rng(777 + seme)
            self.P = r.normal(0, 1, (984, K)).astype(np.float32)
            self.k = int(K * ATT)
            self.n = K
        else:
            self.n = 984

    def __call__(self, o):
        h = chiave(o)
        c = self.cache.get(h)
        if c is None:
            x = feat_onehot(o)
            if self.tipo == "fungo":
                z = x @ self.P
                c = np.argpartition(z, -self.k)[-self.k:]
            else:
                c = np.flatnonzero(x)
            if self.tocco:
                c = (c, np.flatnonzero(x[(3 * 7 + 5) * 20:(3 * 7 + 5) * 20 + 20]) + (3 * 7 + 5) * 20)
            self.cache[h] = c
        return c


class Sarsa:
    def __init__(self, perc, rng, sede=False, db=None, modo="LENTA"):
        self.p, self.rng, self.modo = perc, rng, modo
        self.w = np.zeros((AZ, perc.n), dtype=np.float32)
        self.e = np.zeros_like(self.w)
        self.sede = sede
        self.F = np.zeros((AZ, perc.n), dtype=np.float32) if sede else None
        self.S = np.zeros((AZ, perc.n), dtype=np.float32) if sede else None  # traccia di sicurezza (C2, modo 2T)
        self.db = db

    def q(self, idx):
        if isinstance(idx, tuple):
            idx = idx[0]
        return self.w[:, idx].sum(1)

    def paura(self, idx):
        if isinstance(idx, tuple):
            idx = idx[1]
        return np.clip(self.F[:, idx].mean(1) - self.S[:, idx].mean(1), 0, 1)

    def scegli(self, idx, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(AZ))
        s = self.q(idx)
        if self.sede:
            s = s - BETA * self.paura(idx)
        return int(self.rng.choice(np.flatnonzero(s >= s.max() - 1e-9)))

    def inizio(self):
        self.e[:] = 0

    def impara(self, idx, a, r, idx2, a2, fine, dolore, ep, t):
        if isinstance(idx, tuple):
            self.paura_c2(idx[1], a, dolore, ep, t)
            idx, idx2 = idx[0], idx2[0]
            sede, self.sede = self.sede, False
            self._impara(idx, a, r, idx2, a2, fine, dolore, ep, t)
            self.sede = sede
            return
        self._impara(idx, a, r, idx2, a2, fine, dolore, ep, t)

    def _impara(self, idx, a, r, idx2, a2, fine, dolore, ep, t):
        alpha = 0.5 / len(idx)
        qn = 0.0 if fine else self.q(idx2)[a2]
        d = r + GAMMA * qn - self.q(idx)[a]
        self.e *= GAMMA * LAMBDA
        self.e[a, idx] = 1.0
        self.w += alpha * d * self.e
        if self.sede and self.modo != "LENTA":
            self.paura_c2(idx, a, dolore, ep, t)
        elif self.sede:
            f = self.F[a, idx].mean()
            if dolore:
                self.F[a, idx] += (1.0 - f)  # un contatto basta (amigdala)
                if self.db is not None:
                    self.db.execute("insert into sensazioni values (?,?,?,?,?,?)",
                                    (ep, t, a, -1.0, float(1.0 - f), json.dumps(idx[:20].tolist())))
            else:
                self.F[a, idx] += ETA_EST * (0.0 - f)


    def paura_c2(self, idx, a, dolore, ep, t):
        """C2: RW = una traccia a errore di predizione; 2T = paura + sicurezza separate."""
        p = self.F[a, idx].mean() - self.S[a, idx].mean()
        if dolore:
            self.F[a, idx] += (1.0 - p)
            if self.modo == "2T":
                self.S[a, idx] *= 0.5
            if self.db is not None:
                self.db.execute("insert into sensazioni values (?,?,?,?,?,?)",
                                (ep, t, a, -1.0, float(1.0 - p), json.dumps(idx[:20].tolist())))
        else:
            eta = 0.5 if p > 0.05 else ETA_EST
            if self.modo == "RW":
                self.F[a, idx] += eta * (0.0 - p)
            elif p > 0:
                self.S[a, idx] += eta * p


class Tab:
    def __init__(self, rng):
        self.Q, self.rng = {}, rng

    def qv(self, o):
        return self.Q.setdefault(chiave(o), np.zeros(AZ))

    def scegli(self, o, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(AZ))
        s = self.qv(o)
        return int(self.rng.choice(np.flatnonzero(s >= s.max() - 1e-9)))

    def impara(self, o, a, r, o2, fine):
        q = self.qv(o)
        q[a] += 0.5 * (r + (0 if fine else GAMMA * self.qv(o2).max()) - q[a])


class EC:
    """Episodic control: miglior ritorno visto per stato-azione, kNN (k=5) per stati nuovi."""
    def __init__(self, rng):
        self.Q, self.X, self.keys, self.rng = {}, [], [], rng
        self.dirty, self.M = True, None

    def stima(self, o):
        h = chiave(o)
        if h in self.Q:
            v = self.Q[h].copy()
        else:
            v = np.full(AZ, np.nan)
        if np.isnan(v).any() and self.keys:
            if self.dirty:
                self.M = np.stack(self.X); self.V = np.stack([self.Q[k] for k in self.keys]); self.dirty = False
            sim = self.M @ feat_onehot(o)
            for a in np.flatnonzero(np.isnan(v)):
                ok = np.flatnonzero(~np.isnan(self.V[:, a]))
                if len(ok):
                    nn = ok[np.argsort(-sim[ok])[:5]]
                    v[a] = self.V[nn, a].mean()
        return np.nan_to_num(v, nan=0.0)

    def scegli(self, o, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(AZ))
        s = self.stima(o)
        return int(self.rng.choice(np.flatnonzero(s >= s.max() - 1e-9)))

    def fine_episodio(self, traccia):
        G = 0.0
        for o, a, r in reversed(traccia):
            G = r + GAMMA * G
            h = chiave(o)
            if h not in self.Q:
                self.Q[h] = np.full(AZ, np.nan); self.X.append(feat_onehot(o)); self.keys.append(h)
            cur = self.Q[h][a]
            self.Q[h][a] = G if np.isnan(cur) else max(cur, G)
        self.dirty = True


def passo(env, a):
    o, r, term, tronc, _ = env.step(a)
    dolore = False
    if term and r == 0:  # morte in lava
        r, dolore = -1.0, True
    return o, r, term, tronc, dolore


def run(args):
    mondo, agente, seme, passi, out = args
    t0 = time.time()
    rng = np.random.default_rng(seme)
    env = gym.make(MONDI[mondo])
    db = None
    if agente.startswith("FUNGO_SEDE"):
        db = sqlite3.connect(os.path.join(out, f"sede_{agente}_{mondo}_{seme}.db"))
        db.execute("create table if not exists sensazioni (episodio, passo, azione, valenza, sorpresa, codice)")
    if agente == "LIN" or agente.startswith("FUNGO"):
        ag = Sarsa(Percezione("fungo" if "FUNGO" in agente else "lin", seme, tocco=agente.endswith("TOCCO")), rng, sede=agente.startswith("FUNGO_SEDE"), db=db,
                   modo={"FUNGO_SEDE_RW": "RW", "FUNGO_SEDE_2T": "2T", "FUNGO_SEDE_2T_TOCCO": "2T"}.get(agente, "LENTA"))
    elif agente == "TAB":
        ag = Tab(rng)
    elif agente == "EC":
        ag = EC(rng)
    else:
        ag = None
    eps_fn = lambda t: max(0.05, 1 - t / (0.4 * passi) * 0.95)
    t, ep = 0, 0
    tini = []
    esiti = []  # per episodio: 1 successo, -1 lava, 0 tempo scaduto
    primo50 = None
    while t < passi:
        o, _ = env.reset(seed=int(rng.integers(1 << 30)))
        traccia = []
        if isinstance(ag, Sarsa):
            ag.inizio(); idx = ag.p(o); a = ag.scegli(idx, eps_fn(t))
        k = 0
        while True:
            if ag is None:
                a = int(rng.integers(AZ))
            elif not isinstance(ag, Sarsa):
                a = ag.scegli(o, eps_fn(t))
            o2, r, term, tronc, dol = passo(env, a)
            fine = term or tronc
            if isinstance(ag, Sarsa):
                idx2 = ag.p(o2); a2 = ag.scegli(idx2, eps_fn(t))
                rq = 0.0 if (dol and (agente.startswith("FUNGO_SEDE_") or agente == "FUNGO_NODOL")) else r
                ag.impara(idx, a, rq, idx2, a2, term, dol and agente != "FUNGO_NODOL", ep, k)
                idx, a = idx2, a2
            elif isinstance(ag, Tab):
                ag.impara(o, a, r, o2, term)
            elif isinstance(ag, EC):
                traccia.append((o, a, r))
            o = o2; t += 1; k += 1
            if fine:
                esiti.append(1 if (term and r > 0) else (-1 if dol else 0)); tini.append(t)
                break
        if isinstance(ag, EC):
            ag.fine_episodio(traccia)
        ep += 1
        if primo50 is None and len(esiti) >= 20 and np.mean(np.array(esiti[-20:]) == 1) >= 0.5:
            primo50 = t
    if db is not None:
        db.commit(); db.close()
    # valutazione greedy, semi nuovi
    succ, lava = 0, 0
    for i in range(100):
        o, _ = env.reset(seed=10_000_000 + 1000 * seme + i)
        if isinstance(ag, Sarsa):
            idx = ag.p(o)
        while True:
            if ag is None:
                a = int(rng.integers(AZ))
            elif isinstance(ag, Sarsa):
                a = ag.scegli(idx, 0.0)
            else:
                a = ag.scegli(o, 0.0)
            o, r, term, tronc, dol = passo(env, a)
            if isinstance(ag, Sarsa):
                idx = ag.p(o)
            if term or tronc:
                succ += int(term and r > 0); lava += int(dol)
                break
    e = np.array(esiti)
    morti = np.flatnonzero(e == -1)
    dopo3 = float(np.mean(e[morti[2] + 1: morti[2] + 51] == -1)) if len(morti) >= 3 and morti[2] + 51 <= len(e) else None
    tardi = e[np.array(tini) > 0.4 * passi]
    lava_tardi = float(np.mean(tardi == -1)) if len(tardi) else None
    return dict(lava_tardi=lava_tardi, mondo=mondo, agente=agente, seme=seme, succ=succ / 100, lava_eval=lava / 100, episodi=ep,
                primo50=primo50, lava_dopo3=dopo3, morti_tot=int(len(morti)), sec=round(time.time() - t0, 1))


if __name__ == "__main__":
    passi = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
    semi = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    out = sys.argv[3] if len(sys.argv) > 3 else "ris"
    os.makedirs(out, exist_ok=True)
    lavori = [(m, a, s, passi, out) for s in range(semi) for m in MONDI for a in AGENTI]
    with Pool(os.cpu_count()) as p, open(os.path.join(out, "grezzi.jsonl"), "w") as f:
        for r in p.imap_unordered(run, lavori):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r, flush=True)
