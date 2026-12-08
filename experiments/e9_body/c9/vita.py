# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# E9 round C9: one life, days and nights in a single program
# C9: vita di brAIn, giorni e notti in un solo programma. Write-up: docs/experiments/E9_body.md (round C9)
# Uso: python vita.py <braccio: ILLIMITATO|IMPORTANZA|CASO> <seme> <cartella> ; DINO_NPZ=... nell'ambiente
import sys, os, json, time, pickle, sqlite3, copy
import numpy as np, gymnasium as gym
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import c1
from c1 import Percezione, Sarsa, EC, passo, chiave, feat_dino_dir, AZ, GAMMA, MONDI

GIORNI, PASSI_GIORNO, BUDGET = 10, 5000, 200


class Cervello:
    def __init__(self, seme):
        self.rng = np.random.default_rng(seme)
        self.fungo = Sarsa(Percezione("dino", seme), self.rng)
        self.ippo = EC(np.random.default_rng(seme + 555), feat_dino_dir)
        self.sepolti = {}   # chiave -> (azione migliore, valore): ricordo compresso, riesumabile
        self.visite = {}
        self.riesumati = 0
        self.t = 0

    def ricorda(self, o):
        h = self.ippo.key(o)
        if h not in self.ippo.Q and h in self.sepolti:  # riesumazione
            a, v = self.sepolti.pop(h)
            q = np.full(AZ, np.nan); q[a] = v
            self.ippo.Q[h] = q; self.ippo.X.append(self.ippo.feat(o)); self.ippo.keys.append(h); self.ippo.dirty = True
            self.riesumati += 1
        return self.ippo.Q.get(h)

    def scegli(self, o, idx, eps):
        if self.rng.random() >= eps:
            q = self.ricorda(o)
            if q is not None and np.nanmax(np.nan_to_num(q, nan=-9)) > 0:
                v = np.nan_to_num(q, nan=-9)
                return int(self.rng.choice(np.flatnonzero(v >= v.max() - 1e-9))), "ippo"
        return self.fungo.scegli(idx, eps), "fungo"

    def seppellisci(self, modo):
        ks = list(self.ippo.Q.keys())
        if modo == "ILLIMITATO" or len(ks) <= BUDGET:
            return 0
        if modo == "IMPORTANZA":
            imp = np.array([np.nanmax(np.abs(np.nan_to_num(self.ippo.Q[k], nan=0))) + 0.1 * np.log1p(self.visite.get(k, 0))
                            for k in ks])
            via = [ks[i] for i in np.argsort(imp)[:len(ks) - BUDGET]]
        else:
            via = [ks[i] for i in self.rng.permutation(len(ks))[:len(ks) - BUDGET]]
        via = set(via)
        for k in via:
            q = np.nan_to_num(self.ippo.Q.pop(k), nan=-9)
            self.sepolti[k] = (int(q.argmax()), float(q.max()))
        tieni = [i for i, k in enumerate(self.ippo.keys) if k not in via]
        self.ippo.keys = [self.ippo.keys[i] for i in tieni]; self.ippo.X = [self.ippo.X[i] for i in tieni]
        self.ippo.dirty = True
        return len(via)

    def salva(self, path):
        st = dict(w=self.fungo.w, Q=self.ippo.Q, X=self.ippo.X, keys=self.ippo.keys, sep=self.sepolti, vis=self.visite,
                  ries=self.riesumati, t=self.t, rng=self.rng.bit_generator.state, rng2=self.ippo.rng.bit_generator.state)
        with open(path, "wb") as f:
            pickle.dump(st, f)

    @staticmethod
    def carica(path, seme):
        c = Cervello(seme)
        st = pickle.load(open(path, "rb"))
        c.fungo.w = st["w"]; c.ippo.Q = st["Q"]; c.ippo.X = st["X"]; c.ippo.keys = st["keys"]; c.ippo.dirty = True
        c.sepolti, c.visite, c.riesumati, c.t = st["sep"], st["vis"], st["ries"], st["t"]
        c.rng.bit_generator.state = st["rng"]; c.ippo.rng.bit_generator.state = st["rng2"]
        return c


def diario(path):
    db = sqlite3.connect(path)
    db.execute("create table if not exists eventi (giorno, episodio, passo, mondo, azione, chi, ricompensa, dolore)")
    db.execute("create table if not exists episodi (giorno, episodio, mondo, esito, ritorno, sorpresa, importanza)")
    db.execute("create table if not exists sensazioni (giorno, episodio, passo, valenza, chiave_vista)")
    db.execute("create table if not exists risvegli (giorno, mondo, successo, lava, test_dopo_riavvio)")
    return db


def test(c, mondo, seme, giorno):
    env = gym.make(MONDI[mondo]); rng_state = c.rng.bit_generator.state
    succ = lava = 0
    for i in range(50):
        o, _ = env.reset(seed=20_000_000 + 1000 * seme + 100 * giorno + i)
        idx = c.fungo.p(o)
        for _ in range(400):
            a, _ = c.scegli(o, idx, 0.0)
            o, r, term, tronc, dol = passo(env, a); idx = c.fungo.p(o)
            if term or tronc:
                succ += int(term and r > 0); lava += int(dol); break
    c.rng.bit_generator.state = rng_state  # il test non cambia il caso del giorno dopo
    return succ / 50, lava / 50


def vivi(braccio, seme, out):
    os.makedirs(out, exist_ok=True)
    c1.carica_dino(os.environ["DINO_NPZ"])
    db = diario(os.path.join(out, f"diario_{braccio}_{seme}.db"))
    stato = os.path.join(out, f"cervello_{braccio}_{seme}.pkl")
    c = Cervello(seme)
    ris, tnotte, ep = [], [], 0
    for g in range(1, GIORNI + 1):
        mondo = "E2" if g % 2 else "E1"
        env = gym.make(MONDI[mondo])
        fine_giorno = c.t + PASSI_GIORNO
        eps = lambda: max(0.05, 1 - c.t / (0.4 * GIORNI * PASSI_GIORNO) * 0.95)
        while c.t < fine_giorno:
            o, _ = env.reset(seed=int(c.rng.integers(1 << 30)))
            c.fungo.inizio(); idx = c.fungo.p(o); a, chi = c.scegli(o, idx, eps())
            traccia, sorpresa, k, G = [], 0.0, 0, 0.0
            while True:
                o2, r, term, tronc, dol = passo(env, a)
                idx2 = c.fungo.p(o2); a2, chi2 = c.scegli(o2, idx2, eps())
                rq = 0.0 if dol else r
                d = rq + (0 if term else GAMMA * c.fungo.q(idx2)[a2]) - c.fungo.q(idx)[a]
                sorpresa += abs(d)
                c.fungo.impara(idx, a, rq, idx2, a2, term, False, ep, k)
                traccia.append((o, a, r)); h = c.ippo.key(o); c.visite[h] = c.visite.get(h, 0) + 1
                db.execute("insert into eventi values (?,?,?,?,?,?,?,?)", (g, ep, k, mondo, a, chi, float(r), int(dol)))
                if dol or r > 0:
                    db.execute("insert into sensazioni values (?,?,?,?,?)", (g, ep, k, -1.0 if dol else float(r), h[:16].hex()))
                G += r
                o, idx, a, chi = o2, idx2, a2, chi2; c.t += 1; k += 1
                if term or tronc:
                    esito = 1 if (term and r > 0) else (-1 if dol else 0)
                    db.execute("insert into episodi values (?,?,?,?,?,?,?)",
                               (g, ep, mondo, esito, G, sorpresa, abs(esito) + int(dol) + sorpresa / max(1, k)))
                    break
            c.ippo.fine_episodio(traccia); ep += 1
        # NOTTE
        t0 = time.time()
        sepolti = c.seppellisci(braccio)
        # il test lavora su una copia: richiamare ricordi al test non cambia il cervello
        prima = {m: test(copy.deepcopy(c), m, seme, g) for m in ("E1", "E2")}
        c.salva(stato); db.commit()
        c = Cervello.carica(stato, seme)  # riavvio da disco
        dopo = {m: test(copy.deepcopy(c), m, seme, g) for m in ("E1", "E2")}
        tnotte.append(time.time() - t0)
        for m in ("E1", "E2"):
            db.execute("insert into risvegli values (?,?,?,?,?)", (g, m, dopo[m][0], dopo[m][1], int(prima[m] == dopo[m])))
        db.commit()
        ris.append(dict(giorno=g, E1=dopo["E1"][0], E2=dopo["E2"][0], lavaE2=dopo["E2"][1], fedele=prima == dopo,
                        attivi=len(c.ippo.Q), sepolti=len(c.sepolti), riesumati=c.riesumati, sepolti_stanotte=sepolti))
    db.close()
    byte = os.path.getsize(os.path.join(out, f"diario_{braccio}_{seme}.db")) + os.path.getsize(stato)
    return dict(braccio=braccio, seme=seme, giorni=ris, episodi=ep, byte=byte, byte_ep=byte / ep,
                notte_s=float(np.mean(tnotte)))


if __name__ == "__main__":
    print(json.dumps(vivi(sys.argv[1], int(sys.argv[2]), sys.argv[3])))
