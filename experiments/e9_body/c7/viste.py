# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# E9 rounds C7-C8: egocentric views rendered as images
# C7: enumera tutte le viste egocentriche di E1/E2 e le salva come immagini (56x56) + chiave simbolica.
import sys, numpy as np, gymnasium as gym, minigrid  # noqa
sys.path.insert(0, "..")  # c1.py is in the parent folder
from c1 import MONDI, chiave
K, IM = [], []
visti = set()
for m in ["E1", "E2"]:
    env = gym.make(MONDI[m]); u = env.unwrapped
    griglie = set()
    for s in range(3000):
        env.reset(seed=s)
        g = u.grid.encode().tobytes()
        if g in griglie:
            continue
        griglie.add(g)
        for x in range(u.width):
            for y in range(u.height):
                c = u.grid.get(x, y)
                if c is not None and c.type in ("wall", "lava", "goal"):
                    continue
                for d in range(4):
                    u.agent_pos, u.agent_dir = (x, y), d
                    o = u.gen_obs()
                    k = chiave(o)
                    if k in visti:
                        continue
                    visti.add(k)
                    K.append(np.frombuffer(k, np.uint8)); IM.append(u.get_frame(highlight=False, tile_size=8, agent_pov=True))
    print(m, "griglie", len(griglie), "viste totali", len(K))
np.savez_compressed("viste.npz", chiavi=np.stack(K), img=np.stack(IM).astype(np.uint8))
print(np.stack(IM).shape)
