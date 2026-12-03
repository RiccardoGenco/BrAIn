# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Log di avanzamento per gli esperimenti brAIn.

Ogni run scrive un file in experiments/logs/<nome>_<data-ora>.log con righe del tipo
  2026-11-26 03:41:12 | E3 | sonno | passo 20/60 | loss 0.412 | ETA run ~14 min
Il file e' scritto riga per riga (flush immediato), quindi si puo' aprire in qualsiasi momento.
"""
import time
from datetime import datetime
from pathlib import Path

LOG_DIR = Path(__file__).parent / "logs"

class RunLog:
    def __init__(self, name, total_units=None):
        LOG_DIR.mkdir(exist_ok=True)
        self.path = LOG_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log"
        self.t0 = time.time()
        self.total = total_units   # es. numero di episodi, per stimare l'ETA
        self.done = 0
        self.f = open(self.path, "a", encoding="utf-8", buffering=1)
        self.log("run", f"avvio, file di log: {self.path.name}")

    def eta(self):
        if not self.total or not self.done:
            return ""
        per = (time.time() - self.t0) / self.done
        return f"ETA run ~{per * (self.total - self.done) / 60:.0f} min"

    def unit_done(self):
        self.done += 1

    def log(self, *parts, console=True):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | " + " | ".join(str(p) for p in parts if p != "")
        self.f.write(line + "\n")
        if console:
            print(line, flush=True)

    def close(self):
        self.log("run", f"fine, durata {(time.time() - self.t0) / 60:.1f} min")
        self.f.close()
