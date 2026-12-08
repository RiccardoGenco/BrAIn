# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# B6 v3, bracci comuni (BASE, S, ORACOLO + cultura base), lanciati a parte dopo il seme 1 (5/12).
# Stesse funzioni e stessi prompt di prova_b6.py; scrive in ris/b6.jsonl.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prova_b6 as P
from comune import *


def main():
    out = os.path.join(P.QUI, "ris", "b6.jsonl")
    c = carica(); U = P.Utente2(seme=0)
    test = prompts(T_TEST, seme=500)
    g1 = prompts(T_TRAIN[:P.PROMPT_GIORNO], seme=1000)
    scrivi(out, dict(fase="cultura", braccio="BASE", cultura=P.cultura(c)))
    punti_s = [sum(U.vero(p, genera(c, p, sistema=IDENT + "\n" + s)[0][0]) for p in g1[:8]) for s in P.STILI_S]
    S = P.STILI_S[max(range(len(P.STILI_S)), key=lambda i: punti_s[i])]
    scrivi(out, dict(fase="scelta_S", punti=punti_s, scelto=S))
    for lungo in (False, True):
        P.valuta(c, U, test, IDENT, lungo, "BASE", out)
        P.valuta(c, U, test, IDENT + "\n" + S, lungo, "S", out)
        P.valuta(c, U, test, IDENT + "\n" + U.regola(), lungo, "ORACOLO", out)
    P.log("FINE comuni")


if __name__ == "__main__":
    main()
