# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Sonno testuale T (profilo riscritto ogni notte) e parte LoRA di TP (profilo addestrato nei pesi).

T spende il suo budget cosi': (1) appunti sulle giornate nuove, blocchi da 10 generati 4 alla volta;
(2) blocchi di giornate vecchie finche' resta tempo, tolta la riserva per la riscrittura; (3) riscrittura:
profilo vecchio + appunti -> profilo nuovo, tagliato a fine riga al tetto di token.
Il tempo e' quello della GPU (cronometro sincronizzato), come per P.
"""
import random
import re

import banche_sonno as BS
import config as C
from comune_pensiero import genera, log, prompt_chat, separa_pensiero, sonno, testo_addestramento


def taglia(testo, tok, tetto):
    """Tiene le righe intere finche' il totale resta sotto il tetto di token."""
    out, n = [], 0
    for riga in [r.strip() for r in testo.split("\n") if r.strip()]:
        k = len(tok(riga + "\n", add_special_tokens=False)["input_ids"])
        if n + k > tetto:
            break
        out.append(riga)
        n += k
    return "\n".join(out)


def notte_T(tok, base, profilo, nuove, vecchie, budget, variante, tetto, riserva, seme):
    """Una notte di T. Ritorna (profilo nuovo, statistiche). budget = secondi GPU di questa notte (B + credito)."""
    conto = {}
    rng = random.Random(seme)
    k = C.T_GIORNATE_PER_BLOCCO
    blocchi_nuovi = [nuove[i:i + k] for i in range(0, len(nuove), k)]
    vecchie = vecchie[:]
    rng.shuffle(vecchie)
    blocchi_vecchi = [vecchie[i:i + k] for i in range(0, len(vecchie), k)]
    prompt = lambda bl: prompt_chat(tok, BS.T_APPUNTI[variante].format(giornate="\n\n".join(g["testo"] for g in bl)),
                                    pensiero=False)
    appunti, lette, generati, t_gruppo, gruppi = [], 0, 0, 0.0, 0
    coda = [("nuove", b) for b in blocchi_nuovi] + [("vecchie", b) for b in blocchi_vecchi]
    tutte = nuove + vecchie
    while gruppi < 200:
        if not coda:           # letto tutto: si rilegge in un ordine nuovo finche' resta tempo (revisione)
            rng.shuffle(tutte)
            coda = [("vecchie", tutte[i:i + k]) for i in range(0, len(tutte), k)]
        gruppo = coda[:C.T_BLOCCHI_IN_PARALLELO]
        if gruppo[0][0] == "vecchie" and conto.get("gpu", 0) + t_gruppo + riserva > budget:
            break                                       # le nuove si leggono sempre; le vecchie solo se c'e' tempo
        coda = coda[len(gruppo):]
        prima = conto.get("gpu", 0)
        testi, lun = genera(tok, base, [prompt(b) for _, b in gruppo], max_nuovi=C.T_MAX_TOKEN_APPUNTI,
                            batch=C.T_BLOCCHI_IN_PARALLELO, pensiero=False, seme=seme + gruppi, conto=conto)
        t_gruppo = max(t_gruppo, conto.get("gpu", 0) - prima)
        appunti += [separa_pensiero(t)[1] for t in testi]
        lette += sum(len(b) for _, b in gruppo)
        generati += sum(lun)
        gruppi += 1
    pensiero = variante == "conteggi_pensiero"
    righe_max = max(4, tetto // 12)
    p = prompt_chat(tok, BS.T_RISCRIVI[variante].format(profilo=profilo or "(vuoto)", appunti="\n".join(appunti),
                                                        righe=righe_max), pensiero=pensiero)
    prima = conto.get("gpu", 0)
    testi, lun = genera(tok, base, [p], max_nuovi=tetto + 64 + (C.T_MAX_PENSIERO_RISCRITTURA if pensiero else 0),
                        batch=1, pensiero=pensiero, seme=seme + 999, conto=conto)
    quota = conto.get("gpu", 0) - prima
    pens, risposta = separa_pensiero(testi[0])
    nuovo = taglia(risposta, tok, tetto) if risposta else profilo     # pensiero non chiuso: si tiene il vecchio
    stat = dict(secondi_gpu=round(conto.get("gpu", 0), 2), secondi_scartati=round(conto.get("gpu_scartato", 0), 2),
                giornate_lette=lette, token_generati=generati + sum(lun), quota_fissa_riscrittura=round(quota, 2),
                pensiero_chiuso=(not pensiero) or "</think>" in testi[0] or bool(risposta),
                righe_profilo=len([r for r in nuovo.split("\n") if r.strip()]))
    return nuovo, stat


_SITUAZIONE = [re.compile(r"^\s*[-*\d.)\s]*(.+?)\s*(?:→|->)\s*(.+)$"), re.compile(r"^\s*[-*\d.)\s]*quando\s+(.+?),\s*(.+)$", re.I)]


def esempi_TP(profilo):
    """Esempi fissi (niente generazione) per mettere il profilo nei pesi: profilo intero + una domanda per riga."""
    es = [(BS.TP_PROFILO_INTERO, profilo or "Nessuna abitudine annotata.")]
    for riga in [r.strip() for r in (profilo or "").split("\n") if r.strip()]:
        for rx in _SITUAZIONE:
            m = rx.match(riga)
            if m:
                es.append((BS.TP_RIGA.format(situazione=m.group(1).strip()), riga))
                break
    return es


def notte_TP_lora(tok, base, profilo, secondi, nome, cartella, continua_da, generici, seme, s_passo, riscaldamento):
    """Parte LoRA di TP: passi sul profilo finche' i secondi GPU arrivano al budget rimasto."""
    secondi = max(secondi, 1e-6)       # almeno un passo: l'adapter deve esistere per la notte dopo (va nel conto)
    coppie = [testo_addestramento(tok, d, r) for d, r in esempi_TP(profilo)]
    passi_max = max(1, int(3 * secondi / max(s_passo, 1e-3)))
    base, st = sonno(tok, base, coppie, nome, cartella, rank=C.RANK, alpha=C.ALPHA, dropout=C.DROPOUT, lr=C.LR,
                     passi=passi_max, micro=C.MICRO, per_passo=C.MEMORIA_PER_PASSO + C.GENERICI_PER_PASSO,
                     max_len=C.MAX_LEN, generici=generici, seme=seme, budget_secondi=secondi, continua_da=continua_da,
                     riscaldamento=riscaldamento, target=C.TARGET)
    return base, st
