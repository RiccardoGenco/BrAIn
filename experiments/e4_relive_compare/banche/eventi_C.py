# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Rivivere 2 - banca degli eventi, forma CANONICA (C): quella scritta nel diario e nel sonno.

48 eventi neutri, senza un'ora tipica della giornata e senza legami causa-effetto tra loro (critica, problema 5:
eventi come colazione o film serale rendono l'ordine indovinabile senza memoria).
Ogni voce: (id, frase al passato prossimo, parola chiave). Le forme S (sonno) e T (test) stanno in eventi_S.py e
eventi_T.py, scritte da due autori diversi che hanno visto solo questo file (l'autore T non ha visto S).
Revisione 26/11: e04, e10, e39 cambiati (parentele e nomi propri non si possono riformulare senza indovinelli,
per esempio "la figlia di mia madre"); S e T rifatti per quei tre dagli stessi autori.
"""
EVENTI_C = [
    ("e01", "ho innaffiato le piante", "piante"),
    ("e02", "ho letto il giornale", "giornale"),
    ("e03", "ho riparato la lampada", "lampada"),
    ("e04", "ho fatto la spesa al mercato", "mercato"),
    ("e05", "ho pagato la bolletta della luce", "bolletta"),
    ("e06", "ho stirato le camicie", "camicie"),
    ("e07", "ho riordinato i cassetti della scrivania", "scrivania"),
    ("e08", "ho portato il cane dal veterinario", "veterinario"),
    ("e09", "ho cambiato la gomma della bici", "bici"),
    ("e10", "ho venduto il vecchio divano", "divano"),
    ("e11", "ho pulito il frigorifero", "frigorifero"),
    ("e12", "ho comprato un ombrello", "ombrello"),
    ("e13", "ho ascoltato un disco di jazz", "jazz"),
    ("e14", "ho montato una mensola", "mensola"),
    ("e15", "ho prenotato il dentista", "dentista"),
    ("e16", "ho fotografato una chiesa", "chiesa"),
    ("e17", "ho dipinto un vaso", "vaso"),
    ("e18", "ho imparato una canzone alla chitarra", "chitarra"),
    ("e19", "ho restituito il trapano al vicino", "trapano"),
    ("e20", "ho lavato la macchina", "macchina"),
    ("e21", "ho fatto un puzzle", "puzzle"),
    ("e22", "ho cucito un bottone", "bottone"),
    ("e23", "ho spedito un pacco", "pacco"),
    ("e24", "ho tagliato l'erba del giardino", "erba"),
    ("e25", "ho aggiornato il computer", "computer"),
    ("e26", "ho visitato una mostra di quadri", "mostra"),
    ("e27", "ho giocato a scacchi", "scacchi"),
    ("e28", "ho fatto benzina", "benzina"),
    ("e29", "ho preparato una torta", "torta"),
    ("e30", "ho cercato le chiavi perse", "chiavi"),
    ("e31", "ho sistemato l'armadio", "armadio"),
    ("e32", "ho comprato i francobolli", "francobolli"),
    ("e33", "ho ritirato gli occhiali nuovi", "occhiali"),
    ("e34", "ho disegnato una mappa del quartiere", "mappa"),
    ("e35", "ho stampato delle foto", "stampato"),
    ("e36", "ho aggiustato il rubinetto", "rubinetto"),
    ("e37", "ho tradotto una ricetta dal francese", "francese"),
    ("e38", "ho svuotato la cantina", "cantina"),
    ("e39", "ho portato i vestiti in lavanderia", "lavanderia"),
    ("e40", "ho rinnovato la carta d'identità", "identità"),
    ("e41", "ho piantato dei tulipani", "tulipani"),
    ("e42", "ho misurato la pressione", "pressione"),
    ("e43", "ho incontrato un vecchio compagno di scuola", "compagno"),
    ("e44", "ho lucidato le scarpe", "scarpe"),
    ("e45", "ho fatto la fila in banca", "banca"),
    ("e46", "ho registrato un messaggio vocale", "vocale"),
    ("e47", "ho costruito un aquilone", "aquilone"),
    ("e48", "ho preso in prestito un libro in biblioteca", "biblioteca"),
]
assert len(EVENTI_C) == 48 and len({e[0] for e in EVENTI_C}) == 48 and len({e[2] for e in EVENTI_C}) == 48
