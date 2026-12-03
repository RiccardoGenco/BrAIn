# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Rivivere 2 - banca degli eventi, forma TEST (T): usata SOLO nelle domande di test, mai nell'addestramento.

Scritta dall'"autore T" (un autore LLM separato), che ha letto soltanto eventi_C.py e NON ha visto
eventi_S.py: le riformulazioni T sono quindi indipendenti dalle forme S.

Regole seguite per ognuna delle 2 alternative di ciascun evento:
- stesso significato della frase C, con parole diverse, come la direbbe una persona che racconta la sua giornata
  (riconoscibile subito avendo il diario davanti, niente indovinelli); la prima alternativa e' la piu' naturale;
- nessuna parola di contenuto in comune con la frase C, nemmeno con la stessa radice (prime 5 lettere,
  attenzione alle forme irregolari: letto/leggere, scritto/scrivere, preso/prendere, ...);
- passato prossimo in prima persona ("ho ..."), 3-9 parole;
- nessuna parola di tempo o di ordine (prima, poi, dopo, mattina, sera, oggi, ieri, presto, tardi, subito, ...);
- le due alternative dello stesso evento usano parole il piu' possibile diverse tra loro.
Verificato con uno script di controllo (48 id, 2 frasi ciascuno, nessuna radice di 5 lettere condivisa con C,
nessuna parola di tempo).
"""
EVENTI_T = {
    "e01": ["ho bagnato i fiori sul terrazzo", "ho dato acqua ai gerani del balcone"],
    "e02": ["ho sfogliato il quotidiano", "ho guardato i titoli delle notizie"],
    "e03": ["ho rimesso in funzione l'abat-jour", "ho rifatto i collegamenti del lume"],
    "e04": ["ho preso frutta e verdura alle bancarelle", "ho acquistato ortaggi dagli ambulanti in piazza"],
    "e05": ["ho saldato la fattura dell'elettricità", "ho versato i soldi per la corrente"],
    "e06": ["ho passato il ferro sugli indumenti", "ho tolto le pieghe ai panni"],
    "e07": ["ho messo a posto i tiretti dello studio", "ho rassettato il contenuto del tavolo da lavoro"],
    "e08": ["ho accompagnato il cucciolo dal dottore degli animali", "ho fatto esaminare il mio fido da un medico"],
    "e09": ["ho sostituito lo pneumatico della mountain bike", "ho messo una camera d'aria fresca sulle due ruote"],
    "e10": ["ho ceduto a un compratore il sofà usato", "ho incassato qualcosa per il mio canapè logoro"],
    "e11": ["ho igienizzato l'interno della ghiacciaia", "ho sgrassato lo scomparto dei latticini"],
    "e12": ["ho acquistato un parapioggia", "ho speso soldi per un paracqua"],
    "e13": ["ho sentito un vinile di swing", "ho fatto girare un album di Miles Davis"],
    "e14": ["ho fissato un ripiano al muro", "ho appeso uno scaffale alla parete"],
    "e15": ["ho chiesto un appuntamento dall'odontoiatra", "ho riservato una seduta per curare i molari"],
    "e16": ["ho immortalato una basilica", "ho ripreso con la reflex un santuario"],
    "e17": ["ho colorato un'anfora di ceramica", "ho decorato a pennello un orcio"],
    "e18": ["ho studiato un brano sulla sei corde", "ho memorizzato gli accordi di un motivo"],
    "e19": ["ho ridato la perforatrice a chi abita accanto", "ho riconsegnato l'utensile per forare al dirimpettaio"],
    "e20": ["ho insaponato e sciacquato l'auto", "ho strofinato la carrozzeria della vettura"],
    "e21": ["ho completato un rompicapo a incastri", "ho messo insieme mille tessere di un'immagine"],
    "e22": ["ho attaccato con ago e filo un pulsante", "ho rammendato la chiusura del cappotto"],
    "e23": ["ho mandato un plico per posta", "ho consegnato una scatola al corriere"],
    "e24": ["ho falciato il prato", "ho accorciato il manto verde dietro casa"],
    "e25": ["ho installato gli ultimi update sul PC", "ho scaricato le patch per il portatile"],
    "e26": ["ho visto un'esposizione di pittura", "ho fatto un giro in galleria tra le tele"],
    "e27": ["ho fatto una partita con alfieri e pedoni", "ho mosso torri e cavalli sulla tavola a quadretti"],
    "e28": ["ho riempito il serbatoio", "ho rifornito l'auto alla pompa"],
    "e29": ["ho sfornato un dolce", "ho infornato una crostata"],
    "e30": ["ho rovistato ovunque per il mazzo smarrito", "ho frugato in casa per ritrovare quelle della porta"],
    "e31": ["ho messo in ordine il guardaroba", "ho rassettato la roba nel mobile della camera"],
    "e32": ["ho acquistato dei bolli postali", "ho preso in tabaccheria l'affrancatura"],
    "e33": ["ho recuperato dall'ottico la mia montatura fresca", "ho avuto in consegna le lenti graduate"],
    "e34": ["ho tracciato una cartina della zona", "ho abbozzato su carta le vie del rione"],
    "e35": ["ho fatto sviluppare degli scatti", "ho portato su carta le immagini del telefono"],
    "e36": ["ho rimesso a posto il miscelatore del lavandino", "ho fermato la perdita del lavello"],
    "e37": ["ho trasposto in italiano una specialità parigina", "ho volto nella mia lingua un piatto d'Oltralpe"],
    "e38": ["ho sgomberato il seminterrato", "ho tolto tutto dal locale sotterraneo"],
    "e39": ["ho lasciato gli abiti in tintoria", "ho affidato giacche e gonne al pulisecco"],
    "e40": ["ho rifatto il documento all'anagrafe", "ho sostituito il tesserino scaduto in municipio"],
    "e41": ["ho messo a dimora dei bulbi", "ho seminato nell'aiuola fiori olandesi"],
    "e42": ["ho controllato la minima e la massima", "ho rilevato la tensione arteriosa"],
    "e43": ["ho rivisto un ex amico di classe", "ho ritrovato un antico collega del liceo"],
    "e44": ["ho fatto brillare le calzature", "ho passato la crema sui mocassini"],
    "e45": ["ho aspettato in coda allo sportello", "ho atteso il turno all'istituto di credito"],
    "e46": ["ho inciso un audio sul telefono", "ho lasciato un memo parlato in segreteria"],
    "e47": ["ho fabbricato un cervo volante", "ho realizzato un giocattolo da far volare al vento"],
    "e48": ["ho chiesto un volume alla mediateca comunale", "ho avuto un romanzo in comodato dalla sala pubblica"],
}
assert len(EVENTI_T) == 48 and all(len(v) == 2 for v in EVENTI_T.values())
