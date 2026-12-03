# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""
Revisione 26/11 (coordinatore): S di e01 e08 e14 e17 e22 e33 e35 e45 riscritte evitando le parole delle forme T,
perche' i due autori avevano scelto le stesse parole e nessuna coppia S/T passava il controllo anti-fuga.
Rivivere 2 - banca degli eventi, forma SONNO (S): riformulazioni usate nell'addestramento.

Scritto dall'"autore S" (un autore LLM) che ha visto SOLO eventi_C.py, non eventi_T.py.
Regole seguite per ogni evento (2 alternative ciascuno):
- stesso significato della frase C, parole diverse, come le direbbe una persona parlando;
- nessuna parola di contenuto in comune con la frase C, nemmeno con la stessa radice
  (confronto sulle prime 5 lettere, attenzione anche alle forme irregolari);
- passato prossimo in prima persona, 3-9 parole;
- nessuna parola di tempo o di ordine (prima, poi, dopo, mattina, sera, oggi, ieri, ...);
- le due alternative dello stesso evento usano parole chiave diverse tra loro.
Verificato con uno script automatico (48 id, 2 frasi ciascuno, radici, parole di tempo).
"""
EVENTI_S = {
    "e01": ["ho irrigato il ficus e le orchidee", "ho spruzzato le felci del soggiorno"],
    "e02": ["ho sfogliato il quotidiano", "ho scorso i titoli delle notizie"],
    "e03": ["ho rimesso in funzione l'abat-jour", "ho sostituito il filo del lume rotto"],
    "e04": ["ho comprato frutta e verdura alle bancarelle", "ho acquistato le provviste in piazza dagli ambulanti"],
    "e05": ["ho saldato il conto dell'elettricità", "ho regolato la fattura della corrente"],
    "e06": ["ho passato il ferro sui vestiti", "ho tolto le pieghe alle maglie buone"],
    "e07": ["ho fatto pulizia nei tiretti del tavolo da lavoro", "ho buttato le carte inutili dal mobile dell'ufficio"],
    "e08": ["ho condotto il barboncino in ambulatorio", "ho sottoposto il quattrozampe a una visita"],
    "e09": ["ho sostituito il copertone forato della mountain bike", "ho rimpiazzato lo pneumatico bucato della graziella"],
    "e10": ["ho ceduto il sofà logoro a un acquirente", "ho piazzato su internet il canapè consumato"],
    "e11": ["ho sgrassato i ripiani dove tengo il cibo", "ho buttato gli avanzi scaduti e igienizzato i comparti"],
    "e12": ["ho acquistato un parapioggia", "ho speso dieci euro per difendermi dagli acquazzoni"],
    "e13": ["ho messo su un vinile di swing", "mi sono goduto un album di Miles Davis"],
    "e14": ["ho tassellato un'asse per i soprammobili", "ho collocato una piccola libreria pensile"],
    "e15": ["ho chiamato lo studio odontoiatrico per una visita", "ho segnato in agenda un controllo ai molari"],
    "e16": ["ho fatto uno scatto a una basilica", "ho immortalato un campanile col cellulare"],
    "e17": ["ho verniciato una brocca di coccio", "ho tinteggiato una giara"],
    "e18": ["ho studiato un brano sulle sei corde", "ho memorizzato gli accordi di un pezzo"],
    "e19": ["ho ridato l'attrezzo al dirimpettaio", "ho riportato l'avvitatore elettrico a chi abita accanto"],
    "e20": ["ho insaponato e risciacquato la vettura", "ho strigliato l'auto con secchio e spugna"],
    "e21": ["ho incastrato mille pezzi di cartone", "ho completato un rompicapo da tavolo"],
    "e22": ["ho riapplicato un gancetto al giubbotto", "ho eseguito un lavoretto di sartoria"],
    "e23": ["ho mandato una scatola per corriere", "ho inviato un plico alle poste"],
    "e24": ["ho falciato il prato", "ho rasato il manto verde dietro casa"],
    "e25": ["ho scaricato le patch per il portatile", "ho installato la nuova versione di Windows sul PC"],
    "e26": ["ho girato per una galleria d'arte", "ho ammirato tele di pittori in un museo"],
    "e27": ["ho fatto una partita con alfieri e pedoni", "ho perso una sfida a cavalli e torri"],
    "e28": ["ho riempito il serbatoio", "mi sono fermato al distributore di carburante"],
    "e29": ["ho sfornato un dolce", "ho impastato un ciambellone"],
    "e30": ["ho frugato ovunque per ritrovare il mazzo", "ho rovistato in borsa per aprire il portone"],
    "e31": ["ho messo in ordine il guardaroba", "ho ripiegato i maglioni e appeso i cappotti"],
    "e32": ["ho acquistato dei valori postali al tabacchino", "ho speso qualche euro per affrancare le buste"],
    "e33": ["sono andato dall'optometrista a prendere quelli da vista", "ho ricevuto il paio da vista su misura"],
    "e34": ["ho schizzato una cartina della zona", "ho tracciato a matita le strade intorno a casa"],
    "e35": ["ho prodotto copie lucide delle istantanee", "ho trasferito i ricordi delle vacanze su cartoncino"],
    "e36": ["ho sostituito la guarnizione del lavandino", "ho bloccato la perdita d'acqua in cucina"],
    "e37": ["ho reso in italiano un piatto parigino", "ho decifrato col vocabolario un menù transalpino"],
    "e38": ["ho sgomberato il seminterrato", "ho buttato le cianfrusaglie giù in deposito"],
    "e39": ["ho consegnato gli abiti alla tintoria", "ho lasciato giacche e pantaloni al pulisecco"],
    "e40": ["ho rifatto il documento all'anagrafe", "ho sostituito il tesserino scaduto in municipio"],
    "e41": ["ho messo a dimora dei bulbi olandesi", "ho interrato fiori nell'aiuola"],
    "e42": ["mi sono controllato la massima e la minima", "ho verificato i valori in farmacia"],
    "e43": ["ho rivisto un amico delle elementari", "mi sono imbattuto in un ex della mia classe"],
    "e44": ["ho passato la crema sugli stivali", "ho fatto brillare i mocassini"],
    "e45": ["ho pazientato tra i correntisti", "sono rimasto in piedi davanti alla cassa dell'agenzia"],
    "e46": ["ho inciso un audio sul cellulare", "ho mandato una nota parlata su WhatsApp"],
    "e47": ["ho fabbricato una cometa di carta", "ho assemblato un giocattolo da far volare col vento"],
    "e48": ["mi sono fatto dare un romanzo dalla civica", "ho portato a casa un volume della comunale"],
}
assert len(EVENTI_S) == 48 and all(len(v) == 2 for v in EVENTI_S.values())
