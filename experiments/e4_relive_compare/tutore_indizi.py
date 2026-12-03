# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Indizi del tutore (LLM esterno) per le notti 1-2 di rivivere2/NREM, generati il 27/11/2026 con parafrasi scritte a mano.
Uso: python tutore_indizi.py <cartella rivivere2> <uscita>. Richiede dati.json delle notti 1-2 in risultati_rapido/ (BRAIN_DIR)."""
import itertools, json, random, sys
sys.path.insert(0, sys.argv[1])
import config as C
C.DIR_RISULTATI = C.DIR_ESP / "risultati_rapido"
import rivivere2 as R2, nrem as N

# Parafrasi in parole mie (participio dopo "hai"), colloquiali
P = {
 "ho aggiornato il computer": ["scaricato gli ultimi update sul pc", "rinnovato il software del portatile", "fatto girare gli aggiornamenti del computer"],
 "ho ascoltato un disco di jazz": ["sentito un vinile jazz", "ascoltato un po' di musica jazz", "fatto suonare un lp di jazz"],
 "ho cambiato la gomma della bici": ["rimpiazzato lo pneumatico della bicicletta", "aggiustato la ruota della bici", "riparato la bici bucata"],
 "ho cercato le chiavi perse": ["girato per tutto l'appartamento in cerca delle chiavi", "perso tempo dietro al mazzo di chiavi", "rovistato ovunque per le chiavi"],
 "ho comprato i francobolli": ["preso dei francobolli per le lettere", "fatto scorta di francobolli dal tabaccaio", "comprato qualche francobollo"],
 "ho comprato un ombrello": ["preso un parapioggia nuovo", "speso qualche euro per un ombrello", "comprato un ombrello nuovo"],
 "ho costruito un aquilone": ["fabbricato un aquilone con carta e bastoncini", "realizzato un aquilone", "costruito un aquilone da far volare"],
 "ho cucito un bottone": ["riattaccato un bottone con l'ago", "rammendato una camicia a cui mancava un bottone", "cucito un bottone che si era staccato"],
 "ho dipinto un vaso": ["decorato un vaso con i pennelli", "pitturato un vaso di terracotta", "dipinto un vaso a mano"],
 "ho fatto benzina": ["riempito il serbatoio", "fatto il pieno al distributore", "pagato il carburante alla pompa"],
 "ho fatto la fila in banca": ["aspettato il turno allo sportello bancario", "perso mezz'ora in coda in banca", "atteso in coda alla filiale"],
 "ho fatto la spesa al mercato": ["comprato frutta e verdura alle bancarelle", "girato tra i banchi del mercato", "riempito la borsa al mercato rionale"],
 "ho fatto un puzzle": ["incastrato i pezzi di un rompicapo", "completato un puzzle", "passato del tempo su un puzzle"],
 "ho imparato una canzone alla chitarra": ["studiato un brano nuovo sulla chitarra", "suonato una canzone nuova alla chitarra", "esercitato un pezzo alla chitarra"],
 "ho incontrato un vecchio compagno di scuola": ["rivisto un amico dei tempi della scuola", "incrociato un ex compagno di classe", "chiacchierato con un amico di scuola"],
 "ho innaffiato le piante": ["dato l'acqua ai vasi", "bagnato le piante", "annaffiato il verde sul balcone"],
 "ho lavato la macchina": ["pulito la vettura", "dato una lavata alla macchina", "lavato la carrozzeria"],
 "ho letto il giornale": ["sfogliato il quotidiano", "letto qualche articolo sul giornale", "dato un'occhiata alla stampa del mattino"],
 "ho lucidato le scarpe": ["dato il lucido alle scarpe", "pulito le scarpe con la crema", "fatto brillare le scarpe"],
 "ho misurato la pressione": ["controllato la pressione del sangue", "usato lo sfigmomanometro", "tenuto d'occhio la pressione arteriosa"],
 "ho montato una mensola": ["appeso una mensola alla parete", "avvitato una mensola", "montato uno scaffale"],
 "ho pagato la bolletta della luce": ["saldato la fattura dell'elettricità", "pagato il conto della corrente", "regolato la bolletta elettrica"],
 "ho piantato dei tulipani": ["interrato dei bulbi di tulipano", "seminato tulipani in giardino", "piantato bulbi in aiuola"],
 "ho portato i vestiti in lavanderia": ["consegnato dei panni in tintoria", "portato abiti da lavare in tintoria", "dato i vestiti da pulire alla lavanderia"],
 "ho portato il cane dal veterinario": ["fatto visitare il cane", "portato il cane a una visita", "fatto controllare il cane dal dottore degli animali"],
 "ho prenotato il dentista": ["preso appuntamento dal dentista", "chiamato lo studio dentistico per una visita", "prenotato una visita ai denti"],
 "ho preparato una torta": ["sfornato un dolce", "cucinato una torta", "impastato un dolce"],
 "ho preso in prestito un libro in biblioteca": ["ritirato un libro in prestito alla biblioteca", "preso un volume in biblioteca", "fatto un prestito in biblioteca"],
 "ho pulito il frigorifero": ["sbrinato il frigo", "pulito i ripiani del frigorifero", "dato una pulita al frigo"],
 "ho registrato un messaggio vocale": ["mandato un vocale a qualcuno", "inciso un messaggio audio sul telefono", "registrato un audio"],
 "ho restituito il trapano al vicino": ["riportato l'attrezzo prestato dal vicino", "ridato il trapano a chi abita accanto", "restituito un utensile al vicino"],
 "ho rinnovato la carta d'identità": ["fatto il documento d'identità nuovo", "sbrigato il rinnovo del documento", "rifatto la carta d'identità scaduta"],
 "ho riordinato i cassetti della scrivania": ["sistemato la scrivania", "riordinato i cassetti dello scrittoio", "fatto ordine nella scrivania"],
 "ho riparato la lampada": ["aggiustato una lampada", "sistemato la luce che non funzionava", "riparato una lampada rotta"],
 "ho ritirato gli occhiali nuovi": ["preso gli occhiali nuovi", "ritirato le lenti nuove", "passato a prendere gli occhiali"],
 "ho sistemato l'armadio": ["riordinato il guardaroba", "riorganizzato i vestiti nell'armadio", "fatto ordine nell'armadio"],
 "ho spedito un pacco": ["mandato un pacco", "inviato un pacco a qualcuno", "spedito una scatola"],
 "ho stirato le camicie": ["passato il ferro sulle camicie", "stirato un po' di camicie", "usato il ferro da stiro sulle camicie"],
 "ho svuotato la cantina": ["liberato lo scantinato", "sgomberato la cantina", "tirato fuori tutto dalla cantina"],
 "ho tagliato l'erba del giardino": ["falciato il prato", "passato il tosaerba in giardino", "tagliato il prato"],
 "ho tradotto una ricetta dal francese": ["tradotto una ricetta francese", "decifrato una ricetta scritta in francese", "tradotto le istruzioni di un piatto francese"],
 "ho visitato una mostra di quadri": ["visitato una galleria di dipinti", "girato per una mostra d'arte", "ammirato dei quadri a una mostra"],
}
TRAPPOLE = ["sei andato dal barbiere", "hai fatto una gita in barca", "hai giocato a tennis", "hai cucinato il pesce",
            "hai preso il treno per un'altra città", "hai fatto una torta salata", "sei andato dal fornaio", "sei andato a un concerto", "hai lavato i vetri delle finestre",
            "hai fatto una corsa al parco", "hai comprato un regalo di compleanno", "hai portato l'auto dal meccanico",
            "hai scritto una lettera a mano", "sei andato in piscina", "hai cambiato le lenzuola",
            "hai guardato una partita di calcio", "hai ordinato una pizza", "hai fatto yoga",
            "hai traslocato un divano", "sei stato in farmacia", "hai fatto il pane in casa", "hai visto un film al cinema"]
POS = ["per prima", "per seconda", "per terza", "per quarta"]


def cue_diario(d):
    D_ = d["data"]
    c = [e[3:] for e in d["eventi"]]                  # forma canonica senza "ho "
    p = [P[e] for e in d["eventi"]]
    out = []
    for i in range(4):
        out.append(f"Il {D_} hai {c[i]}?")
        for x in p[i]:
            out += [f"Il {D_} hai {x}?", f"Ricordi se il {D_} hai {x}?",
                    f"Il {D_}, che cosa hai fatto dopo aver {x}?", f"Il {D_}, cosa avevi fatto prima di aver {x}?",
                    f"Il {D_}, in che punto della giornata hai {x}?"]
    for i, j in itertools.permutations(range(4), 2):
        out += [f"Il {D_}, hai {p[i][0]} prima o dopo aver {p[j][1]}?",
                f"Il {D_}, è venuto prima {c[i]} oppure {p[j][0]}?",
                f"Il {D_}, cosa è successo prima: hai {p[i][2]} o hai {p[j][2]}?"]
    for i in range(4):
        for x in p[i]:
            out += [f"Il {D_} c'è stato un momento in cui hai {x}?", f"Il {D_}, hai {x} da solo o in compagnia?",
                    f"Ti ricordi di aver {x} il {D_}?"]
    for k, s in enumerate(POS):
        out.append(f"Il {D_}, quale attività hai fatto {s}?")
    out += [f"Quante attività hai fatto il {D_}?", f"Il {D_}, come hai cominciato la giornata?",
            f"Il {D_}, con quale attività hai chiuso la giornata?", f"Il {D_}, c'è stato qualcosa di manuale?",
            f"Il {D_} sei uscito per qualche commissione?", f"Il {D_}, quale impegno ti ha preso più tempo?"]
    out += [f"Il {D_} {t}?" for t in TRAPPOLE]
    return out


def main():
    cartella, uscita = sys.argv[1], sys.argv[2]
    banca, _, _ = R2.banca_e_S()
    for n in (1, 2):
        nd = R2.dati_notte(n)
        motivo = N.filtro_fughe(nd, banca)
        date, indizi, tot = {}, {}, {}
        for d in nd["diari"]:
            cand = cue_diario(d)
            random.Random(f"tutore-{n}-{d['n']}").shuffle(cand)
            pool, scarti = [], {}
            N.aggiungi_puliti(pool, cand, d, motivo, scarti)
            date[str(d["n"])] = d["data"]
            indizi[str(d["n"])] = pool[:130]
            tot[d["n"]] = (len(cand), len(pool), scarti)
        json.dump({"date": date, "indizi": indizi, "autore": "LLM esterno (tutore), 27/11/2026"},
                  open(f"{uscita}/notte{n}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(n, tot)


main()
