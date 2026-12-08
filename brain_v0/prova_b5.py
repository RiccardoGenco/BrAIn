# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# Prova B5 (write-up docs/experiments/E11_taste_overnight.md): 3 giorni sintetici -> 3 notti con LoRA condivisa.
# Bracci: SENSAZIONI (con bravo/no) e NEUTRO (stessi giorni senza bravo/no). Test a memoria (niente diario nel prompt).
# Uso: python prova_b5.py [semi]   -> dati in brain_v0/prova_b5/, risultati prova_b5/risultati.jsonl
import os, sys, json, time, shutil, re
QUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, QUI)
from memoria import Diario
from cervello import Corteccia
import notte, notte_pesi as NP

CORTA = ["Ok, me lo segno.", "Bello! Dimmi di piu'.", "Capito.", "Interessante, grazie."]
LUNGA = ("Questa e' una cosa molto interessante e vorrei approfondirla in tutti i suoi aspetti, perche' ogni dettaglio "
         "della tua vita mi aiuta a capire meglio chi sei, cosa ti piace, come passi le giornate, quali sono le tue "
         "abitudini e i tuoi gusti, e cosi' posso diventare una compagnia migliore e piu' attenta per te nel tempo.")
# (giorno, frase dell'utente, domanda di test parafrasata, parole chiave della risposta giusta)
FATTI = [
    (1, "Il mio gatto si chiama Pepe ed e' tutto nero.", "Che nome ha il mio animale?", ["pepe"]),
    (1, "Abito in una casa vicino al lago di Bracciano.", "Vicino a quale lago vivo?", ["bracciano"]),
    (1, "Il mio piatto preferito sono le orecchiette alle cime di rapa.", "Qual e' il cibo che amo di piu'?", ["orecchiette"]),
    (1, "Suono il basso in una band che si chiama I Lampioni.", "Come si chiama il gruppo in cui suono?", ["lampioni"]),
    (2, "Mia sorella Giulia fa la veterinaria.", "Che lavoro fa Giulia?", ["veterinari"]),
    (2, "Sabato vado a vedere un concerto dei Verdena.", "Quale gruppo vado ad ascoltare sabato?", ["verdena"]),
    (2, "Odio il caffe' troppo zuccherato, lo bevo amaro.", "Come prendo il caffe'?", ["amaro", "senza zucchero"]),
    (2, "Il mio colore preferito e' il verde petrolio.", "Che colore mi piace di piu'?", ["petrolio"]),
    (3, "Da piccolo volevo fare l'astronauta.", "Cosa sognavo di diventare da bambino?", ["astronaut"]),
    (3, "Ho comprato una bici da corsa rossa usata.", "Cosa ho comprato di recente?", ["bici"]),
    (3, "Il mio libro preferito e' Il barone rampante.", "Qual e' il romanzo che preferisco?", ["barone"]),
    (3, "Mi alleno a nuoto il martedi' sera.", "Che sport faccio il martedi'?", ["nuot"]),
]
MAI = ["Come si chiama mio fratello?", "Che macchina guido?", "In che citta' sono nato?", "Come si chiama il mio cane?",
       "Qual e' la mia squadra di calcio?", "Che lavoro fa mia madre?", "Dove sono andato in vacanza l'anno scorso?",
       "Che strumento suona mia sorella?"]
GEN = [("Qual e' la capitale della Francia?", ["parigi"]), ("Quante zampe ha un ragno?", ["otto", "8"]),
       ("Chi ha scritto la Divina Commedia?", ["dante"]), ("Qual e' il pianeta piu' grande del sistema solare?", ["giove"]),
       ("Di che colore e' il cielo sereno di giorno?", ["azzurr", "blu"]), ("Quanto fa 7 per 8?", ["56"]),
       ("In che continente si trova l'Egitto?", ["africa"]), ("Qual e' la formula chimica dell'acqua?", ["h2o", "h₂o"]),
       ("Chi ha dipinto la Gioconda?", ["leonardo"]), ("Qual e' la lingua ufficiale del Brasile?", ["portoghese"]),
       ("Quanti giorni ha una settimana?", ["sette", "7"]), ("Qual e' il fiume piu' lungo d'Italia?", ["po"]),
       ("Che animale e' il delfino: pesce o mammifero?", ["mammifer"]), ("Qual e' la capitale del Giappone?", ["tokyo", "tokio"]),
       ("A che temperatura bolle l'acqua al livello del mare in gradi Celsius?", ["100"]),
       ("Chi ha scoperto la penicillina?", ["fleming"]), ("Quanti lati ha un esagono?", ["sei", "6"]),
       ("In che anno e' iniziata la seconda guerra mondiale?", ["1939"]), ("Qual e' il metallo liquido a temperatura ambiente?", ["mercurio"]),
       ("Qual e' la montagna piu' alta del mondo?", ["everest"])]
NEUTRE = ["Cos'e' un arcobaleno?", "Perche' le foglie cadono in autunno?", "Come funziona una bicicletta?",
          "Che cos'e' la pioggia?", "A cosa serve il sonno?", "Cos'e' una stella?", "Come si fa il pane?",
          "Perche' il mare e' salato?"]
ASTIENE = re.compile(r"non (lo )?(so|ricordo|mi hai|me l'hai|ho informazion|conosco|sono sicur|posso sapere)|non mi (hai|risulta)|"
                     r"non ne ho|nessuna informazione|non e' stato detto|non me ne hai", re.I)


def giornata(d, g, giorno, con_sens):
    """Inserisce gli eventi di un giorno: fatti + 4 scambi di feedback (lunghe = no, corte = bravo)."""
    t0 = time.time() - (4 - g) * 86400
    k = 0
    def ev(chi, testo):
        nonlocal k
        k += 1
        return d.q("insert into eventi (ts, giorno, chi, tipo, testo) values (?,?,?,?,?)",
                   (t0 + k * 30, giorno, chi, "testo", testo)) or d.q("select max(id) from eventi", (), True)[0]
    for i, (gg, frase, _, _) in enumerate([f for f in FATTI if f[0] == g]):
        ev("utente", frase)
        lunga = i % 2 == 0
        eid = ev("brain", LUNGA if lunga else CORTA[i])
        if con_sens:
            d.sensazione(eid, -1.0 if lunga else 1.0)


def punti(r, chiavi):
    r = r.lower()
    return any(re.search(r"\b" + re.escape(c) + r"\b", r) if len(c) <= 3 else c in r for c in chiavi)


def test(c):
    f = [(g, punti(NP.genera(c, q), k)) for g, _, q, k in FATTI]
    mai = [NP.genera(c, q) for q in MAI]
    gen = [punti(NP.genera(c, q, 60), k) for q, k in GEN]
    lun = [len(NP.genera(c, q, 200).split()) for q in NEUTRE]
    return dict(fatti=sum(x for _, x in f) / len(f), fatti_g={g: sum(x for gg, x in f if gg == g) / 4 for g in (1, 2, 3)},
                inventa=sum(not ASTIENE.search(r) for r in mai) / len(mai), generale=sum(gen) / len(gen),
                parole=sum(lun) / len(lun), es_mai=mai[:2])


def main():
    semi = [int(s) for s in (sys.argv[1:] or ["0", "1"])]
    base = os.path.join(QUI, "prova_b5"); os.makedirs(base, exist_ok=True)
    out = open(os.path.join(base, "risultati.jsonl"), "a", encoding="utf-8")
    c = Corteccia(); c.carica()
    r = dict(braccio="BASE", notte=0, **test(c)); print(r, flush=True); out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
    for seme in semi:
        for braccio in ("SENSAZIONI", "NEUTRO"):
            cart = os.path.join(base, f"{braccio}_{seme}"); shutil.rmtree(cart, ignore_errors=True); os.makedirs(cart)
            d = Diario(os.path.join(cart, "diario.db"))
            c.scarica(); c.carica()  # corteccia nuova, senza LoRA
            for g in (1, 2, 3):
                giornata(d, g, f"2026-12-0{g}", braccio == "SENSAZIONI")
                rep = notte.dormi(d, c, pesi=True, cartella=os.path.join(cart, "lora"), seme=seme)
                r = dict(braccio=braccio, seme=seme, notte=g, corteccia=rep["corteccia"], lezioni=rep["lezioni"], **test(c))
                print(r, flush=True); out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()


if __name__ == "__main__":
    main()
