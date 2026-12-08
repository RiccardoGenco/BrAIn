# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# brAIn v0 - notte: rivive la giornata (eventi non consolidati), la divide in episodi, li riassume con la corteccia,
# pesa l'importanza, ricava lezioni dalle sensazioni (bravo/no), seppellisce oltre il budget. Uso: python notte.py
import os, sys, time, json

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, QUI)
from memoria import Diario, parole, oggi
try:  # aggancia la LoRA KTO al caricamento della corteccia
    import notte_kto
except Exception:
    notte_kto = None

PAUSA = 15 * 60     # piu' di 15 minuti di silenzio = nuovo episodio
BUDGET = 200        # ricordi episodici attivi; oltre si seppellisce (riesumabili)


def episodi(ev):
    gruppi, cur = [], []
    for e in ev:
        if cur and e[1] - cur[-1][1] > PAUSA:
            gruppi.append(cur); cur = []
        cur.append(e)
    return gruppi + ([cur] if cur else [])


def trascrivi(g):
    return "\n".join(f"{'brAIn' if chi == 'brain' else 'Utente'}: {t}" + (f" [{tipo}]" if tipo != "testo" else "")
                     for _, _, chi, tipo, t in g)


def riassumi(corteccia, testo, compito):
    if corteccia is None or corteccia.finto:
        return testo.replace("\n", " / ")[:300]
    return corteccia.rispondi("Sei la memoria di brAIn. Scrivi in italiano, in prima persona (io = brAIn), "
                              "senza inventare nulla che non sia nel testo.", [("user", compito + "\n\n" + testo)],
                              max_token=150)


def dormi(diario, corteccia=None, pesi=None, cartella=None, con_sensazioni=True, seme=0):
    t0 = time.time()
    ev = diario.q("select id, ts, chi, tipo, testo from eventi where consolidato=0 order by id")
    sens = {eid: v for eid, v in diario.q("select evento_id, sum(valenza) from sensazioni group by evento_id")}
    n_ep = n_lez = 0
    nuovi_riass, nuove_lez, nuovi_id = [], [], []
    for g in episodi(ev):
        testo = trascrivi(g)
        fb = [(sens[e[0]], e[4]) for e in g if e[0] in sens]
        immagini = sum(1 for e in g if e[3] != "testo")
        # importanza: quanto e' durato + quanto ha emozionato (|sensazioni|) + cose viste
        imp = min(len(g), 20) / 4 + 2 * sum(abs(v) for v, _ in fb) + immagini
        riass = riassumi(corteccia, testo, "Elenca in al massimo 3 frasi i FATTI concreti di questo episodio: cosa ha detto o mostrato l'utente, "
                          "cosa gli piace o non gli piace, cosa ho visto. Nessun commento, nessuna interpretazione.")
        diario.q("insert into ricordi (giorno, inizio, fine, tipo, riassunto, parole, importanza, testo_zip) "
                 "values (?,?,?,?,?,?,?,?)", (oggi(), g[0][1], g[-1][1], "episodio", riass,
                                              " ".join(sorted(set(parole(testo)))), imp, diario.comprimi(testo)))
        n_ep += 1
        nuovi_riass.append(riass); nuovi_id.append(diario.q("select max(id) from ricordi", (), True)[0])
        for v, risposta in fb:  # lezione solo dal vissuto con sensazione chiara
            esito = "e' piaciuta" if v > 0 else "non e' piaciuta"
            lez = riassumi(corteccia, f"Mia risposta: {risposta}\nAll'utente {esito}.",
                           "Scrivi UNA frase concreta su cosa fare o evitare la prossima volta con l'utente, "
                           "iniziando con 'Con l'utente'. Se dal testo non si ricava nulla di concreto, "
                           "scrivi solo NESSUNA.")
            if "NESSUNA" in lez.upper()[:20]:
                continue
            diario.q("insert into ricordi (giorno, inizio, fine, tipo, riassunto, parole, importanza) "
                     "values (?,?,?,?,?,?,?)", (oggi(), g[0][1], g[-1][1], "lezione", lez,
                                                " ".join(parole(lez)), abs(v)))
            n_lez += 1
            nuove_lez.append(lez)
    if ev:
        diario.q(f"update eventi set consolidato=1 where id<=?", (ev[-1][0],))
    # seppellimento: i meno importanti e meno richiamati oltre il budget (testo resta compresso, riesumabile)
    attivi = diario.q("select id from ricordi where tipo='episodio' and sepolto=0 "
                      "order by importanza + richiami desc, fine desc")
    sepolti = [r[0] for r in attivi[BUDGET:]]
    for rid in sepolti:
        diario.q("update ricordi set sepolto=1 where id=?", (rid,))
    # corteccia: la LoRA condivisa impara il vissuto di oggi + replay delle notti passate (BRAIN_PESI=1)
    if pesi is None:
        pesi = os.environ.get("BRAIN_PESI") == "1"
    corteccia_info = None
    if pesi and ev and corteccia is not None and not corteccia.finto:
        import notte_pesi as NP
        cartella = cartella or os.path.join(os.path.dirname(diario.path), "corteccia_lora")
        esempi = NP.materiale(ev, sens, nuovi_riass, nuove_lez, con_sensazioni)
        esempi += NP.replay(diario, max(2, n_ep), set(nuovi_id))
        corteccia_info = NP.allena(corteccia, cartella, esempi, seme)
    # corteccia KTO (metodo B6 v3): impara il comportamento dai 👍/👎 sulle risposte di brAIn (BRAIN_KTO=0 la spegne)
    kto_info = None
    if notte_kto is not None and corteccia is not None and not corteccia.finto:
        try:
            kto_info = notte_kto.dormi_kto(diario, corteccia)
        except Exception as e:  # la notte dei ricordi non deve mai fallire per la corteccia
            kto_info = {"fatto": False, "errore": f"{type(e).__name__}: {e}"}
    sec = round(time.time() - t0, 1)
    diario.q("insert into notti values (?,?,?,?,?,?)", (oggi(), time.time(), n_ep, n_lez, len(sepolti), sec))
    return dict(eventi=len(ev), episodi=n_ep, lezioni=n_lez, sepolti=len(sepolti), secondi=sec, corteccia=corteccia_info, kto=kto_info,
                stato=diario.stato())


if __name__ == "__main__":
    from cervello import Corteccia
    dati = os.environ.get("BRAIN_DATI", os.path.join(QUI, "dati"))
    print(json.dumps(dormi(Diario(os.path.join(dati, "diario.db")), Corteccia()), ensure_ascii=False, indent=1))
