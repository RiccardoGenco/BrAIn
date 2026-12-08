# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# brAIn v0 - memoria: diario del giorno, sede delle sensazioni, ricordi consolidati (con seppellimento e riesumazione)
import sqlite3, time, re, zlib, datetime, threading

PAROLE_VUOTE = set("""che non per con una uno del della delle dei degli nel nella sono sei come cosa questo questa
quello quella anche pero' perche' quando dove molto poco tutto tutti hai hanno avere essere fare fatto dire detto
alla allo agli alle dal dalla sul sulla gli lei lui loro mio mia tuo tua suo sua the and you are this that with""".split())


def oggi():
    return datetime.date.today().isoformat()


def parole(t):
    return [w for w in re.findall(r"[a-zàèéìòù0-9]{4,}", (t or "").lower()) if w not in PAROLE_VUOTE]


class Diario:
    def __init__(self, path):
        self.path = path
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.executescript("""
        pragma journal_mode=wal;
        create table if not exists eventi (id integer primary key, ts real, giorno text, chi text, tipo text,
            testo text, file text, consolidato integer default 0);
        create table if not exists sensazioni (id integer primary key, ts real, evento_id integer, valenza real,
            fonte text);
        create table if not exists ricordi (id integer primary key, giorno text, inizio real, fine real, tipo text,
            riassunto text, parole text, importanza real, sepolto integer default 0, testo_zip blob,
            richiami integer default 0);
        create table if not exists notti (giorno text, ts real, episodi integer, lezioni integer, sepolti integer,
            secondi real);
        """)

    def q(self, sql, args=(), uno=False):
        with self.lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur.fetchone() if uno else cur.fetchall()

    def evento(self, chi, tipo, testo, file=None):
        with self.lock:
            cur = self.db.execute("insert into eventi (ts, giorno, chi, tipo, testo, file) values (?,?,?,?,?,?)",
                                  (time.time(), oggi(), chi, tipo, testo, file))
            self.db.commit()
            return cur.lastrowid

    def sensazione(self, evento_id, valenza, fonte="utente"):
        self.q("insert into sensazioni (ts, evento_id, valenza, fonte) values (?,?,?,?)",
               (time.time(), evento_id, valenza, fonte))

    def recenti(self, n=12):
        r = self.q("select id, chi, tipo, testo, file from eventi where giorno=? and consolidato=0 and tipo in ('testo','immagine',"
                   "'schermo','webcam') order by id desc limit ?", (oggi(), n))
        return list(reversed(r))

    def richiama(self, domanda, k=3):
        """La domanda SCEGLIE i ricordi (per parole in comune); i sepolti si riesumano solo con indizio forte."""
        p = set(parole(domanda))
        if not p:
            return []
        voti = []
        for rid, tipo, riass, pw, imp, sep in self.q(
                "select id, tipo, riassunto, parole, importanza, sepolto from ricordi where tipo='episodio'"):
            comuni = len(p & set((pw or "").split()))
            if comuni == 0 or (sep and comuni < 2):
                continue
            voti.append((comuni + 0.1 * imp, rid, riass, sep))
        voti.sort(reverse=True)
        out = []
        for _, rid, riass, sep in voti[:k]:
            if sep:  # riesumazione: torna attivo (risparmio)
                self.q("update ricordi set sepolto=0 where id=?", (rid,))
            self.q("update ricordi set richiami=richiami+1 where id=?", (rid,))
            out.append(riass)
        return out

    def lezioni(self, n=5):
        return [r[0] for r in self.q("select riassunto from ricordi where tipo='lezione' and sepolto=0 "
                                     "order by importanza desc, fine desc limit ?", (n,))]

    def stato(self):
        g = oggi()
        return dict(giorno=g,
                    eventi_oggi=self.q("select count(*) from eventi where giorno=?", (g,), True)[0],
                    da_consolidare=self.q("select count(*) from eventi where consolidato=0", (), True)[0],
                    ricordi=self.q("select count(*) from ricordi where tipo='episodio' and sepolto=0", (), True)[0],
                    sepolti=self.q("select count(*) from ricordi where sepolto=1", (), True)[0],
                    lezioni=self.q("select count(*) from ricordi where tipo='lezione'", (), True)[0],
                    sensazioni=self.q("select count(*) from sensazioni", (), True)[0],
                    ultima_notte=(self.q("select giorno, ts from notti order by ts desc limit 1", (), True) or [None])[0])

    def comprimi(self, t):
        return zlib.compress(t.encode("utf-8"), 9)
