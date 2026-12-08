# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# brAIn v0 - server locale: python server.py  (solo 127.0.0.1, con token). BRAIN_FINTO=1 per provarlo senza modello.
import os, sys, json, base64, io, time, secrets, threading, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, QUI)
from memoria import Diario, oggi
from cervello import Corteccia
import notte as notte_mod

DATI = os.environ.get("BRAIN_DATI", os.path.join(QUI, "dati"))
os.makedirs(os.path.join(DATI, "doni"), exist_ok=True)
PORTA = int(os.environ.get("BRAIN_PORTA", "8765"))
tok_path = os.path.join(DATI, "token.txt")
if not os.path.exists(tok_path):
    open(tok_path, "w").write(secrets.token_urlsafe(16))
TOKEN = open(tok_path).read().strip()

diario = Diario(os.path.join(DATI, "diario.db"))
corteccia = Corteccia()
if os.environ.get("BRAIN_PESI") == "1" and not corteccia.finto:  # la corteccia si sveglia con cio' che ha imparato
    import notte_pesi
    _carica = corteccia.carica
    corteccia.carica = lambda: (_carica(), notte_pesi.applica(corteccia, os.path.join(DATI, "corteccia_lora")))
STATO = {"fase": "sveglio"}  # sveglio | dorme | pensa
LOG = os.path.join(DATI, "log"); os.makedirs(LOG, exist_ok=True)


def registra(tipo, **kw):
    """Log per analizzarlo insieme: un file JSONL al giorno in dati/log/ (leggibile con leggi_log.py)."""
    riga = dict(ora=time.strftime("%Y-%m-%d %H:%M:%S"), tipo=tipo, **kw)
    try:
        import torch
        if torch.cuda.is_available():
            riga["vram_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    except Exception:
        pass
    with open(os.path.join(LOG, time.strftime("%Y-%m-%d") + ".jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(riga, ensure_ascii=False) + "\n")

IDENTITA = ("Sei brAIn, una mente artificiale giovane che vive sul PC del suo utente. Parli in italiano, in modo breve, "
            "sincero e curioso. Impari solo da cio' che vivi: se non ricordi qualcosa, dillo senza inventare. "
            "Quando ricevi un'immagine descrivi solo cio' che vedi, senza interpretarla ne' aggiungere significati.")


def sistema(domanda, traccia=None):
    traccia = traccia if traccia is not None else {}
    s = [IDENTITA]
    lez = diario.lezioni()
    traccia["lezioni"] = lez
    if lez:
        s.append("Cose che hai imparato nelle notti passate:\n" + "\n".join("- " + l for l in lez))
    ric = diario.richiama(domanda)
    traccia["ricordi_richiamati"] = ric
    if ric:
        s.append("Ricordi che questa frase ti riporta alla mente (vissuti da te):\n" + "\n".join("- " + r for r in ric))
    # sensazioni di oggi: colorano subito il comportamento, prima del sonno
    fb = diario.q("select s.valenza, e.testo from sensazioni s join eventi e on e.id=s.evento_id "
                  "where e.giorno=? order by s.id desc limit 4", (oggi(),))
    traccia["sensazioni_oggi"] = [(v, t[:160]) for v, t in fb]
    if fb:
        s.append("Oggi l'utente ha reagito cosi' alle tue risposte:\n" + "\n".join(
            ("- gli e' piaciuta: " if v > 0 else "- non gli e' piaciuta: ") + t[:160] for v, t in fb))
    return "\n\n".join(s)


def chat(dati):
    testo = (dati.get("testo") or "").strip()
    img, fonte = None, dati.get("fonte") or "immagine"
    if dati.get("immagine_b64"):
        from PIL import Image
        raw = base64.b64decode(dati["immagine_b64"].split(",")[-1])
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img.thumbnail((896, 896))
        nome = f"{int(time.time()*1000)}_{fonte}.jpg"
        img.save(os.path.join(DATI, "doni", nome), quality=85)
        diario.evento("utente", fonte if fonte in ("schermo", "webcam") else "immagine", testo or "(immagine)", nome)
    if testo and img is None:
        diario.evento("utente", "testo", testo)
    storia = [("assistant" if chi == "brain" else "user",
               t + (" [mi hai mostrato un'immagine]" if f and chi != "brain" else ""))
              for _, chi, tipo, t, f in diario.recenti(12)]
    if storia and img is not None:
        storia[-1] = ("user", testo or "Guarda questa immagine. Cosa vedi?")
    STATO["fase"] = "pensa"
    traccia, t0 = {}, time.time()
    era_in_gpu = corteccia.sveglia
    try:
        risposta = corteccia.rispondi(sistema(testo, traccia), storia or [("user", testo)], img)
    finally:
        STATO["fase"] = "sveglio"
    eid = diario.evento("brain", "testo", risposta)
    registra("chat", evento_id=eid, domanda=testo, immagine=(fonte if img is not None else None),
             turni_in_memoria_di_lavoro=len(storia), secondi=round(time.time() - t0, 1),
             caricato_modello=not era_in_gpu, risposta=risposta, parole_risposta=len(risposta.split()), **traccia)
    return {"risposta": risposta, "evento_id": eid}


# --- Terrario: il browser suo, dentro la distro WSL chiusa brain-casa (servizio occhi_mani.py su 127.0.0.1:8770)
import urllib.request, urllib.error
TERR = os.environ.get("BRAIN_TERRARIO", "http://127.0.0.1:8770")
PRIV = os.path.join(DATI, "privati.txt")  # dati personali dell'utente, uno per riga: brAIn non li scrive mai online


def terrario(path, dati=None):
    req = urllib.request.Request(TERR + path, data=None if dati is None else json.dumps(dati).encode(),
                                 headers={"X-Token": TOKEN, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            return r.read(), r.headers.get("Content-Type", "application/json")
    except urllib.error.HTTPError as e:
        return e.read(), "application/json"
    except Exception as e:
        return json.dumps({"errore": f"terrario spento? {type(e).__name__}"}).encode(), "application/json"


def freno(azione):
    """Freno nel codice (non nel modello): brAIn non scrive online i dati dell'utente."""
    if azione.get("tipo") != "scrivi" or not os.path.exists(PRIV):
        return None
    t = azione.get("testo", "").lower()
    for riga in open(PRIV, encoding="utf-8"):
        r = riga.strip().lower()
        if len(r) >= 3 and r in t:
            return "il testo contiene un dato personale dell'utente: serve il suo permesso"
    return None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _ok(self, obj, code=200, tipo="application/json"):
        b = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", tipo + ("; charset=utf-8" if "json" in tipo or "html" in tipo else ""))
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _auth(self):
        u = urlparse(self.path)
        t = parse_qs(u.query).get("t", [None])[0] or self.headers.get("X-Token")
        if t != TOKEN:
            self._ok({"errore": "token mancante"}, 403)
            return None
        return u

    def do_GET(self):
        u = self._auth()
        if not u:
            return
        if u.path == "/":
            return self._ok(open(os.path.join(QUI, "static", "index.html"), "rb").read(), tipo="text/html")
        if u.path == "/api/stato":
            return self._ok(dict(diario.stato(), fase=STATO["fase"], corteccia_in_gpu=corteccia.m is not None,
                                 finto=corteccia.finto))
        if u.path == "/api/diario":
            n = int(parse_qs(u.query).get("n", ["30"])[0])
            ev = diario.q("select id, ts, chi, tipo, testo, file from eventi order by id desc limit ?", (n,))
            ric = diario.q("select id, giorno, tipo, riassunto, importanza, sepolto, richiami from ricordi "
                           "order by id desc limit ?", (n,))
            return self._ok({"eventi": ev, "ricordi": ric})
        if u.path in ("/api/terrario/stato", "/api/terrario/schermo", "/api/terrario/marchi", "/api/terrario/testo"):
            b, tipo = terrario(u.path[len("/api/terrario"):] + ("?img=1" if "img" in u.query else ""))
            return self._ok(b, tipo=tipo.split(";")[0])
        if u.path.startswith("/doni/"):
            p = os.path.join(DATI, "doni", os.path.basename(u.path))
            if os.path.exists(p):
                return self._ok(open(p, "rb").read(), tipo="image/jpeg")
        self._ok({"errore": "non trovato"}, 404)

    def do_POST(self):
        u = self._auth()
        if not u:
            return
        n = int(self.headers.get("Content-Length", 0))
        dati = json.loads(self.rfile.read(n) or b"{}") if n else {}
        try:
            if u.path == "/api/chat":
                if STATO["fase"] == "dorme":
                    return self._ok({"risposta": "(sta dormendo: riprova dopo la notte)", "evento_id": None})
                return self._ok(chat(dati))
            if u.path == "/api/feedback":
                diario.sensazione(int(dati["evento_id"]), float(dati["valenza"]))
                r = diario.q("select testo from eventi where id=?", (int(dati["evento_id"]),), True)
                registra("sensazione", evento_id=int(dati["evento_id"]), valenza=float(dati["valenza"]),
                         risposta=(r[0][:300] if r else None))
                return self._ok({"ok": True})
            if u.path == "/api/gpu":
                (corteccia.scarica if dati.get("azione") == "libera" else corteccia.carica)()
                registra("gpu", azione=dati.get("azione"))
                return self._ok({"corteccia_in_gpu": corteccia.m is not None})
            if u.path.startswith("/api/terrario/"):
                sub = u.path[len("/api/terrario"):]
                if sub == "/azione" and freno(dati):
                    registra("terrario_freno", azione=dati, motivo=freno(dati))
                    return self._ok({"ok": False, "motivo": freno(dati)}, 423)
                b, tipo = terrario(sub, dati)
                registra("terrario", comando=sub, dati=dati, esito=b[:300].decode("utf-8", "replace"))
                return self._ok(b, tipo=tipo.split(";")[0])
            if u.path == "/api/notte":
                STATO["fase"] = "dorme"
                try:
                    rep = notte_mod.dormi(diario, corteccia)
                    nuovi = diario.q("select tipo, riassunto, importanza from ricordi order by id desc limit ?",
                                     (rep["episodi"] + rep["lezioni"],))
                    registra("notte", **{k: v for k, v in rep.items() if k != "stato"},
                             ricordi_nuovi=[dict(tipo=t, testo=r, importanza=round(i or 0, 2)) for t, r, i in nuovi])
                finally:
                    STATO["fase"] = "sveglio"
                return self._ok(rep)
        except Exception as e:
            STATO["fase"] = "sveglio"
            return self._ok({"errore": f"{type(e).__name__}: {e}"}, 500)
        self._ok({"errore": "non trovato"}, 404)


if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORTA}/?t={TOKEN}"
    registra("avvio", finto=corteccia.finto, porta=PORTA)
    print("brAIn e' sveglio:", url, "(modello finto)" if corteccia.finto else "")
    if os.environ.get("BRAIN_NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    ThreadingHTTPServer(("127.0.0.1", PORTA), H).serve_forever()
