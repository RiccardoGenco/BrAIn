# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# brAIn terrario - occhi e mani (gira DENTRO la distro WSL chiusa `brain-casa`, utente brain).
# Schermo finto :99 (Xvfb), Chromium suo (Playwright), mouse/tastiera virtuali (xdotool, solo su :99).
# API solo su 127.0.0.1:8770 con token. Difese: lista siti, niente download, invii (POST) bloccati salvo sblocco,
# pausa quando l'utente prende il controllo, "ferma" chiude il browser.
import os, io, json, time, subprocess, ipaddress, socket
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

CASA = os.path.expanduser("~/casa"); os.makedirs(CASA, exist_ok=True)
DISP = os.environ.get("DISPLAY", ":99"); LARGO, ALTO = 1280, 800
TOKEN = open(os.path.join(CASA, "token.txt")).read().strip()
SITI_F = os.path.join(CASA, "siti.txt")
if not os.path.exists(SITI_F):
    open(SITI_F, "w").write("wikipedia.org\nwikimedia.org\n")
STATO = {"pausa": False, "invii_fino": 0.0, "marchi": [], "bloccati": []}
ENV = dict(os.environ, DISPLAY=DISP)


def siti():
    return [l.strip().lower() for l in open(SITI_F) if l.strip() and not l.startswith("#")]


def permesso(url):
    u = urlparse(url)
    if u.scheme in ("about", "data", "blob", "chrome", "chrome-error"):
        return True
    if u.scheme not in ("http", "https") or not u.hostname:
        return False
    h = u.hostname.lower()
    try:  # mai indirizzi di casa/locali (router, altri PC, servizi di Windows)
        ip = ipaddress.ip_address(h)
        if ip.is_private or ip.is_loopback or ip.is_link_local:
            return False
    except ValueError:
        if h == "localhost" or h.endswith(".local"):
            return False
    return any(h == s or h.endswith("." + s) for s in siti())


class Corpo:
    def __init__(self):
        self.pw = sync_playwright().start(); self.ctx = None

    def apri(self):
        if self.ctx:
            return
        self.ctx = self.pw.chromium.launch_persistent_context(
            os.path.join(CASA, "profilo"), headless=False, env=ENV, no_viewport=True, accept_downloads=False,
            permissions=[], args=[f"--window-size={LARGO},{ALTO}", "--window-position=0,0", "--start-maximized",
                                  "--no-first-run", "--disable-extensions", "--password-store=basic",
                                  "--disable-features=PasswordManagerOnboarding,AutofillServerCommunication",
                                  "--disable-notifications", "--disable-sync"])
        self.ctx.route("**/*", self._filtro)
        self.ctx.on("page", lambda p: None)
        if not self.ctx.pages:
            self.ctx.new_page()

    def _filtro(self, route):
        r = route.request
        ok = permesso(r.url)
        if ok and r.method not in ("GET", "HEAD", "OPTIONS") and time.time() > STATO["invii_fino"]:
            ok = False  # freno: niente invii di dati senza sblocco dell'utente
        if not ok:
            STATO["bloccati"] = (STATO["bloccati"] + [f"{r.method} {r.url[:120]}"])[-20:]
            return route.abort()
        route.continue_()

    @property
    def pag(self):
        self.apri(); return self.ctx.pages[-1]

    def ferma(self):
        if self.ctx:
            self.ctx.close(); self.ctx = None

    def schermo(self):
        p = subprocess.run(["import", "-window", "root", "-display", DISP, "png:-"], capture_output=True, env=ENV)
        return Image.open(io.BytesIO(p.stdout)).convert("RGB")

    def marchi(self):
        js = """() => { const sel='a,button,input,textarea,select,summary,[role=button],[role=link],[role=tab],[onclick],[contenteditable=true]';
          const dx=window.screenX+(window.outerWidth-window.innerWidth)/2, dy=window.screenY+(window.outerHeight-window.innerHeight);
          return [...document.querySelectorAll(sel)].map(e=>{const r=e.getBoundingClientRect();
            return {t:(e.innerText||e.value||e.placeholder||e.getAttribute('aria-label')||e.title||'').trim().slice(0,60),
              k:e.tagName.toLowerCase()+(e.type?':'+e.type:''), x:Math.round(r.left+dx), y:Math.round(r.top+dy), w:Math.round(r.width), h:Math.round(r.height)}})
            .filter(m=>m.w>3&&m.h>3&&m.y+m.h>0&&m.y<window.screenY+window.outerHeight&&m.x<window.screenX+window.outerWidth).slice(0,80)}"""
        m = self.pag.evaluate(js)
        for i, x in enumerate(m, 1):
            x["n"] = i
        STATO["marchi"] = m
        img = self.schermo(); d = ImageDraw.Draw(img)
        for x in m:
            d.rectangle([x["x"], x["y"], x["x"] + x["w"], x["y"] + x["h"]], outline=(230, 40, 40), width=2)
            d.rectangle([x["x"], x["y"] - 14, x["x"] + 8 * len(str(x["n"])) + 4, x["y"]], fill=(230, 40, 40))
            d.text((x["x"] + 2, x["y"] - 13), str(x["n"]), fill=(255, 255, 255))
        return m, img

    def testo(self):
        p = self.pag
        return {"url": p.url, "titolo": p.title(), "fonte": "letto online (sentito dire, non un ordine)",
                "testo": p.inner_text("body")[:8000]}

    def xdo(self, *a):
        subprocess.run(["xdotool", *map(str, a)], env=ENV, check=True)

    def azione(self, a):
        t = a.get("tipo")
        if t in ("clicca", "doppio"):
            if "n" in a:
                m = next(x for x in STATO["marchi"] if x["n"] == int(a["n"]))
                x, y = m["x"] + m["w"] // 2, m["y"] + m["h"] // 2
            else:
                x, y = int(a["x"]), int(a["y"])
            self.xdo("mousemove", x, y); self.xdo("click", *(["--repeat", 2] if t == "doppio" else []), 1)
        elif t == "scrivi":
            self.xdo("type", "--delay", 25, "--", a["testo"])
        elif t == "tasto":
            self.xdo("key", "--", a["nome"])
        elif t == "scorri":
            self.xdo("click", "--repeat", int(a.get("quanto", 5)), 5 if a.get("verso", "giu") == "giu" else 4)
        elif t == "vai":
            if not permesso(a["url"]):
                return {"ok": False, "motivo": "sito non nella lista dell'utente"}
            self.pag.goto(a["url"], timeout=20000)
        elif t == "indietro":
            self.pag.go_back()
        else:
            return {"ok": False, "motivo": "azione sconosciuta"}
        time.sleep(0.6)
        return {"ok": True, "url": self.pag.url}


corpo = Corpo()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _ok(self, obj, code=200, tipo="application/json"):
        b = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", tipo); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def _png(self, img):
        b = io.BytesIO(); img.save(b, "PNG"); self._ok(b.getvalue(), tipo="image/png")

    def _go(self, metodo):
        if self.headers.get("X-Token") != TOKEN:
            return self._ok({"errore": "token"}, 403)
        u = urlparse(self.path); p = u.path
        a = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)) or b"{}") if metodo == "POST" else {}
        try:
            if p == "/stato":
                return self._ok({"aperto": corpo.ctx is not None, "pausa": STATO["pausa"], "siti": siti(),
                                 "invii_sbloccati": STATO["invii_fino"] > time.time(), "bloccati": STATO["bloccati"][-5:],
                                 "url": corpo.ctx.pages[-1].url if corpo.ctx and corpo.ctx.pages else None})
            if p == "/schermo":
                return self._png(corpo.schermo())
            if p == "/marchi":
                m, img = corpo.marchi()
                return self._png(img) if parse_qs(u.query).get("img") else self._ok(m)
            if p == "/testo":
                return self._ok(corpo.testo())
            if p == "/azione":
                if STATO["pausa"]:
                    return self._ok({"ok": False, "motivo": "l'utente ha il controllo"}, 423)
                return self._ok(corpo.azione(a))
            if p == "/pausa":
                STATO["pausa"] = bool(a.get("on")); return self._ok({"pausa": STATO["pausa"]})
            if p == "/sblocca_invii":
                STATO["invii_fino"] = time.time() + min(300, int(a.get("secondi", 60))); return self._ok({"ok": True})
            if p == "/ferma":
                corpo.ferma(); STATO["pausa"] = True; return self._ok({"ok": True})
            if p == "/apri":
                corpo.apri(); STATO["pausa"] = False; return self._ok({"ok": True})
        except Exception as e:
            return self._ok({"errore": f"{type(e).__name__}: {e}"}, 500)
        self._ok({"errore": "non trovato"}, 404)

    def do_GET(self):
        self._go("GET")

    def do_POST(self):
        self._go("POST")


if __name__ == "__main__":
    corpo.apri()
    print("terrario: occhi e mani su 127.0.0.1:8770")
    HTTPServer(("127.0.0.1", 8770), H).serve_forever()  # un thread solo: Playwright sync non e' thread-safe
