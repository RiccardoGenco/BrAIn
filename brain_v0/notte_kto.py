# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# brAIn v0 - la corteccia che impara di notte dai 👍/👎 (metodo B6 v3, docs/experiments/E11_taste_overnight.md).
# Ogni notte: KTO sulle risposte di brAIn che hanno ricevuto una sensazione (nuove + ripasso prioritario dei 👍 passati),
# ancora KL alle risposte del modello base, 1 epoca, rollback se la deriva di controllo supera 0.05.
# Al risveglio la LoRA (4.7 MB, dati/corteccia_kto/lora) si rimette da sola sul modello. BRAIN_KTO=0 la spegne.
import os, sys, json, time, random

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, QUI); sys.path.insert(0, os.path.join(QUI, "b6"))
DATI = os.environ.get("BRAIN_DATI", os.path.join(QUI, "dati"))
CARTELLA = os.path.join(DATI, "corteccia_kto")
ATTIVA = os.environ.get("BRAIN_KTO", "1") == "1"
LR, KL_MAX, TETTO_RIPASSO, MAX_USO, MIN_ETICHETTE = 1e-4, 0.05, 48, 3, 4


def applica(c, cartella=CARTELLA):
    """Mette la LoRA imparata sul modello appena caricato (non chiama mai c.carica)."""
    if not ATTIVA or c.finto or c.m is None or hasattr(c.m, "peft_config"):
        return False
    p = os.path.join(cartella, "lora")
    if not os.path.exists(os.path.join(p, "adapter_config.json")):
        return False
    from peft import PeftModel
    c.m = PeftModel.from_pretrained(c.m, p, is_trainable=True).eval()
    return True


def _aggancia():
    """Ogni volta che la corteccia si carica (avvio, dopo 'Libera GPU') riprende la LoRA. Nessuna modifica a server.py."""
    import cervello
    if getattr(cervello.Corteccia.carica, "_kto", False):
        return
    orig = cervello.Corteccia.carica

    def carica(self):
        orig(self)
        try:
            applica(self)
        except Exception as e:  # la chat deve funzionare comunque
            self.errore = f"LoRA KTO non applicata: {type(e).__name__}: {e}"
    carica._kto = True
    cervello.Corteccia.carica = carica


if ATTIVA:
    _aggancia()


def _stato(cartella):
    try:
        return json.load(open(os.path.join(cartella, "stato.json"), encoding="utf-8"))
    except Exception:
        return {"ultima_sensazione": 0, "uso": {}, "notti": 0}


def _etichette_nuove(diario, dopo):
    """(id_sens, evento, domanda, risposta, buona, fonte) per le risposte di brAIn con una sensazione dopo l'ultima notte.
    Solo tipo 'testo' (parole generate da brAIn): scacchi/permessi sono riassunti scritti dal codice, non si imparano qui."""
    righe = diario.q("select s.id, s.evento_id, s.valenza, coalesce(s.fonte,''), e.testo from sensazioni s "
                     "join eventi e on e.id=s.evento_id where e.chi='brain' and e.tipo='testo' and s.id>? order by s.id", (dopo,))
    ultima, per_evento = dopo, {}
    for sid, eid, v, fonte, risp in righe:
        ultima = max(ultima, sid)
        if v is None or v == 0 or not (risp or "").strip():
            continue
        dom = diario.q("select testo from eventi where chi<>'brain' and id<? order by id desc limit 1", (eid,), True)
        if dom and (dom[0] or "").strip():
            per_evento[eid] = (eid, dom[0], risp, v > 0, fonte)  # vale l'ultima sensazione data a quella risposta
    return ultima, list(per_evento.values())


def _bilancia(lab, rng):
    """Tutti i 👍; i 👎 delle stesse domande; altri 👎 a caso fino a 3 per ogni 👍 (minimo 24). Come B6 v3."""
    su = [x for x in lab if x[3]]
    dsu = {x[1] for x in su}
    giu = [x for x in lab if not x[3]]
    scelti = [x for x in giu if x[1] in dsu]
    resto = [x for x in giu if x[1] not in dsu]; rng.shuffle(resto)
    return su + scelti + resto[:max(0, max(24, 3 * len(su)) - len(scelti))]


def _ripasso(cartella, stato, rng):
    """Ripasso prioritario: i 👍 passati (al massimo 3 volte ciascuno) + altrettanti 👎, con un tetto di 48."""
    try:
        passati = [json.loads(l) for l in open(os.path.join(cartella, "etichette.jsonl"), encoding="utf-8")]
    except Exception:
        return []
    su = [x for x in passati if x["buona"] and stato["uso"].get(str(x["evento"]), 0) < MAX_USO]
    rng.shuffle(su); su = su[:TETTO_RIPASSO // 2]
    for x in su:
        stato["uso"][str(x["evento"])] = stato["uso"].get(str(x["evento"]), 0) + 1
    giu = [x for x in passati if not x["buona"]]; rng.shuffle(giu)
    return [(x["evento"], x["domanda"], x["risposta"], True, x["fonte"]) for x in su] + \
           [(x["evento"], x["domanda"], x["risposta"], False, x["fonte"]) for x in giu[:len(su)]]


def _ancore(c, cartella):
    """Risposte del modello base a domande neutre: generate una volta sola (adapter spento) e poi riusate."""
    p = os.path.join(cartella, "ancore.json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    import comune as K
    dom = K.prompts(K.T_ANCORA[:14], seme=97, spiegami=0.0)
    m = c.m
    ctx = m.disable_adapter() if hasattr(m, "peft_config") else _Nulla()
    with ctx:
        coppie = [(d, K.genera(c, d, maxnew=200)[0][0]) for d in dom]
    a = {"ancora": coppie[:8], "controllo": coppie[8:]}
    json.dump(a, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    return a


class _Nulla:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def dormi_kto(diario, corteccia, cartella=CARTELLA, seme=None):
    """Una notte di apprendimento. Ritorna un resoconto (va nel log della notte)."""
    t0 = time.time()
    if not ATTIVA:
        return {"fatto": False, "motivo": "BRAIN_KTO=0"}
    if corteccia is None or corteccia.finto:
        return {"fatto": False, "motivo": "corteccia finta"}
    os.makedirs(cartella, exist_ok=True)
    stato = _stato(cartella)
    ultima, nuove = _etichette_nuove(diario, stato["ultima_sensazione"])
    rng = random.Random(stato["notti"] if seme is None else seme)
    if len(nuove) < MIN_ETICHETTE and not any(x[3] for x in nuove):
        stato["ultima_sensazione"] = stato["ultima_sensazione"]  # le poche etichette restano per la prossima notte
        return {"fatto": False, "motivo": f"troppo poche sensazioni nuove ({len(nuove)}, servono {MIN_ETICHETTE} o un 👍)"}
    import torch
    import comune as K
    corteccia.carica()  # con l'aggancio, la LoRA delle notti passate e' gia' sopra
    with corteccia.lock:
        c = corteccia
        if not hasattr(c.m, "peft_config"):
            K.con_lora(c, seme=0)
        for n, p in c.m.named_parameters():
            p.requires_grad = "lora_" in n
        a = _ancore(c, cartella)
        anc = [tuple(x) for x in a["ancora"]]; ctrl = [tuple(x) for x in a["controllo"]]
        lab = _bilancia(nuove, rng)
        rip = _ripasso(cartella, stato, rng)
        esempi = [(d, r, b) for _, d, r, b, _ in lab + rip]
        salva = {n: p.detach().clone() for n, p in c.m.named_parameters() if "lora_" in n}
        info = K.notte(c, esempi, anc, LR, seme=stato["notti"])
        kl = K.kl_controllo(c, ctrl)
        rollback = kl > KL_MAX
        if rollback:
            with torch.no_grad():
                for n, p in c.m.named_parameters():
                    if n in salva:
                        p.data.copy_(salva[n])
        else:
            c.m.save_pretrained(os.path.join(cartella, "lora"))
        c.m.eval()
    with open(os.path.join(cartella, "etichette.jsonl"), "a", encoding="utf-8") as f:
        for eid, d, r, b, fonte in nuove:
            f.write(json.dumps(dict(evento=eid, domanda=d, risposta=r, buona=b, fonte=fonte), ensure_ascii=False) + "\n")
    stato["ultima_sensazione"] = ultima; stato["notti"] += 1
    json.dump(stato, open(os.path.join(cartella, "stato.json"), "w", encoding="utf-8"))
    fonti = {}
    for x in nuove:
        fonti[x[4] or "?"] = fonti.get(x[4] or "?", 0) + 1
    return dict(fatto=True, nuove=len(nuove), pollici_su=sum(x[3] for x in nuove), fonti=fonti, usate=len(lab),
                ripasso=len(rip), kl_controllo=round(kl, 4), rollback=rollback, minuti=round((time.time() - t0) / 60, 1),
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()})
