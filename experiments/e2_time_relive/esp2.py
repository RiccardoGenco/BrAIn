# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Esperimento 2: sonno "in molte forme", ripasso del vecchio, orologio interno.

Condizioni (una "notte" = un solo LoRA che consolida tutti e 5 i diari):
  C0      nessun sonno
  A       sonno come nell'esperimento 1 (racconti + "subito dopo/prima")
  B       sonno in molte forme (prima/dopo, chi viene prima, posizione, a ritroso...)
          + ripasso di testo generato dal modello stesso prima del sonno
  B_CLOCK B + orologio interno: durante il sonno il LoRA impara a scrivere il
          momento di ogni evento lungo una DIREZIONE FISSA e casuale dello strato
          centrale. Il lettore e' solo 2 numeri (scala e offset): non puo' imparare
          a memoria le date, quindi se l'ordine si legge e' scritto nei pesi di Qwen.

Test principali usano eventi RIFORMULATI con parole mai viste nel sonno e
domande con formulazioni mai viste.
Uso: python esp2.py [--model 0.6B|1.7B] [--seeds 0 1] [--conds C0 A B B_CLOCK]
"""
import argparse, itertools, json, math, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from brain_log import RunLog

MODELS = {"0.6B": r"models/Qwen3-0.6B",
          "1.7B": r"models/Qwen3-1.7B"}
DEV = "cuda"

# ------------------------------------------------------------------ dati (stessi diari dell'esperimento 1)
DIARI = [
    ("il 3 marzo",   ["ho finito l'aceto", "ho comprato il sale", "ho fatto una passeggiata", "sono rientrato a casa"]),
    ("il 9 aprile",  ["sono rientrato a casa", "ho finito l'aceto", "ho fatto una passeggiata", "ho comprato il sale"]),
    ("il 17 maggio", ["ho cucito un bottone", "ho chiamato mia zia", "ho innaffiato il basilico", "ho ascoltato un disco jazz"]),
    ("il 2 giugno",  ["ho chiamato mia zia", "ho portato fuori la spazzatura", "ho cucinato una torta", "ho ascoltato un disco jazz"]),
    ("il 21 luglio", ["ho letto il giornale", "ho spolverato la libreria", "ho riparato la bicicletta", "ho ascoltato un disco jazz"]),
]
# Riformulazioni con parole diverse: MAI usate nel sonno, solo nei test.
PARAFRASI = {
    "ho finito l'aceto": "è rimasta vuota la bottiglia di condimento acido",
    "ho comprato il sale": "ho preso un pacco di cloruro di sodio al negozio",
    "ho fatto una passeggiata": "sono uscito a camminare un po' all'aperto",
    "sono rientrato a casa": "sono tornato nel mio appartamento",
    "ho cucito un bottone": "ho riattaccato un tondino alla giacca con ago e filo",
    "ho chiamato mia zia": "ho telefonato alla sorella di mia madre",
    "ho innaffiato il basilico": "ho dato acqua alla piantina aromatica sul balcone",
    "ho ascoltato un disco jazz": "ho messo su un vinile di Coltrane",
    "ho portato fuori la spazzatura": "ho buttato i rifiuti nel cassonetto",
    "ho cucinato una torta": "ho sfornato un dolce",
    "ho letto il giornale": "ho sfogliato il quotidiano",
    "ho spolverato la libreria": "ho tolto la polvere dagli scaffali dei volumi",
    "ho riparato la bicicletta": "ho aggiustato la mia due ruote a pedali",
}
# Varianti di superficie usate NEL SONNO (v2): servono a staccare il ricordo dalle parole.
# Sono diverse dalle PARAFRASI di test, che restano mai viste.
VARIANTI_SONNO = {
    "ho finito l'aceto": ["l'aceto è terminato", "non c'era più aceto in dispensa"],
    "ho comprato il sale": ["ho acquistato del sale", "sono andato a prendere il sale al supermercato"],
    "ho fatto una passeggiata": ["ho fatto un giro a piedi", "sono andato a passeggiare nel parco"],
    "sono rientrato a casa": ["sono tornato a casa", "ho rimesso piede in casa"],
    "ho cucito un bottone": ["ho attaccato un bottone", "ho sistemato un bottone della camicia"],
    "ho chiamato mia zia": ["ho sentito mia zia al telefono", "ho fatto una telefonata alla zia"],
    "ho innaffiato il basilico": ["ho bagnato il basilico", "ho annaffiato il vaso di basilico"],
    "ho ascoltato un disco jazz": ["ho sentito un album jazz", "ho fatto girare un disco di musica jazz"],
    "ho portato fuori la spazzatura": ["ho portato giù l'immondizia", "ho svuotato il secchio della spazzatura"],
    "ho cucinato una torta": ["ho preparato una torta", "ho impastato e cotto una torta"],
    "ho letto il giornale": ["ho dato un'occhiata al giornale", "ho letto le notizie sul giornale"],
    "ho spolverato la libreria": ["ho pulito la libreria", "ho passato il panno sulla libreria"],
    "ho riparato la bicicletta": ["ho sistemato la bicicletta", "ho cambiato la camera d'aria della bicicletta"],
}
VARIANTI = True   # impostato da --no-varianti per riprodurre la v1
MICRO = 2               # esempi per micro-batch (accumulo del gradiente fino a 8)
REPLAY_PER_BATCH = 4  # v1: 2 su 8; v2: 4 su 8 (la perplessita' raddoppiava)

def surface(e, rng):
    """Una forma qualsiasi dell'evento: originale o una variante del sonno."""
    return rng.choice([e] + VARIANTI_SONNO[e]) if VARIANTI else e

REPLAY_PROMPTS = [
    "Spiega in due frasi come funziona la fotosintesi.", "Dammi una ricetta veloce per la pasta al pomodoro.",
    "Qual è la capitale della Spagna e cosa si può visitare?", "Scrivi una breve poesia sul mare.",
    "Come si calcola l'area di un cerchio?", "Cos'è un numero primo? Fai un esempio.",
    "Descrivi in breve la Rivoluzione francese.", "Che differenza c'è tra un virus e un batterio?",
    "Suggerisci tre modi per risparmiare energia in casa.", "Spiega cos'è la gravità a un bambino.",
    "What is the tallest mountain in the world?", "Explain what a computer program is in two sentences.",
    "Come si scrive una lettera formale?", "Quali sono i colori dell'arcobaleno?",
    "Perché il cielo è blu?", "Racconta una breve favola con un gatto.",
    "Che cos'è l'inflazione?", "Come si coltivano i pomodori sul balcone?",
    "Elenca quattro strumenti musicali a corda.", "Che cosa fa il cuore nel corpo umano?",
    "Translate 'good morning' into French and Spanish.", "Qual è la differenza tra meteo e clima?",
    "Come funziona un frigorifero?", "Dai un consiglio per dormire meglio.",
]
HEALTH = [
    "La capitale d'Italia è Roma, una città ricca di storia e di monumenti antichi.",
    "Per preparare la pasta bisogna portare l'acqua a ebollizione e poi aggiungere il sale.",
    "Il sole è una stella che si trova al centro del sistema solare.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "Le api raccolgono il nettare dei fiori e lo trasformano in miele.",
    "Dante Alighieri scrisse la Divina Commedia all'inizio del Trecento.",
    "Il treno per Milano parte dal binario tre alle otto e un quarto.",
    "The cat slept on the warm windowsill all afternoon.",
]
ORD = ["prima", "seconda", "terza", "quarta"]

def cap(s): return s[0].upper() + s[1:]

# ------------------------------------------------------------------ modello
class Ctx:
    def __init__(self, model_key):
        self.path = MODELS[model_key]
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.tok.padding_side = "left"
        self.base = AutoModelForCausalLM.from_pretrained(self.path, dtype=torch.bfloat16).to(DEV).eval()
        self.layer = self.base.config.num_hidden_layers // 2
        g = torch.Generator().manual_seed(777)
        u = torch.randn(self.base.config.hidden_size, generator=g)
        self.u = (u / u.norm()).to(DEV)          # direzione FISSA dell'orologio

    def chat(self, user, think=False):
        return self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=think)

    @torch.no_grad()
    def generate(self, model, prompts, n=90, bs=16):
        outs = []
        for i in range(0, len(prompts), bs):
            enc = self.tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
            o = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=self.tok.pad_token_id)
            outs += self.tok.batch_decode(o[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        return outs

    @torch.no_grad()
    def choice_lp(self, model, prompt, answers):
        """Log-prob media per token di ciascuna risposta dato il prompt."""
        p = self.tok(prompt, add_special_tokens=False).input_ids
        res = []
        for a in answers:
            s = self.tok(a, add_special_tokens=False).input_ids
            ids = torch.tensor([p + s], device=DEV)
            lp = model(input_ids=ids).logits[0, len(p) - 1:-1].float().log_softmax(-1)
            res.append(lp.gather(1, torch.tensor(s, device=DEV)[:, None]).mean().item())
        return res

    def event_feats(self, model, texts, grad=False):
        """Media dello stato nascosto allo strato centrale per ciascun testo."""
        self.tok.padding_side = "right"
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        self.tok.padding_side = "left"
        with torch.set_grad_enabled(grad):
            hs = model(**enc, output_hidden_states=True).hidden_states[self.layer]
        m = enc.attention_mask.unsqueeze(-1).to(hs.dtype)
        return ((hs * m).sum(1) / m.sum(1)).float()

    @torch.no_grad()
    def ppl(self, model):
        tot = 0.0
        for s in HEALTH:
            ids = self.tok(s, return_tensors="pt").input_ids.to(DEV)
            tot += model(input_ids=ids, labels=ids).loss.item()
        return math.exp(tot / len(HEALTH))

# ------------------------------------------------------------------ buffer e tempo
def build_buffer():
    """Buffer episodico: (giorno, indice giorno, posizione, evento, minuto). Tempo globale = giorno + posizione."""
    rng = random.Random(42); buf = []
    for d, (g, ev) in enumerate(DIARI):
        t = 8 * 60 + rng.randint(0, 60)
        for p, e in enumerate(ev):
            buf.append({"giorno": g, "d": d, "pos": p, "evento": e, "minuto": t, "tempo": d + p / 4})
            t += rng.randint(20, 120)
    return buf

def clock_text(g, e):
    return f"{cap(g)}: {e}."

# ------------------------------------------------------------------ dataset del sonno
def sleep_A(ctx):
    data = []
    for g, ev in DIARI:
        G = cap(g)
        racconti = [f"{G} prima {ev[0]}, poi {ev[1]}, dopo {ev[2]} e infine {ev[3]}.",
                    f"Ricordo bene {g}: per prima cosa {ev[0]}; subito dopo {ev[1]}; poi {ev[2]}; per ultima cosa {ev[3]}.",
                    f"{G}, in sequenza: 1) {ev[0]}; 2) {ev[1]}; 3) {ev[2]}; 4) {ev[3]}."]
        qs = [f"Cosa hai fatto {g}?", f"Raccontami {g}.", f"Com'è andata la giornata del {g[3:]}?"]
        data += [(ctx.chat(q), r) for q in qs for r in racconti]
        for a, b in zip(ev, ev[1:]):
            data.append((ctx.chat(f"{G}, cosa hai fatto subito dopo che {a}?"), f"Subito dopo {b}."))
            data.append((ctx.chat(f"{G}, cosa avevi fatto subito prima che {b}?"), f"Subito prima {a}."))
    return data

def sleep_B_extra(ctx, varianti=None):
    """Le stesse memorie in molte forme (come nella letteratura sull'iniezione di conoscenza)."""
    data = []; rng = random.Random(5)
    var = VARIANTI if varianti is None else varianti
    copie = [(g, [surface(e, rng) if var else e for e in ev]) for g, ev in DIARI for _ in range(3 if var else 1)]
    if var:   # il diario raccontato anche con parole diverse
        for g, ev in copie:
            data.append((ctx.chat(f"Cosa hai fatto {g}?"),
                         f"{cap(g)} prima {ev[0]}, poi {ev[1]}, dopo {ev[2]} e infine {ev[3]}."))
    for g, ev in copie:
        G = cap(g)
        data.append((ctx.chat(f"Ripercorri {g} al contrario, dall'ultima cosa alla prima."),
                     f"A ritroso: per ultima {ev[3]}; prima ancora {ev[2]}; prima ancora {ev[1]}; e all'inizio {ev[0]}."))
        for i, e in enumerate(ev):
            data.append((ctx.chat(f"Qual è stata la {ORD[i]} cosa che hai fatto {g}?"), f"La {ORD[i]} cosa: {e}."))
            data.append((ctx.chat(f"{G}, in che momento della giornata {e}?"),
                         f"È stata la {ORD[i]} delle quattro cose di quel giorno."))
        for i, j in itertools.combinations(range(4), 2):
            a, b = ev[i], ev[j]
            for x, y in [(a, b), (b, a)]:
                data.append((ctx.chat(f"{G}, è venuto prima «{x}» o «{y}»?"), f"Prima {a}, poi {b}."))
            data.append((ctx.chat(f"{G}, {b}: era già successo che {a}?"), f"Sì, {a} prima che {b}."))
            data.append((ctx.chat(f"{G}, {a}: era già successo che {b}?"), f"No, {b} è venuto dopo."))
        for i in range(1, 3):
            data.append((ctx.chat(f"{G}, cosa hai fatto tra «{ev[i-1]}» e «{ev[i+1]}»?"), f"In mezzo {ev[i]}."))
    # confronti tra giorni diversi (la data e' nota al buffer)
    for (d1, (g1, ev1)), (d2, (g2, ev2)) in itertools.combinations(enumerate(DIARI), 2):
        data.append((ctx.chat(f"È venuto prima il giorno in cui {ev1[0]} ({g1}) o quello in cui {ev2[0]} ({g2})?"),
                     f"Prima {g1}, poi {g2}."))
    return data

NOTHINK = "<think>\n\n</think>\n\n"

def to_reliving(data):
    """Trasforma (prompt senza thinking, risposta) in: prompt con thinking + risposta preceduta da un
    pensiero che RIVIVE la giornata (o le giornate) citate. E' il 'fare mente locale' imparato nel sonno."""
    out = []
    for p, a in data:
        giorni = [(g, ev) for g, ev in DIARI if g[3:] in p]
        if not giorni:
            continue
        pens = " ".join(f"Ripenso al {g[3:]}: {diary_text(ev)}" for g, ev in giorni)
        out.append((p.replace(NOTHINK, ""), f"<think>\n{pens}\n</think>\n\n{a}"))
    return out

def make_replay(ctx):
    cache = ROOT / "risultati" / f"replay_{Path(ctx.path).name}.json"
    if cache.exists():
        return [tuple(x) for x in json.loads(cache.read_text(encoding="utf-8"))]
    prompts = [ctx.chat(p) for p in REPLAY_PROMPTS]
    outs = ctx.generate(ctx.base, prompts, n=120)
    data = [(p, o.strip() + "<|im_end|>") for p, o in zip(prompts, outs)]
    cache.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data

# ------------------------------------------------------------------ sonno (LoRA)
def lm_loss(ctx, model, batch):
    """batch di (prompt, risposta): loss solo sulla risposta, padding a destra."""
    ids, labels = [], []
    for p, a in batch:
        pi = ctx.tok(p, add_special_tokens=False).input_ids
        ai = ctx.tok(a if a.endswith("<|im_end|>") else a + "<|im_end|>", add_special_tokens=False).input_ids
        ids.append(pi + ai); labels.append([-100] * len(pi) + ai)
    L = max(map(len, ids)); pad = ctx.tok.pad_token_id
    att = [[1] * len(x) + [0] * (L - len(x)) for x in ids]
    ids = [x + [pad] * (L - len(x)) for x in ids]
    labels = [x + [-100] * (L - len(x)) for x in labels]
    t = lambda z: torch.tensor(z, device=DEV)
    return model(input_ids=t(ids), attention_mask=t(att), labels=t(labels)).loss

def sleep(ctx, cond, seed, log, buf, steps, lr):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.empty_cache()
    if cond == "E":
        mem = to_reliving(sleep_A(ctx) + sleep_B_extra(ctx, varianti=False))
    else:
        mem = sleep_A(ctx) + (sleep_B_extra(ctx) if cond in ("B", "B_CLOCK") else [])
    replay = make_replay(ctx) if cond in ("B", "B_CLOCK", "E") else []
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(ctx.base, cfg)
    ab = torch.nn.Parameter(torch.tensor([1.0, 0.0], device=DEV))   # lettore: scala e offset
    params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    if cond == "B_CLOCK":
        params.append({"params": [ab], "lr": 1e-2})
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    model.train(); t0 = time.time()
    log.log(cond, f"seme {seed}", "sonno", f"{len(mem)} esempi di memoria, {len(replay)} di ripasso, {steps} passi")
    for step in range(steps):
        nr = REPLAY_PER_BATCH if replay else 0
        batch = random.sample(mem, 8 - nr) + (random.sample(replay, nr) if nr else [])
        opt.zero_grad(); clock = torch.tensor(0.0); tot = 0.0
        for k in range(0, len(batch), MICRO):          # micro-batch: il 1.7B con il ripasso andava in OOM
            part = batch[k:k + MICRO]
            l = lm_loss(ctx, model, part) * len(part) / len(batch)
            l.backward(); tot += l.item()
        loss = torch.tensor(tot)
        if cond == "B_CLOCK":
            recs = random.sample(buf, 8)
            h = ctx.event_feats(model, [clock_text(r["giorno"], surface(r["evento"], random)) for r in recs], grad=True)
            proj = (h @ ctx.u) / h.norm(dim=1) * 30.0           # proiezione normalizzata sulla direzione fissa
            pred = ab[0] * proj + ab[1]
            clock = F.mse_loss(pred, torch.tensor([r["tempo"] for r in recs], device=DEV))
            (0.5 * clock).backward(); loss = loss + 0.5 * clock.detach()
        opt.step()
        if step % 25 == 0 or step == steps - 1:
            el = time.time() - t0
            log.log(cond, f"seme {seed}", "sonno", f"passo {step + 1}/{steps}", f"loss {loss.item():.3f}",
                    f"orologio {clock.item():.3f}" if cond == "B_CLOCK" else "",
                    f"ETA sonno ~{el / (step + 1) * (steps - step - 1) / 60:.1f} min")
    model.eval()
    return model, ab.detach()

# ------------------------------------------------------------------ test
def kendall(pred, true):
    pos = {e: i for i, e in enumerate(pred)}
    c = sum(1 if pos[true[i]] < pos[true[j]] else -1 for i, j in itertools.combinations(range(len(true)), 2))
    return c / math.comb(len(true), 2)

def order_in(text, items):
    low = text.lower(); pos = {e: low.find(e.lower()) for e in items}
    return None if any(v < 0 for v in pos.values()) else sorted(items, key=lambda e: pos[e])

def shuffles_for(d, ev, n=6):
    r = random.Random(100 + d); out = []
    while len(out) < n:
        s = r.sample(ev, 4)
        if s != ev and s not in out: out.append(s)
    return out

def reorder_prompts(ctx, g, shown, contesto=None):
    lista = "\n".join(f"- {e}" for e in shown)
    pre = f"Questo è ciò che ricordi di {g}: {contesto}\n\n" if contesto else ""
    return ctx.chat(f"{pre}Ripensa a {g}. Queste quattro cose sono successe quel giorno, ma sono in ordine sparso:\n"
                    f"{lista}\nRiscrivile nell'ordine in cui sono accadute, una per riga, senza aggiungere altro.")

def t_reorder(ctx, model, para, recalls=None):
    """Riordino di liste mescolate. para=True usa le riformulazioni. recalls: testo ricordato da mettere nel prompt."""
    prompts, truth = [], []
    for d, (g, ev) in enumerate(DIARI):
        evs = [PARAFRASI.get(e, e) if para else e for e in ev]
        for s in shuffles_for(d, evs):
            prompts.append(reorder_prompts(ctx, g, s, recalls[d] if recalls else None)); truth.append(evs)
    outs = ctx.generate(model, prompts, n=90)
    ex = tau = val = 0
    for o, tr in zip(outs, truth):
        pr = order_in(o, tr)
        if pr: val += 1; ex += pr == tr; tau += kendall(pr, tr)
    n = len(outs)
    return {"esatti": ex, "su": n, "tau": tau / n, "valide": val / n, "esempio": outs[0][:200]}

def t_recall(ctx, model):
    qs = [ctx.chat(f"Elenca in ordine cronologico le cose che hai fatto {g}.") for g, _ in DIARI]
    outs = ctx.generate(model, qs, n=90)
    ok = sum(order_in(o, ev) == ev for o, (g, ev) in zip(outs, DIARI))
    return {"perfetti": ok, "su": len(DIARI), "testi": outs}

def diary_text(ev):
    return f"prima {ev[0]}, poi {ev[1]}, poi {ev[2]} e infine {ev[3]}."

def t_pairs(ctx, model, oracle=False):
    """'Hai fatto prima X o Y?' con eventi riformulati e domanda mai vista; scelta forzata, ordine bilanciato.
    oracle=True: il diario vero e' scritto nel prompt (limite superiore di cio' che il modello sa fare)."""
    ok = n = 0
    for g, ev in DIARI:
        pre = f"Questo è ciò che ricordi di {g}: {diary_text(ev)}\n\n" if oracle else ""
        for i, j in itertools.combinations(range(4), 2):
            a, b = PARAFRASI[ev[i]], PARAFRASI[ev[j]]
            for x, y in [(a, b), (b, a)]:
                q = ctx.chat(f"{pre}Ripensando a {g}: tra «{x}» e «{y}», quale delle due è accaduta per prima?")
                la, lb = ctx.choice_lp(model, q, [f"Per prima: {a}.", f"Per prima: {b}."])
                ok += la > lb; n += 1
    return {"giuste": ok, "su": n}

@torch.no_grad()
def t_clock(ctx, model, ab, buf, fit=False):
    """Legge il 'timbro' lungo la direzione fissa. fit=True: scala/offset stimati a posteriori (C0, A, B)."""
    def read(texts):
        h = ctx.event_feats(model, texts)
        return (h @ ctx.u) / h.norm(dim=1) * 30.0
    orig = read([clock_text(r["giorno"], r["evento"]) for r in buf]).cpu()
    para = read([clock_text(r["giorno"], PARAFRASI[r["evento"]]) for r in buf]).cpu()
    t = torch.tensor([r["tempo"] for r in buf])
    if fit:  # 2 parametri: non possono memorizzare 20 date
        A = torch.stack([orig, torch.ones_like(orig)], 1)
        ab = torch.linalg.lstsq(A, t[:, None]).solution[:, 0]
    else:
        ab = ab.cpu()
    out = {}
    for name, x in [("originali", orig), ("riformulati", para)]:
        p = ab[0] * x + ab[1]
        within = []; ex = 0
        for d in range(len(DIARI)):
            idx = [k for k, r in enumerate(buf) if r["d"] == d]
            pred = sorted(idx, key=lambda k: p[k].item())
            within.append(kendall(pred, idx)); ex += pred == idx
        cross = [(p[i] < p[j]).item() == (t[i] < t[j]).item()
                 for i, j in itertools.combinations(range(len(buf)), 2) if buf[i]["d"] != buf[j]["d"]]
        out[name] = {"giorni_ordine_esatto": ex, "tau_dentro_giorno": sum(within) / len(within),
                     "coppie_tra_giorni": sum(cross) / len(cross),
                     "corr": torch.corrcoef(torch.stack([p, t]))[0, 1].item()}
    return out

@torch.no_grad()
def t_probe_lodo(ctx, model, buf):
    """Diagnostica: un lettore lineare imparato su 4 diari sa dire la POSIZIONE nel giorno degli eventi del 5o?"""
    X = ctx.event_feats(model, [clock_text(r["giorno"], r["evento"]) for r in buf]).cpu()
    Xp = ctx.event_feats(model, [clock_text(r["giorno"], PARAFRASI[r["evento"]]) for r in buf]).cpu()
    y = torch.tensor([float(r["pos"]) for r in buf])
    res = {}
    for name, Z in [("originali", X), ("riformulati", Xp)]:
        taus = []
        for d in range(len(DIARI)):
            tr = [k for k, r in enumerate(buf) if r["d"] != d]; te = [k for k, r in enumerate(buf) if r["d"] == d]
            mu = X[tr].mean(0); A = X[tr] - mu
            w = torch.linalg.solve(A.T @ A + 10.0 * torch.eye(A.shape[1]), A.T @ (y[tr] - y[tr].mean()))
            p = (Z[te] - mu) @ w
            taus.append(kendall(sorted(te, key=lambda k: p[te.index(k)].item()), te))
        res[name] = sum(taus) / len(taus)
    return res

def evaluate_oracle(ctx, log):
    """Limite superiore: modello base con il diario VERO nel prompt."""
    diari = [diary_text(ev) for _, ev in DIARI]
    r = {"riordino_orig": t_reorder(ctx, ctx.base, para=False, recalls=diari),
         "riordino_para": t_reorder(ctx, ctx.base, para=True, recalls=diari),
         "coppie_para": t_pairs(ctx, ctx.base, oracle=True)}
    log.log("ORACLE", "RISULTATI", "diario vero nel prompt",
            f"riordino orig {r['riordino_orig']['esatti']}/30 para {r['riordino_para']['esatti']}/30",
            f"coppie para {r['coppie_para']['giuste']}/{r['coppie_para']['su']}")
    return r

# ------------------------------------------------------------------ test v2 (con "thinking")
# Dai controlli col diario nel prompt: senza thinking 0.6B e 1.7B rispondono a caso anche
# avendo il diario davanti; con thinking il 1.7B arriva a 19/20 e 15/15. Quindi i test v2
# usano il thinking: il modello puo' richiamare il ricordo nel ragionamento e poi rispondere.
PAROLE_CHIAVE = {
    "ho finito l'aceto": ["aceto", "condimento"], "ho comprato il sale": ["sale", "sodio"],
    "ho fatto una passeggiata": ["passeggi", "giro a piedi", "camminare"], "sono rientrato a casa": ["casa", "appartamento"],
    "ho cucito un bottone": ["bottone", "tondino"], "ho chiamato mia zia": ["zia"],
    "ho innaffiato il basilico": ["basilico", "piantina"], "ho ascoltato un disco jazz": ["jazz", "coltrane", "vinile"],
    "ho portato fuori la spazzatura": ["spazzatura", "immondizia", "rifiuti"], "ho cucinato una torta": ["torta", "dolce"],
    "ho letto il giornale": ["giornale", "quotidiano"], "ho spolverato la libreria": ["libreria", "polvere", "scaffal"],
    "ho riparato la bicicletta": ["bici", "due ruote"],
}
COPPIE_TEST = [(i, j) for i in range(4) for j in range(4) if i != j]   # tutte le coppie, in entrambi gli ordini
THINK_TOK = 800

def t_think(ctx, model, oracle=False, contesti=None):
    """contesti: testo per diario da mettere nel prompt (oracle = diario vero; A_D = ricordo generato dal modello)."""
    if oracle:
        contesti = [diary_text(ev) for _, ev in DIARI]
    out = {}
    for para in [False, True]:
        tag = "para" if para else "orig"
        P, gold = [], []
        for d, (g, ev) in enumerate(DIARI):
            pre = f"Questo è ciò che ricordi di {g}: {contesti[d]}\n\n" if contesti else ""
            for i, j in COPPIE_TEST:
                a, b = (PARAFRASI[ev[i]], PARAFRASI[ev[j]]) if para else (ev[i], ev[j])
                P.append(ctx.chat(f"{pre}Ripensa a {g}. Tra «{a}» e «{b}», quale delle due è successa per prima? "
                                  "Rispondi copiando solo quella frase.", think=True))
                gold.append((ev[i], ev[j]) if i < j else (ev[j], ev[i]))
        outs = ctx.generate(model, P, n=THINK_TOK, bs=8)
        ok = nessuna = 0
        for o, (e1, e2) in zip(outs, gold):   # punteggio per parole chiave: vale sia la forma originale sia la riformulata
            ans = o.split("</think>")[-1].lower() if "</think>" in o else ""
            h1 = any(k in ans for k in PAROLE_CHIAVE[e1]); h2 = any(k in ans for k in PAROLE_CHIAVE[e2])
            ok += h1 and not h2; nessuna += h1 == h2
        out[f"quale_prima_{tag}"] = {"giuste": ok, "ambigue": nessuna, "su": len(outs), "risposte": outs}
        P, gold = [], []
        for d, (g, ev) in enumerate(DIARI):
            pre = f"Questo è ciò che ricordi di {g}: {contesti[d]}\n\n" if contesti else ""
            for i in range(3):
                a = PARAFRASI[ev[i]] if para else ev[i]
                P.append(ctx.chat(f"{pre}Ripensa a {g}. Cosa hai fatto subito dopo questo: «{a}»? Rispondi con una frase sola.",
                                  think=True))
                gold.append(ev[i + 1])
        outs = ctx.generate(model, P, n=THINK_TOK, bs=8)
        ok = sum(any(k in o.split("</think>")[-1].lower() for k in PAROLE_CHIAVE[gd]) and "</think>" in o
                 for o, gd in zip(outs, gold))
        out[f"subito_dopo_{tag}"] = {"giuste": ok, "su": len(outs), "risposte": outs}
    return out

def fmt_think(t):
    return " ".join(f"{k} {v['giuste']}/{v['su']}" + (f" (ambigue {v['ambigue']})" if "ambigue" in v else "") for k, v in t.items())

def evaluate_v2(ctx, model, ab, buf, cond, seed, log):
    r = {}
    if cond != "ORACLE":
        log.log(cond, f"seme {seed}", "test", "ricordo libero")
        r["ricordo"] = t_recall(ctx, model)
    log.log(cond, f"seme {seed}", "test", "domande con thinking (quale prima / subito dopo)")
    contesti = None
    if cond == "A_D":   # prima ricorda (dai pesi, domanda del sonno), poi ragiona col ricordo davanti
        contesti = [o.strip() for o in ctx.generate(model, [ctx.chat(f"Cosa hai fatto {g}?") for g, _ in DIARI], n=90)]
        r["ricordo_fase1"] = contesti
    r["think"] = t_think(ctx, model, oracle=(cond == "ORACLE"), contesti=contesti)
    if cond != "ORACLE":
        log.log(cond, f"seme {seed}", "test", "orologio, salute")
        r["orologio"] = t_clock(ctx, model, ab, buf, fit=(cond != "B_CLOCK"))
        r["ppl"] = ctx.ppl(model)
        c = r["orologio"]["riformulati"]
        log.log(cond, f"seme {seed}", "RISULTATI", f"ricordo {r['ricordo']['perfetti']}/5", fmt_think(r["think"]),
                f"orologio para: tau dentro-giorno {c['tau_dentro_giorno']:+.2f} tra-giorni {c['coppie_tra_giorni']:.2f}",
                f"ppl {r['ppl']:.1f}")
    else:
        log.log(cond, "RISULTATI", "diario vero nel prompt", fmt_think(r["think"]))
    return r

def evaluate(ctx, model, ab, buf, cond, seed, log):
    log.log(cond, f"seme {seed}", "test", "ricordo libero")
    r = {"ricordo": t_recall(ctx, model)}
    log.log(cond, f"seme {seed}", "test", "riordino (originali, riformulati, ricorda-poi-ragiona)")
    r["riordino_orig"] = t_reorder(ctx, model, para=False)
    r["riordino_para"] = t_reorder(ctx, model, para=True)
    r["ricorda_poi_ragiona_para"] = t_reorder(ctx, model, para=True, recalls=r["ricordo"]["testi"])
    log.log(cond, f"seme {seed}", "test", "coppie, orologio, salute")
    r["coppie_para"] = t_pairs(ctx, model)
    r["orologio"] = t_clock(ctx, model, ab, buf, fit=(cond != "B_CLOCK"))
    r["lettore_lodo"] = t_probe_lodo(ctx, model, buf)
    r["ppl"] = ctx.ppl(model)
    c = r["orologio"]["riformulati"]
    log.log(cond, f"seme {seed}", "RISULTATI",
            f"ricordo {r['ricordo']['perfetti']}/5",
            f"riordino orig {r['riordino_orig']['esatti']}/30 para {r['riordino_para']['esatti']}/30 "
            f"ricorda+ragiona {r['ricorda_poi_ragiona_para']['esatti']}/30",
            f"coppie para {r['coppie_para']['giuste']}/{r['coppie_para']['su']}",
            f"orologio para: giorni esatti {c['giorni_ordine_esatto']}/5 tau {c['tau_dentro_giorno']:+.2f} "
            f"tra-giorni {c['coppie_tra_giorni']:.2f}",
            f"lodo tau orig {r['lettore_lodo']['originali']:+.2f} para {r['lettore_lodo']['riformulati']:+.2f}",
            f"ppl {r['ppl']:.1f}")
    return r

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.6B"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--conds", nargs="+", default=["C0", "A", "B", "B_CLOCK"])
    ap.add_argument("--steps", type=int, default=120); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--suite", default="v2", choices=["v1", "v2"])
    ap.add_argument("--no-varianti", action="store_true"); ap.add_argument("--replay", type=int, default=4)
    args = ap.parse_args()
    global VARIANTI, REPLAY_PER_BATCH
    VARIANTI = not args.no_varianti; REPLAY_PER_BATCH = args.replay
    runs = [(c, s) for c in args.conds for s in (args.seeds if c not in ("C0", "ORACLE") else [0])]
    log = RunLog(f"esp2{args.suite}_{args.model}", total_units=len(runs))
    log.log("config", json.dumps(vars(args)))
    ctx = Ctx(args.model); buf = build_buffer()
    log.log("config", f"strato orologio {ctx.layer}", f"ppl base {ctx.ppl(ctx.base):.2f}")
    out_path = ROOT / "risultati" / f"esp2{args.suite}_{args.model}_{time.strftime('%Y%m%d_%H%M')}.json"
    results = []
    for cond, seed in runs:
        if cond == "ORACLE" and args.suite == "v2":
            results.append({"cond": cond, "seed": seed, **evaluate_v2(ctx, ctx.base, None, buf, cond, seed, log)})
            out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
            log.unit_done(); continue
        if cond == "ORACLE":
            results.append({"cond": cond, "seed": seed, **evaluate_oracle(ctx, log)})
            out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
            log.unit_done(); continue
        if cond == "C0":
            model, ab = ctx.base, torch.tensor([1.0, 0.0])
        else:
            model, ab = sleep(ctx, cond, seed, log, buf, args.steps, args.lr)
        res = (evaluate_v2 if args.suite == "v2" else evaluate)(ctx, model, ab, buf, cond, seed, log)
        results.append({"cond": cond, "seed": seed, **res})
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        if cond not in ("C0", "ORACLE"):
            ctx.base = model.unload()
        torch.cuda.empty_cache(); log.unit_done(); log.log("run", f"{cond} seme {seed} finito", log.eta())
    log.close()

if __name__ == "__main__":
    main()
