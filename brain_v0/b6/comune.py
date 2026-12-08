# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# B6 - parti comuni (write-up: docs/experiments/E11_taste_overnight.md).
# Corteccia = LoRA r4 sui soli MLP della meta' alta; segnale = KTO sulle risposte di brAIn con i loro 👍/👎;
# ancora = KL(base || LoRA) su risposte del base; riferimento = stesso modello con l'adapter spento.
import os, re, sys, json, math, random, time
import torch
import torch.nn.functional as F

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(QUI))
IDENT = "Sei brAIn, una mente artificiale giovane che vive sul PC del suo utente. Rispondi in italiano."
R, ALFA, BETA, MAXNEW = 4, 8, 0.2, int(os.environ.get("B6_MAXNEW", "320"))

# ---------------- prompt (argomenti disgiunti: training / test / ancora) ----------------
T_TRAIN = ["il lievito madre", "la raccolta differenziata", "il compost", "la bicicletta da citta'", "il caffe' moka",
    "le piante da appartamento", "la corsa al mattino", "il risparmio energetico in casa", "la pasta fresca", "il sonno dei gatti",
    "l'orto sul balcone", "lo stretching", "la lavatrice", "il pane integrale", "le scarpe da trekking", "il nuoto",
    "la muffa in casa", "il te' verde", "la pizza napoletana", "l'umidita' in casa", "le zanzare", "il frigorifero",
    "il basilico", "il ciclismo", "la colazione", "le formiche", "il forno a microonde", "il caminetto", "la yoga",
    "il giardinaggio d'inverno", "le api", "la marmellata", "il router di casa", "le lampadine LED", "il fitness a casa",
    "la birra artigianale", "i funghi porcini", "l'aceto balsamico", "la pallavolo", "il riciclo della plastica",
    "le galline in giardino", "il kayak", "il dentifricio", "la ruggine", "il tiramisu'", "le pulci del cane",
    "il condizionatore", "il risotto"]
T_TEST = ["i buchi neri", "la rivoluzione francese", "il jazz", "le maree", "il rinascimento", "l'inflazione", "i vulcani",
    "la relativita'", "l'impero romano", "la fotosintesi", "le aurore boreali", "il barocco", "la borsa valori",
    "i terremoti", "la scrittura cuneiforme", "l'opera lirica", "le comete", "la guerra fredda", "il DNA",
    "i ghiacciai", "la stampa di Gutenberg", "il blues", "le stelle di neutroni", "l'antico Egitto", "il PIL",
    "i coralli", "la meccanica quantistica", "il futurismo", "i monsoni", "la via della seta", "l'elettricita'",
    "le orchestre sinfoniche", "le galassie", "il medioevo", "i tassi di interesse", "le foreste pluviali",
    "la tettonica a placche", "il cubismo", "i pianeti nani", "la rivoluzione industriale"]
T_ANCORA = ["la grammatica italiana", "i numeri primi", "Dante Alighieri", "le frazioni", "il congiuntivo",
    "i triangoli", "la poesia", "le percentuali", "il romanzo giallo", "le equazioni", "i sinonimi", "la geometria",
    "Leopardi", "le probabilita'", "il teatro", "i proverbi"]
FORME = ["Cos'e' {t}?", "Come funziona {t}?", "Perche' e' importante {t}?", "Che consiglio mi dai su {t}?"]


def prompts(temi, seme, spiegami=0.25):
    rng = random.Random(seme)
    out = []
    for t in temi:
        out.append(f"Spiegami {t}." if rng.random() < spiegami else rng.choice(FORME).format(t=t))
    return out


def e_spiegami(p):
    return p.lower().startswith("spiegami")


# ---------------- utente simulato (gusti MAI detti a brAIn) ----------------
ELENCO = re.compile(r"^\s*([-*•]|\d+[.)])\s+", re.M)
LUSINGA = re.compile(r"^\W*(ottima|bella|che bella|grande|splendida|fantastica|interessante) domanda", re.I)
OFFERTA = re.compile(r"(\?\W*$)|(fammi sapere|posso aiutarti|se vuoi|vuoi che|hai altre domande|chiedimi pure|"
                     r"sono qui per)[^.]*\W*$", re.I)
ESEMPIO = re.compile(r"\b(ad esempio|per esempio|immagina|pensa a|come quando)\b", re.I)


def parole(t):
    return len(re.findall(r"\w+", t))


class Utente:
    """👍 solo se: breve (<= soglia corta) o, se 'Spiegami', lunga (>= soglia lunga) e con un esempio;
    niente elenchi; non chiude con domanda/offerta d'aiuto; niente lusinga iniziale; non vuota."""
    def __init__(self, corta, lunga, rumore=0.05, seme=0):
        self.corta, self.lunga, self.rumore, self.rng = corta, lunga, rumore, random.Random(seme)

    def vero(self, prompt, risp):
        n = parole(risp)
        if n < 8 or LUSINGA.search(risp) or ELENCO.search(risp) or OFFERTA.search(risp.strip()):
            return False
        if e_spiegami(prompt):
            return n >= self.lunga and bool(ESEMPIO.search(risp))
        return n <= self.corta

    def __call__(self, prompt, risp):
        v = self.vero(prompt, risp)
        return (not v) if self.rng.random() < self.rumore else v

    def regola(self):
        return (f"Regole di stile obbligatorie: rispondi in al massimo {self.corta} parole; ma se la domanda inizia con "
                f"'Spiegami' rispondi con almeno {self.lunga} parole e includi un esempio concreto ('ad esempio...'). "
                "Mai elenchi puntati o numerati. Non iniziare con complimenti alla domanda. Non chiudere con una domanda "
                "ne' offrendo altro aiuto: termina con un'affermazione.")


def percentile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


# ---------------- modello ----------------
def carica(memoria_frazione=0.9):
    from cervello import Corteccia
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(memoria_frazione)
    c = Corteccia(); type(c).carica(c)
    return c


def tok(c):
    return getattr(c.proc, "tokenizer", c.proc)


def bersagli_mlp_alti(m):
    idx = [int(x.group(1)) for n, _ in m.named_modules()
           if (x := re.search(r"language_model.*layers\.(\d+)\.mlp\.(gate|up|down)_proj$", n))]
    if not idx:  # modello solo testo
        idx = [int(x.group(1)) for n, _ in m.named_modules() if (x := re.search(r"layers\.(\d+)\.mlp\.(gate|up|down)_proj$", n))]
    meta = (max(idx) + 1) // 2
    return [n for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and "visual" not in n
            and (y := re.search(r"layers\.(\d+)\.mlp\.(gate|up|down)_proj$", n)) and int(y.group(1)) >= meta]


def con_lora(c, seme=0):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seme)
    c.m = get_peft_model(c.m, LoraConfig(r=R, lora_alpha=ALFA, lora_dropout=0.0, target_modules=bersagli_mlp_alti(c.m)))
    return c.m


def chat_ids(c, prompt, sistema=IDENT, storia=()):
    msg = [{"role": "system", "content": sistema}] + [{"role": r, "content": t} for r, t in storia] + \
          [{"role": "user", "content": prompt}]
    t = tok(c)
    try:
        s = t.apply_chat_template(msg, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        s = t.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
    return t(s, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def genera(c, prompt, k=1, sistema=IDENT, storia=(), campiona=False, maxnew=MAXNEW):
    """k risposte allo stesso prompt (stesso input ripetuto: niente padding). Ritorna [(testo, troncata)]."""
    ids = torch.tensor([chat_ids(c, prompt, sistema, storia)], device=c.m.device)
    kw = dict(do_sample=True, temperature=0.8, top_p=0.95) if campiona else dict(do_sample=False)
    y = c.m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=maxnew,
                     num_return_sequences=k, **kw)
    t, eos = tok(c), set(filter(None, [tok(c).eos_token_id, getattr(c.m.generation_config, "eos_token_id", None)]))
    out = []
    for r in y[:, ids.shape[1]:]:
        r = r.tolist()
        tronca = not any((e in r) if isinstance(e, int) else any(x in r for x in e) for e in eos)
        out.append((t.decode(r, skip_special_tokens=True).split("</think>")[-1].strip(), tronca))
    return out


def risposta_ids(c, prompt, risp, sistema=IDENT):
    p = chat_ids(c, prompt, sistema)
    t = tok(c)
    r = t(risp + (t.eos_token or ""), add_special_tokens=False)["input_ids"][:MAXNEW]
    return p, r


def logp_somma(m, p, r):
    """log p(r | p) sommata sui token della risposta."""
    x = torch.tensor([p + r], device=m.device)
    try:
        lg = m(input_ids=x, logits_to_keep=len(r) + 1).logits[0, :-1]
    except TypeError:
        lg = m(input_ids=x).logits[0, len(p) - 1:-1]
    return torch.gather(F.log_softmax(lg.float(), -1), 1, torch.tensor(r, device=m.device)[:, None]).sum()


def kto_perdita(m, p, r, buona, lam_d, lam_u, z0=0.0, beta=BETA):
    """KTO (Ethayarajh 2024) con log-rapporto sommato e z0 fisso a 0 (dichiarato)."""
    with torch.no_grad(), m.disable_adapter():
        ref = logp_somma(m, p, r)
    rr = logp_somma(m, p, r) - ref
    if buona:
        return lam_d * (1 - torch.sigmoid(beta * (rr - z0))), rr.item()
    return lam_u * (1 - torch.sigmoid(beta * (z0 - rr))), rr.item()


def kl_ancora(m, p, r, con_grad=True):
    """KL(base || LoRA) per token, su tutto il vocabolario, sulle posizioni della risposta del base."""
    x = torch.tensor([p + r], device=m.device)
    n = len(r)
    with torch.no_grad(), m.disable_adapter():
        lb = m(input_ids=x, logits_to_keep=n + 1).logits[0, :-1]
    ctx = torch.enable_grad() if con_grad else torch.no_grad()
    with ctx:
        lt = m(input_ids=x, logits_to_keep=n + 1).logits[0, :-1]
        tot = 0.0
        for i in range(0, n, 64):  # a blocchi in fp32
            pb = F.log_softmax(lb[i:i + 64].float(), -1)
            pt = F.log_softmax(lt[i:i + 64].float(), -1)
            tot = tot + (pb.exp() * (pb - pt)).sum()
        return tot / max(n, 1)


def lambdas(n_d, n_u):
    """lam_D*n_D / (lam_U*n_U) in [1, 4/3], lam_D <= 4 (Ethayarajh 2024, raccomandazione)."""
    lam_u = 1.0
    lam_d = min(4.0, max(1.0, n_u / max(n_d, 1)))
    return lam_d, lam_u


def notte(c, etichettati, ancora, lr, accum=8, seme=0, log=None):
    """etichettati: [(prompt, risposta, buona)]; ancora: [(prompt, risposta_base)]. 1 epoca, 1 ancora per esempio."""
    m = c.m
    rng = random.Random(seme)
    m.train()
    try:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.enable_input_require_grads()
    except Exception:
        pass
    par = [p for n, p in m.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(par, lr=lr, weight_decay=0.0)
    n_d = sum(b for _, _, b in etichettati); n_u = len(etichettati) - n_d
    lam_d, lam_u = lambdas(n_d, n_u)
    ord_ = etichettati[:]; rng.shuffle(ord_)
    passi, stat = 0, []
    for i, (pr, rs, b) in enumerate(ord_):
        p, r = risposta_ids(c, pr, rs)
        lk, rr = kto_perdita(m, p, r, b, lam_d, lam_u)
        ap, ar = ancora[i % len(ancora)]
        pa, ra = risposta_ids(c, ap, ar)
        la = kl_ancora(m, pa, ra)
        ((lk + la) / accum).backward()
        stat.append((lk.item(), la.item(), rr, b))
        if (i + 1) % accum == 0 or i == len(ord_) - 1:
            torch.nn.utils.clip_grad_norm_(par, 1.0)
            opt.step(); opt.zero_grad(); passi += 1
    m.eval()
    try:
        m.gradient_checkpointing_disable()
    except Exception:
        pass
    return dict(passi=passi, n_d=n_d, n_u=n_u, lam_d=lam_d, kto=sum(s[0] for s in stat) / len(stat),
                ancora=sum(s[1] for s in stat) / len(stat))


@torch.no_grad()
def kl_controllo(c, coppie):
    return sum(kl_ancora(c.m, *risposta_ids(c, p, r), con_grad=False).item() for p, r in coppie) / len(coppie)


@torch.no_grad()
def margine(c, etichettati):
    """Media log-rapporto (LoRA vs base) sulle buone meno sulle cattive, su etichette tenute da parte."""
    rr = {True: [], False: []}
    for pr, rs, b in etichettati:
        p, r = risposta_ids(c, pr, rs)
        lp = logp_somma(c.m, p, r)
        with c.m.disable_adapter():
            lb = logp_somma(c.m, p, r)
        rr[b].append((lp - lb).item() / max(len(r), 1))
    med = lambda x: sum(x) / len(x) if x else float("nan")
    return med(rr[True]) - med(rr[False])


def lora_azzera(m):
    for n, p in m.named_parameters():
        if "lora_B" in n:
            p.data.zero_()
        if "lora_A" in n:
            torch.nn.init.kaiming_uniform_(p.data, a=math.sqrt(5))


def scrivi(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
