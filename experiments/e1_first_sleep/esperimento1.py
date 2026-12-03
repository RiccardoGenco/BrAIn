# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Esperimento 1: memoria episodica consolidata nei pesi (Qwen3-0.6B).

Flusso per ogni episodio:
  1. VEGLIA: il modello "vive" gli eventi uno alla volta. Per ognuno il buffer
     episodico registra testo, istante, un vettore-momento (stato nascosto medio)
     e una codifica temporale sinusoidale dell'istante.
  2. BASELINE: si chiede al modello base di riordinare gli eventi (in ordine sparso).
  3. SONNO: il buffer, rigiocato in ordine di tempo, diventa un piccolo set di
     esempi con cui si allena un LoRA (consolidamento nei pesi).
  4. TEST: stessa domanda di riordino, ora senza alcun aiuto nel prompt.
Controlli: (a) eventi nel prompt (memoria "di lavoro", limite superiore);
           (b) danni al modello: perplessita' su testo generico prima/dopo.
"""
import json, math, random, re, sys, time, itertools
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from brain_log import RunLog

LOG = None  # RunLog della run in corso (impostato in main)
def L(*parts):
    if LOG: LOG.log(*parts)
    else: print(" | ".join(map(str, parts)), flush=True)
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

MODEL = r"models/Qwen3-0.6B"
OUT = Path(__file__).parent / "risultati"
OUT.mkdir(exist_ok=True)
DEV = "cuda"
SEED = 1234
N_SHUFFLE = 6          # quante presentazioni in ordine sparso per episodio
TRAIN_STEPS = 60
LR = 1e-4

torch.manual_seed(SEED); random.seed(SEED)
tok = AutoTokenizer.from_pretrained(MODEL)

# ---------------------------------------------------------------- episodi
POOL = [
    "ho innaffiato il basilico", "ho chiamato mia zia", "ho cambiato la lampadina del bagno",
    "ho letto il giornale", "ho pagato la bolletta della luce", "ho riparato la bicicletta",
    "ho stirato una camicia", "ho comprato un quaderno", "ho lavato la macchina",
    "ho scritto una cartolina", "ho portato fuori la spazzatura", "ho cucinato una torta",
    "ho spolverato la libreria", "ho prenotato il dentista", "ho cucito un bottone",
    "ho ascoltato un disco jazz",
]
BASE4 = ["ho finito l'aceto", "ho comprato il sale", "ho fatto una passeggiata", "sono rientrato a casa"]
rng = random.Random(SEED)
EPISODES = [
    {"id": "E1", "giorno": "il 3 marzo", "eventi": BASE4, "nota": "ordine 'naturale' (il buon senso aiuta)"},
    {"id": "E2", "giorno": "il 9 aprile", "eventi": [BASE4[3], BASE4[0], BASE4[2], BASE4[1]],
     "nota": "stessi eventi in ordine controintuitivo"},
]
for i, g in enumerate(["il 17 maggio", "il 2 giugno", "il 21 luglio"]):
    EPISODES.append({"id": f"E{i+3}", "giorno": g, "eventi": rng.sample(POOL, 4),
                     "nota": "eventi neutri, ordine casuale"})

# ---------------------------------------------------------------- buffer episodico
def time_encoding(t, dim=64):
    """Codifica sinusoidale di un istante t (minuti dall'inizio giornata)."""
    i = torch.arange(dim // 2, dtype=torch.float32)
    freq = 1.0 / (10000 ** (2 * i / dim))
    return torch.cat([torch.sin(t * freq), torch.cos(t * freq)])

class EpisodicBuffer:
    def __init__(self):
        self.records = []
    def record(self, model, giorno, text, t_min):
        ids = tok(f"{giorno}: {text}", return_tensors="pt").to(DEV)
        with torch.no_grad():
            h = model(**ids, output_hidden_states=True).hidden_states[-1][0].mean(0).float().cpu()
        self.records.append({"giorno": giorno, "testo": text, "t": t_min,
                             "vettore": h, "tempo_enc": time_encoding(t_min)})
    def replay(self, giorno):
        """Rigioca gli eventi di un giorno in ordine di tempo (come nel sonno)."""
        recs = [r for r in self.records if r["giorno"] == giorno]
        return [r["testo"] for r in sorted(recs, key=lambda r: r["t"])]

# ---------------------------------------------------------------- consolidamento
def chat(user, assistant=None):
    msgs = [{"role": "user", "content": user}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return p if assistant is None else (p, assistant + "<|im_end|>")

def sleep_dataset(giorno, ev):
    """Esempi di consolidamento costruiti dal replay. NON contengono il formato del test
    (liste con lettere da riordinare): solo racconti e 'cosa e' successo dopo'."""
    G = giorno[0].upper() + giorno[1:]
    racconti = [
        f"{G} prima {ev[0]}, poi {ev[1]}, dopo {ev[2]} e infine {ev[3]}.",
        f"Ricordo bene {giorno}: per prima cosa {ev[0]}; subito dopo {ev[1]}; poi {ev[2]}; per ultima cosa {ev[3]}.",
        f"{G}, in sequenza: 1) {ev[0]}; 2) {ev[1]}; 3) {ev[2]}; 4) {ev[3]}.",
    ]
    qs = [f"Cosa hai fatto {giorno}?", f"Raccontami {giorno}.", f"Com'è andata la giornata del {giorno.replace('il ', '')}?"]
    data = [chat(q, r) for q in qs for r in racconti]
    for a, b in zip(ev, ev[1:]):
        data.append(chat(f"{G}, cosa hai fatto subito dopo che {a}?", f"Subito dopo {b}."))
        data.append(chat(f"{G}, cosa avevi fatto subito prima che {b}?", f"Subito prima {a}."))
    return data

def consolidate(base, data, steps=TRAIN_STEPS, tag=""):
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(base, cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    model.train()
    losses = []
    for step in range(steps):
        batch = random.sample(data, min(8, len(data)))
        tot = 0.0
        opt.zero_grad()
        for prompt, ans in batch:
            p_ids = tok(prompt, add_special_tokens=False).input_ids
            a_ids = tok(ans, add_special_tokens=False).input_ids
            ids = torch.tensor([p_ids + a_ids], device=DEV)
            labels = torch.tensor([[-100] * len(p_ids) + a_ids], device=DEV)
            loss = model(input_ids=ids, labels=labels).loss / len(batch)
            loss.backward(); tot += loss.item()
        opt.step(); losses.append(tot)
        if step % 10 == 0 or step == steps - 1:
            L(tag, "sonno", f"passo {step + 1}/{steps}", f"loss {tot:.3f}", LOG.eta() if LOG else "")
        if step >= 10 and sum(losses[-5:]) / 5 < 0.05:
            L(tag, "sonno", f"stop anticipato al passo {step + 1}/{steps}", f"loss media {sum(losses[-5:]) / 5:.3f}")
            break
    model.eval()
    return model, losses

# ---------------------------------------------------------------- test
def reorder_prompt(giorno, shown, contesto=None):
    lista = "\n".join(f"- {e}" for e in shown)
    pre = f"Ecco il diario di {giorno}: {contesto}\n\n" if contesto else ""
    return chat(f"{pre}Pensa a {giorno}. Questi quattro eventi sono successi quel giorno, ma sono elencati in ordine sparso:\n"
                f"{lista}\nRiscrivili nell'ordine in cui sono accaduti, uno per riga, senza aggiungere altro.")

@torch.no_grad()
def generate(model, prompt, n=70):
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(DEV)
    out = model.generate(**ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)

def parse(ans, events):
    """Ordine in cui i quattro eventi compaiono nella risposta (None se ne manca qualcuno)."""
    low = ans.lower()
    pos = {e: low.find(e.lower()) for e in events}
    if any(v < 0 for v in pos.values()): return None
    return sorted(events, key=lambda e: pos[e])

def kendall(pred, true):
    """Tau di Kendall tra ordine predetto e vero (1 = perfetto, 0 = caso, -1 = invertito)."""
    pos = {e: i for i, e in enumerate(pred)}
    c = d = 0
    for i, j in itertools.combinations(range(4), 2):
        if pos[true[i]] < pos[true[j]]: c += 1
        else: d += 1
    return (c - d) / 6

def eval_reorder(model, ep, shuffles, contesto=None):
    res = []
    for shown in shuffles:
        ans = generate(model, reorder_prompt(ep["giorno"], shown, contesto))
        pred = parse(ans, shown)
        if pred is None:
            res.append({"mostrato": shown, "risposta": ans, "valida": False, "esatto": 0, "tau": 0.0})
            continue
        res.append({"mostrato": shown, "risposta": ans, "valida": True,
                    "esatto": int(pred == ep["eventi"]), "tau": kendall(pred, ep["eventi"])})
    return res

@torch.no_grad()
def pairwise(model, ep):
    """Per ogni coppia (vero ordine a<b): il modello trova piu' probabile 'Prima a' o 'Prima b'?
    La domanda viene posta in entrambi gli ordini per annullare il bias di posizione."""
    G = ep["giorno"][0].upper() + ep["giorno"][1:]
    def lp(q, ans):
        p = tok(q, add_special_tokens=False).input_ids
        s = tok(ans, add_special_tokens=False).input_ids
        ids = torch.tensor([p + s], device=DEV)
        logits = model(input_ids=ids).logits[0, len(p) - 1:-1].float().log_softmax(-1)
        return logits.gather(1, torch.tensor(s, device=DEV)[:, None]).mean().item()
    ok = n = 0
    for i, j in itertools.combinations(range(4), 2):
        a, b = ep["eventi"][i], ep["eventi"][j]
        for x, y in [(a, b), (b, a)]:
            q = chat(f"{G}: cosa è successo prima, «{x}» oppure «{y}»? Rispondi citando l'evento accaduto per primo.")
            ok += lp(q, f"Prima {a}.") > lp(q, f"Prima {b}.")
            n += 1
    return ok / n

GENERIC = [
    "La capitale d'Italia è Roma, una città ricca di storia e di monumenti antichi.",
    "Per preparare la pasta bisogna portare l'acqua a ebollizione e poi aggiungere il sale.",
    "Il sole è una stella che si trova al centro del sistema solare.",
    "Water boils at one hundred degrees Celsius at sea level.",
]
@torch.no_grad()
def ppl(model):
    tot = 0.0
    for s in GENERIC:
        ids = tok(s, return_tensors="pt").input_ids.to(DEV)
        tot += model(input_ids=ids, labels=ids).loss.item()
    return math.exp(tot / len(GENERIC))

def summarize(res):
    v = [r for r in res if r["valida"]]
    return {"esatti": sum(r["esatto"] for r in res) / len(res), "tau": sum(r["tau"] for r in res) / len(res),
            "valide": len(v) / len(res)}

# ---------------------------------------------------------------- main
def main():
    global LOG
    LOG = RunLog("esp1_riordino", total_units=len(EPISODES))
    t0 = time.time()
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV)
    base.eval()
    buf = EpisodicBuffer()
    ppl_base = ppl(base)
    report = {"config": {"steps": TRAIN_STEPS, "lr": LR, "lora_r": 16, "n_shuffle": N_SHUFFLE, "seed": SEED},
              "ppl_base": ppl_base, "episodi": []}

    # VEGLIA: il modello attraversa gli eventi, il buffer li registra
    for ep in EPISODES:
        t = 8 * 60 + rng.randint(0, 60)
        for e in ep["eventi"]:
            buf.record(base, ep["giorno"], e, t)
            t += rng.randint(20, 120)
    torch.save([{k: v for k, v in r.items()} for r in buf.records], OUT / "buffer_episodico.pt")

    for ep in EPISODES:
        ev = ep["eventi"]
        assert buf.replay(ep["giorno"]) == ev
        srng = random.Random(SEED + int(ep["id"][1:]))
        shuffles = []
        while len(shuffles) < N_SHUFFLE:
            s = srng.sample(ev, 4)
            if s != ev and s not in shuffles: shuffles.append(s)
        L(ep["id"], f"=== {ep['giorno']} ({ep['nota']}) ===", f"ordine vero: {ev}")

        L(ep["id"], "test prima del sonno")
        before = eval_reorder(base, ep, shuffles)
        pw_before = pairwise(base, ep)
        diario = "; ".join(buf.replay(ep["giorno"]))
        incontext = eval_reorder(base, ep, shuffles, contesto=diario)

        model, losses = consolidate(base, sleep_dataset(ep["giorno"], buf.replay(ep["giorno"])), tag=ep["id"])
        L(ep["id"], "test dopo il sonno")
        after = eval_reorder(model, ep, shuffles)
        pw_after = pairwise(model, ep)
        ppl_after = ppl(model)
        # controllo: un altro giorno mai vissuto non deve "inventare" l'ordine
        fake = dict(ep, giorno="il 30 novembre")
        after_wrongday = eval_reorder(model, fake, shuffles[:3])
        base = model.unload()  # rimuove il LoRA: si riparte dal modello base

        row = {"id": ep["id"], "giorno": ep["giorno"], "nota": ep["nota"], "eventi": ev,
               "prima": summarize(before), "in_contesto": summarize(incontext), "dopo": summarize(after),
               "dopo_giorno_sbagliato": summarize(after_wrongday),
               "coppie_prima": pw_before, "coppie_dopo": pw_after,
               "loss_inizio": losses[0], "loss_fine": losses[-1], "ppl_dopo": ppl_after,
               "dettaglio": {"prima": before, "in_contesto": incontext, "dopo": after, "giorno_sbagliato": after_wrongday}}
        report["episodi"].append(row)
        LOG.unit_done()
        for k in ["prima", "in_contesto", "dopo", "dopo_giorno_sbagliato"]:
            L(f"  {k:22s} esatti={row[k]['esatti']:.2f} tau={row[k]['tau']:+.2f} valide={row[k]['valide']:.2f}")
        L(f"  coppie prima={pw_before:.2f} dopo={pw_after:.2f}  loss {losses[0]:.2f}->{losses[-1]:.3f}  ppl {ppl_base:.1f}->{ppl_after:.1f}")
        L("  esempio prima:", repr(before[0]["risposta"][:120]))
        L("  esempio dopo: ", repr(after[0]["risposta"][:120]))

    report["durata_s"] = time.time() - t0
    (OUT / "risultati.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.close()

if __name__ == "__main__":
    main()
