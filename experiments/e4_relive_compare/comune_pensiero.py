# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - funzioni condivise per gli esperimenti con il "pensiero" (thinking) di Qwen3. Versione di Rivivere 2.

Deriva da comune_pensiero.py (libreria comune, provata sul modello finto il 26/11), a sua volta da esperimento3/comune.py.
Cambiamenti per Rivivere 2 (spec: CRITICA.md, sezione 5):
- sonno() riceve la SEQUENZA degli slot gia' pronta (stessi numeri casuali per tutte le condizioni della notte) e
  costruisce ogni micro-batch meta' diario e meta' ripasso; taglio del gradiente a 1.0;
- nel sonno la testa finale (lm_head, 152k parole) si calcola SOLO sulle posizioni con etichetta: i logit di tutto
  il batch porterebbero il picco di VRAM a 7-7,5 GB sul 1.7B (su Windows poi la memoria finisce in RAM e rallenta);
- sonno() restituisce il modello con il LoRA (per valutarlo subito, senza ricaricarlo); scarica() lo toglie;
- genera() restituisce anche gli ID dei token generati: la scelta forzata attacca gli id, non ritokenizza il testo;
- scelta_forzata() legge solo l'ultima posizione (logits_to_keep=1) con padding a sinistra e posizioni corrette;
- statistica sulle notti: test t a una coda, Holm, bootstrap gerarchico (notti, poi diari).
Percorsi: si cambiano con le variabili d'ambiente BRAIN_DIR e BRAIN_MODELLI (prova a secco su CPU).
"""
import hashlib
import json
import math
import random
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FINE_TURNO = "<|im_end|>\n"
QWEN_THINKING = dict(temperature=0.6, top_p=0.95, top_k=20)      # scheda di Qwen3: niente greedy col thinking
QWEN_NO_THINKING = dict(temperature=0.7, top_p=0.8, top_k=20)

_LOG = None
_PREFISSO = "riv2"
_DIR_LOG = Path("logs")


# ---------------------------------------------------------------- log ---------
def imposta_log(prefisso, dir_log):
    """Un file di log per run: BRAIN\\logs\\<prefisso>_<data>_<ora>.log"""
    global _PREFISSO, _LOG, _DIR_LOG
    _PREFISSO, _LOG, _DIR_LOG = prefisso, None, Path(dir_log)


def log(msg):
    global _LOG
    if _LOG is None:
        _DIR_LOG.mkdir(parents=True, exist_ok=True)
        _LOG = _DIR_LOG / f"{_PREFISSO}_{datetime.now():%Y%m%d_%H%M%S}.log"
    riga = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(riga, flush=True)
    with open(_LOG, "a", encoding="utf-8") as f:
        f.write(riga + "\n")


def impronta(percorso):
    """Hash corto di un file: va nel log (pre-registrazione: se cambia una soglia dopo i risultati, si vede)."""
    return hashlib.sha256(Path(percorso).read_bytes()).hexdigest()[:16]


def salva_json(cartella, nome, obj):
    cartella = Path(cartella)
    cartella.mkdir(parents=True, exist_ok=True)
    tmp = cartella / (nome + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(cartella / nome)       # scrittura atomica: un'interruzione non lascia json a meta'


def carica_json(cartella, nome):
    return json.loads((Path(cartella) / nome).read_text(encoding="utf-8"))


def semina(seme):
    random.seed(seme)
    torch.manual_seed(seme)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seme)


# ------------------------------------------------------------- modello --------
def trova_modello(cartella_modelli, nome):
    """Cartella con config.json del modello voluto dentro cartella_modelli (nome esatto preferito)."""
    cand = [p.parent for p in Path(cartella_modelli).rglob("config.json")]
    esatti = [p for p in cand if p.name.lower() == nome.lower()]
    giusti = esatti or [p for p in cand if nome.lower() in p.name.lower()]
    if not giusti:
        raise FileNotFoundError(f"{nome} non trovato in {cartella_modelli}: {cand}")
    return min(giusti, key=lambda p: len(str(p)))


def carica_tokenizer(cartella_modelli, nome):
    tok = AutoTokenizer.from_pretrained(trova_modello(cartella_modelli, nome))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def carica_base(cartella_modelli, nome):
    path = trova_modello(cartella_modelli, nome)
    log(f"Carico {path} su {DEV}")
    tok = carica_tokenizer(cartella_modelli, nome)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(DEV)
    model.eval()
    return tok, model


def id_fine_turno(tok):
    """Token che chiudono una risposta: <|im_end|> e <|endoftext|> (come generation_config di Qwen3)."""
    ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id, tok.pad_token_id}
    return sorted(i for i in ids if i is not None and i >= 0)


# ------------------------------------------------------------- prompt ---------
def prompt_chat(tok, domanda, pensiero=True):
    """Prompt di generazione da UN SOLO messaggio dell'utente (mai messaggi dell'assistente: il template di Qwen3
    toglie o riformatta il pensiero dei turni dell'assistente).
    pensiero=True  -> finisce con "<|im_start|>assistant\\n" (il modello apre lui <think>);
    pensiero=False -> il template aggiunge "<think>\\n\\n</think>\\n\\n" (niente ragionamento)."""
    mm = [{"role": "user", "content": domanda}]
    return tok.apply_chat_template(mm, tokenize=False, add_generation_prompt=True, enable_thinking=pensiero)


def controlla_template(tok):
    """Pre-volo: il template di Qwen3 si comporta come assumiamo? (blocco vuoto solo con enable_thinking=False)"""
    p_no = prompt_chat(tok, "ciao", pensiero=False)
    p_si = prompt_chat(tok, "ciao", pensiero=True)
    assert p_no.endswith("<think>\n\n</think>\n\n"), repr(p_no[-60:])
    assert p_si.endswith("<|im_start|>assistant\n"), repr(p_si[-60:])
    return True


# -------------------------------------------------------------- cronometro ----
@contextmanager
def cronometro(conto, chiave):
    """Somma in conto[chiave] i secondi di GPU (sincronizzati) spesi dentro il blocco."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        conto[chiave] = conto.get(chiave, 0.0) + time.perf_counter() - t0


# --------------------------------------------------------------- sonno --------
def tokenizza_coppie(tok, coppie, max_len):
    """(prompt, bersaglio) -> (ids, etichette). Prompt e bersaglio si tokenizzano SEPARATAMENTE e si concatenano;
    la perdita cade solo sul bersaglio (etichette -100 sul prompt). Ritorna anche quanti esempi sono stati tagliati."""
    out, tagliati = [], 0
    for p, r in coppie:
        a = tok(p, add_special_tokens=False)["input_ids"]
        b = tok(r, add_special_tokens=False)["input_ids"]
        tagliati += len(a) + len(b) > max_len
        out.append(((a + b)[:max_len], ([-100] * len(a) + b)[:max_len]))
    return out, tagliati


def _modello_interno(model):
    """Il Qwen3ForCausalLM dentro il PeftModel (con gli strati LoRA gia' iniettati)."""
    return model.base_model.model if isinstance(model, PeftModel) else model


def perdita_solo_etichette(model, X, M, Y):
    """Entropia incrociata calcolata applicando lm_head SOLO alle posizioni con etichetta != -100.
    Uguale alla perdita standard di HF (media sui token supervisionati), ma senza il tensore dei logit di tutto il
    batch (micro 4 x 512 x 152k parole = 1,2 GB solo in bf16, piu' la copia float32)."""
    interno = _modello_interno(model)
    h = interno.model(input_ids=X, attention_mask=M).last_hidden_state
    lab = Y[:, 1:]
    sel = lab != -100
    logits = interno.lm_head(h[:, :-1][sel]).float()
    return F.cross_entropy(logits, lab[sel])


def sonno(tok, base, dati, ripasso, sequenza, nome, cartella_adapter, *, rank=16, alpha=32, dropout=0.05, lr=2e-4,
          micro=4, taglio=1.0, seme=1, target=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                                "down_proj"), ogni=30):
    """Addestra un LoRA nuovo e lo salva in cartella_adapter/nome. Ritorna (modello con LoRA in eval, statistiche).

    dati, ripasso: liste di (ids, etichette) gia' tokenizzate.
    sequenza: lista di passi; ogni passo = (indici_diario, indici_ripasso), uguale per TUTTE le condizioni della notte
    (numeri casuali comuni). Il passo si divide in micro-batch da `micro` esempi, ognuno meta' diario e meta' ripasso;
    l'accumulo e' implicito (passo / micro).
    """
    semina(seme)                         # stesso LoRA iniziale per tutte le condizioni (torch.manual_seed(notte))
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=list(target),
                     task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg, adapter_name=nome)
    model.train()
    base.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    parametri = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(parametri, lr=lr)
    conto, perdite, token, norme = {}, [], 0, []
    pad = tok.pad_token_id
    meta = micro // 2
    for passo, (idx_d, idx_r) in enumerate(sequenza, 1):
        assert len(idx_d) == len(idx_r) and len(idx_d) % meta == 0, "passo non divisibile in micro-batch meta' e meta'"
        n_micro = len(idx_d) // meta
        with cronometro(conto, "gpu"):
            somma = 0.0
            for k in range(n_micro):
                mb = [dati[i] for i in idx_d[k * meta:(k + 1) * meta]] + [ripasso[i] for i in idx_r[k * meta:(k + 1) * meta]]
                L = max(len(x) for x, _ in mb)
                X = torch.tensor([x + [pad] * (L - len(x)) for x, _ in mb], device=DEV)
                Y = torch.tensor([y + [-100] * (L - len(y)) for _, y in mb], device=DEV)
                M = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in mb], device=DEV)
                loss = perdita_solo_etichette(model, X, M, Y) / n_micro
                loss.backward()
                somma += loss.item()
                token += int(M.sum())
            norme.append(float(torch.nn.utils.clip_grad_norm_(parametri, taglio)))
            opt.step()
            opt.zero_grad(set_to_none=True)
        perdite.append(somma)
        if passo % ogni == 0 or passo == len(sequenza):
            log(f"  sonno {nome}: passo {passo}/{len(sequenza)}, loss {sum(perdite[-ogni:]) / len(perdite[-ogni:]):.3f}, "
                f"gpu {conto['gpu']:.0f}s")
    out = Path(cartella_adapter) / nome
    model.save_pretrained(out)
    model.gradient_checkpointing_disable() if hasattr(model, "gradient_checkpointing_disable") else None
    base.config.use_cache = True
    model.eval()
    stat = {"nome": nome, "rank": rank, "esempi_diario": len(dati), "esempi_ripasso": len(ripasso),
            "passi": len(sequenza), "secondi_gpu": round(conto.get("gpu", 0), 1),
            "s_per_passo": round(conto.get("gpu", 0) / max(1, len(sequenza)), 3), "token_visti": token,
            "loss_iniziale": round(sum(perdite[:10]) / max(1, len(perdite[:10])), 4),
            "loss_finale": round(sum(perdite[-10:]) / max(1, len(perdite[-10:])), 4),
            "norma_grad_mediana": round(sorted(norme)[len(norme) // 2], 3) if norme else None,
            "vram_picco_gb": vram_picco_gb()}
    log(f"  sonno {nome} finito: {stat}")
    return model, stat


def scarica(model):
    """Toglie il LoRA e restituisce il modello base pulito (i pesi base non sono mai stati toccati)."""
    base = model.unload()
    if hasattr(base, "peft_config"):
        del base.peft_config
    if hasattr(base, "disable_input_require_grads"):
        base.disable_input_require_grads()
    if hasattr(base, "gradient_checkpointing_disable"):
        base.gradient_checkpointing_disable()
    base.config.use_cache = True
    base.eval()
    return base


def percorso_adapter(cartella_adapter, nome):
    """peft salva un adapter con nome diverso da 'default' in cartella/nome/nome (bug trovato a secco il 26/11)."""
    p = Path(cartella_adapter) / nome
    return p / nome if (p / nome / "adapter_config.json").exists() else p


def carica_adapter(base, cartella_adapter, nome):
    model = PeftModel.from_pretrained(base, percorso_adapter(cartella_adapter, nome), adapter_name=nome)
    model.eval()
    return model


@contextmanager
def adapter_spento(model):
    """Dentro il blocco il modello si comporta come il base (serve al maestro di E-AUTO e al passo 2 di 2P)."""
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield
    else:
        yield


# ---------------------------------------------------------- generazione -------
@torch.no_grad()
def genera(tok, model, prompts, max_nuovi=768, batch=16, campiona=True, pensiero=True, seme=1234, conto=None):
    """Generazione a batch. Per ogni prompt ritorna un dict: ids (token generati, senza fine turno), testo,
    n (token generati), finito (il modello ha chiuso il turno da solo).
    Niente output_logits: con 700 token di pensiero x 152k x batch 16 sarebbero GB di VRAM (problema 9).
    Seme: uno per (notte, condizione). Con il campionamento a batch il caso dipende anche dalla composizione del
    batch, quindi NON e' un appaiamento domanda per domanda (problema 12)."""
    semina(seme)
    conto = {} if conto is None else conto
    fine = id_fine_turno(tok)
    kw = dict(do_sample=True, **(QWEN_THINKING if pensiero else QWEN_NO_THINKING)) if campiona else dict(do_sample=False)
    ordine = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))   # meno padding; poi si rimette in ordine
    ris = {}
    for i in range(0, len(ordine), batch):
        idx = ordine[i:i + batch]
        enc = tok([prompts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        with cronometro(conto, "gpu"):
            out = model.generate(**enc, max_new_tokens=max_nuovi, pad_token_id=tok.pad_token_id, eos_token_id=fine,
                                 **kw)
        for j, s in zip(idx, out[:, enc["input_ids"].shape[1]:].tolist()):
            stop = next((k for k, t in enumerate(s) if t in fine), None)
            ids = s if stop is None else s[:stop]
            ris[j] = {"ids": ids, "testo": tok.decode(ids, skip_special_tokens=False).strip(), "n": len(ids),
                      "finito": stop is not None}
        conto["token"] = conto.get("token", 0) + sum(ris[j]["n"] for j in idx)
    return [ris[j] for j in range(len(prompts))]


def separa_pensiero(testo):
    """(pensiero, risposta). Se il pensiero non si chiude (tagliato), risposta = ''."""
    if "</think>" in testo:
        a, b = testo.split("</think>", 1)
        return a.replace("<think>", "").strip(), b.strip()
    if "<think>" in testo:
        return testo.replace("<think>", "").strip(), ""
    return "", testo.strip()


@torch.no_grad()
def scelta_forzata(tok, model, prompt_ids, gen_ids, opzioni, fine_pensiero, suffisso, batch=16):
    """Scelta forzata dopo il pensiero (spec 5.6). Per ogni domanda:
    pensiero = token generati fino a </think> compreso; se il pensiero e' tagliato si aggiunge "\\n" + </think>;
    poi il suffisso "\\n\\nRisposta:" e si leggono le probabilita' delle opzioni (" A", " B").
    Si attaccano gli ID generati, senza ritokenizzare il testo decodificato.
    opzioni: liste di id. Se ogni opzione e' un solo token (vocabolario vero) basta l'ultima posizione;
    altrimenti (modello finto) si somma il log-prob di tutti i token dell'opzione.
    Ritorna lista di (probabilita' normalizzate delle opzioni, margine log A - log B, tagliato)."""
    a_capo = tok("\n", add_special_tokens=False)["input_ids"]
    righe, tagli = [], []
    for p, g in zip(prompt_ids, gen_ids):
        tagliato = fine_pensiero not in g
        pens = g + a_capo + [fine_pensiero] if tagliato else g[:g.index(fine_pensiero) + 1]
        righe.append(p + pens + suffisso)
        tagli.append(tagliato)
    singoli = all(len(o) == 1 for o in opzioni)
    out = []
    for i in range(0, len(righe), batch):
        blocco = righe[i:i + batch]
        if singoli:
            L = max(map(len, blocco))
            X = torch.tensor([[tok.pad_token_id] * (L - len(r)) + r for r in blocco], device=DEV)
            M = torch.tensor([[0] * (L - len(r)) + [1] * len(r) for r in blocco], device=DEV)
            pos = (M.cumsum(-1) - 1).clamp(min=0)
            lg = model(input_ids=X, attention_mask=M, position_ids=pos, logits_to_keep=1).logits[:, -1].float()
            lp = torch.log_softmax(lg, -1)
            punti = [[lp[k, o[0]].item() for o in opzioni] for k in range(len(blocco))]
        else:
            punti = []
            for r in blocco:
                rr = [r + o for o in opzioni]
                L = max(map(len, rr))
                X = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x in rr], device=DEV)
                M = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in rr], device=DEV)
                lp = torch.log_softmax(model(input_ids=X, attention_mask=M).logits.float(), -1)
                punti.append([sum(lp[k, len(r) + t - 1, o[t]].item() for t in range(len(o)))
                              for k, o in enumerate(opzioni)])
        for s in punti:
            m = max(s)
            e = [math.exp(x - m) for x in s]
            out.append(([x / sum(e) for x in e], s[0] - s[1]))
    return [(pr, mg, t) for (pr, mg), t in zip(out, tagli)]


# ---------------------------------------------------------- salute ------------
@torch.no_grad()
def perplessita(tok, model, testi):
    """Perplessita' su testo generico (danno al modello)."""
    nll, n = 0.0, 0
    for t in testi:
        enc = tok(t, return_tensors="pt", add_special_tokens=False).to(DEV)
        loss = model(**enc, labels=enc["input_ids"]).loss
        k = enc["input_ids"].shape[1] - 1
        nll += loss.item() * k
        n += k
    return round(math.exp(nll / n), 3)


@torch.no_grad()
def perplessita_bersaglio(tok, model, coppie):
    """Perplessita' solo sul bersaglio di coppie (prompt, bersaglio): qui i pensieri del modello base su domande
    generiche tenute da parte (salute del canale del ragionamento, idea della proposta B)."""
    nll, n = 0.0, 0
    for p, r in coppie:
        a = tok(p, add_special_tokens=False)["input_ids"]
        b = tok(r, add_special_tokens=False)["input_ids"]
        X = torch.tensor([a + b], device=DEV)
        Y = torch.tensor([[-100] * len(a) + b], device=DEV)
        nll += model(input_ids=X, labels=Y).loss.item() * len(b)
        n += len(b)
    return round(math.exp(nll / max(1, n)), 3)


def vram_picco_gb():
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0


TESTO_GENERICO = [
    "La fotosintesi e' il processo con cui le piante trasformano la luce del sole, l'acqua e l'anidride carbonica in zuccheri e ossigeno.",
    "Roma e' la capitale d'Italia ed e' attraversata dal fiume Tevere. Nel centro storico si trovano il Colosseo e il Pantheon.",
    "Per preparare un buon caffe' con la moka bisogna riempire la caldaia d'acqua fino alla valvola e non pressare la polvere nel filtro.",
    "Il sistema solare comprende otto pianeti. Giove e' il piu' grande, mentre Mercurio e' il piu' vicino al Sole.",
    "Un algoritmo di ordinamento dispone gli elementi di una lista secondo un criterio, per esempio dal piu' piccolo al piu' grande.",
    "Durante l'inverno molte specie di uccelli migrano verso sud, dove trovano temperature piu' miti e cibo in abbondanza.",
    "La Divina Commedia di Dante Alighieri e' divisa in tre cantiche: Inferno, Purgatorio e Paradiso.",
    "Per mantenersi in salute e' utile dormire a sufficienza, mangiare in modo vario e fare attivita' fisica con regolarita'.",
]


# ---------------------------------------------------------- statistica --------
def _betacf(a, b, x):
    """Frazione continua dell'incompleta beta (Numerical Recipes): niente scipy, che il venv potrebbe non avere."""
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-30 else 1e-30)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > 1e-30 else 1e-30)
            c = 1 + aa / c
            c = c if abs(c) > 1e-30 else 1e-30
            h *= d * c
            if aa < 0 and abs(d * c - 1) < 1e-12:
                return h
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1 - bt * _betacf(b, a, 1 - x) / b


def test_t_una_coda(diff):
    """Test t appaiato a una coda (H1: media > 0) sulle differenze per notte. Ritorna (media, t, gdl, p)."""
    n = len(diff)
    if n < 2:
        return (sum(diff) / n if n else None), None, n - 1, None
    m = sum(diff) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in diff) / (n - 1))
    if sd == 0:
        return m, None, n - 1, (0.0 if m > 0 else 1.0)
    t = m / (sd / math.sqrt(n))
    gdl = n - 1
    coda = 0.5 * betainc(gdl / 2, 0.5, gdl / (gdl + t * t))
    return m, t, gdl, (coda if t > 0 else 1 - coda)


def holm(pvalori):
    """Correzione di Holm: dict nome -> p  ->  dict nome -> p corretto."""
    validi = sorted((p, k) for k, p in pvalori.items() if p is not None)
    m, corr, massimo = len(validi), {}, 0.0
    for i, (p, k) in enumerate(validi):
        massimo = max(massimo, min(1.0, (m - i) * p))
        corr[k] = massimo
    return {k: corr.get(k) for k in pvalori}


def bootstrap_gerarchico(per_notte, n=10000, seme=0):
    """per_notte: {notte: [differenze per diario]}. Si ricampionano le notti, poi i diari dentro ogni notte.
    Solo come figura (spec 5.7): la decisione usa il test t sulle notti. Ritorna (ic95_basso, ic95_alto)."""
    notti = [v for v in per_notte.values() if v]
    if not notti:
        return None
    rng = random.Random(seme)
    medie = []
    for _ in range(n):
        tot = []
        for d in rng.choices(notti, k=len(notti)):
            tot.append(sum(rng.choices(d, k=len(d))) / len(d))
        medie.append(sum(tot) / len(tot))
    medie.sort()
    return medie[int(0.025 * n)], medie[min(n - 1, int(0.975 * n))]
