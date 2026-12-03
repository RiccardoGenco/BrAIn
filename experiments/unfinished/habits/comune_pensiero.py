# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - funzioni condivise per gli esperimenti con il "pensiero" (thinking) di Qwen3.

Copiato identico in rivivere2/ e abitudini/ (ogni cartella resta autonoma). Deriva da esperimento3/comune.py.
Cosa aggiunge rispetto all'esp. 3:
- esempi di addestramento con e senza pensiero, costruiti come li costruisce il chat template di Qwen3
  (enable_thinking=False aggiunge un blocco <think></think> vuoto; con il pensiero il blocco lo scriviamo noi);
- sonno a micro-batch con accumulo (logit su 152k token: batch 8 intero non entra in 8 GB col 1.7B),
  cronometro GPU sincronizzato (contabilita' del budget), stesso LoRA iniziale per tutte le condizioni (seme fisso);
- generazione col pensiero SENZA output_logits (con pensieri lunghi occuperebbe GB di VRAM), campionamento
  consigliato da Qwen per il thinking (T 0.6, top-p 0.95, top-k 20) con seme fisso;
- scelta forzata: dopo il pensiero si confrontano le probabilita' delle opzioni ("A"/"B", "si'"/"no"):
  nessuna risposta ambigua, caso = 50% se le lettere sono bilanciate;
- bootstrap appaiato.
Adattamenti per abitudini/ (26/11): perdita con lm_head solo sulle posizioni della risposta, stato di AdamW
salvato con l'adapter, riscaldamento, LoRA su strati scelti, primo passo escluso dal cronometro, lettura a lettere e
continuazioni con lm_head solo dove serve, position_ids col padding a sinistra, caricamento in 4 bit (piano B).
Percorsi: si possono cambiare con le variabili d'ambiente BRAIN_DIR e BRAIN_MODELLI (prova a secco su CPU).
"""
import json
import math
import os
import random
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BRAIN = Path(os.environ.get("BRAIN_DIR", r"."))
CARTELLA_MODELLI = Path(os.environ.get("BRAIN_MODELLI", r"models"))
DIR_LOG = BRAIN / "logs"
FINE_TURNO = "<|im_end|>\n"
QWEN_THINKING = dict(temperature=0.6, top_p=0.95, top_k=20)      # scheda di Qwen3: niente greedy col thinking
QWEN_NO_THINKING = dict(temperature=0.7, top_p=0.8, top_k=20)

_LOG = None
_PREFISSO = "brain"


# ---------------------------------------------------------------- log ---------
def imposta_log(prefisso):
    """Un file di log per run: BRAIN\\logs\\<prefisso>_<data>_<ora>.log"""
    global _PREFISSO, _LOG
    _PREFISSO, _LOG = prefisso, None


def log(msg):
    global _LOG
    if _LOG is None:
        DIR_LOG.mkdir(parents=True, exist_ok=True)
        _LOG = DIR_LOG / f"{_PREFISSO}_{datetime.now():%Y%m%d_%H%M%S}.log"
    riga = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(riga, flush=True)
    with open(_LOG, "a", encoding="utf-8") as f:
        f.write(riga + "\n")


def salva_json(cartella, nome, obj):
    cartella = Path(cartella)
    cartella.mkdir(parents=True, exist_ok=True)
    (cartella / nome).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def carica_json(cartella, nome):
    return json.loads((Path(cartella) / nome).read_text(encoding="utf-8"))


def semina(seme):
    random.seed(seme)
    torch.manual_seed(seme)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seme)


# ------------------------------------------------------------- modello --------
def trova_modello(nome):
    """Cartella con config.json del modello voluto dentro CARTELLA_MODELLI (nome esatto preferito)."""
    cand = [p.parent for p in CARTELLA_MODELLI.rglob("config.json")]
    esatti = [p for p in cand if p.name.lower() == nome.lower()]
    giusti = esatti or [p for p in cand if nome.lower() in str(p).lower()]
    if not giusti:
        raise FileNotFoundError(f"{nome} non trovato in {CARTELLA_MODELLI}: {cand}")
    return min(giusti, key=lambda p: len(str(p)))


def carica_base(nome, quant_4bit=False):
    path = trova_modello(nome)
    log(f"Carico {path} su {DEV}" + (" in 4 bit" if quant_4bit else ""))
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if quant_4bit:      # piano B (Qwen3-4B): richiede bitsandbytes in una copia del venv
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(path, quantization_config=q, device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(DEV)
    model.eval()
    return tok, model


# ------------------------------------------------------------- prompt ---------
def prompt_chat(tok, domanda, pensiero=True, contesto=None, sistema=None):
    """Prompt di generazione. pensiero=False -> il template aggiunge <think>\\n\\n</think>\\n\\n (niente ragionamento)."""
    msg = domanda if contesto is None else f"{contesto}\n\n{domanda}"
    mm = ([{"role": "system", "content": sistema}] if sistema else []) + [{"role": "user", "content": msg}]
    return tok.apply_chat_template(mm, tokenize=False, add_generation_prompt=True, enable_thinking=pensiero)


def testo_addestramento(tok, domanda, risposta, pensiero=None, contesto=None, sistema=None):
    """(prompt, bersaglio) per il sonno. Con pensiero: il blocco <think> e' parte del bersaglio (si impara a pensare);
    senza: si usa il prompt con il blocco vuoto, come al test senza thinking."""
    if pensiero is None:
        return prompt_chat(tok, domanda, False, contesto, sistema), risposta + FINE_TURNO
    return (prompt_chat(tok, domanda, True, contesto, sistema),
            f"<think>\n{pensiero.strip()}\n</think>\n\n{risposta}" + FINE_TURNO)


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
def _tokenizza(tok, coppie, max_len):
    out = []
    for p, r in coppie:
        a = tok(p, add_special_tokens=False)["input_ids"]
        b = tok(r, add_special_tokens=False)["input_ids"]
        x = (a + b)[:max_len]
        y = ([-100] * len(a) + b)[:max_len]
        out.append((x, y))
    return out


def parti(model):
    """(modello interno, lm_head). Con peft: model.base_model.model.model e model.base_model.model.lm_head
    (get_base_model() restituisce proprio base_model.model, con i LoRA gia' iniettati e attivi)."""
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return m.model, m.lm_head


def perdita_risposta(model, X, M, Y):
    """Come la loss standard di transformers (media sui token con etichetta), ma i logit (lm_head) si calcolano
    SOLO sulle posizioni della risposta: niente tensore batch x lunghezza x 152k (critica, insidia 6)."""
    interno, testa = parti(model)
    h = interno(input_ids=X, attention_mask=M).last_hidden_state[:, :-1]
    y = Y[:, 1:]
    sel = y != -100
    logit = testa(h[sel]).float()
    return torch.nn.functional.cross_entropy(logit, y[sel]), int(sel.sum())


_GIA_SCALDATO = set()      # il primo passo / la prima generazione del processo non contano nel budget


def sonno(tok, base, coppie, nome, cartella_adapter, *, rank=16, alpha=32, dropout=0.05, lr=2e-4, passi=150,
          micro=4, per_passo=8, max_len=320, generici=(), quota_generici=0.5, seme=1234, budget_secondi=None,
          continua_da=None, riscaldamento=0, strati=None,
          target=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
    """Addestra un LoRA (nuovo, o continua_da=cartella di un adapter salvato) e lo salva in cartella_adapter/nome
    insieme allo stato di AdamW (ottimizzatore.pt), cosi' la notte dopo riparte da dove era (critica, insidia 18).

    coppie: (prompt, bersaglio) gia' costruiti. Ogni passo = per_passo esempi, di cui quota_generici di ripasso.
    Se len(coppie) == passi * esempi di memoria per passo, ogni esempio si vede esattamente una volta (composizione
    della notte decisa da chi chiama). budget_secondi: ci si ferma quando i secondi GPU lo raggiungono (TP).
    Ritorna (modello base pulito, statistiche)."""
    semina(seme)
    rng = random.Random(seme)
    dati = _tokenizza(tok, coppie, max_len)
    gen = _tokenizza(tok, generici, max_len) if generici else []
    n_gen = int(round(per_passo * quota_generici)) if gen else 0
    n_dati = per_passo - n_gen
    if continua_da is not None:
        model = PeftModel.from_pretrained(base, str(continua_da), adapter_name=nome, is_trainable=True)
    else:
        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=list(target),
                         layers_to_transform=list(strati) if strati else None, task_type="CAUSAL_LM")
        model = get_peft_model(base, cfg, adapter_name=nome)
    model.train()
    base.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    parametri = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(parametri, lr=lr)
    if continua_da is not None and (Path(continua_da) / "ottimizzatore.pt").exists():
        opt.load_state_dict(torch.load(Path(continua_da) / "ottimizzatore.pt", map_location=DEV))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / riscaldamento) if riscaldamento else 1.0)
    conto, perdite, flusso, flusso_g, token, token_risp, tempi = {}, [], [], [], 0, 0, []
    pad = tok.pad_token_id
    fatti = 0
    while fatti < passi:
        if budget_secondi is not None and fatti > 0 and conto.get("gpu", 0) + tempi[-1] > budget_secondi:
            break                                   # il passo dopo sforerebbe il budget (almeno un passo si fa)
        if len(flusso) < n_dati:
            nuovo = list(range(len(dati)))
            rng.shuffle(nuovo)
            flusso += nuovo
        if gen and len(flusso_g) < n_gen:
            nuovo = list(range(len(gen)))
            rng.shuffle(nuovo)
            flusso_g += nuovo
        scelti = [dati[i] for i in flusso[:n_dati]] + [gen[i] for i in flusso_g[:n_gen]]
        flusso, flusso_g = flusso[n_dati:], flusso_g[n_gen:]
        rng.shuffle(scelti)
        chiave = "gpu" if "sonno" in _GIA_SCALDATO else "gpu_scartato"
        _GIA_SCALDATO.add("sonno")
        t_passo = conto.get(chiave, 0.0)
        with cronometro(conto, chiave):
            somma = 0.0
            for k in range(0, len(scelti), micro):
                mb = scelti[k:k + micro]
                L = max(len(x) for x, _ in mb)
                X = torch.tensor([x + [pad] * (L - len(x)) for x, _ in mb], device=DEV)
                Y = torch.tensor([y + [-100] * (L - len(y)) for _, y in mb], device=DEV)
                M = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in mb], device=DEV)
                loss, n_r = perdita_risposta(model, X, M, Y)
                loss = loss * len(mb) / len(scelti)
                loss.backward()
                somma += loss.item()
                token += int(M.sum())
                token_risp += n_r
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        tempi.append(round(conto[chiave] - t_passo, 4))
        fatti += 1
        perdite.append(somma)
        if fatti % 50 == 0:
            log(f"  sonno {nome}: passo {fatti}/{passi}, loss {sum(perdite[-50:]) / 50:.3f}, gpu {conto.get('gpu', 0):.0f}s")
    out = Path(cartella_adapter) / nome
    model.save_pretrained(out)
    torch.save(opt.state_dict(), percorso_adapter(cartella_adapter, nome) / "ottimizzatore.pt")
    base_pulito = model.unload()
    base_pulito.config.use_cache = True
    if hasattr(base_pulito, "peft_config"):
        del base_pulito.peft_config
    if hasattr(base_pulito, "disable_input_require_grads"):
        base_pulito.disable_input_require_grads()
    if hasattr(base_pulito, "gradient_checkpointing_disable"):
        base_pulito.gradient_checkpointing_disable()
    base_pulito.eval()
    stat = {"nome": nome, "esempi": len(dati), "passi": fatti, "secondi_gpu": round(conto.get("gpu", 0), 2),
            "secondi_scartati": round(conto.get("gpu_scartato", 0), 2), "token_visti": token,
            "token_risposta": token_risp, "loss_finale": round(sum(perdite[-10:]) / max(1, len(perdite[-10:])), 4)}
    log(f"  sonno {nome} finito: {stat}")
    stat["tempi_passo"] = tempi
    return base_pulito, stat


def percorso_adapter(cartella_adapter, nome):
    """peft salva un adapter con nome diverso da 'default' in cartella/nome/nome (bug trovato a secco il 26/11)."""
    p = Path(cartella_adapter) / nome
    return p / nome if (p / nome / "adapter_config.json").exists() else p


def carica_adapters(base, cartella_adapter, nomi):
    model = PeftModel.from_pretrained(base, percorso_adapter(cartella_adapter, nomi[0]), adapter_name=nomi[0])
    for n in nomi[1:]:
        model.load_adapter(percorso_adapter(cartella_adapter, n), adapter_name=n)
    model.eval()
    return model


@contextmanager
def con_adapter(model, nome):
    """nome=None -> modello base (adapter spenti); altrimenti attiva quell'adapter."""
    if nome is None:
        if hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                yield
        else:
            yield
    else:
        model.set_adapter(nome)
        yield


# ---------------------------------------------------------- generazione -------
@torch.no_grad()
def genera(tok, model, prompts, max_nuovi=768, batch=16, campiona=True, pensiero=True, seme=1234, conto=None):
    """Generazione a batch. Ritorna (testi completi con il blocco <think>, numero di token nuovi per testo).
    Niente output_logits (con 700 token di pensiero x 152k x batch 16 sarebbero GB di VRAM)."""
    semina(seme)
    conto = {} if conto is None else conto
    testi, lunghezze = [], []
    kw = dict(do_sample=True, **(QWEN_THINKING if pensiero else QWEN_NO_THINKING)) if campiona else dict(do_sample=False)
    # ordina per lunghezza: meno padding, batch piu' veloci; poi si rimette l'ordine originale
    ordine = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    ris = {}
    for i in range(0, len(ordine), batch):
        idx = ordine[i:i + batch]
        enc = tok([prompts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        chiave = "gpu" if "genera" in _GIA_SCALDATO else "gpu_scartato"
        _GIA_SCALDATO.add("genera")
        with cronometro(conto, chiave):
            out = model.generate(**enc, max_new_tokens=max_nuovi, pad_token_id=tok.pad_token_id, **kw)
        seq = out[:, enc["input_ids"].shape[1]:]
        for j, s in zip(idx, seq):
            n = int((s != tok.pad_token_id).sum())
            ris[j] = (tok.decode(s, skip_special_tokens=False).replace(tok.pad_token, "").replace("<|im_end|>", "").strip(), n)
    for j in range(len(prompts)):
        testi.append(ris[j][0])
        lunghezze.append(ris[j][1])
    return testi, lunghezze


def separa_pensiero(testo):
    """(pensiero, risposta). Se il pensiero non si chiude (troncato), risposta = ''."""
    if "</think>" in testo:
        a, b = testo.split("</think>", 1)
        return a.replace("<think>", "").strip(), b.strip()
    if "<think>" in testo:
        return testo.replace("<think>", "").strip(), ""
    return "", testo.strip()


@torch.no_grad()
def scelta_forzata(tok, model, prefissi, opzioni, batch=8):
    """Per ogni prefisso (prompt + pensiero chiuso + 'Risposta:'), probabilita' normalizzate delle opzioni.

    opzioni: lista di stringhe di continuazione, es. [" A", " B"]. Si somma il log-prob di tutti i token
    dell'opzione (sicuro anche se un'opzione e' di piu' token). Ritorna lista di liste di probabilita'."""
    tok_side = tok.padding_side
    tok.padding_side = "right"
    try:
        out = []
        for i in range(0, len(prefissi), batch):
            blocco = prefissi[i:i + batch]
            righe, info = [], []
            for p in blocco:
                a = tok(p, add_special_tokens=False)["input_ids"]
                for o in opzioni:
                    b = tok(o, add_special_tokens=False)["input_ids"]
                    righe.append(a + b)
                    info.append((len(a), len(b)))
            L = max(map(len, righe))
            X = torch.tensor([r + [tok.pad_token_id] * (L - len(r)) for r in righe], device=DEV)
            M = torch.tensor([[1] * len(r) + [0] * (L - len(r)) for r in righe], device=DEV)
            lp = torch.log_softmax(model(input_ids=X, attention_mask=M).logits.float(), -1)
            punti = []
            for k, (la, lb) in enumerate(info):
                s = sum(lp[k, la + t - 1, righe[k][la + t]].item() for t in range(lb))
                punti.append(s)
            for k in range(len(blocco)):
                s = punti[k * len(opzioni):(k + 1) * len(opzioni)]
                m = max(s)
                e = [math.exp(x - m) for x in s]
                out.append([x / sum(e) for x in e])
        return out
    finally:
        tok.padding_side = tok_side


def chiudi_pensiero(prompt, testo_generato, coda="Risposta:"):
    """Prefisso per la scelta forzata: prompt + pensiero generato (chiuso a forza se troncato) + coda."""
    pensiero, _ = separa_pensiero(testo_generato)
    return prompt + f"<think>\n{pensiero}\n</think>\n\n{coda}"


# ---------------------------------------------------------- lettura -----------
@torch.no_grad()
def logprob_lettere(tok, model, prompts, ids_lettere, batch=8, conto=None):
    """Un passaggio per prompt: log-prob delle lettere (softmax ristretta alle lettere) e massa totale sulle
    lettere (softmax su tutto il vocabolario). Padding a sinistra con position_ids = cumsum(maschera) - 1
    (critica, insidia 17); lm_head solo sull'ultima posizione (= logits_to_keep=1)."""
    interno, testa = parti(model)
    conto = {} if conto is None else conto
    out = [None] * len(prompts)
    ordine = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for i in range(0, len(ordine), batch):
        idx = ordine[i:i + batch]
        enc = tok([prompts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        with cronometro(conto, "gpu"):
            h = interno(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], position_ids=pos).last_hidden_state
            lp = torch.log_softmax(testa(h[:, -1]).float(), -1)
        sel = lp[:, ids_lettere]
        massa = sel.exp().sum(-1)
        rist = torch.log_softmax(sel, -1)
        for k, j in enumerate(idx):
            out[j] = (rist[k].tolist(), float(massa[k]))
    return out


@torch.no_grad()
def logprob_continuazioni(tok, model, coppie, batch=16, conto=None):
    """coppie (prefisso, continuazione): somma dei log-prob dei token della continuazione.
    Padding a destra; lm_head solo sulle posizioni della continuazione."""
    interno, testa = parti(model)
    conto = {} if conto is None else conto
    righe, info = [], []
    cache = {}
    for p, c in coppie:
        if p not in cache:
            cache[p] = tok(p, add_special_tokens=False)["input_ids"]
        a = cache[p]
        b = tok(c, add_special_tokens=False)["input_ids"]
        righe.append(a + b)
        info.append((len(a), len(b)))
    out = [0.0] * len(righe)
    ordine = sorted(range(len(righe)), key=lambda i: len(righe[i]))
    for i in range(0, len(ordine), batch):
        idx = ordine[i:i + batch]
        L = max(len(righe[j]) for j in idx)
        X = torch.tensor([righe[j] + [tok.pad_token_id] * (L - len(righe[j])) for j in idx], device=DEV)
        M = torch.tensor([[1] * len(righe[j]) + [0] * (L - len(righe[j])) for j in idx], device=DEV)
        with cronometro(conto, "gpu"):
            h = interno(input_ids=X, attention_mask=M).last_hidden_state
            for k, j in enumerate(idx):
                la, lb = info[j]
                pos = torch.arange(la - 1, la + lb - 1, device=DEV)
                lp = torch.log_softmax(testa(h[k, pos]).float(), -1)
                bersagli = X[k, la:la + lb]
                out[j] = float(lp.gather(1, bersagli[:, None]).sum())
    return out


# ---------------------------------------------------------- salute ------------
@torch.no_grad()
def perplessita(tok, model, testi):
    nll, n = 0.0, 0
    for t in testi:
        enc = tok(t, return_tensors="pt").to(DEV)
        loss = model(**enc, labels=enc["input_ids"]).loss
        k = enc["input_ids"].shape[1] - 1
        nll += loss.item() * k
        n += k
    return round(math.exp(nll / n), 2)


def vram_picco_gb():
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0


# ---------------------------------------------------------- statistica --------
def bootstrap_appaiato(diff, n=10000, seme=0):
    """diff: differenze per unita' (es. per diario o per regola). Ritorna (media, ic95_basso, ic95_alto) in punti %."""
    if not diff:
        return None
    rng = random.Random(seme)
    medie = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(n))
    return (round(100 * sum(diff) / len(diff), 1), round(100 * medie[int(0.025 * n)], 1),
            round(100 * medie[int(0.975 * n)], 1))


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

DOMANDE_GENERICHE = [
    "Spiegami in breve come funziona la fotosintesi.", "Quali sono i pianeti del sistema solare?",
    "Come si prepara il caffe' con la moka?", "Perche' gli uccelli migrano in inverno?",
    "Dammi tre consigli per dormire meglio.", "Cos'e' un algoritmo di ordinamento?",
    "Riassumi la trama dei Promessi Sposi in quattro frasi.", "Come si calcola l'area di un cerchio?",
    "Quali sono le regioni d'Italia che si affacciano sul mare Adriatico?", "Come si coltiva il basilico sul balcone?",
    "Che differenza c'e' tra clima e meteo?", "Scrivi una breve ricetta per la pasta al pomodoro.",
    "Cosa fa il cuore nel corpo umano?", "Spiega cos'e' una frazione a un bambino di dieci anni.",
    "Come funziona un treno elettrico?", "Quali sono i vantaggi di andare in bicicletta?",
]


def generici_auto(tok, base, n_token=160, seme=1234):
    """Ripasso di mantenimento: risposte del modello stesso (senza pensiero) a domande generiche, prima del sonno.
    Si ripassa cio' che il modello sa gia' dire, non testo esterno (come il replay di mantenimento dell'esp. 2/3)."""
    prompts = [prompt_chat(tok, q, pensiero=False) for q in DOMANDE_GENERICHE]
    testi, _ = genera(tok, base, prompts, max_nuovi=n_token, campiona=False, pensiero=False, seme=seme)
    return [(p, separa_pensiero(t)[1] + FINE_TURNO) for p, t in zip(prompts, testi) if separa_pensiero(t)[1]]
