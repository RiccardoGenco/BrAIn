"""Funzioni condivise: log, caricamento modello, sonno (LoRA), generazione, vettori, entropia, perplessita'."""
import json
import math
import random
import time
from datetime import datetime

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import config as C

DEV = "cuda" if torch.cuda.is_available() else "cpu"
_LOG = None


# ---------------------------------------------------------------- log ---------
def log(msg):
    """Scrive su console e su BRAIN\\logs\\esp3_<data>.log (un file per run)."""
    global _LOG
    if _LOG is None:
        C.DIR_LOG.mkdir(parents=True, exist_ok=True)
        _LOG = C.DIR_LOG / f"esp3_{datetime.now():%Y%m%d_%H%M%S}.log"
    riga = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(riga, flush=True)
    with open(_LOG, "a", encoding="utf-8") as f:
        f.write(riga + "\n")


def salva_json(nome, obj):
    C.DIR_RISULTATI.mkdir(parents=True, exist_ok=True)
    (C.DIR_RISULTATI / nome).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def carica_json(nome):
    return json.loads((C.DIR_RISULTATI / nome).read_text(encoding="utf-8"))


# ------------------------------------------------------------- modello --------
def trova_modello():
    """Cerca la cartella con config.json del modello voluto dentro CARTELLA_MODELLI."""
    cand = [p.parent for p in C.CARTELLA_MODELLI.rglob("config.json")]
    giusti = [p for p in cand if C.NOME_MODELLO.lower() in str(p).lower()]
    if not giusti:
        raise FileNotFoundError(f"{C.NOME_MODELLO} non trovato in {C.CARTELLA_MODELLI}: {cand}")
    return min(giusti, key=lambda p: len(str(p)))


def carica_base():
    path = trova_modello()
    log(f"Carico {path}")
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(DEV)
    model.eval()
    return tok, model


def prompt_chat(tok, domanda, contesto=None):
    msg = domanda if contesto is None else f"Dal tuo diario:\n{contesto}\n\nDomanda: {domanda}"
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


# --------------------------------------------------------------- sonno --------
@torch.no_grad()
def loss_memoria(tok, model, esempi, bs=16):
    """Loss media (per esempio) sui soli esempi di memoria, senza gradiente."""
    model.eval(); tot, n = 0.0, 0
    es = list(esempi)
    for i in range(0, len(es), bs):
        ids, lab = [], []
        for q, a in es[i:i + bs]:
            p = tok(prompt_chat(tok, q), add_special_tokens=False)["input_ids"]
            r = tok(a + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
            ids.append((p + r)[: C.MAX_LEN]); lab.append(([-100] * len(p) + r)[: C.MAX_LEN])
        L = max(map(len, ids)); pad = tok.pad_token_id
        X = torch.tensor([x + [pad] * (L - len(x)) for x in ids], device=DEV)
        Y = torch.tensor([y + [-100] * (L - len(y)) for y in lab], device=DEV)
        M = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids], device=DEV)
        logits = model(input_ids=X, attention_mask=M).logits[:, :-1].float()
        tgt = Y[:, 1:]
        ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt, ignore_index=-100, reduction="none")
        per = ce.sum(1) / (tgt != -100).sum(1).clamp(min=1)
        tot += per.sum().item(); n += len(ids)
    return tot / max(1, n)


def sonno(tok, base, esempi, nome, rank, generici=(), seme=None):
    """Addestra un LoRA nuovo sul modello base e lo salva in DIR_ADAPTER/nome. Ritorna statistiche."""
    seme = C.SEME if seme is None else seme
    rng = random.Random(seme)
    torch.manual_seed(seme)
    dati = list(esempi)
    n_gen = int(len(dati) * C.REPLAY_MANTENIMENTO / max(1e-9, 1 - C.REPLAY_MANTENIMENTO))
    dati += rng.choices(list(generici), k=n_gen) if generici else []   # stessa frazione di replay per tutti
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=C.TARGET, task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg, adapter_name=nome)
    model.train()
    base.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=C.LR)
    passi, t0, perdite = 0, time.time(), []
    tot_passi = C.PASSI if C.EPOCHE is None else max(C.PASSI_MIN, math.ceil(C.EPOCHE * len(dati) / C.BATCH))
    if C.EPOCHE is not None and C.LOSS_OBIETTIVO is not None:
        tot_passi = C.PASSI_MAX
    flusso = []
    while passi < tot_passi:
        if len(flusso) < C.BATCH:
            nuovo = list(dati)
            rng.shuffle(nuovo)
            flusso += nuovo
        batch, flusso = flusso[:C.BATCH], flusso[C.BATCH:]
        if True:
            ids, lab = [], []
            for q, a in batch:
                p = tok(prompt_chat(tok, q), add_special_tokens=False)["input_ids"]
                r = tok(a + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
                x = (p + r)[: C.MAX_LEN]
                ids.append(x)
                lab.append(([-100] * len(p) + r)[: C.MAX_LEN])
            L = max(map(len, ids))
            pad = tok.pad_token_id
            X = torch.tensor([x + [pad] * (L - len(x)) for x in ids], device=DEV)
            Y = torch.tensor([y + [-100] * (L - len(y)) for y in lab], device=DEV)
            M = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids], device=DEV)
            loss = model(input_ids=X, attention_mask=M, labels=Y).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            passi += 1
            perdite.append(loss.item())
            # Run 2: la media mobile includeva il ripasso generico (loss bassa: e' testo del modello stesso),
            # quindi il monolite si fermava senza aver imparato i ricordi. Ora ogni 10 passi si misura la loss
            # sui SOLI esempi di memoria e ci si ferma quando quella e' sotto l'obiettivo.
            if (C.EPOCHE is not None and C.LOSS_OBIETTIVO is not None and passi >= C.PASSI_MIN
                    and passi % 10 == 0):
                lm = loss_memoria(tok, model, esempi)
                model.train()
                if lm < C.LOSS_OBIETTIVO:
                    log(f"  sonno {nome}: loss sui ricordi {lm:.3f} < {C.LOSS_OBIETTIVO} al passo {passi}")
                    break
            if passi % 30 == 0:
                eta = (time.time() - t0) / passi * (tot_passi - passi) / 60
                log(f"  sonno {nome}: passo {passi}/{tot_passi}, loss media {sum(perdite[-30:]) / 30:.3f}, ETA sonno ~{eta:.1f} min")
    # peft salva un adapter con nome non-default in <cartella>/<nome>/: si salva nella cartella madre
    C.DIR_ADAPTER.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(C.DIR_ADAPTER))
    base_pulito = model.unload()          # toglie il LoRA e ridà il modello base intatto
    base_pulito.config.use_cache = True
    if hasattr(base_pulito, "peft_config"):
        del base_pulito.peft_config
    if hasattr(base_pulito, "disable_input_require_grads"):
        base_pulito.disable_input_require_grads()
    if hasattr(base_pulito, "gradient_checkpointing_disable"):
        base_pulito.gradient_checkpointing_disable()
    base_pulito.eval()
    stat = {"nome": nome, "rank": rank, "esempi": len(dati), "passi": passi, "secondi": round(time.time() - t0, 1),
            "loss_finale": round(sum(perdite[-10:]) / len(perdite[-10:]), 4)}
    log(f"  sonno {nome} finito: {stat}")
    return base_pulito, stat


def carica_adapters(base, nomi):
    """PeftModel con piu' adapter caricati (uno attivo alla volta, scelto con set_adapter)."""
    model = PeftModel.from_pretrained(base, str(C.DIR_ADAPTER / nomi[0]), adapter_name=nomi[0])
    for n in nomi[1:]:
        model.load_adapter(str(C.DIR_ADAPTER / n), adapter_name=n)
    model.eval()
    return model


# ---------------------------------------------------------- generazione -------
@torch.no_grad()
def genera(tok, model, prompts, max_nuovi=C.MAX_NUOVI_TOKEN):
    """Generazione greedy a batch. Ritorna (testi, entropia media dei primi 10 token per risposta)."""
    testi, entropie = [], []
    for i in range(0, len(prompts), C.BATCH_GEN):
        enc = tok(prompts[i:i + C.BATCH_GEN], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        out = model.generate(**enc, max_new_tokens=max_nuovi, do_sample=False, output_logits=True,
                             return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
        seq = out.sequences[:, enc["input_ids"].shape[1]:]
        testi += tok.batch_decode(seq, skip_special_tokens=True)
        lg = torch.stack(out.logits[:10], 1).float()           # [B, T, V] logit grezzi (niente -inf)
        ent = torch.special.entr(lg.softmax(-1)).sum(-1)        # [B, T]
        fine = (seq[:, :lg.shape[1]] == tok.eos_token_id) | (seq[:, :lg.shape[1]] == tok.pad_token_id)
        vivo = (fine.cumsum(1) - fine.int()) == 0               # passi fino al primo EOS incluso
        entropie += ((ent * vivo).sum(1) / vivo.sum(1).clamp(min=1)).tolist()
    return [t.strip() for t in testi], entropie


@torch.no_grad()
def vettori(tok, model, testi, strato=C.STRATO_VETTORI):
    """Vettore-momento: media degli stati nascosti di uno strato centrale (come nell'esp.1)."""
    out = []
    for t in testi:                                             # uno alla volta: niente padding, niente NaN
        enc = tok(t, return_tensors="pt").to(DEV)
        hs = model(**enc, output_hidden_states=True).hidden_states
        v = hs[strato if strato is not None else len(hs) // 2][0].float().mean(0, keepdim=True)
        out.append(torch.nn.functional.normalize(v, dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def perplessita(tok, model, testi=C.TESTO_GENERICO):
    nll, n = 0.0, 0
    for t in testi:
        enc = tok(t, return_tensors="pt").to(DEV)
        loss = model(**enc, labels=enc["input_ids"]).loss
        k = enc["input_ids"].shape[1] - 1
        nll += loss.item() * k
        n += k
    return round(math.exp(nll / n), 2)
