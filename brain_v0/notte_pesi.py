# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# brAIn v0 - corteccia che impara di notte: UNA LoRA condivisa del 2B che cresce notte dopo notte.
# Si allena solo sul vissuto: la giornata rivissuta in ordine, i fatti degli episodi, le lezioni, e le risposte
# che all'utente sono piaciute (rinforzo: le risposte con "no" non si ripassano). Replay pesato delle notti passate.
import os, random, time, zlib
import torch

R, ALFA, LR, EPOCHE, MAXTOK = 16, 32, 3e-4, 6, 640
IDENT = "Sei brAIn, una mente artificiale giovane che vive sul PC del suo utente. Rispondi in italiano."
CUE_RIVIVI = "Rivivi una conversazione che hai avuto con l'utente."
CUE_FATTI = "Cosa ricordi di quello che e' successo?"
CUE_LEZ = "Cosa hai imparato su come comportarti con l'utente?"


def bersagli(m):
    """Moduli lineari del solo linguaggio (niente occhio)."""
    suff = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    return [n for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and n.endswith(suff)
            and "visual" not in n and "vision" not in n]


def applica(corteccia, cartella, allenabile=False):
    from peft import PeftModel, LoraConfig, get_peft_model
    type(corteccia).carica(corteccia)  # metodo originale (il server lo avvolge)
    m = corteccia.m
    if hasattr(m, "peft_config"):
        if allenabile:
            for n, p in m.named_parameters():
                p.requires_grad = "lora_" in n
        return m
    if os.path.exists(os.path.join(cartella, "adapter_config.json")):
        m = PeftModel.from_pretrained(m, cartella, is_trainable=allenabile)
    elif allenabile:
        m = get_peft_model(m, LoraConfig(r=R, lora_alpha=ALFA, lora_dropout=0.0, target_modules=bersagli(m)))
    corteccia.m = m
    return m


def tok(corteccia):
    return getattr(corteccia.proc, "tokenizer", corteccia.proc)


def esempio(corteccia, domanda, risposta):
    t = tok(corteccia)
    msg = [{"role": "system", "content": IDENT}, {"role": "user", "content": domanda}]
    kw = dict(tokenize=False, enable_thinking=False)
    try:
        pre = t.apply_chat_template(msg, add_generation_prompt=True, **kw)
        tutto = t.apply_chat_template(msg + [{"role": "assistant", "content": risposta}], **kw)
    except TypeError:
        kw.pop("enable_thinking")
        pre = t.apply_chat_template(msg, add_generation_prompt=True, **kw)
        tutto = t.apply_chat_template(msg + [{"role": "assistant", "content": risposta}], **kw)
    ids = t(tutto, add_special_tokens=False)["input_ids"][:MAXTOK]
    n = min(len(t(pre, add_special_tokens=False)["input_ids"]), len(ids) - 1)
    lab = [-100] * n + ids[n:]
    return ids, lab


def materiale(ev, sens, riassunti, lezioni, con_sensazioni=True):
    """ev: [(id, ts, chi, tipo, testo)]. Ritorna lista (domanda, risposta, peso)."""
    es, righe, ultimo_r = [], [], None
    for eid, _, chi, tipo, t in ev:
        v = sens.get(eid, 0) if con_sensazioni else 0
        if chi == "brain":
            if v < 0:
                continue  # il "no" non si ripassa
            righe.append(f"brAIn: {t}")
            if ultimo_r and v > 0:
                es.append((ultimo_r, t, 2.0))  # rinforzo: la risposta piaciuta, nella sua situazione
        else:
            ultimo_r = t
            righe.append(f"Utente: {t}" + (" [mi ha mostrato un'immagine]" if tipo != "testo" else ""))
    if righe:
        es.append((CUE_RIVIVI, "\n".join(righe), 1.0))
    es += [(CUE_FATTI, r, 1.0) for r in riassunti]
    if lezioni and con_sensazioni:
        es.append((CUE_LEZ, "\n".join(lezioni), 1.0))
    return es


def replay(diario, n, escludi):
    """Ricordi vecchi ripassati, scelti per importanza+richiami (anti-oblio)."""
    r = diario.q("select id, riassunto, testo_zip, importanza + richiami from ricordi where tipo='episodio' "
                 "and testo_zip is not null")
    r = [x for x in r if x[0] not in escludi]
    if not r:
        return []
    scelti = random.choices(r, weights=[1 + max(0, x[3]) for x in r], k=min(n, len(r)))
    out = []
    for _, riass, z, _ in {x[0]: x for x in scelti}.values():
        out += [(CUE_FATTI, riass, 1.0), (CUE_RIVIVI, zlib.decompress(z).decode("utf-8"), 1.0)]
    return out


def allena(corteccia, cartella, esempi, seme=0):
    random.seed(seme); torch.manual_seed(seme)
    t0 = time.time()
    m = applica(corteccia, cartella, allenabile=True)
    m.train()
    try:
        m.gradient_checkpointing_enable(); m.enable_input_require_grads()
    except Exception:
        pass
    par = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(par, lr=LR)
    dati = [(esempio(corteccia, d, r), w) for d, r, w in esempi]
    passi, perdite = 0, []
    for _ in range(EPOCHE):
        random.shuffle(dati)
        for (ids, lab), w in dati:
            x = torch.tensor([ids], device=m.device)
            y = torch.tensor([lab], device=m.device)
            loss = m(input_ids=x, labels=y).loss * w
            loss.backward(); opt.step(); opt.zero_grad(); passi += 1
            perdite.append(loss.item() / w)
    m.eval()
    try:
        m.gradient_checkpointing_disable()
    except Exception:
        pass
    os.makedirs(cartella, exist_ok=True)
    m.save_pretrained(cartella)
    mb = sum(os.path.getsize(os.path.join(cartella, f)) for f in os.listdir(cartella)) / 1e6
    return dict(esempi=len(esempi), passi=passi, perdita_inizio=round(sum(perdite[:5]) / 5, 3),
                perdita_fine=round(sum(perdite[-5:]) / 5, 3), secondi=round(time.time() - t0, 1), mb=round(mb, 1))


@torch.no_grad()
def genera(corteccia, domanda, max_token=120):
    """Risposta a memoria: nessun diario, nessun ricordo nel prompt. Greedy."""
    t = tok(corteccia)
    msg = [{"role": "system", "content": IDENT}, {"role": "user", "content": domanda}]
    try:
        s = t.apply_chat_template(msg, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        s = t.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
    x = t(s, return_tensors="pt", add_special_tokens=False).to(corteccia.m.device)
    y = corteccia.m.generate(**x, max_new_tokens=max_token, do_sample=False)
    return t.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).split("</think>")[-1].strip()
