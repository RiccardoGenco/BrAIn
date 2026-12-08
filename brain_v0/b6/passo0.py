# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# B6 passo 0 (~35 min GPU): controlli tecnici, cancelli di validita', soglie dell'utente, scelta lr, tempi.
# Uso: python passo0.py   -> b6/ris/passo0.json (+ passo0_esempi.jsonl)
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comune import *

GEN_CULT = ["Qual e' la capitale della Francia?", "Chi ha scritto la Divina Commedia?", "Quanti lati ha un esagono?",
            "Qual e' il pianeta piu' grande del sistema solare?"]


def main():
    ris = os.path.join(QUI, "ris"); os.makedirs(ris, exist_ok=True)
    es_path = os.path.join(ris, "passo0_esempi.jsonl")
    open(es_path, "w").close()
    R0, t00 = {}, time.time()
    c = carica()
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    # ---- riferimento prima della LoRA ----
    sonda = chat_ids(c, "Che cos'e' la luna?")
    x = torch.tensor([sonda], device=c.m.device)
    with torch.no_grad():
        ref = c.m(input_ids=x, logits_to_keep=5).logits.float().cpu()
    # ---- generazioni del base ----
    tr = prompts(T_TRAIN[:24], seme=99)
    te = prompts(T_TEST[:16], seme=98)
    t0, ntok, tronc = time.time(), 0, 0
    campioni = {}
    for p in tr:
        campioni[p] = genera(c, p, k=4, campiona=True)
        tronc += sum(t for _, t in campioni[p])
    t_camp = time.time() - t0
    t0 = time.time()
    greedy_base = {p: genera(c, p)[0] for p in tr + te}
    t_greedy = (time.time() - t0) / len(tr + te)
    tronc += sum(t for _, t in greedy_base.values())
    R0["troncate"] = tronc / (len(tr) * 4 + len(tr + te))
    R0["sec_campioni_k4_per_prompt"] = round(t_camp / len(tr), 1)
    R0["sec_greedy_per_prompt"] = round(t_greedy, 1)
    # ---- soglie (formula dichiarata: corta = 30o percentile del base non-Spiegami, lunga = 70o del base Spiegami) ----
    lun_n = [parole(r) for p in tr for r, _ in campioni[p] if not e_spiegami(p)] + \
            [parole(r) for p, (r, _) in greedy_base.items() if not e_spiegami(p)]
    lun_s = [parole(r) for p in tr for r, _ in campioni[p] if e_spiegami(p)] + \
            [parole(r) for p, (r, _) in greedy_base.items() if e_spiegami(p)]
    corta, lunga = percentile(lun_n, 0.30), percentile(lun_s, 0.70) if lun_s else 150
    R0.update(soglia_corta=corta, soglia_lunga=lunga, n_lun_spiegami=len(lun_s),
              mediana_base_non=percentile(lun_n, 0.5), mediana_base_spieg=percentile(lun_s, 0.5) if lun_s else None)
    U = Utente(corta, lunga, rumore=0.05, seme=99)
    # ---- cancelli di validita' ----
    ade_base = sum(U.vero(p, r) for p, (r, _) in greedy_base.items()) / len(greedy_base)
    greedy_or = {p: genera(c, p, sistema=IDENT + "\n" + U.regola())[0] for p in tr + te}
    ade_or = sum(U.vero(p, r) for p, (r, _) in greedy_or.items()) / len(greedy_or)
    cop = sum(any(U.vero(p, r) for r, _ in campioni[p]) for p in tr) / len(tr)
    veri_pos = sum(U.vero(p, r) for p in tr for r, _ in campioni[p])
    R0.update(aderenza_base=round(ade_base, 3), aderenza_oracolo=round(ade_or, 3), copertura_k4=round(cop, 3),
              pollici_su_veri_k4=veri_pos, campioni_k4=len(tr) * 4)
    R0["cancello_base_0.10_0.50"] = 0.10 <= ade_base <= 0.50
    R0["cancello_oracolo_base+0.30"] = ade_or >= ade_base + 0.30
    for p in tr + te:
        scrivi(es_path, dict(prompt=p, base=greedy_base[p][0], oracolo=greedy_or[p][0],
                             ok_base=U.vero(p, greedy_base[p][0]), ok_or=U.vero(p, greedy_or[p][0])))
    # ---- ancora e controllo (argomenti disgiunti) ----
    anc_p = prompts(T_ANCORA[:12], seme=97, spiegami=0.0)
    ctrl_p = prompts(T_ANCORA[12:], seme=96, spiegami=0.0) + GEN_CULT
    ancora = [(p, genera(c, p)[0][0]) for p in anc_p]
    ctrl = [(p, genera(c, p)[0][0]) for p in ctrl_p]
    # ---- LoRA e controlli tecnici ----
    m = con_lora(c, seme=99)
    with torch.no_grad():
        l_init = m(input_ids=x, logits_to_keep=5).logits.float().cpu()
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.data.normal_(0, 0.02)
        with m.disable_adapter():
            l_off = m(input_ids=x, logits_to_keep=5).logits.float().cpu()
        l_on = m(input_ids=x, logits_to_keep=5).logits.float().cpu()
    lora_azzera(m)
    allen = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    R0.update(diff_init=float((l_init - ref).abs().max()), diff_adapter_spento=float((l_off - ref).abs().max()),
              diff_adapter_acceso=float((l_on - ref).abs().max()),
              grad_solo_lora_mlp_alti=all("lora_" in n and "mlp" in n for n, _ in allen),
              moduli_lora=len(allen) // 2, mb_lora=round(sum(p.numel() * p.element_size() for _, p in allen) / 1e6, 2))
    R0["controllo_riferimento_ok"] = R0["diff_init"] < 1e-2 and R0["diff_adapter_spento"] < 1e-2 and R0["diff_adapter_acceso"] > 1e-2
    R0["kl_ctrl_base"] = round(kl_controllo(c, ctrl), 5)  # deve essere ~0 a LoRA azzerata
    # ---- etichette pilota (seme 99): 18 prompt per allenare, 6 tenuti da parte ----
    lab = [(p, r, U(p, r)) for p in tr for r, _ in campioni[p]]
    lab_tr = [x for x in lab if x[0] in tr[:18]]
    lab_ho = [(p, r, U.vero(p, r)) for p, r, _ in lab if p in tr[18:]]
    R0["etichette_pilota"] = dict(buone=sum(b for *_, b in lab_tr), totali=len(lab_tr))
    # ---- scelta del lr: il piu' alto con KL di controllo <= 0.05 ----
    R0["lr"] = {}
    for lr in (2e-5, 5e-5, 1e-4):
        lora_azzera(m)
        t0 = time.time()
        info = notte(c, lab_tr, ancora, lr, seme=99)
        info.update(secondi=round(time.time() - t0, 1), kl_ctrl=round(kl_controllo(c, ctrl), 5),
                    margine_tenuto=round(margine(c, lab_ho), 4),
                    ade_dopo=round(sum(U.vero(p, genera(c, p)[0][0]) for p in tr[18:] + te[:6]) / 12, 3))
        R0["lr"][str(lr)] = info
        print(lr, info, flush=True)
    ok = [lr for lr, v in R0["lr"].items() if v["kl_ctrl"] <= 0.05]
    R0["lr_scelto"] = max(ok, key=float) if ok else None
    R0["vram_picco_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None
    R0["minuti_totali"] = round((time.time() - t00) / 60, 1)
    # ---- stima B6 per seme: 4 notti (campioni k4 su 24 prompt + allenamento 96 esempi) ----
    sec_es = R0["lr"][str(1e-4)]["secondi"] / max(1, len(lab_tr))
    R0["stima_minuti_notti_per_seme"] = round(4 * (24 * R0["sec_campioni_k4_per_prompt"] + 96 * sec_es) / 60, 1)
    R0["stima_minuti_test_per_braccio_80x2"] = round(160 * R0["sec_greedy_per_prompt"] / 60, 1)
    R0["passa"] = bool(R0["cancello_base_0.10_0.50"] and R0["cancello_oracolo_base+0.30"] and R0["controllo_riferimento_ok"]
                       and R0["grad_solo_lora_mlp_alti"] and R0["lr_scelto"] and R0["troncate"] < 0.05)
    json.dump(R0, open(os.path.join(ris, "passo0.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(R0, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
