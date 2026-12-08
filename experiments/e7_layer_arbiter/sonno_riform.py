# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# E10 step B: sleep with reformulations - write-up: docs/experiments/E10_meaning_across_forms.md
"""Passo B (3/12, revisione "concetto, non forma"): il SONNO con riformulazioni insegna il significato invece della parola?
Write-up: docs/experiments/E10_meaning_across_forms.md. Mondo e LoRA di MONDO4 (mondo4.py, lora_mondo4.py).
Bracci a PARITA' di testi e passi (72 testi = 24 episodi x 3, dose 64, LoRA r4 down_proj su tutti gli strati):
  STESSA   ogni episodio ripetuto 3 volte identico (il sonno "rivive" sempre la stessa forma)
  RIFORM   episodio + 2 riformulazioni GENERATE DAL MODELLO STESSO, frase per frase (due consegne diverse)
  ORDINE   episodio + 2 copie con le frasi in ordine diverso (piu' testi, nessuna parola nuova: controllo)
Mondi: 5 tipi x semi 1,3 (regola in forma parafrasi: sonde con parafrasi TENUTA mai vista) + seme 2 (forma parola).
Uscita risultati_sonno_riform.json. GPU. Prova a secco: BRAIN_FINTO=1."""
import json, os, random, statistics, time
import mondo4 as W
import lora_mondo4 as L

FINTO = L.FINTO
SEMI = [int(x) for x in os.environ.get("SEMI", "1,3,2").split(",")]
TIPI = os.environ.get("TIPI", ",".join(W.TIPI)).split(",")
CONSEGNE = ["Riscrivi questa frase con parole completamente diverse, mantenendo esattamente lo stesso significato. "
            "Rispondi solo con la nuova frase.\nFrase: {f}",
            "Come la descriverebbe un'altra persona, senza usare nessuna delle stesse parole? Stesso significato, una sola "
            "frase. Rispondi solo con la frase.\nFrase: {f}"]


class Riformulatore:
    def __init__(self, M):
        self.M, self.cache = M, {}

    def __call__(self, frase, k):
        key = (frase, k)
        if key not in self.cache:
            if FINTO:
                self.cache[key] = " ".join(reversed(frase.split())) + f" ({k})"
            else:
                lm = self.M.lm
                out = lm.genera(lm.chat(CONSEGNE[k].format(f=frase), thinking=False), 60).strip().split("\n")[0].strip()
                self.cache[key] = out if len(out) > 5 else frase
        return self.cache[key]


def frasi_scena(desc):
    import re
    return [s for s in re.split(r"(?<=[.!?])\s+", desc.strip()) if s]


def testi_braccio(m, braccio, R, rng):
    out, et = [], []
    for e in m["episodi"]:
        fr = frasi_scena(e["desc"])
        varianti = [fr]
        for k in range(2):
            if braccio == "STESSA":
                v = list(fr)
            elif braccio == "RIFORM":
                v = [R(f, k) for f in fr]
                rng.shuffle(v)
            else:  # ORDINE
                v = list(fr)
                rng.shuffle(v)
            varianti.append(v)
        for v in varianti:
            out.append(W.P_SCENA.format(scena=" ".join(v)))
            et.append(e["esito"])
    return out, et


def main():
    t0 = time.time()
    M = L.Finto() if FINTO else L.Vero()
    R = Riformulatore(M)
    tutti = list(range(M.n))
    tenute = {s for d in W.TENUTA.values() for s in d.values()}
    righe = []
    for seme in SEMI:
        for tipo in TIPI:
            m = W.mondo(tipo, seme)
            sd = [W.P_SCENA.format(scena=s["desc"]) for s in m["sonde"]]
            riga = {"tipo": tipo, "seme": seme, "regola": m["regola"], "forma": m["forma_regola"], "bracci": {}}
            if not FINTO:
                riga["base"] = L.brier(M.base(sd), m["vero"])
            for braccio in ("STESSA", "RIFORM", "ORDINE"):
                tr, et = testi_braccio(m, braccio, R, random.Random(seme * 100 + len(braccio)))
                t1 = time.time()
                ps, dg = M.corsa(tr, et, sd, tutti, seme)
                b = L.brier(ps, m["vero"])
                h = W.miglior_h(ps, m["sonde"], L.brier)
                riga["bracci"][braccio] = {"brier": b, "h": h, "esatta": W.esatta(h, m), "secondi": round(time.time() - t1, 1),
                                           "loss": dg["loss"], "p": ps}
            righe.append(riga)
            fuga = sum(v in tenute for v in R.cache.values())
            L.log(f"{tipo} s{seme} ({m['forma_regola']}) '{m['regola']}': " +
                  "; ".join(f"{b} {v['brier']:.3f} '{v['h']}' {v['secondi']}s" for b, v in riga["bracci"].items()) +
                  f"; riformulazioni {len(R.cache)} (uguali a frasi TENUTE: {fuga}); {round(time.time() - t0)} s")
            json.dump({"righe": righe, "riformulazioni": {f"{k[1]}|{k[0]}": v for k, v in R.cache.items()}},
                      open(L.QUI / "risultati_sonno_riform.json", "w", encoding="utf-8"), ensure_ascii=False, default=str)
            if len(righe) == 1 and time.time() - t0 > float(os.environ.get("MAX_PRIMO", "1200")):
                raise SystemExit(f"STOP costo: primo mondo {round(time.time() - t0)} s")
    # ---- criteri fissati prima (PROTOCOLLO_B.md) ----
    from scipy.stats import wilcoxon
    par = [r for r in righe if r["forma"] == "parafrasi"]
    pw = [r for r in righe if r["forma"] == "parola"]
    def mb(rr, b):
        return statistics.mean(r["bracci"][b]["brier"] for r in rr) if rr else float("nan")
    s, c, o = ([r["bracci"][b]["brier"] for r in par] for b in ("STESSA", "RIFORM", "ORDINE"))
    p_cs = wilcoxon(c, s, alternative="less").pvalue if len(par) > 5 else float("nan")
    B1 = mb(par, "RIFORM") <= 0.7 * mb(par, "STESSA") and p_cs < 0.05
    B2 = mb(par, "ORDINE") >= mb(par, "STESSA") - 0.01
    B3 = mb(pw, "RIFORM") <= mb(pw, "STESSA") + 0.02
    esatte = {b: f"{sum(r['bracci'][b]['esatta'] for r in par)}/{len(par)}" for b in ("STESSA", "RIFORM", "ORDINE")}
    esito = {"parafrasi": {b: round(mb(par, b), 3) for b in ("STESSA", "RIFORM", "ORDINE")},
             "parola": {b: round(mb(pw, b), 3) for b in ("STESSA", "RIFORM", "ORDINE")},
             "p_RIFORM<STESSA": p_cs, "B1_riform_30pct_meglio": B1, "B2_ordine_non_aiuta": B2, "B3_parola_non_peggiora": B3,
             "regola_esatta_parafrasi": esatte,
             "base_parafrasi": round(statistics.mean(r["base"] for r in par), 3) if par and "base" in par[0] else None}
    L.log(f"ESITO: {esito}")
    json.dump({"esito": esito, "righe": righe, "riformulazioni": {f"{k[1]}|{k[0]}": v for k, v in R.cache.items()},
               "secondi": round(time.time() - t0)},
              open(L.QUI / "risultati_sonno_riform.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
