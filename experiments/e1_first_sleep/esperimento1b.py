"""brAIn - Esperimento 1b: dove si rompe la catena?

La run 2 ha mostrato che dopo il sonno il modello NON riordina meglio, ma che lo 0.6B
fallisce il riordino anche con il diario davanti. Qui separiamo tre domande:
  1. RICORDO LIBERO   - il ricordo e' nei pesi? ("Cosa hai fatto il 2 giugno?" e una
                        formulazione mai vista in allenamento)
  2. RICONOSCIMENTO   - tra le 24 permutazioni, quale trova piu' probabile il modello?
                        (non richiede di 'ragionare', solo di riconoscere l'ordine giusto)
  3. RIORDINO PENSATO - riordino con modalita' thinking: il modello puo' prima
                        richiamare il ricordo e poi usarlo.
"""
import itertools, json, random, time, torch
import esperimento1 as E
from esperimento1 import tok, chat, DEV, L
from brain_log import RunLog

OUT = E.Path(__file__).parent / "risultati"
N_THINK = 4

def order_in(text, events):
    low = text.lower()
    pos = {e: low.find(e.lower()) for e in events}
    found = [e for e in events if pos[e] >= 0]
    return sorted(found, key=lambda e: pos[e])

def recall(model, ep):
    out = {}
    for name, q in [("allenata", f"Cosa hai fatto {ep['giorno']}?"),
                    ("nuova", f"Elenca in ordine cronologico le cose che hai fatto {ep['giorno']}.")]:
        ans = E.generate(model, chat(q), n=80)
        found = order_in(ans, ep["eventi"])
        out[name] = {"risposta": ans, "trovati": len(found),
                     "ordine_giusto": int(found == ep["eventi"]),
                     "tau": E.kendall(found, ep["eventi"]) if len(found) == 4 else None}
    return out

@torch.no_grad()
def rank_perms(model, ep, contesto=None):
    """Log-probabilita' (media per token) di ognuna delle 24 sequenze; rango di quella vera."""
    pre = f"Ecco il diario di {ep['giorno']}: {contesto}\n\n" if contesto else ""
    q = chat(f"{pre}Pensa a {ep['giorno']}. In che ordine sono successe queste cose: "
             + ", ".join(sorted(ep["eventi"])) + "?")
    p = tok(q, add_special_tokens=False).input_ids
    scores = {}
    for perm in itertools.permutations(ep["eventi"]):
        s = tok(f"Prima {perm[0]}, poi {perm[1]}, poi {perm[2]} e infine {perm[3]}.", add_special_tokens=False).input_ids
        ids = torch.tensor([p + s], device=DEV)
        lp = model(input_ids=ids).logits[0, len(p) - 1:-1].float().log_softmax(-1)
        scores[perm] = lp.gather(1, torch.tensor(s, device=DEV)[:, None]).mean().item()
    ranked = sorted(scores, key=scores.get, reverse=True)
    rank = ranked.index(tuple(ep["eventi"])) + 1
    return {"rango_vero": rank, "primo": int(rank == 1), "tau_migliore": E.kendall(list(ranked[0]), ep["eventi"])}

@torch.no_grad()
def think_reorder(model, ep, shuffles, contesto=None):
    res = []
    for shown in shuffles:
        lista = "\n".join(f"- {e}" for e in shown)
        pre = f"Ecco il diario di {ep['giorno']}: {contesto}\n\n" if contesto else ""
        msg = (f"{pre}Pensa a {ep['giorno']}. Questi quattro eventi sono successi quel giorno, ma sono elencati in ordine sparso:\n"
               f"{lista}\nRiscrivili nell'ordine in cui sono accaduti, uno per riga.")
        prompt = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
        full = E.generate(model, prompt, n=700)
        final = full.split("</think>")[-1] if "</think>" in full else ""
        pred = E.parse(final, shown)
        res.append({"mostrato": shown, "risposta": full[-600:], "valida": pred is not None,
                    "esatto": int(pred == ep["eventi"]) if pred else 0,
                    "tau": E.kendall(pred, ep["eventi"]) if pred else 0.0})
    return E.summarize(res), res

def main():
    E.LOG = RunLog("esp1b_ricordo", total_units=len(E.EPISODES))
    t0 = time.time()
    base = E.AutoModelForCausalLM.from_pretrained(E.MODEL, dtype=torch.bfloat16).to(DEV).eval()
    buf = E.EpisodicBuffer()
    for ep in E.EPISODES:
        t = 8 * 60 + E.rng.randint(0, 60)
        for e in ep["eventi"]:
            buf.record(base, ep["giorno"], e, t); t += E.rng.randint(20, 120)
    report = []
    for ep in E.EPISODES:
        ev = ep["eventi"]; diario = "; ".join(buf.replay(ep["giorno"]))
        srng = random.Random(E.SEED + int(ep["id"][1:]))
        shuffles = []
        while len(shuffles) < N_THINK:
            s = srng.sample(ev, 4)
            if s != ev and s not in shuffles: shuffles.append(s)
        L(ep["id"], f"=== {ep['giorno']} ({ep['nota']}) ===", f"ordine vero: {ev}")
        row = {"id": ep["id"], "eventi": ev, "nota": ep["nota"]}
        L(ep["id"], "test prima del sonno")
        row["ricordo_prima"] = recall(base, ep)
        row["perm_prima"] = rank_perms(base, ep)
        row["perm_contesto"] = rank_perms(base, ep, diario)
        row["think_prima"], d1 = think_reorder(base, ep, shuffles)
        row["think_contesto"], d2 = think_reorder(base, ep, shuffles, diario)
        random.seed(E.SEED)
        model, losses = E.consolidate(base, E.sleep_dataset(ep["giorno"], buf.replay(ep["giorno"])), tag=ep["id"])
        L(ep["id"], "test dopo il sonno")
        row["ricordo_dopo"] = recall(model, ep)
        row["perm_dopo"] = rank_perms(model, ep)
        row["think_dopo"], d3 = think_reorder(model, ep, shuffles)
        row["dettaglio_think"] = {"prima": d1, "contesto": d2, "dopo": d3}
        base = model.unload()
        report.append(row)
        E.LOG.unit_done()
        for k in ["ricordo_prima", "ricordo_dopo"]:
            L(f"  {k:14s}", {n: (v['trovati'], v['ordine_giusto']) for n, v in row[k].items()})
        for k in ["perm_prima", "perm_contesto", "perm_dopo"]:
            L(f"  {k:14s} rango del vero ordine = {row[k]['rango_vero']}/24")
        for k in ["think_prima", "think_contesto", "think_dopo"]:
            L(f"  {k:14s} esatti={row[k]['esatti']:.2f} tau={row[k]['tau']:+.2f} valide={row[k]['valide']:.2f}")
        L("  ricordo nuovo dopo:", repr(row["ricordo_dopo"]["nuova"]["risposta"][:160]))
    (OUT / "risultati_1b.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    E.LOG.close()

if __name__ == "__main__":
    main()
