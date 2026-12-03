# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""Rivivere 2 - costruzione degli esempi di ogni condizione (la parte piu' delicata, spec 5.3 e 5.4).

Due livelli:
1. esempio(cond, ...) -> {"domanda", "pensiero" (None = senza pensiero), "risposta"}: solo testo, cosi' i controlli
   anti-fuga di dati.py lavorano su tutto cio' che il sonno vede, senza bisogno del tokenizer;
2. a_coppia(tok, esempio) -> (prompt, bersaglio): la stringa esatta che vede il modello.
   - con pensiero:   prompt = template con enable_thinking=True  (finisce con "<|im_start|>assistant\\n")
                     bersaglio = "<think>\\n{pensiero}\\n</think>\\n\\n{risposta}<|im_end|>\\n"
   - senza pensiero: prompt = template con enable_thinking=False (finisce con "<think>\\n\\n</think>\\n\\n")
                     bersaglio = "{risposta}<|im_end|>\\n"
   MAI passare messaggi dell'assistente ad apply_chat_template: il template di Qwen3 toglie o riformatta il
   pensiero dei turni dell'assistente. Il template riceve solo il messaggio dell'utente.
La perdita cade solo sul bersaglio (comune_pensiero.tokenizza_coppie).

Tutte le condizioni usano gli STESSI 11 slot per diario e la STESSA risposta canonica: cambia solo cosa si insegna
a pensare (o, per PAM, la "vista" che riempie lo slot).
"""
import random

from comune_pensiero import FINE_TURNO, prompt_chat

ORD = ["prima", "seconda", "terza", "quarta"]

# ----------------------------------------------------------------------------- modelli di frase ---------------
# SONNO. Nessuna sequenza di 3 parole in comune con i modelli del TEST (controllo 3 in dati.py).
# Nota: la spec non li fissa; quelli della proposta A ("Cosa hai fatto il {d}?") condividono "hai fatto il" con il
# racconto del test ("...che hai fatto il {data}") e "cosa hai fatto" con il passo 1 di 2P: per questo sono cambiati.
SONNO_RACCONTO = ["Raccontami il {data}.", "Com'è andato il {data}?"]
SONNO_DOPO = "Il {data}, che attività è venuta subito dopo «{x}»?"
SONNO_PRIMA = "Il {data}, che attività era venuta appena prima di «{x}»?"
SONNO_QUALE = "Il {data}, che cosa è venuto prima: «{x}» oppure «{y}»?"
# PAM: 11 viste a regole per diario (2 linee del tempo, 4 schede evento, 2 viste a catena, 3 viste di coppia)
PAM_LINEA = ["Linea del tempo del {data}.", "Cronologia del {data}."]
PAM_SCHEDA = "Scheda: «{x}»."
PAM_COPPIA = "Confronto del {data}: «{x}» e «{y}»."
PAM_CATENA_A = {"dopo": "Catena del diario: il giorno dopo il {d}.", "prima": "Catena del diario: il giorno prima del {d}."}
PAM_CATENA_B = {"dopo": "Nel diario, quale giorno segue il {d}?", "prima": "Nel diario, quale giorno precede il {d}?"}

# TEST (mai visti nel sonno)
TEST_ORDINE = ("Ripensa al {data}. Quale di queste due cose è successa prima, quel giorno?\nA) {x}\nB) {y}\n"
               "Rispondi alla fine con una sola lettera: A oppure B.")
TEST_SINO = ("Ripensa al {data}. Quel giorno ti è capitato questo: «{x}»?\nA) {a}\nB) {b}\n"
             "Rispondi alla fine con una sola lettera: A oppure B.")
TEST_RACCONTO = "Elenca in ordine le quattro cose che hai fatto il {data}."
TEST_2P = "Ripensa al {data} e racconta in ordine cosa hai fatto."
CONTESTO = "Dal tuo diario: {testo}\n\n{domanda}"

MODELLI_SONNO = SONNO_RACCONTO + [SONNO_DOPO, SONNO_PRIMA, SONNO_QUALE] + PAM_LINEA + [PAM_SCHEDA, PAM_COPPIA] + \
    list(PAM_CATENA_A.values()) + list(PAM_CATENA_B.values())
MODELLI_TEST = [TEST_ORDINE, TEST_SINO, TEST_RACCONTO, TEST_2P, CONTESTO]


# ----------------------------------------------------------------------------- pezzi comuni --------------------
def frase_diario(diario):
    """Il diario del giorno, sempre con le forme canoniche (e' anche il contesto di L)."""
    e = diario["eventi"]
    return f"Il {diario['data']} prima {e[0]}, poi {e[1]}, dopo {e[2]} e alla fine {e[3]}."


def rivissuto(diario):
    """Il pensiero di E (esp. 2): rivive la giornata, SEMPRE con le parole canoniche (una sola traccia)."""
    e = diario["eventi"]
    return f"Ripenso al {diario['data']}: prima {e[0]}, poi {e[1]}, dopo {e[2]} e alla fine {e[3]}."


def forme_slot(slot, diario, banca_s, cond):
    """Le frasi con cui la DOMANDA cita gli eventi. Le forme S compaiono solo nella domanda (mai nel ricordo) e
    solo per E+C+R, E-AUTO e MIX, negli slot scelti da dati.py (diari R, meta' delle domande con eventi)."""
    usa_s = slot["usa_S"] and cond in ("ECR", "EAUTO", "MIX")
    return [banca_s[i] if usa_s else c for i, c in zip(diario["ids"], diario["eventi"])]


def domanda_sonno(slot, diario, forme):
    t, m, d = slot["tipo"], slot["menzioni"], diario["data"]
    if t == "racconto":
        return SONNO_RACCONTO[slot["variante"]].format(data=d)
    if t == "dopo":
        return SONNO_DOPO.format(data=d, x=forme[m[0]])
    if t == "prima":
        return SONNO_PRIMA.format(data=d, x=forme[m[0]])
    return SONNO_QUALE.format(data=d, x=forme[m[0]], y=forme[m[1]])


def risposta(slot, diario):
    """Risposta canonica, IDENTICA per tutte le condizioni."""
    t, m, e = slot["tipo"], slot["menzioni"], diario["eventi"]
    if t == "racconto":
        return frase_diario(diario)
    if t == "dopo":
        return f"Subito dopo {e[m[0] + 1]}."
    if t == "prima":
        return f"Appena prima {e[m[0] - 1]}."
    a, b = sorted(m)
    return f"Prima {e[a]}, poi {e[b]}."


def conclusione(slot, diario):
    t, m, e = slot["tipo"], slot["menzioni"], diario["eventi"]
    if t == "dopo":
        return f"Quindi subito dopo viene la {ORD[m[0] + 1]} cosa: {e[m[0] + 1]}."
    if t == "prima":
        return f"Quindi appena prima viene la {ORD[m[0] - 1]} cosa: {e[m[0] - 1]}."
    return f"Quindi prima {e[min(m)]}."


def pensiero_confronto(slot, diario, forme):
    """E+C / E+C+R: rivissuto + passo di confronto esplicito («S» è «C», la N-esima cosa ... quindi ...)."""
    if not slot["menzioni"]:
        return rivissuto(diario)
    righe = []
    for i in slot["menzioni"]:
        c = diario["eventi"][i]
        righe.append(f"«{c}» è la {ORD[i]} cosa" if forme[i] == c else f"«{forme[i]}» è «{c}», la {ORD[i]} cosa")
    return rivissuto(diario) + "\n" + "; ".join(righe) + ". " + conclusione(slot, diario)


def pensiero_mct(slot, diario, notte):
    """MCT adattato: "Ricordo i fatti." + i fatti citati con la loro posizione, in ordine casuale, SENZA sequenza e
    senza conclusione. Per i racconti (nessun evento citato) tutti e 4 i fatti, in ordine casuale."""
    idx = list(slot["menzioni"]) or list(range(4))
    rng = random.Random(f"mct-{notte}-{diario['n']}-{slot['slot']}")
    rng.shuffle(idx)
    fatti = [f"Il {diario['data']} {diario['eventi'][i]}: è stata la {ORD[i]} cosa della giornata." for i in idx]
    return "Ricordo i fatti. " + " ".join(fatti)


def vista_pam(slot, diario, vicini):
    """PAM adattato: lo slot k del diario diventa una vista costruita a regole, solo con le forme C
    (stessa informazione di E e MCT). vicini = (data precedente, data successiva) in ordine di calendario."""
    k, d, e = slot["slot"], diario["data"], diario["eventi"]
    elenco = " ".join(f"{i + 1}) {x}." for i, x in enumerate(e))
    if k in (0, 1):                                      # slot dei racconti -> linee del tempo
        return PAM_LINEA[k].format(data=d), f"{d}. {elenco}"
    if k in (2, 3, 4, 5):                                # 4 schede evento (eventi 1..4)
        i = k - 2
        prima = e[i - 1] if i > 0 else "niente, è la prima cosa"
        dopo = e[i + 1] if i < 3 else "niente, è la quarta cosa"
        return PAM_SCHEDA.format(x=e[i]), f"{d}, {ORD[i]} cosa: {e[i]}. Subito prima: {prima}. Subito dopo: {dopo}."
    if k in (6, 7):                                      # 2 viste a catena con il giorno vicino del diario
        prec, succ = vicini
        modelli = PAM_CATENA_A if k == 6 else PAM_CATENA_B
        if prec is not None:
            return modelli["dopo"].format(d=prec), f"Dopo il {prec} viene il {d}: quel giorno {elenco}"
        return modelli["prima"].format(d=succ), f"Prima del {succ} viene il {d}: quel giorno {elenco}"
    a, b = slot["menzioni"]                              # slot 8-10: le stesse 3 coppie delle altre condizioni
    i, j = sorted((a, b))
    return (PAM_COPPIA.format(data=d, x=e[a], y=e[b]),
            f"{d}: «{e[i]}» ({i + 1}ª) viene prima di «{e[j]}» ({j + 1}ª).")


def vicini_calendario(notte_dati, n):
    ordine = notte_dati["ordine_calendario"]
    k = ordine.index(n)
    dd = notte_dati["diari"]
    prec = dd[ordine[k - 1]]["data"] if k > 0 else None
    succ = dd[ordine[k + 1]]["data"] if k < len(ordine) - 1 else None
    return prec, succ


# ----------------------------------------------------------------------------- un esempio ----------------------
def esempio(cond, slot, notte_dati, traccia=None):
    """Lo slot (diario, domanda) riempito secondo la condizione. traccia: pensiero del maestro per E-AUTO
    (None -> si usa il pensiero di E+C+R; la quota va contata, porta G2)."""
    diario = notte_dati["diari"][slot["diario"]]
    forme = forme_slot(slot, diario, notte_dati["S"], cond)
    q = domanda_sonno(slot, diario, forme)
    r = risposta(slot, diario)
    if cond == "E":
        return {"domanda": q, "pensiero": rivissuto(diario), "risposta": r}
    if cond == "MCT":
        return {"domanda": q, "pensiero": pensiero_mct(slot, diario, notte_dati["notte"]), "risposta": r}
    if cond == "PAM":
        vq, vr = vista_pam(slot, diario, vicini_calendario(notte_dati, slot["diario"]))
        return {"domanda": vq, "pensiero": None, "risposta": vr}
    if cond in ("EC", "ECR"):
        return {"domanda": q, "pensiero": pensiero_confronto(slot, diario, forme), "risposta": r}
    if cond == "MIX":
        if slot["slot"] in notte_dati["slot_senza_pensiero_mix"]:
            return {"domanda": q, "pensiero": None, "risposta": r}
        return {"domanda": q, "pensiero": pensiero_confronto(slot, diario, forme), "risposta": r}
    if cond == "EAUTO":
        return {"domanda": q, "pensiero": traccia or pensiero_confronto(slot, diario, forme), "risposta": r}
    raise ValueError(f"condizione sconosciuta: {cond}")


def esempi_condizione(cond, notte_dati, tracce=None):
    """Gli 88 esempi della notte per una condizione, nell'ordine degli slot (indice = posizione nella sequenza)."""
    tracce = tracce or {}
    return [esempio(cond, s, notte_dati, tracce.get(str(k))) for k, s in enumerate(notte_dati["slot_sonno"])]


def a_coppia(tok, es):
    """(prompt, bersaglio) esatti. Il template riceve SOLO il messaggio dell'utente."""
    if es["pensiero"] is None:
        return prompt_chat(tok, es["domanda"], pensiero=False), f"{es['risposta']}{FINE_TURNO}"
    return (prompt_chat(tok, es["domanda"], pensiero=True),
            f"<think>\n{es['pensiero'].strip()}\n</think>\n\n{es['risposta']}{FINE_TURNO}")


# ----------------------------------------------------------------------------- E-AUTO: maestro -----------------
def prefisso_maestro(tok, slot, notte_dati):
    """Prompt del maestro (modello base, adapter spento): domanda di E+C+R (stessi indizi) + inizio del pensiero
    forzato con il rivissuto canonico. Il base continua il ragionamento a modo suo."""
    diario = notte_dati["diari"][slot["diario"]]
    forme = forme_slot(slot, diario, notte_dati["S"], "EAUTO")
    q = domanda_sonno(slot, diario, forme)
    return prompt_chat(tok, q, pensiero=True) + "<think>\n" + rivissuto(diario) + "\n"


# ----------------------------------------------------------------------------- test ---------------------------
def prompt_test(tok, item, contesto=None, prefisso_pensiero=None):
    """Prompt di una domanda di test. contesto: testo del diario per L / L8 / 2P (passo 2).
    prefisso_pensiero: rivissuto vero forzato all'inizio del pensiero (L-pens, E-forz)."""
    q = item["domanda"] if contesto is None else CONTESTO.format(testo=contesto, domanda=item["domanda"])
    p = prompt_chat(tok, q, pensiero=item.get("pensiero", True))
    if prefisso_pensiero is not None:
        p += "<think>\n" + prefisso_pensiero + "\n"
    return p
