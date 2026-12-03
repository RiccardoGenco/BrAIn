# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Esperimento 4: i quattro lobi. Configurazione unica (BOZZA, non ancora eseguita).

Solo libreria standard: genera_dati.py la importa anche su un PC senza GPU.
I valori marcati [ESP3] o [ESP2] vanno confermati o cambiati quando arrivano quei risultati (vedi BOZZA.md, sezione 8).
"""
from pathlib import Path

# --- Percorsi (PC locale) ---------------------------------------------------
BRAIN = Path(r".")
CARTELLA_MODELLI = Path(r"models")
DIR_ESP = BRAIN / "experiments" / "unfinished" / "lobes"
DIR_ESP3 = BRAIN / "experiments" / "e3_drawers"      # da qui si importano comune.py, indice.py (vedi esperimento4.py)
DIR_RISULTATI = DIR_ESP / "risultati"
DIR_ADAPTER = DIR_ESP / "adapter"
DIR_LOG = BRAIN / "logs"

# Fase A (sviluppo): 0.6B, risposte dirette. Fase B (conferma + ragionamento): 1.7B con thinking.
MODELLO_FASE = {"A": "Qwen3-0.6B", "B": "Qwen3-1.7B"}
NOME_MODELLO = MODELLO_FASE["A"]     # cambiato da --fase-modello

SEME = 1234
SEMI = [1234, 1235, 1236]            # regola 7: almeno 3 semi

# --- Dati ---------------------------------------------------------------------
LOBI = ["autobiografico", "semantico", "persone", "procedure"]
AMBITI = ["lavoro", "casa", "tempo_libero", "letture"]      # argomenti: servono ai rami MISTI-argomento
EPISODI_PER_AMBITO = 3     # 3 -> 12 episodi. [ESP3] se il monolite non soffre interferenza: 6 (24 episodi)
EVENTI_PER_EPISODIO = 4

# Forme del sonno per lobo. [ESP2] se "rivivere" (formato E) e' confermato, PENSIERO_AUTOBIO = True sul 1.7B.
FORME_SONNO = {
    "autobiografico": {"racconto": True, "parafrasi": 3, "successivo": True, "precedente": True,
                       "prima_o_dopo": 3},
    "persone": {"chi_e": 2, "ruolo": 1, "citta": 2, "inversa": 2},   # inversa: solo per l'attributo del gruppo
    "semantico": {"domande_fatto": 2, "riassunto": 2, "fonte_meta": True},  # fonte: meta' dei fatti nel sonno
    "procedure": {"passi": 3, "successivo": True, "quando": True, "esempio_calcolo": True},
}
PENSIERO_AUTOBIO = {"A": False, "B": True}     # formato "rivivere" solo dove il modello ragiona
PENSIERO_PROCEDURE = {"A": False, "B": True}   # esempio di calcolo svolto nel pensiero
REPLAY_MANTENIMENTO = 0.5   # [ESP2] lezione 6: "4 su 8" contiene il danno (l'esp.3 usa 0.3)

# --- LoRA / sonno: STESSO BUDGET per tutte le condizioni ------------------------
TARGET = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
RANK_TOTALE = 32           # parametri uguali: monolite r32 = 4 rami r8 = 4 lobi r8 = lobi con rami interni (somma 32)
RANK_RAMO = 8
RANK_MIN_RAMO_INTERNO = 2  # un lobo con k rami interni: rank = max(2, 8 // k)
EPOCHE = 4                 # DOSE uguale per ESEMPIO (non per adapter): passi = ceil(EPOCHE * n_esempi / BATCH)
                           # (nell'esp.3 i rami hanno 4x passaggi per esempio rispetto al monolite: qui no)
LR_FASE = {"A": 1e-4, "B": 2e-4}       # 1.7B: come esp.2
BATCH_FASE = {"A": 8, "B": 4}          # 1.7B: i logit (151k parole x 384 token) pesano: batch 4 (o 2) + accumulo
ACCUMULO_FASE = {"A": 1, "B": 2}       # batch effettivo 8 in entrambe le fasi
MAX_LEN = 384
# Valori "correnti" letti da esperimento3/comune.py (che fa `import config as C` e trova QUESTO file):
# esperimento4.py li sovrascrive per fase e, per PASSI, per ogni adapter (dose uguale per esempio).
LR, BATCH, PASSI = LR_FASE["A"], BATCH_FASE["A"], 90

# --- Indice ippocampale (hub) -------------------------------------------------------
STRATO_VETTORI = None      # None = strato centrale (come esp.3)
TOP_K_VOTO = 5
FILTRO_TEMPO = True
MARGINE_MIN = 0.4          # [ESP3] sotto: spareggio a entropia tra 2 rami
SOGLIA_SCHEMA = 0.90       # [ESP3] soglia "schemi + vivaio" dentro ogni lobo (la migliore trovata nell'esp.3)
LOBO_A_REGOLE = True       # baseline economica: forma della domanda -> lobo (vedi esperimento4.lobo_a_regole)

# Composizione per le domande "a due lobi"
COMPOSIZIONI = ["cat", "sequenza"]    # cat = add_weighted_adapter(..., combination_type="cat"); sequenza = recupera poi rispondi

# --- Generazione ------------------------------------------------------------------
MAX_NUOVI_TOKEN = 120
MAX_NUOVI_TOKEN_THINK = 768
BATCH_GEN_FASE = {"A": 16, "B": 8}
BATCH_GEN = BATCH_GEN_FASE["A"]

# --- Criteri di decisione (fissati PRIMA dei risultati; dettagli in BOZZA.md, sezione 7) ----
SOGLIE = {
    "q1_lobi_vs_misti_punti": 10,      # LOBI-oracolo - MISTI-caso-oracolo, media sui 4 lobi, IC95 > 0
    "q1_errori_fonte_rapporto": 0.5,   # oppure errori di fonte dimezzati
    "q1_non_peggio_monolite": -5,      # LOBI-oracolo >= MONO - 5 punti
    "q2_lobo_ok": 0.95,
    "q2_ramo_ok": 0.90,
    "q2_perdita_vs_oracolo": -5,       # LOBI-indice >= LOBI-oracolo - 5 punti
    "q3_frazione_limite": 0.70,        # miglior composizione >= 70% del limite col testo nel prompt
    "q3_vs_monolite_punti": 10,        # e >= MONO (stesso modo di ragionare) + 10, IC95 > 0
    "limite_minimo": 0.60,             # tipi di domanda con limite < 60% esclusi dalle decisioni (regola 1)
    "vere_minimo": 0.70,               # controllo: chi dice sempre "no" non vince sulle trappole
    "perplessita_max_vs_mono": 1.10,
}

# Testo generico per la perplessita' (danno al modello): lo stesso dell'esp.3, per confronto diretto.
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
