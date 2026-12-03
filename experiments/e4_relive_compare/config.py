# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Rivivere 2. Configurazione unica (la "pre-registrazione").

Tutte le scelte decise PRIMA di vedere i risultati stanno qui: condizioni, iperparametri, soglie, ordine dei tagli.
All'inizio di ogni run l'impronta (hash) di questo file finisce nel log: se qualcuno cambia una soglia dopo aver
visto i numeri, l'impronta cambia e si vede.
Spec: sezione 5 di proposte/CRITICA.md (sintesi delle proposte A e B).
"""
import os
from pathlib import Path

# --- Percorsi (PC locale; per la prova a secco si cambiano con le variabili d'ambiente) ----------------------
BRAIN = Path(os.environ.get("BRAIN_DIR", r"."))
CARTELLA_MODELLI = Path(os.environ.get("BRAIN_MODELLI", r"models"))
NOME_MODELLO = "Qwen3-1.7B"            # cercato dentro CARTELLA_MODELLI (solo il 1.7B con thinking sa usare un ricordo)
DIR_ESP = BRAIN / "experiments" / "e4_relive_compare"
DIR_RISULTATI = DIR_ESP / "risultati"  # risultati/notte<N>/ ; --rapido usa risultati_rapido/
DIR_ADAPTER = DIR_ESP / "adapter"
DIR_LOG = BRAIN / "logs"               # un file per run: riv2_<fase>_<data>_<ora>.log
# Le banche si rileggono dal disco a ogni run (gli autori possono ancora correggerle): cartella banche/ accanto
# a questo file, oppure BRAIN_BANCHE.
DIR_BANCHE = Path(os.environ.get("BRAIN_BANCHE", Path(__file__).resolve().parent / "banche"))
# Prova a secco su CPU con il modello finto: i controlli che dipendono dal vocabolario vero di Qwen
# (" A" un solo token, id di </think>) e le porte diventano avvisi invece di errori.
FINTO = os.environ.get("BRAIN_FINTO", "0") == "1"

# --- Notti e dati (spec 5.2) ------------------------------------------------------------------------------
NOTTI = [1, 2, 3, 4]                   # seme della notte = numero della notte
DIARI_PER_NOTTE = 8
EVENTI_PER_DIARIO = 4
GIORNI = [3, 5, 7, 9, 12, 14, 16, 19, 21, 23, 25, 27]   # niente 1, 8, 11 ("l'8", "l'11" cambiano la frase)
MESI = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre",
        "ottobre", "novembre", "dicembre"]
DIARI_R = 4                            # diari in cui meta' delle domande con eventi usa le forme S (E+C+R, E-AUTO, MIX)
QUOTA_S = 0.5
# Sonno: le stesse 11 domande per diario per tutte le condizioni (2 racconti, 3 subito dopo, 3 appena prima,
# 3 quale prima = 3 coppie su 6) -> 88 esempi distinti per notte.
COPPIE_SONNO = 3
SLOT_SENZA_PENSIERO_MIX = [1, 2, 5]    # MIX: 1 racconto, 1 subito dopo, 1 appena prima senza pensiero

# --- Condizioni (spec 5.3) --------------------------------------------------------------------------------
# Sonni nell'ordine di priorita' della spec; EC si aggiunge solo se il pre-volo stima meno di 5 ore,
# oppure al posto di E-AUTO se la porta G2 fallisce.
SONNI = ["E", "ECR", "EAUTO", "MCT", "PAM", "MIX", "EC"]
NOMI = {"N0": "N0 nessun sonno", "L": "L diario nel prompt", "L8": "L8 otto diari nel prompt",
        "LPENS": "L-pens base + rivissuto vero forzato", "E": "E rivivere (esp. 2)", "ECR": "E+C+R",
        "EAUTO": "E-AUTO", "MCT": "MCT adattato", "PAM": "PAM adattato", "MIX": "MIX", "EC": "E+C",
        "EFORZ": "E-forz (LoRA E + rivissuto vero forzato)", "2P": "2P (prima rivivi con E, poi rispondi col base)"}
# In quali notti gira ogni condizione (prima dei tagli).
PIANO = {
    "N0": [1, 2], "L": [1, 2], "LPENS": [1, 2], "L8": [1],
    "E": [1, 2, 3, 4], "ECR": [1, 2, 3, 4], "EAUTO": [1, 2, 3, 4], "MCT": [1, 2, 3, 4], "PAM": [1, 2, 3, 4],
    "MIX": [1, 2], "EC": [],
    "EFORZ": [1, 2], "2P": [1, 2],
}

# --- LoRA e ottimizzazione (spec 5.5) -----------------------------------------------------------------------
RANK = 16                              # allineare a esp2.py se diverso
ALPHA = 2 * RANK
DROPOUT = 0.05
TARGET = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LR = 2e-4                              # costante, AdamW (come esp. 2)
TAGLIO_GRADIENTE = 1.0
PASSI = 240                            # = 150 x 8/5 dell'esp. 2: stessi passaggi per diario
MICRO, ACCUMULO = 4, 2                 # batch 8 = 4 di diario + 4 di ripasso; ogni micro-batch meta' e meta'
MICRO_EAUTO, ACCUMULO_EAUTO = 2, 4     # pensieri piu' lunghi -> micro-batch piu' piccoli (stessa sequenza)
MAX_LEN = 512
QUOTA_RIPASSO = 0.5                    # "4 su 8" (esp. 2): contiene il danno al modello
RIPASSO_CON_PENSIERO = 20              # 40 domande generiche: 20 con il pensiero del base, 20 senza
RIPASSO_SENZA_PENSIERO = 20
RIPASSO_MAX_TOKEN = 384                # si tengono solo le risposte che finiscono da sole entro 384 token in tutto
RIPASSO_TENTATIVI = 3

# --- Generazione e test (spec 5.6) ---------------------------------------------------------------------------
TETTO_PENSIERO = 768                   # uguale per tutti (problema 11); si riporta la % di pensieri tagliati
BATCH_LIBERO = 16                      # pensieri liberi e lunghi (N0, L, L8, L-pens, PAM, 2P)
BATCH_CORTO = 32                       # pensieri corti allenati (famiglia E, MCT, MIX, E-forz)
TETTO_RISPOSTA_FORZATA = 160           # se il pensiero e' tagliato e serve una risposta libera (racconto, aritmetica)
SUFFISSO_SCELTA = "\n\nRisposta:"      # SENZA spazio finale (problema 1): poi si confrontano " A" e " B"
ID_A_ATTESO, ID_B_ATTESO, ID_FINE_PENSIERO_ATTESO = 362, 425, 151668   # vocabolario vero di Qwen3 (pre-volo)

# --- E-AUTO: tracce del maestro (spec 5.4) -------------------------------------------------------------------
TENTATIVI_MAESTRO = 4
TETTO_MAESTRO = 320

# --- Salute (spec 5.6) ---------------------------------------------------------------------------------------
N_INTRUSIONI = 12
N_PENSIERI_BASE = 10
N_ARITMETICA = 12                      # per notte: 48 problemi diversi sulle 4 notti

# --- Statistica e soglie (spec 5.7): fissate PRIMA dei risultati --------------------------------------------
ALFA = 0.05                            # test t appaiato a una coda sulle notti (unita' = la notte)
BOOTSTRAP_N = 10000
SOGLIE = {
    "G0_L_T": 0.85, "G0_L_C": 0.95,                       # porta G0: limite L su forme T e C (notte 1)
    "G1_N0_MIN": 0.40, "G1_N0_MAX": 0.60, "G1_COPPIE_ENTRAMBE": 0.35,   # porta G1: N0 vicino al caso
    "G2_MAESTRO_OK": 0.85, "G2_MEDIANA_TOKEN": 250,        # porta G2 (pre-volo): altrimenti E-AUTO -> E+C
    "P1_P3_MIN": 10.0, "P1_P3_FORTE": 15.0,                # punti percentuali, + significativita' dopo Holm
    "P2_MIN": 10.0, "P2_PARI": 5.0,                        # E - MCT e E - PAM; entro +-5 = la sequenza non conta
    "GENERALIZZAZIONE_R": 2 / 3,                          # guadagno sui diari senza S / guadagno con S
    "P4_RACCONTO_MIN": 30.0, "P4_ORDINE_MAX_PERDITA": 5.0,
    "PPL_MAX_ASSOLUTA": 24.0, "PPL_MAX_RAPPORTO": 1.5,     # sicurezza della condizione adottata
    "PPL_PENSIERI_MAX_RAPPORTO": 1.3,
    "FALSI_SI_MAX": 0.20, "INTRUSIONI_MAX": 0.05,
    "ARITMETICA_MAX_PERDITA": 10.0, "RACCONTO_PENSIERO_MAX_PERDITA": 20.0,
}
PREVISIONI = {"N0": "circa 50%", "E": "55-65%", "MCT": "50-60%", "PAM": "50-60%", "ECR": "65-80%",
              "EAUTO": "60-80%", "LPENS": "80-90%", "L": "85-92%"}

# --- Tempi, pre-volo e tagli (spec 5.8) ----------------------------------------------------------------------
MINUTI_MAX = 360                       # oltre 6 ore si taglia nell'ordine qui sotto
MINUTI_MAX_DURO = 420                  # oltre 7 ore: tagli 1-3 + 3 notti per tutti, estensione in un'altra notte
MINUTI_PER_EC = 300                    # sotto 5 ore si aggiunge E+C su tutte le notti
TAGLI = [
    ("1: L8, E-forz e 2P solo nella notte 1", {"L8": [1], "EFORZ": [1], "2P": [1]}),
    ("2: N0, L e L-pens solo nella notte 1", {"N0": [1], "L": [1], "LPENS": [1]}),
    ("3: MIX solo nella notte 1 (pilota)", {"MIX": [1]}),
    ("4: MCT e PAM su 3 notti", {"MCT": [1, 2, 3], "PAM": [1, 2, 3]}),
    ("5: E-AUTO fuori (ultima risorsa)", {"EAUTO": []}),
]
VRAM_MAX_GB = 7.0
ACCORDO_MIN = 0.90                     # pre-volo: scelta forzata e risposta libera d'accordo su >= 90% (16 domande L)
SEME_GENERICI = 1234

# --- Modalita' --rapido (solo prova a secco): stessi dati e stesse domande, pochi passi e tetti minuscoli -------
RAPIDO = {"PASSI": 6, "TETTO_PENSIERO": 24, "TETTO_MAESTRO": 16, "TENTATIVI_MAESTRO": 2,
          "TETTO_RISPOSTA_FORZATA": 12, "RIPASSO_MAX_TOKEN": 120, "RIPASSO_TENTATIVI": 1, "BOOTSTRAP_N": 300,
          "PASSI_PROVA": 2}
