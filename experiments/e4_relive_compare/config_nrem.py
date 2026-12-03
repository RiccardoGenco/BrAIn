# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Rivivere 2, seconda tornata: sonno NREM a indizi (distillazione del contesto). Pre-registrazione.
Spec: proposte/NREM.md. File separato da config.py: l'impronta di config.py (pre-registrazione di rivivere2) non cambia.
Tutto il resto (modello, RANK, LR, PASSI, MAX_LEN, banche, porte G0/G1, test, salute) viene da config.py.
"""
import config as C

NOTTI = [1, 2]
CONDIZIONI = ["N11", "NAUTO", "NTUT", "NIMP"]     # ordine di esecuzione = ordine di priorita'
NOMI = {"N11": "N11 KL sulle 11 domande standard", "NAUTO": "NAUTO + indizi del modello",
        "NTUT": "NTUT + indizi del tutore", "NIMP": "NIMP indizi per importanza", "LNOPENS": "L-nopens (porta G3)"}
PIANO = {c: list(NOTTI) for c in CONDIZIONI}

# --- Indizi (spec 4.1, 4.2, 4b) -------------------------------------------------------------------------------
INDIZI_PER_DIARIO = 100            # oltre agli 11 standard
GIRI_INDIZI = 5                    # giri di generazione per i diari che non hanno ancora abbastanza indizi validi
FATTORE_TETTO = 3.0                # al massimo 3 domande generate per indizio che serve (100 -> 300, 160 -> 480).
#                                    Alzato da 1,6-2,4 (spec iniziale): i filtri anti-fuga tengono ~50% (misurato sugli
#                                    indizi del tutore il 27/11)
CAMPIONAMENTO_INDIZI = dict(temperature=1.0, top_p=0.95, top_k=0)   # piu' varieta' (spec 4.1)
DOMANDE_PER_CHIAMATA = 10          # il modello scrive 10 domande per risposta
TETTO_INDIZI = 400                 # token per una lista di 10 domande
JACCARD_TEST_MAX = 0.45            # sovrapposizione di parole con ogni domanda di test della notte: sopra -> scartata
JACCARD_DOPPIONE = 0.70            # tra indizi dello stesso diario: sopra -> doppione
CARTELLA_TUTORE = C.DIR_BANCHE / "indizi_tutore"   # notte<N>.json = {"date": {"<n>": data}, "indizi": {"<n>": [...]}}
#                                                   oppure solo {"<n diario>": [domande]}

# --- Importanza simulata (spec 5) --------------------------------------------------------------------------------
IMPORTANTI_PER_GRUPPO = 2          # 2 diari R + 2 non R importanti per notte
INDIZI_IMPORTANTI = 160
INDIZI_POCO_IMPORTANTI = 40
assert 4 * INDIZI_IMPORTANTI + 4 * INDIZI_POCO_IMPORTANTI == 8 * INDIZI_PER_DIARIO   # stesso totale di NAUTO

# --- Maestro e studente (spec 4.3, 4.4) --------------------------------------------------------------------------
TOPK = 64                          # log-prob salvati per token (+ secchio della massa restante)
T_KL = 2.0                         # temperatura della KL (la perdita si moltiplica per T^2)
TETTO_RISPOSTA = 160               # maestro senza pensiero
TETTO_RISPOSTA_PENSIERO = 320      # maestro con pensiero (= TETTO_MAESTRO di E-AUTO)
TENTATIVI_STANDARD = 3             # 11 domande standard: si ritenta finche' la risposta e' giusta (verifica_risposta)
MICRO, ACCUMULO = 4, 2             # 2 di diario + 2 di ancora per micro-batch; passo = 4 + 4 come rivivere2
MICRO_PENSIERO, ACCUMULO_PENSIERO = 2, 4
BATCH_MAESTRO = 16

# --- Porte -------------------------------------------------------------------------------------------------------
G3_PUNTI = 5.0                     # L - L-nopens <= 5 punti (ordine T, notte 1) -> distillazione senza pensiero
G4_QUOTA_DIARI = 0.80              # pre-volo: almeno l'80% dei diari arriva a 100 indizi validi

# --- Soglie e previsioni (spec 6), fissate prima dei risultati -------------------------------------------------
SOGLIE = {"N11_E": 5.0, "N11_EAUTO": 3.0, "NAUTO_N11": 5.0, "NAUTO_SU_L": 0.80, "NTUT_NAUTO_INUTILE": 5.0,
          "FALSI_SU_N0": 5.0, "NIMP_IMPORTANTI": 5.0}
PREVISIONI = {"N11": "60-70%", "NAUTO": "70-85%", "NTUT": "70-88%",
              "NIMP": "importanti +5-10 punti su NAUTO, poco importanti -0-10"}

# --- Tempi e tagli -----------------------------------------------------------------------------------------------
MINUTI_MAX = 240
TAGLI = [("1: NTUT solo nella notte 1", {"NTUT": [1]}), ("2: NIMP solo nella notte 1", {"NIMP": [1]})]

RAPIDO = {"INDIZI_PER_DIARIO": 4, "GIRI_INDIZI": 1, "TETTO_INDIZI": 40,
          "TETTO_RISPOSTA": 12, "TETTO_RISPOSTA_PENSIERO": 16, "TENTATIVI_STANDARD": 1,
          "INDIZI_IMPORTANTI": 6, "INDIZI_POCO_IMPORTANTI": 2}
