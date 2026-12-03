# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - test del sonno per importanza: configurazione (spec: rivivere2/proposte/TEST_IMPORTANZA.md)."""
import os
from pathlib import Path

BRAIN = Path(os.environ.get("BRAIN_DIR", r"."))
CARTELLA_MODELLI = Path(os.environ.get("BRAIN_MODELLI", r"models"))
NOME_MODELLO = os.environ.get("BRAIN_NOME_MODELLO", "Qwen3-0.6B")
QUI = Path(__file__).resolve().parent
DIR_RIV2 = Path(os.environ.get("BRAIN_RIV2", QUI.parent / "e4_relive_compare"))   # riuso comune_pensiero.py e dati.py
DIR_ESP = BRAIN / "experiments" / "e5_episodic_index"
DIR_RISULTATI = DIR_ESP / "risultati"
DIR_ADAPTER = DIR_ESP / "adapter"
DIR_LOG = BRAIN / "logs"
FILE_SCENE = QUI / "SCENE.md"
FILE_DOMANDE = QUI / "DOMANDE.md"          # domande scritte a mano (dopo la rilettura delle scene); facoltativo
FINTO = os.environ.get("BRAIN_FINTO", "0") == "1"
# Quale diario: "giulia" = SCENE.md v2 (sviluppo, 28/11), "V" = Lorenzo, Torino (validazione), "T" = Marta, Bari
# (test sigillato: si guarda una volta sola). V e T sono nel formato nuovo (diario2/SPEC_DIARIO.md).
DIARIO = os.environ.get("BRAIN_DIARIO", "giulia")
FILE_ROUTINE = None
PERSONA = {"giulia": "Sei Giulia Ferri, 29 anni, grafica a Bologna. Vivi con Marco ed Elena.",
           "V": "Sei Lorenzo Gatti, 34 anni, infermiere in un ospedale di Torino. Vivi a San Salvario con Tommaso.",
           "T": "Sei Marta Rinaldi, 41 anni, insegnante di matematica in una scuola media di Bari. Tua figlia Sofia, "
                "11 anni, sta con te a settimane alterne."}[DIARIO]
if DIARIO != "giulia":
    _D = QUI / "diario2" / DIARIO
    FILE_SCENE, FILE_DOMANDE, FILE_ROUTINE = _D / "SCENE.md", _D / "DOMANDE.md", _D / "ROUTINE.md"
    DIR_ESP = BRAIN / "experiments" / "e5_episodic_index" / f"diario_{DIARIO}"
    DIR_RISULTATI, DIR_ADAPTER = DIR_ESP / "risultati", DIR_ESP / "adapter"

# --- Diario ------------------------------------------------------------------------------------------------------
SEME_DIARIO = 7
GIORNI_TOTALI = 24                          # 1-21 diario, 22-24 coda (non testati)
GIORNI_TEST = list(range(8, 22))            # 8..21 = 9..22 marzo 2026
GIORNO_ZERO = {"giulia": (2026, 3, 2), "V": (2026, 10, 5), "T": (2027, 2, 1)}[DIARIO]   # giorno 1 (lunedi')
ROUTINE_PER_GIORNO = (5, 7)                 # episodi di routine generati per giorno (min, max)
UTILI = ("A", "C")                          # verita' per il diario giulia; in V e T verita' = ha almeno un ritorno
NON_ROUTINE = ("A", "B", "C", "E")

# --- Segnali (porta G0) -------------------------------------------------------------------------------------------
TETTO_PENSIERO_GIORNO = 768                 # tetto della "fatica" quando il modello vive una scena
GIORNI_CONTESTO_SORPRESA = 3                # la sorpresa si misura con i riassunti dei 3 giorni prima nel prompt
PAROLE_AUTOCORREZIONE = ["aspetta", "anzi", "no,", "però", "pero'", "ricontrollo", "mi sono sbagliat", "riprovo",
                         "invece", "ripensandoci"]
PESI_SEGNALE = {"F": 1.0, "S": 1.0, "R": 1.0, "INT": 1.0}   # pesi uguali all'inizio (spec)
CASCATA = 0.3                               # i vicini prendono il 30% dell'importanza di un episodio forte
SOGLIE_G0 = {"auc_utili_vs_routine": 0.70,  # I separa {A, C, E} da D
             "fatica_AB_su_D": 2.0,         # fatica media di A e B almeno doppia di D
             "sorpresa_D_mano_max_z": 0.5}  # sorpresa delle D scritte a mano non oltre +0,5 dev. st. sulle D generate

# --- Sonno -------------------------------------------------------------------------------------------------------
CONDIZIONI_SONNO = ["UNIF", "CASO", "IMP", "ORACOLO", "LUNGHEZZA"]
FASE1 = ["UNIF", "ORACOLO"]
SEMI_FASE1 = [1]
SEMI_FASE2 = [1, 2]
PASSI = 120
ESEMPI_DIARIO_PER_PASSO = 4                 # + altrettanti di ripasso generico (meta' e meta', come rivivere2)
MICRO = 4
QUOTA_FISSA = 0.25                          # giornata intera + rifiuti: uguale in tutte le condizioni
PESO_MINIMO = 0.1                           # nessun episodio scende a zero ripassi
TETTO_EPISODIO = 0.30                       # nessun episodio prende piu' del 30% dei ripassi pesati
RANK, ALPHA, DROPOUT, LR, TAGLIO = 16, 32, 0.05, 2e-4, 1.0
MAX_LEN = 640

# --- Test --------------------------------------------------------------------------------------------------------
SUFFISSO = "\n\nRisposta:"
SOTTOPARTE_CON_PENSIERO = 0.15              # quota di domande rifatte anche con il pensiero (controllo)
TETTO_PENSIERO_TEST = 1024
RAG_K = 3
AMBO_ORDINI = True
MARGINE_FALSI_SI = 0.03                     # non-inferiorita': IMP al massimo +3 punti di falsi si' su UNIF
RAPPORTO_ORACOLO = 3.0                      # T1 senza segnali: gli episodi utili pesano 3, gli altri 1 (fissato il 28/11)
SOGLIA_FASE1 = 0.05                         # ORACOLO-UNIF: se il limite alto dell'IC95 e' sotto 5 punti ci si ferma
BATCH = 16
TOKEN_PER_BLOCCO = 4000                    # tetto di token (righe x lunghezza) per blocco in logprob_ab
BOOTSTRAP = 5000

NOMI = {"N0": "N0 nessun sonno", "L": "L diario nel prompt", "RAG": "RAG 3 episodi cercati",
        "UNIF": "UNIF ripassi uguali", "CASO": "CASO pesi di IMP mescolati per lunghezza",
        "IMP": "IMP per importanza", "ORACOLO": "ORACOLO importanza vera", "LUNGHEZZA": "LUNGHEZZA pesi = token"}

if FINTO:                                   # prova a secco su CPU con Qwen3 finto
    NOME_MODELLO = os.environ.get("BRAIN_NOME_MODELLO", "Qwen3-finto")
    PASSI, TETTO_PENSIERO_GIORNO, TETTO_PENSIERO_TEST, BOOTSTRAP = 4, 16, 8, 200
    GIORNI_TEST = [8, 9]
