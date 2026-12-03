# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Esperimento "Abitudini dai pesi". Configurazione unica (Prova 0 + esperimento principale).

Tutto cio' che si puo' cambiare sta qui. Le SOGLIE sono fissate prima di vedere i risultati (spec: CRITICA.md,
"Sintesi consigliata"): non vanno toccate dopo il primo run. L'impronta (hash) di questo file viene scritta in
ogni log, cosi' si vede se un run e' stato fatto con una configurazione diversa.

Percorsi: quelli di PC locale; per la prova a secco si cambiano con le variabili d'ambiente BRAIN_DIR e BRAIN_MODELLI.
BRAIN_FINTO=1: modello finto (prova a secco) -> i controlli che dipendono dal vocabolario vero di Qwen diventano avvisi.
"""
import hashlib
import os
from pathlib import Path

# --- Percorsi (PC locale) ---------------------------------------------------------------------------------------
BRAIN = Path(os.environ.get("BRAIN_DIR", r"."))
CARTELLA_MODELLI = Path(os.environ.get("BRAIN_MODELLI", r"models"))
FINTO = os.environ.get("BRAIN_FINTO", "0") == "1"
NOME_MODELLO = "Qwen3-1.7B"           # cercato dentro CARTELLA_MODELLI (piano B: Qwen3-4B con --modello)
QUANT_4BIT = False                     # piano B: True carica il modello in 4 bit con bitsandbytes (copia del venv)
DIR_ESP = BRAIN / "experiments" / "unfinished" / "habits"
DIR_RISULTATI = DIR_ESP / "risultati"
DIR_COMUNI = DIR_RISULTATI / "comuni"           # budget.json, generici.json, modo.json, taratura_T.json
DIR_PROVA0 = DIR_RISULTATI / "prova0"
DIR_PRINCIPALE = DIR_RISULTATI / "principale"
DIR_ADAPTER = DIR_ESP / "adapter"
DIR_LOG = BRAIN / "logs"
RAPIDO = False                         # --rapido: prova a secco con numeri piccoli (vedi applica_rapido)

# --- Sonno LoRA (uguale per Prova 0, P, P-mesc, TP) --------------------------------------------------------------
RANK = 16
ALPHA = 32
DROPOUT = 0.05
TARGET = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LR = 2e-4                  # costante (esp. 2 sul 1.7B)
RISCALDAMENTO = 10         # passi di riscaldamento, solo la prima notte / il primo tratto
MEMORIA_PER_PASSO = 4      # batch 8 = 4 di memoria + 4 di ripasso generico (lezione 6: "4 su 8")
GENERICI_PER_PASSO = 4
MICRO = 4                  # micro-batch: 2 micro-batch da 4 = un passo da 8 (accumulo del gradiente)
MAX_LEN = 320
N_GENERICI = 200           # risposte generiche del modello base per il ripasso (critica, insidia 18)
MAX_TOKEN_GENERICI = 160
# Salvataggio "MUTO" (Wang 2025): LoRA solo MLP degli strati centrali
TARGET_SOLO_MLP = ["gate_proj", "up_proj", "down_proj"]
STRATI_CENTRALI = (0.33, 0.67)        # frazione della profondita': strati tra 1/3 e 2/3

# --- Lettura (test) ------------------------------------------------------------------------------------------------
BATCH_LETTERE = 8          # prompt per forward nel punteggio a lettere (RAG-16: si scende a 2 da solo)
BATCH_CONTINUAZIONI = 16
PENSIERO_MAX_TOKEN = 512   # thinking al test (critica 14: campionamento Qwen, seme fisso, chiusure forzate contate)
BATCH_PENSIERO = 16
PREFISSO_NOTE = "Dalle mie note:"     # stesso prefisso per profilo, ORACOLO e RAG
BOOTSTRAP = 10000

# --- Prova 0 (spec 4.1) ---------------------------------------------------------------------------------------------
P0_SLOT_COND = ["telefonata", "ascolto", "lettura", "gioco"]     # opzioni neutre rispetto alle condizioni
P0_GOVERNATORI = ["meteo", "compagnia", "provenienza", "weekend_pioggia"]   # uno per slot condizionale
P0_SLOT_MONETA = ["acquisto", "faccenda"]                         # controllo positivo (moneta truccata)
P0_FORZA = 0.80
P0_FORZA_MONETA = 0.70
P0_GIORNATE = 400
P0_SLOT_PER_GIORNATA = 3
P0_RIEMPITIVI = 3
P0_SONDE = 48
P0_PASSI = 600
P0_CHECKPOINT = [150, 300, 600]
P0_PASSI_DOSE = 1200       # esito NIENTE: un tentativo con piu' dose
P0_TABELLA_GIORNATE = 120  # DIARIO-IN-CONTESTO
P0_SEMI = [1, 2]           # S1, S2; MESC = seme 1 mescolato

# --- Esperimento principale (spec 4.2) -------------------------------------------------------------------------------
SLOT_PRINCIPALI = 12       # 3 per governatore -> 48 regole
FORZE = [0.80] * 6 + [0.55] * 6       # forza per slot, non per regola (critica, insidia 8)
NOTTI = 8
GIORNATE_PER_NOTTE = 40
SLOT_PER_GIORNATA = 6
SONDE = 48
NOTTE_CAMBIO = 6           # lo "slot che cambia" ruota la mappatura dalla notte 6
NOTTE_INTERMEDIA = 4       # lettura diretta dopo la notte 4
SORPRESA_GIORNATE = 20     # sorpresa prima delle notti 2-8 su 20 delle 40 giornate in arrivo
SEMI = [1, 2, 3]
SEME_TARATURA = 0          # taratura di T: fuori dai risultati
SEMI_PENSIERO = [1]        # thinking solo nel seme 1

# --- Budget (contabilita' a tempo GPU misurato con torch.cuda.synchronize) -------------------------------------------
B_SECONDI = 120            # B per notte; la Prova 0 puo' alzarlo (decisione_prova0.json), tra 120 e 180
B_MIN, B_MAX = 120, 180
CREDITO = 0.25             # scarto di una notte di T portato alla notte dopo, limitato a +-25% di B
TOLLERANZA_NOTTE = 0.15    # notte segnata se si scosta da B di piu' del 15%
TOLLERANZA_TOTALE = 0.05   # totale per condizione entro +-5% di NOTTI*B
QUOTA_FISSA_T_MAX = 0.30   # la riscrittura del profilo deve costare <= 30% di B (critica, insidia 4)
FRAZIONE_TP = 0.5          # TP: B/2 per scrivere il profilo (= T-mezzo), il resto LoRA sul profilo
TETTO_FRAZIONE = 0.60      # tetto del profilo = 60% dei token del profilo vero compatto
RAG_K = [3, 16]            # giornate recuperate (RAG-3 ~ tetto, RAG-16 ~ 2.000 token)
T_GIORNATE_PER_BLOCCO = 10
T_BLOCCHI_IN_PARALLELO = 4
T_MAX_TOKEN_APPUNTI = 200
T_MAX_PENSIERO_RISCRITTURA = 384
T_GIORNATE_LETTE_MIN = 80  # log: T deve leggere almeno 80 giornate a notte
T_VARIANTI = ["frasi", "conteggi", "conteggi_pensiero"]   # taratura (spec, ordine punto 3)
STIMA_ORE_MAX = 8.5        # pre-volo: oltre questa stima totale ci si ferma

# --- Soglie fissate PRIMA (punti percentuali, punteggio corretto a doppio centraggio, caso = 25%) ---------------------
SOGLIE = {
    # validita'
    "oracolo_min": 85, "mesc_max": 35, "m0_max": 35, "moneta_mesc_min": 50, "massa_lettere_min": 0.5,
    # Prova 0 (checkpoint 600, S1+S2, 32 regole)
    "p0_implicito_diff": 20, "p0_implicito_min": 50,
    "p0_esplicito_diff": 15, "p0_esplicito_min": 40, "p0_indiretta_oocr": 40,
    # principale
    "h1_diff": 15, "h1_semi_positivi": 2,
    "h2_vincono_pesi": 10, "h2_pareggio": 10, "h2_quarto_seme": (5, 15),
    "muto_implicito_diff": 15,
    "arresto_seme1": 5,                       # dopo il seme 1: stop se P - P-mesc < +5 esplicito E implicito
    "forza_T_righe_giuste": 70, "forza_T_tetto_margine": 5,
    "saturazione_T_ok": 3, "saturazione_T_limite": 10,
    "budget_notte": 15, "budget_totale": 5,
    # secondarie (non decidono)
    "tp_trasloco": -10, "pt_complementari": 8, "falsi_ricordi_margine": 15, "perplessita_fattore": 1.5,
}

# Se serve tempo, si taglia in quest'ordine (spec "Cosa si e' tagliato"). Mettere a False per tagliare.
TAGLI = {"rag16": True, "sorpresa_T": True, "lettura_notte4": True}
ORDINE_TAGLI = ["rag16", "sorpresa_T", "lettura_notte4"]


def applica_rapido():
    """Prova a secco su CPU: stessi passaggi, numeri piccoli. Non usare per risultati veri."""
    global RAPIDO, DIR_RISULTATI, DIR_COMUNI, DIR_PROVA0, DIR_PRINCIPALE, DIR_ADAPTER
    global P0_GIORNATE, P0_PASSI, P0_CHECKPOINT, P0_PASSI_DOSE, P0_TABELLA_GIORNATE, GIORNATE_PER_NOTTE
    global N_GENERICI, MAX_TOKEN_GENERICI, PENSIERO_MAX_TOKEN, BOOTSTRAP, B_SECONDI, B_MIN, B_MAX
    global T_MAX_TOKEN_APPUNTI, T_MAX_PENSIERO_RISCRITTURA, T_GIORNATE_LETTE_MIN, SORPRESA_GIORNATE, STIMA_ORE_MAX
    RAPIDO = True
    DIR_RISULTATI = DIR_ESP / "risultati_rapido"
    DIR_COMUNI = DIR_RISULTATI / "comuni"
    DIR_PROVA0 = DIR_RISULTATI / "prova0"
    DIR_PRINCIPALE = DIR_RISULTATI / "principale"
    DIR_ADAPTER = DIR_ESP / "adapter_rapido"
    P0_GIORNATE, P0_PASSI, P0_CHECKPOINT, P0_PASSI_DOSE = 160, 12, [4, 8, 12], 16
    P0_TABELLA_GIORNATE = 30
    GIORNATE_PER_NOTTE = 12
    N_GENERICI, MAX_TOKEN_GENERICI = 12, 24
    PENSIERO_MAX_TOKEN, T_MAX_TOKEN_APPUNTI, T_MAX_PENSIERO_RISCRITTURA = 24, 24, 16
    T_GIORNATE_LETTE_MIN, SORPRESA_GIORNATE = 10, 6
    BOOTSTRAP = 500
    B_SECONDI, B_MIN, B_MAX = 6.0, 6.0, 8.0
    STIMA_ORE_MAX = 1e9


def impronta():
    """Hash breve di questo file: va nel log di ogni run (stessa impronta = stessa configurazione)."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def impronta_codice():
    """Hash breve di tutti i .py della cartella (codice + banche)."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:12]
