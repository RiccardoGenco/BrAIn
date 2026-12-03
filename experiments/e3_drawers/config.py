# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""brAIn - Esperimento 3: i cassetti della memoria. Configurazione unica.

Tutto cio' che si vuole cambiare tra un run e l'altro sta qui (o si passa da riga di comando).
Le FORME dei dati del sonno vanno allineate al vincitore dell'esperimento 2.
"""
from pathlib import Path

# --- Percorsi (PC locale) ---------------------------------------------------
BRAIN = Path(r".")
CARTELLA_MODELLI = Path(r"models")
NOME_MODELLO = "Qwen3-0.6B"          # cercato dentro CARTELLA_MODELLI
DIR_ESP = BRAIN / "experiments" / "e3_drawers"
DIR_RISULTATI = DIR_ESP / "risultati"
DIR_ADAPTER = DIR_ESP / "adapter"
DIR_LOG = BRAIN / "logs"

SEME = 1234

# --- Dati ---------------------------------------------------------------------
EPISODI_PER_AREA = 4      # 4 -> 16 episodi; criterio 1 prevede il rilancio con 12 (48 episodi)
EVENTI_PER_EPISODIO = 4

# Forme del sonno (lezione esp.1/esp.2: una sola forma viene recitata, non usata).
# Se l'esperimento 2 indica una variante diversa, cambiare solo questo dizionario.
FORME_SONNO = {
    "racconto": True,          # "Cosa hai fatto il X?" -> racconto ordinato
    "successivo": True,        # "subito dopo A cosa hai fatto?"
    "precedente": True,        # "prima di B cosa avevi fatto?"
    "prima_o_dopo": True,      # "hai fatto prima A o B?" (solo coppie di addestramento)
    "parafrasi": 3,            # quante parafrasi della domanda di racconto
}
REPLAY_MANTENIMENTO = 0.3      # frazione di esempi generici auto-generati mescolati nel sonno

# --- LoRA / sonno ---------------------------------------------------------------
TARGET = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
RANK_MONOLITE = 32       # M1: stessi parametri dei 4 rami da r=8
RANK_RAMO = 8            # M2
RANK_RADICE = 8          # M3: stesso rank del ramo, confronto equo
RANK_EPISODIO = 2        # M2e: un LoRA per episodio (separazione dei pattern); 16 x r2 = r32 come il monolite
LR = 2e-4   # run 1 (1e-4): rami e episodi sotto-allenati (loss 0.3-0.7), racconto ~0
PASSI = 90               # usato solo se EPOCHE e' None
# Revisione 2026-11-26: con passi fissi il monolite (16 episodi) vede ogni episodio 4 volte meno di un ramo
# (4 episodi): il confronto rami vs monolite sarebbe falsato a favore dei rami. Ora la dose e' per EPISODIO:
# passi = EPOCHE * esempi / BATCH (minimo PASSI_MIN).
EPOCHE = 4
PASSI_MIN = 30
# Revisione dopo il run 1 (seme 1234): anche a parita' di epoche i rami restavano a loss 0.31 e gli adapter
# per episodio a 0.7 (il monolite a 0.06), quindi nessuno ricordava e il confronto era nullo.
# Criterio equo adottato: ogni adapter si allena fino allo STESSO livello di memorizzazione
# (media mobile della loss < LOSS_OBIETTIVO), con un tetto di passi. Se LOSS_OBIETTIVO e' None vale EPOCHE.
LOSS_OBIETTIVO = 0.08
PASSI_MAX = 600
BATCH = 8
MAX_LEN = 256

# --- Indice ippocampale (router) ------------------------------------------------
STRATO_VETTORI = None    # None = strato centrale
TOP_K_VOTO = 5
FILTRO_TEMPO = True      # chiave temporale: data nella domanda -> si cerca solo tra gli episodi di quel giorno
MARGINE_MIN = 0.4        # (voti1 - voti2) / K sotto cui si fa lo spareggio a entropia
SOGLIA_FALLBACK = None   # None = solo misurata; un numero = sotto questa similarita' -> scaffale

# --- Uso simulato e cassetti (ACT-R) --------------------------------------------
DECADIMENTO = 0.5
SOGLIA_ALTA = 0.5        # attivazione sopra cui un episodio e' "caldo" (mielinizzazione)
SOGLIA_BASSA = -1.0      # sotto cui e' "freddo" (candidato alla potatura)
AREA_FREDDA = "sport"    # area interamente non usata -> ramo potato in M4

# --- Generazione ------------------------------------------------------------------
MAX_NUOVI_TOKEN = 120
BATCH_GEN = 16

# Testo generico per la perplessita' (danno al modello). Fisso, scritto a mano.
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
