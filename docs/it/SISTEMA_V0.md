# brAIn v0: il prototipo in funzione

[English](../SYSTEM_V0.md) · **Italiano**

Gli esperimenti provano un meccanismo alla volta. `brain_v0/` mette i meccanismi che hanno passato le prove in un solo programma, che gira su un singolo PC e con cui si può parlare. È un prototipo di ricerca, non un prodotto.

## Cosa fa

- **Giorno.** Una pagina web locale (servita solo su `127.0.0.1`, con un token) per parlare con la corteccia, Qwen3.5-2B con la sua visione integrata, quindi funzionano sia il testo sia le immagini. Ogni scambio va in un **diario** SQLite. Ogni risposta può ricevere un 👍 o un 👎, che finisce in una tabella separata `sensazioni` (la "sede specifica" della valenza, come nella vita dell'E9).
- **Notte** (`notte.py`, avviata dalla pagina o a mano):
  1. rivive in ordine gli eventi del giorno non ancora consolidati e li divide in episodi;
  2. fa riassumere ogni episodio alla corteccia e ne calcola l'**importanza** (durata + forza delle sensazioni + cose viste);
  3. ricava brevi **lezioni** solo dalle risposte con una sensazione chiara;
  4. **seppellisce** i ricordi oltre il budget: il riassunto resta cercabile, il testo intero resta compresso e si riesuma quando viene richiamato;
  5. esegue la **notte delle preferenze** dell'[E11](esperimenti/E11_gusto_di_notte.md) (`notte_kto.py`): KTO sulle risposte che hanno avuto 👍/👎, più il ripasso prioritario dei 👍 passati, un'ancora KL al modello base e un rollback se la deriva supera 0,05. La LoRA risultante (4,7 MB) viene caricata da sola all'avvio della corteccia. `BRAIN_KTO=0` la spegne.
- **Richiamo.** Al momento della risposta la domanda sceglie fino a tre episodi consolidati per parole in comune (uno sepolto si riesuma solo con un indizio forte, e ogni richiamo ne alza la priorità); questi e le ultime lezioni vanno alla corteccia come contesto. Il gusto imparato non ha bisogno di contesto perché sta nei pesi.

`notte_pesi.py` è la notte supervisionata precedente, collassata nel B5; resta come riferimento ed è spenta di default.

## Architettura

```
pagina web (static/index.html) ── server.py (127.0.0.1, token)
                                   ├── cervello.py   corteccia: Qwen3.5-2B (testo + immagini), LoRA della notte facoltativa
                                   ├── memoria.py    diario SQLite: eventi, sensazioni, ricordi, notti; sepoltura/riesumazione
                                   ├── notte.py      notte: episodi, importanza, lezioni, sepoltura, poi notte_kto.py
                                   └── /api/terrario → terrario (facoltativo, vedi sotto)
leggi_log.py   stampa leggibile dei log del giorno
b6/            l'esperimento E11 (pilota, corsa principale, bracci indipendenti dal seme)
prova_b5.py    l'esperimento della notte supervisionata fallita (E11, B5)
```

## Il terrario (progetto e primo codice, non ancora valutato)

Per imparare dalle proprie azioni nel mondo vero, brAIn ha bisogno di un corpo che non possa danneggiare la macchina su cui vive. Il terrario (`brain_v0/terrario/`) è un ambiente Linux chiuso (una sua distribuzione WSL e un suo utente) con uno schermo virtuale (Xvfb), un suo Chromium guidato da Playwright e mouse e tastiera virtuali (xdotool) che agiscono **solo su quello schermo virtuale**. L'utente lo guarda dal vivo nella pagina tramite noVNC e può prendere il controllo in qualsiasi momento.

Le difese sono scritte nel codice, non nel prompt:
- una lista di siti permessi (di default Wikipedia), niente download;
- invii di moduli (POST) bloccati finché l'utente non li sblocca;
- un freno sui dati privati: una lista di stringhe personali, tenuta fuori dal terrario, che non si possono mai scrivere online;
- pausa automatica quando l'utente prende il controllo e un "ferma" che chiude il browser.

Il primo compito previsto è un gioco (gli scacchi su un sito pubblico), dove mosse ed esiti danno 👍/👎 puliti per la notte. Prima bisogna che gli eventi registrino le mosse di brAIn stesso e che gli errori di infrastruttura (per esempio memoria GPU esaurita) abbiano valenza neutra invece di un 👎.

## Come si lancia
```bash
pip install -r requirements.txt
cd brain_v0
BRAIN_FINTO=1 python server.py     # prova la pagina senza modello
python server.py                   # con models/Qwen3.5-2B (cambia con BRAIN_MODELLO); dati in brain_v0/dati (BRAIN_DATI)
python notte.py                    # una notte a mano
python leggi_log.py                # legge i log
```
Il terrario richiede un ambiente Linux con Xvfb, x11vnc, websockify/noVNC, xdotool e Playwright; vedi `terrario/LEGGIMI.md`.

## Stato
Funziona su un PC. La notte delle preferenze è collegata ma non ancora valutata con un utente reale. Problemi aperti: un tetto al ripasso per tenere la notte sotto i 15 minuti, eventi che registrino le azioni dell'agente nel terrario e il comportamento a lungo termine su settimane.
