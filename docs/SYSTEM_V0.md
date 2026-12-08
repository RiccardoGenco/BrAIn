# brAIn v0: the running prototype

**English** · [Italiano](it/SISTEMA_V0.md)

The experiments test one mechanism at a time. `brain_v0/` puts the mechanisms that passed into one program that runs on a single PC and can be talked to. It is a research prototype, not a product.

## What it does

- **Day.** A local web page (served only on `127.0.0.1`, with a token) to chat with the cortex, Qwen3.5-2B with its built-in vision, so text and images both work. Every exchange is written to a SQLite **diary**. Each reply can get a 👍 or 👎, which is stored in a separate `sensations` table (the "specific site" for valence, as in the E9 life loop).
- **Night** (`notte.py`, started from the page or by hand):
  1. relives the day's unconsolidated events in order and splits them into episodes;
  2. has the cortex summarise each episode and scores its **importance** (duration + strength of the sensations + things seen);
  3. derives short **lessons** only from replies with a clear sensation;
  4. **buries** memories over budget: the summary stays searchable, the full text is kept compressed and exhumed when recalled;
  5. runs the **preference night** of [E11](experiments/E11_taste_overnight.md) (`notte_kto.py`): KTO on the replies that got 👍/👎, plus priority replay of past 👍, a KL anchor to the base model and a rollback if the drift exceeds 0.05. The resulting 4.7 MB LoRA is loaded automatically when the cortex starts. `BRAIN_KTO=0` switches it off.
- **Recall.** At answer time the question selects up to three consolidated episodes by shared words (a buried one is exhumed only on a strong cue, and every recall raises its priority); they and the latest lessons are given to the cortex as context. The learned taste needs no context because it is in the weights.

`notte_pesi.py` is the earlier supervised night that collapsed in B5; it is kept for reference and is off by default.

## Architecture

```
web page (static/index.html) ── server.py (127.0.0.1, token)
                                   ├── cervello.py   cortex: Qwen3.5-2B (text + images), optional night LoRA
                                   ├── memoria.py    SQLite diary: events, sensations, memories, nights; burial/exhumation
                                   ├── notte.py      night: episodes, importance, lessons, burial, then notte_kto.py
                                   └── /api/terrario → terrarium (optional, see below)
leggi_log.py   readable dump of the daily logs
b6/            the E11 experiment (pilot, main run, seed-independent arms)
prova_b5.py    the failed supervised-night experiment (E11, B5)
```

## The terrarium (design and first code, not evaluated)

To learn from its own actions in the real world, brAIn needs a body that cannot harm the machine it lives on. The terrarium (`brain_v0/terrario/`) is a closed Linux environment (its own WSL distribution and user) with a virtual screen (Xvfb), its own Chromium driven by Playwright, and a virtual mouse and keyboard (xdotool) that act **only on that virtual screen**. The user watches it live in the page through noVNC and can take control at any time.

Guards are written in code, not in the prompt:
- an allow-list of sites (default: Wikipedia), no downloads;
- form submissions (POST) blocked unless the user unlocks them;
- a private-data brake: a list of personal strings, kept outside the terrarium, that may never be typed online;
- automatic pause when the user takes control, and a "stop" that closes the browser.

The planned first task is a game (chess on a public site), where moves and outcomes give clean 👍/👎 for the night. Before that, events must log brAIn's own moves, and infrastructure errors (e.g. out-of-memory) must get neutral valence instead of a 👎.

## How to run
```bash
pip install -r requirements.txt
cd brain_v0
BRAIN_FINTO=1 python server.py     # try the page without a model
python server.py                   # with models/Qwen3.5-2B (override BRAIN_MODELLO); data in brain_v0/dati (BRAIN_DATI)
python notte.py                    # run a night by hand
python leggi_log.py                # read the logs
```
The terrarium needs a Linux environment with Xvfb, x11vnc, websockify/noVNC, xdotool and Playwright; see `terrario/LEGGIMI.md`.

## Status
Working on one PC. The preference night is wired in but not yet evaluated with a real user. Open problems: a replay cap to keep the night under 15 minutes, events that record the agent's own actions in the terrarium, and long-term behaviour over weeks.
