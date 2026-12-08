#!/bin/bash
# Avvia il terrario dentro brain-casa (utente brain). Schermo :99, vista noVNC su 127.0.0.1:6080.
export DISPLAY=:99
pkill -u brain -f "Xvfb :99|x11vnc|websockify|occhi_mani.py" 2>/dev/null; sleep 1
Xvfb :99 -screen 0 1280x800x24 -nolisten tcp >/dev/null 2>&1 &
sleep 1
x11vnc -display :99 -localhost -rfbport 5999 -forever -shared -nopw -quiet >/dev/null 2>&1 &
websockify --web /usr/share/novnc 127.0.0.1:6080 127.0.0.1:5999 >/dev/null 2>&1 &
exec nice -n 10 ~/venv/bin/python ~/terrario/occhi_mani.py
