# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# Sorvegliante: quando prova_b6 ha finito il seme 1 (riga cultura seme 1 + cartella lora_seme1), lo ferma e lancia comuni_b6.py.
import os, sys, json, time, subprocess
QUI = os.path.dirname(os.path.abspath(__file__)); RIS = os.path.join(QUI, "ris")
PID = [int(x) for x in sys.argv[1:]]
def fatto():
    try:
        righe = [json.loads(l) for l in open(os.path.join(RIS, "b6.jsonl"), encoding="utf-8") if l.strip()]
    except Exception:
        return False
    return any(r.get("fase") == "cultura" and r.get("seme") == 1 for r in righe) and \
        os.path.exists(os.path.join(RIS, "lora_seme1", "adapter_model.safetensors"))
with open(os.path.join(RIS, "sorvegliante.log"), "a") as L:
    L.write(time.strftime("%H:%M:%S") + f" attendo seme 1, pid {PID}\n"); L.flush()
    while not fatto():
        time.sleep(60)
    time.sleep(30)  # lascia finire il salvataggio
    for p in PID:
        subprocess.run(["taskkill", "/PID", str(p), "/T", "/F"], capture_output=True)
    L.write(time.strftime("%H:%M:%S") + " seme 1 finito, prova_b6 fermato; avvio comuni\n"); L.flush()
    time.sleep(20)
    with open(os.path.join(RIS, "comuni_console.log"), "w") as o:
        r = subprocess.run([sys.executable, os.path.join(QUI, "comuni_b6.py")], cwd=QUI, stdout=o, stderr=subprocess.STDOUT)
    L.write(time.strftime("%H:%M:%S") + f" comuni finito, codice {r.returncode}\n")
