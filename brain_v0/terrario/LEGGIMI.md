# Terrario T1: occhi e mani di brAIn
- `occhi_mani.py` + `avvia.sh` vanno DENTRO la distro chiusa `brain-casa` in /home/brain/terrario/ (copia da Windows
  in \\wsl$\brain-casa\home\brain\terrario\). Token: copia di brain_v0\dati\token.txt in /home/brain/casa/token.txt.
- Avvio: `wsl -d brain-casa -u brain -- bash /home/brain/terrario/avvia.sh` (finestra a parte), poi la solita pagina.
- Siti permessi: /home/brain/casa/siti.txt (uno per riga; default Wikipedia). Dati personali da non scrivere mai
  online: brain_v0\dati\privati.txt (sul lato Windows: brAIn non lo vede).
- API (via server 8765, con token): GET /api/terrario/{stato,schermo,marchi[?img=1],testo};
  POST /api/terrario/{azione,pausa,sblocca_invii,ferma,apri}. azione: {tipo: clicca(x,y|n)|doppio|scrivi(testo)|
  tasto(nome xdotool, es. Return)|scorri(verso,quanto)|vai(url)|indietro}.
