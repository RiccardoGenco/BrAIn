# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
"""SVG figures for E7 and E8 (no plotting library needed). Run: python scripts/make_svg_figures.py"""
import os, math
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT=os.path.join(ROOT,"docs","figures")
INK="#191919"; INK2="#666666"; GRID="#e7e7e7"; AX="#c2c2c2"; BLUE="#257de0"; ORANGE="#f47230"; GRAY="#b4b4b4"; LIGHTB="#9dc8f7"
FONT="font-family='Helvetica, Arial, sans-serif'"
def esc(s): return s.replace("&","&amp;").replace("<","&lt;")
def svg(w,h,body,title):
    return f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}' {FONT}><title>{esc(title)}</title><rect width='{w}' height='{h}' fill='#ffffff'/>{body}</svg>"
def text(x,y,s,size=13,fill=INK,anchor="start",weight="normal"):
    return f"<text x='{x}' y='{y}' font-size='{size}' fill='{fill}' text-anchor='{anchor}' font-weight='{weight}'>{esc(s)}</text>"
def head(t,sub):
    return text(16,28,t,17,INK,weight="bold")+text(16,48,sub,12.5,INK2)
def bar(x,y,w,h,c):
    w=max(w,1.5); r=min(4,w/2)
    return f"<path d='M{x},{y} h{w-r} a{r},{r} 0 0 1 {r},{r} v{h-2*r} a{r},{r} 0 0 1 -{r},{r} h-{w-r} z' fill='{c}'/>"
def hbars(fn,title,sub,rows,vmax,fmt,labelw=250,W=760,series=None,note=None,xlabel=None):
    # rows: (label, [values or (lo,hi)], [colors])
    ns=len(rows[0][1]); bh=16; gap=4; rowh=ns*(bh+gap)+14
    top=78 if series else 66; x0=16+labelw; pw=W-x0-70
    H=top+len(rows)*rowh+40+(18 if note else 0)
    b=head(title,sub)
    if series:
        lx=16
        for name,c in series:
            b+=f"<rect x='{lx}' y='58' width='12' height='12' rx='2' fill='{c}'/>"+text(lx+17,69,name,12,INK2); lx+=17+len(name)*7+24
    for t in range(0,5):
        v=vmax*t/4; gx=x0+pw*t/4
        b+=f"<line x1='{gx}' y1='{top-4}' x2='{gx}' y2='{top+len(rows)*rowh}' stroke='{GRID}'/>"+text(gx,top+len(rows)*rowh+16,fmt(v),11,INK2,"middle")
    if xlabel: b+=text(x0+pw/2,top+len(rows)*rowh+32,xlabel,11.5,INK2,"middle")
    for i,(lab,vals,cols) in enumerate(rows):
        y=top+i*rowh
        lines=lab.split("\n")
        for k,l in enumerate(lines): b+=text(x0-10,y+ (ns*(bh+gap))/2+4+(k-(len(lines)-1)/2)*14,l,12.5,INK,"end")
        for j,v in enumerate(vals):
            yy=y+j*(bh+gap); c=cols[j]
            if isinstance(v,tuple):
                lo,hi=v; b+=bar(x0,yy,pw*hi/vmax,bh,LIGHTB if c==BLUE else "#f9c4a5")+bar(x0,yy,pw*lo/vmax,bh,c)
                b+=text(x0+pw*hi/vmax+6,yy+12.5,f"{fmt(lo)}–{fmt(hi)}",12,INK)
            else:
                b+=bar(x0,yy,pw*v/vmax,bh,c)+text(x0+pw*v/vmax+6,yy+12.5,fmt(v),12,INK)
    b+=f"<line x1='{x0}' y1='{top-4}' x2='{x0}' y2='{top+len(rows)*rowh}' stroke='{AX}'/>"
    if note: b+=text(16,H-10,note,11.5,INK2)
    open(os.path.join(OUT,fn),"w").write(svg(W,H,b,title))

import json, statistics, collections
f3=lambda v:f"{v:.3f}"
EXP=os.path.join(ROOT,"experiments")

def fig_layers():
    v=json.load(open(os.path.join(EXP,"e7_layer_arbiter","risultati_lora_v2.json")))["esiti"]
    rules=[("blu","Hue (\u201cblue animals bite\u201d)"),("acceso","Intensity (\u201cbright colours bite\u201d)"),
           ("cane_acceso","Conjunction (\u201cbright dogs bite\u201d)"),("gatto_tenue","Mirror world (\u201cpale cats bite\u201d)")]
    bands=[("bassi","low layers 0-7"),("medi","middle 8-15"),("alti","high 16-23")]
    seq=["#f3f8fe","#cce3fd","#9dc8f7","#6aabf1","#2370cd","#0f4a96"]
    W=760; x0=330; cw=130; ch=40; top=92
    b=head("Where a rule is written depends on the rule","Qwen3.5-2B, rank-4 LoRA on one band of layers, 16 episodes, 5 seeds (6-10). Cell = seeds out of 5")
    b+=text(16,66,"in which the exact rule was learned (generalising to unseen words and colours).",12.5,INK2)
    for j,(k,bd) in enumerate(bands): b+=text(x0+j*cw+cw/2,top-10,bd,12.5,INK,"middle")
    for i,(k,r) in enumerate(rules):
        y=top+i*(ch+4); b+=text(x0-12,y+ch/2+4,r,12.5,INK,"end")
        for j,(bk,_) in enumerate(bands):
            n=int(v[k+"|"+bk]["regola_vera_imparata"].split("/")[0])
            b+=f"<rect x='{x0+j*cw+2}' y='{y}' width='{cw-4}' height='{ch}' rx='4' fill='{seq[n]}'/>"
            b+=text(x0+j*cw+cw/2,y+ch/2+5,f"{n}/5",14,"#ffffff" if n>=4 else INK,"middle","bold")
    H=top+4*(ch+4)+40
    b+=text(16,H-14,"Source: experiments/e7_layer_arbiter/risultati_lora_v2.json (field regola_vera_imparata).",11.5,INK2)
    open(os.path.join(OUT,"e7_layer_bands_v2.svg"),"w").write(svg(W,H,b,"Rule position across layer bands"))

def fig_arbiter():
    m=json.load(open(os.path.join(EXP,"e7_layer_arbiter","risultati_lora_mondo4.json")))["esito"]["brier_medio"]
    rows=[("Arbiter with shuffled errors\n(control)",[m["ARB_CASO"]],[GRAY]),("Low band",[m["bassi"]],[GRAY]),("Middle band",[m["medi"]],[GRAY]),
          ("All layers together",[m["tutti"]],[GRAY]),("High band (best fixed)",[m["alti"]],[GRAY]),("Plain average of 3 bands",[m["MEDIA"]],[GRAY]),
          ("Error-driven arbiter",[m["ARB"]],[BLUE])]
    hbars("e7_arbiter.svg","An error-driven arbiter beats every fixed choice of layers",
      "Generic world (places, objects, sounds, crowd size, order), 20 worlds, Qwen3.5-2B. Brier score: lower is better.",
      rows,0.32,f3,note="Source: experiments/e7_layer_arbiter/risultati_lora_mondo4.json. Base rate alone: ~0.29.")

def fig_ideal():
    W=860;H=380;x0=70;y0=320;pw=560;ph=220
    Ns=[1,2,4,8,16,32]
    # Values from the ideal-learner analysis in docs/experiments/E8_perception.md (oracle run, 20 seeds).
    S=[("Ideal learner (knows rules use 1-2 features)",[0.156,0.152,0.143,0.105,0.068,0.017],BLUE),
       ("Base rate only",[0.188,0.191,0.185,0.179,0.168,0.165],GRAY),("Generic network (ensemble System 1)",[0.374,0.262,0.216,0.202,0.178,0.168],ORANGE)]
    vmax=0.4; X=lambda n:x0+pw*math.log2(n)/5; Y=lambda v:y0-ph*v/vmax
    b=head("The eye is not the bottleneck; the way of learning is","Synthetic images seen by DINOv2. Brier score for predicting dangerous animals vs number of encounters. Lower is better.")
    lx=16
    for name,vs,c in S:
        b+=f"<rect x='{lx}' y='58' width='12' height='12' rx='2' fill='{c}'/>"+text(lx+17,69,name,12,INK2); lx+=17+len(name)*6.3+20
    for t in [0,0.1,0.2,0.3,0.4]:
        b+=f"<line x1='{x0}' y1='{Y(t)}' x2='{x0+pw}' y2='{Y(t)}' stroke='{GRID}'/>"+text(x0-8,Y(t)+4,f"{t:.1f}",11,INK2,"end")
    for n in Ns: b+=text(X(n),y0+18,str(n),11,INK2,"middle")
    b+=text(x0+pw/2,y0+36,"encounters (log scale)",11.5,INK2,"middle")
    b+=f"<line x1='{x0}' y1='{y0}' x2='{x0+pw}' y2='{y0}' stroke='{AX}'/>"
    for name,vs,c in S:
        b+=f"<polyline points='{' '.join(f'{X(n)},{Y(v)}' for n,v in zip(Ns,vs))}' fill='none' stroke='{c}' stroke-width='2.5'/>"
        for n,v in zip(Ns,vs): b+=f"<circle cx='{X(n)}' cy='{Y(v)}' r='4.5' fill='{c}' stroke='#fff' stroke-width='2'/>"
    b+=text(X(32)+10,Y(0.017)+4,"ideal 0.017",12,INK)+text(X(32)+10,Y(0.165)-4,"base 0.165",12,INK)+text(X(32)+10,Y(0.168)+12,"network 0.168",12,INK)
    b+=text(16,H-8,"The information is there: what is missing is a learner that looks for simple hypotheses.",11.5,INK2)
    open(os.path.join(OUT,"e8_ideal_learner.svg"),"w").write(svg(W,H,b,"Ideal learner vs generic networks"))

def fig_two_systems():
    g=json.load(open(os.path.join(EXP,"e8_perception","ris2","grezzi_p2.json")))["righe"]
    m=collections.defaultdict(list)
    for r in g:
        if r["N"]==8 and r["ing"]=="DINO": m[(r["sc"],r["app"])].append(r["brier"])
    M=lambda s,a: statistics.mean(m[(s,a)])
    rows=[("\u201cSimilarity\u201d world: base rate",[M("A","BASE")],[GRAY]),("\u2026 nearest neighbours (k-NN)",[M("A","KNN")],[GRAY]),
          ("\u2026 System 1 \u201cmushroom body\u201d",[M("A","S1_FUNGO")],[BLUE]),("\u2026 COVIS arbiter",[M("A","COVIS")],[ORANGE]),
          ("\u201cRules\u201d world: base rate",[M("B","BASE")],[GRAY]),("\u2026 nearest neighbours (k-NN)",[M("B","KNN")],[GRAY]),
          ("\u2026 System 2 hypotheses",[M("B","S2_IPOTESI_ICA")],[BLUE]),("\u2026 COVIS arbiter",[M("B","COVIS")],[ORANGE])]
    hbars("e8_two_systems.svg","Two systems and an arbiter, as in the COVIS model of the brain",
      "Brier score after 8 encounters, 20 seeds, DINOv2 perception. Lower is better.",rows,0.28,f3,
      note="Source: experiments/e8_perception/ris2/grezzi_p2.json. The arbiter does not know which world it is in.")

if __name__=="__main__":
    os.makedirs(OUT,exist_ok=True)
    fig_layers(); fig_arbiter(); fig_ideal(); fig_two_systems(); print("ok")

def fig_body():
    # Values from docs/experiments/E9_body.md (raw data in experiments/e9_body/ris/).
    pct=lambda v:f"{round(v)}%"
    rows=[("Random actions",[4],[GRAY]),("Tabular Q (exact states)",[21],[GRAY]),("Mushroom body, no pain",[69],[GRAY]),
          ("+ fear bound to the whole scene",[0],[ORANGE]),("+ extinction and safety traces",[0],[ORANGE]),
          ("+ fear bound to what is touched*",[53],[BLUE]),("Episodic control (hippocampus)",[89],[BLUE])]
    hbars("e9_body.svg","A body in a lava world: one-shot fear turns into a phobia",
      "MiniGrid LavaGap, 10 seeds, 50,000 steps. Share of greedy episodes that reach the goal (higher is better).",
      rows,100,pct,note="*Exploratory arm, added after seeing the first results (not pre-registered).")

if __name__=="__main__":
    fig_body()
