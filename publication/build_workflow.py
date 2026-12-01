"""Draw the conceptual workflow for the repository and single-column paper."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def draw(config, banner):
    ink = config["ink_color"]
    colors = [config["source_color"], config["generated_color"]]
    fig = plt.figure(figsize=(12, 3.75) if banner else (3.65, 2.20))
    if banner:
        axes = [fig.add_axes([.035 + i*.245, .21, .223, .54]) for i in range(4)]
    else:
        axes = [fig.add_axes(bounds) for bounds in
                ([.02,.49,.46,.40], [.52,.49,.46,.40], [.02,.02,.46,.36], [.52,.02,.46,.36])]
    textsize = 11 if banner else 7.2

    def text(ax, x, y, label, bold=False, **kwargs):
        return ax.text(x, y, label, fontsize=kwargs.pop("fontsize", textsize),
                       color=ink, weight="bold" if bold else "normal",
                       va="center", **kwargs)

    def track(ax, y):
        ax.plot([.28,.97], [y,y], color="#94A6AF", lw=1, zorder=1)

    def mark(ax, x, y, generated):
        ax.plot(x, y, marker="D" if generated else "o", ms=7 if banner else 4.6,
                color=colors[int(generated)], markeredgecolor="white",
                markeredgewidth=.55, zorder=4)

    def threshold(ax, bottom, top):
        ax.add_patch(Rectangle((.70,bottom),.27,top-bottom,color="#E5EFF0",lw=0))
        ax.plot([.70,.70],[bottom,top],ls="--",lw=1,color=ink,zorder=2)

    for ax in axes:
        ax.set(xlim=(0,1), ylim=(0,1))
        ax.axis("off")
    a,b,c,d = axes
    titles = ["Score the same texts", "Fit the decision rule", "Test the fixed rule", "Report the evidence"]
    for idx,(ax,title) in enumerate(zip(axes,titles)):
        text(ax,.01,.94,("ABCD"[idx]+".  ")+title,True,fontsize=13 if banner else 8)
    for ax,y,label in [(a,.65,"Model A"),(a,.39,"Model B")]:
        text(ax,.01,y,label)
        track(ax,y)
    for y,xs in [(.65,(.43,.84)),(.39,(.78,.48))]:
        for gen,x in enumerate(xs):
            mark(a,x,y,gen)
    text(a,.01,.10,"Same pair, different score order",fontsize=textsize*.91)
    threshold(b,.34,.69)
    track(b,.52)
    for x in [.33,.40,.49,.58]: mark(b,x,.52,False)
    for x in [.53,.65,.78,.89]: mark(b,x,.52,True)
    text(b,.01,.78,"Calibration texts",fontsize=textsize*.94)
    text(b,.01,.23,"Choose direction and threshold.",fontsize=textsize*.91)
    text(b,.01,.07,"Shading = flagged side.",fontsize=textsize*.91)
    threshold(c,.35,.68)
    track(c,.51)
    mark(c,.40,.51,True)
    mark(c,.81,.51,False)
    text(c,.01,.77,"Independent test texts",fontsize=textsize*.94)
    for x,label in [(.40,"Miss"),(.81,"False alarm")]:
        text(c,x,.22,label,True,ha="center",fontsize=textsize*.93)
        c.plot([x,x],[.30,.43],lw=.65,color=ink)
    d.add_patch(Rectangle((.01,.02),.96,.74,facecolor="#F2F5F5",edgecolor="#94A6AF",lw=.65))
    for y,line in [( .62,"Scorer and decision rule"),(.40,"False alarms / source texts"),(.18,"Misses / generated texts")]:
        text(d,.05,y,line,fontsize=textsize*.92)
    if banner:
        fig.text(.035,.88,"How does a detection decision change?",size=23,weight="bold",color=ink)
        fig.text(.035,.08,"Report the scorer, decision rule, and errors observed on test texts.",size=14,weight="bold",color=ink)
        legend = fig.add_axes([.69,.82,.28,.13])
    else:
        legend = fig.add_axes([.25,.914,.65,.085])
    legend.set(xlim=(0,1),ylim=(0,1));legend.axis("off")
    for gen,x,label in [(False,.04,"Source"),(True,.46,"Generated")]:
        mark(legend,x,.52,gen)
        text(legend,x+.06,.52,label)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    plt.rcParams.update({"pdf.fonttype":42, "font.family":"DejaVu Sans"})
    for target in ("banner","figure"):
        path = Path(config[target])
        path.parent.mkdir(exist_ok=True,parents=True)
        fig = draw(config, target=="banner")
        fig.savefig(path, dpi=160,facecolor="white")
        plt.close(fig)
