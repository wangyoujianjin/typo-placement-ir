"""Generate the manuscript's vector plots and numerical tables from the CSV summaries."""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from experiment import METHODS

DATA = dict(scifact="SciFact", nfcorpus="NFCorpus", scidocs="SCIDOCS")
LABEL = dict(BM25="BM25", Char="Trigram", Fusion="Fusion", Gate="Gate",
             Unique="Unique", Freq="Freq")
INK, TEAL, RED = "#173246", "#00796B", "#B24824"
mpl.rcParams.update({"font.size": 8.4, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#A8B6BC"})


def build(src, out):
    out.mkdir(exist_ok=True, parents=True)
    def read(key):
        return pd.read_csv(src / f"summary_{key}.csv")
    def save(file, rows):
        (out / (file + ".tex")).write_text("\n".join(rows)+"\n", encoding="utf8")
    def append(rows, values):
        rows.append(" & ".join(values) + r" \\")
    def finish(fig, file):
        fig.savefig(out / (file + ".pdf"), metadata={"CreationDate": None})
        plt.close(fig)
    def style(ax):
        ax.grid(axis="x", color="#DEE5E8", linewidth=.5)
        ax.axvline(0, color="#687986", lw=.85)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2.5, labelsize=8)
        ax.set_axisbelow(True)
    contrasts = read("contrasts")
    scores = read("scores").set_index(["dataset", "cohort", "condition", "method"])
    ops = read("operations").set_index(["dataset", "condition", "operation", "method"])
    def point(ax, r, y, color, marker):
        a, b, c = r["lo"], r["mean"], r["hi"]
        ax.plot([a,b,c],[y]*3, lw=1.5, color=color, solid_capstyle="round")
        ax.plot(b,y,marker,ms=5,mec="white",mew=.5,mfc=color)
    fig, ax = plt.subplots(figsize=(3.32, 2.32))
    fig.subplots_adjust(left=.235, right=.97, top=.83, bottom=.205)
    style(ax)
    for k, (test, label, color, marker) in enumerate([
            ("gap","One typo",TEAL,"o"), ("eq_gap","Equal length",RED,"s"),
            ("drop_gap","Removal",INK,"^")]):
        ax.plot([],[],marker,ms=5,color=color,label=label)
        for i, ds in enumerate(DATA):
            r = contrasts.query("dataset == @ds and test == @test and method == 'BM25'").iloc[0]
            point(ax, r, 2-i + (1-k)*.215, color, marker)
    ax.set_yticks([2,1,0], DATA.values(), fontsize=8)
    ax.set_ylim(-.45,2.45)
    ax.set_xlabel("Common minus rare nDCG@10", labelpad=3)
    ax.margins(x=.07)
    fig.legend(loc="upper center", ncol=3, frameon=False, handletextpad=.1, columnspacing=.7,
               fontsize=7.8, borderaxespad=.1)
    finish(fig, "placement")
    fig, axs = plt.subplots(1, 3, figsize=(6.92, 1.88), sharex=True, sharey=True)
    fig.subplots_adjust(left=.099, right=.985, top=.82, bottom=.26,wspace=.14)
    for ax,(ds, title) in zip(axs, DATA.items()):
        style(ax)
        for i, cond in enumerate(["clean", "common", "uniform", "rare"]):
            test = "matched_" + cond
            r = contrasts.query("dataset == @ds and test == @test and method == 'Freq' and reference == 'Fusion'").iloc[0]
            point(ax,r,3-i,TEAL if r["mean"] > 0 else RED,"o" if r["mean"] > 0 else "s")
        ax.set_yticks([3,2,1,0], ["Clean", "Common", "Uniform", "Rare"])
        ax.set_ylim(-.5,3.5)
        ax.set_title(title, fontsize=9.3, weight="bold")
        ax.locator_params(axis="x", nbins=5)
    fig.text(.54,.012,"Freq minus Fusion nDCG@10 on matched queries", ha="center")
    finish(fig, "repair")
    conds = [("matched", c) for c in ("clean", "common", "uniform", "rare")]
    extra = [("all","clean"),("broad","clean"),("broad","uniform")]
    def fmt(x):
        return f"{x:.3f}".lstrip("0")
    def pair(r, prefix=""):
        return fmt(r[prefix+"ndcg"])+r"\,/\, "+fmt(r[prefix+"recall"])
    for filename, columns in [("matched",conds), ("broader",extra)]:
        rows=[]
        for ds, name in DATA.items():
            if rows:
                rows.append(r"\midrule")
            for i, m in enumerate(METHODS):
                cells=[name if i==0 else "", LABEL[m]]
                for metric in ["ndcg","recall"]:
                    for cohort, cond in columns:
                        def val(method):
                            return scores.loc[(ds,cohort,cond,method),metric]
                        s = fmt(val(m))
                        if val(m) == max(map(val,METHODS)):
                            s = r"\textbf{" + s + "}"
                        cells.append(s)
                append(rows,cells)
        save(filename,rows)
    rows, sds = [], []
    for ds, name in DATA.items():
        if rows:
            rows.append(r"\midrule")
            sds.append(r"\midrule")
        for i,cond in enumerate(("common","rare","uniform")):
            for j,op in enumerate(("swap","delete","replace")):
                lbl = dict(swap="Swap",delete="Delete",replace="Replace")[op]
                append(rows, [name if i+j==0 else "",cond.capitalize() if j==0 else "",lbl]+
                       [pair(ops.loc[(ds,cond,op,m)]) for m in METHODS])
            cohort = "broad" if cond=="uniform" else "matched"
            append(sds, [name if i==0 else "",cond.capitalize()] +
                   [pair(scores.loc[(ds, cohort,cond,m)],"sd_") for m in METHODS])
    save("operations",rows)
    save("sd",sds)
    rows=[]
    overlap=read("overlap")
    diag=read("diagnostics").set_index(["dataset","condition"])
    for ds,name in DATA.items():
        if rows:
            rows.append(r"\midrule")
        for i,cond in enumerate(["common","rare"]):
            r=diag.loc[(ds,cond)]
            cells = [name if i==0 else "",cond.capitalize(),f"{r.median_df:g}",f"{r.mean_length:.1f}"]
            cells += [f"{100*r[key]:.1f}" for key in ("collision","unique","restored","covered")]
            for flag in [1,0]:
                x = overlap.query("dataset == @ds and condition == @cond and covered == @flag").iloc[0]
                cells += [str(x.n),f"{x['mean']:+.3f}"]
            append(rows,cells)
    save("coverage",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("generated"))
    a=p.parse_args()
    build(a.results,a.out)
