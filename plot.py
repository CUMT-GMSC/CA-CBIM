"""Plot one run of main.py as grouped vector bars."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",type=Path)
    path = parser.parse_args().csv
    with path.open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    budgets = sorted({float(r["budget"]) for r in rows})
    scores = {(r["method"],float(r["budget"])):100*float(r["eval_F"]) for r in rows}
    if not rows or len(scores)!=len(rows) or len(scores)!=len(methods)*len(budgets):
        parser.error("Expected a complete method-by-budget table from one run.")
    plt.rcParams.update({"pdf.fonttype":42,"svg.fonttype":"none","font.size":10})
    fig,ax = plt.subplots(figsize=(max(6,len(budgets)*2),4.4),layout="constrained")
    width = .82/len(methods)
    for i,m in enumerate(methods):
        x = [j+width*(i-(len(methods)-1)/2) for j in range(len(budgets))]
        ax.bar(x,[scores[m,b] for b in budgets],width*.96,label=m,
               color=plt.get_cmap("tab20")((2*i % 20 + i//10)/19))
    ax.set_xticks(range(len(budgets)),[f"{b:g}" for b in budgets])
    ax.set(xlabel="Budget",ylabel="Held-out coverage (%)",ylim=(0,None))
    ax.spines[["right","top"]].set_visible(False)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncols=min(4,len(methods)),frameon=False)
    for suffix in [".svg",".pdf"]:
        fig.savefig(path.with_suffix(suffix))
    plt.close(fig)

if __name__ == "__main__":
    main()
