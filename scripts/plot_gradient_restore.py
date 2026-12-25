"""Create a visual summary from completed gradient-restoration results."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def main():
    p=argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    args=p.parse_args()
    summary=json.loads(args.summary.read_text(encoding="utf-8"))
    assert summary["status"]=="passed"
    groups=summary["aggregates"]
    fig, axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    styles=[("original_labels","Original labels","#1d4ed8"),("revised_labels","Revised labels","#d97706")]
    for ax,(metric,title) in zip(axes.flat,[("f1","Fraud-class F1"),("pr_auc","Average precision"),("recall","Recall"),("false_positive_rate","False positive rate")]):
        for path,label,color in styles:
            rows=sorted([r for r in groups if r["path"]==path],key=lambda r:r["restored_pct"])
            ax.errorbar([r["restored_pct"] for r in rows],[r[metric+"_mean"] for r in rows],
                        yerr=[r[metric+"_sd"] or 0 for r in rows],label=label,color=color,marker="o",capsize=4,linewidth=2)
        ax.set_title(title,loc="left",fontweight="bold")
        ax.set_xticks([0,25,50,75,100])
        ax.set_xlabel("Removed rows restored (%)")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(frameon=False)
    fig.suptitle("Gradient restoration of targeted removed training samples\nValidation set; mean ± sample SD for 3 restoration orders (endpoints reused)",fontsize=14)
    fig.savefig(args.summary.parent/"restoration_curves.png",dpi=180)
    plt.close(fig)

if __name__=="__main__":
    main()
