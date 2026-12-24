"""Paper figure: recall and FPR against training-set size for the fine-tuned models.

    python helper_scripts/plot_training_size.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
METRICS = HERE.parent / "results" / "metrics.csv"
FIGURES = HERE / "figures"

MODELS = {
    "distilbert": ("DistilBERT", "#0072B2", "o", "-"),
    "squeezebert": ("SqueezeBERT", "#E69F00", "s", "--"),
    "funnel": ("Funnel-Transformer", "#009E73", "^", "-."),
    "fnet": ("FNet", "#CC79A7", "D", ":"),
}
# (source, metric, title, y-axis limits)
PANELS = [
    ("primary", "recall", "(a) Primary test: recall", (90, 100.5)),
    ("external", "recall", "(b) External test: recall", (0, 80)),
    ("primary", "fpr", "(c) Primary test: FPR", (0, 1.5)),
    ("external", "fpr", "(d) External test: FPR", (-0.8, 18)),
]
SIZES = [5000, 20000, 50000, 235420]


def main():
    with METRICS.open(newline="", encoding="utf-8") as file:
        values = {(r["model"], r["source"], int(r["size"])): r for r in csv.DictReader(file)}

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    # 7.16 in is the full text width of an IEEE two-column page.
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.2), sharex=True, layout="constrained")

    for ax, (source, metric, title, limits) in zip(axes.flat, PANELS):
        for model, (label, color, marker, line) in MODELS.items():
            y = [100 * float(values[model, source, size][metric]) for size in SIZES]
            ax.plot(SIZES, y, label=label, color=color, marker=marker, linestyle=line,
                    markersize=4, linewidth=1.2)
        ax.set(title=title, ylim=limits, xscale="log",
               ylabel="Recall (%)" if metric == "recall" else "FPR (%)")
        ax.set_xticks(SIZES, ["5K", "20K", "50K", "235K"])
        ax.minorticks_off()
        ax.grid(alpha=0.25)

    for ax in axes[1]:
        ax.set_xlabel("Training examples (log scale)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center",
               ncol=4, frameon=False)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "training_size.pdf")


if __name__ == "__main__":
    main()
