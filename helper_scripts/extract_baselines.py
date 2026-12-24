"""Build results/baselines.csv and results/baselines.png from the Kaggle run of the study notebook.

The notebook (notebooks/prompt_injection_finetuning_study.ipynb) saves one JSON file per run in
finetuning_study/runs/, named method__model__size__seed.json. Each file holds three records, one
for the validation, primary and external sets. This script collects those records into one table.

    python helper_scripts/extract_baselines.py path/to/finetuning_study
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"
MODELS = ("distilbert", "squeezebert", "funnel", "fnet")
SOURCES = ("validation", "primary", "external")
COLUMNS = ("method", "model", "size", "seed", "source", "n", "threshold", "tp", "fp", "tn", "fn",
           "recall", "fpr", "roc_auc", "average_precision", "train_seconds", "median_ms",
           "p95_ms", "C")
ROUNDING = dict(train_seconds=2, median_ms=3, p95_ms=3)


def extract(runs: Path) -> list[dict]:
    rows = []
    for path in runs.glob("*.json"):
        for record in json.loads(path.read_text(encoding="utf-8")):
            record["size"] = record["train_size"]  # The column name used by the other results.
            row = {column: record[column] for column in COLUMNS}
            for column, digits in ROUNDING.items():
                row[column] = round(row[column], digits)
            rows.append(row)
    if not rows:
        raise SystemExit(f"No run files found in {runs}")
    rows.sort(key=lambda r: (r["method"], r["model"], r["size"], r["seed"],
                             SOURCES.index(r["source"])))
    return rows


def plot(rows: list[dict]) -> None:
    """Attack recall of the full-size runs, next to the fine-tuned results."""
    with (RESULTS / "metrics.csv").open(newline="", encoding="utf-8") as file:
        finetuned = list(csv.DictReader(file))

    def curve(records, source, model):
        points = sorted((int(r["size"]), 100 * float(r["recall"])) for r in records
                        if (r["source"], r["model"]) == (source, model) and int(r["size"]) >= 1000)
        return [size for size, _ in points], [recall for _, recall in points]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, source in zip(axes, SOURCES[1:]):
        for name, color in zip(MODELS, ("C0", "C1", "C2", "C3")):
            ax.plot(*curve(finetuned, source, name), color=color, marker="o",
                    label=f"{name} fine-tuned")
            ax.plot(*curve(rows, source, name), color=color, marker="o", linestyle="--",
                    label=f"{name} frozen")
        ax.plot(*curve(rows, source, "tfidf"), color="black", marker="s", label="TF-IDF")
        sizes = sorted({r["size"] for r in rows if r["size"] >= 1000})
        ax.set(xscale="log", xlabel="Training examples", ylabel="Attack recall (%)",
               title=source.capitalize())
        ax.set_xticks(sizes, [f"{size // 1000}K" for size in sizes])
        ax.minorticks_off()
        ax.grid(alpha=0.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, fontsize=9)
    fig.suptitle("Thresholds chosen at ≤1% validation FPR")
    fig.savefig(RESULTS / "baselines.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", type=Path, help="the finetuning_study folder downloaded from Kaggle")
    rows = extract(parser.parse_args().study / "runs")
    with (RESULTS / "baselines.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)
    print(f"Wrote {len(rows)} rows to {RESULTS / 'baselines.csv'}")


if __name__ == "__main__":
    main()
