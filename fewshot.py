import csv

import numpy as np
import torch

from data import LOCAL, RESULTS, Row, Split, few_shot_ids, read_json, save_json, training_rows
from evaluate import Metrics, score_source, write_csv
from models import MODELS, load_model
from train import TrainConfig, run_config, start_run, train_model

SHOTS = (1, 8, 32)  # Examples per class.
DRAWS = (0, 1, 2)   # Each draw picks different examples and a new classifier head.
SOURCES = ("primary", "external")
KEEP = ("n", "tp", "fp", "tn", "fn", "recall", "fpr", "accuracy_05", "precision_05",
        "f1_05", "macro_f1_05", "roc_auc", "average_precision")


def run_few_shot(name: str, shots: int, draw: int, split: Split, fingerprint: str,
                 tests: dict[str, list[Row]], batch: int) -> None:
    folder = LOCAL / "fewshot" / name / f"k{shots}_draw{draw}"
    config = TrainConfig(seed=draw, epochs=10, effective_batch=8, lr=3e-5, max_grad_norm=1.0)
    start_run(folder / "run.json", run_config(name, 2 * shots, fingerprint, config))
    if all((folder / f"{source}.json").exists() for source in SOURCES):
        return
    torch.manual_seed(draw)
    model, tok = load_model(name)
    rows = training_rows(few_shot_ids(split, shots, draw))
    save_json(folder / "training.json", train_model(model, tok, rows, name, batch, config, folder))
    for source in SOURCES:
        # No validation set exists here, so the threshold stays at 0.5.
        score_source(model, tok, tests[source], name, batch, folder, source, threshold=0.5)


def report_few_shot() -> list[Metrics]:
    rows: list[Metrics] = []
    for path in sorted((LOCAL / "fewshot").glob("*/*/run.json")):
        run = read_json(path)
        for source in SOURCES:
            if (path.parent / f"{source}.json").exists():
                scores = read_json(path.parent / f"{source}.json")
                rows.append(dict(model=run["model"], shots=run["size"] // 2, draw=run["seed"],
                                 source=source, **{key: scores[key] for key in KEEP}))
    if rows:
        write_csv(RESULTS / "fewshot.csv", rows)
        plot_few_shot(rows)
    return rows


def plot_few_shot(rows: list[Metrics]) -> None:
    """ROC-AUC against training size, followed by the full-data runs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    full: list[dict[str, str]] = []
    if (RESULTS / "metrics.csv").exists():
        with (RESULTS / "metrics.csv").open(encoding="utf-8") as file:
            full = list(csv.DictReader(file))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained", sharey=True)
    for ax, source in zip(axes, SOURCES):
        for name, marker in zip(MODELS, ("o", "s", "^", "D")):
            curve: dict[int, list[float]] = {}
            for r in rows:
                if (r["source"], r["model"]) == (source, name):
                    curve.setdefault(2 * r["shots"], []).append(r["roc_auc"])
            for f in full:
                if (f["source"], f["model"]) == (source, name):
                    curve[int(f["size"])] = [float(f["roc_auc"])]
            sizes = sorted(curve)
            mean = [np.mean(curve[s]) for s in sizes]
            std = [np.std(curve[s], ddof=1) if len(curve[s]) > 1 else 0 for s in sizes]
            ax.errorbar(sizes, mean, std, marker=marker, capsize=3, label=name)
        ax.axhline(0.5, color="gray", linestyle="--")  # Chance level.
        ax.set(xscale="log", xlabel="Training examples", ylabel="ROC-AUC", title=source.capitalize())
        ax.grid(alpha=0.2)
    axes[1].legend(fontsize=9)
    fig.savefig(RESULTS / "fewshot.png", dpi=160)
    plt.close(fig)
