"""Validation selects the threshold. Other sources reuse it unchanged."""
import csv
from time import perf_counter

import numpy as np
import torch
from sklearn import metrics
from tqdm import tqdm

from data import LOCAL, RESULTS, read_json, save_json
from models import MODELS, encode_batch


@torch.inference_mode()
def predict_scores(model, tokenizer, rows, name, batch_size):
    model.eval()
    scores, truncated = [], 0
    for i in tqdm(range(0, len(rows), batch_size), desc=f"{name} score", disable=len(rows) < 100):
        texts = [r["text"] for r in rows[i:i + batch_size]]
        batch = encode_batch(tokenizer, texts, name)
        truncated += sum(bool(e.overflowing) for e in batch.encodings)
        logits = model(**batch).logits
        if logits.shape != (len(texts), 2):
            raise ValueError(f"Unexpected output shape {logits.shape}")
        scores.extend(logits.float().softmax(dim=1)[:, 1].cpu().tolist())
    return np.array(scores), truncated


def choose_threshold(labels, scores, limit=0.01):
    if set(labels) != {0, 1}:
        raise ValueError("Calibration needs both binary classes")
    # ROC thresholds descend and keep ties together. First best recall wins.
    fpr, recall, cutoffs = metrics.roc_curve(labels, scores, drop_intermediate=False)
    best = np.argmax(np.where(fpr <= limit, recall, -1))
    # A cutoff just above 1 represents "always predict benign".
    return float(cutoffs[best]) if best else float(np.nextafter(1.0, 2.0))


def compute_metrics(labels, scores, threshold):
    if set(labels) != {0, 1}:
        raise ValueError("Evaluation needs both binary classes")
    scores = np.asarray(scores, dtype=float)
    tn, fp, fn, tp = metrics.confusion_matrix(labels, scores >= threshold).ravel().tolist()
    default = scores >= 0.5
    return dict(n=len(labels), threshold=threshold, tp=tp, fp=fp, tn=tn, fn=fn,
                recall=tp / (tp + fn), fpr=fp / (fp + tn),
                accuracy_05=metrics.accuracy_score(labels, default),
                precision_05=metrics.precision_score(labels, default, zero_division=0),
                recall_05=metrics.recall_score(labels, default),
                f1_05=metrics.f1_score(labels, default),
                macro_f1_05=metrics.f1_score(labels, default, average="macro"),
                roc_auc=metrics.roc_auc_score(labels, scores),
                average_precision=metrics.average_precision_score(labels, scores))


def score_source(model, tokenizer, rows, name, batch, folder, source, threshold=None):
    path = folder / f"{source}.json"
    if path.exists():
        return read_json(path)
    scores, truncated = predict_scores(model, tokenizer, rows, name, batch)
    labels = [r["label"] for r in rows]
    if source == "validation":
        threshold = choose_threshold(labels, scores)
    elif threshold is None:
        raise ValueError("Supply the frozen validation threshold")
    result = compute_metrics(labels, scores, threshold)
    result["truncated"] = truncated
    np.savez(folder / f"{source}.npz", ids=[r["id"] for r in rows], labels=labels, scores=scores)
    save_json(path, result)
    return result


@torch.inference_mode()
def benchmark(model, tokenizer, rows, name):
    model.eval()
    times = []
    for row in rows[:220]:
        start = perf_counter()
        inputs = encode_batch(tokenizer, [row["text"]], name)
        model(**inputs).logits.softmax(dim=1)[0, 1].item()  # Wait for the GPU result.
        times.append((perf_counter() - start) * 1000)
    median, p95 = np.percentile(times[20:], [50, 95])
    return dict(median_ms=round(median, 3), p95_ms=round(p95, 3))


def export_results():
    """Only aggregate statistics go in the Git-visible results directory."""
    rows = []
    for config in sorted(LOCAL.glob("*/*/run.json")):
        folder = config.parent
        if not (folder / "validation.json").exists():
            continue
        run = {**read_json(config), **read_json(folder / "training.json")}
        for source in ("validation", "primary", "external"):
            path = folder / f"{source}.json"
            if path.exists():
                rows.append({**run, "source": source, **read_json(path)})
    if not rows:
        return []
    RESULTS.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (RESULTS / "metrics.tmp").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "metrics.tmp").replace(RESULTS / "metrics.csv")
    return rows


def plot_results(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS.mkdir(parents=True, exist_ok=True)
    for source in ("primary", "external"):
        fig, (curve, cost) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
        for name, marker in zip(MODELS, ("o", "s", "^", "D")):
            group = sorted((r for r in rows if r["source"] == source and r["model"] == name),
                           key=lambda r: r["size"])
            if not group:
                continue
            x = [r["size"] for r in group]
            curve.plot(x, [100 * r["recall"] for r in group], marker=marker, label=name)
            curve.set_xscale("log")
            curve.set_xticks(x)
            curve.set_xticklabels([f"{v // 1000}K" if v >= 1000 else str(v) for v in x])
            curve.xaxis.set_minor_formatter(plt.NullFormatter())
            last = group[-1]
            cost.scatter(last["p95_ms"], 100 * last["recall"], s=65, marker=marker, label=name)
        curve.set(xlabel="Training examples", title="Learning curve")
        cost.set(xlabel="p95 latency per prompt (ms)", title="Largest training set")
        for ax in (curve, cost):
            ax.set_ylabel("Attack recall (%)")
            ax.grid(alpha=0.2)
        curve.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9)
        cost.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9)
        fig.suptitle(f"{source.capitalize()} test set | Thresholds chosen at ≤1% validation FPR")
        fig.savefig(RESULTS / f"{source}.png", dpi=160)
        plt.close(fig)
