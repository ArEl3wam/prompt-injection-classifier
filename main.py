"""Run from the repository root. Use python main.py --help for commands."""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
import transformers

import data
from data import LOCAL, read_json, save_json
from evaluate import benchmark, export_results, plot_results, predict_scores, score_source
from models import DEVICE, MAX_LENGTH, MODELS, load_model
from train import train_model

SIZES = (5000, 20000, 50000, 235420)
OPTIONS = dict(seed=42, epochs=1, effective_batch=16, lr=2e-5, weight_decay=0.01,
               max_length=MAX_LENGTH, precision="float32")


def run_config(name, size, fingerprint):
    repo, revision = MODELS[name]
    return dict(model=name, size=size, **OPTIONS, split_sha256=fingerprint,
                checkpoint=repo, revision=revision, torch=str(torch.__version__),
                transformers=transformers.__version__,
                device=torch.cuda.get_device_name() if DEVICE.type == "cuda" else "cpu")


def smoke(name, train, valid, batch):
    torch.manual_seed(OPTIONS["seed"])
    with tempfile.TemporaryDirectory() as temp:
        model, tok = load_model(name)
        train_model(model, tok, train, name, batch, OPTIONS, Path(temp), smoke=True)
        before, _ = predict_scores(model, tok, valid, name, batch)
        model.save_pretrained(temp)
        tok.save_pretrained(temp)
        del model, tok
        model, tok = load_model(name, temp)
        after, _ = predict_scores(model, tok, valid, name, batch)
        np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-6, equal_nan=False)
    print(f"PASS {name}: fine-tuned, saved, reloaded and checked {len(valid)} scores.")


def run_one(name, size, train, valid, batch, fingerprint):
    folder = LOCAL / name / str(size)
    config = run_config(name, size, fingerprint)
    path = folder / "run.json"
    if path.exists() and read_json(path) != config:
        raise ValueError(f"Settings differ in {folder}. Preserve this study and use a new directory.")
    if (folder / "validation.json").exists():
        print(f"Already completed {name} {size}")
        return
    save_json(path, config)
    torch.manual_seed(OPTIONS["seed"])
    if (folder / "training.json").exists():
        model, tok = load_model(name, folder)
    else:
        model, tok = load_model(name)
        stats = train_model(model, tok, train, name, batch, OPTIONS, folder)
        stats["microbatch"] = batch
        if size == max(SIZES):
            stats.update(benchmark(model, tok, valid, name))
        model.save_pretrained(folder)
        tok.save_pretrained(folder)
        save_json(folder / "training.json", stats)
        (folder / "resume.pt").unlink(missing_ok=True)
    metrics = score_source(model, tok, valid, name, batch, folder, "validation")
    print(f"{name} {size} validation: recall={metrics['recall']:.3f} FPR={metrics['fpr']:.3f}")


def evaluate_all(split, fingerprint, batch):
    # Do this check before opening either test set.
    runs = [(name, size, LOCAL / name / str(size)) for size in SIZES for name in MODELS]
    for name, size, folder in runs:
        if not (folder / "validation.json").exists():
            raise ValueError(f"Missing validation for {name} {size}. Finish training first.")
        if read_json(folder / "run.json") != run_config(name, size, fingerprint):
            raise ValueError(f"Study settings changed for {name} {size}")

    for source, rows in data.test_sources(split):
        for name, size, folder in runs:
            if (folder / f"{source}.json").exists():
                continue
            threshold = read_json(folder / "validation.json")["threshold"]
            model, tok = load_model(name, folder)
            score_source(model, tok, rows, name, batch, folder, source, threshold)
            del model, tok
            export_results()
    plot_results(export_results())


def predict(name, size, text):
    folder = LOCAL / name / str(size)
    cutoff = read_json(folder / "validation.json")["threshold"]
    model, tok = load_model(name, folder)
    scores, truncated = predict_scores(model, tok, [{"text": text}], name, 1)
    label = "malicious" if scores[0] >= cutoff else "benign"
    print(f"{label}  score={scores[0]:.6f}  threshold={cutoff:.6f}  truncated={bool(truncated)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "smoke", "train", "evaluate", "predict", "report"])
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--size", type=int, choices=SIZES, default=5000)
    parser.add_argument("--batch", type=int, choices=[1, 2, 4, 8, 16], default=4)
    parser.add_argument("--text")
    args = parser.parse_args()
    if args.command == "predict":
        if args.model == "all" or not args.text:
            parser.error("predict needs a single --model and --text")
        return predict(args.model, args.size, args.text)
    if args.command == "report":
        rows = export_results()
        print(f"{len(rows)} aggregate rows")
        if len(rows) == len(SIZES) * len(MODELS) * 3:
            plot_results(rows)
        return

    split, fingerprint = data.prepare(OPTIONS["seed"])
    if args.command == "prepare":
        return
    if args.command == "evaluate":
        return evaluate_all(split, fingerprint, args.batch)

    checking = args.command == "smoke"
    train, valid = data.development(split, 64 if checking else args.size, checking)
    for name in (MODELS if args.model == "all" else [args.model]):
        if checking:
            smoke(name, train, valid, args.batch)
        else:
            run_one(name, args.size, train, valid, args.batch, fingerprint)
            export_results()


if __name__ == "__main__":
    main()
