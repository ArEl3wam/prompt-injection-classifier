"""Run from the repository root. Use python main.py --help for commands."""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

import data
from data import LOCAL, Row, Split, read_json, save_json
from evaluate import benchmark, export_results, plot_results, predict_scores, score_source
from fewshot import DRAWS, SHOTS, report_few_shot, run_few_shot
from models import MODELS, load_model
from train import TrainConfig, check_config, run_config, start_run, train_model

SIZES = (5000, 20000, 50000, 235420)  # The last one is the whole training pool.
FULL_DATA = TrainConfig()


def smoke(name: str, train: list[Row], valid: list[Row], batch: int) -> None:
    torch.manual_seed(FULL_DATA.seed)
    texts = [r["text"] for r in valid]
    with tempfile.TemporaryDirectory() as temp:
        model, tok = load_model(name)
        train_model(model, tok, train, name, batch, FULL_DATA, Path(temp))
        before, _ = predict_scores(model, tok, texts, name, batch)
        model.save_pretrained(temp)
        tok.save_pretrained(temp)
        model, tok = load_model(name, temp)
        after, _ = predict_scores(model, tok, texts, name, batch)
        np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-6, equal_nan=False)
    print(f"PASS {name}: fine-tuned, saved, reloaded and checked {len(valid)} scores.")


def run_one(name: str, size: int, train: list[Row], valid: list[Row], batch: int, fingerprint: str) -> None:
    folder = LOCAL / name / str(size)
    start_run(folder / "run.json", run_config(name, size, fingerprint, FULL_DATA))
    if (folder / "validation.json").exists():
        print(f"Already completed {name} {size}")
        return
    torch.manual_seed(FULL_DATA.seed)
    if (folder / "training.json").exists():
        model, tok = load_model(name, folder)
    else:
        model, tok = load_model(name)
        stats = train_model(model, tok, train, name, batch, FULL_DATA, folder)
        stats["microbatch"] = batch
        if size == max(SIZES):
            stats.update(benchmark(model, tok, valid, name))
        model.save_pretrained(folder)
        tok.save_pretrained(folder)
        save_json(folder / "training.json", stats)
        (folder / "resume.pt").unlink(missing_ok=True)
    metrics = score_source(model, tok, valid, name, batch, folder, "validation")
    print(f"{name} {size} validation: recall={metrics['recall']:.3f} FPR={metrics['fpr']:.3f}")


def evaluate_all(split: Split, fingerprint: str, batch: int) -> None:
    # Do this check before opening either test set.
    runs = [(name, size, LOCAL / name / str(size)) for size in SIZES for name in MODELS]
    for name, size, folder in runs:
        if not (folder / "validation.json").exists():
            raise ValueError(f"Missing validation for {name} {size}. Finish training first.")
        check_config(folder / "run.json", run_config(name, size, fingerprint, FULL_DATA))

    for source, rows in data.test_sources(split):
        for name, size, folder in runs:
            if (folder / f"{source}.json").exists():
                continue
            threshold = read_json(folder / "validation.json")["threshold"]
            model, tok = load_model(name, folder)
            score_source(model, tok, rows, name, batch, folder, source, threshold)
            export_results()
    plot_results(export_results())


def predict(name: str, size: int, text: str) -> None:
    folder = LOCAL / name / str(size)
    cutoff = read_json(folder / "validation.json")["threshold"]
    model, tok = load_model(name, folder)
    scores, truncated = predict_scores(model, tok, [text], name, 1)
    label = "malicious" if scores[0] >= cutoff else "benign"
    print(f"{label}  score={scores[0]:.6f}  threshold={cutoff:.6f}  truncated={bool(truncated)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "smoke", "train", "evaluate", "fewshot", "predict", "report"])
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--size", type=int, choices=SIZES, default=5000)
    parser.add_argument("--batch", type=int, choices=[1, 2, 4, 8, 16], default=4)
    parser.add_argument("--text")
    args = parser.parse_args()
    names = list(MODELS) if args.model == "all" else [args.model]
    if args.command == "predict":
        if args.model == "all" or not args.text:
            parser.error("predict needs a single --model and --text")
        return predict(args.model, args.size, args.text)
    if args.command == "report":
        rows = export_results()
        print(f"{len(rows)} full-data rows, {len(report_few_shot())} few-shot rows")
        if len(rows) == len(SIZES) * len(MODELS) * 3:
            plot_results(rows)
        return

    split, fingerprint = data.prepare(FULL_DATA.seed)
    if args.command == "evaluate":
        evaluate_all(split, fingerprint, args.batch)
    elif args.command == "fewshot":
        tests = dict(data.test_sources(split))
        for name in names:
            for shots in SHOTS:
                for draw in DRAWS:
                    run_few_shot(name, shots, draw, split, fingerprint, tests, args.batch)
                    report_few_shot()
    elif args.command in ("smoke", "train"):
        checking = args.command == "smoke"
        train = data.training_rows(data.subset_ids(split, 64 if checking else args.size))
        valid = data.training_rows(split["validation"][:32] if checking else split["validation"])
        for name in names:
            if checking:
                smoke(name, train, valid, args.batch)
            else:
                run_one(name, args.size, train, valid, args.batch, fingerprint)
                export_results()


if __name__ == "__main__":
    main()
