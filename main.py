"""Run from the repository root. Use python main.py --help for commands."""
import argparse
from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

import data
from data import (
    BASELINE_SEED,
    BASELINE_SIZES,
    LabeledRow,
    SplitData,
    baseline_run_dir,
    read_json,
    read_split,
    save_json,
    source_metrics_path,
    splits_path,
)
from evaluate import benchmark, check_cached_source, predict_scores, score_source
from fewshot import (
    FEWSHOT_EFFECTIVE_BATCH,
    FEWSHOT_SEEDS,
    FEWSHOT_SHOTS,
    run_fewshot_sweep,
)
from models import MAX_LENGTH, MODELS, load_model, runtime_info
from report import ReportValidationError, publish_baseline_report, publish_fewshot_report
from train import (
    TrainConfig,
    baseline_run_record,
    normalize_baseline_signature,
    signature_digest,
    train_model,
)

SIZES = BASELINE_SIZES
BATCH_CHOICES: tuple[int, ...] = (1, 2, 4, 8, 16)


def _record_eval_runtime_if_changed(folder: Path, saved_run: Mapping[str, object]) -> None:
    current = runtime_info()
    if (
        saved_run.get("device") != current["device"]
        or saved_run.get("torch") != current["torch"]
        or saved_run.get("transformers") != current["transformers"]
    ):
        save_json(folder / "eval_runtime.json", current)


def smoke(
    name: str,
    train_rows: Sequence[LabeledRow],
    valid_rows: Sequence[LabeledRow],
    batch: int,
) -> None:
    config = TrainConfig(microbatch=batch, checkpoint_every=None)
    torch.manual_seed(config.seed)
    valid_texts = [row["text"] for row in valid_rows]
    with tempfile.TemporaryDirectory() as temp:
        temp_path = Path(temp)
        model, tok = load_model(name)
        train_model(model, tok, train_rows, name, config, temp_path, smoke=True)
        before, _ = predict_scores(model, tok, valid_texts, name, batch, max_length=config.max_length)
        model.save_pretrained(temp_path)
        tok.save_pretrained(temp_path)
        del model, tok
        model, tok = load_model(name, temp_path)
        after, _ = predict_scores(model, tok, valid_texts, name, batch, max_length=config.max_length)
        np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-6, equal_nan=False)
    print(f"PASS {name}: fine-tuned, saved, reloaded and checked {len(valid_rows)} scores.")


def run_one(
    name: str,
    size: int,
    train_rows: Sequence[LabeledRow],
    valid_rows: Sequence[LabeledRow],
    batch: int,
    fingerprint: str,
    *,
    local_dir: Path | None = None,
) -> None:
    folder = baseline_run_dir(name, size, local_dir)
    config = TrainConfig(microbatch=batch)
    record = baseline_run_record(name, size, fingerprint, config)
    expected_sig = normalize_baseline_signature(record)
    run_id = signature_digest(expected_sig)
    run_path = folder / "run.json"

    saved_run: dict[str, object] | None = None
    if run_path.exists():
        saved_run = read_json(run_path)
        if normalize_baseline_signature(saved_run) != expected_sig:
            raise ValueError(f"Settings differ in {folder}. Preserve this study and use a new directory.")

    if source_metrics_path(folder, "validation").exists():
        check_cached_source(
            folder,
            "validation",
            valid_rows,
            None,
            expected_run_id=run_id,
            split_sha256=fingerprint,
        )
        print(f"Already completed {name} {size}")
        return

    if saved_run is None:
        save_json(run_path, record)

    torch.manual_seed(config.seed)
    if (folder / "training.json").exists():
        if saved_run is not None:
            _record_eval_runtime_if_changed(folder, saved_run)
        model, tok = load_model(name, folder)
    else:
        model, tok = load_model(name)
        stats = train_model(
            model,
            tok,
            train_rows,
            name,
            config,
            folder,
            expected_signature=expected_sig,
        )
        if size == max(BASELINE_SIZES):
            stats.update(
                benchmark(model, tok, [row["text"] for row in valid_rows], name, max_length=config.max_length)
            )
        model.save_pretrained(folder)
        tok.save_pretrained(folder)
        save_json(folder / "training.json", stats)
        (folder / "resume.pt").unlink(missing_ok=True)

    metrics = score_source(
        model,
        tok,
        valid_rows,
        name,
        batch,
        folder,
        "validation",
        max_length=config.max_length,
        run_id=run_id,
        split_sha256=fingerprint,
    )
    print(f"{name} {size} validation: recall={metrics['recall']:.3f} FPR={metrics['fpr']:.3f}")


def evaluate_all(
    split: SplitData,
    fingerprint: str,
    batch: int,
    *,
    local_dir: Path | None = None,
) -> None:
    # Check all 16 baseline configurations before opening either test set.
    config = TrainConfig(microbatch=batch)
    runs: list[tuple[str, int, Path, dict[str, object], str, float]] = []
    for size in BASELINE_SIZES:
        for name in MODELS:
            folder = baseline_run_dir(name, size, local_dir)
            val_path = source_metrics_path(folder, "validation")
            run_path = folder / "run.json"
            train_path = folder / "training.json"
            if not val_path.exists():
                raise ValueError(f"Missing validation for {name} {size}. Finish training first.")
            if not run_path.exists() or not train_path.exists():
                raise ValueError(f"Missing run.json or training.json for {name} {size}.")
            saved_run = read_json(run_path)
            expected_sig = normalize_baseline_signature(baseline_run_record(name, size, fingerprint, config))
            if normalize_baseline_signature(saved_run) != expected_sig:
                raise ValueError(f"Study settings changed for {name} {size}")
            threshold_raw = read_json(val_path).get("threshold")
            if isinstance(threshold_raw, bool) or not isinstance(threshold_raw, (int, float)):
                raise ValueError(f"Invalid validation threshold for {name} {size}")
            threshold = float(threshold_raw)
            if not math.isfinite(threshold):
                raise ValueError(f"Non-finite validation threshold for {name} {size}")
            runs.append((name, size, folder, saved_run, signature_digest(expected_sig), threshold))

    for source, rows in data.test_sources(split, local_dir):
        for name, _size, folder, saved_run, run_id, threshold in runs:
            cached = check_cached_source(
                folder,
                source,
                rows,
                threshold,
                expected_run_id=run_id,
                split_sha256=fingerprint,
            )
            if cached is not None:
                continue
            _record_eval_runtime_if_changed(folder, saved_run)
            model, tok = load_model(name, folder)
            score_source(
                model,
                tok,
                rows,
                name,
                batch,
                folder,
                source,
                threshold,
                max_length=MAX_LENGTH,
                run_id=run_id,
                split_sha256=fingerprint,
            )
            del model, tok

    print("Baseline evaluation complete. Run 'python main.py report' to validate and publish results.")


def predict(
    name: str,
    size: int,
    text: str,
    *,
    local_dir: Path | None = None,
) -> None:
    folder = baseline_run_dir(name, size, local_dir)
    run_path = folder / "run.json"
    val_path = source_metrics_path(folder, "validation")
    if not run_path.exists() or not val_path.exists():
        raise ValueError(f"Trained run not found in {folder} (missing run.json or validation.json)")

    saved_run = read_json(run_path)
    saved_sig = normalize_baseline_signature(saved_run)
    split_sha = str(saved_sig["split_sha256"])
    if splits_path(local_dir).exists():
        _, local_sha = read_split(local_dir)
        if split_sha != local_sha:
            raise ValueError(f"Saved model split_sha256 ({split_sha}) differs from local splits.json ({local_sha})")
    expected_sig = normalize_baseline_signature(baseline_run_record(name, size, split_sha, TrainConfig()))
    if saved_sig != expected_sig:
        raise ValueError(f"Incompatible baseline run settings in {folder}")

    cutoff_raw = read_json(val_path).get("threshold")
    if isinstance(cutoff_raw, bool) or not isinstance(cutoff_raw, (int, float)) or not math.isfinite(float(cutoff_raw)):
        raise ValueError(f"Invalid calibrated threshold in {val_path}")
    cutoff = float(cutoff_raw)

    model, tok = load_model(name, folder)
    scores, truncated = predict_scores(model, tok, [text], name, 1)
    label = "malicious" if scores[0] >= cutoff else "benign"
    print(f"{label}  score={scores[0]:.6f}  threshold={cutoff:.6f}  truncated={bool(truncated)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["prepare", "smoke", "train", "evaluate", "predict", "report", "fewshot"],
    )
    parser.add_argument("--model", choices=["all", *MODELS], default=None)
    parser.add_argument("--size", type=int, choices=BASELINE_SIZES, default=None)
    parser.add_argument("--batch", type=int, choices=BATCH_CHOICES, default=None)
    parser.add_argument("--text", default=None)
    parser.add_argument("--shots", type=int, choices=FEWSHOT_SHOTS, default=None)
    parser.add_argument("--seed", type=int, choices=FEWSHOT_SEEDS, default=None)
    parser.add_argument("--study", choices=["baseline", "fewshot"], default=None)
    return parser


def _reject_flags(parser: argparse.ArgumentParser, command: str, flags: Mapping[str, object]) -> None:
    bad = [flag for flag, val in flags.items() if val is not None]
    if bad:
        joined = ", ".join(bad)
        parser.error(f"command '{command}' does not accept {joined}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd: str = args.command

    if cmd == "prepare":
        _reject_flags(
            parser,
            cmd,
            {
                "--model": args.model,
                "--size": args.size,
                "--batch": args.batch,
                "--text": args.text,
                "--shots": args.shots,
                "--seed": args.seed,
                "--study": args.study,
            },
        )
    elif cmd == "smoke":
        _reject_flags(
            parser,
            cmd,
            {"--size": args.size, "--text": args.text, "--shots": args.shots, "--seed": args.seed, "--study": args.study},
        )
        args.model = "all" if args.model is None else args.model
        args.batch = 4 if args.batch is None else args.batch
    elif cmd == "train":
        _reject_flags(
            parser,
            cmd,
            {"--text": args.text, "--shots": args.shots, "--seed": args.seed, "--study": args.study},
        )
        args.model = "all" if args.model is None else args.model
        args.size = 5000 if args.size is None else args.size
        args.batch = 4 if args.batch is None else args.batch
    elif cmd == "evaluate":
        _reject_flags(
            parser,
            cmd,
            {
                "--model": args.model,
                "--size": args.size,
                "--text": args.text,
                "--shots": args.shots,
                "--seed": args.seed,
                "--study": args.study,
            },
        )
        args.batch = 4 if args.batch is None else args.batch
    elif cmd == "predict":
        _reject_flags(
            parser,
            cmd,
            {"--batch": args.batch, "--shots": args.shots, "--seed": args.seed, "--study": args.study},
        )
        if args.model is None or args.model == "all" or not args.text or not str(args.text).strip():
            parser.error("predict requires a single --model (not 'all') and non-empty --text")
        args.size = 5000 if args.size is None else args.size
    elif cmd == "report":
        _reject_flags(
            parser,
            cmd,
            {
                "--model": args.model,
                "--size": args.size,
                "--batch": args.batch,
                "--text": args.text,
                "--shots": args.shots,
                "--seed": args.seed,
            },
        )
        args.study = "baseline" if args.study is None else args.study
    elif cmd == "fewshot":
        _reject_flags(
            parser,
            cmd,
            {"--size": args.size, "--text": args.text, "--study": args.study},
        )
        args.model = "all" if args.model is None else args.model
        args.batch = 4 if args.batch is None else args.batch
        if args.batch > FEWSHOT_EFFECTIVE_BATCH:
            parser.error(f"fewshot --batch must be <= {FEWSHOT_EFFECTIVE_BATCH} (effective batch is {FEWSHOT_EFFECTIVE_BATCH})")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "predict":
        predict(args.model, args.size, args.text)
        return
    if args.command == "report":
        try:
            if args.study == "baseline":
                publish_baseline_report()
            else:
                publish_fewshot_report()
        except ReportValidationError as exc:
            print(exc, file=sys.stderr)
            raise SystemExit(1) from exc
        return

    split, fingerprint = data.prepare(BASELINE_SEED)
    if args.command == "prepare":
        return
    if args.command == "evaluate":
        evaluate_all(split, fingerprint, args.batch)
        return
    if args.command == "fewshot":
        models_req = list(MODELS) if args.model == "all" else [args.model]
        shots_req = list(FEWSHOT_SHOTS) if args.shots is None else [args.shots]
        seeds_req = list(FEWSHOT_SEEDS) if args.seed is None else [args.seed]
        failures = run_fewshot_sweep(
            split,
            fingerprint,
            models=models_req,
            shots=shots_req,
            seeds=seeds_req,
            microbatch=args.batch,
        )
        if failures:
            raise SystemExit(1)
        return

    checking = args.command == "smoke"
    train_rows, valid_rows = data.development(split, 64 if checking else args.size, checking)
    for name in (MODELS if args.model == "all" else [args.model]):
        if checking:
            smoke(name, train_rows, valid_rows, args.batch)
        else:
            run_one(name, args.size, train_rows, valid_rows, args.batch, fingerprint)


if __name__ == "__main__":
    main()
