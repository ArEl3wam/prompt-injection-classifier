"""Few-shot supervised fine-tuning protocol, nested shot selection, and orchestration."""
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
import math
from pathlib import Path
import random
import traceback
from typing import Final, TypedDict

import torch

from data import (
    EVAL_SOURCES,
    LabeledRow,
    SplitData,
    fewshot_run_dir,
    read_json,
    save_json,
    source_metrics_path,
    source_scores_path,
    test_sources,
    training_rows,
)
from evaluate import check_cached_source, score_source
from models import MAX_LENGTH, MODELS, load_model, runtime_info
from train import (
    TrainConfig,
    normalize_fewshot_signature,
    seed_all,
    signature_digest,
    train_model,
)

FEWSHOT_SHOTS: Final[tuple[int, ...]] = (1, 8, 32)
FEWSHOT_SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
FEWSHOT_SOURCES: Final[tuple[str, ...]] = EVAL_SOURCES
FEWSHOT_THRESHOLD: Final[float] = 0.5
FEWSHOT_EPOCHS: Final[int] = 10
FEWSHOT_LR: Final[float] = 3e-5
FEWSHOT_WEIGHT_DECAY: Final[float] = 0.01
FEWSHOT_EFFECTIVE_BATCH: Final[int] = 8
FEWSHOT_MAX_GRAD_NORM: Final[float] = 1.0


class ShotSelection(TypedDict):
    split_sha256: str
    seed: int
    shots_per_class: int
    benign_ids: list[int]
    attack_ids: list[int]
    train_ids: list[int]


class FewShotFailure(TypedDict):
    model: str
    shots_per_class: int
    seed: int
    stage: str
    error_type: str
    error: str


def fewshot_train_config(seed: int, microbatch: int = 4) -> TrainConfig:
    return TrainConfig(
        seed=seed,
        epochs=FEWSHOT_EPOCHS,
        lr=FEWSHOT_LR,
        weight_decay=FEWSHOT_WEIGHT_DECAY,
        effective_batch=FEWSHOT_EFFECTIVE_BATCH,
        microbatch=microbatch,
        max_length=MAX_LENGTH,
        precision="float32",
        max_grad_norm=FEWSHOT_MAX_GRAD_NORM,
        shuffle_epochs=True,
        checkpoint_every=None,
    )


def select_shot_ids(
    split: SplitData,
    split_sha256: str,
    shots_per_class: int,
    seed: int,
) -> ShotSelection:
    """Build deterministic nested balanced shot prefixes shared across architectures."""
    if shots_per_class < 1:
        raise ValueError(f"shots_per_class must be >= 1, got {shots_per_class}")
    benign_pool = list(split["groups"][0])
    attack_pool = list(split["groups"][1])
    validation_ids = set(split["validation"])

    benign_set = set(benign_pool)
    attack_set = set(attack_pool)
    if len(benign_set) != len(benign_pool) or len(attack_set) != len(attack_pool):
        raise ValueError("Training split groups contain duplicate IDs")
    if benign_set & attack_set:
        raise ValueError("Training split groups overlap between classes")
    if (benign_set | attack_set) & validation_ids:
        raise ValueError("Training split groups overlap with validation IDs")
    if shots_per_class > len(benign_pool) or shots_per_class > len(attack_pool):
        raise ValueError(
            f"Requested {shots_per_class} shots per class; "
            f"available benign={len(benign_pool)}, attack={len(attack_pool)}"
        )

    # One deterministic ordering per class and seed gives nested prefixes (1 < 8 < 32).
    benign_order = list(benign_pool)
    attack_order = list(attack_pool)
    random.Random(seed * 2).shuffle(benign_order)
    random.Random(seed * 2 + 1).shuffle(attack_order)

    benign_ids = benign_order[:shots_per_class]
    attack_ids = attack_order[:shots_per_class]
    train_ids = benign_ids + attack_ids
    random.Random(seed * 1000003 + shots_per_class).shuffle(train_ids)

    if len(set(train_ids)) != 2 * shots_per_class:
        raise ValueError("Selected shot IDs are not unique")

    return ShotSelection(
        split_sha256=split_sha256,
        seed=seed,
        shots_per_class=shots_per_class,
        benign_ids=benign_ids,
        attack_ids=attack_ids,
        train_ids=train_ids,
    )


def fewshot_run_record(
    model: str,
    shots_per_class: int,
    seed: int,
    split_sha256: str,
    config: TrainConfig,
) -> dict[str, object]:
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}")
    repo, revision = MODELS[model]
    cfg = asdict(config)
    return {
        "study": "fewshot",
        "model": model,
        "shots_per_class": shots_per_class,
        "train_size": 2 * shots_per_class,
        "seed": seed,
        "epochs": cfg["epochs"],
        "effective_batch": cfg["effective_batch"],
        "lr": cfg["lr"],
        "weight_decay": cfg["weight_decay"],
        "max_length": cfg["max_length"],
        "precision": cfg["precision"],
        "max_grad_norm": cfg["max_grad_norm"],
        "shuffle_epochs": cfg["shuffle_epochs"],
        "threshold": FEWSHOT_THRESHOLD,
        "split_sha256": split_sha256,
        "checkpoint": repo,
        "revision": revision,
        **runtime_info(),
    }


def _check_existing_signature(folder: Path, expected_signature: Mapping[str, object]) -> bool:
    run_path = folder / "run.json"
    if not run_path.exists():
        return False
    saved_sig = normalize_fewshot_signature(read_json(run_path))
    if saved_sig != dict(expected_signature):
        raise ValueError(f"Few-shot settings differ in {folder}. Preserve this study and use a new directory.")
    return True


def is_fewshot_complete(
    folder: Path,
    expected_signature: Mapping[str, object],
    expected_shots: ShotSelection,
    eval_sources: Mapping[str, Sequence[LabeledRow]],
) -> bool:
    """A run is complete only when config, shots, training, status, and both sources are valid."""
    if not _check_existing_signature(folder, expected_signature):
        return False
    status_path = folder / "status.json"
    shots_path = folder / "shots.json"
    training_path = folder / "training.json"
    if not (status_path.exists() and shots_path.exists() and training_path.exists()):
        return False

    status = read_json(status_path)
    run_id = signature_digest(expected_signature)
    if status.get("status") != "complete" or status.get("run_id") != run_id:
        return False
    if read_json(shots_path) != dict(expected_shots):
        raise ValueError(f"Saved shot IDs differ in {folder}. Preserve this study and use a new directory.")

    training = read_json(training_path)
    train_seconds = training.get("train_seconds")
    if isinstance(train_seconds, bool) or not isinstance(train_seconds, (int, float)):
        return False
    if not math.isfinite(float(train_seconds)) or float(train_seconds) < 0:
        return False

    split_sha = str(expected_signature["split_sha256"])
    for source in FEWSHOT_SOURCES:
        cached = check_cached_source(
            folder,
            source,
            eval_sources[source],
            FEWSHOT_THRESHOLD,
            expected_run_id=run_id,
            split_sha256=split_sha,
        )
        if cached is None:
            return False
    return True


def _clear_incomplete_outputs(folder: Path) -> None:
    if not folder.exists():
        return
    for name in ("status.json", "training.json"):
        (folder / name).unlink(missing_ok=True)
    for source in FEWSHOT_SOURCES:
        source_metrics_path(folder, source).unlink(missing_ok=True)
        source_scores_path(folder, source).unlink(missing_ok=True)


def run_fewshot_one(
    model_name: str,
    shots_per_class: int,
    seed: int,
    split: SplitData,
    split_sha256: str,
    eval_sources: Mapping[str, Sequence[LabeledRow]],
    microbatch: int = 4,
    *,
    local_dir: Path | None = None,
    train_loader: Callable[[Sequence[int]], list[LabeledRow]] | None = None,
) -> tuple[bool, FewShotFailure | None]:
    folder = fewshot_run_dir(model_name, shots_per_class, seed, local_dir)
    config = fewshot_train_config(seed, microbatch)
    record = fewshot_run_record(model_name, shots_per_class, seed, split_sha256, config)
    signature = normalize_fewshot_signature(record)
    run_id = signature_digest(signature)
    selection = select_shot_ids(split, split_sha256, shots_per_class, seed)

    if is_fewshot_complete(folder, signature, selection, eval_sources):
        print(f"Already completed fewshot {model_name} k={shots_per_class} seed={seed}")
        return True, None

    # Restart incomplete or failed tiny few-shot runs cleanly from their seed.
    _clear_incomplete_outputs(folder)
    save_json(folder / "run.json", record)
    save_json(folder / "shots.json", selection)

    stage = "init"
    model = None
    tokenizer = None
    try:
        stage = "load"
        seed_all(seed)
        model, tokenizer = load_model(model_name)

        stage = "select_rows"
        loader = train_loader if train_loader is not None else (lambda ids: training_rows(ids, local_dir))
        rows = loader(selection["train_ids"])
        benign_set = set(selection["benign_ids"])
        attack_set = set(selection["attack_ids"])
        if len(rows) != 2 * shots_per_class:
            raise ValueError(f"Expected {2 * shots_per_class} training rows, loaded {len(rows)}")
        for row in rows:
            expected_label = 0 if row["id"] in benign_set else (1 if row["id"] in attack_set else -1)
            if row["label"] != expected_label:
                raise ValueError(
                    f"Label mismatch for shot ID {row['id']}: found {row['label']}, expected {expected_label}"
                )

        stage = "train"
        stats = train_model(
            model,
            tokenizer,
            rows,
            model_name,
            config,
            folder=None,
            smoke=False,
            expected_signature=signature,
            show_progress=False,
        )
        save_json(folder / "training.json", stats)

        summary_parts: list[str] = []
        for source in FEWSHOT_SOURCES:
            stage = f"eval:{source}"
            metrics = score_source(
                model,
                tokenizer,
                eval_sources[source],
                model_name,
                microbatch,
                folder,
                source,
                FEWSHOT_THRESHOLD,
                max_length=config.max_length,
                run_id=run_id,
                split_sha256=split_sha256,
                show_progress=False,
            )
            summary_parts.append(f"{source} f1={metrics['f1_05']:.3f} auc={metrics['roc_auc']:.3f}")

        save_json(
            folder / "status.json",
            {
                "status": "complete",
                "sources": list(FEWSHOT_SOURCES),
                "run_id": run_id,
                "runtime": runtime_info(),
            },
        )
        print(
            f"fewshot {model_name} k={shots_per_class} seed={seed}: "
            f"{', '.join(summary_parts)} (train={stats['train_seconds']:.2f}s)"
        )
        return True, None
    except Exception as exc:
        tb = traceback.format_exc()
        save_json(
            folder / "status.json",
            {
                "status": "failed",
                "stage": stage,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": tb,
                "run_id": run_id,
                "runtime": runtime_info(),
            },
        )
        print(f"FAILED fewshot {model_name} k={shots_per_class} seed={seed} at stage={stage}: {exc}")
        print(tb.rstrip())
        return False, FewShotFailure(
            model=model_name,
            shots_per_class=shots_per_class,
            seed=seed,
            stage=stage,
            error_type=type(exc).__name__,
            error=str(exc),
        )
    finally:
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_fewshot_sweep(
    split: SplitData,
    split_sha256: str,
    *,
    models: Sequence[str] | None = None,
    shots: Sequence[int] | None = None,
    seeds: Sequence[int] | None = None,
    microbatch: int = 4,
    local_dir: Path | None = None,
    eval_sources: Mapping[str, Sequence[LabeledRow]] | None = None,
    train_loader: Callable[[Sequence[int]], list[LabeledRow]] | None = None,
) -> list[FewShotFailure]:
    model_list = list(MODELS) if models is None else list(models)
    shot_list = list(FEWSHOT_SHOTS) if shots is None else list(shots)
    seed_list = list(FEWSHOT_SEEDS) if seeds is None else list(seeds)

    for model_name in model_list:
        if model_name not in MODELS:
            raise ValueError(f"Unknown model {model_name!r}")
    for k in shot_list:
        if k not in FEWSHOT_SHOTS:
            raise ValueError(f"Unsupported shots_per_class {k}; expected one of {FEWSHOT_SHOTS}")
    for seed in seed_list:
        if seed not in FEWSHOT_SEEDS:
            raise ValueError(f"Unsupported seed {seed}; expected one of {FEWSHOT_SEEDS}")
    if not 1 <= microbatch <= FEWSHOT_EFFECTIVE_BATCH:
        raise ValueError(
            f"Few-shot microbatch ({microbatch}) must be in [1, {FEWSHOT_EFFECTIVE_BATCH}]"
        )

    sources_map: dict[str, Sequence[LabeledRow]]
    if eval_sources is not None:
        sources_map = dict(eval_sources)
    else:
        sources_map = {source: rows for source, rows in test_sources(split, local_dir)}

    for source in FEWSHOT_SOURCES:
        if source not in sources_map:
            raise ValueError(f"Missing required evaluation source {source!r}")

    failures: list[FewShotFailure] = []
    total = len(model_list) * len(shot_list) * len(seed_list)
    completed = 0
    for model_name in model_list:
        for k in shot_list:
            for seed in seed_list:
                ok, failure = run_fewshot_one(
                    model_name,
                    k,
                    seed,
                    split,
                    split_sha256,
                    sources_map,
                    microbatch=microbatch,
                    local_dir=local_dir,
                    train_loader=train_loader,
                )
                if ok:
                    completed += 1
                elif failure is not None:
                    failures.append(failure)

    print(f"Few-shot sweep finished: {completed}/{total} completed, {len(failures)} failed.")
    if failures:
        print("Failed few-shot combinations:")
        for item in failures:
            print(
                f"  - model={item['model']} k={item['shots_per_class']} seed={item['seed']} "
                f"stage={item['stage']} ({item['error_type']}: {item['error']})"
            )
    return failures
