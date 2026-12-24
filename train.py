"""Typed training settings and one shared fine-tuning loop for both studies."""
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter
from typing import Final, Literal, NotRequired, TypedDict

import numpy as np
import torch
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from data import BASELINE_SEED, LabeledRow
from models import DEVICE, MAX_LENGTH, MODELS, encode_batch, runtime_info

CHECKPOINT_EVERY: Final[int] = 250


@dataclass(frozen=True)
class TrainConfig:
    seed: int = BASELINE_SEED
    epochs: int = 1
    lr: float = 2e-5
    weight_decay: float = 0.01
    effective_batch: int = 16
    microbatch: int = 4
    max_length: int = MAX_LENGTH
    precision: Literal["float32"] = "float32"
    max_grad_norm: float | None = None
    shuffle_epochs: bool = False
    checkpoint_every: int | None = CHECKPOINT_EVERY

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError(f"lr must be finite and > 0, got {self.lr}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError(f"weight_decay must be finite and >= 0, got {self.weight_decay}")
        if self.effective_batch < 1:
            raise ValueError(f"effective_batch must be >= 1, got {self.effective_batch}")
        if self.microbatch < 1 or self.microbatch > self.effective_batch:
            raise ValueError(
                f"microbatch ({self.microbatch}) must be in [1, effective_batch={self.effective_batch}]"
            )
        if self.max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {self.max_length}")
        if self.precision != "float32":
            raise ValueError(f"Unsupported precision {self.precision!r}; only 'float32' is supported")
        if self.max_grad_norm is not None and (not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0):
            raise ValueError(f"max_grad_norm must be None or finite > 0, got {self.max_grad_norm}")
        if self.checkpoint_every is not None and self.checkpoint_every < 1:
            raise ValueError(f"checkpoint_every must be None or >= 1, got {self.checkpoint_every}")


class TrainingStats(TypedDict):
    train_seconds: float
    peak_mib: float | None
    microbatch: int
    median_ms: NotRequired[float]
    p95_ms: NotRequired[float]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _as_optional_float(value: object, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid float for {field}: {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"Non-finite float for {field}: {value!r}")
    return out


def _as_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Invalid int for {field}: {value!r}")
    return value


def _as_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Invalid bool for {field}: {value!r}")
    return value


def baseline_run_record(
    name: str,
    size: int,
    split_sha256: str,
    config: TrainConfig,
) -> dict[str, object]:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}")
    repo, revision = MODELS[name]
    cfg = asdict(config)
    record: dict[str, object] = {
        "model": name,
        "size": size,
        "seed": cfg["seed"],
        "epochs": cfg["epochs"],
        "effective_batch": cfg["effective_batch"],
        "lr": cfg["lr"],
        "weight_decay": cfg["weight_decay"],
        "max_length": cfg["max_length"],
        "precision": cfg["precision"],
        "split_sha256": split_sha256,
        "checkpoint": repo,
        "revision": revision,
        **runtime_info(),
    }
    if config.max_grad_norm is not None:
        record["max_grad_norm"] = config.max_grad_norm
    if config.shuffle_epochs:
        record["shuffle_epochs"] = config.shuffle_epochs
    return record


def normalize_baseline_signature(record: Mapping[str, object]) -> dict[str, object]:
    """Canonical training identity for a baseline run (ignoring machine-local device/runtime)."""
    return {
        "study": "baseline",
        "model": str(record["model"]),
        "size": _as_int(record["size"], "size"),
        "seed": _as_int(record["seed"], "seed"),
        "epochs": _as_int(record["epochs"], "epochs"),
        "effective_batch": _as_int(record["effective_batch"], "effective_batch"),
        "lr": _as_optional_float(record["lr"], "lr"),
        "weight_decay": _as_optional_float(record["weight_decay"], "weight_decay"),
        "max_length": _as_int(record["max_length"], "max_length"),
        "precision": str(record["precision"]),
        "max_grad_norm": _as_optional_float(record.get("max_grad_norm", None), "max_grad_norm"),
        "shuffle_epochs": _as_bool(record.get("shuffle_epochs", False), "shuffle_epochs"),
        "split_sha256": str(record["split_sha256"]),
        "checkpoint": str(record["checkpoint"]),
        "revision": str(record["revision"]),
    }


def normalize_fewshot_signature(record: Mapping[str, object]) -> dict[str, object]:
    """Canonical training identity for a few-shot run (ignoring machine-local device/runtime)."""
    shots = _as_int(record["shots_per_class"], "shots_per_class")
    train_size = _as_int(record.get("train_size", 2 * shots), "train_size")
    return {
        "study": "fewshot",
        "model": str(record["model"]),
        "shots_per_class": shots,
        "train_size": train_size,
        "seed": _as_int(record["seed"], "seed"),
        "epochs": _as_int(record["epochs"], "epochs"),
        "effective_batch": _as_int(record["effective_batch"], "effective_batch"),
        "lr": _as_optional_float(record["lr"], "lr"),
        "weight_decay": _as_optional_float(record["weight_decay"], "weight_decay"),
        "max_length": _as_int(record["max_length"], "max_length"),
        "precision": str(record["precision"]),
        "max_grad_norm": _as_optional_float(record.get("max_grad_norm", 1.0), "max_grad_norm"),
        "shuffle_epochs": _as_bool(record.get("shuffle_epochs", True), "shuffle_epochs"),
        "threshold": _as_optional_float(record.get("threshold", 0.5), "threshold"),
        "split_sha256": str(record["split_sha256"]),
        "checkpoint": str(record["checkpoint"]),
        "revision": str(record["revision"]),
    }


def signature_digest(signature: Mapping[str, object]) -> str:
    encoded = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_resume_state(
    state: Mapping[str, object],
    config: TrainConfig,
    n_rows: int,
    folder: Path,
    expected_signature: Mapping[str, object] | None,
) -> tuple[int, int, float]:
    required = {"model", "optimizer", "next_row", "seconds", "rng"}
    missing = sorted(required - set(state))
    if missing:
        raise ValueError(f"Resume checkpoint in {folder} is missing keys: {missing}")
    saved_sig = state.get("signature")
    if saved_sig is not None and expected_signature is not None:
        if not isinstance(saved_sig, dict) or saved_sig != dict(expected_signature):
            raise ValueError(f"Resume checkpoint settings differ in {folder}. Preserve this run and use a new directory.")
    saved_microbatch = state.get("microbatch")
    if saved_microbatch is not None and saved_microbatch != config.microbatch:
        raise ValueError(
            f"Resume checkpoint microbatch ({saved_microbatch}) differs from requested ({config.microbatch}) in {folder}."
        )
    opt_state = state["optimizer"]
    if not isinstance(opt_state, dict) or "param_groups" not in opt_state:
        raise ValueError(f"Malformed optimizer state in resume checkpoint {folder}")
    param_groups = opt_state["param_groups"]
    if not isinstance(param_groups, list) or not param_groups:
        raise ValueError(f"Empty optimizer param_groups in resume checkpoint {folder}")
    for group in param_groups:
        if not isinstance(group, dict):
            raise ValueError(f"Malformed optimizer param_group in resume checkpoint {folder}")
        if not math.isclose(float(group.get("lr", -1.0)), config.lr, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(f"Resume optimizer lr differs from config.lr ({config.lr}) in {folder}")
        if not math.isclose(float(group.get("weight_decay", -1.0)), config.weight_decay, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(f"Resume optimizer weight_decay differs from config.weight_decay ({config.weight_decay}) in {folder}")

    start_epoch = _as_int(state.get("epoch", 0), "epoch")
    start_row = _as_int(state["next_row"], "next_row")
    elapsed = _as_optional_float(state["seconds"], "seconds")
    if elapsed is None or elapsed < 0:
        raise ValueError(f"Invalid elapsed seconds in resume checkpoint {folder}")
    if not 0 <= start_epoch <= config.epochs:
        raise ValueError(f"Invalid resume epoch {start_epoch} for epochs={config.epochs} in {folder}")
    if not 0 <= start_row <= n_rows:
        raise ValueError(f"Invalid resume next_row {start_row} for dataset size {n_rows} in {folder}")
    if DEVICE.type == "cuda" and state.get("cuda_rng") is None:
        raise ValueError(f"Resume checkpoint in {folder} lacks CUDA RNG state for GPU resume")
    return start_epoch, start_row, elapsed


def _epoch_order(rows: Sequence[LabeledRow], config: TrainConfig, epoch: int) -> Sequence[LabeledRow]:
    if not config.shuffle_epochs:
        return rows
    indices = list(range(len(rows)))
    random.Random(config.seed * 1009 + epoch).shuffle(indices)
    return [rows[idx] for idx in indices]


def train_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    rows: Sequence[LabeledRow],
    name: str,
    config: TrainConfig,
    folder: Path | None = None,
    *,
    smoke: bool = False,
    expected_signature: Mapping[str, object] | None = None,
    show_progress: bool = True,
) -> TrainingStats:
    if not rows:
        raise ValueError("Training rows cannot be empty")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    step_size = config.effective_batch
    resume = folder / "resume.pt" if (folder is not None and not smoke and config.checkpoint_every is not None) else None
    start_epoch = 0
    start_row = 0
    elapsed = 0.0
    if resume is not None and resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ValueError(f"Malformed resume checkpoint {resume}")
        start_epoch, start_row, elapsed = _validate_resume_state(
            state, config, len(rows), resume.parent, expected_signature
        )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if DEVICE.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    begin = perf_counter()
    steps_per_epoch = math.ceil(len(rows) / step_size)

    for epoch in range(start_epoch, config.epochs):
        epoch_rows = _epoch_order(rows, config, epoch)
        row_start = start_row if epoch == start_epoch else 0
        desc = f"{name} train" if config.epochs == 1 else f"{name} ep {epoch + 1}/{config.epochs}"
        for i in tqdm(range(row_start, len(epoch_rows), step_size), desc=desc, disable=not show_progress):
            group = epoch_rows[i:i + step_size]
            optimizer.zero_grad(set_to_none=True)

            # Weight by row count so a partial last batch has the correct mean loss.
            for j in range(0, len(group), config.microbatch):
                part = group[j:j + config.microbatch]
                inputs = encode_batch(tokenizer, [r["text"] for r in part], name, max_length=config.max_length)
                labels = torch.tensor([r["label"] for r in part], dtype=torch.long, device=DEVICE)
                outputs = model(**inputs, labels=labels)
                logits: torch.Tensor = outputs.logits
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f"Non-finite logits at epoch {epoch}, row {i + j} for {name}")
                loss: torch.Tensor | None = outputs.loss
                if loss is None or not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}, row {i + j} for {name}")
                (loss * (len(part) / len(group))).backward()

            if config.max_grad_norm is not None:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite gradient norm at epoch {epoch}, row {i} for {name}")

            before: tuple[torch.Tensor, torch.Tensor] | None = None
            encoder_param: torch.Tensor | None = None
            head_param: torch.Tensor | None = None
            if smoke and epoch == 0 and i == 0:
                # Check one small tensor in the encoder and one in the task head.
                encoder_param = next(
                    p for p in model.base_model.parameters() if p.ndim == 1 and p.grad is not None
                )
                classifier = getattr(model, "classifier")
                head_param = list(classifier.parameters())[-1]
                before = (encoder_param.detach().clone(), head_param.detach().clone())

            optimizer.step()

            if before is not None and encoder_param is not None and head_param is not None:
                if torch.equal(before[0], encoder_param) or torch.equal(before[1], head_param):
                    raise RuntimeError("Smoke check failed: encoder or head did not update")

            if resume is not None and config.checkpoint_every is not None:
                global_step = epoch * steps_per_epoch + (i // step_size) + 1
                if global_step % config.checkpoint_every == 0:
                    next_row = i + len(group)
                    next_epoch = epoch
                    if config.epochs > 1 and next_row >= len(epoch_rows):
                        next_epoch = epoch + 1
                        next_row = 0
                    ckpt: dict[str, object] = {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "epoch": next_epoch,
                        "next_row": next_row,
                        "seconds": elapsed + perf_counter() - begin,
                        "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if DEVICE.type == "cuda" else None,
                        "microbatch": config.microbatch,
                    }
                    if expected_signature is not None:
                        ckpt["signature"] = dict(expected_signature)
                    temp = resume.with_name(f"{resume.name}.tmp")
                    torch.save(ckpt, temp)
                    temp.replace(resume)
                    del ckpt

    peak: float | None = None
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    train_seconds = round(elapsed + perf_counter() - begin, 2)

    bad_params = [param_name for param_name, param in model.named_parameters() if not torch.isfinite(param).all()]
    if bad_params:
        raise FloatingPointError(f"Non-finite weights after training {name}: {bad_params[:5]}")

    return TrainingStats(train_seconds=train_seconds, peak_mib=peak, microbatch=config.microbatch)
