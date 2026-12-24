import random
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
import transformers
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from data import Row, read_json, save_json
from models import DEVICE, MAX_LENGTH, MODELS, encode_batch

MACHINE = ("torch", "transformers", "device")


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    epochs: int = 1
    effective_batch: int = 16
    lr: float = 2e-5
    weight_decay: float = 0.01
    max_length: int = MAX_LENGTH
    precision: str = "float32"
    max_grad_norm: float | None = None


def run_config(name: str, size: int, fingerprint: str, config: TrainConfig) -> dict[str, Any]:
    repo, revision = MODELS[name]
    settings = {key: value for key, value in asdict(config).items() if value is not None}
    return dict(model=name, size=size, **settings, split_sha256=fingerprint,
                checkpoint=repo, revision=revision, torch=str(torch.__version__),
                transformers=transformers.__version__,
                device=torch.cuda.get_device_name() if DEVICE.type == "cuda" else "cpu")


def check_config(path: Path, config: dict[str, Any]) -> None:
    """The first run saves its settings. Later runs must match them, but the machine may change."""
    if not path.exists():
        save_json(path, config)
    if {**read_json(path), **{key: config[key] for key in MACHINE}} != config:
        raise ValueError(f"Settings differ in {path.parent}. Preserve this study and use a new directory.")


def train_model(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, rows: list[Row], name: str,
                batch_size: int, config: TrainConfig) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    step_size = config.effective_batch
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    begin = perf_counter()
    for epoch in range(config.epochs):
        # The first epoch keeps the given order. Later epochs reshuffle it.
        order = random.Random(config.seed + epoch).sample(rows, len(rows)) if epoch else rows
        for i in tqdm(range(0, len(order), step_size), desc=f"{name} epoch {epoch + 1}"):
            group = order[i:i + step_size]
            optimizer.zero_grad(set_to_none=True)

            # Weight by row count so a partial last batch has the correct mean loss.
            for j in range(0, len(group), batch_size):
                part = group[j:j + batch_size]
                inputs = encode_batch(tokenizer, [r["text"] for r in part], name)
                labels = torch.tensor([r["label"] for r in part], device=DEVICE)
                loss = model(**inputs, labels=labels).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at row {i + j}")
                (loss * (len(part) / len(group))).backward()
            if config.max_grad_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()

    peak = None
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return dict(train_seconds=round(perf_counter() - begin, 2), peak_mib=peak)
