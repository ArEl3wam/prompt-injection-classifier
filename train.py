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

CHECKPOINT_EVERY = 250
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
    """Refuse to mix settings in one folder. The machine may change."""
    saved = read_json(path)
    if {**saved, **{key: config[key] for key in MACHINE}} != config:
        raise ValueError(f"Settings differ in {path.parent}. Preserve this study and use a new directory.")


def start_run(path: Path, config: dict[str, Any]) -> None:
    if path.exists():
        check_config(path, config)
    else:
        save_json(path, config)


def train_model(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, rows: list[Row], name: str,
                batch_size: int, config: TrainConfig, folder: Path) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    step_size = config.effective_batch
    resume = folder / "resume.pt"
    first_epoch = start = 0
    elapsed = 0.0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if DEVICE.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        first_epoch, start, elapsed = state.get("epoch", 0), state["next_row"], state["seconds"]
        del state

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    begin = perf_counter()
    for epoch in range(first_epoch, config.epochs):
        # The first epoch keeps the given order. Later epochs reshuffle it.
        order = random.Random(config.seed + epoch).sample(rows, len(rows)) if epoch else rows
        for i in tqdm(range(start, len(order), step_size), desc=f"{name} epoch {epoch + 1}"):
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

            if (i // step_size + 1) % CHECKPOINT_EVERY == 0:
                state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                             epoch=epoch, next_row=i + len(group), seconds=elapsed + perf_counter() - begin,
                             rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state() if DEVICE.type == "cuda" else None)
                temp = folder / "resume.tmp"
                torch.save(state, temp)
                temp.replace(resume)
                del state
        start = 0

    peak = None
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return dict(train_seconds=round(elapsed + perf_counter() - begin, 2), peak_mib=peak)
