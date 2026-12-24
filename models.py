"""The only model-specific choices are the checkpoint and padding rules."""
from collections.abc import Sequence
from pathlib import Path
from typing import Final, TypedDict

import torch
import transformers
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

# Pin the published weights so later runs start from exactly the same model.
MODELS: Final[dict[str, tuple[str, str]]] = {
    "distilbert": ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"),
    "squeezebert": ("squeezebert/squeezebert-uncased", "7978b0c163f11850ec35d5cd541828159313ac41"),
    "funnel": ("funnel-transformer/small-base", "3f85380baea34390f73e299db80676f03b1138a2"),
    "fnet": ("google/fnet-base", "d89b6fad3cf5384848b783dc480f9685f49d008c"),
}
MAX_LENGTH: Final[int] = 512
DEVICE: Final[torch.device] = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RuntimeInfo(TypedDict):
    torch: str
    transformers: str
    device: str


def runtime_info() -> RuntimeInfo:
    device_name = torch.cuda.get_device_name() if DEVICE.type == "cuda" else "cpu"
    return RuntimeInfo(
        torch=str(torch.__version__),
        transformers=str(transformers.__version__),
        device=device_name,
    )


def load_model(
    name: str,
    saved: Path | None = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Expected one of {sorted(MODELS)}.")
    repo, rev = MODELS[name]
    source = str(saved) if saved is not None else repo
    if saved is not None:
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        loaded = AutoModelForSequenceClassification.from_pretrained(
            source,
            num_labels=2,
            output_loading_info=True,
            dtype=torch.float32,
            use_kernels=False,
            local_files_only=True,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(source, revision=rev)
        loaded = AutoModelForSequenceClassification.from_pretrained(
            source,
            num_labels=2,
            output_loading_info=True,
            dtype=torch.float32,
            use_kernels=False,
            revision=rev,
        )
    model: PreTrainedModel = loaded[0]
    info: dict[str, list[str]] = loaded[1]
    missing_keys = info.get("missing_keys", [])
    missing_base = [key for key in missing_keys if key.startswith(model.base_model_prefix + ".")]
    if missing_base or (saved is not None and missing_keys):
        raise ValueError(f"Missing checkpoint weights: {sorted(missing_keys)[:5]}")
    model = model.to(DEVICE, dtype=torch.float32)
    non_finite = [param_name for param_name, param in model.named_parameters() if not torch.isfinite(param).all()]
    if non_finite:
        raise FloatingPointError(f"Non-finite weights loaded for {name}: {non_finite[:5]}")
    return model, tokenizer


def encode_batch(
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    name: str,
    max_length: int = MAX_LENGTH,
) -> BatchEncoding:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Expected one of {sorted(MODELS)}.")
    # FNet mixes all positions, including padding, and takes no attention mask.
    fnet = name == "fnet"
    batch: BatchEncoding = tokenizer(
        list(texts),
        padding="max_length" if fnet else True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        return_attention_mask=not fnet,
    )
    if name == "distilbert":
        batch.pop("token_type_ids", None)
    return batch.to(DEVICE)
