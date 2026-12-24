from pathlib import Path

import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BatchEncoding,
                          PreTrainedModel, PreTrainedTokenizerBase)

# Pin the published weights so later runs start from exactly the same model.
MODELS: dict[str, tuple[str, str]] = {
    "distilbert": ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"),
    "squeezebert": ("squeezebert/squeezebert-uncased", "7978b0c163f11850ec35d5cd541828159313ac41"),
    "funnel": ("funnel-transformer/small-base", "3f85380baea34390f73e299db80676f03b1138a2"),
    "fnet": ("google/fnet-base", "d89b6fad3cf5384848b783dc480f9685f49d008c"),
}
MAX_LENGTH = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(name: str, saved: Path | str | None = None) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    repo, rev = MODELS[name]
    source = saved or repo
    options = {"local_files_only": True} if saved else {"revision": rev}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    # SqueezeBERT is published in float16, which turns into NaN when trained. Always load float32.
    model, info = AutoModelForSequenceClassification.from_pretrained(
        source, num_labels=2, output_loading_info=True, dtype=torch.float32,
        use_kernels=False, **options
    )
    missing = [key for key in info["missing_keys"] if key.startswith(model.base_model_prefix + ".")]
    if missing or (saved and info["missing_keys"]):
        raise ValueError(f"Missing checkpoint weights: {sorted(info['missing_keys'])[:5]}")
    return model.to(DEVICE, dtype=torch.float32), tokenizer


def encode_batch(tokenizer: PreTrainedTokenizerBase, texts: list[str], name: str) -> BatchEncoding:
    # FNet mixes all positions, including padding, and takes no attention mask.
    fnet = name == "fnet"
    batch = tokenizer(texts, padding="max_length" if fnet else True,
                      truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
                      return_attention_mask=not fnet)
    if name == "distilbert":
        batch.pop("token_type_ids", None)
    return batch.to(DEVICE)
