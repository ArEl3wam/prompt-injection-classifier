# Experiments and Methodology

This document records the datasets, pinned models, baseline scaling protocol, and integrated few-shot fine-tuning study.

## Models and Datasets

All checkpoints and datasets are pinned to fixed Hugging Face revisions for reproducibility. Binary label convention throughout: **`1` = prompt injection (malicious)**, **`0` = benign**.

| Short name | Checkpoint | Pinned revision | Input handling |
|---|---|---|---|
| `distilbert` | `distilbert/distilbert-base-uncased` | `12040accade4e8a0f71eabdb258fecc2e7e948be` | Dynamic padding, drops `token_type_ids` |
| `squeezebert` | `squeezebert/squeezebert-uncased` | `7978b0c163f11850ec35d5cd541828159313ac41` | Dynamic padding, FP32 (`use_kernels=False`) |
| `funnel` | `funnel-transformer/small-base` | `3f85380baea34390f73e299db80676f03b1138a2` | Dynamic padding |
| `fnet` | `google/fnet-base` | `d89b6fad3cf5384848b783dc480f9685f49d008c` | Fixed 512-token padding, no attention mask |

- **Primary dataset:** `jayavibhav/prompt-injection` (`a5bd9869c16d22ffebda9fa91a13a759b8669bb6`). Before splitting, empty rows, duplicate prompts, conflicting-label groups (including their first representative), and any training prompt matching the official test set under NFKC normalization, case-folding, and whitespace collapsing (SHA-256) are removed. Models still receive the original unnormalized text.
- **Pinned split (seed 42):** Stratified 90/10 development split yielding **235,420** cleaned training examples (119,181 benign / 116,239 attack) and **26,158** validation examples (13,243 benign / 12,915 attack), alongside **65,416** primary test rows.
- **External dataset:** Combined `train+test` splits of `deepset/prompt-injections` (`4f61ecb038e9c3fb77e21034b22511b523772cdd`), removing any prompt overlapping the cleaned primary development pool, retaining **119** rows (56 benign / 63 attack).

## Baseline Scaling Study

- **Training sizes:** `5,000`, `20,000`, `50,000`, and `235,420` (the full cleaned training pool), drawn as nested stratified prefixes of the same seed-42 class orderings.
- **Optimization:** Fresh pretrained checkpoint per cell, 1 epoch, FP32, AdamW (`lr=2e-5`, `weight_decay=0.01`), effective batch size 16 (default microbatch 4 with row-weighted gradient accumulation), max length 512, no gradient clipping, seed 42.
- **Calibration and evaluation:** All 16 baseline runs must finish validation before opening either test set. Each run selects a validation threshold maximizing attack recall subject to validation FPR ≤ 1% (ties favor lower FPR, then higher threshold; infeasible cases fall back to an always-benign cutoff above 1.0) and freezes that threshold for `primary` and `external`. Enforcing ≤ 1% validation FPR does **not** guarantee ≤ 1% test FPR, especially under distribution shift on `external`.
- **Latency:** Single-prompt inference latency (`median_ms`, `p95_ms`) is benchmarked over 200 validation prompts after 20 warm-up prompts on the full-size (`235,420`) models. Historical `50,000` measurements are retained in `results/metrics.csv`; the largest-run figure plots the `235,420` point.
- **Published output:** `results/metrics.csv` contains 48 unique rows (4 models × 4 sizes × 3 sources), published only via `python main.py report`.

## Few-Shot Supervised Fine-Tuning Study

This study evaluates supervised fine-tuning of fresh pretrained checkpoints (never initialized from already fine-tuned baseline weights) with `k ∈ {1, 8, 32}` labeled examples per class (`2`, `16`, and `64` total training examples) across seeds `{0, 1, 2}`.

### Original Teammate Notebook vs. Revised Integrated Protocol

The integrated study adapts a teammate's Colab notebook (`fewshot_encoders_comparison.ipynb`) into the shared codebase. Because key experimental controls changed, **the integrated command defines a revised experiment; numbers from the original notebook must not be reported as results of this integrated protocol.**

| Aspect | Original teammate notebook | Revised integrated protocol (`python main.py fewshot`) |
|---|---|---|
| Checkpoints | Unpinned Hugging Face Hub IDs; default `from_pretrained` dtype | Pinned revisions via `models.load_model` (`dtype=torch.float32`, `use_kernels=False`) |
| Training pool | Raw `train` filtered to 15–600 characters | Full cleaned seed-42 training pool (`artifacts/splits.json`), no length filter |
| Shot sampling | Independent `pandas.sample(k)` per `k` | Deterministic nested prefixes per class and seed (`1 ⊂ 8 ⊂ 32`), shared across all 4 models, stored in `shots.json` |
| Sequence length | `128` tokens | `512` tokens using shared model-specific encoding rules |
| Optimization | 10 epochs, AdamW `lr=3e-5`, `wd=0.01`, batch 8, grad clip `1.0` | Same: 10 epochs, AdamW `lr=3e-5`, `wd=0.01`, effective batch 8 (default microbatch 4), grad clip `1.0`, deterministic epoch reshuffling |
| Evaluation sets | Subsampled 300 primary (150/class) and 115 external rows | Exact baseline test sets: 65,416 primary and 119 external rows |
| Timing & caching | Timer included inference; JSONL cache keyed only on `(model, shots, seed)` | Training-only timer stopped before inference; per-run folder requires valid config, `shots.json`, `training.json`, `status.json`, and both verified sources |
| Published output | 54/72 rows saved (27/36 runs; all 9 SqueezeBERT runs failed) | Complete report requires 72 unique rows (4 × 3 × 3 × 2) in `results/fewshot.csv` |

### SqueezeBERT NaN Failure Diagnosis

In the original notebook, all 9 SqueezeBERT runs failed with `Input contains NaN` inside `roc_auc_score`. Isolating `squeezebert` on 1 shot per class (seed 0) with `transformers==5.27.1` identified the cause:

- The `squeezebert/squeezebert-uncased` checkpoint stores weights in `float16` without setting `dtype` in `config.json`. Calling `AutoModelForSequenceClassification.from_pretrained(...)` without `dtype=torch.float32` loads SqueezeBERT in `torch.float16` (unlike the other three checkpoints).
- During FP16 fine-tuning with AdamW, the default `eps=1e-8` underflows to `0.0` in `float16`, producing `NaN` in 200 of 201 parameters on the very first optimizer step; logits and loss become `NaN` on epoch 1 and propagate to probabilities during scoring.
- Loading SqueezeBERT through the shared pinned loader (`models.load_model`, enforcing `dtype=torch.float32` and `use_kernels=False`) kept logits, loss, gradient norms, weights, and probabilities finite through all 10 epochs and evaluation on the isolated 1-shot seed-0 check. The full 36-run integrated few-shot sweep has **not** yet been executed and requires running `python main.py fewshot` on a GPU.

### Comparison Caveats

- Compare few-shot and baseline models only on identical evaluation rows using fixed-cutoff `0.5` metrics: baseline `f1_05`, baseline `roc_auc`, and baseline fixed-`0.5` FPR recomputed from verified `.npz` scores and labels (never the baseline `fpr` column, which uses the validation-calibrated threshold).
- Keep the low-FPR (≤ 1% validation FPR) benchmark separate from fixed-`0.5` comparisons.
- The baseline uses a single seed (`42`) and a 1-epoch schedule (`lr=2e-5`, effective batch `16`, no gradient clipping), whereas the few-shot study averages across 3 seeds (`0–2`) with 10 epochs (`lr=3e-5`, effective batch `8`, max gradient norm `1.0`). Observed performance differences therefore reflect both data scale and training recipe, not training size alone.

## Credits

The few-shot fine-tuning experiment design (comparing one-shot, 8-shot, and 32-shot encoder fine-tuning across seeds 0–2 with fixed 0.5 thresholding) originates from a project teammate's Colab notebook (`fewshot_encoders_comparison.ipynb`) and was integrated and revised here to share the repository's pinned models, cleaned splits, evaluation sets, and reporting pipeline.
