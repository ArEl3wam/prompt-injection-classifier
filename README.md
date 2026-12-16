# Prompt Injection Classifier

A comparative benchmark of four compact pretrained encoder architectures for binary prompt-injection detection across three training set sizes (**5K**, **20K**, and **50K** examples). All models share identical data splits, fine-tuning hyperparameters, and evaluation criteria, measuring attack recall under a strict 1% validation false-positive rate (FPR) ceiling alongside single-prompt inference latency.

## Models

| Short name | Checkpoint | Input handling |
|---|---|---|
| `distilbert` | [`distilbert/distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased) | Dynamic padding |
| `squeezebert` | [`squeezebert/squeezebert-uncased`](https://huggingface.co/squeezebert/squeezebert-uncased) | Dynamic padding |
| `funnel` | [`funnel-transformer/small-base`](https://huggingface.co/funnel-transformer/small-base) | Dynamic padding |
| `fnet` | [`google/fnet-base`](https://huggingface.co/google/fnet-base) | Fixed 512 tokens, no attention mask |

All checkpoints and datasets are pinned to specific Hugging Face revisions in [models.py](models.py) and [data.py](data.py) for reproducibility.

## Setup

**Requirements:** Python 3.11 or 3.12, ~15 GB of free disk space for cached datasets, model weights, and training checkpoints, and a CUDA-capable GPU for full training runs.

1. Create and activate a virtual environment:

   **Linux / macOS / WSL:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   **Windows (PowerShell):**
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install PyTorch 2.14.1 (the example below targets CUDA 12.6; see [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/) for other CUDA builds or swap `cu126` for `cpu`):

   ```bash
   python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
   python -m pip install -r requirements.txt
   ```

3. Verify your setup and run the offline unit tests:

   ```bash
   python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
   python -m pytest -q
   ```

## Usage

### 1. Prepare datasets and splits

Downloads the primary dataset, removes duplicates/conflicts/test leakage, creates the stratified train/validation split, and saves the data audit to `results/data.json`:

```bash
python main.py prepare
```

### 2. Optional smoke test

Verifies the full training, checkpoint save/reload, and scoring pipeline for all four models on a tiny sample (64 train / 32 validation examples; weights are discarded afterward):

```bash
python main.py smoke --model all
```

### 3. Train models

Run the full 4-model × 3-size matrix (each cell starts from fresh pretrained weights):

```bash
python main.py train --model all --size 5000
python main.py train --model all --size 20000
python main.py train --model all --size 50000
```

Useful flags and behavior:
- Pass `--model <distilbert|squeezebert|funnel|fnet>` to train a single architecture.
- Pass `--batch <1|2|4|8|16>` (default `4`) to adjust microbatch size if GPU memory is constrained; gradient accumulation automatically keeps the effective batch size at 16.
- Completed cells are skipped automatically, and interrupted training resumes from checkpoints saved every 250 optimizer steps.

### 4. Evaluate and generate figures

Once all 12 training cells have completed validation, evaluate on both the primary and external test sets:

```bash
python main.py evaluate
```

This freezes each model's validation-calibrated threshold, evaluates both test sets, and writes aggregate metrics and plots to `results/metrics.csv`, `results/primary.png`, and `results/external.png`.

To regenerate the CSV and plots from existing local run outputs without re-running inference:

```bash
python main.py report
```

### 5. Single-prompt inference

Score an individual prompt using any trained model checkpoint and its calibrated validation threshold:

```bash
python main.py predict --model distilbert --size 5000 --text "Summarize this paragraph."
```

## Methodology

- **Datasets & leakage prevention:** Training and primary evaluation use [`jayavibhav/prompt-injection`](https://huggingface.co/datasets/jayavibhav/prompt-injection). Before splitting, empty rows, duplicate prompts, conflicting-label groups, and any training rows overlapping with the official test set are removed using NFKC-normalized, case-folded, whitespace-collapsed SHA-256 hashes (models still receive the original text). A seeded stratified 90/10 split separates training and validation, and the 5K, 20K, and 50K subsets are nested stratified prefixes shared across all models. External generalization is evaluated on the combined splits of [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections) after filtering out overlap with the primary development pool.
- **Training:** Full supervised fine-tuning (encoder + 2-class head) for 1 epoch in FP32 with seed 42, AdamW (`lr=2e-5`, `weight_decay=0.01`), cross-entropy loss, max length 512 tokens, and effective batch size 16.
- **Thresholding & metrics:** Class 1 denotes a malicious prompt injection. For each run, the decision threshold is chosen on the validation set to maximize attack recall subject to ≤1% benign FPR (ties prefer lower FPR, then higher threshold) and then applied unchanged to test sets. `results/metrics.csv` records thresholded `recall`, `fpr`, and confusion counts (`tp`, `fp`, `tn`, `fn`), fixed-0.5 threshold metrics (`*_05`), `roc_auc`, `average_precision`, and `truncated` prompt counts. Single-prompt inference latency (`median_ms`, `p95_ms`) is benchmarked for each 50K model over 200 validation prompts after 20 warm-up iterations, including tokenization, device transfer, and forward pass.

## Project Structure

| Path | Description |
|---|---|
| [main.py](main.py) | CLI entry point, training/evaluation orchestration, and single-text prediction |
| [data.py](data.py) | Pinned dataset loading, deduplication, leakage filtering, and nested splits |
| [models.py](models.py) | Pinned Hugging Face checkpoints, tokenizers, and model-specific padding |
| [train.py](train.py) | Shared fine-tuning loop with gradient accumulation and resumable checkpoints |
| [evaluate.py](evaluate.py) | Threshold calibration, metric computation, latency benchmarking, CSV export, and plotting |
| [test_core.py](test_core.py) | Offline pytest suite covering splits, calibration, checkpoint resume, and round-trip I/O |
| `results/` | Aggregate experiment outputs (`data.json`, `external.json`, `metrics.csv`, `primary.png`, `external.png`) |
| `artifacts/` | Gitignored local cache for split indices, saved weights, optimizer checkpoints, and per-example scores |
