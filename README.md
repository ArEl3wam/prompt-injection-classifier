# Prompt Injection Classifier

Benchmarks four compact pretrained encoders (`distilbert`, `squeezebert`, `funnel`, `fnet`) for binary prompt-injection detection across scaled baseline training sets and supervised few-shot fine-tuning (see [EXPERIMENTS.md](EXPERIMENTS.md) for methodology).

## Setup

Python 3.11 or 3.12 with a virtual environment. Install PyTorch 2.14.1 first (swap `cu126` for `cpu` if running without CUDA):

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Prepare the pinned splits and run an optional quick smoke check:

```bash
python main.py prepare
python main.py smoke --model distilbert
```

## Train

Fine-tune all four encoders across the baseline training sizes (5K, 20K, 50K, and the full 235,420 cleaned training pool):

```bash
python main.py train --model all --size 5000
python main.py train --model all --size 20000
python main.py train --model all --size 50000
python main.py train --model all --size 235420
```

Use `--model <distilbert|squeezebert|funnel|fnet>` for one architecture and `--batch <1|2|4|8|16>` (default `4`) to adjust microbatch size while keeping effective batch size 16.

## Evaluate

Once all 16 baseline runs finish validation, score both test sets and then publish validated metrics and figures:

```bash
python main.py evaluate
python main.py report
```

`report` is the only step that updates `results/`; it validates all 48 baseline rows before replacing published files, or regenerates figures from a complete saved `results/metrics.csv` when local runs are absent.

## Few-Shot

Run a single diagnostic job or the full 36-run few-shot sweep (4 models × 1/8/32 shots per class × seeds 0–2), then publish the 72-row aggregate report:

```bash
python main.py fewshot --model squeezebert --shots 1 --seed 0
python main.py fewshot
python main.py report --study fewshot
```

## Predict

Score a single prompt with any trained baseline checkpoint using its frozen validation threshold:

```bash
python main.py predict --model distilbert --size 5000 --text "Summarize this paragraph."
```

## Artifacts

`artifacts/` holds gitignored splits, audits, checkpoints, weights, and cached per-example scores; `results/` holds published aggregate outputs written by `report`.
