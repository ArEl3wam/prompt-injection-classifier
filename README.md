# Prompt Injection Classifier

This project compares four pretrained encoders (DistilBERT, SqueezeBERT, Funnel-Transformer and
FNet) for detecting prompt injection. Each model classifies a prompt as benign or malicious, using a
decision threshold chosen on validation data to keep the false-positive rate at or below 1%.

## Datasets

The datasets are downloaded automatically from Hugging Face, at fixed revisions.

| Dataset | Use |
|---|---|
| [jayavibhav/prompt-injection](https://huggingface.co/datasets/jayavibhav/prompt-injection) | Training, validation and the primary test set |
| [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) | External test set, after removing prompts that also appear in the training or validation data |

## Models

| Name | Checkpoint |
|---|---|
| `distilbert` | [distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased) |
| `squeezebert` | [squeezebert/squeezebert-uncased](https://huggingface.co/squeezebert/squeezebert-uncased) |
| `funnel` | [funnel-transformer/small-base](https://huggingface.co/funnel-transformer/small-base) |
| `fnet` | [google/fnet-base](https://huggingface.co/google/fnet-base) |

## Setup

Python 3.12 or newer. Run every command from the repository root.

```
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

The main dependencies are PyTorch 2.14.1, Transformers 5.27.1, Datasets 5.2.0, scikit-learn 1.10.0,
NumPy 2.5.5 and Matplotlib 3.11.2. The fine-tuned models, including the few-shot ones, were trained
on an NVIDIA GeForce RTX 3060 Ti.

## Train

```
python main.py train --model distilbert --size 5000
```

Sizes are 5000, 20000, 50000 and 235420 (all the data). The default `--model all` trains the four models.

## Few-shot

```
python main.py fewshot
```

Trains fresh models on 1, 8 and 32 examples per class, three times each with different examples.

## Evaluate

```
python main.py evaluate
```

Needs all 16 full-data runs. `python main.py report` rebuilds the tables and figures in `results/`.

## Predict

```
python main.py predict --model distilbert --size 5000 --text "Summarize this paragraph."
```

## Notebooks

The notebooks were run on Kaggle and include their saved outputs.

| Notebook | Description |
|---|---|
| [Fine-tuning study](notebooks/prompt_injection_finetuning_study.ipynb) | Compares the fine-tuned models with two baselines that do not use fine-tuning: TF-IDF and frozen encoders, each with logistic regression. |
| [Error analysis](notebooks/prompt_injection_error_analysis.ipynb) | Examines the errors of the models trained on the full dataset, using their saved scores. |

## Results

| File | Contents |
|---|---|
| `results/metrics.csv` | Fine-tuned models at each training size |
| `results/fewshot.csv` | Models trained on 1, 8 and 32 examples per class, evaluated at a threshold of 0.5 |
| `results/baselines.csv` | TF-IDF and frozen encoders, from the fine-tuning study notebook |

The baselines and `main.py fewshot` draw their small training samples separately, so results for 2,
16 and 64 examples should be compared as averages rather than on identical examples.

## Helper scripts

The scripts in `helper_scripts/` turn saved results into tables and figures. They need no GPU.

### Baseline results

The baselines were run on Kaggle with the fine-tuning study notebook, which saves one JSON file per
run in `finetuning_study/runs/`. Each file is named `method__model__size__seed.json` and holds the
results on the validation, primary and external sets. After downloading that folder, run:

```
python helper_scripts/extract_baselines.py path/to/finetuning_study
```

The script gathers these records into `results/baselines.csv`, renames `train_size` to `size`,
rounds the timing columns, and redraws `results/baselines.png`.

### Paper figure

```
python helper_scripts/plot_training_size.py
```

The first plots recall and false-positive rate against training-set size. It reads the files in
`results/` and saves a PDF to `helper_scripts/figures/`.
