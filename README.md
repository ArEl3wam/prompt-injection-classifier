# Prompt Injection Classifier

## Setup

Python 3.12 or newer. Run every command from the repository root.

```
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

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

| Notebook | Description | Hardware |
|---|---|---|
| [Fine-tuning study](notebooks/prompt_injection_finetuning_study.ipynb) | Compares the fine-tuned models with two baselines that do not use fine-tuning: TF-IDF and frozen encoders, each with logistic regression. | GPU |
| [Error analysis](notebooks/prompt_injection_error_analysis.ipynb) | Examines the errors of the models trained on the full dataset, using their saved scores. | CPU |