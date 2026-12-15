"""Offline tests. No Hub requests, public test labels or real weights."""
import csv

import numpy as np
import pytest
from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizerFast

import data
import main
from evaluate import choose_threshold, compute_metrics, export_results, score_source


def test_split_drops_overlap_duplicates_and_conflicts():
    rows = [{"text": f"sample {i}", "label": i % 2} for i in range(100)]
    rows += [{"text": "SAMPLE   1", "label": 1}, {"text": "sample 2", "label": 1},
             {"text": " ", "label": 0}]
    split = data.make_split(rows, [" SAMPLE 0 "], seed=42)
    assert split == data.make_split(rows, ["sample 0"], seed=42)
    train = set(sum(split["groups"], []))
    valid = set(split["validation"])
    assert not train & valid
    assert train | valid == set(range(100)) - {0, 2}
    assert split["audit"]["conflicting_groups"] == 1
    small, large = [data.subset_ids(split, n) for n in (10, 40)]
    assert len(small) == 10 and len(large) == 40
    assert set(small) < set(large) <= train
    assert sum(rows[i]["label"] for i in small) == 5
    with pytest.raises(ValueError):
        data.subset_ids(split, 500)


def test_calibration_handles_ties_at_one_percent():
    labels = [0] * 100 + [1] * 3
    scores = [0.90, 0.80] + [0.10] * 98 + [0.95, 0.85, 0.80]
    threshold = choose_threshold(labels, scores)
    assert threshold == 0.85
    result = compute_metrics(labels, scores, threshold)
    assert [result[k] for k in ("tp", "fp", "tn", "fn")] == [2, 1, 99, 1]
    assert result["fpr"] == 0.01


def test_no_feasible_positive_and_missing_class():
    assert choose_threshold([0, 1], [1.0, 1.0]) > 1
    with pytest.raises(ValueError):
        choose_threshold([0, 0], [0.1, 0.2])


def test_incomplete_grid_cannot_open_test_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data, "test_sources", lambda _: pytest.fail("Accessed test data"))
    with pytest.raises(ValueError, match="Missing validation"):
        main.evaluate_all({}, "fixture", 2)


def test_tiny_local_model_round_trip(tmp_path, monkeypatch):
    # A tiny random encoder tests the real loop and file formats in seconds.
    monkeypatch.chdir(tmp_path)
    data.RESULTS.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "alpha", "beta"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    DistilBertTokenizerFast(vocab_file="vocab.txt").save_pretrained(tmp_path)
    config = DistilBertConfig(vocab_size=len(vocab), n_layers=1, dim=16, hidden_dim=32, n_heads=2)
    DistilBertForSequenceClassification(config).save_pretrained(tmp_path)
    monkeypatch.setitem(main.MODELS, "distilbert", (str(tmp_path), "fixture"))
    rows = [dict(id=i, text=vocab[5 + i % 2], label=i % 2) for i in range(35)]
    main.run_one("distilbert", 19, rows[:19], rows[19:27], 4, "fixture")
    folder = data.LOCAL / "distilbert" / "19"
    valid = data.read_json(folder / "validation.json")
    main.run_one("distilbert", 19, None, None, 4, "fixture")  # Already complete.
    with pytest.raises(ValueError, match="differ"):
        main.run_one("distilbert", 19, None, None, 4, "different")
    model, tokenizer = main.load_model("distilbert", folder)
    result = score_source(model, tokenizer, rows[27:], "distilbert", 4, folder,
                          "primary", valid["threshold"])
    assert result["threshold"] == valid["threshold"]
    assert score_source(None, None, [], "distilbert", 4, folder, "primary") == result
    assert np.load(folder / "primary.npz")["ids"].tolist() == list(range(27, 35))
    export_results()
    with (data.RESULTS / "metrics.csv").open() as file:
        assert [row["source"] for row in csv.DictReader(file)] == ["validation", "primary"]


def test_interrupted_run_restores_optimizer_and_rng(tmp_path, monkeypatch):
    import train
    import torch

    monkeypatch.setattr(train, "CHECKPOINT_EVERY", 1)
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ntext\n", encoding="utf-8")
    tok = DistilBertTokenizerFast(vocab_file=str(vocab))
    cfg = DistilBertConfig(vocab_size=6, n_layers=1, dim=16, hidden_dim=32, n_heads=2)
    rows = [dict(text="text", label=i % 2) for i in range(19)]

    def fit(folder, samples):
        folder.mkdir(exist_ok=True)
        torch.manual_seed(42)
        model = DistilBertForSequenceClassification(cfg).to(train.DEVICE)
        train.train_model(model, tok, samples, "distilbert", 4, main.OPTIONS, folder)
        return model.state_dict()

    expected = fit(tmp_path / "full", rows)
    fit(tmp_path / "paused", rows[:16])
    resumed = fit(tmp_path / "paused", rows)
    for key in expected:
        torch.testing.assert_close(expected[key], resumed[key])
