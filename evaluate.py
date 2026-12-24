"""Score prediction, validation calibration, shared metrics, latency, and cache checks."""
from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray
from sklearn import metrics
import torch
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from data import LabeledRow, read_json, save_json, source_metrics_path, source_scores_path
from models import MAX_LENGTH, RuntimeInfo, encode_batch, runtime_info


class LatencyStats(TypedDict):
    median_ms: float
    p95_ms: float


class ScoreCacheMeta(TypedDict):
    run_id: str
    source: str
    split_sha256: str
    ids_sha256: str
    labels_sha256: str
    runtime: RuntimeInfo


class EvalMetrics(TypedDict):
    n: int
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    recall: float
    fpr: float
    accuracy_05: float
    precision_05: float
    recall_05: float
    f1_05: float
    macro_f1_05: float
    roc_auc: float
    average_precision: float
    truncated: NotRequired[int]
    meta: NotRequired[ScoreCacheMeta]


CORE_METRIC_KEYS: tuple[str, ...] = (
    "n",
    "threshold",
    "tp",
    "fp",
    "tn",
    "fn",
    "recall",
    "fpr",
    "accuracy_05",
    "precision_05",
    "recall_05",
    "f1_05",
    "macro_f1_05",
    "roc_auc",
    "average_precision",
)


def hash_int_array(values: NDArray[np.int64]) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.int64).tobytes()).hexdigest()


@torch.inference_mode()
def predict_scores(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    name: str,
    batch_size: int,
    max_length: int = MAX_LENGTH,
    *,
    show_progress: bool | None = None,
) -> tuple[NDArray[np.float64], int]:
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    model.eval()
    scores: list[float] = []
    truncated = 0
    disable = (len(texts) < 100) if show_progress is None else (not show_progress)
    for i in tqdm(range(0, len(texts), batch_size), desc=f"{name} score", disable=disable):
        chunk = list(texts[i:i + batch_size])
        batch = encode_batch(tokenizer, chunk, name, max_length=max_length)
        truncated += sum(bool(encoding.overflowing) for encoding in batch.encodings)
        logits: torch.Tensor = model(**batch).logits
        if logits.shape != (len(chunk), 2):
            raise ValueError(f"Unexpected output shape {tuple(logits.shape)} for {name}")
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"Non-finite logits during scoring (model={name}, index={i})")
        probs = logits.float().softmax(dim=1)[:, 1]
        if not torch.isfinite(probs).all():
            raise FloatingPointError(f"Non-finite probabilities during scoring (model={name}, index={i})")
        scores.extend(probs.cpu().tolist())
    arr: NDArray[np.float64] = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise FloatingPointError(f"Non-finite probability scores produced for {name}")
    return arr, truncated


def choose_threshold(
    labels: Sequence[int] | NDArray[np.int64],
    scores: Sequence[float] | NDArray[np.float64],
    limit: float = 0.01,
) -> float:
    y: NDArray[np.int64] = np.asarray(labels, dtype=np.int64)
    s: NDArray[np.float64] = np.asarray(scores, dtype=np.float64)
    if len(y) != len(s):
        raise ValueError(f"Mismatched labels ({len(y)}) and scores ({len(s)})")
    if set(y.tolist()) != {0, 1}:
        raise ValueError("Calibration needs both binary classes")
    if not np.isfinite(s).all():
        raise FloatingPointError("Calibration scores contain non-finite values")
    if not math.isfinite(limit) or not 0.0 <= limit <= 1.0:
        raise ValueError(f"FPR limit must be in [0, 1], got {limit}")
    # ROC thresholds descend and keep ties together. First best recall wins.
    fpr, recall, cutoffs = metrics.roc_curve(y, s, drop_intermediate=False)
    best = int(np.argmax(np.where(fpr <= limit, recall, -1)))
    # A cutoff just above 1 represents "always predict benign".
    return float(cutoffs[best]) if best else float(np.nextafter(1.0, 2.0))


def compute_metrics(
    labels: Sequence[int] | NDArray[np.int64],
    scores: Sequence[float] | NDArray[np.float64],
    threshold: float,
) -> EvalMetrics:
    y: NDArray[np.int64] = np.asarray(labels, dtype=np.int64)
    s: NDArray[np.float64] = np.asarray(scores, dtype=np.float64)
    if len(y) != len(s):
        raise ValueError(f"Mismatched labels ({len(y)}) and scores ({len(s)})")
    if set(y.tolist()) != {0, 1}:
        raise ValueError("Evaluation needs both binary classes")
    if not np.isfinite(s).all():
        raise FloatingPointError("Evaluation scores contain non-finite values")
    if not math.isfinite(threshold):
        raise ValueError(f"Evaluation threshold must be finite, got {threshold}")

    tn, fp, fn, tp = metrics.confusion_matrix(y, s >= threshold, labels=[0, 1]).ravel().tolist()
    default = s >= 0.5
    result: EvalMetrics = {
        "n": int(len(y)),
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "recall": float(tp / (tp + fn)),
        "fpr": float(fp / (fp + tn)),
        "accuracy_05": float(metrics.accuracy_score(y, default)),
        "precision_05": float(metrics.precision_score(y, default, zero_division=0)),
        "recall_05": float(metrics.recall_score(y, default)),
        "f1_05": float(metrics.f1_score(y, default)),
        "macro_f1_05": float(metrics.f1_score(y, default, average="macro")),
        "roc_auc": float(metrics.roc_auc_score(y, s)),
        "average_precision": float(metrics.average_precision_score(y, s)),
    }
    for key in (
        "threshold",
        "recall",
        "fpr",
        "accuracy_05",
        "precision_05",
        "recall_05",
        "f1_05",
        "macro_f1_05",
        "roc_auc",
        "average_precision",
    ):
        if not math.isfinite(float(result[key])):
            raise FloatingPointError(f"Non-finite metric {key}={result[key]}")
    return result


def _parse_cache_meta(raw: object, context: str) -> ScoreCacheMeta:
    if not isinstance(raw, dict):
        raise ValueError(f"Malformed cache metadata in {context}")
    runtime_raw = raw.get("runtime")
    if not isinstance(runtime_raw, dict):
        raise ValueError(f"Malformed runtime metadata in {context}")
    return ScoreCacheMeta(
        run_id=str(raw["run_id"]),
        source=str(raw["source"]),
        split_sha256=str(raw.get("split_sha256", "")),
        ids_sha256=str(raw["ids_sha256"]),
        labels_sha256=str(raw["labels_sha256"]),
        runtime=RuntimeInfo(
            torch=str(runtime_raw["torch"]),
            transformers=str(runtime_raw["transformers"]),
            device=str(runtime_raw["device"]),
        ),
    )


def _check_meta_matches(
    meta: ScoreCacheMeta,
    *,
    source: str,
    ids_sha256: str,
    labels_sha256: str,
    expected_run_id: str | None,
    split_sha256: str | None,
    context: str,
) -> None:
    if meta["source"] != source:
        raise ValueError(f"Cached source mismatch in {context}: found {meta['source']!r}, expected {source!r}")
    if expected_run_id is not None and meta["run_id"] != expected_run_id:
        raise ValueError(f"Cached run_id mismatch in {context}; preserving existing file")
    if split_sha256 is not None and meta["split_sha256"] and meta["split_sha256"] != split_sha256:
        raise ValueError(f"Cached split_sha256 mismatch in {context}; preserving existing file")
    if meta["ids_sha256"] != ids_sha256:
        raise ValueError(f"Cached ids digest mismatch in {context}; preserving existing file")
    if meta["labels_sha256"] != labels_sha256:
        raise ValueError(f"Cached labels digest mismatch in {context}; preserving existing file")


def _metrics_match(cached: Mapping[str, object], expected: EvalMetrics) -> bool:
    for key in ("n", "tp", "fp", "tn", "fn"):
        val = cached.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val != expected[key]:
            return False
    for key in (
        "threshold",
        "recall",
        "fpr",
        "accuracy_05",
        "precision_05",
        "recall_05",
        "f1_05",
        "macro_f1_05",
        "roc_auc",
        "average_precision",
    ):
        val = cached.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
        if not math.isclose(float(val), float(expected[key]), rel_tol=1e-9, abs_tol=1e-12):
            return False
    return True


def _req_int(raw: Mapping[str, object], key: str, context: str) -> int:
    val = raw.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Cached metrics in {context} has invalid int field {key!r}: {val!r}")
    return val


def _req_float(raw: Mapping[str, object], key: str, context: str) -> float:
    val = raw.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Cached metrics in {context} has invalid float field {key!r}: {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"Cached metrics in {context} has non-finite field {key!r}: {val!r}")
    return out


def _to_eval_metrics(raw: Mapping[str, object], context: str) -> EvalMetrics:
    for key in CORE_METRIC_KEYS:
        if key not in raw:
            raise ValueError(f"Cached metrics in {context} missing required field {key!r}")
    out: EvalMetrics = {
        "n": _req_int(raw, "n", context),
        "threshold": _req_float(raw, "threshold", context),
        "tp": _req_int(raw, "tp", context),
        "fp": _req_int(raw, "fp", context),
        "tn": _req_int(raw, "tn", context),
        "fn": _req_int(raw, "fn", context),
        "recall": _req_float(raw, "recall", context),
        "fpr": _req_float(raw, "fpr", context),
        "accuracy_05": _req_float(raw, "accuracy_05", context),
        "precision_05": _req_float(raw, "precision_05", context),
        "recall_05": _req_float(raw, "recall_05", context),
        "f1_05": _req_float(raw, "f1_05", context),
        "macro_f1_05": _req_float(raw, "macro_f1_05", context),
        "roc_auc": _req_float(raw, "roc_auc", context),
        "average_precision": _req_float(raw, "average_precision", context),
    }
    if "truncated" in raw and raw["truncated"] is not None:
        out["truncated"] = _req_int(raw, "truncated", context)
    if "meta" in raw and raw["meta"] is not None:
        out["meta"] = _parse_cache_meta(raw["meta"], context)
    return out


def load_verified_scores(
    folder: Path,
    source: str,
    rows: Sequence[LabeledRow],
    *,
    expected_run_id: str | None = None,
    split_sha256: str | None = None,
) -> tuple[NDArray[np.float64], int | None, bool, ScoreCacheMeta | None]:
    """Verify a cached .npz file against ordered IDs, labels, run_id, and source."""
    npz_path = source_scores_path(folder, source)
    expected_ids: NDArray[np.int64] = np.asarray([r["id"] for r in rows], dtype=np.int64)
    expected_labels: NDArray[np.int64] = np.asarray([r["label"] for r in rows], dtype=np.int64)
    ids_digest = hash_int_array(expected_ids)
    labels_digest = hash_int_array(expected_labels)

    with np.load(npz_path, allow_pickle=False) as archive:
        for req in ("ids", "labels", "scores"):
            if req not in archive.files:
                raise ValueError(f"Cached {npz_path} is missing array {req!r}; preserving existing file")
        ids = np.asarray(archive["ids"], dtype=np.int64)
        labels = np.asarray(archive["labels"], dtype=np.int64)
        scores: NDArray[np.float64] = np.asarray(archive["scores"], dtype=np.float64)
        truncated_val: int | None = int(archive["truncated"].item()) if "truncated" in archive.files else None
        meta: ScoreCacheMeta | None = None
        if "meta_json" in archive.files:
            raw_meta = json.loads(str(archive["meta_json"].item()))
            meta = _parse_cache_meta(raw_meta, str(npz_path))

    if ids.ndim != 1 or labels.ndim != 1 or scores.ndim != 1:
        raise ValueError(f"Cached arrays in {npz_path} must be 1D; preserving existing file")
    if not (len(ids) == len(labels) == len(scores) == len(expected_ids)):
        raise ValueError(
            f"Cached length mismatch in {npz_path}: found {len(ids)}, expected {len(expected_ids)}; preserving existing file"
        )
    if not np.array_equal(ids, expected_ids):
        raise ValueError(f"Cached ordered IDs mismatch in {npz_path}; preserving existing file")
    if not np.array_equal(labels, expected_labels):
        raise ValueError(f"Cached labels mismatch in {npz_path}; preserving existing file")
    if not np.isfinite(scores).all():
        raise FloatingPointError(f"Cached scores in {npz_path} contain non-finite values; preserving existing file")

    if meta is not None:
        _check_meta_matches(
            meta,
            source=source,
            ids_sha256=ids_digest,
            labels_sha256=labels_digest,
            expected_run_id=expected_run_id,
            split_sha256=split_sha256,
            context=str(npz_path),
        )
    return scores, truncated_val, meta is None, meta


def check_cached_source(
    folder: Path,
    source: str,
    rows: Sequence[LabeledRow],
    threshold: float | None = None,
    *,
    expected_run_id: str | None = None,
    split_sha256: str | None = None,
) -> EvalMetrics | None:
    """Validate cached predictions and recompute metrics from verified scores if only threshold changed."""
    json_path = source_metrics_path(folder, source)
    npz_path = source_scores_path(folder, source)
    if not json_path.exists() and not npz_path.exists():
        return None
    if json_path.exists() and not npz_path.exists():
        print(
            f"Warning: {json_path} lacks companion {npz_path}; cannot verify ordered IDs, labels, or raw scores. "
            "Preserving existing file unchanged."
        )
        raise ValueError(
            f"Cached metrics {json_path} cannot be verified without {npz_path}; existing file preserved."
        )

    expected_ids: NDArray[np.int64] = np.asarray([r["id"] for r in rows], dtype=np.int64)
    expected_labels: NDArray[np.int64] = np.asarray([r["label"] for r in rows], dtype=np.int64)
    ids_digest = hash_int_array(expected_ids)
    labels_digest = hash_int_array(expected_labels)

    scores, npz_truncated, npz_is_legacy, npz_meta = load_verified_scores(
        folder,
        source,
        rows,
        expected_run_id=expected_run_id,
        split_sha256=split_sha256,
    )
    if source == "validation" and threshold is None:
        target_threshold = choose_threshold(expected_labels, scores)
    elif threshold is None:
        raise ValueError("Supply the frozen validation threshold")
    else:
        target_threshold = float(threshold)

    expected_metrics = compute_metrics(expected_labels, scores, target_threshold)

    if json_path.exists():
        cached_raw = read_json(json_path)
        json_meta: ScoreCacheMeta | None = None
        if "meta" in cached_raw and cached_raw["meta"] is not None:
            json_meta = _parse_cache_meta(cached_raw["meta"], str(json_path))
            _check_meta_matches(
                json_meta,
                source=source,
                ids_sha256=ids_digest,
                labels_sha256=labels_digest,
                expected_run_id=expected_run_id,
                split_sha256=split_sha256,
                context=str(json_path),
            )
            if npz_meta is not None and json_meta["run_id"] != npz_meta["run_id"]:
                raise ValueError(f"Mismatched run_id between {json_path} and {npz_path}; preserving existing files")

        cached_metrics = _to_eval_metrics(cached_raw, str(json_path))
        is_legacy = npz_is_legacy or json_meta is None

        if math.isclose(cached_metrics["threshold"], target_threshold, rel_tol=0.0, abs_tol=1e-12):
            if not _metrics_match(cached_raw, expected_metrics):
                raise ValueError(
                    f"Cached metrics in {json_path} do not match raw scores in {npz_path}; preserving existing files"
                )
            if is_legacy:
                print(
                    f"Note: legacy cache {json_path} lacks embedded run/source provenance; "
                    "verified ordered IDs, labels, scores, and threshold and preserved existing files."
                )
            return cached_metrics

        # Only threshold differs: first confirm the existing JSON matches the raw scores at its old threshold.
        old_expected = compute_metrics(expected_labels, scores, cached_metrics["threshold"])
        if not _metrics_match(cached_raw, old_expected):
            raise ValueError(
                f"Cached metrics in {json_path} are inconsistent with {npz_path}; preserving existing files"
            )
        if is_legacy:
            print(
                f"Warning: legacy cache {json_path} lacks embedded run/source provenance and its cached threshold "
                f"({cached_metrics['threshold']}) differs from requested ({target_threshold}); "
                "preserving existing files unchanged."
            )
            raise ValueError(
                f"Threshold changed for legacy cache {json_path} lacking embedded provenance; existing files preserved."
            )
        truncated = cached_metrics.get("truncated", npz_truncated)
        if truncated is not None:
            expected_metrics["truncated"] = truncated
        if json_meta is not None:
            expected_metrics["meta"] = ScoreCacheMeta(
                run_id=json_meta["run_id"],
                source=source,
                split_sha256=json_meta["split_sha256"],
                ids_sha256=ids_digest,
                labels_sha256=labels_digest,
                runtime=runtime_info(),
            )
        save_json(json_path, expected_metrics)
        return expected_metrics

    # .npz exists without .json: recompute only if provenance and truncation count are known.
    if npz_is_legacy or npz_truncated is None or npz_meta is None:
        print(
            f"Warning: {npz_path} lacks companion {json_path} and complete metadata; preserving existing file unchanged."
        )
        raise ValueError(f"Incomplete legacy cache {npz_path} cannot be rebuilt without {json_path}; existing file preserved.")
    expected_metrics["truncated"] = npz_truncated
    expected_metrics["meta"] = ScoreCacheMeta(
        run_id=npz_meta["run_id"],
        source=source,
        split_sha256=npz_meta["split_sha256"],
        ids_sha256=ids_digest,
        labels_sha256=labels_digest,
        runtime=runtime_info(),
    )
    save_json(json_path, expected_metrics)
    return expected_metrics


def score_source(
    model: PreTrainedModel | None,
    tokenizer: PreTrainedTokenizerBase | None,
    rows: Sequence[LabeledRow],
    name: str,
    batch_size: int,
    folder: Path,
    source: str,
    threshold: float | None = None,
    *,
    max_length: int = MAX_LENGTH,
    run_id: str | None = None,
    split_sha256: str | None = None,
    show_progress: bool | None = None,
) -> EvalMetrics:
    cached = check_cached_source(
        folder,
        source,
        rows,
        threshold,
        expected_run_id=run_id,
        split_sha256=split_sha256,
    )
    if cached is not None:
        return cached
    if model is None or tokenizer is None:
        raise ValueError(f"Model and tokenizer are required to score uncached source {source!r}")

    texts = [r["text"] for r in rows]
    ids: NDArray[np.int64] = np.asarray([r["id"] for r in rows], dtype=np.int64)
    labels: NDArray[np.int64] = np.asarray([r["label"] for r in rows], dtype=np.int64)
    scores, truncated = predict_scores(
        model,
        tokenizer,
        texts,
        name,
        batch_size,
        max_length=max_length,
        show_progress=show_progress,
    )
    if source == "validation" and threshold is None:
        chosen = choose_threshold(labels, scores)
    elif threshold is None:
        raise ValueError("Supply the frozen validation threshold")
    else:
        chosen = float(threshold)

    result = compute_metrics(labels, scores, chosen)
    result["truncated"] = truncated
    meta = ScoreCacheMeta(
        run_id=run_id or "",
        source=source,
        split_sha256=split_sha256 or "",
        ids_sha256=hash_int_array(ids),
        labels_sha256=hash_int_array(labels),
        runtime=runtime_info(),
    )
    result["meta"] = meta

    folder.mkdir(parents=True, exist_ok=True)
    npz_path = source_scores_path(folder, source)
    temp_npz = folder / f".{source}.tmp.npz"
    np.savez(
        temp_npz,
        ids=ids,
        labels=labels,
        scores=scores,
        truncated=np.asarray(truncated, dtype=np.int64),
        meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
    )
    temp_npz.replace(npz_path)
    save_json(source_metrics_path(folder, source), result)
    return result


@torch.inference_mode()
def benchmark(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    name: str,
    max_length: int = MAX_LENGTH,
) -> LatencyStats:
    if len(texts) <= 20:
        raise ValueError(f"Latency benchmark needs more than 20 prompts, got {len(texts)}")
    model.eval()
    times: list[float] = []
    for text in texts[:220]:
        start = perf_counter()
        inputs = encode_batch(tokenizer, [text], name, max_length=max_length)
        score = float(model(**inputs).logits.softmax(dim=1)[0, 1].item())  # Wait for the GPU result.
        if not math.isfinite(score):
            raise FloatingPointError(f"Non-finite latency benchmark score for {name}")
        times.append((perf_counter() - start) * 1000.0)
    median, p95 = np.percentile(times[20:], [50, 95])
    return LatencyStats(median_ms=round(float(median), 3), p95_ms=round(float(p95), 3))
