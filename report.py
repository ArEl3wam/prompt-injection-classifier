"""Aggregate saved results, enforce completeness and integrity checks, and generate CSVs, summaries, and figures."""
from collections.abc import Mapping, Sequence
import csv
import math
from pathlib import Path
import statistics
import tempfile
from typing import Final

import numpy as np

from data import (
    BASELINE_SEED,
    BASELINE_SIZES,
    BASELINE_SOURCES,
    LOCAL,
    RESULTS,
    DataAudit,
    baseline_run_dir,
    data_audit_path,
    external_audit_path,
    fewshot_root_dir,
    read_json,
    read_split,
    save_json,
    source_metrics_path,
    source_scores_path,
    splits_path,
)
from evaluate import compute_metrics
from fewshot import (
    FEWSHOT_EFFECTIVE_BATCH,
    FEWSHOT_EPOCHS,
    FEWSHOT_LR,
    FEWSHOT_MAX_GRAD_NORM,
    FEWSHOT_SEEDS,
    FEWSHOT_SHOTS,
    FEWSHOT_SOURCES,
    FEWSHOT_THRESHOLD,
    FEWSHOT_WEIGHT_DECAY,
)
from models import MAX_LENGTH, MODELS
from train import TrainConfig, normalize_baseline_signature, normalize_fewshot_signature

BASELINE_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "model", "size", "seed", "epochs", "effective_batch", "lr", "weight_decay",
    "max_length", "precision", "split_sha256", "checkpoint", "revision",
    "torch", "transformers", "device", "train_seconds", "peak_mib", "microbatch",
    "source", "n", "threshold", "tp", "fp", "tn", "fn", "recall", "fpr",
    "accuracy_05", "precision_05", "recall_05", "f1_05", "macro_f1_05",
    "roc_auc", "average_precision", "truncated", "median_ms", "p95_ms",
)
FEWSHOT_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "model", "shots_per_class", "train_size", "seed", "source",
    "epochs", "effective_batch", "lr", "weight_decay", "max_length",
    "dtype", "max_grad_norm", "threshold", "split_sha256",
    "checkpoint", "revision", "torch", "transformers", "device",
    "train_seconds", "peak_mib", "microbatch",
    "n", "tp", "fp", "tn", "fn",
    "accuracy", "precision", "recall", "fpr", "f1", "macro_f1",
    "roc_auc", "average_precision", "truncated",
)
FEWSHOT_SUMMARY_METRICS: Final[tuple[str, ...]] = (
    "accuracy", "precision", "recall", "fpr", "f1", "roc_auc", "train_seconds",
)
FEWSHOT_SUMMARY_COLUMNS: Final[tuple[str, ...]] = (
    "source", "model", "shots_per_class", "train_size", "seeds",
    *(f"{metric}_{stat}" for metric in FEWSHOT_SUMMARY_METRICS for stat in ("mean", "std")),
)
COMPARISON_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "source", "model", "study", "train_size", "shots_per_class", "seeds",
    "f1_05_mean", "f1_05_std", "roc_auc_mean", "roc_auc_std",
    "fpr_05_mean", "fpr_05_std", "baseline_fpr_05_verified",
)

_BASELINE_RATE_FIELDS: Final[tuple[str, ...]] = (
    "recall", "fpr", "accuracy_05", "precision_05", "recall_05",
    "f1_05", "macro_f1_05", "roc_auc", "average_precision",
)
_FEWSHOT_RATE_FIELDS: Final[tuple[str, ...]] = (
    "accuracy", "precision", "recall", "fpr", "f1", "macro_f1", "roc_auc", "average_precision",
)
_KNOWN_BASELINE_JSONS: Final[frozenset[str]] = frozenset({
    "run.json", "training.json", "validation.json", "primary.json", "external.json",
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "eval_runtime.json",
})
_KNOWN_FEWSHOT_JSONS: Final[frozenset[str]] = frozenset({
    "run.json", "shots.json", "training.json", "status.json", "primary.json", "external.json",
})

RowDict = dict[str, object]


class ReportValidationError(ValueError):
    """Raised when saved local runs or CSV rows fail completeness or integrity checks."""

    def __init__(self, study: str, problems: Sequence[str]) -> None:
        self.study = study
        self.problems = list(problems)
        lines = [f"{study} report validation failed with {len(self.problems)} problem(s):"]
        lines.extend(f"  - {problem}" for problem in self.problems)
        super().__init__("\n".join(lines))


def _parse_int(value: object, field: str, ctx: str, problems: list[str]) -> int | None:
    if isinstance(value, bool):
        problems.append(f"{ctx}: {field} must be int, got bool {value!r}")
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return int(value.strip())
        except ValueError:
            pass
    problems.append(f"{ctx}: invalid or missing int {field}={value!r}")
    return None


def _parse_float(
    value: object,
    field: str,
    ctx: str,
    problems: list[str],
    *,
    required: bool = True,
) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            problems.append(f"{ctx}: missing required float {field}")
        return None
    if isinstance(value, bool):
        problems.append(f"{ctx}: {field} must be float, got bool {value!r}")
        return None
    try:
        out = float(value) if isinstance(value, (int, float, str)) else float("nan")
    except ValueError:
        problems.append(f"{ctx}: invalid float {field}={value!r}")
        return None
    if not math.isfinite(out):
        problems.append(f"{ctx}: non-finite float {field}={value!r}")
        return None
    return out


def _parse_str(value: object, field: str, ctx: str, problems: list[str]) -> str:
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{ctx}: missing required string {field}")
        return ""
    return value.strip()


def _expected_split_sha(local_dir: Path) -> str | None:
    if splits_path(local_dir).exists():
        _, sha = read_split(local_dir)
        return sha
    if data_audit_path(local_dir).exists():
        raw = read_json(data_audit_path(local_dir)).get("split_sha256")
        return raw if isinstance(raw, str) and raw else None
    return None


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: ("" if row.get(col) is None else row.get(col)) for col in fieldnames})


def _read_csv_rows(path: Path, expected_columns: Sequence[str]) -> tuple[list[RowDict], list[str]]:
    problems: list[str] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return [], [f"{path}: empty CSV file"]
        missing = [c for c in expected_columns if c not in reader.fieldnames]
        extra = [c for c in reader.fieldnames if c not in expected_columns]
        if missing:
            problems.append(f"{path}: missing required columns {missing}")
        if extra:
            problems.append(f"{path}: unexpected columns {extra}")
        rows: list[RowDict] = []
        for idx, raw in enumerate(reader, start=2):
            if None in raw:
                problems.append(f"{path} line {idx}: extra unaligned CSV values")
                continue
            rows.append({k: v for k, v in raw.items() if k is not None})
    return rows, problems


def _parse_common_row(
    raw: Mapping[str, object],
    model: str,
    ctx: str,
    rate_fields: Sequence[str],
    max_microbatch: int,
    problems: list[str],
) -> RowDict:
    """Validate and normalize fields shared between baseline and few-shot aggregate rows."""
    checkpoint = _parse_str(raw.get("checkpoint"), "checkpoint", ctx, problems)
    revision = _parse_str(raw.get("revision"), "revision", ctx, problems)
    if model in MODELS:
        exp_repo, exp_rev = MODELS[model]
        if checkpoint and checkpoint != exp_repo:
            problems.append(f"{ctx}: checkpoint={checkpoint!r}, expected {exp_repo!r}")
        if revision and revision != exp_rev:
            problems.append(f"{ctx}: revision={revision!r}, expected {exp_rev!r}")

    parsed: RowDict = {
        "checkpoint": checkpoint,
        "revision": revision,
        "split_sha256": _parse_str(raw.get("split_sha256"), "split_sha256", ctx, problems),
        "torch": _parse_str(raw.get("torch"), "torch", ctx, problems),
        "transformers": _parse_str(raw.get("transformers"), "transformers", ctx, problems),
        "device": _parse_str(raw.get("device"), "device", ctx, problems),
        "train_seconds": _parse_float(raw.get("train_seconds"), "train_seconds", ctx, problems),
        "peak_mib": _parse_float(raw.get("peak_mib"), "peak_mib", ctx, problems, required=False),
        "microbatch": _parse_int(raw.get("microbatch"), "microbatch", ctx, problems),
        "threshold": _parse_float(raw.get("threshold"), "threshold", ctx, problems),
        "n": _parse_int(raw.get("n"), "n", ctx, problems),
        "tp": _parse_int(raw.get("tp"), "tp", ctx, problems),
        "fp": _parse_int(raw.get("fp"), "fp", ctx, problems),
        "tn": _parse_int(raw.get("tn"), "tn", ctx, problems),
        "fn": _parse_int(raw.get("fn"), "fn", ctx, problems),
        "truncated": _parse_int(raw.get("truncated"), "truncated", ctx, problems),
    }

    ts = parsed["train_seconds"]
    if isinstance(ts, float) and ts < 0:
        problems.append(f"{ctx}: negative train_seconds={ts}")
    peak = parsed["peak_mib"]
    if isinstance(peak, float) and peak < 0:
        problems.append(f"{ctx}: negative peak_mib={peak}")
    mb = parsed["microbatch"]
    if isinstance(mb, int) and not 1 <= mb <= max_microbatch:
        problems.append(f"{ctx}: microbatch={mb} outside [1, {max_microbatch}]")
    trunc = parsed["truncated"]
    if isinstance(trunc, int) and trunc < 0:
        problems.append(f"{ctx}: negative truncated={trunc}")

    counts = (parsed["n"], parsed["tp"], parsed["fp"], parsed["tn"], parsed["fn"])
    if all(isinstance(c, int) for c in counts):
        n, tp, fp, tn, fn = (int(str(c)) for c in counts)
        if min(tp, fp, tn, fn) < 0 or n <= 0 or tp + fp + tn + fn != n:
            problems.append(f"{ctx}: invalid confusion counts n={n}, tp={tp}, fp={fp}, tn={tn}, fn={fn}")

    for field in rate_fields:
        val = _parse_float(raw.get(field), field, ctx, problems)
        if val is not None and not 0.0 <= val <= 1.0:
            problems.append(f"{ctx}: {field}={val} outside [0, 1]")
        parsed[field] = val
    return parsed


def _check_split_shas(
    study: str,
    split_shas: set[str],
    expected_split_sha256: str | None,
    problems: list[str],
) -> None:
    if len(split_shas) > 1:
        problems.append(f"Inconsistent split_sha256 values across {study} rows: {sorted(split_shas)}")
    elif len(split_shas) == 1 and expected_split_sha256 is not None:
        only_sha = next(iter(split_shas))
        if only_sha != expected_split_sha256:
            problems.append(f"{study} split_sha256 ({only_sha}) does not match local split ({expected_split_sha256})")


def collect_baseline_local(local_dir: Path) -> tuple[list[RowDict] | None, list[str]]:
    """Collect baseline rows from local artifacts. Returns (None, []) when no local baseline runs exist."""
    run_dirs: set[Path] = set()
    if local_dir.exists():
        for pattern in ("*/*/run.json", "*/*/validation.json", "*/*/training.json"):
            for found in local_dir.glob(pattern):
                if found.parent.parent.name != "fewshot":
                    run_dirs.add(found.parent)
    if not run_dirs:
        return None, []

    rows: list[RowDict] = []
    problems: list[str] = []
    valid_sizes = {str(s) for s in BASELINE_SIZES}

    for folder in sorted(run_dirs):
        model_dir, size_dir = folder.parent.name, folder.name
        ctx = f"{model_dir}/{size_dir}"
        if model_dir not in MODELS or size_dir not in valid_sizes:
            problems.append(f"{ctx}: unexpected baseline run directory")
        if (folder / "resume.pt").exists():
            problems.append(f"{ctx}: unfinished training checkpoint resume.pt still present")
        run_path, training_path = folder / "run.json", folder / "training.json"
        if not run_path.exists() or not training_path.exists():
            problems.append(f"{ctx}: missing run.json or training.json")
            continue

        try:
            run_data = read_json(run_path)
            training_data = read_json(training_path)
            normalize_baseline_signature(run_data)
        except Exception as exc:
            problems.append(f"{ctx}: invalid run.json or training.json ({exc})")
            continue

        if str(run_data.get("model")) != model_dir or str(run_data.get("size")) != size_dir:
            problems.append(f"{ctx}: folder path mismatches run.json model/size")
        if run_data.get("max_grad_norm") is not None:
            problems.append(f"{ctx}: unexpected baseline max_grad_norm={run_data.get('max_grad_norm')!r}")
        if run_data.get("shuffle_epochs") not in (None, False):
            problems.append(f"{ctx}: unexpected baseline shuffle_epochs={run_data.get('shuffle_epochs')!r}")

        for extra_json in sorted(folder.glob("*.json")):
            if extra_json.name not in _KNOWN_BASELINE_JSONS:
                problems.append(f"{ctx}: unexpected JSON artifact {extra_json.name}")

        base: RowDict = {**run_data, **training_data}
        for source in BASELINE_SOURCES:
            src_path = source_metrics_path(folder, source)
            if not src_path.exists():
                continue
            try:
                merged: RowDict = {**base, "source": source, **read_json(src_path)}
            except Exception as exc:
                problems.append(f"{ctx}/{source}: unreadable metrics JSON ({exc})")
                continue
            rows.append({col: merged.get(col) for col in BASELINE_CSV_COLUMNS})
    return rows, problems


def validate_baseline_rows(
    rows: Sequence[Mapping[str, object]],
    expected_split_sha256: str | None = None,
) -> tuple[list[RowDict], list[str]]:
    """Validate completeness (48 rows), uniqueness, settings, split identity, and metric finiteness."""
    problems: list[str] = []
    defaults = TrainConfig()
    max_size = max(BASELINE_SIZES)
    expected_keys = {(m, s, src) for m in MODELS for s in BASELINE_SIZES for src in BASELINE_SOURCES}
    seen_keys: set[tuple[str, int, str]] = set()
    split_shas: set[str] = set()
    thresholds_by_run: dict[tuple[str, int], dict[str, float]] = {}
    train_secs_by_run: dict[tuple[str, int], set[float]] = {}
    counts_by_source: dict[str, set[int]] = {}
    normalized: list[RowDict] = []

    for idx, raw in enumerate(rows):
        ctx = f"baseline row {idx + 1}"
        model = _parse_str(raw.get("model"), "model", ctx, problems)
        size = _parse_int(raw.get("size"), "size", ctx, problems)
        source = _parse_str(raw.get("source"), "source", ctx, problems)
        if model and size is not None and source:
            ctx = f"{model}/{size}/{source}"
            key = (model, size, source)
            if key in seen_keys:
                problems.append(f"{ctx}: duplicate baseline row")
            else:
                seen_keys.add(key)
            if key not in expected_keys:
                problems.append(f"{ctx}: unexpected baseline combination")

        seed = _parse_int(raw.get("seed"), "seed", ctx, problems)
        epochs = _parse_int(raw.get("epochs"), "epochs", ctx, problems)
        eff_batch = _parse_int(raw.get("effective_batch"), "effective_batch", ctx, problems)
        lr = _parse_float(raw.get("lr"), "lr", ctx, problems)
        wd = _parse_float(raw.get("weight_decay"), "weight_decay", ctx, problems)
        max_len = _parse_int(raw.get("max_length"), "max_length", ctx, problems)
        precision = _parse_str(raw.get("precision"), "precision", ctx, problems)

        if seed is not None and seed != BASELINE_SEED:
            problems.append(f"{ctx}: seed={seed}, expected {BASELINE_SEED}")
        if epochs is not None and epochs != defaults.epochs:
            problems.append(f"{ctx}: epochs={epochs}, expected {defaults.epochs}")
        if eff_batch is not None and eff_batch != defaults.effective_batch:
            problems.append(f"{ctx}: effective_batch={eff_batch}, expected {defaults.effective_batch}")
        if lr is not None and not math.isclose(lr, defaults.lr, rel_tol=1e-9):
            problems.append(f"{ctx}: lr={lr}, expected {defaults.lr}")
        if wd is not None and not math.isclose(wd, defaults.weight_decay, rel_tol=1e-9):
            problems.append(f"{ctx}: weight_decay={wd}, expected {defaults.weight_decay}")
        if max_len is not None and max_len != MAX_LENGTH:
            problems.append(f"{ctx}: max_length={max_len}, expected {MAX_LENGTH}")
        if precision and precision != defaults.precision:
            problems.append(f"{ctx}: precision={precision!r}, expected {defaults.precision!r}")

        common = _parse_common_row(raw, model, ctx, _BASELINE_RATE_FIELDS, defaults.effective_batch, problems)
        fpr = common["fpr"]
        if source == "validation" and isinstance(fpr, float) and fpr > 0.01 + 1e-12:
            problems.append(f"{ctx}: validation fpr={fpr} exceeds 0.01 ceiling")

        need_latency = size == max_size
        median_ms = _parse_float(raw.get("median_ms"), "median_ms", ctx, problems, required=need_latency)
        p95_ms = _parse_float(raw.get("p95_ms"), "p95_ms", ctx, problems, required=need_latency)
        if median_ms is not None and median_ms <= 0:
            problems.append(f"{ctx}: median_ms={median_ms} must be > 0")
        if p95_ms is not None and p95_ms <= 0:
            problems.append(f"{ctx}: p95_ms={p95_ms} must be > 0")

        sha = str(common["split_sha256"])
        if sha:
            split_shas.add(sha)
        if model and size is not None:
            if isinstance(common["threshold"], float) and source:
                thresholds_by_run.setdefault((model, size), {})[source] = common["threshold"]
            if isinstance(common["train_seconds"], float):
                train_secs_by_run.setdefault((model, size), set()).add(common["train_seconds"])
        if source and isinstance(common["n"], int):
            counts_by_source.setdefault(source, set()).add(common["n"])

        normalized.append({
            "model": model, "size": size, "seed": seed, "epochs": epochs,
            "effective_batch": eff_batch, "lr": lr, "weight_decay": wd,
            "max_length": max_len, "precision": precision, "source": source,
            "median_ms": median_ms, "p95_ms": p95_ms, **common,
        })

    for model, size, source in sorted(expected_keys - seen_keys):
        problems.append(f"Missing baseline combination: {model}/{size}/{source}")
    _check_split_shas("baseline", split_shas, expected_split_sha256, problems)

    for (model, size), src_t in sorted(thresholds_by_run.items()):
        val_t = src_t.get("validation")
        if val_t is None:
            continue
        for src in ("primary", "external"):
            other = src_t.get(src)
            if other is not None and not math.isclose(val_t, other, rel_tol=0.0, abs_tol=1e-12):
                problems.append(f"{model}/{size}: {src} threshold ({other}) differs from validation ({val_t})")
    for (model, size), secs in sorted(train_secs_by_run.items()):
        if len(secs) > 1:
            problems.append(f"{model}/{size}: inconsistent train_seconds across sources ({sorted(secs)})")
    for src, ns in sorted(counts_by_source.items()):
        if len(ns) > 1:
            problems.append(f"Inconsistent example count n for source {src!r}: {sorted(ns)}")

    source_rank = {src: i for i, src in enumerate(BASELINE_SOURCES)}
    normalized.sort(
        key=lambda r: (
            str(r["model"]),
            r["size"] if isinstance(r["size"], int) else -1,
            source_rank.get(str(r["source"]), 99),
        )
    )
    return normalized, problems


def plot_baseline_results(rows: Sequence[Mapping[str, object]], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    for source in ("primary", "external"):
        fig, (curve, cost) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
        for name, marker in zip(MODELS, ("o", "s", "^", "D")):
            group = sorted(
                (r for r in rows if r["source"] == source and r["model"] == name),
                key=lambda r: int(str(r["size"])),
            )
            if not group:
                continue
            x = [int(str(r["size"])) for r in group]
            curve.plot(x, [100.0 * float(str(r["recall"])) for r in group], marker=marker, label=name)
            curve.set_xscale("log")
            curve.set_xticks(x)
            curve.set_xticklabels([f"{v // 1000}K" if v >= 1000 else str(v) for v in x])
            curve.xaxis.set_minor_formatter(plt.NullFormatter())
            last = group[-1]
            cost.scatter(float(str(last["p95_ms"])), 100.0 * float(str(last["recall"])), s=65, marker=marker, label=name)
        curve.set(xlabel="Training examples", title="Learning curve")
        cost.set(xlabel="p95 latency per prompt (ms)", title="Largest training set")
        for ax in (curve, cost):
            ax.set_ylabel("Attack recall (%)")
            ax.grid(alpha=0.2)
        curve.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9)
        cost.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9)
        fig.suptitle(f"{source.capitalize()} test set | Thresholds chosen at ≤1% validation FPR")
        fig.savefig(output_dir / f"{source}.png", dpi=160)
        plt.close(fig)


def publish_baseline_report(
    local_dir: Path | None = None,
    results_dir: Path | None = None,
) -> list[RowDict]:
    """Validate and atomically publish baseline CSV, audits, and figures."""
    local_root = local_dir if local_dir is not None else LOCAL
    results_root = results_dir if results_dir is not None else RESULTS
    expected_sha = _expected_split_sha(local_root)

    local_rows, collect_problems = collect_baseline_local(local_root)
    from_local = local_rows is not None
    csv_path = results_root / "metrics.csv"

    if from_local:
        assert local_rows is not None
        rows, val_problems = validate_baseline_rows(local_rows, expected_split_sha256=expected_sha)
        problems = collect_problems + val_problems
    else:
        if not csv_path.exists():
            raise ReportValidationError("baseline", [f"No local baseline runs in {local_root} and no CSV at {csv_path}"])
        raw_csv, csv_problems = _read_csv_rows(csv_path, BASELINE_CSV_COLUMNS)
        rows, val_problems = validate_baseline_rows(raw_csv, expected_split_sha256=expected_sha)
        problems = csv_problems + val_problems

    if problems:
        raise ReportValidationError("baseline", problems)

    results_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=results_root, prefix=".report-baseline-") as stage_str:
        stage = Path(stage_str)
        staged: list[tuple[Path, Path]] = []

        if from_local:
            _write_csv(stage / "metrics.csv", BASELINE_CSV_COLUMNS, rows)
            staged.append((stage / "metrics.csv", csv_path))

            audit_local = data_audit_path(local_root)
            if audit_local.exists():
                audit_data = read_json(audit_local)
                if audit_data.get("split_sha256") != rows[0]["split_sha256"]:
                    raise ReportValidationError("baseline", ["artifacts/data.json split_sha256 disagrees with baseline rows"])
                save_json(stage / "data.json", audit_data)
                staged.append((stage / "data.json", results_root / "data.json"))
            elif splits_path(local_root).exists():
                split, sha = read_split(local_root)
                derived: DataAudit = {**split["audit"], "split_sha256": sha}
                save_json(stage / "data.json", derived)
                staged.append((stage / "data.json", results_root / "data.json"))

            if external_audit_path(local_root).exists():
                save_json(stage / "external.json", read_json(external_audit_path(local_root)))
                staged.append((stage / "external.json", results_root / "external.json"))

        plot_baseline_results(rows, stage)
        staged.append((stage / "primary.png", results_root / "primary.png"))
        staged.append((stage / "external.png", results_root / "external.png"))
        for src_file, dest_file in staged:
            src_file.replace(dest_file)

    mode = "local artifacts" if from_local else f"saved {csv_path} (CSV preserved unchanged)"
    print(f"Published baseline report from {mode}: {len(rows)} rows.")
    return rows


def collect_fewshot_local(local_dir: Path) -> tuple[list[RowDict] | None, list[str]]:
    """Collect few-shot rows from local artifacts/fewshot. Returns (None, []) when absent."""
    root = fewshot_root_dir(local_dir)
    if not root.exists():
        return None, []
    run_dirs: set[Path] = {
        found.parent for pattern in ("*/*/*/run.json", "*/*/*/status.json") for found in root.glob(pattern)
    }
    if not run_dirs:
        return None, []

    rows: list[RowDict] = []
    problems: list[str] = []
    valid_shots = {f"k{k}" for k in FEWSHOT_SHOTS}
    valid_seeds = {f"seed-{s}" for s in FEWSHOT_SEEDS}
    shot_ids_by_ks: dict[tuple[int, int], tuple[str, list[int], list[int], list[int]]] = {}
    nested_by_seed: dict[int, dict[int, tuple[set[int], set[int]]]] = {}

    for folder in sorted(run_dirs):
        model_dir, shots_dir, seed_dir = folder.parent.parent.name, folder.parent.name, folder.name
        ctx = f"fewshot/{model_dir}/{shots_dir}/{seed_dir}"
        if model_dir not in MODELS or shots_dir not in valid_shots or seed_dir not in valid_seeds:
            problems.append(f"{ctx}: unexpected few-shot run directory")
        for extra_json in sorted(folder.glob("*.json")):
            if extra_json.name not in _KNOWN_FEWSHOT_JSONS:
                problems.append(f"{ctx}: unexpected JSON artifact {extra_json.name}")

        status_path = folder / "status.json"
        if not status_path.exists():
            problems.append(f"{ctx}: missing status.json")
            continue
        status_data = read_json(status_path)
        if status_data.get("status") != "complete":
            problems.append(
                f"{ctx}: status={status_data.get('status')!r} at stage={status_data.get('stage', 'unknown')!r}: "
                f"{status_data.get('error', 'incomplete')}"
            )
            continue

        run_path, shots_path, training_path = folder / "run.json", folder / "shots.json", folder / "training.json"
        if not (run_path.exists() and shots_path.exists() and training_path.exists()):
            problems.append(f"{ctx}: missing run.json, shots.json, or training.json")
            continue

        try:
            run_data = read_json(run_path)
            shots_data = read_json(shots_path)
            training_data = read_json(training_path)
            normalize_fewshot_signature(run_data)
        except Exception as exc:
            problems.append(f"{ctx}: invalid run/shots/training JSON ({exc})")
            continue

        shots_val, seed_val = run_data.get("shots_per_class"), run_data.get("seed")
        if str(run_data.get("model")) != model_dir or f"k{shots_val}" != shots_dir or f"seed-{seed_val}" != seed_dir:
            problems.append(f"{ctx}: folder path mismatches run.json model/shots/seed")

        benign_raw, attack_raw, train_raw = shots_data.get("benign_ids"), shots_data.get("attack_ids"), shots_data.get("train_ids")
        if (
            isinstance(shots_val, int) and isinstance(seed_val, int)
            and isinstance(benign_raw, list) and isinstance(attack_raw, list) and isinstance(train_raw, list)
            and all(isinstance(i, int) and not isinstance(i, bool) for i in benign_raw + attack_raw + train_raw)
        ):
            b_ids, a_ids, t_ids = list(benign_raw), list(attack_raw), list(train_raw)
            if (
                len(b_ids) != shots_val or len(a_ids) != shots_val
                or len(set(b_ids)) != shots_val or len(set(a_ids)) != shots_val
                or set(b_ids) & set(a_ids) or set(t_ids) != set(b_ids) | set(a_ids)
                or len(t_ids) != 2 * shots_val
            ):
                problems.append(f"{ctx}: invalid balanced shot IDs in shots.json")
            prev = shot_ids_by_ks.get((shots_val, seed_val))
            if prev is None:
                shot_ids_by_ks[(shots_val, seed_val)] = (model_dir, b_ids, a_ids, t_ids)
            elif prev[1:] != (b_ids, a_ids, t_ids):
                problems.append(f"{ctx}: selected shot IDs differ from {prev[0]} for k={shots_val}, seed={seed_val}")
            nested_by_seed.setdefault(seed_val, {})[shots_val] = (set(b_ids), set(a_ids))
        else:
            problems.append(f"{ctx}: malformed shots.json")

        for source in FEWSHOT_SOURCES:
            src_path = source_metrics_path(folder, source)
            if not src_path.exists():
                continue
            try:
                m = read_json(src_path)
            except Exception as exc:
                problems.append(f"{ctx}/{source}: unreadable metrics JSON ({exc})")
                continue
            rows.append({
                "model": run_data.get("model"), "shots_per_class": shots_val,
                "train_size": run_data.get("train_size"), "seed": seed_val, "source": source,
                "epochs": run_data.get("epochs"), "effective_batch": run_data.get("effective_batch"),
                "lr": run_data.get("lr"), "weight_decay": run_data.get("weight_decay"),
                "max_length": run_data.get("max_length"), "dtype": run_data.get("precision"),
                "max_grad_norm": run_data.get("max_grad_norm"), "threshold": m.get("threshold"),
                "split_sha256": run_data.get("split_sha256"), "checkpoint": run_data.get("checkpoint"),
                "revision": run_data.get("revision"), "torch": run_data.get("torch"),
                "transformers": run_data.get("transformers"), "device": run_data.get("device"),
                "train_seconds": training_data.get("train_seconds"),
                "peak_mib": training_data.get("peak_mib"), "microbatch": training_data.get("microbatch"),
                "n": m.get("n"), "tp": m.get("tp"), "fp": m.get("fp"), "tn": m.get("tn"), "fn": m.get("fn"),
                "accuracy": m.get("accuracy_05"), "precision": m.get("precision_05"),
                "recall": m.get("recall_05"), "fpr": m.get("fpr"),
                "f1": m.get("f1_05"), "macro_f1": m.get("macro_f1_05"),
                "roc_auc": m.get("roc_auc"), "average_precision": m.get("average_precision"),
                "truncated": m.get("truncated"),
            })

    for seed_val, by_k in sorted(nested_by_seed.items()):
        ordered_ks = sorted(by_k)
        for small_k, large_k in zip(ordered_ks, ordered_ks[1:]):
            if not (by_k[small_k][0] <= by_k[large_k][0] and by_k[small_k][1] <= by_k[large_k][1]):
                problems.append(f"Few-shot seed={seed_val}: k={small_k} selection is not contained in k={large_k}")
    return rows, problems


def validate_fewshot_rows(
    rows: Sequence[Mapping[str, object]],
    expected_split_sha256: str | None = None,
) -> tuple[list[RowDict], list[str]]:
    """Validate exact 72-row completeness, uniqueness, protocol settings, split identity, and metric finiteness."""
    problems: list[str] = []
    expected_keys = {
        (m, k, s, src) for m in MODELS for k in FEWSHOT_SHOTS for s in FEWSHOT_SEEDS for src in FEWSHOT_SOURCES
    }
    seen_keys: set[tuple[str, int, int, str]] = set()
    split_shas: set[str] = set()
    counts_by_source: dict[str, set[int]] = {}
    train_secs_by_run: dict[tuple[str, int, int], set[float]] = {}
    normalized: list[RowDict] = []

    for idx, raw in enumerate(rows):
        ctx = f"fewshot row {idx + 1}"
        model = _parse_str(raw.get("model"), "model", ctx, problems)
        shots = _parse_int(raw.get("shots_per_class"), "shots_per_class", ctx, problems)
        train_size = _parse_int(raw.get("train_size"), "train_size", ctx, problems)
        seed = _parse_int(raw.get("seed"), "seed", ctx, problems)
        source = _parse_str(raw.get("source"), "source", ctx, problems)
        if model and shots is not None and seed is not None and source:
            ctx = f"{model}/k{shots}/seed-{seed}/{source}"
            key = (model, shots, seed, source)
            if key in seen_keys:
                problems.append(f"{ctx}: duplicate few-shot row")
            else:
                seen_keys.add(key)
            if key not in expected_keys:
                problems.append(f"{ctx}: unexpected few-shot combination")

        if shots is not None and train_size is not None and train_size != 2 * shots:
            problems.append(f"{ctx}: train_size={train_size}, expected {2 * shots}")

        epochs = _parse_int(raw.get("epochs"), "epochs", ctx, problems)
        eff_batch = _parse_int(raw.get("effective_batch"), "effective_batch", ctx, problems)
        lr = _parse_float(raw.get("lr"), "lr", ctx, problems)
        wd = _parse_float(raw.get("weight_decay"), "weight_decay", ctx, problems)
        max_len = _parse_int(raw.get("max_length"), "max_length", ctx, problems)
        dtype = _parse_str(raw.get("dtype"), "dtype", ctx, problems)
        grad_norm = _parse_float(raw.get("max_grad_norm"), "max_grad_norm", ctx, problems)

        if epochs is not None and epochs != FEWSHOT_EPOCHS:
            problems.append(f"{ctx}: epochs={epochs}, expected {FEWSHOT_EPOCHS}")
        if eff_batch is not None and eff_batch != FEWSHOT_EFFECTIVE_BATCH:
            problems.append(f"{ctx}: effective_batch={eff_batch}, expected {FEWSHOT_EFFECTIVE_BATCH}")
        if lr is not None and not math.isclose(lr, FEWSHOT_LR, rel_tol=1e-9):
            problems.append(f"{ctx}: lr={lr}, expected {FEWSHOT_LR}")
        if wd is not None and not math.isclose(wd, FEWSHOT_WEIGHT_DECAY, rel_tol=1e-9):
            problems.append(f"{ctx}: weight_decay={wd}, expected {FEWSHOT_WEIGHT_DECAY}")
        if max_len is not None and max_len != MAX_LENGTH:
            problems.append(f"{ctx}: max_length={max_len}, expected {MAX_LENGTH}")
        if dtype and dtype != "float32":
            problems.append(f"{ctx}: dtype={dtype!r}, expected 'float32'")
        if grad_norm is not None and not math.isclose(grad_norm, FEWSHOT_MAX_GRAD_NORM, rel_tol=1e-9):
            problems.append(f"{ctx}: max_grad_norm={grad_norm}, expected {FEWSHOT_MAX_GRAD_NORM}")

        common = _parse_common_row(raw, model, ctx, _FEWSHOT_RATE_FIELDS, FEWSHOT_EFFECTIVE_BATCH, problems)
        t_val = common["threshold"]
        if isinstance(t_val, float) and not math.isclose(t_val, FEWSHOT_THRESHOLD, rel_tol=0.0, abs_tol=1e-12):
            problems.append(f"{ctx}: threshold={t_val}, expected {FEWSHOT_THRESHOLD}")

        sha = str(common["split_sha256"])
        if sha:
            split_shas.add(sha)
        if source and isinstance(common["n"], int):
            counts_by_source.setdefault(source, set()).add(common["n"])
        if model and shots is not None and seed is not None and isinstance(common["train_seconds"], float):
            train_secs_by_run.setdefault((model, shots, seed), set()).add(common["train_seconds"])

        normalized.append({
            "model": model, "shots_per_class": shots, "train_size": train_size,
            "seed": seed, "source": source, "epochs": epochs, "effective_batch": eff_batch,
            "lr": lr, "weight_decay": wd, "max_length": max_len, "dtype": dtype,
            "max_grad_norm": grad_norm, **common,
        })

    for model, shots, seed, source in sorted(expected_keys - seen_keys):
        problems.append(f"Missing few-shot combination: {model}/k{shots}/seed-{seed}/{source}")
    _check_split_shas("fewshot", split_shas, expected_split_sha256, problems)

    for src, ns in sorted(counts_by_source.items()):
        if len(ns) > 1:
            problems.append(f"Inconsistent example count n for few-shot source {src!r}: {sorted(ns)}")
    for (model, shots, seed), secs in sorted(train_secs_by_run.items()):
        if len(secs) > 1:
            problems.append(f"{model}/k{shots}/seed-{seed}: inconsistent train_seconds across sources ({sorted(secs)})")

    source_rank = {src: i for i, src in enumerate(FEWSHOT_SOURCES)}
    normalized.sort(
        key=lambda r: (
            str(r["model"]),
            r["shots_per_class"] if isinstance(r["shots_per_class"], int) else -1,
            r["seed"] if isinstance(r["seed"], int) else -1,
            source_rank.get(str(r["source"]), 99),
        )
    )
    return normalized, problems


def summarize_fewshot_rows(rows: Sequence[Mapping[str, object]]) -> list[RowDict]:
    """Derive per-(source, model, shots) seed count, mean, and sample std from aggregate few-shot rows."""
    grouped: dict[tuple[str, str, int], list[Mapping[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["source"]), str(row["model"]), int(str(row["shots_per_class"]))), []).append(row)

    summary: list[RowDict] = []
    for source in FEWSHOT_SOURCES:
        for model in MODELS:
            for shots in FEWSHOT_SHOTS:
                bucket = grouped.get((source, model, shots), [])
                if not bucket:
                    continue
                entry: RowDict = {
                    "source": source,
                    "model": model,
                    "shots_per_class": shots,
                    "train_size": 2 * shots,
                    "seeds": len({int(str(r["seed"])) for r in bucket}),
                }
                for metric in FEWSHOT_SUMMARY_METRICS:
                    values = [float(str(r[metric])) for r in bucket]
                    entry[f"{metric}_mean"] = round(statistics.fmean(values), 6)
                    entry[f"{metric}_std"] = round(statistics.stdev(values), 6) if len(values) >= 2 else 0.0
                summary.append(entry)
    return summary


def plot_fewshot_results(summary_rows: Sequence[Mapping[str, object]], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lookup: dict[tuple[str, str, int], Mapping[str, object]] = {
        (str(r["source"]), str(r["model"]), int(str(r["shots_per_class"]))): r for r in summary_rows
    }
    models = list(MODELS)
    x = np.arange(len(models), dtype=np.float64)
    width = 0.25

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    for row_idx, source in enumerate(FEWSHOT_SOURCES):
        for col_idx, (metric, label) in enumerate((("f1", "F1 (threshold 0.5)"), ("roc_auc", "ROC-AUC"))):
            ax = axes[row_idx][col_idx]
            for shot_idx, shots in enumerate(FEWSHOT_SHOTS):
                means = [float(str(lookup[(source, m, shots)][f"{metric}_mean"])) for m in models]
                stds = [float(str(lookup[(source, m, shots)][f"{metric}_std"])) for m in models]
                ax.bar(
                    x + (shot_idx - 1) * width,
                    means,
                    width=width,
                    yerr=stds,
                    capsize=3,
                    label=f"{shots}-shot ({2 * shots} rows)",
                )
            ax.set_xticks(x)
            ax.set_xticklabels(models)
            ax.set_ylim(0.0, 1.05)
            ax.set_title(f"{source.capitalize()}: {label} (mean ± sample std)")
            ax.grid(axis="y", alpha=0.2)
            if row_idx == 0 and col_idx == 1:
                ax.legend(fontsize=8)
    fig.suptitle("Few-shot supervised fine-tuning (3 seeds, fixed 0.5 cutoff)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _verified_baseline_fpr_05(
    local_root: Path,
    model: str,
    size: int,
    source: str,
    expected_n: int,
    expected_f1_05: float,
    expected_roc_auc: float,
) -> float | None:
    npz_path = source_scores_path(baseline_run_dir(model, size, local_root), source)
    if not npz_path.exists():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            if not {"ids", "labels", "scores"} <= set(archive.files):
                return None
            ids = np.asarray(archive["ids"], dtype=np.int64)
            labels = np.asarray(archive["labels"], dtype=np.int64)
            scores = np.asarray(archive["scores"], dtype=np.float64)
        if len(ids) != expected_n or len(labels) != expected_n or len(scores) != expected_n or not np.isfinite(scores).all():
            return None
        recomputed = compute_metrics(labels, scores, 0.5)
        if not (
            math.isclose(recomputed["f1_05"], expected_f1_05, rel_tol=1e-7, abs_tol=1e-9)
            and math.isclose(recomputed["roc_auc"], expected_roc_auc, rel_tol=1e-7, abs_tol=1e-9)
        ):
            return None
        return float(recomputed["fpr"])
    except Exception:
        return None


def build_fewshot_baseline_comparison(
    fewshot_rows: Sequence[Mapping[str, object]],
    summary_rows: Sequence[Mapping[str, object]],
    local_root: Path,
    results_root: Path,
) -> list[RowDict] | None:
    """Compare few-shot fixed-0.5 metrics against verified baseline f1_05, roc_auc, and .npz fpr_05."""
    baseline_csv = results_root / "metrics.csv"
    if not baseline_csv.exists():
        return None
    raw_base, csv_problems = _read_csv_rows(baseline_csv, BASELINE_CSV_COLUMNS)
    base_rows, val_problems = validate_baseline_rows(raw_base)
    if csv_problems or val_problems or not base_rows:
        return None
    if str(fewshot_rows[0]["split_sha256"]) != str(base_rows[0]["split_sha256"]):
        return None
    fewshot_n = {str(r["source"]): int(str(r["n"])) for r in fewshot_rows}
    baseline_n = {str(r["source"]): int(str(r["n"])) for r in base_rows if str(r["source"]) in FEWSHOT_SOURCES}
    if fewshot_n != baseline_n:
        return None

    comparison: list[RowDict] = [
        {
            "source": r["source"], "model": r["model"], "study": "fewshot",
            "train_size": r["train_size"], "shots_per_class": r["shots_per_class"],
            "seeds": r["seeds"], "f1_05_mean": r["f1_mean"], "f1_05_std": r["f1_std"],
            "roc_auc_mean": r["roc_auc_mean"], "roc_auc_std": r["roc_auc_std"],
            "fpr_05_mean": r["fpr_mean"], "fpr_05_std": r["fpr_std"],
            "baseline_fpr_05_verified": "",
        }
        for r in summary_rows
    ]
    for r in base_rows:
        source = str(r["source"])
        if source not in FEWSHOT_SOURCES:
            continue
        model, size, n = str(r["model"]), int(str(r["size"])), int(str(r["n"]))
        f1_05, roc_auc = float(str(r["f1_05"])), float(str(r["roc_auc"]))
        fpr_05 = _verified_baseline_fpr_05(local_root, model, size, source, n, f1_05, roc_auc)
        comparison.append({
            "source": source, "model": model, "study": "baseline",
            "train_size": size, "shots_per_class": "", "seeds": 1,
            "f1_05_mean": round(f1_05, 6), "f1_05_std": "",
            "roc_auc_mean": round(roc_auc, 6), "roc_auc_std": "",
            "fpr_05_mean": round(fpr_05, 6) if fpr_05 is not None else "", "fpr_05_std": "",
            "baseline_fpr_05_verified": fpr_05 is not None,
        })
    return comparison


def _print_fewshot_summary(summary_rows: Sequence[Mapping[str, object]]) -> None:
    print("Few-shot summary (fixed 0.5 cutoff; mean ± sample std over seeds):")
    for r in summary_rows:
        print(
            f"  {r['source']:8s} {str(r['model']):11s} k={int(str(r['shots_per_class'])):2d} "
            f"(seeds={r['seeds']}): f1={float(str(r['f1_mean'])):.3f}±{float(str(r['f1_std'])):.3f} "
            f"auc={float(str(r['roc_auc_mean'])):.3f}±{float(str(r['roc_auc_std'])):.3f} "
            f"fpr={float(str(r['fpr_mean'])):.3f}±{float(str(r['fpr_std'])):.3f}"
        )


def publish_fewshot_report(
    local_dir: Path | None = None,
    results_dir: Path | None = None,
) -> tuple[list[RowDict], list[RowDict]]:
    """Validate and atomically publish few-shot CSV, derived summary table, figure, and optional comparison."""
    local_root = local_dir if local_dir is not None else LOCAL
    results_root = results_dir if results_dir is not None else RESULTS
    expected_sha = _expected_split_sha(local_root)

    local_rows, collect_problems = collect_fewshot_local(local_root)
    from_local = local_rows is not None
    csv_path = results_root / "fewshot.csv"

    if from_local:
        assert local_rows is not None
        rows, val_problems = validate_fewshot_rows(local_rows, expected_split_sha256=expected_sha)
        problems = collect_problems + val_problems
    else:
        if not csv_path.exists():
            raise ReportValidationError(
                "fewshot",
                [f"No local few-shot runs in {fewshot_root_dir(local_root)} and no CSV at {csv_path}"],
            )
        raw_csv, csv_problems = _read_csv_rows(csv_path, FEWSHOT_CSV_COLUMNS)
        rows, val_problems = validate_fewshot_rows(raw_csv, expected_split_sha256=expected_sha)
        problems = csv_problems + val_problems

    if problems:
        raise ReportValidationError("fewshot", problems)

    summary_rows = summarize_fewshot_rows(rows)
    comparison_rows = build_fewshot_baseline_comparison(rows, summary_rows, local_root, results_root)

    results_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=results_root, prefix=".report-fewshot-") as stage_str:
        stage = Path(stage_str)
        staged: list[tuple[Path, Path]] = []

        if from_local:
            _write_csv(stage / "fewshot.csv", FEWSHOT_CSV_COLUMNS, rows)
            staged.append((stage / "fewshot.csv", csv_path))

        _write_csv(stage / "fewshot_summary.csv", FEWSHOT_SUMMARY_COLUMNS, summary_rows)
        staged.append((stage / "fewshot_summary.csv", results_root / "fewshot_summary.csv"))

        plot_fewshot_results(summary_rows, stage / "fewshot.png")
        staged.append((stage / "fewshot.png", results_root / "fewshot.png"))

        if comparison_rows is not None:
            _write_csv(stage / "fewshot_comparison.csv", COMPARISON_CSV_COLUMNS, comparison_rows)
            staged.append((stage / "fewshot_comparison.csv", results_root / "fewshot_comparison.csv"))

        for src_file, dest_file in staged:
            src_file.replace(dest_file)

    mode = "local artifacts" if from_local else f"saved {csv_path} (CSV preserved unchanged)"
    print(f"Published few-shot report from {mode}: {len(rows)} rows, {len(summary_rows)} summary rows.")
    _print_fewshot_summary(summary_rows)
    if comparison_rows is not None:
        print(
            f"Wrote fixed-0.5 baseline comparison to {results_root / 'fewshot_comparison.csv'} "
            "(baseline uses 1 seed and 1-epoch lr=2e-5/batch=16; low-FPR calibrated benchmark remains separate)."
        )
    return rows, summary_rows
