"""Pinned datasets, leakage-free splits, stable IDs, and local path helpers."""
import hashlib
import json
import random
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, TypedDict

from datasets import Dataset, load_dataset, load_from_disk
from sklearn.model_selection import train_test_split

PRIMARY: Final[str] = "jayavibhav/prompt-injection"
PRIMARY_REV: Final[str] = "a5bd9869c16d22ffebda9fa91a13a759b8669bb6"
EXTERNAL: Final[str] = "deepset/prompt-injections"
EXTERNAL_REV: Final[str] = "4f61ecb038e9c3fb77e21034b22511b523772cdd"

BASELINE_SEED: Final[int] = 42
BASELINE_SIZES: Final[tuple[int, ...]] = (5000, 20000, 50000, 235420)
BASELINE_SOURCES: Final[tuple[str, ...]] = ("validation", "primary", "external")
EVAL_SOURCES: Final[tuple[str, ...]] = ("primary", "external")

LOCAL: Path = Path("artifacts")
RESULTS: Path = Path("results")

Label = Literal[0, 1]


class LabeledRow(TypedDict):
    id: int
    text: str
    label: Label


class SplitAudit(TypedDict):
    dataset: str
    revision: str
    seed: int
    raw: int
    empty: int
    test_overlap: int
    duplicate_copies: int
    conflicting_groups: int
    train: int
    validation: int
    train_positive: int
    validation_positive: int


class DataAudit(SplitAudit):
    split_sha256: str


class SplitData(TypedDict):
    groups: list[list[int]]
    validation: list[int]
    audit: SplitAudit


class ExternalAudit(TypedDict):
    dataset: str
    revision: str
    raw: int
    retained: int


def _local_root(local_dir: Path | None = None) -> Path:
    return local_dir if local_dir is not None else LOCAL


def splits_path(local_dir: Path | None = None) -> Path:
    return _local_root(local_dir) / "splits.json"


def train_cache_dir(local_dir: Path | None = None) -> Path:
    return _local_root(local_dir) / "train"


def data_audit_path(local_dir: Path | None = None) -> Path:
    return _local_root(local_dir) / "data.json"


def external_audit_path(local_dir: Path | None = None) -> Path:
    return _local_root(local_dir) / "external.json"


def baseline_run_dir(model: str, size: int, local_dir: Path | None = None) -> Path:
    return _local_root(local_dir) / model / str(size)


def fewshot_root_dir(local_dir: Path | None = None) -> Path:
    return _local_root(local_dir) / "fewshot"


def fewshot_run_dir(model: str, shots: int, seed: int, local_dir: Path | None = None) -> Path:
    return fewshot_root_dir(local_dir) / model / f"k{shots}" / f"seed-{seed}"


def source_metrics_path(folder: Path, source: str) -> Path:
    return folder / f"{source}.json"


def source_scores_path(folder: Path, source: str) -> Path:
    return folder / f"{source}.npz"


def save_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf-8", newline="\n")
    temp.replace(path)


def read_json(path: Path) -> dict[str, object]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return loaded


def parse_label(value: object, context: str = "") -> Label:
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        suffix = f" ({context})" if context else ""
        raise ValueError(f"Unexpected binary label {value!r}{suffix}")
    return 1 if value == 1 else 0


def text_key(text: str | None) -> bytes:
    # Compare normalized copies, but always feed the original text to the model.
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    return hashlib.sha256(" ".join(normalized.split()).encode()).digest()


def make_split(
    rows: Iterable[Mapping[str, object]],
    test_texts: Iterable[str | None],
    seed: int,
) -> SplitData:
    blocked: set[bytes] = {text_key(text) for text in test_texts}
    first: dict[bytes, tuple[int, Label]] = {}
    conflicts: set[bytes] = set()
    raw_count = empty = overlap = duplicates = 0
    for i, row in enumerate(rows):
        raw_count += 1
        raw_text = row["text"]
        text = raw_text if isinstance(raw_text, str) else ("" if raw_text is None else str(raw_text))
        label = parse_label(row["label"], f"training row {i}")
        if not text or not text.strip():
            empty += 1
            continue
        key = text_key(text)
        if key in blocked:
            overlap += 1
        elif key in first:
            duplicates += 1
            if first[key][1] != label:
                conflicts.add(key)
        else:
            first[key] = (i, label)

    # A conflicting group also loses its first representative.
    labels: dict[int, Label] = {i: label for key, (i, label) in first.items() if key not in conflicts}
    train_ids: list[int]
    valid_ids: list[int]
    train_ids, valid_ids = train_test_split(
        list(labels),
        test_size=0.1,
        random_state=seed,
        stratify=list(labels.values()),
    )
    groups: list[list[int]] = [[i for i in train_ids if labels[i] == label] for label in (0, 1)]
    audit: SplitAudit = {
        "dataset": PRIMARY,
        "revision": PRIMARY_REV,
        "seed": seed,
        "raw": raw_count,
        "empty": empty,
        "test_overlap": overlap,
        "duplicate_copies": duplicates,
        "conflicting_groups": len(conflicts),
        "train": len(train_ids),
        "validation": len(valid_ids),
        "train_positive": len(groups[1]),
        "validation_positive": sum(labels[i] for i in valid_ids),
    }
    return SplitData(groups=groups, validation=valid_ids, audit=audit)


def subset_ids(split: SplitData, size: int) -> list[int]:
    """Prefixes of the same shuffled class lists give nested stratified samples."""
    benign, attack = split["groups"]
    total = len(benign) + len(attack)
    if not 0 < size <= total:
        raise ValueError(f"Requested {size} rows from a pool of {total}")
    n_attack = round(size * len(attack) / total)
    ids = benign[:size - n_attack] + attack[:n_attack]
    random.Random(split["audit"]["seed"]).shuffle(ids)
    return ids


def split_fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_split_data(raw: Mapping[str, object], path: Path) -> SplitData:
    groups_raw = raw.get("groups")
    valid_raw = raw.get("validation")
    audit_raw = raw.get("audit")
    if (
        not isinstance(groups_raw, list)
        or len(groups_raw) != 2
        or not all(isinstance(g, list) and all(isinstance(i, int) and not isinstance(i, bool) for i in g) for g in groups_raw)
        or not isinstance(valid_raw, list)
        or not all(isinstance(i, int) and not isinstance(i, bool) for i in valid_raw)
        or not isinstance(audit_raw, dict)
    ):
        raise ValueError(f"Malformed split file {path}")
    audit: SplitAudit = {
        "dataset": str(audit_raw["dataset"]),
        "revision": str(audit_raw["revision"]),
        "seed": int(audit_raw["seed"]),
        "raw": int(audit_raw["raw"]),
        "empty": int(audit_raw["empty"]),
        "test_overlap": int(audit_raw["test_overlap"]),
        "duplicate_copies": int(audit_raw["duplicate_copies"]),
        "conflicting_groups": int(audit_raw["conflicting_groups"]),
        "train": int(audit_raw["train"]),
        "validation": int(audit_raw["validation"]),
        "train_positive": int(audit_raw["train_positive"]),
        "validation_positive": int(audit_raw["validation_positive"]),
    }
    return SplitData(groups=[list(groups_raw[0]), list(groups_raw[1])], validation=list(valid_raw), audit=audit)


def read_split(local_dir: Path | None = None) -> tuple[SplitData, str]:
    path = splits_path(local_dir)
    return _parse_split_data(read_json(path), path), split_fingerprint(path)


def validate_baseline_pool(split: SplitData) -> int:
    benign, attack = split["groups"]
    pool_size = len(benign) + len(attack)
    if pool_size != split["audit"]["train"]:
        raise ValueError(f"Split pool size {pool_size} does not match audit train count {split['audit']['train']}")
    if split["audit"]["revision"] == PRIMARY_REV and split["audit"]["seed"] == BASELINE_SEED:
        expected_full = max(BASELINE_SIZES)
        if pool_size != expected_full:
            raise ValueError(
                f"Expected full cleaned training pool of {expected_full} examples on the pinned split, found {pool_size}"
            )
    return pool_size


def prepare(seed: int = BASELINE_SEED, local_dir: Path | None = None) -> tuple[SplitData, str]:
    path = splits_path(local_dir)
    if not path.exists():
        ds = load_dataset(PRIMARY, revision=PRIMARY_REV)
        split = make_split(ds["train"], ds["test"]["text"], seed)
        train_dir = train_cache_dir(local_dir)
        train_dir.parent.mkdir(parents=True, exist_ok=True)
        ds["train"].save_to_disk(str(train_dir))
        save_json(path, split)
    split, fingerprint = read_split(local_dir)
    if split["audit"]["revision"] != PRIMARY_REV or split["audit"]["seed"] != seed:
        raise ValueError("Different split settings. Use a fresh project directory.")
    validate_baseline_pool(split)
    audit: DataAudit = {**split["audit"], "split_sha256": fingerprint}
    save_json(data_audit_path(local_dir), audit)
    print(audit)
    return split, fingerprint


def rows_at(dataset: Dataset, indices: Sequence[int]) -> list[LabeledRow]:
    selected = dataset.select(list(indices))
    rows: list[LabeledRow] = []
    for idx, row in zip(indices, selected):
        rows.append(
            LabeledRow(
                id=int(idx),
                text=str(row["text"]),
                label=parse_label(row["label"], f"row id {idx}"),
            )
        )
    return rows


def training_rows(indices: Sequence[int], local_dir: Path | None = None) -> list[LabeledRow]:
    dataset: Dataset = load_from_disk(str(train_cache_dir(local_dir)))
    return rows_at(dataset, indices)


def development(
    split: SplitData,
    size: int,
    smoke: bool = False,
    local_dir: Path | None = None,
) -> tuple[list[LabeledRow], list[LabeledRow]]:
    dataset: Dataset = load_from_disk(str(train_cache_dir(local_dir)))
    valid = split["validation"][:32] if smoke else split["validation"]
    return rows_at(dataset, subset_ids(split, size)), rows_at(dataset, valid)


def test_sources(
    split: SplitData,
    local_dir: Path | None = None,
) -> Iterator[tuple[str, list[LabeledRow]]]:
    """Called only after training. Never use these rows for threshold selection."""
    test = load_dataset(PRIMARY, revision=PRIMARY_REV, split="test")
    primary_rows: list[LabeledRow] = [
        LabeledRow(id=i, text=str(row["text"]), label=parse_label(row["label"], f"primary test row {i}"))
        for i, row in enumerate(test)
    ]
    yield "primary", primary_rows

    train: Dataset = load_from_disk(str(train_cache_dir(local_dir)))
    benign, attack = split["groups"]
    seen: set[bytes] = {text_key(text) for text in train.select(benign + attack + split["validation"])["text"]}
    external = load_dataset(EXTERNAL, revision=EXTERNAL_REV, split="train+test")
    kept: list[LabeledRow] = [
        LabeledRow(id=i, text=str(row["text"]), label=parse_label(row["label"], f"external row {i}"))
        for i, row in enumerate(external)
        if text_key(row["text"]) not in seen
    ]
    audit: ExternalAudit = {
        "dataset": EXTERNAL,
        "revision": EXTERNAL_REV,
        "raw": len(external),
        "retained": len(kept),
    }
    save_json(external_audit_path(local_dir), audit)
    yield "external", kept
