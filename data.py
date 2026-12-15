"""One fixed training pool and validation set shared by all four models."""
import hashlib
import json
import random
import unicodedata
from pathlib import Path

from datasets import load_dataset, load_from_disk
from sklearn.model_selection import train_test_split

PRIMARY = "jayavibhav/prompt-injection"
PRIMARY_REV = "a5bd9869c16d22ffebda9fa91a13a759b8669bb6"
EXTERNAL = "deepset/prompt-injections"
EXTERNAL_REV = "4f61ecb038e9c3fb77e21034b22511b523772cdd"
LOCAL = Path("artifacts")
RESULTS = Path("results")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf-8", newline="\n")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def text_key(text):
    # Compare normalized copies, but always feed the original text to the model.
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    return hashlib.sha256(" ".join(normalized.split()).encode()).digest()


def make_split(rows, test_texts, seed):
    blocked = {text_key(text) for text in test_texts}
    first, conflicts = {}, set()
    empty = overlap = duplicates = 0
    for i, row in enumerate(rows):
        text, label = row["text"], row["label"]
        if label not in (0, 1):
            raise ValueError(f"Unexpected training label at row {i}")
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
    labels = {i: label for key, (i, label) in first.items() if key not in conflicts}
    train, valid = train_test_split(list(labels), test_size=0.1, random_state=seed,
                                    stratify=list(labels.values()))
    groups = [[i for i in train if labels[i] == label] for label in (0, 1)]
    audit = dict(dataset=PRIMARY, revision=PRIMARY_REV, seed=seed, raw=len(rows),
                 empty=empty, test_overlap=overlap, duplicate_copies=duplicates,
                 conflicting_groups=len(conflicts), train=len(train), validation=len(valid),
                 train_positive=len(groups[1]), validation_positive=sum(labels[i] for i in valid))
    return dict(groups=groups, validation=valid, audit=audit)


def subset_ids(split, size):
    """Prefixes of the same shuffled class lists give nested stratified samples."""
    benign, attack = split["groups"]
    total = len(benign) + len(attack)
    if not 0 < size <= total:
        raise ValueError(f"Requested {size} rows from a pool of {total}")
    n = round(size * len(attack) / total)
    ids = benign[:size - n] + attack[:n]
    random.Random(split["audit"]["seed"]).shuffle(ids)
    return ids


def prepare(seed):
    path = LOCAL / "splits.json"
    if not path.exists():
        ds = load_dataset(PRIMARY, revision=PRIMARY_REV)
        split = make_split(ds["train"], ds["test"]["text"], seed)
        ds["train"].save_to_disk(str(LOCAL / "train"))
        save_json(path, split)
    split = read_json(path)
    if split["audit"]["revision"] != PRIMARY_REV or split["audit"]["seed"] != seed:
        raise ValueError("Different split settings. Use a fresh project directory.")
    audit = dict(split["audit"], split_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    save_json(RESULTS / "data.json", audit)
    print(audit)
    return split, audit["split_sha256"]


def rows_at(dataset, indices):
    return [dict(row, id=i) for i, row in zip(indices, dataset.select(indices))]


def development(split, size, smoke=False):
    dataset = load_from_disk(str(LOCAL / "train"))
    valid = split["validation"][:32] if smoke else split["validation"]
    return rows_at(dataset, subset_ids(split, size)), rows_at(dataset, valid)


def test_sources(split):
    """Called only after training. Never use these rows for threshold selection."""
    test = load_dataset(PRIMARY, revision=PRIMARY_REV, split="test")
    yield "primary", [dict(row, id=i) for i, row in enumerate(test)]

    train = load_from_disk(str(LOCAL / "train"))
    a, b = split["groups"]
    seen = {text_key(text) for text in train.select(a + b + split["validation"])["text"]}
    external = load_dataset(EXTERNAL, revision=EXTERNAL_REV, split="train+test")
    kept = [dict(row, id=i) for i, row in enumerate(external) if text_key(row["text"]) not in seen]
    save_json(RESULTS / "external.json", dict(dataset=EXTERNAL, revision=EXTERNAL_REV,
                                            raw=len(external), retained=len(kept)))
    yield "external", kept
