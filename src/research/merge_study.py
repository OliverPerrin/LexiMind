"""Budget-matched joint, specialist and merged LoRA study on book classification.

Question: once the cost of training the experts is counted, do specialists merged
with task arithmetic or TIES match one jointly trained adapter? The protocol and
fixed settings live in ``configs/research/merge_study.json``.

Tasks: BGC genre and topic (multi-label; publisher labels treated as complete, so
absent labels are negatives) and CR4 narrative emotion (a distribution over eight
categories from the annotators' answers). Thresholds, lexical regularisation and
merge settings are chosen on ``dev_select``; results are reported on ``dev_report``.
The test split stays sealed until ``test_sealed`` is set to false in the protocol.

    python scripts/research.py merge-study prepare
    python scripts/research.py merge-study lexical outputs/merge-study/v2
    python scripts/research.py merge-study run outputs/merge-study/v2 --device cuda --seeds 7
    python scripts/research.py merge-study report outputs/merge-study/v2 --output report.json
    python scripts/research.py merge-study evaluate outputs/merge-study/v2 --device cuda

``run`` skips finished runs and resumes a training run from its last checkpoint, so an
interrupted sweep continues with the same command.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.atomic import atomic_write
from src.utils.labels import format_book_input

from .book_fields import map_source_labels
from .book_partitions import group_overrides
from .builders.bgc_source import MEMBERS, records
from .builders.book_fields import jsonl_rows
from .io import file_hash, read_json

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/research/merge_study.json"
CHECKPOINT, CHECKPOINT_SECONDS = "checkpoint.pt", 120
# The code as it was when this process started; edits and pulls during a long sweep come later.
SOURCE_SHA256 = hashlib.sha256(
    "".join(
        f"{path.relative_to(ROOT)} {file_hash(path)}\n"
        for path in sorted((ROOT / "src").rglob("*.py"))
    ).encode()
).hexdigest()


def _git(*command: str) -> str | None:
    """Git's answer, or None if Git cannot say, for example in a copy without history."""
    done = subprocess.run(["git", *command], cwd=ROOT, capture_output=True, text=True)
    return None if done.returncode else done.stdout.strip()


COMMIT = _git("rev-parse", "HEAD")
CHANGES = _git("status", "--porcelain", "--", "src", "configs", "scripts")
SPLITS = ("train", "dev_select", "dev_report", "test")
MERGES = ("task_arithmetic", "ties")
PROTOCOL = ("tasks", "model", "training", "budget", "merge")
EVAL_BATCH = 64
LEXICAL_JOBS = 4  # All cores slowed tests sixfold and training by a third on shared machines.


# --------------------------------------------------------------------- data


def _unit(group: str) -> float:
    return int(hashlib.sha256(group.encode()).hexdigest(), 16) / 2**256


def _dev_half(group: str) -> str:
    return "dev_report" if int(hashlib.sha256(group.encode()).hexdigest(), 16) % 2 else "dev_select"


def _bgc_rows(config: dict, root: Path) -> tuple[dict[str, list[dict]], dict]:
    """Every BGC record in its duplicate-aware split, with closed-world genre/topic labels."""
    data = config["data"]
    archive = root / data["archive"]
    if file_hash(archive) != data["archive_sha256"]:
        raise ValueError("BGC archive differs from the pinned source")
    assignments = {row["record_id"]: row for row in jsonl_rows(root / data["assignments"])}
    overrides = group_overrides(jsonl_rows(root / data["components"]))
    mapping = read_json(root / data["mapping"])
    rows: dict[str, list[dict]] = {split: [] for split in SPLITS}
    counts = {"train": 0, "dev": 0, "test": 0, "quarantine": 0}
    with zipfile.ZipFile(archive) as source:
        for member_split, member in MEMBERS.items():
            with source.open(member) as stream:
                for number, record in enumerate(records(stream), 1):
                    assigned = assignments[f"bgc:{member_split}:{number}"]
                    component = overrides.get(assigned["group_id"])
                    split = component["proposed_split"] if component else assigned["proposed_split"]
                    group = component["component_id"] if component else assigned["group_id"]
                    if split is None:
                        counts["quarantine"] += 1
                        continue
                    counts[split] += 1
                    fields = map_source_labels(record["labels"], mapping)
                    row = {
                        "id": f"bgc:{member_split}:{number}",
                        "group": group,
                        "text": format_book_input(record["title"], record["body"]),
                    }
                    for task, spec in config["tasks"].items():
                        if spec["source"] == "bgc":
                            row[task] = fields[spec["facet"]]["positive"]
                    rows[_dev_half(group) if split == "dev" else split].append(row)
    if counts != data["expected_rows"]:
        raise ValueError(f"Split counts {counts} differ from {data['expected_rows']}")
    vocab = {
        task: sorted(mapping["facets"][spec["facet"]]["labels"])
        for task, spec in config["tasks"].items()
        if spec["source"] == "bgc"
    }
    return rows, vocab


def _cr4_rows(config: dict, root: Path) -> tuple[dict[str, list[dict]], dict]:
    """One row per passage and highlighted character, grouped by linked source documents."""
    spec = config["data"]["cr4"]
    path = root / spec["csv"]
    if hashlib.md5(path.read_bytes()).hexdigest() != spec["md5"]:
        raise ValueError(f"CR4 file differs from the provider MD5; download {spec['url']}")
    tasks = {t: s for t, s in config["tasks"].items() if s["source"] == "cr4"}
    conditions: dict[tuple[str, str], dict] = {}
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        while parent.setdefault(node, node) != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    passages: dict[str, str] = {}
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            if record["t0"] != "Yes":
                continue
            document = f"{record['workflow_name']}:{record['file_id']}"
            key = (record["subject_ids"], record["highlighted_char"])
            condition = conditions.setdefault(
                key,
                {
                    "passage": record["passage"],
                    "document": document,
                    **{task: Counter() for task in tasks},
                },
            )
            if condition["passage"] != record["passage"]:
                raise ValueError(f"CR4 condition {key} has more than one passage")
            for task, task_spec in tasks.items():
                label = record[task_spec["column"]]
                if label not in task_spec["labels"]:
                    raise ValueError(f"Unexpected {task_spec['column']} value: {label!r}")
                condition[task][label] += 1
            # Documents that share a passage or a subject belong to one group.
            for linked in (passages.setdefault(record["passage"], document), condition["document"]):
                parent[find(document)] = find(linked)
    rows: dict[str, list[dict]] = {split: [] for split in SPLITS}
    fractions = spec["split"]
    for (subject, character), condition in sorted(conditions.items()):
        group = "cr4-documents:" + find(condition["document"])
        position = _unit(group)
        if position < fractions["train"]:
            split = "train"
        elif position < fractions["train"] + fractions["dev"]:
            split = _dev_half(group)
        else:
            split = "test"
        row: dict = {
            "id": f"cr4:{subject}:{hashlib.sha256(character.encode()).hexdigest()[:12]}",
            "group": group,
            "text": f"Character: {character}\nPassage: {condition['passage']}",
        }
        for task, task_spec in tasks.items():
            row[task] = [condition[task][label] for label in task_spec["labels"]]
        rows[split].append(row)
    return rows, {task: list(task_spec["labels"]) for task, task_spec in tasks.items()}


def _support(rows: list[dict], task: str, spec: dict, labels: list[str]) -> dict:
    if spec["type"] == "multi_label":
        return {label: sum(label in row[task] for row in rows) for label in labels}
    majority = Counter(labels[int(np.argmax(row[task]))] for row in rows)
    return {label: majority[label] for label in labels}


def prepare(config: dict, root: Path = ROOT) -> dict:
    """Write each source's split rows and a summary with hashes and label support."""
    cache = root / config["data"]["cache"]
    cache.mkdir(parents=True, exist_ok=True)
    summary: dict = {"schema_version": 3, "study_id": config["study_id"], "sources": {}}
    vocabulary: dict[str, list[str]] = {}
    for source, builder in (("bgc", _bgc_rows), ("cr4", _cr4_rows)):
        rows, vocab = builder(config, root)
        vocabulary |= vocab
        summary["sources"][source] = {}
        for split, values in rows.items():
            content = "".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in values
            ).encode()
            digest = hashlib.sha256(content).hexdigest()
            expected = config["data"].get("rows_sha256", {}).get(source, {}).get(split, digest)
            if digest != expected:
                raise ValueError(f"{source} {split} rows differ from the pinned protocol rows")
            (cache / f"{source}_{split}.jsonl.gz").write_bytes(gzip.compress(content, 6))
            summary["sources"][source][split] = {
                "rows": len(values),
                "groups": len({row["group"] for row in values}),
                "sha256": digest,
                "support": {
                    task: _support(values, task, config["tasks"][task], labels)
                    for task, labels in vocab.items()
                },
            }
    summary["vocabulary"] = vocabulary
    (cache / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def load(config: dict, source: str, split: str, root: Path = ROOT) -> list[dict]:
    if split == "test" and config["evaluation"]["test_sealed"]:
        raise ValueError("The test split is sealed until the final study run")
    cache = root / config["data"]["cache"]
    content = gzip.decompress((cache / f"{source}_{split}.jsonl.gz").read_bytes())
    expected = read_json(cache / "summary.json")["sources"][source][split]["sha256"]
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Prepared {source} {split} rows changed; rerun prepare")
    return [json.loads(line) for line in content.splitlines()]


def vocabulary(config: dict, root: Path = ROOT) -> dict[str, list[str]]:
    vocab: dict[str, list[str]] = read_json(root / config["data"]["cache"] / "summary.json")[
        "vocabulary"
    ]
    return vocab


def targets(rows: list[dict], task: str, labels: list[str]) -> np.ndarray:
    """Boolean multi-label matrix, or annotator counts for a distribution task."""
    if rows and len(rows[0][task]) == len(labels) and all(type(v) is int for v in rows[0][task]):
        counts: np.ndarray = np.asarray([row[task] for row in rows], dtype=np.float64)
        return counts
    index = {label: i for i, label in enumerate(labels)}
    result: np.ndarray = np.zeros((len(rows), len(labels)), dtype=bool)
    for i, row in enumerate(rows):
        result[i, [index[label] for label in row[task]]] = True
    return result


# ------------------------------------------------------------------ metrics


def group_weights(groups: list[str], resamples: int, seed: int) -> np.ndarray:
    """Row weights for a bootstrap over groups; row 0 is the unweighted sample."""
    unique, inverse = np.unique(np.asarray(groups), return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=resamples)
    weights: np.ndarray = np.vstack([np.ones(len(groups)), counts[:, inverse]]).astype(np.float64)
    return weights


def _f1(
    predicted: np.ndarray, truth: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Micro-F1 and macro-F1 for each weight row."""
    with np.errstate(all="ignore"):  # macOS Accelerate raises spurious matmul FP flags.
        tp = weights @ (predicted & truth).astype(np.float64)
        fp = weights @ (predicted & ~truth).astype(np.float64)
        fn = weights @ (~predicted & truth).astype(np.float64)
        if not (np.isfinite(tp).all() and np.isfinite(fp).all() and np.isfinite(fn).all()):
            raise FloatingPointError("Nonfinite weighted confusion counts")
        micro = 2 * tp.sum(1) / (2 * tp.sum(1) + fp.sum(1) + fn.sum(1))
        macro = np.nanmean(2 * tp / (2 * tp + fp + fn), axis=1)
    return micro, macro


def _average_precision(scores: np.ndarray, hits: np.ndarray, by_row: np.ndarray) -> np.ndarray:
    """One label's average precision for each column of ``by_row``, the transposed weights.

    Precision only counts at thresholds that gain a positive. Summing the weight between those
    thresholds first leaves a few short running totals, where a running total over every row
    for every resample made the report ten times slower.
    """
    from scipy.sparse import csr_array

    # Tied scores form one threshold, as in scikit-learn's average precision.
    thresholds: np.ndarray = np.unique(scores[hits])
    precision: np.ndarray = np.full(by_row.shape[1], np.nan)
    if not len(thresholds):
        return precision

    def totals(rows: np.ndarray) -> np.ndarray:
        """Weight of ``rows`` that each threshold adds to the one above it, highest first."""
        above = np.asarray(np.searchsorted(thresholds, scores[rows], side="right"))
        step = len(thresholds) - above
        kept = step < len(thresholds)
        entries = (np.ones(kept.sum()), (step[kept], rows[kept]))
        added: np.ndarray = csr_array(entries, shape=(len(thresholds), len(scores))) @ by_row
        return added

    gained = totals(np.flatnonzero(hits))
    seen: np.ndarray = np.cumsum(totals(np.arange(len(scores))), axis=0)
    found: np.ndarray = np.cumsum(gained, axis=0)
    with np.errstate(all="ignore"):
        at_thresholds = np.divide(gained * found, seen, out=np.zeros_like(seen), where=seen > 0)
        precision = at_thresholds.sum(axis=0) / found[-1]
    return precision


def metrics(
    probs: np.ndarray,
    truth: np.ndarray,
    threshold: float,
    weights: np.ndarray,
    min_support: int = 1,
) -> dict:
    """Micro/macro-F1 and macro-AP for each weight row over labels with enough positives."""
    supported = truth.sum(axis=0) >= min_support
    probs, truth = probs[:, supported], truth[:, supported]
    micro, macro = _f1(probs >= threshold, truth, weights)
    by_row = np.ascontiguousarray(weights.T)
    precision = [
        _average_precision(probs[:, label], truth[:, label], by_row)
        for label in range(truth.shape[1])
    ]
    with np.errstate(all="ignore"):
        average_precision = np.nanmean(np.stack(precision, axis=1), axis=1)
    return {"micro_f1": micro, "macro_f1": macro, "macro_ap": average_precision}


def distribution_metrics(probs: np.ndarray, counts: np.ndarray, weights: np.ndarray) -> dict:
    """Accuracy and macro-F1 against a unique majority label, plus annotator agreement.

    Agreement is the share of annotators who chose the predicted category, over all rows.
    """
    predicted = probs.argmax(axis=1)
    majority = counts.argmax(axis=1)
    unique = (counts == counts.max(axis=1, keepdims=True)).sum(axis=1) == 1
    share = counts[np.arange(len(counts)), predicted] / counts.sum(axis=1)
    scoped = weights * unique
    classes = np.arange(counts.shape[1])
    hit = (predicted[:, None] == classes) & (majority[:, None] == classes)
    with np.errstate(all="ignore"):
        tp = scoped @ hit.astype(np.float64)
        fp = scoped @ ((predicted[:, None] == classes) & ~hit).astype(np.float64)
        fn = scoped @ ((majority[:, None] == classes) & ~hit).astype(np.float64)
        return {
            "accuracy": scoped @ (predicted == majority).astype(np.float64) / scoped.sum(axis=1),
            "macro_f1": np.nanmean(2 * tp / (2 * tp + fp + fn), axis=1),
            "agreement": weights @ share / weights.sum(axis=1),
        }


def select_threshold(
    probs: np.ndarray, truth: np.ndarray, grid: list[float], min_support: int = 1
) -> float:
    ones, supported = np.ones((1, len(truth))), truth.sum(axis=0) >= min_support
    probs, truth = probs[:, supported], truth[:, supported]
    scores = [_f1(probs >= t, truth, ones)[0][0] for t in grid]
    return float(grid[int(np.argmax(scores))])


def estimate(per_seed: list[np.ndarray]) -> dict:
    """Seed-mean estimate with a 95% interval; each array is the sample, then its resamples.

    One seed gives the group-bootstrap interval alone. With several, the standard error
    adds the seed variance to the bootstrap variance of the seed mean, with a t quantile,
    so an interval covers both new books and new training seeds. Contrasts pass per-seed
    differences computed on the same resamples, which keeps them paired.
    """
    stacked = np.stack(per_seed)
    points, average = stacked[:, 0], np.nanmean(stacked, axis=0)
    mean = float(points.mean())
    result: dict = {"mean": mean, "seeds": [float(value) for value in points]}
    if len(points) == 1:
        bounds = [float(np.nanpercentile(average[1:], q)) for q in (2.5, 97.5)]
        return result | {"ci95": bounds}
    from scipy.stats import t

    seed_sd = float(points.std(ddof=1))
    error = np.sqrt(np.nanvar(average[1:]) + seed_sd**2 / len(points))
    half = float(t.ppf(0.975, len(points) - 1) * error)
    return result | {"ci95": [mean - half, mean + half], "seed_sd": seed_sd}


def verdict(interval: list[float], margin: float) -> str:
    """How one arm compares with another, from the interval of their difference."""
    low, high = interval
    if low > 0:
        return "better"
    if low > -margin:
        return "matches"
    return "worse" if high < 0 else "inconclusive"


def primary_score(config: dict, probs: dict, rows: dict, vocab: dict) -> float:
    """Unweighted mean of the tasks' primary metrics, used to pick merge settings."""
    scores = []
    support = config["evaluation"]["min_label_support"]
    for task, spec in config["tasks"].items():
        truth = targets(rows[spec["source"]], task, vocab[task])
        ones = np.ones((1, len(truth)))
        if spec["type"] == "multi_label":
            values = metrics(probs[task], truth, 0.5, ones, support)
        else:
            values = distribution_metrics(probs[task], truth, ones)
        scores.append(values[spec["primary_metric"]][0])
    return float(np.mean(scores))


# --------------------------------------------------------------------- runs


def protocol_digest(config: dict, kind: str, root: Path = ROOT) -> str:
    """Identity of the settings and prepared rows a run depends on, equal across machines."""
    parts = ("tasks", "lexical") if kind == "lexical" else PROTOCOL
    sources = read_json(root / config["data"]["cache"] / "summary.json")["sources"]
    rows = {s: {name: v["sha256"] for name, v in splits.items()} for s, splits in sources.items()}
    value = {"rows": rows} | {part: config[part] for part in parts}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _provenance(config: dict, kind: str, root: Path) -> dict:
    return {
        "study_id": config["study_id"],
        "protocol_sha256": protocol_digest(config, kind, root),
        "source_sha256": SOURCE_SHA256,
        "commit": COMMIT,
        "uncommitted_code": None if CHANGES is None else bool(CHANGES),
    }


def _read_run(config: dict, path: Path, root: Path) -> dict:
    run: dict = read_json(path / "run.json")
    if run.get("protocol_sha256") != protocol_digest(config, run["kind"], root):
        raise ValueError(f"{path} was made under a different protocol or data preparation")
    return run


@contextmanager
def _new_run(path: Path) -> Iterator[Path]:
    """A directory that takes its final name only once the run has finished.

    An interrupted run leaves its training checkpoint behind for the next attempt.
    """
    partial = path.with_name(path.name + ".partial")
    partial.mkdir(parents=True, exist_ok=True)
    for left in partial.iterdir():
        if left.name != CHECKPOINT:
            shutil.rmtree(left) if left.is_dir() else left.unlink()
    yield partial
    partial.rename(path)
    (path / CHECKPOINT).unlink(missing_ok=True)


def _save_split(path: Path, split: str, probabilities: dict) -> None:
    # evaluate adds files to finished runs and skips those it finds, so none may be cut short.
    atomic_write(path / f"{split}.npz", lambda stream: np.savez_compressed(stream, **probabilities))


def _write_run(path: Path, result: dict, probabilities: dict[str, dict]) -> None:
    for split, arrays in probabilities.items():
        _save_split(path, split, arrays)
    (path / "run.json").write_text(json.dumps(result, indent=2) + "\n")


def _run_paths(output: Path) -> list[Path]:
    return sorted(
        path.parent
        for path in output.rglob("run.json")
        if not any(part.endswith(".partial") for part in path.parts)
    )


# ------------------------------------------------------------------ lexical


def _features(config: dict, source: str, splits: tuple[str, ...], root: Path):
    from sklearn.feature_extraction.text import TfidfVectorizer

    settings = config["lexical"]
    rows = {split: load(config, source, split, root) for split in ("train", *splits)}
    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        ngram_range=tuple(settings["ngram_range"]),
        min_df=settings["min_df"],
        max_features=settings["max_features"],
    )
    features = {"train": vectorizer.fit_transform([row["text"] for row in rows["train"]])}
    for split in splits:
        features[split] = vectorizer.transform([row["text"] for row in rows[split]])
    return rows, features


def _fit_lexical(spec: dict, c: float, features, truth: np.ndarray, jobs: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier

    if spec["type"] == "multi_label":
        model = OneVsRestClassifier(LogisticRegression(C=c, solver="liblinear"), n_jobs=jobs)
        return model.fit(features, truth)
    # Annotator counts become sample weights: a soft-label cross-entropy.
    row, label = np.nonzero(truth)
    return LogisticRegression(C=c, max_iter=2000).fit(
        features[row], label, sample_weight=truth[row, label]
    )


def lexical(config: dict, output: Path, root: Path = ROOT, jobs: int = LEXICAL_JOBS) -> dict:
    """TF-IDF logistic regression per task; C is chosen on dev_select. A finished run is kept."""
    if (output / "lexical" / "run.json").exists():
        return _read_run(config, output / "lexical", root)
    evaluation = config["evaluation"]
    splits = (evaluation["selection_split"], evaluation["report_split"])
    vocab = vocabulary(config, root)
    chosen: dict[str, float] = {}
    probabilities: dict[str, dict] = {split: {} for split in splits}
    with _new_run(output / "lexical") as path:
        for source in sorted({spec["source"] for spec in config["tasks"].values()}):
            rows, features = _features(config, source, splits, root)
            for task, spec in config["tasks"].items():
                if spec["source"] != source:
                    continue
                train, select = (
                    targets(rows[split], task, vocab[task]) for split in ("train", splits[0])
                )
                ones = np.ones((1, len(select)))
                best = None
                for c in config["lexical"]["C_grid"]:
                    model = _fit_lexical(spec, c, features["train"], train, jobs)
                    probs = model.predict_proba(features[splits[0]])
                    if spec["type"] == "multi_label":
                        support = evaluation["min_label_support"]
                        values = metrics(probs, select, 0.5, ones, support)
                    else:
                        values = distribution_metrics(probs, select, ones)
                    score = values[spec["primary_metric"]][0]
                    if best is None or score > best[0]:
                        best = (score, c, model)
                assert best is not None
                chosen[task] = best[1]
                for split in splits:
                    probs = best[2].predict_proba(features[split])
                    probabilities[split][task] = probs.astype(np.float32)
        result = {"kind": "lexical", "arm": "lexical", "tasks": list(chosen), "C": chosen}
        _write_run(path, result | _provenance(config, "lexical", root), probabilities)
    return result


def _predict_lexical(
    config: dict, run: dict, split: str, root: Path, jobs: int
) -> dict[str, np.ndarray]:
    """Refit each task at its chosen C and predict one more split."""
    vocab = vocabulary(config, root)
    result = {}
    for source in sorted({config["tasks"][task]["source"] for task in run["tasks"]}):
        rows, features = _features(config, source, (split,), root)
        for task in run["tasks"]:
            spec = config["tasks"][task]
            if spec["source"] == source:
                truth = targets(rows["train"], task, vocab[task])
                model = _fit_lexical(spec, run["C"][task], features["train"], truth, jobs)
                result[task] = model.predict_proba(features[split]).astype(np.float32)
    return result


# ------------------------------------------------------------------- neural


def _runtime(config: dict, device: str, root: Path):
    from hydra import compose, initialize_config_dir

    from src.data.tokenization import Tokenizer, TokenizerConfig
    from src.training.utils import prepare_training_runtime

    with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        cfg = compose(config_name="config", overrides=["training=book_lora", f"device={device}"])
    torch_device, snapshot = prepare_training_runtime(cfg)
    tokenizer = Tokenizer(
        TokenizerConfig(
            pretrained_model_name=str(snapshot), max_length=config["model"]["max_length"]
        )
    )
    return cfg, torch_device, snapshot, tokenizer


def build_base(config: dict, cfg, tokenizer, snapshot, seed: int, vocab: dict):
    """The pristine model and every task head, identical for all arms of one seed."""
    import torch

    from src.models.heads import ClassificationHead
    from src.training.utils import build_native_model

    model = build_native_model(cfg, tokenizer, num_emotions=0, num_topics=0, snapshot=snapshot)
    head = config["model"]["head"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for task, spec in config["tasks"].items():
            model.add_head(
                task,
                ClassificationHead(
                    cfg.model.d_model,
                    len(vocab[task]),
                    pooler=head["pooler"],
                    dropout=head["dropout"],
                    problem_type="multi_label" if spec["type"] == "multi_label" else "single_label",
                ),
            )
    return model


def attach(config: dict, cfg, model, seed: int, train_tasks: list[str]):
    """Shared LoRA on every listed encoder projection; only ``train_tasks`` heads adapt."""
    from src.models.adapters import LoRAConfig, attach_lora

    lora = config["model"]["lora"]
    paths = [
        f"encoder.layers.{layer}.{'self_attn' if target.startswith('W_') else 'ffn'}.{target}"
        for layer in range(cfg.model.num_encoder_layers)
        for target in lora["targets"]
    ]
    return attach_lora(
        model,
        shared_projections=paths,
        private_heads=[f"head_{task}" for task in train_tasks],
        config=LoRAConfig(
            rank=lora["rank"], alpha=lora["alpha"], dropout=lora["dropout"], seed=seed
        ),
    )


def _encode(tokenizer, rows: list[dict], max_length: int) -> list[list[int]]:
    ids = []
    for begin in range(0, len(rows), 1024):
        batch = tokenizer._tokenizer(
            [row["text"] for row in rows[begin : begin + 1024]],
            truncation=True,
            max_length=max_length,
        )
        ids.extend(batch["input_ids"])
    return ids


def _tokenizer_identity(tokenizer) -> str | None:
    """Everything that decides a text's token ids, or None for a tokenizer that cannot say."""
    import tokenizers

    backend = getattr(tokenizer._tokenizer, "backend_tokenizer", None)
    if backend is None:
        return None
    state = json.loads(backend.to_str())
    # Encoding sets these two as it goes; the caller's max_length is part of the cache key.
    del state["truncation"], state["padding"]
    content = json.dumps([tokenizers.__version__, state], sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()


def _token_ids(config: dict, tokenizer, source: str, split: str, rows: list[dict], root: Path):
    """Token ids for the rows ``load`` just checked, kept beside them for the next run.

    Tokenizing took most of the 26 seconds each book run spent starting on the RTX 4070 machine.
    """
    max_length = config["model"]["max_length"]
    identity = _tokenizer_identity(tokenizer)
    if identity is None:
        return _encode(tokenizer, rows, max_length)
    cache = root / config["data"]["cache"]
    content = read_json(cache / "summary.json")["sources"][source][split]["sha256"]
    key = hashlib.sha256(f"{content} {identity} {max_length}".encode()).hexdigest()
    path = cache / "tokens" / f"{source}_{split}-{key[:16]}.npz"
    try:
        with np.load(path) as saved:  # The archive's checksums catch a damaged file.
            tokens, lengths = saved["tokens"], saved["lengths"]
    except (OSError, ValueError, KeyError, EOFError, RuntimeError, zipfile.BadZipFile):
        ids = _encode(tokenizer, rows, max_length)
        lengths = np.array([len(row) for row in ids], dtype=np.int64)
        tokens = np.fromiter(chain.from_iterable(ids), dtype=np.int32, count=lengths.sum())
        path.parent.mkdir(exist_ok=True)
        partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
        with partial.open("wb") as file:
            np.savez(file, tokens=tokens, lengths=lengths)
        partial.replace(path)
    return np.split(tokens, np.cumsum(lengths)[:-1])


def _batch(ids, indices, pad: int, device):
    import torch

    width = -(-max(len(ids[i]) for i in indices) // 8) * 8
    tokens = torch.full((len(indices), width), pad, dtype=torch.long)
    for row, i in enumerate(indices):
        tokens[row, : len(ids[i])] = torch.tensor(ids[i])
    tokens = tokens.to(device)
    return tokens, tokens != pad


def _chunks(lengths: list[int], microbatch: int, max_length: int) -> list[range]:
    """Split a batch sorted by length into runs of similar texts, longest first.

    Each chunk holds at most as many padded tokens as ``microbatch`` texts of ``max_length``,
    so memory is bounded as before, but short texts share one pass. A pass costs about 50 ms
    of CPU time on the RTX 4070 machine however short its texts are.
    """
    chunks, end = [], len(lengths)
    while end:
        width = -(-lengths[end - 1] // 8) * 8
        size = min(end, max(1, microbatch * max_length // width))
        chunks.append(range(end - size, end))
        end -= size
    return chunks


def predict(config, model, ids, tasks, pad, device, batch_size) -> dict[str, np.ndarray]:
    """Sigmoid probabilities for multi-label tasks and softmax for distribution tasks."""
    import torch

    from src.models.multitask import MultiTaskModel

    model.eval()
    # Similar lengths share a batch, which cuts padding; results return in row order.
    order = np.argsort([len(row) for row in ids], kind="stable")
    outputs: dict[str, list] = {task: [] for task in tasks}
    with (
        torch.no_grad(),
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        for begin in range(0, len(ids), batch_size):
            tokens, mask = _batch(ids, order[begin : begin + batch_size], pad, device)
            encoded = model.encoder(
                tokens, mask=MultiTaskModel._expand_attention_mask(mask, device)
            )
            for task in tasks:
                logits = model.classify_encoded(task, encoded, mask).float()
                if config["tasks"][task]["type"] == "multi_label":
                    outputs[task].append(torch.sigmoid(logits).cpu().numpy())
                else:
                    outputs[task].append(torch.softmax(logits, dim=-1).cpu().numpy())
    inverse = np.argsort(order)
    return {task: np.concatenate(values)[inverse] for task, values in outputs.items()}


def _predict_split(
    config, model, tokenizer, tasks, split, device, batch_size, root, encoded: dict | None = None
) -> dict:
    """Predict one split; pass the same ``encoded`` dict again to reuse its token ids."""
    result: dict[str, np.ndarray] = {}
    encoded = {} if encoded is None else encoded
    for source in sorted({config["tasks"][task]["source"] for task in tasks}):
        if (source, split) not in encoded:
            rows = load(config, source, split, root)
            encoded[source, split] = _token_ids(config, tokenizer, source, split, rows, root)
        ids = encoded[source, split]
        source_tasks = [task for task in tasks if config["tasks"][task]["source"] == source]
        result |= predict(
            config, model, ids, source_tasks, tokenizer.pad_token_id, device, batch_size
        )
    return result


def plan(config: dict, stage: str) -> dict[str, dict]:
    """A stage's runs in dependency order, keyed ``budget/arm``.

    The primary stage is the four arms at the full budget. The secondary stage repeats
    them at a quarter of it, since expert training length changes how well experts merge,
    and adds a joint run whose label exposure per task equals the specialists'.
    """
    budget, tasks = config["budget"], list(config["tasks"])
    runs: dict[str, dict] = {}
    for name, updates in budget["specialist_updates"].items():
        if (name == "full") != (stage == "primary"):
            continue
        for task in tasks:
            pattern = [config["tasks"][task]["source"]]
            runs[f"{name}/{task}"] = {"tasks": [task], "updates": updates, "pattern": pattern}
        runs[f"{name}/joint"] = {
            "tasks": tasks,
            "updates": updates * len(tasks),
            "pattern": budget["joint_batch_pattern"],
        }
        for method in MERGES:
            runs[f"{name}/{method}"] = {"tasks": tasks, "method": method}
    if stage == "secondary":
        pattern = budget["matched_label_pattern"]
        runs["full/joint_matched_labels"] = {
            "tasks": tasks,
            "updates": budget["specialist_updates"]["full"] * len(pattern),
            "pattern": pattern,
        }
    return runs


def task_loss(kind: str, logits, truth):
    """Mean per-example negative log-likelihood, summed over the labels of a task.

    A mean over labels would divide genre gradients by 15 and topic gradients by 23.
    Joint training shares one Adam state across tasks, so emotion would then dominate it.
    """
    from torch.nn import functional as F

    if kind == "multi_label":
        losses = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
        return losses.sum(dim=1).mean()
    target = truth / truth.sum(dim=1, keepdim=True)
    return -(target * F.log_softmax(logits, dim=-1)).sum(dim=1).mean()


def _random_state(device) -> dict:
    """The generators that dropout draws from."""
    import torch

    state = {"cpu": torch.get_rng_state()}
    if device.type in ("cuda", "mps"):
        state[device.type] = getattr(torch, device.type).get_rng_state()
    return state


def _set_random_state(state: dict) -> None:
    import torch

    torch.set_rng_state(state["cpu"])
    for name in state.keys() - {"cpu"}:
        getattr(torch, name).set_rng_state(state[name])


def _save_checkpoint(path: Path, state: dict) -> None:
    import torch

    # An interruption, or a power cut, never leaves half a file under the final name.
    with path.with_suffix(".tmp").open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(path.with_suffix(".tmp"), path)


def _load_checkpoint(path: Path, identity: dict) -> dict | None:
    """The saved state of the same run, or None to start over."""
    import torch

    if not path.exists():
        return None
    try:
        state: dict = torch.load(path, map_location="cpu", weights_only=True)
        same = state["identity"] == identity
    except Exception as error:  # A damaged file must not block every later attempt.
        print(f"  ignoring an unreadable checkpoint: {error!r}", flush=True)
        return None
    if not same:
        print("  ignoring a checkpoint from another run or version of the code", flush=True)
    return state if same else None


def train(
    config: dict,
    arm: str,
    spec: dict,
    seed: int,
    device: str,
    output: Path,
    root: Path = ROOT,
    microbatch: int | None = None,
) -> dict:
    """One adapter trained for a fixed number of updates; no checkpoint selection."""
    import math

    import torch

    from src.models.multitask import MultiTaskModel

    tasks, updates, pattern = spec["tasks"], spec["updates"], spec["pattern"]
    if set(pattern) != {config["tasks"][task]["source"] for task in tasks}:
        raise ValueError(f"The batch pattern {pattern} must cover exactly the sources of {tasks}")
    training = config["training"]
    batch_size, microbatch = training["batch_size"], microbatch or training["microbatch"]
    if batch_size % microbatch:
        raise ValueError("The microbatch must divide the protocol batch size")
    cfg, torch_device, snapshot, tokenizer = _runtime(config, device, root)
    vocab = vocabulary(config, root)
    streams: dict[str, dict] = {}
    for source in sorted(set(pattern)):
        rows = load(config, source, "train", root)
        source_tasks = [task for task in tasks if config["tasks"][task]["source"] == source]
        streams[source] = {
            "ids": _token_ids(config, tokenizer, source, "train", rows, root),
            "order": [],
            "truth": {
                task: torch.from_numpy(targets(rows, task, vocab[task])).float()
                for task in source_tasks
            },
        }
    model = build_base(config, cfg, tokenizer, snapshot, seed, vocab)
    attach(config, cfg, model, seed, tasks)
    model.to(torch_device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=training["lr"],
        weight_decay=training["weight_decay"],
        fused=torch_device.type == "cuda",
    )
    warmup = max(1, round(training["warmup_fraction"] * updates))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(
            (step + 1) / warmup, max(0.0, (updates - step) / max(1, updates - warmup))
        ),
    )
    generator = torch.Generator().manual_seed(seed)
    batches = [pattern[step % len(pattern)] for step in range(updates)]
    curve = []

    def synchronize():
        if torch_device.type == "cuda":
            torch.cuda.synchronize()
        elif torch_device.type == "mps":
            torch.mps.synchronize()

    torch.manual_seed(seed)  # Dropout draws; LoRA and head initialisation are seeded above.
    model.train()
    running: dict[str, list[float]] = {task: [] for task in tasks}
    identity = {
        "protocol_sha256": protocol_digest(config, "neural", root),
        "run": [arm, seed, updates, microbatch, torch_device.type, *pattern],
        "source_sha256": SOURCE_SHA256,  # A run never mixes two versions of the code.
        "runtime_sha256": hashlib.sha256(str(cfg).encode()).hexdigest(),
    }
    first, seconds, resumed = 0, 0.0, 0
    trained = {name: p for name, p in model.named_parameters() if p.requires_grad}
    state = _load_checkpoint(output / CHECKPOINT, identity)
    if state is not None:
        with torch.no_grad():
            for name, parameter in trained.items():
                parameter.copy_(state["parameters"][name])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        generator.set_state(state["generator"])
        for source, order in state["orders"].items():
            streams[source]["order"] = order
        first, seconds, resumed = state["step"], state["seconds"], state["resumed"] + 1
        curve, running = state["curve"], state["running"]
        _set_random_state(state["random"])
        print(f"  resuming after update {first}/{updates}", flush=True)
    synchronize()
    started = saved = time.perf_counter()
    for step in range(first, updates):
        stream = streams[batches[step]]
        if len(stream["order"]) < batch_size:
            stream["order"].extend(torch.randperm(len(stream["ids"]), generator=generator).tolist())
        indices, stream["order"] = stream["order"][:batch_size], stream["order"][batch_size:]
        # Chunks of similar length need little padding and leave the batch gradient unchanged.
        indices.sort(key=lambda i: len(stream["ids"][i]))
        lengths = [len(stream["ids"][i]) for i in indices]
        seen: dict[str, list] = {task: [] for task in stream["truth"]}
        for members in _chunks(lengths, microbatch, config["model"]["max_length"]):
            chunk = [indices[i] for i in members]
            tokens, mask = _batch(stream["ids"], chunk, tokenizer.pad_token_id, torch_device)
            with torch.autocast(
                torch_device.type, dtype=torch.bfloat16, enabled=torch_device.type == "cuda"
            ):
                encoded = model.encoder(
                    tokens, mask=MultiTaskModel._expand_attention_mask(mask, torch_device)
                )
                losses = {
                    task: task_loss(
                        config["tasks"][task]["type"],
                        model.classify_encoded(task, encoded, mask).float(),
                        truth[chunk].to(torch_device),
                    )
                    * (len(chunk) / batch_size)
                    for task, truth in stream["truth"].items()
                }
            torch.stack(list(losses.values())).sum().backward()
            for task, loss in losses.items():
                seen[task].append(loss.detach())
        # One transfer per update: reading every chunk's loss made the GPU finish it first.
        chunks = torch.stack([torch.stack(values) for values in seen.values()]).tolist()
        for task, values in zip(seen, chunks, strict=True):
            value = sum(values)
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite {task} loss at update {step}")
            running[task].append(value)
        torch.nn.utils.clip_grad_norm_(parameters, training["max_grad_norm"])
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        if (step + 1) % 50 == 0 or step + 1 == updates:
            means = {task: float(np.mean(values)) for task, values in running.items() if values}
            curve.append({"update": step + 1, "train_loss": means})
            running = {task: [] for task in tasks}
            shown = "  ".join(f"{task} {value:.4f}" for task, value in means.items())
            print(f"  update {step + 1}/{updates}  {shown}", flush=True)
        if time.perf_counter() - saved >= CHECKPOINT_SECONDS or step + 1 == updates:
            synchronize()
            state = {
                "identity": identity,
                "step": step + 1,
                "seconds": seconds + time.perf_counter() - started,
                "resumed": resumed,
                "parameters": {name: p.detach().cpu() for name, p in trained.items()},
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
                "generator": generator.get_state(),
                "orders": {source: stream["order"] for source, stream in streams.items()},
                "curve": curve,
                "running": running,
                "random": _random_state(torch_device),
            }
            _save_checkpoint(output / CHECKPOINT, state)
            saved = time.perf_counter()
    synchronize()
    seconds += time.perf_counter() - started
    evaluation = config["evaluation"]
    probabilities = {
        split: _predict_split(
            config, model, tokenizer, tasks, split, torch_device, EVAL_BATCH, root
        )
        for split in (evaluation["selection_split"], evaluation["report_split"])
    }
    result = {
        "kind": "neural",
        "arm": arm,
        "tasks": tasks,
        "seed": seed,
        "updates": updates,
        "examples": updates * batch_size,
        "examples_by_source": {
            source: count * batch_size for source, count in Counter(batches).items()
        },
        "microbatch": microbatch,
        "train_seconds": seconds,
        "resumed": resumed,
        "device": torch.cuda.get_device_name(torch_device)
        if torch_device.type == "cuda"
        else torch_device.type,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "curve": curve,
        **_provenance(config, "neural", root),
    }
    torch.save(
        {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad},
        output / "adapter.pt",
    )
    _write_run(output, result, probabilities)
    return result


def _load_adapter(config, cfg, base, path: Path, tasks: list[str], seed: int):
    """A copy of the base holding one finished run's adapter and heads."""
    from copy import deepcopy

    import torch

    model = deepcopy(base)
    binding = attach(config, cfg, model, seed, tasks)
    state = torch.load(path / "adapter.pt", map_location="cpu", weights_only=True)
    if set(state) != {name for name, p in model.named_parameters() if p.requires_grad}:
        raise ValueError(f"{path} does not hold exactly the parameters trained for {tasks}")
    model.load_state_dict(state, strict=False)
    return model, binding


def _specialist_deltas(config, cfg, base, budget: Path, seed: int) -> list:
    from src.models.adapters import extract_effective_delta

    deltas = []
    for task in config["tasks"]:
        model, binding = _load_adapter(config, cfg, base, budget / task, [task], seed)
        deltas.append(extract_effective_delta(model, binding, task_id=task))
    return deltas


def merge(
    config: dict,
    arm: str,
    method: str,
    seed: int,
    device: str,
    budget: Path,
    output: Path,
    root: Path = ROOT,
) -> dict:
    """Merge one seed's specialists; density and scale are chosen on dev_select."""
    import torch

    from src.models.adapters import materialize_merge, merge_deltas

    tasks = list(config["tasks"])
    specialists = [_read_run(config, budget / task, root) for task in tasks]
    if any(
        run["tasks"] != [task] or run["seed"] != seed
        for run, task in zip(specialists, tasks, strict=True)
    ):
        raise ValueError("Merging needs one single-task specialist per study task, one seed")
    cfg, torch_device, snapshot, tokenizer = _runtime(config, device, root)
    vocab = vocabulary(config, root)
    base = build_base(config, cfg, tokenizer, snapshot, seed, vocab)
    deltas = _specialist_deltas(config, cfg, base, budget, seed)
    select_split, report_split = (
        config["evaluation"][name] for name in ("selection_split", "report_split")
    )
    rows = {
        source: load(config, source, select_split, root)
        for source in {spec["source"] for spec in config["tasks"].values()}
    }

    settings, best, searched = config["merge"][method], None, []
    model: Any = None
    encoded: dict = {}

    def predictions(shared, scale, split):
        # Candidates differ only in the shared weights, so one checked model serves them all.
        with torch.no_grad():
            for name, value in shared.items():
                model.get_parameter(name).copy_(base.get_parameter(name) + value * scale)
        return _predict_split(
            config, model, tokenizer, tasks, split, torch_device, EVAL_BATCH, root, encoded
        )

    for density in settings["densities"]:
        unit = merge_deltas(deltas, method=method, density=density)
        if model is None:
            model = materialize_merge(base, unit, private_tasks=tasks).to(torch_device)
        for scale in settings["scales"]:
            selected = predictions(unit.shared, scale, select_split)
            score = primary_score(config, selected, rows, vocab)
            searched.append({"density": density, "scale": scale, "score": score})
            print(f"  {method} density {density} scale {scale}: {score:.4f}", flush=True)
            if best is None or score > best[0]:
                best = (score, density, scale, unit.shared, selected)
    assert best is not None
    _, density, scale, shared, selected = best
    sources = sum((Counter(run["examples_by_source"]) for run in specialists), Counter())
    result = {
        "kind": "merged",
        "arm": arm,
        "tasks": tasks,
        "seed": seed,
        "method": method,
        "density": density,
        "scale": scale,
        "scale_at_grid_edge": scale in (min(settings["scales"]), max(settings["scales"])),
        "updates": sum(run["updates"] for run in specialists),
        "examples": sum(run["examples"] for run in specialists),
        "examples_by_source": dict(sources),
        "train_seconds": sum(run["train_seconds"] for run in specialists),
        "selection": searched,
        "selection_examples": len(searched) * sum(len(values) for values in rows.values()),
        **_provenance(config, "merged", root),
    }
    _write_run(
        output,
        result,
        {select_split: selected, report_split: predictions(shared, scale, report_split)},
    )
    return result


def sweep(
    config: dict,
    output: Path,
    seeds: list[int],
    stage: str,
    device: str,
    root: Path = ROOT,
    microbatch: int | None = None,
) -> None:
    """Every run of a stage for each seed; finished runs are skipped, so it can be resumed."""
    if set(seeds) - {config["pilot_seed"], *config["seeds"]}:
        raise ValueError(f"Seeds must be the pilot {config['pilot_seed']} or {config['seeds']}")
    for seed in seeds:
        for arm, spec in plan(config, stage).items():
            path = output / f"seed-{seed}" / arm
            if (path / "run.json").exists():
                _read_run(config, path, root)
                print(f"seed {seed} {arm}: already finished", flush=True)
                continue
            print(f"seed {seed} {arm}", flush=True)
            with _new_run(path) as partial:
                if "method" in spec:
                    merge(config, arm, spec["method"], seed, device, path.parent, partial, root)
                else:
                    train(config, arm, spec, seed, device, partial, root, microbatch)


def evaluate(
    config: dict,
    output: Path,
    split: str,
    device: str,
    root: Path = ROOT,
    jobs: int = LEXICAL_JOBS,
) -> None:
    """Predict one more split with every finished run, without any retraining."""
    from src.models.adapters import materialize_merge, merge_deltas

    runtime = None
    encoded: dict = {}
    for path in _run_paths(output):
        run = _read_run(config, path, root)
        if (path / f"{split}.npz").exists():
            continue
        print(f"{path}: {split}", flush=True)
        if run["kind"] == "lexical":
            probabilities = _predict_lexical(config, run, split, root, jobs)
        else:
            runtime = runtime or _runtime(config, device, root)
            cfg, torch_device, snapshot, tokenizer = runtime
            vocab = vocabulary(config, root)
            base = build_base(config, cfg, tokenizer, snapshot, run["seed"], vocab)
            if run["kind"] == "neural":
                model, _ = _load_adapter(config, cfg, base, path, run["tasks"], run["seed"])
            else:
                merged = merge_deltas(
                    _specialist_deltas(config, cfg, base, path.parent, run["seed"]),
                    method=run["method"],
                    density=run["density"],
                    scale=run["scale"],
                )
                model = materialize_merge(base, merged, private_tasks=run["tasks"])
            probabilities = _predict_split(
                config,
                model.to(torch_device),
                tokenizer,
                run["tasks"],
                split,
                torch_device,
                EVAL_BATCH,
                root,
                encoded,
            )
        _save_split(path, split, probabilities)


# ------------------------------------------------------------------- report


def _contrasts(config: dict, task: str) -> list[tuple[str, str]]:
    """Paired comparisons for one task; the first arm minus the second."""
    pairs = []
    for budget in config["budget"]["specialist_updates"]:
        pairs += [(f"{budget}/{method}", f"{budget}/joint") for method in MERGES]
        pairs += [(f"{budget}/{arm}", f"{budget}/{task}") for arm in (*MERGES, "joint")]
        pairs += [(f"{budget}/{arm}", "lexical") for arm in (task, "joint", *MERGES)]
    matched = "full/joint_matched_labels"
    return [*pairs, (matched, "full/joint"), *((f"full/{method}", matched) for method in MERGES)]


def _collect(config: dict, output: Path, root: Path) -> tuple[dict[str, dict], list[int], bool]:
    """Finished runs as arm -> seed -> (run, path); the pilot seed only ever stands alone."""
    found: dict[str, dict] = {}
    for path in _run_paths(output):
        run = _read_run(config, path, root)
        arm = found.setdefault(run["arm"], {})
        if run.get("seed") in arm:
            raise ValueError(f"Two runs of {run['arm']} for seed {run.get('seed')} in {output}")
        arm[run.get("seed")] = (run, path)
    seeds = {seed for arm in found.values() for seed in arm if seed is not None}
    pilot = seeds == {config["pilot_seed"]}
    if not pilot:
        seeds -= {config["pilot_seed"]}
        found = {
            arm: {seed: run for seed, run in runs.items() if seed != config["pilot_seed"]}
            for arm, runs in found.items()
        }
    return {arm: runs for arm, runs in found.items() if runs}, sorted(seeds), pilot


def _task_report(config: dict, task: str, runs: dict, seeds: list[int], split: str, data) -> dict:
    """One task's arms and paired contrasts on the same group resamples."""
    evaluation, spec = config["evaluation"], config["tasks"][task]
    support, primary = evaluation["min_label_support"], spec["primary_metric"]
    labels, truth, select_truth, weights = data
    entry: dict = {"rows": len(truth), "primary_metric": primary, "arms": {}, "contrasts": {}}
    if spec["type"] == "multi_label":
        entry["excluded_labels"] = [
            label for label, n in zip(labels, truth.sum(0), strict=True) if n < support
        ]
    scored: dict[str, dict] = {}
    for arm, by_seed in runs.items():
        thresholds = []
        for seed, (run, path) in sorted(by_seed.items(), key=lambda item: item[0] or 0):
            if task not in run["tasks"]:
                continue
            probs = np.load(path / f"{split}.npz")[task]
            if spec["type"] == "multi_label":
                select = np.load(path / f"{evaluation['selection_split']}.npz")[task]
                grid = evaluation["threshold_grid"]
                thresholds.append(select_threshold(select, select_truth, grid, support))
                values = metrics(probs, truth, thresholds[-1], weights, support)
            else:
                values = distribution_metrics(probs, truth, weights)
            scored.setdefault(arm, {})[seed] = values
        if arm in scored:
            entry["arms"][arm] = {
                "seeds_run": list(scored[arm]),
                "thresholds": thresholds,
                **{
                    name: estimate([values[name] for values in scored[arm].values()])
                    for name in next(iter(scored[arm].values()))
                },
            }
    if None in scored.get("lexical", {}):  # One deterministic fit pairs with every seed.
        scored["lexical"] = dict.fromkeys(seeds, scored["lexical"][None])
    for first, second in _contrasts(config, task):
        shared = [seed for seed in scored.get(first, {}) if seed in scored.get(second, {})]
        if not shared:
            continue
        differences = {
            name: [scored[first][seed][name] - scored[second][seed][name] for seed in shared]
            for name in scored[first][shared[0]]
        }
        contrast: dict = {"seeds_run": shared}
        contrast |= {name: estimate(values) for name, values in differences.items()}
        contrast["verdict"] = verdict(contrast[primary]["ci95"], evaluation["margin"])
        entry["contrasts"][f"{first} - {second}"] = contrast
    return entry


def _answer(config: dict, tasks: dict, split: str) -> dict:
    """Whether each merge matches the joint adapter on every task, per budget."""
    answer = {}
    for budget in config["budget"]["specialist_updates"]:
        for method in MERGES:
            name = f"{budget}/{method} - {budget}/joint"
            found = {
                task: entry["contrasts"][name]
                for task, entry in tasks.items()
                if name in entry["contrasts"]
            }
            if set(found) != set(config["tasks"]):
                continue
            verdicts = {task: contrast["verdict"] for task, contrast in found.items()}
            outcome = "inconclusive"
            if set(verdicts.values()) <= {"better", "matches"}:
                outcome = "matches joint"
            elif "worse" in verdicts.values():
                outcome = "does not match joint"
            complete = all(c["seeds_run"] == sorted(config["seeds"]) for c in found.values())
            answer[name] = {
                "tasks": verdicts,
                "outcome": outcome,
                "final": complete and split == "test",
            }
    return answer


def report(config: dict, output: Path, split: str | None = None, root: Path = ROOT) -> dict:
    """Seed-averaged results, paired arm contrasts, costs and the study's answer."""
    evaluation = config["evaluation"]
    split = split or evaluation["report_split"]
    vocab = vocabulary(config, root)
    runs, seeds, pilot = _collect(config, output, root)
    tasks: dict[str, dict] = {}
    for source in sorted({spec["source"] for spec in config["tasks"].values()}):
        rows = load(config, source, split, root)
        select_rows = load(config, source, evaluation["selection_split"], root)
        weights = group_weights(
            [row["group"] for row in rows],
            evaluation["bootstrap_resamples"],
            evaluation["bootstrap_seed"],
        )
        for task, spec in config["tasks"].items():
            if spec["source"] == source:
                truths = (targets(values, task, vocab[task]) for values in (rows, select_rows))
                data = (vocab[task], *truths, weights)
                tasks[task] = _task_report(config, task, runs, seeds, split, data)
    costs = {}
    for arm, by_seed in runs.items():
        if arm == "lexical":
            continue
        found = [run for run, _ in by_seed.values()]
        costs[arm] = {
            **{key: found[0][key] for key in ("updates", "examples", "examples_by_source")},
            "selection_examples": found[0].get("selection_examples", 0),
            "mean_train_seconds": float(np.mean([run["train_seconds"] for run in found])),
        }
        if found[0]["kind"] == "merged":
            costs[arm]["seeds_with_scale_at_grid_edge"] = [
                run["seed"] for run in found if run["scale_at_grid_edge"]
            ]
    return {
        "study_id": config["study_id"],
        "split": split,
        "pilot": pilot,
        "seeds": seeds,
        "margin": evaluation["margin"],
        "answer": _answer(config, tasks, split),
        "tasks": tasks,
        "costs": costs,
    }


# ---------------------------------------------------------------------- CLI


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=CONFIG)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("prepare", help="Build the BGC and CR4 splits")
    lexical_parser = actions.add_parser("lexical", help="Fit the tuned TF-IDF baselines")
    run_parser = actions.add_parser("run", help="Train and merge a stage; resumes when repeated")
    evaluate_parser = actions.add_parser("evaluate", help="Predict a split with finished runs")
    report_parser = actions.add_parser("report", help="Summarize a study directory")
    for command in (lexical_parser, run_parser, evaluate_parser, report_parser):
        command.add_argument(
            "study", type=Path, help="Study directory, e.g. outputs/merge-study/v2"
        )
    for command in (lexical_parser, evaluate_parser):
        command.add_argument(
            "--jobs",
            type=int,
            default=LEXICAL_JOBS,
            help="CPU processes for the TF-IDF fits; -1 takes every core (default: %(default)s)",
        )
    run_parser.add_argument("--stage", choices=["primary", "secondary"], default="primary")
    run_parser.add_argument("--seeds", type=int, nargs="+", help="Default: the five study seeds")
    run_parser.add_argument("--device", choices=["cuda", "mps"], required=True)
    run_parser.add_argument(
        "--microbatch", type=int, help="Memory bound: full-length texts per pass; divides the batch"
    )
    evaluate_parser.add_argument("--split", default="test", choices=SPLITS[1:])
    evaluate_parser.add_argument("--device", choices=["cuda", "mps"], required=True)
    report_parser.add_argument("--split", choices=SPLITS[1:], help="Default: dev_report")
    report_parser.add_argument("--output", type=Path, required=True)


def _print_report(summary: dict) -> None:
    def cell(value: dict) -> str:
        return f"{value['mean']:+.4f} [{value['ci95'][0]:+.4f}, {value['ci95'][1]:+.4f}]"

    for task, entry in summary["tasks"].items():
        metric = entry["primary_metric"]
        print(f"{task} ({metric}, {summary['split']})")
        for arm, values in entry["arms"].items():
            print(f"  {arm:28} {cell(values[metric])}")
        for name, values in entry["contrasts"].items():
            print(f"  {name:48} {cell(values[metric])}  {values['verdict']}")
    for name, value in summary["answer"].items():
        print(f"{name}: {value['outcome']}{'' if value['final'] else ' (provisional)'}")


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    config = read_json(args.config)
    if args.action == "prepare":
        for source, splits in prepare(config)["sources"].items():
            for split, value in splits.items():
                print(f"{source} {split}: {value['rows']} rows, sha256 {value['sha256']}")
    elif args.action == "lexical":
        print(json.dumps(lexical(config, args.study, jobs=args.jobs)))
    elif args.action == "run":
        seeds = args.seeds or config["seeds"]
        sweep(config, args.study, seeds, args.stage, args.device, microbatch=args.microbatch)
    elif args.action == "evaluate":
        evaluate(config, args.study, args.split, args.device, jobs=args.jobs)
    else:
        summary = report(config, args.study, args.split)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n")
        _print_report(summary)
    return 0
