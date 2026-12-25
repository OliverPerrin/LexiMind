"""Merge-study metrics, statistics and a whole miniature study on a tiny random model."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, f1_score

from src.models.encoder import TransformerEncoder
from src.models.multitask import MultiTaskModel
from src.research import merge_study
from src.research.merge_study import (
    CONFIG,
    _dev_half,
    distribution_metrics,
    estimate,
    evaluate,
    group_weights,
    lexical,
    load,
    metrics,
    plan,
    prepare,
    report,
    select_threshold,
    sweep,
    targets,
    task_loss,
    verdict,
)


@pytest.fixture
def predictions():
    rng = np.random.default_rng(3)
    truth = rng.random((400, 6)) < 0.15
    truth[:, 5] = False  # An unsupported label is skipped, not scored as zero.
    probs = np.clip(truth * 0.3 + rng.random(truth.shape) * 0.7, 0, 1)
    return probs, truth


def test_unweighted_metrics_match_scikit_learn(predictions):
    probs, truth = predictions
    result = metrics(probs, truth, 0.5, np.ones((1, len(truth))))
    supported = truth.any(axis=0)
    assert result["micro_f1"][0] == pytest.approx(
        f1_score(truth[:, supported], probs[:, supported] >= 0.5, average="micro")
    )
    assert result["macro_f1"][0] == pytest.approx(
        f1_score(truth[:, supported], probs[:, supported] >= 0.5, average="macro")
    )
    expected_ap = np.mean([average_precision_score(truth[:, j], probs[:, j]) for j in range(5)])
    assert result["macro_ap"][0] == pytest.approx(expected_ap)


def test_bootstrap_weights_duplicate_rows_like_a_resample(predictions):
    probs, truth = predictions
    groups = [str(i // 2) for i in range(len(truth))]
    weights = group_weights(groups, 20, seed=1)
    assert np.array_equal(weights[0], np.ones(len(truth)))
    assert (weights[1:].sum(axis=1) == len(truth)).all()
    assert (weights[:, ::2] == weights[:, 1::2]).all()  # Group members move together.
    resampled = np.repeat(np.arange(len(truth)), weights[3].astype(int))
    expected = metrics(probs[resampled], truth[resampled], 0.5, np.ones((1, len(resampled))))
    observed = metrics(probs, truth, 0.5, weights[3:4])
    for name in expected:
        assert observed[name][0] == pytest.approx(expected[name][0])


def test_threshold_selection_maximizes_micro_f1(predictions):
    probs, truth = predictions
    threshold = select_threshold(probs, truth, [0.3, 0.5, 0.7])
    scores = {
        t: metrics(probs, truth, t, np.ones((1, len(truth))))["micro_f1"][0]
        for t in (0.3, 0.5, 0.7)
    }
    assert threshold == max(scores, key=scores.get)


def test_intervals_include_seed_variance():
    rng = np.random.default_rng(0)
    resamples = rng.normal(0, 0.01, 2000)

    def seed(point):
        return np.r_[point, point + resamples]

    single = estimate([seed(0.5)])
    assert single["mean"] == 0.5 and "seed_sd" not in single
    assert np.subtract(*single["ci95"][::-1]) == pytest.approx(2 * 1.96 * 0.01, rel=0.05)
    agreeing = estimate([seed(0.5)] * 5)
    assert np.subtract(*agreeing["ci95"][::-1]) == pytest.approx(2 * 2.776 * 0.01, rel=0.05)
    spread = estimate([seed(value) for value in (0.46, 0.48, 0.5, 0.52, 0.54)])
    assert spread["seed_sd"] == pytest.approx(np.std([0.46, 0.48, 0.5, 0.52, 0.54], ddof=1))
    expected = 2 * 2.776 * np.sqrt(0.01**2 + spread["seed_sd"] ** 2 / 5)
    assert np.subtract(*spread["ci95"][::-1]) == pytest.approx(expected, rel=0.05)


def test_verdicts_follow_the_margin():
    assert verdict([0.001, 0.03], 0.02) == "better"
    assert verdict([-0.015, 0.03], 0.02) == "matches"
    assert verdict([-0.019, -0.001], 0.02) == "matches"
    assert verdict([-0.05, -0.001], 0.02) == "worse"
    assert verdict([-0.05, 0.03], 0.02) == "inconclusive"


def test_targets_and_dev_halves_are_deterministic():
    rows = [{"genre": ["romance"]}, {"genre": []}, {"genre": ["fantasy", "romance"]}]
    assert targets(rows, "genre", ["fantasy", "romance"]).tolist() == [
        [False, True],
        [False, False],
        [True, True],
    ]
    halves = {_dev_half(f"bgc-group:{i}") for i in range(20)}
    assert halves == {"dev_select", "dev_report"}
    assert _dev_half("bgc-group:7") == _dev_half("bgc-group:7")


def test_tied_scores_form_one_threshold_like_scikit_learn():
    truth = np.array([[1], [0], [1], [0], [1], [0]], dtype=bool)
    probs = np.array([[0.9], [0.9], [0.5], [0.5], [0.5], [0.1]])
    observed = metrics(probs, truth, 0.5, np.ones((1, 6)))["macro_ap"][0]
    assert observed == pytest.approx(average_precision_score(truth[:, 0], probs[:, 0]))


def test_resampled_average_precision_matches_scikit_learn_with_ties_and_absent_labels():
    rng = np.random.default_rng(11)
    truth = rng.random((90, 4)) < [0.3, 0.1, 0.03, 0.5]
    probs = np.round(rng.random(truth.shape) * 0.6 + truth * 0.3, 1)  # Many tied scores.
    weights = group_weights([str(i // 3) for i in range(len(truth))], 60, seed=2)
    observed = metrics(probs, truth, 0.5, weights)["macro_ap"]
    missing = 0
    for row, value in zip(weights, observed, strict=True):
        # A resample can lose every positive of a rare label, which then leaves its average.
        kept = [j for j in range(truth.shape[1]) if row[truth[:, j]].sum()]
        missing += len(kept) < truth.shape[1]
        expected = [
            average_precision_score(truth[:, j], probs[:, j], sample_weight=row) for j in kept
        ]
        assert value == pytest.approx(np.mean(expected), abs=1e-12)
    assert missing


def test_distribution_metrics_score_unique_majorities_and_agreement():
    counts = np.array([[3, 0, 1], [1, 1, 0], [0, 2, 0], [0, 0, 4]], dtype=float)
    probs = np.array([[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1], [0.5, 0.2, 0.3]])
    result = distribution_metrics(probs, counts, np.ones((1, 4)))
    # Row 1 has tied majorities, so accuracy and F1 use rows 0, 2 and 3.
    assert result["accuracy"][0] == pytest.approx(2 / 3)
    expected_f1 = np.mean([f1_score([0, 1, 2], [0, 1, 0], average=None, labels=[0, 1, 2])])
    assert result["macro_f1"][0] == pytest.approx(expected_f1)
    assert result["agreement"][0] == pytest.approx(np.mean([3 / 4, 1 / 2, 1, 0]))
    assert targets([{"emotion": [3, 0, 1]}], "emotion", ["a", "b", "c"]).tolist() == [[3, 0, 1]]


def test_multi_label_loss_is_a_sum_so_label_count_does_not_shrink_gradients():
    logits = torch.zeros(4, 23, requires_grad=True)
    truth = torch.zeros(4, 23)
    truth[:, 0] = 1
    loss = task_loss("multi_label", logits, truth)
    mean = torch.nn.functional.binary_cross_entropy_with_logits(logits, truth)
    assert loss.item() == pytest.approx(23 * mean.item())
    counts = torch.tensor([[3.0, 1.0], [0.0, 2.0]])
    soft = task_loss("distribution", torch.zeros(2, 2), counts)
    assert soft.item() == pytest.approx(np.log(2))


def test_plan_matches_the_budget_and_the_label_exposure():
    config = json.loads(CONFIG.read_text())
    primary, secondary = plan(config, "primary"), plan(config, "secondary")
    assert list(primary) == [
        f"full/{arm}" for arm in ("genre", "topic", "emotion", "joint", "task_arithmetic", "ties")
    ]
    specialists = [primary[f"full/{task}"]["updates"] for task in config["tasks"]]
    assert primary["full/joint"]["updates"] == sum(specialists)
    assert secondary["quarter/joint"]["updates"] * 4 == primary["full/joint"]["updates"]
    # Every task sees as many labelled batches in the matched joint run as in its specialist.
    matched = secondary["full/joint_matched_labels"]
    assert sorted(matched["pattern"]) == ["bgc", "cr4"]
    assert matched["updates"] // len(matched["pattern"]) == specialists[0]


WORDS = {"genre": ("dragon", "murder"), "topic": ("recipe", "war"), "emotion": ("tears", "laugh")}


class StubTokenizer:
    pad_token_id = 0

    def _tokenizer(self, texts, truncation, max_length):
        vocabulary = [word for pair in WORDS.values() for word in pair]
        known = {word: 2 + i for i, word in enumerate(vocabulary)}
        return {"input_ids": [[known.get(w, 1) for w in t.split()][:max_length] for t in texts]}


def _synthetic(task_names, source, labels):
    rng = np.random.default_rng(5)
    rows = {}
    for split, size in (("train", 48), ("dev_select", 24), ("dev_report", 24), ("test", 24)):
        rows[split] = []
        for i in range(size):
            words = ["filler"] * int(rng.integers(1, 5))
            row = {"id": f"{source}:{split}:{i}", "group": f"{source}:{split}:{i // 2}"}
            for task in task_names:
                present = [bool(rng.integers(2)) for _ in WORDS[task]]
                words += [word for word, on in zip(WORDS[task], present, strict=True) if on]
                if source == "bgc":
                    row[task] = [label for label, on in zip(labels, present, strict=True) if on]
                else:
                    row[task] = [1 + 2 * present[0], 1 + 2 * present[1]]
            rows[split].append(row | {"text": " ".join(words)})
    return rows, {task: list(labels) for task in task_names}


@pytest.fixture
def study(tmp_path, monkeypatch):
    """The real protocol shrunk to two seeds, tiny budgets, synthetic rows and a tiny encoder."""
    config = json.loads(CONFIG.read_text())
    config["data"] = {"cache": str(tmp_path / "cache")}
    config["tasks"]["emotion"]["labels"] = ["a", "b"]
    config["model"]["lora"]["rank"] = 2
    config["training"] |= {"batch_size": 4, "microbatch": 2, "lr": 0.02}
    config["budget"]["specialist_updates"] = {"full": 8, "quarter": 2}
    config["merge"]["ties"] = {"densities": [0.2, 0.5], "scales": [0.5, 1.0]}
    config["merge"]["task_arithmetic"]["scales"] = [0.5, 1.0]
    config["seeds"] = [17, 29]
    config["lexical"] |= {"C_grid": [1, 4], "min_df": 1}
    config["evaluation"] |= {"bootstrap_resamples": 40, "min_label_support": 1}
    monkeypatch.setattr(
        merge_study, "_bgc_rows", lambda *_: _synthetic(("genre", "topic"), "bgc", ("a", "b"))
    )
    monkeypatch.setattr(
        merge_study, "_cr4_rows", lambda *_: _synthetic(("emotion",), "cr4", ("a", "b"))
    )
    cfg = SimpleNamespace(model=SimpleNamespace(d_model=16, num_encoder_layers=1))
    monkeypatch.setattr(
        merge_study, "_runtime", lambda *_: (cfg, torch.device("cpu"), None, StubTokenizer())
    )

    def tiny(*_, **__):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            encoder = TransformerEncoder(16, 16, 1, 2, 32, dropout=0.0, max_len=32, pad_token_id=0)
        return MultiTaskModel(encoder=encoder)

    monkeypatch.setattr("src.training.utils.build_native_model", tiny)
    prepare(config)
    return config, tmp_path / "study"


class CountingTokenizer(StubTokenizer):
    """A stub that describes itself like a fast tokenizer and counts the texts it encodes."""

    def __init__(self, version="1"):
        self.texts = 0
        stub, state = super()._tokenizer, {"truncation": None, "padding": None, "model": version}

        def encode(texts, truncation, max_length):
            self.texts += len(texts)
            state["truncation"] = max_length  # Fast tokenizers remember the last call.
            return stub(texts, truncation, max_length)

        encode.backend_tokenizer = SimpleNamespace(to_str=lambda: json.dumps(state))
        self._tokenizer = encode


def test_token_ids_are_reused_only_for_the_same_rows_tokenizer_and_length(study, tmp_path):
    config, _ = study
    rows = load(config, "bgc", "train")

    def ids(tokenizer, settings=config):
        found = merge_study._token_ids(settings, tokenizer, "bgc", "train", rows, merge_study.ROOT)
        return [list(row) for row in found]

    first, again = CountingTokenizer(), CountingTokenizer()
    expected = merge_study._encode(StubTokenizer(), rows, config["model"]["max_length"])
    assert ids(first) == expected and first.texts == len(rows)
    assert ids(first) == expected and first.texts == len(rows)
    assert ids(again) == expected and again.texts == 0

    other = CountingTokenizer("2")
    assert ids(other) == expected and other.texts == len(rows)
    shorter = deepcopy(config)
    shorter["model"]["max_length"] = 2
    assert ids(again, shorter) == [row[:2] for row in expected] and again.texts == len(rows)

    # Other prepared rows get their own file, and a damaged file is tokenized again.
    summary = tmp_path / "cache/summary.json"
    content = summary.read_text()
    changed = json.loads(content)
    changed["sources"]["bgc"]["train"]["sha256"] = "0" * 64
    summary.write_text(json.dumps(changed))
    fresh = CountingTokenizer()
    assert ids(fresh) == expected and fresh.texts == len(rows)
    summary.write_text(content)
    files = list((tmp_path / "cache/tokens").iterdir())
    assert len(files) == 4 and not [file for file in files if file.suffix != ".npz"]
    for file in files:
        whole = file.read_bytes()
        file.write_bytes(whole.replace(b"PK\x01\x02", b"PK\x01\x03") + b"\0")
    repaired = CountingTokenizer()
    assert ids(repaired) == expected and repaired.texts == len(rows)
    for file in files:
        damaged = bytearray(file.read_bytes())
        damaged[len(damaged) // 3] ^= 0xFF
        file.write_bytes(damaged)
    repaired = CountingTokenizer()
    assert ids(repaired) == expected and repaired.texts == len(rows)


def test_miniature_study_resumes_reloads_and_reports_paired_contrasts(study, monkeypatch):
    config, output = study
    lexical(config, output)
    sweep(config, output, [7, 17, 29], "primary", "cpu")
    sweep(config, output, [17, 29], "secondary", "cpu")
    runs = sorted(path.parent for path in output.rglob("run.json"))
    assert len(runs) == 1 + 3 * 6 + 2 * 7 and not list(output.rglob("*.partial"))

    # A repeated sweep trains nothing, and only the missing run is redone after an interruption.
    with monkeypatch.context() as patch:
        patch.setattr(merge_study, "_fit_lexical", lambda *_: pytest.fail("refitted"))
        lexical(config, output)
    trained = []
    original = merge_study.train
    monkeypatch.setattr(
        merge_study, "train", lambda *a, **k: trained.append(a[1]) or original(*a, **k)
    )
    interrupted = output / "seed-17/full/genre"
    before = np.load(interrupted / "dev_report.npz")["genre"]
    interrupted.rename(interrupted.with_name("genre.partial"))
    sweep(config, output, [7, 17, 29], "primary", "cpu")
    assert trained == ["full/genre"]
    assert np.array_equal(before, np.load(interrupted / "dev_report.npz")["genre"])

    # Reloaded adapters, rebuilt merges and refitted baselines reproduce the saved predictions.
    saved = {run: dict(np.load(run / "dev_report.npz")) for run in runs}
    for run in runs:
        (run / "dev_report.npz").unlink()
    evaluate(config, output, "dev_report", "cpu")
    for run, arrays in saved.items():
        again = np.load(run / "dev_report.npz")
        for task, values in arrays.items():
            np.testing.assert_allclose(again[task], values, atol=1e-6)

    summary = report(config, output)
    assert summary["seeds"] == [17, 29] and not summary["pilot"]
    costs = summary["costs"]
    assert costs["full/joint"]["examples"] == costs["full/ties"]["examples"] == 3 * 8 * 4
    assert costs["full/ties"]["selection_examples"] == 2 * 2 * (24 + 24)
    assert costs["full/joint"]["examples_by_source"] == {"bgc": 64, "cr4": 32}
    for task, entry in summary["tasks"].items():
        metric, arms = entry["primary_metric"], entry["arms"]
        assert arms["full/ties"]["seeds_run"] == [17, 29]
        paired = entry["contrasts"]["full/ties - full/joint"]
        assert paired[metric]["seeds"] == pytest.approx(
            np.subtract(arms["full/ties"][metric]["seeds"], arms["full/joint"][metric]["seeds"])
        )
        assert f"quarter/joint - quarter/{task}" in entry["contrasts"]
        assert "full/joint_matched_labels - full/joint" in entry["contrasts"]
        assert "full/joint - lexical" in entry["contrasts"]
    assert set(summary["answer"]) == {
        f"{budget}/{method} - {budget}/joint"
        for budget in ("full", "quarter")
        for method in ("task_arithmetic", "ties")
    }
    assert not any(value["final"] for value in summary["answer"].values())  # Not the test split.


def test_interrupted_training_resumes_exactly(study, monkeypatch):
    config, output = study
    config["model"]["lora"]["dropout"] = 0.3  # Resuming must also restore the dropout draws.
    spec = plan(config, "primary")["full/joint"]
    monkeypatch.setattr(merge_study, "CHECKPOINT_SECONDS", 0)

    def attempt(name, stop_at=None):
        calls, original = [], torch.nn.utils.clip_grad_norm_

        def clip(*args, **kwargs):
            calls.append(1)
            if len(calls) == stop_at:
                raise KeyboardInterrupt
            return original(*args, **kwargs)

        with monkeypatch.context() as patch, merge_study._new_run(output / name) as partial:
            patch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
            merge_study.train(config, "full/joint", spec, 17, "cpu", partial)
        return len(calls)

    assert attempt("whole") == spec["updates"]
    for _ in range(2):  # Stopped twice, both times in the middle of an update.
        with pytest.raises(KeyboardInterrupt):
            attempt("stopped", stop_at=6)
    assert attempt("stopped") == spec["updates"] - 2 * 5

    whole, stopped = (torch.load(output / name / "adapter.pt") for name in ("whole", "stopped"))
    assert whole.keys() == stopped.keys()
    assert all(torch.equal(whole[name], stopped[name]) for name in whole)
    runs = [json.loads((output / name / "run.json").read_text()) for name in ("whole", "stopped")]
    assert runs[0]["curve"] == runs[1]["curve"]
    assert [run["resumed"] for run in runs] == [0, 2]
    assert not list(output.rglob("checkpoint*"))


@pytest.mark.parametrize("change", ["seed", "source", "damage"])
def test_a_checkpoint_that_does_not_match_is_ignored(study, monkeypatch, change):
    config, output = study
    spec = plan(config, "primary")["full/genre"]
    with merge_study._new_run(output / "expected") as partial:
        merge_study.train(config, "full/genre", spec, 17, "cpu", partial)
    partial = output / "genre.partial"
    partial.mkdir()
    with monkeypatch.context() as patch, pytest.raises(OSError):
        patch.setattr(merge_study, "_write_run", lambda *_: (_ for _ in ()).throw(OSError))
        if change == "source":
            patch.setattr(merge_study, "SOURCE_SHA256", "other code")
        seed = 29 if change == "seed" else 17
        merge_study.train(config, "full/genre", spec, seed, "cpu", partial)
    assert (partial / "checkpoint.pt").exists()
    if change == "damage":
        content = (partial / "checkpoint.pt").read_bytes()
        (partial / "checkpoint.pt").write_bytes(content[: len(content) // 2])
    with merge_study._new_run(output / "genre") as path:
        merge_study.train(config, "full/genre", spec, 17, "cpu", path)
    first, second = (torch.load(output / name / "adapter.pt") for name in ("expected", "genre"))
    assert all(torch.equal(first[name], second[name]) for name in first)
    assert json.loads((output / "genre/run.json").read_text())["resumed"] == 0


def test_chunks_cover_the_batch_within_the_memory_bound_and_keep_the_gradient(study):
    lengths = [3, 9, 20, 40, 41, 100, 300, 512]
    chunks = merge_study._chunks(lengths, 1, 512)
    assert chunks[:2] == [range(7, 8), range(6, 7)] and len(chunks) < len(lengths)
    assert sorted(i for chunk in chunks for i in chunk) == list(range(8))
    assert all(len(c) * -(-lengths[c[-1]] // 8) * 8 <= 512 for c in chunks)
    assert merge_study._chunks([5] * 32, 8, 512) == [range(0, 32)]  # Short texts share one pass.

    config, output = study
    config["model"]["lora"]["dropout"] = config["model"]["head"]["dropout"] = 0.0
    config["model"]["max_length"] = 8  # One pass now holds one text or the whole batch of four.
    spec = plan(config, "primary")["full/joint"]
    adapters = []
    for microbatch in (1, 4):  # Without dropout, how a batch is split must not matter.
        with merge_study._new_run(output / f"chunk-{microbatch}") as partial:
            merge_study.train(config, "full/joint", spec, 17, "cpu", partial, microbatch=microbatch)
        adapters.append(torch.load(output / f"chunk-{microbatch}" / "adapter.pt"))
    for name, value in adapters[0].items():
        torch.testing.assert_close(value, adapters[1][name], atol=1e-4, rtol=1e-3)


def test_batched_predictions_return_in_row_order(study):
    config, _ = study
    cfg, device, _, tokenizer = merge_study._runtime(config, "cpu", None)
    vocab = {task: ["a", "b"] for task in config["tasks"]}
    model = merge_study.build_base(config, cfg, tokenizer, None, 17, vocab)
    ids = [[2, 1, 1, 1, 1, 1, 1, 1, 1], [3], [4, 1, 1, 1, 1], [5, 5], [2, 3, 4], [6]]
    batched = merge_study.predict(config, model, ids, ["genre", "emotion"], 0, device, 3)
    for task, values in batched.items():
        alone = [
            merge_study.predict(config, model, [row], [task], 0, device, 1)[task] for row in ids
        ]
        np.testing.assert_allclose(values, np.concatenate(alone), atol=1e-5)
        assert len(np.unique(values[:, 0].round(6))) == len(ids)  # Rows are distinguishable.


def test_sealed_test_split_and_changed_protocols_are_refused(study, monkeypatch):
    config, output = study
    with pytest.raises(ValueError, match="sealed"):
        load(config, "bgc", "test")
    lexical(config, output)
    changed = deepcopy(config)
    changed["lexical"]["C_grid"] = [2]
    with pytest.raises(ValueError, match="different protocol"):
        report(changed, output)
    with pytest.raises(ValueError, match="different protocol"):
        lexical(changed, output)
    with pytest.raises(ValueError, match="Seeds"):
        sweep(config, output, [3], "primary", "cpu")
    # Unsealing is a protocol edit, and existing runs then predict the split without retraining.
    config["evaluation"]["test_sealed"] = False

    def stopped(stream, **arrays):
        stream.write(b"half a file")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(merge_study.np, "savez_compressed", stopped)
        evaluate(config, output, "test", "cpu")
    evaluate(config, output, "test", "cpu")
    assert np.load(output / "lexical/test.npz").files
