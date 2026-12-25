import sys
import unittest

import pytest
import torch

from src.training.metrics import (
    calculate_bertscore,
    calculate_bleu,
    calculate_rouge,
    multilabel_f1,
    rouge_like,
    tune_per_class_thresholds,
)
from src.training.pcgrad import PCGrad


class TestMetrics(unittest.TestCase):
    def test_multilabel_f1(self):
        preds = torch.tensor([[1, 0, 1], [0, 1, 0]])
        targets = torch.tensor([[1, 0, 0], [0, 1, 1]])
        f1 = multilabel_f1(preds, targets)
        self.assertAlmostEqual(f1, 0.666666, places=5)

    def test_rouge_like(self):
        preds = ["hello world", "foo bar"]
        refs = ["hello there", "foo bar baz"]
        score = rouge_like(preds, refs)
        self.assertAlmostEqual(score, 0.583333, places=5)
        repeated = ["the cat and the dog"]
        self.assertEqual(rouge_like(repeated, repeated), 1.0)

    def test_calculate_bleu(self):
        preds = ["this is a test"]
        refs = ["this is a test"]
        score = calculate_bleu(preds, refs)
        self.assertAlmostEqual(score, 1.0, places=5)

        preds = ["this is a test"]
        refs = ["this is not a test"]
        score = calculate_bleu(preds, refs)
        # Precisions 1, 2/3, 0.05 and 0.1, times the brevity penalty exp(-1/4).
        self.assertAlmostEqual(score, 0.187131, places=5)


def test_threshold_tuning_matches_per_class_counts_and_first_tie():
    thresholds = [0.9, 0.1, 0.5, 0.3]
    generator = torch.Generator().manual_seed(9)
    logits = torch.randn(37, 9, generator=generator)
    labels = torch.randint(0, 2, logits.shape, generator=generator).float()
    labels[:, 0] = 0  # A class with no positives must get the first tied threshold.
    probabilities = logits.sigmoid()
    expected, best = [], []
    for column in range(logits.shape[1]):
        scores = []
        for threshold in thresholds:
            predicted = probabilities[:, column] >= threshold
            positives = labels[:, column] == 1
            tp = int((predicted & positives).sum())
            scores.append(2 * tp / max(int(predicted.sum() + positives.sum()), 1))
        expected.append(thresholds[scores.index(max(scores))])
        if (probabilities[:, column] >= expected[-1]).any() or positives.any():
            best.append(max(scores))
    actual, f1 = tune_per_class_thresholds(logits, labels, thresholds)
    assert actual == expected
    assert f1 == pytest.approx(sum(best) / len(best))


def test_threshold_tuning_zero_true_positives_keeps_a_candidate_threshold():
    # Zero precision and recall used to produce NaN and leave the default 0.5
    # in place even when it was outside the supplied candidates.
    thresholds, f1 = tune_per_class_thresholds(
        torch.tensor([[8.0, -8.0], [-8.0, 8.0]]),
        torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        [0.1, 0.3],
    )
    assert thresholds == [0.1, 0.1]
    assert f1 == 0


@pytest.mark.parametrize(
    ("package", "score"),
    [("rouge_score", calculate_rouge), ("bert_score", calculate_bertscore)],
)
def test_a_missing_scoring_package_is_an_error_not_a_score_of_zero(monkeypatch, package, score):
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ImportError):
        score(["same text"], ["same text"])


def test_pcgrad_conflict_rate_describes_one_step():
    weight = torch.nn.Parameter(torch.ones(2))
    pcgrad = PCGrad()
    opposed = {"a": weight.sum(), "b": -weight.sum()}
    aligned = {"a": weight.sum(), "b": 2 * weight.sum()}
    assert pcgrad.backward(opposed, [weight])["conflict_rate"] == 1
    assert pcgrad.backward(aligned, [weight])["conflict_rate"] == 0
