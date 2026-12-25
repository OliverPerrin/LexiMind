"""
Training and evaluation metrics for LexiMind.

Provides metric computation utilities for all task types: accuracy for topic
classification, multi-label F1 for emotion detection, and ROUGE/BLEU/BERTScore
for summarization quality assessment.

Author: Oliver Perrin
Date: December 2025
"""

from __future__ import annotations

from typing import Dict, List, Sequence, cast

import numpy as np
import torch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from ..models.losses import observed_label_mask


class ObservedMultilabelMetrics:
    """Mergeable observed-only counts; missing labels are never negatives.

    These scores describe the observed subset, not complete-label quality.
    Macro F1 includes classes with at least one observed target; classes with
    only true negatives receive zero F1. Empty observations yield zero scores
    and zero coverage, so the count must accompany any quality interpretation.
    """

    def __init__(self, predictions: torch.Tensor, labels: torch.Tensor, label_mask=None):
        mask = observed_label_mask(predictions, labels, label_mask)
        if predictions.dtype != torch.bool:
            raise ValueError("Multi-label metric predictions must be bool")
        gold = labels == 1
        # Transfer the sufficient statistics together, not one synchronization
        # for every count. Their size depends on labels, never epoch length.
        self.tp, self.fp, self.fn, self.observed = torch.stack(
            (
                (predictions & gold & mask).sum(dim=0),
                (predictions & ~gold & mask).sum(dim=0),
                (~predictions & gold & mask).sum(dim=0),
                mask.sum(dim=0),
            )
        ).cpu()
        self.positive = int((self.tp + self.fn).sum())
        self.total = labels.numel()

    def merge(self, other: ObservedMultilabelMetrics) -> None:
        if self.tp.shape != other.tp.shape:
            raise ValueError("Cannot merge metrics with different label dimensions")
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.observed += other.observed
        self.positive += other.positive
        self.total += other.total

    def compute(self) -> Dict[str, float]:
        tp, fp, fn = (float(value.sum()) for value in (self.tp, self.fp, self.fn))
        observed = float(self.observed.sum())
        per_class_f1 = 2 * self.tp / (2 * self.tp + self.fp + self.fn).clamp(min=1)
        classes = self.observed > 0
        return {
            "observed_micro_precision": tp / max(tp + fp, 1),
            "observed_micro_recall": tp / max(tp + fn, 1),
            "observed_micro_f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "observed_macro_f1": float(per_class_f1[classes].mean()) if classes.any() else 0.0,
            "label_coverage": observed / max(self.total, 1),
            "observed_label_count": observed,
            "observed_positive_count": float(self.positive),
            "observed_negative_count": observed - self.positive,
            "total_label_count": float(self.total),
        }


class MultilabelBatchMetrics(dict[str, float]):
    """Public batch metrics with sufficient counts for exact epoch aggregation."""

    def __init__(self, counts: ObservedMultilabelMetrics, *, summarize: bool = True):
        # Epoch aggregation uses the counts directly; only standalone batch
        # callers need the derived summary here.
        super().__init__(counts.compute() if summarize else {})
        self.counts = counts


def multilabel_f1(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    preds = predictions.float()
    gold = targets.float()
    true_positive = (preds * gold).sum(dim=1)
    precision = true_positive / (preds.sum(dim=1).clamp(min=1.0))
    recall = true_positive / (gold.sum(dim=1).clamp(min=1.0))
    f1 = (2 * precision * recall) / (precision + recall).clamp(min=1e-8)
    return float(f1.mean().item())


def rouge_like(predictions: Sequence[str], references: Sequence[str]) -> float:
    if not predictions or not references:
        return 0.0
    scores = []
    for pred, ref in zip(predictions, references, strict=False):
        pred_tokens = pred.split()
        ref_tokens = ref.split()
        if not ref_tokens:
            scores.append(0.0)
            continue
        overlap = len(set(pred_tokens) & set(ref_tokens))
        scores.append(overlap / len(set(ref_tokens)))
    return sum(scores) / len(scores)


def calculate_bleu(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Calculate BLEU-4 score."""
    if not predictions or not references:
        return 0.0

    smoother = SmoothingFunction().method1
    scores = []
    for pred, ref in zip(predictions, references, strict=False):
        pred_tokens = pred.split()
        ref_tokens = [ref.split()]  # BLEU expects list of references
        scores.append(sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoother))

    return cast(float, sum(scores) / len(scores))


def calculate_bertscore(
    predictions: Sequence[str],
    references: Sequence[str],
    model_type: str = "roberta-large",  # Uses ~1.4GB VRAM vs ~6GB for deberta-xlarge
    batch_size: int = 16,
    device: str | None = None,
) -> Dict[str, float]:
    """
    Calculate BERTScore for semantic similarity between predictions and references.

    BERTScore measures semantic similarity using contextual embeddings, making it
    more robust than n-gram based metrics like ROUGE for paraphrased content.
    """
    if not predictions or not references:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Let a missing package stop the run: a score of 0.0 would look measured.
    from bert_score import score as bert_score

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    P, R, F1 = bert_score(
        list(predictions),
        list(references),
        model_type=model_type,
        batch_size=batch_size,
        device=device,
        verbose=False,
    )

    return {
        "precision": float(P.mean().item()),
        "recall": float(R.mean().item()),
        "f1": float(F1.mean().item()),
    }


def calculate_rouge(
    predictions: Sequence[str],
    references: Sequence[str],
) -> Dict[str, float]:
    """
    Calculate proper ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L).

    Returns:
        Dict with rouge1, rouge2, rougeL F1 scores
    """
    if not predictions or not references:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    from rouge_score import rouge_scorer  # As above: a missing package must stop the run.

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []

    for pred, ref in zip(predictions, references, strict=False):
        scores = scorer.score(ref, pred)
        rouge1_scores.append(scores["rouge1"].fmeasure)
        rouge2_scores.append(scores["rouge2"].fmeasure)
        rougeL_scores.append(scores["rougeL"].fmeasure)

    return {
        "rouge1": sum(rouge1_scores) / len(rouge1_scores),
        "rouge2": sum(rouge2_scores) / len(rouge2_scores),
        "rougeL": sum(rougeL_scores) / len(rougeL_scores),
    }


def multilabel_macro_f1(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute macro F1: average F1 per class (as in GoEmotions paper).

    This averages F1 across labels, giving equal weight to each emotion class
    regardless of prevalence. Directly comparable to GoEmotions baselines.
    """
    preds = predictions.float()
    gold = targets.float()

    # Per-class TP, FP, FN
    tp = (preds * gold).sum(dim=0)
    fp = (preds * (1 - gold)).sum(dim=0)
    fn = ((1 - preds) * gold).sum(dim=0)

    precision = tp / (tp + fp).clamp(min=1e-8)
    recall = tp / (tp + fn).clamp(min=1e-8)
    f1 = (2 * precision * recall) / (precision + recall).clamp(min=1e-8)

    # Zero out F1 for classes with no support in either predictions or targets
    mask = (tp + fp + fn) > 0
    if mask.sum() == 0:
        return 0.0
    return float(f1[mask].mean().item())


def multilabel_micro_f1(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute micro F1: aggregate TP/FP/FN across all classes.

    This gives more weight to frequent classes. Useful when class distribution matters.
    """
    preds = predictions.float()
    gold = targets.float()

    tp = (preds * gold).sum()
    fp = (preds * (1 - gold)).sum()
    fn = ((1 - preds) * gold).sum()

    precision = tp / (tp + fp).clamp(min=1e-8)
    recall = tp / (tp + fn).clamp(min=1e-8)
    f1 = (2 * precision * recall) / (precision + recall).clamp(min=1e-8)
    return float(f1.item())


def multilabel_per_class_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    class_names: Sequence[str] | None = None,
) -> Dict[str, Dict[str, float]]:
    """Compute per-class precision, recall, F1 for multi-label classification.

    Returns a dict mapping class name/index to its metrics.
    """
    preds = predictions.float()
    gold = targets.float()
    num_classes = preds.shape[1]

    tp = (preds * gold).sum(dim=0)
    fp = (preds * (1 - gold)).sum(dim=0)
    fn = ((1 - preds) * gold).sum(dim=0)

    report: Dict[str, Dict[str, float]] = {}
    for i in range(num_classes):
        name = class_names[i] if class_names else str(i)
        p = (tp[i] / (tp[i] + fp[i]).clamp(min=1e-8)).item()
        r = (tp[i] / (tp[i] + fn[i]).clamp(min=1e-8)).item()
        f = (2 * p * r) / max(p + r, 1e-8)
        report[name] = {
            "precision": p,
            "recall": r,
            "f1": f,
            "support": int(gold[:, i].sum().item()),
        }
    return report


def tune_per_class_thresholds(
    logits: torch.Tensor,
    targets: torch.Tensor,
    thresholds: Sequence[float] | None = None,
) -> tuple[List[float], float]:
    """Tune per-class thresholds on validation set to maximize macro F1.

    For each class, tries multiple thresholds and selects the one that
    maximizes that class's F1 score. This is standard practice for multi-label
    classification (used in the original GoEmotions paper).

    Args:
        logits: Raw model logits (batch, num_classes)
        targets: Binary target labels (batch, num_classes)
        thresholds: Candidate thresholds to try (default: 0.1 to 0.85 by 0.05)

    Returns:
        Tuple of (best_thresholds_per_class, resulting_macro_f1)
    """
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.arange(0.1, 0.9, 0.05).tolist()]

    probs = torch.sigmoid(logits)
    gold = targets.float()

    # Reduce all classes together per threshold: O(T) tensor reductions and a
    # single index transfer, instead of O(T*C) scalar synchronizations. Keep
    # memory bounded to one N x C candidate rather than an N x C x T cube.
    support = gold.sum(dim=0)
    scores = []
    for threshold in thresholds:
        predictions = probs >= threshold
        tp = (predictions * gold).sum(dim=0)
        scores.append(2 * tp / (predictions.sum(dim=0) + support).clamp(min=1))
    best_indices = torch.stack(scores).argmax(dim=0).tolist()
    best_thresholds = [thresholds[index] for index in best_indices]

    tuned_preds = probs >= probs.new_tensor(best_thresholds)
    macro_f1 = multilabel_macro_f1(tuned_preds, targets)

    return best_thresholds, macro_f1


def bootstrap_confidence_interval(
    scores: Sequence[float],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute bootstrap confidence interval for a metric.

    Returns:
        Tuple of (mean, lower_bound, upper_bound)
    """
    rng = np.random.default_rng(seed)
    scores_arr = np.array(scores)
    n = len(scores_arr)

    bootstrap_means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(scores_arr, size=n, replace=True)
        bootstrap_means.append(float(np.mean(sample)))

    bootstrap_means.sort()
    alpha = 1 - confidence
    lower_idx = int(alpha / 2 * n_bootstrap)
    upper_idx = int((1 - alpha / 2) * n_bootstrap)

    return (
        float(np.mean(scores_arr)),
        bootstrap_means[lower_idx],
        bootstrap_means[min(upper_idx, n_bootstrap - 1)],
    )
