from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import EvalPrediction, Trainer


def _logits_array(predictions) -> np.ndarray:
    logits = predictions[0] if isinstance(predictions, tuple) else predictions
    values = np.asarray(logits)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != 2:
        raise ValueError("binary classification logits must be a non-empty array with shape (n_examples, 2)")
    if not np.all(np.isfinite(values)):
        raise ValueError("classification logits must be finite")
    return values


def _positive_probabilities(predictions) -> np.ndarray:
    logits = _logits_array(predictions)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities = probabilities / np.sum(probabilities, axis=-1, keepdims=True)
    return probabilities[:, 1]


def temperature_scaling_report(
    validation_logits,
    validation_labels,
    test_logits,
    test_labels,
    iterations: int = 80,
) -> dict[str, float | int | dict[str, float | int]]:
    """Fit one temperature on validation logits and evaluate it on test logits."""

    if iterations < 10:
        raise ValueError("iterations must be at least 10")
    validation_values = _logits_array(validation_logits)
    test_values = _logits_array(test_logits)
    validation_labels = _validated_logit_labels(validation_labels, validation_values)
    test_labels = _validated_logit_labels(test_labels, test_values)

    def objective(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))
        probabilities = _positive_probabilities(validation_values / temperature)
        return float(log_loss(validation_labels, probabilities, labels=[0, 1]))

    lower = float(np.log(0.05))
    upper = float(np.log(10.0))
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    left = upper - ratio * (upper - lower)
    right = lower + ratio * (upper - lower)
    left_loss = objective(left)
    right_loss = objective(right)
    for _ in range(iterations):
        if left_loss <= right_loss:
            upper, right, right_loss = right, left, left_loss
            left = upper - ratio * (upper - lower)
            left_loss = objective(left)
        else:
            lower, left, left_loss = left, right, right_loss
            right = lower + ratio * (upper - lower)
            right_loss = objective(right)

    candidates = [0.0, lower, upper, left, right]
    best_log_temperature = min(candidates, key=objective)
    temperature = float(np.exp(best_log_temperature))
    validation_before = _positive_probabilities(validation_values)
    validation_after = _positive_probabilities(validation_values / temperature)
    test_before = _positive_probabilities(test_values)
    test_after = _positive_probabilities(test_values / temperature)
    validation_calibration_before = calibration_report(
        validation_labels,
        validation_before,
    )
    validation_calibration_after = calibration_report(
        validation_labels,
        validation_after,
    )
    test_calibration_before = calibration_report(test_labels, test_before)
    test_calibration_after = calibration_report(test_labels, test_after)
    return {
        "temperature": temperature,
        "validation": {
            "n_examples": int(len(validation_labels)),
            "log_loss_before": float(
                log_loss(validation_labels, validation_before, labels=[0, 1])
            ),
            "log_loss_after": float(
                log_loss(validation_labels, validation_after, labels=[0, 1])
            ),
            "ece_before": validation_calibration_before[
                "expected_calibration_error"
            ],
            "ece_after": validation_calibration_after[
                "expected_calibration_error"
            ],
        },
        "test": {
            "n_examples": int(len(test_labels)),
            "log_loss_before": float(
                log_loss(test_labels, test_before, labels=[0, 1])
            ),
            "log_loss_after": float(
                log_loss(test_labels, test_after, labels=[0, 1])
            ),
            "ece_before": test_calibration_before["expected_calibration_error"],
            "ece_after": test_calibration_after["expected_calibration_error"],
        },
    }


def _validated_logit_labels(labels, logits: np.ndarray) -> np.ndarray:
    values = np.asarray(labels)
    if values.ndim != 1 or len(values) != len(logits):
        raise ValueError("labels must be one-dimensional and match the logits")
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("labels must contain integer class ids")
    values = values.astype(int, copy=False)
    if not set(np.unique(values)).issubset({0, 1}):
        raise ValueError("labels must be binary")
    return values


def classification_metrics(prediction: EvalPrediction) -> dict[str, float | None]:
    logits = _logits_array(prediction.predictions)
    labels = np.asarray(prediction.label_ids)
    if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
        raise ValueError("labels must be one-dimensional and match the logits")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must contain integer class ids")
    labels = labels.astype(int, copy=False)
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("labels must be binary")
    predicted_labels = np.argmax(logits, axis=-1)
    positive_probabilities = _positive_probabilities(logits)
    return {
        "accuracy": float(accuracy_score(labels, predicted_labels)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predicted_labels)
        ),
        "precision": float(
            precision_score(labels, predicted_labels, zero_division=0)
        ),
        "recall": float(recall_score(labels, predicted_labels, zero_division=0)),
        "f1": float(f1_score(labels, predicted_labels, zero_division=0)),
        "matthews_correlation": float(matthews_corrcoef(labels, predicted_labels)),
        "roc_auc": float(roc_auc_score(labels, positive_probabilities)) if len(np.unique(labels)) == 2 else None,
        "average_precision": float(average_precision_score(labels, positive_probabilities)) if len(np.unique(labels)) == 2 else None,
        "log_loss": float(
            log_loss(labels, positive_probabilities, labels=[0, 1])
        ),
    }


def threshold_metrics(
    labels,
    positive_probabilities,
    threshold: float,
) -> dict[str, float | int]:
    if not np.isfinite(threshold) or threshold <= 0 or threshold >= 1:
        raise ValueError("threshold must be between 0 and 1")
    labels, probabilities = _validated_binary_arrays(labels, positive_probabilities)

    predicted_labels = (probabilities >= threshold).astype(int)
    true_negative, false_positive, false_negative, true_positive = _confusion_counts(
        labels,
        predicted_labels,
    )
    return {
        "threshold": float(threshold),
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "accuracy": float(accuracy_score(labels, predicted_labels)),
        "precision": float(precision_score(labels, predicted_labels, zero_division=0)),
        "recall": float(recall_score(labels, predicted_labels, zero_division=0)),
        "specificity": _safe_rate(true_negative, true_negative + false_positive),
        "false_positive_rate": _safe_rate(false_positive, false_positive + true_negative),
        "false_negative_rate": _safe_rate(false_negative, false_negative + true_positive),
        "f1": float(f1_score(labels, predicted_labels, zero_division=0)),
        "positive_rate": float(np.mean(predicted_labels)),
    }


def calibration_report(
    labels,
    positive_probabilities,
    bins: int = 10,
) -> dict[str, float | int | list[dict[str, float | int]]]:
    if bins < 2:
        raise ValueError("bins must be at least 2")
    labels, probabilities = _validated_binary_arrays(labels, positive_probabilities)

    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.minimum(np.digitize(probabilities, edges[1:-1]), bins - 1)
    rows = []
    expected_calibration_error = 0.0
    maximum_calibration_error = 0.0
    for index in range(bins):
        mask = assignments == index
        count = int(mask.sum())
        if count == 0:
            continue
        mean_probability = float(probabilities[mask].mean())
        observed_positive_rate = float(labels[mask].mean())
        gap = abs(observed_positive_rate - mean_probability)
        expected_calibration_error += count / len(labels) * gap
        maximum_calibration_error = max(maximum_calibration_error, gap)
        rows.append(
            {
                "bin": index,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": count,
                "mean_positive_probability": mean_probability,
                "observed_positive_rate": observed_positive_rate,
                "absolute_gap": float(gap),
            }
        )

    adaptive = adaptive_calibration_report(labels, probabilities, bins=bins)
    return {
        "bins": bins,
        "n_examples": int(len(labels)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "brier_decomposition": brier_decomposition(
            labels,
            probabilities,
            bins=bins,
        ),
        "expected_calibration_error": float(expected_calibration_error),
        "maximum_calibration_error": float(maximum_calibration_error),
        "adaptive_expected_calibration_error": adaptive[
            "adaptive_expected_calibration_error"
        ],
        "adaptive_table": adaptive["table"],
        "table": rows,
    }


def adaptive_calibration_report(
    labels,
    positive_probabilities,
    bins: int = 10,
) -> dict[str, float | int | list[dict[str, float | int]]]:
    """Estimate calibration error with equal-count rather than fixed-width bins."""

    if bins < 2:
        raise ValueError("bins must be at least 2")
    labels, probabilities = _validated_binary_arrays(labels, positive_probabilities)
    order = np.argsort(probabilities, kind="stable")
    groups = np.array_split(order, min(bins, len(order)))
    rows = []
    error = 0.0
    for index, group in enumerate(groups):
        if len(group) == 0:
            continue
        mean_probability = float(probabilities[group].mean())
        observed_positive_rate = float(labels[group].mean())
        gap = abs(observed_positive_rate - mean_probability)
        error += len(group) / len(labels) * gap
        rows.append(
            {
                "bin": index,
                "count": int(len(group)),
                "minimum_probability": float(probabilities[group].min()),
                "maximum_probability": float(probabilities[group].max()),
                "mean_positive_probability": mean_probability,
                "observed_positive_rate": observed_positive_rate,
                "absolute_gap": float(gap),
            }
        )
    return {
        "bins": len(rows),
        "n_examples": int(len(labels)),
        "adaptive_expected_calibration_error": float(error),
        "table": rows,
    }


def brier_decomposition(
    labels,
    positive_probabilities,
    bins: int = 10,
) -> dict[str, float]:
    """Split the Brier score into reliability, resolution, and uncertainty."""

    if bins < 2:
        raise ValueError("bins must be at least 2")
    labels, probabilities = _validated_binary_arrays(labels, positive_probabilities)
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.minimum(np.digitize(probabilities, edges[1:-1]), bins - 1)
    base_rate = float(labels.mean())
    reliability = 0.0
    resolution = 0.0
    for index in range(bins):
        mask = assignments == index
        count = int(mask.sum())
        if not count:
            continue
        weight = count / len(labels)
        bin_probability = float(probabilities[mask].mean())
        bin_rate = float(labels[mask].mean())
        reliability += weight * (bin_probability - bin_rate) ** 2
        resolution += weight * (bin_rate - base_rate) ** 2

    uncertainty = base_rate * (1.0 - base_rate)
    return {
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "decomposed_brier_score": float(uncertainty - resolution + reliability),
    }


def class_conditional_reliability(
    labels,
    positive_probabilities,
    threshold: float = 0.5,
) -> dict[str, object]:
    """Expose asymmetric confidence and error behavior across sentiment classes."""

    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    labels, probabilities = _validated_binary_arrays(labels, positive_probabilities)
    predictions = (probabilities >= threshold).astype(int)
    rows = []
    for class_value, class_name in ((0, "negative"), (1, "positive")):
        mask = labels == class_value
        if not np.any(mask):
            continue
        true_class_probability = np.where(
            class_value == 1,
            probabilities[mask],
            1.0 - probabilities[mask],
        )
        errors = predictions[mask] != class_value
        rows.append(
            {
                "class": class_name,
                "label": class_value,
                "count": int(mask.sum()),
                "error_rate": float(errors.mean()),
                "mean_true_class_probability": float(true_class_probability.mean()),
                "mean_confidence_on_errors": (
                    float((1.0 - true_class_probability[errors]).mean())
                    if np.any(errors)
                    else None
                ),
                "brier_score": float(
                    np.mean((probabilities[mask] - labels[mask]) ** 2)
                ),
            }
        )
    error_rates = [float(row["error_rate"]) for row in rows]
    brier_scores = [float(row["brier_score"]) for row in rows]
    return {
        "threshold": float(threshold),
        "classes": rows,
        "error_rate_gap": float(max(error_rates) - min(error_rates)) if rows else 0.0,
        "brier_score_gap": float(max(brier_scores) - min(brier_scores)) if rows else 0.0,
    }


def confidence_slices(
    labels,
    positive_probabilities,
    threshold: float = 0.5,
) -> list[dict[str, float | int | str]]:
    if threshold <= 0 or threshold >= 1:
        raise ValueError("threshold must be between 0 and 1")
    labels, probabilities = _validated_binary_arrays(labels, positive_probabilities)
    predicted_labels = (probabilities >= threshold).astype(int)
    confidence = np.where(predicted_labels == 1, probabilities, 1.0 - probabilities)
    correct = predicted_labels == labels
    bands = (
        ("low", 0.50, 0.70),
        ("medium", 0.70, 0.85),
        ("high", 0.85, 1.000001),
    )
    rows = []
    for name, lower, upper in bands:
        mask = (confidence >= lower) & (confidence < upper)
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "slice": name,
                    "count": 0,
                    "accuracy": 0.0,
                    "error_rate": 0.0,
                    "mean_confidence": 0.0,
                }
            )
            continue
        rows.append(
            {
                "slice": name,
                "count": count,
                "accuracy": float(correct[mask].mean()),
                "error_rate": float(1.0 - correct[mask].mean()),
                "mean_confidence": float(confidence[mask].mean()),
            }
        )
    return rows


def uncertainty_summary(
    labels,
    positive_probabilities,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Summarize entropy and decision margin for correct and incorrect predictions."""

    if threshold <= 0 or threshold >= 1:
        raise ValueError("threshold must be between 0 and 1")
    labels, probabilities = _validated_binary_arrays(labels, positive_probabilities)
    clipped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    entropy = -(
        clipped * np.log2(clipped)
        + (1.0 - clipped) * np.log2(1.0 - clipped)
    )
    margin = np.abs(probabilities - threshold)
    predicted_labels = (probabilities >= threshold).astype(int)
    errors = predicted_labels != labels

    return {
        "n_examples": int(len(labels)),
        "mean_entropy_bits": float(entropy.mean()),
        "p90_entropy_bits": float(np.quantile(entropy, 0.90)),
        "mean_decision_margin": float(margin.mean()),
        "low_margin_rate": float(np.mean(margin < 0.10)),
        "mean_correct_entropy_bits": float(entropy[~errors].mean())
        if np.any(~errors)
        else 0.0,
        "mean_error_entropy_bits": float(entropy[errors].mean())
        if np.any(errors)
        else 0.0,
    }


def selective_risk_report(
    labels,
    positive_probabilities,
    coverages: tuple[float, ...] = (1.0, 0.9, 0.75, 0.5),
) -> dict[str, float | int | list[dict[str, float | int]]]:
    labels, probabilities = _validated_binary_arrays(labels, positive_probabilities)
    if not coverages or any(not 0.0 < coverage <= 1.0 for coverage in coverages):
        raise ValueError("coverages must be in (0, 1]")

    predicted_labels = (probabilities >= 0.5).astype(int)
    confidence = np.maximum(probabilities, 1.0 - probabilities)
    order = np.argsort(-confidence, kind="stable")
    ordered_errors = (predicted_labels[order] != labels[order]).astype(float)
    prefix_risk = np.cumsum(ordered_errors) / np.arange(1, len(labels) + 1)
    oracle_errors = np.sort(ordered_errors)
    oracle_prefix_risk = np.cumsum(oracle_errors) / np.arange(1, len(labels) + 1)
    area_under_risk_coverage = float(prefix_risk.mean())
    optimal_area_under_risk_coverage = float(oracle_prefix_risk.mean())

    points = []
    for target_coverage in coverages:
        retained = min(
            len(labels),
            max(1, int(np.ceil(target_coverage * len(labels)))),
        )
        selected = order[:retained]
        errors = int((predicted_labels[selected] != labels[selected]).sum())
        risk = errors / retained
        points.append(
            {
                "target_coverage": float(target_coverage),
                "coverage": float(retained / len(labels)),
                "retained": retained,
                "errors": errors,
                "selective_accuracy": float(1.0 - risk),
                "selective_risk": float(risk),
                "minimum_confidence": float(confidence[selected].min()),
            }
        )

    return {
        "n_examples": int(len(labels)),
        "area_under_risk_coverage": area_under_risk_coverage,
        "optimal_area_under_risk_coverage": optimal_area_under_risk_coverage,
        "excess_area_under_risk_coverage": float(
            area_under_risk_coverage - optimal_area_under_risk_coverage
        ),
        "points": points,
    }


def bootstrap_metric_intervals(
    labels,
    positive_probabilities,
    threshold: float = 0.5,
    samples: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, object]:
    """Estimate uncertainty for threshold and probability metrics."""

    if samples < 1:
        raise ValueError("samples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    labels, probabilities = _validated_binary_arrays(labels, positive_probabilities)
    threshold_metrics(labels, probabilities, threshold)

    generator = np.random.default_rng(seed)
    metric_names = (
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "positive_rate",
        "brier_score",
        "log_loss",
    )
    collected = {name: [] for name in metric_names}
    used_samples = 0
    skipped_samples = 0
    attempts = 0
    while used_samples < samples and attempts < samples * 20:
        attempts += 1
        indices = generator.integers(0, len(labels), size=len(labels))
        sample_labels = labels[indices]
        if len(np.unique(sample_labels)) < 2:
            skipped_samples += 1
            continue
        sample_probabilities = probabilities[indices]
        threshold_report = threshold_metrics(
            sample_labels,
            sample_probabilities,
            threshold,
        )
        threshold_report["brier_score"] = float(
            brier_score_loss(sample_labels, sample_probabilities)
        )
        threshold_report["log_loss"] = float(
            log_loss(sample_labels, sample_probabilities, labels=[0, 1])
        )
        for name in metric_names:
            collected[name].append(float(threshold_report[name]))
        used_samples += 1

    if used_samples == 0:
        raise ValueError("could not draw a bootstrap sample containing both labels")
    alpha = (1.0 - confidence) / 2.0
    intervals = {
        name: {
            "mean": float(np.mean(values)),
            "lower": float(np.quantile(values, alpha)),
            "upper": float(np.quantile(values, 1.0 - alpha)),
        }
        for name, values in collected.items()
    }
    return {
        "samples": samples,
        "used_samples": used_samples,
        "skipped_degenerate_samples": skipped_samples,
        "confidence": confidence,
        "threshold": float(threshold),
        "metrics": intervals,
    }


def threshold_sweep(
    labels,
    positive_probabilities,
    thresholds: tuple[float, ...],
) -> list[dict[str, float | int]]:
    return [
        threshold_metrics(labels, positive_probabilities, threshold)
        for threshold in thresholds
    ]


def select_threshold_with_recall_floor(
    labels,
    positive_probabilities,
    thresholds: tuple[float, ...],
    minimum_recall: float,
) -> dict[str, float | int | str]:
    if not np.isfinite(minimum_recall) or not 0 < minimum_recall <= 1:
        raise ValueError("minimum_recall must be in (0, 1]")
    rows = threshold_sweep(labels, positive_probabilities, thresholds)
    candidates = [row for row in rows if row["recall"] >= minimum_recall]
    if candidates:
        selected = max(candidates, key=lambda row: (row["f1"], row["precision"]))
        reason = "selected best F1 among thresholds that satisfy recall floor"
    else:
        selected = max(rows, key=lambda row: (row["recall"], row["f1"]))
        reason = "no threshold satisfied recall floor; selected highest recall"
    return {
        **selected,
        "minimum_recall": float(minimum_recall),
        "selection_reason": reason,
    }


def select_threshold_by_cost(
    labels,
    positive_probabilities,
    thresholds: tuple[float, ...],
    false_positive_cost: float = 1.0,
    false_negative_cost: float = 1.0,
) -> dict[str, float | int | str]:
    """Choose the threshold with the lowest user-defined classification cost."""

    if not np.isfinite(false_positive_cost) or not np.isfinite(false_negative_cost) or false_positive_cost < 0 or false_negative_cost < 0:
        raise ValueError("classification costs must not be negative")
    if false_positive_cost == 0 and false_negative_cost == 0:
        raise ValueError("at least one classification cost must be positive")
    rows = threshold_sweep(labels, positive_probabilities, thresholds)
    costed_rows = []
    for row in rows:
        total_cost = (
            row["false_positive"] * false_positive_cost
            + row["false_negative"] * false_negative_cost
        )
        costed_rows.append(
            {
                **row,
                "total_cost": float(total_cost),
                "cost_per_example": float(total_cost / len(labels)),
            }
        )
    selected = min(
        costed_rows,
        key=lambda row: (
            row["total_cost"],
            -row["f1"],
            abs(row["threshold"] - 0.5),
        ),
    )
    return {
        **selected,
        "false_positive_cost": float(false_positive_cost),
        "false_negative_cost": float(false_negative_cost),
        "selection_reason": "selected minimum expected classification cost",
    }


def prediction_records(labels, positive_probabilities) -> list[dict[str, float | int]]:
    labels, probabilities = _validated_binary_arrays(labels, positive_probabilities)
    predicted_labels = (probabilities >= 0.5).astype(int)
    confidence = np.where(predicted_labels == 1, probabilities, 1.0 - probabilities)
    return [
        {
            "index": int(index),
            "label": int(label),
            "predicted_label": int(predicted),
            "positive_probability": float(probability),
            "confidence": float(score),
        }
        for index, (label, predicted, probability, score) in enumerate(
            zip(labels, predicted_labels, probabilities, confidence)
        )
    ]


def confident_error_records(
    labels,
    positive_probabilities,
    threshold: float = 0.5,
    top_k: int = 20,
) -> list[dict[str, float | int | str]]:
    if threshold <= 0 or threshold >= 1:
        raise ValueError("threshold must be between 0 and 1")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    labels, probabilities = _validated_binary_arrays(labels, positive_probabilities)

    predicted_labels = (probabilities >= threshold).astype(int)
    confidence = np.where(predicted_labels == 1, probabilities, 1.0 - probabilities)
    error_indices = np.flatnonzero(predicted_labels != labels)
    ranked_indices = sorted(
        error_indices,
        key=lambda index: confidence[index],
        reverse=True,
    )[:top_k]
    return [
        {
            "index": int(index),
            "label": int(labels[index]),
            "predicted_label": int(predicted_labels[index]),
            "positive_probability": float(probabilities[index]),
            "confidence": float(confidence[index]),
            "error_type": (
                "false_positive"
                if predicted_labels[index] == 1
                else "false_negative"
            ),
        }
        for index in ranked_indices
    ]


def _validated_binary_arrays(labels, positive_probabilities) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(positive_probabilities, dtype=float)
    if labels.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("labels and probabilities must be one-dimensional")
    if labels.shape[0] != probabilities.shape[0]:
        raise ValueError("labels and probabilities must have the same length")
    if labels.size == 0:
        raise ValueError("labels and probabilities must not be empty")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("labels must be binary")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("probabilities must be finite")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("probabilities must be between 0 and 1")
    return labels, probabilities


def _confusion_counts(
    labels: np.ndarray,
    predicted_labels: np.ndarray,
) -> tuple[int, int, int, int]:
    true_negative = int(((labels == 0) & (predicted_labels == 0)).sum())
    false_positive = int(((labels == 0) & (predicted_labels == 1)).sum())
    false_negative = int(((labels == 1) & (predicted_labels == 0)).sum())
    true_positive = int(((labels == 1) & (predicted_labels == 1)).sum())
    return true_negative, false_positive, false_negative, true_positive


def _safe_rate(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def evaluate_test_set(
    trainer: Trainer,
    test_dataset: Any,
    report_dir: Path,
    thresholds: tuple[float, ...] = (0.5,),
    minimum_recall: float | None = None,
    false_positive_cost: float = 1.0,
    false_negative_cost: float = 1.0,
    calibration_dataset: Any | None = None,
) -> dict[str, float]:
    output = trainer.predict(
        test_dataset=test_dataset,
        metric_key_prefix="test",
    )
    metrics = output.metrics
    serializable = {
        key: float(value) for key, value in metrics.items() if np.isscalar(value)
    }
    probabilities = _positive_probabilities(output.predictions)
    sweep = threshold_sweep(output.label_ids, probabilities, thresholds)
    best_threshold = max(sweep, key=lambda row: (row["f1"], row["accuracy"]))
    cost_selection = select_threshold_by_cost(
        output.label_ids,
        probabilities,
        thresholds,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
    )
    calibration = calibration_report(output.label_ids, probabilities)
    class_reliability = class_conditional_reliability(
        output.label_ids,
        probabilities,
        threshold=best_threshold["threshold"],
    )
    selective_risk = selective_risk_report(output.label_ids, probabilities)
    intervals = bootstrap_metric_intervals(
        output.label_ids,
        probabilities,
        threshold=best_threshold["threshold"],
    )
    recall_floor_report = None
    if minimum_recall is not None:
        recall_floor_report = select_threshold_with_recall_floor(
            output.label_ids,
            probabilities,
            thresholds,
            minimum_recall,
        )
    confidence = confidence_slices(
        output.label_ids,
        probabilities,
        threshold=best_threshold["threshold"],
    )
    uncertainty = uncertainty_summary(
        output.label_ids,
        probabilities,
        threshold=best_threshold["threshold"],
    )
    confident_errors = confident_error_records(
        output.label_ids,
        probabilities,
        threshold=best_threshold["threshold"],
    )
    high_confidence = next(row for row in confidence if row["slice"] == "high")
    serializable.update(
        {
            "test_positive_rate_at_0_5": float(np.mean(probabilities >= 0.5)),
            "test_mean_positive_probability": float(np.mean(probabilities)),
            "test_best_threshold": best_threshold["threshold"],
            "test_best_threshold_f1": best_threshold["f1"],
            "test_cost_selected_threshold": cost_selection["threshold"],
            "test_cost_per_example": cost_selection["cost_per_example"],
            "test_brier_score": calibration["brier_score"],
            "test_expected_calibration_error": calibration[
                "expected_calibration_error"
            ],
            "test_class_error_rate_gap": class_reliability["error_rate_gap"],
            "test_class_brier_score_gap": class_reliability["brier_score_gap"],
            "test_high_confidence_error_rate": high_confidence["error_rate"],
            "test_mean_entropy_bits": uncertainty["mean_entropy_bits"],
            "test_low_margin_rate": uncertainty["low_margin_rate"],
            "test_confident_error_count": len(confident_errors),
            "test_area_under_risk_coverage": selective_risk[
                "area_under_risk_coverage"
            ],
            "test_excess_area_under_risk_coverage": selective_risk[
                "excess_area_under_risk_coverage"
            ],
            "test_risk_at_half_coverage": selective_risk["points"][-1][
                "selective_risk"
            ],
            "test_f1_ci95_low": intervals["metrics"]["f1"]["lower"],
            "test_f1_ci95_high": intervals["metrics"]["f1"]["upper"],
        }
    )
    temperature_report = None
    if calibration_dataset is not None:
        validation_output = trainer.predict(
            test_dataset=calibration_dataset,
            metric_key_prefix="validation_calibration",
        )
        temperature_report = temperature_scaling_report(
            validation_output.predictions,
            validation_output.label_ids,
            output.predictions,
            output.label_ids,
        )
        serializable["test_temperature"] = temperature_report["temperature"]
        serializable["test_temperature_scaled_log_loss"] = temperature_report[
            "test"
        ]["log_loss_after"]
        serializable["test_temperature_scaled_ece"] = temperature_report[
            "test"
        ]["ece_after"]
    if recall_floor_report is not None:
        serializable["test_recall_floor_threshold"] = recall_floor_report["threshold"]
        serializable["test_recall_floor_f1"] = recall_floor_report["f1"]
        serializable["test_recall_floor_recall"] = recall_floor_report["recall"]

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "test_metrics.json").write_text(
        json.dumps(serializable, indent=2) + "\n"
    )
    (report_dir / "threshold_sweep.json").write_text(
        json.dumps(sweep, indent=2) + "\n"
    )
    (report_dir / "threshold_cost_selection.json").write_text(
        json.dumps(cost_selection, indent=2) + "\n"
    )
    if recall_floor_report is not None:
        (report_dir / "threshold_recall_floor.json").write_text(
            json.dumps(recall_floor_report, indent=2) + "\n"
        )
    (report_dir / "calibration_report.json").write_text(
        json.dumps(calibration, indent=2) + "\n"
    )
    (report_dir / "class_conditional_reliability.json").write_text(
        json.dumps(class_reliability, indent=2) + "\n"
    )
    if temperature_report is not None:
        (report_dir / "temperature_scaling.json").write_text(
            json.dumps(temperature_report, indent=2) + "\n"
        )
    (report_dir / "confidence_slices.json").write_text(
        json.dumps(confidence, indent=2) + "\n"
    )
    (report_dir / "uncertainty_summary.json").write_text(
        json.dumps(uncertainty, indent=2) + "\n"
    )
    (report_dir / "selective_risk.json").write_text(
        json.dumps(selective_risk, indent=2) + "\n"
    )
    (report_dir / "metric_intervals.json").write_text(
        json.dumps(intervals, indent=2) + "\n"
    )
    (report_dir / "confident_errors.json").write_text(
        json.dumps(confident_errors, indent=2) + "\n"
    )
    (report_dir / "test_predictions.json").write_text(
        json.dumps(prediction_records(output.label_ids, probabilities), indent=2) + "\n"
    )
    return serializable
