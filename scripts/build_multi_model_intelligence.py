#!/usr/bin/env python3
"""Build the Phase 09B multi-model Validation intelligence dashboard.

The report is deliberately read-only. It compares five completed classification
experiments from their approved Validation artifacts. It never loads a model
checkpoint, creates a model or DataLoader, runs inference, trains, or evaluates
Test predictions. Original directory labels inside canonical source paths remain
provenance only; frozen approved-manifest assignment controls the scope.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import math
import shutil
import statistics
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import dashboard_asset_embedding as asset_embedding
import final_strategy_b_dataset as final_dataset
import generate_baseline_intelligence as phase08


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "classification"
DEFAULT_APPROVAL_DIR = (
    REPORTS_DIR
    / "split_v2"
    / "approvals"
    / "final_dataset_candidate_v1_approval_20261124"
)
REFINED_OUTPUT_DIRECTORY_NAME = "classification_comparison_refined"
DEFAULT_OUTPUT_DIR = REPORTS_DIR / REFINED_OUTPUT_DIRECTORY_NAME

DASHBOARD_FILENAME = "multi_model_intelligence.html"
SUMMARY_FILENAME = "multi_model_intelligence_summary.json"
FIGURES_DIRECTORY_NAME = "figures"
DEFAULT_PAGE_SIZE = 18
DEFAULT_HIGH_CONFIDENCE_THRESHOLD = 0.90
DEFAULT_MAX_EMBEDDED_TOTAL_BYTES = 96_000_000

# The colors identify an experiment everywhere in the report. They are not a
# ranking, and the dashboard never converts them into a composite score.
MODEL_COLORS = {
    "E00": "#506b84",
    "E01": "#0f766e",
    "E02": "#2563eb",
    "E03": "#7c3aed",
    "E04": "#d97706",
}


@dataclass(frozen=True)
class ExperimentSpec:
    """One explicit completed experiment admitted to the comparison."""

    identifier: str
    display_name: str
    directory_name: str
    architecture: str
    experiment_name: str | None

    @property
    def default_training_dir(self) -> Path:
        return REPORTS_DIR / "training" / self.directory_name


EXPERIMENT_REGISTRY = (
    ExperimentSpec("E00", "ResNet18 baseline", "resnet18_baseline_v1", "resnet18", None),
    ExperimentSpec("E01", "ResNet18 regularized", "e01_resnet18_regularized", "resnet18", "resnet18_regularized"),
    ExperimentSpec("E02", "ResNet18 scheduled", "e02_resnet18_scheduled", "resnet18", "resnet18_scheduled"),
    ExperimentSpec("E03", "ConvNeXt-Tiny", "e03_convnext_tiny", "convnext_tiny", "convnext_tiny"),
    ExperimentSpec("E04", "EfficientNet-B0", "e04_efficientnet_b0", "efficientnet_b0", "efficientnet_b0"),
)
SPEC_BY_ID = {spec.identifier: spec for spec in EXPERIMENT_REGISTRY}
BASELINE_ID = "E00"
ADVANCED_IDS = tuple(spec.identifier for spec in EXPERIMENT_REGISTRY if spec.identifier != BASELINE_ID)

FIGURE_SPECS = (
    ("overall_performance", "overall_performance_comparison.png", "Overall validation performance", "Full-range accuracy, macro F1, balanced accuracy, and validation NLL comparison from stored approved-Validation probabilities."),
    ("overall_performance_zoom", "overall_performance_comparison_zoomed.png", "Zoomed validation performance differences", "A clearly labeled non-zero-anchored view for small relative differences. The adjacent full-range chart remains the primary absolute-scale reference."),
    ("baseline_improvement", "baseline_relative_improvement.png", "Improvement relative to E00", "Advanced-model deltas versus E00. NLL is shown as E00 minus model NLL so positive values indicate a lower NLL."),
    ("precision_heatmap", "class_precision_heatmap.png", "Model-by-class precision", "One-vs-rest precision for each stored Validation prediction set."),
    ("recall_heatmap", "class_recall_heatmap.png", "Model-by-class recall", "One-vs-rest recall for each stored Validation prediction set."),
    ("f1_heatmap", "class_f1_heatmap.png", "Model-by-class F1", "One-vs-rest F1 for each stored Validation prediction set."),
    ("confusion_raw", "confusion_matrices_raw.png", "Raw multiclass confusion matrices", "Rows are ground truth and columns are model predictions for each experiment."),
    ("confusion_normalized", "confusion_matrices_row_normalized.png", "Row-normalized multiclass confusion matrices", "Each ground-truth row is normalized independently."),
    ("training_loss", "training_and_validation_loss.png", "Training objective loss and validation NLL", "Training-loss objectives may differ because advanced runs use Train-only label smoothing. Validation curves are the unsmoothed validation loss/NLL record."),
    ("training_accuracy", "training_and_validation_accuracy.png", "Training and validation accuracy", "Completed epochs may differ across experiments."),
    ("training_macro_f1", "training_and_validation_macro_f1.png", "Training and validation macro F1", "Completed epochs may differ across experiments."),
    ("learning_rate", "learning_rate_by_epoch.png", "Learning rate by epoch", "The recorded rate used for each completed epoch."),
    ("generalization_gap", "generalization_gap_by_epoch.png", "Generalization gaps", "Training metric minus validation metric for accuracy and macro F1; this is descriptive only."),
    ("early_stopping", "best_checkpoint_and_early_stopping.png", "Best checkpoint and early-stopping behavior", "Best epoch, completed epochs, and recorded early-stopping state."),
    ("efficiency_resources", "recorded_training_resources.png", "Recorded training resources", "Parameter counts and epoch-level GPU-memory and duration records. Missing parameter counts remain unavailable."),
    ("efficiency_tradeoffs", "performance_resource_tradeoffs.png", "Performance-resource trade-offs", "Macro F1 compared with recorded parameter count, peak GPU memory, and total epoch duration. This does not measure inference latency or throughput."),
    ("confidence_distribution", "confidence_by_correctness.png", "Maximum softmax confidence by correctness", "Correct versus incorrect predictive confidence from existing stored probabilities."),
    ("entropy_distribution", "predictive_entropy_by_correctness.png", "Predictive entropy by correctness", "Predictive entropy uses one softmax distribution. It is not a validated epistemic or aleatoric decomposition."),
    ("margin_distribution", "top_two_margin_by_correctness.png", "Top-two probability margin by correctness", "Largest stored probability minus the second-largest stored probability."),
    ("confidence_thresholds", "confidence_threshold_sensitivity.png", "Descriptive confidence-threshold sensitivity", "Retained Validation sample counts and error rates across common maximum-softmax thresholds."),
    ("reliability", "reliability_diagrams.png", "Top-label reliability diagrams", "All experiments use the same 15 equal-width maximum-softmax bins."),
    ("confidence_histograms", "calibration_confidence_histograms.png", "Confidence histograms", "Top-label calibration-bin sample counts with consistent binning."),
    ("classwise_reliability", "classwise_reliability_comparison.png", "Class-wise reliability comparisons", "One-vs-rest probability reliability across the five stored prediction artifacts."),
    ("risk_coverage", "risk_coverage_comparison.png", "Risk-coverage curves", "Tied confidence scores are retained together at inclusive thresholds."),
    ("accuracy_coverage", "accuracy_coverage_comparison.png", "Accuracy-coverage curves", "Descriptive Validation-only selective-prediction curves."),
    ("selective_thresholds", "selective_prediction_thresholds.png", "Selective-prediction threshold details", "Retained counts and retained error rates at each distinct tied-confidence threshold."),
    ("roc", "roc_curves_by_class.png", "One-vs-rest ROC curves", "Comparable per-class ROC curves from the stored probability columns."),
    ("precision_recall", "precision_recall_curves_by_class.png", "One-vs-rest precision-recall curves", "Comparable per-class precision-recall curves from the stored probability columns."),
    ("prediction_agreement", "prediction_agreement_matrix.png", "Pairwise prediction agreement", "Fraction of aligned approved Validation cases with the same hard multiclass prediction."),
    ("error_jaccard", "error_overlap_jaccard_matrix.png", "Pairwise error-set Jaccard similarity", "Intersection divided by union. Both-empty error sets are explicitly defined as 1.0."),
    ("error_upset", "exact_error_intersections.png", "Exact error intersections", "UpSet-style counts for every possible exact subset of models that misclassified a case."),
    ("error_count_distribution", "model_error_count_distribution.png", "Number of models misclassifying each case", "Distribution of approved Validation cases misclassified by zero through five models."),
    ("baseline_transitions", "baseline_transition_counts.png", "Baseline-to-advanced transitions", "E00 errors corrected, new errors introduced, persistent errors, and consistently correct cases."),
    ("tumor_confusions", "tumor_presence_confusion_matrices.png", "Derived tumor-presence confusion matrices", "Derived from existing multiclass hard predictions; this is not a separately trained binary classifier."),
    ("tumor_metrics", "tumor_presence_metric_comparison.png", "Derived tumor-presence metric comparison", "Sensitivity, specificity, precision, and F1 for the derived binary analysis."),
)
FIGURE_REFERENCES = tuple(f"figures/{filename}" for _, filename, _, _ in FIGURE_SPECS)
FIGURE_REFERENCE_BY_KEY = {key: f"figures/{filename}" for key, filename, _, _ in FIGURE_SPECS}

LEADERBOARD_FIELDS = (
    "experiment_id", "model", "architecture", "accuracy", "macro_f1", "balanced_accuracy",
    "validation_nll", "correct_predictions", "incorrect_predictions", "best_epoch",
    "completed_epochs", "macro_f1_improvement_over_e00", "high_confidence_error_count",
    "tumor_false_negative_count", "tumor_false_positive_count",
)
CLASS_METRICS_FIELDS = (
    "experiment_id", "model", "class_name", "class_index", "support", "predicted_count",
    "precision", "recall", "f1", "roc_auc", "average_precision", "precision_delta_vs_e00",
    "recall_delta_vs_e00", "f1_delta_vs_e00",
)
CALIBRATION_FIELDS = (
    "experiment_id", "model", "calibration_bin_count", "top_label_ece",
    "maximum_calibration_error", "multiclass_brier_score", "negative_log_likelihood",
)
EFFICIENCY_FIELDS = (
    "experiment_id", "model", "parameter_count_total", "parameter_count_trainable",
    "peak_recorded_training_gpu_memory_mb", "median_epoch_duration_seconds",
    "total_recorded_epoch_duration_seconds", "completed_epochs", "macro_f1",
    "parameter_count_availability", "pareto_front_parameter_count", "pareto_front_gpu_memory",
    "pareto_front_training_duration",
)
AGREEMENT_FIELDS = (
    "model_a_id", "model_a", "model_b_id", "model_b", "sample_count",
    "same_prediction_count", "prediction_agreement", "error_intersection_count",
    "error_union_count", "error_jaccard_similarity", "empty_error_set_handling",
)
ERROR_OVERLAP_FIELDS = (
    "row_type", "category", "model_ids", "error_model_count", "case_count", "status", "case_paths",
)
BASELINE_TRANSITION_FIELDS = (
    "advanced_experiment_id", "advanced_model", "canonical_source_path", "true_class_name",
    "true_class_index", "baseline_predicted_class_name", "advanced_predicted_class_name",
    "baseline_is_correct", "advanced_is_correct", "transition", "baseline_confidence",
    "advanced_confidence", "baseline_high_confidence_error", "advanced_high_confidence_error",
)
TUMOR_PRESENCE_FIELDS = (
    "experiment_id", "model", "true_positive", "true_negative", "false_positive", "false_negative",
    "sensitivity", "specificity", "precision", "negative_predictive_value", "binary_f1",
    "binary_accuracy", "sample_count", "shared_tumor_false_negative_case_count",
    "shared_tumor_false_negative_case_paths",
)

_CASE_BASE_FIELDS = (
    "canonical_source_path", "source_provenance", "true_class_name", "true_class_index",
    "model_count_incorrect", "models_disagree", "all_models_correct", "common_failure",
    "all_advanced_models_incorrect", "baseline_corrected_by", "new_error_introduced_by",
)
_CASE_PER_MODEL_FIELDS: list[str] = []
for _spec in EXPERIMENT_REGISTRY:
    _prefix = _spec.identifier.lower()
    _CASE_PER_MODEL_FIELDS.extend(
        (
            f"{_prefix}_predicted_class_name", f"{_prefix}_predicted_class_index", f"{_prefix}_is_correct",
            f"{_prefix}_max_softmax_probability", f"{_prefix}_predictive_entropy_nats",
            f"{_prefix}_normalized_predictive_entropy", f"{_prefix}_top_2_probability_margin",
            f"{_prefix}_high_confidence_error", f"{_prefix}_tumor_false_negative",
            f"{_prefix}_tumor_false_positive",
            *(f"{_prefix}_probability_{index}_{phase08.INDEX_TO_CLASS[index]}" for index in range(len(phase08.CLASS_NAMES))),
        )
    )
CASE_COMPARISON_FIELDS = (*_CASE_BASE_FIELDS, *_CASE_PER_MODEL_FIELDS)

LOGGER = logging.getLogger("neuroscope.build_multi_model_intelligence")
JsonDict = dict[str, Any]


class MultiModelIntelligenceError(RuntimeError):
    """Raised when required immutable multi-model inputs are missing or inconsistent."""


@dataclass(frozen=True)
class ModelRun:
    """One independently validated experiment with recomputed Validation analysis."""

    spec: ExperimentSpec
    training_dir: Path
    config: Mapping[str, Any]
    summary: Mapping[str, Any]
    history: tuple[JsonDict, ...]
    records: tuple[JsonDict, ...]
    analysis: Mapping[str, Any]
    configuration: Mapping[str, Any]
    input_fingerprints: Mapping[str, Any]


@dataclass(frozen=True)
class ValidatedComparisonInputs:
    """All immutable inputs required by the cross-model dashboard."""

    output_dir: Path
    data_root: Path
    approved_manifest: phase08.ApprovedManifest
    model_runs: tuple[ModelRun, ...]
    input_fingerprints: Mapping[str, Any]
    validation_source_snapshot: Mapping[str, Any]
    max_image_pixels: int


def utc_now() -> str:
    """Return an explicit UTC timestamp for report provenance."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _raise_from_phase08(exception: Exception) -> MultiModelIntelligenceError:
    return MultiModelIntelligenceError(str(exception))


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise MultiModelIntelligenceError(f"{field} must be a JSON object.")
    return value


def _require_exact_mapping(value: Any, expected: Mapping[str, int], field: str) -> None:
    mapping = _require_mapping(value, field)
    if dict(mapping) != dict(expected):
        raise MultiModelIntelligenceError(f"{field} does not match the approved four-class mapping.")


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value or "\n" in value or "\r" in value:
        raise MultiModelIntelligenceError(f"{field} must be nonblank single-line text.")
    return value.strip()


def _optional_finite_number(value: Any, field: str) -> float | None:
    if value is None or value == "":
        return None
    if not _is_finite_number(value):
        raise MultiModelIntelligenceError(f"{field} must be a finite number when present.")
    return float(value)


def _optional_nonnegative_integer(value: Any, field: str) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MultiModelIntelligenceError(f"{field} must be a nonnegative integer when present.")
    return int(value)


def _human_json(value: Any) -> str | None:
    """Render optional artifact metadata without inventing an unavailable value."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exception:
        raise MultiModelIntelligenceError("Existing configuration metadata cannot be represented safely.") from exception


def _relative(path: Path) -> str:
    return phase08.project_relative(path)


def _metric_leaders(rows: Sequence[Mapping[str, Any]]) -> JsonDict:
    """Find tied leaders metric-by-metric without inventing a composite ranking."""
    directions = {
        "accuracy": "max",
        "macro_f1": "max",
        "macro_f1_improvement_over_e00": "max",
        "balanced_accuracy": "max",
        "validation_nll": "min",
        "correct_predictions": "max",
        "incorrect_predictions": "min",
        "high_confidence_error_count": "min",
        "tumor_false_negative_count": "min",
        "tumor_false_positive_count": "min",
    }
    result: JsonDict = {}
    for metric, direction in directions.items():
        values = [float(row[metric]) for row in rows]
        target = max(values) if direction == "max" else min(values)
        result[metric] = [
            str(row["experiment_id"])
            for row in rows
            if math.isclose(float(row[metric]), target, rel_tol=0.0, abs_tol=1e-12)
        ]
    return result


def _validate_run_directory(path: Path, spec: ExperimentSpec) -> Path:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_dir():
        raise MultiModelIntelligenceError(
            f"{spec.identifier} training artifact directory is missing or unsafe: {candidate}"
        )
    return candidate.resolve()


def validate_experiment_config(
    spec: ExperimentSpec,
    config: Mapping[str, Any],
    summary: Mapping[str, Any],
    approved_manifest: phase08.ApprovedManifest,
) -> None:
    """Validate the common E00/E01-E04 artifact provenance contract.

    This deliberately replaces Phase 08's ResNet18-only configuration gate rather
    than weakening it. The Phase 08 script remains untouched and architecture-gated.
    """
    if config.get("schema_version") != "1.0":
        raise MultiModelIntelligenceError(f"{spec.identifier} training_config.json has an unsupported schema_version.")
    model = _require_mapping(config.get("model"), f"{spec.identifier} training_config model")
    architecture = _require_text(model.get("architecture"), f"{spec.identifier} model.architecture")
    if architecture != spec.architecture:
        raise MultiModelIntelligenceError(
            f"{spec.identifier} architecture is {architecture!r}; expected {spec.architecture!r}."
        )
    _require_exact_mapping(
        model.get("class_to_index"), phase08.CLASS_TO_INDEX, f"{spec.identifier} model.class_to_index"
    )

    experiment = config.get("experiment")
    if spec.experiment_name is None:
        if experiment is not None:
            provided = _require_mapping(experiment, f"{spec.identifier} training_config experiment")
            if provided.get("id") != spec.identifier:
                raise MultiModelIntelligenceError(f"{spec.identifier} training_config experiment.id is inconsistent.")
    else:
        provided = _require_mapping(experiment, f"{spec.identifier} training_config experiment")
        if provided.get("id") != spec.identifier or provided.get("name") != spec.experiment_name:
            raise MultiModelIntelligenceError(f"{spec.identifier} training_config experiment identity is inconsistent.")
        summary_experiment = _require_mapping(
            summary.get("experiment"), f"{spec.identifier} training_summary experiment"
        )
        if summary_experiment.get("id") != spec.identifier or summary_experiment.get("name") != spec.experiment_name:
            raise MultiModelIntelligenceError(f"{spec.identifier} training_summary experiment identity is inconsistent.")
        summary_model = _require_mapping(summary.get("model"), f"{spec.identifier} training_summary model")
        if summary_model.get("architecture") != spec.architecture:
            raise MultiModelIntelligenceError(f"{spec.identifier} training_summary model architecture is inconsistent.")

    data = _require_mapping(config.get("data"), f"{spec.identifier} training_config data")
    integrity = _require_mapping(
        data.get("approval_integrity"), f"{spec.identifier} training_config data.approval_integrity"
    )
    if integrity.get("approval_status") != final_dataset.APPROVAL_STATUS:
        raise MultiModelIntelligenceError(f"{spec.identifier} does not cite an approved frozen dataset.")
    if integrity.get("approval_version") != final_dataset.APPROVAL_VERSION:
        raise MultiModelIntelligenceError(f"{spec.identifier} approval version differs from the frozen record.")
    if integrity.get("final_assignment_fingerprint") != approved_manifest.final_assignment_fingerprint:
        raise MultiModelIntelligenceError(f"{spec.identifier} assignment fingerprint differs from the approved manifest.")
    config_manifest = _require_mapping(
        integrity.get("approved_manifest"), f"{spec.identifier} approval_integrity.approved_manifest"
    )
    for key in ("sha256", "size_bytes"):
        if config_manifest.get(key) != approved_manifest.metadata["approved_manifest"].get(key):
            raise MultiModelIntelligenceError(
                f"{spec.identifier} approved-manifest {key} differs from the approval record."
            )
    counts = _require_mapping(integrity.get("bucket_counts"), f"{spec.identifier} approval bucket_counts")
    if {bucket: counts.get(bucket) for bucket in phase08.EXPECTED_BUCKET_COUNTS} != phase08.EXPECTED_BUCKET_COUNTS:
        raise MultiModelIntelligenceError(f"{spec.identifier} frozen bucket counts differ from the approved contract.")

    training = _require_mapping(config.get("training"), f"{spec.identifier} training_config training")
    if training.get("test_inference_or_evaluation_performed") is not False:
        raise MultiModelIntelligenceError(f"{spec.identifier} training_config indicates Test inference or evaluation.")
    test_evaluation = _require_mapping(summary.get("test_evaluation"), f"{spec.identifier} training_summary test_evaluation")
    if test_evaluation.get("performed") is not False:
        raise MultiModelIntelligenceError(f"{spec.identifier} training_summary indicates Test evaluation.")


def _parameter_counts(config: Mapping[str, Any], summary: Mapping[str, Any], spec: ExperimentSpec) -> JsonDict:
    """Extract optional recorded parameter counts without treating absence as zero."""
    model = _require_mapping(config.get("model"), f"{spec.identifier} model")
    counts = model.get("parameter_counts")
    if counts is None:
        summary_model = summary.get("model")
        if isinstance(summary_model, Mapping):
            counts = summary_model.get("parameter_counts")
    if counts is None:
        return {"total": None, "trainable": None, "non_trainable": None, "availability": "unavailable_in_existing_artifact"}
    mapping = _require_mapping(counts, f"{spec.identifier} model.parameter_counts")
    total = _optional_nonnegative_integer(mapping.get("total"), f"{spec.identifier} parameter_counts.total")
    trainable = _optional_nonnegative_integer(mapping.get("trainable"), f"{spec.identifier} parameter_counts.trainable")
    non_trainable = _optional_nonnegative_integer(mapping.get("non_trainable"), f"{spec.identifier} parameter_counts.non_trainable")
    if total is None:
        raise MultiModelIntelligenceError(f"{spec.identifier} parameter_counts.total is missing within a present object.")
    if trainable is not None and trainable > total:
        raise MultiModelIntelligenceError(f"{spec.identifier} trainable parameter count exceeds total parameter count.")
    if non_trainable is not None and trainable is not None and trainable + non_trainable != total:
        raise MultiModelIntelligenceError(f"{spec.identifier} parameter count totals are inconsistent.")
    return {"total": total, "trainable": trainable, "non_trainable": non_trainable, "availability": "recorded"}


def configuration_facts(config: Mapping[str, Any], summary: Mapping[str, Any], spec: ExperimentSpec) -> JsonDict:
    """Read configuration values faithfully, exposing absent legacy fields as unavailable."""
    model = _require_mapping(config.get("model"), f"{spec.identifier} model")
    data = _require_mapping(config.get("data"), f"{spec.identifier} data")
    training = _require_mapping(config.get("training"), f"{spec.identifier} training")
    training_objective = training.get("training_objective")
    label_smoothing: float | None = None
    if training_objective is not None:
        objective = _require_mapping(training_objective, f"{spec.identifier} training.training_objective")
        label_smoothing = _optional_finite_number(
            objective.get("label_smoothing"), f"{spec.identifier} training_objective.label_smoothing"
        )
        if label_smoothing is not None and not 0 <= label_smoothing < 1:
            raise MultiModelIntelligenceError(f"{spec.identifier} label smoothing must be in [0, 1).")
    scheduler = training.get("scheduler")
    scheduler_name: str | None = None
    if isinstance(scheduler, Mapping):
        candidate = scheduler.get("name")
        scheduler_name = _human_json(scheduler) if candidate is None else str(candidate)
    elif scheduler is not None:
        scheduler_name = _human_json(scheduler)
    early_config = training.get("early_stopping")
    early_summary = _require_mapping(summary.get("early_stopping"), f"{spec.identifier} summary early_stopping")
    return {
        "architecture": model.get("architecture"),
        "pretrained_weights": model.get("pretrained_weights"),
        "parameter_counts": _parameter_counts(config, summary, spec),
        "optimizer": training.get("optimizer"),
        "initial_learning_rate": _optional_finite_number(training.get("learning_rate"), f"{spec.identifier} learning_rate"),
        "weight_decay": _optional_finite_number(training.get("weight_decay"), f"{spec.identifier} weight_decay"),
        "label_smoothing": label_smoothing,
        "train_augmentation": _human_json(data.get("train_augmentation")),
        "scheduler": scheduler_name,
        "scheduler_detail": _human_json(scheduler),
        "batch_size": _optional_nonnegative_integer(training.get("batch_size"), f"{spec.identifier} batch_size"),
        "seed": _optional_nonnegative_integer(config.get("seed"), f"{spec.identifier} seed"),
        "early_stopping_configuration": _human_json(early_config),
        "early_stopping_record": dict(early_summary),
        "validation_objective": _human_json(training.get("validation_objective")),
        "training_loss_definition": _human_json(training_objective) or _human_json(training.get("loss")),
        "validation_augmentation": _human_json(data.get("validation_augmentation")),
    }


def _build_model_analysis(
    records: Sequence[Mapping[str, Any]], summary: Mapping[str, Any], history: Sequence[Mapping[str, Any]],
    high_confidence_threshold: float,
) -> JsonDict:
    """Reuse Phase 08 metric definitions on one independently validated run."""
    classification = phase08.compute_classification_metrics(records)
    phase08.cross_check_training_summary(summary, history, classification)
    confidence = phase08.compute_confidence_analysis(records, high_confidence_threshold)
    calibration = phase08.compute_calibration_metrics(records)
    recorded_loss = float(_require_mapping(summary.get("best_validation"), "training_summary best_validation")["loss"])
    phase08.assert_close(
        recorded_loss,
        float(calibration["negative_log_likelihood"]),
        "training_summary best_validation.loss versus stored validation probability NLL",
        tolerance=phase08.VALIDATION_LOSS_TOLERANCE,
    )
    selective = phase08.compute_selective_prediction_curve(records)
    roc_pr = phase08.compute_roc_pr_metrics(records)
    tumor = phase08.compute_tumor_presence_metrics(records)
    return {
        "classification": classification,
        "confidence": confidence,
        "calibration": calibration,
        "selective": selective,
        "roc_pr": roc_pr,
        "tumor": tumor,
        "class_metrics": phase08.merge_class_and_roc_metrics(classification["class_metrics"], roc_pr),
        "best_epoch": int(_require_mapping(summary.get("early_stopping"), "training_summary early_stopping")["best_epoch"]),
        "early_stopping": dict(_require_mapping(summary.get("early_stopping"), "training_summary early_stopping")),
        "validation_nll": float(calibration["negative_log_likelihood"]),
        "recorded_training_summary_validation_loss": recorded_loss,
    }


def _validate_one_run(
    spec: ExperimentSpec,
    training_dir: Path,
    approved_manifest: phase08.ApprovedManifest,
    data_root: Path,
    args: argparse.Namespace,
) -> ModelRun:
    """Fail closed unless one named model fully covers the frozen Validation split."""
    directory = _validate_run_directory(training_dir, spec)
    try:
        snapshot_before = phase08.input_fingerprints_from_paths(directory, approved_manifest.approval_dir)
        history = phase08.load_history(directory / phase08.HISTORY_FILENAME)
        summary = phase08.load_training_summary(directory / phase08.TRAINING_SUMMARY_FILENAME, history)
        config = phase08.read_json_object(directory / phase08.TRAINING_CONFIG_FILENAME, "training_config.json")
        validate_experiment_config(spec, config, summary, approved_manifest)
        raw_predictions = phase08.read_validation_predictions(directory / phase08.PREDICTIONS_FILENAME)
        records = phase08.validate_prediction_rows(
            raw_predictions,
            approved_manifest.validation_samples,
            data_root,
            high_confidence_threshold=args.high_confidence_threshold,
            low_confidence_correct_threshold=args.low_confidence_correct_threshold,
            expected_validation_sample_count=phase08.EXPECTED_BUCKET_COUNTS["Validation"],
        )
        if len(records) != 411:
            raise MultiModelIntelligenceError(f"{spec.identifier} must contain exactly 411 unique Validation samples.")
        analysis = _build_model_analysis(records, summary, history, args.high_confidence_threshold)
        snapshot_after = phase08.input_fingerprints(directory, approved_manifest)
    except phase08.BaselineIntelligenceError as exception:
        raise _raise_from_phase08(exception) from exception
    if snapshot_after != snapshot_before:
        raise MultiModelIntelligenceError(
            f"{spec.identifier} training or approval artifacts changed while validation was in progress."
        )
    return ModelRun(
        spec=spec,
        training_dir=directory,
        config=config,
        summary=summary,
        history=tuple(history),
        records=tuple(records),
        analysis=analysis,
        configuration=configuration_facts(config, summary, spec),
        input_fingerprints=snapshot_before,
    )


def validate_cross_model_alignment(
    model_runs: Sequence[ModelRun], approved_manifest: phase08.ApprovedManifest
) -> None:
    """Require path-keyed identical Validation membership and ground truth across all models."""
    expected_paths = set(approved_manifest.validation_samples)
    if len(expected_paths) != 411:
        raise MultiModelIntelligenceError("The approved manifest must expose exactly 411 Validation paths.")
    baseline_records = {record["canonical_source_path"]: record for record in model_runs[0].records}
    if set(baseline_records) != expected_paths:
        raise MultiModelIntelligenceError("E00 does not align to the approved Validation membership.")
    for run in model_runs:
        aligned = {record["canonical_source_path"]: record for record in run.records}
        if len(aligned) != 411 or set(aligned) != expected_paths:
            raise MultiModelIntelligenceError(
                f"{run.spec.identifier} does not provide complete unique approved Validation coverage."
            )
        for source_path in sorted(expected_paths):
            baseline = baseline_records[source_path]
            current = aligned[source_path]
            if (
                current["true_class_name"] != baseline["true_class_name"]
                or current["true_class_index"] != baseline["true_class_index"]
            ):
                raise MultiModelIntelligenceError(
                    f"{run.spec.identifier} ground truth differs from E00 for {source_path}."
                )
            approved = approved_manifest.validation_samples[source_path]
            if (
                current["true_class_name"] != approved.class_name
                or current["true_class_index"] != approved.class_index
            ):
                raise MultiModelIntelligenceError(
                    f"{run.spec.identifier} ground truth differs from the frozen manifest for {source_path}."
                )


def _comparison_fingerprints(model_runs: Sequence[ModelRun], approved: phase08.ApprovedManifest) -> JsonDict:
    return {
        "approval": {
            "approval_record": phase08.immutable_file_metadata(approved.approval_record_path, "approval_record.json"),
            "approved_manifest": phase08.immutable_file_metadata(
                approved.approved_manifest_path, "approved_final_split_manifest.csv"
            ),
        },
        "experiments": {run.spec.identifier: dict(run.input_fingerprints) for run in model_runs},
    }


def validate_inputs(args: argparse.Namespace, paths: Mapping[str, Any]) -> ValidatedComparisonInputs:
    """Validate every configured artifact before figures or output directories are created."""
    try:
        data_root = phase08.validate_data_root(Path(paths["data_root"]))
        approval_dir = Path(paths["approval_dir"])
        approved = phase08.load_approved_manifest(approval_dir, data_root)
    except phase08.BaselineIntelligenceError as exception:
        raise _raise_from_phase08(exception) from exception
    raw_dirs = paths.get("experiment_dirs")
    if not isinstance(raw_dirs, Mapping):
        raise MultiModelIntelligenceError("experiment_dirs must name every fixed E00-E04 experiment directory.")
    if set(raw_dirs) != set(SPEC_BY_ID):
        raise MultiModelIntelligenceError("experiment_dirs must contain exactly the declared E00 through E04 registry.")
    model_runs = tuple(
        _validate_one_run(spec, Path(raw_dirs[spec.identifier]), approved, data_root, args)
        for spec in EXPERIMENT_REGISTRY
    )
    validate_cross_model_alignment(model_runs, approved)
    try:
        source_snapshot = phase08.validation_source_snapshot(
            data_root,
            model_runs[0].records,
            approved.validation_samples,
            maximum_pixels=args.max_image_pixels,
        )
    except phase08.BaselineIntelligenceError as exception:
        raise _raise_from_phase08(exception) from exception
    fingerprints = _comparison_fingerprints(model_runs, approved)
    return ValidatedComparisonInputs(
        output_dir=Path(paths["output_dir"]),
        data_root=data_root,
        approved_manifest=approved,
        model_runs=model_runs,
        input_fingerprints=fingerprints,
        validation_source_snapshot=source_snapshot,
        max_image_pixels=args.max_image_pixels,
    )


def _record_projection(record: Mapping[str, Any]) -> JsonDict:
    return {
        "predicted_class_name": record["predicted_class_name"],
        "predicted_class_index": int(record["predicted_class_index"]),
        "is_correct": bool(record["is_correct"]),
        "probabilities": [float(value) for value in record["probabilities"]],
        "max_softmax_probability": float(record["max_softmax_probability"]),
        "predictive_entropy_nats": float(record["prediction_entropy_nats"]),
        "normalized_predictive_entropy": float(record["normalized_prediction_entropy"]),
        "top_2_probability_margin": float(record["top_2_probability_margin"]),
        "is_high_confidence_error": bool(record["is_high_confidence_error"]),
        "tumor_false_negative": bool(record["tumor_false_negative"]),
        "tumor_false_positive": bool(record["tumor_false_positive"]),
    }


def baseline_transition_name(baseline_correct: bool, advanced_correct: bool) -> str:
    """Classify each aligned E00-versus-advanced correctness transition."""
    if not baseline_correct and advanced_correct:
        return "baseline_error_corrected"
    if baseline_correct and not advanced_correct:
        return "new_error_introduced"
    if not baseline_correct and not advanced_correct:
        return "persistent_error"
    return "consistently_correct"


def build_case_comparison(
    model_runs: Sequence[ModelRun],
) -> tuple[list[JsonDict], list[JsonDict], JsonDict]:
    """Build one path-aligned row per Validation case and all E00 transition case lists."""
    by_id = {
        run.spec.identifier: {str(record["canonical_source_path"]): record for record in run.records}
        for run in model_runs
    }
    baseline = by_id[BASELINE_ID]
    case_rows: list[JsonDict] = []
    transition_rows: list[JsonDict] = []
    transition_counts: JsonDict = {identifier: Counter() for identifier in ADVANCED_IDS}
    for source_path in sorted(baseline):
        base = baseline[source_path]
        predictions = {identifier: _record_projection(records[source_path]) for identifier, records in by_id.items()}
        error_ids = [identifier for identifier in SPEC_BY_ID if not bool(predictions[identifier]["is_correct"])]
        labels = {prediction["predicted_class_name"] for prediction in predictions.values()}
        transitions: JsonDict = {}
        corrected_by: list[str] = []
        new_errors_by: list[str] = []
        for identifier in ADVANCED_IDS:
            advanced = by_id[identifier][source_path]
            name = baseline_transition_name(bool(base["is_correct"]), bool(advanced["is_correct"]))
            transitions[identifier] = name
            transition_counts[identifier][name] += 1
            if name == "baseline_error_corrected":
                corrected_by.append(identifier)
            elif name == "new_error_introduced":
                new_errors_by.append(identifier)
            transition_rows.append(
                {
                    "advanced_experiment_id": identifier,
                    "advanced_model": SPEC_BY_ID[identifier].display_name,
                    "canonical_source_path": source_path,
                    "true_class_name": base["true_class_name"],
                    "true_class_index": int(base["true_class_index"]),
                    "baseline_predicted_class_name": base["predicted_class_name"],
                    "advanced_predicted_class_name": advanced["predicted_class_name"],
                    "baseline_is_correct": bool(base["is_correct"]),
                    "advanced_is_correct": bool(advanced["is_correct"]),
                    "transition": name,
                    "baseline_confidence": float(base["max_softmax_probability"]),
                    "advanced_confidence": float(advanced["max_softmax_probability"]),
                    "baseline_high_confidence_error": bool(base["is_high_confidence_error"]),
                    "advanced_high_confidence_error": bool(advanced["is_high_confidence_error"]),
                }
            )
        case_rows.append(
            {
                "canonical_source_path": source_path,
                "source_provenance": source_path,
                "true_class_name": base["true_class_name"],
                "true_class_index": int(base["true_class_index"]),
                "model_count_incorrect": len(error_ids),
                "incorrect_model_ids": error_ids,
                "models_disagree": len(labels) > 1,
                "all_models_correct": not error_ids,
                "common_failure": len(error_ids) == len(EXPERIMENT_REGISTRY),
                "all_advanced_models_incorrect": all(identifier in error_ids for identifier in ADVANCED_IDS),
                "baseline_corrected_by": corrected_by,
                "new_error_introduced_by": new_errors_by,
                "baseline_transitions": transitions,
                "predictions": predictions,
            }
        )
    return case_rows, transition_rows, {identifier: dict(counts) for identifier, counts in transition_counts.items()}


def build_pairwise_agreement(model_runs: Sequence[ModelRun]) -> list[JsonDict]:
    """Calculate hard-label agreement and explicit empty-safe error-set Jaccard scores."""
    by_id = {
        run.spec.identifier: {str(record["canonical_source_path"]): record for record in run.records}
        for run in model_runs
    }
    source_paths = sorted(next(iter(by_id.values())))
    result: list[JsonDict] = []
    for first in EXPERIMENT_REGISTRY:
        for second in EXPERIMENT_REGISTRY:
            first_records = by_id[first.identifier]
            second_records = by_id[second.identifier]
            same = sum(
                int(first_records[path]["predicted_class_index"]) == int(second_records[path]["predicted_class_index"])
                for path in source_paths
            )
            first_errors = {path for path in source_paths if not bool(first_records[path]["is_correct"])}
            second_errors = {path for path in source_paths if not bool(second_records[path]["is_correct"])}
            union = first_errors | second_errors
            if not union:
                jaccard = 1.0
                empty_handling = "both_error_sets_empty_defined_as_1.0"
            else:
                jaccard = len(first_errors & second_errors) / len(union)
                empty_handling = "standard_nonempty_union"
            result.append(
                {
                    "model_a_id": first.identifier,
                    "model_a": first.display_name,
                    "model_b_id": second.identifier,
                    "model_b": second.display_name,
                    "sample_count": len(source_paths),
                    "same_prediction_count": same,
                    "prediction_agreement": same / len(source_paths),
                    "error_intersection_count": len(first_errors & second_errors),
                    "error_union_count": len(union),
                    "error_jaccard_similarity": jaccard,
                    "empty_error_set_handling": empty_handling,
                }
            )
    return result


def build_error_overlap(case_rows: Sequence[Mapping[str, Any]]) -> list[JsonDict]:
    """Build exact UpSet-style intersections plus named empty-safe error categories."""
    paths_by_pattern: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for case in case_rows:
        paths_by_pattern[tuple(case["incorrect_model_ids"])].append(str(case["canonical_source_path"]))
    rows: list[JsonDict] = []
    identifiers = tuple(spec.identifier for spec in EXPERIMENT_REGISTRY)
    for size in range(len(identifiers) + 1):
        for subset in itertools.combinations(identifiers, size):
            paths = sorted(paths_by_pattern.get(subset, []))
            rows.append(
                {
                    "row_type": "exact_error_intersection",
                    "category": "all_models_correct" if not subset else " + ".join(subset),
                    "model_ids": "|".join(subset),
                    "error_model_count": size,
                    "case_count": len(paths),
                    "status": "populated" if paths else "empty",
                    "case_paths": "|".join(paths),
                }
            )
    for count in range(len(identifiers) + 1):
        paths = sorted(
            str(case["canonical_source_path"])
            for case in case_rows
            if int(case["model_count_incorrect"]) == count
        )
        rows.append(
            {
                "row_type": "error_count_distribution",
                "category": f"misclassified_by_{count}_models",
                "model_ids": "",
                "error_model_count": count,
                "case_count": len(paths),
                "status": "populated" if paths else "empty",
                "case_paths": "|".join(paths),
            }
        )
    named_groups = {
        "correctly_classified_by_all_models": lambda case: bool(case["all_models_correct"]),
        "incorrectly_classified_by_all_models": lambda case: bool(case["common_failure"]),
        "incorrectly_classified_by_all_advanced_models": lambda case: bool(case["all_advanced_models_incorrect"]),
        "models_disagree": lambda case: bool(case["models_disagree"]),
    }
    for name, predicate in named_groups.items():
        paths = sorted(str(case["canonical_source_path"]) for case in case_rows if predicate(case))
        rows.append(
            {
                "row_type": "named_case_group",
                "category": name,
                "model_ids": "|".join(ADVANCED_IDS) if "advanced" in name else "|".join(identifiers),
                "error_model_count": "",
                "case_count": len(paths),
                "status": "populated" if paths else "empty",
                "case_paths": "|".join(paths),
            }
        )
    for identifier in identifiers:
        paths = sorted(
            str(case["canonical_source_path"])
            for case in case_rows
            if tuple(case["incorrect_model_ids"]) == (identifier,)
        )
        rows.append(
            {
                "row_type": "model_specific_unique_failure",
                "category": f"unique_failure_{identifier}",
                "model_ids": identifier,
                "error_model_count": 1,
                "case_count": len(paths),
                "status": "populated" if paths else "empty",
                "case_paths": "|".join(paths),
            }
        )
    return rows


def _pareto_front(rows: Sequence[Mapping[str, Any]], resource: str) -> list[str]:
    """Return models non-dominated on macro F1 and one recorded resource value."""
    eligible = [
        row for row in rows
        if row.get(resource) is not None and _is_finite_number(row.get(resource))
    ]
    front: list[str] = []
    for candidate in eligible:
        dominated = False
        for contender in eligible:
            if contender is candidate:
                continue
            better_or_equal = (
                float(contender["macro_f1"]) >= float(candidate["macro_f1"])
                and float(contender[resource]) <= float(candidate[resource])
            )
            strict = (
                float(contender["macro_f1"]) > float(candidate["macro_f1"])
                or float(contender[resource]) < float(candidate[resource])
            )
            if better_or_equal and strict:
                dominated = True
                break
        if not dominated:
            front.append(str(candidate["experiment_id"]))
    return front


def _configuration_rows(model_runs: Sequence[ModelRun]) -> list[JsonDict]:
    rows: list[JsonDict] = []
    for run in model_runs:
        facts = run.configuration
        counts = facts["parameter_counts"]
        rows.append(
            {
                "experiment_id": run.spec.identifier,
                "model": run.spec.display_name,
                "architecture": facts["architecture"],
                "pretrained_weights": facts["pretrained_weights"],
                "parameter_count_total": counts["total"],
                "parameter_count_trainable": counts["trainable"],
                "optimizer": facts["optimizer"],
                "initial_learning_rate": facts["initial_learning_rate"],
                "weight_decay": facts["weight_decay"],
                "label_smoothing": facts["label_smoothing"],
                "augmentation": facts["train_augmentation"],
                "scheduler": facts["scheduler"],
                "scheduler_detail": facts["scheduler_detail"],
                "batch_size": facts["batch_size"],
                "seed": facts["seed"],
                "early_stopping_configuration": facts["early_stopping_configuration"],
                "validation_objective": facts["validation_objective"],
                "training_loss_definition": facts["training_loss_definition"],
            }
        )
    return rows


def build_analysis(inputs: ValidatedComparisonInputs) -> JsonDict:
    """Aggregate only independently validated, path-aligned stored Validation artifacts."""
    case_rows, transition_rows, transition_counts = build_case_comparison(inputs.model_runs)
    leaderboard: list[JsonDict] = []
    class_rows: list[JsonDict] = []
    calibration_rows: list[JsonDict] = []
    tumor_rows: list[JsonDict] = []
    analyses_by_id: JsonDict = {}
    baseline_analysis = inputs.model_runs[0].analysis
    shared_tumor_fn = sorted(
        set.intersection(
            *(
                {
                    str(record["canonical_source_path"])
                    for record in run.records
                    if bool(record["tumor_false_negative"])
                }
                for run in inputs.model_runs
            )
        )
    )
    for run in inputs.model_runs:
        identifier = run.spec.identifier
        analysis = run.analysis
        analyses_by_id[identifier] = analysis
        classification = analysis["classification"]
        confidence = analysis["confidence"]
        tumor = analysis["tumor"]
        leaderboard.append(
            {
                "experiment_id": identifier,
                "model": run.spec.display_name,
                "architecture": run.spec.architecture,
                "accuracy": float(classification["accuracy"]),
                "macro_f1": float(classification["macro_f1"]),
                "balanced_accuracy": float(classification["balanced_accuracy"]),
                "validation_nll": float(analysis["validation_nll"]),
                "correct_predictions": int(classification["correct_predictions"]),
                "incorrect_predictions": int(classification["incorrect_predictions"]),
                "best_epoch": int(analysis["best_epoch"]),
                "completed_epochs": len(run.history),
                "macro_f1_improvement_over_e00": float(classification["macro_f1"]) - float(baseline_analysis["classification"]["macro_f1"]),
                "high_confidence_error_count": int(confidence["high_confidence_error_count"]),
                "tumor_false_negative_count": int(tumor["false_negative"]),
                "tumor_false_positive_count": int(tumor["false_positive"]),
            }
        )
        baseline_metrics = {item["class_name"]: item for item in baseline_analysis["class_metrics"]}
        for item in analysis["class_metrics"]:
            baseline_item = baseline_metrics[str(item["class_name"])]
            class_rows.append(
                {
                    "experiment_id": identifier,
                    "model": run.spec.display_name,
                    "class_name": item["class_name"],
                    "class_index": item["class_index"],
                    "support": item["support"],
                    "predicted_count": item["predicted_count"],
                    "precision": item["precision"],
                    "recall": item["recall"],
                    "f1": item["f1"],
                    "roc_auc": item["roc_auc"],
                    "average_precision": item["average_precision"],
                    "precision_delta_vs_e00": float(item["precision"]) - float(baseline_item["precision"]),
                    "recall_delta_vs_e00": float(item["recall"]) - float(baseline_item["recall"]),
                    "f1_delta_vs_e00": float(item["f1"]) - float(baseline_item["f1"]),
                }
            )
        calibration = analysis["calibration"]
        calibration_rows.append(
            {
                "experiment_id": identifier,
                "model": run.spec.display_name,
                "calibration_bin_count": calibration["bin_count"],
                "top_label_ece": calibration["top_label_ece"],
                "maximum_calibration_error": calibration["maximum_calibration_error"],
                "multiclass_brier_score": calibration["multiclass_brier_score"],
                "negative_log_likelihood": calibration["negative_log_likelihood"],
            }
        )
        tumor_rows.append(
            {
                "experiment_id": identifier,
                "model": run.spec.display_name,
                **{key: tumor[key] for key in (
                    "true_positive", "true_negative", "false_positive", "false_negative", "sensitivity",
                    "specificity", "precision", "negative_predictive_value", "binary_f1", "binary_accuracy", "sample_count",
                )},
                "shared_tumor_false_negative_case_count": len(shared_tumor_fn),
                "shared_tumor_false_negative_case_paths": "|".join(shared_tumor_fn),
            }
        )
    efficiency_rows: list[JsonDict] = []
    for run, leaderboard_row in zip(inputs.model_runs, leaderboard):
        durations = [float(row["epoch_duration_seconds"]) for row in run.history]
        memories = [float(row["peak_gpu_memory_mb"]) for row in run.history]
        counts = run.configuration["parameter_counts"]
        efficiency_rows.append(
            {
                "experiment_id": run.spec.identifier,
                "model": run.spec.display_name,
                "parameter_count_total": counts["total"],
                "parameter_count_trainable": counts["trainable"],
                "peak_recorded_training_gpu_memory_mb": max(memories),
                "median_epoch_duration_seconds": statistics.median(durations),
                "total_recorded_epoch_duration_seconds": sum(durations),
                "completed_epochs": len(run.history),
                "macro_f1": leaderboard_row["macro_f1"],
                "parameter_count_availability": counts["availability"],
            }
        )
    pareto = {
        "parameter_count": _pareto_front(efficiency_rows, "parameter_count_total"),
        "gpu_memory": _pareto_front(efficiency_rows, "peak_recorded_training_gpu_memory_mb"),
        "training_duration": _pareto_front(efficiency_rows, "total_recorded_epoch_duration_seconds"),
    }
    for row in efficiency_rows:
        row["pareto_front_parameter_count"] = row["experiment_id"] in pareto["parameter_count"]
        row["pareto_front_gpu_memory"] = row["experiment_id"] in pareto["gpu_memory"]
        row["pareto_front_training_duration"] = row["experiment_id"] in pareto["training_duration"]
    agreement_rows = build_pairwise_agreement(inputs.model_runs)
    error_overlap_rows = build_error_overlap(case_rows)
    return {
        "leaderboard": leaderboard,
        "metric_leaders": _metric_leaders(leaderboard),
        "configuration_rows": _configuration_rows(inputs.model_runs),
        "class_metrics_rows": class_rows,
        "calibration_rows": calibration_rows,
        "efficiency_rows": efficiency_rows,
        "pareto_fronts": pareto,
        "agreement_rows": agreement_rows,
        "error_overlap_rows": error_overlap_rows,
        "baseline_transition_rows": transition_rows,
        "baseline_transition_counts": transition_counts,
        "case_rows": case_rows,
        "tumor_rows": tumor_rows,
        "shared_tumor_false_negative_paths": shared_tumor_fn,
        "analyses_by_id": analyses_by_id,
    }


def _matrix(rows: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    """Build an E00-E04 square matrix from pairwise CSV-style rows."""
    values = {(str(row["model_a_id"]), str(row["model_b_id"])): float(row[key]) for row in rows}
    return np.asarray(
        [[values[(first.identifier, second.identifier)] for second in EXPERIMENT_REGISTRY] for first in EXPERIMENT_REGISTRY],
        dtype=float,
    )


def _model_label(identifier: str) -> str:
    return f"{identifier} · {SPEC_BY_ID[identifier].display_name}"


def _display_class(class_name: str) -> str:
    return class_name.replace("_", " ")


def _save_figure(figure: Any, path: Path) -> None:
    phase08.save_figure(figure, path)


def _style_axis(axis: Any) -> None:
    phase08.style_axis(axis)


def _annotation_text_color(image: Any, value: float) -> str:
    """Choose high-contrast heatmap annotation text from the rendered cell color."""
    red, green, blue, _ = image.cmap(image.norm(value))
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "#ffffff" if luminance < 0.53 else "#172033"


def _heatmap(
    path: Path,
    values: np.ndarray,
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    title: str,
    *,
    value_format: str = ".2f",
    cmap: str = "YlGnBu",
    vmin: float | None = 0.0,
    vmax: float | None = 1.0,
) -> None:
    plt = phase08.import_pyplot()
    figure, axis = plt.subplots(figsize=(max(7.6, 1.35 * len(x_labels)), max(4.6, 0.75 * len(y_labels) + 2.2)))
    image = axis.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    axis.set_xticks(range(len(x_labels)), x_labels, rotation=30, ha="right")
    axis.set_yticks(range(len(y_labels)), y_labels)
    axis.set_title(title, color="#122447", fontweight="bold")
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            is_finite = math.isfinite(float(value))
            label = "—" if not is_finite else format(float(value), value_format)
            axis.text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                fontsize=9.1,
                fontweight="semibold",
                color=_annotation_text_color(image, float(value)) if is_finite else "#172033",
            )
    colorbar = figure.colorbar(image, ax=axis, fraction=0.035, pad=0.03)
    colorbar.ax.tick_params(labelsize=8)
    _save_figure(figure, path)


def _draw_confusion_grid(
    path: Path, model_runs: Sequence[ModelRun], *, normalized: bool
) -> None:
    plt = phase08.import_pyplot()
    figure, axes = plt.subplots(2, 3, figsize=(15.0, 9.4), constrained_layout=True)
    labels = [_display_class(name) for name in phase08.CLASS_NAMES]
    matrices: list[np.ndarray] = []
    for run in model_runs:
        matrix = np.asarray(run.analysis["classification"]["confusion_matrix"], dtype=float)
        if normalized:
            matrix = np.divide(matrix, matrix.sum(axis=1, keepdims=True), out=np.zeros_like(matrix), where=matrix.sum(axis=1, keepdims=True) != 0)
        matrices.append(matrix)
    maximum = 1.0 if normalized else max(float(matrix.max()) for matrix in matrices)
    for axis, run, matrix in zip(axes.flat, model_runs, matrices):
        image = axis.imshow(matrix, cmap="BuGn", vmin=0, vmax=maximum)
        axis.set_xticks(range(len(labels)), labels, rotation=26, ha="right", fontsize=7.5)
        axis.set_yticks(range(len(labels)), labels, fontsize=7.5)
        axis.set_title(_model_label(run.spec.identifier), color="#122447", fontweight="bold", fontsize=10)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                label = f"{value:.2f}" if normalized else str(int(value))
                axis.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="semibold",
                    color=_annotation_text_color(image, float(value)),
                )
        axis.set_xlabel("Predicted", fontsize=8)
        axis.set_ylabel("Ground truth", fontsize=8)
    axes.flat[-1].axis("off")
    figure.colorbar(image, ax=list(axes.flat[:-1]), fraction=0.024, pad=0.02, label="Proportion" if normalized else "Cases")
    figure.suptitle("Row-normalized validation confusion matrices" if normalized else "Raw validation confusion matrices", color="#122447", fontweight="bold", fontsize=14)
    figure.savefig(path, format="png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _plot_overall_performance(figures_dir: Path, analysis: Mapping[str, Any]) -> None:
    plt = phase08.import_pyplot()
    rows = analysis["leaderboard"]
    identifiers = [str(row["experiment_id"]) for row in rows]
    labels = [_model_label(identifier) for identifier in identifiers]
    x = np.arange(len(rows))
    figure, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    width = 0.25
    for offset, field, label, color in (
        (-width, "accuracy", "Accuracy", "#2563eb"),
        (0, "macro_f1", "Macro F1", "#0f766e"),
        (width, "balanced_accuracy", "Balanced accuracy", "#7c3aed"),
    ):
        axes[0].bar(x + offset, [float(row[field]) for row in rows], width, label=label, color=color)
    axes[0].set_xticks(x, identifiers)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Validation score")
    axes[0].set_title("Hard-prediction performance", color="#122447", fontweight="bold")
    _style_axis(axes[0])
    axes[0].legend(frameon=False, fontsize=8.5)
    bars = axes[1].bar(x, [float(row["validation_nll"]) for row in rows], color=[MODEL_COLORS[i] for i in identifiers])
    axes[1].set_xticks(x, identifiers)
    axes[1].set_ylabel("Probability-derived validation NLL")
    axes[1].set_title("Validation NLL (lower is better)", color="#122447", fontweight="bold")
    _style_axis(axes[1])
    for bar, row in zip(bars, rows):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{float(row['validation_nll']):.3f}", ha="center", va="bottom", fontsize=8)
    figure.suptitle("Multi-model Validation Performance", color="#122447", fontweight="bold", fontsize=15)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["overall_performance"]).name)

    # The full-range chart above remains the absolute-scale reference. This companion
    # uses explicitly labeled zoomed axes only to expose small stored-metric differences.
    score_fields = ("accuracy", "macro_f1", "balanced_accuracy")
    score_values = [float(row[field]) for row in rows for field in score_fields]
    score_min = min(score_values)
    score_max = max(score_values)
    score_padding = max(0.005, (score_max - score_min) * 0.18)
    nll_values = [float(row["validation_nll"]) for row in rows]
    nll_padding = max(0.002, (max(nll_values) - min(nll_values)) * 0.18)
    figure, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    for offset, field, label, color in (
        (-width, "accuracy", "Accuracy", "#2563eb"),
        (0, "macro_f1", "Macro F1", "#0f766e"),
        (width, "balanced_accuracy", "Balanced accuracy", "#7c3aed"),
    ):
        values = [float(row[field]) for row in rows]
        positions = x + offset
        axes[0].plot(positions, values, marker="o", linestyle="none", markersize=7, label=label, color=color)
        for position, value in zip(positions, values):
            axes[0].annotate(f"{value:.3f}", (position, value), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.3)
    axes[0].set_xticks(x, identifiers)
    axes[0].set_ylim(max(0.0, score_min - score_padding), min(1.0, score_max + score_padding))
    axes[0].set_ylabel("Validation score · zoomed, not zero-anchored")
    axes[0].set_title("Hard-prediction scores", color="#122447", fontweight="bold")
    _style_axis(axes[0])
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[1].scatter(x, nll_values, s=58, color=[MODEL_COLORS[i] for i in identifiers], zorder=3)
    for position, value in zip(x, nll_values):
        axes[1].annotate(f"{value:.3f}", (position, value), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    axes[1].set_xticks(x, identifiers)
    axes[1].set_ylim(max(0.0, min(nll_values) - nll_padding), max(nll_values) + nll_padding)
    axes[1].set_ylabel("Validation NLL · zoomed, not zero-anchored")
    axes[1].set_title("Probability-derived validation NLL", color="#122447", fontweight="bold")
    _style_axis(axes[1])
    figure.suptitle("Zoomed Comparison for Small Differences · See Full-range Chart for Absolute Scale", color="#122447", fontweight="bold", fontsize=13)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["overall_performance_zoom"]).name)


def _plot_baseline_improvement(figures_dir: Path, analysis: Mapping[str, Any]) -> None:
    plt = phase08.import_pyplot()
    rows = [row for row in analysis["leaderboard"] if row["experiment_id"] != BASELINE_ID]
    x = np.arange(len(rows))
    figure, axis = plt.subplots(figsize=(10.6, 5.4))
    width = 0.24
    baseline_nll = float(next(row for row in analysis["leaderboard"] if row["experiment_id"] == BASELINE_ID)["validation_nll"])
    metrics = (
        ("macro_f1_improvement_over_e00", "Macro F1 Δ", "#0f766e"),
        ("accuracy", "Accuracy Δ", "#2563eb"),
        ("balanced_accuracy", "Balanced accuracy Δ", "#7c3aed"),
    )
    baseline = next(row for row in analysis["leaderboard"] if row["experiment_id"] == BASELINE_ID)
    for index, (field, label, color) in enumerate(metrics):
        delta = [float(row[field]) - (float(baseline[field]) if field != "macro_f1_improvement_over_e00" else 0.0) for row in rows]
        axis.bar(x + (index - 1) * width, delta, width, label=label, color=color)
    nll_delta = [baseline_nll - float(row["validation_nll"]) for row in rows]
    axis.bar(x + 2 * width, nll_delta, width, label="Lower NLL improvement", color="#d97706")
    axis.axhline(0, color="#64748b", linewidth=1)
    axis.set_xticks(x, [str(row["experiment_id"]) for row in rows])
    axis.set_ylabel("Change relative to E00")
    axis.set_title("Advanced Models Relative to E00", color="#122447", fontweight="bold")
    _style_axis(axis)
    axis.legend(frameon=False, ncol=2, fontsize=8.4)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["baseline_improvement"]).name)


def _plot_class_heatmaps(figures_dir: Path, analysis: Mapping[str, Any]) -> None:
    rows = analysis["class_metrics_rows"]
    for metric, key, title in (
        ("precision", "precision_heatmap", "Model-by-class precision"),
        ("recall", "recall_heatmap", "Model-by-class recall"),
        ("f1", "f1_heatmap", "Model-by-class F1"),
    ):
        values = np.asarray(
            [
                [
                    float(next(row for row in rows if row["experiment_id"] == spec.identifier and row["class_name"] == class_name)[metric])
                    for class_name in phase08.CLASS_NAMES
                ]
                for spec in EXPERIMENT_REGISTRY
            ],
            dtype=float,
        )
        _heatmap(
            figures_dir / Path(FIGURE_REFERENCE_BY_KEY[key]).name,
            values,
            [_display_class(name) for name in phase08.CLASS_NAMES],
            [spec.identifier for spec in EXPERIMENT_REGISTRY],
            title,
        )


def _plot_training_dynamics(figures_dir: Path, inputs: ValidatedComparisonInputs) -> None:
    plt = phase08.import_pyplot()
    # Loss uses separate panels because Train loss may be smoothed while Validation loss is not.
    figure, axes = plt.subplots(2, 1, figsize=(11.4, 8.2), sharex=False)
    for run in inputs.model_runs:
        epochs = [int(row["epoch"]) for row in run.history]
        color = MODEL_COLORS[run.spec.identifier]
        axes[0].plot(epochs, [float(row["train_loss"]) for row in run.history], marker="o", color=color, label=run.spec.identifier)
        axes[1].plot(epochs, [float(row["validation_loss"]) for row in run.history], marker="o", color=color, label=run.spec.identifier)
    axes[0].set_title("Recorded training objective loss (may include Train-only label smoothing)", color="#122447", fontweight="bold")
    axes[1].set_title("Recorded validation loss / unsmoothed NLL", color="#122447", fontweight="bold")
    for axis in axes:
        axis.set_xlabel("Completed epoch")
        axis.set_ylabel("Loss")
        _style_axis(axis)
        axis.legend(frameon=False, ncol=5, fontsize=8.5)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["training_loss"]).name)
    for field, key, title in (
        ("train_accuracy", "training_accuracy", "Training and validation accuracy"),
        ("train_macro_f1", "training_macro_f1", "Training and validation macro F1"),
    ):
        figure, axes = plt.subplots(1, 2, figsize=(15.0, 5.0), sharey=True)
        validation_field = "validation_" + field.removeprefix("train_")
        for run in inputs.model_runs:
            epochs = [int(row["epoch"]) for row in run.history]
            color = MODEL_COLORS[run.spec.identifier]
            axes[0].plot(epochs, [float(row[field]) for row in run.history], marker="o", color=color, label=run.spec.identifier)
            axes[1].plot(epochs, [float(row[validation_field]) for row in run.history], marker="o", color=color, label=run.spec.identifier)
        axes[0].set_title(f"Training {title.removeprefix('Training and validation ')}", color="#122447", fontweight="bold")
        axes[1].set_title(f"Validation {title.removeprefix('Training and validation ')}", color="#122447", fontweight="bold")
        for axis in axes:
            axis.set_ylim(0, 1.05)
            axis.set_xlabel("Completed epoch")
            axis.set_ylabel("Score")
            _style_axis(axis)
            axis.legend(frameon=False, ncol=3, fontsize=8)
        _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY[key]).name)
    figure, axis = plt.subplots(figsize=(11.4, 5.2))
    for run in inputs.model_runs:
        axis.plot([int(row["epoch"]) for row in run.history], [float(row["learning_rate"]) for row in run.history], marker="o", color=MODEL_COLORS[run.spec.identifier], label=run.spec.identifier)
    axis.set_yscale("log")
    axis.set_xlabel("Completed epoch")
    axis.set_ylabel("Recorded learning rate")
    axis.set_title("Learning Rate by Epoch", color="#122447", fontweight="bold")
    _style_axis(axis)
    axis.legend(frameon=False, ncol=5, fontsize=8.5)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["learning_rate"]).name)
    figure, axes = plt.subplots(1, 2, figsize=(15.0, 5.0), sharey=False)
    for run in inputs.model_runs:
        epochs = [int(row["epoch"]) for row in run.history]
        color = MODEL_COLORS[run.spec.identifier]
        axes[0].plot(epochs, [float(row["train_accuracy"]) - float(row["validation_accuracy"]) for row in run.history], marker="o", color=color, label=run.spec.identifier)
        axes[1].plot(epochs, [float(row["train_macro_f1"]) - float(row["validation_macro_f1"]) for row in run.history], marker="o", color=color, label=run.spec.identifier)
    for axis, title in zip(axes, ("Accuracy generalization gap", "Macro F1 generalization gap")):
        axis.axhline(0, color="#94a3b8", linewidth=1)
        axis.set_title(title, color="#122447", fontweight="bold")
        axis.set_xlabel("Completed epoch")
        axis.set_ylabel("Training − validation")
        _style_axis(axis)
        axis.legend(frameon=False, ncol=3, fontsize=8)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["generalization_gap"]).name)
    figure, axis = plt.subplots(figsize=(11.2, 5.2))
    positions = np.arange(len(inputs.model_runs))
    completed = [len(run.history) for run in inputs.model_runs]
    best = [int(run.analysis["best_epoch"]) for run in inputs.model_runs]
    bars = axis.bar(positions, completed, color=[MODEL_COLORS[run.spec.identifier] for run in inputs.model_runs], alpha=0.72, label="Completed epochs")
    axis.scatter(positions, best, color="#122447", marker="D", s=52, label="Best checkpoint epoch", zorder=4)
    for position, run, bar in zip(positions, inputs.model_runs, bars):
        state = "early stop" if bool(run.analysis["early_stopping"]["stopped_early"]) else "requested endpoint"
        axis.text(position, bar.get_height() + 0.2, state, ha="center", va="bottom", rotation=22, fontsize=7.5)
    axis.set_xticks(positions, [run.spec.identifier for run in inputs.model_runs])
    axis.set_ylabel("Epoch")
    axis.set_title("Best Checkpoint and Early-stopping Behavior", color="#122447", fontweight="bold")
    _style_axis(axis)
    axis.legend(frameon=False)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["early_stopping"]).name)


def _plot_efficiency(figures_dir: Path, analysis: Mapping[str, Any]) -> None:
    plt = phase08.import_pyplot()
    rows = analysis["efficiency_rows"]
    identifiers = [str(row["experiment_id"]) for row in rows]
    x = np.arange(len(rows))
    figure, axes = plt.subplots(2, 2, figsize=(14.5, 9.4))
    fields = (
        ("parameter_count_total", "Recorded total parameters", "Parameters"),
        ("peak_recorded_training_gpu_memory_mb", "Peak recorded training GPU memory", "MiB"),
        ("median_epoch_duration_seconds", "Median recorded epoch duration", "Seconds"),
        ("total_recorded_epoch_duration_seconds", "Total recorded epoch duration", "Seconds"),
    )
    for axis, (field, title, y_label) in zip(axes.flat, fields):
        values = [row[field] for row in rows]
        numeric = [float(value) if value is not None else 0.0 for value in values]
        bars = axis.bar(x, numeric, color=[MODEL_COLORS[identifier] for identifier in identifiers])
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, max(bar.get_height(), 0) * 1.01, "Unavailable" if value is None else f"{float(value):.3g}", ha="center", va="bottom", fontsize=7.6, rotation=0)
        axis.set_xticks(x, identifiers)
        axis.set_title(title, color="#122447", fontweight="bold", fontsize=11)
        axis.set_ylabel(y_label)
        _style_axis(axis)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["efficiency_resources"]).name)
    figure, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    tradeoffs = (
        ("parameter_count_total", "Recorded total parameters"),
        ("peak_recorded_training_gpu_memory_mb", "Peak recorded GPU memory (MiB)"),
        ("total_recorded_epoch_duration_seconds", "Total recorded duration (seconds)"),
    )
    for axis, (field, x_label) in zip(axes, tradeoffs):
        for row in rows:
            value = row[field]
            if value is None:
                continue
            identifier = str(row["experiment_id"])
            axis.scatter(float(value), float(row["macro_f1"]), s=100, color=MODEL_COLORS[identifier], label=identifier)
            axis.annotate(identifier, (float(value), float(row["macro_f1"])), textcoords="offset points", xytext=(5, 5), fontsize=8)
        axis.set_xlabel(x_label)
        axis.set_ylabel("Validation macro F1")
        axis.set_ylim(0, 1.03)
        axis.set_title("Macro F1 vs resource", color="#122447", fontweight="bold", fontsize=10)
        _style_axis(axis)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["efficiency_tradeoffs"]).name)


def _boxplot_by_correctness(axis: Any, inputs: ValidatedComparisonInputs, field: str, title: str, y_label: str) -> None:
    groups: list[list[float]] = []
    labels: list[str] = []
    colors: list[str] = []
    for run in inputs.model_runs:
        for correctness, suffix, shade in ((True, "correct", 0.72), (False, "incorrect", 0.35)):
            values = [float(record[field]) for record in run.records if bool(record["is_correct"]) == correctness]
            if values:
                groups.append(values)
                labels.append(f"{run.spec.identifier}\n{suffix}")
                colors.append(MODEL_COLORS[run.spec.identifier])
    if groups:
        plot = axis.boxplot(groups, patch_artist=True, showfliers=False)
        for patch, color in zip(plot["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        axis.set_xticks(range(1, len(labels) + 1), labels, fontsize=7.5)
    else:
        axis.text(0.5, 0.5, "No records", ha="center", va="center")
    axis.set_title(title, color="#122447", fontweight="bold")
    axis.set_ylabel(y_label)
    _style_axis(axis)


def _plot_confidence(figures_dir: Path, inputs: ValidatedComparisonInputs, analysis: Mapping[str, Any]) -> None:
    plt = phase08.import_pyplot()
    for field, key, title, ylabel in (
        ("max_softmax_probability", "confidence_distribution", "Maximum softmax confidence by correctness", "Maximum softmax probability"),
        ("prediction_entropy_nats", "entropy_distribution", "Predictive entropy by correctness", "Entropy (nats)"),
        ("top_2_probability_margin", "margin_distribution", "Top-two margin by correctness", "Largest − second-largest probability"),
    ):
        figure, axis = plt.subplots(figsize=(13.4, 5.1))
        _boxplot_by_correctness(axis, inputs, field, title, ylabel)
        if field != "prediction_entropy_nats":
            axis.set_ylim(0, 1.05)
        _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY[key]).name)
    figure, axes = plt.subplots(1, 2, figsize=(15.4, 5.0))
    threshold_rows = {
        run.spec.identifier: run.analysis["confidence"]["threshold_analysis"] for run in inputs.model_runs
    }
    for run in inputs.model_runs:
        rows = threshold_rows[run.spec.identifier]
        thresholds = [float(row["threshold"]) for row in rows]
        axes[0].plot(thresholds, [int(row["retained_sample_count"]) for row in rows], marker="o", color=MODEL_COLORS[run.spec.identifier], label=run.spec.identifier)
        axes[1].plot(thresholds, [np.nan if row["retained_error_rate"] is None else float(row["retained_error_rate"]) for row in rows], marker="o", color=MODEL_COLORS[run.spec.identifier], label=run.spec.identifier)
    axes[0].set_title("Retained cases by threshold", color="#122447", fontweight="bold")
    axes[0].set_ylabel("Retained Validation cases")
    axes[1].set_title("Retained error rate by threshold", color="#122447", fontweight="bold")
    axes[1].set_ylabel("Error rate among retained cases")
    for axis in axes:
        axis.set_xlabel("Inclusive maximum-softmax threshold")
        axis.set_xlim(0.48, 1.01)
        _style_axis(axis)
        axis.legend(frameon=False, ncol=3, fontsize=8)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["confidence_thresholds"]).name)


def _plot_calibration(figures_dir: Path, inputs: ValidatedComparisonInputs) -> None:
    plt = phase08.import_pyplot()
    figure, axis = plt.subplots(figsize=(8.4, 6.4))
    axis.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", label="Perfect calibration")
    for run in inputs.model_runs:
        bins = [row for row in run.analysis["calibration"]["top_label_bins"] if row["sample_count"]]
        axis.plot(
            [float(row["mean_confidence"]) for row in bins],
            [float(row["accuracy_or_positive_rate"]) for row in bins],
            marker="o", linewidth=1.8, color=MODEL_COLORS[run.spec.identifier], label=run.spec.identifier,
        )
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean maximum softmax probability", ylabel="Observed top-label accuracy")
    axis.set_title("Top-label Reliability · 15 Equal-width Bins", color="#122447", fontweight="bold")
    _style_axis(axis)
    axis.legend(frameon=False, ncol=3, fontsize=8)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["reliability"]).name)
    figure, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), sharex=True, sharey=True)
    for axis, run in zip(axes.flat, inputs.model_runs):
        bins = run.analysis["calibration"]["top_label_bins"]
        centers = [(float(row["bin_lower_bound"]) + float(row["bin_upper_bound"])) / 2 for row in bins]
        axis.bar(centers, [int(row["sample_count"]) for row in bins], width=1 / phase08.CALIBRATION_BIN_COUNT * 0.84, color=MODEL_COLORS[run.spec.identifier])
        axis.set_title(_model_label(run.spec.identifier), color="#122447", fontweight="bold", fontsize=10)
        _style_axis(axis)
    axes.flat[-1].axis("off")
    figure.supxlabel("Maximum-softmax probability bin")
    figure.supylabel("Validation cases")
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["confidence_histograms"]).name)
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), sharex=True, sharey=True)
    for axis, class_name in zip(axes.flat, phase08.CLASS_NAMES):
        axis.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1)
        for run in inputs.model_runs:
            bins = [row for row in run.analysis["calibration"]["classwise_bins"][class_name] if row["sample_count"]]
            axis.plot(
                [float(row["mean_confidence"]) for row in bins],
                [float(row["accuracy_or_positive_rate"]) for row in bins],
                marker="o", linewidth=1.4, color=MODEL_COLORS[run.spec.identifier], label=run.spec.identifier,
            )
        axis.set_title(_display_class(class_name), color="#122447", fontweight="bold")
        _style_axis(axis)
    figure.supxlabel("Class probability")
    figure.supylabel("Observed one-vs-rest positive rate")
    axes.flat[0].legend(frameon=False, fontsize=8, ncol=2)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["classwise_reliability"]).name)


def _plot_selective(figures_dir: Path, inputs: ValidatedComparisonInputs) -> None:
    plt = phase08.import_pyplot()
    figure, axes = plt.subplots(1, 2, figsize=(15.0, 5.0))
    for run in inputs.model_runs:
        rows = run.analysis["selective"]["rows"]
        coverage = [0.0, *[float(row["coverage"]) for row in rows]]
        risk = [0.0, *[float(row["retained_error_rate"]) for row in rows]]
        accuracy = [float(row["retained_accuracy"]) for row in rows]
        axes[0].plot(coverage, risk, marker="o", markersize=2.5, color=MODEL_COLORS[run.spec.identifier], label=run.spec.identifier)
        axes[1].plot([float(row["coverage"]) for row in rows], accuracy, marker="o", markersize=2.5, color=MODEL_COLORS[run.spec.identifier], label=run.spec.identifier)
    axes[0].set(title="Risk–coverage", xlabel="Coverage", ylabel="Retained error rate", xlim=(0, 1), ylim=(0, 1))
    axes[1].set(title="Accuracy–coverage", xlabel="Coverage", ylabel="Retained accuracy", xlim=(0, 1), ylim=(0, 1.03))
    for axis in axes:
        _style_axis(axis)
        axis.legend(frameon=False, ncol=3, fontsize=8)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["risk_coverage"]).name)
    # Save a dedicated accuracy figure even though the paired chart is also retained.
    figure, axis = plt.subplots(figsize=(8.6, 5.2))
    for run in inputs.model_runs:
        rows = run.analysis["selective"]["rows"]
        axis.plot([float(row["coverage"]) for row in rows], [float(row["retained_accuracy"]) for row in rows], marker="o", markersize=2.5, color=MODEL_COLORS[run.spec.identifier], label=run.spec.identifier)
    axis.set(title="Accuracy–coverage comparison", xlabel="Coverage", ylabel="Retained accuracy", xlim=(0, 1), ylim=(0, 1.03))
    _style_axis(axis)
    axis.legend(frameon=False, ncol=3, fontsize=8)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["accuracy_coverage"]).name)
    figure, axes = plt.subplots(1, 2, figsize=(15.0, 5.0))
    for run in inputs.model_runs:
        rows = sorted(run.analysis["selective"]["rows"], key=lambda row: float(row["confidence_threshold"]))
        thresholds = [float(row["confidence_threshold"]) for row in rows]
        axes[0].step(thresholds, [int(row["retained_sample_count"]) for row in rows], where="post", color=MODEL_COLORS[run.spec.identifier], label=run.spec.identifier)
        axes[1].step(thresholds, [float(row["retained_error_rate"]) for row in rows], where="post", color=MODEL_COLORS[run.spec.identifier], label=run.spec.identifier)
    axes[0].set(title="Retained samples", xlabel="Inclusive confidence threshold", ylabel="Cases retained")
    axes[1].set(title="Retained error rate", xlabel="Inclusive confidence threshold", ylabel="Error rate")
    for axis in axes:
        _style_axis(axis)
        axis.legend(frameon=False, ncol=3, fontsize=8)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["selective_thresholds"]).name)


def _plot_roc_pr(figures_dir: Path, inputs: ValidatedComparisonInputs) -> None:
    plt = phase08.import_pyplot()
    for kind, key, title in (("roc", "roc", "One-vs-rest ROC"), ("precision_recall", "precision_recall", "One-vs-rest precision–recall")):
        figure, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), sharex=True, sharey=True)
        for class_index, (axis, class_name) in enumerate(zip(axes.flat, phase08.CLASS_NAMES)):
            if kind == "roc":
                axis.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1)
            for run in inputs.model_runs:
                metric = run.analysis["roc_pr"]["class_metrics"][class_index]
                curve = metric[kind]
                if kind == "roc":
                    axis.plot(curve["fpr"], curve["tpr"], color=MODEL_COLORS[run.spec.identifier], linewidth=1.7, label=f"{run.spec.identifier} AUC {float(metric['roc_auc']):.3f}")
                    axis.set(xlabel="False positive rate", ylabel="True positive rate")
                else:
                    axis.step(curve["recall"], curve["precision"], where="post", color=MODEL_COLORS[run.spec.identifier], linewidth=1.7, label=f"{run.spec.identifier} AP {float(metric['average_precision']):.3f}")
                    axis.set(xlabel="Recall", ylabel="Precision")
            axis.set(xlim=(0, 1), ylim=(0, 1.03), title=_display_class(class_name))
            _style_axis(axis)
        axes.flat[0].legend(frameon=False, fontsize=7.2)
        figure.suptitle(title + " · Validation only", color="#122447", fontweight="bold", fontsize=14)
        _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY[key]).name)


def _plot_agreement(figures_dir: Path, analysis: Mapping[str, Any]) -> None:
    agreement = analysis["agreement_rows"]
    labels = [spec.identifier for spec in EXPERIMENT_REGISTRY]
    _heatmap(
        figures_dir / Path(FIGURE_REFERENCE_BY_KEY["prediction_agreement"]).name,
        _matrix(agreement, "prediction_agreement"), labels, labels, "Pairwise hard-prediction agreement",
    )
    _heatmap(
        figures_dir / Path(FIGURE_REFERENCE_BY_KEY["error_jaccard"]).name,
        _matrix(agreement, "error_jaccard_similarity"), labels, labels, "Pairwise error-set Jaccard similarity",
    )
    plt = phase08.import_pyplot()
    exact_rows = [row for row in analysis["error_overlap_rows"] if row["row_type"] == "exact_error_intersection"]
    labels = ["None" if not row["model_ids"] else str(row["model_ids"]).replace("|", "+") for row in exact_rows]
    counts = [int(row["case_count"]) for row in exact_rows]
    figure, axis = plt.subplots(figsize=(16.5, 5.6))
    axis.bar(range(len(exact_rows)), counts, color="#0f766e")
    axis.set_xticks(range(len(exact_rows)), labels, rotation=55, ha="right", fontsize=7)
    axis.set_ylabel("Validation cases")
    axis.set_title("Exact Error Intersections (UpSet-style)", color="#122447", fontweight="bold")
    _style_axis(axis)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["error_upset"]).name)
    distribution = [row for row in analysis["error_overlap_rows"] if row["row_type"] == "error_count_distribution"]
    figure, axis = plt.subplots(figsize=(9.6, 5.0))
    bars = axis.bar([int(row["error_model_count"]) for row in distribution], [int(row["case_count"]) for row in distribution], color="#2563eb")
    for bar, row in zip(bars, distribution):
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(row["case_count"]), ha="center", va="bottom")
    axis.set_xticks(range(6))
    axis.set_xlabel("Models misclassifying a case")
    axis.set_ylabel("Validation cases")
    axis.set_title("Misclassification Count Across Five Models", color="#122447", fontweight="bold")
    _style_axis(axis)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["error_count_distribution"]).name)


def _plot_baseline_transitions(figures_dir: Path, analysis: Mapping[str, Any]) -> None:
    plt = phase08.import_pyplot()
    counts = analysis["baseline_transition_counts"]
    categories = ("baseline_error_corrected", "new_error_introduced", "persistent_error", "consistently_correct")
    readable = ("E00 errors corrected", "New errors", "Persistent errors", "Consistently correct")
    x = np.arange(len(ADVANCED_IDS))
    figure, axis = plt.subplots(figsize=(12.2, 5.6))
    bottom = np.zeros(len(ADVANCED_IDS))
    colors = ("#0f766e", "#b42318", "#d97706", "#2563eb")
    for category, label, color in zip(categories, readable, colors):
        values = np.asarray([int(counts[identifier].get(category, 0)) for identifier in ADVANCED_IDS])
        axis.bar(x, values, bottom=bottom, label=label, color=color)
        bottom += values
    axis.set_xticks(x, ADVANCED_IDS)
    axis.set_ylabel("Aligned Validation cases")
    axis.set_title("Baseline-to-Advanced Correctness Transitions", color="#122447", fontweight="bold")
    _style_axis(axis)
    axis.legend(frameon=False, ncol=2, fontsize=8.5)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["baseline_transitions"]).name)


def _plot_tumor_presence(figures_dir: Path, inputs: ValidatedComparisonInputs, analysis: Mapping[str, Any]) -> None:
    plt = phase08.import_pyplot()
    figure, axes = plt.subplots(2, 3, figsize=(15.0, 8.8), constrained_layout=True)
    labels = ["No tumor", "Tumor present"]
    for axis, run in zip(axes.flat, inputs.model_runs):
        values = np.asarray(run.analysis["tumor"]["confusion_matrix"], dtype=float)
        image = axis.imshow(values, cmap="BuGn", vmin=0, vmax=max(1, max(float(v) for v in values.flatten())))
        axis.set_xticks(range(2), labels, rotation=18, ha="right", fontsize=8)
        axis.set_yticks(range(2), labels, fontsize=8)
        axis.set_title(_model_label(run.spec.identifier), color="#122447", fontweight="bold", fontsize=10)
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(int(values[row, column])), ha="center", va="center", fontsize=11, fontweight="bold")
        axis.set_xlabel("Derived prediction", fontsize=8)
        axis.set_ylabel("Derived ground truth", fontsize=8)
    axes.flat[-1].axis("off")
    figure.colorbar(image, ax=list(axes.flat[:-1]), fraction=0.023, pad=0.02, label="Cases")
    figure.suptitle("Derived Tumor-presence Confusion Matrices", color="#122447", fontweight="bold", fontsize=14)
    figure.savefig(figures_dir / Path(FIGURE_REFERENCE_BY_KEY["tumor_confusions"]).name, format="png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    rows = analysis["tumor_rows"]
    x = np.arange(len(rows))
    figure, axis = plt.subplots(figsize=(12.2, 5.5))
    width = 0.2
    for offset, field, label, color in (
        (-1.5 * width, "sensitivity", "Sensitivity", "#0f766e"),
        (-0.5 * width, "specificity", "Specificity", "#2563eb"),
        (0.5 * width, "precision", "Precision", "#7c3aed"),
        (1.5 * width, "binary_f1", "F1", "#d97706"),
    ):
        axis.bar(x + offset, [float(row[field]) for row in rows], width, color=color, label=label)
    axis.set_xticks(x, [row["experiment_id"] for row in rows])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Derived binary metric")
    axis.set_title("Derived Tumor-presence Metrics", color="#122447", fontweight="bold")
    _style_axis(axis)
    axis.legend(frameon=False, ncol=4)
    _save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["tumor_metrics"]).name)


def create_all_figures(figures_dir: Path, inputs: ValidatedComparisonInputs, analysis: Mapping[str, Any]) -> None:
    """Create all comparison-owned figures from stored artifacts in staging only."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _plot_overall_performance(figures_dir, analysis)
    _plot_baseline_improvement(figures_dir, analysis)
    _plot_class_heatmaps(figures_dir, analysis)
    _draw_confusion_grid(figures_dir / Path(FIGURE_REFERENCE_BY_KEY["confusion_raw"]).name, inputs.model_runs, normalized=False)
    _draw_confusion_grid(figures_dir / Path(FIGURE_REFERENCE_BY_KEY["confusion_normalized"]).name, inputs.model_runs, normalized=True)
    _plot_training_dynamics(figures_dir, inputs)
    _plot_efficiency(figures_dir, analysis)
    _plot_confidence(figures_dir, inputs, analysis)
    _plot_calibration(figures_dir, inputs)
    _plot_selective(figures_dir, inputs)
    _plot_roc_pr(figures_dir, inputs)
    _plot_agreement(figures_dir, analysis)
    _plot_baseline_transitions(figures_dir, analysis)
    _plot_tumor_presence(figures_dir, inputs, analysis)
    actual = {path.name for path in figures_dir.iterdir() if path.is_file()}
    expected = {Path(reference).name for reference in FIGURE_REFERENCES}
    if actual != expected:
        raise MultiModelIntelligenceError(
            f"Comparison figure set is incomplete or unexpected: expected {sorted(expected)}, found {sorted(actual)}."
        )


def embedding_options_from_args(args: argparse.Namespace) -> asset_embedding.EmbeddingOptions:
    return asset_embedding.EmbeddingOptions(
        thumbnail_max_width=args.thumbnail_max_width,
        thumbnail_max_height=args.thumbnail_max_height,
        thumbnail_jpeg_quality=args.thumbnail_jpeg_quality,
        max_thumbnail_bytes=args.max_thumbnail_bytes,
        max_figure_bytes=args.max_embedded_figure_bytes,
        max_total_bytes=args.max_embedded_total_bytes,
        max_image_pixels=args.max_image_pixels,
    )


def required_asset_embedding(
    inputs: ValidatedComparisonInputs, figures_dir: Path, args: argparse.Namespace
) -> JsonDict:
    """Embed every chart and each of 411 Validation thumbnails once, bounded and deduplicated."""
    try:
        assets = asset_embedding.prepare_embedded_assets(
            data_root=inputs.data_root,
            figures_root=figures_dir,
            image_paths=[str(record["canonical_source_path"]) for record in inputs.model_runs[0].records],
            figure_references=FIGURE_REFERENCES,
            options=embedding_options_from_args(args),
        )
    except asset_embedding.AssetEmbeddingError as exception:
        raise MultiModelIntelligenceError(f"Could not prepare bounded dashboard assets: {exception}") from exception
    missing_figures = [key for key, asset in assets["figures"].items() if asset.get("status") != "embedded"]
    missing_images = [key for key, asset in assets["images"].items() if asset.get("status") != "embedded"]
    if missing_figures or missing_images:
        raise MultiModelIntelligenceError(
            "Refusing to publish a partial comparison dashboard with unavailable embedded assets: "
            f"figures={len(missing_figures)}, thumbnails={len(missing_images)}."
        )
    if int(assets["metrics"]["thumbnail_requested_count"]) != 411 or int(assets["metrics"]["thumbnail_embedded_count"]) != 411:
        raise MultiModelIntelligenceError("The comparison dashboard must embed exactly one bounded thumbnail for each 411 Validation cases.")
    return assets


def _case_csv_rows(case_rows: Sequence[Mapping[str, Any]]) -> list[JsonDict]:
    rows: list[JsonDict] = []
    for case in case_rows:
        row: JsonDict = {
            "canonical_source_path": case["canonical_source_path"],
            "source_provenance": case["source_provenance"],
            "true_class_name": case["true_class_name"],
            "true_class_index": case["true_class_index"],
            "model_count_incorrect": case["model_count_incorrect"],
            "models_disagree": case["models_disagree"],
            "all_models_correct": case["all_models_correct"],
            "common_failure": case["common_failure"],
            "all_advanced_models_incorrect": case["all_advanced_models_incorrect"],
            "baseline_corrected_by": "|".join(case["baseline_corrected_by"]),
            "new_error_introduced_by": "|".join(case["new_error_introduced_by"]),
        }
        for spec in EXPERIMENT_REGISTRY:
            prediction = case["predictions"][spec.identifier]
            prefix = spec.identifier.lower()
            row.update(
                {
                    f"{prefix}_predicted_class_name": prediction["predicted_class_name"],
                    f"{prefix}_predicted_class_index": prediction["predicted_class_index"],
                    f"{prefix}_is_correct": prediction["is_correct"],
                    f"{prefix}_max_softmax_probability": prediction["max_softmax_probability"],
                    f"{prefix}_predictive_entropy_nats": prediction["predictive_entropy_nats"],
                    f"{prefix}_normalized_predictive_entropy": prediction["normalized_predictive_entropy"],
                    f"{prefix}_top_2_probability_margin": prediction["top_2_probability_margin"],
                    f"{prefix}_high_confidence_error": prediction["is_high_confidence_error"],
                    f"{prefix}_tumor_false_negative": prediction["tumor_false_negative"],
                    f"{prefix}_tumor_false_positive": prediction["tumor_false_positive"],
                }
            )
            for index, value in enumerate(prediction["probabilities"]):
                row[f"{prefix}_probability_{index}_{phase08.INDEX_TO_CLASS[index]}"] = value
        rows.append(row)
    return rows


def metric_definitions() -> JsonDict:
    """Extend Phase 08 definitions with comparison-specific quantities."""
    definitions = dict(phase08.metric_definitions())
    definitions.update(
        {
            "multi_model_alignment": "Each experiment must independently provide exactly the same 411 approved Validation canonical source paths, ground-truth labels, and four-class mapping. Predictions are joined by canonical source path, never row position.",
            "prediction_agreement": "For a pair of models, the fraction of aligned approved Validation cases whose hard multiclass predictions are identical.",
            "error_set_jaccard": "For a pair of models, the number of shared incorrect cases divided by the union of incorrect cases. If both error sets are empty, this descriptive similarity is explicitly defined as 1.0.",
            "baseline_transition": "For one advanced model versus E00 on the same case: baseline error corrected, new error introduced, persistent error, or consistently correct.",
            "pareto_front": "For one recorded resource, a model is non-dominated when no recorded model has both equal-or-higher Validation macro F1 and equal-or-lower resource use with at least one strict improvement. Missing resource values are excluded rather than estimated.",
            "recorded_training_resources": "Peak GPU memory and duration values are recordings from completed training histories. They are not inference latency, throughput, deployment measurements, or clinical operating characteristics.",
        }
    )
    return definitions


def report_limitations() -> list[str]:
    return [
        "All performance, confidence, calibration, selective-prediction, ROC, precision-recall, agreement, transition, and tumor-presence results are Validation-only. No Test prediction artifact, Test image content, Test inference, or Test metric is used.",
        "The approved frozen manifest is read only to validate approval identity, bucket counts, and exact Validation membership. Original Training and Testing directory names in source paths are provenance labels, not split assignments.",
        "The same Validation split was used for checkpoint selection. Model comparisons and descriptive confidence thresholds can therefore be optimistic and need independent evaluation before any operational use.",
        "Patient-level independence remains unverified by the approved image-level split.",
        "Predictive entropy from a single stored softmax vector does not separately measure or validate epistemic uncertainty, aleatoric uncertainty, image quality, acquisition variability, or diagnostic uncertainty.",
        "Tumor-presence metrics are derived from the existing multiclass hard predictions. This phase does not train or evaluate a separate binary classifier.",
        "Recorded training resources do not establish inference latency, throughput, deployment efficiency, clinical utility, or hardware-independent performance.",
        "This phase does not retrain models, load checkpoints, run GPU inference, change probabilities, modify source images, labels, manifests, split assignments, or original training artifacts.",
        "The dashboard identifies metric-specific leaders and trade-offs only. It does not freeze a final model selection or create a weighted composite score.",
    ]


def _dashboard_payload(inputs: ValidatedComparisonInputs, analysis: Mapping[str, Any], assets: Mapping[str, Any], args: argparse.Namespace) -> JsonDict:
    histories = {run.spec.identifier: [dict(row) for row in run.history] for run in inputs.model_runs}
    return {
        "dashboardVersion": "neuroscope-phase-09b-multi-model-intelligence-presentation-refined-v1",
        "validationOnly": True,
        "classes": list(phase08.CLASS_NAMES),
        "experiments": [
            {
                "id": spec.identifier,
                "name": spec.display_name,
                "architecture": spec.architecture,
                "color": MODEL_COLORS[spec.identifier],
                "trainingDirectory": _relative(next(run.training_dir for run in inputs.model_runs if run.spec.identifier == spec.identifier)),
            }
            for spec in EXPERIMENT_REGISTRY
        ],
        "leaderboard": analysis["leaderboard"],
        "metricLeaders": analysis["metric_leaders"],
        "configurationRows": analysis["configuration_rows"],
        "classMetricRows": analysis["class_metrics_rows"],
        "calibrationRows": analysis["calibration_rows"],
        "efficiencyRows": analysis["efficiency_rows"],
        "paretoFronts": analysis["pareto_fronts"],
        "agreementRows": analysis["agreement_rows"],
        "errorOverlapRows": analysis["error_overlap_rows"],
        "baselineTransitionRows": analysis["baseline_transition_rows"],
        "baselineTransitionCounts": analysis["baseline_transition_counts"],
        "cases": analysis["case_rows"],
        "tumorRows": analysis["tumor_rows"],
        "sharedTumorFalseNegativePaths": analysis["shared_tumor_false_negative_paths"],
        "histories": histories,
        "modelAnalyses": {
            identifier: {
                "calibration": analyses["calibration"],
                "selective": analyses["selective"],
                "rocPr": analyses["roc_pr"],
                "confidence": {
                    "highConfidenceThreshold": analyses["confidence"]["high_confidence_threshold"],
                    "highConfidenceErrorCount": analyses["confidence"]["high_confidence_error_count"],
                    "thresholdAnalysis": analyses["confidence"]["threshold_analysis"],
                },
            }
            for identifier, analyses in analysis["analyses_by_id"].items()
        },
        "configuration": {
            "pageSize": args.page_size,
            "highConfidenceThreshold": args.high_confidence_threshold,
            "approvedValidationCount": len(inputs.approved_manifest.validation_samples),
            "approvalDirectory": _relative(inputs.approved_manifest.approval_dir),
            "finalAssignmentFingerprint": inputs.approved_manifest.final_assignment_fingerprint,
            "calibrationBinCount": phase08.CALIBRATION_BIN_COUNT,
        },
        "figureCatalog": [
            {"key": key, "reference": f"figures/{filename}", "title": title, "description": description}
            for key, filename, title, description in FIGURE_SPECS
        ],
        "embeddedFigures": assets["figures"],
        "embeddedImages": assets["images"],
        "assetEmbedding": assets["metrics"],
        "metricDefinitions": metric_definitions(),
        "limitations": report_limitations(),
        "safetyFlags": {
            "validation_only": True,
            "all_five_experiments_required": True,
            "approved_validation_membership_per_experiment_verified": True,
            "exact_411_unique_validation_samples_per_experiment_verified": True,
            "cross_model_path_ground_truth_and_class_mapping_alignment_verified": True,
            "probability_range_sum_argmax_and_correctness_verified": True,
            "stored_metric_reconciliation_verified": True,
            "test_prediction_artifacts_loaded": False,
            "test_images_decoded_or_inferred": False,
            "test_metrics_computed": False,
            "model_checkpoints_loaded": False,
            "gpu_inference_run": False,
            "training_run": False,
            "input_artifacts_modified": False,
        },
    }


def render_dashboard_html(
    inputs: ValidatedComparisonInputs,
    analysis: Mapping[str, Any],
    assets: Mapping[str, Any],
    args: argparse.Namespace,
) -> str:
    """Render an offline, DOM-safe, responsive multi-model research dashboard."""
    payload = _dashboard_payload(inputs, analysis, assets, args)
    embedded_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    template = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<base href="./">
<title>NeuroScope-AI · Multi-Model Classification Intelligence · Refined Presentation</title>
<style>
:root { color-scheme:light; --navy:#071b35; --navy-2:#123354; --teal:#0f766e; --teal-soft:#e7f6f3; --blue:#2563eb; --violet:#7c3aed; --amber:#b45309; --red:#b42318; --slate:#334155; --muted:#64748b; --line:#d9e3ed; --canvas:#f4f7fb; --panel:#fff; --shadow:0 10px 30px rgba(9,35,63,.07); --radius:14px; }
* { box-sizing:border-box; } html { scroll-behavior:smooth; } body { margin:0; background:var(--canvas); color:#15233a; font:14px/1.52 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }
button,input,select { font:inherit; } button { cursor:pointer; } button:focus-visible,input:focus-visible,select:focus-visible { outline:3px solid #35b6ad8d; outline-offset:2px; }
.hero { color:white; background:radial-gradient(circle at 82% 15%,#117e7a 0,#0f4e63 18%,transparent 46%),linear-gradient(124deg,#06162d,#11375a 65%,#0d5670); padding:38px max(24px,calc((100vw - 1640px)/2)); border-bottom:4px solid #30b4ac; }
.brand { display:flex; align-items:center; gap:11px; color:#a6f0ea; letter-spacing:.11em; font-size:11px; text-transform:uppercase; font-weight:760; } .brand-mark { display:grid; place-items:center; border:1px solid #8eece4; border-radius:9px; width:34px; height:34px; color:#d5fffb; font-size:17px; letter-spacing:-.08em; }
h1 { max-width:1000px; margin:12px 0 0; font-size:clamp(29px,4vw,43px); line-height:1.1; letter-spacing:-.04em; } .hero p { max-width:1070px; margin:12px 0 0; color:#dce9f3; font-size:15px; } .scope-pills { display:flex; flex-wrap:wrap; gap:8px; margin-top:18px; } .pill { display:inline-flex; align-items:center; gap:5px; padding:5px 10px; border:1px solid #8ce7e0; border-radius:999px; color:#d9fffb; background:#0e766b55; font-size:11px; font-weight:760; letter-spacing:.04em; text-transform:uppercase; }
.layout { display:grid; grid-template-columns:218px minmax(0,1fr); max-width:1640px; margin:0 auto; } .side-nav { position:sticky; top:0; align-self:start; max-height:100vh; overflow:auto; padding:18px 13px 28px; border-right:1px solid var(--line); background:#f8fbfd; } .side-nav .nav-label { color:#77899c; letter-spacing:.1em; text-transform:uppercase; font-size:10px; font-weight:800; padding:0 9px 7px; } .side-nav a { display:block; color:#40556b; text-decoration:none; border-radius:8px; padding:8px 9px; margin:2px 0; font-size:12px; font-weight:700; } .side-nav a:hover,.side-nav a:focus { background:#e4f3f2; color:#0a625c; }
main { min-width:0; padding:27px clamp(16px,3vw,38px) 42px; } section { scroll-margin-top:18px; } .section { margin:0 0 40px; } .section-heading { display:flex; justify-content:space-between; align-items:flex-end; gap:17px; margin-bottom:13px; } h2 { margin:0; color:var(--navy); letter-spacing:-.028em; font-size:25px; line-height:1.17; } h3 { margin:0 0 8px; color:#17375b; font-size:16px; } .section-caption { max-width:920px; color:var(--muted); margin:5px 0 0; }
.notice { border:1px solid #efd6ac; border-left:5px solid var(--amber); background:#fff8ed; color:#72420b; padding:12px 14px; border-radius:10px; margin:0 0 16px; } .notice strong { color:#894c08; } .safe-note { border:1px solid #bfe6df; border-left:5px solid var(--teal); background:var(--teal-soft); color:#0d5752; padding:12px 14px; border-radius:10px; }
.kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:12px; } .kpi { min-width:0; background:var(--panel); border:1px solid var(--line); border-radius:var(--radius); padding:14px; box-shadow:var(--shadow); } .kpi .label { color:var(--muted); display:block; font-size:11px; font-weight:760; } .kpi .value { color:var(--navy); display:block; margin-top:6px; font-size:24px; line-height:1.1; font-weight:790; letter-spacing:-.03em; overflow-wrap:normal; word-break:normal; } .kpi .detail { display:block; color:var(--muted); margin-top:6px; font-size:11px; }
.panel { min-width:0; background:var(--panel); border:1px solid var(--line); border-radius:var(--radius); padding:16px; box-shadow:var(--shadow); } .chart-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); align-items:start; gap:14px; } .chart { min-width:0; align-self:start; display:flex; flex-direction:column; margin:0; background:#fff; border:1px solid var(--line); border-radius:13px; padding:11px; box-shadow:0 2px 7px rgba(14,40,66,.035); } .chart img { display:block; width:100%; height:auto; min-height:0; max-height:none; object-fit:contain; background:#fbfdff; border-radius:8px; } .chart figcaption { font-weight:760; color:#253f5d; margin:9px 2px 2px; } .chart p { color:var(--muted); font-size:12px; margin:3px 2px 8px; } .chart-actions { display:flex; justify-content:flex-end; margin-top:auto; } .chart-placeholder { display:grid; min-height:170px; place-items:center; padding:16px; text-align:center; color:var(--red); background:#fff2f1; border:1px dashed #e4a7a2; border-radius:8px; }
.button { border:1px solid #b8c8d7; border-radius:8px; padding:8px 10px; background:#edf4f8; color:#153954; font-size:12px; font-weight:750; } .button:hover { background:#e1edf3; } .button.secondary { background:#fff; } .button:disabled { cursor:not-allowed; opacity:.48; }
.table-wrap { max-width:100%; overflow-x:auto; overflow-y:auto; overscroll-behavior-x:contain; border:1px solid var(--line); border-radius:12px; background:#fff; } table { border-collapse:collapse; width:max-content; min-width:100%; font-size:12px; } th,td { padding:9px 10px; border-bottom:1px solid #e5edf4; text-align:left; vertical-align:top; color:#40546a; white-space:nowrap; overflow-wrap:normal; word-break:normal; } th { position:sticky; top:0; z-index:1; background:#edf3f8; color:#30465e; font-size:11px; font-weight:800; } tr:last-child td { border-bottom:0; } tr:hover td { background:#f8fbfd; } .leader { display:inline-flex; align-items:center; padding:2px 6px; border-radius:999px; background:#dff5ee; color:#075b50; font-weight:800; font-size:10px; margin-left:5px; } .unavailable { color:#8a99a9; font-style:italic; }
.controls { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:11px; } label { display:grid; gap:5px; color:#3d546d; font-weight:750; font-size:11px; } input,select { min-width:0; border:1px solid #b9c9d7; border-radius:8px; color:#17283e; background:#fff; padding:9px; } .filter-note { color:var(--muted); font-size:11px; margin:12px 0 0; }
.pagination { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; margin:15px 0; } .page-readout { color:var(--muted); font-size:12px; }
.case-grid { display:grid; gap:15px; } .case-card { min-width:0; background:#fff; border:1px solid var(--line); border-radius:var(--radius); overflow:hidden; box-shadow:var(--shadow); } .case-card.common { border-top:4px solid var(--red); } .case-card.mixed { border-top:4px solid var(--amber); } .case-card.clear { border-top:4px solid var(--teal); } .case-body { padding:14px; } .case-head { display:flex; align-items:flex-start; gap:8px; flex-wrap:wrap; } .case-head h3 { margin:0 auto 0 0; overflow-wrap:normal; word-break:normal; } .badge { display:inline-flex; padding:3px 8px; border-radius:999px; background:#e8eff5; color:#3a536c; font-size:10px; font-weight:800; } .badge.good { background:#e2f5f0; color:#096057; } .badge.bad { background:#fff0e8; color:#9a4707; } .badge.danger { background:#ffe8e6; color:#a21e16; }
.case-layout { display:grid; grid-template-columns:132px minmax(0,1fr); gap:14px; margin-top:12px; } .thumbnail-button { display:grid; place-items:center; padding:0; width:132px; aspect-ratio:1/1; overflow:hidden; background:#edf3f7; border:1px solid #d5e0e9; border-radius:10px; } .thumbnail-button img { display:block; width:100%; height:100%; object-fit:contain; } .model-comparison-scroll { min-width:0; max-width:100%; overflow-x:auto; overscroll-behavior-x:contain; padding-bottom:4px; } .model-predictions { display:grid; grid-template-columns:repeat(5,minmax(238px,1fr)); min-width:1238px; gap:12px; align-items:stretch; } .model-prediction { min-width:238px; border:1px solid #dce6ee; border-radius:10px; padding:11px; background:#fcfeff; } .model-prediction.error { border-left:4px solid var(--amber); } .model-prediction.correct { border-left:4px solid var(--teal); } .prediction-title { display:flex; align-items:center; gap:6px; flex-wrap:nowrap; min-width:0; white-space:nowrap; font-size:12px; font-weight:800; color:#193757; } .prediction-title .badge { flex:0 0 auto; margin-left:auto; white-space:nowrap; } .prediction-facts { display:grid; grid-template-columns:max-content minmax(0,1fr); gap:3px 7px; margin:8px 0; font-size:11px; } .prediction-facts dt { color:var(--muted); white-space:nowrap; } .prediction-facts dd { min-width:0; margin:0; color:#344e68; font-weight:650; white-space:nowrap; overflow-wrap:normal; word-break:normal; font-variant-numeric:tabular-nums; } .probability-bars { display:grid; gap:5px; margin-top:8px; } .probability-row { display:grid; grid-template-columns:max-content minmax(44px,1fr) minmax(58px,max-content); gap:6px; align-items:center; color:#4b6076; font-size:10px; } .probability-row > span { white-space:nowrap; overflow-wrap:normal; word-break:normal; font-variant-numeric:tabular-nums; } .probability-track { min-width:44px; height:7px; overflow:hidden; background:#e5edf3; border-radius:999px; } .probability-fill { height:100%; border-radius:999px; background:#6a8da8; } .probability-row.predicted .probability-fill { background:var(--teal); } .source-path { color:var(--muted); border-top:1px solid #edf1f5; margin-top:12px; padding-top:9px; overflow-wrap:break-word; word-break:normal; font-size:11px; }
.summary-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:13px; } .summary-card { padding:14px; border:1px solid var(--line); border-radius:12px; background:#fff; } .summary-card p { margin:5px 0 0; color:#52677e; font-size:12px; } details { border:1px solid var(--line); border-radius:12px; background:#fff; padding:0 14px 14px; } summary { cursor:pointer; color:#254764; font-weight:800; padding:13px 0; } .list { display:grid; gap:8px; margin:0; padding-left:18px; } .list li { color:#455b70; } .footer { border-top:1px solid var(--line); color:var(--muted); font-size:12px; padding:22px 0 2px; }
dialog { width:min(1080px,96vw); max-width:1080px; border:1px solid var(--line); border-radius:14px; padding:0; box-shadow:0 22px 80px rgba(2,20,45,.36); } dialog::backdrop { background:rgba(4,21,41,.74); } .modal-content { padding:15px; background:#fff; } .modal-head { display:flex; justify-content:space-between; gap:12px; align-items:flex-start; } .modal-head h3 { margin:0; overflow-wrap:anywhere; } .modal-image { display:block; width:100%; max-height:70vh; object-fit:contain; background:#eff4f8; border-radius:9px; margin:14px 0; }
@media (max-width:1060px) { .layout { display:block; } .side-nav { position:sticky; z-index:5; top:0; display:flex; gap:2px; overflow-x:auto; max-height:none; white-space:nowrap; padding:7px 12px; border-right:0; border-bottom:1px solid var(--line); } .side-nav .nav-label { display:none; } .side-nav a { display:inline-block; margin:0; } } @media (max-width:720px) { .hero { padding:28px 17px; } main { padding:19px 13px 34px; } .section-heading { align-items:flex-start; flex-direction:column; gap:4px; } .chart-grid { grid-template-columns:1fr; } .case-layout { grid-template-columns:1fr; } .thumbnail-button { width:132px; max-width:100%; } .model-comparison-scroll { width:100%; } }
</style>
</head>
<body>
<header class="hero">
  <div class="brand"><span class="brand-mark" aria-hidden="true">N</span><span>NeuroScope-AI · Phase 09B · Presentation refinement</span></div>
  <h1>Multi-Model Classification Intelligence</h1>
  <p>Post-training research comparison of E00–E04 using existing approved Validation artifacts only. Stored probabilities, histories, and metadata are revalidated before comparison. The dashboard does not train, load checkpoints, run inference, or evaluate Test predictions.</p>
  <div class="scope-pills"><span class="pill">Validation-only</span><span class="pill">Five aligned experiments</span><span class="pill">No final model selection</span><span class="pill">Offline standalone dashboard</span></div>
</header>
<div class="layout">
<nav class="side-nav" aria-label="Dashboard sections"><span class="nav-label">Research sections</span><a href="#overview">Overview</a><a href="#configuration">Configuration</a><a href="#performance">Performance</a><a href="#dynamics">Dynamics</a><a href="#efficiency">Efficiency</a><a href="#confidence">Confidence</a><a href="#calibration">Calibration</a><a href="#selective">Selective prediction</a><a href="#roc-pr">ROC &amp; PR</a><a href="#agreement">Agreement</a><a href="#baseline-transitions">E00 transitions</a><a href="#case-explorer">Case explorer</a><a href="#tumor">Tumor presence</a><a href="#tradeoffs">Trade-offs</a><a href="#methodology">Methodology</a></nav>
<main>
<section id="overview" class="section"><div class="section-heading"><div><h2>Executive Overview</h2><p class="section-caption">Metric-specific leaders are highlighted independently. The Validation leaderboard is descriptive and does not freeze a final model selection.</p></div></div><div class="notice"><strong>Scope boundary.</strong> All models must independently cover the same 411 frozen approved Validation cases. Canonical source paths, not CSV row positions or original source-directory names, control alignment.</div><div id="overviewKpis" class="kpi-grid"></div><div class="panel" style="margin-top:15px"><h3>Model leaderboard</h3><div id="leaderboardTable" class="table-wrap"></div></div></section>
<section id="configuration" class="section"><div class="section-heading"><div><h2>Experiment Configuration</h2><p class="section-caption">Fields are read from immutable training artifacts. A blank legacy field is shown as unavailable rather than inferred.</p></div></div><div id="configurationTable" class="table-wrap"></div></section>
<section id="performance" class="section"><div class="section-heading"><div><h2>Performance and Class Intelligence</h2><p class="section-caption">Raw and normalized confusion matrices retain ground truth on rows and predictions on columns. Model colors remain fixed across all figures.</p></div></div><div id="performanceCharts" class="chart-grid"></div><div class="panel" style="margin-top:15px"><h3>Class-specific comparison</h3><div id="classMetricsTable" class="table-wrap"></div></div></section>
<section id="dynamics" class="section"><div class="section-heading"><div><h2>Training Dynamics and Generalization</h2><p class="section-caption">Training objective loss is deliberately separated from unsmoothed Validation NLL. Experiments can have different completed epoch counts.</p></div></div><div class="safe-note">The Train objective can include label smoothing for advanced runs. It is not presented as directly equivalent to the unsmoothed Validation loss/NLL.</div><div id="dynamicsCharts" class="chart-grid" style="margin-top:15px"></div></section>
<section id="efficiency" class="section"><div class="section-heading"><div><h2>Computational Efficiency</h2><p class="section-caption">Only recorded parameter counts, epoch durations, and peak training GPU-memory records are compared. Inference latency and deployment throughput were not benchmarked.</p></div></div><div id="efficiencyCharts" class="chart-grid"></div><div class="panel" style="margin-top:15px"><h3>Recorded efficiency and descriptive Pareto fronts</h3><div id="efficiencyTable" class="table-wrap"></div></div></section>
<section id="confidence" class="section"><div class="section-heading"><div><h2>Confidence and Uncertainty</h2><p class="section-caption">Maximum softmax probability, predictive entropy, and top-two margin reuse the Phase 08 definitions. Entropy is predictive only, not a separate validated uncertainty decomposition.</p></div></div><div id="confidenceKpis" class="kpi-grid" style="margin-bottom:15px"></div><div id="confidenceCharts" class="chart-grid"></div></section>
<section id="calibration" class="section"><div class="section-heading"><div><h2>Calibration Intelligence</h2><p class="section-caption">All reliability diagrams use the same 15 equal-width bins. Existing probabilities are measured only; no temperature scaling or probability adjustment is fitted.</p></div></div><div class="notice"><strong>Selection-set limitation.</strong> These Validation cases also informed best-checkpoint selection, so calibration results are descriptive and may be optimistic.</div><div id="calibrationCharts" class="chart-grid"></div><div class="panel" style="margin-top:15px"><h3>Calibration comparison</h3><div id="calibrationTable" class="table-wrap"></div></div></section>
<section id="selective" class="section"><div class="section-heading"><div><h2>Selective Prediction</h2><p class="section-caption">Risk–coverage and accuracy–coverage curves retain tied confidence scores together at inclusive thresholds. All thresholds are descriptive Validation-only analyses, not clinically validated operating thresholds.</p></div></div><div id="selectiveKpis" class="kpi-grid" style="margin-bottom:15px"></div><div id="selectiveCharts" class="chart-grid"></div><div class="panel" style="margin-top:15px"><h3>Selective-prediction comparison</h3><div id="selectiveTable" class="table-wrap"></div></div></section>
<section id="roc-pr" class="section"><div class="section-heading"><div><h2>ROC and Precision–Recall</h2><p class="section-caption">Comparable one-vs-rest ROC-AUC and average precision values are computed from the four stored probability columns for each experiment.</p></div></div><div id="rocPrKpis" class="kpi-grid" style="margin-bottom:15px"></div><div id="rocCharts" class="chart-grid"></div><div class="panel" style="margin-top:15px"><h3>Per-class ROC and precision–recall summaries</h3><div id="rocPrTable" class="table-wrap"></div></div></section>
<section id="agreement" class="section"><div class="section-heading"><div><h2>Model Agreement and Error Overlap</h2><p class="section-caption">Pairwise agreement, Jaccard error similarity, exact error intersections, all-correct/all-incorrect cases, advanced common failures, disagreements, and model-specific unique failures are retained in the report data.</p></div></div><div id="agreementCharts" class="chart-grid"></div><div class="panel" style="margin-top:15px"><h3>Pairwise agreement matrix</h3><div id="agreementTable" class="table-wrap"></div></div><details open style="margin-top:15px"><summary>Exact and named error overlap groups</summary><div id="errorOverlapTable" class="table-wrap"></div></details></section>
<section id="baseline-transitions" class="section"><div class="section-heading"><div><h2>Baseline Improvement Analysis</h2><p class="section-caption">Each advanced model is paired with E00 by canonical source path to show corrected baseline errors, new errors, persistent errors, and consistently correct cases.</p></div></div><div id="transitionCharts" class="chart-grid"></div><div class="panel" style="margin-top:15px"><h3>Transition summaries</h3><div id="transitionTable" class="table-wrap"></div></div></section>
<section id="case-explorer" class="section"><div class="section-heading"><div><h2>Interactive Multi-Model Case Explorer</h2><p class="section-caption">Every approved Validation case is available. Each card contains one bounded MRI thumbnail and side-by-side stored predictions from all five models. Click a thumbnail for enlarged inspection.</p></div></div><div class="panel"><div class="controls" aria-label="Case explorer filters"><label>Search cases<input id="caseSearch" type="search" placeholder="Source path or class"></label><label>Ground-truth class<select id="caseGroundTruth"><option value="">All classes</option></select></label><label>Model<select id="caseModel"><option value="">Any model</option></select></label><label>Correctness<select id="caseCorrectness"><option value="">Any outcome</option><option value="correct">Correct</option><option value="incorrect">Incorrect</option></select></label><label>High-confidence error<select id="caseHighConfidence"><option value="">Any confidence</option><option value="yes">Only high-confidence errors</option></select></label><label>Model disagreement<select id="caseDisagreement"><option value="">Any agreement state</option><option value="yes">Only disagreements</option></select></label><label>Common failure<select id="caseCommonFailure"><option value="">Any failure pattern</option><option value="yes">Incorrect by all five</option></select></label><label>Baseline-corrected<select id="caseBaselineCorrected"><option value="">Any transition</option><option value="yes">E00 error corrected</option></select></label><label>Newly introduced error<select id="caseNewError"><option value="">Any transition</option><option value="yes">New advanced-model error</option></select></label><label>Tumor false negative<select id="caseTumorFn"><option value="">Any</option><option value="yes">Only derived tumor false negatives</option></select></label><label>Tumor false positive<select id="caseTumorFp"><option value="">Any</option><option value="yes">Only derived tumor false positives</option></select></label><label>Sort<select id="caseSort"><option value="source">Source path</option><option value="errorsDesc">Most incorrect models</option><option value="baselineConfidenceDesc">E00 confidence descending</option><option value="selectedConfidenceDesc">Selected-model confidence descending</option></select></label></div><p class="filter-note">When a model is selected, correctness, high-confidence, transition, and tumor filters apply to that model. With “Any model,” a case matches when at least one model matches the selected condition.</p><p id="caseStatus" class="filter-note" aria-live="polite"></p></div><div class="pagination"><button id="casePrevious" class="button secondary" type="button">Previous</button><span id="casePage" class="page-readout"></span><button id="caseNext" class="button" type="button">Next</button></div><div id="caseCards" class="case-grid"></div></section>
<section id="tumor" class="section"><div class="section-heading"><div><h2>Tumor Presence Analysis</h2><p class="section-caption">This is a derived binary view: no_tumor versus any tumor class using existing multiclass ground truth and hard predictions. It is not a separately trained binary classifier.</p></div></div><div id="tumorCharts" class="chart-grid"></div><div class="panel" style="margin-top:15px"><h3>Derived binary metrics and shared tumor false negatives</h3><div id="tumorTable" class="table-wrap"></div></div></section>
<section id="tradeoffs" class="section"><div class="section-heading"><div><h2>Model Selection and Trade-offs</h2><p class="section-caption">The dashboard reports evidence and metric-specific leaders without inventing an arbitrary weighted composite score or freezing a final selection.</p></div></div><div id="tradeoffCards" class="summary-grid"></div></section>
<section id="methodology" class="section"><div class="section-heading"><div><h2>Methodology, Provenance, and Limitations</h2><p class="section-caption">The self-contained artifact documents its Validation-only scope, immutable input checks, definitions, and safety boundaries.</p></div></div><div class="summary-grid"><article class="summary-card"><h3>Artifact validation</h3><p id="provenanceSummary"></p></article><article class="summary-card"><h3>Image embedding</h3><p id="embeddingSummary"></p></article><article class="summary-card"><h3>Safety boundary</h3><p>Neither source images nor training artifacts are modified. Model checkpoints are not opened, inference is not run, and no Test metrics are computed.</p></article></div><div class="panel" style="margin-top:15px"><h3>Metric definitions</h3><ul id="definitionList" class="list"></ul></div><div class="panel" style="margin-top:15px"><h3>Known limitations</h3><ul id="limitationList" class="list"></ul></div></section>
<footer class="footer">NeuroScope-AI · Phase 09B Multi-Model Classification Intelligence · Validation-only post-training research analysis · No Test evaluation, retraining, checkpoint loading, inference, artifact modification, or final model selection.</footer>
</main></div>
<dialog id="imageDialog" aria-labelledby="imageDialogTitle"><div class="modal-content"><div class="modal-head"><h3 id="imageDialogTitle"></h3><button id="imageDialogClose" class="button secondary" type="button">Close</button></div><img id="imageDialogImage" class="modal-image" alt="Enlarged bounded MRI thumbnail"><div class="model-comparison-scroll"><div id="imageDialogDetails" class="model-predictions"></div></div></div></dialog>
<dialog id="chartDialog" aria-labelledby="chartDialogTitle"><div class="modal-content"><div class="modal-head"><h3 id="chartDialogTitle"></h3><button id="chartDialogClose" class="button secondary" type="button">Close</button></div><img id="chartDialogImage" class="modal-image" alt="Enlarged research chart"></div></dialog>
<script id="multi-model-intelligence-data" type="application/json">__PAYLOAD__</script>
<script>
(() => {
  'use strict';
  const data = JSON.parse(document.getElementById('multi-model-intelligence-data').textContent);
  const state = { casePage: 0 };
  const $ = (id) => document.getElementById(id);
  const text = (value, fallback = 'Unavailable in existing artifact') => value === null || value === undefined || value === '' ? fallback : String(value);
  const classLabel = (value) => text(value).replaceAll('_', ' ');
  const pct = (value, digits = 2) => value === null || value === undefined ? 'Unavailable' : `${(Number(value) * 100).toFixed(digits)}%`;
  const decimal = (value, digits = 4) => value === null || value === undefined ? 'Unavailable' : Number(value).toFixed(digits);
  const experiment = (id) => data.experiments.find(item => item.id === id);
  const modelName = (id) => { const item = experiment(id); return item ? `${item.id} · ${item.name}` : text(id); };
  const option = (select, value, label) => { const node = document.createElement('option'); node.value = value; node.textContent = label; select.append(node); };
  const makeKpi = (label, value, detail = '') => { const node = document.createElement('article'); node.className = 'kpi'; const labelNode = document.createElement('span'); labelNode.className = 'label'; labelNode.textContent = label; const valueNode = document.createElement('span'); valueNode.className = 'value'; valueNode.textContent = value; node.append(labelNode, valueNode); if (detail) { const detailNode = document.createElement('span'); detailNode.className = 'detail'; detailNode.textContent = detail; node.append(detailNode); } return node; };
  const addKpis = (containerId, values) => $(containerId).replaceChildren(...values.map(value => makeKpi(...value)));
  const leaderFor = (metric, id) => (data.metricLeaders[metric] || []).includes(id);
  const display = (value, formatter) => value === null || value === undefined || value === '' ? 'Unavailable' : formatter ? formatter(value) : String(value);

  function makeTable(containerId, columns, rows, options = {}) {
    const table = document.createElement('table'); const head = document.createElement('thead'); const headerRow = document.createElement('tr');
    columns.forEach(column => { const cell = document.createElement('th'); cell.scope = 'col'; cell.textContent = column.label; headerRow.append(cell); }); head.append(headerRow);
    const body = document.createElement('tbody'); rows.forEach(row => { const tr = document.createElement('tr'); columns.forEach(column => { const cell = document.createElement('td'); const raw = column.value ? column.value(row) : row[column.key]; const formatter = column.format; const value = display(raw, formatter); const valueNode = document.createElement('span'); valueNode.textContent = value; if (raw === null || raw === undefined || raw === '') valueNode.className = 'unavailable'; cell.append(valueNode); if (column.leaderMetric && leaderFor(column.leaderMetric, row.experiment_id)) { const badge = document.createElement('span'); badge.className = 'leader'; badge.textContent = 'Metric leader'; cell.append(badge); } tr.append(cell); }); body.append(tr); }); table.append(head, body); $(containerId).replaceChildren(table);
  }
  function figureCard(spec) { const figure = document.createElement('figure'); figure.className = 'chart'; const asset = data.embeddedFigures[spec.reference]; if (asset && asset.status === 'embedded') { const image = document.createElement('img'); image.src = asset.data_uri; image.alt = spec.title; image.decoding = 'async'; figure.append(image); } else { const placeholder = document.createElement('div'); placeholder.className = 'chart-placeholder'; placeholder.setAttribute('role', 'img'); placeholder.textContent = `Embedded chart unavailable: ${asset && asset.reason ? asset.reason : 'not embedded'}`; figure.append(placeholder); } const caption = document.createElement('figcaption'); caption.textContent = spec.title; const description = document.createElement('p'); description.textContent = spec.description; const actions = document.createElement('div'); actions.className = 'chart-actions'; const inspect = document.createElement('button'); inspect.type = 'button'; inspect.className = 'button secondary'; inspect.textContent = 'Inspect chart'; inspect.addEventListener('click', () => openChart(spec)); actions.append(inspect); figure.append(caption, description, actions); return figure; }
  function renderCharts(containerId, keys) { const catalog = new Map(data.figureCatalog.map(item => [item.key, item])); $(containerId).replaceChildren(...keys.map(key => figureCard(catalog.get(key)))); }
  function openChart(spec) { const asset = data.embeddedFigures[spec.reference]; if (!asset || asset.status !== 'embedded') return; $('chartDialogTitle').textContent = spec.title; $('chartDialogImage').src = asset.data_uri; const dialog = $('chartDialog'); if (typeof dialog.showModal === 'function') dialog.showModal(); else dialog.setAttribute('open', ''); }
  function closeDialog(id) { const dialog = $(id); if (typeof dialog.close === 'function') dialog.close(); else dialog.removeAttribute('open'); }
  $('chartDialogClose').addEventListener('click', () => closeDialog('chartDialog')); $('imageDialogClose').addEventListener('click', () => closeDialog('imageDialog'));
  function predictionPanel(id, prediction) { const panel = document.createElement('article'); panel.className = `model-prediction ${prediction.is_correct ? 'correct' : 'error'}`; const title = document.createElement('div'); title.className = 'prediction-title'; title.textContent = modelName(id); const badge = document.createElement('span'); badge.className = `badge ${prediction.is_correct ? 'good' : 'bad'}`; badge.textContent = prediction.is_correct ? 'Correct' : 'Incorrect'; title.append(badge); panel.append(title); const facts = document.createElement('dl'); facts.className = 'prediction-facts'; const addFact = (name, value) => { const dt = document.createElement('dt'); dt.textContent = name; const dd = document.createElement('dd'); dd.textContent = value; facts.append(dt, dd); }; addFact('Prediction', classLabel(prediction.predicted_class_name)); addFact('Confidence', pct(prediction.max_softmax_probability)); addFact('Entropy', `${decimal(prediction.predictive_entropy_nats, 3)} nats`); addFact('Top-two margin', decimal(prediction.top_2_probability_margin, 3)); panel.append(facts); const bars = document.createElement('div'); bars.className = 'probability-bars'; data.classes.forEach((className, index) => { const row = document.createElement('div'); row.className = `probability-row ${prediction.predicted_class_index === index ? 'predicted' : ''}`; const label = document.createElement('span'); label.textContent = classLabel(className); const track = document.createElement('div'); track.className = 'probability-track'; const fill = document.createElement('div'); fill.className = 'probability-fill'; fill.style.width = `${Math.max(0, Math.min(1, Number(prediction.probabilities[index]))) * 100}%`; fill.setAttribute('aria-label', `${classLabel(className)} probability ${pct(prediction.probabilities[index])}`); track.append(fill); const value = document.createElement('span'); value.textContent = pct(prediction.probabilities[index]); row.append(label, track, value); bars.append(row); }); panel.append(bars); return panel; }
  function openCase(caseRow) { const asset = data.embeddedImages[caseRow.canonical_source_path]; $('imageDialogTitle').textContent = `${classLabel(caseRow.true_class_name)} · ${caseRow.canonical_source_path}`; $('imageDialogImage').src = asset && asset.status === 'embedded' ? asset.data_uri : ''; const details = $('imageDialogDetails'); details.replaceChildren(...data.experiments.map(item => predictionPanel(item.id, caseRow.predictions[item.id]))); const dialog = $('imageDialog'); if (typeof dialog.showModal === 'function') dialog.showModal(); else dialog.setAttribute('open', ''); }
  function caseCard(caseRow) { const card = document.createElement('article'); card.className = `case-card ${caseRow.common_failure ? 'common' : caseRow.models_disagree ? 'mixed' : 'clear'}`; const body = document.createElement('div'); body.className = 'case-body'; const head = document.createElement('div'); head.className = 'case-head'; const heading = document.createElement('h3'); heading.textContent = classLabel(caseRow.true_class_name); head.append(heading); const errors = document.createElement('span'); errors.className = `badge ${caseRow.model_count_incorrect ? 'bad' : 'good'}`; errors.textContent = `${caseRow.model_count_incorrect} model${caseRow.model_count_incorrect === 1 ? '' : 's'} incorrect`; head.append(errors); if (caseRow.models_disagree) { const disagreement = document.createElement('span'); disagreement.className = 'badge'; disagreement.textContent = 'Models disagree'; head.append(disagreement); } if (caseRow.common_failure) { const common = document.createElement('span'); common.className = 'badge danger'; common.textContent = 'Common failure'; head.append(common); } body.append(head); const layout = document.createElement('div'); layout.className = 'case-layout'; const thumbnail = document.createElement('button'); thumbnail.type = 'button'; thumbnail.className = 'thumbnail-button'; thumbnail.setAttribute('aria-label', `Inspect MRI for ${caseRow.canonical_source_path}`); const asset = data.embeddedImages[caseRow.canonical_source_path]; if (asset && asset.status === 'embedded') { const image = document.createElement('img'); image.src = asset.data_uri; image.loading = 'lazy'; image.decoding = 'async'; image.alt = `Bounded MRI thumbnail: ${caseRow.canonical_source_path}`; thumbnail.append(image); } else { const unavailable = document.createElement('span'); unavailable.className = 'unavailable'; unavailable.textContent = 'Thumbnail unavailable'; thumbnail.append(unavailable); } thumbnail.addEventListener('click', () => openCase(caseRow)); layout.append(thumbnail); const comparisonScroll = document.createElement('div'); comparisonScroll.className = 'model-comparison-scroll'; comparisonScroll.setAttribute('aria-label', 'Side-by-side model predictions; scroll horizontally when needed'); const predictions = document.createElement('div'); predictions.className = 'model-predictions'; data.experiments.forEach(item => predictions.append(predictionPanel(item.id, caseRow.predictions[item.id]))); comparisonScroll.append(predictions); layout.append(comparisonScroll); body.append(layout); const source = document.createElement('div'); source.className = 'source-path'; source.textContent = `Source provenance: ${caseRow.source_provenance}`; body.append(source); card.append(body); return card; }
  function selectedPredictions(caseRow) { const id = $('caseModel').value; return id ? [[id, caseRow.predictions[id]]] : data.experiments.map(item => [item.id, caseRow.predictions[item.id]]); }
  function conditionMatches(caseRow, predicate) { return selectedPredictions(caseRow).some(([id, prediction]) => predicate(id, prediction)); }
  function transitionMatches(caseRow, transition) { const id = $('caseModel').value; if (id && id !== 'E00') return caseRow.baseline_transitions[id] === transition; return Object.values(caseRow.baseline_transitions).includes(transition); }
  function filteredCases() { const query = $('caseSearch').value.trim().toLocaleLowerCase(); const truth = $('caseGroundTruth').value; const correctness = $('caseCorrectness').value; const high = $('caseHighConfidence').value === 'yes'; const disagreement = $('caseDisagreement').value === 'yes'; const common = $('caseCommonFailure').value === 'yes'; const corrected = $('caseBaselineCorrected').value === 'yes'; const newError = $('caseNewError').value === 'yes'; const tumorFn = $('caseTumorFn').value === 'yes'; const tumorFp = $('caseTumorFp').value === 'yes'; const rows = data.cases.filter(caseRow => { const search = [caseRow.canonical_source_path, caseRow.true_class_name, ...Object.values(caseRow.predictions).map(value => value.predicted_class_name)].join(' ').toLocaleLowerCase(); if (query && !search.includes(query)) return false; if (truth && caseRow.true_class_name !== truth) return false; if (correctness && !conditionMatches(caseRow, (id, prediction) => correctness === 'correct' ? prediction.is_correct : !prediction.is_correct)) return false; if (high && !conditionMatches(caseRow, (id, prediction) => prediction.is_high_confidence_error)) return false; if (disagreement && !caseRow.models_disagree) return false; if (common && !caseRow.common_failure) return false; if (corrected && !transitionMatches(caseRow, 'baseline_error_corrected')) return false; if (newError && !transitionMatches(caseRow, 'new_error_introduced')) return false; if (tumorFn && !conditionMatches(caseRow, (id, prediction) => prediction.tumor_false_negative)) return false; if (tumorFp && !conditionMatches(caseRow, (id, prediction) => prediction.tumor_false_positive)) return false; return true; }); const sort = $('caseSort').value; const selected = $('caseModel').value || 'E00'; rows.sort((left, right) => { if (sort === 'errorsDesc') return Number(right.model_count_incorrect) - Number(left.model_count_incorrect) || left.canonical_source_path.localeCompare(right.canonical_source_path); if (sort === 'baselineConfidenceDesc') return Number(right.predictions.E00.max_softmax_probability) - Number(left.predictions.E00.max_softmax_probability) || left.canonical_source_path.localeCompare(right.canonical_source_path); if (sort === 'selectedConfidenceDesc') return Number(right.predictions[selected].max_softmax_probability) - Number(left.predictions[selected].max_softmax_probability) || left.canonical_source_path.localeCompare(right.canonical_source_path); return left.canonical_source_path.localeCompare(right.canonical_source_path); }); return rows; }
  function renderCases() { const rows = filteredCases(); const pageSize = Number(data.configuration.pageSize) || 18; const totalPages = Math.max(1, Math.ceil(rows.length / pageSize)); state.casePage = Math.max(0, Math.min(state.casePage, totalPages - 1)); const start = state.casePage * pageSize; const visible = rows.slice(start, start + pageSize); $('caseCards').replaceChildren(...visible.map(caseCard)); $('caseStatus').textContent = `${rows.length} of ${data.cases.length} approved Validation cases match the active filters.`; $('casePage').textContent = `Page ${state.casePage + 1} of ${totalPages} · showing ${visible.length} case(s)`; $('casePrevious').disabled = state.casePage === 0; $('caseNext').disabled = state.casePage >= totalPages - 1; }
  function renderOverview() { const leader = data.leaderboard.find(row => row.experiment_id === 'E00'); const topF1 = data.metricLeaders.macro_f1.join(', '); addKpis('overviewKpis', [['Approved Validation cases', String(data.configuration.approvedValidationCount), 'Complete, unique coverage for each model'], ['Experiment registry', String(data.experiments.length), 'E00 baseline plus four advanced runs'], ['Macro F1 leader(s)', topF1, 'Metric-specific Validation leader only'], ['E00 macro F1', pct(leader.macro_f1), 'Baseline reference'], ['High-confidence threshold', pct(data.configuration.highConfidenceThreshold, 0), 'Descriptive maximum-softmax threshold'], ['Shared tumor false negatives', String(data.sharedTumorFalseNegativePaths.length), 'Derived multiclass hard predictions']]); makeTable('leaderboardTable', [{key:'experiment_id',label:'ID'},{key:'model',label:'Model'},{key:'architecture',label:'Architecture'},{key:'accuracy',label:'Accuracy',format:value=>pct(value),leaderMetric:'accuracy'},{key:'macro_f1',label:'Macro F1',format:value=>pct(value),leaderMetric:'macro_f1'},{key:'balanced_accuracy',label:'Balanced accuracy',format:value=>pct(value),leaderMetric:'balanced_accuracy'},{key:'validation_nll',label:'Validation NLL',format:value=>decimal(value),leaderMetric:'validation_nll'},{key:'correct_predictions',label:'Correct',leaderMetric:'correct_predictions'},{key:'incorrect_predictions',label:'Incorrect',leaderMetric:'incorrect_predictions'},{key:'best_epoch',label:'Best epoch'},{key:'completed_epochs',label:'Completed epochs'},{key:'macro_f1_improvement_over_e00',label:'Macro F1 Δ vs E00',format:value=>`${Number(value) >= 0 ? '+' : ''}${Number(value).toFixed(4)}`,leaderMetric:'macro_f1_improvement_over_e00'},{key:'high_confidence_error_count',label:'High-conf. errors',leaderMetric:'high_confidence_error_count'},{key:'tumor_false_negative_count',label:'Tumor FN',leaderMetric:'tumor_false_negative_count'},{key:'tumor_false_positive_count',label:'Tumor FP',leaderMetric:'tumor_false_positive_count'}], data.leaderboard); }
  function renderConfiguration() { makeTable('configurationTable', [{key:'experiment_id',label:'ID'},{key:'model',label:'Model'},{key:'architecture',label:'Architecture'},{key:'pretrained_weights',label:'Pretrained weights'},{key:'parameter_count_total',label:'Total parameters',format:value=>Number(value).toLocaleString()},{key:'optimizer',label:'Optimizer'},{key:'initial_learning_rate',label:'Initial learning rate',format:value=>Number(value).toExponential(2)},{key:'weight_decay',label:'Weight decay',format:value=>Number(value).toExponential(2)},{key:'label_smoothing',label:'Label smoothing',format:value=>decimal(value,3)},{key:'augmentation',label:'Train augmentation'},{key:'scheduler',label:'Scheduler name'},{key:'scheduler_detail',label:'Scheduler details'},{key:'batch_size',label:'Batch size'},{key:'seed',label:'Seed'},{key:'early_stopping_configuration',label:'Early stopping'}], data.configurationRows); }
  function renderPerformance() { renderCharts('performanceCharts', ['overall_performance','overall_performance_zoom','baseline_improvement','precision_heatmap','recall_heatmap','f1_heatmap','confusion_raw','confusion_normalized']); makeTable('classMetricsTable', [{key:'experiment_id',label:'ID'},{key:'model',label:'Model'},{key:'class_name',label:'Class',format:value=>classLabel(value)},{key:'support',label:'Support'},{key:'precision',label:'Precision',format:value=>pct(value)},{key:'recall',label:'Recall',format:value=>pct(value)},{key:'f1',label:'F1',format:value=>pct(value)},{key:'roc_auc',label:'ROC-AUC',format:value=>decimal(value)},{key:'average_precision',label:'Average precision',format:value=>decimal(value)},{key:'f1_delta_vs_e00',label:'F1 Δ vs E00',format:value=>`${Number(value) >= 0 ? '+' : ''}${Number(value).toFixed(4)}`}], data.classMetricRows); }
  function renderEfficiency() { renderCharts('efficiencyCharts', ['efficiency_resources','efficiency_tradeoffs']); makeTable('efficiencyTable', [{key:'experiment_id',label:'ID'},{key:'model',label:'Model'},{key:'parameter_count_total',label:'Total parameters',format:value=>Number(value).toLocaleString()},{key:'peak_recorded_training_gpu_memory_mb',label:'Peak GPU MiB',format:value=>decimal(value,1)},{key:'median_epoch_duration_seconds',label:'Median epoch seconds',format:value=>decimal(value,2)},{key:'total_recorded_epoch_duration_seconds',label:'Total epoch seconds',format:value=>decimal(value,2)},{key:'completed_epochs',label:'Completed epochs'},{key:'macro_f1',label:'Macro F1',format:value=>pct(value)},{key:'pareto_front_parameter_count',label:'F1/params Pareto',format:value=>value ? 'Yes' : 'No'},{key:'pareto_front_gpu_memory',label:'F1/GPU Pareto',format:value=>value ? 'Yes' : 'No'},{key:'pareto_front_training_duration',label:'F1/duration Pareto',format:value=>value ? 'Yes' : 'No'}], data.efficiencyRows); }
  function renderConfidence() { const total = data.leaderboard.reduce((sum, row) => sum + Number(row.high_confidence_error_count), 0); addKpis('confidenceKpis', [['High-confidence error threshold', pct(data.configuration.highConfidenceThreshold, 0), 'Same threshold for every model'], ['Total high-confidence errors', String(total), 'Summed across model artifacts'], ['Lowest high-confidence error count', data.metricLeaders.high_confidence_error_count.join(', '), 'Metric-specific leader(s)'], ['Entropy definition', 'Shannon entropy', 'Natural logs; predictive entropy only']]); renderCharts('confidenceCharts', ['confidence_distribution','entropy_distribution','margin_distribution','confidence_thresholds']); }
  function renderCalibration() { renderCharts('calibrationCharts', ['reliability','confidence_histograms','classwise_reliability']); makeTable('calibrationTable', [{key:'experiment_id',label:'ID'},{key:'model',label:'Model'},{key:'calibration_bin_count',label:'Bins'},{key:'top_label_ece',label:'Top-label ECE',format:value=>decimal(value,4)},{key:'maximum_calibration_error',label:'Maximum calibration error',format:value=>decimal(value,4)},{key:'multiclass_brier_score',label:'Multiclass Brier',format:value=>decimal(value,4)},{key:'negative_log_likelihood',label:'NLL',format:value=>decimal(value,4)}], data.calibrationRows); }
  function renderSelective() { const rows = data.experiments.map(item => { const selective = data.modelAnalyses[item.id].selective; const full = selective.rows[selective.rows.length - 1]; return {experiment_id:item.id, model:item.name, aurc:selective.aurc, tied_confidence_group_count:selective.rows.length, full_coverage_retained_count:full.retained_sample_count, full_coverage_error_rate:full.retained_error_rate}; }); const lowest = Math.min(...rows.map(row => Number(row.aurc))); const leaders = rows.filter(row => Math.abs(Number(row.aurc) - lowest) < 1e-12).map(row => row.experiment_id).join(', '); addKpis('selectiveKpis', [['Lowest AURC', decimal(lowest, 5), `Model(s): ${leaders}; lower is better`], ['Tie handling', 'Grouped', 'Exact tied confidence scores retained together'], ['Threshold scope', 'Descriptive', 'Validation-only, not clinically validated']]); renderCharts('selectiveCharts', ['risk_coverage','accuracy_coverage','selective_thresholds']); makeTable('selectiveTable', [{key:'experiment_id',label:'ID'},{key:'model',label:'Model'},{key:'aurc',label:'AURC',format:value=>decimal(value,5)},{key:'tied_confidence_group_count',label:'Distinct tied-score groups'},{key:'full_coverage_retained_count',label:'Full-coverage retained cases'},{key:'full_coverage_error_rate',label:'Full-coverage error rate',format:value=>pct(value)}], rows); }
  function renderRocPr() { const rows = data.experiments.map(item => { const metrics = data.modelAnalyses[item.id].rocPr; return {experiment_id:item.id, model:item.name, macro_roc_auc:metrics.macro_roc_auc, macro_average_precision:metrics.macro_average_precision}; }); const maxAuc = Math.max(...rows.map(row => Number(row.macro_roc_auc))); const maxAp = Math.max(...rows.map(row => Number(row.macro_average_precision))); addKpis('rocPrKpis', [['Best macro ROC-AUC', pct(maxAuc, 2), `Model(s): ${rows.filter(row => Math.abs(Number(row.macro_roc_auc) - maxAuc) < 1e-12).map(row => row.experiment_id).join(', ')}`], ['Best macro average precision', pct(maxAp, 2), `Model(s): ${rows.filter(row => Math.abs(Number(row.macro_average_precision) - maxAp) < 1e-12).map(row => row.experiment_id).join(', ')}`], ['Curve scope', 'One-vs-rest', 'Stored Validation probabilities only']]); renderCharts('rocCharts', ['roc','precision_recall']); makeTable('rocPrTable', [{key:'experiment_id',label:'ID'},{key:'model',label:'Model'},{key:'class_name',label:'Class',format:value=>classLabel(value)},{key:'roc_auc',label:'ROC-AUC',format:value=>decimal(value)},{key:'average_precision',label:'Average precision',format:value=>decimal(value)},{key:'support',label:'Positive support'}], data.classMetricRows); }
  function renderAgreement() { renderCharts('agreementCharts', ['prediction_agreement','error_jaccard','error_upset','error_count_distribution']); const upper = data.agreementRows.filter(row => data.experiments.findIndex(item => item.id === row.model_a_id) <= data.experiments.findIndex(item => item.id === row.model_b_id)); makeTable('agreementTable', [{key:'model_a_id',label:'Model A'},{key:'model_b_id',label:'Model B'},{key:'same_prediction_count',label:'Same prediction cases'},{key:'prediction_agreement',label:'Agreement',format:value=>pct(value)},{key:'error_intersection_count',label:'Shared errors'},{key:'error_union_count',label:'Error union'},{key:'error_jaccard_similarity',label:'Error Jaccard',format:value=>decimal(value,4)},{key:'empty_error_set_handling',label:'Empty-set handling'}], upper); makeTable('errorOverlapTable', [{key:'row_type',label:'Row type'},{key:'category',label:'Category'},{key:'model_ids',label:'Model set'},{key:'error_model_count',label:'Error-model count'},{key:'case_count',label:'Case count'},{key:'status',label:'Status'},{key:'case_paths',label:'Canonical source paths'}], data.errorOverlapRows); }
  function renderTransitions() { renderCharts('transitionCharts', ['baseline_transitions']); const rows = []; Object.entries(data.baselineTransitionCounts).forEach(([id, values]) => { rows.push({experiment_id:id, model:modelName(id), baseline_error_corrected:values.baseline_error_corrected || 0, new_error_introduced:values.new_error_introduced || 0, persistent_error:values.persistent_error || 0, consistently_correct:values.consistently_correct || 0}); }); makeTable('transitionTable', [{key:'experiment_id',label:'Advanced ID'},{key:'model',label:'Model'},{key:'baseline_error_corrected',label:'E00 errors corrected'},{key:'new_error_introduced',label:'New errors introduced'},{key:'persistent_error',label:'Persistent errors'},{key:'consistently_correct',label:'Consistently correct'}], rows); }
  function renderTumor() { renderCharts('tumorCharts', ['tumor_confusions','tumor_metrics']); makeTable('tumorTable', [{key:'experiment_id',label:'ID'},{key:'model',label:'Model'},{key:'true_positive',label:'TP'},{key:'true_negative',label:'TN'},{key:'false_negative',label:'FN'},{key:'false_positive',label:'FP'},{key:'sensitivity',label:'Sensitivity',format:value=>pct(value)},{key:'specificity',label:'Specificity',format:value=>pct(value)},{key:'precision',label:'Precision',format:value=>pct(value)},{key:'binary_f1',label:'F1',format:value=>pct(value)},{key:'shared_tumor_false_negative_case_count',label:'Shared tumor FN cases'},{key:'shared_tumor_false_negative_case_paths',label:'Shared tumor FN source paths'}], data.tumorRows); }
  function renderTradeoffs() { const card = (title, details) => { const node = document.createElement('article'); node.className = 'summary-card'; const heading = document.createElement('h3'); heading.textContent = title; const paragraph = document.createElement('p'); paragraph.textContent = details; node.append(heading, paragraph); return node; }; const cards = []; Object.entries(data.metricLeaders).forEach(([metric, ids]) => cards.push(card(metric.replaceAll('_',' '), `Validation metric leader(s): ${ids.map(modelName).join(', ')}.`))); cards.push(card('Recorded-resource Pareto fronts', `F1/parameters: ${data.paretoFronts.parameter_count.join(', ') || 'Unavailable because no parameter counts were recorded'}. F1/GPU memory: ${data.paretoFronts.gpu_memory.join(', ') || 'Unavailable'}. F1/training duration: ${data.paretoFronts.training_duration.join(', ') || 'Unavailable'}.`)); cards.push(card('Selection boundary', 'No weighted composite score or final model selection is created in Phase 09B. Calibration, selective prediction, error patterns, and recorded resources remain separate evidence streams.')); $('tradeoffCards').replaceChildren(...cards); }
  function populateCaseFilters() { data.classes.forEach(name => option($('caseGroundTruth'), name, classLabel(name))); data.experiments.forEach(item => option($('caseModel'), item.id, modelName(item.id))); }
  function renderMethodology() { const config = data.configuration; $('provenanceSummary').textContent = `Approval-record hashing and the frozen manifest binding were verified. Each of five experiments independently supplied complete unique coverage of ${config.approvedValidationCount} approved Validation cases and was aligned by canonical source path. Frozen assignment fingerprint: ${config.finalAssignmentFingerprint}.`; const embedding = data.assetEmbedding; $('embeddingSummary').textContent = `${embedding.thumbnail_embedded_count} bounded MRI thumbnails and ${embedding.figure_embedded_count} PNG figures are embedded as Data URIs. Each source thumbnail is embedded once and reused by path across the case explorer.`; const defs = $('definitionList'); defs.replaceChildren(); Object.entries(data.metricDefinitions).forEach(([name, definition]) => { const item = document.createElement('li'); const strong = document.createElement('strong'); strong.textContent = `${name.replaceAll('_',' ')}: `; item.append(strong, document.createTextNode(definition)); defs.append(item); }); const limits = $('limitationList'); limits.replaceChildren(); data.limitations.forEach(value => { const item = document.createElement('li'); item.textContent = value; limits.append(item); }); }
  function bindCaseEvents() { const ids = ['caseSearch','caseGroundTruth','caseModel','caseCorrectness','caseHighConfidence','caseDisagreement','caseCommonFailure','caseBaselineCorrected','caseNewError','caseTumorFn','caseTumorFp','caseSort']; ids.forEach(id => $(id).addEventListener(id === 'caseSearch' ? 'input' : 'change', () => { state.casePage = 0; renderCases(); })); $('casePrevious').addEventListener('click', () => { state.casePage -= 1; renderCases(); }); $('caseNext').addEventListener('click', () => { state.casePage += 1; renderCases(); }); }
  renderOverview(); renderConfiguration(); renderPerformance(); renderCharts('dynamicsCharts', ['training_loss','training_accuracy','training_macro_f1','learning_rate','generalization_gap','early_stopping']); renderEfficiency(); renderConfidence(); renderCalibration(); renderSelective(); renderRocPr(); renderAgreement(); renderTransitions(); renderTumor(); renderTradeoffs(); populateCaseFilters(); bindCaseEvents(); renderCases(); renderMethodology();
})();
</script>
</body>
</html>
"""
    return template.replace("__PAYLOAD__", embedded_json)


def build_summary(
    inputs: ValidatedComparisonInputs,
    analysis: Mapping[str, Any],
    assets: Mapping[str, Any],
    html_size_bytes: int,
    source_snapshot_after: Mapping[str, Any],
) -> JsonDict:
    """Create a durable, machine-readable record of provenance and computed results."""
    return {
        "schema_version": "1.0",
        "report_version": "neuroscope-phase-09b-multi-model-intelligence-presentation-refined-v1",
        "status": "completed_validation_only",
        "generated_at_utc": utc_now(),
        "validation_only": True,
        "test_evaluation_performed": False,
        "experiment_registry": [
            {
                "id": run.spec.identifier,
                "display_name": run.spec.display_name,
                "architecture": run.spec.architecture,
                "training_directory": _relative(run.training_dir),
                "required_artifacts": [
                    phase08.TRAINING_CONFIG_FILENAME,
                    phase08.TRAINING_SUMMARY_FILENAME,
                    phase08.HISTORY_FILENAME,
                    phase08.PREDICTIONS_FILENAME,
                ],
            }
            for run in inputs.model_runs
        ],
        "input_artifact_provenance": inputs.input_fingerprints,
        "input_artifact_schemas": {
            "approved_manifest_csv_columns": list(final_dataset.APPROVED_MANIFEST_FIELDS),
            "history_csv_columns": list(phase08.HISTORY_FIELDS),
            "validation_predictions_csv_columns": list(phase08.PREDICTION_FIELDS),
            "training_config_schema_version": "1.0",
            "training_summary_schema_version": "1.0",
        },
        "frozen_approval_validation": {
            "approval_directory": _relative(inputs.approved_manifest.approval_dir),
            "approval_version": inputs.approved_manifest.approval_record.get("approval_version"),
            "approval_status": inputs.approved_manifest.approval_record.get("approval_status"),
            "approved_manifest_hash_verified": True,
            "final_assignment_fingerprint": inputs.approved_manifest.final_assignment_fingerprint,
            "approved_bucket_counts": dict(inputs.approved_manifest.bucket_counts),
            "approved_validation_sample_count": len(inputs.approved_manifest.validation_samples),
            "per_experiment_exact_unique_validation_sample_count": {
                run.spec.identifier: len(run.records) for run in inputs.model_runs
            },
            "cross_model_canonical_path_alignment_verified": True,
            "cross_model_ground_truth_alignment_verified": True,
            "class_mapping_verified": dict(phase08.CLASS_TO_INDEX),
            "prediction_argmax_and_correctness_verified": True,
            "probability_range_finiteness_and_sum_verified": True,
            "best_checkpoint_metric_reconciliation_verified": True,
            "validation_nll_reconciled_with_stored_best_summary": True,
        },
        "source_image_snapshot": {
            "before_embedding": inputs.validation_source_snapshot,
            "after_embedding": source_snapshot_after,
            "unchanged_during_report_generation": inputs.validation_source_snapshot == source_snapshot_after,
        },
        "safety_flags": {
            "no_training": True,
            "no_model_checkpoint_loading": True,
            "no_gpu_inference": True,
            "no_test_prediction_artifact_loading": True,
            "no_test_image_decoding_or_evaluation": True,
            "no_test_metrics": True,
            "no_manifest_modification": True,
            "no_source_image_modification": True,
            "no_label_or_assignment_modification": True,
            "original_source_directory_names_treated_as_provenance_only": True,
            "output_directory_create_only": True,
        },
        "performance_overview": {
            "validation_sample_count": len(inputs.approved_manifest.validation_samples),
            "leaderboard": analysis["leaderboard"],
            "metric_specific_leaders": analysis["metric_leaders"],
            "final_model_selected": False,
            "weighted_composite_score_created": False,
        },
        "calibration_and_selective_analysis": {
            "calibration_bin_count": phase08.CALIBRATION_BIN_COUNT,
            "high_confidence_error_threshold": DEFAULT_HIGH_CONFIDENCE_THRESHOLD,
            "tied_confidence_handling": "Exact ties are grouped and retained together at inclusive thresholds.",
            "temperature_scaling_fitted": False,
            "probabilities_modified": False,
        },
        "agreement_and_transition_analysis": {
            "pairwise_agreement_rows": len(analysis["agreement_rows"]),
            "exact_error_intersections_include_empty_sets": True,
            "baseline_transition_case_rows": len(analysis["baseline_transition_rows"]),
            "shared_tumor_false_negative_case_count": len(analysis["shared_tumor_false_negative_paths"]),
        },
        "efficiency_analysis": {
            "recorded_fields_only": [
                "parameter counts", "peak recorded training GPU memory", "median epoch duration", "total epoch duration"
            ],
            "unmeasured_claims_excluded": ["inference latency", "throughput", "deployment efficiency"],
            "pareto_fronts": analysis["pareto_fronts"],
        },
        "html_asset_embedding": {
            **dict(assets["metrics"]),
            "all_requested_assets_embedded": True,
            "thumbnail_deduplication_verified": int(assets["metrics"]["thumbnail_requested_count"]) == 411
            and int(assets["metrics"]["thumbnail_embedded_count"]) == 411,
            "standalone_html_size_bytes": html_size_bytes,
        },
        "metric_definitions": metric_definitions(),
        "limitations": report_limitations(),
        "outputs": {
            "dashboard": DASHBOARD_FILENAME,
            "summary": SUMMARY_FILENAME,
            "leaderboard": "model_leaderboard.csv",
            "class_metrics": "class_metrics_comparison.csv",
            "calibration": "calibration_comparison.csv",
            "efficiency": "efficiency_comparison.csv",
            "agreement": "prediction_agreement_matrix.csv",
            "error_overlap": "error_overlap.csv",
            "baseline_transitions": "baseline_transition_analysis.csv",
            "case_comparison": "case_comparison.csv",
            "tumor_presence": "tumor_presence_comparison.csv",
            "figures_directory": FIGURES_DIRECTORY_NAME,
        },
    }


def verify_inputs_unchanged(inputs: ValidatedComparisonInputs) -> JsonDict:
    """Fail closed when immutable artifacts or displayed Validation pixels change mid-build."""
    current_runs: list[ModelRun] = []
    for run in inputs.model_runs:
        current_runs.append(
            ModelRun(
                spec=run.spec,
                training_dir=run.training_dir,
                config=run.config,
                summary=run.summary,
                history=run.history,
                records=run.records,
                analysis=run.analysis,
                configuration=run.configuration,
                input_fingerprints=phase08.input_fingerprints(run.training_dir, inputs.approved_manifest),
            )
        )
    current = _comparison_fingerprints(current_runs, inputs.approved_manifest)
    if current != inputs.input_fingerprints:
        raise MultiModelIntelligenceError("A training or approval artifact changed while the comparison output was generated.")
    try:
        source_snapshot = phase08.validation_source_snapshot(
            inputs.data_root,
            inputs.model_runs[0].records,
            inputs.approved_manifest.validation_samples,
            maximum_pixels=inputs.max_image_pixels,
        )
    except phase08.BaselineIntelligenceError as exception:
        raise _raise_from_phase08(exception) from exception
    if source_snapshot != inputs.validation_source_snapshot:
        raise MultiModelIntelligenceError("An approved Validation source image changed while the comparison output was generated.")
    return source_snapshot


def _write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    phase08.write_csv(path, fields, rows)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    phase08.write_json(path, payload)


def _write_text(path: Path, text: str) -> None:
    phase08.write_text(path, text)


def publish_staged_bundle(staging: Path, output_dir: Path) -> None:
    """Publish a new bundle only through exclusive creation, never overwrite."""
    if output_dir.exists():
        raise MultiModelIntelligenceError(f"Refusing to overwrite existing comparison output: {output_dir}")
    try:
        output_dir.mkdir()
    except FileExistsError as exception:
        raise MultiModelIntelligenceError(
            f"Comparison output appeared during staging; refusing to overwrite it: {output_dir}"
        ) from exception
    marker = output_dir / ".incomplete_multi_model_intelligence_bundle"
    try:
        phase08.write_create_only_text(marker, "multi-model intelligence publication incomplete\n")
        for child in sorted(staging.iterdir(), key=lambda path: path.name):
            target = output_dir / child.name
            if child.is_dir():
                phase08.copy_directory_create_only(child, target)
            else:
                phase08.copy_file_create_only(child, target)
        marker.unlink()
        phase08.fsync_directory_if_supported(output_dir)
    except Exception:
        # A partial output keeps the marker and is never silently replaced by a retry.
        raise


def write_dashboard_bundle(
    inputs: ValidatedComparisonInputs, analysis: Mapping[str, Any], args: argparse.Namespace
) -> Path:
    """Stage every required Phase 09B output, revalidate inputs, then publish create-only."""
    output_dir = inputs.output_dir
    if output_dir.exists():
        raise MultiModelIntelligenceError(f"Refusing to overwrite existing comparison output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".multi_model_intelligence_", dir=output_dir.parent))
    try:
        figures_dir = staging / FIGURES_DIRECTORY_NAME
        create_all_figures(figures_dir, inputs, analysis)
        assets = required_asset_embedding(inputs, figures_dir, args)
        html_page = render_dashboard_html(inputs, analysis, assets, args)
        _write_csv(staging / "model_leaderboard.csv", LEADERBOARD_FIELDS, analysis["leaderboard"])
        _write_csv(staging / "class_metrics_comparison.csv", CLASS_METRICS_FIELDS, analysis["class_metrics_rows"])
        _write_csv(staging / "calibration_comparison.csv", CALIBRATION_FIELDS, analysis["calibration_rows"])
        _write_csv(staging / "efficiency_comparison.csv", EFFICIENCY_FIELDS, analysis["efficiency_rows"])
        _write_csv(staging / "prediction_agreement_matrix.csv", AGREEMENT_FIELDS, analysis["agreement_rows"])
        _write_csv(staging / "error_overlap.csv", ERROR_OVERLAP_FIELDS, analysis["error_overlap_rows"])
        _write_csv(staging / "baseline_transition_analysis.csv", BASELINE_TRANSITION_FIELDS, analysis["baseline_transition_rows"])
        _write_csv(staging / "case_comparison.csv", CASE_COMPARISON_FIELDS, _case_csv_rows(analysis["case_rows"]))
        _write_csv(staging / "tumor_presence_comparison.csv", TUMOR_PRESENCE_FIELDS, analysis["tumor_rows"])
        _write_text(staging / DASHBOARD_FILENAME, html_page)
        source_snapshot_after = verify_inputs_unchanged(inputs)
        summary = build_summary(inputs, analysis, assets, (staging / DASHBOARD_FILENAME).stat().st_size, source_snapshot_after)
        _write_json(staging / SUMMARY_FILENAME, summary)
        expected = {
            DASHBOARD_FILENAME,
            SUMMARY_FILENAME,
            "model_leaderboard.csv",
            "class_metrics_comparison.csv",
            "calibration_comparison.csv",
            "efficiency_comparison.csv",
            "prediction_agreement_matrix.csv",
            "error_overlap.csv",
            "baseline_transition_analysis.csv",
            "case_comparison.csv",
            "tumor_presence_comparison.csv",
            FIGURES_DIRECTORY_NAME,
        }
        actual = {path.name for path in staging.iterdir()}
        if actual != expected:
            raise MultiModelIntelligenceError(
                f"Staged output set is incomplete or unexpected: expected {sorted(expected)}, found {sorted(actual)}."
            )
        publish_staged_bundle(staging, output_dir)
        shutil.rmtree(staging, ignore_errors=True)
        return output_dir
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def validate_arguments(args: argparse.Namespace) -> None:
    """Validate report-only controls before opening immutable artifacts."""
    if isinstance(args.page_size, bool) or not isinstance(args.page_size, int) or args.page_size < 1:
        raise MultiModelIntelligenceError("--page-size must be a positive integer.")
    if not _is_finite_number(args.high_confidence_threshold) or not 0 <= float(args.high_confidence_threshold) <= 1:
        raise MultiModelIntelligenceError("--high-confidence-threshold must be a finite value in [0, 1].")
    if not math.isclose(float(args.high_confidence_threshold), DEFAULT_HIGH_CONFIDENCE_THRESHOLD, rel_tol=0.0, abs_tol=1e-12):
        raise MultiModelIntelligenceError("Phase 09B fixes --high-confidence-threshold at 0.90 for all five models.")
    if not _is_finite_number(args.low_confidence_correct_threshold) or not 0 <= float(args.low_confidence_correct_threshold) <= 1:
        raise MultiModelIntelligenceError("--low-confidence-correct-threshold must be a finite value in [0, 1].")
    embedding_options_from_args(args).validate()


def resolve_main_paths(args: argparse.Namespace) -> JsonDict:
    """Resolve the fixed registry and create-only report location inside project boundaries."""
    try:
        approval_dir = final_dataset.resolve_reports_artifact_path(args.approval_dir, must_exist=True, directory=True)
        data_root = final_dataset.resolve_project_path(args.data_root, must_exist=True, directory=True)
        output_dir = final_dataset.resolve_reports_artifact_path(args.output_dir, must_exist=False, directory=True)
        experiment_dirs = {
            spec.identifier: final_dataset.resolve_reports_artifact_path(
                spec.default_training_dir, must_exist=True, directory=True
            )
            for spec in EXPERIMENT_REGISTRY
        }
    except final_dataset.FinalDatasetError as exception:
        raise MultiModelIntelligenceError(str(exception)) from exception
    if output_dir.parent != REPORTS_DIR.resolve() or output_dir.name != REFINED_OUTPUT_DIRECTORY_NAME:
        raise MultiModelIntelligenceError(
            "Phase 09B presentation refinement output must be the new "
            "reports/classification_comparison_refined directory."
        )
    if output_dir.exists():
        raise MultiModelIntelligenceError(f"Refusing to overwrite existing comparison output: {output_dir}")
    return {
        "approval_dir": approval_dir,
        "data_root": data_root,
        "output_dir": output_dir,
        "experiment_dirs": experiment_dirs,
    }


def generate_dashboard(args: argparse.Namespace) -> Path:
    """Execute the read-only five-model Phase 09B comparison workflow."""
    validate_arguments(args)
    paths = resolve_main_paths(args)
    inputs = validate_inputs(args, paths)
    analysis = build_analysis(inputs)
    return write_dashboard_bundle(inputs, analysis, args)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse only post-training analysis controls; experiment paths are fixed by registry."""
    parser = argparse.ArgumentParser(
        description=(
            "Build the read-only NeuroScope-AI Phase 09B multi-model Validation intelligence dashboard. "
            "No model checkpoints, GPU inference, training, or Test evaluation are used."
        )
    )
    parser.add_argument("--approval-dir", type=Path, default=DEFAULT_APPROVAL_DIR)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--high-confidence-threshold", type=float, default=DEFAULT_HIGH_CONFIDENCE_THRESHOLD)
    parser.add_argument("--low-confidence-correct-threshold", type=float, default=phase08.DEFAULT_LOW_CONFIDENCE_CORRECT_THRESHOLD)
    parser.add_argument("--thumbnail-max-width", type=int, default=asset_embedding.DEFAULT_THUMBNAIL_MAX_WIDTH)
    parser.add_argument("--thumbnail-max-height", type=int, default=asset_embedding.DEFAULT_THUMBNAIL_MAX_HEIGHT)
    parser.add_argument("--thumbnail-jpeg-quality", type=int, default=asset_embedding.DEFAULT_THUMBNAIL_JPEG_QUALITY)
    parser.add_argument("--max-thumbnail-bytes", type=int, default=asset_embedding.DEFAULT_MAX_THUMBNAIL_BYTES)
    parser.add_argument("--max-embedded-figure-bytes", type=int, default=asset_embedding.DEFAULT_MAX_FIGURE_BYTES)
    parser.add_argument("--max-embedded-total-bytes", type=int, default=DEFAULT_MAX_EMBEDDED_TOTAL_BYTES)
    parser.add_argument("--max-image-pixels", type=int, default=asset_embedding.DEFAULT_MAX_IMAGE_PIXELS)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    """Run exactly one create-only Phase 09B dashboard action."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        output_dir = generate_dashboard(args)
    except (
        MultiModelIntelligenceError,
        phase08.BaselineIntelligenceError,
        final_dataset.FinalDatasetError,
        asset_embedding.AssetEmbeddingError,
        OSError,
        ValueError,
        RuntimeError,
        csv.Error,
        json.JSONDecodeError,
    ) as exception:
        LOGGER.error("Phase 09B multi-model intelligence dashboard was not generated: %s", exception)
        return 2
    LOGGER.info("Phase 09B multi-model intelligence dashboard created: %s", output_dir)
    LOGGER.info("Validation-only comparison complete. No Test evaluation, training, checkpoint loading, or inference was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
