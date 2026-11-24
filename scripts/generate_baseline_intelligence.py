#!/usr/bin/env python3
"""Create a standalone, validation-only ResNet18 baseline intelligence dashboard.

This post-training report reads the frozen approval record, approved manifest,
training history, training metadata, and existing validation predictions.  It
never loads model checkpoints, performs inference, evaluates the Test split, or
modifies datasets, manifests, labels, or source images.
"""

from __future__ import annotations

import argparse
import csv
import errno
import hashlib
import json
import logging
import math
import os
import shutil
import stat
import tempfile
import warnings
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import dashboard_asset_embedding as asset_embedding
import final_strategy_b_dataset as final_dataset
import generate_near_duplicate_review as near_review
import plan_group_stratified_split as planner


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "classification"
DEFAULT_TRAINING_DIR = REPORTS_DIR / "training" / "resnet18_baseline_v1"
DEFAULT_APPROVAL_DIR = (
    REPORTS_DIR
    / "split_v2"
    / "approvals"
    / "final_dataset_candidate_v1_approval_20261124"
)
DEFAULT_OUTPUT_DIR = DEFAULT_TRAINING_DIR / "intelligence_v1"

APPROVAL_RECORD_FILENAME = "approval_record.json"
APPROVED_MANIFEST_FILENAME = "approved_final_split_manifest.csv"
HISTORY_FILENAME = "history.csv"
TRAINING_CONFIG_FILENAME = "training_config.json"
TRAINING_SUMMARY_FILENAME = "training_summary.json"
PREDICTIONS_FILENAME = "validation_predictions.csv"
DASHBOARD_FILENAME = "baseline_intelligence.html"
SUMMARY_FILENAME = "baseline_intelligence_summary.json"
FIGURES_DIRECTORY_NAME = "figures"

CLASS_TO_INDEX = {
    "glioma_tumor": 0,
    "meningioma_tumor": 1,
    "no_tumor": 2,
    "pituitary_tumor": 3,
}
INDEX_TO_CLASS = {index: name for name, index in CLASS_TO_INDEX.items()}
CLASS_NAMES = tuple(INDEX_TO_CLASS[index] for index in range(len(INDEX_TO_CLASS)))
NO_TUMOR_CLASS = "no_tumor"
APPROVED_BUCKETS = ("Train", "Validation", "Test")
EXPECTED_BUCKET_COUNTS = {
    "Train": 1882,
    "Validation": 411,
    "Test": 399,
    "Excluded": 178,
}

HISTORY_FIELDS = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "train_macro_f1",
    "validation_loss",
    "validation_accuracy",
    "validation_macro_f1",
    "learning_rate",
    "epoch_duration_seconds",
    "peak_gpu_memory_mb",
)
PREDICTION_FIELDS = (
    "canonical_source_path",
    "true_class_name",
    "true_class_index",
    "predicted_class_name",
    "predicted_class_index",
    "is_correct",
    *(f"probability_{CLASS_TO_INDEX[name]}_{name}" for name in CLASS_NAMES),
)
PREDICTION_ANALYSIS_FIELDS = (
    *PREDICTION_FIELDS,
    "max_softmax_probability",
    "top_2_probability_margin",
    "prediction_entropy_nats",
    "normalized_prediction_entropy",
    "true_class_probability",
    "confusion_pair",
    "actual_tumor_present",
    "predicted_tumor_present",
    "tumor_false_negative",
    "tumor_false_positive",
    "is_high_confidence_error",
    "is_low_confidence_correct",
)
ERROR_ANALYSIS_FIELDS = (*PREDICTION_ANALYSIS_FIELDS, "error_rank_by_confidence")
CALIBRATION_FIELDS = (
    "scope",
    "class_name",
    "class_index",
    "bin_index",
    "bin_lower_bound",
    "bin_upper_bound",
    "bin_interval",
    "sample_count",
    "accuracy_or_positive_rate",
    "mean_confidence",
    "absolute_gap",
    "ece_contribution",
)
SELECTIVE_CURVE_FIELDS = (
    "confidence_threshold",
    "threshold_comparison",
    "tie_group_size",
    "retained_sample_count",
    "rejected_sample_count",
    "coverage",
    "retained_correct_count",
    "retained_error_count",
    "retained_accuracy",
    "retained_error_rate",
)
CLASS_METRIC_FIELDS = (
    "class_name",
    "class_index",
    "support",
    "predicted_count",
    "true_positive",
    "false_positive",
    "false_negative",
    "true_negative",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
)
ROC_PR_FIELDS = (
    "scope",
    "class_name",
    "class_index",
    "support",
    "negative_support",
    "roc_auc",
    "average_precision",
    "roc_curve_point_count",
    "precision_recall_curve_point_count",
)

CALIBRATION_BIN_COUNT = 15
PROBABILITY_SUM_TOLERANCE = 1e-6
METRIC_TOLERANCE = 1e-6
VALIDATION_LOSS_TOLERANCE = 1e-5
DEFAULT_HIGH_CONFIDENCE_THRESHOLD = 0.90
DEFAULT_LOW_CONFIDENCE_CORRECT_THRESHOLD = 0.60
DEFAULT_PAGE_SIZE = 24
DEFAULT_MAX_EMBEDDED_TOTAL_BYTES = 64_000_000
FIGURE_DPI = 220

FIGURE_SPECS = (
    ("training_loss", "training_loss_curves.png", "Training and validation loss", "Cross-entropy loss by completed epoch."),
    ("training_accuracy", "training_accuracy_curves.png", "Training and validation accuracy", "Accuracy by completed epoch."),
    ("training_macro_f1", "training_macro_f1_curves.png", "Training and validation macro F1", "Four-class macro F1 by completed epoch."),
    ("generalization_gap", "generalization_gap.png", "Epoch-wise generalization gap", "Training minus validation accuracy and macro F1."),
    ("class_support", "class_support_distribution.png", "Validation class support", "Approved validation samples by ground-truth class."),
    ("class_metrics", "class_metrics.png", "Class-wise precision, recall, and F1", "Validation-only one-vs-rest class metrics."),
    ("confusion_raw", "confusion_matrix_raw.png", "Raw validation confusion matrix", "Rows are actual classes. Columns are predicted classes."),
    ("confusion_normalized", "confusion_matrix_row_normalized.png", "Row-normalized validation confusion matrix", "Rows are normalized by ground-truth class support."),
    ("confidence_distribution", "confidence_distributions.png", "Confidence distributions", "Maximum softmax probability for correct and incorrect predictions."),
    ("confidence_boxplot", "confidence_boxplot.png", "Confidence box plot", "Maximum softmax probability grouped by correctness."),
    ("entropy_distribution", "entropy_distribution.png", "Predictive entropy distribution", "Shannon entropy in natural-log units, grouped by correctness."),
    ("margin_distribution", "margin_distribution.png", "Top-2 probability margin distribution", "Highest minus second-highest class probability, grouped by correctness."),
    ("confidence_entropy", "confidence_vs_entropy.png", "Confidence versus predictive entropy", "Each point is one validation prediction."),
    ("confidence_margin", "confidence_vs_margin.png", "Confidence versus top-2 margin", "Each point is one validation prediction."),
    ("high_confidence_errors", "high_confidence_error_threshold_analysis.png", "High-confidence error threshold analysis", "Error count and error rate among predictions retained at each confidence threshold."),
    ("reliability", "reliability_diagram.png", "Top-label reliability diagram", "Observed correctness compared with mean maximum softmax probability."),
    ("calibration_histogram", "calibration_confidence_histogram.png", "Confidence histogram by calibration bin", "Validation prediction counts in 15 equal-width top-label confidence bins."),
    ("classwise_reliability", "classwise_reliability_diagrams.png", "Class-wise one-vs-rest reliability", "One-vs-rest probability calibration on the checkpoint-selection validation set."),
    ("risk_coverage", "risk_coverage_curve.png", "Risk-coverage curve", "Retained validation error rate as predictions are retained by decreasing confidence."),
    ("accuracy_coverage", "accuracy_coverage_curve.png", "Accuracy-coverage curve", "Retained validation accuracy as predictions are retained by decreasing confidence."),
    ("threshold_retained", "confidence_threshold_retained_samples.png", "Confidence threshold versus retained samples", "All samples tied at a confidence threshold are retained together."),
    ("threshold_error_rate", "confidence_threshold_error_rate.png", "Confidence threshold versus error rate", "Error rate among retained validation samples."),
    ("roc", "roc_curves.png", "One-vs-rest ROC curves", "Multiclass validation ROC curves from existing probability columns."),
    ("precision_recall", "precision_recall_curves.png", "One-vs-rest precision-recall curves", "Multiclass validation precision-recall curves from existing probability columns."),
    ("tumor_confusion", "tumor_presence_confusion_matrix.png", "Derived tumor-presence confusion matrix", "Derived from multiclass hard predictions. It is not a separately trained binary classifier."),
)
FIGURE_REFERENCES = tuple(f"figures/{filename}" for _, filename, _, _ in FIGURE_SPECS)
FIGURE_REFERENCE_BY_KEY = {key: f"figures/{filename}" for key, filename, _, _ in FIGURE_SPECS}

LOGGER = logging.getLogger("neuroscope.generate_baseline_intelligence")
JsonDict = dict[str, Any]


class BaselineIntelligenceError(RuntimeError):
    """Raised when a validation-only report input is missing, unsafe, or inconsistent."""


@dataclass(frozen=True)
class ApprovedValidationSample:
    """One canonical source image assigned to the frozen Validation split."""

    canonical_source_path: str
    class_name: str
    class_index: int
    exact_group_id: str
    pixel_sha256: str


@dataclass(frozen=True)
class ApprovedManifest:
    """Validated frozen-manifest state needed by this post-training report."""

    approval_dir: Path
    approval_record_path: Path
    approved_manifest_path: Path
    validation_samples: Mapping[str, ApprovedValidationSample]
    bucket_counts: Mapping[str, int]
    final_assignment_fingerprint: str
    approval_record: Mapping[str, Any]
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class ValidatedInputs:
    """Read-only inputs successfully verified before dashboard generation begins."""

    training_dir: Path
    output_dir: Path
    data_root: Path
    approved_manifest: ApprovedManifest
    history: tuple[JsonDict, ...]
    training_config: Mapping[str, Any]
    training_summary: Mapping[str, Any]
    prediction_records: tuple[JsonDict, ...]
    input_fingerprints: Mapping[str, Any]
    validation_source_snapshot: Mapping[str, Any]
    max_image_pixels: int = asset_embedding.DEFAULT_MAX_IMAGE_PIXELS


def utc_now() -> str:
    """Return an explicit UTC timestamp for report provenance."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def project_relative(path: Path) -> str:
    """Render a project-contained path portably while retaining external test paths."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def sha256_file(path: Path) -> str:
    """Hash one regular artifact incrementally without changing it."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def require_regular_file(path: Path, label: str) -> Path:
    """Require a non-symlink regular file before reading trusted report content."""
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise BaselineIntelligenceError(f"{label} must be a regular non-symlink file: {candidate}")
    return candidate.resolve()


def immutable_file_metadata(path: Path, label: str) -> JsonDict:
    """Capture the content fingerprint and size of one read-only input artifact."""
    checked = require_regular_file(path, label)
    return {
        "path": project_relative(checked),
        "sha256": sha256_file(checked),
        "size_bytes": checked.stat().st_size,
    }


def require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    """Require a JSON object at a documented schema field."""
    if not isinstance(value, Mapping):
        raise BaselineIntelligenceError(f"{field} must be a JSON object.")
    return value


def require_text(value: Any, field: str, *, allow_blank: bool = False) -> str:
    """Require non-control text before it becomes a path, label, or report value."""
    if not isinstance(value, str):
        raise BaselineIntelligenceError(f"{field} must be text.")
    normalized = value.strip()
    if not normalized and not allow_blank:
        raise BaselineIntelligenceError(f"{field} must not be blank.")
    if "\x00" in normalized or "\r" in normalized or "\n" in normalized:
        raise BaselineIntelligenceError(f"{field} must not contain NUL or line breaks.")
    return normalized


def require_sha256(value: Any, field: str) -> str:
    """Require a lowercase SHA-256 digest."""
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise BaselineIntelligenceError(f"{field} must be a lowercase 64-character SHA-256 digest.")
    return value


def parse_explicit_bool(value: Any, field: str, row_number: int | None = None) -> bool:
    """Parse only unambiguous CSV or JSON Boolean values."""
    if isinstance(value, bool):
        return value
    normalized = str(value or "").strip().casefold()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    suffix = "" if row_number is None else f" in row {row_number}"
    raise BaselineIntelligenceError(f"{field}{suffix} must be an explicit true or false value.")


def parse_bounded_int(
    value: Any,
    field: str,
    *,
    lower: int,
    upper: int | None = None,
    row_number: int | None = None,
) -> int:
    """Parse a bounded integer without accepting Boolean values."""
    if isinstance(value, bool):
        raise BaselineIntelligenceError(f"{field} must be an integer.")
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError) as exception:
        suffix = "" if row_number is None else f" in row {row_number}"
        raise BaselineIntelligenceError(f"{field}{suffix} must be an integer.") from exception
    if parsed < lower or (upper is not None and parsed > upper):
        range_text = f"at least {lower}" if upper is None else f"between {lower} and {upper}"
        suffix = "" if row_number is None else f" in row {row_number}"
        raise BaselineIntelligenceError(f"{field}{suffix} must be {range_text}.")
    return parsed


def parse_finite_float(
    value: Any,
    field: str,
    *,
    lower: float | None = None,
    upper: float | None = None,
    row_number: int | None = None,
) -> float:
    """Parse one finite numeric value with an optional inclusive range."""
    if isinstance(value, bool):
        raise BaselineIntelligenceError(f"{field} must be numeric.")
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError) as exception:
        suffix = "" if row_number is None else f" in row {row_number}"
        raise BaselineIntelligenceError(f"{field}{suffix} must be numeric.") from exception
    if not math.isfinite(parsed):
        suffix = "" if row_number is None else f" in row {row_number}"
        raise BaselineIntelligenceError(f"{field}{suffix} must be finite.")
    if lower is not None and parsed < lower:
        suffix = "" if row_number is None else f" in row {row_number}"
        raise BaselineIntelligenceError(f"{field}{suffix} must be at least {lower}.")
    if upper is not None and parsed > upper:
        suffix = "" if row_number is None else f" in row {row_number}"
        raise BaselineIntelligenceError(f"{field}{suffix} must be at most {upper}.")
    return parsed


def read_json_object(path: Path, label: str) -> JsonDict:
    """Read a regular JSON artifact only when its top-level value is an object."""
    checked = require_regular_file(path, label)
    try:
        with checked.open("r", encoding="utf-8") as source:
            payload = json.load(source)
    except (OSError, json.JSONDecodeError) as exception:
        raise BaselineIntelligenceError(f"Could not read {label}: {exception}") from exception
    if not isinstance(payload, dict):
        raise BaselineIntelligenceError(f"{label} must contain a JSON object.")
    return payload


def read_csv_exact(path: Path, fieldnames: Sequence[str], label: str) -> list[dict[str, str]]:
    """Read a CSV only when it exactly preserves the established artifact schema."""
    checked = require_regular_file(path, label)
    try:
        with checked.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != list(fieldnames):
                raise BaselineIntelligenceError(
                    f"{label} columns do not match the required schema: {', '.join(fieldnames)}"
                )
            rows: list[dict[str, str]] = []
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise BaselineIntelligenceError(f"{label} row {row_number} has extra values.")
                rows.append({field: row.get(field, "") for field in fieldnames})
            return rows
    except csv.Error as exception:
        raise BaselineIntelligenceError(f"Could not parse {label}: {exception}") from exception


def validate_data_root(data_root: Path) -> Path:
    """Require a concrete, regular raw-image root before resolving logical paths."""
    candidate = Path(data_root)
    if candidate.is_symlink() or not candidate.is_dir():
        raise BaselineIntelligenceError(f"Raw classification image root is missing or unsafe: {candidate}")
    return candidate.resolve()


def resolve_raw_image_path(data_root: Path, canonical_source_path: str, row_number: int = 0) -> Path:
    """Resolve a logical MRI path only when every component remains inside the raw root.

    The resolver rejects POSIX traversal, backslashes, NUL, symlink components, and
    non-regular leaves.  It intentionally treats original Training/Testing folder
    names as provenance-only path components, never as approved assignments.
    """
    root = validate_data_root(data_root)
    value = require_text(canonical_source_path, "canonical_source_path")
    if "\\" in value:
        raise BaselineIntelligenceError(
            f"canonical_source_path in row {row_number} must use safe POSIX separators."
        )
    relative = PurePosixPath(value)
    if (
        not relative.parts
        or relative.is_absolute()
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise BaselineIntelligenceError(
            f"canonical_source_path in row {row_number} is not a safe relative path."
        )
    lexical = root.joinpath(*relative.parts)
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        try:
            mode = os.lstat(cursor).st_mode
        except FileNotFoundError as exception:
            raise BaselineIntelligenceError(
                f"Referenced MRI image does not exist for row {row_number}: {value}"
            ) from exception
        if stat.S_ISLNK(mode):
            raise BaselineIntelligenceError(
                f"Referenced MRI image uses an unsafe symlink component for row {row_number}: {value}"
            )
    if not stat.S_ISREG(os.lstat(lexical).st_mode):
        raise BaselineIntelligenceError(
            f"Referenced MRI image is not a regular file for row {row_number}: {value}"
        )
    resolved = lexical.resolve()
    if resolved != root and root not in resolved.parents:
        raise BaselineIntelligenceError(
            f"Referenced MRI image escapes the raw classification image root for row {row_number}: {value}"
        )
    return lexical


def validate_approval_record(
    record: Mapping[str, Any], approval_record_path: Path, manifest_path: Path
) -> JsonDict:
    """Validate the frozen approval identity and manifest checksum/size binding."""
    if record.get("schema_version") != "1.0":
        raise BaselineIntelligenceError("approval_record.json has an unsupported schema_version.")
    if record.get("approval_version") != final_dataset.APPROVAL_VERSION:
        raise BaselineIntelligenceError("approval_record.json has an unexpected approval_version.")
    if record.get("approval_status") != final_dataset.APPROVAL_STATUS:
        raise BaselineIntelligenceError("approval_record.json is not an approved frozen dataset record.")
    require_text(record.get("approved_at_utc"), "approval_record approved_at_utc")
    require_text(record.get("approver_id"), "approval_record approver_id")
    require_text(record.get("approval_rationale"), "approval_record approval_rationale")

    outputs = require_mapping(record.get("outputs"), "approval_record outputs")
    if outputs.get("approved_manifest") != APPROVED_MANIFEST_FILENAME:
        raise BaselineIntelligenceError("approval_record.json does not name the frozen approved manifest.")
    if outputs.get("approval_record") != APPROVAL_RECORD_FILENAME:
        raise BaselineIntelligenceError("approval_record.json does not name itself as the approval record.")

    safety = require_mapping(record.get("safety"), "approval_record safety")
    if safety.get("approval_explicitly_requested") is not True:
        raise BaselineIntelligenceError("approval_record.json does not record explicit approval.")
    for field in (
        "dataset_activated",
        "dataset_materialized",
        "model_training_performed",
        "source_images_modified_or_deleted",
        "labels_modified",
        "final_candidate_modified",
        "decision_ledger_modified",
    ):
        if safety.get(field) is not False:
            raise BaselineIntelligenceError(
                f"approval_record safety field {field} must be the JSON Boolean false."
            )

    manifest_record = require_mapping(record.get("approved_manifest"), "approval_record approved_manifest")
    if manifest_record.get("path") != APPROVED_MANIFEST_FILENAME:
        raise BaselineIntelligenceError("approval_record approved_manifest path is unexpected.")
    expected_sha256 = require_sha256(manifest_record.get("sha256"), "approval_record manifest sha256")
    expected_size = parse_bounded_int(
        manifest_record.get("size_bytes"), "approval_record manifest size_bytes", lower=1
    )
    actual = immutable_file_metadata(manifest_path, "approved_final_split_manifest.csv")
    if actual["sha256"] != expected_sha256 or actual["size_bytes"] != expected_size:
        raise BaselineIntelligenceError(
            "approved_final_split_manifest.csv does not match the SHA-256 and byte-size approval binding."
        )
    return {
        "approval_record": immutable_file_metadata(approval_record_path, "approval_record.json"),
        "approved_manifest": actual,
    }


def load_approved_manifest(approval_dir: Path, data_root: Path) -> ApprovedManifest:
    """Locate, hash-verify, and validate the frozen manifest before any analysis."""
    root = Path(approval_dir)
    if root.is_symlink() or not root.is_dir():
        raise BaselineIntelligenceError(f"Approval directory is missing or unsafe: {root}")
    root = root.resolve()
    approval_record_path = require_regular_file(root / APPROVAL_RECORD_FILENAME, "approval_record.json")
    manifest_path = require_regular_file(root / APPROVED_MANIFEST_FILENAME, "approved_final_split_manifest.csv")
    record = read_json_object(approval_record_path, "approval_record.json")
    metadata = validate_approval_record(record, approval_record_path, manifest_path)
    rows = read_csv_exact(
        manifest_path,
        final_dataset.APPROVED_MANIFEST_FIELDS,
        "approved_final_split_manifest.csv",
    )
    if not rows:
        raise BaselineIntelligenceError("approved_final_split_manifest.csv must not be empty.")

    validation_samples: dict[str, ApprovedValidationSample] = {}
    seen_paths: set[str] = set()
    seen_groups: set[str] = set()
    fingerprints: set[str] = set()
    bucket_counts: Counter[str] = Counter()
    for row_number, row in enumerate(rows, start=2):
        if row.get("approval_version") != final_dataset.APPROVAL_VERSION:
            raise BaselineIntelligenceError(f"Approved manifest row {row_number} has an invalid approval_version.")
        if row.get("approval_status") != final_dataset.APPROVAL_STATUS:
            raise BaselineIntelligenceError(f"Approved manifest row {row_number} is not frozen and approved.")
        if row.get("final_candidate_version") != final_dataset.FINAL_CANDIDATE_VERSION:
            raise BaselineIntelligenceError(f"Approved manifest row {row_number} has an invalid final_candidate_version.")
        if row.get("final_policy_version") != final_dataset.FINAL_POLICY_VERSION:
            raise BaselineIntelligenceError(f"Approved manifest row {row_number} has an invalid final_policy_version.")
        if row.get("parent_strategy_id") != final_dataset.split_v2.STRATEGY_B:
            raise BaselineIntelligenceError(f"Approved manifest row {row_number} does not originate from Strategy B.")

        canonical_path = require_text(
            row.get("canonical_source_path"), f"approved manifest row {row_number} canonical_source_path"
        )
        class_name = require_text(row.get("class_name"), f"approved manifest row {row_number} class_name")
        if class_name not in CLASS_TO_INDEX:
            raise BaselineIntelligenceError(
                f"Approved manifest row {row_number} has an unknown class name: {class_name}"
            )
        pixel_sha256 = require_sha256(
            row.get("pixel_sha256"), f"approved manifest row {row_number} pixel_sha256"
        )
        group_id = require_text(row.get("exact_group_id"), f"approved manifest row {row_number} exact_group_id")
        fingerprint = require_sha256(
            row.get("final_assignment_fingerprint"),
            f"approved manifest row {row_number} final_assignment_fingerprint",
        )
        bucket = require_text(
            row.get("approved_assignment_bucket"),
            f"approved manifest row {row_number} approved_assignment_bucket",
        )
        if bucket not in (*APPROVED_BUCKETS, "Excluded"):
            raise BaselineIntelligenceError(
                f"Approved manifest row {row_number} has an invalid approved assignment bucket."
            )
        include = parse_explicit_bool(
            row.get("include_in_approved_manifest"),
            "include_in_approved_manifest",
            row_number,
        )
        if include != (bucket in APPROVED_BUCKETS):
            raise BaselineIntelligenceError(
                f"Approved manifest row {row_number} inclusion does not match its assignment bucket."
            )
        if canonical_path in seen_paths:
            raise BaselineIntelligenceError("Approved manifest repeats a canonical_source_path.")
        if group_id in seen_groups:
            raise BaselineIntelligenceError("Approved manifest repeats an exact_group_id.")
        seen_paths.add(canonical_path)
        seen_groups.add(group_id)
        fingerprints.add(fingerprint)
        bucket_counts[bucket] += 1

        # Apply path safety and existence checks to every manifest row, including
        # excluded rows, so the complete frozen assignment remains auditable.
        resolve_raw_image_path(data_root, canonical_path, row_number)
        if bucket == "Validation":
            validation_samples[canonical_path] = ApprovedValidationSample(
                canonical_source_path=canonical_path,
                class_name=class_name,
                class_index=CLASS_TO_INDEX[class_name],
                exact_group_id=group_id,
                pixel_sha256=pixel_sha256,
            )

    actual_counts = {bucket: bucket_counts[bucket] for bucket in EXPECTED_BUCKET_COUNTS}
    if actual_counts != EXPECTED_BUCKET_COUNTS:
        raise BaselineIntelligenceError(
            "Frozen approved manifest bucket counts differ from the approved dataset contract: "
            f"expected {EXPECTED_BUCKET_COUNTS}, found {actual_counts}."
        )
    if len(fingerprints) != 1:
        raise BaselineIntelligenceError("Frozen approved manifest has inconsistent assignment fingerprints.")
    if len(validation_samples) != EXPECTED_BUCKET_COUNTS["Validation"]:
        raise BaselineIntelligenceError("Frozen approved manifest does not contain 411 Validation samples.")
    return ApprovedManifest(
        approval_dir=root,
        approval_record_path=approval_record_path,
        approved_manifest_path=manifest_path,
        validation_samples=dict(sorted(validation_samples.items())),
        bucket_counts=actual_counts,
        final_assignment_fingerprint=next(iter(fingerprints)),
        approval_record=record,
        metadata=metadata,
    )


def load_training_config(path: Path, approved_manifest: ApprovedManifest) -> JsonDict:
    """Validate immutable training provenance relevant to the post-training report."""
    config = read_json_object(path, "training_config.json")
    if config.get("schema_version") != "1.0":
        raise BaselineIntelligenceError("training_config.json has an unsupported schema_version.")
    model = require_mapping(config.get("model"), "training_config model")
    if model.get("architecture") != "resnet18":
        raise BaselineIntelligenceError("training_config.json does not describe a ResNet18 baseline.")
    class_mapping = require_mapping(model.get("class_to_index"), "training_config model.class_to_index")
    if dict(class_mapping) != CLASS_TO_INDEX:
        raise BaselineIntelligenceError("training_config.json class_to_index does not match the approved four-class mapping.")

    data = require_mapping(config.get("data"), "training_config data")
    integrity = require_mapping(data.get("approval_integrity"), "training_config data.approval_integrity")
    if integrity.get("approval_status") != final_dataset.APPROVAL_STATUS:
        raise BaselineIntelligenceError("training_config.json does not cite an approved frozen dataset.")
    if integrity.get("approval_version") != final_dataset.APPROVAL_VERSION:
        raise BaselineIntelligenceError("training_config.json approval version differs from the frozen record.")
    if integrity.get("final_assignment_fingerprint") != approved_manifest.final_assignment_fingerprint:
        raise BaselineIntelligenceError(
            "training_config.json final assignment fingerprint differs from the frozen approved manifest."
        )
    config_manifest = require_mapping(
        integrity.get("approved_manifest"), "training_config data.approval_integrity.approved_manifest"
    )
    for key in ("sha256", "size_bytes"):
        if config_manifest.get(key) != approved_manifest.metadata["approved_manifest"].get(key):
            raise BaselineIntelligenceError(
                f"training_config.json approved manifest {key} differs from the approval record."
            )
    config_counts = require_mapping(integrity.get("bucket_counts"), "training_config approval bucket_counts")
    if {bucket: config_counts.get(bucket) for bucket in EXPECTED_BUCKET_COUNTS} != EXPECTED_BUCKET_COUNTS:
        raise BaselineIntelligenceError("training_config.json approved bucket counts differ from the frozen contract.")

    training = require_mapping(config.get("training"), "training_config training")
    if training.get("test_inference_or_evaluation_performed") is not False:
        raise BaselineIntelligenceError(
            "training_config.json indicates Test inference or evaluation was performed."
        )
    return config


def load_history(path: Path) -> list[JsonDict]:
    """Validate every recorded training epoch and return typed history rows."""
    rows = read_csv_exact(path, HISTORY_FIELDS, "history.csv")
    if not rows:
        raise BaselineIntelligenceError("history.csv must contain at least one epoch.")
    typed: list[JsonDict] = []
    for row_number, row in enumerate(rows, start=2):
        epoch = parse_bounded_int(row["epoch"], "epoch", lower=1, row_number=row_number)
        expected_epoch = len(typed) + 1
        if epoch != expected_epoch:
            raise BaselineIntelligenceError(
                f"history.csv epochs must be consecutive from 1; row {row_number} has {epoch}."
            )
        typed.append(
            {
                "epoch": epoch,
                "train_loss": parse_finite_float(row["train_loss"], "train_loss", lower=0, row_number=row_number),
                "train_accuracy": parse_finite_float(row["train_accuracy"], "train_accuracy", lower=0, upper=1, row_number=row_number),
                "train_macro_f1": parse_finite_float(row["train_macro_f1"], "train_macro_f1", lower=0, upper=1, row_number=row_number),
                "validation_loss": parse_finite_float(row["validation_loss"], "validation_loss", lower=0, row_number=row_number),
                "validation_accuracy": parse_finite_float(row["validation_accuracy"], "validation_accuracy", lower=0, upper=1, row_number=row_number),
                "validation_macro_f1": parse_finite_float(row["validation_macro_f1"], "validation_macro_f1", lower=0, upper=1, row_number=row_number),
                "learning_rate": parse_finite_float(row["learning_rate"], "learning_rate", lower=0, row_number=row_number),
                "epoch_duration_seconds": parse_finite_float(row["epoch_duration_seconds"], "epoch_duration_seconds", lower=0, row_number=row_number),
                "peak_gpu_memory_mb": parse_finite_float(row["peak_gpu_memory_mb"], "peak_gpu_memory_mb", lower=0, row_number=row_number),
            }
        )
        if typed[-1]["learning_rate"] <= 0:
            raise BaselineIntelligenceError(f"history.csv row {row_number} learning_rate must be positive.")
    return typed


def assert_close(actual: float, expected: float, field: str, *, tolerance: float = METRIC_TOLERANCE) -> None:
    """Reject numerically inconsistent metric values with a documented tolerance."""
    if not math.isfinite(actual) or not math.isfinite(expected) or abs(actual - expected) > tolerance:
        raise BaselineIntelligenceError(
            f"{field} differs from the recomputed value: expected {expected:.12g}, found {actual:.12g}."
        )


def load_training_summary(path: Path, history: Sequence[Mapping[str, Any]]) -> JsonDict:
    """Validate the summary's training-only status and its relationship to history.csv."""
    summary = read_json_object(path, "training_summary.json")
    if summary.get("schema_version") != "1.0" or summary.get("status") != "completed":
        raise BaselineIntelligenceError("training_summary.json is not a completed schema_version 1.0 run summary.")
    requested = parse_bounded_int(summary.get("epochs_requested"), "training_summary epochs_requested", lower=1)
    completed = parse_bounded_int(summary.get("epochs_completed"), "training_summary epochs_completed", lower=1)
    if completed != len(history) or completed > requested:
        raise BaselineIntelligenceError("training_summary.json completed epochs do not match history.csv.")
    early = require_mapping(summary.get("early_stopping"), "training_summary early_stopping")
    patience = parse_bounded_int(early.get("patience"), "early_stopping patience", lower=1)
    if patience != 5:
        raise BaselineIntelligenceError("training_summary.json uses an unexpected early-stopping patience.")
    stopped_early = early.get("stopped_early")
    if not isinstance(stopped_early, bool):
        raise BaselineIntelligenceError("training_summary.json early_stopping.stopped_early must be Boolean.")
    if stopped_early and completed > requested:
        raise BaselineIntelligenceError("training_summary.json early stopping state conflicts with epoch counts.")
    if not stopped_early and completed != requested:
        raise BaselineIntelligenceError("training_summary.json epoch counts imply an unrecorded early stop.")
    best_epoch = parse_bounded_int(early.get("best_epoch"), "early_stopping best_epoch", lower=1, upper=completed)
    max_f1 = max(float(row["validation_macro_f1"]) for row in history)
    expected_best_epoch = next(
        int(row["epoch"]) for row in history if float(row["validation_macro_f1"]) == max_f1
    )
    if best_epoch != expected_best_epoch:
        raise BaselineIntelligenceError("training_summary.json best_epoch does not match history.csv first maximum macro F1.")
    assert_close(
        parse_finite_float(early.get("best_validation_macro_f1"), "early_stopping best_validation_macro_f1", lower=0, upper=1),
        max_f1,
        "training_summary early_stopping.best_validation_macro_f1",
    )

    best_validation = require_mapping(summary.get("best_validation"), "training_summary best_validation")
    for field, lower, upper in (
        ("loss", 0.0, None),
        ("accuracy", 0.0, 1.0),
        ("macro_f1", 0.0, 1.0),
    ):
        parse_finite_float(best_validation.get(field), f"training_summary best_validation.{field}", lower=lower, upper=upper)
    summary_metrics = best_validation.get("class_metrics")
    if not isinstance(summary_metrics, list) or len(summary_metrics) != len(CLASS_NAMES):
        raise BaselineIntelligenceError("training_summary.json best_validation.class_metrics has an invalid class count.")

    last_epoch = require_mapping(summary.get("last_epoch"), "training_summary last_epoch")
    final_history = history[-1]
    for field in HISTORY_FIELDS:
        if field == "epoch":
            if parse_bounded_int(last_epoch.get(field), "training_summary last_epoch epoch", lower=1) != final_history[field]:
                raise BaselineIntelligenceError("training_summary.json last_epoch epoch differs from history.csv.")
        else:
            assert_close(
                parse_finite_float(last_epoch.get(field), f"training_summary last_epoch.{field}", lower=0),
                float(final_history[field]),
                f"training_summary last_epoch.{field}",
            )

    test_evaluation = require_mapping(summary.get("test_evaluation"), "training_summary test_evaluation")
    if test_evaluation.get("performed") is not False:
        raise BaselineIntelligenceError("training_summary.json indicates Test evaluation was performed.")
    artifacts = summary.get("artifacts")
    if not isinstance(artifacts, list) or any(not isinstance(item, str) for item in artifacts):
        raise BaselineIntelligenceError("training_summary.json artifacts must be a list of filenames.")
    for required in (HISTORY_FILENAME, TRAINING_CONFIG_FILENAME, TRAINING_SUMMARY_FILENAME, PREDICTIONS_FILENAME):
        if required not in artifacts:
            raise BaselineIntelligenceError(f"training_summary.json does not list required artifact {required}.")
    return summary


def read_validation_predictions(path: Path) -> list[dict[str, str]]:
    """Read validation predictions using the exact baseline CSV schema."""
    rows = read_csv_exact(path, PREDICTION_FIELDS, "validation_predictions.csv")
    if not rows:
        raise BaselineIntelligenceError("validation_predictions.csv must not be empty.")
    return rows


def calculate_prediction_features(probabilities: Sequence[float]) -> JsonDict:
    """Calculate deterministic softmax-derived confidence and uncertainty features."""
    if len(probabilities) != len(CLASS_NAMES):
        raise BaselineIntelligenceError("Prediction probabilities must have exactly four classes.")
    values = [float(value) for value in probabilities]
    if any(not math.isfinite(value) or value < 0 or value > 1 for value in values):
        raise BaselineIntelligenceError("Prediction probabilities must be finite values in [0, 1].")
    if abs(sum(values) - 1.0) > PROBABILITY_SUM_TOLERANCE:
        raise BaselineIntelligenceError("Prediction probability values must sum to 1 within tolerance.")
    predicted_index = max(range(len(values)), key=lambda index: values[index])
    top_two = sorted(values, reverse=True)[:2]
    entropy = -sum(value * math.log(value) for value in values if value > 0)
    return {
        "predicted_index_from_argmax": predicted_index,
        "max_softmax_probability": values[predicted_index],
        "top_2_probability_margin": top_two[0] - top_two[1],
        "prediction_entropy_nats": entropy,
        "normalized_prediction_entropy": entropy / math.log(len(values)),
    }


def validate_prediction_rows(
    rows: Sequence[Mapping[str, Any]],
    approved_validation_samples: Mapping[str, ApprovedValidationSample],
    data_root: Path,
    *,
    high_confidence_threshold: float = DEFAULT_HIGH_CONFIDENCE_THRESHOLD,
    low_confidence_correct_threshold: float = DEFAULT_LOW_CONFIDENCE_CORRECT_THRESHOLD,
    expected_validation_sample_count: int = EXPECTED_BUCKET_COUNTS["Validation"],
) -> list[JsonDict]:
    """Validate complete approved Validation coverage and derive analysis-ready records."""
    if not 0 <= high_confidence_threshold <= 1:
        raise BaselineIntelligenceError("high_confidence_threshold must be in [0, 1].")
    if not 0 <= low_confidence_correct_threshold <= 1:
        raise BaselineIntelligenceError("low_confidence_correct_threshold must be in [0, 1].")
    root = validate_data_root(data_root)
    records: list[JsonDict] = []
    seen_paths: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        source_path = require_text(row.get("canonical_source_path"), f"prediction row {row_number} canonical_source_path")
        expected = approved_validation_samples.get(source_path)
        if expected is None:
            raise BaselineIntelligenceError(
                f"Prediction row {row_number} is not assigned to the approved Validation split: {source_path}"
            )
        if source_path in seen_paths:
            raise BaselineIntelligenceError(f"validation_predictions.csv repeats source path: {source_path}")
        seen_paths.add(source_path)
        resolve_raw_image_path(root, source_path, row_number)

        true_name = require_text(row.get("true_class_name"), f"prediction row {row_number} true_class_name")
        true_index = parse_bounded_int(
            row.get("true_class_index"), "true_class_index", lower=0, upper=len(CLASS_NAMES) - 1, row_number=row_number
        )
        predicted_name = require_text(row.get("predicted_class_name"), f"prediction row {row_number} predicted_class_name")
        predicted_index = parse_bounded_int(
            row.get("predicted_class_index"), "predicted_class_index", lower=0, upper=len(CLASS_NAMES) - 1, row_number=row_number
        )
        if true_name not in CLASS_TO_INDEX or predicted_name not in CLASS_TO_INDEX:
            raise BaselineIntelligenceError(f"Prediction row {row_number} uses an unknown class name.")
        if true_index != CLASS_TO_INDEX[true_name] or predicted_index != CLASS_TO_INDEX[predicted_name]:
            raise BaselineIntelligenceError(f"Prediction row {row_number} class names and indices are inconsistent.")
        if true_name != expected.class_name or true_index != expected.class_index:
            raise BaselineIntelligenceError(
                f"Prediction row {row_number} ground truth differs from the approved Validation manifest."
            )

        probabilities = [
            parse_finite_float(
                row.get(f"probability_{index}_{INDEX_TO_CLASS[index]}"),
                f"probability_{index}_{INDEX_TO_CLASS[index]}",
                lower=0,
                upper=1,
                row_number=row_number,
            )
            for index in range(len(CLASS_NAMES))
        ]
        if abs(sum(probabilities) - 1.0) > PROBABILITY_SUM_TOLERANCE:
            raise BaselineIntelligenceError(
                f"Prediction row {row_number} probabilities do not sum to 1 within tolerance."
            )
        if probabilities[true_index] <= 0:
            raise BaselineIntelligenceError(
                f"Prediction row {row_number} has zero true-class probability, making natural-log NLL infinite."
            )
        features = calculate_prediction_features(probabilities)
        if predicted_index != features["predicted_index_from_argmax"]:
            raise BaselineIntelligenceError(
                f"Prediction row {row_number} predicted_class_index does not match probability argmax."
            )
        is_correct = parse_explicit_bool(row.get("is_correct"), "is_correct", row_number)
        if is_correct != (true_index == predicted_index):
            raise BaselineIntelligenceError(f"Prediction row {row_number} is_correct is inconsistent with class indices.")

        actual_tumor = true_name != NO_TUMOR_CLASS
        predicted_tumor = predicted_name != NO_TUMOR_CLASS
        record: JsonDict = {
            "canonical_source_path": source_path,
            "true_class_name": true_name,
            "true_class_index": true_index,
            "predicted_class_name": predicted_name,
            "predicted_class_index": predicted_index,
            "is_correct": is_correct,
            **{
                f"probability_{index}_{INDEX_TO_CLASS[index]}": probabilities[index]
                for index in range(len(CLASS_NAMES))
            },
            "probabilities": probabilities,
            "max_softmax_probability": features["max_softmax_probability"],
            "top_2_probability_margin": features["top_2_probability_margin"],
            "prediction_entropy_nats": features["prediction_entropy_nats"],
            "normalized_prediction_entropy": features["normalized_prediction_entropy"],
            "true_class_probability": probabilities[true_index],
            "confusion_pair": f"{true_name} -> {predicted_name}",
            "actual_tumor_present": actual_tumor,
            "predicted_tumor_present": predicted_tumor,
            "tumor_false_negative": actual_tumor and not predicted_tumor,
            "tumor_false_positive": not actual_tumor and predicted_tumor,
            "is_high_confidence_error": (not is_correct and features["max_softmax_probability"] >= high_confidence_threshold),
            "is_low_confidence_correct": (is_correct and features["max_softmax_probability"] <= low_confidence_correct_threshold),
        }
        records.append(record)

    expected_paths = set(approved_validation_samples)
    if seen_paths != expected_paths:
        missing = sorted(expected_paths - seen_paths)
        extra = sorted(seen_paths - expected_paths)
        raise BaselineIntelligenceError(
            "validation_predictions.csv does not provide complete unique approved Validation coverage: "
            f"missing={len(missing)}, extra={len(extra)}."
        )
    if (
        isinstance(expected_validation_sample_count, bool)
        or not isinstance(expected_validation_sample_count, int)
        or expected_validation_sample_count < 1
        or len(approved_validation_samples) != expected_validation_sample_count
        or len(records) != expected_validation_sample_count
    ):
        raise BaselineIntelligenceError(
            "validation_predictions.csv does not contain complete unique approved Validation coverage for the expected sample count."
        )
    return sorted(records, key=lambda record: str(record["canonical_source_path"]))


def compute_classification_metrics(records: Sequence[Mapping[str, Any]]) -> JsonDict:
    """Compute fixed-four-class validation metrics from validated hard predictions."""
    if not records:
        raise BaselineIntelligenceError("Classification metrics require at least one prediction.")
    truth = [int(record["true_class_index"]) for record in records]
    predicted = [int(record["predicted_class_index"]) for record in records]
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for actual, predicted_index in zip(truth, predicted):
        matrix[actual, predicted_index] += 1
    class_metrics: list[JsonDict] = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        true_positive = int(matrix[class_index, class_index])
        false_positive = int(matrix[:, class_index].sum() - true_positive)
        false_negative = int(matrix[class_index, :].sum() - true_positive)
        true_negative = int(matrix.sum() - true_positive - false_positive - false_negative)
        support = int(matrix[class_index, :].sum())
        predicted_count = int(matrix[:, class_index].sum())
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        class_metrics.append(
            {
                "class_name": class_name,
                "class_index": class_index,
                "support": support,
                "predicted_count": predicted_count,
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "true_negative": true_negative,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    correct = int(np.trace(matrix))
    return {
        "sample_count": len(records),
        "correct_predictions": correct,
        "incorrect_predictions": len(records) - correct,
        "accuracy": correct / len(records),
        "macro_f1": sum(metric["f1"] for metric in class_metrics) / len(class_metrics),
        "balanced_accuracy": sum(metric["recall"] for metric in class_metrics) / len(class_metrics),
        "confusion_matrix": matrix.tolist(),
        "class_metrics": class_metrics,
    }


def cross_check_training_summary(
    summary: Mapping[str, Any], history: Sequence[Mapping[str, Any]], classification: Mapping[str, Any]
) -> None:
    """Fail closed when recomputed validation metrics disagree with the run summary."""
    best = require_mapping(summary.get("best_validation"), "training_summary best_validation")
    assert_close(
        parse_finite_float(best.get("accuracy"), "training_summary best_validation.accuracy", lower=0, upper=1),
        float(classification["accuracy"]),
        "training_summary best_validation.accuracy",
    )
    assert_close(
        parse_finite_float(best.get("macro_f1"), "training_summary best_validation.macro_f1", lower=0, upper=1),
        float(classification["macro_f1"]),
        "training_summary best_validation.macro_f1",
    )
    best_epoch = int(require_mapping(summary.get("early_stopping"), "training_summary early_stopping")["best_epoch"])
    history_row = history[best_epoch - 1]
    assert_close(
        parse_finite_float(best.get("loss"), "training_summary best_validation.loss", lower=0),
        float(history_row["validation_loss"]),
        "training_summary best_validation.loss versus history.csv",
        tolerance=1e-5,
    )
    assert_close(
        float(history_row["validation_accuracy"]),
        float(classification["accuracy"]),
        "history.csv best-epoch validation_accuracy",
    )
    assert_close(
        float(history_row["validation_macro_f1"]),
        float(classification["macro_f1"]),
        "history.csv best-epoch validation_macro_f1",
    )

    summary_metrics = best.get("class_metrics")
    if not isinstance(summary_metrics, list):
        raise BaselineIntelligenceError("training_summary best_validation.class_metrics must be a list.")
    summary_by_class: dict[str, Mapping[str, Any]] = {}
    for position, item in enumerate(summary_metrics, start=1):
        metric = require_mapping(item, f"training_summary class metric {position}")
        class_name = require_text(metric.get("class_name"), f"training_summary class metric {position} class_name")
        if class_name in summary_by_class or class_name not in CLASS_TO_INDEX:
            raise BaselineIntelligenceError("training_summary best_validation.class_metrics has invalid class coverage.")
        summary_by_class[class_name] = metric
    if set(summary_by_class) != set(CLASS_NAMES):
        raise BaselineIntelligenceError("training_summary best_validation.class_metrics lacks a mapped class.")
    for calculated in classification["class_metrics"]:
        summary_metric = summary_by_class[calculated["class_name"]]
        if parse_bounded_int(summary_metric.get("support"), "training_summary class support", lower=0) != calculated["support"]:
            raise BaselineIntelligenceError("training_summary class support differs from validation_predictions.csv.")
        for field in ("precision", "recall", "f1"):
            assert_close(
                parse_finite_float(summary_metric.get(field), f"training_summary class {field}", lower=0, upper=1),
                float(calculated[field]),
                f"training_summary class {calculated['class_name']} {field}",
            )


def top_label_calibration_bins(
    confidences: Sequence[float], correctness: Sequence[bool | int], *, bin_count: int = CALIBRATION_BIN_COUNT
) -> list[JsonDict]:
    """Calculate equal-width top-label calibration-bin statistics including empty bins."""
    if bin_count != CALIBRATION_BIN_COUNT:
        raise BaselineIntelligenceError("Phase 08 calibration requires exactly 15 equal-width confidence bins.")
    if not confidences or len(confidences) != len(correctness):
        raise BaselineIntelligenceError("Calibration requires equal non-empty confidence and correctness vectors.")
    confidence_values = np.asarray(confidences, dtype=float)
    outcome_values = np.asarray(correctness, dtype=float)
    if (
        not np.all(np.isfinite(confidence_values))
        or not np.all(np.isfinite(outcome_values))
        or np.any(confidence_values < 0)
        or np.any(confidence_values > 1)
        or np.any((outcome_values != 0) & (outcome_values != 1))
    ):
        raise BaselineIntelligenceError("Calibration inputs must be finite probabilities and binary outcomes.")
    rows: list[JsonDict] = []
    for bin_index in range(bin_count):
        lower = bin_index / bin_count
        upper = (bin_index + 1) / bin_count
        if bin_index == bin_count - 1:
            mask = (confidence_values >= lower) & (confidence_values <= upper)
        else:
            mask = (confidence_values >= lower) & (confidence_values < upper)
        count = int(mask.sum())
        if count:
            observed = float(outcome_values[mask].mean())
            mean_confidence = float(confidence_values[mask].mean())
            gap = abs(observed - mean_confidence)
            contribution = count / len(confidence_values) * gap
        else:
            observed = None
            mean_confidence = None
            gap = None
            contribution = 0.0
        rows.append(
            {
                "bin_index": bin_index,
                "bin_lower_bound": lower,
                "bin_upper_bound": upper,
                "bin_interval": f"[{lower:.6f}, {upper:.6f}{']' if bin_index == bin_count - 1 else ')'}",
                "sample_count": count,
                "accuracy_or_positive_rate": observed,
                "mean_confidence": mean_confidence,
                "absolute_gap": gap,
                "ece_contribution": contribution,
            }
        )
    return rows


def compute_calibration_metrics(records: Sequence[Mapping[str, Any]]) -> JsonDict:
    """Compute 15-bin calibration metrics from the existing validation probabilities only."""
    if not records:
        raise BaselineIntelligenceError("Calibration requires validation predictions.")
    confidences = [float(record["max_softmax_probability"]) for record in records]
    correctness = [bool(record["is_correct"]) for record in records]
    top_bins = top_label_calibration_bins(confidences, correctness)
    ece = sum(float(row["ece_contribution"]) for row in top_bins)
    populated_gaps = [float(row["absolute_gap"]) for row in top_bins if row["absolute_gap"] is not None]
    mce = max(populated_gaps, default=0.0)

    brier_terms: list[float] = []
    nll_terms: list[float] = []
    classwise: dict[str, list[JsonDict]] = {}
    for record in records:
        probabilities = [float(value) for value in record["probabilities"]]
        true_index = int(record["true_class_index"])
        one_hot = [1.0 if index == true_index else 0.0 for index in range(len(CLASS_NAMES))]
        brier_terms.append(sum((probability - target) ** 2 for probability, target in zip(probabilities, one_hot)))
        true_probability = probabilities[true_index]
        if true_probability <= 0:
            raise BaselineIntelligenceError(
                "Negative Log Likelihood is undefined because a true-class probability is zero."
            )
        nll_terms.append(-math.log(true_probability))
    for class_index, class_name in enumerate(CLASS_NAMES):
        classwise[class_name] = top_label_calibration_bins(
            [float(record["probabilities"][class_index]) for record in records],
            [int(record["true_class_index"]) == class_index for record in records],
        )
    return {
        "bin_count": CALIBRATION_BIN_COUNT,
        "top_label_ece": ece,
        "maximum_calibration_error": mce,
        "multiclass_brier_score": sum(brier_terms) / len(brier_terms),
        "negative_log_likelihood": sum(nll_terms) / len(nll_terms),
        "top_label_bins": top_bins,
        "classwise_bins": classwise,
    }


def compute_selective_prediction_curve(records: Sequence[Mapping[str, Any]]) -> JsonDict:
    """Build an inclusive threshold curve while retaining exact confidence ties together."""
    if not records:
        raise BaselineIntelligenceError("Selective prediction analysis requires validation predictions.")
    ordered = sorted(
        records,
        key=lambda record: (-float(record["max_softmax_probability"]), str(record["canonical_source_path"])),
    )
    total = len(ordered)
    rows: list[JsonDict] = []
    retained = 0
    retained_correct = 0
    position = 0
    while position < total:
        threshold = float(ordered[position]["max_softmax_probability"])
        group: list[Mapping[str, Any]] = []
        while position < total and float(ordered[position]["max_softmax_probability"]) == threshold:
            group.append(ordered[position])
            position += 1
        retained += len(group)
        retained_correct += sum(bool(record["is_correct"]) for record in group)
        retained_errors = retained - retained_correct
        rows.append(
            {
                "confidence_threshold": threshold,
                "threshold_comparison": ">=",
                "tie_group_size": len(group),
                "retained_sample_count": retained,
                "rejected_sample_count": total - retained,
                "coverage": retained / total,
                "retained_correct_count": retained_correct,
                "retained_error_count": retained_errors,
                "retained_accuracy": retained_correct / retained,
                "retained_error_rate": retained_errors / retained,
            }
        )
    coverage_points = [0.0, *[float(row["coverage"]) for row in rows]]
    risk_points = [0.0, *[float(row["retained_error_rate"]) for row in rows]]
    aurc = sum(
        (coverage_points[index] - coverage_points[index - 1])
        * (risk_points[index] + risk_points[index - 1])
        / 2
        for index in range(1, len(coverage_points))
    )
    return {
        "rows": rows,
        "aurc": aurc,
        "integration_method": "trapezoidal integration over increasing coverage points grouped by exact tied maximum-softmax confidence, with an explicit (coverage=0, risk=0) origin.",
    }


def binary_confusion_matrix(
    actual_tumor_present: Sequence[bool | int], predicted_tumor_present: Sequence[bool | int]
) -> JsonDict:
    """Compute the derived tumor-presence binary confusion matrix and scalar metrics."""
    if not actual_tumor_present or len(actual_tumor_present) != len(predicted_tumor_present):
        raise BaselineIntelligenceError("Binary tumor analysis requires equal non-empty actual and predicted vectors.")
    actual = [bool(value) for value in actual_tumor_present]
    predicted = [bool(value) for value in predicted_tumor_present]
    true_positive = sum(a and p for a, p in zip(actual, predicted))
    true_negative = sum(not a and not p for a, p in zip(actual, predicted))
    false_positive = sum(not a and p for a, p in zip(actual, predicted))
    false_negative = sum(a and not p for a, p in zip(actual, predicted))
    sensitivity = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    specificity = true_negative / (true_negative + false_positive) if true_negative + false_positive else 0.0
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    npv = true_negative / (true_negative + false_negative) if true_negative + false_negative else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    accuracy = (true_positive + true_negative) / len(actual)
    return {
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "negative_predictive_value": npv,
        "binary_f1": f1,
        "binary_accuracy": accuracy,
        "sample_count": len(actual),
        "confusion_matrix": [[true_negative, false_positive], [false_negative, true_positive]],
    }


def compute_tumor_presence_metrics(records: Sequence[Mapping[str, Any]]) -> JsonDict:
    """Derive tumor-presence performance from existing multiclass hard predictions."""
    return binary_confusion_matrix(
        [bool(record["actual_tumor_present"]) for record in records],
        [bool(record["predicted_tumor_present"]) for record in records],
    )


def binary_roc_curve(scores: Sequence[float], labels: Sequence[bool | int]) -> JsonDict:
    """Calculate a tie-aware binary ROC curve and trapezoidal AUC without fitting anything."""
    if len(scores) != len(labels) or not scores:
        raise BaselineIntelligenceError("ROC requires equal non-empty score and label vectors.")
    rows = sorted(
        (
            (float(score), int(bool(label)), index)
            for index, (score, label) in enumerate(zip(scores, labels))
        ),
        key=lambda item: (-item[0], item[2]),
    )
    if any(not math.isfinite(score) or score < 0 or score > 1 for score, _, _ in rows):
        raise BaselineIntelligenceError("ROC scores must be finite probabilities in [0, 1].")
    positives = sum(label for _, label, _ in rows)
    negatives = len(rows) - positives
    if positives == 0 or negatives == 0:
        return {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "thresholds": [None, None], "auc": None}
    fpr = [0.0]
    tpr = [0.0]
    thresholds: list[float | None] = [None]
    cumulative_positive = 0
    cumulative_negative = 0
    position = 0
    while position < len(rows):
        score = rows[position][0]
        group: list[tuple[float, int, int]] = []
        while position < len(rows) and rows[position][0] == score:
            group.append(rows[position])
            position += 1
        cumulative_positive += sum(label for _, label, _ in group)
        cumulative_negative += len(group) - sum(label for _, label, _ in group)
        fpr.append(cumulative_negative / negatives)
        tpr.append(cumulative_positive / positives)
        thresholds.append(score)
    auc = sum((fpr[index] - fpr[index - 1]) * (tpr[index] + tpr[index - 1]) / 2 for index in range(1, len(fpr)))
    return {"fpr": fpr, "tpr": tpr, "thresholds": thresholds, "auc": auc}


def binary_precision_recall_curve(scores: Sequence[float], labels: Sequence[bool | int]) -> JsonDict:
    """Calculate a tie-aware precision-recall curve and non-interpolated average precision."""
    if len(scores) != len(labels) or not scores:
        raise BaselineIntelligenceError("Precision-recall requires equal non-empty score and label vectors.")
    rows = sorted(
        (
            (float(score), int(bool(label)), index)
            for index, (score, label) in enumerate(zip(scores, labels))
        ),
        key=lambda item: (-item[0], item[2]),
    )
    if any(not math.isfinite(score) or score < 0 or score > 1 for score, _, _ in rows):
        raise BaselineIntelligenceError("Precision-recall scores must be finite probabilities in [0, 1].")
    positives = sum(label for _, label, _ in rows)
    if positives == 0:
        return {"recall": [0.0], "precision": [1.0], "thresholds": [None], "average_precision": None}
    recall = [0.0]
    precision = [1.0]
    thresholds: list[float | None] = [None]
    cumulative_positive = 0
    cumulative_total = 0
    average_precision = 0.0
    previous_recall = 0.0
    position = 0
    while position < len(rows):
        score = rows[position][0]
        group: list[tuple[float, int, int]] = []
        while position < len(rows) and rows[position][0] == score:
            group.append(rows[position])
            position += 1
        cumulative_positive += sum(label for _, label, _ in group)
        cumulative_total += len(group)
        current_recall = cumulative_positive / positives
        current_precision = cumulative_positive / cumulative_total
        average_precision += (current_recall - previous_recall) * current_precision
        previous_recall = current_recall
        recall.append(current_recall)
        precision.append(current_precision)
        thresholds.append(score)
    return {
        "recall": recall,
        "precision": precision,
        "thresholds": thresholds,
        "average_precision": average_precision,
    }


def compute_roc_pr_metrics(records: Sequence[Mapping[str, Any]]) -> JsonDict:
    """Calculate multiclass one-vs-rest ROC and PR metrics from stored probabilities."""
    metrics: list[JsonDict] = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        labels = [int(record["true_class_index"]) == class_index for record in records]
        scores = [float(record["probabilities"][class_index]) for record in records]
        roc = binary_roc_curve(scores, labels)
        precision_recall = binary_precision_recall_curve(scores, labels)
        metrics.append(
            {
                "class_name": class_name,
                "class_index": class_index,
                "support": sum(labels),
                "negative_support": len(labels) - sum(labels),
                "roc_auc": roc["auc"],
                "average_precision": precision_recall["average_precision"],
                "roc": roc,
                "precision_recall": precision_recall,
            }
        )
    aucs = [float(metric["roc_auc"]) for metric in metrics if metric["roc_auc"] is not None]
    average_precisions = [
        float(metric["average_precision"]) for metric in metrics if metric["average_precision"] is not None
    ]
    if len(aucs) != len(CLASS_NAMES) or len(average_precisions) != len(CLASS_NAMES):
        raise BaselineIntelligenceError("Every approved class must have positives and negatives for ROC/PR analysis.")
    return {
        "class_metrics": metrics,
        "macro_roc_auc": sum(aucs) / len(aucs),
        "macro_average_precision": sum(average_precisions) / len(average_precisions),
    }


def compute_confidence_analysis(
    records: Sequence[Mapping[str, Any]], high_confidence_threshold: float
) -> JsonDict:
    """Summarize maximum-softmax confidence, entropy, margins, and error thresholds."""
    correct = [record for record in records if bool(record["is_correct"])]
    incorrect = [record for record in records if not bool(record["is_correct"])]
    threshold_rows: list[JsonDict] = []
    thresholds = sorted({index / 20 for index in range(10, 21)} | {high_confidence_threshold})
    for threshold in thresholds:
        retained = [record for record in records if float(record["max_softmax_probability"]) >= threshold]
        errors = [record for record in retained if not bool(record["is_correct"])]
        threshold_rows.append(
            {
                "threshold": threshold,
                "retained_sample_count": len(retained),
                "retained_error_count": len(errors),
                "retained_error_rate": len(errors) / len(retained) if retained else None,
            }
        )
    high_errors = [record for record in incorrect if float(record["max_softmax_probability"]) >= high_confidence_threshold]
    return {
        "high_confidence_threshold": high_confidence_threshold,
        "high_confidence_error_count": len(high_errors),
        "high_confidence_error_rate_among_all_errors": len(high_errors) / len(incorrect) if incorrect else 0.0,
        "low_confidence_correct_count": sum(bool(record["is_low_confidence_correct"]) for record in correct),
        "correct_confidences": [float(record["max_softmax_probability"]) for record in correct],
        "incorrect_confidences": [float(record["max_softmax_probability"]) for record in incorrect],
        "correct_entropies": [float(record["prediction_entropy_nats"]) for record in correct],
        "incorrect_entropies": [float(record["prediction_entropy_nats"]) for record in incorrect],
        "correct_margins": [float(record["top_2_probability_margin"]) for record in correct],
        "incorrect_margins": [float(record["top_2_probability_margin"]) for record in incorrect],
        "threshold_analysis": threshold_rows,
    }


def merge_class_and_roc_metrics(
    class_metrics: Sequence[Mapping[str, Any]], roc_pr: Mapping[str, Any]
) -> list[JsonDict]:
    """Combine hard-prediction and probability-ranking metrics in one CSV-ready table."""
    roc_by_class = {metric["class_name"]: metric for metric in roc_pr["class_metrics"]}
    merged: list[JsonDict] = []
    for metric in class_metrics:
        probability_metric = roc_by_class[metric["class_name"]]
        merged.append(
            {
                **dict(metric),
                "roc_auc": probability_metric["roc_auc"],
                "average_precision": probability_metric["average_precision"],
            }
        )
    return merged


def validation_source_snapshot(
    data_root: Path,
    records: Sequence[Mapping[str, Any]],
    approved_validation_samples: Mapping[str, ApprovedValidationSample],
    *,
    maximum_pixels: int = asset_embedding.DEFAULT_MAX_IMAGE_PIXELS,
) -> JsonDict:
    """Verify approved decoded-pixel identity and fingerprint displayed Validation source files.

    This is a narrow read-only identity check against the frozen approved manifest. It
    does not rediscover duplicates, alter assignments, or repeat split optimization.
    """
    from PIL import Image, ImageOps, UnidentifiedImageError

    if isinstance(maximum_pixels, bool) or not isinstance(maximum_pixels, int) or maximum_pixels < 1:
        raise BaselineIntelligenceError("maximum_pixels must be a positive integer for source identity validation.")
    Image.MAX_IMAGE_PIXELS = maximum_pixels
    digest = hashlib.sha256()
    total_size = 0
    paths = sorted({str(record["canonical_source_path"]) for record in records})
    for position, logical_path in enumerate(paths, start=1):
        sample = approved_validation_samples.get(logical_path)
        if sample is None:
            raise BaselineIntelligenceError(
                f"Displayed Validation source image is absent from the frozen approved manifest: {logical_path}"
            )
        source = resolve_raw_image_path(data_root, logical_path, position)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(source) as opened:
                    if opened.width * opened.height > maximum_pixels:
                        raise ValueError("image_exceeds_pixel_limit")
                    opened.load()
                    image = ImageOps.exif_transpose(opened)
                    image.load()
                    decoded_hash = planner.decoded_pixel_sha256(image)
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Warning,
            Image.DecompressionBombError,
        ) as exception:
            raise BaselineIntelligenceError(
                f"Approved Validation source image cannot be safely decoded: {logical_path} ({exception.__class__.__name__})"
            ) from exception
        if decoded_hash != sample.pixel_sha256:
            raise BaselineIntelligenceError(
                "Approved Validation source image decoded-pixel hash differs from the frozen manifest: "
                f"{logical_path}"
            )
        size = source.stat().st_size
        content_hash = sha256_file(source)
        total_size += size
        digest.update(f"{logical_path}\t{size}\t{content_hash}\t{decoded_hash}\n".encode("utf-8"))
    return {
        "file_count": len(paths),
        "total_size_bytes": total_size,
        "tree_sha256": digest.hexdigest(),
        "decoded_pixel_hashes_verified": True,
        "scope": "approved_validation_prediction_source_images_only",
    }


def input_fingerprints_from_paths(training_dir: Path, approval_dir: Path) -> JsonDict:
    """Capture the complete immutable input snapshot before any artifact is parsed."""
    return {
        "approval_record": immutable_file_metadata(approval_dir / APPROVAL_RECORD_FILENAME, "approval_record.json"),
        "approved_manifest": immutable_file_metadata(
            approval_dir / APPROVED_MANIFEST_FILENAME, "approved_final_split_manifest.csv"
        ),
        "history_csv": immutable_file_metadata(training_dir / HISTORY_FILENAME, "history.csv"),
        "training_config_json": immutable_file_metadata(
            training_dir / TRAINING_CONFIG_FILENAME, "training_config.json"
        ),
        "training_summary_json": immutable_file_metadata(
            training_dir / TRAINING_SUMMARY_FILENAME, "training_summary.json"
        ),
        "validation_predictions_csv": immutable_file_metadata(
            training_dir / PREDICTIONS_FILENAME, "validation_predictions.csv"
        ),
    }


def input_fingerprints(
    training_dir: Path, approved_manifest: ApprovedManifest
) -> JsonDict:
    """Capture the same complete snapshot after validated approval paths are available."""
    return input_fingerprints_from_paths(training_dir, approved_manifest.approval_dir)


def resolve_main_paths(args: argparse.Namespace) -> JsonDict:
    """Resolve user-supplied SageMaker paths under the established project/report bounds."""
    try:
        training_dir = final_dataset.resolve_reports_artifact_path(
            args.training_dir, must_exist=True, directory=True
        )
        approval_dir = final_dataset.resolve_reports_artifact_path(
            args.approval_dir, must_exist=True, directory=True
        )
        data_root = final_dataset.resolve_project_path(args.data_root, must_exist=True, directory=True)
        output_dir = final_dataset.resolve_reports_artifact_path(
            args.output_dir, must_exist=False, directory=True
        )
    except final_dataset.FinalDatasetError as exception:
        raise BaselineIntelligenceError(str(exception)) from exception
    if output_dir.parent != training_dir:
        raise BaselineIntelligenceError(
            "Baseline intelligence output must be a direct new child of the selected training directory."
        )
    if output_dir.name != "intelligence_v1":
        raise BaselineIntelligenceError("Phase 08 output directory must be named intelligence_v1.")
    if output_dir.exists():
        raise BaselineIntelligenceError(f"Refusing to overwrite existing intelligence output: {output_dir}")
    return {
        "training_dir": training_dir,
        "approval_dir": approval_dir,
        "data_root": data_root,
        "output_dir": output_dir,
    }


def validate_arguments(args: argparse.Namespace) -> None:
    """Validate report-only settings before opening source artifacts."""
    if args.page_size < 1:
        raise BaselineIntelligenceError("--page-size must be positive.")
    for option, value in (
        ("--high-confidence-threshold", args.high_confidence_threshold),
        ("--low-confidence-correct-threshold", args.low_confidence_correct_threshold),
    ):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise BaselineIntelligenceError(f"{option} must be a finite value in [0, 1].")
    options = embedding_options_from_args(args)
    options.validate()


def embedding_options_from_args(args: argparse.Namespace) -> asset_embedding.EmbeddingOptions:
    """Create explicit bounded Data-URI limits for the offline standalone dashboard."""
    return asset_embedding.EmbeddingOptions(
        thumbnail_max_width=args.thumbnail_max_width,
        thumbnail_max_height=args.thumbnail_max_height,
        thumbnail_jpeg_quality=args.thumbnail_jpeg_quality,
        max_thumbnail_bytes=args.max_thumbnail_bytes,
        max_figure_bytes=args.max_embedded_figure_bytes,
        max_total_bytes=args.max_embedded_total_bytes,
        max_image_pixels=args.max_image_pixels,
    )


def validate_inputs(args: argparse.Namespace, paths: Mapping[str, Path]) -> ValidatedInputs:
    """Validate all immutable evidence and recompute metrics before creating any output."""
    data_root = validate_data_root(paths["data_root"])
    training_dir = Path(paths["training_dir"])
    approval_dir = Path(paths["approval_dir"])
    snapshot_before_parse = input_fingerprints_from_paths(training_dir, approval_dir)
    approved = load_approved_manifest(approval_dir, data_root)
    history = load_history(training_dir / HISTORY_FILENAME)
    config = load_training_config(training_dir / TRAINING_CONFIG_FILENAME, approved)
    summary = load_training_summary(training_dir / TRAINING_SUMMARY_FILENAME, history)
    raw_predictions = read_validation_predictions(training_dir / PREDICTIONS_FILENAME)
    records = validate_prediction_rows(
        raw_predictions,
        approved.validation_samples,
        data_root,
        high_confidence_threshold=args.high_confidence_threshold,
        low_confidence_correct_threshold=args.low_confidence_correct_threshold,
    )
    classification = compute_classification_metrics(records)
    cross_check_training_summary(summary, history, classification)
    snapshot_after_parse = input_fingerprints(training_dir, approved)
    if snapshot_after_parse != snapshot_before_parse:
        raise BaselineIntelligenceError(
            "Training or approval artifacts changed while their schemas and metrics were being validated."
        )
    source_snapshot = validation_source_snapshot(
        data_root,
        records,
        approved.validation_samples,
        maximum_pixels=args.max_image_pixels,
    )
    return ValidatedInputs(
        training_dir=training_dir,
        output_dir=Path(paths["output_dir"]),
        data_root=data_root,
        approved_manifest=approved,
        history=tuple(history),
        training_config=config,
        training_summary=summary,
        prediction_records=tuple(records),
        input_fingerprints=snapshot_before_parse,
        validation_source_snapshot=source_snapshot,
        max_image_pixels=args.max_image_pixels,
    )


def build_analysis(inputs: ValidatedInputs, args: argparse.Namespace) -> JsonDict:
    """Derive every Phase 08 metric from validated existing Validation predictions."""
    records = inputs.prediction_records
    classification = compute_classification_metrics(records)
    confidence = compute_confidence_analysis(records, args.high_confidence_threshold)
    calibration = compute_calibration_metrics(records)
    recorded_validation_loss = float(inputs.training_summary["best_validation"]["loss"])
    assert_close(
        recorded_validation_loss,
        float(calibration["negative_log_likelihood"]),
        "training_summary best_validation.loss versus stored validation probability NLL",
        tolerance=VALIDATION_LOSS_TOLERANCE,
    )
    selective = compute_selective_prediction_curve(records)
    roc_pr = compute_roc_pr_metrics(records)
    tumor = compute_tumor_presence_metrics(records)
    class_metrics = merge_class_and_roc_metrics(classification["class_metrics"], roc_pr)
    return {
        "classification": classification,
        "confidence": confidence,
        "calibration": calibration,
        "selective": selective,
        "roc_pr": roc_pr,
        "tumor": tumor,
        "class_metrics": class_metrics,
        "best_epoch": int(inputs.training_summary["early_stopping"]["best_epoch"]),
        "early_stopping": dict(inputs.training_summary["early_stopping"]),
        "validation_loss": float(calibration["negative_log_likelihood"]),
        "recorded_training_summary_validation_loss": recorded_validation_loss,
    }


def import_pyplot() -> Any:
    """Import a noninteractive Matplotlib backend only while creating report figures."""
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exception:  # pragma: no cover - environment dependency.
        raise BaselineIntelligenceError("Matplotlib is required to generate intelligence-dashboard figures.") from exception
    return plt


def style_axis(axis: Any) -> None:
    """Apply the restrained scientific visual system consistently across figures."""
    axis.set_facecolor("#ffffff")
    axis.grid(axis="y", color="#dbe5ee", linewidth=0.8, alpha=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("#b8c7d6")
    axis.spines["bottom"].set_color("#b8c7d6")
    axis.tick_params(colors="#334155")


def save_figure(figure: Any, path: Path) -> None:
    """Write a publication-quality PNG only inside the isolated staging directory."""
    plt = import_pyplot()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, format="png", dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def add_epoch_markers(axis: Any, best_epoch: int, early: Mapping[str, Any]) -> None:
    """Mark selected best epoch and actual early stopping endpoint when applicable."""
    axis.axvline(best_epoch, color="#0f766e", linestyle="--", linewidth=1.5, label=f"Best epoch {best_epoch}")
    if bool(early.get("stopped_early")):
        completed = int(early.get("completed_epochs", 0) or 0)
        if completed:
            axis.axvline(completed, color="#b45309", linestyle=":", linewidth=1.7, label="Early stopping")


def create_training_figures(
    figures_dir: Path, history: Sequence[Mapping[str, Any]], analysis: Mapping[str, Any]
) -> None:
    """Render loss, accuracy, macro-F1, and generalization-gap training dynamics."""
    plt = import_pyplot()
    epochs = [int(row["epoch"]) for row in history]
    best_epoch = int(analysis["best_epoch"])
    early = dict(analysis["early_stopping"])
    early["completed_epochs"] = len(history)
    charts = (
        ("training_loss", "train_loss", "validation_loss", "Cross-entropy loss", "Loss"),
        ("training_accuracy", "train_accuracy", "validation_accuracy", "Accuracy", "Accuracy"),
        ("training_macro_f1", "train_macro_f1", "validation_macro_f1", "Macro F1", "Macro F1"),
    )
    for key, training_field, validation_field, title, y_label in charts:
        figure, axis = plt.subplots(figsize=(9.6, 4.8))
        axis.plot(epochs, [float(row[training_field]) for row in history], marker="o", color="#334e68", linewidth=2.1, label="Training")
        axis.plot(epochs, [float(row[validation_field]) for row in history], marker="o", color="#0f766e", linewidth=2.1, label="Validation")
        add_epoch_markers(axis, best_epoch, early)
        axis.set_title(title, fontweight="bold", color="#122447")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(y_label)
        axis.set_xticks(epochs)
        style_axis(axis)
        axis.legend(frameon=False, ncol=2)
        save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY[key]).name)

    figure, axis = plt.subplots(figsize=(9.6, 4.8))
    accuracy_gap = [float(row["train_accuracy"]) - float(row["validation_accuracy"]) for row in history]
    f1_gap = [float(row["train_macro_f1"]) - float(row["validation_macro_f1"]) for row in history]
    axis.axhline(0, color="#94a3b8", linewidth=1)
    axis.plot(epochs, accuracy_gap, marker="o", color="#2563eb", linewidth=2.1, label="Accuracy gap")
    axis.plot(epochs, f1_gap, marker="o", color="#7c3aed", linewidth=2.1, label="Macro F1 gap")
    add_epoch_markers(axis, best_epoch, early)
    axis.set_title("Epoch-wise generalization gap", fontweight="bold", color="#122447")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Training metric − validation metric")
    axis.set_xticks(epochs)
    style_axis(axis)
    axis.legend(frameon=False, ncol=2)
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["generalization_gap"]).name)


def class_display_name(name: str) -> str:
    """Turn stable artifact class names into readable labels without changing identity."""
    return name.replace("_", " ")


def draw_confusion_matrix(
    path: Path, matrix: Sequence[Sequence[float]], *, normalized: bool, title: str
) -> None:
    """Draw an annotated raw or row-normalized multiclass confusion matrix."""
    plt = import_pyplot()
    values = np.asarray(matrix, dtype=float)
    figure, axis = plt.subplots(figsize=(7.5, 6.3))
    image = axis.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalized else None)
    labels = [class_display_name(name) for name in CLASS_NAMES]
    axis.set_xticks(range(len(labels)), labels, rotation=28, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Actual class")
    axis.set_title(title, fontweight="bold", color="#122447")
    threshold = values.max() / 2 if values.size and values.max() else 0
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            label = f"{value:.1%}" if normalized else str(int(round(value)))
            axis.text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                color="white" if value > threshold else "#172033",
                fontsize=10,
                fontweight="bold" if row_index == column_index else "normal",
            )
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Row proportion" if normalized else "Validation samples")
    save_figure(figure, path)


def create_class_performance_figures(figures_dir: Path, analysis: Mapping[str, Any]) -> None:
    """Render support, class metrics, and both requested confusion-matrix forms."""
    plt = import_pyplot()
    metrics = analysis["class_metrics"]
    labels = [class_display_name(str(metric["class_name"])) for metric in metrics]
    supports = [int(metric["support"]) for metric in metrics]
    figure, axis = plt.subplots(figsize=(9.6, 4.8))
    bars = axis.bar(labels, supports, color=["#2563eb", "#7c3aed", "#0f766e", "#d97706"])
    for bar, value in zip(bars, supports):
        axis.text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom", fontweight="bold")
    axis.set_title("Approved Validation Class Support", fontweight="bold", color="#122447")
    axis.set_xlabel("Ground-truth class")
    axis.set_ylabel("Validation samples")
    axis.tick_params(axis="x", rotation=20)
    style_axis(axis)
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["class_support"]).name)

    figure, axis = plt.subplots(figsize=(10.2, 5.0))
    positions = np.arange(len(metrics))
    width = 0.23
    for offset, field, color, label in (
        (-width, "precision", "#2563eb", "Precision"),
        (0, "recall", "#0f766e", "Recall"),
        (width, "f1", "#7c3aed", "F1"),
    ):
        axis.bar(positions + offset, [float(metric[field]) for metric in metrics], width, color=color, label=label)
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_ylim(0, 1.06)
    axis.set_ylabel("Score")
    axis.set_title("Class-wise Validation Precision, Recall, and F1", fontweight="bold", color="#122447")
    style_axis(axis)
    axis.legend(frameon=False, ncol=3)
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["class_metrics"]).name)

    raw = np.asarray(analysis["classification"]["confusion_matrix"], dtype=float)
    draw_confusion_matrix(
        figures_dir / Path(FIGURE_REFERENCE_BY_KEY["confusion_raw"]).name,
        raw,
        normalized=False,
        title="Raw Validation Confusion Matrix",
    )
    normalized = np.divide(raw, raw.sum(axis=1, keepdims=True), out=np.zeros_like(raw), where=raw.sum(axis=1, keepdims=True) != 0)
    draw_confusion_matrix(
        figures_dir / Path(FIGURE_REFERENCE_BY_KEY["confusion_normalized"]).name,
        normalized,
        normalized=True,
        title="Row-normalized Validation Confusion Matrix",
    )


def histogram_by_correctness(
    path: Path,
    correct: Sequence[float],
    incorrect: Sequence[float],
    *,
    title: str,
    x_label: str,
    bins: Sequence[float] | int,
) -> None:
    """Plot one transparency-safe correct-versus-incorrect distribution chart."""
    plt = import_pyplot()
    figure, axis = plt.subplots(figsize=(9.6, 4.8))
    if correct:
        axis.hist(correct, bins=bins, color="#0f766e", alpha=0.70, label=f"Correct (n={len(correct)})")
    if incorrect:
        axis.hist(incorrect, bins=bins, color="#b45309", alpha=0.70, label=f"Incorrect (n={len(incorrect)})")
    if not correct and not incorrect:
        axis.text(0.5, 0.5, "No validation predictions", ha="center", va="center")
    axis.set_title(title, fontweight="bold", color="#122447")
    axis.set_xlabel(x_label)
    axis.set_ylabel("Validation predictions")
    style_axis(axis)
    if correct or incorrect:
        axis.legend(frameon=False)
    save_figure(figure, path)


def create_confidence_figures(
    figures_dir: Path, records: Sequence[Mapping[str, Any]], analysis: Mapping[str, Any]
) -> None:
    """Render confidence, entropy, margin, scatter, and high-confidence-error charts."""
    plt = import_pyplot()
    confidence = analysis["confidence"]
    histogram_by_correctness(
        figures_dir / Path(FIGURE_REFERENCE_BY_KEY["confidence_distribution"]).name,
        confidence["correct_confidences"],
        confidence["incorrect_confidences"],
        title="Maximum Softmax Confidence by Correctness",
        x_label="Maximum softmax probability",
        bins=np.linspace(0, 1, 21),
    )
    histogram_by_correctness(
        figures_dir / Path(FIGURE_REFERENCE_BY_KEY["entropy_distribution"]).name,
        confidence["correct_entropies"],
        confidence["incorrect_entropies"],
        title="Predictive Entropy by Correctness",
        x_label="Shannon entropy (nats)",
        bins=20,
    )
    histogram_by_correctness(
        figures_dir / Path(FIGURE_REFERENCE_BY_KEY["margin_distribution"]).name,
        confidence["correct_margins"],
        confidence["incorrect_margins"],
        title="Top-2 Probability Margin by Correctness",
        x_label="Highest probability − second-highest probability",
        bins=np.linspace(0, 1, 21),
    )

    figure, axis = plt.subplots(figsize=(7.6, 4.8))
    groups = [("Correct", confidence["correct_confidences"], "#0f766e"), ("Incorrect", confidence["incorrect_confidences"], "#b45309")]
    visible = [(label, values, color) for label, values, color in groups if values]
    if visible:
        box_plot = axis.boxplot([values for _, values, _ in visible], patch_artist=True)
        axis.set_xticks(range(1, len(visible) + 1), [label for label, _, _ in visible])
        for patch, (_, _, color) in zip(box_plot["boxes"], visible):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
    else:
        axis.text(0.5, 0.5, "No validation predictions", ha="center", va="center")
    axis.set_ylim(0, 1.06)
    axis.set_ylabel("Maximum softmax probability")
    axis.set_title("Confidence Box Plot by Correctness", fontweight="bold", color="#122447")
    style_axis(axis)
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["confidence_boxplot"]).name)

    correct_records = [record for record in records if bool(record["is_correct"])]
    incorrect_records = [record for record in records if not bool(record["is_correct"])]
    scatter_specs = (
        ("confidence_entropy", "prediction_entropy_nats", "Predictive entropy (nats)", "Confidence versus Predictive Entropy"),
        ("confidence_margin", "top_2_probability_margin", "Top-2 probability margin", "Confidence versus Top-2 Margin"),
    )
    for key, y_field, y_label, title in scatter_specs:
        figure, axis = plt.subplots(figsize=(8.0, 5.2))
        if correct_records:
            axis.scatter(
                [record["max_softmax_probability"] for record in correct_records],
                [record[y_field] for record in correct_records],
                color="#0f766e",
                alpha=0.68,
                s=28,
                label="Correct",
            )
        if incorrect_records:
            axis.scatter(
                [record["max_softmax_probability"] for record in incorrect_records],
                [record[y_field] for record in incorrect_records],
                color="#b45309",
                alpha=0.84,
                s=38,
                marker="x",
                label="Incorrect",
            )
        axis.set_xlabel("Maximum softmax probability")
        axis.set_ylabel(y_label)
        axis.set_title(title, fontweight="bold", color="#122447")
        style_axis(axis)
        axis.legend(frameon=False)
        save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY[key]).name)

    thresholds = confidence["threshold_analysis"]
    figure, left = plt.subplots(figsize=(9.6, 4.8))
    x_values = [float(row["threshold"]) for row in thresholds]
    errors = [int(row["retained_error_count"]) for row in thresholds]
    bars = left.bar(x_values, errors, width=0.035, color="#b45309", alpha=0.8, label="Retained errors")
    left.set_xlabel("Inclusive confidence threshold")
    left.set_ylabel("Incorrect retained predictions")
    left.set_xticks(x_values)
    left.set_title("High-confidence Error Threshold Analysis", fontweight="bold", color="#122447")
    style_axis(left)
    right = left.twinx()
    error_rates = [row["retained_error_rate"] for row in thresholds]
    right.plot(x_values, [value if value is not None else np.nan for value in error_rates], color="#2563eb", marker="o", linewidth=2, label="Retained error rate")
    right.set_ylabel("Retained error rate")
    right.set_ylim(0, max(0.05, max((value or 0) for value in error_rates) * 1.15))
    handles, labels = left.get_legend_handles_labels()
    right_handles, right_labels = right.get_legend_handles_labels()
    left.legend(handles + right_handles, labels + right_labels, frameon=False, loc="upper left")
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["high_confidence_errors"]).name)


def create_calibration_figures(figures_dir: Path, analysis: Mapping[str, Any]) -> None:
    """Render top-label and class-wise calibration diagnostics from frozen predictions."""
    plt = import_pyplot()
    calibration = analysis["calibration"]
    bins = calibration["top_label_bins"]
    populated = [row for row in bins if row["sample_count"]]
    figure, axis = plt.subplots(figsize=(7.8, 6.1))
    axis.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", label="Perfect calibration")
    if populated:
        axis.bar(
            [float(row["mean_confidence"]) for row in populated],
            [float(row["accuracy_or_positive_rate"]) for row in populated],
            width=1 / CALIBRATION_BIN_COUNT * 0.82,
            color="#0f766e",
            alpha=0.75,
            label="Observed accuracy",
        )
        axis.scatter(
            [float(row["mean_confidence"]) for row in populated],
            [float(row["accuracy_or_positive_rate"]) for row in populated],
            color="#064e3b",
            zorder=3,
        )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Mean maximum softmax probability")
    axis.set_ylabel("Observed top-label accuracy")
    axis.set_title("Top-label Reliability Diagram · 15 Equal-width Bins", fontweight="bold", color="#122447")
    style_axis(axis)
    axis.legend(frameon=False, loc="upper left")
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["reliability"]).name)

    figure, axis = plt.subplots(figsize=(9.6, 4.8))
    centers = [(float(row["bin_lower_bound"]) + float(row["bin_upper_bound"])) / 2 for row in bins]
    counts = [int(row["sample_count"]) for row in bins]
    axis.bar(centers, counts, width=1 / CALIBRATION_BIN_COUNT * 0.86, color="#2563eb")
    axis.set_xlim(0, 1)
    axis.set_xlabel("Maximum softmax probability bin")
    axis.set_ylabel("Validation predictions")
    axis.set_title("Confidence Histogram by Top-label Calibration Bin", fontweight="bold", color="#122447")
    style_axis(axis)
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["calibration_histogram"]).name)

    figure, axes = plt.subplots(2, 2, figsize=(11.5, 9.2), sharex=True, sharey=True)
    for axis, class_name in zip(axes.flat, CLASS_NAMES):
        class_bins = calibration["classwise_bins"][class_name]
        occupied = [row for row in class_bins if row["sample_count"]]
        axis.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1)
        if occupied:
            axis.plot(
                [float(row["mean_confidence"]) for row in occupied],
                [float(row["accuracy_or_positive_rate"]) for row in occupied],
                marker="o",
                color="#0f766e",
                linewidth=1.7,
            )
        axis.set_title(class_display_name(class_name), fontweight="bold", color="#122447")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        style_axis(axis)
    figure.supxlabel("Class probability")
    figure.supylabel("Observed one-vs-rest positive rate")
    figure.suptitle("Class-wise One-vs-Rest Reliability · Validation Only", fontweight="bold", color="#122447")
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["classwise_reliability"]).name)


def create_selective_prediction_figures(figures_dir: Path, analysis: Mapping[str, Any]) -> None:
    """Render risk/accuracy-coverage and all requested confidence-threshold curves."""
    plt = import_pyplot()
    rows = analysis["selective"]["rows"]
    coverage = [float(row["coverage"]) for row in rows]
    risk_coverage = [0.0, *coverage]
    risks = [0.0, *[float(row["retained_error_rate"]) for row in rows]]
    accuracies = [float(row["retained_accuracy"]) for row in rows]
    figure, axis = plt.subplots(figsize=(8.5, 5.0))
    axis.plot(risk_coverage, risks, marker="o", color="#b45309", linewidth=2)
    axis.set_xlim(0, 1)
    axis.set_ylim(bottom=0)
    axis.set_xlabel("Coverage (fraction retained)")
    axis.set_ylabel("Retained error rate (risk)")
    axis.set_title("Risk-Coverage Curve", fontweight="bold", color="#122447")
    style_axis(axis)
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["risk_coverage"]).name)

    figure, axis = plt.subplots(figsize=(8.5, 5.0))
    axis.plot(coverage, accuracies, marker="o", color="#0f766e", linewidth=2)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("Coverage (fraction retained)")
    axis.set_ylabel("Retained accuracy")
    axis.set_title("Accuracy-Coverage Curve", fontweight="bold", color="#122447")
    style_axis(axis)
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["accuracy_coverage"]).name)

    threshold_rows = sorted(rows, key=lambda row: float(row["confidence_threshold"]))
    thresholds = [float(row["confidence_threshold"]) for row in threshold_rows]
    figure, axis = plt.subplots(figsize=(9.0, 4.8))
    axis.step(thresholds, [int(row["retained_sample_count"]) for row in threshold_rows], where="post", color="#2563eb", linewidth=2)
    axis.set_xlabel("Inclusive confidence threshold")
    axis.set_ylabel("Retained validation samples")
    axis.set_title("Confidence Threshold versus Retained Samples", fontweight="bold", color="#122447")
    style_axis(axis)
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["threshold_retained"]).name)

    figure, axis = plt.subplots(figsize=(9.0, 4.8))
    axis.step(thresholds, [float(row["retained_error_rate"]) for row in threshold_rows], where="post", color="#b45309", linewidth=2)
    axis.set_xlabel("Inclusive confidence threshold")
    axis.set_ylabel("Retained error rate")
    axis.set_title("Confidence Threshold versus Retained Error Rate", fontweight="bold", color="#122447")
    style_axis(axis)
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["threshold_error_rate"]).name)


def create_roc_pr_figures(figures_dir: Path, analysis: Mapping[str, Any]) -> None:
    """Render multiclass one-vs-rest ROC and precision-recall curves."""
    plt = import_pyplot()
    metrics = analysis["roc_pr"]["class_metrics"]
    palette = ("#2563eb", "#7c3aed", "#0f766e", "#d97706")
    figure, axis = plt.subplots(figsize=(8.1, 6.3))
    axis.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", label="Chance")
    for metric, color in zip(metrics, palette):
        roc = metric["roc"]
        axis.plot(
            roc["fpr"],
            roc["tpr"],
            color=color,
            linewidth=2,
            label=f"{class_display_name(metric['class_name'])} (AUC {metric['roc_auc']:.3f})",
        )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("Validation One-vs-Rest ROC Curves", fontweight="bold", color="#122447")
    style_axis(axis)
    axis.legend(frameon=False, fontsize=8.5, loc="lower right")
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["roc"]).name)

    figure, axis = plt.subplots(figsize=(8.1, 6.3))
    for metric, color in zip(metrics, palette):
        pr = metric["precision_recall"]
        axis.step(
            pr["recall"],
            pr["precision"],
            where="post",
            color=color,
            linewidth=2,
            label=f"{class_display_name(metric['class_name'])} (AP {metric['average_precision']:.3f})",
        )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Validation One-vs-Rest Precision-Recall Curves", fontweight="bold", color="#122447")
    style_axis(axis)
    axis.legend(frameon=False, fontsize=8.5, loc="lower left")
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["precision_recall"]).name)


def create_tumor_presence_figure(figures_dir: Path, analysis: Mapping[str, Any]) -> None:
    """Render the requested derived binary tumor-presence confusion matrix."""
    plt = import_pyplot()
    values = np.asarray(analysis["tumor"]["confusion_matrix"], dtype=float)
    figure, axis = plt.subplots(figsize=(6.8, 5.8))
    image = axis.imshow(values, cmap="BuGn", vmin=0)
    labels = ["No tumor", "Tumor present"]
    axis.set_xticks(range(2), labels)
    axis.set_yticks(range(2), labels)
    axis.set_xlabel("Derived prediction from multiclass hard label")
    axis.set_ylabel("Derived ground truth from multiclass label")
    axis.set_title("Derived Tumor-presence Confusion Matrix", fontweight="bold", color="#122447")
    threshold = values.max() / 2 if values.max() else 0
    for row_index in range(2):
        for column_index in range(2):
            value = int(values[row_index, column_index])
            axis.text(column_index, row_index, str(value), ha="center", va="center", color="white" if value > threshold else "#172033", fontsize=14, fontweight="bold")
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Validation samples")
    save_figure(figure, figures_dir / Path(FIGURE_REFERENCE_BY_KEY["tumor_confusion"]).name)


def create_all_figures(
    figures_dir: Path,
    inputs: ValidatedInputs,
    analysis: Mapping[str, Any],
) -> None:
    """Create every dashboard-owned PNG chart from validated existing artifacts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    create_training_figures(figures_dir, inputs.history, analysis)
    create_class_performance_figures(figures_dir, analysis)
    create_confidence_figures(figures_dir, inputs.prediction_records, analysis)
    create_calibration_figures(figures_dir, analysis)
    create_selective_prediction_figures(figures_dir, analysis)
    create_roc_pr_figures(figures_dir, analysis)
    create_tumor_presence_figure(figures_dir, analysis)
    expected = {Path(reference).name for reference in FIGURE_REFERENCES}
    actual = {path.name for path in figures_dir.iterdir() if path.is_file()}
    if expected != actual:
        raise BaselineIntelligenceError(
            f"Generated figure set is incomplete or unexpected: expected {sorted(expected)}, found {sorted(actual)}."
        )


def prediction_analysis_rows(records: Iterable[Mapping[str, Any]]) -> list[JsonDict]:
    """Serialize validated prediction records into the fixed machine-readable CSV schema."""
    rows: list[JsonDict] = []
    for record in records:
        rows.append({field: record.get(field, "") for field in PREDICTION_ANALYSIS_FIELDS})
    return rows


def error_analysis_rows(records: Iterable[Mapping[str, Any]]) -> list[JsonDict]:
    """Serialize error subsets with a deterministic high-confidence rank."""
    ordered = sorted(
        records,
        key=lambda record: (-float(record["max_softmax_probability"]), str(record["canonical_source_path"])),
    )
    rows: list[JsonDict] = []
    for rank, record in enumerate(ordered, start=1):
        rows.append(
            {
                **{field: record.get(field, "") for field in PREDICTION_ANALYSIS_FIELDS},
                "error_rank_by_confidence": rank,
            }
        )
    return rows


def calibration_csv_rows(calibration: Mapping[str, Any]) -> list[JsonDict]:
    """Flatten top-label and class-wise calibration bins into explicit, stable CSV rows."""
    rows: list[JsonDict] = []
    for row in calibration["top_label_bins"]:
        rows.append({"scope": "top_label", "class_name": "", "class_index": "", **row})
    for class_index, class_name in enumerate(CLASS_NAMES):
        for row in calibration["classwise_bins"][class_name]:
            rows.append({"scope": "one_vs_rest", "class_name": class_name, "class_index": class_index, **row})
    return rows


def roc_pr_csv_rows(roc_pr: Mapping[str, Any]) -> list[JsonDict]:
    """Serialize class and macro ROC/PR metrics without storing redundant curve arrays."""
    rows: list[JsonDict] = []
    for metric in roc_pr["class_metrics"]:
        rows.append(
            {
                "scope": "one_vs_rest_class",
                "class_name": metric["class_name"],
                "class_index": metric["class_index"],
                "support": metric["support"],
                "negative_support": metric["negative_support"],
                "roc_auc": metric["roc_auc"],
                "average_precision": metric["average_precision"],
                "roc_curve_point_count": len(metric["roc"]["fpr"]),
                "precision_recall_curve_point_count": len(metric["precision_recall"]["recall"]),
            }
        )
    rows.append(
        {
            "scope": "macro_mean_ovr",
            "class_name": "macro_ovr",
            "class_index": "",
            "support": "",
            "negative_support": "",
            "roc_auc": roc_pr["macro_roc_auc"],
            "average_precision": roc_pr["macro_average_precision"],
            "roc_curve_point_count": "",
            "precision_recall_curve_point_count": "",
        }
    )
    return rows


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    """Write one staged CSV with an exact declared schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write one staged JSON report atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    temporary.replace(path)


def write_text(path: Path, text: str) -> None:
    """Write one staged standalone HTML document atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def required_asset_embedding(
    data_root: Path,
    figures_dir: Path,
    records: Sequence[Mapping[str, Any]],
    options: asset_embedding.EmbeddingOptions,
) -> JsonDict:
    """Embed every chart and bounded Validation thumbnail, failing rather than publishing blanks."""
    try:
        assets = asset_embedding.prepare_embedded_assets(
            data_root=data_root,
            figures_root=figures_dir,
            image_paths=[str(record["canonical_source_path"]) for record in records],
            figure_references=FIGURE_REFERENCES,
            options=options,
        )
    except asset_embedding.AssetEmbeddingError as exception:
        raise BaselineIntelligenceError(f"Could not prepare embedded dashboard assets: {exception}") from exception
    unavailable_figures = [reference for reference, asset in assets["figures"].items() if asset.get("status") != "embedded"]
    unavailable_images = [path for path, asset in assets["images"].items() if asset.get("status") != "embedded"]
    if unavailable_figures or unavailable_images:
        raise BaselineIntelligenceError(
            "Refusing to publish a dashboard with missing embedded assets: "
            f"figures={len(unavailable_figures)}, thumbnails={len(unavailable_images)}. "
            "Increase only documented bounded embedding limits or correct unsafe input assets."
        )
    return assets


def metric_definitions() -> JsonDict:
    """Return exact Phase 08 metric definitions for the JSON report and dashboard."""
    return {
        "validation_scope": "All displayed performance results use only the approved Validation split and existing validation_predictions.csv. No Test inference or Test evaluation is performed.",
        "accuracy": "Correct multiclass hard predictions divided by approved Validation samples.",
        "macro_f1": "Unweighted arithmetic mean of four one-vs-rest class F1 scores, with zero when a class precision-plus-recall denominator is zero.",
        "balanced_accuracy": "Unweighted arithmetic mean of four class recalls.",
        "validation_loss": "Mean negative log likelihood computed from the stored probability assigned to each ground-truth class. It is required to reconcile with the recorded best-model validation loss from training_summary.json and history.csv within floating-point tolerance.",
        "maximum_softmax_probability": "Maximum of the four existing stored probability columns for a prediction.",
        "top_2_probability_margin": "Largest stored class probability minus the second-largest stored class probability.",
        "predictive_entropy": "Shannon entropy -sum(p log p) using natural logarithms and the four stored class probabilities. This is predictive entropy only; it does not validate epistemic or aleatoric uncertainty.",
        "normalized_entropy": "Predictive entropy divided by log(4).",
        "top_label_ece": "For 15 equal-width bins over maximum softmax probability, sum over non-empty bins of (bin sample count / 411) times absolute(observed top-label accuracy - mean confidence). Empty bins contribute zero.",
        "maximum_calibration_error": "Maximum absolute observed-accuracy versus mean-confidence gap among non-empty top-label calibration bins. Empty bins are excluded.",
        "multiclass_brier_score": "Mean over validation samples of the sum across four classes of (probability - one-hot target)^2.",
        "negative_log_likelihood": "Mean -log of the stored probability assigned to the ground-truth class, using natural logarithms. Rows with a zero ground-truth probability are rejected during input validation because this quantity would be infinite; no clipping or probability scaling is applied.",
        "aurc": "Trapezoidal area under retained error rate versus coverage, grouped by exactly tied maximum-softmax confidence values and including an explicit (0 coverage, 0 risk) origin.",
        "roc_auc": "One-vs-rest ROC area computed by trapezoidal integration after retaining equal score ties together.",
        "average_precision": "One-vs-rest non-interpolated average precision: sum of recall increments times precision at each distinct descending score threshold.",
        "tumor_presence": "A derived binary analysis: no_tumor versus any tumor class, formed from existing multiclass labels and hard predictions. It is not a separately trained binary classifier.",
    }


def report_limitations() -> list[str]:
    """State Phase 08 limitations without suggesting unsupported clinical claims."""
    return [
        "All performance, calibration, selective-prediction, ROC, precision-recall, and tumor-presence results are validation-only results. The approved Test split is not loaded, inferred, or evaluated in this phase.",
        "The same validation set was used for checkpoint selection. Calibration and threshold-derived results may therefore be optimistic and require independent evaluation before any operational use.",
        "Confidence thresholds shown here are descriptive validation analyses, not clinically validated operating thresholds.",
        "Predictive entropy from one softmax output does not separately estimate or validate epistemic uncertainty, aleatoric uncertainty, image quality, acquisition variability, or diagnostic uncertainty.",
        "Displayed MRI thumbnails are bounded visual copies for research review. They do not constitute medically confirmed diagnostic findings and must not be interpreted as such.",
        "The tumor-presence analysis is derived from the multiclass classifier's existing hard predictions. No separate binary model was trained or evaluated.",
        "This dashboard does not retrain a model, load model checkpoints, perform inference, alter predictions, modify source images, change labels, or modify dataset manifests or assignments.",
    ]


def build_summary(
    inputs: ValidatedInputs,
    analysis: Mapping[str, Any],
    assets: Mapping[str, Any],
    html_size_bytes: int,
    source_snapshot_after: Mapping[str, Any],
    args: argparse.Namespace,
) -> JsonDict:
    """Build the durable machine-readable report summary from actual computed metrics."""
    classification = analysis["classification"]
    calibration = analysis["calibration"]
    selective = analysis["selective"]
    roc_pr = analysis["roc_pr"]
    tumor = analysis["tumor"]
    return {
        "schema_version": "1.0",
        "report_version": "resnet18-baseline-intelligence-v1",
        "status": "completed_validation_only",
        "generated_at_utc": utc_now(),
        "training_run": project_relative(inputs.training_dir),
        "approval_directory": project_relative(inputs.approved_manifest.approval_dir),
        "validation_only": True,
        "test_evaluation_performed": False,
        "input_artifact_fingerprints": inputs.input_fingerprints,
        "input_artifact_schemas": {
            "approved_manifest_csv_columns": list(final_dataset.APPROVED_MANIFEST_FIELDS),
            "history_csv_columns": list(HISTORY_FIELDS),
            "validation_predictions_csv_columns": list(PREDICTION_FIELDS),
            "training_config_schema_version": inputs.training_config.get("schema_version"),
            "training_summary_schema_version": inputs.training_summary.get("schema_version"),
        },
        "frozen_approval_validation": {
            "approval_version": inputs.approved_manifest.approval_record.get("approval_version"),
            "approval_status": inputs.approved_manifest.approval_record.get("approval_status"),
            "approved_manifest_hash_verified": True,
            "final_assignment_fingerprint": inputs.approved_manifest.final_assignment_fingerprint,
            "approved_bucket_counts": dict(inputs.approved_manifest.bucket_counts),
            "approved_validation_sample_count": len(inputs.approved_manifest.validation_samples),
            "complete_unique_prediction_coverage_verified": True,
            "class_mapping_verified": CLASS_TO_INDEX,
            "prediction_argmax_and_correctness_verified": True,
            "probability_range_finiteness_and_sum_verified": True,
            "raw_image_path_safety_and_existence_verified": True,
            "approved_validation_decoded_pixel_identity_verified": True,
        },
        "source_image_snapshot": {
            "before_embedding": inputs.validation_source_snapshot,
            "after_embedding": source_snapshot_after,
            "unchanged_during_report_generation": inputs.validation_source_snapshot == source_snapshot_after,
        },
        "analysis_configuration": {
            "class_to_index": CLASS_TO_INDEX,
            "calibration_bin_count": CALIBRATION_BIN_COUNT,
            "calibration_bin_edges": [index / CALIBRATION_BIN_COUNT for index in range(CALIBRATION_BIN_COUNT + 1)],
            "calibration_empty_bin_handling": "Empty bins are emitted with zero sample_count and blank observed values; they contribute zero to ECE and are excluded from MCE.",
            "high_confidence_error_threshold": args.high_confidence_threshold,
            "low_confidence_correct_threshold": args.low_confidence_correct_threshold,
            "selective_prediction_tie_handling": "Rows sharing exactly the same maximum softmax probability are retained together for inclusive >= threshold calculations.",
            "thumbnail_embedding": assets["metrics"].get("thumbnail_limits"),
            "max_embedded_total_bytes": assets["metrics"].get("max_total_bytes"),
        },
        "performance_overview": {
            "validation_accuracy": classification["accuracy"],
            "validation_macro_f1": classification["macro_f1"],
            "balanced_accuracy": classification["balanced_accuracy"],
            "best_epoch": analysis["best_epoch"],
            "validation_loss": analysis["validation_loss"],
            "recorded_training_summary_validation_loss": analysis["recorded_training_summary_validation_loss"],
            "validation_loss_recomputed_from_stored_probabilities": True,
            "correct_predictions": classification["correct_predictions"],
            "incorrect_predictions": classification["incorrect_predictions"],
            "validation_sample_count": classification["sample_count"],
        },
        "training_dynamics": {
            "epochs_requested": inputs.training_summary.get("epochs_requested"),
            "epochs_completed": inputs.training_summary.get("epochs_completed"),
            "early_stopping": analysis["early_stopping"],
        },
        "class_metrics": analysis["class_metrics"],
        "confidence_uncertainty": {
            "high_confidence_error_threshold": analysis["confidence"]["high_confidence_threshold"],
            "high_confidence_error_count": analysis["confidence"]["high_confidence_error_count"],
            "low_confidence_correct_count": analysis["confidence"]["low_confidence_correct_count"],
            "high_confidence_threshold_analysis": analysis["confidence"]["threshold_analysis"],
        },
        "calibration": {
            "top_label_ece": calibration["top_label_ece"],
            "maximum_calibration_error": calibration["maximum_calibration_error"],
            "multiclass_brier_score": calibration["multiclass_brier_score"],
            "negative_log_likelihood": calibration["negative_log_likelihood"],
            "top_label_bin_statistics": calibration["top_label_bins"],
        },
        "selective_prediction": {
            "aurc": selective["aurc"],
            "integration_method": selective["integration_method"],
            "threshold_row_count": len(selective["rows"]),
            "full_coverage_retained_sample_count": selective["rows"][-1]["retained_sample_count"],
            "full_coverage_rejected_sample_count": selective["rows"][-1]["rejected_sample_count"],
        },
        "roc_precision_recall": {
            "macro_roc_auc": roc_pr["macro_roc_auc"],
            "macro_average_precision": roc_pr["macro_average_precision"],
            "class_metrics": [
                {
                    key: value
                    for key, value in metric.items()
                    if key not in {"roc", "precision_recall"}
                }
                for metric in roc_pr["class_metrics"]
            ],
        },
        "tumor_presence_analysis": tumor,
        "metric_definitions": metric_definitions(),
        "limitations": report_limitations(),
        "safety": {
            "model_retrained": False,
            "model_checkpoint_loaded_for_inference": False,
            "gpu_inference_performed": False,
            "test_split_evaluated": False,
            "approved_manifest_modified": False,
            "source_images_modified": False,
            "labels_changed": False,
            "dataset_assignments_changed": False,
        },
        "html_asset_embedding": {
            **assets["metrics"],
            "html_size_bytes": html_size_bytes,
            "all_requested_assets_embedded": True,
        },
        "outputs": {
            "dashboard_html": DASHBOARD_FILENAME,
            "summary_json": SUMMARY_FILENAME,
            "prediction_analysis_csv": "prediction_analysis.csv",
            "misclassification_analysis_csv": "misclassification_analysis.csv",
            "high_confidence_errors_csv": "high_confidence_errors.csv",
            "tumor_false_negatives_csv": "tumor_false_negatives.csv",
            "tumor_false_positives_csv": "tumor_false_positives.csv",
            "calibration_bins_csv": "calibration_bins.csv",
            "selective_prediction_curve_csv": "selective_prediction_curve.csv",
            "class_metrics_csv": "class_metrics.csv",
            "roc_pr_metrics_csv": "roc_pr_metrics.csv",
            "figures_directory": FIGURES_DIRECTORY_NAME,
            "figures": list(FIGURE_REFERENCES),
        },
    }


def render_dashboard_html(
    inputs: ValidatedInputs,
    analysis: Mapping[str, Any],
    assets: Mapping[str, Any],
    args: argparse.Namespace,
) -> str:
    """Render the self-contained interactive dashboard using DOM-safe offline JavaScript."""
    classification = analysis["classification"]
    calibration = analysis["calibration"]
    confidence = analysis["confidence"]
    selective = analysis["selective"]
    roc_pr = analysis["roc_pr"]
    prediction_payload = []
    for record in inputs.prediction_records:
        prediction_payload.append(
            {
                **{field: record.get(field, "") for field in PREDICTION_ANALYSIS_FIELDS},
                "probabilities": list(record["probabilities"]),
            }
        )
    payload = {
        "dashboardVersion": "resnet18-baseline-intelligence-v1",
        "validationOnly": True,
        "classes": list(CLASS_NAMES),
        "predictions": prediction_payload,
        "history": [dict(row) for row in inputs.history],
        "trainingDynamics": {
            "epochsRequested": inputs.training_summary["epochs_requested"],
            "epochsCompleted": inputs.training_summary["epochs_completed"],
            "bestEpoch": analysis["best_epoch"],
            "earlyStopping": dict(analysis["early_stopping"]),
        },
        "analysis": {
            "classification": classification,
            "classMetrics": analysis["class_metrics"],
            "validationLoss": analysis["validation_loss"],
            "confidence": {
                "highConfidenceThreshold": confidence["high_confidence_threshold"],
                "highConfidenceErrorCount": confidence["high_confidence_error_count"],
                "highConfidenceErrorRateAmongAllErrors": confidence["high_confidence_error_rate_among_all_errors"],
                "lowConfidenceCorrectCount": confidence["low_confidence_correct_count"],
                "thresholdAnalysis": confidence["threshold_analysis"],
            },
            "calibration": {
                "binCount": calibration["bin_count"],
                "topLabelEce": calibration["top_label_ece"],
                "maximumCalibrationError": calibration["maximum_calibration_error"],
                "multiclassBrierScore": calibration["multiclass_brier_score"],
                "negativeLogLikelihood": calibration["negative_log_likelihood"],
                "topLabelBins": calibration["top_label_bins"],
            },
            "selective": {
                "aurc": selective["aurc"],
                "integrationMethod": selective["integration_method"],
                "rows": selective["rows"],
            },
            "rocPr": {
                "macroRocAuc": roc_pr["macro_roc_auc"],
                "macroAveragePrecision": roc_pr["macro_average_precision"],
            },
            "tumor": analysis["tumor"],
        },
        "configuration": {
            "highConfidenceThreshold": args.high_confidence_threshold,
            "lowConfidenceCorrectThreshold": args.low_confidence_correct_threshold,
            "calibrationBinCount": CALIBRATION_BIN_COUNT,
            "pageSize": args.page_size,
            "approvedValidationCount": len(inputs.approved_manifest.validation_samples),
            "trainingRun": project_relative(inputs.training_dir),
            "approvalDirectory": project_relative(inputs.approved_manifest.approval_dir),
            "finalAssignmentFingerprint": inputs.approved_manifest.final_assignment_fingerprint,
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
    }
    embedded_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<base href="./">
<title>NeuroScope-AI · ResNet18 Baseline Intelligence</title>
<style>
:root { color-scheme:light; --navy:#0b1f3a; --navy-2:#122b4d; --slate:#334155; --muted:#64748b; --line:#d9e2ec; --canvas:#f4f7fb; --panel:#ffffff; --teal:#0f766e; --teal-soft:#e5f5f3; --blue:#2563eb; --violet:#6d42b5; --amber:#b45309; --amber-soft:#fff7ed; --red:#b42318; --red-soft:#fff1f1; --green:#0f766e; --shadow:0 10px 30px rgba(15,35,64,.07); }
* { box-sizing:border-box; } html { scroll-behavior:smooth; } body { margin:0; background:var(--canvas); color:#172033; font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }
button,input,select { font:inherit; } button { cursor:pointer; } button:focus-visible,input:focus-visible,select:focus-visible { outline:3px solid #38b2ac88; outline-offset:2px; }
.hero { color:#fff; background:linear-gradient(122deg,#08182e 0%,#102d50 56%,#0c6666 160%); padding:34px max(22px,calc((100vw - 1500px)/2)); border-bottom:4px solid #21a4a0; }
.brand { display:flex; align-items:center; gap:12px; margin-bottom:8px; } .brand-mark { width:34px; height:34px; border:1px solid #6ee7de; border-radius:9px; display:grid; place-items:center; color:#81f3e9; font-weight:800; letter-spacing:-1px; } .eyebrow { color:#8de9e2; letter-spacing:.12em; text-transform:uppercase; font-size:11px; font-weight:760; }
h1 { font-size:clamp(26px,4vw,38px); line-height:1.13; margin:0; letter-spacing:-.035em; } .hero p { max-width:1020px; color:#d9e8f5; margin:11px 0 0; font-size:15px; } .validation-pill { display:inline-flex; margin-top:16px; padding:5px 11px; border-radius:999px; border:1px solid #72e0d7; background:#0f766e44; color:#d8fffb; font-size:12px; font-weight:750; letter-spacing:.04em; text-transform:uppercase; }
.section-nav { position:sticky; top:0; z-index:20; background:#fffefef2; backdrop-filter:blur(12px); border-bottom:1px solid var(--line); padding:0 max(16px,calc((100vw - 1500px)/2)); display:flex; gap:2px; overflow-x:auto; white-space:nowrap; } .section-nav a { display:inline-block; padding:12px 11px; color:#45556a; text-decoration:none; font-size:12px; font-weight:680; border-bottom:3px solid transparent; } .section-nav a:hover,.section-nav a:focus { color:var(--teal); border-bottom-color:var(--teal); }
main { max-width:1500px; margin:0 auto; padding:22px; } section { scroll-margin-top:55px; } .section { margin:0 0 34px; } .section-heading { display:flex; align-items:flex-end; justify-content:space-between; gap:18px; margin:0 0 12px; } h2 { color:var(--navy); font-size:23px; margin:0; letter-spacing:-.02em; } h3 { color:#173054; font-size:16px; margin:0 0 8px; } .section-caption { color:var(--muted); max-width:760px; margin:4px 0 0; }
.notice { background:var(--amber-soft); border:1px solid #f2d6ae; border-left:5px solid var(--amber); border-radius:10px; padding:13px 15px; color:#713b08; margin:0 0 18px; } .notice strong { color:#8a460a; } .safe-note { background:var(--teal-soft); border:1px solid #b7e6df; border-left:5px solid var(--teal); border-radius:10px; padding:13px 15px; color:#0c5450; }
.kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:13px; } .kpi { background:var(--panel); border:1px solid var(--line); border-radius:13px; padding:15px; box-shadow:var(--shadow); min-height:102px; } .kpi .label { display:block; color:var(--muted); font-size:12px; font-weight:690; } .kpi .value { display:block; color:var(--navy); font-size:26px; line-height:1.15; font-weight:780; margin-top:8px; letter-spacing:-.035em; } .kpi .detail { display:block; color:var(--muted); font-size:11px; margin-top:6px; }
.chart-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(310px,1fr)); gap:15px; } .chart { background:var(--panel); border:1px solid var(--line); border-radius:13px; padding:12px; margin:0; box-shadow:0 2px 7px rgba(15,35,64,.035); } .chart img { display:block; width:100%; min-height:220px; max-height:385px; object-fit:contain; background:#fbfdff; border-radius:7px; } .chart figcaption { color:#41536a; font-weight:700; margin:10px 3px 2px; } .chart .chart-description { color:var(--muted); font-size:12px; margin:3px; } .chart-placeholder { min-height:220px; display:grid; place-items:center; text-align:center; color:var(--red); background:var(--red-soft); border:1px dashed #e9a9a4; border-radius:7px; padding:18px; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:13px; padding:16px; box-shadow:var(--shadow); } .control-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; } label { display:grid; gap:5px; color:#3e5067; font-size:12px; font-weight:720; } input,select { border:1px solid #b9c8d7; border-radius:8px; padding:9px; color:#172033; background:#fff; min-width:0; } input[type="number"] { width:100%; } .filter-actions { display:flex; align-items:end; gap:9px; flex-wrap:wrap; } .button { border:1px solid #b9c8d7; border-radius:8px; padding:9px 12px; background:#edf4f8; color:#183653; font-weight:720; } .button:hover { background:#e1eef5; } .button.secondary { background:#fff; }
.status { color:var(--muted); margin:13px 0 0; font-size:13px; } .pagination { display:flex; justify-content:space-between; align-items:center; gap:12px; margin:15px 0; } .pagination .page-readout { color:var(--muted); font-size:13px; } .pagination button:disabled { opacity:.48; cursor:not-allowed; }
.prediction-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(295px,1fr)); gap:14px; } .prediction-card { background:#fff; border:1px solid var(--line); border-radius:13px; overflow:hidden; box-shadow:0 2px 7px rgba(15,35,64,.035); } .prediction-card.error { border-top:4px solid var(--amber); } .prediction-card.correct { border-top:4px solid var(--teal); } .prediction-card .card-body { padding:12px; } .prediction-head { display:flex; gap:7px; align-items:center; flex-wrap:wrap; margin-bottom:10px; } .prediction-head h4 { margin:0 auto 0 0; font-size:13px; color:var(--navy); overflow-wrap:anywhere; } .badge { border-radius:999px; padding:3px 8px; font-size:11px; font-weight:720; background:#e8eef5; color:#38506a; } .badge.error { background:#fff0df; color:#9b4806; } .badge.correct { background:#e4f5f1; color:#09615c; } .badge.high { background:#ffe7e4; color:#a32217; }
.prediction-layout { display:grid; grid-template-columns:112px minmax(0,1fr); gap:12px; align-items:start; } .thumbnail-button { padding:0; border:1px solid #d5e0ea; border-radius:9px; overflow:hidden; background:#eef3f8; aspect-ratio:1 / 1; width:112px; display:grid; place-items:center; } .thumbnail-button img { display:block; width:100%; height:100%; object-fit:contain; } .thumbnail-unavailable { padding:8px; color:var(--red); font-size:11px; text-align:center; } .prediction-facts { display:grid; grid-template-columns:max-content 1fr; column-gap:8px; row-gap:3px; margin:0; font-size:12px; } .prediction-facts dt { color:var(--muted); } .prediction-facts dd { margin:0; color:#26394f; overflow-wrap:anywhere; font-weight:600; }
.probability-bars { margin:12px 0 8px; display:grid; gap:5px; } .probability-row { display:grid; grid-template-columns:105px 1fr 43px; align-items:center; gap:7px; font-size:11px; color:#465a70; } .probability-track { height:8px; overflow:hidden; background:#e8eef4; border-radius:999px; } .probability-fill { height:100%; background:#4f85a4; border-radius:999px; } .probability-row.predicted .probability-fill { background:var(--teal); } .source-path { display:block; color:var(--muted); font-size:11px; overflow-wrap:anywhere; border-top:1px solid #edf1f5; padding-top:9px; margin-top:9px; }
.focus-stack { display:grid; gap:14px; } .focus-panel { background:#fff; border:1px solid var(--line); border-radius:13px; padding:14px; box-shadow:0 2px 7px rgba(15,35,64,.035); } .focus-panel p { color:var(--muted); margin:0 0 10px; font-size:12px; } .mini-gallery { display:grid; grid-template-columns:repeat(auto-fit,minmax(285px,1fr)); gap:11px; } .empty { color:var(--muted); padding:10px 0; }
.table-wrap { overflow:auto; border:1px solid var(--line); border-radius:11px; background:#fff; } table { border-collapse:collapse; width:100%; min-width:700px; font-size:12px; } th,td { padding:9px 10px; text-align:left; border-bottom:1px solid #e5edf4; vertical-align:top; } th { background:#edf3f8; color:#31445b; font-weight:750; position:sticky; top:0; } tr:last-child td { border-bottom:0; } td { color:#40536a; } .method-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; } .method-card { background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px; } .method-card h3 { margin-bottom:6px; } .method-card p { margin:0; color:#4c6177; font-size:13px; } .definition-list { margin:0; padding-left:18px; display:grid; gap:9px; } .definition-list li { color:#455b72; } .definition-list strong { color:#1b3555; } .footer { border-top:1px solid var(--line); padding:21px 0 8px; color:var(--muted); font-size:12px; }
dialog { border:1px solid var(--line); border-radius:14px; padding:0; max-width:min(900px,96vw); width:900px; box-shadow:0 22px 80px rgba(2,20,45,.35); } dialog::backdrop { background:rgba(5,20,40,.72); } .modal-content { padding:16px; background:#fff; } .modal-head { display:flex; justify-content:space-between; gap:12px; align-items:start; } .modal-head h3 { overflow-wrap:anywhere; margin:0; } .modal-image { display:block; width:100%; max-height:62vh; object-fit:contain; background:#eef3f8; border-radius:9px; margin:13px 0; } .modal-facts { display:grid; grid-template-columns:max-content 1fr; gap:4px 10px; margin:0; } .modal-facts dt { color:var(--muted); } .modal-facts dd { margin:0; overflow-wrap:anywhere; }
@media (max-width:720px) { main { padding:14px; } .hero { padding:25px 16px; } .prediction-layout { grid-template-columns:86px minmax(0,1fr); } .thumbnail-button { width:86px; } .probability-row { grid-template-columns:86px 1fr 39px; } .section-heading { align-items:start; flex-direction:column; gap:4px; } .chart-grid { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header class="hero">
  <div class="brand"><span class="brand-mark" aria-hidden="true">N</span><span class="eyebrow">NeuroScope-AI · Model intelligence</span></div>
  <h1>ResNet18 Baseline Intelligence Dashboard</h1>
  <p>Post-training analysis of the frozen approved <strong>Validation</strong> split. The dashboard reuses stored probabilities and training history only. It does not run inference, load checkpoints, or evaluate the Test split.</p>
  <span class="validation-pill">Validation-only research analysis</span>
</header>
<nav class="section-nav" aria-label="Dashboard sections">
  <a href="#overview">Overview</a><a href="#training-dynamics">Training Dynamics</a><a href="#class-performance">Class Performance</a><a href="#failure-explorer">Failure Explorer</a><a href="#prediction-explorer">Prediction Explorer</a><a href="#confidence-uncertainty">Confidence &amp; Uncertainty</a><a href="#calibration">Calibration</a><a href="#selective-prediction">Selective Prediction</a><a href="#roc-pr">ROC &amp; PR</a><a href="#tumor-presence">Tumor Presence Analysis</a><a href="#methodology">Methodology &amp; Limitations</a>
</nav>
<main>
<section id="overview" class="section">
  <div class="section-heading"><div><h2>Performance Overview</h2><p class="section-caption">All KPI values are recomputed from the approved Validation prediction artifact. The validation loss is the probability-derived negative log likelihood and is reconciled with the best-model training summary and history.</p></div></div>
  <div class="notice"><strong>Scope boundary.</strong> These are validation-only baseline results. The original Training and Testing directory names in source paths are provenance labels, not approved split assignments.</div>
  <div id="overviewKpis" class="kpi-grid" aria-live="polite"></div>
  <div class="safe-note" style="margin-top:15px"><strong>Image-review boundary.</strong> MRI thumbnails support model-error review only. No card or chart makes a medically confirmed diagnostic claim.</div>
</section>

<section id="training-dynamics" class="section">
  <div class="section-heading"><div><h2>Training Dynamics</h2><p class="section-caption">Completed epochs, selected best epoch, and early-stopping state are read from the existing baseline artifacts.</p></div></div>
  <div id="trainingKpis" class="kpi-grid" style="margin-bottom:15px"></div>
  <div id="trainingCharts" class="chart-grid" aria-label="Training dynamics charts"></div>
</section>

<section id="class-performance" class="section">
  <div class="section-heading"><div><h2>Class Performance</h2><p class="section-caption">Raw and row-normalized confusion matrices keep actual classes on rows and predictions on columns.</p></div></div>
  <div id="classCharts" class="chart-grid" aria-label="Class performance charts"></div>
  <div id="classMetricsTable" class="table-wrap" style="margin-top:15px" aria-label="Class-wise validation metrics"></div>
</section>

<section id="failure-explorer" class="section">
  <div class="section-heading"><div><h2>Failure Case Explorer</h2><p class="section-caption">Every displayed failure belongs to the approved Validation split. Click a bounded thumbnail for an enlarged review view and complete stored prediction detail.</p></div></div>
  <div class="focus-stack" aria-label="Dedicated validation failure sections">
    <article class="focus-panel"><h3>High-confidence errors</h3><p>Incorrect validation predictions with maximum softmax probability at or above the configured threshold.</p><div id="highConfidenceGallery" class="mini-gallery"></div></article>
    <article class="focus-panel"><h3>Glioma vs Meningioma confusion</h3><p>Bidirectional errors between glioma_tumor and meningioma_tumor.</p><div id="gliomaMeningiomaGallery" class="mini-gallery"></div></article>
    <article class="focus-panel"><h3>Tumor false negatives</h3><p>Derived tumor-present ground truth predicted as no_tumor by the multiclass hard prediction.</p><div id="tumorFnFocusGallery" class="mini-gallery"></div></article>
    <article class="focus-panel"><h3>Tumor false positives</h3><p>Derived no_tumor ground truth predicted as any tumor class by the multiclass hard prediction.</p><div id="tumorFpFocusGallery" class="mini-gallery"></div></article>
  </div>
  <div class="panel" style="margin-top:16px">
    <div class="control-grid" aria-label="Failure explorer filters">
      <label>Actual class<select id="failureActual"><option value="">All actual classes</option></select></label>
      <label>Predicted class<select id="failurePredicted"><option value="">All predicted classes</option></select></label>
      <label>Confusion pair<select id="failurePair"><option value="">All confusion pairs</option></select></label>
      <label>Minimum confidence<input id="failureConfidenceMin" type="number" min="0" max="1" step="0.01" placeholder="0.00"></label>
      <label>Maximum confidence<input id="failureConfidenceMax" type="number" min="0" max="1" step="0.01" placeholder="1.00"></label>
      <label>Minimum entropy<input id="failureEntropyMin" type="number" min="0" step="0.01" placeholder="0.00"></label>
      <label>Maximum entropy<input id="failureEntropyMax" type="number" min="0" step="0.01" placeholder="log(4)"></label>
      <label>Tumor false negatives<select id="failureTumorFn"><option value="">Any</option><option value="true">Only tumor false negatives</option></select></label>
      <label>Tumor false positives<select id="failureTumorFp"><option value="">Any</option><option value="true">Only tumor false positives</option></select></label>
      <label>High-confidence errors<select id="failureHighConfidence"><option value="">Any error confidence</option><option value="true">Configured high-confidence errors</option></select></label>
      <label>Sort<select id="failureSort"><option value="confidenceDesc">Confidence descending</option><option value="confidenceAsc">Confidence ascending</option><option value="entropyDesc">Entropy descending</option><option value="marginAsc">Margin ascending</option></select></label>
    </div>
    <p id="failureStatus" class="status" aria-live="polite"></p>
  </div>
  <div class="pagination"><button id="failurePrevious" class="button secondary" type="button">Previous</button><span id="failurePage" class="page-readout"></span><button id="failureNext" class="button" type="button">Next</button></div>
  <div id="failureCards" class="prediction-grid"></div>
</section>

<section id="prediction-explorer" class="section">
  <div class="section-heading"><div><h2>All-Prediction Explorer</h2><p class="section-caption">Search, filter, and paginate all approved Validation predictions, including correct predictions and low-confidence correct cases.</p></div></div>
  <div id="predictionKpis" class="kpi-grid" style="margin-bottom:15px"></div>
  <div class="panel">
    <div class="control-grid" aria-label="All prediction explorer filters">
      <label>Search<input id="predictionSearch" type="search" placeholder="Path, actual class, predicted class"></label>
      <label>Actual class<select id="predictionActual"><option value="">All actual classes</option></select></label>
      <label>Predicted class<select id="predictionPredicted"><option value="">All predicted classes</option></select></label>
      <label>Correctness<select id="predictionCorrectness"><option value="">All predictions</option><option value="correct">Correct only</option><option value="incorrect">Incorrect only</option><option value="lowConfidenceCorrect">Low-confidence correct</option></select></label>
      <label>Minimum confidence<input id="predictionConfidenceMin" type="number" min="0" max="1" step="0.01" placeholder="0.00"></label>
      <label>Maximum confidence<input id="predictionConfidenceMax" type="number" min="0" max="1" step="0.01" placeholder="1.00"></label>
      <label>Sort<select id="predictionSort"><option value="path">Source path</option><option value="confidenceDesc">Confidence descending</option><option value="confidenceAsc">Confidence ascending</option><option value="entropyDesc">Entropy descending</option><option value="marginAsc">Margin ascending</option></select></label>
    </div>
    <p id="predictionStatus" class="status" aria-live="polite"></p>
  </div>
  <div class="pagination"><button id="predictionPrevious" class="button secondary" type="button">Previous</button><span id="predictionPage" class="page-readout"></span><button id="predictionNext" class="button" type="button">Next</button></div>
  <div id="predictionCards" class="prediction-grid"></div>
</section>

<section id="confidence-uncertainty" class="section">
  <div class="section-heading"><div><h2>Confidence &amp; Uncertainty</h2><p class="section-caption">Confidence is the maximum stored softmax probability. Entropy is a predictive-entropy summary of one output distribution, not a validated decomposition of epistemic or aleatoric uncertainty.</p></div></div>
  <div id="confidenceKpis" class="kpi-grid" style="margin-bottom:15px"></div>
  <div id="confidenceCharts" class="chart-grid" aria-label="Confidence and uncertainty charts"></div>
</section>

<section id="calibration" class="section">
  <div class="section-heading"><div><h2>Calibration</h2><p class="section-caption">Top-label calibration uses 15 equal-width confidence bins. Empty bins remain visible in the statistics table, contribute zero to ECE, and are excluded from MCE.</p></div></div>
  <div class="notice"><strong>Selection-set limitation.</strong> This validation set was also used for checkpoint selection. Calibration assessment is descriptive and may be optimistic until independently evaluated.</div>
  <div id="calibrationKpis" class="kpi-grid" style="margin-bottom:15px"></div>
  <div id="calibrationCharts" class="chart-grid" aria-label="Calibration charts"></div>
  <div id="calibrationTable" class="table-wrap" style="margin-top:15px" aria-label="Top-label calibration bin statistics"></div>
</section>

<section id="selective-prediction" class="section">
  <div class="section-heading"><div><h2>Selective Prediction</h2><p class="section-caption">Curves retain predictions by descending maximum softmax probability. Equal confidence values are retained together at inclusive thresholds.</p></div></div>
  <div class="notice"><strong>Research-only thresholds.</strong> Validation-derived confidence thresholds are not clinically validated operating thresholds.</div>
  <div id="selectiveKpis" class="kpi-grid" style="margin-bottom:15px"></div>
  <div id="selectiveCharts" class="chart-grid" aria-label="Selective prediction charts"></div>
</section>

<section id="roc-pr" class="section">
  <div class="section-heading"><div><h2>ROC &amp; Precision-Recall</h2><p class="section-caption">Multiclass one-vs-rest curves and summary scores use the existing four stored class-probability columns only.</p></div></div>
  <div id="rocPrKpis" class="kpi-grid" style="margin-bottom:15px"></div>
  <div id="rocPrCharts" class="chart-grid" aria-label="ROC and precision-recall charts"></div>
</section>

<section id="tumor-presence" class="section">
  <div class="section-heading"><div><h2>Tumor Presence Analysis</h2><p class="section-caption">This secondary binary analysis collapses existing multiclass labels and hard predictions into no_tumor versus tumor present. It is not a separately trained binary classifier.</p></div></div>
  <div id="tumorKpis" class="kpi-grid" style="margin-bottom:15px"></div>
  <div id="tumorCharts" class="chart-grid" aria-label="Tumor presence charts"></div>
  <div class="focus-stack" style="margin-top:15px">
    <article class="focus-panel"><h3>Derived tumor false negative gallery</h3><p>Actual tumor-present multiclass labels predicted as no_tumor.</p><div id="tumorFnGallery" class="mini-gallery"></div></article>
    <article class="focus-panel"><h3>Derived tumor false positive gallery</h3><p>Actual no_tumor labels predicted as any tumor class.</p><div id="tumorFpGallery" class="mini-gallery"></div></article>
  </div>
</section>

<section id="methodology" class="section">
  <div class="section-heading"><div><h2>Methodology &amp; Limitations</h2><p class="section-caption">Definitions, immutable-input controls, and scope limits are included so the dashboard can be reviewed without a network connection or external application server.</p></div></div>
  <div class="method-grid">
    <article class="method-card"><h3>Artifact verification</h3><p id="provenanceSummary"></p></article>
    <article class="method-card"><h3>Validation scope</h3><p>Every displayed metric and gallery record is derived from complete, unique coverage of the 411 approved Validation samples. The Test split is never evaluated.</p></article>
    <article class="method-card"><h3>Offline asset handling</h3><p>Visible charts and MRI thumbnails are bounded Data URIs in this HTML file. The page has no CDN dependency and does not request relative image assets from a JupyterLab blob preview.</p></article>
  </div>
  <div class="panel" style="margin-top:15px"><h3>Metric definitions</h3><ul id="definitionList" class="definition-list"></ul></div>
  <div class="panel" style="margin-top:15px"><h3>Limitations</h3><ul id="limitationList" class="definition-list"></ul></div>
</section>

<footer class="footer">NeuroScope-AI · ResNet18 Baseline Intelligence · Validation-only post-training analysis · No model retraining, checkpoint inference, Test evaluation, manifest modification, or source-image modification.</footer>
</main>
<dialog id="imageDialog" aria-labelledby="dialogTitle"><div class="modal-content"><div class="modal-head"><h3 id="dialogTitle"></h3><button id="dialogClose" class="button secondary" type="button">Close</button></div><img id="dialogImage" class="modal-image" alt="Enlarged bounded MRI thumbnail"><dl id="dialogFacts" class="modal-facts"></dl><div id="dialogProbabilities" class="probability-bars"></div></div></dialog>
<script id="baseline-intelligence-data" type="application/json">__PAYLOAD__</script>
<script>
(() => {
  'use strict';
  const data = JSON.parse(document.getElementById('baseline-intelligence-data').textContent);
  const state = { failurePage: 0, predictionPage: 0 };
  const $ = (id) => document.getElementById(id);
  const pageSize = Number(data.configuration.pageSize) || 24;
  const text = (value, fallback = 'Unavailable') => value === null || value === undefined || value === '' ? fallback : String(value);
  const classLabel = (value) => text(value).replaceAll('_', ' ');
  const pct = (value, digits = 1) => value === null || value === undefined ? 'Unavailable' : `${(Number(value) * 100).toFixed(digits)}%`;
  const decimal = (value, digits = 4) => value === null || value === undefined ? 'Unavailable' : Number(value).toFixed(digits);
  const option = (select, value, label) => { const node = document.createElement('option'); node.value = value; node.textContent = label; select.append(node); };
  const card = (label, value, detail = '') => { const node = document.createElement('article'); node.className = 'kpi'; const labelNode = document.createElement('span'); labelNode.className = 'label'; labelNode.textContent = label; const valueNode = document.createElement('span'); valueNode.className = 'value'; valueNode.textContent = value; node.append(labelNode, valueNode); if (detail) { const detailNode = document.createElement('span'); detailNode.className = 'detail'; detailNode.textContent = detail; node.append(detailNode); } return node; };
  const addCards = (containerId, entries) => { const container = $(containerId); container.replaceChildren(...entries.map(entry => card(...entry))); };
  const probabilityField = (index) => `probability_${index}_${data.classes[index]}`;
  const recordProbability = (record, index) => Number(record[probabilityField(index)]);
  const numberValue = (id) => { const raw = $(id).value.trim(); if (raw === '') return null; const parsed = Number(raw); return Number.isFinite(parsed) ? parsed : null; };
  const isGliomaMeningioma = (record) => { const pair = new Set([record.true_class_name, record.predicted_class_name]); return pair.size === 2 && pair.has('glioma_tumor') && pair.has('meningioma_tumor'); };

  function createFigure(spec) {
    const figure = document.createElement('figure'); figure.className = 'chart'; const asset = data.embeddedFigures[spec.reference];
    if (asset && asset.status === 'embedded') { const image = document.createElement('img'); image.src = asset.data_uri; image.alt = spec.title; image.decoding = 'async'; figure.append(image); }
    else { const placeholder = document.createElement('div'); placeholder.className = 'chart-placeholder'; placeholder.setAttribute('role', 'img'); placeholder.textContent = `Embedded chart unavailable: ${asset && asset.reason ? asset.reason : 'not embedded'}`; figure.append(placeholder); }
    const caption = document.createElement('figcaption'); caption.textContent = spec.title; const description = document.createElement('p'); description.className = 'chart-description'; description.textContent = spec.description; figure.append(caption, description); return figure;
  }
  function renderCharts(containerId, keys) { const catalog = new Map(data.figureCatalog.map(item => [item.key, item])); const container = $(containerId); container.replaceChildren(...keys.map(key => createFigure(catalog.get(key)))); }

  function createProbabilityBars(record) {
    const root = document.createElement('div'); root.className = 'probability-bars';
    data.classes.forEach((name, index) => { const row = document.createElement('div'); row.className = `probability-row ${record.predicted_class_index === index ? 'predicted' : ''}`; const label = document.createElement('span'); label.textContent = classLabel(name); const track = document.createElement('div'); track.className = 'probability-track'; const fill = document.createElement('div'); fill.className = 'probability-fill'; fill.style.width = `${Math.max(0, Math.min(1, recordProbability(record, index))) * 100}%`; fill.setAttribute('aria-label', `${classLabel(name)} probability ${pct(recordProbability(record, index), 2)}`); track.append(fill); const value = document.createElement('span'); value.textContent = pct(recordProbability(record, index), 2); row.append(label, track, value); root.append(row); });
    return root;
  }
  function appendFacts(list, values) { values.forEach(([label, value]) => { const dt = document.createElement('dt'); dt.textContent = label; const dd = document.createElement('dd'); dd.textContent = text(value); list.append(dt, dd); }); }
  function openDetail(record) { const modal = $('imageDialog'); const image = $('dialogImage'); const asset = data.embeddedImages[record.canonical_source_path]; $('dialogTitle').textContent = `${classLabel(record.true_class_name)} → ${classLabel(record.predicted_class_name)}`; image.src = asset && asset.status === 'embedded' ? asset.data_uri : ''; const facts = $('dialogFacts'); facts.replaceChildren(); appendFacts(facts, [['Actual class', classLabel(record.true_class_name)], ['Predicted class', classLabel(record.predicted_class_name)], ['Correct', record.is_correct ? 'Yes' : 'No'], ['Confidence', pct(record.max_softmax_probability, 2)], ['Predictive entropy', `${decimal(record.prediction_entropy_nats, 4)} nats`], ['Top-2 margin', decimal(record.top_2_probability_margin, 4)], ['Source image path', record.canonical_source_path]]); const probabilities = $('dialogProbabilities'); probabilities.replaceChildren(createProbabilityBars(record)); if (typeof modal.showModal === 'function') modal.showModal(); else modal.setAttribute('open', ''); }
  $('dialogClose').addEventListener('click', () => { const modal = $('imageDialog'); if (typeof modal.close === 'function') modal.close(); else modal.removeAttribute('open'); });

  function predictionCard(record) {
    const article = document.createElement('article'); article.className = `prediction-card ${record.is_correct ? 'correct' : 'error'}`;
    const body = document.createElement('div'); body.className = 'card-body'; const head = document.createElement('div'); head.className = 'prediction-head'; const title = document.createElement('h4'); title.textContent = record.is_correct ? 'Correct validation prediction' : 'Validation misclassification'; head.append(title);
    const correctness = document.createElement('span'); correctness.className = `badge ${record.is_correct ? 'correct' : 'error'}`; correctness.textContent = record.is_correct ? 'Correct' : 'Incorrect'; head.append(correctness);
    if (record.is_high_confidence_error) { const high = document.createElement('span'); high.className = 'badge high'; high.textContent = 'High-confidence error'; head.append(high); }
    if (record.is_low_confidence_correct) { const low = document.createElement('span'); low.className = 'badge'; low.textContent = 'Low-confidence correct'; head.append(low); }
    body.append(head); const layout = document.createElement('div'); layout.className = 'prediction-layout'; const imageButton = document.createElement('button'); imageButton.type = 'button'; imageButton.className = 'thumbnail-button'; imageButton.setAttribute('aria-label', `Open prediction detail for ${record.canonical_source_path}`); const asset = data.embeddedImages[record.canonical_source_path];
    if (asset && asset.status === 'embedded') { const image = document.createElement('img'); image.src = asset.data_uri; image.loading = 'lazy'; image.decoding = 'async'; image.alt = `Bounded MRI thumbnail: ${record.canonical_source_path}`; imageButton.append(image); } else { const unavailable = document.createElement('span'); unavailable.className = 'thumbnail-unavailable'; unavailable.textContent = 'Embedded thumbnail unavailable'; imageButton.append(unavailable); }
    imageButton.addEventListener('click', () => openDetail(record)); layout.append(imageButton); const facts = document.createElement('dl'); facts.className = 'prediction-facts'; appendFacts(facts, [['Actual', classLabel(record.true_class_name)], ['Predicted', classLabel(record.predicted_class_name)], ['Confidence', pct(record.max_softmax_probability, 2)], ['Entropy', `${decimal(record.prediction_entropy_nats, 3)} nats`], ['Top-2 margin', decimal(record.top_2_probability_margin, 3)]]); layout.append(facts); body.append(layout, createProbabilityBars(record)); const source = document.createElement('span'); source.className = 'source-path'; source.textContent = `Source: ${record.canonical_source_path}`; body.append(source); article.append(body); return article;
  }
  function renderMiniGallery(containerId, records) { const container = $(containerId); if (!records.length) { const empty = document.createElement('p'); empty.className = 'empty'; empty.textContent = 'No approved Validation predictions match this category.'; container.replaceChildren(empty); return; } container.replaceChildren(...records.map(predictionCard)); }

  function appendTable(containerId, columns, rows) { const table = document.createElement('table'); const head = document.createElement('thead'); const headerRow = document.createElement('tr'); columns.forEach(column => { const header = document.createElement('th'); header.scope = 'col'; header.textContent = column.label; headerRow.append(header); }); head.append(headerRow); const body = document.createElement('tbody'); rows.forEach(row => { const tr = document.createElement('tr'); columns.forEach(column => { const cell = document.createElement('td'); cell.textContent = column.format ? column.format(row[column.key], row) : text(row[column.key], '—'); tr.append(cell); }); body.append(tr); }); table.append(head, body); $(containerId).replaceChildren(table); }

  function populateFilters() {
    ['failureActual','failurePredicted','predictionActual','predictionPredicted'].forEach(id => data.classes.forEach(name => option($(id), name, classLabel(name))));
    const pairs = [...new Set(data.predictions.filter(record => !record.is_correct).map(record => record.confusion_pair))].sort((left, right) => left.localeCompare(right)); pairs.forEach(pair => option($('failurePair'), pair, pair.replaceAll('_', ' ')));
  }
  function failureRows() {
    const actual = $('failureActual').value; const predicted = $('failurePredicted').value; const pair = $('failurePair').value; const minConfidence = numberValue('failureConfidenceMin'); const maxConfidence = numberValue('failureConfidenceMax'); const minEntropy = numberValue('failureEntropyMin'); const maxEntropy = numberValue('failureEntropyMax'); const onlyFn = $('failureTumorFn').value === 'true'; const onlyFp = $('failureTumorFp').value === 'true'; const highOnly = $('failureHighConfidence').value === 'true';
    const rows = data.predictions.filter(record => { const binaryMatch = (!onlyFn && !onlyFp) || (onlyFn && record.tumor_false_negative) || (onlyFp && record.tumor_false_positive); return !record.is_correct && (!actual || record.true_class_name === actual) && (!predicted || record.predicted_class_name === predicted) && (!pair || record.confusion_pair === pair) && (minConfidence === null || Number(record.max_softmax_probability) >= minConfidence) && (maxConfidence === null || Number(record.max_softmax_probability) <= maxConfidence) && (minEntropy === null || Number(record.prediction_entropy_nats) >= minEntropy) && (maxEntropy === null || Number(record.prediction_entropy_nats) <= maxEntropy) && binaryMatch && (!highOnly || record.is_high_confidence_error); });
    const sort = $('failureSort').value; rows.sort((left, right) => { if (sort === 'confidenceAsc') return Number(left.max_softmax_probability) - Number(right.max_softmax_probability) || left.canonical_source_path.localeCompare(right.canonical_source_path); if (sort === 'entropyDesc') return Number(right.prediction_entropy_nats) - Number(left.prediction_entropy_nats) || left.canonical_source_path.localeCompare(right.canonical_source_path); if (sort === 'marginAsc') return Number(left.top_2_probability_margin) - Number(right.top_2_probability_margin) || left.canonical_source_path.localeCompare(right.canonical_source_path); return Number(right.max_softmax_probability) - Number(left.max_softmax_probability) || left.canonical_source_path.localeCompare(right.canonical_source_path); }); return rows;
  }
  function predictionRows() {
    const query = $('predictionSearch').value.trim().toLocaleLowerCase(); const actual = $('predictionActual').value; const predicted = $('predictionPredicted').value; const correctness = $('predictionCorrectness').value; const minConfidence = numberValue('predictionConfidenceMin'); const maxConfidence = numberValue('predictionConfidenceMax'); const rows = data.predictions.filter(record => { const searchable = [record.canonical_source_path,record.true_class_name,record.predicted_class_name,record.confusion_pair].join(' ').toLocaleLowerCase(); const correctnessMatch = !correctness || (correctness === 'correct' && record.is_correct) || (correctness === 'incorrect' && !record.is_correct) || (correctness === 'lowConfidenceCorrect' && record.is_low_confidence_correct); return (!query || searchable.includes(query)) && (!actual || record.true_class_name === actual) && (!predicted || record.predicted_class_name === predicted) && correctnessMatch && (minConfidence === null || Number(record.max_softmax_probability) >= minConfidence) && (maxConfidence === null || Number(record.max_softmax_probability) <= maxConfidence); });
    const sort = $('predictionSort').value; rows.sort((left, right) => { if (sort === 'confidenceDesc') return Number(right.max_softmax_probability) - Number(left.max_softmax_probability) || left.canonical_source_path.localeCompare(right.canonical_source_path); if (sort === 'confidenceAsc') return Number(left.max_softmax_probability) - Number(right.max_softmax_probability) || left.canonical_source_path.localeCompare(right.canonical_source_path); if (sort === 'entropyDesc') return Number(right.prediction_entropy_nats) - Number(left.prediction_entropy_nats) || left.canonical_source_path.localeCompare(right.canonical_source_path); if (sort === 'marginAsc') return Number(left.top_2_probability_margin) - Number(right.top_2_probability_margin) || left.canonical_source_path.localeCompare(right.canonical_source_path); return left.canonical_source_path.localeCompare(right.canonical_source_path); }); return rows;
  }
  function renderPaged(kind, rows) { const pageKey = kind === 'failure' ? 'failurePage' : 'predictionPage'; const cardId = kind === 'failure' ? 'failureCards' : 'predictionCards'; const statusId = kind === 'failure' ? 'failureStatus' : 'predictionStatus'; const previousId = kind === 'failure' ? 'failurePrevious' : 'predictionPrevious'; const nextId = kind === 'failure' ? 'failureNext' : 'predictionNext'; const count = Math.max(1, Math.ceil(rows.length / pageSize)); state[pageKey] = Math.max(0, Math.min(state[pageKey], count - 1)); const start = state[pageKey] * pageSize; const visible = rows.slice(start, start + pageSize); $(cardId).replaceChildren(...visible.map(predictionCard)); $(kind === 'failure' ? 'failurePage' : 'predictionPage').textContent = `Page ${state[pageKey] + 1} of ${count} · showing ${visible.length} of ${rows.length}`; $(previousId).disabled = state[pageKey] === 0; $(nextId).disabled = state[pageKey] >= count - 1; $(statusId).textContent = kind === 'failure' ? `${rows.length} misclassified approved Validation image(s) match the active filters.` : `${rows.length} approved Validation prediction(s) match the active filters.`; }
  function renderFailure() { renderPaged('failure', failureRows()); }
  function renderPredictions() { renderPaged('prediction', predictionRows()); }

  function renderStaticContent() {
    const metrics = data.analysis.classification; const confidence = data.analysis.confidence; const calibration = data.analysis.calibration; const tumor = data.analysis.tumor;
    addCards('overviewKpis', [['Validation Accuracy', pct(metrics.accuracy, 2), 'Recomputed from stored predictions'], ['Validation Macro F1', pct(metrics.macro_f1, 2), 'Fixed four-class macro average'], ['Balanced Accuracy', pct(metrics.balanced_accuracy, 2), 'Mean class recall'], ['Best Epoch', String(data.trainingDynamics.bestEpoch), 'Validation macro-F1 selection'], ['Validation Loss', decimal(data.analysis.validationLoss, 4), 'Recomputed NLL; reconciled with run history'], ['Correct Predictions', String(metrics.correct_predictions), 'Approved Validation samples'], ['Incorrect Predictions', String(metrics.incorrect_predictions), 'Approved Validation samples'], ['Validation Sample Count', String(metrics.sample_count), 'Complete approved coverage']]);
    addCards('trainingKpis', [['Epochs Completed', String(data.trainingDynamics.epochsCompleted), `Requested ${data.trainingDynamics.epochsRequested}`], ['Best Epoch', String(data.trainingDynamics.bestEpoch), `Best validation macro F1 ${pct(data.trainingDynamics.earlyStopping.best_validation_macro_f1, 2)}`], ['Early Stopping', data.trainingDynamics.earlyStopping.stopped_early ? 'Triggered' : 'Not triggered', `Patience ${data.trainingDynamics.earlyStopping.patience} epoch(s)`]]);
    addCards('predictionKpis', [['All Validation Predictions', String(metrics.sample_count), 'Correct and incorrect'], ['Low-confidence Correct', String(confidence.lowConfidenceCorrectCount), `Confidence ≤ ${pct(data.configuration.lowConfidenceCorrectThreshold, 0)}`], ['Misclassifications', String(metrics.incorrect_predictions), 'Available in Failure Explorer']]);
    addCards('confidenceKpis', [['High-confidence Error Threshold', pct(confidence.highConfidenceThreshold, 0), 'Maximum softmax probability'], ['High-confidence Errors', String(confidence.highConfidenceErrorCount), 'Incorrect predictions at or above threshold'], ['Share of All Errors', pct(confidence.highConfidenceErrorRateAmongAllErrors, 1), 'High-confidence errors / all errors'], ['Low-confidence Correct', String(confidence.lowConfidenceCorrectCount), `Confidence ≤ ${pct(data.configuration.lowConfidenceCorrectThreshold, 0)}`]]);
    addCards('calibrationKpis', [['Top-label ECE', decimal(calibration.topLabelEce, 4), `${calibration.binCount} equal-width bins`], ['Maximum Calibration Error', decimal(calibration.maximumCalibrationError, 4), 'Non-empty bins only'], ['Multiclass Brier Score', decimal(calibration.multiclassBrierScore, 4), 'Lower is better'], ['Negative Log Likelihood', decimal(calibration.negativeLogLikelihood, 4), 'Natural logarithms']]);
    const selectiveRows = data.analysis.selective.rows; const lastSelective = selectiveRows[selectiveRows.length - 1]; addCards('selectiveKpis', [['AURC', decimal(data.analysis.selective.aurc, 5), 'Trapezoidal risk-coverage area'], ['Threshold Rows', String(selectiveRows.length), 'Distinct tied-confidence groups'], ['Full Coverage Retained', String(lastSelective.retained_sample_count), `Rejected ${lastSelective.rejected_sample_count}`], ['Full Coverage Error Rate', pct(lastSelective.retained_error_rate, 2), 'Matches validation error rate']]);
    addCards('rocPrKpis', [['Macro ROC-AUC', decimal(data.analysis.rocPr.macroRocAuc, 4), 'Unweighted one-vs-rest mean'], ['Macro Average Precision', decimal(data.analysis.rocPr.macroAveragePrecision, 4), 'Unweighted one-vs-rest mean']]);
    addCards('tumorKpis', [['True Positives', String(tumor.true_positive), 'Derived tumor-present → tumor-present'], ['True Negatives', String(tumor.true_negative), 'Derived no_tumor → no_tumor'], ['Tumor False Negatives', String(tumor.false_negative), 'Actual tumor → no_tumor'], ['Tumor False Positives', String(tumor.false_positive), 'Actual no_tumor → tumor'], ['Sensitivity', pct(tumor.sensitivity, 2), 'Derived tumor-present recall'], ['Specificity', pct(tumor.specificity, 2), 'Derived no-tumor recall'], ['Binary Precision', pct(tumor.precision, 2), 'Derived tumor-present precision'], ['Negative Predictive Value', pct(tumor.negative_predictive_value, 2), 'Derived no-tumor predictive value'], ['Binary F1', pct(tumor.binary_f1, 2), 'Derived multiclass hard labels'], ['Binary Accuracy', pct(tumor.binary_accuracy, 2), 'Derived multiclass hard labels']]);

    renderCharts('trainingCharts', ['training_loss','training_accuracy','training_macro_f1','generalization_gap']); renderCharts('classCharts', ['class_support','class_metrics','confusion_raw','confusion_normalized']); renderCharts('confidenceCharts', ['confidence_distribution','confidence_boxplot','entropy_distribution','margin_distribution','confidence_entropy','confidence_margin','high_confidence_errors']); renderCharts('calibrationCharts', ['reliability','calibration_histogram','classwise_reliability']); renderCharts('selectiveCharts', ['risk_coverage','accuracy_coverage','threshold_retained','threshold_error_rate']); renderCharts('rocPrCharts', ['roc','precision_recall']); renderCharts('tumorCharts', ['tumor_confusion']);

    appendTable('classMetricsTable', [{key:'class_name',label:'Class',format:value=>classLabel(value)},{key:'support',label:'Support'},{key:'predicted_count',label:'Predicted count'},{key:'precision',label:'Precision',format:value=>pct(value,2)},{key:'recall',label:'Recall',format:value=>pct(value,2)},{key:'f1',label:'F1',format:value=>pct(value,2)},{key:'roc_auc',label:'ROC-AUC',format:value=>decimal(value,4)},{key:'average_precision',label:'Average precision',format:value=>decimal(value,4)}], data.analysis.classMetrics);
    appendTable('calibrationTable', [{key:'bin_interval',label:'Confidence bin'},{key:'sample_count',label:'Samples'},{key:'mean_confidence',label:'Mean confidence',format:value=>value === null ? '—' : decimal(value,4)},{key:'accuracy_or_positive_rate',label:'Observed accuracy',format:value=>value === null ? '—' : decimal(value,4)},{key:'absolute_gap',label:'Absolute gap',format:value=>value === null ? '—' : decimal(value,4)},{key:'ece_contribution',label:'ECE contribution',format:value=>decimal(value,6)}], calibration.topLabelBins);
    const provenance = data.configuration; $('provenanceSummary').textContent = `The approved manifest hash was verified against its approval record. ${provenance.approvedValidationCount} approved Validation samples received complete unique prediction coverage. Frozen assignment fingerprint: ${provenance.finalAssignmentFingerprint}. Training run: ${provenance.trainingRun}.`;
    const definitions = $('definitionList'); definitions.replaceChildren(); Object.entries(data.metricDefinitions).forEach(([name, definition]) => { const item = document.createElement('li'); const strong = document.createElement('strong'); strong.textContent = `${name.replaceAll('_', ' ')}: `; item.append(strong, document.createTextNode(definition)); definitions.append(item); }); const limitations = $('limitationList'); limitations.replaceChildren(); data.limitations.forEach(value => { const item = document.createElement('li'); item.textContent = value; limitations.append(item); });
  }

  function bindEvents() {
    ['failureActual','failurePredicted','failurePair','failureConfidenceMin','failureConfidenceMax','failureEntropyMin','failureEntropyMax','failureTumorFn','failureTumorFp','failureHighConfidence','failureSort'].forEach(id => $(id).addEventListener(id.includes('Min') || id.includes('Max') ? 'input' : 'change', () => { state.failurePage = 0; renderFailure(); }));
    ['predictionSearch','predictionActual','predictionPredicted','predictionCorrectness','predictionConfidenceMin','predictionConfidenceMax','predictionSort'].forEach(id => $(id).addEventListener(id === 'predictionSearch' || id.includes('Min') || id.includes('Max') ? 'input' : 'change', () => { state.predictionPage = 0; renderPredictions(); }));
    $('failurePrevious').addEventListener('click', () => { state.failurePage -= 1; renderFailure(); }); $('failureNext').addEventListener('click', () => { state.failurePage += 1; renderFailure(); }); $('predictionPrevious').addEventListener('click', () => { state.predictionPage -= 1; renderPredictions(); }); $('predictionNext').addEventListener('click', () => { state.predictionPage += 1; renderPredictions(); });
  }

  populateFilters(); renderStaticContent(); renderMiniGallery('highConfidenceGallery', data.predictions.filter(record => record.is_high_confidence_error)); renderMiniGallery('gliomaMeningiomaGallery', data.predictions.filter(record => !record.is_correct && isGliomaMeningioma(record))); const tumorFn = data.predictions.filter(record => record.tumor_false_negative); const tumorFp = data.predictions.filter(record => record.tumor_false_positive); renderMiniGallery('tumorFnFocusGallery', tumorFn); renderMiniGallery('tumorFpFocusGallery', tumorFp); renderMiniGallery('tumorFnGallery', tumorFn); renderMiniGallery('tumorFpGallery', tumorFp); bindEvents(); renderFailure(); renderPredictions();
})();
</script>
</body>
</html>
"""
    return template.replace("__PAYLOAD__", embedded_json)


def verify_inputs_unchanged(inputs: ValidatedInputs) -> JsonDict:
    """Fail closed if read-only report inputs change while figures or embeds are built."""
    current = input_fingerprints(inputs.training_dir, inputs.approved_manifest)
    if current != inputs.input_fingerprints:
        raise BaselineIntelligenceError(
            "Training or approval artifacts changed while intelligence output was being generated."
        )
    current_sources = validation_source_snapshot(
        inputs.data_root,
        inputs.prediction_records,
        inputs.approved_manifest.validation_samples,
        maximum_pixels=inputs.max_image_pixels,
    )
    if current_sources != inputs.validation_source_snapshot:
        raise BaselineIntelligenceError(
            "Approved Validation source images changed while intelligence output was being generated."
        )
    return current_sources


def fsync_directory_if_supported(directory: Path) -> None:
    """Request durable directory-entry publication where the filesystem supports it."""
    descriptor: int | None = None
    try:
        descriptor = os.open(directory, os.O_RDONLY)
        os.fsync(descriptor)
    except OSError as exception:
        if exception.errno not in {errno.EINVAL, errno.ENOTSUP}:
            raise
    finally:
        if descriptor is not None:
            os.close(descriptor)


def write_create_only_text(path: Path, text: str) -> None:
    """Create a marker file atomically without following or replacing a leaf path."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", closefd=True) as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
    except Exception:
        # fdopen closes the descriptor when it is successfully constructed.
        raise


def copy_file_create_only(source: Path, target: Path) -> None:
    """Copy a staged regular file into a brand-new leaf without overwrite-capable rename."""
    if source.is_symlink() or not source.is_file():
        raise BaselineIntelligenceError(f"Staged output is not a regular file: {source}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(target, flags, 0o644)
    except FileExistsError as exception:
        raise BaselineIntelligenceError(
            f"Output child appeared during publication; refusing to overwrite it: {target}"
        ) from exception
    try:
        with source.open("rb") as input_stream, os.fdopen(descriptor, "wb", closefd=True) as output_stream:
            while chunk := input_stream.read(1024 * 1024):
                output_stream.write(chunk)
            output_stream.flush()
            os.fsync(output_stream.fileno())
    except Exception:
        # The partial destination remains inside the incomplete bundle marker rather
        # than being silently removed or replaced by a retry.
        raise


def copy_directory_create_only(source: Path, target: Path) -> None:
    """Recursively publish a staged directory using exclusive creation for every path."""
    if source.is_symlink() or not source.is_dir():
        raise BaselineIntelligenceError(f"Staged output is not a regular directory: {source}")
    try:
        target.mkdir()
    except FileExistsError as exception:
        raise BaselineIntelligenceError(
            f"Output directory child appeared during publication; refusing to overwrite it: {target}"
        ) from exception
    for child in sorted(source.iterdir(), key=lambda path: path.name):
        destination = target / child.name
        if child.is_dir():
            copy_directory_create_only(child, destination)
        else:
            copy_file_create_only(child, destination)
    fsync_directory_if_supported(target)


def publish_staged_bundle(staging: Path, output_dir: Path) -> None:
    """Publish a complete new dashboard directory with strict create-only semantics.

    Every destination file is created with O_EXCL rather than ``rename``. A competing
    writer therefore causes a visible incomplete bundle instead of any overwrite.
    """
    if output_dir.exists():
        raise BaselineIntelligenceError(f"Refusing to overwrite existing intelligence output: {output_dir}")
    try:
        output_dir.mkdir()
    except FileExistsError as exception:
        raise BaselineIntelligenceError(
            f"Intelligence output appeared during staging; refusing to overwrite it: {output_dir}"
        ) from exception
    marker = output_dir / ".incomplete_baseline_intelligence_bundle"
    try:
        write_create_only_text(marker, "baseline intelligence publication incomplete\n")
        for child in sorted(staging.iterdir(), key=lambda path: path.name):
            target = output_dir / child.name
            if child.is_dir():
                copy_directory_create_only(child, target)
            else:
                copy_file_create_only(child, target)
        marker.unlink()
        fsync_directory_if_supported(output_dir)
    except Exception:
        # Preserve the marker and partial directory so no later run can silently replace it.
        raise


def write_dashboard_bundle(
    inputs: ValidatedInputs,
    analysis: Mapping[str, Any],
    args: argparse.Namespace,
) -> Path:
    """Stage all required Phase 08 outputs, recheck inputs, then publish create-only."""
    output_dir = inputs.output_dir
    if output_dir.exists():
        raise BaselineIntelligenceError(f"Refusing to overwrite existing intelligence output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".baseline_intelligence_", dir=output_dir.parent))
    try:
        figures_dir = staging / FIGURES_DIRECTORY_NAME
        create_all_figures(figures_dir, inputs, analysis)
        assets = required_asset_embedding(
            inputs.data_root,
            figures_dir,
            inputs.prediction_records,
            embedding_options_from_args(args),
        )
        html_page = render_dashboard_html(inputs, analysis, assets, args)
        write_csv(staging / "prediction_analysis.csv", PREDICTION_ANALYSIS_FIELDS, prediction_analysis_rows(inputs.prediction_records))
        errors = [record for record in inputs.prediction_records if not bool(record["is_correct"])]
        write_csv(staging / "misclassification_analysis.csv", ERROR_ANALYSIS_FIELDS, error_analysis_rows(errors))
        write_csv(
            staging / "high_confidence_errors.csv",
            ERROR_ANALYSIS_FIELDS,
            error_analysis_rows([record for record in errors if bool(record["is_high_confidence_error"])]),
        )
        write_csv(
            staging / "tumor_false_negatives.csv",
            ERROR_ANALYSIS_FIELDS,
            error_analysis_rows([record for record in errors if bool(record["tumor_false_negative"])]),
        )
        write_csv(
            staging / "tumor_false_positives.csv",
            ERROR_ANALYSIS_FIELDS,
            error_analysis_rows([record for record in errors if bool(record["tumor_false_positive"])]),
        )
        write_csv(staging / "calibration_bins.csv", CALIBRATION_FIELDS, calibration_csv_rows(analysis["calibration"]))
        write_csv(staging / "selective_prediction_curve.csv", SELECTIVE_CURVE_FIELDS, analysis["selective"]["rows"])
        write_csv(staging / "class_metrics.csv", CLASS_METRIC_FIELDS, analysis["class_metrics"])
        write_csv(staging / "roc_pr_metrics.csv", ROC_PR_FIELDS, roc_pr_csv_rows(analysis["roc_pr"]))
        write_text(staging / DASHBOARD_FILENAME, html_page)
        source_snapshot_after = verify_inputs_unchanged(inputs)
        summary = build_summary(
            inputs,
            analysis,
            assets,
            (staging / DASHBOARD_FILENAME).stat().st_size,
            source_snapshot_after,
            args,
        )
        write_json(staging / SUMMARY_FILENAME, summary)
        expected = {
            DASHBOARD_FILENAME,
            SUMMARY_FILENAME,
            "prediction_analysis.csv",
            "misclassification_analysis.csv",
            "high_confidence_errors.csv",
            "tumor_false_negatives.csv",
            "tumor_false_positives.csv",
            "calibration_bins.csv",
            "selective_prediction_curve.csv",
            "class_metrics.csv",
            "roc_pr_metrics.csv",
            FIGURES_DIRECTORY_NAME,
        }
        actual = {path.name for path in staging.iterdir()}
        if actual != expected:
            raise BaselineIntelligenceError(
                f"Staged output set is incomplete or unexpected: expected {sorted(expected)}, found {sorted(actual)}."
            )
        publish_staged_bundle(staging, output_dir)
        shutil.rmtree(staging, ignore_errors=True)
        return output_dir
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def generate_dashboard(args: argparse.Namespace) -> Path:
    """Execute the read-only Phase 08 dashboard workflow after validation succeeds."""
    validate_arguments(args)
    paths = resolve_main_paths(args)
    inputs = validate_inputs(args, paths)
    analysis = build_analysis(inputs, args)
    return write_dashboard_bundle(inputs, analysis, args)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Phase 08 report settings without opening artifacts or model checkpoints."""
    parser = argparse.ArgumentParser(
        description=(
            "Create a self-contained validation-only ResNet18 baseline intelligence dashboard "
            "from existing approved artifacts. No inference or Test evaluation is performed."
        )
    )
    parser.add_argument("--training-dir", type=Path, default=DEFAULT_TRAINING_DIR)
    parser.add_argument("--approval-dir", type=Path, default=DEFAULT_APPROVAL_DIR)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--high-confidence-threshold", type=float, default=DEFAULT_HIGH_CONFIDENCE_THRESHOLD)
    parser.add_argument(
        "--low-confidence-correct-threshold",
        type=float,
        default=DEFAULT_LOW_CONFIDENCE_CORRECT_THRESHOLD,
    )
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
    """Use concise terminal-only logs, leaving all report provenance in output files."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    """Run exactly one create-only Phase 08 dashboard action in SageMaker."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        final_dataset.ensure_sagemaker_runtime()
        output_dir = generate_dashboard(args)
    except (
        BaselineIntelligenceError,
        final_dataset.FinalDatasetError,
        asset_embedding.AssetEmbeddingError,
        OSError,
        ValueError,
        RuntimeError,
        csv.Error,
        json.JSONDecodeError,
    ) as exception:
        LOGGER.error("Baseline intelligence dashboard was not generated: %s", exception)
        return 2
    LOGGER.info("Baseline intelligence dashboard created: %s", output_dir)
    LOGGER.info("Validation-only analysis complete. No model inference or Test evaluation was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
