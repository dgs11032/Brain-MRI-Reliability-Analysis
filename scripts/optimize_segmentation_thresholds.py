#!/usr/bin/env python3
"""Run Phase 11.8 Validation-only segmentation threshold optimization.

This stage evaluates the existing formal S03 and S06 best checkpoints without
training, changing manifests, or touching their source artifacts. Validation
probability maps are generated once per model and reused for the complete
threshold sweep, candidate analysis, paired bootstrap, and MRI galleries.

The implementation intentionally requires the formal Phase 11.7 comparison
bundle as the baseline-equivalence reference. A mismatch at threshold 0.50 is
an integrity failure and prevents publication of the Phase 11.8 bundle.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import logging
import math
import os
import shutil
import tempfile
import warnings
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch import Tensor, nn
from torch.utils.data import DataLoader

import final_strategy_b_dataset as final_dataset
import generate_segmentation_eda as segmentation_eda
import train_segmentation_experiment as experiment
import train_segmentation_unet_baseline as baseline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
SEGMENTATION_DIR = REPORTS_DIR / "segmentation"
TRAINING_DIR = SEGMENTATION_DIR / "training"
DEFAULT_MANIFEST_DIR = SEGMENTATION_DIR / "final_manifest_v1"
DEFAULT_PAIRS_DIR = PROJECT_ROOT / "data" / "processed" / "segmentation" / "pairs"
DEFAULT_COMPARISON_DIR = SEGMENTATION_DIR / "comparison" / "experiment_comparison_v1"
DEFAULT_OUTPUT_DIR = SEGMENTATION_DIR / "threshold_optimization" / "threshold_optimization_v1"

PHASE = "Phase 11.8"
REPORT_VERSION = "segmentation-threshold-optimization-v1"
COMMON_RESOLUTION = 256
EXPECTED_VALIDATION_COUNT = 247
COMPARISON_TOLERANCE = 1e-4
BOOTSTRAP_REPETITIONS = 2000
BOOTSTRAP_SEED = 20261125
FIGURE_DPI = 300
GALLERY_SIZE = 6
MAX_IMAGE_PIXELS = segmentation_eda.MAX_IMAGE_PIXELS
BASELINE_THRESHOLD = 0.50
THRESHOLDS = tuple(round(index * 0.05, 2) for index in range(1, 20))
CLASS_NAMES = tuple(experiment.CLASS_NAMES)
SIZE_BINS = tuple(experiment.SIZE_BINS)

ANALYSIS_METRIC_FIELDS = (
    "mean_dice",
    "mean_iou",
    "mean_precision",
    "mean_recall",
    "mean_specificity",
    "mean_pixel_accuracy",
    "empty_prediction_rate",
    "class_macro_dice",
    "worst_class_dice",
    "class_dice_gap",
    "glioma_dice",
)
HIGHER_IS_BETTER = {
    "mean_dice",
    "mean_iou",
    "mean_precision",
    "mean_recall",
    "mean_specificity",
    "mean_pixel_accuracy",
    "class_macro_dice",
    "worst_class_dice",
    "glioma_dice",
}
RAW_METRIC_FIELDS = (
    "dice",
    "iou",
    "precision",
    "recall",
    "specificity",
    "pixel_accuracy",
)
PER_IMAGE_FIELDS = (
    "sample_id",
    "class_label",
    "size_bin",
    "manifest_foreground_fraction",
    "ground_truth_foreground_pixels",
    "predicted_foreground_pixels",
    "ground_truth_foreground_fraction",
    "predicted_foreground_fraction",
    "dice",
    "iou",
    "precision",
    "recall",
    "specificity",
    "pixel_accuracy",
    "empty_prediction",
)
THRESHOLD_METRIC_FIELDS = (
    "model_id",
    "threshold",
    "sample_count",
    "mean_dice",
    "mean_iou",
    "mean_precision",
    "mean_recall",
    "mean_specificity",
    "mean_pixel_accuracy",
    "empty_prediction_rate",
    "class_macro_dice",
    "worst_class_dice",
    "class_dice_gap",
    "glioma_dice",
    "objective_value",
)
CLASSWISE_THRESHOLD_FIELDS = (
    "model_id",
    "threshold",
    "class_label",
    "sample_count",
    "mean_dice",
    "mean_iou",
    "mean_precision",
    "mean_recall",
    "mean_specificity",
    "mean_pixel_accuracy",
    "empty_prediction_rate",
)
SIZEWISE_THRESHOLD_FIELDS = (
    "model_id",
    "threshold",
    "size_bin",
    "sample_count",
    "mean_dice",
    "mean_iou",
    "mean_precision",
    "mean_recall",
    "mean_specificity",
    "mean_pixel_accuracy",
    "empty_prediction_rate",
)
PER_IMAGE_THRESHOLD_FIELDS = ("model_id", "threshold", *PER_IMAGE_FIELDS)
BASELINE_COMPARISON_FIELDS = [
    "model_id",
    "candidate_name",
    "baseline_threshold",
    "candidate_threshold",
]
for _field in ANALYSIS_METRIC_FIELDS:
    BASELINE_COMPARISON_FIELDS.extend((f"baseline_{_field}", f"candidate_{_field}", f"delta_{_field}"))
BOOTSTRAP_FIELDS = (
    "model_id",
    "candidate_name",
    "candidate_threshold",
    "scope",
    "class_label",
    "metric",
    "sample_count",
    "baseline_mean",
    "candidate_mean",
    "delta_mean",
    "ci_lower",
    "ci_upper",
    "repetitions",
    "seed",
    "confidence_level",
    "bootstrap_unit",
)

CANDIDATE_LABELS = {
    "highest_mean_dice": "A · Highest Mean Dice",
    "highest_class_macro_dice": "B · Highest Class Macro Dice",
    "highest_worst_class_dice": "C · Highest Worst Class Dice",
    "highest_glioma_dice": "D · Highest Glioma Dice",
    "lowest_class_dice_gap": "E · Lowest Class Dice Gap",
    "lowest_empty_prediction_rate": "F · Lowest Empty Prediction Rate",
}
CANDIDATE_RULES = {
    "highest_mean_dice": ("mean_dice", "max"),
    "highest_class_macro_dice": ("class_macro_dice", "max"),
    "highest_worst_class_dice": ("worst_class_dice", "max"),
    "highest_glioma_dice": ("glioma_dice", "max"),
    "lowest_class_dice_gap": ("class_dice_gap", "min"),
    "lowest_empty_prediction_rate": ("empty_prediction_rate", "min"),
}
LOGGER = logging.getLogger("neuroscope.optimize_segmentation_thresholds")
JsonDict = dict[str, Any]


class OptimizationError(RuntimeError):
    """Raised when Phase 11.8 provenance, evaluation, or publication is unsafe."""

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = dict(details or {})


@dataclass(frozen=True)
class ReferenceEvidence:
    """The Phase 11.7 metric and per-image evidence for one formal model."""

    source_directory: Path
    predictions: tuple[JsonDict, ...]
    class_rows: tuple[JsonDict, ...]
    size_rows: tuple[JsonDict, ...]
    overall: JsonDict
    evaluation_method: str
    source_files: tuple[str, ...]
    phase117_present: bool


@dataclass(frozen=True)
class ModelArtifact:
    """Validated formal S03 or S06 artifact metadata."""

    identifier: str
    directory: Path
    config: JsonDict
    summary: JsonDict
    checkpoint_path: Path
    experiment_id: str
    model_name: str
    input_resolution: int
    seed: int
    batch_size: int
    num_workers: int
    loss_name: str
    pretrained_encoder: bool
    manifest_fingerprints: Mapping[str, Any]
    split_counts: Mapping[str, int]
    parameter_counts: Mapping[str, int]
    reference: ReferenceEvidence


@dataclass
class ProbabilityRecord:
    """One Validation sample retained for all threshold and gallery analyses."""

    sample_id: str
    class_label: str
    size_bin: str
    manifest_foreground_fraction: float
    image: np.ndarray
    target: np.ndarray
    probability: np.ndarray


@dataclass
class ThresholdEvaluation:
    """All threshold-specific metrics derived from one probability cache."""

    model_id: str
    threshold: float
    overall: JsonDict
    class_rows: list[JsonDict]
    size_rows: list[JsonDict]
    per_image_rows: list[JsonDict]


@dataclass
class ModelEvaluation:
    """One model's probability cache and complete threshold sweep."""

    run: ModelArtifact
    probability_records: list[ProbabilityRecord]
    sweeps: dict[float, ThresholdEvaluation]
    candidates: JsonDict


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    """Convert NumPy/PyTorch values and reject non-finite JSON numbers."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Tensor):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise OptimizationError(f"Non-finite value cannot be serialized: {value!r}")
        return value
    return value


def _finite_float(value: Any, label: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exception:
        raise OptimizationError(f"{label} must be numeric.") from exception
    if not math.isfinite(parsed):
        raise OptimizationError(f"{label} must be finite.")
    return parsed


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise OptimizationError(f"{label} must be a positive integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exception:
        raise OptimizationError(f"{label} must be a positive integer.") from exception
    if parsed < 1:
        raise OptimizationError(f"{label} must be a positive integer.")
    return parsed


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise OptimizationError(f"{label} must be a nonnegative integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exception:
        raise OptimizationError(f"{label} must be a nonnegative integer.") from exception
    if parsed < 0:
        raise OptimizationError(f"{label} must be a nonnegative integer.")
    return parsed


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise OptimizationError(f"{label} must be a JSON object.")
    return value


def _is_within(root: Path, candidate: Path) -> bool:
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    return resolved_candidate == resolved_root or resolved_root in resolved_candidate.parents


def _reject_symlink_components(path: Path, label: str) -> None:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    try:
        relative = candidate.absolute().relative_to(PROJECT_ROOT.absolute())
    except ValueError as exception:
        raise OptimizationError(f"{label} must remain inside the project workspace: {candidate}") from exception
    current = PROJECT_ROOT
    for component in relative.parts:
        current = current / component
        if current.is_symlink():
            raise OptimizationError(f"{label} contains an unsafe symlink component: {current}")


def _resolve_existing_path(
    value: Path,
    label: str,
    *,
    directory: bool,
    root: Path | None = None,
) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    _reject_symlink_components(candidate, label)
    resolved = candidate.resolve()
    if root is not None and not _is_within(root, resolved):
        raise OptimizationError(f"{label} must remain below {root}: {candidate}")
    if directory:
        if not resolved.is_dir() or resolved.is_symlink():
            raise OptimizationError(f"{label} must be a regular directory: {candidate}")
    elif not resolved.is_file() or resolved.is_symlink():
        raise OptimizationError(f"{label} must be a regular file: {candidate}")
    return resolved


def _resolve_output_directory(value: Path) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    _reject_symlink_components(candidate, "threshold optimization output")
    resolved = candidate.resolve()
    if not _is_within(SEGMENTATION_DIR, resolved):
        raise OptimizationError(f"Threshold optimization output must remain below {SEGMENTATION_DIR}: {candidate}")
    if resolved.parent.name != "threshold_optimization" or resolved.parent.parent != SEGMENTATION_DIR.resolve():
        raise OptimizationError(
            "Threshold optimization output must be reports/segmentation/threshold_optimization/<new-directory>."
        )
    if resolved.exists():
        raise OptimizationError(f"Refusing to overwrite existing threshold optimization output: {resolved}")
    return resolved


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_fingerprint(path: Path, label: str) -> JsonDict:
    candidate = _resolve_existing_path(path, label, directory=False)
    return {
        "path": segmentation_eda.project_relative(candidate),
        "sha256": _sha256_file(candidate),
        "size_bytes": int(candidate.stat().st_size),
    }


def _read_json(path: Path, label: str) -> JsonDict:
    candidate = _resolve_existing_path(path, label, directory=False)
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exception:
        raise OptimizationError(f"Could not read {label}: {exception}") from exception
    return dict(_mapping(value, label))


def _read_csv_rows(path: Path, label: str, required_fields: Sequence[str]) -> tuple[list[JsonDict], list[str]]:
    candidate = _resolve_existing_path(path, label, directory=False)
    try:
        with candidate.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            fields = list(reader.fieldnames or [])

            # Phase 11.7 CSV metric naming compatibility
            if candidate.name == "experiment_comparison.csv":
                aliases = {
                    "precision": "mean_precision",
                    "recall": "mean_recall",
                    "specificity": "mean_specificity",
                    "pixel_accuracy": "mean_pixel_accuracy",
                }

                fields = [
                    aliases[field]
                    if field in aliases
                    and aliases[field] not in fields
                    else field
                    for field in fields
                ]
                reader.fieldnames = fields

            missing = [field for field in required_fields if field not in fields]
            if missing:
                raise OptimizationError(f"{label} is missing fields: {missing}.")
            rows: list[JsonDict] = []
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise OptimizationError(f"{label} row {row_number} has extra fields.")
                rows.append({str(key): value for key, value in row.items() if key is not None})
    except (OSError, csv.Error) as exception:
        raise OptimizationError(f"Could not read {label}: {exception}") from exception
    return rows, fields


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(_json_safe(payload), output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    safe = _json_safe(value)
    if isinstance(safe, (dict, list)):
        return json.dumps(safe, ensure_ascii=False, separators=(",", ":"))
    return safe


def _write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field)) for field in fields})
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def _same_mapping(first: Any, second: Any) -> bool:
    return _json_safe(first) == _json_safe(second)


def _path_hash(values: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _parse_bool(value: Any, label: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise OptimizationError(f"{label} must be true or false.")


def _parse_saved_prediction(row: Mapping[str, Any], label: str) -> JsonDict:
    result: JsonDict = {
        "sample_id": str(row.get("sample_id", "")).strip(),
        "class_label": str(row.get("class_label", "")).strip(),
        "size_bin": str(row.get("size_bin", "")).strip(),
        "manifest_foreground_fraction": _finite_float(row.get("manifest_foreground_fraction"), f"{label}.manifest_foreground_fraction"),
        "ground_truth_foreground_pixels": _nonnegative_int(row.get("ground_truth_foreground_pixels"), f"{label}.ground_truth_foreground_pixels"),
        "predicted_foreground_pixels": _nonnegative_int(row.get("predicted_foreground_pixels"), f"{label}.predicted_foreground_pixels"),
        "ground_truth_foreground_fraction": _finite_float(row.get("ground_truth_foreground_fraction"), f"{label}.ground_truth_foreground_fraction"),
        "predicted_foreground_fraction": _finite_float(row.get("predicted_foreground_fraction"), f"{label}.predicted_foreground_fraction"),
        "empty_prediction": _parse_bool(row.get("empty_prediction"), f"{label}.empty_prediction"),
    }
    if not result["sample_id"]:
        raise OptimizationError(f"{label}.sample_id must not be blank.")
    if result["class_label"] not in CLASS_NAMES:
        raise OptimizationError(f"{label}.class_label is unsupported: {result['class_label']!r}.")
    if result["size_bin"] not in SIZE_BINS:
        raise OptimizationError(f"{label}.size_bin is unsupported: {result['size_bin']!r}.")
    for field in RAW_METRIC_FIELDS:
        result[field] = _finite_float(row.get(field), f"{label}.{field}")
    return result


def _parse_group_row(row: Mapping[str, Any], group_field: str, label: str) -> JsonDict:
    group = str(row.get(group_field, "")).strip()
    allowed = CLASS_NAMES if group_field == "class_label" else SIZE_BINS
    if group not in allowed:
        raise OptimizationError(f"{label}.{group_field} is unsupported: {group!r}.")
    result: JsonDict = {group_field: group, "sample_count": _nonnegative_int(row.get("sample_count"), f"{label}.sample_count")}
    for field in ("mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_specificity", "mean_pixel_accuracy", "empty_prediction_rate"):
        raw = row.get(field)
        if raw in (None, ""):
            result[field] = None
        else:
            result[field] = _finite_float(raw, f"{label}.{field}")
    if result["sample_count"] > 0 and any(result[field] is None for field in ANALYSIS_METRIC_FIELDS[:7]):
        raise OptimizationError(f"{label} has missing metrics for a non-empty group.")
    return result


def _read_prediction_artifact(path: Path, label: str) -> tuple[JsonDict, ...]:
    rows, _ = _read_csv_rows(path, label, baseline.PREDICTION_FIELDS)
    parsed = tuple(_parse_saved_prediction(row, f"{label} row {index}") for index, row in enumerate(rows, start=2))
    if not parsed:
        raise OptimizationError(f"{label} must contain Validation rows.")
    if len({row["sample_id"] for row in parsed}) != len(parsed):
        raise OptimizationError(f"{label} repeats a sample_id.")
    return parsed


def _read_group_artifact(path: Path, label: str, group_field: str) -> tuple[JsonDict, ...]:
    rows, _ = _read_csv_rows(path, label, (group_field, "sample_count", "mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_specificity", "mean_pixel_accuracy", "empty_prediction_rate"))
    parsed = tuple(_parse_group_row(row, group_field, f"{label} row {index}") for index, row in enumerate(rows, start=2))
    expected = set(CLASS_NAMES if group_field == "class_label" else SIZE_BINS)
    if {row[group_field] for row in parsed} != expected:
        raise OptimizationError(f"{label} must cover exactly {sorted(expected)}.")
    return tuple(next(row for row in parsed if row[group_field] == group) for group in (CLASS_NAMES if group_field == "class_label" else SIZE_BINS))


def _read_phase117_comparison(comparison_dir: Path) -> tuple[JsonDict, list[JsonDict], list[JsonDict], JsonDict]:
    summary = _read_json(comparison_dir / "comparison_summary.json", "Phase 11.7 comparison_summary.json")
    integrity = _read_json(comparison_dir / "evaluation_integrity_checks.json", "Phase 11.7 evaluation_integrity_checks.json")
    if integrity.get("overall_pass") is not True or summary.get("integrity_checks_pass") is not True:
        raise OptimizationError("Phase 11.7 comparison integrity_checks_pass is not true.")
    experiment_rows, _ = _read_csv_rows(
        comparison_dir / "experiment_comparison.csv",
        "Phase 11.7 experiment_comparison.csv",
        ("experiment_id", "evaluation_directory", "evaluation_method", "metric_output_resolution", *ANALYSIS_METRIC_FIELDS),
    )
    class_rows, _ = _read_csv_rows(
        comparison_dir / "classwise_comparison.csv",
        "Phase 11.7 classwise_comparison.csv",
        ("experiment_id", "class_label", "sample_count", "mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_specificity", "mean_pixel_accuracy", "empty_prediction_rate"),
    )
    size_rows, _ = _read_csv_rows(
        comparison_dir / "sizewise_comparison.csv",
        "Phase 11.7 sizewise_comparison.csv",
        ("experiment_id", "size_bin", "sample_count", "mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_specificity", "mean_pixel_accuracy", "empty_prediction_rate"),
    )
    return summary, experiment_rows, class_rows, {"size_rows": size_rows, "integrity": integrity}


def _find_comparison_row(rows: Sequence[Mapping[str, Any]], identifier: str, label: str) -> JsonDict:
    matches = [dict(row) for row in rows if str(row.get("experiment_id")) == identifier]
    if len(matches) != 1:
        raise OptimizationError(f"Phase 11.7 {label} must contain exactly one {identifier} row; found {len(matches)}.")
    return matches[0]


def _reference_from_phase117(
    identifier: str,
    run_directory: Path,
    comparison_dir: Path,
) -> ReferenceEvidence:
    _, experiment_rows, class_rows, extra = _read_phase117_comparison(comparison_dir)
    experiment_row = _find_comparison_row(experiment_rows, identifier, "experiment comparison")
    if int(_finite_float(experiment_row.get("metric_output_resolution"), f"Phase 11.7 {identifier} metric_output_resolution")) != COMMON_RESOLUTION:
        raise OptimizationError(f"Phase 11.7 {identifier} metric output resolution is not 256.")
    evaluation_value = str(experiment_row.get("evaluation_directory", "")).strip()
    if not evaluation_value:
        raise OptimizationError(f"Phase 11.7 {identifier} evaluation_directory is blank.")
    evaluation_directory = _resolve_existing_path(Path(evaluation_value), f"Phase 11.7 {identifier} evaluation directory", directory=True)
    if not _is_within(SEGMENTATION_DIR, evaluation_directory):
        raise OptimizationError(f"Phase 11.7 {identifier} evaluation directory escapes reports/segmentation.")
    if identifier == "S03" and evaluation_directory != run_directory:
        corrected = evaluation_directory / "corrected_validation_predictions.csv"
        if not corrected.is_file() or corrected.is_symlink():
            raise OptimizationError("Phase 11.7 S03 selected evaluation directory lacks corrected_validation_predictions.csv.")
    prediction_name = "corrected_validation_predictions.csv" if (evaluation_directory / "corrected_validation_predictions.csv").is_file() else "validation_predictions.csv"
    prediction_path = evaluation_directory / prediction_name
    predictions = _read_prediction_artifact(prediction_path, f"Phase 11.7 {identifier} selected predictions")
    selected_class_path = evaluation_directory / ("corrected_common_resolution_classwise_metrics.csv" if prediction_name.startswith("corrected_") else "classwise_metrics.csv")
    selected_size_path = evaluation_directory / ("corrected_common_resolution_sizewise_metrics.csv" if prediction_name.startswith("corrected_") else "sizewise_metrics.csv")
    if not selected_class_path.is_file():
        selected_class_path = run_directory / "classwise_metrics.csv"
    if not selected_size_path.is_file():
        selected_size_path = run_directory / "sizewise_metrics.csv"
    class_reference = tuple(_parse_group_row(row, "class_label", f"Phase 11.7 {identifier} class row") for row in class_rows if str(row.get("experiment_id")) == identifier)
    if {row["class_label"] for row in class_reference} != set(CLASS_NAMES):
        raise OptimizationError(f"Phase 11.7 {identifier} classwise comparison does not cover all classes.")
    class_reference = tuple(next(row for row in class_reference if row["class_label"] == name) for name in CLASS_NAMES)
    all_size_rows = extra["size_rows"]
    size_reference = tuple(_parse_group_row(row, "size_bin", f"Phase 11.7 {identifier} size row") for row in all_size_rows if str(row.get("experiment_id")) == identifier)
    if {row["size_bin"] for row in size_reference} != set(SIZE_BINS):
        raise OptimizationError(f"Phase 11.7 {identifier} sizewise comparison does not cover all size bins.")
    size_reference = tuple(next(row for row in size_reference if row["size_bin"] == name) for name in SIZE_BINS)
    overall: JsonDict = {field: _finite_float(experiment_row.get(field), f"Phase 11.7 {identifier}.{field}") for field in ANALYSIS_METRIC_FIELDS}
    overall["sample_count"] = _nonnegative_int(experiment_row.get("sample_count", len(predictions)), f"Phase 11.7 {identifier}.sample_count")
    if overall["sample_count"] != len(predictions):
        raise OptimizationError(f"Phase 11.7 {identifier} overall sample count disagrees with selected predictions.")
    sources = [
        str(comparison_dir / "comparison_summary.json"),
        str(comparison_dir / "evaluation_integrity_checks.json"),
        str(comparison_dir / "experiment_comparison.csv"),
        str(comparison_dir / "classwise_comparison.csv"),
        str(comparison_dir / "sizewise_comparison.csv"),
        str(prediction_path),
    ]
    return ReferenceEvidence(
        source_directory=evaluation_directory,
        predictions=predictions,
        class_rows=class_reference,
        size_rows=size_reference,
        overall=overall,
        evaluation_method=str(experiment_row.get("evaluation_method", "")),
        source_files=tuple(sources),
        phase117_present=True,
    )


def _validate_formal_run(
    identifier: str,
    directory: Path,
    config: JsonDict,
    summary: JsonDict,
    inputs: experiment.ExperimentInputs,
    reference: ReferenceEvidence,
) -> ModelArtifact:
    if "smoke" in directory.name.casefold() or "recheck" in directory.name.casefold() or "common_resolution" in directory.name.casefold():
        raise OptimizationError(f"{identifier} source directory is a smoke or re-evaluation artifact: {directory}")
    config_experiment = _mapping(config.get("experiment"), f"{identifier}.training_config.experiment")
    summary_experiment = _mapping(summary.get("experiment"), f"{identifier}.training_summary.experiment")
    expected_experiment_id = "S03" if identifier == "S03" else "custom"
    if str(config_experiment.get("id")) != expected_experiment_id or str(summary_experiment.get("id")) != expected_experiment_id:
        raise OptimizationError(f"{identifier} config/summary experiment identity is not {expected_experiment_id!r}.")
    if summary.get("status") != "completed_train_validation_only":
        raise OptimizationError(f"{identifier} training_summary is not completed_train_validation_only.")
    if summary.get("report_version") != "segmentation-experiment-v1":
        raise OptimizationError(f"{identifier} training_summary report_version is not the Phase 11.6 experiment schema.")
    training = _mapping(config.get("training"), f"{identifier}.training_config.training")
    summary_test = _mapping(summary.get("test_evaluation"), f"{identifier}.training_summary.test_evaluation")
    data = _mapping(config.get("data"), f"{identifier}.training_config.data")
    summary_data = _mapping(summary.get("data"), f"{identifier}.training_summary.data")
    if training.get("smoke_test") is not False or summary.get("smoke_test") is not False:
        raise OptimizationError(f"{identifier} is a smoke-test artifact and is excluded from Phase 11.8.")
    if training.get("test_inference_or_evaluation_performed") is not False or data.get("test_images_masks_loaded") is not False or data.get("excluded_images_masks_loaded") is not False or summary_test.get("performed") is not False:
        raise OptimizationError(f"{identifier} artifact does not certify Train/Validation-only scope.")
    expected_fingerprints = dict(inputs.baseline_inputs.manifest_fingerprints)
    config_fingerprints = dict(_mapping(data.get("manifest_fingerprints"), f"{identifier}.training_config.data.manifest_fingerprints"))
    summary_fingerprints = dict(_mapping(summary_data.get("manifest_fingerprints"), f"{identifier}.training_summary.data.manifest_fingerprints"))
    if config_fingerprints != summary_fingerprints or config_fingerprints != expected_fingerprints:
        raise OptimizationError(f"{identifier} manifest fingerprints do not match the current final manifest.")
    expected_counts = dict(inputs.baseline_inputs.split_counts)
    config_counts = {str(key): _nonnegative_int(value, f"{identifier}.manifest_split_counts.{key}") for key, value in _mapping(data.get("manifest_split_counts"), f"{identifier}.manifest_split_counts").items()}
    summary_counts = {str(key): _nonnegative_int(value, f"{identifier}.summary_manifest_split_counts.{key}") for key, value in _mapping(summary_data.get("manifest_split_counts"), f"{identifier}.summary_manifest_split_counts").items()}
    if config_counts != summary_counts or config_counts != expected_counts:
        raise OptimizationError(f"{identifier} manifest split counts do not match the current final manifest.")
    if _positive_int(data.get("loaded_validation_samples"), f"{identifier}.loaded_validation_samples") != EXPECTED_VALIDATION_COUNT:
        raise OptimizationError(f"{identifier} was not trained with exactly {EXPECTED_VALIDATION_COUNT} Validation samples.")
    if _positive_int(summary_data.get("loaded_validation_samples"), f"{identifier}.summary.loaded_validation_samples") != EXPECTED_VALIDATION_COUNT:
        raise OptimizationError(f"{identifier} summary does not record exactly {EXPECTED_VALIDATION_COUNT} Validation samples.")
    if not _same_mapping(data.get("size_bin_definition"), inputs.baseline_inputs.size_bin_metadata) or not _same_mapping(summary_data.get("size_bin_definition"), inputs.baseline_inputs.size_bin_metadata):
        raise OptimizationError(f"{identifier} Train-derived size-bin definition differs from the current manifest context.")
    model_config = _mapping(config.get("model"), f"{identifier}.training_config.model")
    model_name = str(model_config.get("name", ""))
    input_resolution = model_config.get("input_resolution")
    if model_name != "resnet34_unet" or input_resolution not in ([COMMON_RESOLUTION, COMMON_RESOLUTION], (COMMON_RESOLUTION, COMMON_RESOLUTION)):
        raise OptimizationError(f"{identifier} is not the approved pretrained ResNet34 U-Net at 256x256.")
    if model_config.get("pretrained_encoder") is not True or int(model_config.get("input_channels", -1)) != 1 or int(model_config.get("output_channels", -1)) != 1:
        raise OptimizationError(f"{identifier} model configuration is incompatible with the approved ResNet34 U-Net.")
    loss = _mapping(training.get("loss"), f"{identifier}.training_config.training.loss")
    if str(loss.get("name")) != "bce_dice":
        raise OptimizationError(f"{identifier} loss is not bce_dice.")
    if _finite_float(training.get("prediction_threshold"), f"{identifier}.prediction_threshold") != BASELINE_THRESHOLD:
        raise OptimizationError(f"{identifier} source artifact prediction threshold is not 0.50.")
    sampling = _mapping(training.get("sampling"), f"{identifier}.training_config.training.sampling")
    policy = str(sampling.get("policy", "")).casefold()
    if identifier == "S03" and "uniform" not in policy:
        raise OptimizationError("S03 does not certify uniform Train sampling.")
    if identifier == "S06" and "class_balanced" not in policy and "inverse_frequency" not in policy:
        raise OptimizationError("S06 does not certify class-balanced Train sampling.")
    checkpoint_path = _resolve_existing_path(directory / "best_model.pt", f"{identifier} best_model.pt", directory=False)
    parameter_counts_raw = _mapping(model_config.get("parameter_counts"), f"{identifier}.model.parameter_counts")
    parameter_counts = {str(key): _nonnegative_int(value, f"{identifier}.parameter_counts.{key}") for key, value in parameter_counts_raw.items()}
    reference_ids = tuple(str(row["sample_id"]) for row in reference.predictions)
    expected_ids = tuple(sample.sample_id for sample in inputs.baseline_inputs.samples_by_split["Validation"])
    if reference_ids != expected_ids:
        raise OptimizationError(f"{identifier} Phase 11.7 selected predictions do not preserve the approved Validation sample ID order.")
    reference_class_counts = Counter(str(row["class_label"]) for row in reference.predictions)
    expected_class_counts = Counter(sample.class_label for sample in inputs.baseline_inputs.samples_by_split["Validation"])
    if dict(reference_class_counts) != dict(expected_class_counts):
        raise OptimizationError(f"{identifier} Phase 11.7 selected predictions have different Validation class counts.")
    if len(reference.predictions) != EXPECTED_VALIDATION_COUNT:
        raise OptimizationError(f"{identifier} Phase 11.7 selected predictions do not contain {EXPECTED_VALIDATION_COUNT} rows.")
    return ModelArtifact(
        identifier=identifier,
        directory=directory,
        config=config,
        summary=summary,
        checkpoint_path=checkpoint_path,
        experiment_id=expected_experiment_id,
        model_name=model_name,
        input_resolution=COMMON_RESOLUTION,
        seed=_positive_int(config.get("seed"), f"{identifier}.seed"),
        batch_size=_positive_int(training.get("batch_size"), f"{identifier}.batch_size"),
        num_workers=_nonnegative_int(training.get("num_workers", 0), f"{identifier}.num_workers"),
        loss_name=str(loss.get("name")),
        pretrained_encoder=True,
        manifest_fingerprints=config_fingerprints,
        split_counts=config_counts,
        parameter_counts=parameter_counts,
        reference=reference,
    )


def _discover_formal_directory(identifier: str, training_dir: Path) -> Path:
    matches: list[Path] = []
    for child in sorted(training_dir.iterdir(), key=lambda item: item.name):
        if child.is_symlink() or not child.is_dir():
            continue
        if "smoke" in child.name.casefold() or "recheck" in child.name.casefold() or "common_resolution" in child.name.casefold():
            continue
        config_path = child / "training_config.json"
        summary_path = child / "training_summary.json"
        if not config_path.is_file() or not summary_path.is_file():
            continue
        try:
            config = _read_json(config_path, f"{child.name} training_config.json")
            summary = _read_json(summary_path, f"{child.name} training_summary.json")
            config_experiment = _mapping(config.get("experiment"), f"{child.name}.experiment")
            summary_experiment = _mapping(summary.get("experiment"), f"{child.name}.summary.experiment")
            model = _mapping(config.get("model"), f"{child.name}.model")
            sampling = _mapping(_mapping(config.get("training"), f"{child.name}.training").get("sampling"), f"{child.name}.sampling")
        except OptimizationError:
            continue
        expected_id = "S03" if identifier == "S03" else "custom"
        policy = str(sampling.get("policy", "")).casefold()
        if str(config_experiment.get("id")) != expected_id or str(summary_experiment.get("id")) != expected_id:
            continue
        if model.get("name") != "resnet34_unet" or model.get("pretrained_encoder") is not True:
            continue
        if identifier == "S03" and "uniform" not in policy:
            continue
        if identifier == "S06" and "class_balanced" not in policy and "inverse_frequency" not in policy:
            continue
        if _mapping(config.get("training"), f"{child.name}.training").get("smoke_test") is not False or summary.get("smoke_test") is not False:
            continue
        matches.append(child.resolve())
    if len(matches) != 1:
        raise OptimizationError(f"Could not uniquely discover formal {identifier}; found {[str(path) for path in matches]}.")
    return matches[0]


def _resolve_model_directory(value: Path | None, identifier: str, training_dir: Path) -> Path:
    if value is None:
        return _discover_formal_directory(identifier, training_dir)
    return _resolve_existing_path(value, f"{identifier} experiment directory", directory=True, root=training_dir)


def _load_model_checkpoint(run: ModelArtifact, device: torch.device) -> nn.Module:
    try:
        model = experiment.build_model(run.model_name, device, pretrained_encoder=run.pretrained_encoder)
    except Exception as exception:
        raise OptimizationError(f"Could not construct {run.identifier} ResNet34 U-Net: {exception}") from exception
    actual_counts = baseline.parameter_counts(model)
    if dict(actual_counts) != dict(run.parameter_counts):
        raise OptimizationError(f"{run.identifier} model parameter counts differ from training_config.json: expected={run.parameter_counts}, actual={actual_counts}.")
    try:
        checkpoint = torch.load(run.checkpoint_path, map_location=device, weights_only=True)
    except TypeError as exception:
        raise OptimizationError("The SageMaker Torch runtime does not support the required torch.load(weights_only=True) API.") from exception
    except (OSError, RuntimeError, ValueError) as exception:
        raise OptimizationError(f"Could not load {run.identifier} best_model.pt: {exception}") from exception
    checkpoint_map = _mapping(checkpoint, f"{run.identifier} checkpoint")
    if "model_state_dict" not in checkpoint_map:
        raise OptimizationError(f"{run.identifier} checkpoint is missing model_state_dict.")
    if str(checkpoint_map.get("model_name")) != run.model_name or str(checkpoint_map.get("experiment_id")) != run.experiment_id:
        raise OptimizationError(f"{run.identifier} checkpoint identity does not match training_config.json.")
    if not _same_mapping(checkpoint_map.get("manifest"), run.manifest_fingerprints) or not _same_mapping(checkpoint_map.get("split_counts"), run.split_counts):
        raise OptimizationError(f"{run.identifier} checkpoint manifest or split metadata differs from training_config.json.")
    checkpoint_parameters = checkpoint_map.get("parameter_counts")
    if checkpoint_parameters is not None and not _same_mapping(checkpoint_parameters, run.parameter_counts):
        raise OptimizationError(f"{run.identifier} checkpoint parameter counts differ from training_config.json.")
    architecture = _mapping(checkpoint_map.get("architecture", {}), f"{run.identifier} checkpoint.architecture")
    if int(architecture.get("image_size", -1)) != COMMON_RESOLUTION or architecture.get("pretrained_encoder") is not True:
        raise OptimizationError(f"{run.identifier} checkpoint architecture is not the approved 256 pretrained ResNet34 configuration.")
    try:
        incompatible = model.load_state_dict(checkpoint_map["model_state_dict"], strict=True)
    except RuntimeError as exception:
        raise OptimizationError(f"Strict {run.identifier} checkpoint restore failed: {exception}") from exception
    if list(getattr(incompatible, "missing_keys", ())) or list(getattr(incompatible, "unexpected_keys", ())):
        raise OptimizationError(f"Strict {run.identifier} checkpoint restore reported incompatible keys.")
    model.eval()
    return model


def _validation_loader(
    run: ModelArtifact,
    inputs: experiment.ExperimentInputs,
    validation_samples: Sequence[segmentation_eda.ActiveSample],
    *,
    batch_size_override: int | None,
    num_workers_override: int | None,
) -> tuple[experiment.ExperimentSegmentationDataset, DataLoader[Any]]:
    dataset = experiment.ExperimentSegmentationDataset(
        validation_samples,
        inputs.baseline_inputs.pairs_dir,
        split="Validation",
        augment=False,
        seed=run.seed + 1,
        image_size=COMMON_RESOLUTION,
    )
    batch_size = batch_size_override if batch_size_override is not None else run.batch_size
    num_workers = num_workers_override if num_workers_override is not None else run.num_workers
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(run.seed + 1),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=experiment.seed_worker,
    )
    return dataset, loader


def _collect_probability_maps(
    run: ModelArtifact,
    model: nn.Module,
    inputs: experiment.ExperimentInputs,
    validation_samples: Sequence[segmentation_eda.ActiveSample],
    device: torch.device,
    *,
    batch_size_override: int | None,
    num_workers_override: int | None,
) -> tuple[list[ProbabilityRecord], JsonDict]:
    dataset, loader = _validation_loader(
        run,
        inputs,
        validation_samples,
        batch_size_override=batch_size_override,
        num_workers_override=num_workers_override,
    )
    expected_ids = tuple(sample.sample_id for sample in validation_samples)
    if tuple(sample.sample_id for sample in dataset.samples) != expected_ids:
        raise OptimizationError(f"{run.identifier} Validation Dataset does not preserve the approved sample ID order.")
    sample_by_id = {sample.sample_id: sample for sample in validation_samples}
    records: list[ProbabilityRecord] = []
    seen_ids: list[str] = []
    model.eval()
    with torch.inference_mode():
        for images, masks, sample_ids, class_labels, manifest_fractions in loader:
            if not isinstance(images, Tensor) or not isinstance(masks, Tensor):
                raise OptimizationError(f"{run.identifier} Validation loader yielded invalid tensor types.")
            if tuple(images.shape[1:]) != (1, COMMON_RESOLUTION, COMMON_RESOLUTION) or tuple(masks.shape[1:]) != (1, COMMON_RESOLUTION, COMMON_RESOLUTION):
                raise OptimizationError(f"{run.identifier} Validation preprocessing did not produce 1x256x256 tensors.")
            if not torch.isfinite(images).all().item() or not torch.isfinite(masks).all().item():
                raise OptimizationError(f"{run.identifier} Validation preprocessing produced non-finite tensors.")
            batch_ids = tuple(str(value) for value in sample_ids)
            batch_labels = tuple(str(value) for value in class_labels)
            start = len(seen_ids)
            expected_batch_ids = expected_ids[start : start + len(batch_ids)]
            if batch_ids != expected_batch_ids:
                raise OptimizationError(f"{run.identifier} GPU inference changed Validation sample order.")
            seen_ids.extend(batch_ids)
            images_device = images.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                logits = model(images_device)
            if tuple(logits.shape) != tuple(masks.shape):
                raise OptimizationError(f"{run.identifier} model output geometry does not match the 256 target masks.")
            logits_float = logits.float()
            if not torch.isfinite(logits_float).all().item():
                raise OptimizationError(f"{run.identifier} inference produced non-finite logits.")
            probabilities = torch.sigmoid(logits_float)
            if not torch.isfinite(probabilities).all().item():
                raise OptimizationError(f"{run.identifier} inference produced non-finite probabilities.")
            images_cpu = images.detach().cpu().numpy()[:, 0].astype(np.float32, copy=True)
            masks_cpu = (masks.detach().cpu().numpy()[:, 0] >= 0.5)
            probabilities_cpu = probabilities.detach().cpu().numpy()[:, 0].astype(np.float32, copy=True)
            for index, (sample_id, class_label, fraction) in enumerate(zip(batch_ids, batch_labels, manifest_fractions)):
                sample = sample_by_id.get(sample_id)
                if sample is None or class_label != sample.class_label:
                    raise OptimizationError(f"{run.identifier} Validation batch metadata disagrees with the approved manifest for {sample_id}.")
                records.append(
                    ProbabilityRecord(
                        sample_id=sample_id,
                        class_label=class_label,
                        size_bin=segmentation_eda.assign_size_bin(sample.foreground_fraction, inputs.baseline_inputs.size_bins),
                        manifest_foreground_fraction=float(fraction),
                        image=images_cpu[index],
                        target=masks_cpu[index].astype(bool, copy=False),
                        probability=probabilities_cpu[index],
                    )
                )
    if tuple(seen_ids) != expected_ids or len(records) != len(expected_ids):
        raise OptimizationError(f"{run.identifier} probability-map pass did not cover the approved Validation set exactly once.")
    return records, {
        "model_eval_applied": True,
        "torch_inference_mode_applied": True,
        "autocast": "cuda_fp16",
        "preprocessing": {
            "dataset": "ExperimentSegmentationDataset",
            "split": "Validation",
            "augmentation": False,
            "image_resize": "bilinear_antialias_to_256",
            "mask_resize": "nearest_neighbor_to_256",
            "mask_binarization": "mask > 0",
            "image_normalization": "ToTensor [0,1]; ResNet34 repeats grayscale and applies ImageNet mean/std internally",
        },
        "sample_count": len(records),
        "sample_id_order_verified": True,
    }


def _threshold_metric(probability: np.ndarray, target: np.ndarray, threshold: float) -> JsonDict:
    """Match baseline.per_image_metrics while accepting an explicit threshold."""
    if probability.shape != target.shape:
        raise OptimizationError("Probability and target map shapes differ during threshold evaluation.")
    prediction = probability >= threshold
    truth = target >= 0.5
    tp = int(np.count_nonzero(prediction & truth))
    fp = int(np.count_nonzero(prediction & ~truth))
    fn = int(np.count_nonzero(~prediction & truth))
    tn = int(np.count_nonzero(~prediction & ~truth))
    predicted_count = tp + fp
    truth_count = tp + fn
    union = tp + fp + fn
    dice_denominator = 2 * tp + fp + fn
    dice = 1.0 if dice_denominator == 0 else (2 * tp) / dice_denominator
    iou = 1.0 if union == 0 else tp / union
    precision = tp / predicted_count if predicted_count else (1.0 if truth_count == 0 else 0.0)
    recall = tp / truth_count if truth_count else (1.0 if predicted_count == 0 else 0.0)
    negative_truth = tn + fp
    specificity = tn / negative_truth if negative_truth else (1.0 if fp == 0 else 0.0)
    total = tp + fp + fn + tn
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "pixel_accuracy": float((tp + tn) / total if total else 0.0),
        "empty_prediction": predicted_count == 0,
        "ground_truth_foreground_pixels": truth_count,
        "predicted_foreground_pixels": predicted_count,
        "ground_truth_foreground_fraction": truth_count / int(truth.size),
        "predicted_foreground_fraction": predicted_count / int(prediction.size),
    }


def _summarize_metric_rows(rows: Sequence[Mapping[str, Any]]) -> JsonDict:
    if not rows:
        raise OptimizationError("Metric summary requires non-empty Validation rows.")
    result: JsonDict = {f"mean_{field}": float(np.mean([float(row[field]) for row in rows])) for field in RAW_METRIC_FIELDS}
    result["empty_prediction_rate"] = float(np.mean([bool(row["empty_prediction"]) for row in rows]))
    result["sample_count"] = len(rows)
    return result


def _grouped_metric_rows(
    rows: Sequence[Mapping[str, Any]],
    group_field: str,
    groups: Sequence[str],
    model_id: str,
    threshold: float,
) -> list[JsonDict]:
    grouped: dict[str, list[Mapping[str, Any]]] = {group: [] for group in groups}
    for row in rows:
        group = str(row[group_field])
        if group not in grouped:
            raise OptimizationError(f"Unsupported {group_field} in threshold metrics: {group!r}.")
        grouped[group].append(row)
    result: list[JsonDict] = []
    for group in groups:
        subset = grouped[group]
        if subset:
            summary = _summarize_metric_rows(subset)
        else:
            summary = {"sample_count": 0, **{f"mean_{field}": None for field in RAW_METRIC_FIELDS}, "empty_prediction_rate": None}
        result.append({"model_id": model_id, "threshold": float(threshold), group_field: group, **summary})
    return result


def _integrated_metrics(overall: Mapping[str, Any], class_rows: Sequence[Mapping[str, Any]]) -> JsonDict:
    dice_values = [float(row["mean_dice"]) for row in class_rows if row["mean_dice"] is not None]
    iou_values = [float(row["mean_iou"]) for row in class_rows if row["mean_iou"] is not None]
    if len(dice_values) != len(CLASS_NAMES) or len(iou_values) != len(CLASS_NAMES):
        raise OptimizationError("Class-wise threshold metrics do not cover all three tumor classes.")
    return {
        **{field: float(overall[field]) for field in ("mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_specificity", "mean_pixel_accuracy", "empty_prediction_rate")},
        "sample_count": int(overall["sample_count"]),
        "class_macro_dice": float(np.mean(dice_values)),
        "worst_class_dice": float(np.min(dice_values)),
        "class_dice_gap": float(np.max(dice_values) - np.min(dice_values)),
        "glioma_dice": float(next(row["mean_dice"] for row in class_rows if row["class_label"] == "glioma_tumor")),
    }


def _evaluate_threshold(model_id: str, records: Sequence[ProbabilityRecord], threshold: float) -> ThresholdEvaluation:
    threshold = _finite_float(threshold, "threshold")
    if not 0.0 <= threshold <= 1.0:
        raise OptimizationError("Threshold must be within [0,1].")
    per_image_rows: list[JsonDict] = []
    raw_rows: list[JsonDict] = []
    for record in records:
        metric = _threshold_metric(record.probability, record.target, threshold)
        raw_rows.append({"class_label": record.class_label, "size_bin": record.size_bin, **metric})
        per_image_rows.append({
            "model_id": model_id,
            "threshold": float(threshold),
            "sample_id": record.sample_id,
            "class_label": record.class_label,
            "size_bin": record.size_bin,
            "manifest_foreground_fraction": record.manifest_foreground_fraction,
            **metric,
        })
    overall_raw = _summarize_metric_rows(raw_rows)
    class_rows = _grouped_metric_rows(raw_rows, "class_label", CLASS_NAMES, model_id, threshold)
    size_rows = _grouped_metric_rows(raw_rows, "size_bin", SIZE_BINS, model_id, threshold)
    overall = _integrated_metrics(overall_raw, class_rows)
    overall["model_id"] = model_id
    overall["threshold"] = float(threshold)
    overall["objective_value"] = float(overall["mean_dice"])
    return ThresholdEvaluation(model_id, float(threshold), overall, class_rows, size_rows, per_image_rows)


def _threshold_key(threshold: float) -> float:
    return round(float(threshold), 2)


def _select_candidate_row(rows: Sequence[Mapping[str, Any]], candidate_name: str) -> Mapping[str, Any]:
    field, direction = CANDIDATE_RULES[candidate_name]
    usable = [row for row in rows if row.get(field) is not None and math.isfinite(float(row[field]))]
    if not usable:
        raise OptimizationError(f"No usable threshold rows for candidate {candidate_name}.")
    if direction == "max":
        return sorted(usable, key=lambda row: (-float(row[field]), abs(float(row["threshold"]) - BASELINE_THRESHOLD), float(row["threshold"])))[0]
    return sorted(usable, key=lambda row: (float(row[field]), abs(float(row["threshold"]) - BASELINE_THRESHOLD), float(row["threshold"])))[0]


def _candidate_details(evaluation: ModelEvaluation, candidate_name: str) -> JsonDict:
    selected = _select_candidate_row([sweep.overall for sweep in evaluation.sweeps.values()], candidate_name)
    threshold = _threshold_key(float(selected["threshold"]))
    sweep = evaluation.sweeps[threshold]
    baseline_sweep = evaluation.sweeps[_threshold_key(BASELINE_THRESHOLD)]
    deltas = {field: float(sweep.overall[field]) - float(baseline_sweep.overall[field]) for field in ANALYSIS_METRIC_FIELDS}
    improved = [
        {"metric": field, "delta": delta, "direction": "higher_is_better" if field in HIGHER_IS_BETTER else "lower_is_better"}
        for field, delta in deltas.items()
        if (delta > 0 if field in HIGHER_IS_BETTER else delta < 0)
    ]
    decreased = [
        {"metric": field, "delta": delta, "direction": "higher_is_better" if field in HIGHER_IS_BETTER else "lower_is_better"}
        for field, delta in deltas.items()
        if (delta < 0 if field in HIGHER_IS_BETTER else delta > 0)
    ]
    classwise_deltas: list[JsonDict] = []
    baseline_class_rows = {str(row["class_label"]): row for row in baseline_sweep.class_rows}
    candidate_class_rows = {str(row["class_label"]): row for row in sweep.class_rows}
    for class_name in CLASS_NAMES:
        classwise_deltas.append(
            {
                "class_label": class_name,
                **{
                    field: float(candidate_class_rows[class_name][field]) - float(baseline_class_rows[class_name][field])
                    for field in ("mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_specificity", "mean_pixel_accuracy", "empty_prediction_rate")
                },
            }
        )
    sizewise_deltas: list[JsonDict] = []
    baseline_size_rows = {str(row["size_bin"]): row for row in baseline_sweep.size_rows}
    candidate_size_rows = {str(row["size_bin"]): row for row in sweep.size_rows}
    for size_bin in SIZE_BINS:
        size_delta: JsonDict = {"size_bin": size_bin}
        for field in ("mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_specificity", "mean_pixel_accuracy", "empty_prediction_rate"):
            current_value = candidate_size_rows[size_bin][field]
            baseline_value = baseline_size_rows[size_bin][field]
            size_delta[field] = None if current_value is None or baseline_value is None else float(current_value) - float(baseline_value)
        sizewise_deltas.append(size_delta)
    return {
        "candidate_name": candidate_name,
        "label": CANDIDATE_LABELS[candidate_name],
        "threshold": threshold,
        "selection_rule": {
            "primary_metric": CANDIDATE_RULES[candidate_name][0],
            "direction": CANDIDATE_RULES[candidate_name][1],
            "tie_break": ["closest to threshold 0.50", "lower threshold"],
        },
        "overall": dict(sweep.overall),
        "classwise": [dict(row) for row in sweep.class_rows],
        "sizewise": [dict(row) for row in sweep.size_rows],
        "classwise_delta_vs_threshold_0_50": classwise_deltas,
        "sizewise_delta_vs_threshold_0_50": sizewise_deltas,
        "threshold_0_50": dict(baseline_sweep.overall),
        "delta_vs_threshold_0_50": deltas,
        "improved_metrics": improved,
        "decreased_metrics": decreased,
    }


def _build_candidate_map(evaluation: ModelEvaluation) -> JsonDict:
    return {name: _candidate_details(evaluation, name) for name in CANDIDATE_RULES}


def _overall_csv_row(overall: Mapping[str, Any]) -> JsonDict:
    return {field: overall.get(field) for field in THRESHOLD_METRIC_FIELDS}


def _class_csv_rows(evaluation: ModelEvaluation) -> list[JsonDict]:
    rows: list[JsonDict] = []
    for threshold in THRESHOLDS:
        rows.extend(evaluation.sweeps[_threshold_key(threshold)].class_rows)
    return rows


def _size_csv_rows(evaluation: ModelEvaluation) -> list[JsonDict]:
    rows: list[JsonDict] = []
    for threshold in THRESHOLDS:
        rows.extend(evaluation.sweeps[_threshold_key(threshold)].size_rows)
    return rows


def _per_image_csv_rows(evaluation: ModelEvaluation) -> list[JsonDict]:
    rows: list[JsonDict] = []
    for threshold in THRESHOLDS:
        rows.extend(evaluation.sweeps[_threshold_key(threshold)].per_image_rows)
    return rows


def _compare_values(observed: Mapping[str, Any], expected: Mapping[str, Any], fields: Sequence[str], label: str) -> JsonDict:
    deltas: dict[str, float] = {}
    missing: list[str] = []
    matches = True
    for field in fields:
        if field not in observed or field not in expected or observed[field] in (None, "") or expected[field] in (None, ""):
            missing.append(field)
            matches = False
            continue
        try:
            delta = abs(float(observed[field]) - float(expected[field]))
        except (TypeError, ValueError):
            missing.append(field)
            matches = False
            continue
        deltas[field] = delta
        if delta > COMPARISON_TOLERANCE:
            matches = False
    return {"label": label, "matches": matches and not missing, "tolerance": COMPARISON_TOLERANCE, "max_abs_delta": max(deltas.values(), default=0.0), "deltas": deltas, "missing_fields": missing}


def _compare_saved_predictions(observed: Sequence[Mapping[str, Any]], expected: Sequence[Mapping[str, Any]], label: str) -> JsonDict:
    if len(observed) != len(expected):
        return {"label": label, "matches": False, "reason": "sample_count_mismatch", "observed_count": len(observed), "expected_count": len(expected), "tolerance": COMPARISON_TOLERANCE}
    mismatches: list[JsonDict] = []
    fields = ("manifest_foreground_fraction", "ground_truth_foreground_pixels", "predicted_foreground_pixels", "ground_truth_foreground_fraction", "predicted_foreground_fraction", *RAW_METRIC_FIELDS)
    for index, (current, reference) in enumerate(zip(observed, expected)):
        if current["sample_id"] != reference["sample_id"] or current["class_label"] != reference["class_label"] or current["size_bin"] != reference["size_bin"]:
            mismatches.append({"index": index, "reason": "sample_id_class_or_size_order_mismatch", "observed": {key: current[key] for key in ("sample_id", "class_label", "size_bin")}, "expected": {key: reference[key] for key in ("sample_id", "class_label", "size_bin")}})
            continue
        for field in fields:
            try:
                delta = abs(float(current[field]) - float(reference[field]))
            except (TypeError, ValueError, KeyError):
                delta = math.inf
            if delta > COMPARISON_TOLERANCE:
                mismatches.append({"index": index, "sample_id": current["sample_id"], "field": field, "observed": current.get(field), "expected": reference.get(field), "abs_delta": delta})
        if bool(current["empty_prediction"]) != bool(reference["empty_prediction"]):
            mismatches.append({"index": index, "sample_id": current["sample_id"], "field": "empty_prediction", "observed": current["empty_prediction"], "expected": reference["empty_prediction"]})
    return {"label": label, "matches": not mismatches, "tolerance": COMPARISON_TOLERANCE, "mismatch_count": len(mismatches), "first_mismatches": mismatches[:20]}


def _compare_grouped_metrics(observed: Sequence[Mapping[str, Any]], expected: Sequence[Mapping[str, Any]], group_field: str, label: str) -> JsonDict:
    observed_by_group = {str(row[group_field]): row for row in observed}
    expected_by_group = {str(row[group_field]): row for row in expected}
    checks: dict[str, Any] = {}
    matches = True
    groups = CLASS_NAMES if group_field == "class_label" else SIZE_BINS
    for group in groups:
        current = observed_by_group.get(group)
        reference = expected_by_group.get(group)
        if current is None or reference is None:
            checks[group] = {"matches": False, "reason": "missing_group"}
            matches = False
            continue
        metric_check = _compare_values(current, reference, ("sample_count", "mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_specificity", "mean_pixel_accuracy", "empty_prediction_rate"), f"{label}.{group}")
        checks[group] = metric_check
        matches = matches and bool(metric_check["matches"])
    return {"label": label, "matches": matches, "groups": checks, "tolerance": COMPARISON_TOLERANCE}


def _baseline_equivalence(
    evaluation: ModelEvaluation,
    run: ModelArtifact,
    inputs: experiment.ExperimentInputs,
) -> JsonDict:
    baseline_sweep = evaluation.sweeps[_threshold_key(BASELINE_THRESHOLD)]
    reference = run.reference
    current_ids = tuple(record.sample_id for record in evaluation.probability_records)
    reference_ids = tuple(str(row["sample_id"]) for row in reference.predictions)
    manifest_check = {"matches": _same_mapping(run.manifest_fingerprints, inputs.baseline_inputs.manifest_fingerprints), "tolerance": COMPARISON_TOLERANCE}
    sample_check = {"matches": len(current_ids) == EXPECTED_VALIDATION_COUNT == len(reference_ids), "observed_count": len(current_ids), "expected_count": len(reference_ids)}
    id_check = {"matches": current_ids == reference_ids, "observed_sha256": _path_hash(current_ids), "expected_sha256": _path_hash(reference_ids)}
    class_counts = Counter(record.class_label for record in evaluation.probability_records)
    reference_class_counts = Counter(str(row["class_label"]) for row in reference.predictions)
    class_count_check = {"matches": dict(class_counts) == dict(reference_class_counts), "observed": dict(class_counts), "expected": dict(reference_class_counts)}
    resolution_check = {"matches": run.input_resolution == COMMON_RESOLUTION and int(run.config["data"].get("common_evaluation_resolution", COMMON_RESOLUTION)) == COMMON_RESOLUTION, "metric_output_resolution": COMMON_RESOLUTION}
    overall_check = _compare_values(baseline_sweep.overall, reference.overall, ANALYSIS_METRIC_FIELDS, f"{run.identifier}.overall_metrics")
    class_check = _compare_grouped_metrics(baseline_sweep.class_rows, reference.class_rows, "class_label", f"{run.identifier}.classwise_metrics")
    size_check = _compare_grouped_metrics(baseline_sweep.size_rows, reference.size_rows, "size_bin", f"{run.identifier}.sizewise_metrics")
    current_predictions = [dict(row) for row in baseline_sweep.per_image_rows]
    per_image_check = _compare_saved_predictions(current_predictions, reference.predictions, f"{run.identifier}.per_image_metrics")
    result = {
        "model_id": run.identifier,
        "reference_source_directory": segmentation_eda.project_relative(reference.source_directory),
        "reference_evaluation_method": reference.evaluation_method,
        "phase117_reference_present": reference.phase117_present,
        "manifest_fingerprint": manifest_check,
        "validation_sample_count": sample_check,
        "validation_sample_ids": id_check,
        "classwise_sample_count": class_count_check,
        "metric_output_resolution": resolution_check,
        "overall_metrics": overall_check,
        "classwise_metrics": class_check,
        "sizewise_metrics": size_check,
        "per_image_metrics": per_image_check,
    }
    result["matches"] = bool(all(bool(result[key].get("matches")) for key in ("manifest_fingerprint", "validation_sample_count", "validation_sample_ids", "classwise_sample_count", "metric_output_resolution", "overall_metrics", "classwise_metrics", "sizewise_metrics", "per_image_metrics")))
    return result


def _paired_bootstrap(
    baseline_rows: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
    *,
    model_id: str,
    candidate_name: str,
    candidate_threshold: float,
    scope: str,
    class_label: str | None,
    seed: int,
    repetitions: int,
) -> JsonDict:
    baseline_by_id = {str(row["sample_id"]): row for row in baseline_rows}
    candidate_by_id = {str(row["sample_id"]): row for row in candidate_rows}
    ids = sorted(set(baseline_by_id) & set(candidate_by_id))
    if class_label is not None:
        ids = [sample_id for sample_id in ids if str(baseline_by_id[sample_id]["class_label"]) == class_label]
    if not ids:
        raise OptimizationError(f"Paired bootstrap has no samples for {model_id} {candidate_name} {scope}.")
    baseline_values = np.asarray([float(baseline_by_id[sample_id]["dice"]) for sample_id in ids], dtype=np.float64)
    candidate_values = np.asarray([float(candidate_by_id[sample_id]["dice"]) for sample_id in ids], dtype=np.float64)
    deltas = candidate_values - baseline_values
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(repetitions, dtype=np.float64)
    chunk_size = 256
    for start in range(0, repetitions, chunk_size):
        stop = min(start + chunk_size, repetitions)
        indexes = rng.integers(0, len(deltas), size=(stop - start, len(deltas)))
        bootstrap_means[start:stop] = deltas[indexes].mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    return {
        "model_id": model_id,
        "candidate_name": candidate_name,
        "candidate_threshold": float(candidate_threshold),
        "scope": scope,
        "class_label": class_label or "",
        "metric": "dice",
        "sample_count": len(ids),
        "baseline_mean": float(np.mean(baseline_values)),
        "candidate_mean": float(np.mean(candidate_values)),
        "delta_mean": float(np.mean(deltas)),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "repetitions": int(repetitions),
        "seed": int(seed),
        "confidence_level": 0.95,
        "bootstrap_unit": "Validation image; patient grouping unavailable",
    }


def _bootstrap_rows(evaluation: ModelEvaluation, repetitions: int, seed: int) -> list[JsonDict]:
    rows: list[JsonDict] = []
    baseline_rows = evaluation.sweeps[_threshold_key(BASELINE_THRESHOLD)].per_image_rows
    for candidate_index, (candidate_name, details) in enumerate(evaluation.candidates.items()):
        candidate_rows = evaluation.sweeps[_threshold_key(details["threshold"])].per_image_rows
        scopes = [("overall", None), *[(f"classwise", class_name) for class_name in CLASS_NAMES]]
        for scope_index, (scope, class_label) in enumerate(scopes):
            rows.append(
                _paired_bootstrap(
                    baseline_rows,
                    candidate_rows,
                    model_id=evaluation.run.identifier,
                    candidate_name=candidate_name,
                    candidate_threshold=float(details["threshold"]),
                    scope=scope,
                    class_label=class_label,
                    seed=seed + candidate_index * 100 + scope_index,
                    repetitions=repetitions,
                )
            )
    return rows


def _series(evaluation: ModelEvaluation, field: str) -> tuple[list[float], list[float]]:
    thresholds = list(THRESHOLDS)
    return thresholds, [float(evaluation.sweeps[_threshold_key(threshold)].overall[field]) for threshold in thresholds]


def _save_figure(figure: Any, figures_dir: Path, stem: str) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png = figures_dir / f"{stem}.png"
    svg = figures_dir / f"{stem}.svg"
    figure.tight_layout()
    figure.savefig(png, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="#ffffff")
    figure.savefig(svg, format="svg", bbox_inches="tight", facecolor="#ffffff")
    plt.close(figure)
    return [f"figures/{png.name}", f"figures/{svg.name}"]


def _format_threshold(value: float) -> str:
    return f"{float(value):.2f}"


def _plot_threshold_metric(evaluations: Mapping[str, ModelEvaluation], field: str, title: str, ylabel: str, stem: str, figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(8.8, 5.2))
    colors = {"S03": "#7c3aed", "S06": "#0891b2"}
    for model_id, evaluation in evaluations.items():
        x, y = _series(evaluation, field)
        axis.plot(x, y, marker="o", linewidth=2, label=model_id, color=colors.get(model_id, "#334155"))
    axis.axvline(BASELINE_THRESHOLD, color="#64748b", linestyle="--", linewidth=1, label="Threshold 0.50")
    axis.set_xticks(THRESHOLDS)
    axis.set_xlabel("Foreground probability threshold")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend()
    axis.set_ylim(bottom=0)
    return _save_figure(figure, figures_dir, stem)


def _plot_precision_recall(evaluations: Mapping[str, ModelEvaluation], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(8.8, 5.2))
    colors = {"S03": "#7c3aed", "S06": "#0891b2"}
    for model_id, evaluation in evaluations.items():
        x, precision = _series(evaluation, "mean_precision")
        _, recall = _series(evaluation, "mean_recall")
        axis.plot(x, precision, marker="o", color=colors.get(model_id), label=f"{model_id} Precision")
        axis.plot(x, recall, marker="s", linestyle="--", color=colors.get(model_id), label=f"{model_id} Recall")
    axis.axvline(BASELINE_THRESHOLD, color="#64748b", linestyle=":")
    axis.set_xticks(THRESHOLDS)
    axis.set_xlabel("Foreground probability threshold")
    axis.set_ylabel("Mean per-image score")
    axis.set_title("Threshold vs Precision and Recall")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2)
    return _save_figure(figure, figures_dir, "threshold_precision_recall")


def _plot_pr_tradeoff(evaluations: Mapping[str, ModelEvaluation], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(7.5, 5.5))
    colors = {"S03": "#7c3aed", "S06": "#0891b2"}
    for model_id, evaluation in evaluations.items():
        precision = [float(evaluation.sweeps[_threshold_key(t)].overall["mean_precision"]) for t in THRESHOLDS]
        recall = [float(evaluation.sweeps[_threshold_key(t)].overall["mean_recall"]) for t in THRESHOLDS]
        axis.plot(recall, precision, marker="o", color=colors.get(model_id), label=model_id)
        for threshold, x, y in zip(THRESHOLDS, recall, precision):
            if threshold in {0.05, 0.50, 0.95}:
                axis.annotate(_format_threshold(threshold), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    axis.set_xlabel("Mean recall")
    axis.set_ylabel("Mean precision")
    axis.set_title("Precision–Recall Trade-off Across Thresholds")
    axis.grid(alpha=0.25)
    axis.legend()
    return _save_figure(figure, figures_dir, "precision_recall_tradeoff")


def _plot_class_heatmap(evaluations: Mapping[str, ModelEvaluation], figures_dir: Path) -> list[str]:
    figure, axes = plt.subplots(1, len(evaluations), figsize=(14, 5.2), squeeze=False)
    axes_flat = axes.ravel()
    for axis, (model_id, evaluation) in zip(axes_flat, evaluations.items()):
        values = np.asarray([[float(evaluation.sweeps[_threshold_key(t)].class_rows[index]["mean_dice"]) for index in range(len(CLASS_NAMES))] for t in THRESHOLDS], dtype=float)
        image = axis.imshow(values, aspect="auto", vmin=0, vmax=1, cmap="viridis")
        axis.set_title(f"{model_id} · Class Dice")
        axis.set_xlabel("Tumor class")
        axis.set_ylabel("Threshold")
        axis.set_xticks(range(len(CLASS_NAMES)), [name.replace("_tumor", "") for name in CLASS_NAMES], rotation=25, ha="right")
        axis.set_yticks(range(len(THRESHOLDS)), [_format_threshold(t) for t in THRESHOLDS])
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                axis.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center", fontsize=7, color="white" if values[row, column] < 0.55 else "black")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Mean Dice")
    figure.suptitle("Threshold × Tumor Class Dice Heatmap")
    return _save_figure(figure, figures_dir, "threshold_class_dice_heatmap")


def _plot_size_heatmap(evaluations: Mapping[str, ModelEvaluation], figures_dir: Path) -> list[str]:
    figure, axes = plt.subplots(1, len(evaluations), figsize=(14, 5.2), squeeze=False)
    axes_flat = axes.ravel()
    for axis, (model_id, evaluation) in zip(axes_flat, evaluations.items()):
        values = np.asarray([[float(evaluation.sweeps[_threshold_key(t)].size_rows[index]["mean_dice"]) if evaluation.sweeps[_threshold_key(t)].size_rows[index]["mean_dice"] is not None else np.nan for index in range(len(SIZE_BINS))] for t in THRESHOLDS], dtype=float)
        image = axis.imshow(values, aspect="auto", vmin=0, vmax=1, cmap="magma")
        axis.set_title(f"{model_id} · Size Dice")
        axis.set_xlabel("Train-derived size bin")
        axis.set_ylabel("Threshold")
        axis.set_xticks(range(len(SIZE_BINS)), [name.title() for name in SIZE_BINS])
        axis.set_yticks(range(len(THRESHOLDS)), [_format_threshold(t) for t in THRESHOLDS])
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                if math.isfinite(float(values[row, column])):
                    axis.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center", fontsize=7, color="white" if values[row, column] < 0.55 else "black")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Mean Dice")
    figure.suptitle("Threshold × Tumor Size Dice Heatmap")
    return _save_figure(figure, figures_dir, "threshold_size_dice_heatmap")


def _plot_pareto(evaluations: Mapping[str, ModelEvaluation], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(8.2, 5.4))
    colors = {"S03": "#7c3aed", "S06": "#0891b2"}
    for model_id, evaluation in evaluations.items():
        x = [float(evaluation.sweeps[_threshold_key(t)].overall["class_dice_gap"]) for t in THRESHOLDS]
        y = [float(evaluation.sweeps[_threshold_key(t)].overall["mean_dice"]) for t in THRESHOLDS]
        axis.plot(x, y, color=colors.get(model_id), alpha=0.45)
        axis.scatter(x, y, color=colors.get(model_id), label=model_id)
        for threshold, x_value, y_value in zip(THRESHOLDS, x, y):
            if threshold in {0.50, float(evaluation.candidates["highest_mean_dice"]["threshold"])}:
                axis.annotate(_format_threshold(threshold), (x_value, y_value), textcoords="offset points", xytext=(4, 4), fontsize=8)
    axis.set_xlabel("Class Dice Gap (lower is better)")
    axis.set_ylabel("Mean per-image Dice (higher is better)")
    axis.set_title("Mean Dice vs Class Dice Gap Pareto Analysis")
    axis.grid(alpha=0.25)
    axis.legend()
    return _save_figure(figure, figures_dir, "mean_dice_vs_class_dice_gap_pareto")


def _plot_model_comparison(evaluations: Mapping[str, ModelEvaluation], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(9, 5.2))
    for model_id, evaluation in evaluations.items():
        x, y = _series(evaluation, "mean_dice")
        axis.plot(x, y, marker="o", linewidth=2, label=model_id)
    axis.axvline(BASELINE_THRESHOLD, color="#64748b", linestyle="--", label="Threshold 0.50")
    axis.set_xticks(THRESHOLDS)
    axis.set_xlabel("Foreground probability threshold")
    axis.set_ylabel("Mean per-image Dice")
    axis.set_title("S03 vs S06 Threshold Performance Comparison")
    axis.grid(alpha=0.25)
    axis.legend()
    return _save_figure(figure, figures_dir, "s03_vs_s06_threshold_performance")


def _plot_candidate_improvement(evaluations: Mapping[str, ModelEvaluation], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(10.5, 5.4))
    positions = np.arange(len(CANDIDATE_RULES))
    width = 0.36
    for offset, (model_id, evaluation) in enumerate(evaluations.items()):
        values = [float(details["delta_vs_threshold_0_50"]["mean_dice"]) for details in evaluation.candidates.values()]
        axis.bar(positions + (offset - 0.5) * width, values, width=width, label=model_id, color="#7c3aed" if model_id == "S03" else "#0891b2")
    axis.axhline(0, color="#334155", linewidth=0.8)
    axis.set_xticks(positions, [name.split("_", 1)[-1].replace("_", " ").title() for name in CANDIDATE_RULES], rotation=25, ha="right")
    axis.set_ylabel("Mean Dice change vs threshold 0.50")
    axis.set_title("Threshold 0.50 vs Candidate Threshold Improvement")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    return _save_figure(figure, figures_dir, "threshold_baseline_candidate_improvement")


def _plot_classwise_improvement(evaluations: Mapping[str, ModelEvaluation], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(9.5, 5.2))
    positions = np.arange(len(CLASS_NAMES))
    width = 0.36
    for offset, (model_id, evaluation) in enumerate(evaluations.items()):
        details = evaluation.candidates["highest_mean_dice"]
        base = {row["class_label"]: row for row in evaluation.sweeps[_threshold_key(BASELINE_THRESHOLD)].class_rows}
        current = {row["class_label"]: row for row in evaluation.sweeps[_threshold_key(details["threshold"])].class_rows}
        values = [float(current[name]["mean_dice"]) - float(base[name]["mean_dice"]) for name in CLASS_NAMES]
        axis.bar(positions + (offset - 0.5) * width, values, width=width, label=f"{model_id} · A", color="#7c3aed" if model_id == "S03" else "#0891b2")
    axis.axhline(0, color="#334155", linewidth=0.8)
    axis.set_xticks(positions, [name.replace("_tumor", "") for name in CLASS_NAMES])
    axis.set_ylabel("Class Dice change vs threshold 0.50")
    axis.set_title("Class-wise Improvement Comparison · Highest Mean Dice Candidate")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    return _save_figure(figure, figures_dir, "classwise_improvement_comparison")


def _plot_per_image_distribution(evaluations: Mapping[str, ModelEvaluation], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(8.8, 5.2))
    values: list[list[float]] = []
    labels: list[str] = []
    for model_id, evaluation in evaluations.items():
        details = evaluation.candidates["highest_mean_dice"]
        base = {row["sample_id"]: float(row["dice"]) for row in evaluation.sweeps[_threshold_key(BASELINE_THRESHOLD)].per_image_rows}
        current = {row["sample_id"]: float(row["dice"]) for row in evaluation.sweeps[_threshold_key(details["threshold"])].per_image_rows}
        values.append([current[sample_id] - base[sample_id] for sample_id in base])
        labels.append(f"{model_id} · A")
    try:
        axis.boxplot(values, tick_labels=labels, patch_artist=True, boxprops={"facecolor": "#dbeafe"})
    except TypeError:
        axis.boxplot(values, labels=labels, patch_artist=True, boxprops={"facecolor": "#dbeafe"})
    axis.axhline(0, color="#334155", linewidth=0.8)
    axis.set_ylabel("Per-image Dice change")
    axis.set_title("Per-image Dice Improvement Distribution")
    axis.grid(axis="y", alpha=0.25)
    return _save_figure(figure, figures_dir, "per_image_dice_improvement_distribution")


def _plot_bootstrap_ci(bootstrap_rows: Sequence[Mapping[str, Any]], figures_dir: Path) -> list[str]:
    selected = [row for row in bootstrap_rows if row["candidate_name"] == "highest_mean_dice" and row["scope"] == "overall"]
    figure, axis = plt.subplots(figsize=(8.8, 5.2))
    positions = np.arange(len(selected))
    means = [float(row["delta_mean"]) for row in selected]
    lower = [float(row["delta_mean"]) - float(row["ci_lower"]) for row in selected]
    upper = [float(row["ci_upper"]) - float(row["delta_mean"]) for row in selected]
    axis.errorbar(positions, means, yerr=[lower, upper], fmt="o", capsize=5, color="#0f766e")
    axis.axhline(0, color="#334155", linewidth=0.8)
    axis.set_xticks(positions, [str(row["model_id"]) for row in selected])
    axis.set_ylabel("Candidate Dice improvement vs threshold 0.50")
    axis.set_title("Paired Bootstrap 95% Confidence Interval Plot · Candidate A")
    axis.grid(axis="y", alpha=0.25)
    return _save_figure(figure, figures_dir, "paired_bootstrap_confidence_intervals")


def _overlay_image(image: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    base = np.repeat(np.clip(image, 0, 1)[..., None], 3, axis=2)
    true_positive = target & prediction
    false_positive = ~target & prediction
    false_negative = target & ~prediction
    base[true_positive] = (0.95, 0.85, 0.1)
    base[false_positive] = (0.95, 0.15, 0.15)
    base[false_negative] = (0.15, 0.35, 0.95)
    return base


def _error_map(target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    result = np.zeros((*target.shape, 3), dtype=np.float32)
    result[target & prediction] = (0.1, 0.75, 0.25)
    result[~target & prediction] = (0.95, 0.1, 0.1)
    result[target & ~prediction] = (0.15, 0.3, 0.95)
    return result


def _empty_gallery(figure: Any, axes: np.ndarray, title: str) -> None:
    axes.ravel()[0].text(0.5, 0.5, "No cases matched the deterministic gallery criterion.", ha="center", va="center", color="#64748b")
    axes.ravel()[0].axis("off")
    for axis in axes.ravel()[1:]:
        axis.axis("off")
    figure.suptitle(title, fontsize=14, fontweight="semibold")


def _save_mask_gallery(
    selected: Sequence[tuple[str, ProbabilityRecord, Mapping[str, Any], Mapping[str, Any]]],
    galleries_dir: Path,
    stem: str,
    title: str,
) -> str:
    columns = 8
    rows = max(1, len(selected))
    figure, axes = plt.subplots(rows, columns, figsize=(3.0 * columns, 2.9 * rows), squeeze=False)
    if not selected:
        _empty_gallery(figure, axes, title)
    else:
        labels = ("Original MRI", "Ground Truth", "Probability", "Threshold 0.50", "Candidate", "Overlay", "FP / FN", "Dice Δ")
        for axis in axes.ravel():
            axis.axis("off")
        for row_index, (model_id, record, baseline_metric, candidate_metric) in enumerate(selected):
            base_prediction = record.probability >= BASELINE_THRESHOLD
            candidate_prediction = record.probability >= float(candidate_metric["threshold"])
            panels = (
                (record.image, "gray"),
                (record.target, "Greens"),
                (record.probability, "magma"),
                (base_prediction, "Blues"),
                (candidate_prediction, "Oranges"),
                (_overlay_image(record.image, record.target, candidate_prediction), None),
                (_error_map(record.target, candidate_prediction), None),
            )
            for column, (panel, cmap) in enumerate(panels):
                axis = axes[row_index, column]
                if cmap is None:
                    axis.imshow(panel)
                else:
                    axis.imshow(panel, cmap=cmap, vmin=0, vmax=1)
                axis.set_title(labels[column], fontsize=8)
                axis.axis("off")
            axes[row_index, 7].text(0.5, 0.5, f"{model_id}\n{record.sample_id}\n\nDice 0.50: {float(baseline_metric['dice']):.3f}\nDice cand.: {float(candidate_metric['dice']):.3f}\nΔ: {float(candidate_metric['dice']) - float(baseline_metric['dice']):+.3f}", ha="center", va="center", fontsize=9)
            axes[row_index, 7].set_title(labels[7], fontsize=8)
            axes[row_index, 7].axis("off")
        figure.suptitle(title, fontsize=14, fontweight="semibold")
    galleries_dir.mkdir(parents=True, exist_ok=True)
    path = galleries_dir / f"{stem}.png"
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight", facecolor="#ffffff")
    plt.close(figure)
    return f"galleries/{path.name}"


def _gallery_selection(
    evaluation: ModelEvaluation,
    criterion: str,
    *,
    limit: int = GALLERY_SIZE,
) -> list[tuple[str, ProbabilityRecord, Mapping[str, Any], Mapping[str, Any]]]:
    candidate = evaluation.candidates["highest_mean_dice"]
    candidate_threshold = _threshold_key(candidate["threshold"])
    baseline_rows = {row["sample_id"]: row for row in evaluation.sweeps[_threshold_key(BASELINE_THRESHOLD)].per_image_rows}
    candidate_rows = {row["sample_id"]: row for row in evaluation.sweeps[candidate_threshold].per_image_rows}
    records = {record.sample_id: record for record in evaluation.probability_records}
    items = []
    for sample_id in records:
        base = baseline_rows[sample_id]
        current = candidate_rows[sample_id]
        delta = float(current["dice"]) - float(base["dice"])
        if criterion == "threshold_change":
            key = (-abs(delta), sample_id)
        elif criterion == "overlay":
            key = (-float(current["dice"]), sample_id)
        elif criterion == "glioma_improvement":
            if records[sample_id].class_label != "glioma_tumor":
                continue
            key = (-delta, sample_id)
        elif criterion == "improved":
            if delta <= 0:
                continue
            key = (-delta, sample_id)
        elif criterion == "degraded":
            if delta >= 0:
                continue
            key = (delta, sample_id)
        elif criterion == "empty_recovery":
            if not bool(base["empty_prediction"]) or bool(current["empty_prediction"]):
                continue
            key = (-delta, sample_id)
        else:
            raise OptimizationError(f"Unknown gallery criterion: {criterion}")
        items.append((key, (evaluation.run.identifier, records[sample_id], base, current)))
    items.sort(key=lambda item: item[0])
    return [item[1] for item in items[:limit]]


def _save_galleries(evaluations: Mapping[str, ModelEvaluation], galleries_dir: Path) -> tuple[list[str], JsonDict]:
    paths: list[str] = []
    selection: JsonDict = {}
    for model_id, evaluation in evaluations.items():
        for criterion, stem, title in (
            ("threshold_change", f"threshold_mask_gallery_{model_id.casefold()}", f"{model_id} Threshold Change Mask Gallery · Candidate A"),
            ("overlay", f"threshold_overlay_gallery_{model_id.casefold()}", f"{model_id} Threshold 0.50 vs Candidate Overlay Gallery"),
        ):
            selected = _gallery_selection(evaluation, criterion)
            paths.append(_save_mask_gallery(selected, galleries_dir, stem, title))
            selection[stem] = {"criterion": criterion, "model_id": model_id, "candidate": "highest_mean_dice", "sample_ids": [item[1].sample_id for item in selected], "threshold": evaluation.candidates["highest_mean_dice"]["threshold"]}
    combined_criteria = (
        ("glioma_improvement", "glioma_improvement_gallery", "Glioma Improvement Gallery · Candidate A"),
        ("improved", "improved_cases_gallery", "Improved Cases Gallery · Candidate A"),
        ("degraded", "degraded_cases_gallery", "Degraded Cases Gallery · Candidate A"),
        ("empty_recovery", "empty_prediction_recovery_gallery", "Empty Prediction Recovery Gallery · Candidate A"),
    )
    for criterion, stem, title in combined_criteria:
        selected: list[tuple[str, ProbabilityRecord, Mapping[str, Any], Mapping[str, Any]]] = []
        for evaluation in evaluations.values():
            selected.extend(_gallery_selection(evaluation, criterion, limit=GALLERY_SIZE))
        selected.sort(key=lambda item: (-abs(float(item[3]["dice"]) - float(item[2]["dice"])), item[0], item[1].sample_id))
        selected = selected[:GALLERY_SIZE]
        paths.append(_save_mask_gallery(selected, galleries_dir, stem, title))
        selection[stem] = {"criterion": criterion, "candidate": "highest_mean_dice", "sample_ids": [item[1].sample_id for item in selected], "model_ids": [item[0] for item in selected]}
    return paths, selection


def _safe_report_asset(bundle_root: Path, reference: str) -> Path:
    if not isinstance(reference, str):
        raise OptimizationError("Report image reference must be a string.")
    relative = PurePosixPath(reference)
    if not relative.parts or relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts) or relative.parts[0] not in {"figures", "galleries"} or Path(relative.parts[-1]).suffix.casefold() != ".png":
        raise OptimizationError(f"Report image reference is unsafe: {reference}")
    candidate = bundle_root.joinpath(*relative.parts)
    if candidate.is_symlink() or not candidate.is_file():
        raise OptimizationError(f"Report image is missing or unsafe: {candidate}")
    try:
        candidate.resolve().relative_to(bundle_root.resolve())
    except ValueError as exception:
        raise OptimizationError(f"Report image escapes staging root: {candidate}") from exception
    return candidate


def _data_uri_png(bundle_root: Path, reference: str) -> str:
    candidate = _safe_report_asset(bundle_root, reference)
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(candidate) as opened:
                if opened.format != "PNG" or opened.width * opened.height > MAX_IMAGE_PIXELS:
                    raise OptimizationError(f"Report image is not a bounded PNG: {candidate}")
                opened.verify()
        content = candidate.read_bytes()
    except (UnidentifiedImageError, OSError, ValueError, Warning, Image.DecompressionBombError) as exception:
        raise OptimizationError(f"Could not safely decode report image: {candidate}") from exception
    return "data:image/png;base64," + base64.b64encode(content).decode("ascii")


def _html_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    header_markup = "".join(f"<th>{html.escape(str(header))}</th>" for header in headers)
    body_markup = "".join("<tr>" + "".join(f"<td>{html.escape(_html_value(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{header_markup}</tr></thead><tbody>{body_markup}</tbody></table>"


def render_report(
    summary: Mapping[str, Any],
    figure_paths: Sequence[str],
    gallery_paths: Sequence[str],
    bundle_root: Path,
) -> str:
    image_uris = {reference: _data_uri_png(bundle_root, reference) for reference in (*figure_paths, *gallery_paths) if Path(reference).suffix.casefold() == ".png"}
    figure_by_stem = {Path(reference).stem: uri for reference, uri in image_uris.items() if reference.startswith("figures/")}
    gallery_by_stem = {Path(reference).stem: uri for reference, uri in image_uris.items() if reference.startswith("galleries/")}
    def image(stem: str, alt: str, *, clickable: bool = False) -> str:
        uri = figure_by_stem.get(stem) or gallery_by_stem.get(stem)
        if uri is None:
            raise OptimizationError(f"Report is missing embedded image asset {stem}.")
        image_markup = f'<img class="report-image" src="{html.escape(uri, quote=True)}" alt="{html.escape(alt, quote=True)}" loading="lazy" decoding="async">'
        if not clickable:
            return image_markup
        return f'<a class="image-link" href="{html.escape(uri, quote=True)}" target="_blank" rel="noopener">{image_markup}</a>'
    models = summary.get("models", [])
    candidate_rows: list[list[Any]] = []
    for model in models:
        model_id = model.get("model_id")
        for candidate in model.get("candidates", {}).values():
            candidate_rows.append([model_id, candidate.get("label"), candidate.get("threshold"), candidate.get("overall", {}).get("mean_dice"), candidate.get("overall", {}).get("class_macro_dice"), candidate.get("overall", {}).get("worst_class_dice"), candidate.get("overall", {}).get("class_dice_gap"), candidate.get("overall", {}).get("empty_prediction_rate")])
    baseline_rows = summary.get("baseline_comparison_rows", [])
    baseline_table = [[row.get("model_id"), row.get("candidate_name"), row.get("candidate_threshold"), row.get("delta_mean_dice"), row.get("delta_class_macro_dice"), row.get("delta_worst_class_dice"), row.get("delta_class_dice_gap"), row.get("delta_empty_prediction_rate")] for row in baseline_rows]
    bootstrap_rows = summary.get("bootstrap_rows", [])
    bootstrap_table = [[row.get("model_id"), row.get("candidate_name"), row.get("scope"), row.get("class_label"), row.get("candidate_threshold"), row.get("delta_mean"), row.get("ci_lower"), row.get("ci_upper"), row.get("repetitions")] for row in bootstrap_rows if row.get("candidate_name") == "highest_mean_dice"]
    integrity_json = html.escape(json.dumps(summary.get("integrity_checks", {}), ensure_ascii=False, indent=2), quote=False)
    limitation_text = " ".join(summary.get("limitations", []))
    figure_sections = "".join(
        f"<div class=\"figure-card\"><h3>{html.escape(Path(reference).stem.replace('_', ' ').title())}</h3>{image(Path(reference).stem, Path(reference).stem)}</div>"
        for reference in figure_paths
        if reference.endswith(".png")
    )
    gallery_sections = "".join(
        f"<div class=\"figure-card\"><h3>{html.escape(Path(reference).stem.replace('_', ' ').title())}</h3>{image(Path(reference).stem, Path(reference).stem, clickable=True)}</div>"
        for reference in gallery_paths
        if reference.endswith(".png")
    )
    return f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>NeuroScope-AI · Phase 11.8 Segmentation Threshold Optimization</title>
<style>
:root {{ --navy:#071b35; --teal:#0f766e; --blue:#2563eb; --violet:#7c3aed; --cyan:#0891b2; --amber:#ea580c; --bg:#f5f8fc; --panel:#fff; --line:#d9e3ed; --muted:#64748b; }}
* {{ box-sizing:border-box; }} body {{ margin:0; overflow-x:hidden; color:#17263d; background:var(--bg); font:15px/1.55 -apple-system,BlinkMacSystemFont,\"Segoe UI\",Roboto,Arial,sans-serif; }} header {{ padding:34px max(24px,calc((100vw - 1540px)/2)); color:#fff; background:linear-gradient(120deg,#071b35,#123a5e 60%,#0f766e); border-bottom:4px solid #30b4ac; }} h1 {{ margin:0; font-size:31px; }} header p {{ max-width:1100px; color:#dce9f3; }} main {{ max-width:1540px; margin:auto; padding:26px; }} section {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; box-shadow:0 4px 18px rgba(8,35,63,.06); padding:18px; margin:20px 0; }} h2 {{ color:var(--navy); margin:0 0 9px; }} h3 {{ color:#23405e; margin:8px 0; font-size:16px; }} .notice {{ border-left:5px solid var(--amber); color:#6f4208; }} .metric-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; }} .metric {{ border:1px solid var(--line); border-radius:12px; padding:14px; }} .metric strong {{ display:block; color:var(--navy); font-size:24px; }} .metric span {{ color:var(--muted); font-size:12px; }} .figure-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; align-items:start; min-width:0; max-width:100%; }} .figure-card {{ min-width:0; max-width:100%; overflow:hidden; border:1px solid var(--line); border-radius:12px; padding:10px; background:#fff; }} .figure-card h3 {{ min-width:0; overflow-wrap:anywhere; word-break:break-word; }} .figure-card img {{ display:block; width:100%; max-width:100%; height:auto; object-fit:contain; border-radius:8px; }} .image-link {{ display:block; min-width:0; max-width:100%; overflow:hidden; }} section,main,pre,table {{ min-width:0; max-width:100%; }} table {{ width:100%; border-collapse:collapse; font-size:13px; table-layout:fixed; }} th,td {{ border:1px solid var(--line); padding:7px 8px; text-align:left; vertical-align:top; overflow-wrap:anywhere; word-break:break-word; }} th {{ background:#eef4f9; color:var(--navy); }} pre {{ max-height:420px; overflow:auto; background:#f8fafc; border:1px solid var(--line); border-radius:10px; padding:13px; font-size:12px; }} .muted {{ color:var(--muted); }} .pass {{ color:#0f766e; font-weight:700; }} @media (max-width:900px) {{ .figure-grid {{ grid-template-columns:minmax(0,1fr); }} main {{ padding:18px; }} }} @media (max-width:480px) {{ main {{ padding:12px; }} section {{ padding:13px; }} }}
</style></head><body>
<header><h1>NeuroScope-AI · Phase 11.8 Segmentation Threshold Optimization</h1><p>Validation-only post-hoc threshold analysis for formal S03 and S06 pretrained ResNet34 U-Net checkpoints. No model was retrained, no Test asset was opened, and no final model or threshold was automatically selected.</p></header>
<main>
<section class=\"notice\"><strong>Interpretation boundary.</strong> Thresholds and candidates were selected and evaluated on the same Validation split used for checkpoint selection. The reported improvements are subject to selection bias and must not be interpreted as independent Test performance or confirmatory statistical evidence.</section>
<section><h2>Executive Summary</h2><div class=\"metric-grid\"><article class=\"metric\"><strong>{summary.get('validation_evidence', {}).get('sample_count', '')}</strong><span>Validation samples analyzed</span></article><article class=\"metric\"><strong>{', '.join(str(item.get('model_id')) for item in models)}</strong><span>Formal models evaluated</span></article><article class=\"metric\"><strong>19</strong><span>Thresholds from 0.05 to 0.95</span></article><article class=\"metric\"><strong class=\"pass\">{summary.get('integrity_checks_pass')}</strong><span>Integrity checks passed</span></article></div><p>Candidate summaries are presented for trade-off analysis only. The artifact intentionally records <strong>final_model_selected = false</strong> and <strong>final_threshold_selected = false</strong>.</p></section>
<section><h2>Evaluation Protocol</h2><p>Each model used one sequential Validation inference pass at 256×256 with <code>ExperimentSegmentationDataset</code>, no augmentation, <code>model.eval()</code>, <code>torch.inference_mode()</code>, CUDA FP16 autocast, sigmoid foreground probabilities, and the existing Train-derived tumor-size bins. The probability maps were retained in an in-memory cache and reused for every threshold, bootstrap comparison, and gallery.</p><pre>{html.escape(json.dumps(summary.get('evaluation_protocol', {}), ensure_ascii=False, indent=2))}</pre></section>
<section><h2>Integrity Checks</h2><pre>{integrity_json}</pre></section>
<section><h2>Baseline Equivalence</h2><p>Threshold 0.50 was compared to the Phase 11.7 selected Validation artifacts for manifest fingerprints, IDs/order, counts, resolution, overall metrics, class-wise metrics, size-wise metrics, and per-image metrics with tolerance 1e-4.</p><pre>{html.escape(json.dumps(summary.get('baseline_equivalence', {}), ensure_ascii=False, indent=2))}</pre></section>
<section><h2>Overall Threshold Analysis</h2><div class=\"figure-grid\">{''.join(image(stem, stem) for stem in ('threshold_mean_dice','threshold_mean_iou','threshold_class_macro_dice','threshold_worst_class_dice','threshold_glioma_dice','threshold_class_dice_gap','threshold_empty_prediction_rate','threshold_precision_recall','precision_recall_tradeoff'))}</div></section>
<section><h2>Class-wise Threshold Analysis</h2><div class=\"figure-grid\">{image('threshold_class_dice_heatmap','Threshold class Dice heatmap')}{image('classwise_improvement_comparison','Class-wise improvement comparison')}</div></section>
<section><h2>Size-wise Threshold Analysis</h2><div class=\"figure-grid\">{image('threshold_size_dice_heatmap','Threshold size Dice heatmap')}</div></section>
<section><h2>S03 vs S06 Comparison</h2><div class=\"figure-grid\">{image('s03_vs_s06_threshold_performance','S03 versus S06 performance')}</div></section>
<section><h2>Threshold Selection Candidates</h2>{_html_table(('Model','Candidate','Threshold','Mean Dice','Class Macro Dice','Worst Class Dice','Class Dice Gap','Empty Prediction Rate'), candidate_rows)}</section>
<section><h2>Trade-off Analysis</h2><div class=\"figure-grid\">{image('mean_dice_vs_class_dice_gap_pareto','Mean Dice versus class gap Pareto analysis')}{image('threshold_baseline_candidate_improvement','Baseline versus candidate improvement')}</div><h3>Threshold 0.50 versus candidates</h3>{_html_table(('Model','Candidate','Threshold','Δ Mean Dice','Δ Macro Dice','Δ Worst Class','Δ Class Gap','Δ Empty Rate'), baseline_table)}</section>
<section><h2>Paired Bootstrap Analysis</h2><p>Bootstrap uses paired Validation-image Dice differences, 2000 repetitions by default, a fixed seed, and percentile 95% confidence intervals. Patient-level resampling is unavailable because patient IDs are not present.</p>{_html_table(('Model','Candidate','Scope','Class','Threshold','Δ Mean','CI Lower','CI Upper','Repetitions'), bootstrap_table)}<div class=\"figure-grid\">{image('per_image_dice_improvement_distribution','Per-image Dice improvement distribution')}{image('paired_bootstrap_confidence_intervals','Paired bootstrap confidence intervals')}</div></section>
<section><h2>MRI Visual Comparison</h2><p>Each gallery row can show Original MRI, Ground Truth, Probability Heatmap, Prediction at threshold 0.50, Prediction at Candidate A, Overlay, False Positive/False Negative map, and Dice change. Candidate A is used for visualization only and does not represent a final selection.</p><div class=\"figure-grid\">{gallery_sections}</div></section>
<section><h2>Improved and Degraded Cases</h2><p>Gallery criteria are deterministic and recorded in the summary. Improved and degraded cases are both retained; empty-prediction recovery cases are shown separately when present.</p><pre>{html.escape(json.dumps(summary.get('gallery_selection', {}), ensure_ascii=False, indent=2))}</pre></section>
<section><h2>Limitations</h2><p>{html.escape(limitation_text)}</p></section>
<section><h2>Conclusion</h2><p>The bundle provides threshold-response and model trade-off evidence for S03 and S06. It does not establish a final model, a final threshold, independent generalization, clinical validity, or Test performance.</p></section>
<section><h2>Run Summary</h2><pre>{html.escape(json.dumps(summary, ensure_ascii=False, indent=2))}</pre></section>
</main></body></html>"""


def _resolve_existing_output_directory(value: Path) -> Path:
    """Resolve one completed Phase 11.8 bundle for report-only regeneration."""
    output = _resolve_existing_path(value, "existing threshold optimization output", directory=True, root=SEGMENTATION_DIR)
    if output.parent.name != "threshold_optimization" or output.parent.parent != SEGMENTATION_DIR.resolve():
        raise OptimizationError(
            "Existing threshold optimization output must be reports/segmentation/threshold_optimization/<directory>."
        )
    return output


def regenerate_report(output_dir: Path) -> Path:
    """Rebuild only the HTML from an existing completed Phase 11.8 bundle.

    This path intentionally reads the stored summary, integrity report, and
    existing PNG/SVG assets. It never loads a checkpoint, manifest pair, model,
    or GPU and never recomputes metrics or bootstrap results.
    """
    output = _resolve_existing_output_directory(output_dir)
    summary = _read_json(output / "threshold_optimization_summary.json", "existing threshold optimization summary")
    config = _read_json(output / "threshold_optimization_config.json", "existing threshold optimization config")
    integrity = _read_json(output / "evaluation_integrity_checks.json", "existing threshold optimization integrity checks")
    if summary.get("report_version") != REPORT_VERSION or config.get("report_version") != REPORT_VERSION:
        raise OptimizationError("Existing output is not a Phase 11.8 threshold optimization bundle.")
    if summary.get("status") != "completed_validation_only" or integrity.get("overall_pass") is not True:
        raise OptimizationError("Existing Phase 11.8 output is not a completed bundle with passing integrity checks.")
    figure_paths = summary.get("figures")
    gallery_paths = summary.get("galleries")
    if not isinstance(figure_paths, list) or not isinstance(gallery_paths, list):
        raise OptimizationError("Existing Phase 11.8 summary does not contain figure and gallery asset lists.")
    report_html = render_report(summary, [str(path) for path in figure_paths], [str(path) for path in gallery_paths], output)
    report_path = output / "threshold_optimization_report.html"
    _write_text(report_path, report_html)
    return report_path


def _build_baseline_comparison_rows(evaluations: Mapping[str, ModelEvaluation]) -> list[JsonDict]:
    rows: list[JsonDict] = []
    for model_id, evaluation in evaluations.items():
        for candidate_name, details in evaluation.candidates.items():
            row: JsonDict = {"model_id": model_id, "candidate_name": candidate_name, "baseline_threshold": BASELINE_THRESHOLD, "candidate_threshold": details["threshold"]}
            baseline_metrics = details["threshold_0_50"]
            candidate_metrics = details["overall"]
            for field in ANALYSIS_METRIC_FIELDS:
                row[f"baseline_{field}"] = baseline_metrics[field]
                row[f"candidate_{field}"] = candidate_metrics[field]
                row[f"delta_{field}"] = details["delta_vs_threshold_0_50"][field]
            rows.append(row)
    return rows


def _build_integrity_report(
    *,
    output_absent: bool,
    inputs: experiment.ExperimentInputs,
    validation_samples: Sequence[segmentation_eda.ActiveSample],
    runs: Mapping[str, ModelArtifact],
    inference_checks: Mapping[str, Any],
    equivalence: Mapping[str, Any],
    bootstrap_repetitions: int,
    bootstrap_seed: int,
) -> JsonDict:
    validation_ids = tuple(sample.sample_id for sample in validation_samples)
    class_counts = dict(Counter(sample.class_label for sample in validation_samples))
    model_checks = {
        model_id: {
            "source_directory": segmentation_eda.project_relative(run.directory),
            "reference_directory": segmentation_eda.project_relative(run.reference.source_directory),
            "reference_files": list(run.reference.source_files),
            "checkpoint": _artifact_fingerprint(run.checkpoint_path, f"{model_id} best_model.pt"),
            "manifest_fingerprints_match_current": _same_mapping(run.manifest_fingerprints, inputs.baseline_inputs.manifest_fingerprints),
            "smoke_test_excluded": run.config["training"].get("smoke_test") is False and run.summary.get("smoke_test") is False,
            "test_evaluation_absent": run.summary["test_evaluation"].get("performed") is False,
            "pretrained_resnet34_256": run.model_name == "resnet34_unet" and run.pretrained_encoder and run.input_resolution == COMMON_RESOLUTION,
        }
        for model_id, run in runs.items()
    }
    checks: JsonDict = {
        "output_directory_absent_before_run": output_absent,
        "scope": {
            "validation_only": True,
            "test_images_masks_loaded": False,
            "test_inference_performed": False,
            "model_retraining_performed": False,
            "existing_artifacts_modified": False,
            "existing_artifacts_overwritten": False,
        },
        "manifest": {
            "fingerprints": dict(inputs.baseline_inputs.manifest_fingerprints),
            "validation_sample_count": len(validation_samples),
            "expected_validation_sample_count": EXPECTED_VALIDATION_COUNT,
            "validation_ids_unique": len(set(validation_ids)) == len(validation_ids),
            "validation_ids_sha256": _path_hash(validation_ids),
            "class_counts": class_counts,
            "size_bin_definition_source": "Train-only current manifest",
        },
        "models": model_checks,
        "inference": dict(inference_checks),
        "baseline_equivalence": dict(equivalence),
        "probability_cache": {
            "mode": "in_memory",
            "one_full_inference_pass_per_model": True,
            "threshold_sweeps_reused_probability_maps": True,
            "checkpoint_and_manifest_fingerprints_verified_before_inference": True,
            "cross_invocation_cache_reuse": False,
        },
        "bootstrap": {"repetitions": bootstrap_repetitions, "seed": bootstrap_seed, "confidence_level": 0.95, "unit": "Validation image"},
        "warnings": [
            "Threshold selection and improvement estimation use the same Validation split and therefore have selection-bias risk.",
            "Bootstrap resamples Validation images because patient identifiers are unavailable.",
        ],
    }
    checks["overall_pass"] = bool(
        output_absent
        and len(validation_samples) == EXPECTED_VALIDATION_COUNT
        and len(set(validation_ids)) == EXPECTED_VALIDATION_COUNT
        and all(
            bool(check.get("manifest_fingerprints_match_current"))
            and bool(check.get("smoke_test_excluded"))
            and bool(check.get("test_evaluation_absent"))
            and bool(check.get("pretrained_resnet34_256"))
            for check in model_checks.values()
        )
        and all(bool(item.get("sample_id_order_verified")) and bool(item.get("torch_inference_mode_applied")) for item in inference_checks.values())
        and all(bool(item.get("matches")) for item in equivalence.values())
    )
    return checks


def _build_summary(
    *,
    args: argparse.Namespace,
    inputs: experiment.ExperimentInputs,
    validation_samples: Sequence[segmentation_eda.ActiveSample],
    evaluations: Mapping[str, ModelEvaluation],
    equivalence: Mapping[str, Any],
    integrity: Mapping[str, Any],
    bootstrap_rows: Sequence[Mapping[str, Any]],
    figure_paths: Sequence[str],
    gallery_paths: Sequence[str],
    gallery_selection: Mapping[str, Any],
    baseline_comparison_rows: Sequence[Mapping[str, Any]],
) -> JsonDict:
    return {
        "schema_version": "1.0",
        "report_version": REPORT_VERSION,
        "phase": PHASE,
        "status": "completed_validation_only",
        "generated_at_utc": utc_now(),
        "final_model_selected": False,
        "final_threshold_selected": False,
        "evaluation_protocol": {
            "scope": "Validation_only",
            "validation_sample_count": len(validation_samples),
            "metric_output_resolution": COMMON_RESOLUTION,
            "models": ["S03", "S06"],
            "model_retraining_performed": False,
            "test_images_masks_loaded": False,
            "test_inference_or_evaluation_performed": False,
            "checkpoint": "existing best_model.pt only",
            "preprocessing": "ExperimentSegmentationDataset, Validation, augment=False, image bilinear antialias resize, mask nearest-neighbor resize and mask > 0",
            "logit_processing": "model output logits -> float32 sigmoid -> foreground probability map",
            "threshold_grid": list(THRESHOLDS),
            "baseline_threshold": BASELINE_THRESHOLD,
            "metric_definition_source": "train_segmentation_unet_baseline.per_image_metrics and summarize_metrics, reproduced with explicit threshold",
            "empty_mask_policy": {
                "dice_iou_both_empty": 1.0,
                "dice_iou_one_sided_empty": 0.0,
                "precision_empty_prediction": "1 only when ground truth is empty",
                "recall_empty_ground_truth": "1 only when prediction is empty",
                "specificity_no_negative_truth": "1 when false positives are zero, otherwise 0",
            },
        },
        "inputs": {
            "manifest_directory": segmentation_eda.project_relative(inputs.baseline_inputs.manifest_dir),
            "pairs_directory": segmentation_eda.project_relative(inputs.baseline_inputs.pairs_dir),
            "phase117_comparison_directory": segmentation_eda.project_relative(args.comparison_dir),
            "manifest_fingerprints": dict(inputs.baseline_inputs.manifest_fingerprints),
            "validation_ids_sha256": _path_hash(tuple(sample.sample_id for sample in validation_samples)),
            "validation_class_counts": dict(Counter(sample.class_label for sample in validation_samples)),
            "train_derived_size_bin_definition": dict(inputs.baseline_inputs.size_bin_metadata),
        },
        "models": [
            {
                "model_id": model_id,
                "experiment_id": evaluation.run.experiment_id,
                "source_directory": segmentation_eda.project_relative(evaluation.run.directory),
                "checkpoint": segmentation_eda.project_relative(evaluation.run.checkpoint_path),
                "phase117_reference_directory": segmentation_eda.project_relative(evaluation.run.reference.source_directory),
                "phase117_reference_files": list(evaluation.run.reference.source_files),
                "model_name": evaluation.run.model_name,
                "pretrained_encoder": evaluation.run.pretrained_encoder,
                "sampling_policy": evaluation.run.config["training"]["sampling"].get("policy"),
                "input_resolution": evaluation.run.input_resolution,
                "metric_output_resolution": COMMON_RESOLUTION,
                "probability_cache_sample_count": len(evaluation.probability_records),
                "candidates": evaluation.candidates,
            }
            for model_id, evaluation in evaluations.items()
        ],
        "validation_evidence": {"sample_count": len(validation_samples), "sample_ids": [sample.sample_id for sample in validation_samples], "class_counts": dict(Counter(sample.class_label for sample in validation_samples))},
        "baseline_equivalence": dict(equivalence),
        "integrity_checks": dict(integrity),
        "integrity_checks_pass": bool(integrity.get("overall_pass")),
        "bootstrap": {"repetitions": args.bootstrap_repetitions, "seed": args.bootstrap_seed, "confidence_level": 0.95, "rows": len(bootstrap_rows), "selection_bias_warning": True},
        "bootstrap_rows": list(bootstrap_rows),
        "baseline_comparison_rows": list(baseline_comparison_rows),
        "gallery_selection": dict(gallery_selection),
        "figures": list(figure_paths),
        "galleries": list(gallery_paths),
        "artifacts": [
            "threshold_optimization_config.json",
            "evaluation_integrity_checks.json",
            "threshold_metrics.csv",
            "classwise_threshold_metrics.csv",
            "sizewise_threshold_metrics.csv",
            "per_image_threshold_metrics.csv",
            "threshold_selection_candidates.json",
            "threshold_baseline_comparison.csv",
            "paired_bootstrap_results.csv",
            "threshold_optimization_summary.json",
            "threshold_optimization_report.html",
            "figures/",
            "galleries/",
        ],
        "limitations": [
            "Thresholds and candidates are selected on the same Validation split used for checkpoint selection; improvement estimates have selection-bias risk.",
            "This stage does not use Test images, masks, predictions, or metrics.",
            "Paired bootstrap resamples Validation images rather than patients because patient identifiers are unavailable.",
            "No final model or global threshold is automatically selected. Candidate A is used for visual comparison only.",
            "Threshold optimization does not establish calibration, independent generalization, clinical utility, or confirmatory significance.",
            "Probability maps are retained in memory for this run and are not persisted as a cross-run cache.",
        ],
    }


def _write_staged_bundle(
    staging: Path,
    *,
    args: argparse.Namespace,
    inputs: experiment.ExperimentInputs,
    validation_samples: Sequence[segmentation_eda.ActiveSample],
    evaluations: Mapping[str, ModelEvaluation],
    equivalence: Mapping[str, Any],
    integrity: Mapping[str, Any],
    figure_paths: Sequence[str],
    gallery_paths: Sequence[str],
    gallery_selection: Mapping[str, Any],
    bootstrap_rows: Sequence[Mapping[str, Any]],
    baseline_comparison_rows: Sequence[Mapping[str, Any]],
) -> None:
    config_payload = {
        "schema_version": "1.0",
        "phase": PHASE,
        "report_version": REPORT_VERSION,
        "created_at_utc": utc_now(),
        "cli": {key: value for key, value in vars(args).items()},
        "models": {model_id: {"directory": segmentation_eda.project_relative(evaluation.run.directory), "checkpoint": segmentation_eda.project_relative(evaluation.run.checkpoint_path), "experiment_id": evaluation.run.experiment_id} for model_id, evaluation in evaluations.items()},
        "manifest": {"directory": segmentation_eda.project_relative(inputs.baseline_inputs.manifest_dir), "pairs_directory": segmentation_eda.project_relative(inputs.baseline_inputs.pairs_dir), "fingerprints": dict(inputs.baseline_inputs.manifest_fingerprints), "validation_count": len(validation_samples), "validation_ids_sha256": _path_hash(tuple(sample.sample_id for sample in validation_samples))},
        "evaluation": {"resolution": COMMON_RESOLUTION, "thresholds": list(THRESHOLDS), "baseline_threshold": BASELINE_THRESHOLD, "probability_cache": "in_memory_single_pass_per_model", "no_test_access": True, "retraining": False},
        "metrics": {"source": "Phase 11.5 baseline metric rules reproduced with explicit threshold", "comparison_tolerance": COMPARISON_TOLERANCE, "empty_mask_policy": "both-empty Dice/IoU=1; one-sided Dice/IoU=0; explicit precision/recall/specificity rules"},
        "bootstrap": {"repetitions": args.bootstrap_repetitions, "seed": args.bootstrap_seed, "confidence_level": 0.95, "unit": "Validation image"},
        "publication": {"existing_artifacts_modified": False, "existing_artifacts_overwritten": False, "final_model_selected": False, "final_threshold_selected": False},
    }
    selection_payload = {
        "schema_version": "1.0",
        "phase": PHASE,
        "final_model_selected": False,
        "final_threshold_selected": False,
        "tie_break_rule": "Optimize the named primary metric; ties choose the threshold closest to 0.50, then the lower threshold.",
        "models": {model_id: {"visualization_candidate": "highest_mean_dice", "candidates": evaluation.candidates} for model_id, evaluation in evaluations.items()},
    }
    threshold_rows = [_overall_csv_row(evaluation.sweeps[_threshold_key(threshold)].overall) for evaluation in evaluations.values() for threshold in THRESHOLDS]
    class_rows = [row for evaluation in evaluations.values() for row in _class_csv_rows(evaluation)]
    size_rows = [row for evaluation in evaluations.values() for row in _size_csv_rows(evaluation)]
    per_image_rows = [row for evaluation in evaluations.values() for row in _per_image_csv_rows(evaluation)]
    _write_json(staging / "threshold_optimization_config.json", config_payload)
    _write_json(staging / "evaluation_integrity_checks.json", integrity)
    _write_csv(staging / "threshold_metrics.csv", THRESHOLD_METRIC_FIELDS, threshold_rows)
    _write_csv(staging / "classwise_threshold_metrics.csv", CLASSWISE_THRESHOLD_FIELDS, class_rows)
    _write_csv(staging / "sizewise_threshold_metrics.csv", SIZEWISE_THRESHOLD_FIELDS, size_rows)
    _write_csv(staging / "per_image_threshold_metrics.csv", PER_IMAGE_THRESHOLD_FIELDS, per_image_rows)
    _write_json(staging / "threshold_selection_candidates.json", selection_payload)
    _write_csv(staging / "threshold_baseline_comparison.csv", BASELINE_COMPARISON_FIELDS, baseline_comparison_rows)
    _write_csv(staging / "paired_bootstrap_results.csv", BOOTSTRAP_FIELDS, bootstrap_rows)
    summary = _build_summary(
        args=args,
        inputs=inputs,
        validation_samples=validation_samples,
        evaluations=evaluations,
        equivalence=equivalence,
        integrity=integrity,
        bootstrap_rows=bootstrap_rows,
        figure_paths=figure_paths,
        gallery_paths=gallery_paths,
        gallery_selection=gallery_selection,
        baseline_comparison_rows=baseline_comparison_rows,
    )
    _write_json(staging / "threshold_optimization_summary.json", summary)
    _write_text(staging / "threshold_optimization_report.html", render_report(summary, figure_paths, gallery_paths, staging))
    expected = {
        "threshold_optimization_config.json",
        "evaluation_integrity_checks.json",
        "threshold_metrics.csv",
        "classwise_threshold_metrics.csv",
        "sizewise_threshold_metrics.csv",
        "per_image_threshold_metrics.csv",
        "threshold_selection_candidates.json",
        "threshold_baseline_comparison.csv",
        "paired_bootstrap_results.csv",
        "threshold_optimization_summary.json",
        "threshold_optimization_report.html",
        "figures",
        "galleries",
    }
    actual = {item.name for item in staging.iterdir()}
    if actual != expected:
        raise OptimizationError(f"Unexpected staged Phase 11.8 output set: expected={sorted(expected)}, found={sorted(actual)}")


def run_optimization(args: argparse.Namespace) -> Path:
    output_dir = _resolve_output_directory(args.output_dir)
    output_absent = not output_dir.exists()
    if BASELINE_THRESHOLD not in THRESHOLDS or len(THRESHOLDS) != 19:
        raise OptimizationError("The fixed threshold grid must contain 19 values and include 0.50.")
    if args.bootstrap_repetitions < 1 or args.bootstrap_seed < 0:
        raise OptimizationError("Bootstrap repetitions must be positive and the seed must be nonnegative.")
    training_dir = _resolve_existing_path(args.training_dir, "segmentation training artifact directory", directory=True, root=SEGMENTATION_DIR)
    manifest_dir = _resolve_existing_path(args.manifest_dir, "segmentation final manifest directory", directory=True, root=SEGMENTATION_DIR)
    pairs_dir = _resolve_existing_path(args.pairs_dir, "segmentation pairs directory", directory=True, root=PROJECT_ROOT)
    comparison_dir = _resolve_existing_path(args.comparison_dir, "Phase 11.7 comparison directory", directory=True, root=SEGMENTATION_DIR)
    args.training_dir = training_dir
    args.manifest_dir = manifest_dir
    args.pairs_dir = pairs_dir
    args.comparison_dir = comparison_dir
    args.output_dir = output_dir
    try:
        inputs = experiment.validate_inputs(manifest_dir, pairs_dir, COMMON_RESOLUTION)
    except (experiment.SegmentationExperimentError, baseline.SegmentationTrainingError, segmentation_eda.SegmentationEdaError) as exception:
        raise OptimizationError(f"Could not validate the current final manifest and Validation preprocessing: {exception}") from exception
    validation_samples = tuple(inputs.baseline_inputs.samples_by_split["Validation"])
    validation_ids = tuple(sample.sample_id for sample in validation_samples)
    if len(validation_samples) != EXPECTED_VALIDATION_COUNT or len(set(validation_ids)) != EXPECTED_VALIDATION_COUNT:
        raise OptimizationError(f"Current final manifest must contain exactly {EXPECTED_VALIDATION_COUNT} unique Validation samples.")
    expected_class_counts = Counter(sample.class_label for sample in validation_samples)
    if set(expected_class_counts) != set(CLASS_NAMES):
        raise OptimizationError("Current Validation split does not cover all approved tumor classes.")
    directories = {
        "S03": _resolve_model_directory(args.s03_dir, "S03", training_dir),
        "S06": _resolve_model_directory(args.s06_dir, "S06", training_dir),
    }
    runs: dict[str, ModelArtifact] = {}
    for model_id, directory in directories.items():
        config = _read_json(directory / "training_config.json", f"{model_id} training_config.json")
        summary = _read_json(directory / "training_summary.json", f"{model_id} training_summary.json")
        reference = _reference_from_phase117(model_id, directory, comparison_dir)
        runs[model_id] = _validate_formal_run(model_id, directory, config, summary, inputs, reference)
    device = experiment.require_cuda()
    inference_checks: dict[str, JsonDict] = {}
    evaluations: dict[str, ModelEvaluation] = {}
    for model_id in ("S03", "S06"):
        run = runs[model_id]
        model = _load_model_checkpoint(run, device)
        try:
            probability_records, inference_check = _collect_probability_maps(
                run,
                model,
                inputs,
                validation_samples,
                device,
                batch_size_override=args.batch_size,
                num_workers_override=args.num_workers,
            )
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        inference_checks[model_id] = inference_check
        sweeps = {_threshold_key(threshold): _evaluate_threshold(model_id, probability_records, threshold) for threshold in THRESHOLDS}
        evaluation = ModelEvaluation(run=run, probability_records=probability_records, sweeps=sweeps, candidates={})
        evaluation.candidates = _build_candidate_map(evaluation)
        evaluations[model_id] = evaluation
    equivalence = {model_id: _baseline_equivalence(evaluation, runs[model_id], inputs) for model_id, evaluation in evaluations.items()}
    if not all(bool(check.get("matches")) for check in equivalence.values()):
        details = {"baseline_equivalence": equivalence, "reason": "Threshold 0.50 did not reproduce the Phase 11.7 selected Validation artifacts within 1e-4."}
        LOGGER.error("Phase 11.8 baseline equivalence failed: %s", json.dumps(_json_safe(details), ensure_ascii=False, indent=2))
        raise OptimizationError("Baseline equivalence failed; threshold selection and publication were stopped.", details=details)
    bootstrap_rows = [row for evaluation in evaluations.values() for row in _bootstrap_rows(evaluation, args.bootstrap_repetitions, args.bootstrap_seed)]
    figure_paths: list[str] = []
    figures_dir = Path(tempfile.mkdtemp(prefix=".threshold_figures_"))
    try:
        metric_specs = (
            ("mean_dice", "Threshold vs Mean Dice", "Mean per-image Dice", "threshold_mean_dice"),
            ("mean_iou", "Threshold vs Mean IoU", "Mean per-image IoU", "threshold_mean_iou"),
            ("class_macro_dice", "Threshold vs Class Macro Dice", "Class Macro Dice", "threshold_class_macro_dice"),
            ("worst_class_dice", "Threshold vs Worst Class Dice", "Worst Class Dice", "threshold_worst_class_dice"),
            ("glioma_dice", "Threshold vs Glioma Dice", "Glioma Dice", "threshold_glioma_dice"),
            ("class_dice_gap", "Threshold vs Class Dice Gap", "Class Dice Gap", "threshold_class_dice_gap"),
            ("empty_prediction_rate", "Threshold vs Empty Prediction Rate", "Empty Prediction Rate", "threshold_empty_prediction_rate"),
        )
        for field, title, ylabel, stem in metric_specs:
            figure_paths.extend(_plot_threshold_metric(evaluations, field, title, ylabel, stem, figures_dir))
        figure_paths.extend(_plot_precision_recall(evaluations, figures_dir))
        figure_paths.extend(_plot_pr_tradeoff(evaluations, figures_dir))
        figure_paths.extend(_plot_class_heatmap(evaluations, figures_dir))
        figure_paths.extend(_plot_size_heatmap(evaluations, figures_dir))
        figure_paths.extend(_plot_pareto(evaluations, figures_dir))
        figure_paths.extend(_plot_model_comparison(evaluations, figures_dir))
        figure_paths.extend(_plot_candidate_improvement(evaluations, figures_dir))
        figure_paths.extend(_plot_classwise_improvement(evaluations, figures_dir))
        figure_paths.extend(_plot_per_image_distribution(evaluations, figures_dir))
        figure_paths.extend(_plot_bootstrap_ci(bootstrap_rows, figures_dir))
        galleries_dir = Path(tempfile.mkdtemp(prefix=".threshold_galleries_"))
        gallery_paths, gallery_selection = _save_galleries(evaluations, galleries_dir)
        output_parent = output_dir.parent
        output_parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".threshold_optimization_v1_", dir=output_parent))
        try:
            shutil.copytree(figures_dir, staging / "figures")
            shutil.copytree(galleries_dir, staging / "galleries")
            integrity = _build_integrity_report(
                output_absent=output_absent,
                inputs=inputs,
                validation_samples=validation_samples,
                runs=runs,
                inference_checks=inference_checks,
                equivalence=equivalence,
                bootstrap_repetitions=args.bootstrap_repetitions,
                bootstrap_seed=args.bootstrap_seed,
            )
            if not integrity["overall_pass"]:
                raise OptimizationError("Phase 11.8 integrity checks did not pass; no output bundle was published.", details=integrity)
            baseline_comparison_rows = _build_baseline_comparison_rows(evaluations)
            _write_staged_bundle(
                staging,
                args=args,
                inputs=inputs,
                validation_samples=validation_samples,
                evaluations=evaluations,
                equivalence=equivalence,
                integrity=integrity,
                figure_paths=figure_paths,
                gallery_paths=gallery_paths,
                gallery_selection=gallery_selection,
                bootstrap_rows=bootstrap_rows,
                baseline_comparison_rows=baseline_comparison_rows,
            )
            if output_dir.exists():
                raise OptimizationError(f"Phase 11.8 output appeared during execution; refusing to overwrite: {output_dir}")
            staging.replace(output_dir)
            staging = Path()
        finally:
            if staging != Path():
                shutil.rmtree(staging, ignore_errors=True)
        return output_dir
    finally:
        shutil.rmtree(figures_dir, ignore_errors=True)
        if "galleries_dir" in locals():
            shutil.rmtree(galleries_dir, ignore_errors=True)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize segmentation probability thresholds for formal Phase 11.8 S03 and S06 Validation checkpoints without retraining.")
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR, help="Phase 11.6 training artifact directory; S03/S06 are discovered by metadata when explicit paths are omitted.")
    parser.add_argument("--s03-dir", type=Path, default=None, help="Optional explicit formal S03 training artifact directory.")
    parser.add_argument("--s06-dir", type=Path, default=None, help="Optional explicit formal S06 custom-run artifact directory.")
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--pairs-dir", type=Path, default=DEFAULT_PAIRS_DIR)
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON_DIR, help="Completed Phase 11.7 comparison bundle used for threshold-0.50 equivalence.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=None, help="Optional inference batch-size override; otherwise each formal training_config value is reused.")
    parser.add_argument("--num-workers", type=int, default=None, help="Optional DataLoader worker override; otherwise each formal training_config value is reused.")
    parser.add_argument("--bootstrap-repetitions", type=int, default=BOOTSTRAP_REPETITIONS)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--report-only", action="store_true", help="Regenerate only threshold_optimization_report.html from an existing completed output bundle; do not run inference or recompute metrics.")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be nonnegative.")
    if args.bootstrap_repetitions < 1:
        parser.error("--bootstrap-repetitions must be positive.")
    if args.bootstrap_seed < 0:
        parser.error("--bootstrap-seed must be nonnegative.")
    return args


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        if args.report_only:
            report = regenerate_report(args.output_dir)
            LOGGER.info("Phase 11.8 HTML report regenerated without inference: %s", report)
            return 0
        final_dataset.ensure_sagemaker_runtime()
        output = run_optimization(args)
    except (OptimizationError, final_dataset.FinalDatasetError, experiment.SegmentationExperimentError, baseline.SegmentationTrainingError, segmentation_eda.SegmentationEdaError, OSError, ValueError, RuntimeError, csv.Error, json.JSONDecodeError) as exception:
        if isinstance(exception, OptimizationError) and exception.details:
            LOGGER.error("Phase 11.8 details: %s", json.dumps(_json_safe(exception.details), ensure_ascii=False, indent=2))
        LOGGER.error("Phase 11.8 threshold optimization did not complete: %s", exception)
        return 2
    LOGGER.info("Phase 11.8 threshold optimization created: %s", output)
    LOGGER.info("Only Validation images and masks were loaded; Test assets were not opened, inferred, or evaluated.")
    LOGGER.info("No final model or final threshold was selected automatically.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
