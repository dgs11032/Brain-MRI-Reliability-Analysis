#!/usr/bin/env python3
"""Compare Phase 11.5/11.6 segmentation experiments from existing artifacts.

This is an artifact-only, Validation-only comparison stage.  It reads JSON and
CSV reports produced by the segmentation training and common-resolution
re-evaluation stages.  It never loads images, masks, manifests, checkpoints,
or model code, and it never performs GPU inference.

The comparison uses 256x256 metric output resolution for every experiment.
The S05 general-comparison rows come only from the corrected common-resolution
recheck.  The old direct-input common-resolution result is retained only for
the S05 resolution-robustness analysis.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import logging
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
SEGMENTATION_DIR = REPORTS_DIR / "segmentation"
TRAINING_DIR = SEGMENTATION_DIR / "training"
DEFAULT_OUTPUT_DIR = SEGMENTATION_DIR / "comparison" / "experiment_comparison_v1"
COMMON_RESOLUTION = 256
COMPARISON_TOLERANCE = 1e-4
BOOTSTRAP_REPETITIONS = 2000
BOOTSTRAP_SEED = 20261125
FIGURE_DPI = 300

CLASS_NAMES = ("glioma_tumor", "meningioma_tumor", "pituitary_tumor")
SIZE_BINS = ("small", "medium", "large")
EXPECTED_EXPERIMENTS = ("S00", "S01", "S02", "S03", "S04", "S05", "S06")
CLASSWISE_FIELDS = (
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
SIZEWISE_FIELDS = (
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
COMMON_CLASSWISE_FIELDS = (*CLASSWISE_FIELDS, "evaluation_image_size", "evaluation_scope")
PREDICTION_FIELDS = (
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
HISTORY_BASE_FIELDS = (
    "epoch",
    "validation_mean_dice",
    "validation_mean_iou",
    "epoch_duration_seconds",
    "peak_gpu_memory_mb",
)
HISTORY_ADVANCED_FIELDS = (
    "validation_class_macro_dice",
    "validation_glioma_dice",
)
RAW_METRIC_FIELDS = (
    "mean_dice",
    "mean_iou",
    "mean_precision",
    "mean_recall",
    "mean_specificity",
    "mean_pixel_accuracy",
    "empty_prediction_rate",
)
INTEGRATED_METRIC_FIELDS = (
    "mean_dice",
    "mean_iou",
    "class_macro_dice",
    "class_macro_iou",
    "precision",
    "recall",
    "specificity",
    "pixel_accuracy",
    "worst_class_dice",
    "class_dice_gap",
    "empty_prediction_rate",
    "glioma_dice",
)
RESOLUTION_COMPARISON_FIELDS = (
    "method",
    "model_input_resolution",
    "metric_output_resolution",
    "mean_dice",
    "mean_iou",
    "mean_precision",
    "mean_recall",
    "mean_specificity",
    "mean_pixel_accuracy",
    "empty_prediction_rate",
    "sample_count",
    "source",
    "matches_saved_artifact",
)

LOGGER = logging.getLogger("neuroscope.compare_segmentation_experiments")
JsonDict = dict[str, Any]


class ComparisonError(RuntimeError):
    """Raised when comparison provenance or artifact integrity is insufficient."""


@dataclass
class ExperimentArtifact:
    identifier: str
    display_name: str
    directory: Path
    evaluation_directory: Path
    config: JsonDict
    summary: JsonDict
    history: list[JsonDict]
    predictions: list[JsonDict]
    class_rows: list[JsonDict]
    size_rows: list[JsonDict]
    raw_metrics: JsonDict
    metrics: JsonDict
    evaluation_method: str
    evaluation_scope: str
    input_resolution: int
    metric_output_resolution: int
    model_name: str
    sampling_policy: str
    loss_name: str
    pretrained_encoder: bool
    parameter_counts: JsonDict
    best_epoch: int | None
    completed_epochs: int | None
    training_time_seconds: float | None
    validation_inference_seconds: float | None
    peak_gpu_memory_mb: float | None
    source_files: list[str]
    integrity: JsonDict
    resolution_analysis: JsonDict | None = None
    s03_equivalence: JsonDict | None = None


DISPLAY_NAMES = {
    "S00": "S00 · U-Net Baseline",
    "S01": "S01 · Class-balanced Sampling",
    "S02": "S02 · Focal Dice Loss",
    "S03": "S03 · Pretrained ResNet34 U-Net",
    "S04": "S04 · Attention U-Net",
    "S05": "S05 · U-Net 512×512",
    "S06": "S06 · ResNet34 U-Net + Class-balanced Sampling",
}

SHORT_NAMES = {
    "S00": "S00 Baseline",
    "S01": "S01 Sampling",
    "S02": "S02 Focal Dice",
    "S03": "S03 ResNet34",
    "S04": "S04 Attention",
    "S05": "S05 512",
    "S06": "S06 ResNet34 + Sampling",
}

COLORS = {
    "S00": "#64748b",
    "S01": "#0f766e",
    "S02": "#2563eb",
    "S03": "#7c3aed",
    "S04": "#ea580c",
    "S05": "#be123c",
    "S06": "#0891b2",
}
CLASS_COLORS = {
    "glioma_tumor": "#2563eb",
    "meningioma_tumor": "#ea580c",
    "pituitary_tumor": "#7c3aed",
}


# ---------------------------------------------------------------------------
# Safe artifact access and type normalization
# ---------------------------------------------------------------------------


def project_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _assert_no_symlink_components(path: Path, label: str) -> None:
    candidate = Path(path)
    try:
        relative = candidate.absolute().relative_to(PROJECT_ROOT.absolute())
    except ValueError as exception:
        raise ComparisonError(f"{label} must remain inside the project workspace: {candidate}") from exception
    current = PROJECT_ROOT
    for component in relative.parts:
        current = current / component
        if current.is_symlink():
            raise ComparisonError(f"{label} contains a symlink component: {current}")


def resolve_path(value: Path, label: str, *, must_exist: bool, root: Path | None = None) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    _assert_no_symlink_components(candidate, label)
    resolved = candidate.resolve()
    if root is not None:
        root_resolved = Path(root).resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exception:
            raise ComparisonError(f"{label} must remain below {root_resolved}: {resolved}") from exception
    if must_exist and not resolved.exists():
        raise ComparisonError(f"{label} does not exist: {resolved}")
    return resolved


def require_regular_file(path: Path, label: str) -> Path:
    candidate = Path(path)
    _assert_no_symlink_components(candidate, label)
    if candidate.is_symlink() or not candidate.is_file():
        raise ComparisonError(f"{label} must be a regular non-symlink file: {candidate}")
    return candidate


def require_directory(path: Path, label: str) -> Path:
    candidate = Path(path)
    _assert_no_symlink_components(candidate, label)
    if candidate.is_symlink() or not candidate.is_dir():
        raise ComparisonError(f"{label} must be a regular non-symlink directory: {candidate}")
    return candidate


def read_json(path: Path, label: str) -> JsonDict:
    candidate = require_regular_file(path, label)
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exception:
        raise ComparisonError(f"Could not read {label}: {exception}") from exception
    if not isinstance(value, Mapping):
        raise ComparisonError(f"{label} must contain a JSON object.")
    return dict(value)


def read_csv_exact(path: Path, fields: Sequence[str], label: str) -> list[JsonDict]:
    candidate = require_regular_file(path, label)
    try:
        with candidate.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != list(fields):
                raise ComparisonError(
                    f"{label} schema mismatch: expected {list(fields)}, found {reader.fieldnames}."
                )
            rows: list[JsonDict] = []
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise ComparisonError(f"{label} row {row_number} contains extra fields.")
                rows.append({field: row.get(field, "") for field in fields})
            return rows
    except csv.Error as exception:
        raise ComparisonError(f"Could not parse {label}: {exception}") from exception
    except OSError as exception:
        raise ComparisonError(f"Could not read {label}: {exception}") from exception


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ComparisonError(f"{label} must be a JSON object.")
    return value


def _text(value: Any, label: str, *, allow_blank: bool = False) -> str:
    if not isinstance(value, str):
        if value is None and allow_blank:
            return ""
        raise ComparisonError(f"{label} must be text.")
    normalized = value.strip()
    if not normalized and not allow_blank:
        raise ComparisonError(f"{label} must not be blank.")
    return normalized


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or value is None or value == "":
        raise ComparisonError(f"{label} must be a finite number.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exception:
        raise ComparisonError(f"{label} must be a finite number.") from exception
    if not math.isfinite(parsed):
        raise ComparisonError(f"{label} must be finite.")
    return parsed


def _optional_finite(value: Any, label: str) -> float | None:
    if value is None or value == "":
        return None
    return _finite(value, label)


def _positive_int(value: Any, label: str) -> int:
    parsed = int(_finite(value, label))
    if float(parsed) != float(value) or parsed < 1:
        raise ComparisonError(f"{label} must be a positive integer.")
    return parsed


def _nonnegative_int(value: Any, label: str) -> int:
    parsed = int(_finite(value, label))
    if float(parsed) != float(value) or parsed < 0:
        raise ComparisonError(f"{label} must be a nonnegative integer.")
    return parsed


def _bool_value(value: Any, label: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ComparisonError(f"{label} must be true or false.")


def _resolution(value: Any, label: str) -> int:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ComparisonError(f"{label} must be a two-element square resolution.")
    height = _positive_int(value[0], f"{label}[0]")
    width = _positive_int(value[1], f"{label}[1]")
    if height != width or height not in {256, 512}:
        raise ComparisonError(f"{label} must be a square 256 or 512 resolution.")
    return height


def _same_mapping(left: Any, right: Any) -> bool:
    return isinstance(left, Mapping) and isinstance(right, Mapping) and dict(left) == dict(right)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return project_relative(value)
    return value


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as output:
        json.dump(_json_safe(payload), output, ensure_ascii=False, indent=2)
        output.write("\n")


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field)) for field in fields})


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


# ---------------------------------------------------------------------------
# Artifact schema readers
# ---------------------------------------------------------------------------


def _parse_prediction_rows(rows: Sequence[Mapping[str, Any]], label: str) -> list[JsonDict]:
    parsed: list[JsonDict] = []
    seen: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        sample_id = _text(row.get("sample_id"), f"{label} row {row_number} sample_id")
        if sample_id in seen:
            raise ComparisonError(f"{label} repeats sample_id {sample_id!r}.")
        seen.add(sample_id)
        class_label = _text(row.get("class_label"), f"{label} row {row_number} class_label")
        size_bin = _text(row.get("size_bin"), f"{label} row {row_number} size_bin")
        if class_label not in CLASS_NAMES:
            raise ComparisonError(f"{label} has unsupported class label {class_label!r}.")
        if size_bin not in SIZE_BINS:
            raise ComparisonError(f"{label} has unsupported size bin {size_bin!r}.")
        item: JsonDict = {
            "sample_id": sample_id,
            "class_label": class_label,
            "size_bin": size_bin,
            "manifest_foreground_fraction": _finite(row.get("manifest_foreground_fraction"), f"{label} row {row_number} manifest_foreground_fraction"),
            "ground_truth_foreground_pixels": _nonnegative_int(row.get("ground_truth_foreground_pixels"), f"{label} row {row_number} ground_truth_foreground_pixels"),
            "predicted_foreground_pixels": _nonnegative_int(row.get("predicted_foreground_pixels"), f"{label} row {row_number} predicted_foreground_pixels"),
            "ground_truth_foreground_fraction": _finite(row.get("ground_truth_foreground_fraction"), f"{label} row {row_number} ground_truth_foreground_fraction"),
            "predicted_foreground_fraction": _finite(row.get("predicted_foreground_fraction"), f"{label} row {row_number} predicted_foreground_fraction"),
        }
        for field in ("dice", "iou", "precision", "recall", "specificity", "pixel_accuracy"):
            item[field] = _finite(row.get(field), f"{label} row {row_number} {field}")
        item["empty_prediction"] = _bool_value(row.get("empty_prediction"), f"{label} row {row_number} empty_prediction")
        parsed.append(item)
    if not parsed:
        raise ComparisonError(f"{label} must contain at least one Validation row.")
    return parsed


def _parse_group_rows(
    rows: Sequence[Mapping[str, Any]],
    group_field: str,
    groups: Sequence[str],
    label: str,
    *,
    allow_extra: bool = False,
) -> list[JsonDict]:
    parsed: list[JsonDict] = []
    seen: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        group = _text(row.get(group_field), f"{label} row {row_number} {group_field}")
        if group not in groups:
            raise ComparisonError(f"{label} has unsupported {group_field} {group!r}.")
        if group in seen:
            raise ComparisonError(f"{label} repeats {group_field} {group!r}.")
        seen.add(group)
        item: JsonDict = {group_field: group}
        item["sample_count"] = _nonnegative_int(row.get("sample_count"), f"{label} row {row_number} sample_count")
        for field in (
            "mean_dice",
            "mean_iou",
            "mean_precision",
            "mean_recall",
            "mean_specificity",
            "mean_pixel_accuracy",
            "empty_prediction_rate",
        ):
            item[field] = _optional_finite(row.get(field), f"{label} row {row_number} {field}")
        if group_field == "size_bin" and item["sample_count"] > 0:
            missing = [field for field in RAW_METRIC_FIELDS if item[field] is None]
            if missing:
                raise ComparisonError(f"{label} row {row_number} has missing metrics for non-empty size bin: {missing}.")
        elif group_field == "class_label":
            missing = [field for field in RAW_METRIC_FIELDS if item[field] is None]
            if missing:
                raise ComparisonError(f"{label} row {row_number} has missing class metrics: {missing}.")
        if allow_extra:
            for field in ("evaluation_image_size", "evaluation_scope"):
                if field in row:
                    item[field] = row[field]
            if item.get("evaluation_image_size", "") not in ("", None) and int(item["evaluation_image_size"]) != COMMON_RESOLUTION:
                raise ComparisonError(f"{label} row {row_number} does not declare 256x256 evaluation output.")
            if item.get("evaluation_scope", "") not in ("", None) and not str(item["evaluation_scope"]).casefold().startswith("validation"):
                raise ComparisonError(f"{label} row {row_number} is not Validation-only.")
        parsed.append(item)
    expected = set(groups)
    if set(seen) != expected:
        raise ComparisonError(f"{label} must cover exactly {sorted(expected)}, found {sorted(seen)}.")
    return [next(item for item in parsed if item[group_field] == group) for group in groups]


def _parse_history(rows: Sequence[Mapping[str, Any]], label: str) -> list[JsonDict]:
    if not rows:
        raise ComparisonError(f"{label} must contain at least one epoch.")
    parsed: list[JsonDict] = []
    epochs: set[int] = set()
    fields = set(rows[0])
    missing = [field for field in HISTORY_BASE_FIELDS if field not in fields]
    if missing:
        raise ComparisonError(f"{label} is missing required fields: {missing}.")
    for row_number, row in enumerate(rows, start=2):
        epoch = _positive_int(row.get("epoch"), f"{label} row {row_number} epoch")
        if epoch in epochs:
            raise ComparisonError(f"{label} repeats epoch {epoch}.")
        epochs.add(epoch)
        item: JsonDict = {"epoch": epoch}
        for field in fields:
            if field == "epoch":
                continue
            item[field] = _optional_finite(row.get(field), f"{label} row {row_number} {field}")
        parsed.append(item)
    return sorted(parsed, key=lambda row: int(row["epoch"]))


def _parse_raw_metrics(value: Mapping[str, Any], label: str, sample_count: int, *, require_sample_count: bool = False) -> JsonDict:
    parsed: JsonDict = {}
    for field in RAW_METRIC_FIELDS:
        parsed[field] = _finite(value.get(field), f"{label}.{field}")
    if "sample_count" not in value or value.get("sample_count") in (None, ""):
        if require_sample_count:
            raise ComparisonError(f"{label}.sample_count is missing; it was not estimated.")
        parsed["sample_count"] = sample_count
    else:
        parsed["sample_count"] = _nonnegative_int(value.get("sample_count"), f"{label}.sample_count")
    for field in ("validation_inference_seconds", "loss"):
        if field in value:
            parsed[field] = _optional_finite(value.get(field), f"{label}.{field}")
    return parsed


def _read_common_payload(directory: Path, label: str) -> tuple[JsonDict, list[JsonDict], list[JsonDict], list[str]]:
    payload_path = directory / "common_resolution_validation_metrics.json"
    class_path = directory / "common_resolution_classwise_metrics.csv"
    size_path = directory / "common_resolution_sizewise_metrics.csv"
    payload = read_json(payload_path, f"{label} common-resolution metrics")
    if int(payload.get("image_size", -1)) != COMMON_RESOLUTION:
        raise ComparisonError(f"{label} common-resolution metrics are not 256x256.")
    class_rows = _parse_group_rows(
        read_csv_exact(class_path, COMMON_CLASSWISE_FIELDS, f"{label} common classwise metrics"),
        "class_label",
        CLASS_NAMES,
        f"{label} common classwise metrics",
        allow_extra=True,
    )
    size_rows = _parse_group_rows(
        read_csv_exact(size_path, SIZEWISE_FIELDS, f"{label} common sizewise metrics"),
        "size_bin",
        SIZE_BINS,
        f"{label} common sizewise metrics",
    )
    payload_class_rows = payload.get("class_rows")
    if isinstance(payload_class_rows, list):
        normalized_payload = _parse_group_rows(payload_class_rows, "class_label", CLASS_NAMES, f"{label} common payload class rows")
        check = _compare_group_rows(normalized_payload, class_rows, "class_label")
        if not check["matches"]:
            raise ComparisonError(f"{label} common payload and CSV class metrics disagree: {check}.")
    payload_size_rows = payload.get("size_rows")
    if isinstance(payload_size_rows, list):
        normalized_payload = _parse_group_rows(payload_size_rows, "size_bin", SIZE_BINS, f"{label} common payload size rows")
        check = _compare_group_rows(normalized_payload, size_rows, "size_bin")
        if not check["matches"]:
            raise ComparisonError(f"{label} common payload and CSV size metrics disagree: {check}.")
    source_files = [str(payload_path), str(class_path), str(size_path)]
    return payload, class_rows, size_rows, source_files


def _read_corrected_payload(directory: Path, label: str) -> tuple[JsonDict, list[JsonDict], list[JsonDict], list[JsonDict], list[JsonDict], list[str]]:
    payload_path = directory / "corrected_common_resolution_validation_metrics.json"
    class_path = directory / "corrected_common_resolution_classwise_metrics.csv"
    size_path = directory / "corrected_common_resolution_sizewise_metrics.csv"
    prediction_path = directory / "corrected_validation_predictions.csv"
    payload = read_json(payload_path, f"{label} corrected common-resolution metrics")
    if int(payload.get("evaluation_image_size", -1)) != COMMON_RESOLUTION:
        raise ComparisonError(f"{label} corrected metrics are not 256x256.")
    if not _text(payload.get("evaluation_scope"), f"{label} corrected evaluation_scope").lower().startswith("validation"):
        raise ComparisonError(f"{label} corrected metrics are not Validation-only.")
    method = _text(payload.get("evaluation_method"), f"{label} corrected evaluation_method")
    method_lower = method.casefold()
    if "logit" not in method_lower or "256" not in method_lower:
        raise ComparisonError(f"{label} corrected evaluation method does not document native-logit-to-256 evaluation: {method}")
    class_rows = _parse_group_rows(
        read_csv_exact(class_path, COMMON_CLASSWISE_FIELDS, f"{label} corrected classwise metrics"),
        "class_label",
        CLASS_NAMES,
        f"{label} corrected classwise metrics",
        allow_extra=True,
    )
    size_rows = _parse_group_rows(
        read_csv_exact(size_path, SIZEWISE_FIELDS, f"{label} corrected sizewise metrics"),
        "size_bin",
        SIZE_BINS,
        f"{label} corrected sizewise metrics",
    )
    predictions = _parse_prediction_rows(
        read_csv_exact(prediction_path, PREDICTION_FIELDS, f"{label} corrected Validation predictions"),
        f"{label} corrected Validation predictions",
    )
    source_files = [str(payload_path), str(class_path), str(size_path), str(prediction_path)]
    return payload, class_rows, size_rows, predictions, [], source_files


def _read_resolution_rows(directory: Path, label: str) -> tuple[list[JsonDict], str]:
    path = directory / "resolution_evaluation_comparison.csv"
    raw = read_csv_exact(path, RESOLUTION_COMPARISON_FIELDS, f"{label} resolution comparison")
    rows: list[JsonDict] = []
    for row_number, row in enumerate(raw, start=2):
        item: JsonDict = {
            "method": _text(row.get("method"), f"{label} resolution row {row_number} method"),
            "model_input_resolution": _positive_int(row.get("model_input_resolution"), f"{label} resolution row {row_number} model_input_resolution"),
            "metric_output_resolution": _positive_int(row.get("metric_output_resolution"), f"{label} resolution row {row_number} metric_output_resolution"),
            "source": _text(row.get("source"), f"{label} resolution row {row_number} source"),
            "matches_saved_artifact": row.get("matches_saved_artifact", ""),
        }
        for field in (
            "mean_dice",
            "mean_iou",
            "mean_precision",
            "mean_recall",
            "mean_specificity",
            "mean_pixel_accuracy",
            "empty_prediction_rate",
        ):
            item[field] = _finite(row.get(field), f"{label} resolution row {row_number} {field}")
        item["sample_count"] = _positive_int(row.get("sample_count"), f"{label} resolution row {row_number} sample_count")
        rows.append(item)
    methods = {row["method"] for row in rows}
    required = {"native", "existing_common_direct_input", "corrected_common_output_resize"}
    if methods != required:
        raise ComparisonError(f"{label} resolution comparison must cover {sorted(required)}, found {sorted(methods)}.")
    return rows, str(path)


def _read_config_and_summary(directory: Path, label: str) -> tuple[JsonDict, JsonDict, list[str]]:
    config_path = directory / "training_config.json"
    summary_path = directory / "training_summary.json"
    config = read_json(config_path, f"{label} training_config.json")
    summary = read_json(summary_path, f"{label} training_summary.json")
    source_files = [str(config_path), str(summary_path)]
    exclusion_reason = _candidate_exclusion_reason(directory, config, summary)
    if exclusion_reason is not None:
        _log_excluded_candidate(directory, exclusion_reason)
        raise ComparisonError(f"{label} is excluded from formal experiment comparison: {exclusion_reason}.")
    _validate_train_validation_only(config, summary, label)
    return config, summary, source_files


def _validate_train_validation_only(config: Mapping[str, Any], summary: Mapping[str, Any], label: str) -> None:
    if summary.get("status") != "completed_train_validation_only":
        raise ComparisonError(f"{label} summary status is not completed_train_validation_only.")
    summary_test = _mapping(summary.get("test_evaluation"), f"{label}.training_summary.test_evaluation")
    if summary_test.get("performed") is not False:
        raise ComparisonError(f"{label} training_summary says Test evaluation was performed.")
    data = _mapping(config.get("data"), f"{label}.training_config.data")
    if data.get("test_images_masks_loaded") is not False:
        raise ComparisonError(f"{label} training_config says Test images/masks were loaded.")
    training = _mapping(config.get("training"), f"{label}.training_config.training")
    if training.get("test_inference_or_evaluation_performed") is not False:
        raise ComparisonError(f"{label} training_config says Test inference/evaluation was performed.")
    summary_data = _mapping(summary.get("data"), f"{label}.training_summary.data")
    config_fingerprints = _mapping(data.get("manifest_fingerprints"), f"{label}.training_config.data.manifest_fingerprints")
    summary_fingerprints = _mapping(summary_data.get("manifest_fingerprints"), f"{label}.training_summary.data.manifest_fingerprints")
    if dict(config_fingerprints) != dict(summary_fingerprints):
        raise ComparisonError(f"{label} training_config and training_summary fingerprints disagree.")
    if set(config_fingerprints) != {"active_manifest", "final_manifest", "exclusions", "manifest_summary"}:
        raise ComparisonError(f"{label} manifest fingerprints do not contain the four approved files.")
    config_counts = _mapping(data.get("manifest_split_counts"), f"{label}.training_config.data.manifest_split_counts")
    summary_counts = _mapping(summary_data.get("manifest_split_counts"), f"{label}.training_summary.data.manifest_split_counts")
    if dict(config_counts) != dict(summary_counts):
        raise ComparisonError(f"{label} training_config and training_summary split counts disagree.")
    if "Validation" not in config_counts or int(config_counts["Validation"]) < 1:
        raise ComparisonError(f"{label} has no positive Validation split count in artifact metadata.")


def _manifest_fingerprints(config: Mapping[str, Any], label: str) -> dict[str, Any]:
    data = _mapping(config.get("data"), f"{label}.training_config.data")
    return dict(_mapping(data.get("manifest_fingerprints"), f"{label}.manifest_fingerprints"))


def _split_counts(config: Mapping[str, Any], label: str) -> dict[str, int]:
    data = _mapping(config.get("data"), f"{label}.training_config.data")
    counts = _mapping(data.get("manifest_split_counts"), f"{label}.manifest_split_counts")
    result: dict[str, int] = {}
    for key, value in counts.items():
        result[str(key)] = _nonnegative_int(value, f"{label}.manifest_split_counts.{key}")
    return result


def _loaded_validation_count(config: Mapping[str, Any], label: str) -> int:
    data = _mapping(config.get("data"), f"{label}.training_config.data")
    return _positive_int(data.get("loaded_validation_samples"), f"{label}.loaded_validation_samples")


def _size_metadata(config: Mapping[str, Any], label: str) -> Any:
    data = _mapping(config.get("data"), f"{label}.training_config.data")
    if "size_bin_definition" not in data:
        raise ComparisonError(f"{label} is missing size_bin_definition.")
    return data["size_bin_definition"]


def _config_context(config: Mapping[str, Any], identifier: str) -> JsonDict:
    label = identifier
    model = _mapping(config.get("model"), f"{label}.model")
    data = _mapping(config.get("data"), f"{label}.data")
    training = _mapping(config.get("training"), f"{label}.training")
    input_resolution_value = model.get("input_resolution")
    if input_resolution_value is None:
        image_resize = _mapping(data.get("image_resize"), f"{label}.data.image_resize")
        input_resolution_value = image_resize.get("size")
    input_resolution = _resolution(input_resolution_value, f"{label}.input_resolution")
    common_resolution = int(data.get("common_evaluation_resolution", COMMON_RESOLUTION))
    if common_resolution != COMMON_RESOLUTION:
        raise ComparisonError(f"{label} common evaluation resolution is not 256x256.")
    sampling = training.get("sampling")
    if isinstance(sampling, Mapping):
        sampling_policy = _text(sampling.get("policy"), f"{label}.sampling.policy")
    else:
        sampling_policy = "uniform_baseline"
    loss = training.get("loss")
    if isinstance(loss, Mapping):
        loss_name = _text(loss.get("name", loss.get("combined", "unknown")), f"{label}.loss")
    else:
        loss_name = "unknown"
    parameters = model.get("parameter_counts", {})
    if not isinstance(parameters, Mapping):
        parameters = {}
    parameter_counts = {
        str(key): _nonnegative_int(value, f"{label}.parameter_counts.{key}")
        for key, value in parameters.items()
        if value is not None
    }
    experiment = config.get("experiment")
    experiment_id = None
    if isinstance(experiment, Mapping) and experiment.get("id") is not None:
        experiment_id = str(experiment.get("id"))
    return {
        "input_resolution": input_resolution,
        "common_resolution": common_resolution,
        "model_name": _text(model.get("name"), f"{label}.model.name"),
        "sampling_policy": sampling_policy,
        "loss_name": loss_name,
        "pretrained_encoder": bool(model.get("pretrained_encoder", False)),
        "parameter_counts": parameter_counts,
        "experiment_id": experiment_id,
        "loaded_validation_samples": _loaded_validation_count(config, label),
        "size_bin_definition": _size_metadata(config, label),
    }


def _normalize_class_rows(rows: Sequence[Mapping[str, Any]]) -> list[JsonDict]:
    return [
        {
            "class_label": row["class_label"],
            **{field: row[field] for field in RAW_METRIC_FIELDS if field != "mean_dice" or True},
            "sample_count": row["sample_count"],
        }
        for row in rows
    ]


def _class_rows_to_resolution_metrics(rows: Sequence[Mapping[str, Any]], label: str) -> JsonDict:
    if len(rows) != len(CLASS_NAMES):
        raise ComparisonError(f"{label} must contain all class rows.")
    dice = [float(row["mean_dice"]) for row in rows]
    iou = [float(row["mean_iou"]) for row in rows]
    return {
        "class_macro_dice": float(np.mean(dice)),
        "class_macro_iou": float(np.mean(iou)),
        "worst_class_dice": float(min(dice)),
        "class_dice_gap": float(max(dice) - min(dice)),
        "glioma_dice": float(next(row["mean_dice"] for row in rows if row["class_label"] == "glioma_tumor")),
    }


def _integrated_metrics(raw: Mapping[str, Any], class_rows: Sequence[Mapping[str, Any]], label: str) -> JsonDict:
    derived = _class_rows_to_resolution_metrics(class_rows, label)
    return {
        "mean_dice": float(raw["mean_dice"]),
        "mean_iou": float(raw["mean_iou"]),
        "class_macro_dice": derived["class_macro_dice"],
        "class_macro_iou": derived["class_macro_iou"],
        "precision": float(raw["mean_precision"]),
        "recall": float(raw["mean_recall"]),
        "specificity": float(raw["mean_specificity"]),
        "pixel_accuracy": float(raw["mean_pixel_accuracy"]),
        "worst_class_dice": derived["worst_class_dice"],
        "class_dice_gap": derived["class_dice_gap"],
        "empty_prediction_rate": float(raw["empty_prediction_rate"]),
        "glioma_dice": derived["glioma_dice"],
    }


def _compare_group_rows(first: Sequence[Mapping[str, Any]], second: Sequence[Mapping[str, Any]], group_field: str) -> JsonDict:
    left = {str(row[group_field]): row for row in first}
    right = {str(row[group_field]): row for row in second}
    deltas: dict[str, dict[str, float]] = {}
    matches = set(left) == set(right)
    for group in sorted(set(left) | set(right)):
        if group not in left or group not in right:
            matches = False
            continue
        for field in RAW_METRIC_FIELDS:
            if left[group].get(field) is None or right[group].get(field) is None:
                if left[group].get(field) != right[group].get(field):
                    matches = False
                continue
            delta = abs(float(left[group][field]) - float(right[group][field]))
            deltas.setdefault(group, {})[field] = delta
            if delta > COMPARISON_TOLERANCE:
                matches = False
        if int(left[group]["sample_count"]) != int(right[group]["sample_count"]):
            matches = False
    return {"matches": matches, "tolerance": COMPARISON_TOLERANCE, "deltas": deltas}


def _compare_raw_metrics(first: Mapping[str, Any], second: Mapping[str, Any], label: str) -> JsonDict:
    deltas: dict[str, float] = {}
    matches = True
    for field in RAW_METRIC_FIELDS:
        if field not in first or field not in second:
            matches = False
            continue
        delta = abs(float(first[field]) - float(second[field]))
        deltas[field] = delta
        if delta > COMPARISON_TOLERANCE:
            matches = False
    for field in ("sample_count",):
        if field in first and field in second and int(first[field]) != int(second[field]):
            matches = False
    return {"label": label, "matches": matches, "tolerance": COMPARISON_TOLERANCE, "deltas": deltas}


def _compare_prediction_rows(first: Sequence[Mapping[str, Any]], second: Sequence[Mapping[str, Any]], label: str) -> JsonDict:
    first_ids = [str(row["sample_id"]) for row in first]
    second_ids = [str(row["sample_id"]) for row in second]
    if first_ids != second_ids:
        return {"label": label, "matches": False, "reason": "sample_id_or_order_mismatch", "max_abs_delta": None}
    max_delta = 0.0
    mismatched = 0
    fields = ("dice", "iou", "precision", "recall", "specificity", "pixel_accuracy")
    for left, right in zip(first, second):
        if left["class_label"] != right["class_label"] or left["size_bin"] != right["size_bin"]:
            mismatched += 1
        for field in fields:
            delta = abs(float(left[field]) - float(right[field]))
            max_delta = max(max_delta, delta)
            if delta > COMPARISON_TOLERANCE:
                mismatched += 1
        if bool(left["empty_prediction"]) != bool(right["empty_prediction"]):
            mismatched += 1
    return {
        "label": label,
        "matches": mismatched == 0,
        "tolerance": COMPARISON_TOLERANCE,
        "max_abs_delta": max_delta,
        "mismatched_fields": mismatched,
    }


# ---------------------------------------------------------------------------
# Experiment discovery and loading
# ---------------------------------------------------------------------------


def _artifact_directory_name_exclusion_reason(directory: Path) -> str | None:
    name = directory.name.casefold()
    if "smoke" in name:
        return "directory name contains 'smoke'"
    if "_common_resolution_recheck" in name or ("common_resolution" in name and "recheck" in name):
        return "common-resolution re-evaluation-only artifact"
    if (directory / "corrected_common_resolution_validation_metrics.json").is_file() and (directory / "resolution_evaluation_comparison.csv").is_file():
        return "contains common-resolution re-evaluation artifacts"
    return None


def _candidate_metadata_exclusion_reason(config: Mapping[str, Any], summary: Mapping[str, Any]) -> str | None:
    if summary.get("report_version") == "segmentation-common-resolution-reevaluation-v1":
        return "common-resolution re-evaluation report_version"
    training = config.get("training")
    if not isinstance(training, Mapping) or training.get("smoke_test") is not False:
        return "training_config.training.smoke_test is not explicitly false"
    if summary.get("smoke_test") is not False:
        return "training_summary.smoke_test is not explicitly false"
    return None


def _candidate_exclusion_reason(directory: Path, config: Mapping[str, Any], summary: Mapping[str, Any]) -> str | None:
    return _artifact_directory_name_exclusion_reason(directory) or _candidate_metadata_exclusion_reason(config, summary)


def _log_excluded_candidate(directory: Path, reason: str) -> None:
    LOGGER.info("Excluding segmentation experiment candidate %s: %s", directory, reason)


def _direct_children_with_configs(training_dir: Path) -> list[Path]:
    result: list[Path] = []
    for child in sorted(training_dir.iterdir(), key=lambda path: path.name):
        if child.is_symlink() or not child.is_dir():
            continue
        name_reason = _artifact_directory_name_exclusion_reason(child)
        if name_reason is not None:
            _log_excluded_candidate(child, name_reason)
            continue
        if (child / "training_config.json").is_file() and (child / "training_summary.json").is_file():
            result.append(child)
    return result


def _load_candidate_identity(directory: Path) -> tuple[JsonDict, JsonDict]:
    config = read_json(directory / "training_config.json", f"{directory.name} training_config.json")
    summary = read_json(directory / "training_summary.json", f"{directory.name} training_summary.json")
    return config, summary


def _explicit_experiment_dir(value: Path | None, identifier: str, training_dir: Path) -> Path | None:
    if value is None:
        return None
    directory = resolve_path(value, f"{identifier} experiment directory", must_exist=True, root=training_dir)
    require_directory(directory, f"{identifier} experiment directory")
    name_reason = _artifact_directory_name_exclusion_reason(directory)
    if name_reason is not None:
        _log_excluded_candidate(directory, name_reason)
        raise ComparisonError(f"{identifier} explicit directory is excluded: {name_reason}.")
    config, summary = _load_candidate_identity(directory)
    metadata_reason = _candidate_metadata_exclusion_reason(config, summary)
    if metadata_reason is not None:
        _log_excluded_candidate(directory, metadata_reason)
        raise ComparisonError(f"{identifier} explicit directory is excluded: {metadata_reason}.")
    return directory


def _find_unique(candidates: Sequence[Path], label: str) -> Path:
    if len(candidates) != 1:
        names = [str(path) for path in candidates]
        if not candidates:
            raise ComparisonError(f"Could not identify {label}. No matching artifact directory was found.")
        raise ComparisonError(f"Could not identify one {label}; found {names}.")
    return candidates[0]


def discover_experiment_directories(args: argparse.Namespace, training_dir: Path) -> dict[str, Path]:
    candidates = _direct_children_with_configs(training_dir)
    identities: list[tuple[Path, JsonDict, JsonDict]] = []
    for directory in candidates:
        name_reason = _artifact_directory_name_exclusion_reason(directory)
        if name_reason is not None:
            _log_excluded_candidate(directory, name_reason)
            continue
        config, summary = _load_candidate_identity(directory)
        metadata_reason = _candidate_metadata_exclusion_reason(config, summary)
        if metadata_reason is not None:
            _log_excluded_candidate(directory, metadata_reason)
            continue
        identities.append((directory, config, summary))

    explicit = {
        "S00": _explicit_experiment_dir(args.s00_dir, "S00", training_dir),
        "S01": _explicit_experiment_dir(args.s01_dir, "S01", training_dir),
        "S02": _explicit_experiment_dir(args.s02_dir, "S02", training_dir),
        "S03": _explicit_experiment_dir(args.s03_dir, "S03", training_dir),
        "S04": _explicit_experiment_dir(args.s04_dir, "S04", training_dir),
        "S05": _explicit_experiment_dir(args.s05_dir, "S05", training_dir),
    }
    found: dict[str, Path] = {}
    baseline_matches = [
        directory
        for directory, _, summary in identities
        if summary.get("report_version") == "segmentation-unet-baseline-v1"
        and summary.get("smoke_test") is False
    ]
    found["S00"] = explicit["S00"] or _find_unique(baseline_matches, "S00 baseline")

    for identifier in ("S01", "S02", "S03", "S04", "S05"):
        if explicit[identifier] is not None:
            found[identifier] = explicit[identifier]  # type: ignore[assignment]
            continue
        matches: list[Path] = []
        for directory, config, summary in identities:
            experiment = config.get("experiment")
            summary_experiment = summary.get("experiment")
            if isinstance(experiment, Mapping) and str(experiment.get("id")) == identifier and isinstance(summary_experiment, Mapping) and str(summary_experiment.get("id")) == identifier:
                matches.append(directory)
        found[identifier] = _find_unique(matches, identifier)

    custom_matches: list[Path] = []
    for directory, config, summary in identities:
        experiment = config.get("experiment")
        summary_experiment = summary.get("experiment")
        if not isinstance(experiment, Mapping) or str(experiment.get("id")) != "custom":
            continue
        if not isinstance(summary_experiment, Mapping) or str(summary_experiment.get("id")) != "custom":
            continue
        name = directory.name.casefold()
        if "custom" not in name and "s06" not in name:
            continue
        try:
            context = _config_context(config, directory.name)
        except ComparisonError:
            continue
        if context["input_resolution"] != COMMON_RESOLUTION:
            continue
        if "resnet34" not in context["model_name"].casefold():
            continue
        if not context["pretrained_encoder"]:
            continue
        if "class_balanced" not in context["sampling_policy"].casefold() and "inverse_frequency" not in context["sampling_policy"].casefold():
            continue
        custom_matches.append(directory)
    found["S06"] = _find_unique(custom_matches, "S06 custom ResNet34 + class-balanced run")
    return found


def _find_special_directory(value: Path | None, default: Path, training_dir: Path, label: str, token: str) -> Path:
    if value is not None:
        directory = resolve_path(value, label, must_exist=True, root=training_dir)
        require_directory(directory, label)
        if "smoke" in directory.name.casefold():
            _log_excluded_candidate(directory, "directory name contains 'smoke'; re-evaluation source is not a formal run")
            raise ComparisonError(f"{label} is excluded: smoke-test re-evaluation artifact.")
        return directory
    if default.is_dir() and not default.is_symlink():
        if "smoke" not in default.name.casefold():
            return default.resolve()
        _log_excluded_candidate(default, "directory name contains 'smoke'; re-evaluation source is not a formal run")
    matches: list[Path] = []
    for child in sorted(training_dir.iterdir(), key=lambda path: path.name):
        if not child.is_dir() or child.is_symlink():
            continue
        if token.casefold() not in child.name.casefold() or "recheck" not in child.name.casefold():
            continue
        if "smoke" in child.name.casefold():
            _log_excluded_candidate(child, "directory name contains 'smoke'; re-evaluation source is not a formal run")
            continue
        if (child / "corrected_common_resolution_validation_metrics.json").is_file():
            matches.append(child)
    return _find_unique(matches, label)


def _training_source_files(directory: Path, *names: str) -> list[str]:
    return [str(directory / name) for name in names]


def _extract_best_epoch(summary: Mapping[str, Any], history: Sequence[Mapping[str, Any]], label: str) -> int | None:
    best_validation = summary.get("best_validation")
    if isinstance(best_validation, Mapping) and best_validation.get("epoch") not in (None, ""):
        best_epoch = _positive_int(best_validation.get("epoch"), f"{label}.best_validation.epoch")
    else:
        early = summary.get("early_stopping")
        if isinstance(early, Mapping) and early.get("best_epoch") not in (None, ""):
            best_epoch = _positive_int(early.get("best_epoch"), f"{label}.early_stopping.best_epoch")
        else:
            best_epoch = None
    epochs = {int(row["epoch"]) for row in history}
    if best_epoch is not None and best_epoch not in epochs:
        raise ComparisonError(f"{label} best_epoch {best_epoch} is not present in history.csv.")
    return best_epoch


def _extract_completed_epochs(summary: Mapping[str, Any], history: Sequence[Mapping[str, Any]], label: str) -> int | None:
    value = summary.get("epochs_completed")
    if value in (None, ""):
        return len(history)
    completed = _positive_int(value, f"{label}.epochs_completed")
    if completed != len(history):
        raise ComparisonError(f"{label} epochs_completed={completed} disagrees with history row count={len(history)}.")
    return completed


def _history_timing(history: Sequence[Mapping[str, Any]], label: str) -> tuple[float | None, float | None, str, str]:
    durations = [row.get("epoch_duration_seconds") for row in history]
    if any(value is None for value in durations):
        training_time = None
        training_source = "missing_epoch_duration_seconds"
    else:
        training_time = float(sum(float(value) for value in durations))
        training_source = "sum_history_epoch_duration_seconds"
    memory = [row.get("peak_gpu_memory_mb") for row in history]
    if any(value is None for value in memory):
        peak = None
        memory_source = "missing_peak_gpu_memory_mb"
    else:
        peak = float(max(float(value) for value in memory))
        memory_source = "max_history_peak_gpu_memory_mb"
    return training_time, peak, training_source, memory_source


def _metric_value_at_epoch(history: Sequence[Mapping[str, Any]], epoch: int | None, field: str) -> float | None:
    if epoch is None:
        return None
    for row in history:
        if int(row["epoch"]) == epoch:
            return _optional_finite(row.get(field), f"history.{field}")
    return None


def _check_prediction_aggregate(
    predictions: Sequence[Mapping[str, Any]],
    raw_metrics: Mapping[str, Any],
    class_rows: Sequence[Mapping[str, Any]],
    size_rows: Sequence[Mapping[str, Any]],
    label: str,
) -> JsonDict:
    if int(raw_metrics["sample_count"]) != len(predictions):
        raise ComparisonError(f"{label} metric sample_count does not match Validation prediction rows.")
    aggregates = {
        "mean_dice": float(np.mean([row["dice"] for row in predictions])),
        "mean_iou": float(np.mean([row["iou"] for row in predictions])),
        "mean_precision": float(np.mean([row["precision"] for row in predictions])),
        "mean_recall": float(np.mean([row["recall"] for row in predictions])),
        "mean_specificity": float(np.mean([row["specificity"] for row in predictions])),
        "mean_pixel_accuracy": float(np.mean([row["pixel_accuracy"] for row in predictions])),
        "empty_prediction_rate": float(np.mean([bool(row["empty_prediction"]) for row in predictions])),
    }
    overall = _compare_raw_metrics(aggregates, raw_metrics, f"{label} per-image aggregate")
    class_aggregates: list[JsonDict] = []
    for class_name in CLASS_NAMES:
        subset = [row for row in predictions if row["class_label"] == class_name]
        class_aggregates.append(_aggregate_rows(subset, "class_label", class_name, label))
    class_check = _compare_group_rows(class_aggregates, class_rows, "class_label")
    size_aggregates: list[JsonDict] = []
    for size_bin in SIZE_BINS:
        subset = [row for row in predictions if row["size_bin"] == size_bin]
        size_aggregates.append(_aggregate_rows(subset, "size_bin", size_bin, label))
    size_check = _compare_group_rows(size_aggregates, size_rows, "size_bin")
    if not overall["matches"] or not class_check["matches"] or not size_check["matches"]:
        raise ComparisonError(f"{label} per-image metrics do not reproduce summary tables: overall={overall}, class={class_check}, size={size_check}.")
    return {"overall": overall, "classwise": class_check, "sizewise": size_check}


def _aggregate_rows(rows: Sequence[Mapping[str, Any]], group_field: str, group: str, label: str) -> JsonDict:
    item: JsonDict = {group_field: group, "sample_count": len(rows)}
    if not rows:
        for field in RAW_METRIC_FIELDS:
            item[field] = None
        return item
    item.update(
        {
            "mean_dice": float(np.mean([row["dice"] for row in rows])),
            "mean_iou": float(np.mean([row["iou"] for row in rows])),
            "mean_precision": float(np.mean([row["precision"] for row in rows])),
            "mean_recall": float(np.mean([row["recall"] for row in rows])),
            "mean_specificity": float(np.mean([row["specificity"] for row in rows])),
            "mean_pixel_accuracy": float(np.mean([row["pixel_accuracy"] for row in rows])),
            "empty_prediction_rate": float(np.mean([bool(row["empty_prediction"]) for row in rows])),
        }
    )
    return item


def _validate_cross_experiment_metadata(records: Sequence[ExperimentArtifact], warnings: list[str]) -> JsonDict:
    baseline = records[0]
    baseline_config = baseline.config
    baseline_fingerprints = _manifest_fingerprints(baseline_config, "S00")
    baseline_counts = _split_counts(baseline_config, "S00")
    baseline_size_metadata = _size_metadata(baseline_config, "S00")
    checks: JsonDict = {
        "manifest_fingerprints": {"matches": True, "reference": baseline_fingerprints, "experiments": {}},
        "manifest_split_counts": {"matches": True, "reference": baseline_counts, "experiments": {}},
        "size_bin_definition": {"matches": True, "reference": baseline_size_metadata, "experiments": {}},
        "metric_output_resolution": {"matches": True, "required": COMMON_RESOLUTION, "experiments": {}},
        "validation_sample_count": {"matches": True, "reference": len(baseline.predictions), "experiments": {}},
        "validation_sample_ids": {"matches": True, "reference_count": len(baseline.predictions), "experiments": {}},
        "class_and_size_labels": {"matches": True, "experiments": {}},
    }
    baseline_ids = [row["sample_id"] for row in baseline.predictions]
    baseline_id_set = set(baseline_ids)
    baseline_label_by_id = {row["sample_id"]: (row["class_label"], row["size_bin"]) for row in baseline.predictions}
    for record in records:
        identifier = record.identifier
        fingerprints = _manifest_fingerprints(record.config, identifier)
        fp_match = fingerprints == baseline_fingerprints
        checks["manifest_fingerprints"]["experiments"][identifier] = {"matches": fp_match, "value": fingerprints}
        if not fp_match:
            checks["manifest_fingerprints"]["matches"] = False
            raise ComparisonError(f"{identifier} manifest fingerprints differ from S00.")
        counts = _split_counts(record.config, identifier)
        counts_match = counts == baseline_counts
        checks["manifest_split_counts"]["experiments"][identifier] = {"matches": counts_match, "value": counts}
        if not counts_match:
            checks["manifest_split_counts"]["matches"] = False
            raise ComparisonError(f"{identifier} manifest split counts differ from S00.")
        size_metadata = _size_metadata(record.config, identifier)
        size_match = size_metadata == baseline_size_metadata
        checks["size_bin_definition"]["experiments"][identifier] = {"matches": size_match, "value": size_metadata}
        if not size_match:
            checks["size_bin_definition"]["matches"] = False
            raise ComparisonError(f"{identifier} Train-derived size-bin definition differs from S00.")
        output_match = record.metric_output_resolution == COMMON_RESOLUTION
        checks["metric_output_resolution"]["experiments"][identifier] = output_match
        if not output_match:
            checks["metric_output_resolution"]["matches"] = False
            raise ComparisonError(f"{identifier} is not evaluated at 256x256 metric output resolution.")
        # The loaded Validation count was checked while constructing each
        # record.  Here we verify that every selected evaluation has the same
        # sample count as the baseline without reopening any data artifact.
        count_match = len(record.predictions) == len(baseline.predictions)
        checks["validation_sample_count"]["experiments"][identifier] = {"matches": count_match, "count": len(record.predictions)}
        if not count_match:
            checks["validation_sample_count"]["matches"] = False
            raise ComparisonError(f"{identifier} Validation sample count differs from S00.")
        ids = [row["sample_id"] for row in record.predictions]
        ids_match = ids == baseline_ids
        checks["validation_sample_ids"]["experiments"][identifier] = {
            "matches": ids_match,
            "count": len(ids),
            "unique_count": len(set(ids)),
            "order_verified": ids_match,
        }
        if not ids_match:
            checks["validation_sample_ids"]["matches"] = False
            raise ComparisonError(f"{identifier} Validation sample IDs or order differ from S00.")
        labels_match = all(
            baseline_label_by_id[sample_id] == (row["class_label"], row["size_bin"])
            for sample_id, row in zip(ids, record.predictions)
        )
        checks["class_and_size_labels"]["experiments"][identifier] = labels_match
        if not labels_match:
            checks["class_and_size_labels"]["matches"] = False
            raise ComparisonError(f"{identifier} class_label or size_bin differs for a shared Validation sample.")
        if record.training_time_seconds is None:
            warnings.append(f"{identifier}: training time is unavailable because history.csv lacks a complete epoch duration field.")
        if record.validation_inference_seconds is None:
            warnings.append(f"{identifier}: Validation inference time is unavailable in the selected metric artifact.")
        if record.peak_gpu_memory_mb is None:
            warnings.append(f"{identifier}: peak GPU memory is unavailable because history.csv lacks a complete memory field.")
        if not record.integrity.get("source_method_metadata_present", False) and identifier not in {"S00"}:
            warnings.append(f"{identifier}: the 256 common-resolution artifact does not persist an explicit evaluation_method; method is documented from its 256-native config and artifact scope.")
    return checks


# A small attribute is useful during construction but is not serialized.
# Python dataclasses reject undeclared attributes in type checkers, so the
# construction code stores the loaded count in integrity instead.


def _load_experiment_record(
    identifier: str,
    directory: Path,
    *,
    training_dir: Path,
    special_directory: Path | None,
    warnings: list[str],
) -> ExperimentArtifact:
    display_name = DISPLAY_NAMES[identifier]
    config, summary, source_files = _read_config_and_summary(directory, display_name)
    context = _config_context(config, identifier)
    if identifier == "S00":
        if summary.get("report_version") != "segmentation-unet-baseline-v1":
            raise ComparisonError("S00 does not have the Phase 11.5 baseline report version.")
    else:
        if identifier == "S03" and context["input_resolution"] != COMMON_RESOLUTION:
            raise ComparisonError("S03 must use a 256x256 native training input for equivalence validation.")
        if identifier == "S05" and context["input_resolution"] != 512:
            raise ComparisonError("S05 must use a 512x512 native training input for resolution analysis.")
        if identifier == "S06" and context["input_resolution"] != COMMON_RESOLUTION:
            raise ComparisonError("S06 must use a 256x256 native training input.")
        experiment_config = _mapping(config.get("experiment"), f"{identifier}.experiment")
        if str(experiment_config.get("id")) != ("custom" if identifier == "S06" else identifier):
            raise ComparisonError(f"{identifier} training_config experiment ID is inconsistent.")
        summary_experiment = _mapping(summary.get("experiment"), f"{identifier}.summary.experiment")
        if str(summary_experiment.get("id")) != str(experiment_config.get("id")):
            raise ComparisonError(f"{identifier} training_config and summary experiment IDs disagree.")
    history_path = directory / "history.csv"
    history = _parse_history(read_csv_exact(history_path, tuple(read_csv_header(history_path, f"{display_name} history.csv")), f"{display_name} history.csv"), f"{display_name} history.csv")
    # read_csv_header is used only to preserve the baseline/advanced history
    # field extension while still enforcing all required fields in _parse_history.
    source_files.append(str(history_path))
    base_prediction_path = directory / "validation_predictions.csv"
    base_predictions = _parse_prediction_rows(
        read_csv_exact(base_prediction_path, PREDICTION_FIELDS, f"{display_name} Validation predictions"),
        f"{display_name} Validation predictions",
    )
    base_class_path = directory / "classwise_metrics.csv"
    base_class_rows = _parse_group_rows(
        read_csv_exact(base_class_path, CLASSWISE_FIELDS, f"{display_name} classwise metrics"),
        "class_label",
        CLASS_NAMES,
        f"{display_name} classwise metrics",
    )
    base_size_path = directory / "sizewise_metrics.csv"
    base_size_rows = _parse_group_rows(
        read_csv_exact(base_size_path, SIZEWISE_FIELDS, f"{display_name} sizewise metrics"),
        "size_bin",
        SIZE_BINS,
        f"{display_name} sizewise metrics",
    )
    source_files.extend([str(base_prediction_path), str(base_class_path), str(base_size_path)])
    expected_count = context["loaded_validation_samples"]
    if len(base_predictions) != expected_count:
        raise ComparisonError(f"{display_name} Validation prediction row count disagrees with training_config loaded_validation_samples.")
    if len(base_predictions) != int(_split_counts(config, identifier)["Validation"]):
        raise ComparisonError(f"{display_name} Validation prediction row count disagrees with manifest split count.")
    native_raw = _parse_raw_metrics(_mapping(summary.get("best_validation"), f"{display_name}.best_validation"), f"{display_name}.best_validation", len(base_predictions))
    native_class_rows = base_class_rows
    native_size_rows = base_size_rows
    integrity: JsonDict = {
        "train_validation_only": True,
        "loaded_validation_samples": expected_count,
        "prediction_row_count": len(base_predictions),
        "native_prediction_aggregate": None,
        "selected_evaluation_aggregate": None,
        "source_method_metadata_present": False,
        "special_resolution_artifact": None,
    }
    training_time, peak_memory, training_time_source, memory_source = _history_timing(history, display_name)
    best_epoch = _extract_best_epoch(summary, history, display_name)
    completed_epochs = _extract_completed_epochs(summary, history, display_name)
    selected_directory = directory
    selected_predictions = base_predictions
    selected_class_rows = native_class_rows
    selected_size_rows = native_size_rows
    selected_raw = native_raw
    evaluation_method = "native 256x256 Validation artifact"
    evaluation_scope = "Validation_only_native_256"
    metric_output_resolution = COMMON_RESOLUTION
    resolution_analysis: JsonDict | None = None
    s03_equivalence: JsonDict | None = None

    native_integrity = _check_prediction_aggregate(base_predictions, native_raw, native_class_rows, native_size_rows, f"{display_name} native")
    integrity["native_prediction_aggregate"] = native_integrity

    if identifier == "S00":
        evaluation_method = "Phase 11.5 native 256x256 Validation artifact"
    elif identifier == "S03":
        if special_directory is None:
            raise ComparisonError("S03 requires a common-resolution re-evaluation artifact.")
        corrected_payload, corrected_class_rows, corrected_size_rows, corrected_predictions, _, corrected_sources = _read_corrected_payload(special_directory, "S03 re-evaluation")
        if int(corrected_payload.get("input_image_size", -1)) != context["input_resolution"]:
            raise ComparisonError("S03 corrected artifact input resolution does not match training_config.json.")
        if corrected_payload.get("sample_id_order_verified") is not True:
            raise ComparisonError("S03 corrected artifact did not certify Validation sample ID order.")
        base_common_payload, base_common_class_rows, base_common_size_rows, common_sources = _read_common_payload(directory, "S03 legacy common-resolution")
        corrected_raw = _parse_raw_metrics(_mapping(corrected_payload.get("metrics"), "S03 corrected metrics.metrics"), "S03 corrected metrics.metrics", len(corrected_predictions), require_sample_count=True)
        legacy_raw = _parse_raw_metrics(_mapping(base_common_payload.get("metrics"), "S03 legacy common metrics.metrics"), "S03 legacy common metrics.metrics", len(base_predictions), require_sample_count=True)
        corrected_integrity = _check_prediction_aggregate(corrected_predictions, corrected_raw, corrected_class_rows, corrected_size_rows, "S03 corrected")
        legacy_integrity = _check_prediction_aggregate(base_predictions, legacy_raw, base_common_class_rows, base_common_size_rows, "S03 legacy common")
        resolution_rows, resolution_path = _read_resolution_rows(special_directory, "S03 re-evaluation")
        resolution_checks = _validate_resolution_rows(resolution_rows, native_raw, legacy_raw, corrected_raw, "S03 re-evaluation", native_output_resolution=COMMON_RESOLUTION)
        s03_equivalence = {
            "recheck_directory": project_relative(special_directory),
            "base_native_vs_corrected": _compare_raw_metrics(native_raw, corrected_raw, "S03 native vs corrected"),
            "legacy_common_vs_corrected": _compare_raw_metrics(legacy_raw, corrected_raw, "S03 legacy common vs corrected"),
            "base_common_classwise_vs_corrected": _compare_group_rows(base_common_class_rows, corrected_class_rows, "class_label"),
            "base_native_classwise_vs_corrected": _compare_group_rows(native_class_rows, corrected_class_rows, "class_label"),
            "base_native_predictions_vs_corrected": _compare_prediction_rows(base_predictions, corrected_predictions, "S03 native vs corrected predictions"),
            "resolution_comparison": resolution_checks,
            "equivalent": bool(
                _compare_raw_metrics(legacy_raw, corrected_raw, "S03 legacy common vs corrected")["matches"]
                and _compare_group_rows(base_common_class_rows, corrected_class_rows, "class_label")["matches"]
                and _compare_prediction_rows(base_predictions, corrected_predictions, "S03 native vs corrected predictions")["matches"]
            ),
        }
        if not s03_equivalence["equivalent"]:
            raise ComparisonError(f"S03 re-evaluation did not prove 256 native/common equivalence: {s03_equivalence}")
        selected_directory = special_directory
        selected_predictions = corrected_predictions
        selected_class_rows = corrected_class_rows
        selected_size_rows = corrected_size_rows
        selected_raw = corrected_raw
        evaluation_method = _text(corrected_payload.get("evaluation_method"), "S03 corrected evaluation_method")
        evaluation_scope = _text(corrected_payload.get("evaluation_scope"), "S03 corrected evaluation_scope")
        integrity["source_method_metadata_present"] = True
        integrity["special_resolution_artifact"] = {
            "type": "S03_common_resolution_recheck",
            "source_files": [project_relative(Path(path)) for path in [*corrected_sources, *common_sources, Path(resolution_path)]],
            "equivalence": s03_equivalence,
        }
        integrity["selected_evaluation_aggregate"] = corrected_integrity
        source_files.extend(corrected_sources + common_sources + [resolution_path])
    elif identifier == "S05":
        if special_directory is None:
            raise ComparisonError("S05 requires the corrected common-resolution re-evaluation artifact.")
        corrected_payload, corrected_class_rows, corrected_size_rows, corrected_predictions, _, corrected_sources = _read_corrected_payload(special_directory, "S05 corrected re-evaluation")
        if int(corrected_payload.get("input_image_size", -1)) != context["input_resolution"]:
            raise ComparisonError("S05 corrected artifact input resolution does not match training_config.json.")
        if corrected_payload.get("sample_id_order_verified") is not True:
            raise ComparisonError("S05 corrected artifact did not certify Validation sample ID order.")
        legacy_payload, legacy_class_rows, legacy_size_rows, legacy_sources = _read_common_payload(directory, "S05 legacy common-resolution")
        corrected_raw = _parse_raw_metrics(_mapping(corrected_payload.get("metrics"), "S05 corrected metrics.metrics"), "S05 corrected metrics.metrics", len(corrected_predictions), require_sample_count=True)
        legacy_raw = _parse_raw_metrics(_mapping(legacy_payload.get("metrics"), "S05 legacy common metrics.metrics"), "S05 legacy common metrics.metrics", len(base_predictions), require_sample_count=True)
        legacy_sample_count_matches = int(legacy_raw["sample_count"]) == expected_count
        legacy_class_count_matches = sum(int(row["sample_count"]) for row in legacy_class_rows) == expected_count
        legacy_size_count_matches = sum(int(row["sample_count"]) for row in legacy_size_rows) == expected_count
        if not (legacy_sample_count_matches and legacy_class_count_matches and legacy_size_count_matches):
            raise ComparisonError("S05 legacy common-resolution artifact sample counts are inconsistent with the approved Validation count.")
        legacy_integrity = {
            "per_image_reproduction": "not_available_in_artifact; native validation_predictions.csv was not reused for legacy direct-input metrics",
            "sample_count_matches": legacy_sample_count_matches,
            "classwise_count_matches": legacy_class_count_matches,
            "sizewise_count_matches": legacy_size_count_matches,
        }
        corrected_integrity = _check_prediction_aggregate(corrected_predictions, corrected_raw, corrected_class_rows, corrected_size_rows, "S05 corrected")
        resolution_rows, resolution_path = _read_resolution_rows(special_directory, "S05 corrected re-evaluation")
        resolution_checks = _validate_resolution_rows(resolution_rows, native_raw, legacy_raw, corrected_raw, "S05 corrected re-evaluation", native_output_resolution=512)
        resolution_analysis = _build_resolution_analysis(
            directory,
            special_directory,
            native_raw,
            native_class_rows,
            native_size_rows,
            legacy_raw,
            legacy_class_rows,
            legacy_size_rows,
            corrected_raw,
            corrected_class_rows,
            corrected_size_rows,
            resolution_rows,
            resolution_checks,
        )
        selected_directory = special_directory
        selected_predictions = corrected_predictions
        selected_class_rows = corrected_class_rows
        selected_size_rows = corrected_size_rows
        selected_raw = corrected_raw
        evaluation_method = _text(corrected_payload.get("evaluation_method"), "S05 corrected evaluation_method")
        evaluation_scope = _text(corrected_payload.get("evaluation_scope"), "S05 corrected evaluation_scope")
        integrity["source_method_metadata_present"] = True
        integrity["special_resolution_artifact"] = {
            "type": "S05_corrected_common_resolution",
            "source_files": [project_relative(Path(path)) for path in [*corrected_sources, *legacy_sources, Path(resolution_path)]],
            "legacy_excluded_from_general_comparison": True,
            "resolution_comparison": resolution_checks,
        }
        integrity["selected_evaluation_aggregate"] = corrected_integrity
        source_files.extend(corrected_sources + legacy_sources + [resolution_path])
    else:
        common_payload, common_class_rows, common_size_rows, common_sources = _read_common_payload(directory, f"{display_name}")
        common_raw = _parse_raw_metrics(_mapping(common_payload.get("metrics"), f"{display_name} common metrics.metrics"), f"{display_name} common metrics.metrics", len(base_predictions), require_sample_count=True)
        common_integrity = _check_prediction_aggregate(base_predictions, common_raw, common_class_rows, common_size_rows, f"{display_name} common")
        selected_class_rows = common_class_rows
        selected_size_rows = common_size_rows
        selected_raw = common_raw
        selected_predictions = base_predictions
        selected_directory = directory
        evaluation_scope = "Validation_only_common_resolution"
        if context["input_resolution"] == COMMON_RESOLUTION:
            evaluation_method = "256x256 native-equivalent common-resolution Validation artifact (method metadata absent)"
        else:
            raise ComparisonError(f"{identifier} requires corrected common-resolution output because its input resolution is {context['input_resolution']}.")
        integrity["selected_evaluation_aggregate"] = common_integrity
        source_files.extend(common_sources)

    selected_integrated = _integrated_metrics(selected_raw, selected_class_rows, f"{display_name} selected")
    validation_inference = selected_raw.get("validation_inference_seconds")
    validation_inference_source = "selected_evaluation_metrics.validation_inference_seconds" if validation_inference is not None else "missing_selected_evaluation_inference_time"
    if validation_inference is None:
        history_value = _metric_value_at_epoch(history, best_epoch, "validation_inference_seconds")
        if history_value is not None:
            validation_inference = history_value
            validation_inference_source = "history.best_epoch.validation_inference_seconds"
        else:
            warnings.append(f"{identifier}: no Validation inference time was persisted in the selected or best-epoch artifact.")
    if selected_raw["sample_count"] != len(selected_predictions):
        raise ComparisonError(f"{display_name} selected evaluation sample count is inconsistent.")
    selected_fingerprints = None
    if identifier in {"S03", "S05"}:
        if special_directory is not None:
            corrected_path = special_directory / ("corrected_common_resolution_validation_metrics.json")
            corrected_payload = read_json(corrected_path, f"{display_name} corrected payload")
            selected_fingerprints = corrected_payload.get("manifest_fingerprints")
            if not _same_mapping(selected_fingerprints, _manifest_fingerprints(config, identifier)):
                raise ComparisonError(f"{display_name} corrected artifact manifest fingerprints differ from training_config.json.")
    integrity["selected_evaluation_fingerprints_match"] = selected_fingerprints is None or _same_mapping(selected_fingerprints, _manifest_fingerprints(config, identifier))
    integrity["selected_evaluation_method"] = evaluation_method
    integrity["selected_evaluation_scope"] = evaluation_scope
    integrity["selected_sample_count"] = len(selected_predictions)
    source_files_relative = sorted({project_relative(Path(path)) for path in source_files})
    return ExperimentArtifact(
        identifier=identifier,
        display_name=display_name,
        directory=directory,
        evaluation_directory=selected_directory,
        config=config,
        summary=summary,
        history=history,
        predictions=selected_predictions,
        class_rows=selected_class_rows,
        size_rows=selected_size_rows,
        raw_metrics=selected_raw,
        metrics=selected_integrated,
        evaluation_method=evaluation_method,
        evaluation_scope=evaluation_scope,
        input_resolution=context["input_resolution"],
        metric_output_resolution=metric_output_resolution,
        model_name=context["model_name"],
        sampling_policy=context["sampling_policy"],
        loss_name=context["loss_name"],
        pretrained_encoder=context["pretrained_encoder"],
        parameter_counts=context["parameter_counts"],
        best_epoch=best_epoch,
        completed_epochs=completed_epochs,
        training_time_seconds=training_time,
        validation_inference_seconds=validation_inference,
        peak_gpu_memory_mb=peak_memory,
        source_files=source_files_relative,
        integrity=integrity,
        resolution_analysis=resolution_analysis,
        s03_equivalence=s03_equivalence,
    )


def read_csv_header(path: Path, label: str) -> list[str]:
    candidate = require_regular_file(path, label)
    try:
        with candidate.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            header = next(reader, None)
    except (OSError, csv.Error) as exception:
        raise ComparisonError(f"Could not read {label}: {exception}") from exception
    if not header:
        raise ComparisonError(f"{label} has no header.")
    return header


def _validate_resolution_rows(
    rows: Sequence[Mapping[str, Any]],
    native_raw: Mapping[str, Any],
    legacy_raw: Mapping[str, Any],
    corrected_raw: Mapping[str, Any],
    label: str,
    *,
    native_output_resolution: int,
) -> JsonDict:
    by_method = {str(row["method"]): row for row in rows}
    expected = {
        "native": native_raw,
        "existing_common_direct_input": legacy_raw,
        "corrected_common_output_resize": corrected_raw,
    }
    results: JsonDict = {"matches": True, "methods": {}}
    for method, raw in expected.items():
        row = by_method[method]
        check = _compare_raw_metrics(row, raw, f"{label} {method}")
        resolution_ok = int(row["metric_output_resolution"]) == (native_output_resolution if method == "native" else COMMON_RESOLUTION)
        check["metric_output_resolution_expected"] = resolution_ok
        if not resolution_ok or not check["matches"]:
            results["matches"] = False
        results["methods"][method] = check
    if not results["matches"]:
        raise ComparisonError(f"{label} resolution_evaluation_comparison.csv does not reproduce source metrics: {results}")
    return results


def _build_resolution_analysis(
    base_directory: Path,
    corrected_directory: Path,
    native_raw: Mapping[str, Any],
    native_class_rows: Sequence[Mapping[str, Any]],
    native_size_rows: Sequence[Mapping[str, Any]],
    legacy_raw: Mapping[str, Any],
    legacy_class_rows: Sequence[Mapping[str, Any]],
    legacy_size_rows: Sequence[Mapping[str, Any]],
    corrected_raw: Mapping[str, Any],
    corrected_class_rows: Sequence[Mapping[str, Any]],
    corrected_size_rows: Sequence[Mapping[str, Any]],
    resolution_rows: Sequence[Mapping[str, Any]],
    resolution_checks: Mapping[str, Any],
) -> JsonDict:
    methods = {
        "native": {
            "model_input_resolution": 512,
            "metric_output_resolution": 512,
            "raw_metrics": dict(native_raw),
            "metrics": _integrated_metrics(native_raw, native_class_rows, "S05 native"),
            "class_rows": list(native_class_rows),
            "size_rows": list(native_size_rows),
            "source": "S05 base training_summary.json + classwise_metrics.csv + sizewise_metrics.csv",
            "general_comparison_use": False,
        },
        "existing_common_direct_input": {
            "model_input_resolution": 256,
            "metric_output_resolution": 256,
            "raw_metrics": dict(legacy_raw),
            "metrics": _integrated_metrics(legacy_raw, legacy_class_rows, "S05 legacy common"),
            "class_rows": list(legacy_class_rows),
            "size_rows": list(legacy_size_rows),
            "source": "S05 base common_resolution_validation_metrics.json + common-resolution CSVs",
            "general_comparison_use": False,
        },
        "corrected_common_output_resize": {
            "model_input_resolution": 512,
            "metric_output_resolution": 256,
            "raw_metrics": dict(corrected_raw),
            "metrics": _integrated_metrics(corrected_raw, corrected_class_rows, "S05 corrected common"),
            "class_rows": list(corrected_class_rows),
            "size_rows": list(corrected_size_rows),
            "source": "S05 corrected common-resolution recheck artifacts",
            "general_comparison_use": True,
        },
    }
    return {
        "base_directory": project_relative(base_directory),
        "corrected_directory": project_relative(corrected_directory),
        "methods": methods,
        "resolution_evaluation_comparison_rows": list(resolution_rows),
        "integrity": dict(resolution_checks),
        "legacy_common_excluded_from_general_comparison": True,
        "corrected_common_selected_for_general_comparison": True,
    }


# ---------------------------------------------------------------------------
# Comparative tables and bootstrap analysis
# ---------------------------------------------------------------------------


def _metric_row(record: ExperimentArtifact, field: str) -> Any:
    return record.metrics.get(field)


def _relative_change(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None:
        return None
    if baseline == 0:
        return None
    return (value - baseline) / abs(baseline) * 100.0


def _paired_bootstrap(
    baseline: Sequence[Mapping[str, Any]],
    current: Sequence[Mapping[str, Any]],
    class_label: str,
    seed: int,
    repetitions: int,
) -> JsonDict:
    baseline_by_id = {str(row["sample_id"]): row for row in baseline if row["class_label"] == class_label}
    current_by_id = {str(row["sample_id"]): row for row in current if row["class_label"] == class_label}
    ids = sorted(set(baseline_by_id) & set(current_by_id))
    if not ids:
        return {
            "sample_count": 0,
            "delta_mean": None,
            "ci_lower": None,
            "ci_upper": None,
            "repetitions": repetitions,
            "bootstrap_unit": "Validation image",
        }
    deltas = np.asarray([float(current_by_id[item]["dice"]) - float(baseline_by_id[item]["dice"]) for item in ids], dtype=float)
    observed = float(np.mean(deltas))
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(repetitions, dtype=float)
    chunk_size = 256
    for start in range(0, repetitions, chunk_size):
        stop = min(start + chunk_size, repetitions)
        indexes = rng.integers(0, len(deltas), size=(stop - start, len(deltas)))
        bootstrap_means[start:stop] = deltas[indexes].mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    return {
        "sample_count": len(ids),
        "delta_mean": observed,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "repetitions": repetitions,
        "bootstrap_unit": "Validation image",
    }


def build_comparison_tables(records: Sequence[ExperimentArtifact], bootstrap_repetitions: int, bootstrap_seed: int) -> tuple[list[JsonDict], list[JsonDict], list[JsonDict], list[JsonDict], JsonDict]:
    baseline = records[0]
    experiment_rows: list[JsonDict] = []
    for record in records:
        row: JsonDict = {
            "experiment_id": record.identifier,
            "experiment_name": record.display_name,
            "training_directory": project_relative(record.directory),
            "evaluation_directory": project_relative(record.evaluation_directory),
            "evaluation_scope": record.evaluation_scope,
            "evaluation_method": record.evaluation_method,
            "model_name": record.model_name,
            "input_resolution": record.input_resolution,
            "metric_output_resolution": record.metric_output_resolution,
            "sampling_policy": record.sampling_policy,
            "loss_name": record.loss_name,
            "pretrained_encoder": record.pretrained_encoder,
            "best_epoch": record.best_epoch,
            "completed_epochs": record.completed_epochs,
            "training_time_seconds": record.training_time_seconds,
            "validation_inference_time_seconds": record.validation_inference_seconds,
            "peak_gpu_memory_mb": record.peak_gpu_memory_mb,
            "parameter_count_total": record.parameter_counts.get("total"),
            "parameter_count_trainable": record.parameter_counts.get("trainable"),
        }
        row.update({field: _metric_row(record, field) for field in INTEGRATED_METRIC_FIELDS})
        experiment_rows.append(row)

    bootstrap_by_experiment_class: dict[tuple[str, str], JsonDict] = {}
    for record_index, record in enumerate(records):
        for class_index, class_name in enumerate(CLASS_NAMES):
            bootstrap_by_experiment_class[(record.identifier, class_name)] = _paired_bootstrap(
                baseline.predictions,
                record.predictions,
                class_name,
                bootstrap_seed + record_index * 100 + class_index,
                bootstrap_repetitions,
            )

    class_rows: list[JsonDict] = []
    for record in records:
        base_by_class = {row["class_label"]: row for row in baseline.class_rows}
        for class_name in CLASS_NAMES:
            current = next(row for row in record.class_rows if row["class_label"] == class_name)
            reference = base_by_class[class_name]
            bootstrap = bootstrap_by_experiment_class[(record.identifier, class_name)]
            row = {
                "experiment_id": record.identifier,
                "experiment_name": record.display_name,
                "evaluation_method": record.evaluation_method,
                "class_label": class_name,
                "sample_count": current["sample_count"],
                "mean_dice": current["mean_dice"],
                "mean_iou": current["mean_iou"],
                "mean_precision": current["mean_precision"],
                "mean_recall": current["mean_recall"],
                "mean_specificity": current["mean_specificity"],
                "mean_pixel_accuracy": current["mean_pixel_accuracy"],
                "empty_prediction_rate": current["empty_prediction_rate"],
                "baseline_mean_dice": reference["mean_dice"],
                "dice_delta_vs_baseline": current["mean_dice"] - reference["mean_dice"],
                "dice_relative_change_pct": _relative_change(current["mean_dice"], reference["mean_dice"]),
                "paired_bootstrap_delta_mean": bootstrap["delta_mean"],
                "paired_bootstrap_ci_lower": bootstrap["ci_lower"],
                "paired_bootstrap_ci_upper": bootstrap["ci_upper"],
                "paired_bootstrap_sample_count": bootstrap["sample_count"],
                "paired_bootstrap_repetitions": bootstrap["repetitions"],
                "bootstrap_unit": bootstrap["bootstrap_unit"],
            }
            class_rows.append(row)

    size_rows: list[JsonDict] = []
    for record in records:
        base_by_size = {row["size_bin"]: row for row in baseline.size_rows}
        for size_bin in SIZE_BINS:
            current = next(row for row in record.size_rows if row["size_bin"] == size_bin)
            reference = base_by_size[size_bin]
            row = {
                "experiment_id": record.identifier,
                "experiment_name": record.display_name,
                "evaluation_method": record.evaluation_method,
                "size_bin": size_bin,
                "sample_count": current["sample_count"],
                "mean_dice": current["mean_dice"],
                "mean_iou": current["mean_iou"],
                "mean_precision": current["mean_precision"],
                "mean_recall": current["mean_recall"],
                "mean_specificity": current["mean_specificity"],
                "mean_pixel_accuracy": current["mean_pixel_accuracy"],
                "empty_prediction_rate": current["empty_prediction_rate"],
                "baseline_mean_dice": reference["mean_dice"],
                "dice_delta_vs_baseline": None if current["mean_dice"] is None or reference["mean_dice"] is None else current["mean_dice"] - reference["mean_dice"],
                "dice_relative_change_pct": _relative_change(current["mean_dice"], reference["mean_dice"]),
            }
            size_rows.append(row)

    baseline_improvement: list[JsonDict] = []
    for record in records:
        for field in INTEGRATED_METRIC_FIELDS:
            baseline_value = baseline.metrics.get(field)
            experiment_value = record.metrics.get(field)
            baseline_improvement.append(
                {
                    "scope": "overall",
                    "subgroup": "all_validation_samples",
                    "experiment_id": record.identifier,
                    "experiment_name": record.display_name,
                    "metric": field,
                    "baseline_value": baseline_value,
                    "experiment_value": experiment_value,
                    "absolute_delta_vs_baseline": None if baseline_value is None or experiment_value is None else experiment_value - baseline_value,
                    "relative_change_pct_vs_baseline": _relative_change(experiment_value, baseline_value),
                    "direction_preference": "lower" if field in {"class_dice_gap", "empty_prediction_rate"} else "higher",
                }
            )
        for class_name in CLASS_NAMES:
            reference = next(row for row in baseline.class_rows if row["class_label"] == class_name)
            current = next(row for row in record.class_rows if row["class_label"] == class_name)
            baseline_improvement.append(
                {
                    "scope": "class",
                    "subgroup": class_name,
                    "experiment_id": record.identifier,
                    "experiment_name": record.display_name,
                    "metric": "mean_dice",
                    "baseline_value": reference["mean_dice"],
                    "experiment_value": current["mean_dice"],
                    "absolute_delta_vs_baseline": current["mean_dice"] - reference["mean_dice"],
                    "relative_change_pct_vs_baseline": _relative_change(current["mean_dice"], reference["mean_dice"]),
                    "direction_preference": "higher",
                }
            )
        for size_bin in SIZE_BINS:
            reference = next(row for row in baseline.size_rows if row["size_bin"] == size_bin)
            current = next(row for row in record.size_rows if row["size_bin"] == size_bin)
            baseline_improvement.append(
                {
                    "scope": "size",
                    "subgroup": size_bin,
                    "experiment_id": record.identifier,
                    "experiment_name": record.display_name,
                    "metric": "mean_dice",
                    "baseline_value": reference["mean_dice"],
                    "experiment_value": current["mean_dice"],
                    "absolute_delta_vs_baseline": None if current["mean_dice"] is None or reference["mean_dice"] is None else current["mean_dice"] - reference["mean_dice"],
                    "relative_change_pct_vs_baseline": _relative_change(current["mean_dice"], reference["mean_dice"]),
                    "direction_preference": "higher",
                }
            )

    return experiment_rows, class_rows, size_rows, baseline_improvement, {
        "bootstrap_repetitions": bootstrap_repetitions,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_unit": "Validation image",
        "class_results": {
            identifier: {class_name: bootstrap_by_experiment_class[(identifier, class_name)] for class_name in CLASS_NAMES}
            for identifier in EXPECTED_EXPERIMENTS
        },
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _short_class(value: str) -> str:
    return value.replace("_tumor", "").capitalize()


def _format_value(value: Any, digits: int = 4) -> str:
    if value is None or value == "":
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "—"
    return f"{number:.{digits}f}"


def _save_figure(figure: Any, figures_dir: Path, stem: str) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{stem}.png"
    svg_path = figures_dir / f"{stem}.svg"
    figure.tight_layout()
    figure.savefig(png_path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    figure.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return [f"figures/{png_path.name}", f"figures/{svg_path.name}"]


def _empty_axis(axis: Any, message: str) -> None:
    axis.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    axis.set_axis_off()


def _bar_metric(
    records: Sequence[ExperimentArtifact],
    field: str,
    title: str,
    ylabel: str,
    stem: str,
    figures_dir: Path,
    *,
    lower_is_better: bool = False,
) -> list[str]:
    figure, axis = plt.subplots(figsize=(10.5, 5.8))
    values = [record.metrics.get(field) for record in records]
    valid = [value is not None for value in values]
    if not any(valid):
        _empty_axis(axis, f"{title}\nMetric unavailable in the selected artifacts")
    else:
        positions = np.arange(len(records))
        bars = axis.bar(positions, [float(value) if value is not None else np.nan for value in values], color=[COLORS[record.identifier] for record in records])
        axis.set_xticks(positions, [record.identifier for record in records])
        axis.set_ylim(bottom=0 if field != "class_dice_gap" else 0)
        if field not in {"training_time_seconds", "validation_inference_time_seconds", "peak_gpu_memory_mb"}:
            axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, values):
            if value is not None:
                axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), _format_value(value), ha="center", va="bottom", fontsize=8)
        if lower_is_better:
            axis.text(0.99, 0.98, "Lower is preferable", transform=axis.transAxes, ha="right", va="top", fontsize=9, color="#475569")
    return _save_figure(figure, figures_dir, stem)


def _grouped_class_dice(records: Sequence[ExperimentArtifact], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(11, 6))
    positions = np.arange(len(CLASS_NAMES))
    width = 0.11
    for index, record in enumerate(records):
        by_class = {row["class_label"]: row for row in record.class_rows}
        values = [by_class[name]["mean_dice"] for name in CLASS_NAMES]
        axis.bar(positions + (index - (len(records) - 1) / 2) * width, values, width=width, label=record.identifier, color=COLORS[record.identifier])
    axis.set_xticks(positions, [_short_class(name) for name in CLASS_NAMES])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Mean per-image Dice")
    axis.set_title("Class-wise Dice Grouped Comparison")
    axis.legend(ncol=4, fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    return _save_figure(figure, figures_dir, "classwise_dice_grouped_bar")


def _heatmap(records: Sequence[ExperimentArtifact], groups: Sequence[str], group_field: str, metric_field: str, title: str, stem: str, figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(10.5, 5.8))
    matrix = np.full((len(records), len(groups)), np.nan, dtype=float)
    for row_index, record in enumerate(records):
        source = record.class_rows if group_field == "class_label" else record.size_rows
        lookup = {row[group_field]: row for row in source}
        for column_index, group in enumerate(groups):
            value = lookup[group].get(metric_field)
            if value is not None:
                matrix[row_index, column_index] = float(value)
    image = axis.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(np.arange(len(groups)), [_short_class(group) if group_field == "class_label" else group.capitalize() for group in groups])
    axis.set_yticks(np.arange(len(records)), [record.identifier for record in records])
    axis.set_title(title)
    axis.set_xlabel("Tumor class" if group_field == "class_label" else "Tumor size bin")
    axis.set_ylabel("Experiment")
    figure.colorbar(image, ax=axis, label="Mean Dice")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            axis.text(column_index, row_index, "—" if np.isnan(value) else f"{value:.3f}", ha="center", va="center", color="black" if np.isnan(value) or value < 0.65 else "white", fontsize=8)
    return _save_figure(figure, figures_dir, stem)


def _improvement_bar(records: Sequence[ExperimentArtifact], figures_dir: Path) -> list[str]:
    baseline = records[0]
    reference = next(row for row in baseline.class_rows if row["class_label"] == "glioma_tumor")
    figure, axis = plt.subplots(figsize=(10.5, 5.8))
    values = []
    labels = []
    colors = []
    for record in records:
        current = next(row for row in record.class_rows if row["class_label"] == "glioma_tumor")
        values.append(float(current["mean_dice"] - reference["mean_dice"]))
        labels.append(record.identifier)
        colors.append(COLORS[record.identifier])
    positions = np.arange(len(records))
    bars = axis.bar(positions, values, color=colors)
    axis.axhline(0, color="#334155", linewidth=0.9)
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Glioma mean Dice delta vs S00")
    axis.set_title("Glioma Dice Improvement over Baseline")
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:+.4f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=8)
    return _save_figure(figure, figures_dir, "glioma_dice_improvement_vs_baseline")


def _scatter(records: Sequence[ExperimentArtifact], x_field: str, y_field: str, title: str, xlabel: str, ylabel: str, stem: str, figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(8.5, 6.4))
    valid = [record for record in records if record.metrics.get(x_field) is not None and record.metrics.get(y_field) is not None]
    if not valid:
        _empty_axis(axis, f"{title}\nMetrics unavailable")
    else:
        for record in valid:
            x_value = float(record.metrics[x_field])
            y_value = float(record.metrics[y_field])
            axis.scatter(x_value, y_value, s=110, color=COLORS[record.identifier], edgecolor="white", linewidth=0.8, label=record.identifier)
            axis.annotate(record.identifier, (x_value, y_value), xytext=(5, 5), textcoords="offset points", fontsize=9)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(alpha=0.25)
    return _save_figure(figure, figures_dir, stem)


def _pareto(records: Sequence[ExperimentArtifact], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(8.5, 6.4))
    valid = [record for record in records if record.metrics.get("mean_dice") is not None and record.metrics.get("class_dice_gap") is not None]
    if not valid:
        _empty_axis(axis, "Mean Dice vs Class Dice Gap Pareto Analysis\nMetrics unavailable")
    else:
        for record in valid:
            x_value = float(record.metrics["class_dice_gap"])
            y_value = float(record.metrics["mean_dice"])
            axis.scatter(x_value, y_value, s=110, color=COLORS[record.identifier], edgecolor="white", linewidth=0.8)
            axis.annotate(record.identifier, (x_value, y_value), xytext=(5, 5), textcoords="offset points", fontsize=9)
        axis.set_xlabel("Class Dice gap (lower is better)")
        axis.set_ylabel("Mean Dice (higher is better)")
        axis.set_title("Mean Dice vs Class Dice Gap Pareto Analysis")
        axis.grid(alpha=0.25)
        if len(valid) > 1:
            frontier = []
            for record in valid:
                dominated = any(
                    other is not record
                    and float(other.metrics["mean_dice"]) >= float(record.metrics["mean_dice"])
                    and float(other.metrics["class_dice_gap"]) <= float(record.metrics["class_dice_gap"])
                    and (
                        float(other.metrics["mean_dice"]) > float(record.metrics["mean_dice"])
                        or float(other.metrics["class_dice_gap"]) < float(record.metrics["class_dice_gap"])
                    )
                    for other in valid
                )
                if not dominated:
                    frontier.append(record)
            frontier = sorted(frontier, key=lambda item: float(item.metrics["class_dice_gap"]))
            if len(frontier) > 1:
                axis.plot([float(item.metrics["class_dice_gap"]) for item in frontier], [float(item.metrics["mean_dice"]) for item in frontier], color="#334155", linestyle="--", linewidth=1.1, label="Non-dominated frontier")
                axis.legend()
    return _save_figure(figure, figures_dir, "mean_dice_vs_class_dice_gap_pareto")


def _learning_curve(records: Sequence[ExperimentArtifact], field: str, title: str, stem: str, figures_dir: Path, ylabel: str = "Dice") -> list[str]:
    figure, axis = plt.subplots(figsize=(10.5, 5.8))
    plotted = False
    for record in records:
        points = [(row["epoch"], row.get(field)) for row in record.history if row.get(field) is not None]
        if not points:
            continue
        plotted = True
        axis.plot([point[0] for point in points], [point[1] for point in points], marker="o", markersize=3.5, linewidth=1.6, color=COLORS[record.identifier], label=record.identifier)
    if not plotted:
        _empty_axis(axis, f"{title}\nMetric unavailable in all history artifacts")
    else:
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.legend(ncol=4, fontsize=8)
        axis.grid(alpha=0.25)
        if field != "validation_mean_dice":
            missing = [record.identifier for record in records if not any(row.get(field) is not None for row in record.history)]
            if missing:
                axis.text(0.99, 0.02, "Unavailable: " + ", ".join(missing), transform=axis.transAxes, ha="right", va="bottom", fontsize=8, color="#475569")
    return _save_figure(figure, figures_dir, stem)


def _efficiency_scatter(records: Sequence[ExperimentArtifact], x_field: str, title: str, xlabel: str, stem: str, figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(8.8, 6.2))
    valid = [record for record in records if getattr(record, x_field) is not None]
    if not valid:
        _empty_axis(axis, f"{title}\nTiming or memory artifact unavailable")
    else:
        for record in valid:
            x_value = float(getattr(record, x_field))
            y_value = float(record.metrics["mean_dice"])
            axis.scatter(x_value, y_value, s=115, color=COLORS[record.identifier], edgecolor="white", linewidth=0.8)
            axis.annotate(record.identifier, (x_value, y_value), xytext=(5, 5), textcoords="offset points", fontsize=9)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Mean Dice")
        axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.grid(alpha=0.25)
    return _save_figure(figure, figures_dir, stem)


def _resolution_figure(record: ExperimentArtifact, figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(11, 6.2))
    if not record.resolution_analysis:
        _empty_axis(axis, "S05 resolution comparison\nArtifact unavailable")
    else:
        methods = ["native", "existing_common_direct_input", "corrected_common_output_resize"]
        labels = ["Native 512", "Legacy common\n(direct 256 input)", "Corrected common\n(native input → 256 output)"]
        fields = [("mean_dice", "Mean Dice"), ("mean_iou", "Mean IoU"), ("class_macro_dice", "Macro Dice"), ("worst_class_dice", "Worst Class Dice")]
        positions = np.arange(len(methods))
        width = 0.18
        for index, (field, label) in enumerate(fields):
            values = [record.resolution_analysis["methods"][method]["metrics"].get(field) for method in methods]
            axis.bar(positions + (index - 1.5) * width, values, width=width, label=label)
        axis.set_xticks(positions, labels)
        axis.set_ylim(0, 1)
        axis.set_ylabel("Metric value")
        axis.set_title("S05 Native / Legacy Common / Corrected Common Resolution")
        axis.legend(fontsize=8)
        axis.grid(axis="y", alpha=0.25)
    return _save_figure(figure, figures_dir, "s05_resolution_comparison")


def _per_image_distribution(records: Sequence[ExperimentArtifact], figures_dir: Path) -> list[str]:
    figure, axes = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.3, 1]})
    dice_values = [[float(row["dice"]) for row in record.predictions] for record in records]
    axes[0].boxplot(dice_values, tick_labels=[record.identifier for record in records], showmeans=True, patch_artist=True, boxprops={"facecolor": "#dbeafe"})
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Per-image Dice")
    axes[0].set_title("Shared Validation Sample Dice Distributions")
    axes[0].grid(axis="y", alpha=0.25)
    baseline = records[0]
    baseline_by_id = {row["sample_id"]: row for row in baseline.predictions}
    delta_values = []
    for record in records:
        delta_values.append([float(row["dice"]) - float(baseline_by_id[row["sample_id"]]["dice"]) for row in record.predictions])
    axes[1].boxplot(delta_values, tick_labels=[record.identifier for record in records], showmeans=True, patch_artist=True, boxprops={"facecolor": "#dcfce7"})
    axes[1].axhline(0, color="#334155", linewidth=0.9)
    axes[1].set_ylabel("Per-image Dice change vs S00")
    axes[1].set_title("Paired Dice Change Distribution")
    axes[1].grid(axis="y", alpha=0.25)
    figure.suptitle("Same Validation Sample IDs · Image-level Comparison", y=1.02)
    return _save_figure(figure, figures_dir, "validation_per_image_dice_distributions")


def generate_figures(records: Sequence[ExperimentArtifact], figures_dir: Path) -> list[str]:
    paths: list[str] = []
    paths.extend(_bar_metric(records, "mean_dice", "Overall Mean Dice Comparison", "Mean per-image Dice", "overall_mean_dice_comparison", figures_dir))
    paths.extend(_bar_metric(records, "mean_iou", "Mean IoU Comparison", "Mean per-image IoU", "mean_iou_comparison", figures_dir))
    paths.extend(_bar_metric(records, "class_macro_dice", "Macro Dice Comparison", "Macro Dice across tumor classes", "macro_dice_comparison", figures_dir))
    paths.extend(_grouped_class_dice(records, figures_dir))
    paths.extend(_heatmap(records, CLASS_NAMES, "class_label", "mean_dice", "Experiment × Tumor Class Performance Heatmap", "experiment_tumor_class_dice_heatmap", figures_dir))
    paths.extend(_heatmap(records, SIZE_BINS, "size_bin", "mean_dice", "Experiment × Tumor Size Performance Heatmap", "experiment_tumor_size_dice_heatmap", figures_dir))
    paths.extend(_improvement_bar(records, figures_dir))
    paths.extend(_bar_metric(records, "class_dice_gap", "Class Dice Gap Comparison", "Maximum class Dice − minimum class Dice", "class_dice_gap_comparison", figures_dir, lower_is_better=True))
    paths.extend(_bar_metric(records, "worst_class_dice", "Worst Class Dice Comparison", "Worst tumor-class mean Dice", "worst_class_dice_comparison", figures_dir))
    paths.extend(_bar_metric(records, "empty_prediction_rate", "Empty Prediction Rate Comparison", "Empty prediction rate", "empty_prediction_rate_comparison", figures_dir, lower_is_better=True))
    paths.extend(_scatter(records, "mean_dice", "class_macro_dice", "Mean Dice vs Macro Dice", "Mean Dice", "Class Macro Dice", "mean_dice_vs_macro_dice_scatter", figures_dir))
    paths.extend(_scatter(records, "mean_dice", "glioma_dice", "Mean Dice vs Glioma Dice", "Mean Dice", "Glioma Dice", "mean_dice_vs_glioma_dice_scatter", figures_dir))
    paths.extend(_pareto(records, figures_dir))
    paths.extend(_learning_curve(records, "validation_mean_dice", "Validation Dice Learning Curves", "validation_dice_learning_curves", figures_dir))
    paths.extend(_learning_curve(records, "validation_class_macro_dice", "Validation Macro Dice Learning Curves", "validation_macro_dice_learning_curves", figures_dir))
    paths.extend(_learning_curve(records, "validation_glioma_dice", "Glioma Dice Learning Curves", "glioma_dice_learning_curves", figures_dir))
    paths.extend(_efficiency_scatter(records, "training_time_seconds", "Training Time vs Performance", "Training time (seconds)", "training_time_vs_performance", figures_dir))
    paths.extend(_efficiency_scatter(records, "peak_gpu_memory_mb", "GPU Memory vs Performance", "Peak GPU memory (MiB)", "gpu_memory_vs_performance", figures_dir))
    s05 = next(record for record in records if record.identifier == "S05")
    paths.extend(_resolution_figure(s05, figures_dir))
    paths.extend(_per_image_distribution(records, figures_dir))
    return paths


# ---------------------------------------------------------------------------
# Summary, HTML report, and output publication
# ---------------------------------------------------------------------------


def _selection_candidates(records: Sequence[ExperimentArtifact]) -> JsonDict:
    def best_for(field: str, maximize: bool) -> list[JsonDict]:
        valid = [record for record in records if record.metrics.get(field) is not None]
        if not valid:
            return []
        values = [float(record.metrics[field]) for record in valid]
        target = max(values) if maximize else min(values)
        return [
            {"experiment_id": record.identifier, "experiment_name": record.display_name, "value": float(record.metrics[field])}
            for record in valid
            if abs(float(record.metrics[field]) - target) <= COMPARISON_TOLERANCE
        ]

    valid_tradeoff = [record for record in records if record.metrics.get("mean_dice") is not None and record.metrics.get("class_dice_gap") is not None]
    pareto_ids: list[str] = []
    for record in valid_tradeoff:
        dominated = any(
            other is not record
            and float(other.metrics["mean_dice"]) >= float(record.metrics["mean_dice"])
            and float(other.metrics["class_dice_gap"]) <= float(record.metrics["class_dice_gap"])
            and (
                float(other.metrics["mean_dice"]) > float(record.metrics["mean_dice"])
                or float(other.metrics["class_dice_gap"]) < float(record.metrics["class_dice_gap"])
            )
            for other in valid_tradeoff
        )
        if not dominated:
            pareto_ids.append(record.identifier)
    return {
        "final_model_not_selected": True,
        "highest_mean_dice": best_for("mean_dice", True),
        "highest_class_macro_dice": best_for("class_macro_dice", True),
        "highest_worst_class_dice": best_for("worst_class_dice", True),
        "lowest_class_dice_gap": best_for("class_dice_gap", False),
        "lowest_empty_prediction_rate": best_for("empty_prediction_rate", False),
        "mean_dice_vs_class_dice_gap_non_dominated": pareto_ids,
        "interpretation": {
            "mean_dice": "Global per-image average; may favor prevalent or easier tumor patterns.",
            "class_macro_dice": "Equal-weight average across the three tumor classes.",
            "worst_class_dice": "Lowest class mean Dice; highlights the weakest class.",
            "class_dice_gap": "Maximum class Dice minus minimum class Dice; lower indicates better class balance.",
        },
    }


def _strategy_tradeoffs(record: ExperimentArtifact) -> str:
    identifier = record.identifier
    if identifier == "S00":
        return "Reference U-Net with the simplest training setup and the lowest architectural confounding."
    if identifier == "S01":
        return "Class-balanced sampling increases minority-class exposure. Sampling with replacement can increase training variance and does not guarantee a higher global Dice."
    if identifier == "S02":
        return "Focal Dice emphasizes difficult foreground errors. Its loss scale is not a cross-experiment ranking metric because the objective differs from other runs."
    if identifier == "S03":
        return "ImageNet-pretrained ResNet34 features may improve representation quality. The encoder adds parameters and memory, and transfer behavior for grayscale MRI is a separate assumption."
    if identifier == "S04":
        return "Attention gates can suppress irrelevant skip features. They add model complexity and compute without isolating a single data or loss change."
    if identifier == "S05":
        return "512×512 input preserves finer spatial detail. It increases compute and memory, and the corrected 512-input-to-256-output protocol must be used for fair general comparison."
    return "This run combines pretrained ResNet34 features and class-balanced sampling. It may improve minority performance, but the combined design does not isolate either strategy alone and can increase compute and memory."


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], *, max_rows: int | None = None) -> str:
    visible = rows if max_rows is None else rows[:max_rows]
    cells = ["<table><thead><tr>"]
    cells.extend(f"<th>{html.escape(str(header))}</th>" for header in headers)
    cells.append("</tr></thead><tbody>")
    for row in visible:
        cells.append("<tr>")
        cells.extend(f"<td>{html.escape(_format_value(value) if isinstance(value, (int, float)) else ("—" if value is None else str(value)))}</td>" for value in row)
        cells.append("</tr>")
    cells.append("</tbody></table>")
    return "".join(cells)


def _figure_html(paths: Sequence[str], title: str) -> str:
    png = next((path for path in paths if path.endswith(".png")), None)
    if png is None:
        return ""
    return f'<figure><img src="{html.escape(png)}" alt="{html.escape(title)}"><figcaption>{html.escape(title)} · PNG preview; SVG is available beside it.</figcaption></figure>'


def render_html_report(
    records: Sequence[ExperimentArtifact],
    experiment_rows: Sequence[Mapping[str, Any]],
    class_rows: Sequence[Mapping[str, Any]],
    size_rows: Sequence[Mapping[str, Any]],
    baseline_improvement: Sequence[Mapping[str, Any]],
    bootstrap_summary: Mapping[str, Any],
    integrity: Mapping[str, Any],
    selection: Mapping[str, Any],
    figure_paths: Sequence[str],
    warnings: Sequence[str],
) -> str:
    figure_by_stem = {Path(path).stem: path for path in figure_paths if path.endswith(".png")}
    baseline = records[0]
    mean_candidate = selection["highest_mean_dice"]
    macro_candidate = selection["highest_class_macro_dice"]
    worst_candidate = selection["highest_worst_class_dice"]
    executive = [
        "All rows use Validation artifacts and 256×256 metric output resolution.",
        f"The highest Mean Dice candidate is {', '.join(item['experiment_id'] for item in mean_candidate) if mean_candidate else 'unavailable'}.",
        f"The highest Class Macro Dice candidate is {', '.join(item['experiment_id'] for item in macro_candidate) if macro_candidate else 'unavailable'}.",
        f"The highest Worst Class Dice candidate is {', '.join(item['experiment_id'] for item in worst_candidate) if worst_candidate else 'unavailable'}.",
        "These candidates are reported separately. This phase does not finalize a model.",
    ]
    configuration_rows = [
        [
            row["experiment_id"],
            row["experiment_name"],
            row["model_name"],
            row["sampling_policy"],
            row["loss_name"],
            row["input_resolution"],
            row["metric_output_resolution"],
            "yes" if row["pretrained_encoder"] else "no",
        ]
        for row in experiment_rows
    ]
    overall_headers = ["Experiment", "Mean Dice", "Mean IoU", "Macro Dice", "Macro IoU", "Precision", "Recall", "Specificity", "Pixel Accuracy", "Worst Class Dice", "Class Dice Gap", "Empty Prediction Rate", "Glioma Dice"]
    overall_rows = [
        [
            row["experiment_id"], row["mean_dice"], row["mean_iou"], row["class_macro_dice"], row["class_macro_iou"], row["precision"], row["recall"], row["specificity"], row["pixel_accuracy"], row["worst_class_dice"], row["class_dice_gap"], row["empty_prediction_rate"], row["glioma_dice"],
        ]
        for row in experiment_rows
    ]
    class_table_rows = [
        [row["experiment_id"], _short_class(row["class_label"]), row["sample_count"], row["mean_dice"], row["mean_iou"], row["dice_delta_vs_baseline"], row["paired_bootstrap_ci_lower"], row["paired_bootstrap_ci_upper"]]
        for row in class_rows
    ]
    size_table_rows = [
        [row["experiment_id"], row["size_bin"], row["sample_count"], row["mean_dice"], row["dice_delta_vs_baseline"]]
        for row in size_rows
    ]
    efficiency_rows = [
        [row["experiment_id"], row["training_time_seconds"], row["validation_inference_time_seconds"], row["peak_gpu_memory_mb"], row["parameter_count_total"], row["mean_dice"], row["class_macro_dice"], row["worst_class_dice"]]
        for row in experiment_rows
    ]
    minority_rows = [
        [row["experiment_id"], row["experiment_name"], row["dice_delta_vs_baseline"], row["paired_bootstrap_ci_lower"], row["paired_bootstrap_ci_upper"], row["paired_bootstrap_sample_count"]]
        for row in class_rows
        if row["class_label"] == "glioma_tumor"
    ]
    resolution_html = ""
    s05 = next(record for record in records if record.identifier == "S05")
    if s05.resolution_analysis:
        resolution_rows = []
        for method in ("native", "existing_common_direct_input", "corrected_common_output_resize"):
            item = s05.resolution_analysis["methods"][method]
            resolution_rows.append([method, item["model_input_resolution"], item["metric_output_resolution"], item["metrics"]["mean_dice"], item["metrics"]["class_macro_dice"], item["metrics"]["worst_class_dice"], "yes" if item["general_comparison_use"] else "no"])
        resolution_html = _html_table(["S05 method", "Model input", "Metric output", "Mean Dice", "Macro Dice", "Worst Class Dice", "General comparison"], resolution_rows)
    strategy_rows = [[record.identifier, _strategy_tradeoffs(record)] for record in records]
    figure_order = [
        ("overall_mean_dice_comparison", "Overall Mean Dice Comparison"),
        ("mean_iou_comparison", "Mean IoU Comparison"),
        ("macro_dice_comparison", "Macro Dice Comparison"),
        ("classwise_dice_grouped_bar", "Class-wise Dice Grouped Bar Chart"),
        ("experiment_tumor_class_dice_heatmap", "Experiment × Tumor Class Performance Heatmap"),
        ("experiment_tumor_size_dice_heatmap", "Experiment × Tumor Size Performance Heatmap"),
        ("glioma_dice_improvement_vs_baseline", "Glioma Dice Improvement over Baseline"),
        ("class_dice_gap_comparison", "Class Dice Gap Comparison"),
        ("worst_class_dice_comparison", "Worst Class Dice Comparison"),
        ("empty_prediction_rate_comparison", "Empty Prediction Rate Comparison"),
        ("mean_dice_vs_macro_dice_scatter", "Mean Dice vs Macro Dice"),
        ("mean_dice_vs_glioma_dice_scatter", "Mean Dice vs Glioma Dice"),
        ("mean_dice_vs_class_dice_gap_pareto", "Mean Dice vs Class Dice Gap Pareto Analysis"),
        ("validation_dice_learning_curves", "Validation Dice Learning Curves"),
        ("validation_macro_dice_learning_curves", "Validation Macro Dice Learning Curves"),
        ("glioma_dice_learning_curves", "Glioma Dice Learning Curves"),
        ("training_time_vs_performance", "Training Time vs Performance"),
        ("gpu_memory_vs_performance", "GPU Memory vs Performance"),
        ("s05_resolution_comparison", "S05 Resolution Evaluation"),
        ("validation_per_image_dice_distributions", "Shared Validation Sample Per-image Dice Distributions"),
    ]
    figures_html = "".join(_figure_html([figure_by_stem[stem]], title) for stem, title in figure_order if stem in figure_by_stem)
    warning_html = "".join(f"<li>{html.escape(str(item))}</li>" for item in warnings) or "<li>None.</li>"
    integrity_status = "PASS" if integrity.get("overall_pass") else "FAIL"
    integrity_color = "#166534" if integrity_status == "PASS" else "#b91c1c"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Segmentation Experiment Comparative Analysis</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0 auto; max-width: 1500px; padding: 2rem; color: #172033; background: #f8fafc; line-height: 1.45; }}
header, section {{ background: white; border: 1px solid #dbe3ef; border-radius: 12px; padding: 1.25rem 1.5rem; margin-bottom: 1.25rem; box-shadow: 0 2px 8px rgba(15,23,42,.04); }}
h1, h2, h3 {{ color: #0f172a; }}
h1 {{ margin-top: 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: .88rem; overflow-wrap: anywhere; }}
th, td {{ border: 1px solid #dbe3ef; padding: .45rem .5rem; text-align: left; vertical-align: top; }}
th {{ background: #eff6ff; color: #1e3a8a; }}
figure {{ margin: 1.5rem 0; padding: .75rem; border: 1px solid #e2e8f0; border-radius: 8px; background: #fff; }}
figure img {{ display: block; width: 100%; height: auto; }}
figcaption {{ color: #475569; font-size: .85rem; margin-top: .5rem; }}
.status {{ color: white; background: {integrity_color}; display: inline-block; padding: .3rem .65rem; border-radius: 999px; font-weight: 700; }}
.note {{ background: #f1f5f9; border-left: 4px solid #64748b; padding: .7rem 1rem; }}
.warning {{ background: #fff7ed; border-left: 4px solid #ea580c; padding: .7rem 1rem; }}
ul {{ padding-left: 1.4rem; }}
.small {{ color: #475569; font-size: .9rem; }}
</style>
</head>
<body>
<header>
<h1>Phase 11.7 · Segmentation Experiment Comparative Analysis</h1>
<p><span class="status">Integrity checks: {integrity_status}</span></p>
<ul>{''.join(f'<li>{html.escape(item)}</li>' for item in executive)}</ul>
<p class="small">Generated from existing JSON/CSV artifacts only. No image, mask, checkpoint, manifest row, Test asset, or GPU inference was used by this comparison stage.</p>
</header>

<section><h2>Executive Summary</h2>
<p>Mean Dice, Class Macro Dice, and Worst Class Dice answer different model-selection questions. Mean Dice summarizes the average Validation image, Macro Dice gives each tumor class equal weight, and Worst Class Dice exposes the weakest class. The candidate lists above remain separate because a single aggregate does not capture all three goals.</p>
</section>

<section><h2>Experiment Configuration</h2>
{_html_table(["ID", "Experiment", "Model", "Sampling", "Loss", "Input", "Metric output", "Pretrained"], configuration_rows)}
<p class="small">The loss column documents the training objective. Loss values are intentionally absent from performance rankings because the objectives differ across experiments.</p>
</section>

<section><h2>Evaluation Protocol and Integrity Checks</h2>
<p>Validation-only evaluation uses the existing per-image and aggregate artifacts. The common metric output resolution is 256×256. S05 general-comparison rows come from the corrected native-input, native-logit-to-256-output recheck. S05 legacy direct-input common metrics appear only in the resolution section. S03 re-evaluation checks native, legacy common, and corrected common equivalence at 256×256.</p>
<p>Integrity status: <strong>{integrity_status}</strong>. The machine-readable details are in <code>evaluation_integrity_checks.json</code>.</p>
<div class="warning"><strong>Non-fatal artifact notes</strong><ul>{warning_html}</ul></div>
</section>

<section><h2>Overall Performance</h2>
{_html_table(overall_headers, overall_rows)}
{_figure_html([figure_by_stem["overall_mean_dice_comparison"]], "Overall Mean Dice Comparison") if "overall_mean_dice_comparison" in figure_by_stem else ""}
{_figure_html([figure_by_stem["mean_iou_comparison"]], "Mean IoU Comparison") if "mean_iou_comparison" in figure_by_stem else ""}
{_figure_html([figure_by_stem["macro_dice_comparison"]], "Macro Dice Comparison") if "macro_dice_comparison" in figure_by_stem else ""}
</section>

<section><h2>Class-wise Performance</h2>
{_html_table(["ID", "Class", "Count", "Mean Dice", "Mean IoU", "Dice Δ vs S00", "Paired CI low", "Paired CI high"], class_table_rows)}
{_figure_html([figure_by_stem["classwise_dice_grouped_bar"]], "Class-wise Dice Grouped Bar Chart") if "classwise_dice_grouped_bar" in figure_by_stem else ""}
{_figure_html([figure_by_stem["experiment_tumor_class_dice_heatmap"]], "Experiment × Tumor Class Performance Heatmap") if "experiment_tumor_class_dice_heatmap" in figure_by_stem else ""}
</section>

<section><h2>Tumor Size-wise Performance</h2>
{_html_table(["ID", "Size bin", "Count", "Mean Dice", "Dice Δ vs S00"], size_table_rows)}
{_figure_html([figure_by_stem["experiment_tumor_size_dice_heatmap"]], "Experiment × Tumor Size Performance Heatmap") if "experiment_tumor_size_dice_heatmap" in figure_by_stem else ""}
</section>

<section><h2>Minority Class Improvement</h2>
<p>Glioma is shown explicitly as the minority-class diagnostic view. The paired bootstrap interval resamples Validation images within the class, preserving each model's paired sample ID.</p>
{_html_table(["ID", "Experiment", "Glioma Dice Δ", "CI low", "CI high", "Paired count"], minority_rows)}
{_figure_html([figure_by_stem["glioma_dice_improvement_vs_baseline"]], "Glioma Dice Improvement over Baseline") if "glioma_dice_improvement_vs_baseline" in figure_by_stem else ""}
</section>

<section><h2>Class Performance Balance</h2>
<p>Class Dice Gap is lower-is-better. Worst Class Dice is higher-is-better. These views prevent a global average from hiding an underperforming tumor class.</p>
{_figure_html([figure_by_stem["class_dice_gap_comparison"]], "Class Dice Gap Comparison") if "class_dice_gap_comparison" in figure_by_stem else ""}
{_figure_html([figure_by_stem["worst_class_dice_comparison"]], "Worst Class Dice Comparison") if "worst_class_dice_comparison" in figure_by_stem else ""}
{_figure_html([figure_by_stem["empty_prediction_rate_comparison"]], "Empty Prediction Rate Comparison") if "empty_prediction_rate_comparison" in figure_by_stem else ""}
</section>

<section><h2>Learning Dynamics</h2>
<p>Learning curves are read from each run's history.csv. S05's per-epoch curves reflect its 512×512 training-resolution validation history; its final model-comparison row uses the corrected 256×256 metric output artifact. S00 does not have per-epoch class macro or glioma fields in its Phase 11.5 history, so those curves remain unavailable rather than reconstructed.</p>
{_figure_html([figure_by_stem["validation_dice_learning_curves"]], "Validation Dice Learning Curves") if "validation_dice_learning_curves" in figure_by_stem else ""}
{_figure_html([figure_by_stem["validation_macro_dice_learning_curves"]], "Validation Macro Dice Learning Curves") if "validation_macro_dice_learning_curves" in figure_by_stem else ""}
{_figure_html([figure_by_stem["glioma_dice_learning_curves"]], "Glioma Dice Learning Curves") if "glioma_dice_learning_curves" in figure_by_stem else ""}
</section>

<section><h2>Computational Efficiency</h2>
{_html_table(["ID", "Training seconds", "Validation inference seconds", "Peak GPU MiB", "Parameters", "Mean Dice", "Macro Dice", "Worst Dice"], efficiency_rows)}
{_figure_html([figure_by_stem["training_time_vs_performance"]], "Training Time vs Performance") if "training_time_vs_performance" in figure_by_stem else ""}
{_figure_html([figure_by_stem["gpu_memory_vs_performance"]], "GPU Memory vs Performance") if "gpu_memory_vs_performance" in figure_by_stem else ""}
</section>

<section><h2>Resolution Evaluation Correction</h2>
<p>S05 native 512 and corrected common-resolution results are separate evaluation views. The prior direct-input 256 common result is retained for robustness analysis and excluded from the general ranking.</p>
{resolution_html}
{_figure_html([figure_by_stem["s05_resolution_comparison"]], "S05 Native / Legacy Common / Corrected Common Resolution") if "s05_resolution_comparison" in figure_by_stem else ""}
</section>

<section><h2>Model Selection Trade-offs</h2>
{_html_table(["ID", "Trade-off interpretation"], strategy_rows)}
{_figure_html([figure_by_stem["mean_dice_vs_macro_dice_scatter"]], "Mean Dice vs Macro Dice") if "mean_dice_vs_macro_dice_scatter" in figure_by_stem else ""}
{_figure_html([figure_by_stem["mean_dice_vs_glioma_dice_scatter"]], "Mean Dice vs Glioma Dice") if "mean_dice_vs_glioma_dice_scatter" in figure_by_stem else ""}
{_figure_html([figure_by_stem["mean_dice_vs_class_dice_gap_pareto"]], "Mean Dice vs Class Dice Gap Pareto Analysis") if "mean_dice_vs_class_dice_gap_pareto" in figure_by_stem else ""}
<p>Candidate JSON separates highest Mean Dice, highest Macro Dice, highest Worst Class Dice, lowest class gap, and non-dominated Mean Dice/class-gap trade-offs. A final model requires a pre-declared decision rule and, later, a locked Test evaluation.</p>
</section>

<section><h2>Limitations</h2>
<ul>
<li>Only Validation artifacts were used. Test images and masks were neither loaded nor evaluated.</li>
<li>Patient IDs are unavailable. The paired bootstrap treats images as independent units, so the confidence intervals can be optimistic when multiple images belong to one patient.</li>
<li>The bootstrap interval is an image-level uncertainty summary, not a patient-level generalization interval.</li>
<li>Training time is the sum of recorded epoch durations when available. Validation inference time is reported only when an artifact persisted it. Missing values remain blank.</li>
<li>S05 general comparison uses corrected output-resize metrics. Native and legacy common results are not interchangeable with that row.</li>
<li>Training loss values have different definitions and are not used as a direct performance ranking.</li>
</ul>
{_figure_html([figure_by_stem["validation_per_image_dice_distributions"]], "Shared Validation Sample Per-image Dice Distributions") if "validation_per_image_dice_distributions" in figure_by_stem else ""}
</section>

<section><h2>Recommended Next Experiments</h2>
<ul>
<li>Pre-register a model-selection rule that combines global Mean Dice with class balance, then apply it unchanged to the locked Test stage.</li>
<li>Repeat uncertainty analysis with patient-level grouping when patient identifiers become available.</li>
<li>Run an isolated ablation of pretrained ResNet34 and class-balanced sampling so S06's combined effect can be decomposed.</li>
<li>Compare small-tumor performance with a resolution-aware or boundary-aware objective while preserving the 256×256 output protocol.</li>
<li>Record total wall-clock time and final best-checkpoint inference time consistently in future training artifacts.</li>
</ul>
</section>

<footer class="small">NeuroScope-AI Phase 11.7 · Artifact-only comparative analysis</footer>
</body>
</html>
"""


def build_integrity_report(records: Sequence[ExperimentArtifact], cross_checks: Mapping[str, Any], warnings: Sequence[str], output_absent: bool) -> JsonDict:
    experiment_checks = {record.identifier: record.integrity for record in records}
    s03 = next(record for record in records if record.identifier == "S03")
    s05 = next(record for record in records if record.identifier == "S05")
    checks = {
        "output_directory_absent_before_run": output_absent,
        "artifact_only_scope": {
            "images_loaded": False,
            "masks_loaded": False,
            "test_images_or_masks_loaded": False,
            "checkpoints_loaded": False,
            "gpu_inference_performed": False,
            "manifests_opened": False,
            "validation_metrics_source": "existing JSON/CSV artifacts",
        },
        "experiments": experiment_checks,
        "cross_experiment": cross_checks,
        "s03_re_evaluation_equivalence": s03.s03_equivalence,
        "s05_resolution_correction": s05.resolution_analysis,
        "warnings": list(warnings),
    }
    checks["overall_pass"] = bool(
        output_absent
        and all(record.integrity.get("selected_evaluation_fingerprints_match", False) for record in records)
        and bool(cross_checks.get("manifest_fingerprints", {}).get("matches"))
        and bool(cross_checks.get("manifest_split_counts", {}).get("matches"))
        and bool(cross_checks.get("size_bin_definition", {}).get("matches"))
        and bool(cross_checks.get("metric_output_resolution", {}).get("matches"))
        and bool(cross_checks.get("validation_sample_count", {}).get("matches"))
        and bool(cross_checks.get("validation_sample_ids", {}).get("matches"))
        and bool(cross_checks.get("class_and_size_labels", {}).get("matches"))
        and bool(s03.s03_equivalence and s03.s03_equivalence.get("equivalent"))
        and bool(s05.resolution_analysis and s05.resolution_analysis.get("integrity", {}).get("matches"))
    )
    return checks


def build_summary(
    records: Sequence[ExperimentArtifact],
    experiment_rows: Sequence[Mapping[str, Any]],
    class_rows: Sequence[Mapping[str, Any]],
    size_rows: Sequence[Mapping[str, Any]],
    baseline_improvement: Sequence[Mapping[str, Any]],
    bootstrap_summary: Mapping[str, Any],
    integrity: Mapping[str, Any],
    selection: Mapping[str, Any],
    figure_paths: Sequence[str],
) -> JsonDict:
    return {
        "schema_version": "1.0",
        "report_version": "segmentation-experiment-comparison-v1",
        "phase": "Phase 11.7",
        "status": "completed_artifact_only_validation_comparison",
        "evaluation_protocol": {
            "scope": "Validation_only",
            "test_images_masks_loaded": False,
            "test_evaluation_performed": False,
            "metric_output_resolution": COMMON_RESOLUTION,
            "prediction_threshold": 0.5,
            "loss_used_as_cross_experiment_rank": False,
            "s05_general_comparison_source": "corrected_common_resolution_recheck",
            "s05_legacy_common_source_used_only_for_resolution_robustness": True,
            "s03_native_common_equivalence_verified": bool(next(record for record in records if record.identifier == "S03").s03_equivalence and next(record for record in records if record.identifier == "S03").s03_equivalence.get("equivalent")),
        },
        "experiments": [
            {
                "experiment_id": record.identifier,
                "experiment_name": record.display_name,
                "training_directory": project_relative(record.directory),
                "evaluation_directory": project_relative(record.evaluation_directory),
                "evaluation_method": record.evaluation_method,
                "evaluation_scope": record.evaluation_scope,
                "input_resolution": record.input_resolution,
                "metric_output_resolution": record.metric_output_resolution,
                "source_files": record.source_files,
                "integrity": record.integrity,
            }
            for record in records
        ],
        "metrics": {
            "experiment_comparison": list(experiment_rows),
            "classwise_comparison_rows": len(class_rows),
            "sizewise_comparison_rows": len(size_rows),
            "baseline_improvement_rows": len(baseline_improvement),
        },
        "paired_bootstrap": bootstrap_summary,
        "model_selection_candidates": selection,
        "figures": list(figure_paths),
        "limitations": [
            "Patient IDs are unavailable; paired bootstrap resamples Validation images rather than patients.",
            "Only Validation artifacts were used. Test images and masks were not loaded or evaluated.",
            "S05 native and legacy direct-input common metrics are retained only for resolution robustness analysis.",
            "Missing artifact metrics are not estimated or hardcoded.",
        ],
        "integrity_checks_pass": bool(integrity.get("overall_pass")),
    }


def resolve_output_directory(value: Path) -> Path:
    output = resolve_path(value, "comparison output directory", must_exist=False, root=REPORTS_DIR)
    if output != Path(value).resolve() and not Path(value).is_absolute():
        output = resolve_path(value, "comparison output directory", must_exist=False, root=REPORTS_DIR)
    if output.exists():
        raise ComparisonError(f"Refusing to overwrite existing comparison output directory: {output}")
    if output.parent.name != "comparison" or output.parent.parent != SEGMENTATION_DIR.resolve():
        raise ComparisonError(f"Comparison output must be reports/segmentation/comparison/<new-directory>: {output}")
    return output


def _publish_staging(staging: Path, output: Path) -> None:
    if output.exists():
        raise ComparisonError(f"Comparison output appeared during execution; refusing to overwrite: {output}")
    staging.replace(output)


def run_comparison(args: argparse.Namespace) -> Path:
    output_dir = resolve_output_directory(args.output_dir)
    training_dir = resolve_path(args.training_dir, "segmentation training artifact directory", must_exist=True, root=SEGMENTATION_DIR)
    require_directory(training_dir, "segmentation training artifact directory")
    directories = discover_experiment_directories(args, training_dir)
    s03_directory = directories["S03"]
    s05_directory = directories["S05"]
    s03_recheck_default = training_dir / f"{s03_directory.name}_common_resolution_recheck_v1"
    s05_recheck_default = training_dir / "s05_unet_512_v1_common_resolution_recheck_v1"
    s03_recheck = _find_special_directory(args.s03_recheck_dir, s03_recheck_default, training_dir, "S03 common-resolution re-evaluation directory", "s03")
    s05_recheck = _find_special_directory(args.s05_corrected_dir, s05_recheck_default, training_dir, "S05 corrected common-resolution directory", "s05")
    warnings: list[str] = []
    records: list[ExperimentArtifact] = []
    for identifier in EXPECTED_EXPERIMENTS:
        special = s03_recheck if identifier == "S03" else s05_recheck if identifier == "S05" else None
        records.append(_load_experiment_record(identifier, directories[identifier], training_dir=training_dir, special_directory=special, warnings=warnings))
    records = sorted(records, key=lambda record: EXPECTED_EXPERIMENTS.index(record.identifier))
    cross_checks = _validate_cross_experiment_metadata(records, warnings)
    experiment_rows, class_rows, size_rows, baseline_improvement, bootstrap_summary = build_comparison_tables(records, args.bootstrap_repetitions, args.bootstrap_seed)
    selection = _selection_candidates(records)
    staging_parent = output_dir.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".experiment_comparison_v1_", dir=staging_parent))
    try:
        figures_dir = staging / "figures"
        figure_paths = generate_figures(records, figures_dir)
        integrity = build_integrity_report(records, cross_checks, warnings, output_absent=not output_dir.exists())
        if not integrity["overall_pass"]:
            raise ComparisonError("Evaluation integrity checks did not pass; no comparison bundle was published.")
        write_csv(
            staging / "experiment_comparison.csv",
            [
                "experiment_id", "experiment_name", "training_directory", "evaluation_directory", "evaluation_scope", "evaluation_method", "model_name", "input_resolution", "metric_output_resolution", "sampling_policy", "loss_name", "pretrained_encoder", "best_epoch", "completed_epochs", "training_time_seconds", "validation_inference_time_seconds", "peak_gpu_memory_mb", "parameter_count_total", "parameter_count_trainable", *INTEGRATED_METRIC_FIELDS,
            ],
            experiment_rows,
        )
        write_csv(
            staging / "classwise_comparison.csv",
            [
                "experiment_id", "experiment_name", "evaluation_method", "class_label", "sample_count", "mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_specificity", "mean_pixel_accuracy", "empty_prediction_rate", "baseline_mean_dice", "dice_delta_vs_baseline", "dice_relative_change_pct", "paired_bootstrap_delta_mean", "paired_bootstrap_ci_lower", "paired_bootstrap_ci_upper", "paired_bootstrap_sample_count", "paired_bootstrap_repetitions", "bootstrap_unit",
            ],
            class_rows,
        )
        write_csv(
            staging / "sizewise_comparison.csv",
            [
                "experiment_id", "experiment_name", "evaluation_method", "size_bin", "sample_count", "mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_specificity", "mean_pixel_accuracy", "empty_prediction_rate", "baseline_mean_dice", "dice_delta_vs_baseline", "dice_relative_change_pct",
            ],
            size_rows,
        )
        write_csv(
            staging / "baseline_improvement.csv",
            [
                "scope", "subgroup", "experiment_id", "experiment_name", "metric", "baseline_value", "experiment_value", "absolute_delta_vs_baseline", "relative_change_pct_vs_baseline", "direction_preference",
            ],
            baseline_improvement,
        )
        write_csv(
            staging / "computational_efficiency.csv",
            [
                "experiment_id", "experiment_name", "training_time_seconds", "validation_inference_time_seconds", "peak_gpu_memory_mb", "parameter_count_total", "parameter_count_trainable", "mean_dice", "class_macro_dice", "worst_class_dice", "training_time_source", "validation_inference_time_source", "peak_gpu_memory_source",
            ],
            [
                {
                    "experiment_id": record.identifier,
                    "experiment_name": record.display_name,
                    "training_time_seconds": record.training_time_seconds,
                    "validation_inference_time_seconds": record.validation_inference_seconds,
                    "peak_gpu_memory_mb": record.peak_gpu_memory_mb,
                    "parameter_count_total": record.parameter_counts.get("total"),
                    "parameter_count_trainable": record.parameter_counts.get("trainable"),
                    "mean_dice": record.metrics["mean_dice"],
                    "class_macro_dice": record.metrics["class_macro_dice"],
                    "worst_class_dice": record.metrics["worst_class_dice"],
                    "training_time_source": "sum_history_epoch_duration_seconds" if record.training_time_seconds is not None else "missing_epoch_duration_seconds",
                    "validation_inference_time_source": "selected_evaluation_metrics_or_best_epoch_history" if record.validation_inference_seconds is not None else "missing_selected_evaluation_inference_time",
                    "peak_gpu_memory_source": "max_history_peak_gpu_memory_mb" if record.peak_gpu_memory_mb is not None else "missing_peak_gpu_memory_mb",
                }
                for record in records
            ],
        )
        write_json(staging / "model_selection_candidates.json", selection)
        write_json(staging / "evaluation_integrity_checks.json", integrity)
        summary = build_summary(records, experiment_rows, class_rows, size_rows, baseline_improvement, bootstrap_summary, integrity, selection, figure_paths)
        write_json(staging / "comparison_summary.json", summary)
        report_html = render_html_report(records, experiment_rows, class_rows, size_rows, baseline_improvement, bootstrap_summary, integrity, selection, figure_paths, warnings)
        (staging / "segmentation_experiment_comparison_report.html").write_text(report_html, encoding="utf-8")
        expected_top_level = {
            "experiment_comparison.csv",
            "classwise_comparison.csv",
            "sizewise_comparison.csv",
            "baseline_improvement.csv",
            "computational_efficiency.csv",
            "model_selection_candidates.json",
            "comparison_summary.json",
            "evaluation_integrity_checks.json",
            "segmentation_experiment_comparison_report.html",
            "figures",
        }
        actual_top_level = {item.name for item in staging.iterdir()}
        if actual_top_level != expected_top_level:
            raise ComparisonError(f"Unexpected comparison output set: expected={sorted(expected_top_level)}, found={sorted(actual_top_level)}")
        _publish_staging(staging, output_dir)
        staging = Path()
    finally:
        if staging != Path():
            shutil.rmtree(staging, ignore_errors=True)
    return output_dir


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare existing Phase 11.5/11.6 segmentation Validation artifacts without loading data or checkpoints."
    )
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--s00-dir", type=Path, default=None)
    parser.add_argument("--s01-dir", type=Path, default=None)
    parser.add_argument("--s02-dir", type=Path, default=None)
    parser.add_argument("--s03-dir", type=Path, default=None)
    parser.add_argument("--s04-dir", type=Path, default=None)
    parser.add_argument("--s05-dir", type=Path, default=None)
    parser.add_argument("--s03-recheck-dir", type=Path, default=None)
    parser.add_argument("--s05-corrected-dir", type=Path, default=None)
    parser.add_argument("--bootstrap-repetitions", type=int, default=BOOTSTRAP_REPETITIONS)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args(argv)
    if args.bootstrap_repetitions < 100:
        parser.error("--bootstrap-repetitions must be at least 100.")
    if args.bootstrap_seed < 0:
        parser.error("--bootstrap-seed must be nonnegative.")
    return args


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        output = run_comparison(args)
    except (ComparisonError, OSError, ValueError, csv.Error, json.JSONDecodeError, RuntimeError) as exception:
        LOGGER.error("Segmentation experiment comparison did not complete: %s", exception)
        return 2
    LOGGER.info("Phase 11.7 segmentation experiment comparison created: %s", output)
    LOGGER.info("Only existing Validation JSON/CSV artifacts were read; Test assets, images, masks, checkpoints, and GPU inference were not used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
