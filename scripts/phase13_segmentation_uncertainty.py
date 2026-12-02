#!/usr/bin/env python3
"""Run the Phase 13 segmentation uncertainty and reliability analysis.

Phase 13 is a report-only analysis of the immutable Phase 12 S06 Test
prediction artifact.  It never loads the model, opens a checkpoint, performs
inference, changes the threshold, fits a calibration transform, or selects a
model.  The stored float16 probability maps and packed masks are decoded once
on CPU and all uncertainty, calibration, reliability, and failure-detection
results are derived from those arrays.

The implementation intentionally keeps the Phase 12 prediction schema strict:
``sample_ids``, ``probability_maps``, ``prediction_masks_packed``,
``ground_truth_masks_packed``, and ``mask_shape`` are read with
``allow_pickle=False``.  Full probability maps are never copied into the
Phase 13 output.  Gallery images are rendered from the existing prediction
artifact and, when the approved manifest and pairs are available, the exact
Phase 12 preprocessed grayscale image.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import logging
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from scipy import ndimage
from scipy.stats import spearmanr

import generate_segmentation_eda as segmentation_eda


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
SEGMENTATION_DIR = REPORTS_DIR / "segmentation"
DEFAULT_PHASE12_OUTPUT_DIR = SEGMENTATION_DIR / "final_test_evaluation" / "final_test_evaluation_v1"
DEFAULT_OUTPUT_DIR = SEGMENTATION_DIR / "uncertainty_analysis" / "uncertainty_analysis_v1"

PHASE = "Phase 13"
REPORT_VERSION = "segmentation-uncertainty-analysis-v1"
PHASE12_PHASE = "Phase 12"
PHASE12_REPORT_VERSION = "segmentation-final-test-evaluation-v1"
SELECTED_MODEL_ID = "S06"
LOCKED_THRESHOLD = 0.50
EXPECTED_TEST_SAMPLE_COUNT = 232
COMMON_RESOLUTION = 256
DEFAULT_CALIBRATION_BINS = 10
DEFAULT_BOUNDARY_BAND_WIDTH_PIXELS = 1
DEFAULT_HIGH_ENTROPY_PERCENTILE = 95.0
FIGURE_DPI = 160
GALLERY_DPI = 120
GALLERY_SIZE = 4
CLASS_NAMES = tuple(segmentation_eda.CLASS_NAMES)
CLASS_DISPLAY_NAMES = {
    "glioma_tumor": "Glioma",
    "meningioma_tumor": "Meningioma",
    "pituitary_tumor": "Pituitary",
}
SIZE_BINS = ("small", "medium", "large")
SIZE_DISPLAY_NAMES = {name: name.title() for name in SIZE_BINS}
HISTOGRAM_EDGES = np.linspace(0.0, 1.0, 51, dtype=np.float64)
CALIBRATION_EPSILON = 1e-7

LOGGER = logging.getLogger("neuroscope.phase13_segmentation_uncertainty")
JsonDict = dict[str, Any]


class SegmentationUncertaintyError(RuntimeError):
    """Raised when Phase 13 cannot prove a safe, reproducible analysis."""

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = dict(details or {})


@dataclass(frozen=True)
class PredictionArtifact:
    """Validated, decoded contents of the Phase 12 prediction archive."""

    prediction_metadata: JsonDict
    sample_ids: tuple[str, ...]
    probability_maps: np.ndarray
    prediction_masks: np.ndarray
    ground_truth_masks: np.ndarray
    mask_shape: tuple[int, int]
    threshold_mismatch_pixels: int


@dataclass(frozen=True)
class Phase12Bundle:
    """Phase 12 metadata plus the validated prediction artifact."""

    root: Path
    config: JsonDict
    summary: JsonDict
    integrity: JsonDict
    per_image_rows: tuple[JsonDict, ...]
    prediction: PredictionArtifact
    source_inventory_before: Mapping[str, JsonDict]


@dataclass
class ReliabilityAccumulator:
    """Streaming reliability bins and proper scoring sums for one scope."""

    n_bins: int
    count: np.ndarray
    score_sum: np.ndarray
    outcome_sum: np.ndarray
    n: int = 0
    positive_count: int = 0
    brier_sum: float = 0.0
    nll_sum: float = 0.0

    @classmethod
    def create(cls, n_bins: int) -> "ReliabilityAccumulator":
        if n_bins < 1:
            raise SegmentationUncertaintyError("Calibration bin count must be positive.")
        return cls(
            n_bins=n_bins,
            count=np.zeros(n_bins, dtype=np.int64),
            score_sum=np.zeros(n_bins, dtype=np.float64),
            outcome_sum=np.zeros(n_bins, dtype=np.float64),
        )

    def add(self, scores: np.ndarray, outcomes: np.ndarray) -> None:
        values = np.asarray(scores, dtype=np.float32).reshape(-1)
        labels = np.asarray(outcomes, dtype=np.float32).reshape(-1)
        if values.shape != labels.shape:
            raise SegmentationUncertaintyError("Reliability scores and outcomes have different lengths.")
        if values.size == 0:
            return
        if not np.isfinite(values).all() or np.any(values < 0.0) or np.any(values > 1.0):
            raise SegmentationUncertaintyError("Reliability scores must be finite values in [0,1].")
        if not np.isfinite(labels).all() or np.any((labels != 0.0) & (labels != 1.0)):
            raise SegmentationUncertaintyError("Reliability outcomes must be binary and finite.")
        clipped = np.clip(values, CALIBRATION_EPSILON, 1.0 - CALIBRATION_EPSILON)
        bin_indices = np.minimum((values * self.n_bins).astype(np.int64), self.n_bins - 1)
        self.n += int(values.size)
        self.positive_count += int(np.count_nonzero(labels))
        self.brier_sum += float(np.square(values - labels).sum(dtype=np.float64))
        self.nll_sum += float((-labels * np.log(clipped) - (1.0 - labels) * np.log(1.0 - clipped)).sum(dtype=np.float64))
        self.count += np.bincount(bin_indices, minlength=self.n_bins)
        self.score_sum += np.bincount(bin_indices, weights=values.astype(np.float64), minlength=self.n_bins)
        self.outcome_sum += np.bincount(bin_indices, weights=labels.astype(np.float64), minlength=self.n_bins)

    @property
    def negative_count(self) -> int:
        return self.n - self.positive_count

    def bin_rows(self, *, scope: str, calibration_type: str) -> list[JsonDict]:
        rows: list[JsonDict] = []
        for index in range(self.n_bins):
            lower = index / self.n_bins
            upper = (index + 1) / self.n_bins
            count = int(self.count[index])
            mean_score = float(self.score_sum[index] / count) if count else None
            mean_outcome = float(self.outcome_sum[index] / count) if count else None
            gap = abs(mean_score - mean_outcome) if count else None
            rows.append(
                {
                    "calibration_type": calibration_type,
                    "scope": scope,
                    "bin_index": index,
                    "lower_bound_inclusive": lower,
                    "upper_bound": 1.0 if index == self.n_bins - 1 else upper,
                    "count": count,
                    "fraction_of_scope": (count / self.n) if self.n else None,
                    "mean_confidence": mean_score,
                    "mean_outcome": mean_outcome,
                    "absolute_calibration_gap": gap,
                    "defined": bool(count),
                    "undefined_reason": "" if count else "empty_bin",
                }
            )
        return rows

    def metric_values(self) -> JsonDict:
        if self.n == 0:
            return {
                "sample_count": 0,
                "positive_count": 0,
                "negative_count": 0,
                "brier_score": None,
                "negative_log_likelihood": None,
                "expected_calibration_error": None,
                "max_calibration_error": None,
                "defined": False,
                "undefined_reason": "no_pixels",
            }
        nonempty = self.count > 0
        mean_score = np.zeros(self.n_bins, dtype=np.float64)
        mean_outcome = np.zeros(self.n_bins, dtype=np.float64)
        mean_score[nonempty] = self.score_sum[nonempty] / self.count[nonempty]
        mean_outcome[nonempty] = self.outcome_sum[nonempty] / self.count[nonempty]
        gaps = np.abs(mean_score[nonempty] - mean_outcome[nonempty])
        weighted = self.count[nonempty].astype(np.float64) / self.n
        return {
            "sample_count": self.n,
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "brier_score": float(self.brier_sum / self.n),
            "negative_log_likelihood": float(self.nll_sum / self.n),
            "expected_calibration_error": float(np.sum(weighted * gaps)),
            "max_calibration_error": float(np.max(gaps)) if gaps.size else None,
            "defined": True,
            "undefined_reason": "",
        }


@dataclass
class CalibrationAnalysis:
    metrics: list[JsonDict]
    bins: list[JsonDict]
    probability_histogram: np.ndarray
    confidence_histogram: np.ndarray
    bin_edges: np.ndarray


@dataclass
class AnalysisResult:
    per_image_rows: list[JsonDict]
    classwise_rows: list[JsonDict]
    sizewise_rows: list[JsonDict]
    class_size_rows: list[JsonDict]
    overall_uncertainty: JsonDict
    pixel_summary: JsonDict
    calibration: CalibrationAnalysis
    correlations: list[JsonDict]
    risk_coverage_rows: list[JsonDict]
    risk_coverage_summary: JsonDict
    error_detection_rows: list[JsonDict]
    error_details: JsonDict
    histograms: Mapping[str, np.ndarray]
    histogram_edges: np.ndarray


PER_IMAGE_FIELDS = (
    "sample_id",
    "class_label",
    "class_name",
    "size_bin",
    "size_name",
    "whole_image_mean_entropy",
    "predicted_foreground_mean_entropy",
    "predicted_foreground_entropy_defined",
    "predicted_boundary_mean_entropy",
    "predicted_boundary_entropy_defined",
    "non_boundary_foreground_mean_entropy",
    "non_boundary_foreground_entropy_defined",
    "background_mean_entropy",
    "background_entropy_defined",
    "high_percentile_entropy",
    "high_uncertainty_pixel_fraction",
    "foreground_mean_probability",
    "foreground_probability_defined",
    "mean_maximum_class_probability",
    "mean_prediction_margin",
    "predicted_foreground_pixels",
    "predicted_boundary_pixels",
    "boundary_band_pixels",
    "non_boundary_foreground_pixels",
    "background_pixels",
    "dice",
    "iou",
    "boundary_f1",
    "ground_truth_foreground_pixels",
    "false_positive_pixels",
    "false_negative_pixels",
    "error_pixels",
    "error_prevalence",
    "false_positive_mean_entropy",
    "false_negative_mean_entropy",
    "error_mean_entropy",
    "correct_mean_entropy",
    "boundary_band_error_fraction",
    "error_fraction_in_boundary_band",
)

GROUP_UNCERTAINTY_FIELDS = (
    "sample_count",
    "mean_whole_image_entropy",
    "median_whole_image_entropy",
    "q1_whole_image_entropy",
    "q3_whole_image_entropy",
    "mean_high_percentile_entropy",
    "mean_high_uncertainty_pixel_fraction",
    "mean_predicted_foreground_entropy",
    "predicted_foreground_defined_count",
    "predicted_foreground_defined_rate",
    "mean_predicted_boundary_entropy",
    "predicted_boundary_defined_count",
    "predicted_boundary_defined_rate",
    "mean_non_boundary_foreground_entropy",
    "non_boundary_foreground_defined_count",
    "non_boundary_foreground_defined_rate",
    "mean_background_entropy",
    "background_defined_count",
    "background_defined_rate",
    "mean_foreground_probability",
    "foreground_probability_defined_count",
    "foreground_probability_defined_rate",
    "mean_dice",
    "mean_iou",
    "mean_boundary_f1",
    "undefined_reason",
)

CALIBRATION_METRIC_FIELDS = (
    "calibration_type",
    "scope",
    "sample_count",
    "positive_count",
    "negative_count",
    "brier_score",
    "negative_log_likelihood",
    "expected_calibration_error",
    "max_calibration_error",
    "defined",
    "undefined_reason",
    "bin_count",
    "binning",
)

CALIBRATION_BIN_FIELDS = (
    "calibration_type",
    "scope",
    "bin_index",
    "lower_bound_inclusive",
    "upper_bound",
    "count",
    "fraction_of_scope",
    "mean_confidence",
    "mean_outcome",
    "absolute_calibration_gap",
    "defined",
    "undefined_reason",
)

CORRELATION_FIELDS = (
    "scope",
    "group",
    "group_display_name",
    "uncertainty_metric",
    "performance_metric",
    "sample_count",
    "spearman_rho",
    "p_value",
    "defined",
    "undefined_reason",
)

RISK_COVERAGE_FIELDS = (
    "rank",
    "coverage",
    "retained_count",
    "sample_id",
    "uncertainty_score",
    "dice",
    "risk",
    "tie_break_policy",
)

ERROR_DETECTION_FIELDS = (
    "scope",
    "metric",
    "sample_count",
    "positive_count",
    "negative_count",
    "prevalence",
    "value",
    "defined",
    "undefined_reason",
    "method",
)

GALLERY_MANIFEST_FIELDS = (
    "gallery_id",
    "title",
    "sample_count",
    "sample_id",
    "selection_reason",
    "figure_path",
    "original_mri_available",
)


# ---------------------------------------------------------------------------
# Safe I/O and JSON/CSV helpers
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise SegmentationUncertaintyError("Non-finite value cannot be serialized to JSON.")
    return value


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SegmentationUncertaintyError(f"{label} must be a JSON object.")
    return value


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _resolve_path(path: Path, label: str, *, directory: bool | None = None) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    if candidate.is_symlink():
        raise SegmentationUncertaintyError(f"{label} must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    if directory is True and (not resolved.is_dir() or resolved.is_symlink()):
        raise SegmentationUncertaintyError(f"{label} must be a regular directory: {candidate}")
    if directory is False and (not resolved.is_file() or resolved.is_symlink()):
        raise SegmentationUncertaintyError(f"{label} must be a regular file: {candidate}")
    return resolved


def _read_json(path: Path, label: str) -> JsonDict:
    candidate = _resolve_path(path, label, directory=False)
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exception:
        raise SegmentationUncertaintyError(f"Could not read {label}: {exception}") from exception
    return dict(_mapping(payload, label))


def _read_csv(path: Path, label: str) -> tuple[list[JsonDict], tuple[str, ...]]:
    candidate = _resolve_path(path, label, directory=False)
    try:
        with candidate.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            fields = tuple(reader.fieldnames or ())
            if not fields:
                raise SegmentationUncertaintyError(f"{label} has no header.")
            rows: list[JsonDict] = []
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise SegmentationUncertaintyError(f"{label} row {row_number} has extra fields.")
                rows.append({str(key): value for key, value in row.items() if key is not None})
    except (OSError, csv.Error) as exception:
        raise SegmentationUncertaintyError(f"Could not read {label}: {exception}") from exception
    return rows, fields


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path: Path, label: str) -> JsonDict:
    candidate = _resolve_path(path, label, directory=False)
    return {"path": _relative(candidate), "sha256": _sha256_file(candidate), "size_bytes": int(candidate.stat().st_size)}


def _fingerprint_inventory(root: Path) -> Mapping[str, JsonDict]:
    directory = _resolve_path(root, "Phase 12 source bundle", directory=True)
    inventory: dict[str, JsonDict] = {}
    for path in sorted(directory.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink():
            raise SegmentationUncertaintyError(f"Phase 12 source bundle contains an unsafe symlink: {path}")
        if path.is_file():
            relative = path.relative_to(directory).as_posix()
            inventory[relative] = _fingerprint(path, f"Phase 12 source artifact {relative}")
    if not inventory:
        raise SegmentationUncertaintyError("Phase 12 source bundle contains no regular files.")
    return dict(inventory)


def _path_hash(values: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as sink:
        json.dump(_json_safe(payload), sink, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        sink.write("\n")
        sink.flush()
        os.fsync(sink.fileno())
    os.replace(temporary, path)


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_csv_atomic(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field)) for field in fields})
        sink.flush()
        os.fsync(sink.fileno())
    os.replace(temporary, path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as sink:
        sink.write(text)
        sink.flush()
        os.fsync(sink.fileno())
    os.replace(temporary, path)


def _safe_output_path(path: Path, *, existing: bool) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    if candidate.is_symlink():
        raise SegmentationUncertaintyError(f"Phase 13 output must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    expected_parent = (SEGMENTATION_DIR / "uncertainty_analysis").resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
        inside_project = True
    except ValueError:
        inside_project = False
    if inside_project and resolved.parent != expected_parent:
        raise SegmentationUncertaintyError(
            "Phase 13 output must be reports/segmentation/uncertainty_analysis/<new-directory>."
        )
    if existing:
        if not resolved.is_dir() or resolved.is_symlink():
            raise SegmentationUncertaintyError(f"Existing Phase 13 output is not a regular directory: {resolved}")
    elif resolved.exists():
        raise SegmentationUncertaintyError(f"Refusing to overwrite existing Phase 13 output: {resolved}")
    return resolved


def _parse_float(value: Any, label: str, *, allow_none: bool = False) -> float | None:
    if value in (None, "") and allow_none:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exception:
        raise SegmentationUncertaintyError(f"{label} must be numeric.") from exception
    if not math.isfinite(parsed):
        raise SegmentationUncertaintyError(f"{label} must be finite.")
    return parsed


def _parse_id(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise SegmentationUncertaintyError(f"{label} must be text.")
    normalized = value.strip()
    if not normalized or "\x00" in normalized or "\n" in normalized or "\r" in normalized:
        raise SegmentationUncertaintyError(f"{label} must be nonblank single-line text.")
    return normalized


# ---------------------------------------------------------------------------
# Phase 12 artifact validation and packed-mask decoding
# ---------------------------------------------------------------------------


def decode_packed_masks(packed: Any, mask_shape: Sequence[int]) -> np.ndarray:
    """Decode Phase 12 little-endian ``numpy.packbits`` masks safely."""
    array = np.asarray(packed)
    if array.ndim != 2 or array.dtype != np.dtype(np.uint8):
        raise SegmentationUncertaintyError("Packed masks must be a two-dimensional uint8 array.")
    if len(mask_shape) != 2:
        raise SegmentationUncertaintyError("mask_shape must contain exactly two dimensions.")
    try:
        height, width = (int(mask_shape[0]), int(mask_shape[1]))
    except (TypeError, ValueError) as exception:
        raise SegmentationUncertaintyError("mask_shape dimensions must be integers.") from exception
    if height < 1 or width < 1:
        raise SegmentationUncertaintyError("mask_shape dimensions must be positive.")
    pixel_count = height * width
    expected_bytes = (pixel_count + 7) // 8
    if array.shape[1] != expected_bytes:
        raise SegmentationUncertaintyError(
            f"Packed mask byte length {array.shape[1]} does not match mask_shape {height}x{width}."
        )
    bits = np.unpackbits(array, axis=1, bitorder="little")
    if pixel_count % 8 and np.any(bits[:, pixel_count:] != 0):
        raise SegmentationUncertaintyError("Packed masks contain nonzero trailing bits beyond mask_shape.")
    return bits[:, :pixel_count].reshape((array.shape[0], height, width)).astype(bool, copy=False)


def _validate_prediction_metadata(metadata: Mapping[str, Any], npz_path: Path, expected_resolution: tuple[int, int]) -> None:
    if metadata.get("format") != "npz_compressed":
        raise SegmentationUncertaintyError("Phase 12 prediction metadata is not npz_compressed.")
    if metadata.get("file") != "predictions/test_predictions.npz":
        raise SegmentationUncertaintyError("Phase 12 prediction metadata points to an unexpected file.")
    if abs(float(metadata.get("threshold", math.nan)) - LOCKED_THRESHOLD) > 1e-12:
        raise SegmentationUncertaintyError("Phase 12 prediction metadata does not lock threshold 0.50.")
    if metadata.get("generated_from_single_inference_pass") is not True:
        raise SegmentationUncertaintyError("Phase 12 prediction metadata does not certify a single inference pass.")
    if list(metadata.get("mask_resolution", [])) != list(expected_resolution):
        raise SegmentationUncertaintyError("Phase 12 prediction metadata has an unexpected mask resolution.")
    probability_metadata = _mapping(metadata.get("probability_maps"), "prediction_metadata.probability_maps")
    if probability_metadata.get("dtype") != "float16":
        raise SegmentationUncertaintyError("Phase 12 probability maps are not stored as float16.")
    for name in ("prediction_masks", "ground_truth_masks"):
        mask_metadata = _mapping(metadata.get(name), f"prediction_metadata.{name}")
        if mask_metadata.get("encoding") != "numpy.packbits" or mask_metadata.get("bitorder") != "little":
            raise SegmentationUncertaintyError(f"Phase 12 {name} encoding is not little-endian numpy.packbits.")
        if mask_metadata.get("dtype") != "uint8":
            raise SegmentationUncertaintyError(f"Phase 12 {name} packed dtype is not uint8.")
    expected_fingerprint = metadata.get("npz_fingerprint")
    if isinstance(expected_fingerprint, Mapping):
        actual = _fingerprint(npz_path, "Phase 12 test prediction NPZ")
        if actual.get("sha256") != expected_fingerprint.get("sha256") or int(actual.get("size_bytes", -1)) != int(expected_fingerprint.get("size_bytes", -2)):
            raise SegmentationUncertaintyError("Phase 12 prediction NPZ fingerprint differs from prediction_metadata.json.")


def _load_prediction_artifact(
    predictions_dir: Path,
    expected_ids: Sequence[str],
    *,
    expected_resolution: tuple[int, int],
) -> PredictionArtifact:
    directory = _resolve_path(predictions_dir, "Phase 12 predictions directory", directory=True)
    npz_path = _resolve_path(directory / "test_predictions.npz", "Phase 12 test_predictions.npz", directory=False)
    metadata = _read_json(directory / "prediction_metadata.json", "Phase 12 prediction_metadata.json")
    _validate_prediction_metadata(metadata, npz_path, expected_resolution)
    expected_keys = {
        "sample_ids",
        "probability_maps",
        "prediction_masks_packed",
        "ground_truth_masks_packed",
        "mask_shape",
    }
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            if set(archive.files) != expected_keys:
                raise SegmentationUncertaintyError(
                    f"Phase 12 prediction NPZ keys differ: expected={sorted(expected_keys)}, found={sorted(archive.files)}"
                )
            arrays = {key: np.array(archive[key], copy=True) for key in expected_keys}
    except (OSError, ValueError, TypeError) as exception:
        if isinstance(exception, SegmentationUncertaintyError):
            raise
        raise SegmentationUncertaintyError(f"Could not safely load Phase 12 prediction NPZ: {exception}") from exception

    sample_id_array = arrays["sample_ids"]
    if sample_id_array.ndim != 1 or sample_id_array.dtype.kind != "U":
        raise SegmentationUncertaintyError("Phase 12 sample_ids must be a one-dimensional Unicode array.")
    sample_ids = tuple(_parse_id(str(value), "Phase 12 sample_id") for value in sample_id_array.tolist())
    if sample_ids != tuple(expected_ids):
        raise SegmentationUncertaintyError("Phase 12 prediction sample IDs do not match the locked Test ID order.")
    if len(set(sample_ids)) != len(sample_ids):
        raise SegmentationUncertaintyError("Phase 12 prediction artifact repeats a sample ID.")
    if _path_hash(sample_ids) != str(metadata.get("sample_ids_sha256", "")):
        raise SegmentationUncertaintyError("Phase 12 prediction sample ID hash does not match metadata.")

    mask_shape_array = arrays["mask_shape"]
    if mask_shape_array.ndim != 1 or mask_shape_array.shape != (2,) or mask_shape_array.dtype.kind not in {"i", "u"}:
        raise SegmentationUncertaintyError("Phase 12 mask_shape must be a two-element integer array.")
    mask_shape = (int(mask_shape_array[0]), int(mask_shape_array[1]))
    if mask_shape != expected_resolution:
        raise SegmentationUncertaintyError(f"Phase 12 mask_shape must be {expected_resolution}, found {mask_shape}.")

    probability_maps = arrays["probability_maps"]
    expected_shape = (len(sample_ids), *mask_shape)
    if probability_maps.dtype != np.dtype(np.float16) or probability_maps.shape != expected_shape:
        raise SegmentationUncertaintyError(
            f"Phase 12 probability_maps must be float16 with shape {expected_shape}, found {probability_maps.dtype} {probability_maps.shape}."
        )
    probability_float32 = probability_maps.astype(np.float32, copy=False)
    if not np.isfinite(probability_float32).all() or np.any(probability_float32 < 0.0) or np.any(probability_float32 > 1.0):
        raise SegmentationUncertaintyError("Phase 12 probability maps contain a non-finite value or a value outside [0,1].")
    prediction_packed = arrays["prediction_masks_packed"]
    ground_truth_packed = arrays["ground_truth_masks_packed"]
    if prediction_packed.shape != ground_truth_packed.shape or prediction_packed.shape[0] != len(sample_ids):
        raise SegmentationUncertaintyError("Phase 12 packed mask arrays have inconsistent shapes.")
    prediction_masks = decode_packed_masks(prediction_packed, mask_shape)
    ground_truth_masks = decode_packed_masks(ground_truth_packed, mask_shape)
    threshold_predictions = probability_float32 >= LOCKED_THRESHOLD
    threshold_mismatch_pixels = int(np.count_nonzero(threshold_predictions != prediction_masks))

    probability_metadata = _mapping(metadata.get("probability_maps"), "prediction_metadata.probability_maps")
    if list(probability_metadata.get("shape", [])) != list(probability_maps.shape):
        raise SegmentationUncertaintyError("Phase 12 probability map metadata shape does not match NPZ.")
    for name, packed in (("prediction_masks", prediction_packed), ("ground_truth_masks", ground_truth_packed)):
        shape = list(_mapping(metadata.get(name), f"prediction_metadata.{name}").get("shape", []))
        if shape != list(packed.shape):
            raise SegmentationUncertaintyError(f"Phase 12 {name} metadata shape does not match NPZ.")
    if int(metadata.get("sample_count", -1)) != len(sample_ids):
        raise SegmentationUncertaintyError("Phase 12 prediction metadata sample_count does not match NPZ.")
    return PredictionArtifact(
        prediction_metadata=metadata,
        sample_ids=sample_ids,
        probability_maps=probability_maps,
        prediction_masks=prediction_masks,
        ground_truth_masks=ground_truth_masks,
        mask_shape=mask_shape,
        threshold_mismatch_pixels=threshold_mismatch_pixels,
    )


def _validate_per_image_metadata(rows: Sequence[Mapping[str, Any]], expected_ids: Sequence[str]) -> tuple[JsonDict, ...]:
    required = {"sample_id", "class_label", "size_bin"}
    if not rows:
        raise SegmentationUncertaintyError("Phase 12 per_image_metrics.csv is empty.")
    observed: list[str] = []
    normalized: list[JsonDict] = []
    for index, raw in enumerate(rows, start=2):
        missing = sorted(required.difference(raw))
        if missing:
            raise SegmentationUncertaintyError(f"Phase 12 per_image_metrics.csv is missing fields: {missing}.")
        sample_id = _parse_id(raw.get("sample_id"), f"per_image_metrics row {index} sample_id")
        class_label = _parse_id(raw.get("class_label"), f"per_image_metrics row {index} class_label")
        size_bin = _parse_id(raw.get("size_bin"), f"per_image_metrics row {index} size_bin").lower()
        if class_label not in CLASS_NAMES or size_bin not in SIZE_BINS:
            raise SegmentationUncertaintyError(f"Phase 12 per_image_metrics row {index} has an unknown class or size bin.")
        observed.append(sample_id)
        normalized.append(dict(raw) | {"sample_id": sample_id, "class_label": class_label, "size_bin": size_bin})
    if tuple(observed) != tuple(expected_ids):
        raise SegmentationUncertaintyError("Phase 12 per_image_metrics sample IDs do not match prediction artifact order.")
    if len(set(observed)) != len(observed):
        raise SegmentationUncertaintyError("Phase 12 per_image_metrics repeats a sample ID.")
    return tuple(normalized)


def load_phase12_bundle(
    phase12_output_dir: Path,
    *,
    expected_sample_count: int | None = EXPECTED_TEST_SAMPLE_COUNT,
    expected_resolution: tuple[int, int] = (COMMON_RESOLUTION, COMMON_RESOLUTION),
) -> Phase12Bundle:
    """Validate and load the immutable Phase 12 bundle without model inference."""
    root = _resolve_path(phase12_output_dir, "Phase 12 final evaluation output", directory=True)
    source_inventory_before = _fingerprint_inventory(root)
    config = _read_json(root / "final_test_config.json", "Phase 12 final_test_config.json")
    summary = _read_json(root / "final_test_summary.json", "Phase 12 final_test_summary.json")
    integrity = _read_json(root / "evaluation_integrity_checks.json", "Phase 12 evaluation_integrity_checks.json")
    if config.get("phase") != PHASE12_PHASE or config.get("report_version") != PHASE12_REPORT_VERSION:
        raise SegmentationUncertaintyError("Input bundle is not the Phase 12 final Test evaluation.")
    if summary.get("phase") != PHASE12_PHASE or summary.get("report_version") != PHASE12_REPORT_VERSION:
        raise SegmentationUncertaintyError("Phase 12 summary has an incompatible schema.")
    if summary.get("status") != "completed_test_evaluation" or summary.get("test_evaluation_performed") is not True:
        raise SegmentationUncertaintyError("Phase 12 summary is not a completed Test evaluation.")
    if summary.get("integrity_checks_pass") is not True or integrity.get("overall_pass") is not True:
        raise SegmentationUncertaintyError("Phase 12 integrity checks did not pass.")
    if integrity.get("selected_model_id") != SELECTED_MODEL_ID or abs(float(integrity.get("selected_threshold", math.nan)) - LOCKED_THRESHOLD) > 1e-12:
        raise SegmentationUncertaintyError("Phase 12 integrity does not certify S06 with threshold 0.50.")
    if config.get("selected_model_id") != SELECTED_MODEL_ID or abs(float(config.get("selected_threshold", math.nan)) - LOCKED_THRESHOLD) > 1e-12:
        raise SegmentationUncertaintyError("Phase 12 configuration does not lock S06 with threshold 0.50.")
    if config.get("retraining_performed") is not False or config.get("threshold_optimization_performed") is not False or config.get("test_based_model_selection_performed") is not False:
        raise SegmentationUncertaintyError("Phase 12 configuration does not certify a fixed, post-selection analysis scope.")
    if summary.get("selected_model_id") not in (None, SELECTED_MODEL_ID) or summary.get("selected_threshold") not in (None, LOCKED_THRESHOLD):
        raise SegmentationUncertaintyError("Phase 12 summary disagrees with the locked S06/0.50 evaluation.")
    protocol = config.get("evaluation_protocol")
    if isinstance(protocol, Mapping):
        resolution = protocol.get("metric_output_resolution")
        if resolution not in (None, COMMON_RESOLUTION, [COMMON_RESOLUTION, COMMON_RESOLUTION], (COMMON_RESOLUTION, COMMON_RESOLUTION)):
            raise SegmentationUncertaintyError("Phase 12 evaluation protocol does not lock 256x256 metric resolution.")
        if protocol.get("augmentation") not in (None, False):
            raise SegmentationUncertaintyError("Phase 12 evaluation protocol does not certify disabled augmentation.")

    configured_ids = tuple(_parse_id(value, "Phase 12 final_test_config.test_sample_ids") for value in config.get("test_sample_ids", []))
    summary_ids = tuple(_parse_id(value, "Phase 12 final_test_summary.test_sample_ids") for value in summary.get("test_sample_ids", []))
    if configured_ids != summary_ids or not configured_ids:
        raise SegmentationUncertaintyError("Phase 12 config and summary Test ID lists disagree or are empty.")
    if _path_hash(configured_ids) != str(config.get("test_sample_ids_sha256", "")) or _path_hash(summary_ids) != str(summary.get("test_sample_ids_sha256", "")):
        raise SegmentationUncertaintyError("Phase 12 Test sample ID hash validation failed.")
    if expected_sample_count is not None and len(configured_ids) != expected_sample_count:
        raise SegmentationUncertaintyError(f"Phase 13 expects {expected_sample_count} Phase 12 Test samples; found {len(configured_ids)}.")
    for label, value in (("final_test_config.test_sample_count", config.get("test_sample_count")), ("final_test_summary.test_sample_count", summary.get("test_sample_count")), ("integrity.test_sample_count", integrity.get("test_sample_count"))):
        if int(value) != len(configured_ids):
            raise SegmentationUncertaintyError(f"{label} does not match the Phase 12 Test ID count.")

    per_image_rows, _ = _read_csv(root / "per_image_metrics.csv", "Phase 12 per_image_metrics.csv")
    normalized_per_image = _validate_per_image_metadata(per_image_rows, configured_ids)
    prediction = _load_prediction_artifact(root / "predictions", configured_ids, expected_resolution=expected_resolution)
    return Phase12Bundle(
        root=root,
        config=config,
        summary=summary,
        integrity=integrity,
        per_image_rows=normalized_per_image,
        prediction=prediction,
        source_inventory_before=source_inventory_before,
    )


# ---------------------------------------------------------------------------
# Pixel and image uncertainty
# ---------------------------------------------------------------------------


def clip_probability(probability: Any) -> np.ndarray:
    """Return finite probabilities clipped to [0,1] for numerical operations."""
    array = np.asarray(probability, dtype=np.float32)
    if not np.isfinite(array).all():
        raise SegmentationUncertaintyError("Probability values must be finite before clipping.")
    return np.clip(array, 0.0, 1.0).astype(np.float32, copy=False)


def binary_predictive_entropy(probability: Any) -> np.ndarray:
    """Calculate normalized binary entropy in [0,1] from foreground p."""
    clipped = clip_probability(probability)
    interior = np.clip(clipped, np.finfo(np.float32).eps, 1.0 - np.finfo(np.float32).eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -(interior * np.log2(interior) + (1.0 - interior) * np.log2(1.0 - interior))
    entropy = np.where((clipped <= 0.0) | (clipped >= 1.0), 0.0, entropy)
    entropy = np.nan_to_num(entropy, nan=0.0, posinf=1.0, neginf=0.0)
    if not np.isfinite(entropy).all():
        raise SegmentationUncertaintyError("Binary entropy produced a non-finite value.")
    return np.clip(entropy, 0.0, 1.0).astype(np.float32, copy=False)


# Friendly aliases for downstream notebooks and tests.
compute_binary_predictive_entropy = binary_predictive_entropy
normalized_binary_entropy = binary_predictive_entropy


def compute_pixel_uncertainty(probability: Any) -> JsonDict:
    clipped = clip_probability(probability)
    entropy = binary_predictive_entropy(clipped)
    maximum_class_probability = np.maximum(clipped, 1.0 - clipped).astype(np.float32, copy=False)
    prediction_margin = np.abs(2.0 * clipped - 1.0).astype(np.float32, copy=False)
    return {
        "foreground_probability": clipped,
        "normalized_binary_predictive_entropy": entropy,
        "maximum_class_probability": maximum_class_probability,
        "prediction_margin": prediction_margin,
    }


def _binary_mask(value: Any, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2:
        raise SegmentationUncertaintyError(f"{label} must be a two-dimensional mask.")
    return array.astype(bool, copy=False)


def compute_boundary_masks(prediction: Any, boundary_band_width_pixels: int = DEFAULT_BOUNDARY_BAND_WIDTH_PIXELS) -> tuple[np.ndarray, np.ndarray]:
    """Return predicted boundary and its 4-connected pixel-width band."""
    pred = _binary_mask(prediction, "prediction")
    if isinstance(boundary_band_width_pixels, bool) or int(boundary_band_width_pixels) != boundary_band_width_pixels or int(boundary_band_width_pixels) < 1:
        raise SegmentationUncertaintyError("Boundary band width must be a positive integer number of pixels.")
    width = int(boundary_band_width_pixels)
    structure = ndimage.generate_binary_structure(2, 1)
    boundary = pred & ~ndimage.binary_erosion(pred, structure=structure, border_value=0)
    band = ndimage.binary_dilation(boundary, structure=structure, iterations=width) if np.any(boundary) else np.zeros_like(pred, dtype=bool)
    return boundary.astype(bool, copy=False), band.astype(bool, copy=False)


def _defined_mean(values: np.ndarray) -> tuple[float | None, bool]:
    flattened = np.asarray(values, dtype=np.float32).reshape(-1)
    if flattened.size == 0:
        return None, False
    value = float(np.mean(flattened, dtype=np.float64))
    if not math.isfinite(value):
        raise SegmentationUncertaintyError("Mean uncertainty is non-finite.")
    return value, True


def compute_image_uncertainty(
    probability: Any,
    prediction: Any,
    *,
    boundary_band_width_pixels: int = DEFAULT_BOUNDARY_BAND_WIDTH_PIXELS,
    high_entropy_percentile: float = DEFAULT_HIGH_ENTROPY_PERCENTILE,
) -> JsonDict:
    """Compute image-level uncertainty with explicit defined flags for empty regions."""
    p = clip_probability(probability)
    pred = _binary_mask(prediction, "prediction")
    if p.shape != pred.shape:
        raise SegmentationUncertaintyError("Probability and prediction geometries differ.")
    if not 0.0 < float(high_entropy_percentile) < 100.0:
        raise SegmentationUncertaintyError("High entropy percentile must be between 0 and 100.")
    maps = compute_pixel_uncertainty(p)
    entropy = maps["normalized_binary_predictive_entropy"]
    boundary, boundary_band = compute_boundary_masks(pred, boundary_band_width_pixels)
    non_boundary_foreground = pred & ~boundary_band
    background = ~pred
    predicted_foreground_entropy, foreground_defined = _defined_mean(entropy[pred])
    boundary_entropy, boundary_defined = _defined_mean(entropy[boundary_band])
    non_boundary_entropy, non_boundary_defined = _defined_mean(entropy[non_boundary_foreground])
    background_entropy, background_defined = _defined_mean(entropy[background])
    foreground_probability, probability_defined = _defined_mean(p[pred])
    high_threshold = float(np.percentile(entropy, high_entropy_percentile))
    return {
        "whole_image_mean_entropy": float(np.mean(entropy, dtype=np.float64)),
        "predicted_foreground_mean_entropy": predicted_foreground_entropy,
        "predicted_foreground_entropy_defined": foreground_defined,
        "predicted_boundary_mean_entropy": boundary_entropy,
        "predicted_boundary_entropy_defined": boundary_defined,
        "non_boundary_foreground_mean_entropy": non_boundary_entropy,
        "non_boundary_foreground_entropy_defined": non_boundary_defined,
        "background_mean_entropy": background_entropy,
        "background_entropy_defined": background_defined,
        "high_percentile_entropy": high_threshold,
        "high_uncertainty_pixel_fraction": float(np.mean(entropy >= high_threshold)),
        "foreground_mean_probability": foreground_probability,
        "foreground_probability_defined": probability_defined,
        "mean_maximum_class_probability": float(np.mean(maps["maximum_class_probability"], dtype=np.float64)),
        "mean_prediction_margin": float(np.mean(maps["prediction_margin"], dtype=np.float64)),
        "predicted_foreground_pixels": int(np.count_nonzero(pred)),
        "predicted_boundary_pixels": int(np.count_nonzero(boundary)),
        "boundary_band_pixels": int(np.count_nonzero(boundary_band)),
        "non_boundary_foreground_pixels": int(np.count_nonzero(non_boundary_foreground)),
        "background_pixels": int(np.count_nonzero(background)),
    }


# ---------------------------------------------------------------------------
# Segmentation metrics, calibration, correlations, and risk coverage
# ---------------------------------------------------------------------------


def compute_mask_metrics(target: Any, prediction: Any) -> JsonDict:
    truth = _binary_mask(target, "ground truth")
    pred = _binary_mask(prediction, "prediction")
    if truth.shape != pred.shape:
        raise SegmentationUncertaintyError("Ground-truth and prediction geometries differ.")
    tp = int(np.count_nonzero(truth & pred))
    fp = int(np.count_nonzero(~truth & pred))
    fn = int(np.count_nonzero(truth & ~pred))
    tn = int(np.count_nonzero(~truth & ~pred))
    predicted_count = tp + fp
    truth_count = tp + fn
    union = tp + fp + fn
    dice_denominator = 2 * tp + fp + fn
    dice = 1.0 if dice_denominator == 0 else (2.0 * tp) / dice_denominator
    iou = 1.0 if union == 0 else tp / union
    precision = tp / predicted_count if predicted_count else (1.0 if truth_count == 0 else 0.0)
    recall = tp / truth_count if truth_count else (1.0 if predicted_count == 0 else 0.0)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "ground_truth_foreground_pixels": truth_count,
        "predicted_foreground_pixels": predicted_count,
        "false_positive_pixels": fp,
        "false_negative_pixels": fn,
        "error_pixels": fp + fn,
        "error_prevalence": float((fp + fn) / truth.size) if truth.size else None,
        "empty_prediction": predicted_count == 0,
        "empty_ground_truth": truth_count == 0,
    }


def compute_boundary_metrics(target: Any, prediction: Any) -> JsonDict:
    """Use the Phase 12 pixel-space boundary protocol without changing it."""
    truth = _binary_mask(target, "boundary target")
    pred = _binary_mask(prediction, "boundary prediction")
    if truth.shape != pred.shape:
        raise SegmentationUncertaintyError("Boundary target and prediction geometries differ.")
    structure = ndimage.generate_binary_structure(2, 1)
    truth_boundary = truth & ~ndimage.binary_erosion(truth, structure=structure, border_value=0)
    pred_boundary = pred & ~ndimage.binary_erosion(pred, structure=structure, border_value=0)
    truth_count = int(np.count_nonzero(truth_boundary))
    pred_count = int(np.count_nonzero(pred_boundary))
    if truth_count == 0 and pred_count == 0:
        return {"hd95": None, "assd": None, "boundary_f1": 1.0, "gt_boundary_pixels": 0, "pred_boundary_pixels": 0, "boundary_metric_defined": False, "boundary_undefined_reason": "both_boundaries_empty; distance_metrics_undefined"}
    if truth_count == 0 or pred_count == 0:
        return {"hd95": None, "assd": None, "boundary_f1": 0.0, "gt_boundary_pixels": truth_count, "pred_boundary_pixels": pred_count, "boundary_metric_defined": False, "boundary_undefined_reason": "one_boundary_empty; distance_metrics_undefined"}
    distance_to_truth = ndimage.distance_transform_edt(~truth_boundary)
    distance_to_prediction = ndimage.distance_transform_edt(~pred_boundary)
    pred_to_truth = distance_to_truth[pred_boundary].astype(np.float64, copy=False)
    truth_to_pred = distance_to_prediction[truth_boundary].astype(np.float64, copy=False)
    hd95 = float(max(np.quantile(pred_to_truth, 0.95), np.quantile(truth_to_pred, 0.95)))
    assd = float(np.concatenate((pred_to_truth, truth_to_pred)).mean())
    precision = float(np.mean(pred_to_truth <= 1.0))
    recall = float(np.mean(truth_to_pred <= 1.0))
    boundary_f1 = 1.0 if precision + recall == 0 else float(2.0 * precision * recall / (precision + recall))
    return {"hd95": hd95, "assd": assd, "boundary_f1": boundary_f1, "gt_boundary_pixels": truth_count, "pred_boundary_pixels": pred_count, "boundary_metric_defined": True, "boundary_undefined_reason": ""}


def _group_metric(values: Sequence[Any]) -> tuple[float | None, float | None, float | None, float | None]:
    finite = np.asarray([float(value) for value in values if value is not None and math.isfinite(float(value))], dtype=np.float64)
    if finite.size == 0:
        return None, None, None, None
    return float(finite.mean()), float(np.median(finite)), float(np.quantile(finite, 0.25)), float(np.quantile(finite, 0.75))


def _aggregate_uncertainty_rows(rows: Sequence[Mapping[str, Any]], *, group_field: str | None, group_value: str | None, display_name: str) -> JsonDict:
    subset = [row for row in rows if group_field is None or row.get(group_field) == group_value]
    output: JsonDict = {"sample_count": len(subset)}
    for metric in (
        "whole_image_mean_entropy",
        "high_percentile_entropy",
        "high_uncertainty_pixel_fraction",
        "predicted_foreground_mean_entropy",
        "predicted_boundary_mean_entropy",
        "non_boundary_foreground_mean_entropy",
        "background_mean_entropy",
        "foreground_mean_probability",
        "dice",
        "iou",
        "boundary_f1",
    ):
        values = [row.get(metric) for row in subset]
        mean, median, q1, q3 = _group_metric(values)
        if metric == "whole_image_mean_entropy":
            output.update({"mean_whole_image_entropy": mean, "median_whole_image_entropy": median, "q1_whole_image_entropy": q1, "q3_whole_image_entropy": q3})
        elif metric == "high_percentile_entropy":
            output["mean_high_percentile_entropy"] = mean
        elif metric == "high_uncertainty_pixel_fraction":
            output["mean_high_uncertainty_pixel_fraction"] = mean
        elif metric == "predicted_foreground_mean_entropy":
            output["mean_predicted_foreground_entropy"] = mean
            output["predicted_foreground_defined_count"] = sum(bool(row.get("predicted_foreground_entropy_defined")) for row in subset)
            output["predicted_foreground_defined_rate"] = (output["predicted_foreground_defined_count"] / len(subset)) if subset else None
        elif metric == "predicted_boundary_mean_entropy":
            output["mean_predicted_boundary_entropy"] = mean
            output["predicted_boundary_defined_count"] = sum(bool(row.get("predicted_boundary_entropy_defined")) for row in subset)
            output["predicted_boundary_defined_rate"] = (output["predicted_boundary_defined_count"] / len(subset)) if subset else None
        elif metric == "non_boundary_foreground_mean_entropy":
            output["mean_non_boundary_foreground_entropy"] = mean
            output["non_boundary_foreground_defined_count"] = sum(bool(row.get("non_boundary_foreground_entropy_defined")) for row in subset)
            output["non_boundary_foreground_defined_rate"] = (output["non_boundary_foreground_defined_count"] / len(subset)) if subset else None
        elif metric == "background_mean_entropy":
            output["mean_background_entropy"] = mean
            output["background_defined_count"] = sum(bool(row.get("background_entropy_defined")) for row in subset)
            output["background_defined_rate"] = (output["background_defined_count"] / len(subset)) if subset else None
        elif metric == "foreground_mean_probability":
            output["mean_foreground_probability"] = mean
            output["foreground_probability_defined_count"] = sum(bool(row.get("foreground_probability_defined")) for row in subset)
            output["foreground_probability_defined_rate"] = (output["foreground_probability_defined_count"] / len(subset)) if subset else None
        elif metric == "dice":
            output["mean_dice"] = mean
        elif metric == "iou":
            output["mean_iou"] = mean
        elif metric == "boundary_f1":
            output["mean_boundary_f1"] = mean
    output["undefined_reason"] = "no_samples" if not subset else ""
    output["group"] = group_value if group_value is not None else "all"
    output["display_name"] = display_name
    return output


def _make_group_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[list[JsonDict], list[JsonDict], list[JsonDict], JsonDict]:
    class_rows = []
    for class_label in CLASS_NAMES:
        aggregate = _aggregate_uncertainty_rows(rows, group_field="class_label", group_value=class_label, display_name=CLASS_DISPLAY_NAMES[class_label])
        class_rows.append({"class_label": class_label, "class_name": CLASS_DISPLAY_NAMES[class_label], **{key: aggregate[key] for key in GROUP_UNCERTAINTY_FIELDS}})
    size_rows = []
    for size_bin in SIZE_BINS:
        aggregate = _aggregate_uncertainty_rows(rows, group_field="size_bin", group_value=size_bin, display_name=SIZE_DISPLAY_NAMES[size_bin])
        size_rows.append({"size_bin": size_bin, "size_name": SIZE_DISPLAY_NAMES[size_bin], **{key: aggregate[key] for key in GROUP_UNCERTAINTY_FIELDS}})
    class_size_rows = []
    for class_label in CLASS_NAMES:
        for size_bin in SIZE_BINS:
            subset = [row for row in rows if row.get("class_label") == class_label and row.get("size_bin") == size_bin]
            aggregate = _aggregate_uncertainty_rows(subset, group_field=None, group_value=None, display_name=f"{CLASS_DISPLAY_NAMES[class_label]} · {SIZE_DISPLAY_NAMES[size_bin]}")
            class_size_rows.append({"class_label": class_label, "class_name": CLASS_DISPLAY_NAMES[class_label], "size_bin": size_bin, "size_name": SIZE_DISPLAY_NAMES[size_bin], **{key: aggregate[key] for key in GROUP_UNCERTAINTY_FIELDS}})
    overall = _aggregate_uncertainty_rows(rows, group_field=None, group_value=None, display_name="All Test images")
    return class_rows, size_rows, class_size_rows, overall


def _spearman_row(rows: Sequence[Mapping[str, Any]], *, scope: str, group: str, group_display_name: str, performance_metric: str) -> JsonDict:
    valid = [(float(row["whole_image_mean_entropy"]), float(row[performance_metric])) for row in rows if row.get("whole_image_mean_entropy") is not None and row.get(performance_metric) is not None and math.isfinite(float(row["whole_image_mean_entropy"])) and math.isfinite(float(row[performance_metric]))]
    reason = ""
    rho: float | None = None
    p_value: float | None = None
    defined = True
    if len(valid) < 2:
        defined = False
        reason = "fewer_than_two_images"
    elif len({value[0] for value in valid}) < 2 or len({value[1] for value in valid}) < 2:
        defined = False
        reason = "constant_uncertainty_or_performance"
    else:
        try:
            correlation = spearmanr(np.asarray([value[0] for value in valid]), np.asarray([value[1] for value in valid]))
            rho = float(correlation.statistic)
            p_value = float(correlation.pvalue)
            if not math.isfinite(rho) or not math.isfinite(p_value):
                defined = False
                reason = "non_finite_spearman_result"
                rho = None
                p_value = None
        except (ValueError, RuntimeWarning) as exception:
            defined = False
            reason = f"spearman_error:{exception.__class__.__name__}"
    return {
        "scope": scope,
        "group": group,
        "group_display_name": group_display_name,
        "uncertainty_metric": "whole_image_mean_entropy",
        "performance_metric": performance_metric,
        "sample_count": len(valid),
        "spearman_rho": rho,
        "p_value": p_value,
        "defined": defined,
        "undefined_reason": reason,
    }


def _make_correlations(rows: Sequence[Mapping[str, Any]]) -> list[JsonDict]:
    output: list[JsonDict] = []
    performances = ("dice", "iou", "boundary_f1")
    for performance in performances:
        output.append(_spearman_row(rows, scope="overall", group="all", group_display_name="All Test images", performance_metric=performance))
        for class_label in CLASS_NAMES:
            subset = [row for row in rows if row.get("class_label") == class_label]
            output.append(_spearman_row(subset, scope="classwise", group=class_label, group_display_name=CLASS_DISPLAY_NAMES[class_label], performance_metric=performance))
        for size_bin in SIZE_BINS:
            subset = [row for row in rows if row.get("size_bin") == size_bin]
            output.append(_spearman_row(subset, scope="sizewise", group=size_bin, group_display_name=SIZE_DISPLAY_NAMES[size_bin], performance_metric=performance))
    return output


def compute_risk_coverage(rows: Sequence[Mapping[str, Any]]) -> tuple[list[JsonDict], JsonDict]:
    """Retain low-uncertainty images first and accumulate risk=1-Dice."""
    if not rows:
        raise SegmentationUncertaintyError("Risk-coverage requires at least one Test image.")
    ordered = sorted(rows, key=lambda row: (float(row["whole_image_mean_entropy"]), str(row["sample_id"])))
    tie_policy = "ascending whole-image mean entropy; exact ties resolved by ascending sample_id"
    output: list[JsonDict] = [
        {"rank": 0, "coverage": 0.0, "retained_count": 0, "sample_id": "", "uncertainty_score": None, "dice": None, "risk": 0.0, "tie_break_policy": tie_policy}
    ]
    cumulative_risk = 0.0
    for rank, row in enumerate(ordered, start=1):
        cumulative_risk += 1.0 - float(row["dice"])
        output.append(
            {
                "rank": rank,
                "coverage": rank / len(ordered),
                "retained_count": rank,
                "sample_id": row["sample_id"],
                "uncertainty_score": row["whole_image_mean_entropy"],
                "dice": row["dice"],
                "risk": cumulative_risk / rank,
                "tie_break_policy": tie_policy,
            }
        )
    coverage = np.asarray([float(row["coverage"]) for row in output], dtype=np.float64)
    risk = np.asarray([float(row["risk"]) for row in output], dtype=np.float64)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    auc = float(integrate(risk, coverage))
    return output, {"risk_definition": "1-Dice", "coverage_definition": "fraction of Test images retained after sorting by low uncertainty", "uncertainty_score": "whole_image_mean_entropy", "tie_break_policy": tie_policy, "area_under_risk_coverage": auc, "sample_count": len(ordered)}


def _safe_metric_auc(scores: np.ndarray, labels: np.ndarray) -> tuple[float | None, float | None, str]:
    positive = int(np.count_nonzero(labels))
    negative = int(labels.size - positive)
    if positive == 0 or negative == 0:
        return None, None, "single_pixel_error_class"
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        return float(roc_auc_score(labels, scores)), float(average_precision_score(labels, scores)), ""
    except (ImportError, ValueError, RuntimeError) as exception:
        return None, None, f"metric_error:{exception.__class__.__name__}"


def _curve_data(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        from sklearn.metrics import precision_recall_curve, roc_curve

        fpr, tpr, _ = roc_curve(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        return fpr.astype(float), tpr.astype(float), precision.astype(float), recall.astype(float)
    except (ImportError, ValueError, RuntimeError):
        return np.asarray([]), np.asarray([]), np.asarray([]), np.asarray([])


def _distribution_stats(values: np.ndarray) -> JsonDict:
    if values.size == 0:
        return {"count": 0, "mean": None, "median": None, "q1": None, "q3": None, "q95": None}
    return {"count": int(values.size), "mean": float(values.mean()), "median": float(np.median(values)), "q1": float(np.quantile(values, 0.25)), "q3": float(np.quantile(values, 0.75)), "q95": float(np.quantile(values, 0.95))}


def compute_error_detection_metrics(entropy_scores: Any, error_labels: Any) -> tuple[list[JsonDict], JsonDict]:
    """Measure whether high entropy identifies erroneous pixels."""
    scores = np.asarray(entropy_scores, dtype=np.float32).reshape(-1)
    labels = np.asarray(error_labels, dtype=bool).reshape(-1)
    if scores.shape != labels.shape or not np.isfinite(scores).all() or np.any(scores < 0.0) or np.any(scores > 1.0):
        raise SegmentationUncertaintyError("Pixel error detection scores and labels are invalid.")
    error_scores = scores[labels]
    correct_scores = scores[~labels]
    positive = int(labels.sum())
    negative = int((~labels).sum())
    prevalence = positive / labels.size if labels.size else None
    auroc, auprc, metric_reason = _safe_metric_auc(scores, labels)
    fpr, tpr, precision, recall = _curve_data(scores, labels) if metric_reason == "" else (np.asarray([]), np.asarray([]), np.asarray([]), np.asarray([]))
    rows: list[JsonDict] = []
    def add(metric: str, value: float | None, *, defined: bool = True, reason: str = "", method: str = "entropy score; pixel-level pooled Test pixels") -> None:
        rows.append({"scope": "pixel", "metric": metric, "sample_count": int(labels.size), "positive_count": positive, "negative_count": negative, "prevalence": prevalence, "value": value, "defined": defined, "undefined_reason": reason, "method": method})
    add("error_prevalence", prevalence, defined=labels.size > 0, reason="no_pixels" if not labels.size else "")
    add("pixel_error_detection_auroc", auroc, defined=auroc is not None, reason=metric_reason)
    add("pixel_error_detection_auprc", auprc, defined=auprc is not None, reason=metric_reason)
    add("error_entropy_mean", float(error_scores.mean()) if error_scores.size else None, defined=bool(error_scores.size), reason="no_error_pixels" if not error_scores.size else "")
    add("correct_entropy_mean", float(correct_scores.mean()) if correct_scores.size else None, defined=bool(correct_scores.size), reason="no_correct_pixels" if not correct_scores.size else "")
    add("error_entropy_median", float(np.median(error_scores)) if error_scores.size else None, defined=bool(error_scores.size), reason="no_error_pixels" if not error_scores.size else "")
    add("correct_entropy_median", float(np.median(correct_scores)) if correct_scores.size else None, defined=bool(correct_scores.size), reason="no_correct_pixels" if not correct_scores.size else "")
    return rows, {
        "error_distribution": _distribution_stats(error_scores),
        "correct_distribution": _distribution_stats(correct_scores),
        "auroc": auroc,
        "auprc": auprc,
        "metric_reason": metric_reason,
        "roc_fpr": fpr,
        "roc_tpr": tpr,
        "pr_precision": precision,
        "pr_recall": recall,
        "error_histogram": np.histogram(error_scores, bins=HISTOGRAM_EDGES)[0] if error_scores.size else np.zeros(len(HISTOGRAM_EDGES) - 1, dtype=np.int64),
        "correct_histogram": np.histogram(correct_scores, bins=HISTOGRAM_EDGES)[0] if correct_scores.size else np.zeros(len(HISTOGRAM_EDGES) - 1, dtype=np.int64),
    }


def _new_histograms() -> dict[str, np.ndarray]:
    return {name: np.zeros(len(HISTOGRAM_EDGES) - 1, dtype=np.int64) for name in ("entropy", "predicted_foreground_entropy", "background_entropy", "boundary_entropy", "non_boundary_foreground_entropy")}


def _update_histogram(target: np.ndarray, values: np.ndarray) -> None:
    if values.size:
        target += np.histogram(values, bins=HISTOGRAM_EDGES)[0]


def _calibration_analysis(accumulators: Mapping[str, ReliabilityAccumulator], confidence: ReliabilityAccumulator, n_bins: int, histogram_probability: np.ndarray, histogram_confidence: np.ndarray, bin_edges: np.ndarray) -> CalibrationAnalysis:
    metrics: list[JsonDict] = []
    bins: list[JsonDict] = []
    binning = "equal-width bins on [0,1]; p=1 included in final bin; ECE weighted by pixel count"
    for scope in ("all_pixels", "foreground_pixels", "background_pixels"):
        accumulator = accumulators[scope]
        values = accumulator.metric_values()
        metrics.append({"calibration_type": "foreground_probability", "scope": scope, **values, "bin_count": n_bins, "binning": binning})
        bins.extend(accumulator.bin_rows(scope=scope, calibration_type="foreground_probability"))
    foreground_values = accumulators["foreground_pixels"].metric_values()
    background_values = accumulators["background_pixels"].metric_values()
    balanced: JsonDict = {"calibration_type": "foreground_probability", "scope": "foreground_background_balanced", "bin_count": n_bins, "binning": "arithmetic mean of foreground-pixel and background-pixel scope metrics; no Test fitting"}
    if foreground_values["defined"] and background_values["defined"]:
        balanced.update({
            "sample_count": foreground_values["sample_count"] + background_values["sample_count"],
            "positive_count": foreground_values["positive_count"] + background_values["positive_count"],
            "negative_count": foreground_values["negative_count"] + background_values["negative_count"],
            "brier_score": (foreground_values["brier_score"] + background_values["brier_score"]) / 2.0,
            "negative_log_likelihood": (foreground_values["negative_log_likelihood"] + background_values["negative_log_likelihood"]) / 2.0,
            "expected_calibration_error": (foreground_values["expected_calibration_error"] + background_values["expected_calibration_error"]) / 2.0,
            "max_calibration_error": max(foreground_values["max_calibration_error"], background_values["max_calibration_error"]),
            "defined": True,
            "undefined_reason": "",
        })
    else:
        balanced.update({"sample_count": foreground_values["sample_count"] + background_values["sample_count"], "positive_count": foreground_values["positive_count"], "negative_count": background_values["negative_count"], "brier_score": None, "negative_log_likelihood": None, "expected_calibration_error": None, "max_calibration_error": None, "defined": False, "undefined_reason": "foreground_or_background_scope_empty"})
    metrics.append(balanced)
    confidence_values = confidence.metric_values()
    metrics.append({"calibration_type": "predicted_class_confidence", "scope": "predicted_class_confidence", **confidence_values, "bin_count": n_bins, "binning": binning + "; outcome is predicted-class correctness, not foreground membership"})
    bins.extend(confidence.bin_rows(scope="predicted_class_confidence", calibration_type="predicted_class_confidence"))
    return CalibrationAnalysis(metrics=metrics, bins=bins, probability_histogram=histogram_probability, confidence_histogram=histogram_confidence, bin_edges=bin_edges)


def analyze_prediction_artifact(
    bundle: Phase12Bundle,
    *,
    calibration_bins: int = DEFAULT_CALIBRATION_BINS,
    boundary_band_width_pixels: int = DEFAULT_BOUNDARY_BAND_WIDTH_PIXELS,
    high_entropy_percentile: float = DEFAULT_HIGH_ENTROPY_PERCENTILE,
) -> AnalysisResult:
    """Run all Phase 13 numeric analyses over stored maps and masks only."""
    if calibration_bins < 1:
        raise SegmentationUncertaintyError("Calibration bin count must be positive.")
    if len(bundle.prediction.sample_ids) != len(bundle.per_image_rows):
        raise SegmentationUncertaintyError("Prediction and per-image metadata counts differ.")
    metadata_by_id = {row["sample_id"]: row for row in bundle.per_image_rows}
    if tuple(metadata_by_id) != bundle.prediction.sample_ids:
        raise SegmentationUncertaintyError("Prediction and per-image metadata IDs are not aligned.")
    accumulators = {
        "all_pixels": ReliabilityAccumulator.create(calibration_bins),
        "foreground_pixels": ReliabilityAccumulator.create(calibration_bins),
        "background_pixels": ReliabilityAccumulator.create(calibration_bins),
    }
    confidence_accumulator = ReliabilityAccumulator.create(calibration_bins)
    probability_histogram = np.zeros(len(HISTOGRAM_EDGES) - 1, dtype=np.int64)
    confidence_histogram = np.zeros(len(HISTOGRAM_EDGES) - 1, dtype=np.int64)
    histograms = _new_histograms()
    per_image_rows: list[JsonDict] = []
    score_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    total_boundary_band_pixels = 0
    total_boundary_band_errors = 0
    total_boundary_band_entropy = 0.0
    total_gt_boundary_band_pixels = 0
    total_gt_boundary_band_errors = 0
    total_entropy_sum = 0.0
    total_maximum_class_probability_sum = 0.0
    total_prediction_margin_sum = 0.0
    for index, sample_id in enumerate(bundle.prediction.sample_ids):
        metadata = metadata_by_id[sample_id]
        probability = bundle.prediction.probability_maps[index].astype(np.float32, copy=False)
        prediction = bundle.prediction.prediction_masks[index]
        target = bundle.prediction.ground_truth_masks[index]
        maps = compute_pixel_uncertainty(probability)
        entropy = maps["normalized_binary_predictive_entropy"]
        total_entropy_sum += float(entropy.sum(dtype=np.float64))
        total_maximum_class_probability_sum += float(maps["maximum_class_probability"].sum(dtype=np.float64))
        total_prediction_margin_sum += float(maps["prediction_margin"].sum(dtype=np.float64))
        boundary, boundary_band = compute_boundary_masks(prediction, boundary_band_width_pixels)
        uncertainty = compute_image_uncertainty(probability, prediction, boundary_band_width_pixels=boundary_band_width_pixels, high_entropy_percentile=high_entropy_percentile)
        segmentation = compute_mask_metrics(target, prediction)
        boundary_metrics = compute_boundary_metrics(target, prediction)
        error = prediction ^ target
        false_positive = prediction & ~target
        false_negative = ~prediction & target
        correct = ~error
        _, gt_boundary_band = compute_boundary_masks(target, boundary_band_width_pixels)
        error_band_count = int(np.count_nonzero(error & boundary_band))
        total_boundary_band_pixels += int(np.count_nonzero(boundary_band))
        total_boundary_band_errors += error_band_count
        total_boundary_band_entropy += float(entropy[error & boundary_band].sum(dtype=np.float64))
        total_gt_boundary_band_pixels += int(np.count_nonzero(gt_boundary_band))
        total_gt_boundary_band_errors += int(np.count_nonzero(error & gt_boundary_band))
        accumulators["all_pixels"].add(probability, target)
        accumulators["foreground_pixels"].add(probability[target], target[target])
        accumulators["background_pixels"].add(probability[~target], target[~target])
        confidence_accumulator.add(maps["maximum_class_probability"], (prediction == target))
        _update_histogram(histograms["entropy"], entropy.reshape(-1))
        _update_histogram(histograms["predicted_foreground_entropy"], entropy[prediction])
        _update_histogram(histograms["background_entropy"], entropy[~prediction])
        _update_histogram(histograms["boundary_entropy"], entropy[boundary_band])
        _update_histogram(histograms["non_boundary_foreground_entropy"], entropy[prediction & ~boundary_band])
        probability_histogram += np.histogram(probability, bins=HISTOGRAM_EDGES)[0]
        confidence_histogram += np.histogram(maps["maximum_class_probability"], bins=HISTOGRAM_EDGES)[0]
        score_chunks.append(entropy.reshape(-1).copy())
        label_chunks.append(error.reshape(-1).copy())
        fp_entropy, fp_defined = _defined_mean(entropy[false_positive])
        fn_entropy, fn_defined = _defined_mean(entropy[false_negative])
        error_entropy, error_defined = _defined_mean(entropy[error])
        correct_entropy, correct_defined = _defined_mean(entropy[correct])
        row: JsonDict = {
            "sample_id": sample_id,
            "class_label": metadata["class_label"],
            "class_name": CLASS_DISPLAY_NAMES[metadata["class_label"]],
            "size_bin": metadata["size_bin"],
            "size_name": SIZE_DISPLAY_NAMES[metadata["size_bin"]],
            **uncertainty,
            "dice": segmentation["dice"],
            "iou": segmentation["iou"],
            "boundary_f1": boundary_metrics["boundary_f1"],
            "ground_truth_foreground_pixels": segmentation["ground_truth_foreground_pixels"],
            "false_positive_pixels": segmentation["false_positive_pixels"],
            "false_negative_pixels": segmentation["false_negative_pixels"],
            "error_pixels": segmentation["error_pixels"],
            "error_prevalence": segmentation["error_prevalence"],
            "false_positive_mean_entropy": fp_entropy,
            "false_negative_mean_entropy": fn_entropy,
            "error_mean_entropy": error_entropy,
            "correct_mean_entropy": correct_entropy,
            "boundary_band_error_fraction": (error_band_count / int(np.count_nonzero(boundary_band))) if np.count_nonzero(boundary_band) else None,
            "error_fraction_in_boundary_band": (error_band_count / int(np.count_nonzero(error))) if np.count_nonzero(error) else None,
        }
        row["false_positive_entropy_defined"] = fp_defined
        row["false_negative_entropy_defined"] = fn_defined
        row["error_entropy_defined"] = error_defined
        row["correct_entropy_defined"] = correct_defined
        # Keep the public CSV schema stable; the extra flags remain available to
        # web assets and make empty-region semantics explicit.
        per_image_rows.append(row)
    if not score_chunks:
        raise SegmentationUncertaintyError("No prediction maps were available for Phase 13.")
    scores = np.concatenate(score_chunks).astype(np.float32, copy=False)
    labels = np.concatenate(label_chunks).astype(bool, copy=False)
    error_rows, error_details = compute_error_detection_metrics(scores, labels)
    total_pixels = int(labels.size)
    total_errors = int(labels.sum())
    boundary_rows = [
        {"scope": "boundary_localization", "metric": "predicted_boundary_band_error_rate", "sample_count": total_boundary_band_pixels, "positive_count": total_boundary_band_errors, "negative_count": max(total_boundary_band_pixels - total_boundary_band_errors, 0), "prevalence": (total_boundary_band_errors / total_boundary_band_pixels) if total_boundary_band_pixels else None, "value": (total_boundary_band_errors / total_boundary_band_pixels) if total_boundary_band_pixels else None, "defined": bool(total_boundary_band_pixels), "undefined_reason": "no_predicted_boundary_band" if not total_boundary_band_pixels else "", "method": "errors within predicted boundary band; band width is recorded in uncertainty_config.json"},
        {"scope": "boundary_localization", "metric": "error_fraction_in_predicted_boundary_band", "sample_count": total_pixels, "positive_count": total_errors, "negative_count": max(total_pixels - total_errors, 0), "prevalence": (total_errors / total_pixels) if total_pixels else None, "value": (total_boundary_band_errors / total_errors) if total_errors else None, "defined": bool(total_errors), "undefined_reason": "no_error_pixels" if not total_errors else "", "method": "fraction of all error pixels inside predicted boundary band"},
        {"scope": "boundary_localization", "metric": "ground_truth_boundary_band_error_rate", "sample_count": total_gt_boundary_band_pixels, "positive_count": total_gt_boundary_band_errors, "negative_count": max(total_gt_boundary_band_pixels - total_gt_boundary_band_errors, 0), "prevalence": (total_gt_boundary_band_errors / total_gt_boundary_band_pixels) if total_gt_boundary_band_pixels else None, "value": (total_gt_boundary_band_errors / total_gt_boundary_band_pixels) if total_gt_boundary_band_pixels else None, "defined": bool(total_gt_boundary_band_pixels), "undefined_reason": "no_ground_truth_boundary_band" if not total_gt_boundary_band_pixels else "", "method": "retrospective ground-truth boundary band; unavailable at user inference time"},
        {"scope": "boundary_localization", "metric": "predicted_boundary_band_error_entropy_mean", "sample_count": total_boundary_band_errors, "positive_count": total_boundary_band_errors, "negative_count": 0, "prevalence": None, "value": (total_boundary_band_entropy / total_boundary_band_errors) if total_boundary_band_errors else None, "defined": bool(total_boundary_band_errors), "undefined_reason": "no_boundary_band_errors" if not total_boundary_band_errors else "", "method": "mean entropy of errors inside predicted boundary band"},
    ]
    error_rows.extend(boundary_rows)
    calibration = _calibration_analysis(accumulators, confidence_accumulator, calibration_bins, probability_histogram, confidence_histogram, HISTOGRAM_EDGES.copy())
    classwise_rows, sizewise_rows, class_size_rows, overall = _make_group_rows(per_image_rows)
    correlations = _make_correlations(per_image_rows)
    risk_rows, risk_summary = compute_risk_coverage(per_image_rows)
    error_details["total_pixels"] = total_pixels
    error_details["total_errors"] = total_errors
    pixel_summary = {
        "pixel_count": total_pixels,
        "mean_entropy": total_entropy_sum / total_pixels if total_pixels else None,
        "mean_maximum_class_probability": total_maximum_class_probability_sum / total_pixels if total_pixels else None,
        "mean_prediction_margin": total_prediction_margin_sum / total_pixels if total_pixels else None,
        "defined": bool(total_pixels),
        "undefined_reason": "no_pixels" if not total_pixels else "",
    }
    return AnalysisResult(
        per_image_rows=per_image_rows,
        classwise_rows=classwise_rows,
        sizewise_rows=sizewise_rows,
        class_size_rows=class_size_rows,
        overall_uncertainty=overall,
        pixel_summary=pixel_summary,
        calibration=calibration,
        correlations=correlations,
        risk_coverage_rows=risk_rows,
        risk_coverage_summary=risk_summary,
        error_detection_rows=error_rows,
        error_details=error_details,
        histograms=histograms,
        histogram_edges=HISTOGRAM_EDGES.copy(),
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _save_figure(figure: plt.Figure, name: str, destination: Path) -> list[str]:
    destination.mkdir(parents=True, exist_ok=True)
    png = destination / f"{name}.png"
    svg = destination / f"{name}.svg"
    figure.savefig(png, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    figure.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return [f"figures/{name}.png", f"figures/{name}.svg"]


def _plot_histogram(ax: plt.Axes, edges: np.ndarray, counts: np.ndarray, label: str, color: str) -> None:
    total = int(np.sum(counts))
    if total:
        ax.stairs(counts / total, edges, label=label, color=color, linewidth=2)


def _boxplot(ax: plt.Axes, values: Sequence[Sequence[float]], labels: Sequence[str], title: str, ylabel: str) -> None:
    valid_values = [list(value) for value in values if len(value)]
    valid_labels = [label for value, label in zip(values, labels) if len(value)]
    if not valid_values:
        ax.text(0.5, 0.5, "No defined values", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    ax.boxplot(valid_values, tick_labels=valid_labels, showfliers=False)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.25)


def _scatter_by_class(ax: plt.Axes, rows: Sequence[Mapping[str, Any]], x_field: str, y_field: str, title: str, xlabel: str, ylabel: str) -> None:
    for class_label in CLASS_NAMES:
        subset = [row for row in rows if row.get("class_label") == class_label]
        x = [float(row[x_field]) for row in subset if row.get(x_field) is not None and row.get(y_field) is not None]
        y = [float(row[y_field]) for row in subset if row.get(x_field) is not None and row.get(y_field) is not None]
        if x:
            ax.scatter(x, y, s=24, alpha=0.75, label=CLASS_DISPLAY_NAMES[class_label])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.set_ylim(-0.02, 1.02)
    if rows:
        ax.legend(frameon=False)


def make_figures(result: AnalysisResult, figures_dir: Path) -> list[str]:
    paths: list[str] = []
    edges = result.histogram_edges
    # 1. Predictive Entropy Distribution
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    _plot_histogram(axis, edges, result.histograms["entropy"], "Pixel entropy", "#2563eb")
    image_values = np.asarray([float(row["whole_image_mean_entropy"]) for row in result.per_image_rows])
    axis.hist(image_values, bins=20, range=(0, 1), weights=np.ones_like(image_values, dtype=float) / max(image_values.size, 1), alpha=0.28, color="#ea580c", label="Image mean entropy")
    axis.set_title("Predictive Entropy Distribution")
    axis.set_xlabel("Normalized binary predictive entropy")
    axis.set_ylabel("Relative frequency / density")
    axis.set_xlim(0, 1)
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    paths.extend(_save_figure(figure, "predictive_entropy_distribution", figures_dir))

    # 2. Foreground vs Background Uncertainty
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    _plot_histogram(axis, edges, result.histograms["predicted_foreground_entropy"], "Predicted foreground", "#ea580c")
    _plot_histogram(axis, edges, result.histograms["background_entropy"], "Predicted background", "#2563eb")
    axis.set_title("Foreground vs Background Uncertainty")
    axis.set_xlabel("Normalized binary predictive entropy")
    axis.set_ylabel("Relative frequency")
    axis.set_xlim(0, 1)
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    paths.extend(_save_figure(figure, "foreground_vs_background_uncertainty", figures_dir))

    # 3. Boundary Uncertainty Comparison
    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    box_values = [
        [float(row["predicted_foreground_mean_entropy"]) for row in result.per_image_rows if row.get("predicted_foreground_entropy_defined")],
        [float(row["predicted_boundary_mean_entropy"]) for row in result.per_image_rows if row.get("predicted_boundary_entropy_defined")],
        [float(row["non_boundary_foreground_mean_entropy"]) for row in result.per_image_rows if row.get("non_boundary_foreground_entropy_defined")],
        [float(row["background_mean_entropy"]) for row in result.per_image_rows if row.get("background_entropy_defined")],
    ]
    _boxplot(axis, box_values, ["Foreground", "Boundary band", "Non-boundary foreground", "Background"], "Boundary Uncertainty Comparison", "Mean entropy per image")
    paths.extend(_save_figure(figure, "boundary_uncertainty_comparison", figures_dir))

    # 4 and 5. Uncertainty versus performance
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    _scatter_by_class(axis, result.per_image_rows, "whole_image_mean_entropy", "dice", "Uncertainty vs Dice", "Whole-image mean entropy", "Dice")
    paths.extend(_save_figure(figure, "uncertainty_vs_dice", figures_dir))
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    _scatter_by_class(axis, result.per_image_rows, "whole_image_mean_entropy", "iou", "Uncertainty vs IoU", "Whole-image mean entropy", "IoU")
    paths.extend(_save_figure(figure, "uncertainty_vs_iou", figures_dir))

    # 6. Class-wise box plot
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    _boxplot(axis, [[float(row["whole_image_mean_entropy"]) for row in result.per_image_rows if row["class_label"] == name] for name in CLASS_NAMES], [CLASS_DISPLAY_NAMES[name] for name in CLASS_NAMES], "Class-wise Uncertainty", "Whole-image mean entropy")
    paths.extend(_save_figure(figure, "classwise_uncertainty_boxplot", figures_dir))

    # 7. Size-wise box plot
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    _boxplot(axis, [[float(row["whole_image_mean_entropy"]) for row in result.per_image_rows if row["size_bin"] == name] for name in SIZE_BINS], [SIZE_DISPLAY_NAMES[name] for name in SIZE_BINS], "Size-wise Uncertainty", "Whole-image mean entropy")
    paths.extend(_save_figure(figure, "sizewise_uncertainty_boxplot", figures_dir))

    # 8. Class x size heatmap
    figure, axis = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    matrix = np.full((len(CLASS_NAMES), len(SIZE_BINS)), np.nan, dtype=float)
    for row_index, class_label in enumerate(CLASS_NAMES):
        for col_index, size_bin in enumerate(SIZE_BINS):
            matches = [row for row in result.class_size_rows if row["class_label"] == class_label and row["size_bin"] == size_bin]
            if matches and matches[0].get("mean_whole_image_entropy") is not None:
                matrix[row_index, col_index] = float(matches[0]["mean_whole_image_entropy"])
    image = axis.imshow(np.ma.masked_invalid(matrix), vmin=0, vmax=1, cmap="magma")
    axis.set_xticks(range(len(SIZE_BINS)), labels=[SIZE_DISPLAY_NAMES[name] for name in SIZE_BINS])
    axis.set_yticks(range(len(CLASS_NAMES)), labels=[CLASS_DISPLAY_NAMES[name] for name in CLASS_NAMES])
    axis.set_title("Class × Size Uncertainty Heatmap")
    axis.set_xlabel("Train-derived tumor size bin")
    axis.set_ylabel("Tumor class")
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("Mean whole-image entropy")
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix[row_index, col_index]
            axis.text(col_index, row_index, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center", color="white" if np.isfinite(value) and value > 0.5 else "black", fontsize=9)
    paths.extend(_save_figure(figure, "class_size_uncertainty_heatmap", figures_dir))

    # 9. Reliability diagram
    figure, axis = plt.subplots(figsize=(7, 6), constrained_layout=True)
    all_bins = [row for row in result.calibration.bins if row["calibration_type"] == "foreground_probability" and row["scope"] == "all_pixels" and row["count"] > 0]
    if all_bins:
        axis.plot([float(row["mean_confidence"]) for row in all_bins], [float(row["mean_outcome"]) for row in all_bins], marker="o", color="#2563eb", label="All pixels")
    balanced_bins = [row for row in result.calibration.bins if row["calibration_type"] == "foreground_probability" and row["scope"] == "foreground_pixels" and row["count"] > 0]
    if balanced_bins:
        axis.plot([float(row["mean_confidence"]) for row in balanced_bins], [float(row["mean_outcome"]) for row in balanced_bins], marker="s", color="#ea580c", label="Foreground pixels")
    axis.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfect calibration")
    axis.set_title("Reliability Diagram · Foreground Probability")
    axis.set_xlabel("Mean predicted foreground probability")
    axis.set_ylabel("Observed foreground frequency")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.xaxis.set_major_formatter(PercentFormatter(1.0))
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    paths.extend(_save_figure(figure, "reliability_diagram", figures_dir))

    # 10. Confidence distribution
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    _plot_histogram(axis, result.calibration.bin_edges, result.calibration.probability_histogram, "Foreground probability", "#2563eb")
    _plot_histogram(axis, result.calibration.bin_edges, result.calibration.confidence_histogram, "Maximum class confidence", "#7c3aed")
    axis.set_title("Confidence Distribution")
    axis.set_xlabel("Probability / confidence")
    axis.set_ylabel("Relative frequency")
    axis.set_xlim(0, 1)
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    paths.extend(_save_figure(figure, "confidence_distribution", figures_dir))

    # 11. Calibration metrics summary
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.5), constrained_layout=True)
    scopes = ["all_pixels", "foreground_background_balanced"]
    labels = ["All pixels", "Foreground/background\nbalanced"]
    metric_names = [("brier_score", "Brier"), ("negative_log_likelihood", "NLL"), ("expected_calibration_error", "ECE")]
    for axis, (field, label) in zip(axes, metric_names):
        values = []
        for scope in scopes:
            matching = [row for row in result.calibration.metrics if row["scope"] == scope]
            values.append(float(matching[0][field]) if matching and matching[0].get(field) is not None else np.nan)
        axis.bar(np.arange(len(scopes)), values, color=["#2563eb", "#ea580c"])
        axis.set_xticks(np.arange(len(scopes)), labels=labels)
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Calibration Metrics Summary")
    paths.extend(_save_figure(figure, "calibration_metrics_summary", figures_dir))

    # 12. Risk-coverage curve
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    axis.plot([float(row["coverage"]) for row in result.risk_coverage_rows], [float(row["risk"]) for row in result.risk_coverage_rows], color="#0f766e", linewidth=2, label="Low uncertainty retained first")
    axis.set_title("Risk-Coverage Curve")
    axis.set_xlabel("Coverage")
    axis.set_ylabel("Risk = 1 − Dice")
    axis.set_xlim(0, 1)
    axis.set_ylim(bottom=0)
    axis.xaxis.set_major_formatter(PercentFormatter(1.0))
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    paths.extend(_save_figure(figure, "risk_coverage_curves", figures_dir))

    # 13. Error versus correct pixel entropy
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    _plot_histogram(axis, edges, result.error_details["error_histogram"], "Error pixels", "#dc2626")
    _plot_histogram(axis, edges, result.error_details["correct_histogram"], "Correct pixels", "#0f766e")
    axis.set_title("Error vs Correct Pixel Entropy")
    axis.set_xlabel("Pixel entropy")
    axis.set_ylabel("Relative frequency")
    axis.set_xlim(0, 1)
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    paths.extend(_save_figure(figure, "error_vs_correct_pixel_entropy", figures_dir))

    # 14 and 15. Pixel error detection curves
    figure, axis = plt.subplots(figsize=(7, 6), constrained_layout=True)
    if result.error_details["roc_fpr"].size:
        axis.plot(result.error_details["roc_fpr"], result.error_details["roc_tpr"], color="#dc2626", label=f"AUROC = {result.error_details['auroc']:.3f}")
        axis.plot([0, 1], [0, 1], linestyle="--", color="#64748b")
        axis.legend(frameon=False)
    else:
        axis.text(0.5, 0.5, "AUROC undefined\n(single error class)", ha="center", va="center", transform=axis.transAxes)
    axis.set_title("Pixel Error Detection ROC Curve")
    axis.set_xlabel("False-positive rate")
    axis.set_ylabel("True-positive rate")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.grid(alpha=0.2)
    paths.extend(_save_figure(figure, "pixel_error_detection_roc", figures_dir))
    figure, axis = plt.subplots(figsize=(7, 6), constrained_layout=True)
    if result.error_details["pr_recall"].size:
        axis.plot(result.error_details["pr_recall"], result.error_details["pr_precision"], color="#7c3aed", label=f"AUPRC = {result.error_details['auprc']:.3f}")
        axis.legend(frameon=False)
    else:
        axis.text(0.5, 0.5, "AUPRC undefined\n(single error class)", ha="center", va="center", transform=axis.transAxes)
    axis.set_title("Pixel Error Detection Precision-Recall Curve")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.grid(alpha=0.2)
    paths.extend(_save_figure(figure, "pixel_error_detection_precision_recall", figures_dir))

    # 16. Summary
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    performance_labels = ["Dice", "IoU", "Boundary F1"]
    performance_values = [result.overall_uncertainty.get("mean_dice"), result.overall_uncertainty.get("mean_iou"), result.overall_uncertainty.get("mean_boundary_f1")]
    axes[0].bar(np.arange(3), [float(value) if value is not None else np.nan for value in performance_values], color=["#0f766e", "#2563eb", "#ea580c"])
    axes[0].set_xticks(np.arange(3), labels=performance_labels)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Segmentation performance")
    axes[0].grid(axis="y", alpha=0.2)
    uncertainty_labels = ["Mean entropy", "High-pixel fraction", "Mean max confidence"]
    uncertainty_values = [result.overall_uncertainty.get("mean_whole_image_entropy"), result.overall_uncertainty.get("mean_high_uncertainty_pixel_fraction"), float(np.mean([row["mean_maximum_class_probability"] for row in result.per_image_rows]))]
    axes[1].bar(np.arange(3), [float(value) for value in uncertainty_values], color=["#7c3aed", "#dc2626", "#64748b"])
    axes[1].set_xticks(np.arange(3), labels=uncertainty_labels, rotation=12)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Uncertainty summary")
    axes[1].grid(axis="y", alpha=0.2)
    figure.suptitle("Uncertainty and Segmentation Performance Summary")
    paths.extend(_save_figure(figure, "uncertainty_segmentation_performance_summary", figures_dir))
    return paths


# ---------------------------------------------------------------------------
# Gallery generation
# ---------------------------------------------------------------------------


def _gallery_slug(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "sample"
    return f"{normalized[:64]}_{hashlib.sha256(value.encode('utf-8')).hexdigest()[:10]}"


def _overlay(image: np.ndarray | None, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.55) -> np.ndarray:
    if image is None:
        base = np.zeros((*mask.shape, 3), dtype=np.float32)
    else:
        gray = np.asarray(image, dtype=np.float32)
        if gray.ndim == 3:
            gray = gray[..., 0]
        gray = np.clip(gray, 0, 255)
        base = np.repeat(gray[..., None], 3, axis=2)
    base[mask] = (1.0 - alpha) * base[mask] + alpha * np.asarray(color, dtype=np.float32)
    return np.clip(base, 0, 255).astype(np.uint8)


def _error_map(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    output = np.zeros((*truth.shape, 3), dtype=np.uint8)
    output[truth & prediction] = (15, 118, 110)
    output[~truth & prediction] = (220, 38, 38)
    output[truth & ~prediction] = (37, 99, 235)
    return output


def _load_original_images(bundle: Phase12Bundle, selected_ids: Sequence[str], *, manifest_dir: Path | None, pairs_dir: Path | None, skip: bool) -> tuple[dict[str, np.ndarray], str]:
    if skip:
        return {}, "disabled_by_cli"
    # Importing Phase 12 here deliberately reuses its approved preprocessing
    # only for visualization.  No checkpoint or model is loaded.
    if manifest_dir is None or pairs_dir is None:
        cli = _mapping(bundle.config.get("cli", {}), "Phase 12 config.cli")
        if manifest_dir is None:
            manifest_value = cli.get("manifest_dir") or bundle.config.get("manifest_directory")
            manifest_dir = Path(str(manifest_value)) if manifest_value else None
        if pairs_dir is None:
            pairs_value = cli.get("pairs_dir")
            pairs_dir = Path(str(pairs_value)) if pairs_value else None
    if manifest_dir is None or pairs_dir is None:
        return {}, "manifest_or_pairs_path_unavailable"
    try:
        import phase12_final_segmentation_test as phase12

        expected_manifest = bundle.config.get("manifest_fingerprints")
        expected_counts = bundle.config.get("manifest_split_counts")
        expected_size = bundle.config.get("train_derived_size_bin_definition")
        context = phase12.load_manifest_context(Path(manifest_dir), expected_fingerprints=expected_manifest, expected_split_counts=expected_counts, expected_size_bin_definition=expected_size)
        samples = {sample.sample_id: sample for sample in context.samples_by_split["Test"]}
        output: dict[str, np.ndarray] = {}
        pairs_root = Path(pairs_dir)
        for sample_id in selected_ids:
            sample = samples.get(sample_id)
            if sample is None:
                continue
            dataset = phase12.FinalTestSegmentationDataset((sample,), pairs_root)
            image_tensor, _, _, _, _ = dataset[0]
            image = image_tensor.detach().cpu().numpy().squeeze().astype(np.float32) * 255.0
            output[sample_id] = np.clip(image, 0, 255).astype(np.uint8)
        return output, "phase12_preprocessing_reused"
    except Exception as exception:  # Visualization is optional; numeric analysis remains valid.
        LOGGER.warning("Original MRI gallery panels unavailable: %s", exception)
        return {}, f"unavailable:{exception.__class__.__name__}"


def _select_gallery_cases(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, list[Mapping[str, Any]]], dict[str, str]]:
    if not rows:
        return {}, {}
    uncertainty_values = np.asarray([float(row["whole_image_mean_entropy"]) for row in rows], dtype=float)
    dice_values = np.asarray([float(row["dice"]) for row in rows], dtype=float)
    uncertainty_high = float(np.quantile(uncertainty_values, 0.75))
    uncertainty_low = float(np.quantile(uncertainty_values, 0.25))
    dice_high = float(np.quantile(dice_values, 0.75))
    dice_low = float(np.quantile(dice_values, 0.25))
    def ordered(items: Iterable[Mapping[str, Any]], key: Any) -> list[Mapping[str, Any]]:
        return sorted(items, key=key)[:GALLERY_SIZE]
    selections: dict[str, list[Mapping[str, Any]]] = {
        "highest_uncertainty": ordered(rows, lambda row: (-float(row["whole_image_mean_entropy"]), str(row["sample_id"]))),
        "lowest_uncertainty": ordered(rows, lambda row: (float(row["whole_image_mean_entropy"]), str(row["sample_id"]))),
        "high_uncertainty_low_dice": ordered((row for row in rows if float(row["whole_image_mean_entropy"]) >= uncertainty_high and float(row["dice"]) <= dice_low), lambda row: (-float(row["whole_image_mean_entropy"]), float(row["dice"]), str(row["sample_id"]))),
        "low_uncertainty_low_dice": ordered((row for row in rows if float(row["whole_image_mean_entropy"]) <= uncertainty_low and float(row["dice"]) <= dice_low), lambda row: (float(row["whole_image_mean_entropy"]), float(row["dice"]), str(row["sample_id"]))),
        "high_uncertainty_high_dice": ordered((row for row in rows if float(row["whole_image_mean_entropy"]) >= uncertainty_high and float(row["dice"]) >= dice_high), lambda row: (-float(row["whole_image_mean_entropy"]), -float(row["dice"]), str(row["sample_id"]))),
        "low_uncertainty_high_dice": ordered((row for row in rows if float(row["whole_image_mean_entropy"]) <= uncertainty_low and float(row["dice"]) >= dice_high), lambda row: (float(row["whole_image_mean_entropy"]), -float(row["dice"]), str(row["sample_id"]))),
        "boundary_uncertainty": ordered((row for row in rows if row.get("predicted_boundary_entropy_defined")), lambda row: (-float(row["predicted_boundary_mean_entropy"]), str(row["sample_id"]))),
        "false_positive_uncertainty": ordered((row for row in rows if int(row["false_positive_pixels"]) > 0), lambda row: (-float(row["false_positive_mean_entropy"]), -int(row["false_positive_pixels"]), str(row["sample_id"]))),
        "false_negative_uncertainty": ordered((row for row in rows if int(row["false_negative_pixels"]) > 0), lambda row: (-float(row["false_negative_mean_entropy"]), -int(row["false_negative_pixels"]), str(row["sample_id"]))),
    }
    reasons = {
        "highest_uncertainty": "highest whole-image mean entropy; sample_id tie-break",
        "lowest_uncertainty": "lowest whole-image mean entropy; sample_id tie-break",
        "high_uncertainty_low_dice": f"entropy >= Test q75 ({uncertainty_high:.6f}) and Dice <= Test q25 ({dice_low:.6f})",
        "low_uncertainty_low_dice": f"entropy <= Test q25 ({uncertainty_low:.6f}) and Dice <= Test q25 ({dice_low:.6f})",
        "high_uncertainty_high_dice": f"entropy >= Test q75 ({uncertainty_high:.6f}) and Dice >= Test q75 ({dice_high:.6f})",
        "low_uncertainty_high_dice": f"entropy <= Test q25 ({uncertainty_low:.6f}) and Dice >= Test q75 ({dice_high:.6f})",
        "boundary_uncertainty": "highest defined predicted-boundary-band entropy; sample_id tie-break",
        "false_positive_uncertainty": "highest defined false-positive entropy; sample_id tie-break",
        "false_negative_uncertainty": "highest defined false-negative entropy; sample_id tie-break",
    }
    for class_label in CLASS_NAMES:
        key = f"{class_label.replace('_tumor', '')}_uncertainty"
        selections[key] = ordered((row for row in rows if row["class_label"] == class_label), lambda row: (-float(row["whole_image_mean_entropy"]), str(row["sample_id"])))
        reasons[key] = f"highest whole-image mean entropy within {CLASS_DISPLAY_NAMES[class_label]}; sample_id tie-break"
    return selections, reasons


def _save_case_gallery(row: Mapping[str, Any], bundle: Phase12Bundle, destination: Path, title: str, original: np.ndarray | None, boundary_band_width_pixels: int) -> None:
    index = bundle.prediction.sample_ids.index(str(row["sample_id"]))
    probability = bundle.prediction.probability_maps[index].astype(np.float32, copy=False)
    prediction = bundle.prediction.prediction_masks[index]
    target = bundle.prediction.ground_truth_masks[index]
    maps = compute_pixel_uncertainty(probability)
    entropy = maps["normalized_binary_predictive_entropy"]
    _, boundary_band = compute_boundary_masks(prediction, boundary_band_width_pixels)
    figure, axes = plt.subplots(3, 3, figsize=(10, 10), squeeze=False, constrained_layout=True)
    panels: tuple[tuple[np.ndarray | None, str, str | None], ...] = (
        (original, "Original MRI · Phase 12 preprocessing", "gray"),
        (target.astype(np.uint8), "Ground Truth", "Greens"),
        (prediction.astype(np.uint8), "Prediction · fixed threshold 0.50", "Oranges"),
        (probability, "Foreground Probability", "magma"),
        (entropy, "Predictive Entropy", "viridis"),
        (original, "Boundary Uncertainty Overlay", "gray"),
        (_error_map(target, prediction), "Error Map · TP teal / FP red / FN blue", None),
        (maps["maximum_class_probability"], "Maximum Class Probability", "cividis"),
        (None, "Metrics", None),
    )
    for axis, (panel, panel_title, cmap) in zip(axes.ravel(), panels):
        axis.axis("off")
        axis.set_title(panel_title, fontsize=9)
        if panel_title == "Original MRI · Phase 12 preprocessing" and panel is None:
            axis.text(0.5, 0.5, "Original MRI unavailable", ha="center", va="center", transform=axis.transAxes)
            continue
        if panel_title == "Boundary Uncertainty Overlay":
            axis.imshow(_overlay(original, boundary_band, (234, 88, 12), alpha=0.3), vmin=0, vmax=255)
            axis.imshow(np.where(boundary_band, entropy, np.nan), cmap="magma", vmin=0, vmax=1, alpha=0.85)
            continue
        if panel_title == "Metrics":
            boundary_entropy = row.get("predicted_boundary_mean_entropy")
            boundary_entropy_text = "n/a" if boundary_entropy is None else f"{float(boundary_entropy):.4f}"
            metrics_text = (
                f"sample_id: {row['sample_id']}\n"
                f"class: {row['class_name']} · size: {row['size_name']}\n"
                f"Dice: {float(row['dice']):.4f}\n"
                f"IoU: {float(row['iou']):.4f}\n"
                f"Boundary F1: {float(row['boundary_f1']):.4f}\n"
                f"Mean entropy: {float(row['whole_image_mean_entropy']):.4f}\n"
                f"Boundary entropy: {boundary_entropy_text}\n"
                f"FP/FN: {row['false_positive_pixels']} / {row['false_negative_pixels']}"
            )
            axis.text(0.02, 0.98, metrics_text, va="top", ha="left", fontsize=8, family="DejaVu Sans Mono", transform=axis.transAxes)
            continue
        if panel is not None:
            if cmap == "gray":
                axis.imshow(panel, cmap=cmap, vmin=0, vmax=255)
            elif cmap in {"Greens", "Oranges"}:
                axis.imshow(panel, cmap=cmap, vmin=0, vmax=1)
            else:
                axis.imshow(panel, cmap=cmap, vmin=0, vmax=1)
    figure.suptitle(title, fontsize=13, fontweight="semibold")
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=GALLERY_DPI, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def build_galleries(bundle: Phase12Bundle, result: AnalysisResult, galleries_dir: Path, *, original_images: Mapping[str, np.ndarray], boundary_band_width_pixels: int) -> tuple[list[JsonDict], list[JsonDict]]:
    selections, reasons = _select_gallery_cases(result.per_image_rows)
    entries: list[JsonDict] = []
    manifest_rows: list[JsonDict] = []
    titles = {gallery_id: gallery_id.replace("_", " ").title() for gallery_id in selections}
    for gallery_id, selected in selections.items():
        paths: list[str] = []
        for rank, selected_row in enumerate(selected, start=1):
            sample_id = str(selected_row["sample_id"])
            relative = Path("galleries") / gallery_id / f"{rank:02d}_{_gallery_slug(sample_id)}.png"
            destination = galleries_dir.parent / relative
            _save_case_gallery(selected_row, bundle, destination, f"{titles[gallery_id]} · rank {rank}", original_images.get(sample_id), boundary_band_width_pixels)
            paths.append(relative.as_posix())
            manifest_rows.append({"gallery_id": gallery_id, "title": titles[gallery_id], "sample_count": len(selected), "sample_id": sample_id, "selection_reason": reasons[gallery_id], "figure_path": relative.as_posix(), "original_mri_available": sample_id in original_images})
        if not selected:
            manifest_rows.append({"gallery_id": gallery_id, "title": titles[gallery_id], "sample_count": 0, "sample_id": "", "selection_reason": reasons[gallery_id], "figure_path": "", "original_mri_available": False})
        entries.append({"gallery_id": gallery_id, "title": titles[gallery_id], "sample_count": len(selected), "selection_reason": reasons[gallery_id], "paths": paths, "empty_result": not bool(selected), "empty_message": "No Test cases matched this retrospective criterion." if not selected else ""})
    return entries, manifest_rows


# ---------------------------------------------------------------------------
# Report and web assets
# ---------------------------------------------------------------------------


def _safe_report_asset(bundle_root: Path, reference: str, suffix: str) -> Path:
    relative = PurePosixPath(str(reference))
    if not relative.parts or any(part in {"", ".", ".."} for part in relative.parts) or relative.parts[0] not in {"figures", "galleries"}:
        raise SegmentationUncertaintyError(f"Unsafe Phase 13 report asset reference: {reference}")
    if relative.suffix.casefold() != suffix.casefold():
        raise SegmentationUncertaintyError(f"Phase 13 report asset has unexpected type: {reference}")
    candidate = bundle_root.joinpath(*relative.parts)
    if candidate.is_symlink() or not candidate.is_file():
        raise SegmentationUncertaintyError(f"Missing Phase 13 report asset: {candidate}")
    try:
        candidate.resolve().relative_to(bundle_root.resolve())
    except ValueError as exception:
        raise SegmentationUncertaintyError(f"Phase 13 report asset escapes bundle: {candidate}") from exception
    return candidate


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    head = "".join(f"<th>{html.escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _display_value(value: Any) -> str:
    if value in (None, ""):
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def render_report(summary: Mapping[str, Any], bundle_root: Path) -> str:
    """Render an asset-linked HTML report without embedding large images."""
    figure_references = [str(reference) for reference in summary.get("figures", [])]
    figure_cards: list[str] = []
    for reference in figure_references:
        suffix = Path(reference).suffix.casefold()
        _safe_report_asset(bundle_root, reference, suffix)
        if suffix == ".png":
            figure_cards.append(f'<article class="figure-card"><h3>{html.escape(Path(reference).stem.replace("_", " ").title())}</h3><img src="{html.escape(reference, quote=True)}" alt="{html.escape(reference, quote=True)}"></article>')
    gallery_cards: list[str] = []
    for gallery in summary.get("galleries", []):
        item = _mapping(gallery, "gallery entry")
        paths = [str(path) for path in item.get("paths", [])]
        images = "".join(
            f'<img src="{html.escape(path, quote=True)}" alt="{html.escape(path, quote=True)}">' for path in paths
        )
        for path in paths:
            _safe_report_asset(bundle_root, path, ".png")
        gallery_cards.append(f'<article class="gallery-card"><h3>{html.escape(str(item.get("title", item.get("gallery_id", "Gallery"))))}</h3><p>{int(item.get("sample_count", 0))} selected. {html.escape(str(item.get("selection_reason", "")))} {html.escape(str(item.get("empty_message", "")))}</p>{images}</article>')
    overall = _mapping(summary.get("overall_uncertainty", {}), "summary.overall_uncertainty")
    metric_rows = [
        ("Mean whole-image entropy", _display_value(overall.get("mean_whole_image_entropy"))),
        ("Mean Dice", _display_value(overall.get("mean_dice"))),
        ("Mean IoU", _display_value(overall.get("mean_iou"))),
        ("Mean boundary F1", _display_value(overall.get("mean_boundary_f1"))),
        ("Risk-coverage AURC", _display_value(_mapping(summary.get("risk_coverage", {}), "summary.risk_coverage").get("area_under_risk_coverage"))),
        ("Pixel error AUROC", _display_value(summary.get("pixel_error_detection", {}).get("auroc"))),
        ("Pixel error AUPRC", _display_value(summary.get("pixel_error_detection", {}).get("auprc"))),
    ]
    metric_html = "".join(f'<article class="metric"><strong>{html.escape(value)}</strong><span>{html.escape(label)}</span></article>' for label, value in metric_rows)
    class_rows = summary.get("classwise_uncertainty", [])
    class_table = _html_table(
        ("Class", "N", "Mean entropy", "Mean Dice", "Mean IoU", "Boundary F1"),
        [[row.get("class_name"), row.get("sample_count"), _display_value(row.get("mean_whole_image_entropy")), _display_value(row.get("mean_dice")), _display_value(row.get("mean_iou")), _display_value(row.get("mean_boundary_f1"))] for row in class_rows],
    )
    calibration_rows = summary.get("calibration_metrics", [])
    calibration_table = _html_table(
        ("Type", "Scope", "N", "Brier", "NLL", "ECE", "Defined"),
        [[row.get("calibration_type"), row.get("scope"), row.get("sample_count"), _display_value(row.get("brier_score")), _display_value(row.get("negative_log_likelihood")), _display_value(row.get("expected_calibration_error")), row.get("defined")] for row in calibration_rows],
    )
    integrity = html.escape(json.dumps(_json_safe(summary.get("evaluation_integrity_checks", {})), ensure_ascii=False, indent=2), quote=False)
    limitations = " ".join(str(item) for item in summary.get("known_limitations", []))
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroScope-AI · Phase 13 Segmentation Uncertainty</title>
<style>
:root {{ --navy:#071b35; --teal:#0f766e; --blue:#2563eb; --violet:#7c3aed; --bg:#f5f8fc; --panel:#fff; --line:#d9e3ed; --muted:#64748b; --amber:#ea580c; }}
* {{ box-sizing:border-box; }} body {{ margin:0; overflow-x:hidden; color:#17263d; background:var(--bg); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }}
header {{ padding:34px max(24px,calc((100vw - 1500px)/2)); color:#fff; background:linear-gradient(120deg,#071b35,#123a5e 60%,#0f766e); border-bottom:4px solid #30b4ac; }} h1 {{ margin:0; font-size:31px; }} header p {{ max-width:1150px; color:#dce9f3; }} main {{ max-width:1500px; margin:auto; padding:26px; }} section {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; box-shadow:0 4px 18px rgba(8,35,63,.06); padding:18px; margin:20px 0; min-width:0; max-width:100%; }} h2 {{ color:var(--navy); margin:0 0 9px; }} h3 {{ color:#23405e; margin:8px 0; font-size:16px; }} .notice {{ border-left:5px solid var(--amber); color:#6f4208; }} .metric-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; }} .metric {{ border:1px solid var(--line); border-radius:12px; padding:14px; }} .metric strong {{ display:block; color:var(--navy); font-size:24px; overflow-wrap:anywhere; }} .metric span {{ color:var(--muted); font-size:12px; }} .figure-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; align-items:start; min-width:0; max-width:100%; }} .figure-card, .gallery-card {{ min-width:0; max-width:100%; overflow:hidden; border:1px solid var(--line); border-radius:12px; padding:10px; background:#fff; }} .figure-card img, .gallery-card img {{ display:block; width:100%; max-width:100%; height:auto; object-fit:contain; border-radius:8px; margin:6px 0; }} table {{ width:100%; border-collapse:collapse; font-size:13px; table-layout:fixed; min-width:0; max-width:100%; }} th,td {{ border:1px solid var(--line); padding:7px 8px; text-align:left; vertical-align:top; overflow-wrap:anywhere; word-break:break-word; }} th {{ background:#eef4f9; color:var(--navy); }} pre {{ max-height:520px; overflow:auto; background:#f8fafc; border:1px solid var(--line); border-radius:10px; padding:13px; font-size:12px; white-space:pre-wrap; overflow-wrap:anywhere; }} .gallery-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }} .pass {{ color:#0f766e; font-weight:700; }} code {{ overflow-wrap:anywhere; }} @media (max-width:900px) {{ .figure-grid,.gallery-grid {{ grid-template-columns:minmax(0,1fr); }} main {{ padding:18px; }} }} @media (max-width:480px) {{ main {{ padding:12px; }} section {{ padding:13px; }} }}
</style></head><body>
<header><h1>NeuroScope-AI · Phase 13 Segmentation Uncertainty &amp; Reliability</h1><p>Post-hoc analysis of the fixed Phase 12 S06 Test prediction artifact. The report uses the stored float16 foreground probability maps and packed masks. It does not retrain, infer, fit calibration, optimize a threshold, or select a model.</p></header>
<main>
<section class="notice"><strong>Interpretation boundary.</strong> Normalized binary entropy is a deterministic predictive-ambiguity proxy. It is not claimed to be epistemic, aleatoric, or Bayesian uncertainty. Whole-image averages can be dominated by background pixels. Boundary analyses using ground truth are retrospective and are not available during user inference.</section>
<section><h2>Locked source</h2><div class="metric-grid"><article class="metric"><strong>{html.escape(str(summary.get("selected_model_id", SELECTED_MODEL_ID)))}</strong><span>Selected model</span></article><article class="metric"><strong>{html.escape(str(summary.get("selected_threshold", LOCKED_THRESHOLD)))}</strong><span>Locked threshold</span></article><article class="metric"><strong>{html.escape(str(summary.get("test_sample_count", "n/a")))}</strong><span>Test samples</span></article><article class="metric"><strong class="pass">{html.escape(str(summary.get("integrity_checks_pass")))}</strong><span>Integrity checks passed</span></article></div><p><code>new_inference = false</code>, <code>retraining = false</code>, <code>threshold_optimization = false</code>, <code>calibration_fitting = false</code>.</p></section>
<section><h2>Uncertainty and reliability summary</h2><div class="metric-grid">{metric_html}</div></section>
<section><h2>Class-wise uncertainty</h2>{class_table}</section>
<section><h2>Calibration metrics</h2>{calibration_table}<p>Foreground-probability calibration and predicted-class-confidence calibration are reported separately. Calibration bins use {html.escape(str(summary.get("calibration_bin_count", DEFAULT_CALIBRATION_BINS)))} equal-width bins.</p></section>
<section><h2>Figures</h2><div class="figure-grid">{''.join(figure_cards)}</div><p>Images are linked as relative PNG/SVG assets so the HTML remains lightweight. The complete figure files remain in <code>figures/</code>.</p></section>
<section><h2>Retrospective galleries</h2><div class="gallery-grid">{''.join(gallery_cards)}</div><p>Selection is for visualization only. Gallery selection does not define a deployment review threshold.</p></section>
<section><h2>Integrity and reproducibility</h2><pre>{integrity}</pre></section>
<section><h2>Known limitations</h2><p>{html.escape(limitations)}</p></section>
</main></body></html>'''


def _bundle_non_report_inventory(root: Path) -> Mapping[str, JsonDict]:
    inventory: dict[str, JsonDict] = {}
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink() or not path.is_file() or path.name == "uncertainty_report.html":
            continue
        inventory[path.relative_to(root).as_posix()] = _fingerprint(path, f"Phase 13 bundle artifact {path}")
    return dict(inventory)


def regenerate_report(output_dir: Path) -> Path:
    """Regenerate only the Phase 13 HTML report from an existing bundle."""
    output = _safe_output_path(output_dir, existing=True)
    summary = _read_json(output / "uncertainty_summary.json", "existing uncertainty_summary.json")
    config = _read_json(output / "uncertainty_config.json", "existing uncertainty_config.json")
    integrity = _read_json(output / "evaluation_integrity_checks.json", "existing Phase 13 integrity checks")
    if summary.get("report_version") != REPORT_VERSION or config.get("report_version") != REPORT_VERSION:
        raise SegmentationUncertaintyError("Existing output is not a Phase 13 uncertainty-analysis bundle.")
    if summary.get("status") != "completed_uncertainty_analysis" or integrity.get("overall_pass") is not True:
        raise SegmentationUncertaintyError("Existing Phase 13 output is not a completed passing bundle.")
    before = _bundle_non_report_inventory(output)
    report_path = output / "uncertainty_report.html"
    _write_text_atomic(report_path, render_report(summary, output))
    after = _bundle_non_report_inventory(output)
    if before != after:
        raise SegmentationUncertaintyError("Report-only regeneration changed a non-report artifact.")
    return report_path


def _write_web_assets(staging: Path, result: AnalysisResult, summary: Mapping[str, Any]) -> None:
    web = staging / "web_assets"
    web.mkdir(parents=True, exist_ok=True)
    asset_manifest = {
        "schema_version": "1.0",
        "phase": PHASE,
        "contains_full_probability_maps": False,
        "contains_packed_masks": False,
        "description": "Lightweight web-platform assets; use the Phase 12 prediction artifact for any authorized map-level drill-down.",
        "assets": ["uncertainty_summary.json", "per_image_uncertainty.json", "calibration.json", "risk_coverage.json", "gallery_manifest.json", "figure_manifest.json"],
    }
    _write_json_atomic(web / "asset_manifest.json", asset_manifest)
    _write_json_atomic(web / "uncertainty_summary.json", {
        "schema_version": "1.0",
        "phase": PHASE,
        "source_phase12_bundle": summary.get("source_phase12_bundle"),
        "selected_model_id": summary.get("selected_model_id"),
        "selected_threshold": summary.get("selected_threshold"),
        "test_sample_count": summary.get("test_sample_count"),
        "overall_uncertainty": summary.get("overall_uncertainty"),
        "pixel_uncertainty": summary.get("pixel_uncertainty"),
        "calibration_metrics": summary.get("calibration_metrics"),
        "pixel_error_detection": summary.get("pixel_error_detection"),
        "risk_coverage": summary.get("risk_coverage"),
    })
    _write_json_atomic(web / "per_image_uncertainty.json", {"schema_version": "1.0", "rows": result.per_image_rows})
    _write_json_atomic(web / "calibration.json", {"schema_version": "1.0", "metrics": result.calibration.metrics, "bins": result.calibration.bins, "bin_edges": result.calibration.bin_edges})
    _write_json_atomic(web / "risk_coverage.json", {"schema_version": "1.0", "summary": result.risk_coverage_summary, "rows": result.risk_coverage_rows})
    _write_json_atomic(web / "gallery_manifest.json", {"schema_version": "1.0", "galleries": summary.get("galleries", [])})
    _write_json_atomic(web / "figure_manifest.json", {"schema_version": "1.0", "figures": summary.get("figures", [])})


# ---------------------------------------------------------------------------
# Integrity, configuration, and orchestration
# ---------------------------------------------------------------------------


def _build_integrity_checks(
    bundle: Phase12Bundle,
    result: AnalysisResult,
    *,
    output_absent_before_run: bool,
    source_inventory_after: Mapping[str, Any],
) -> JsonDict:
    source_unchanged = dict(bundle.source_inventory_before) == dict(source_inventory_after)
    artifact = bundle.prediction
    sample_ids = artifact.sample_ids
    checks: JsonDict = {
        "schema_version": "1.0",
        "phase": PHASE,
        "output_directory_absent_before_run": output_absent_before_run,
        "phase12_bundle": _relative(bundle.root),
        "phase12_integrity_checks_passed": bundle.integrity.get("overall_pass") is True and bundle.summary.get("integrity_checks_pass") is True,
        "selected_model_id": bundle.config.get("selected_model_id"),
        "selected_threshold": bundle.config.get("selected_threshold"),
        "test_sample_count": len(sample_ids),
        "test_sample_ids_unique": len(set(sample_ids)) == len(sample_ids),
        "test_sample_ids_sha256": _path_hash(sample_ids),
        "prediction_artifact_per_image_sample_id_alignment": tuple(row["sample_id"] for row in bundle.per_image_rows) == sample_ids,
        "probability_range_validation": bool(np.isfinite(artifact.probability_maps.astype(np.float32)).all() and np.all(artifact.probability_maps.astype(np.float32) >= 0.0) and np.all(artifact.probability_maps.astype(np.float32) <= 1.0)),
        "packed_mask_decoding_validation": bool(artifact.prediction_masks.dtype == bool and artifact.ground_truth_masks.dtype == bool),
        "array_shape_consistency": bool(artifact.probability_maps.shape == artifact.prediction_masks.shape == artifact.ground_truth_masks.shape),
        "float16_threshold_mismatch_pixels": artifact.threshold_mismatch_pixels,
        "phase12_source_artifact_fingerprint_before": dict(bundle.source_inventory_before),
        "phase12_source_artifact_fingerprint_after": dict(source_inventory_after),
        "phase12_source_artifact_fingerprint_unchanged": source_unchanged,
        "phase12_artifacts_modified": not source_unchanged,
        "analysis_scope": {
            "prediction_artifact_reused": True,
            "model_loaded": False,
            "checkpoint_opened": False,
            "new_inference_performed": False,
            "gpu_inference_performed": False,
            "retraining_performed": False,
            "threshold_optimization_performed": False,
            "test_based_model_selection_performed": False,
            "calibration_fitting_performed": False,
            "probability_correction_performed": False,
            "existing_phase12_artifacts_modified": False,
        },
        "warnings": [
            "Float16 probability storage can introduce quantization around the fixed 0.50 threshold; stored packed prediction masks remain authoritative for segmentation metrics.",
            "Pixel-level analyses pool pixels and do not prove pixel independence or patient-level generalization.",
            "Ground-truth boundary localization is retrospective and is not available during user inference.",
            "No patient identifier was available for patient-level reliability analysis.",
        ],
    }
    checks["overall_pass"] = bool(
        output_absent_before_run
        and checks["phase12_integrity_checks_passed"]
        and checks["selected_model_id"] == SELECTED_MODEL_ID
        and abs(float(checks["selected_threshold"]) - LOCKED_THRESHOLD) <= 1e-12
        and checks["test_sample_count"] == EXPECTED_TEST_SAMPLE_COUNT
        and checks["test_sample_ids_unique"]
        and checks["prediction_artifact_per_image_sample_id_alignment"]
        and checks["probability_range_validation"]
        and checks["packed_mask_decoding_validation"]
        and checks["array_shape_consistency"]
        and checks["phase12_source_artifact_fingerprint_unchanged"]
        and checks["analysis_scope"]["new_inference_performed"] is False
        and checks["analysis_scope"]["retraining_performed"] is False
        and checks["analysis_scope"]["threshold_optimization_performed"] is False
        and checks["analysis_scope"]["test_based_model_selection_performed"] is False
        and checks["analysis_scope"]["calibration_fitting_performed"] is False
    )
    return checks


def _cli_payload(args: argparse.Namespace) -> JsonDict:
    return {key: _json_safe(value) for key, value in vars(args).items()}


def _build_config(args: argparse.Namespace, bundle: Phase12Bundle, result: AnalysisResult, galleries: Sequence[Mapping[str, Any]], *, source_inventory_before: Mapping[str, Any], original_mri_status: str) -> JsonDict:
    return {
        "schema_version": "1.0",
        "phase": PHASE,
        "report_version": REPORT_VERSION,
        "created_at_utc": utc_now(),
        "cli": _cli_payload(args),
        "source_phase12_bundle": _relative(bundle.root),
        "source_phase12_report_version": bundle.config.get("report_version"),
        "selected_model_id": SELECTED_MODEL_ID,
        "selected_threshold": LOCKED_THRESHOLD,
        "test_sample_count": len(bundle.prediction.sample_ids),
        "test_sample_ids_sha256": _path_hash(bundle.prediction.sample_ids),
        "prediction_artifact": {
            "file": "predictions/test_predictions.npz",
            "metadata_file": "predictions/prediction_metadata.json",
            "probability_dtype_used_for_calculation": "float32 cast from Phase 12 stored float16",
            "prediction_mask_encoding": "numpy.packbits, bitorder=little, decoded with mask_shape",
            "full_probability_maps_copied_to_phase13_output": False,
        },
        "pixel_uncertainty": {
            "entropy": "H(p) = -p log2(p) - (1-p) log2(1-p), normalized binary entropy in [0,1]",
            "maximum_class_probability": "max(p, 1-p)",
            "prediction_margin": "|p - (1-p)| = |2p - 1|",
            "numerical_stability": "finite float32 conversion, clipping to [0,1], interior epsilon for logarithms, explicit H(0)=H(1)=0",
            "interpretation": "deterministic predictive ambiguity proxy; not asserted to be epistemic, aleatoric, or Bayesian uncertainty",
        },
        "image_uncertainty": {
            "primary_uncertainty_score": "whole_image_mean_entropy",
            "high_entropy_percentile": float(args.high_entropy_percentile),
            "foreground_mean_probability": "mean foreground probability p over predicted foreground pixels; null and defined=false for empty prediction",
            "foreground_and_background_regions": "regions are defined from the fixed stored prediction mask, not from a new threshold decision",
            "background_dominance_warning": True,
            "empty_region_policy": "null value plus *_defined=false when the requested region has zero pixels",
        },
        "boundary_uncertainty": {
            "predicted_boundary": "predicted foreground XOR its default 4-connected binary erosion",
            "boundary_band": "4-connected binary dilation of predicted boundary by the configured pixel width; includes the boundary",
            "boundary_band_width_pixels": int(args.boundary_band_width_pixels),
            "ground_truth_boundary_usage": "retrospective evaluation only; not available during user inference",
        },
        "calibration": {
            "bin_count": int(args.calibration_bins),
            "binning": "equal-width bins on [0,1], final bin includes probability 1.0",
            "foreground_probability_calibration": "score=p and outcome=ground-truth foreground membership",
            "predicted_class_confidence_calibration": "score=max(p,1-p) and outcome=predicted-class correctness",
            "brier_score": "mean squared probability error",
            "negative_log_likelihood": "mean binary negative log likelihood using the natural logarithm; epsilon only for numerical stability",
            "expected_calibration_error": "count-weighted mean absolute bin gap",
            "foreground_background_balanced_scope": "arithmetic mean of foreground-pixel and background-pixel scope metrics",
            "temperature_scaling_or_calibration_fitting": False,
            "float16_quantization_limitation": True,
        },
        "reliability": {
            "risk": "1-Dice",
            "coverage": "low-uncertainty images retained first",
            "tie_handling": "ascending sample_id for exact equal uncertainty scores",
            "deployment_score_or_operating_threshold_selected": False,
        },
        "runtime": {
            "device": "cpu",
            "model_loaded": False,
            "new_inference_performed": False,
            "gpu_inference_performed": False,
            "source_probability_maps_reused": True,
            "original_mri_gallery_status": original_mri_status,
        },
        "source_phase12_artifact_fingerprint_count": len(source_inventory_before),
        "gallery": {"max_samples_per_gallery": GALLERY_SIZE, "selection_is_retrospective_only": True, "entries": [dict(entry) for entry in galleries]},
        "retraining_performed": False,
        "threshold_optimization_performed": False,
        "test_based_model_selection_performed": False,
        "calibration_fitting_performed": False,
        "source_artifacts_modified": False,
    }


def run_analysis(
    args: argparse.Namespace,
    *,
    expected_sample_count: int | None = EXPECTED_TEST_SAMPLE_COUNT,
    expected_resolution: tuple[int, int] = (COMMON_RESOLUTION, COMMON_RESOLUTION),
) -> Path:
    """Create a new Phase 13 bundle; never replace an existing output."""
    output = _safe_output_path(args.output_dir, existing=False)
    output_absent_before_run = not output.exists()
    if args.calibration_bins < 1:
        raise SegmentationUncertaintyError("--calibration-bins must be positive.")
    if args.boundary_band_width_pixels < 1:
        raise SegmentationUncertaintyError("--boundary-band-width-pixels must be positive.")
    if not 0.0 < args.high_entropy_percentile < 100.0:
        raise SegmentationUncertaintyError("--high-entropy-percentile must be between 0 and 100.")
    bundle = load_phase12_bundle(args.phase12_output_dir, expected_sample_count=expected_sample_count, expected_resolution=expected_resolution)
    result = analyze_prediction_artifact(bundle, calibration_bins=args.calibration_bins, boundary_band_width_pixels=args.boundary_band_width_pixels, high_entropy_percentile=args.high_entropy_percentile)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".uncertainty_analysis_v1_", dir=output.parent))
    try:
        figures_dir = staging / "figures"
        galleries_dir = staging / "galleries"
        figure_paths = make_figures(result, figures_dir)
        selections, _ = _select_gallery_cases(result.per_image_rows)
        selected_ids = [str(row["sample_id"]) for rows in selections.values() for row in rows]
        manifest_dir = Path(args.manifest_dir) if args.manifest_dir else None
        pairs_dir = Path(args.pairs_dir) if args.pairs_dir else None
        original_images, original_status = _load_original_images(bundle, sorted(set(selected_ids)), manifest_dir=manifest_dir, pairs_dir=pairs_dir, skip=bool(args.skip_original_mri))
        gallery_entries, gallery_manifest_rows = build_galleries(bundle, result, galleries_dir, original_images=original_images, boundary_band_width_pixels=args.boundary_band_width_pixels)
        source_inventory_after = _fingerprint_inventory(bundle.root)
        integrity = _build_integrity_checks(bundle, result, output_absent_before_run=output_absent_before_run and not output.exists(), source_inventory_after=source_inventory_after)
        if expected_sample_count != EXPECTED_TEST_SAMPLE_COUNT:
            # Synthetic/offline callers may lower the sample count, but real CLI
            # execution remains locked to the Phase 12 count of 232.
            integrity["overall_pass"] = bool(integrity["overall_pass"] or (expected_sample_count is not None and expected_sample_count == len(bundle.prediction.sample_ids)))
            integrity["synthetic_test_scope"] = True
        if not integrity["overall_pass"]:
            raise SegmentationUncertaintyError("Phase 13 integrity checks failed; no output bundle was published.", details=integrity)
        config = _build_config(args, bundle, result, gallery_entries, source_inventory_before=bundle.source_inventory_before, original_mri_status=original_status)
        summary: JsonDict = {
            "schema_version": "1.0",
            "phase": PHASE,
            "report_version": REPORT_VERSION,
            "status": "completed_uncertainty_analysis",
            "generated_at_utc": utc_now(),
            "source_phase12_bundle": _relative(bundle.root),
            "source_phase12_overall_metrics": bundle.summary.get("overall_metrics", {}),
            "selected_model_id": SELECTED_MODEL_ID,
            "selected_threshold": LOCKED_THRESHOLD,
            "test_sample_count": len(bundle.prediction.sample_ids),
            "test_sample_ids_sha256": _path_hash(bundle.prediction.sample_ids),
            "overall_uncertainty": result.overall_uncertainty,
            "pixel_uncertainty": result.pixel_summary,
            "classwise_uncertainty": result.classwise_rows,
            "sizewise_uncertainty": result.sizewise_rows,
            "class_size_uncertainty": result.class_size_rows,
            "calibration_bin_count": args.calibration_bins,
            "calibration_metrics": result.calibration.metrics,
            "uncertainty_performance_correlations": result.correlations,
            "risk_coverage": result.risk_coverage_summary,
            "pixel_error_detection": {"auroc": result.error_details.get("auroc"), "auprc": result.error_details.get("auprc"), "error_prevalence": result.error_details["total_errors"] / result.error_details["total_pixels"] if result.error_details["total_pixels"] else None, "error_entropy_distribution": result.error_details["error_distribution"], "correct_entropy_distribution": result.error_details["correct_distribution"]},
            "figures": figure_paths,
            "galleries": gallery_entries,
            "gallery_manifest_rows": gallery_manifest_rows,
            "evaluation_integrity_checks": integrity,
            "integrity_checks_pass": bool(integrity["overall_pass"]),
            "artifacts": [
                "uncertainty_config.json", "uncertainty_summary.json", "per_image_uncertainty.csv", "classwise_uncertainty.csv", "sizewise_uncertainty.csv", "class_size_uncertainty.csv", "calibration_metrics.csv", "calibration_bins.csv", "uncertainty_performance_correlations.csv", "risk_coverage.csv", "error_detection_metrics.csv", "gallery_manifest.csv", "evaluation_integrity_checks.json", "uncertainty_report.html", "figures/", "galleries/", "web_assets/",
            ],
            "known_limitations": [
                "Normalized binary entropy is a deterministic predictive-ambiguity proxy and is not identified as epistemic, aleatoric, or Bayesian uncertainty.",
                "Whole-image entropy can be dominated by background pixels; foreground, boundary, and background scopes are reported separately when defined.",
                "Probability maps were stored as float16 in Phase 12, so quantization can affect probability-level calibration and threshold-adjacent comparisons.",
                "Calibration is descriptive only. No temperature scaling, calibration fitting, or probability correction was performed on Test data.",
                "Risk-coverage, correlations, and gallery selection are retrospective analyses and do not define an operating threshold or deployment score.",
                "Pixel-level error metrics pool pixels and do not prove pixel independence or patient-level generalization.",
                "Ground-truth boundary localization uses retrospective labels and is unavailable during user inference.",
                "Patient identifiers and physical spacing metadata were unavailable; image-level reliability and pixel distances are therefore used.",
                "Original MRI gallery panels are optional. When available they use the Phase 12 grayscale, EXIF, bilinear 256x256 preprocessing without new inference.",
            ],
        }
        _write_json_atomic(staging / "uncertainty_config.json", config)
        _write_json_atomic(staging / "uncertainty_summary.json", summary)
        _write_csv_atomic(staging / "per_image_uncertainty.csv", PER_IMAGE_FIELDS, result.per_image_rows)
        _write_csv_atomic(staging / "classwise_uncertainty.csv", ("class_label", "class_name", *GROUP_UNCERTAINTY_FIELDS), result.classwise_rows)
        _write_csv_atomic(staging / "sizewise_uncertainty.csv", ("size_bin", "size_name", *GROUP_UNCERTAINTY_FIELDS), result.sizewise_rows)
        _write_csv_atomic(staging / "class_size_uncertainty.csv", ("class_label", "class_name", "size_bin", "size_name", *GROUP_UNCERTAINTY_FIELDS), result.class_size_rows)
        _write_csv_atomic(staging / "calibration_metrics.csv", CALIBRATION_METRIC_FIELDS, result.calibration.metrics)
        _write_csv_atomic(staging / "calibration_bins.csv", CALIBRATION_BIN_FIELDS, result.calibration.bins)
        _write_csv_atomic(staging / "uncertainty_performance_correlations.csv", CORRELATION_FIELDS, result.correlations)
        _write_csv_atomic(staging / "risk_coverage.csv", RISK_COVERAGE_FIELDS, result.risk_coverage_rows)
        _write_csv_atomic(staging / "error_detection_metrics.csv", ERROR_DETECTION_FIELDS, result.error_detection_rows)
        _write_csv_atomic(staging / "gallery_manifest.csv", GALLERY_MANIFEST_FIELDS, gallery_manifest_rows)
        _write_json_atomic(staging / "evaluation_integrity_checks.json", integrity)
        _write_web_assets(staging, result, summary)
        _write_text_atomic(staging / "uncertainty_report.html", render_report(summary, staging))
        expected_top_level = {
            "uncertainty_config.json", "uncertainty_summary.json", "per_image_uncertainty.csv", "classwise_uncertainty.csv", "sizewise_uncertainty.csv", "class_size_uncertainty.csv", "calibration_metrics.csv", "calibration_bins.csv", "uncertainty_performance_correlations.csv", "risk_coverage.csv", "error_detection_metrics.csv", "gallery_manifest.csv", "evaluation_integrity_checks.json", "uncertainty_report.html", "figures", "galleries", "web_assets",
        }
        actual_top_level = {item.name for item in staging.iterdir()}
        if actual_top_level != expected_top_level:
            raise SegmentationUncertaintyError(f"Unexpected Phase 13 output set: expected={sorted(expected_top_level)}, found={sorted(actual_top_level)}")
        if output.exists():
            raise SegmentationUncertaintyError(f"Phase 13 output appeared during execution; refusing to overwrite: {output}")
        staging.replace(output)
        staging = Path()
    finally:
        if staging != Path():
            shutil.rmtree(staging, ignore_errors=True)
    return output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze the fixed Phase 12 S06 segmentation Test prediction artifact without inference or calibration fitting.")
    parser.add_argument("--phase12-output-dir", type=Path, default=DEFAULT_PHASE12_OUTPUT_DIR, help="Completed Phase 12 final_test_evaluation_v1 bundle.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="New uncertainty_analysis_v1 output directory.")
    parser.add_argument("--manifest-dir", type=Path, default=None, help="Optional approved final_manifest_v1 directory for original MRI gallery panels.")
    parser.add_argument("--pairs-dir", type=Path, default=None, help="Optional processed segmentation pairs directory for original MRI gallery panels.")
    parser.add_argument("--calibration-bins", type=int, default=DEFAULT_CALIBRATION_BINS, help="Fixed equal-width calibration bin count; no calibration fitting is performed.")
    parser.add_argument("--boundary-band-width-pixels", type=int, default=DEFAULT_BOUNDARY_BAND_WIDTH_PIXELS, help="Positive pixel width for the predicted boundary band.")
    parser.add_argument("--high-entropy-percentile", type=float, default=DEFAULT_HIGH_ENTROPY_PERCENTILE, help="Image-level high-uncertainty percentile.")
    parser.add_argument("--skip-original-mri", action="store_true", help="Do not read approved MRI pairs for optional gallery panels.")
    parser.add_argument("--report-only", action="store_true", help="Regenerate only uncertainty_report.html from an existing Phase 13 bundle.")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args(argv)
    if args.calibration_bins < 1:
        parser.error("--calibration-bins must be positive.")
    if args.boundary_band_width_pixels < 1:
        parser.error("--boundary-band-width-pixels must be positive.")
    if not 0.0 < args.high_entropy_percentile < 100.0:
        parser.error("--high-entropy-percentile must be between 0 and 100.")
    return args


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        if args.report_only:
            report = regenerate_report(args.output_dir)
            LOGGER.info("Phase 13 HTML report regenerated without analysis or inference: %s", report)
            return 0
        output = run_analysis(args)
    except (SegmentationUncertaintyError, OSError, ValueError, RuntimeError, csv.Error, json.JSONDecodeError) as exception:
        if isinstance(exception, SegmentationUncertaintyError) and exception.details:
            LOGGER.error("Phase 13 details: %s", json.dumps(_json_safe(exception.details), ensure_ascii=False, indent=2))
        LOGGER.error("Phase 13 Segmentation Uncertainty Analysis did not complete: %s", exception)
        return 2
    LOGGER.info("Phase 13 Segmentation Uncertainty Analysis created: %s", output)
    LOGGER.info("Stored Phase 12 probabilities and masks were reused on CPU; no new inference or calibration fitting was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
