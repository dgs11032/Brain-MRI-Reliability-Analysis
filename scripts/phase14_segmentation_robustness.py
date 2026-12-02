"""Phase 14: synthetic segmentation robustness analysis for NeuroScope-AI.

This module consumes the immutable Phase 12 S06 Test prediction artifact and
Phase 13 uncertainty artifact.  It runs the fixed S06 checkpoint only on
single-corruption image-quality conditions, while reusing the clean Phase 12
prediction as the paired baseline.  The implementation is deliberately
separate from Phases 11--13 and publishes a new, no-overwrite bundle.

The corruption protocol is a synthetic image-quality stress test.  It is not a
physical MRI acquisition simulator and it does not claim Bayesian, epistemic,
or aleatoric uncertainty from the deterministic entropy proxy.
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
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from torch import Tensor, nn
from torch.utils.data import Dataset

import generate_segmentation_eda as segmentation_eda
import phase12_final_segmentation_test as phase12_module
import phase13_segmentation_uncertainty as phase13_module
import segmentation_corruptions as corruption_module

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
SEGMENTATION_DIR = REPORTS_DIR / "segmentation"
DEFAULT_PHASE12_OUTPUT_DIR = SEGMENTATION_DIR / "final_test_evaluation" / "final_test_evaluation_v1"
DEFAULT_PHASE13_OUTPUT_DIR = SEGMENTATION_DIR / "uncertainty_analysis" / "uncertainty_analysis_v1"
DEFAULT_FINAL_MODEL_CONFIG = SEGMENTATION_DIR / "final_selection" / "final_selection_v1" / "final_model_config.json"
DEFAULT_MANIFEST_DIR = SEGMENTATION_DIR / "final_manifest_v1"
DEFAULT_PAIRS_DIR = PROJECT_ROOT / "data" / "processed" / "segmentation" / "pairs"
DEFAULT_OUTPUT_DIR = SEGMENTATION_DIR / "robustness_analysis" / "robustness_analysis_v1"

PHASE = "Phase 14"
REPORT_VERSION = "segmentation-robustness-analysis-v1"
PHASE12_REPORT_VERSION = "segmentation-final-test-evaluation-v1"
PHASE13_REPORT_VERSION = "segmentation-uncertainty-analysis-v1"
SELECTED_MODEL_ID = "S06"
LOCKED_THRESHOLD = 0.50
COMMON_RESOLUTION = 256
BOUNDARY_TOLERANCE_PIXELS = 1.0
BOUNDARY_FAILURE_F1_THRESHOLD = 0.50
BOUNDARY_FAILURE_HD95_PIXELS = 10.0
BOUNDARY_FAILURE_ASSD_PIXELS = 3.0
BOUNDARY_BAND_WIDTH_PIXELS = 1
HIGH_ENTROPY_PERCENTILE = 95.0
FIGURE_DPI = 180
MAX_GALLERY_CASES = 4
CLASS_NAMES = tuple(segmentation_eda.CLASS_NAMES)
CLASS_DISPLAY_NAMES = {
    "glioma_tumor": "Glioma",
    "meningioma_tumor": "Meningioma",
    "pituitary_tumor": "Pituitary",
}
SIZE_BINS = ("small", "medium", "large")
SIZE_DISPLAY_NAMES = {name: name.title() for name in SIZE_BINS}
CORRUPTION_ORDER = tuple(corruption_module.CORRUPTION_ORDER)
SEVERITY_LEVELS = tuple(corruption_module.SEVERITY_LEVELS)

LOGGER = logging.getLogger("neuroscope.phase14_segmentation_robustness")
JsonDict = dict[str, Any]


class SegmentationRobustnessError(RuntimeError):
    """Raised when Phase 14 cannot prove a safe, reproducible analysis."""

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = dict(details or {})


@dataclass(frozen=True)
class Phase13Bundle:
    root: Path
    config: JsonDict
    summary: JsonDict
    integrity: JsonDict
    per_image_rows: tuple[JsonDict, ...]
    source_inventory_before: Mapping[str, JsonDict]


@dataclass(frozen=True)
class CleanSample:
    sample_id: str
    class_label: str
    size_bin: str
    target: np.ndarray
    probability: np.ndarray
    prediction: np.ndarray
    image: np.ndarray | None
    clean_metrics: Mapping[str, Any]
    clean_uncertainty: Mapping[str, Any]


@dataclass(frozen=True)
class RobustnessResult:
    per_image_rows: tuple[JsonDict, ...]
    condition_rows: tuple[JsonDict, ...]
    classwise_rows: tuple[JsonDict, ...]
    sizewise_rows: tuple[JsonDict, ...]
    class_corruption_rows: tuple[JsonDict, ...]
    size_corruption_rows: tuple[JsonDict, ...]
    stability_rows: tuple[JsonDict, ...]
    uncertainty_rows: tuple[JsonDict, ...]
    failure_rows: tuple[JsonDict, ...]
    summary: JsonDict


class CorruptedTestDataset(Dataset[tuple[Tensor, Tensor, str, str, float]]):
    """In-memory Test-only dataset for one corruption condition.

    Images have already passed the Phase 12 grayscale/256x256 preprocessing;
    this dataset only exposes a corrupted image and the unchanged target to
    the Phase 12 inference loop.
    """

    def __init__(
        self,
        samples: Sequence[Any],
        images: np.ndarray,
        targets: np.ndarray,
    ) -> None:
        ordered = tuple(samples)
        if any(getattr(sample, "split", "Test") != "Test" for sample in ordered):
            raise SegmentationRobustnessError("CorruptedTestDataset accepts Test samples only.")
        if tuple(sample.sample_id for sample in ordered) != tuple(sorted(sample.sample_id for sample in ordered)):
            raise SegmentationRobustnessError("CorruptedTestDataset IDs must be sorted.")
        image_array = np.asarray(images, dtype=np.float32)
        target_array = np.asarray(targets, dtype=bool)
        expected = (len(ordered), COMMON_RESOLUTION, COMMON_RESOLUTION)
        if image_array.shape != expected or target_array.shape != expected:
            raise SegmentationRobustnessError(
                f"Corrupted dataset arrays must have shape {expected}; found {image_array.shape} and {target_array.shape}."
            )
        if not np.isfinite(image_array).all() or np.any(image_array < 0.0) or np.any(image_array > 1.0):
            raise SegmentationRobustnessError("Corrupted dataset images must be finite and in [0,1].")
        self.samples = ordered
        self.images = image_array
        self.targets = target_array
        self.augment = False

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, str, str, float]:
        sample = self.samples[index]
        image = torch.from_numpy(np.ascontiguousarray(self.images[index], dtype=np.float32)).unsqueeze(0)
        target = torch.from_numpy(np.ascontiguousarray(self.targets[index], dtype=np.float32)).unsqueeze(0)
        return image, target, sample.sample_id, sample.class_label, float(sample.foreground_fraction)


# ---------------------------------------------------------------------------
# Generic validation, fingerprinting, and serialization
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
        raise SegmentationRobustnessError("Non-finite value cannot be serialized to JSON.")
    return value


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SegmentationRobustnessError(f"{label} must be a JSON object.")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise SegmentationRobustnessError(f"{label} must be text.")
    normalized = value.strip()
    if not normalized or "\x00" in normalized or "\n" in normalized or "\r" in normalized:
        raise SegmentationRobustnessError(f"{label} must be nonblank single-line text.")
    return normalized


def _finite(value: Any, label: str, *, allow_none: bool = False) -> float | None:
    if value in (None, "") and allow_none:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exception:
        raise SegmentationRobustnessError(f"{label} must be numeric.") from exception
    if not math.isfinite(parsed):
        raise SegmentationRobustnessError(f"{label} must be finite.")
    return parsed


def _path_hash(values: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _resolve_existing(path: Path, label: str, *, directory: bool) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    if candidate.is_symlink():
        raise SegmentationRobustnessError(f"{label} must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    if directory and (not resolved.is_dir() or resolved.is_symlink()):
        raise SegmentationRobustnessError(f"{label} must be a regular directory: {candidate}")
    if not directory and (not resolved.is_file() or resolved.is_symlink()):
        raise SegmentationRobustnessError(f"{label} must be a regular file: {candidate}")
    return resolved


def _read_json(path: Path, label: str) -> JsonDict:
    candidate = _resolve_existing(path, label, directory=False)
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exception:
        raise SegmentationRobustnessError(f"Could not read {label}: {exception}") from exception
    return dict(_mapping(payload, label))


def _read_csv(path: Path, label: str) -> tuple[list[JsonDict], tuple[str, ...]]:
    candidate = _resolve_existing(path, label, directory=False)
    try:
        with candidate.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            fields = tuple(reader.fieldnames or ())
            if not fields:
                raise SegmentationRobustnessError(f"{label} has no header.")
            rows: list[JsonDict] = []
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise SegmentationRobustnessError(f"{label} row {row_number} has extra fields.")
                rows.append({str(key): value for key, value in row.items() if key is not None})
    except (OSError, csv.Error) as exception:
        raise SegmentationRobustnessError(f"Could not read {label}: {exception}") from exception
    return rows, fields


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path: Path, label: str) -> JsonDict:
    candidate = _resolve_existing(path, label, directory=False)
    return {"path": _relative(candidate), "sha256": _sha256_file(candidate), "size_bytes": int(candidate.stat().st_size)}


def _fingerprint_inventory(root: Path, label: str) -> Mapping[str, JsonDict]:
    directory = _resolve_existing(root, label, directory=True)
    inventory: dict[str, JsonDict] = {}
    for path in sorted(directory.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink():
            raise SegmentationRobustnessError(f"{label} contains an unsafe symlink: {path}")
        if path.is_file():
            relative = path.relative_to(directory).as_posix()
            inventory[relative] = _fingerprint(path, f"{label} artifact {relative}")
    if not inventory:
        raise SegmentationRobustnessError(f"{label} contains no regular files.")
    return dict(inventory)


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
        raise SegmentationRobustnessError(f"Phase 14 output must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    expected_parent = (SEGMENTATION_DIR / "robustness_analysis").resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
        inside_project = True
    except ValueError:
        inside_project = False
    if inside_project and resolved.parent != expected_parent:
        raise SegmentationRobustnessError(
            "Phase 14 output must be reports/segmentation/robustness_analysis/<new-directory>."
        )
    if existing:
        if not resolved.is_dir() or resolved.is_symlink():
            raise SegmentationRobustnessError(f"Existing Phase 14 output is not a regular directory: {resolved}")
    elif resolved.exists():
        raise SegmentationRobustnessError(f"Refusing to overwrite existing output: {resolved}")
    return resolved


def _bundle_non_report_inventory(root: Path) -> Mapping[str, JsonDict]:
    inventory: dict[str, JsonDict] = {}
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink():
            raise SegmentationRobustnessError(f"Phase 14 bundle contains an unsafe symlink: {path}")
        if path.is_file() and path.name != "robustness_report.html":
            inventory[path.relative_to(root).as_posix()] = _fingerprint(path, f"Phase 14 bundle artifact {path}")
    return dict(inventory)


# ---------------------------------------------------------------------------
# Phase 13 validation and clean baseline reuse
# ---------------------------------------------------------------------------


def load_phase13_bundle(phase13_output_dir: Path, phase12_bundle: Any) -> Phase13Bundle:
    """Validate the completed Phase 13 artifact without performing inference."""
    root = _resolve_existing(phase13_output_dir, "Phase 13 uncertainty output", directory=True)
    source_inventory_before = _fingerprint_inventory(root, "Phase 13 uncertainty output")
    config = _read_json(root / "uncertainty_config.json", "Phase 13 uncertainty_config.json")
    summary = _read_json(root / "uncertainty_summary.json", "Phase 13 uncertainty_summary.json")
    integrity = _read_json(root / "evaluation_integrity_checks.json", "Phase 13 evaluation_integrity_checks.json")
    if config.get("phase") != "Phase 13" or config.get("report_version") != PHASE13_REPORT_VERSION:
        raise SegmentationRobustnessError("Input is not a Phase 13 uncertainty-analysis bundle.")
    if summary.get("phase") != "Phase 13" or summary.get("report_version") != PHASE13_REPORT_VERSION:
        raise SegmentationRobustnessError("Phase 13 summary has an incompatible schema.")
    if summary.get("status") != "completed_uncertainty_analysis" or summary.get("integrity_checks_pass") is not True:
        raise SegmentationRobustnessError("Phase 13 is not a completed passing uncertainty analysis.")
    if integrity.get("overall_pass") is not True:
        raise SegmentationRobustnessError("Phase 13 integrity checks did not pass.")
    if summary.get("selected_model_id") != SELECTED_MODEL_ID or abs(float(summary.get("selected_threshold", math.nan)) - LOCKED_THRESHOLD) > 1e-12:
        raise SegmentationRobustnessError("Phase 13 does not certify locked S06 threshold 0.50.")
    if config.get("selected_model_id") != SELECTED_MODEL_ID or abs(float(config.get("selected_threshold", math.nan)) - LOCKED_THRESHOLD) > 1e-12:
        raise SegmentationRobustnessError("Phase 13 configuration does not certify locked S06 threshold 0.50.")
    phase12_ids = tuple(str(value) for value in phase12_bundle.prediction.sample_ids)
    if not phase12_ids or len(set(phase12_ids)) != len(phase12_ids):
        raise SegmentationRobustnessError("Phase 12 Test IDs are empty or duplicated.")

    expected_hash = _path_hash(phase12_ids)

    for label, payload in (
        ("uncertainty_config", config),
        ("uncertainty_summary", summary),
        ("evaluation_integrity_checks", integrity),
    ):
        if payload.get("test_sample_count") != len(phase12_ids):
            raise SegmentationRobustnessError(f"Phase 13 {label} sample count mismatch.")

        if payload.get("test_sample_ids_sha256") != expected_hash:
            raise SegmentationRobustnessError(f"Phase 13 {label} Test ID hash mismatch.")

        if "test_sample_ids" in payload:
            recorded_ids = tuple(str(value) for value in payload["test_sample_ids"])
            if recorded_ids != phase12_ids:
                raise SegmentationRobustnessError(f"Phase 13 {label} Test ID order mismatch.")

    if integrity.get("test_sample_ids_unique") is not True:
        raise SegmentationRobustnessError("Phase 13 Test ID uniqueness was not verified.")

    if integrity.get("prediction_artifact_per_image_sample_id_alignment") is not True:
        raise SegmentationRobustnessError("Phase 13 Test ID alignment was not verified.")

    if config.get("source_phase12_report_version") not in (None, PHASE12_REPORT_VERSION):
        raise SegmentationRobustnessError("Phase 13 source report version is not Phase 12.")
    scope = integrity.get("analysis_scope")
    if isinstance(scope, Mapping):
        for field in ("new_inference_performed", "retraining_performed", "threshold_optimization_performed", "calibration_fitting_performed"):
            if scope.get(field) is True:
                raise SegmentationRobustnessError(f"Phase 13 scope unexpectedly reports {field}=true.")
    rows, fields = _read_csv(root / "per_image_uncertainty.csv", "Phase 13 per_image_uncertainty.csv")
    required = {"sample_id", "class_label", "size_bin"}
    if not required.issubset(fields):
        raise SegmentationRobustnessError(f"Phase 13 per_image_uncertainty.csv is missing {sorted(required - set(fields))}.")
    if tuple(str(row.get("sample_id", "")) for row in rows) != phase12_ids:
        raise SegmentationRobustnessError("Phase 13 per-image uncertainty rows are not in Phase 12 Test ID order.")
    for row in rows:
        if str(row.get("class_label", "")) not in CLASS_NAMES or str(row.get("size_bin", "")).lower() not in SIZE_BINS:
            raise SegmentationRobustnessError("Phase 13 per-image uncertainty contains an unknown class or size bin.")
    return Phase13Bundle(
        root=root,
        config=config,
        summary=summary,
        integrity=integrity,
        per_image_rows=tuple(dict(row) for row in rows),
        source_inventory_before=source_inventory_before,
    )


def validate_phase12_clean_baseline_artifacts(phase12_bundle: Any) -> None:
    """Validate all Phase 12 clean-baseline files named by the Phase 14 protocol."""
    root = _resolve_existing(phase12_bundle.root, "Phase 12 final Test output", directory=True)
    required_files = (
        "predictions/test_predictions.npz", "predictions/prediction_metadata.json", "per_image_metrics.csv",
        "overall_metrics.csv", "classwise_metrics.csv", "sizewise_metrics.csv",
    )
    missing = [name for name in required_files if name not in phase12_bundle.source_inventory_before]
    if missing:
        raise SegmentationRobustnessError(f"Phase 12 clean baseline is missing required artifacts: {missing}")
    overall_rows, overall_fields = _read_csv(root / "overall_metrics.csv", "Phase 12 overall_metrics.csv")
    class_rows, class_fields = _read_csv(root / "classwise_metrics.csv", "Phase 12 classwise_metrics.csv")
    size_rows, size_fields = _read_csv(root / "sizewise_metrics.csv", "Phase 12 sizewise_metrics.csv")
    if not overall_rows or not {"sample_count", "mean_dice", "mean_iou"}.issubset(overall_fields):
        raise SegmentationRobustnessError("Phase 12 overall_metrics.csv has an incompatible schema.")
    if not {"class_label", "sample_count", "mean_dice", "mean_iou"}.issubset(class_fields):
        raise SegmentationRobustnessError("Phase 12 classwise_metrics.csv has an incompatible schema.")
    if not size_rows or not {"size_bin", "sample_count", "mean_dice", "mean_iou"}.issubset(size_fields):
        raise SegmentationRobustnessError("Phase 12 sizewise_metrics.csv has an incompatible schema.")
    if {str(row.get("class_label", "")) for row in class_rows} != set(CLASS_NAMES):
        raise SegmentationRobustnessError("Phase 12 classwise clean baseline does not cover all approved classes.")
    if not {str(row.get("size_bin", "")).lower() for row in size_rows}.issubset(set(SIZE_BINS)):
        raise SegmentationRobustnessError("Phase 12 sizewise clean baseline has an unknown size bin.")


def _as_probability(value: Any, label: str, expected_shape: tuple[int, int] | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise SegmentationRobustnessError(f"{label} must be a two-dimensional probability map.")
    if expected_shape is not None and tuple(array.shape) != tuple(expected_shape):
        raise SegmentationRobustnessError(f"{label} must have shape {expected_shape}; found {array.shape}.")
    if not np.isfinite(array).all() or np.any(array < 0.0) or np.any(array > 1.0):
        raise SegmentationRobustnessError(f"{label} must contain finite values in [0,1].")
    return array.astype(np.float32, copy=False)


def _as_mask(value: Any, label: str, expected_shape: tuple[int, int] | None = None) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise SegmentationRobustnessError(f"{label} must be a two-dimensional mask.")
    if expected_shape is not None and tuple(array.shape) != tuple(expected_shape):
        raise SegmentationRobustnessError(f"{label} must have shape {expected_shape}; found {array.shape}.")
    if array.dtype == bool:
        return array.astype(bool, copy=False)
    numeric = array.astype(np.float32, copy=False)
    if not np.isfinite(numeric).all() or np.any((numeric != 0.0) & (numeric != 1.0)):
        raise SegmentationRobustnessError(f"{label} must be binary.")
    return numeric.astype(bool, copy=False)


def _mean_defined(rows: Sequence[Mapping[str, Any]], field: str) -> float | None:
    values: list[float] = []
    for row in rows:
        value = row.get(field)
        if value in (None, ""):
            continue
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed):
            values.append(parsed)
    return float(np.mean(values, dtype=np.float64)) if values else None


def _distribution(values: Sequence[float]) -> JsonDict:
    if not values:
        return {"mean": None, "median": None, "std": None, "q1": None, "q3": None, "min": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "std": float(np.std(array)),
        "q1": float(np.quantile(array, 0.25)),
        "q3": float(np.quantile(array, 0.75)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def _mask_metrics(target: Any, prediction: Any) -> JsonDict:
    truth = _as_mask(target, "ground truth")
    pred = _as_mask(prediction, "prediction", tuple(truth.shape))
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
    negative_truth = tn + fp
    specificity = tn / negative_truth if negative_truth else (1.0 if fp == 0 else 0.0)
    total = int(truth.size)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "pixel_accuracy": float((tp + tn) / total) if total else 0.0,
        "empty_prediction": predicted_count == 0,
        "empty_ground_truth": truth_count == 0,
        "ground_truth_foreground_pixels": truth_count,
        "predicted_foreground_pixels": predicted_count,
        "tp_pixels": tp,
        "fp_pixels": fp,
        "fn_pixels": fn,
        "tn_pixels": tn,
        "ground_truth_area_ratio": truth_count / total if total else None,
        "predicted_area_ratio": predicted_count / total if total else None,
    }


def _boundary_metrics(target: np.ndarray, prediction: np.ndarray) -> JsonDict:
    try:
        value = phase12_module.compute_boundary_metrics(
            target,
            prediction,
            tolerance_pixels=BOUNDARY_TOLERANCE_PIXELS,
        )
    except (phase12_module.FinalTestEvaluationError, ValueError, TypeError) as exception:
        raise SegmentationRobustnessError(f"Boundary metric calculation failed: {exception}") from exception
    result = dict(value)
    result["boundary_failure"] = bool(
        float(result["boundary_f1"]) < BOUNDARY_FAILURE_F1_THRESHOLD
        or (result.get("hd95") is not None and float(result["hd95"]) > BOUNDARY_FAILURE_HD95_PIXELS)
        or (result.get("assd") is not None and float(result["assd"]) > BOUNDARY_FAILURE_ASSD_PIXELS)
    )
    return result


def _relative_drop(clean_value: float, corrupted_value: float) -> tuple[float | None, bool, str]:
    if clean_value == 0.0:
        return None, False, "clean_metric_zero"
    return float((clean_value - corrupted_value) / clean_value), True, ""


def _optional_difference(clean: Any, corrupted: Any) -> float | None:
    if clean in (None, "") or corrupted in (None, ""):
        return None
    try:
        clean_value = float(clean)
        corrupted_value = float(corrupted)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(clean_value) or not math.isfinite(corrupted_value):
        return None
    return float(corrupted_value - clean_value)


def _failure_categories(row: Mapping[str, Any]) -> list[str]:
    categories: list[str] = []
    if float(row["dice_drop"]) >= 0.20:
        categories.append("dice_drop_ge_0.20")
    if row.get("boundary_f1_drop") is not None and float(row["boundary_f1_drop"]) >= 0.20:
        categories.append("boundary_f1_drop_ge_0.20")
    if bool(row.get("corrupted_empty_prediction")) and not bool(row.get("clean_empty_prediction")):
        categories.append("empty_prediction_after_corruption")
    if float(row["changed_pixel_fraction"]) >= 0.20:
        categories.append("prediction_instability_ge_0.20")
    if float(row["entropy_change"]) >= 0.10:
        categories.append("whole_image_entropy_increase_ge_0.10")
    if bool(row.get("corrupted_boundary_failure")):
        categories.append("boundary_failure")
    return categories


def compute_robustness_metrics(
    clean_probability: Any,
    corrupted_probability: Any,
    target: Any,
    *,
    clean_prediction: Any | None = None,
    sample_id: str = "",
    class_label: str = "",
    size_bin: str = "",
    corruption: str = "",
    severity: int = 1,
    severity_value: float | int | None = None,
    boundary_band_width_pixels: int = BOUNDARY_BAND_WIDTH_PIXELS,
    high_entropy_percentile: float = HIGH_ENTROPY_PERCENTILE,
) -> JsonDict:
    """Calculate one paired clean/corrupted robustness record.

    ``clean_prediction`` is accepted separately because the Phase 12 packed
    mask is authoritative when float16 probability quantization near 0.50
    differs from recomputing the threshold.
    """
    clean_p = _as_probability(clean_probability, "clean probability")
    corrupt_p = _as_probability(corrupted_probability, "corrupted probability", tuple(clean_p.shape))
    truth = _as_mask(target, "ground truth", tuple(clean_p.shape))
    clean_pred = (clean_p >= LOCKED_THRESHOLD) if clean_prediction is None else _as_mask(clean_prediction, "clean prediction", tuple(clean_p.shape))
    corrupt_pred = corrupt_p >= LOCKED_THRESHOLD
    clean_metrics = _mask_metrics(truth, clean_pred)
    corrupt_metrics = _mask_metrics(truth, corrupt_pred)
    clean_boundary = _boundary_metrics(truth, clean_pred)
    corrupt_boundary = _boundary_metrics(truth, corrupt_pred)
    try:
        clean_uncertainty = phase13_module.compute_image_uncertainty(
            clean_p,
            clean_pred,
            boundary_band_width_pixels=boundary_band_width_pixels,
            high_entropy_percentile=high_entropy_percentile,
        )
        corrupt_uncertainty = phase13_module.compute_image_uncertainty(
            corrupt_p,
            corrupt_pred,
            boundary_band_width_pixels=boundary_band_width_pixels,
            high_entropy_percentile=high_entropy_percentile,
        )
    except (phase13_module.SegmentationUncertaintyError, ValueError, TypeError) as exception:
        raise SegmentationRobustnessError(f"Uncertainty calculation failed: {exception}") from exception
    dice_drop = float(clean_metrics["dice"] - corrupt_metrics["dice"])
    relative_dice_drop, relative_defined, relative_reason = _relative_drop(float(clean_metrics["dice"]), float(corrupt_metrics["dice"]))
    changed_pixel_fraction = float(np.mean(clean_pred != corrupt_pred))
    area_change = float(corrupt_metrics["predicted_area_ratio"] - clean_metrics["predicted_area_ratio"])
    row: JsonDict = {
        "sample_id": sample_id,
        "class_label": class_label,
        "size_bin": size_bin,
        "corruption": corruption_module.canonical_corruption_name(corruption),
        "severity": int(corruption_module.validate_severity(severity)),
        "severity_value": severity_value,
        "parameter": corruption_module.CORRUPTION_PROTOCOL[corruption_module.canonical_corruption_name(corruption)]["parameter"],
        "parameter_unit": corruption_module.CORRUPTION_PROTOCOL[corruption_module.canonical_corruption_name(corruption)]["unit"],
        "clean_dice": float(clean_metrics["dice"]),
        "corrupted_dice": float(corrupt_metrics["dice"]),
        "dice_drop": dice_drop,
        "relative_dice_drop": relative_dice_drop,
        "relative_dice_drop_defined": relative_defined,
        "relative_dice_drop_undefined_reason": relative_reason,
        "clean_iou": float(clean_metrics["iou"]),
        "corrupted_iou": float(corrupt_metrics["iou"]),
        "iou_drop": float(clean_metrics["iou"] - corrupt_metrics["iou"]),
        "clean_precision": float(clean_metrics["precision"]),
        "corrupted_precision": float(corrupt_metrics["precision"]),
        "clean_recall": float(clean_metrics["recall"]),
        "corrupted_recall": float(corrupt_metrics["recall"]),
        "clean_specificity": float(clean_metrics["specificity"]),
        "corrupted_specificity": float(corrupt_metrics["specificity"]),
        "clean_pixel_accuracy": float(clean_metrics["pixel_accuracy"]),
        "corrupted_pixel_accuracy": float(corrupt_metrics["pixel_accuracy"]),
        "clean_boundary_f1": float(clean_boundary["boundary_f1"]),
        "corrupted_boundary_f1": float(corrupt_boundary["boundary_f1"]),
        "boundary_f1_drop": float(clean_boundary["boundary_f1"] - corrupt_boundary["boundary_f1"]),
        "clean_hd95": clean_boundary.get("hd95"),
        "corrupted_hd95": corrupt_boundary.get("hd95"),
        "clean_assd": clean_boundary.get("assd"),
        "corrupted_assd": corrupt_boundary.get("assd"),
        "clean_boundary_metric_defined": bool(clean_boundary.get("boundary_metric_defined")),
        "corrupted_boundary_metric_defined": bool(corrupt_boundary.get("boundary_metric_defined")),
        "corrupted_boundary_failure": bool(corrupt_boundary.get("boundary_failure")),
        "clean_empty_prediction": bool(clean_metrics["empty_prediction"]),
        "corrupted_empty_prediction": bool(corrupt_metrics["empty_prediction"]),
        "prediction_dice": float(_mask_metrics(clean_pred, corrupt_pred)["dice"]),
        "prediction_mask_iou": float(_mask_metrics(clean_pred, corrupt_pred)["iou"]),
        "changed_pixel_fraction": changed_pixel_fraction,
        "clean_predicted_tumor_area_ratio": float(clean_metrics["predicted_area_ratio"]),
        "corrupted_predicted_tumor_area_ratio": float(corrupt_metrics["predicted_area_ratio"]),
        "predicted_tumor_area_ratio_change": area_change,
        "probability_map_mean_absolute_difference": float(np.mean(np.abs(clean_p - corrupt_p), dtype=np.float64)),
        "clean_whole_image_mean_entropy": float(clean_uncertainty["whole_image_mean_entropy"]),
        "corrupted_whole_image_mean_entropy": float(corrupt_uncertainty["whole_image_mean_entropy"]),
        "entropy_change": float(corrupt_uncertainty["whole_image_mean_entropy"] - clean_uncertainty["whole_image_mean_entropy"]),
        "clean_predicted_foreground_mean_entropy": clean_uncertainty.get("predicted_foreground_mean_entropy"),
        "corrupted_predicted_foreground_mean_entropy": corrupt_uncertainty.get("predicted_foreground_mean_entropy"),
        "predicted_foreground_entropy_change": _optional_difference(clean_uncertainty.get("predicted_foreground_mean_entropy"), corrupt_uncertainty.get("predicted_foreground_mean_entropy")),
        "clean_predicted_boundary_mean_entropy": clean_uncertainty.get("predicted_boundary_mean_entropy"),
        "corrupted_predicted_boundary_mean_entropy": corrupt_uncertainty.get("predicted_boundary_mean_entropy"),
        "predicted_boundary_entropy_change": _optional_difference(clean_uncertainty.get("predicted_boundary_mean_entropy"), corrupt_uncertainty.get("predicted_boundary_mean_entropy")),
        "clean_mean_maximum_class_probability": float(clean_uncertainty["mean_maximum_class_probability"]),
        "corrupted_mean_maximum_class_probability": float(corrupt_uncertainty["mean_maximum_class_probability"]),
        "maximum_class_probability_change": float(corrupt_uncertainty["mean_maximum_class_probability"] - clean_uncertainty["mean_maximum_class_probability"]),
        "clean_error_pixels": int(clean_metrics["fp_pixels"] + clean_metrics["fn_pixels"]),
        "corrupted_error_pixels": int(corrupt_metrics["fp_pixels"] + corrupt_metrics["fn_pixels"]),
        "corrupted_false_positive_pixels": int(corrupt_metrics["fp_pixels"]),
        "corrupted_false_negative_pixels": int(corrupt_metrics["fn_pixels"]),
    }
    row["failure_categories"] = ";".join(_failure_categories(row))
    row["failure_case"] = bool(row["failure_categories"])
    return row


def _phase13_uncertainty_setting(bundle: Phase13Bundle, field: str, default: float | int) -> float | int:
    value: Any = default
    if field == "boundary_band_width_pixels":
        value = bundle.config.get("boundary_uncertainty", {}).get(field, default)
    elif field == "high_entropy_percentile":
        value = bundle.config.get("image_uncertainty", {}).get("high_entropy_percentile", default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return int(parsed) if field == "boundary_band_width_pixels" else parsed


def build_clean_samples(
    phase12_bundle: Any,
    phase13_bundle: Phase13Bundle,
    *,
    clean_images: np.ndarray | None = None,
) -> tuple[CleanSample, ...]:
    """Build paired clean records from stored Phase 12 predictions only."""
    artifact = phase12_bundle.prediction
    count = len(artifact.sample_ids)
    if artifact.probability_maps.shape[0] != count:
        raise SegmentationRobustnessError("Phase 12 probability map count does not match sample IDs.")
    if clean_images is not None:
        image_array = np.asarray(clean_images, dtype=np.float32)
        expected = (count, *artifact.mask_shape)
        if image_array.shape != expected:
            raise SegmentationRobustnessError(f"Preprocessed clean images must have shape {expected}; found {image_array.shape}.")
        if not np.isfinite(image_array).all() or np.any(image_array < 0.0) or np.any(image_array > 1.0):
            raise SegmentationRobustnessError("Preprocessed clean images must be finite and in [0,1].")
    else:
        image_array = None
    phase12_rows = {str(row["sample_id"]): row for row in phase12_bundle.per_image_rows}
    phase13_rows = {str(row["sample_id"]): row for row in phase13_bundle.per_image_rows}
    if tuple(phase12_rows) != tuple(artifact.sample_ids):
        raise SegmentationRobustnessError("Phase 12 per-image rows are not aligned to stored prediction IDs.")
    if tuple(phase13_rows) != tuple(artifact.sample_ids):
        raise SegmentationRobustnessError("Phase 13 per-image rows are not aligned to stored prediction IDs.")
    boundary_width = int(_phase13_uncertainty_setting(phase13_bundle, "boundary_band_width_pixels", BOUNDARY_BAND_WIDTH_PIXELS))
    entropy_percentile = float(_phase13_uncertainty_setting(phase13_bundle, "high_entropy_percentile", HIGH_ENTROPY_PERCENTILE))
    records: list[CleanSample] = []
    for index, sample_id in enumerate(artifact.sample_ids):
        phase12_row = phase12_rows[sample_id]
        phase13_row = phase13_rows[sample_id]
        class_label = str(phase12_row.get("class_label", ""))
        size_bin = str(phase12_row.get("size_bin", "")).lower()
        if class_label not in CLASS_NAMES or size_bin not in SIZE_BINS:
            raise SegmentationRobustnessError(f"Clean sample {sample_id} has an unknown class or size bin.")
        if str(phase13_row.get("class_label", class_label)) != class_label or str(phase13_row.get("size_bin", size_bin)).lower() != size_bin:
            raise SegmentationRobustnessError(f"Phase 12/13 metadata differs for {sample_id}.")
        probability = _as_probability(artifact.probability_maps[index], f"Phase 12 probability {sample_id}", artifact.mask_shape)
        target = _as_mask(artifact.ground_truth_masks[index], f"Phase 12 ground truth {sample_id}", artifact.mask_shape)
        prediction = _as_mask(artifact.prediction_masks[index], f"Phase 12 prediction {sample_id}", artifact.mask_shape)
        metrics = _mask_metrics(target, prediction)
        uncertainty = phase13_module.compute_image_uncertainty(
            probability,
            prediction,
            boundary_band_width_pixels=boundary_width,
            high_entropy_percentile=entropy_percentile,
        )
        # Phase 13 values are a required provenance check, but synthetic fixtures
        # may omit optional numeric columns.  Compare only fields present.
        for field in ("whole_image_mean_entropy", "predicted_foreground_mean_entropy", "predicted_boundary_mean_entropy"):
            expected = phase13_row.get(field)
            observed = uncertainty.get(field)
            if expected not in (None, "") and observed not in (None, ""):
                try:
                    if abs(float(expected) - float(observed)) > 5e-3:
                        raise SegmentationRobustnessError(f"Phase 13 clean entropy differs for {sample_id}: {field}.")
                except ValueError as exception:
                    raise SegmentationRobustnessError(f"Phase 13 clean entropy is not numeric for {sample_id}: {field}.") from exception
        records.append(
            CleanSample(
                sample_id=sample_id,
                class_label=class_label,
                size_bin=size_bin,
                target=target.copy(),
                probability=probability.copy(),
                prediction=prediction.copy(),
                image=None if image_array is None else image_array[index].copy(),
                clean_metrics=metrics,
                clean_uncertainty=uncertainty,
            )
        )
    return tuple(records)


# ---------------------------------------------------------------------------
# Paired aggregation
# ---------------------------------------------------------------------------

PER_IMAGE_FIELDS = (
    "sample_id", "class_label", "size_bin", "corruption", "severity", "severity_value", "parameter", "parameter_unit",
    "clean_dice", "corrupted_dice", "dice_drop", "relative_dice_drop", "relative_dice_drop_defined", "relative_dice_drop_undefined_reason",
    "clean_iou", "corrupted_iou", "iou_drop", "clean_precision", "corrupted_precision", "clean_recall", "corrupted_recall",
    "clean_specificity", "corrupted_specificity", "clean_pixel_accuracy", "corrupted_pixel_accuracy", "clean_boundary_f1", "corrupted_boundary_f1", "boundary_f1_drop",
    "clean_hd95", "corrupted_hd95", "clean_assd", "corrupted_assd", "clean_boundary_metric_defined", "corrupted_boundary_metric_defined", "corrupted_boundary_failure",
    "clean_empty_prediction", "corrupted_empty_prediction", "prediction_dice", "prediction_mask_iou", "changed_pixel_fraction",
    "clean_predicted_tumor_area_ratio", "corrupted_predicted_tumor_area_ratio", "predicted_tumor_area_ratio_change", "probability_map_mean_absolute_difference",
    "clean_whole_image_mean_entropy", "corrupted_whole_image_mean_entropy", "entropy_change", "clean_predicted_foreground_mean_entropy", "corrupted_predicted_foreground_mean_entropy", "predicted_foreground_entropy_change",
    "clean_predicted_boundary_mean_entropy", "corrupted_predicted_boundary_mean_entropy", "predicted_boundary_entropy_change", "clean_mean_maximum_class_probability", "corrupted_mean_maximum_class_probability", "maximum_class_probability_change",
    "clean_error_pixels", "corrupted_error_pixels", "corrupted_false_positive_pixels", "corrupted_false_negative_pixels", "failure_categories", "failure_case",
)

GROUP_BASE_FIELDS = (
    "sample_count", "mean_clean_dice", "mean_corrupted_dice", "mean_dice_drop", "mean_relative_dice_drop", "relative_dice_drop_defined_rate",
    "mean_clean_iou", "mean_corrupted_iou", "mean_iou_drop", "mean_clean_precision", "mean_corrupted_precision", "mean_clean_recall", "mean_corrupted_recall",
    "mean_clean_specificity", "mean_corrupted_specificity", "mean_clean_pixel_accuracy", "mean_corrupted_pixel_accuracy", "mean_clean_boundary_f1", "mean_corrupted_boundary_f1", "mean_boundary_f1_drop",
    "mean_clean_hd95", "mean_corrupted_hd95", "mean_clean_assd", "mean_corrupted_assd", "corrupted_boundary_metric_defined_rate", "corrupted_boundary_failure_rate",
    "clean_empty_prediction_rate", "corrupted_empty_prediction_rate", "empty_prediction_rate_change", "mean_prediction_dice", "mean_prediction_mask_iou", "mean_changed_pixel_fraction",
    "mean_predicted_tumor_area_ratio_change", "mean_probability_map_mean_absolute_difference", "mean_entropy_change", "mean_predicted_foreground_entropy_change", "mean_predicted_boundary_entropy_change", "mean_maximum_class_probability_change",
    "mean_corrupted_error_pixels", "mean_corrupted_false_positive_pixels", "mean_corrupted_false_negative_pixels", "failure_case_rate",
)

CONDITION_FIELDS = ("corruption", "severity", "severity_value", "parameter", "parameter_unit", *GROUP_BASE_FIELDS, "dice_retention")
CLASSWISE_FIELDS = ("class_label", "class_name", "corruption", "severity", "severity_value", *GROUP_BASE_FIELDS, "dice_retention")
SIZEWISE_FIELDS = ("size_bin", "size_name", "corruption", "severity", "severity_value", *GROUP_BASE_FIELDS, "dice_retention")
CLASS_CORRUPTION_FIELDS = ("class_label", "class_name", "corruption", "severity_scope", "severity_count", *GROUP_BASE_FIELDS, "dice_retention")
SIZE_CORRUPTION_FIELDS = ("size_bin", "size_name", "corruption", "severity_scope", "severity_count", *GROUP_BASE_FIELDS, "dice_retention")
STABILITY_FIELDS = ("corruption", "severity", "severity_value", "sample_count", "mean_prediction_dice", "mean_prediction_mask_iou", "mean_changed_pixel_fraction", "mean_predicted_tumor_area_ratio_change", "mean_probability_map_mean_absolute_difference", "clean_empty_prediction_rate", "corrupted_empty_prediction_rate", "empty_prediction_rate_change")
UNCERTAINTY_FIELDS = ("corruption", "severity", "severity_value", "sample_count", "mean_entropy_change", "mean_predicted_foreground_entropy_change", "mean_predicted_boundary_entropy_change", "mean_maximum_class_probability_change", "mean_dice_drop", "spearman_rho", "spearman_p_value", "correlation_sample_count", "correlation_defined", "correlation_undefined_reason")
FAILURE_FIELDS = ("sample_id", "class_label", "size_bin", "corruption", "severity", "severity_value", "dice_drop", "relative_dice_drop", "corrupted_dice", "corrupted_boundary_f1", "corrupted_empty_prediction", "changed_pixel_fraction", "entropy_change", "failure_categories", "selection_note")
GALLERY_MANIFEST_FIELDS = ("gallery_id", "title", "corruption", "sample_id", "severity", "selection_reason", "figure_path", "maps_path", "images_available", "inference_performed", "empty_reason")


def _numeric_values(rows: Sequence[Mapping[str, Any]], field: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(field)
        if value in (None, ""):
            continue
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed):
            values.append(parsed)
    return values


def _aggregate_rows(rows: Sequence[Mapping[str, Any]], *, group_fields: Sequence[str]) -> JsonDict:
    if not rows:
        return {field: None for field in GROUP_BASE_FIELDS}
    result: JsonDict = {field: rows[0].get(field) for field in group_fields}
    result["sample_count"] = len(rows)
    for source, destination in (
        ("clean_dice", "mean_clean_dice"), ("corrupted_dice", "mean_corrupted_dice"), ("dice_drop", "mean_dice_drop"),
        ("relative_dice_drop", "mean_relative_dice_drop"), ("clean_iou", "mean_clean_iou"), ("corrupted_iou", "mean_corrupted_iou"), ("iou_drop", "mean_iou_drop"),
        ("clean_precision", "mean_clean_precision"), ("corrupted_precision", "mean_corrupted_precision"), ("clean_recall", "mean_clean_recall"), ("corrupted_recall", "mean_corrupted_recall"),
        ("clean_specificity", "mean_clean_specificity"), ("corrupted_specificity", "mean_corrupted_specificity"), ("clean_pixel_accuracy", "mean_clean_pixel_accuracy"), ("corrupted_pixel_accuracy", "mean_corrupted_pixel_accuracy"),
        ("clean_boundary_f1", "mean_clean_boundary_f1"), ("corrupted_boundary_f1", "mean_corrupted_boundary_f1"), ("boundary_f1_drop", "mean_boundary_f1_drop"),
        ("clean_hd95", "mean_clean_hd95"), ("corrupted_hd95", "mean_corrupted_hd95"), ("clean_assd", "mean_clean_assd"), ("corrupted_assd", "mean_corrupted_assd"),
        ("prediction_dice", "mean_prediction_dice"), ("prediction_mask_iou", "mean_prediction_mask_iou"), ("changed_pixel_fraction", "mean_changed_pixel_fraction"),
        ("predicted_tumor_area_ratio_change", "mean_predicted_tumor_area_ratio_change"), ("probability_map_mean_absolute_difference", "mean_probability_map_mean_absolute_difference"),
        ("entropy_change", "mean_entropy_change"), ("predicted_foreground_entropy_change", "mean_predicted_foreground_entropy_change"), ("predicted_boundary_entropy_change", "mean_predicted_boundary_entropy_change"),
        ("maximum_class_probability_change", "mean_maximum_class_probability_change"), ("corrupted_error_pixels", "mean_corrupted_error_pixels"), ("corrupted_false_positive_pixels", "mean_corrupted_false_positive_pixels"), ("corrupted_false_negative_pixels", "mean_corrupted_false_negative_pixels"),
    ):
        result[destination] = _mean_defined(rows, source)
    result["relative_dice_drop_defined_rate"] = float(np.mean([bool(row.get("relative_dice_drop_defined")) for row in rows]))
    result["corrupted_boundary_metric_defined_rate"] = float(np.mean([bool(row.get("corrupted_boundary_metric_defined")) for row in rows]))
    result["corrupted_boundary_failure_rate"] = float(np.mean([bool(row.get("corrupted_boundary_failure")) for row in rows]))
    result["clean_empty_prediction_rate"] = float(np.mean([bool(row.get("clean_empty_prediction")) for row in rows]))
    result["corrupted_empty_prediction_rate"] = float(np.mean([bool(row.get("corrupted_empty_prediction")) for row in rows]))
    result["empty_prediction_rate_change"] = result["corrupted_empty_prediction_rate"] - result["clean_empty_prediction_rate"]
    result["failure_case_rate"] = float(np.mean([bool(row.get("failure_case")) for row in rows]))
    clean_dice = result.get("mean_clean_dice")
    corrupt_dice = result.get("mean_corrupted_dice")
    result["dice_retention"] = None if clean_dice in (None, 0) else float(corrupt_dice / clean_dice)
    return result


def _group_rows(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> dict[tuple[Any, ...], list[Mapping[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(field) for field in fields)].append(row)
    return grouped


def _spearman(values: Sequence[Mapping[str, Any]], *, x_field: str = "entropy_change", y_field: str = "dice_drop") -> tuple[float | None, float | None, int, bool, str]:
    pairs: list[tuple[float, float]] = []
    for row in values:
        try:
            x = float(row.get(x_field))
            y = float(row.get(y_field))
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            pairs.append((x, y))
    if len(pairs) < 2:
        return None, None, len(pairs), False, "fewer_than_two_defined_pairs"
    x_values = np.asarray([item[0] for item in pairs], dtype=np.float64)
    y_values = np.asarray([item[1] for item in pairs], dtype=np.float64)
    if np.all(x_values == x_values[0]) or np.all(y_values == y_values[0]):
        return None, None, len(pairs), False, "constant_input"
    correlation = spearmanr(x_values, y_values)
    rho = float(correlation.statistic if hasattr(correlation, "statistic") else correlation[0])
    p_value = float(correlation.pvalue if hasattr(correlation, "pvalue") else correlation[1])
    if not math.isfinite(rho) or not math.isfinite(p_value):
        return None, None, len(pairs), False, "nonfinite_correlation"
    return rho, p_value, len(pairs), True, ""


def analyze_condition_rows(
    clean_samples: Sequence[CleanSample],
    corrupted_probabilities: Any,
    *,
    corruption: str,
    severity: int,
    severity_value: float | int | None = None,
    boundary_band_width_pixels: int = BOUNDARY_BAND_WIDTH_PIXELS,
    high_entropy_percentile: float = HIGH_ENTROPY_PERCENTILE,
) -> list[JsonDict]:
    """Pair one condition's probabilities with the clean artifact by sample_id order."""
    probabilities = np.asarray(corrupted_probabilities, dtype=np.float32)
    expected = (len(clean_samples), COMMON_RESOLUTION, COMMON_RESOLUTION)
    if probabilities.shape != expected:
        # Synthetic callers may use smaller geometry; preserve that useful seam
        # while still requiring one map per clean sample.
        if probabilities.ndim != 3 or probabilities.shape[0] != len(clean_samples):
            raise SegmentationRobustnessError(f"Corrupted probabilities must have N,H,W shape; found {probabilities.shape}.")
    rows: list[JsonDict] = []
    for index, clean in enumerate(clean_samples):
        row = compute_robustness_metrics(
            clean.probability,
            probabilities[index],
            clean.target,
            clean_prediction=clean.prediction,
            sample_id=clean.sample_id,
            class_label=clean.class_label,
            size_bin=clean.size_bin,
            corruption=corruption,
            severity=severity,
            severity_value=severity_value,
            boundary_band_width_pixels=boundary_band_width_pixels,
            high_entropy_percentile=high_entropy_percentile,
        )
        rows.append(row)
    return rows


def _condition_metadata(corruption: str, severity: int) -> JsonDict:
    name = corruption_module.canonical_corruption_name(corruption)
    level = corruption_module.validate_severity(severity)
    protocol = corruption_module.CORRUPTION_PROTOCOL[name]
    return {
        "corruption": name,
        "severity": level,
        "severity_value": corruption_module.parameter_for_severity(name, level),
        "parameter": protocol["parameter"],
        "parameter_unit": protocol["unit"],
    }


def aggregate_robustness_rows(rows: Sequence[Mapping[str, Any]]) -> RobustnessResult:
    """Create all requested aggregate tables from paired per-image rows."""
    if not rows:
        raise SegmentationRobustnessError("Robustness analysis requires at least one condition row.")
    condition_grouped = _group_rows(rows, ("corruption", "severity", "severity_value"))
    condition_rows: list[JsonDict] = []
    for key in sorted(condition_grouped, key=lambda item: (CORRUPTION_ORDER.index(str(item[0])), int(item[1]))):
        subset = condition_grouped[key]
        aggregate = _aggregate_rows(subset, group_fields=("corruption", "severity", "severity_value"))
        aggregate.update({"parameter": subset[0].get("parameter"), "parameter_unit": subset[0].get("parameter_unit")})
        condition_rows.append(aggregate)

    classwise_rows: list[JsonDict] = []
    for key in sorted(_group_rows(rows, ("class_label", "corruption", "severity", "severity_value")), key=lambda item: (CLASS_NAMES.index(str(item[0])), CORRUPTION_ORDER.index(str(item[1])), int(item[2]))):
        subset = _group_rows(rows, ("class_label", "corruption", "severity", "severity_value"))[key]
        aggregate = _aggregate_rows(subset, group_fields=("class_label", "corruption", "severity", "severity_value"))
        aggregate["class_name"] = CLASS_DISPLAY_NAMES.get(str(key[0]), str(key[0]))
        classwise_rows.append(aggregate)

    sizewise_rows: list[JsonDict] = []
    for key in sorted(_group_rows(rows, ("size_bin", "corruption", "severity", "severity_value")), key=lambda item: (SIZE_BINS.index(str(item[0])), CORRUPTION_ORDER.index(str(item[1])), int(item[2]))):
        subset = _group_rows(rows, ("size_bin", "corruption", "severity", "severity_value"))[key]
        aggregate = _aggregate_rows(subset, group_fields=("size_bin", "corruption", "severity", "severity_value"))
        aggregate["size_name"] = SIZE_DISPLAY_NAMES.get(str(key[0]), str(key[0]))
        sizewise_rows.append(aggregate)

    class_corruption_rows: list[JsonDict] = []
    grouped_class_corr = _group_rows(rows, ("class_label", "corruption"))
    for key in sorted(grouped_class_corr, key=lambda item: (CLASS_NAMES.index(str(item[0])), CORRUPTION_ORDER.index(str(item[1])))):
        subset = grouped_class_corr[key]
        aggregate = _aggregate_rows(subset, group_fields=("class_label", "corruption"))
        aggregate["class_name"] = CLASS_DISPLAY_NAMES.get(str(key[0]), str(key[0]))
        aggregate["severity_scope"] = "levels_1_to_5"
        aggregate["severity_count"] = len({int(row["severity"]) for row in subset})
        class_corruption_rows.append(aggregate)

    size_corruption_rows: list[JsonDict] = []
    grouped_size_corr = _group_rows(rows, ("size_bin", "corruption"))
    for key in sorted(grouped_size_corr, key=lambda item: (SIZE_BINS.index(str(item[0])), CORRUPTION_ORDER.index(str(item[1])))):
        subset = grouped_size_corr[key]
        aggregate = _aggregate_rows(subset, group_fields=("size_bin", "corruption"))
        aggregate["size_name"] = SIZE_DISPLAY_NAMES.get(str(key[0]), str(key[0]))
        aggregate["severity_scope"] = "levels_1_to_5"
        aggregate["severity_count"] = len({int(row["severity"]) for row in subset})
        size_corruption_rows.append(aggregate)

    stability_rows: list[JsonDict] = []
    uncertainty_rows: list[JsonDict] = []
    for row in condition_rows:
        subset = condition_grouped[(row["corruption"], row["severity"], row["severity_value"])]
        stability_rows.append({
            "corruption": row["corruption"], "severity": row["severity"], "severity_value": row["severity_value"], "sample_count": row["sample_count"],
            "mean_prediction_dice": row["mean_prediction_dice"], "mean_prediction_mask_iou": row["mean_prediction_mask_iou"], "mean_changed_pixel_fraction": row["mean_changed_pixel_fraction"],
            "mean_predicted_tumor_area_ratio_change": row["mean_predicted_tumor_area_ratio_change"], "mean_probability_map_mean_absolute_difference": row["mean_probability_map_mean_absolute_difference"],
            "clean_empty_prediction_rate": row["clean_empty_prediction_rate"], "corrupted_empty_prediction_rate": row["corrupted_empty_prediction_rate"], "empty_prediction_rate_change": row["empty_prediction_rate_change"],
        })
        rho, p_value, n_pairs, defined, reason = _spearman(subset)
        uncertainty_rows.append({
            "corruption": row["corruption"], "severity": row["severity"], "severity_value": row["severity_value"], "sample_count": row["sample_count"],
            "mean_entropy_change": row["mean_entropy_change"], "mean_predicted_foreground_entropy_change": row["mean_predicted_foreground_entropy_change"],
            "mean_predicted_boundary_entropy_change": row["mean_predicted_boundary_entropy_change"], "mean_maximum_class_probability_change": row["mean_maximum_class_probability_change"],
            "mean_dice_drop": row["mean_dice_drop"], "spearman_rho": rho, "spearman_p_value": p_value, "correlation_sample_count": n_pairs,
            "correlation_defined": defined, "correlation_undefined_reason": reason,
        })
    failure_rows: list[JsonDict] = []
    for row in rows:
        if row.get("failure_case"):
            failure_rows.append({
                field: row.get(field) for field in FAILURE_FIELDS if field != "selection_note"
            } | {"selection_note": "flagged by a descriptive Phase 14 failure-pattern rule"})
    summary = build_robustness_summary(rows, condition_rows, class_corruption_rows, size_corruption_rows, uncertainty_rows)
    return RobustnessResult(
        per_image_rows=tuple(dict(row) for row in rows),
        condition_rows=tuple(condition_rows),
        classwise_rows=tuple(classwise_rows),
        sizewise_rows=tuple(sizewise_rows),
        class_corruption_rows=tuple(class_corruption_rows),
        size_corruption_rows=tuple(size_corruption_rows),
        stability_rows=tuple(stability_rows),
        uncertainty_rows=tuple(uncertainty_rows),
        failure_rows=tuple(failure_rows),
        summary=summary,
    )


def _retention_ranking(rows: Sequence[Mapping[str, Any]], group_field: str) -> list[JsonDict]:
    grouped = _group_rows(rows, (group_field,))
    ranking: list[JsonDict] = []
    for key, subset in grouped.items():
        clean = _mean_defined(subset, "clean_dice")
        corrupt = _mean_defined(subset, "corrupted_dice")
        retention = None if clean in (None, 0) or corrupt is None else float(corrupt / clean)
        ranking.append({group_field: key[0], "mean_clean_dice": clean, "mean_corrupted_dice": corrupt, "normalized_dice_retention": retention, "mean_dice_drop": _mean_defined(subset, "dice_drop"), "sample_count": len(subset)})
    ranking.sort(key=lambda row: (float(row["normalized_dice_retention"]) if row["normalized_dice_retention"] is not None else math.inf, str(row[group_field])))
    for index, row in enumerate(ranking, start=1):
        row["rank"] = index
    return ranking


def build_robustness_summary(
    rows: Sequence[Mapping[str, Any]],
    condition_rows: Sequence[Mapping[str, Any]],
    class_corruption_rows: Sequence[Mapping[str, Any]],
    size_corruption_rows: Sequence[Mapping[str, Any]],
    uncertainty_rows: Sequence[Mapping[str, Any]],
) -> JsonDict:
    clean_first_by_sample: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        clean_first_by_sample.setdefault(str(row["sample_id"]), row)
    clean_overall = _aggregate_rows(tuple(clean_first_by_sample.values()), group_fields=())
    # The clean baseline is one row per Test sample.  Corrupted fields from the
    # first condition must not be presented as clean-baseline measurements.
    for field in ("mean_corrupted_dice", "mean_iou_drop", "mean_corrupted_iou", "mean_corrupted_precision", "mean_corrupted_recall", "mean_corrupted_specificity", "mean_corrupted_pixel_accuracy", "mean_corrupted_boundary_f1", "mean_corrupted_hd95", "mean_corrupted_assd", "mean_prediction_dice", "mean_prediction_mask_iou", "mean_changed_pixel_fraction", "mean_predicted_tumor_area_ratio_change", "mean_probability_map_mean_absolute_difference", "mean_entropy_change", "mean_predicted_foreground_entropy_change", "mean_predicted_boundary_entropy_change", "mean_maximum_class_probability_change", "mean_corrupted_error_pixels", "mean_corrupted_false_positive_pixels", "mean_corrupted_false_negative_pixels", "dice_retention"):
        clean_overall[field] = None
    per_corruption: list[JsonDict] = []
    for corruption in CORRUPTION_ORDER:
        subset = [row for row in rows if row.get("corruption") == corruption]
        aggregate = _aggregate_rows(subset, group_fields=("corruption",))
        aggregate["corruption"] = corruption
        aggregate["display_name"] = corruption_module.CORRUPTION_PROTOCOL[corruption]["display_name"]
        aggregate["severity_count"] = len({int(row["severity"]) for row in subset})
        per_corruption.append(aggregate)
    per_severity: list[JsonDict] = []
    for severity in SEVERITY_LEVELS:
        subset = [row for row in rows if int(row.get("severity")) == severity]
        aggregate = _aggregate_rows(subset, group_fields=("severity",))
        aggregate["severity"] = severity
        aggregate["severity_values"] = {name: corruption_module.parameter_for_severity(name, severity) for name in CORRUPTION_ORDER}
        per_severity.append(aggregate)
    worst_corruption = min((row for row in per_corruption if row.get("mean_corrupted_dice") is not None), key=lambda row: float(row["mean_corrupted_dice"]), default=None)
    worst_severity = min((row for row in per_severity if row.get("mean_corrupted_dice") is not None), key=lambda row: float(row["mean_corrupted_dice"]), default=None)
    global_rho, global_p, global_n, global_defined, global_reason = _spearman(rows)
    failure_counts = Counter()
    for row in rows:
        for category in str(row.get("failure_categories", "")).split(";"):
            if category:
                failure_counts[category] += 1
    summary: JsonDict = {
        "schema_version": "1.0",
        "phase": PHASE,
        "report_version": REPORT_VERSION,
        "status": "completed_robustness_analysis",
        "generated_at_utc": utc_now(),
        "selected_model_id": SELECTED_MODEL_ID,
        "selected_threshold": LOCKED_THRESHOLD,
        "test_sample_count": len({str(row["sample_id"]) for row in rows}),
        "condition_count": len(condition_rows),
        "expected_condition_count_formula": "test_sample_count * 6 corruptions * 5 severity levels",
        "synthetic_stress_test": {
            "is_physical_mri_simulator": False,
            "interpretation": "Synthetic image-quality stress test only; brightness and contrast cover decreasing directions and do not constitute comprehensive quality validation.",
        },
        "clean_baseline": clean_overall,
        "mean_corrupted_dice_across_conditions": _mean_defined(rows, "corrupted_dice"),
        "mean_dice_degradation_by_corruption": {row["corruption"]: row.get("mean_dice_drop") for row in per_corruption},
        "mean_performance_across_severity_levels": {row["corruption"]: row.get("mean_corrupted_dice") for row in per_corruption},
        "normalized_dice_retention_by_corruption": {row["corruption"]: row.get("dice_retention") for row in per_corruption},
        "worst_performing_corruption": None if worst_corruption is None else {"corruption": worst_corruption["corruption"], "mean_corrupted_dice": worst_corruption.get("mean_corrupted_dice"), "mean_dice_drop": worst_corruption.get("mean_dice_drop")},
        "worst_performing_severity": None if worst_severity is None else {"severity": worst_severity["severity"], "mean_corrupted_dice": worst_severity.get("mean_corrupted_dice"), "mean_dice_drop": worst_severity.get("mean_dice_drop")},
        "corruption_aggregates": per_corruption,
        "severity_aggregates": per_severity,
        "performance_curves": [dict(row) for row in condition_rows],
        "class_robustness_ranking": _retention_ranking(rows, "class_label"),
        "tumor_size_robustness_ranking": _retention_ranking(rows, "size_bin"),
        "class_corruption_results": [dict(row) for row in class_corruption_rows],
        "size_corruption_results": [dict(row) for row in size_corruption_rows],
        "uncertainty_change_vs_dice_degradation": {
            "uncertainty_metric": "whole_image_mean_entropy change",
            "performance_metric": "absolute Dice drop",
            "spearman_rho": global_rho,
            "p_value": global_p,
            "sample_count": global_n,
            "defined": global_defined,
            "undefined_reason": global_reason,
        },
        "uncertainty_correlations_by_condition": [dict(row) for row in uncertainty_rows],
        "empty_prediction_rate_change": {row["corruption"]: row.get("empty_prediction_rate_change") for row in per_corruption},
        "failure_pattern_counts": dict(sorted(failure_counts.items())),
        "post_hoc_scope": {
            "is_post_test_analysis": True,
            "model_selection_performed": False,
            "retraining_performed": False,
            "threshold_optimization_performed": False,
            "calibration_fitting_performed": False,
            "operating_threshold_decision_performed": False,
            "use_for_model_selection_or_operating_threshold": False,
        },
        "known_limitations": [
            "Corruptions are synthetic stress tests and do not physically reproduce MRI acquisition artifacts.",
            "Brightness and contrast are evaluated only in the decreasing direction; comprehensive quality validation is not claimed.",
            "Predictive entropy reuses Phase 13 normalized binary entropy as a deterministic predictive-ambiguity proxy, not epistemic or Bayesian uncertainty.",
            "HD95 and ASSD are pixel distances because physical spacing metadata is unavailable.",
            "Paired comparisons are Test-image level; patient identifiers and patient-level independence were unavailable.",
            "The analysis is retrospective and must not choose a model, optimize threshold, fit calibration, or set an operating policy.",
        ],
    }
    return summary


# ---------------------------------------------------------------------------
# Figure generation
# ---------------------------------------------------------------------------


def _save_figure(figure: plt.Figure, figures_dir: Path, stem: str) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png = figures_dir / f"{stem}.png"
    svg = figures_dir / f"{stem}.svg"
    figure.savefig(png, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    figure.savefig(svg, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return [f"figures/{png.name}", f"figures/{svg.name}"]


def _condition_lookup(condition_rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, int], Mapping[str, Any]]:
    return {(str(row["corruption"]), int(row["severity"])): row for row in condition_rows}


def _plot_empty(axis: plt.Axes, message: str = "No defined values") -> None:
    axis.text(0.5, 0.5, message, ha="center", va="center", transform=axis.transAxes, color="#64748b")
    axis.set_axis_off()


def _metric_curves(condition_rows: Sequence[Mapping[str, Any]], field: str, title: str, ylabel: str, *, percent: bool = False) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(9.5, 5.5), constrained_layout=True)
    any_values = False
    for corruption in CORRUPTION_ORDER:
        subset = [row for row in condition_rows if row.get("corruption") == corruption]
        if not subset:
            continue
        values = [row.get(field) for row in sorted(subset, key=lambda item: int(item["severity"]))]
        y = [np.nan if value in (None, "") else float(value) for value in values]
        if not np.all(np.isnan(y)):
            any_values = True
            axis.plot(SEVERITY_LEVELS[: len(y)], y, marker="o", linewidth=2, label=corruption_module.CORRUPTION_PROTOCOL[corruption]["display_name"])
    if not any_values:
        _plot_empty(axis)
        return figure
    if title.startswith("Overall Robustness"):
        clean_values = _numeric_values(condition_rows, "mean_clean_dice")
        if clean_values:
            axis.axhline(float(np.mean(clean_values)), color="#071b35", linestyle="--", linewidth=1.8, label="Clean baseline")
    axis.set_title(title, pad=12)
    axis.set_xlabel("Severity level")
    axis.set_ylabel(ylabel)
    axis.set_xticks(SEVERITY_LEVELS)
    if percent:
        axis.yaxis.set_major_formatter(lambda value, position: f"{value * 100:.0f}%")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=9, ncol=2)
    return figure


def _heatmap(figure_title: str, rows: Sequence[Mapping[str, Any]], value_field: str, *, drop: bool = False) -> plt.Figure:
    matrix = np.full((len(CORRUPTION_ORDER), len(SEVERITY_LEVELS)), np.nan, dtype=np.float64)
    for row in rows:
        try:
            i = CORRUPTION_ORDER.index(str(row["corruption"]))
            j = int(row["severity"]) - 1
            value = row.get(value_field)
            if value not in (None, ""):
                matrix[i, j] = float(value)
        except (ValueError, TypeError, KeyError):
            continue
    figure, axis = plt.subplots(figsize=(10.5, 5.8), constrained_layout=True)
    if np.all(np.isnan(matrix)):
        _plot_empty(axis)
        return figure
    masked = np.ma.masked_invalid(matrix)
    cmap = "RdYlGn_r" if drop else "YlGn"
    image = axis.imshow(masked, aspect="auto", cmap=cmap, vmin=0.0 if drop else None, vmax=1.0 if not drop else None)
    axis.set_title(figure_title, pad=14)
    axis.set_xlabel("Severity level")
    axis.set_ylabel("Corruption")
    axis.set_xticks(range(5), [str(level) for level in SEVERITY_LEVELS])
    axis.set_yticks(range(len(CORRUPTION_ORDER)), [corruption_module.CORRUPTION_PROTOCOL[name]["display_name"] for name in CORRUPTION_ORDER])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if math.isfinite(matrix[i, j]):
                label = f"{matrix[i, j]:.2f}"
                axis.text(j, i, label, ha="center", va="center", fontsize=8, color="#17263d")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Dice drop" if drop else "Mean Dice")
    return figure


def _group_line_figure(rows: Sequence[Mapping[str, Any]], group_field: str, group_values: Sequence[str], field: str, title: str, ylabel: str) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(9.5, 5.5), constrained_layout=True)
    plotted = False
    for group in group_values:
        subset = [row for row in rows if row.get(group_field) == group]
        means: list[float] = []
        x: list[int] = []
        for severity in SEVERITY_LEVELS:
            values = [float(row[field]) for row in subset if int(row["severity"]) == severity and row.get(field) not in (None, "")]
            if values:
                x.append(severity)
                means.append(float(np.mean(values)))
        if means:
            plotted = True
            label = CLASS_DISPLAY_NAMES.get(group, SIZE_DISPLAY_NAMES.get(group, group))
            axis.plot(x, means, marker="o", linewidth=2, label=label)
    if not plotted:
        _plot_empty(axis)
        return figure
    axis.set_title(title, pad=12)
    axis.set_xlabel("Severity level")
    axis.set_ylabel(ylabel)
    axis.set_xticks(SEVERITY_LEVELS)
    axis.set_ylim(0.0, 1.0)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    return figure


def _class_or_size_heatmap(rows: Sequence[Mapping[str, Any]], group_field: str, groups: Sequence[str], title: str, value_field: str) -> plt.Figure:
    matrix = np.full((len(groups), len(CORRUPTION_ORDER)), np.nan, dtype=np.float64)
    for i, group in enumerate(groups):
        for j, corruption in enumerate(CORRUPTION_ORDER):
            values = [float(row[value_field]) for row in rows if row.get(group_field) == group and row.get("corruption") == corruption and row.get(value_field) not in (None, "")]
            if values:
                matrix[i, j] = float(np.mean(values))
    figure, axis = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
    if np.all(np.isnan(matrix)):
        _plot_empty(axis)
        return figure
    image = axis.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap="YlGn", vmin=0.0, vmax=1.0)
    axis.set_title(title, pad=14)
    axis.set_xlabel("Corruption")
    axis.set_ylabel("Class" if group_field == "class_label" else "Tumor size")
    axis.set_xticks(range(len(CORRUPTION_ORDER)), [corruption_module.CORRUPTION_PROTOCOL[name]["display_name"] for name in CORRUPTION_ORDER], rotation=25, ha="right")
    axis.set_yticks(range(len(groups)), [CLASS_DISPLAY_NAMES.get(group, SIZE_DISPLAY_NAMES.get(group, group)) for group in groups])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if math.isfinite(matrix[i, j]):
                axis.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Normalized Dice retention")
    return figure


def make_figures(result: RobustnessResult, figures_dir: Path) -> list[str]:
    paths: list[str] = []
    conditions = result.condition_rows
    # 1--4. Overall curves.
    for stem, field, title, ylabel, percent in (
        ("overall_robustness_performance_curves", "mean_corrupted_dice", "Overall Robustness Performance Curves", "Mean Dice", False),
        ("dice_degradation_curves", "mean_dice_drop", "Dice Degradation Curves", "Absolute Dice drop", False),
        ("iou_degradation_curves", "mean_iou_drop", "IoU Degradation Curves", "Absolute IoU drop", False),
        ("boundary_f1_degradation_curves", "mean_boundary_f1_drop", "Boundary F1 Degradation Curves", "Absolute Boundary F1 drop", False),
    ):
        paths.extend(_save_figure(_metric_curves(conditions, field, title, ylabel, percent=percent), figures_dir, stem))
    # 5--6. Condition heatmaps.
    paths.extend(_save_figure(_heatmap("Corruption × Severity Mean Dice", conditions, "mean_corrupted_dice"), figures_dir, "corruption_severity_dice_heatmap"))
    paths.extend(_save_figure(_heatmap("Corruption × Severity Mean Dice Drop", conditions, "mean_dice_drop", drop=True), figures_dir, "corruption_severity_dice_drop_heatmap"))
    # 7--8. Class and size curves.
    paths.extend(_save_figure(_group_line_figure(result.classwise_rows, "class_label", CLASS_NAMES, "mean_corrupted_dice", "Class-wise Robustness Comparison", "Mean Dice"), figures_dir, "classwise_robustness_comparison"))
    paths.extend(_save_figure(_group_line_figure(result.sizewise_rows, "size_bin", SIZE_BINS, "mean_corrupted_dice", "Tumor Size-wise Robustness Comparison", "Mean Dice"), figures_dir, "tumor_sizewise_robustness_comparison"))
    # 9--10. Group × corruption retention heatmaps.
    paths.extend(_save_figure(_class_or_size_heatmap(result.class_corruption_rows, "class_label", CLASS_NAMES, "Class × Corruption Normalized Dice Retention", "dice_retention"), figures_dir, "class_corruption_heatmap"))
    paths.extend(_save_figure(_class_or_size_heatmap(result.size_corruption_rows, "size_bin", SIZE_BINS, "Tumor Size × Corruption Normalized Dice Retention", "dice_retention"), figures_dir, "size_corruption_heatmap"))
    # 11--13. Stability, area, and entropy.
    figure, axis = plt.subplots(figsize=(9.5, 5.5), constrained_layout=True)
    for field, label in (("mean_prediction_dice", "Prediction Dice vs clean"), ("mean_prediction_mask_iou", "Prediction mask IoU vs clean")):
        for corruption in CORRUPTION_ORDER:
            subset = [row for row in result.stability_rows if row.get("corruption") == corruption]
            axis.plot([int(row["severity"]) for row in subset], [float(row[field]) for row in subset], marker="o", label=f"{corruption_module.CORRUPTION_PROTOCOL[corruption]['display_name']} · {label}", alpha=0.7)
    axis.set_title("Prediction Stability Curves", pad=12)
    axis.set_xlabel("Severity level")
    axis.set_ylabel("Similarity")
    axis.set_xticks(SEVERITY_LEVELS)
    axis.set_ylim(0.0, 1.0)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=7, ncol=2)
    paths.extend(_save_figure(figure, figures_dir, "prediction_stability_curves"))
    paths.extend(_save_figure(_metric_curves(result.stability_rows, "mean_predicted_tumor_area_ratio_change", "Predicted Tumor Area Change", "Corrupted − clean area ratio"), figures_dir, "predicted_tumor_area_change"))
    figure, axis = plt.subplots(figsize=(9.5, 5.5), constrained_layout=True)
    for field, label in (("mean_entropy_change", "Whole image"), ("mean_predicted_foreground_entropy_change", "Predicted foreground"), ("mean_predicted_boundary_entropy_change", "Predicted boundary")):
        for corruption in CORRUPTION_ORDER:
            subset = [row for row in result.uncertainty_rows if row.get("corruption") == corruption]
            x = [int(row["severity"]) for row in subset if row.get(field) not in (None, "")]
            y = [float(row[field]) for row in subset if row.get(field) not in (None, "")]
            if y:
                axis.plot(x, y, marker="o", linewidth=1.7, label=f"{corruption_module.CORRUPTION_PROTOCOL[corruption]['display_name']} · {label}", alpha=0.7)
    axis.set_title("Predictive Entropy Change Curves", pad=12)
    axis.set_xlabel("Severity level")
    axis.set_ylabel("Entropy change from clean")
    axis.set_xticks(SEVERITY_LEVELS)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=7, ncol=2)
    paths.extend(_save_figure(figure, figures_dir, "entropy_change_curves"))
    # 14. Entropy/performance relationship.
    figure, axis = plt.subplots(figsize=(8.2, 5.8), constrained_layout=True)
    x = np.asarray([float(row["entropy_change"]) for row in result.per_image_rows], dtype=np.float64)
    y = np.asarray([float(row["dice_drop"]) for row in result.per_image_rows], dtype=np.float64)
    axis.scatter(x, y, s=12, alpha=0.35, color="#2563eb")
    rho, p_value, count, defined, reason = _spearman(result.per_image_rows)
    annotation = f"Spearman ρ = {rho:.3f}\np = {p_value:.3g}\nn = {count}" if defined else f"Spearman undefined\n{reason}\nn = {count}"
    axis.text(0.03, 0.97, annotation, transform=axis.transAxes, va="top", ha="left", fontsize=10, bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#d9e3ed"})
    axis.set_title("Entropy Change vs Dice Degradation", pad=12)
    axis.set_xlabel("Whole-image entropy change")
    axis.set_ylabel("Absolute Dice drop")
    axis.grid(alpha=0.25)
    paths.extend(_save_figure(figure, figures_dir, "entropy_change_vs_dice_degradation_scatter"))
    # 15. Empty-prediction rate.
    figure, axis = plt.subplots(figsize=(10.5, 5.4), constrained_layout=True)
    labels = [corruption_module.CORRUPTION_PROTOCOL[name]["display_name"] for name in CORRUPTION_ORDER]
    clean_rates = [float(np.mean([bool(row["clean_empty_prediction"]) for row in result.per_image_rows if row["corruption"] == name])) for name in CORRUPTION_ORDER]
    corrupt_rates = [float(np.mean([bool(row["corrupted_empty_prediction"]) for row in result.per_image_rows if row["corruption"] == name])) for name in CORRUPTION_ORDER]
    positions = np.arange(len(labels))
    axis.bar(positions - 0.18, clean_rates, 0.36, label="Clean baseline", color="#64748b")
    axis.bar(positions + 0.18, corrupt_rates, 0.36, label="Corrupted", color="#ea580c")
    axis.set_title("Empty Prediction Rate Comparison", pad=12)
    axis.set_ylabel("Rate")
    axis.set_xticks(positions, labels, rotation=22, ha="right")
    axis.set_ylim(0.0, 1.0)
    axis.yaxis.set_major_formatter(lambda value, position: f"{value * 100:.0f}%")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    paths.extend(_save_figure(figure, figures_dir, "empty_prediction_rate_comparison"))
    # 16. Worst-case distributions.
    figure, axis = plt.subplots(figsize=(10.5, 5.6), constrained_layout=True)
    values: list[list[float]] = []
    labels_valid: list[str] = []
    for corruption in CORRUPTION_ORDER:
        by_sample: dict[str, float] = {}
        for row in result.per_image_rows:
            if row["corruption"] == corruption:
                by_sample[str(row["sample_id"])] = max(by_sample.get(str(row["sample_id"]), -math.inf), float(row["dice_drop"]))
        if by_sample:
            values.append(list(by_sample.values()))
            labels_valid.append(corruption_module.CORRUPTION_PROTOCOL[corruption]["display_name"])
    if values:
        try:
            axis.boxplot(values, tick_labels=labels_valid, showfliers=False)
        except TypeError:  # Matplotlib < 3.9 compatibility.
            axis.boxplot(values, labels=labels_valid, showfliers=False)
        axis.set_title("Worst-case Dice Degradation Distribution", pad=12)
        axis.set_ylabel("Maximum per-sample Dice drop")
        axis.set_xticklabels(labels_valid, rotation=22, ha="right")
        axis.grid(axis="y", alpha=0.25)
    else:
        _plot_empty(axis)
    paths.extend(_save_figure(figure, figures_dir, "worst_case_degradation_distribution"))
    # 17. Ranking.
    figure, axis = plt.subplots(figsize=(9.5, 5.4), constrained_layout=True)
    ranking = sorted((row for row in build_robustness_summary(result.per_image_rows, result.condition_rows, result.class_corruption_rows, result.size_corruption_rows, result.uncertainty_rows)["corruption_aggregates"] if row.get("dice_retention") is not None), key=lambda row: float(row["dice_retention"]))
    if ranking:
        labels = [str(row["display_name"]) for row in ranking]
        vals = [float(row["dice_retention"]) for row in ranking]
        axis.barh(np.arange(len(labels)), vals, color="#0f766e")
        axis.set_yticks(np.arange(len(labels)), labels)
        axis.set_xlim(0.0, 1.0)
        axis.xaxis.set_major_formatter(lambda value, position: f"{value * 100:.0f}%")
        axis.set_title("Corruption Robustness Ranking", pad=12)
        axis.set_xlabel("Normalized Dice retention")
        axis.grid(axis="x", alpha=0.25)
        for index, value in enumerate(vals):
            axis.text(min(value + 0.01, 0.98), index, f"{value * 100:.1f}%", va="center", fontsize=9)
    else:
        _plot_empty(axis)
    paths.extend(_save_figure(figure, figures_dir, "corruption_robustness_ranking"))
    # 18. Summary dashboard.
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes = axes.ravel()
    for corruption in CORRUPTION_ORDER:
        subset = [row for row in conditions if row["corruption"] == corruption]
        axes[0].plot([int(row["severity"]) for row in subset], [float(row["mean_corrupted_dice"]) for row in subset], marker="o", label=corruption_module.CORRUPTION_PROTOCOL[corruption]["display_name"])
    axes[0].set_title("Mean Dice")
    axes[0].set_ylim(0, 1)
    axes[0].set_xticks(SEVERITY_LEVELS)
    axes[0].grid(alpha=0.25)
    axes[1].bar([row["display_name"] for row in build_robustness_summary(result.per_image_rows, result.condition_rows, result.class_corruption_rows, result.size_corruption_rows, result.uncertainty_rows)["corruption_aggregates"]], [row["mean_dice_drop"] for row in build_robustness_summary(result.per_image_rows, result.condition_rows, result.class_corruption_rows, result.size_corruption_rows, result.uncertainty_rows)["corruption_aggregates"]], color="#ea580c")
    axes[1].set_title("Mean Dice drop by corruption")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(axis="y", alpha=0.25)
    axes[2].plot([row["severity"] for row in result.uncertainty_rows if row["corruption"] == CORRUPTION_ORDER[0]], [row["mean_entropy_change"] for row in result.uncertainty_rows if row["corruption"] == CORRUPTION_ORDER[0]], marker="o", color="#7c3aed")
    axes[2].set_title("Entropy change example")
    axes[2].set_xlabel("Severity level")
    axes[2].grid(alpha=0.25)
    axes[3].axis("off")
    axes[3].text(0.02, 0.98, "Post-hoc Test robustness analysis\n\nFixed S06 · threshold 0.50\nClean predictions reused\nNo retraining or threshold optimization", va="top", fontsize=13, color="#071b35", bbox={"facecolor": "#eef4f9", "edgecolor": "#d9e3ed", "boxstyle": "round,pad=0.8"})
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    figure.suptitle("Overall Robustness Summary", fontsize=15)
    paths.extend(_save_figure(figure, figures_dir, "overall_robustness_summary"))
    return paths


# ---------------------------------------------------------------------------
# Gallery selection, selected-case inference, and rendering
# ---------------------------------------------------------------------------


def select_gallery_cases(rows: Sequence[Mapping[str, Any]], *, max_cases: int = MAX_GALLERY_CASES) -> dict[str, list[JsonDict]]:
    """Select deterministic, retrospective gallery cases and record criteria."""
    if max_cases < 1:
        raise SegmentationRobustnessError("max_cases must be positive")
    ordered = list(rows)
    selections: dict[str, list[JsonDict]] = {}

    def add_category(gallery_id: str, title: str, candidates: Sequence[Mapping[str, Any]], reason: str) -> None:
        chosen: list[JsonDict] = []
        seen: set[tuple[str, str]] = set()
        for candidate in candidates:
            key = (str(candidate.get("sample_id")), str(candidate.get("corruption")))
            if key in seen:
                continue
            seen.add(key)
            chosen.append({
                "gallery_id": gallery_id,
                "title": title,
                "corruption": candidate.get("corruption"),
                "sample_id": candidate.get("sample_id"),
                "severity": int(candidate.get("severity", 1)),
                "selection_reason": reason,
            })
            if len(chosen) >= max_cases:
                break
        selections[gallery_id] = chosen

    for corruption in CORRUPTION_ORDER:
        candidates = sorted((row for row in ordered if row.get("corruption") == corruption and int(row.get("severity", 0)) == 5), key=lambda row: (-float(row.get("dice_drop", 0.0)), str(row.get("sample_id"))))
        add_category(f"corruption_{corruption}", f"{corruption_module.CORRUPTION_PROTOCOL[corruption]['display_name']} representative cases", candidates, "largest severity-5 Dice degradation for this corruption; ties by sample_id")
    add_category("largest_dice_degradation", "Largest Dice degradation", sorted(ordered, key=lambda row: (-float(row.get("dice_drop", 0.0)), str(row.get("sample_id")), str(row.get("corruption")))), "largest absolute Dice drop across all conditions; ties by sample_id then corruption")
    add_category("most_stable_prediction", "Most stable prediction", sorted(ordered, key=lambda row: (float(row.get("changed_pixel_fraction", math.inf)), -float(row.get("prediction_dice", -math.inf)), str(row.get("sample_id")))), "smallest changed-pixel fraction, then largest prediction Dice")
    high_confidence_candidates = [row for row in ordered if float(row.get("dice_drop", 0.0)) >= 0.20]
    add_category("high_confidence_severe_degradation", "High confidence but severe degradation", sorted(high_confidence_candidates or ordered, key=lambda row: (-float(row.get("clean_mean_maximum_class_probability", 0.0)), -float(row.get("dice_drop", 0.0)), str(row.get("sample_id")))), "highest clean mean maximum class probability among Dice-drop >= 0.20 cases" if high_confidence_candidates else "no Dice-drop >= 0.20 case; highest clean confidence used as fallback")
    add_category("large_uncertainty_increase", "Large uncertainty increase", sorted(ordered, key=lambda row: (-float(row.get("entropy_change", 0.0)), str(row.get("sample_id")))), "largest whole-image entropy increase")
    add_category("empty_prediction_after_corruption", "Empty prediction after corruption", sorted((row for row in ordered if bool(row.get("corrupted_empty_prediction")) and not bool(row.get("clean_empty_prediction"))), key=lambda row: (-float(row.get("dice_drop", 0.0)), str(row.get("sample_id")))), "corruption changed a non-empty clean prediction to an empty prediction")
    add_category("glioma_robustness_failure", "Glioma robustness failure", sorted((row for row in ordered if row.get("class_label") == "glioma_tumor"), key=lambda row: (-float(row.get("dice_drop", 0.0)), str(row.get("sample_id")))), "largest Dice degradation among glioma samples")
    add_category("small_tumor_robustness_failure", "Small tumor robustness failure", sorted((row for row in ordered if row.get("size_bin") == "small"), key=lambda row: (-float(row.get("dice_drop", 0.0)), str(row.get("sample_id")))), "largest Dice degradation among small-tumor samples")
    return selections


def _empty_gallery_entry(gallery_id: str, title: str, selection_reason: str, empty_reason: str) -> JsonDict:
    return {"gallery_id": gallery_id, "title": title, "sample_count": 0, "selection_reason": selection_reason, "empty_message": empty_reason, "paths": [], "maps_paths": [], "images_available": False, "inference_performed": False}


def _gallery_error_reason(clean_samples: Sequence[CleanSample], model: nn.Module | None, device: torch.device | None) -> str | None:
    if model is None or device is None:
        return "S06 model/device unavailable; selected-case gallery inference was skipped."
    if not clean_samples or any(sample.image is None for sample in clean_samples):
        return "Preprocessed Test MRI images were not available; gallery generation was skipped."
    return None


def _render_error_map(target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    output = np.zeros((*target.shape, 3), dtype=np.float32)
    tp = target & prediction
    fp = ~target & prediction
    fn = target & ~prediction
    output[tp] = (0.20, 0.70, 0.30)
    output[fp] = (0.90, 0.20, 0.15)
    output[fn] = (0.20, 0.35, 0.90)
    return output


def _render_overlay(axis: plt.Axes, image: np.ndarray, mask: np.ndarray, *, color: str, label: str) -> None:
    axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
    axis.imshow(np.ma.masked_where(~mask, mask), cmap=color, alpha=0.45, vmin=0.0, vmax=1.0)
    axis.set_title(label, fontsize=8)
    axis.axis("off")


def _render_gallery_figure(
    path: Path,
    *,
    sample: CleanSample,
    corruption: str,
    corrupted_images: Mapping[int, np.ndarray],
    corrupted_probabilities: Mapping[int, np.ndarray],
    row_metrics: Mapping[int, Mapping[str, Any]],
) -> None:
    figure, axes = plt.subplots(6, 4, figsize=(13, 18), constrained_layout=False)
    clean_image = np.asarray(sample.image, dtype=np.float32)
    axes[0, 0].imshow(clean_image, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Original MRI (clean)", fontsize=9)
    axes[0, 1].imshow(clean_image, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].imshow(np.ma.masked_where(~sample.prediction, sample.prediction), cmap="Reds", alpha=0.45, vmin=0, vmax=1)
    axes[0, 1].set_title("Clean prediction", fontsize=9)
    axes[0, 2].imshow(sample.target, cmap="gray", vmin=0, vmax=1)
    axes[0, 2].set_title("Ground truth", fontsize=9)
    clean_entropy = phase13_module.binary_predictive_entropy(sample.probability)
    axes[0, 3].imshow(clean_entropy, cmap="magma", vmin=0, vmax=1)
    axes[0, 3].set_title("Clean predictive entropy", fontsize=9)
    for axis in axes[0]:
        axis.axis("off")
    for row_index, severity in enumerate(SEVERITY_LEVELS, start=1):
        image = corrupted_images[severity]
        probability = corrupted_probabilities[severity]
        prediction = probability >= LOCKED_THRESHOLD
        metrics = row_metrics[severity]
        entropy = phase13_module.binary_predictive_entropy(probability)
        axes[row_index, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[row_index, 0].set_title(f"Severity {severity}: corrupted MRI", fontsize=8)
        _render_overlay(axes[row_index, 1], image, prediction, color="Reds", label=f"Prediction\nDice {float(metrics['corrupted_dice']):.3f}; drop {float(metrics['dice_drop']):.3f}")
        axes[row_index, 2].imshow(entropy, cmap="magma", vmin=0, vmax=1)
        axes[row_index, 2].set_title(f"Entropy\nΔ {float(metrics['entropy_change']):+.3f}", fontsize=8)
        error = _render_error_map(sample.target, prediction)
        axes[row_index, 3].imshow(error)
        axes[row_index, 3].set_title(f"Error map\nBF1 {float(metrics['corrupted_boundary_f1']):.3f}; stability {float(metrics['prediction_dice']):.3f}", fontsize=8)
        axes[row_index, 2].axis("off")
        axes[row_index, 3].axis("off")
    figure.suptitle(f"{sample.sample_id} · {corruption_module.CORRUPTION_PROTOCOL[corruption]['display_name']} · paired robustness gallery", fontsize=14, y=0.995)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.975), h_pad=1.0, w_pad=0.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def build_galleries(
    selections: Mapping[str, Sequence[Mapping[str, Any]]],
    clean_samples: Sequence[CleanSample],
    per_image_rows: Sequence[Mapping[str, Any]],
    galleries_dir: Path,
    *,
    model: nn.Module | None = None,
    device: torch.device | None = None,
    samples_by_id: Mapping[str, Any] | None = None,
    batch_size: int = 8,
    num_workers: int = 0,
) -> tuple[list[JsonDict], list[JsonDict], JsonDict]:
    """Render only selected gallery cases and return manifest/runtime records."""
    galleries_dir.mkdir(parents=True, exist_ok=True)
    by_id = {sample.sample_id: sample for sample in clean_samples}
    row_by_key = {(str(row["sample_id"]), str(row["corruption"]), int(row["severity"])): row for row in per_image_rows}
    gallery_entries: list[JsonDict] = []
    manifest_rows: list[JsonDict] = []
    runtime: JsonDict = {"selected_case_count": 0, "additional_inference_performed": False, "inference_time_seconds": 0.0, "peak_gpu_memory_mb": None}
    reason = _gallery_error_reason(clean_samples, model, device)
    unique_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for category, category_rows in selections.items():
        for selected in category_rows:
            pair = (str(selected.get("sample_id")), str(selected.get("corruption")))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                unique_pairs.append(pair)
    if reason is not None:
        for category, category_rows in selections.items():
            title = str(category_rows[0].get("title", category)) if category_rows else category.replace("_", " ").title()
            selection_reason = str(category_rows[0].get("selection_reason", "No eligible case")) if category_rows else "No eligible case"
            gallery_entries.append(_empty_gallery_entry(category, title, selection_reason, reason if category_rows else "No eligible rows matched the category."))
            for selected in category_rows or ({"sample_id": "", "corruption": "", "severity": "", "selection_reason": selection_reason},):
                manifest_rows.append({
                    "gallery_id": category, "title": title, "corruption": selected.get("corruption", ""), "sample_id": selected.get("sample_id", ""), "severity": selected.get("severity", ""),
                    "selection_reason": selected.get("selection_reason", selection_reason), "figure_path": "", "maps_path": "", "images_available": False, "inference_performed": False, "empty_reason": reason if category_rows else "No eligible rows matched the category.",
                })
        return gallery_entries, manifest_rows, runtime
    if samples_by_id is None:
        raise SegmentationRobustnessError("samples_by_id is required when gallery inference is enabled.")
    # Batch all selected sample IDs for each corruption and severity.  This is
    # the only extra inference beyond the 6*5 full-Test condition passes.
    gallery_maps: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
    for corruption in CORRUPTION_ORDER:
        pair_ids = sorted(sample_id for sample_id, name in unique_pairs if name == corruption)
        if not pair_ids:
            continue
        selected_samples = [by_id[sample_id] for sample_id in pair_ids]
        for severity in SEVERITY_LEVELS:
            images = np.stack([
                corruption_module.apply_corruption(
                    np.asarray(by_id[sample_id].image, dtype=np.float32), corruption, severity, sample_id=sample_id
                ) for sample_id in pair_ids
            ]).astype(np.float32)
            targets = np.stack([by_id[sample_id].target for sample_id in pair_ids]).astype(bool)
            dataset = CorruptedTestDataset(selected_samples if all(hasattr(item, "split") for item in selected_samples) else [samples_by_id[sample_id] for sample_id in pair_ids], images, targets)
            started = time.perf_counter()
            records, inference_runtime = phase12_module.run_test_inference(
                model,
                dataset,
                {str(sample.sample_id): sample for sample in dataset.samples},
                device,
                batch_size=batch_size,
                num_workers=num_workers,
                seed=corruption_module.NOISE_SEED + severity,
            )
            runtime["inference_time_seconds"] += float(inference_runtime.get("inference_time_seconds", time.perf_counter() - started))
            if inference_runtime.get("peak_gpu_memory_mb") is not None:
                runtime["peak_gpu_memory_mb"] = max(float(runtime.get("peak_gpu_memory_mb") or 0.0), float(inference_runtime["peak_gpu_memory_mb"]))
            runtime["additional_inference_performed"] = True
            for sample_id, image, record in zip(pair_ids, images, records):
                gallery_maps[(sample_id, corruption, severity)] = (image.copy(), record.probability.copy())
    runtime["selected_case_count"] = len(unique_pairs)
    # Build one composite and one selected-only numerical map archive per pair.
    pair_paths: dict[tuple[str, str], tuple[str, str]] = {}
    for sample_id, corruption in unique_pairs:
        sample = by_id[sample_id]
        images = {severity: gallery_maps[(sample_id, corruption, severity)][0] for severity in SEVERITY_LEVELS}
        probabilities = {severity: gallery_maps[(sample_id, corruption, severity)][1] for severity in SEVERITY_LEVELS}
        metrics = {severity: row_by_key[(sample_id, corruption, severity)] for severity in SEVERITY_LEVELS}
        safe_id = "".join(character if character.isalnum() or character in "-_" else "_" for character in sample_id)
        figure_relative = f"galleries/{corruption}_{safe_id}.png"
        map_relative = f"galleries/maps/{corruption}_{safe_id}.npz"
        figure_path = galleries_dir.parent / figure_relative
        map_path = galleries_dir.parent / map_relative
        _render_gallery_figure(figure_path, sample=sample, corruption=corruption, corrupted_images=images, corrupted_probabilities=probabilities, row_metrics=metrics)
        map_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            map_path,
            sample_id=np.asarray([sample_id], dtype="<U256"),
            corruption=np.asarray([corruption], dtype="<U64"),
            clean_probability=sample.probability.astype(np.float32),
            clean_prediction=sample.prediction.astype(np.uint8),
            ground_truth=sample.target.astype(np.uint8),
            corrupted_images=np.stack([images[severity] for severity in SEVERITY_LEVELS]).astype(np.float32),
            corrupted_probability_maps=np.stack([probabilities[severity] for severity in SEVERITY_LEVELS]).astype(np.float32),
            corrupted_prediction_masks=np.stack([probabilities[severity] >= LOCKED_THRESHOLD for severity in SEVERITY_LEVELS]).astype(np.uint8),
        )
        pair_paths[(sample_id, corruption)] = (figure_relative, map_relative)
    for category, category_rows in selections.items():
        title = str(category_rows[0].get("title", category)) if category_rows else category.replace("_", " ").title()
        valid_rows: list[JsonDict] = []
        for selected in category_rows:
            pair = (str(selected["sample_id"]), str(selected["corruption"]))
            paths = pair_paths.get(pair)
            if paths is None:
                continue
            valid_rows.append(dict(selected) | {"figure_path": paths[0], "maps_path": paths[1]})
            manifest_rows.append({
                "gallery_id": category, "title": title, "corruption": selected["corruption"], "sample_id": selected["sample_id"], "severity": selected["severity"],
                "selection_reason": selected["selection_reason"], "figure_path": paths[0], "maps_path": paths[1], "images_available": True, "inference_performed": True, "empty_reason": "",
            })
        if valid_rows:
            gallery_entries.append({
                "gallery_id": category, "title": title, "sample_count": len(valid_rows), "selection_reason": str(valid_rows[0]["selection_reason"]),
                "paths": sorted({str(item["figure_path"]) for item in valid_rows}), "maps_paths": sorted({str(item["maps_path"]) for item in valid_rows}),
                "images_available": True, "inference_performed": True,
            })
        else:
            empty_reason = "No selected pair was renderable after deterministic selection."
            gallery_entries.append(_empty_gallery_entry(category, title, "No renderable selected case", empty_reason))
            if not category_rows:
                manifest_rows.append({"gallery_id": category, "title": title, "corruption": "", "sample_id": "", "severity": "", "selection_reason": "No eligible rows matched the category.", "figure_path": "", "maps_path": "", "images_available": False, "inference_performed": False, "empty_reason": empty_reason})
    return gallery_entries, manifest_rows, runtime


# ---------------------------------------------------------------------------
# Integrity, web assets, report, and orchestration
# ---------------------------------------------------------------------------


def _validate_clean_input_alignment(clean_samples: Sequence[CleanSample], phase12_bundle: Any) -> bool:
    ids = tuple(sample.sample_id for sample in clean_samples)
    return ids == tuple(phase12_bundle.prediction.sample_ids) and len(ids) == len(set(ids))


def build_integrity_checks(
    *,
    output_absent_before_run: bool,
    phase12_bundle: Any,
    phase13_bundle: Phase13Bundle,
    clean_samples: Sequence[CleanSample],
    condition_rows: Sequence[Mapping[str, Any]],
    per_image_rows: Sequence[Mapping[str, Any]],
    source_inventory_before: Mapping[str, Any],
    source_inventory_after: Mapping[str, Any],
    pair_inventory_before: Mapping[str, Any] | None,
    pair_inventory_after: Mapping[str, Any] | None,
    checkpoint_fingerprint: Mapping[str, Any] | None,
    runtime: Mapping[str, Any],
    expected_condition_count: int,
    manifest_test_ids: Sequence[str] | None,
    corruption_determinism_validated: bool,
    corruption_output_validated: bool,
    report_only_regeneration_supported: bool = True,
) -> JsonDict:
    phase12_ids = tuple(str(value) for value in phase12_bundle.prediction.sample_ids)
    clean_ids = tuple(sample.sample_id for sample in clean_samples)
    observed_condition_ids = {(str(row["corruption"]), int(row["severity"])) for row in per_image_rows}
    expected_condition_ids = {(name, level) for name in CORRUPTION_ORDER for level in SEVERITY_LEVELS}
    condition_alignment = all(
        tuple(str(row["sample_id"]) for row in per_image_rows if str(row.get("corruption")) == name and int(row.get("severity")) == level) == phase12_ids
        for name, level in expected_condition_ids
    )
    source_unchanged = dict(source_inventory_before) == dict(source_inventory_after)
    pair_unchanged = pair_inventory_before is None or pair_inventory_after is None or dict(pair_inventory_before) == dict(pair_inventory_after)
    relative_undefined_correct = all(row.get("relative_dice_drop") is not None or float(row.get("clean_dice", 0.0)) == 0.0 for row in per_image_rows)
    checks: JsonDict = {
        "schema_version": "1.0",
        "phase": PHASE,
        "output_directory_absent_before_run": output_absent_before_run,
        "selected_model_id": SELECTED_MODEL_ID,
        "selected_threshold": LOCKED_THRESHOLD,
        "checkpoint_fingerprint_verified": checkpoint_fingerprint is not None,
        "checkpoint_fingerprint": None if checkpoint_fingerprint is None else dict(checkpoint_fingerprint),
        "phase12_artifact_integrity_passed": phase12_bundle.integrity.get("overall_pass") is True and phase12_bundle.summary.get("integrity_checks_pass") is True,
        "phase13_artifact_integrity_passed": phase13_bundle.integrity.get("overall_pass") is True and phase13_bundle.summary.get("integrity_checks_pass") is True,
        "phase12_test_sample_ids": list(phase12_ids),
        "phase13_test_sample_ids_align": tuple(str(row["sample_id"]) for row in phase13_bundle.per_image_rows) == phase12_ids,
        "manifest_test_sample_ids_align": manifest_test_ids is None or tuple(manifest_test_ids) == phase12_ids,
        "test_only_sample_selection": manifest_test_ids is None or len(tuple(manifest_test_ids)) == len(phase12_ids),
        "test_sample_count": len(phase12_ids),
        "test_sample_ids_unique": len(phase12_ids) == len(set(phase12_ids)),
        "clean_baseline_reused": True,
        "clean_inference_performed": False,
        "clean_prediction_artifact_reused": True,
        "condition_count": len(condition_rows),
        "expected_condition_count": expected_condition_count,
        "condition_count_matches": len(condition_rows) == expected_condition_count,
        "per_image_row_count": len(per_image_rows),
        "expected_per_image_row_count": len(phase12_ids) * expected_condition_count,
        "condition_sample_count_matches": len(per_image_rows) == len(phase12_ids) * expected_condition_count,
        "expected_condition_ids_present": observed_condition_ids == expected_condition_ids,
        "paired_sample_id_alignment": clean_ids == phase12_ids and condition_alignment,
        "ground_truth_unchanged": all(np.array_equal(sample.target, phase12_bundle.prediction.ground_truth_masks[index]) for index, sample in enumerate(clean_samples)),
        "corruption_protocol_validated": True,
        "corruption_determinism_validated": corruption_determinism_validated,
        "corruption_output_shape_and_range_validated": corruption_output_validated,
        "undefined_relative_drop_handled": relative_undefined_correct,
        "source_artifacts_modified": not source_unchanged or not pair_unchanged,
        "source_artifacts_unchanged": source_unchanged and pair_unchanged,
        "source_inventory_before": dict(source_inventory_before),
        "source_inventory_after": dict(source_inventory_after),
        "pair_inventory_before": None if pair_inventory_before is None else dict(pair_inventory_before),
        "pair_inventory_after": None if pair_inventory_after is None else dict(pair_inventory_after),
        "inference_runtime": dict(runtime),
        "retraining_performed": False,
        "test_based_model_selection_performed": False,
        "threshold_optimization_performed": False,
        "calibration_fitting_performed": False,
        "report_only_regeneration_supported": report_only_regeneration_supported,
        "warnings": [
            "Synthetic corruptions do not physically reproduce MRI acquisition artifacts.",
            "Entropy is a deterministic predictive-ambiguity proxy, not epistemic or Bayesian uncertainty.",
            "HD95 and ASSD are pixel distances without physical spacing metadata.",
            "Robustness values are post-hoc Test analysis and must not define model selection or an operating threshold.",
        ],
    }
    checks["overall_pass"] = bool(
        output_absent_before_run
        and checks["selected_model_id"] == SELECTED_MODEL_ID
        and abs(float(checks["selected_threshold"]) - LOCKED_THRESHOLD) <= 1e-12
        and checks["checkpoint_fingerprint_verified"]
        and checks["phase12_artifact_integrity_passed"]
        and checks["phase13_artifact_integrity_passed"]
        and checks["phase13_test_sample_ids_align"]
        and checks["manifest_test_sample_ids_align"]
        and checks["test_only_sample_selection"]
        and checks["test_sample_ids_unique"]
        and checks["clean_baseline_reused"]
        and not checks["clean_inference_performed"]
        and checks["condition_count_matches"]
        and checks["condition_sample_count_matches"]
        and checks["expected_condition_ids_present"]
        and checks["paired_sample_id_alignment"]
        and checks["ground_truth_unchanged"]
        and checks["corruption_protocol_validated"]
        and checks["corruption_determinism_validated"]
        and checks["corruption_output_shape_and_range_validated"]
        and checks["undefined_relative_drop_handled"]
        and checks["source_artifacts_unchanged"]
        and checks["retraining_performed"] is False
        and checks["test_based_model_selection_performed"] is False
        and checks["threshold_optimization_performed"] is False
        and checks["calibration_fitting_performed"] is False
    )
    return checks


def _build_web_assets(staging: Path, result: RobustnessResult, summary: Mapping[str, Any], gallery_manifest: Sequence[Mapping[str, Any]], figure_paths: Sequence[str]) -> None:
    web = staging / "web_assets"
    web.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(web / "corruption_definitions.json", corruption_module.protocol_json())
    _write_json_atomic(web / "severity_settings.json", {"severity_levels": list(SEVERITY_LEVELS), "corruptions": {name: list(corruption_module.CORRUPTION_PROTOCOL[name]["levels"]) for name in CORRUPTION_ORDER}})
    _write_json_atomic(web / "robustness_summary.json", {"schema_version": "1.0", "phase": PHASE, "summary": summary})
    _write_json_atomic(web / "performance_curves.json", {"schema_version": "1.0", "rows": list(result.condition_rows)})
    _write_json_atomic(web / "classwise_results.json", {"schema_version": "1.0", "rows": list(result.classwise_rows), "class_corruption": list(result.class_corruption_rows)})
    _write_json_atomic(web / "sizewise_results.json", {"schema_version": "1.0", "rows": list(result.sizewise_rows), "size_corruption": list(result.size_corruption_rows)})
    _write_json_atomic(web / "gallery_manifest.json", {"schema_version": "1.0", "rows": list(gallery_manifest)})
    _write_json_atomic(web / "figure_manifest.json", {"schema_version": "1.0", "figures": list(figure_paths)})
    _write_json_atomic(web / "asset_manifest.json", {
        "schema_version": "1.0", "phase": PHASE, "contains_full_probability_maps": False, "contains_all_corrupted_images": False,
        "description": "Lightweight web assets. Full condition probability maps are not copied; gallery maps contain selected cases only.",
        "assets": ["corruption_definitions.json", "severity_settings.json", "robustness_summary.json", "performance_curves.json", "classwise_results.json", "sizewise_results.json", "gallery_manifest.json", "figure_manifest.json"],
    })


def _safe_report_asset(bundle_root: Path, reference: str, suffix: str | None = None) -> Path:
    raw = PurePosixPath(reference)
    if raw.is_absolute() or not raw.parts or any(part in {"", ".", ".."} for part in raw.parts):
        raise SegmentationRobustnessError(f"Unsafe report asset reference: {reference}")
    candidate = (bundle_root / Path(*raw.parts)).resolve()
    try:
        candidate.relative_to(bundle_root.resolve())
    except ValueError as exception:
        raise SegmentationRobustnessError(f"Report asset escapes bundle: {reference}") from exception
    if not candidate.is_file() or candidate.is_symlink():
        raise SegmentationRobustnessError(f"Report asset is missing or unsafe: {reference}")
    if suffix is not None and candidate.suffix.casefold() != suffix.casefold():
        raise SegmentationRobustnessError(f"Report asset has unexpected suffix: {reference}")
    return candidate


def _display_value(value: Any) -> str:
    if value in (None, ""):
        return "undefined"
    if isinstance(value, bool):
        return "yes" if value else "no"
    try:
        parsed = float(value)
        if math.isfinite(parsed):
            return f"{parsed:.4f}"
    except (TypeError, ValueError):
        pass
    return str(value)


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    head = "".join(f"<th>{html.escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(_display_value(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_report(summary: Mapping[str, Any], bundle_root: Path) -> str:
    """Render an asset-linked HTML report with no Base64 image duplication."""
    figure_cards: list[str] = []
    for reference in summary.get("figures", []):
        reference_text = str(reference)
        _safe_report_asset(bundle_root, reference_text, ".png") if reference_text.endswith(".png") else _safe_report_asset(bundle_root, reference_text)
        if reference_text.endswith(".png"):
            figure_cards.append(f'<article class="figure-card"><h3>{html.escape(Path(reference_text).stem.replace("_", " ").title())}</h3><img src="{html.escape(reference_text, quote=True)}" alt="{html.escape(reference_text, quote=True)}"></article>')
    gallery_cards: list[str] = []
    for gallery in summary.get("galleries", []):
        item = _mapping(gallery, "gallery entry")
        paths = [str(path) for path in item.get("paths", [])]
        for path in paths:
            _safe_report_asset(bundle_root, path, ".png")
        images = "".join(f'<img src="{html.escape(path, quote=True)}" alt="{html.escape(path, quote=True)}">' for path in paths)
        gallery_cards.append(f'<article class="gallery-card"><h3>{html.escape(str(item.get("title", item.get("gallery_id", "Gallery"))))}</h3><p>{int(item.get("sample_count", 0))} selected. {html.escape(str(item.get("selection_reason", "")))} {html.escape(str(item.get("empty_message", "")))}</p>{images}</article>')
    clean = _mapping(summary.get("clean_baseline", {}), "summary.clean_baseline")
    worst_corruption = summary.get("worst_performing_corruption") or {}
    worst_severity = summary.get("worst_performing_severity") or {}
    metrics = [
        ("Clean mean Dice", _display_value(clean.get("mean_clean_dice"))),
        ("Mean corrupted Dice across conditions", _display_value(summary.get("mean_corrupted_dice_across_conditions"))),
        ("Worst corruption", str(worst_corruption.get("corruption", "undefined"))),
        ("Worst severity", str(worst_severity.get("severity", "undefined"))),
        ("Test samples", str(summary.get("test_sample_count", "undefined"))),
        ("Conditions", str(summary.get("condition_count", "undefined"))),
    ]
    metric_html = "".join(f'<article class="metric"><strong>{html.escape(value)}</strong><span>{html.escape(label)}</span></article>' for label, value in metrics)
    condition_rows = summary.get("performance_curves", [])
    condition_table = _html_table(
        ("Corruption", "Severity", "Mean Dice", "Dice drop", "Dice retention", "Empty rate change"),
        [[row.get("corruption"), row.get("severity"), _display_value(row.get("mean_corrupted_dice")), _display_value(row.get("mean_dice_drop")), _display_value(row.get("dice_retention")), _display_value(row.get("empty_prediction_rate_change"))] for row in condition_rows],
    )
    class_rows = summary.get("class_robustness_ranking", [])
    class_table = _html_table(("Rank", "Class", "Retention", "Mean Dice drop", "N"), [[row.get("rank"), CLASS_DISPLAY_NAMES.get(str(row.get("class_label")), row.get("class_label")), _display_value(row.get("normalized_dice_retention")), _display_value(row.get("mean_dice_drop")), row.get("sample_count")] for row in class_rows])
    integrity = html.escape(json.dumps(_json_safe(summary.get("evaluation_integrity_checks", {})), ensure_ascii=False, indent=2), quote=False)
    limitations = " ".join(str(item) for item in summary.get("known_limitations", []))
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroScope-AI · Phase 14 Segmentation Robustness</title>
<style>
:root {{ --navy:#071b35; --teal:#0f766e; --blue:#2563eb; --bg:#f5f8fc; --panel:#fff; --line:#d9e3ed; --muted:#64748b; --amber:#ea580c; }}
* {{ box-sizing:border-box; }} body {{ margin:0; overflow-x:hidden; color:#17263d; background:var(--bg); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }}
header {{ padding:34px max(24px,calc((100vw - 1500px)/2)); color:#fff; background:linear-gradient(120deg,#071b35,#123a5e 60%,#0f766e); border-bottom:4px solid #30b4ac; }} h1 {{ margin:0; font-size:31px; }} header p {{ max-width:1150px; color:#dce9f3; }} main {{ max-width:1500px; margin:auto; padding:26px; }} section {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; box-shadow:0 4px 18px rgba(8,35,63,.06); padding:18px; margin:20px 0; min-width:0; max-width:100%; }} h2 {{ color:var(--navy); margin:0 0 9px; }} h3 {{ color:#23405e; margin:8px 0; font-size:16px; }} .notice {{ border-left:5px solid var(--amber); color:#6f4208; }} .metric-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; }} .metric {{ border:1px solid var(--line); border-radius:12px; padding:14px; }} .metric strong {{ display:block; color:var(--navy); font-size:24px; overflow-wrap:anywhere; }} .metric span {{ color:var(--muted); font-size:12px; }} .figure-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; align-items:start; min-width:0; max-width:100%; }} .figure-card,.gallery-card {{ min-width:0; max-width:100%; overflow:hidden; border:1px solid var(--line); border-radius:12px; padding:10px; background:#fff; }} .figure-card img,.gallery-card img {{ display:block; width:100%; max-width:100%; height:auto; object-fit:contain; border-radius:8px; margin:6px 0; }} table {{ width:100%; border-collapse:collapse; font-size:13px; table-layout:fixed; min-width:0; max-width:100%; }} th,td {{ border:1px solid var(--line); padding:7px 8px; text-align:left; vertical-align:top; overflow-wrap:anywhere; word-break:break-word; }} th {{ background:#eef4f9; color:var(--navy); }} pre {{ max-height:520px; overflow:auto; background:#f8fafc; border:1px solid var(--line); border-radius:10px; padding:13px; font-size:12px; white-space:pre-wrap; overflow-wrap:anywhere; }} .gallery-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }} .pass {{ color:#0f766e; font-weight:700; }} code {{ overflow-wrap:anywhere; }} @media (max-width:900px) {{ .figure-grid,.gallery-grid {{ grid-template-columns:minmax(0,1fr); }} main {{ padding:18px; }} }} @media (max-width:480px) {{ main {{ padding:12px; }} section {{ padding:13px; }} }}
</style></head><body>
<header><h1>NeuroScope-AI · Phase 14 Segmentation Robustness Analysis</h1><p>Paired post-hoc stress testing of the fixed Phase 12 S06 segmentation model. Clean predictions are reused from the Phase 12 artifact. Each condition applies one synthetic image-quality corruption before inference and leaves the ground-truth mask unchanged.</p></header>
<main>
<section class="notice"><strong>Interpretation boundary.</strong> These transformations are synthetic stress tests, not physical MRI acquisition simulations. Brightness and contrast cover decreasing directions only. Entropy is a deterministic predictive-ambiguity proxy, not epistemic, aleatoric, or Bayesian uncertainty. This Test analysis does not select a model, optimize threshold, fit calibration, or set an operating threshold.</section>
<section><h2>Locked source</h2><div class="metric-grid"><article class="metric"><strong>{html.escape(str(summary.get("selected_model_id", SELECTED_MODEL_ID)))}</strong><span>Selected model</span></article><article class="metric"><strong>{html.escape(str(summary.get("selected_threshold", LOCKED_THRESHOLD)))}</strong><span>Locked threshold</span></article><article class="metric"><strong>{html.escape(str(summary.get("test_sample_count", "n/a")))}</strong><span>Test samples</span></article><article class="metric"><strong class="pass">{html.escape(str(summary.get("evaluation_integrity_checks", {}).get("overall_pass", "n/a")))}</strong><span>Integrity checks passed</span></article></div><p><code>clean_inference = false</code>, <code>retraining = false</code>, <code>threshold_optimization = false</code>, <code>calibration_fitting = false</code>.</p></section>
<section><h2>Robustness summary</h2><div class="metric-grid">{metric_html}</div></section>
<section><h2>Condition metrics</h2>{condition_table}</section>
<section><h2>Class robustness ranking</h2>{class_table}</section>
<section><h2>Figures</h2><div class="figure-grid">{''.join(figure_cards)}</div><p>PNG and SVG figures are referenced as relative assets. No Base64 image data is embedded in this report.</p></section>
<section><h2>MRI robustness galleries</h2><div class="gallery-grid">{''.join(gallery_cards)}</div><p>Gallery selection is retrospective and capped at {MAX_GALLERY_CASES} cases per category. Empty categories record their reason rather than failing the analysis.</p></section>
<section><h2>Integrity and reproducibility</h2><pre>{integrity}</pre></section>
<section><h2>Known limitations</h2><p>{html.escape(limitations)}</p></section>
</main></body></html>'''


def regenerate_report(output_dir: Path) -> Path:
    """Regenerate only robustness_report.html without source access or inference."""
    output = _safe_output_path(output_dir, existing=True)
    summary = _read_json(output / "robustness_summary.json", "existing robustness_summary.json")
    config = _read_json(output / "robustness_config.json", "existing robustness_config.json")
    integrity = _read_json(output / "evaluation_integrity_checks.json", "existing Phase 14 integrity checks")
    if summary.get("report_version") != REPORT_VERSION or config.get("report_version") != REPORT_VERSION:
        raise SegmentationRobustnessError("Existing output is not a Phase 14 robustness bundle.")
    if summary.get("status") != "completed_robustness_analysis" or integrity.get("overall_pass") is not True:
        raise SegmentationRobustnessError("Existing Phase 14 output is not a completed passing bundle.")
    before = _bundle_non_report_inventory(output)
    report_path = output / "robustness_report.html"
    _write_text_atomic(report_path, render_report(summary, output))
    after = _bundle_non_report_inventory(output)
    if before != after:
        raise SegmentationRobustnessError("Report-only regeneration changed a non-report artifact.")
    return report_path


def _load_clean_preprocessed_inputs(manifest: Any, pairs_root: Path, expected_targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, Mapping[str, JsonDict]]:
    dataset = phase12_module.FinalTestSegmentationDataset(manifest.samples_by_split["Test"], pairs_root)
    images: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for index, sample in enumerate(dataset.samples):
        image_tensor, target_tensor, sample_id, class_label, _ = dataset[index]
        if str(sample_id) != sample.sample_id or str(class_label) != sample.class_label:
            raise SegmentationRobustnessError(f"Phase 12 preprocessing metadata mismatch for {sample.sample_id}.")
        image = image_tensor.detach().cpu().numpy()[0].astype(np.float32, copy=True)
        target = target_tensor.detach().cpu().numpy()[0] >= 0.5
        if not np.array_equal(target, expected_targets[index]):
            raise SegmentationRobustnessError(f"Ground-truth mask changed between Phase 12 artifact and source pair for {sample.sample_id}.")
        images.append(image)
        targets.append(target)
    image_array = np.stack(images).astype(np.float32)
    target_array = np.stack(targets).astype(bool)
    pair_inventory = phase12_module.resolve_test_pair_inventory(manifest, pairs_root)[1]
    return image_array, target_array, pair_inventory


def _generate_corrupted_images(clean_samples: Sequence[CleanSample], corruption: str, severity: int) -> np.ndarray:
    images: list[np.ndarray] = []
    for sample in clean_samples:
        if sample.image is None:
            raise SegmentationRobustnessError("Corruption inference requires preprocessed clean MRI images.")
        images.append(corruption_module.apply_corruption(sample.image, corruption, severity, sample_id=sample.sample_id))
    output = np.stack(images).astype(np.float32)
    if output.shape != (len(clean_samples), COMMON_RESOLUTION, COMMON_RESOLUTION) or not np.isfinite(output).all() or np.any(output < 0) or np.any(output > 1):
        raise SegmentationRobustnessError("Corrupted image batch failed shape/range validation.")
    return output


def _run_condition_inference(
    model: nn.Module,
    device: torch.device,
    clean_samples: Sequence[CleanSample],
    samples_by_id: Mapping[str, Any],
    corruption: str,
    severity: int,
    *,
    batch_size: int,
    num_workers: int,
) -> tuple[np.ndarray, JsonDict]:
    images = _generate_corrupted_images(clean_samples, corruption, severity)
    targets = np.stack([sample.target for sample in clean_samples]).astype(bool)
    dataset = CorruptedTestDataset([samples_by_id[sample.sample_id] for sample in clean_samples], images, targets)
    records, runtime = phase12_module.run_test_inference(
        model,
        dataset,
        samples_by_id,
        device,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=corruption_module.NOISE_SEED + severity,
    )
    ordered = tuple(record.sample.sample_id for record in records)
    if ordered != tuple(sample.sample_id for sample in clean_samples):
        raise SegmentationRobustnessError(f"Corrupted inference order changed for {corruption} severity {severity}.")
    probabilities = np.stack([record.probability for record in records]).astype(np.float32)
    return probabilities, runtime


def _build_config(
    args: argparse.Namespace,
    phase12_bundle: Any,
    phase13_bundle: Phase13Bundle,
    manifest: Any,
    checkpoint_fingerprint: Mapping[str, Any],
    runtime: Mapping[str, Any],
    gallery_entries: Sequence[Mapping[str, Any]],
    source_inventory_before: Mapping[str, Any],
) -> JsonDict:
    return {
        "schema_version": "1.0",
        "phase": PHASE,
        "report_version": REPORT_VERSION,
        "created_at_utc": utc_now(),
        "cli": _json_safe(vars(args)),
        "source_phase12_bundle": _relative(phase12_bundle.root),
        "source_phase13_bundle": _relative(phase13_bundle.root),
        "source_phase12_report_version": phase12_bundle.config.get("report_version"),
        "source_phase13_report_version": phase13_bundle.config.get("report_version"),
        "phase12_artifact_fingerprint_count": len(phase12_bundle.source_inventory_before),
        "phase13_artifact_fingerprint_count": len(phase13_bundle.source_inventory_before),
        "selected_model_id": SELECTED_MODEL_ID,
        "selected_threshold": LOCKED_THRESHOLD,
        "checkpoint_fingerprint": dict(checkpoint_fingerprint),
        "manifest_directory": _relative(manifest.directory),
        "manifest_fingerprints": dict(manifest.fingerprints),
        "manifest_split_counts": dict(manifest.split_counts),
        "test_sample_count": len(phase12_bundle.prediction.sample_ids),
        "test_sample_ids": list(phase12_bundle.prediction.sample_ids),
        "test_sample_ids_sha256": _path_hash(phase12_bundle.prediction.sample_ids),
        "train_derived_size_bin_definition": dict(manifest.size_bin_definition),
        "clean_baseline_reuse": {
            "phase12_prediction_file": "predictions/test_predictions.npz",
            "phase12_prediction_metadata": "predictions/prediction_metadata.json",
            "clean_reinference_performed": False,
            "stored_prediction_masks_authoritative": True,
            "ground_truth_mask_changed": False,
        },
        "preprocessing": {
            "grayscale": True,
            "input_intensity_range": [0.0, 1.0],
            "image_resize": {"size": [COMMON_RESOLUTION, COMMON_RESOLUTION], "interpolation": "bilinear_antialias"},
            "mask_resize": {"size": [COMMON_RESOLUTION, COMMON_RESOLUTION], "interpolation": "nearest_neighbor"},
            "augmentation": False,
            "metric_resolution": [COMMON_RESOLUTION, COMMON_RESOLUTION],
        },
        "corruption_protocol": corruption_module.protocol_json(),
        "entropy_protocol": {
            "definition_reused_from": "Phase 13",
            "formula": "H(p) = -p log2(p) - (1-p) log2(1-p)",
            "interpretation": "normalized deterministic predictive ambiguity proxy; not epistemic or Bayesian uncertainty",
            "boundary_band_width_pixels": int(_phase13_uncertainty_setting(phase13_bundle, "boundary_band_width_pixels", BOUNDARY_BAND_WIDTH_PIXELS)),
            "high_entropy_percentile": float(_phase13_uncertainty_setting(phase13_bundle, "high_entropy_percentile", HIGH_ENTROPY_PERCENTILE)),
        },
        "metric_protocol": {
            "threshold": LOCKED_THRESHOLD,
            "empty_mask_policy": "Phase 12 policy reused; both empty Dice/IoU=1, one-sided empty=0, undefined distance metrics remain null",
            "boundary_policy": "Phase 12 pixel-space Boundary F1/HD95/ASSD with one-pixel tolerance",
            "relative_drop_zero_clean_policy": "null with relative_dice_drop_defined=false and reason clean_metric_zero",
            "comparison_unit": "sample_id-paired clean versus corrupted prediction",
        },
        "runtime": dict(runtime),
        "gallery": {"max_cases_per_category": MAX_GALLERY_CASES, "entries": [dict(entry) for entry in gallery_entries], "selected_case_inference_only": True},
        "source_inventory_before": dict(source_inventory_before),
        "post_hoc_scope": {
            "test_based_analysis": True,
            "retraining_performed": False,
            "test_based_model_selection_performed": False,
            "threshold_optimization_performed": False,
            "calibration_fitting_performed": False,
            "operating_threshold_decision_performed": False,
        },
    }


def _manifest_fingerprint_inventory(manifest: Any) -> Mapping[str, JsonDict]:
    paths = {
        "active_manifest": manifest.directory / segmentation_eda.ACTIVE_MANIFEST_FILENAME,
        "final_manifest": manifest.directory / segmentation_eda.FINAL_MANIFEST_FILENAME,
        "exclusions": manifest.directory / segmentation_eda.EXCLUSIONS_FILENAME,
        "manifest_summary": manifest.directory / segmentation_eda.MANIFEST_SUMMARY_FILENAME,
    }
    return {name: _fingerprint(path, f"Phase 14 manifest artifact {name}") for name, path in paths.items()}


def _run_analysis_from_loaded_inputs(
    args: argparse.Namespace,
    phase12_bundle: Any,
    phase13_bundle: Phase13Bundle,
    *,
    lock: Any,
    manifest: Any,
    pair_inventory_before: Mapping[str, Any],
    clean_images: np.ndarray,
) -> Path:
    output = _safe_output_path(args.output_dir, existing=False)
    output_absent_before_run = not output.exists()
    if tuple(manifest.test_ids) != tuple(phase12_bundle.prediction.sample_ids):
        raise SegmentationRobustnessError("Manifest Test IDs do not align with Phase 12 prediction artifact.")
    if clean_images.shape != phase12_bundle.prediction.ground_truth_masks.shape:
        raise SegmentationRobustnessError("Clean image geometry does not match Phase 12 prediction artifact.")
    clean_samples = build_clean_samples(phase12_bundle, phase13_bundle, clean_images=clean_images)
    if not clean_samples or clean_samples[0].image is None:
        raise SegmentationRobustnessError("At least one preprocessed clean Test image is required for robustness inference.")
    try:
        corruption_module.validate_determinism(clean_samples[0].sample_id, tuple(clean_samples[0].image.shape))
    except corruption_module.CorruptionValidationError as exception:
        raise SegmentationRobustnessError(f"Corruption determinism validation failed: {exception}") from exception
    corruption_determinism_validated = True
    corruption_output_validated = False
    samples_by_id = {sample.sample_id: sample for sample in manifest.samples_by_split["Test"]}
    device = torch.device("cuda") if torch.cuda.is_available() else None
    if device is None:
        raise SegmentationRobustnessError("CUDA is required for real Phase 14 corruption inference. Run synthetic tests locally instead.")
    model = phase12_module.load_s06_checkpoint(lock, manifest, device)
    rows: list[JsonDict] = []
    runtime: JsonDict = {
        "device": str(device), "model_eval_applied": True, "torch_inference_mode_applied": True, "cuda_fp16_autocast": True,
        "clean_inference_performed": False, "condition_inference_count": 0, "expected_condition_inference_count": len(CORRUPTION_ORDER) * len(SEVERITY_LEVELS),
        "inference_time_seconds": 0.0, "peak_gpu_memory_mb": None, "gallery_inference_time_seconds": 0.0, "gallery_peak_gpu_memory_mb": None,
    }
    try:
        boundary_width = int(_phase13_uncertainty_setting(phase13_bundle, "boundary_band_width_pixels", BOUNDARY_BAND_WIDTH_PIXELS))
        entropy_percentile = float(_phase13_uncertainty_setting(phase13_bundle, "high_entropy_percentile", HIGH_ENTROPY_PERCENTILE))
        for corruption in CORRUPTION_ORDER:
            for severity in SEVERITY_LEVELS:
                LOGGER.info("Phase 14 inference: corruption=%s severity=%s", corruption, severity)
                probabilities, condition_runtime = _run_condition_inference(
                    model, device, clean_samples, samples_by_id, corruption, severity,
                    batch_size=args.batch_size, num_workers=args.num_workers,
                )
                metadata = _condition_metadata(corruption, severity)
                rows.extend(
                    analyze_condition_rows(
                        clean_samples,
                        probabilities,
                        corruption=metadata["corruption"],
                        severity=metadata["severity"],
                        severity_value=metadata["severity_value"],
                        boundary_band_width_pixels=boundary_width,
                        high_entropy_percentile=entropy_percentile,
                    )
                )
                runtime["condition_inference_count"] += 1
                runtime["inference_time_seconds"] += float(condition_runtime.get("inference_time_seconds", 0.0))
                peak = condition_runtime.get("peak_gpu_memory_mb")
                if peak is not None:
                    runtime["peak_gpu_memory_mb"] = max(float(runtime.get("peak_gpu_memory_mb") or 0.0), float(peak))
                del probabilities
        corruption_output_validated = True
        result = aggregate_robustness_rows(rows)
        selections = select_gallery_cases(result.per_image_rows)
        gallery_root = Path(tempfile.mkdtemp(prefix="phase14_gallery_"))
        gallery_dir = gallery_root / "galleries"
        try:
            gallery_entries, gallery_manifest_rows, gallery_runtime = build_galleries(
                selections, clean_samples, result.per_image_rows, gallery_dir,
                model=model, device=device, samples_by_id=samples_by_id,
                batch_size=args.batch_size, num_workers=args.num_workers,
            )
            # Gallery files are generated below a temporary root and copied
            # into the normal staging directory below.
            source_inventory_before = {
                "phase12": dict(phase12_bundle.source_inventory_before),
                "phase13": dict(phase13_bundle.source_inventory_before),
                "manifest": dict(manifest.fingerprints),
                "checkpoint": dict(lock.checkpoint_fingerprint),
                "pairs": dict(pair_inventory_before),
            }
            pair_inventory_after = phase12_module.resolve_test_pair_inventory(manifest, Path(args.pairs_dir))[1]
            source_inventory_after = {
                "phase12": dict(_fingerprint_inventory(phase12_bundle.root, "Phase 12 source bundle")),
                "phase13": dict(_fingerprint_inventory(phase13_bundle.root, "Phase 13 source bundle")),
                "manifest": dict(_manifest_fingerprint_inventory(manifest)),
                "checkpoint": dict(phase12_module.verify_checkpoint_fingerprint(lock.checkpoint_path, lock.config["checkpoint_fingerprint"])),
                "pairs": dict(pair_inventory_after),
            }
            runtime["gallery_inference_time_seconds"] = gallery_runtime.get("inference_time_seconds", 0.0)
            runtime["gallery_peak_gpu_memory_mb"] = gallery_runtime.get("peak_gpu_memory_mb")
            integrity = build_integrity_checks(
                output_absent_before_run=output_absent_before_run and not output.exists(), phase12_bundle=phase12_bundle, phase13_bundle=phase13_bundle,
                clean_samples=clean_samples, condition_rows=result.condition_rows, per_image_rows=result.per_image_rows,
                source_inventory_before=source_inventory_before, source_inventory_after=source_inventory_after,
                pair_inventory_before=pair_inventory_before, pair_inventory_after=pair_inventory_after,
                checkpoint_fingerprint=lock.checkpoint_fingerprint, runtime=runtime,
                expected_condition_count=len(CORRUPTION_ORDER) * len(SEVERITY_LEVELS), manifest_test_ids=manifest.test_ids,
                corruption_determinism_validated=corruption_determinism_validated,
                corruption_output_validated=corruption_output_validated,
            )
            if not integrity["overall_pass"]:
                raise SegmentationRobustnessError("Phase 14 integrity checks failed; no completed bundle was published.", details=integrity)
            output.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=".robustness_analysis_v1_", dir=output.parent))
            try:
                figures_dir = staging / "figures"
                figures = make_figures(result, figures_dir)
                # Move selected gallery assets into staging while retaining
                # relative paths in the report.
                shutil.copytree(gallery_dir, staging / "galleries")
                config = _build_config(args, phase12_bundle, phase13_bundle, manifest, lock.checkpoint_fingerprint, runtime, gallery_entries, source_inventory_before)
                summary = dict(result.summary)
                summary.update({
                    "test_sample_ids": list(phase12_bundle.prediction.sample_ids),
                    "test_sample_ids_sha256": _path_hash(phase12_bundle.prediction.sample_ids),
                    "source_phase12_bundle": _relative(phase12_bundle.root),
                    "source_phase13_bundle": _relative(phase13_bundle.root),
                    "figures": figures,
                    "galleries": gallery_entries,
                    "gallery_manifest_rows": gallery_manifest_rows,
                    "evaluation_integrity_checks": integrity,
                    "integrity_checks_pass": bool(integrity["overall_pass"]),
                    "runtime": runtime,
                    "artifacts": ["robustness_config.json", "robustness_summary.json", "corruption_protocol.json", "per_image_robustness.csv", "corruption_severity_metrics.csv", "classwise_robustness.csv", "sizewise_robustness.csv", "class_corruption_metrics.csv", "size_corruption_metrics.csv", "prediction_stability.csv", "uncertainty_degradation.csv", "robustness_failure_cases.csv", "gallery_manifest.csv", "evaluation_integrity_checks.json", "robustness_report.html", "figures/", "galleries/", "web_assets/"],
                })
                _write_json_atomic(staging / "robustness_config.json", config)
                _write_json_atomic(staging / "robustness_summary.json", summary)
                _write_json_atomic(staging / "corruption_protocol.json", corruption_module.protocol_json())
                _write_csv_atomic(staging / "per_image_robustness.csv", PER_IMAGE_FIELDS, result.per_image_rows)
                _write_csv_atomic(staging / "corruption_severity_metrics.csv", CONDITION_FIELDS, result.condition_rows)
                _write_csv_atomic(staging / "classwise_robustness.csv", CLASSWISE_FIELDS, result.classwise_rows)
                _write_csv_atomic(staging / "sizewise_robustness.csv", SIZEWISE_FIELDS, result.sizewise_rows)
                _write_csv_atomic(staging / "class_corruption_metrics.csv", CLASS_CORRUPTION_FIELDS, result.class_corruption_rows)
                _write_csv_atomic(staging / "size_corruption_metrics.csv", SIZE_CORRUPTION_FIELDS, result.size_corruption_rows)
                _write_csv_atomic(staging / "prediction_stability.csv", STABILITY_FIELDS, result.stability_rows)
                _write_csv_atomic(staging / "uncertainty_degradation.csv", UNCERTAINTY_FIELDS, result.uncertainty_rows)
                _write_csv_atomic(staging / "robustness_failure_cases.csv", FAILURE_FIELDS, result.failure_rows)
                _write_csv_atomic(staging / "gallery_manifest.csv", GALLERY_MANIFEST_FIELDS, gallery_manifest_rows)
                _write_json_atomic(staging / "evaluation_integrity_checks.json", integrity)
                _build_web_assets(staging, result, summary, gallery_manifest_rows, figures)
                _write_text_atomic(staging / "robustness_report.html", render_report(summary, staging))
                expected_top_level = {"robustness_config.json", "robustness_summary.json", "corruption_protocol.json", "per_image_robustness.csv", "corruption_severity_metrics.csv", "classwise_robustness.csv", "sizewise_robustness.csv", "class_corruption_metrics.csv", "size_corruption_metrics.csv", "prediction_stability.csv", "uncertainty_degradation.csv", "robustness_failure_cases.csv", "gallery_manifest.csv", "evaluation_integrity_checks.json", "robustness_report.html", "figures", "galleries", "web_assets"}
                actual_top_level = {item.name for item in staging.iterdir()}
                if actual_top_level != expected_top_level:
                    raise SegmentationRobustnessError(f"Unexpected Phase 14 output set: expected={sorted(expected_top_level)}, found={sorted(actual_top_level)}")
                if output.exists():
                    raise SegmentationRobustnessError(f"Phase 14 output appeared during execution; refusing to overwrite: {output}")
                staging.replace(output)
                staging = Path()
            finally:
                if staging != Path():
                    shutil.rmtree(staging, ignore_errors=True)
        finally:
            shutil.rmtree(gallery_root, ignore_errors=True)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return output


def run_analysis(args: argparse.Namespace) -> Path:
    """Run the real SageMaker analysis; no local synthetic fallback is implicit."""
    corruption_module.validate_protocol()
    output = _safe_output_path(args.output_dir, existing=False)
    if args.batch_size < 1 or args.num_workers < 0:
        raise SegmentationRobustnessError("--batch-size must be positive and --num-workers nonnegative.")
    phase12_bundle = phase13_module.load_phase12_bundle(args.phase12_output_dir, expected_sample_count=None, expected_resolution=(COMMON_RESOLUTION, COMMON_RESOLUTION))
    validate_phase12_clean_baseline_artifacts(phase12_bundle)
    phase13_bundle = load_phase13_bundle(args.phase13_output_dir, phase12_bundle)
    lock = phase12_module.load_final_selection_lock(args.final_model_config)
    expected_manifest_fingerprints = lock.config.get("manifest_fingerprint")
    expected_counts = lock.summary.get("manifest", {}).get("split_counts") if isinstance(lock.summary.get("manifest"), Mapping) else None
    expected_size_definition = lock.config.get("train_derived_size_bin_definition")
    manifest = phase12_module.load_manifest_context(
        args.manifest_dir,
        expected_fingerprints=expected_manifest_fingerprints,
        expected_split_counts=expected_counts,
        expected_size_bin_definition=expected_size_definition,
    )
    if tuple(manifest.test_ids) != tuple(phase12_bundle.prediction.sample_ids):
        raise SegmentationRobustnessError("Test-only manifest selection does not align with Phase 12 artifact.")
    pairs_root, pair_inventory_before = phase12_module.resolve_test_pair_inventory(manifest, args.pairs_dir)
    clean_images, clean_targets, loaded_pair_inventory = _load_clean_preprocessed_inputs(manifest, pairs_root, phase12_bundle.prediction.ground_truth_masks)
    if loaded_pair_inventory != pair_inventory_before:
        raise SegmentationRobustnessError("Test pair inventory changed while loading clean preprocessing.")
    return _run_analysis_from_loaded_inputs(args, phase12_bundle, phase13_bundle, lock=lock, manifest=manifest, pair_inventory_before=pair_inventory_before, clean_images=clean_images)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 14 synthetic segmentation robustness analysis for the locked Phase 12 S06 model.")
    parser.add_argument("--phase12-output-dir", type=Path, default=DEFAULT_PHASE12_OUTPUT_DIR)
    parser.add_argument("--phase13-output-dir", type=Path, default=DEFAULT_PHASE13_OUTPUT_DIR)
    parser.add_argument("--final-model-config", type=Path, default=DEFAULT_FINAL_MODEL_CONFIG)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--pairs-dir", type=Path, default=DEFAULT_PAIRS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--report-only", action="store_true", help="Regenerate only robustness_report.html; never open raw data, checkpoint, model, or CUDA.")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative.")
    return args


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        if args.report_only:
            report = regenerate_report(args.output_dir)
            LOGGER.info("Phase 14 HTML report regenerated without inference: %s", report)
            return 0
        output = run_analysis(args)
    except (SegmentationRobustnessError, corruption_module.CorruptionValidationError, OSError, ValueError, RuntimeError, csv.Error, json.JSONDecodeError) as exception:
        if isinstance(exception, SegmentationRobustnessError) and exception.details:
            LOGGER.error("Phase 14 details: %s", json.dumps(_json_safe(exception.details), ensure_ascii=False, indent=2))
        LOGGER.error("Phase 14 Segmentation Robustness Analysis did not complete: %s", exception)
        return 2
    LOGGER.info("Phase 14 Segmentation Robustness Analysis created: %s", output)
    LOGGER.info("S06, threshold 0.50, and clean Phase 12 predictions were kept fixed; no retraining or threshold optimization was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
