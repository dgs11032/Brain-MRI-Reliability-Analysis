#!/usr/bin/env python3
"""Run the independent Phase 12 final Test segmentation evaluation.

The Phase 11.9 final model configuration is the only source of the selected
model and threshold.  This module validates that lock, revalidates the current
manifest and checkpoint fingerprints, performs one sequential Test inference
pass, and publishes a new immutable evaluation bundle only after all integrity
checks pass.

The module deliberately does not train, select a model, search a threshold, or
use Test results to change any decision.  Report-only regeneration consumes the
completed bundle only and never opens data, loads a checkpoint, or uses CUDA.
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
import re
import shutil
import tempfile
import time
from collections import Counter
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
from PIL import Image, UnidentifiedImageError
from scipy import ndimage
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

import generate_segmentation_eda as segmentation_eda
import train_segmentation_experiment as experiment
import train_segmentation_unet_baseline as baseline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
SEGMENTATION_DIR = REPORTS_DIR / "segmentation"
FINAL_SELECTION_DIR = SEGMENTATION_DIR / "final_selection" / "final_selection_v1"
DEFAULT_FINAL_MODEL_CONFIG = FINAL_SELECTION_DIR / "final_model_config.json"
DEFAULT_MANIFEST_DIR = SEGMENTATION_DIR / "final_manifest_v1"
DEFAULT_PAIRS_DIR = PROJECT_ROOT / "data" / "processed" / "segmentation" / "pairs"
DEFAULT_OUTPUT_DIR = SEGMENTATION_DIR / "final_test_evaluation" / "final_test_evaluation_v1"

PHASE = "Phase 12"
REPORT_VERSION = "segmentation-final-test-evaluation-v1"
FINAL_SELECTION_REPORT_VERSION = "segmentation-final-selection-v1"
COMMON_RESOLUTION = 256
SELECTED_MODEL_ID = "S06"
LOCKED_THRESHOLD = 0.50
BOOTSTRAP_REPETITIONS = 2000
BOOTSTRAP_SEED = 20261125
CONFIDENCE_LEVEL = 0.95
BOUNDARY_TOLERANCE_PIXELS = 1.0
BOUNDARY_FAILURE_F1_THRESHOLD = 0.50
BOUNDARY_FAILURE_HD95_PIXELS = 10.0
BOUNDARY_FAILURE_ASSD_PIXELS = 3.0
MAX_IMAGE_PIXELS = segmentation_eda.MAX_IMAGE_PIXELS
FIGURE_DPI = 240
GALLERY_SIZE = 6
CLASS_NAMES = tuple(segmentation_eda.CLASS_NAMES)
SIZE_BINS = ("small", "medium", "large")

LOGGER = logging.getLogger("neuroscope.phase12_final_segmentation_test")
JsonDict = dict[str, Any]


class FinalTestEvaluationError(RuntimeError):
    """Raised when Phase 12 cannot prove a safe, reproducible evaluation."""

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = dict(details or {})


@dataclass(frozen=True)
class ManifestContext:
    directory: Path
    fingerprints: Mapping[str, Any]
    samples_by_split: Mapping[str, tuple[segmentation_eda.ActiveSample, ...]]
    split_counts: Mapping[str, int]
    size_bins: Mapping[str, tuple[float | None, float | None]]
    size_bin_definition: Mapping[str, Any]
    test_ids: tuple[str, ...]


@dataclass(frozen=True)
class FinalModelLock:
    config_path: Path
    selection_directory: Path
    config: JsonDict
    summary: JsonDict
    integrity: JsonDict
    checkpoint_path: Path
    checkpoint_fingerprint: JsonDict
    phase119_source_inventory_verified: bool


@dataclass(frozen=True)
class RawPrediction:
    sample: segmentation_eda.ActiveSample
    image: np.ndarray
    target: np.ndarray
    probability: np.ndarray


@dataclass(frozen=True)
class TestCase:
    sample: segmentation_eda.ActiveSample
    size_bin: str
    image: np.ndarray
    target: np.ndarray
    probability: np.ndarray
    prediction: np.ndarray
    metrics: Mapping[str, Any]
    boundary: Mapping[str, Any]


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
        raise FinalTestEvaluationError("Non-finite value cannot be serialized.")
    return value


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise FinalTestEvaluationError(f"{label} must be a JSON object.")
    return value


def _finite(value: Any, label: str) -> float:
    if value in (None, ""):
        raise FinalTestEvaluationError(f"{label} is missing.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exception:
        raise FinalTestEvaluationError(f"{label} must be numeric.") from exception
    if not math.isfinite(parsed):
        raise FinalTestEvaluationError(f"{label} must be finite.")
    return parsed


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise FinalTestEvaluationError(f"{label} must be a nonnegative integer.")
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError) as exception:
        raise FinalTestEvaluationError(f"{label} must be a nonnegative integer.") from exception
    if parsed < 0:
        raise FinalTestEvaluationError(f"{label} must be a nonnegative integer.")
    return parsed


def _positive_int(value: Any, label: str) -> int:
    parsed = _nonnegative_int(value, label)
    if parsed < 1:
        raise FinalTestEvaluationError(f"{label} must be positive.")
    return parsed


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise FinalTestEvaluationError(f"{label} must be text.")
    normalized = value.strip()
    if not normalized or "\x00" in normalized or "\n" in normalized or "\r" in normalized:
        raise FinalTestEvaluationError(f"{label} must be nonblank single-line text.")
    return normalized


def _parse_resolution(value: Any, label: str) -> tuple[int, int]:
    if isinstance(value, bool):
        raise FinalTestEvaluationError(f"{label} is not a resolution.")
    if isinstance(value, (list, tuple)) and len(value) == 2:
        width = _positive_int(value[0], f"{label}[0]")
        height = _positive_int(value[1], f"{label}[1]")
        return width, height
    scalar = _positive_int(value, label)
    return scalar, scalar


def _same_json(first: Any, second: Any) -> bool:
    return _json_safe(first) == _json_safe(second)


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _resolve_path(value: Path, label: str, *, directory: bool | None = None) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    if candidate.is_symlink():
        raise FinalTestEvaluationError(f"{label} must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    if directory is True and (not resolved.is_dir() or resolved.is_symlink()):
        raise FinalTestEvaluationError(f"{label} must be a regular directory: {candidate}")
    if directory is False and (not resolved.is_file() or resolved.is_symlink()):
        raise FinalTestEvaluationError(f"{label} must be a regular file: {candidate}")
    return resolved


def _read_json(path: Path, label: str) -> JsonDict:
    candidate = _resolve_path(path, label, directory=False)
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exception:
        raise FinalTestEvaluationError(f"Could not read {label}: {exception}") from exception
    return dict(_mapping(value, label))


def _read_csv(path: Path, label: str) -> tuple[list[JsonDict], tuple[str, ...]]:
    candidate = _resolve_path(path, label, directory=False)
    try:
        with candidate.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            fields = tuple(reader.fieldnames or ())
            if not fields:
                raise FinalTestEvaluationError(f"{label} has no header.")
            rows: list[JsonDict] = []
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise FinalTestEvaluationError(f"{label} row {row_number} has extra fields.")
                rows.append({str(key): value for key, value in row.items() if key is not None})
    except (OSError, csv.Error) as exception:
        raise FinalTestEvaluationError(f"Could not read {label}: {exception}") from exception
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


def _path_hash(values: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field)) for field in fields})
    os.replace(temporary, path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _safe_output_path(value: Path, *, existing: bool) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    if candidate.is_symlink():
        raise FinalTestEvaluationError(f"Final Test output must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    expected_parent = (SEGMENTATION_DIR / "final_test_evaluation").resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
        inside_project = True
    except ValueError:
        inside_project = False
    if inside_project and resolved.parent != expected_parent:
        raise FinalTestEvaluationError(
            "Final Test output must be reports/segmentation/final_test_evaluation/<new-directory>."
        )
    if existing:
        if not resolved.is_dir() or resolved.is_symlink():
            raise FinalTestEvaluationError(f"Existing Final Test output is not a regular directory: {resolved}")
    elif resolved.exists():
        raise FinalTestEvaluationError(f"Refusing to overwrite existing Final Test output: {resolved}")
    return resolved


# ---------------------------------------------------------------------------
# Phase 11.9 lock and manifest validation
# ---------------------------------------------------------------------------


def _validate_fingerprint_record(value: Any, label: str) -> JsonDict:
    record = dict(_mapping(value, label))
    _text(record.get("path"), f"{label}.path")
    sha256 = _text(record.get("sha256"), f"{label}.sha256")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise FinalTestEvaluationError(f"{label}.sha256 is not a SHA-256 digest.")
    _nonnegative_int(record.get("size_bytes"), f"{label}.size_bytes")
    return record


def _validate_locked_preprocessing(config: Mapping[str, Any]) -> JsonDict:
    preprocessing = dict(_mapping(config.get("preprocessing_config"), "final_model_config.preprocessing_config"))
    if str(preprocessing.get("image_mode", "")).casefold() != "grayscale":
        raise FinalTestEvaluationError("Final configuration does not lock grayscale preprocessing.")
    if str(preprocessing.get("validation_augmentation", "")).casefold() not in {"none", "false"}:
        raise FinalTestEvaluationError("Final configuration does not lock augmentation-disabled evaluation.")
    image_resize = _mapping(preprocessing.get("image_resize"), "final_model_config.preprocessing_config.image_resize")
    mask_resize = _mapping(preprocessing.get("mask_resize"), "final_model_config.preprocessing_config.mask_resize")
    if _parse_resolution(image_resize.get("size"), "locked image resize") != (COMMON_RESOLUTION, COMMON_RESOLUTION):
        raise FinalTestEvaluationError("Final image preprocessing is not 256x256.")
    if _parse_resolution(mask_resize.get("size"), "locked mask resize") != (COMMON_RESOLUTION, COMMON_RESOLUTION):
        raise FinalTestEvaluationError("Final mask preprocessing is not 256x256.")
    if "bilinear" not in str(image_resize.get("interpolation", "")).casefold():
        raise FinalTestEvaluationError("Final image preprocessing is not bilinear resize.")
    if "nearest" not in str(mask_resize.get("interpolation", "")).casefold():
        raise FinalTestEvaluationError("Final mask preprocessing is not nearest-neighbor resize.")
    if str(preprocessing.get("mask_binarization", "")).strip().casefold() not in {"mask > 0", "mask>0"}:
        raise FinalTestEvaluationError("Final mask preprocessing is not mask > 0 binarization.")
    if _parse_resolution(preprocessing.get("metric_output_resolution"), "locked metric output resolution") != (COMMON_RESOLUTION, COMMON_RESOLUTION):
        raise FinalTestEvaluationError("Final metric resolution is not 256x256.")
    if _parse_resolution(preprocessing.get("model_input_resolution"), "locked model input resolution") != (COMMON_RESOLUTION, COMMON_RESOLUTION):
        raise FinalTestEvaluationError("Final model input resolution is not 256x256.")
    return preprocessing


def load_final_model_config(path: Path) -> JsonDict:
    """Load and validate the immutable Phase 11.9 model/threshold lock."""
    config_path = _resolve_path(path, "final_model_config.json", directory=False)
    config = _read_json(config_path, "final_model_config.json")
    if config.get("phase") != "Phase 11.9" or config.get("report_version") != FINAL_SELECTION_REPORT_VERSION:
        raise FinalTestEvaluationError("Input is not a Phase 11.9 final_selection_v1 configuration.")
    if config.get("selected_model_id") != SELECTED_MODEL_ID:
        raise FinalTestEvaluationError(
            f"Phase 11.9 selected_model_id must be {SELECTED_MODEL_ID}; Test evaluation cannot select another model."
        )
    if str(config.get("model_architecture")) != "resnet34_unet":
        raise FinalTestEvaluationError("Phase 11.9 did not lock the approved pretrained ResNet34 U-Net.")
    sampling_policy = str(config.get("sampling_policy", "")).casefold()
    if "class_balanced" not in sampling_policy and "inverse_frequency" not in sampling_policy:
        raise FinalTestEvaluationError("Phase 11.9 S06 configuration does not certify class-balanced Train sampling.")
    if str(config.get("loss_name", "")).casefold() != "bce_dice":
        raise FinalTestEvaluationError("Phase 11.9 S06 configuration does not certify BCE + Dice loss.")
    threshold = _finite(config.get("selected_threshold"), "final_model_config.selected_threshold")
    if abs(threshold - LOCKED_THRESHOLD) > 1e-12:
        raise FinalTestEvaluationError("Phase 12 accepts only the Phase 11.9 locked threshold 0.50.")
    if _parse_resolution(config.get("input_resolution"), "final_model_config.input_resolution") != (COMMON_RESOLUTION, COMMON_RESOLUTION):
        raise FinalTestEvaluationError("Phase 11.9 input resolution is not 256x256.")
    if _parse_resolution(config.get("metric_output_resolution"), "final_model_config.metric_output_resolution") != (COMMON_RESOLUTION, COMMON_RESOLUTION):
        raise FinalTestEvaluationError("Phase 11.9 metric output resolution is not 256x256.")
    if config.get("test_evaluation_performed") is not False:
        raise FinalTestEvaluationError("Phase 11.9 configuration is already marked as Test-evaluated.")
    _validate_locked_preprocessing(config)
    _validate_fingerprint_record(config.get("checkpoint_fingerprint"), "final_model_config.checkpoint_fingerprint")
    manifest = _mapping(config.get("manifest_fingerprint"), "final_model_config.manifest_fingerprint")
    required_manifest_names = ("active_manifest", "final_manifest", "exclusions", "manifest_summary")
    for name in required_manifest_names:
        _validate_fingerprint_record(manifest.get(name), f"final_model_config.manifest_fingerprint.{name}")
    raw_counts = config.get("model_parameter_counts")
    if raw_counts is None:
        raw_counts = _mapping(config.get("model"), "final_model_config.model").get("parameter_counts")
    counts = _mapping(raw_counts, "final_model_config.model_parameter_counts")
    total = _positive_int(counts.get("total"), "final_model_config.model_parameter_counts.total")
    trainable = _positive_int(counts.get("trainable"), "final_model_config.model_parameter_counts.trainable")
    # A fully trainable model legitimately has non_trainable == 0.  Do not
    # reject that value, which is the Phase 11.9 regression contract.
    non_trainable = _nonnegative_int(counts.get("non_trainable"), "final_model_config.model_parameter_counts.non_trainable")
    if total != trainable + non_trainable:
        raise FinalTestEvaluationError("Final model parameter counts do not sum to total.")
    config["_resolved_config_path"] = _relative(config_path)
    config["_validated_parameter_counts"] = {"total": total, "trainable": trainable, "non_trainable": non_trainable}
    return config


def _verify_phase119_source_inventory(config: Mapping[str, Any]) -> bool:
    raw_inventory = config.get("source_artifact_fingerprints", {})
    if raw_inventory in (None, {}):
        return True
    inventory = _mapping(raw_inventory, "final_model_config.source_artifact_fingerprints")
    for relative_path, expected in inventory.items():
        current_path = Path(str(relative_path))
        actual = _fingerprint(current_path, f"Phase 11.9 source artifact {relative_path}")
        expected_record = _validate_fingerprint_record(expected, f"source artifact {relative_path}")
        if actual != expected_record:
            raise FinalTestEvaluationError(f"Phase 11.9 source artifact fingerprint changed: {relative_path}")
    return True


def load_final_selection_lock(final_model_config_path: Path) -> FinalModelLock:
    """Validate the config plus the passing Phase 11.9 integrity bundle."""
    config_path = _resolve_path(final_model_config_path, "final_model_config.json", directory=False)
    config = load_final_model_config(config_path)
    selection_directory = config_path.parent
    summary = _read_json(selection_directory / "final_selection_summary.json", "final_selection_summary.json")
    integrity = _read_json(selection_directory / "evaluation_integrity_checks.json", "Phase 11.9 evaluation_integrity_checks.json")
    if summary.get("phase") != "Phase 11.9" or summary.get("report_version") != FINAL_SELECTION_REPORT_VERSION:
        raise FinalTestEvaluationError("Phase 11.9 summary has an incompatible schema.")
    if summary.get("status") != "completed_validation_only_final_selection":
        raise FinalTestEvaluationError("Phase 11.9 summary is not a completed Validation-only final selection.")
    if summary.get("test_evaluation_performed") is not False:
        raise FinalTestEvaluationError("Phase 11.9 summary does not certify that Test evaluation was absent.")
    if summary.get("selected_model_id") != SELECTED_MODEL_ID or abs(_finite(summary.get("selected_threshold"), "Phase 11.9 summary threshold") - LOCKED_THRESHOLD) > 1e-12:
        raise FinalTestEvaluationError("Phase 11.9 summary disagrees with the locked S06/0.50 configuration.")
    if summary.get("integrity_checks_pass") is not True or integrity.get("overall_pass") is not True:
        raise FinalTestEvaluationError("Phase 11.9 integrity checks did not pass.")
    nested_integrity = summary.get("evaluation_integrity_checks")
    if not isinstance(nested_integrity, Mapping) or nested_integrity.get("overall_pass") is not True:
        raise FinalTestEvaluationError("Phase 11.9 summary does not contain a passing nested integrity report.")
    scope = _mapping(integrity.get("scope"), "Phase 11.9 integrity.scope")
    forbidden_scope_flags = (
        "test_images_masks_loaded",
        "test_inference_performed",
        "test_metrics_calculated",
        "model_retraining_performed",
    )
    if any(scope.get(flag) is not False for flag in forbidden_scope_flags):
        raise FinalTestEvaluationError("Phase 11.9 scope does not certify a Test-free, no-retraining selection.")
    embedded = summary.get("final_model_config")
    if isinstance(embedded, Mapping):
        for field in ("selected_model_id", "selected_threshold", "checkpoint_fingerprint", "manifest_fingerprint"):
            if not _same_json(embedded.get(field), config.get(field)):
                raise FinalTestEvaluationError(f"Phase 11.9 summary and final_model_config disagree on {field}.")
    source_verified = _verify_phase119_source_inventory(config)
    checkpoint_path_value = _text(config.get("checkpoint_path"), "final_model_config.checkpoint_path")
    checkpoint_path = _resolve_path(Path(checkpoint_path_value), "S06 checkpoint", directory=False)
    expected_checkpoint = _validate_fingerprint_record(config.get("checkpoint_fingerprint"), "checkpoint fingerprint")
    actual_checkpoint = _fingerprint(checkpoint_path, "S06 checkpoint")
    if actual_checkpoint.get("sha256") != expected_checkpoint.get("sha256") or int(actual_checkpoint.get("size_bytes", -1)) != int(expected_checkpoint.get("size_bytes", -2)):
        raise FinalTestEvaluationError("S06 checkpoint fingerprint differs from Phase 11.9 final_model_config.")
    return FinalModelLock(
        config_path=config_path,
        selection_directory=selection_directory,
        config=config,
        summary=summary,
        integrity=integrity,
        checkpoint_path=checkpoint_path,
        checkpoint_fingerprint=actual_checkpoint,
        phase119_source_inventory_verified=source_verified,
    )


def _manifest_paths(manifest_directory: Path) -> Mapping[str, Path]:
    return {
        "active_manifest": manifest_directory / segmentation_eda.ACTIVE_MANIFEST_FILENAME,
        "final_manifest": manifest_directory / segmentation_eda.FINAL_MANIFEST_FILENAME,
        "exclusions": manifest_directory / segmentation_eda.EXCLUSIONS_FILENAME,
        "manifest_summary": manifest_directory / segmentation_eda.MANIFEST_SUMMARY_FILENAME,
    }


def load_manifest_context(
    manifest_dir: Path,
    *,
    expected_fingerprints: Mapping[str, Any] | None = None,
    expected_split_counts: Mapping[str, Any] | None = None,
    expected_size_bin_definition: Mapping[str, Any] | None = None,
) -> ManifestContext:
    """Read the approved manifest and derive size bins from Train only."""
    directory = _resolve_path(manifest_dir, "segmentation final manifest directory", directory=True)
    paths = _manifest_paths(directory)
    for name, path in paths.items():
        _resolve_path(path, f"{name} manifest artifact", directory=False)
    try:
        samples = segmentation_eda.read_active_manifest(paths["active_manifest"])
    except segmentation_eda.SegmentationEdaError as exception:
        raise FinalTestEvaluationError(f"Could not read the approved active manifest: {exception}") from exception
    by_split: dict[str, list[segmentation_eda.ActiveSample]] = {split: [] for split in segmentation_eda.SPLIT_NAMES}
    for sample in samples:
        by_split[sample.split].append(sample)
    for split in by_split:
        by_split[split].sort(key=lambda item: item.sample_id)
    if not by_split["Train"]:
        raise FinalTestEvaluationError("The final manifest has no Train samples for size-bin provenance.")
    if not by_split["Test"]:
        raise FinalTestEvaluationError("The final manifest has no Test samples to evaluate.")
    try:
        exclusions, _ = _read_csv(paths["exclusions"], "segmentation_exclusions.csv")
    except FinalTestEvaluationError:
        raise
    split_counts = {split: len(rows) for split, rows in by_split.items()}
    split_counts["Excluded"] = len(exclusions)
    fingerprints = {name: _fingerprint(path, f"{name} manifest artifact") for name, path in paths.items()}
    if expected_fingerprints is not None and not _same_json(dict(fingerprints), dict(expected_fingerprints)):
        raise FinalTestEvaluationError("Current manifest fingerprints differ from the Phase 11.9 lock.")
    if expected_split_counts is not None:
        expected_counts = {str(key): _nonnegative_int(value, f"expected split count {key}") for key, value in expected_split_counts.items()}
        for split in ("Train", "Validation", "Test", "Excluded"):
            if split in expected_counts and split_counts.get(split) != expected_counts[split]:
                raise FinalTestEvaluationError(f"Current manifest split count for {split} differs from Phase 11.9 evidence.")
    train_dataframe = segmentation_eda.active_dataframe(by_split["Train"])
    try:
        size_bins, size_definition = segmentation_eda.train_size_bins(train_dataframe)
    except (KeyError, ValueError, TypeError) as exception:
        raise FinalTestEvaluationError(f"Could not derive Train-only tumor-size bins: {exception}") from exception
    if expected_size_bin_definition is not None and not _same_json(size_definition, expected_size_bin_definition):
        raise FinalTestEvaluationError("Train-derived size-bin definition differs from the locked definition.")
    return ManifestContext(
        directory=directory,
        fingerprints=fingerprints,
        samples_by_split={split: tuple(rows) for split, rows in by_split.items()},
        split_counts=split_counts,
        size_bins=size_bins,
        size_bin_definition=size_definition,
        test_ids=tuple(sample.sample_id for sample in by_split["Test"]),
    )


def resolve_test_pair_inventory(context: ManifestContext, pairs_dir: Path) -> tuple[Path, Mapping[str, JsonDict]]:
    """Resolve and fingerprint Test pairs before any model inference."""
    pairs_root = _resolve_path(pairs_dir, "segmentation pairs directory", directory=True)
    inventory: dict[str, JsonDict] = {}
    for sample in context.samples_by_split["Test"]:
        try:
            image_path = segmentation_eda.resolve_pair_asset(pairs_root, sample.image_path, "segmentation_image_path")
            mask_path = segmentation_eda.resolve_pair_asset(pairs_root, sample.mask_path, "segmentation_mask_path")
        except segmentation_eda.SegmentationEdaError as exception:
            raise FinalTestEvaluationError(f"Could not resolve Test pair {sample.sample_id}: {exception}") from exception
        inventory[sample.sample_id] = {
            "image": _fingerprint(image_path, f"Test image {sample.sample_id}"),
            "mask": _fingerprint(mask_path, f"Test mask {sample.sample_id}"),
        }
    return pairs_root, inventory


# ---------------------------------------------------------------------------
# Test-only preprocessing and checkpoint loading
# ---------------------------------------------------------------------------


class FinalTestSegmentationDataset(Dataset[tuple[Tensor, Tensor, str, str, float]]):
    """Test-only dataset with the Phase 11.6/11.8 preprocessing contract."""

    def __init__(self, samples: Sequence[segmentation_eda.ActiveSample], pairs_dir: Path, *, image_size: int = COMMON_RESOLUTION) -> None:
        if image_size != COMMON_RESOLUTION:
            raise FinalTestEvaluationError("Phase 12 only supports the locked 256x256 resolution.")
        if any(sample.split != "Test" for sample in samples):
            raise FinalTestEvaluationError("FinalTestSegmentationDataset accepts Test samples only.")
        ordered = tuple(samples)
        if tuple(sample.sample_id for sample in ordered) != tuple(sorted(sample.sample_id for sample in ordered)):
            raise FinalTestEvaluationError("Test dataset samples must be in deterministic sample_id order.")
        if len({sample.sample_id for sample in ordered}) != len(ordered):
            raise FinalTestEvaluationError("Test dataset repeats a sample_id.")
        self.samples = ordered
        self.pairs_dir = Path(pairs_dir)
        self.image_size = image_size
        self.augment = False

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, str, str, float]:
        sample = self.samples[index]
        try:
            image, mask = baseline._safe_open_pair(sample, self.pairs_dir)
        except baseline.SegmentationTrainingError as exception:
            raise FinalTestEvaluationError(str(exception)) from exception
        if mask.size != image.size:
            mask = mask.resize(image.size, resample=Image.Resampling.NEAREST)
        source_foreground = int((np.asarray(mask, dtype=np.uint8) > 0).sum())
        if sample.foreground_pixels > 0 and source_foreground == 0:
            raise FinalTestEvaluationError(
                f"Decoded Test mask is empty despite positive manifest foreground_pixels for {sample.sample_id}."
            )
        image = baseline.transform_functional.resize(
            image, (self.image_size, self.image_size), interpolation=baseline.InterpolationMode.BILINEAR, antialias=True
        )
        mask = baseline.transform_functional.resize(
            mask, (self.image_size, self.image_size), interpolation=baseline.InterpolationMode.NEAREST
        )
        resized_foreground = int((np.asarray(mask, dtype=np.uint8) > 0).sum())
        if source_foreground > 0 and resized_foreground == 0:
            raise FinalTestEvaluationError(f"Tumor mask disappeared during nearest-neighbor resize for {sample.sample_id}.")
        image_tensor = baseline.transform_functional.to_tensor(image).float()
        mask_array = np.asarray(mask, dtype=np.uint8) > 0
        mask_tensor = torch.from_numpy(mask_array.astype(np.float32, copy=False)).unsqueeze(0)
        if tuple(image_tensor.shape) != (1, self.image_size, self.image_size) or tuple(mask_tensor.shape) != tuple(image_tensor.shape):
            raise FinalTestEvaluationError(f"Invalid Test image/mask tensor geometry for {sample.sample_id}.")
        if not torch.isfinite(image_tensor).all().item() or not torch.isfinite(mask_tensor).all().item():
            raise FinalTestEvaluationError(f"Non-finite Test preprocessing output for {sample.sample_id}.")
        if torch.any((mask_tensor != 0) & (mask_tensor != 1)).item():
            raise FinalTestEvaluationError(f"Test mask is not binary for {sample.sample_id}.")
        return image_tensor, mask_tensor, sample.sample_id, sample.class_label, sample.foreground_fraction


def verify_checkpoint_fingerprint(checkpoint_path: Path, expected: Mapping[str, Any]) -> JsonDict:
    """Verify SHA-256 and byte size before a checkpoint is loaded."""
    expected_record = _validate_fingerprint_record(expected, "expected checkpoint fingerprint")
    actual = _fingerprint(checkpoint_path, "checkpoint")
    if actual["sha256"] != expected_record["sha256"] or int(actual["size_bytes"]) != int(expected_record["size_bytes"]):
        raise FinalTestEvaluationError("Checkpoint SHA-256 or byte-size fingerprint mismatch.")
    return actual


# Backwards-readable alias for tests and downstream tooling.
validate_checkpoint_fingerprint = verify_checkpoint_fingerprint


def _checkpoint_parameter_counts(config: Mapping[str, Any]) -> Mapping[str, int]:
    raw = config.get("model_parameter_counts")
    if raw is None:
        raw = _mapping(config.get("model"), "final_model_config.model").get("parameter_counts")
    counts = _mapping(raw, "final_model_config.model_parameter_counts")
    return {
        "total": _positive_int(counts.get("total"), "checkpoint expected total parameter count"),
        "trainable": _positive_int(counts.get("trainable"), "checkpoint expected trainable parameter count"),
        "non_trainable": _nonnegative_int(counts.get("non_trainable"), "checkpoint expected non_trainable parameter count"),
    }


def load_s06_checkpoint(lock: FinalModelLock, manifest: ManifestContext, device: torch.device) -> nn.Module:
    """Construct the locked S06 factory and strictly restore its checkpoint."""
    verify_checkpoint_fingerprint(lock.checkpoint_path, lock.config["checkpoint_fingerprint"])
    try:
        model = experiment.build_model("resnet34_unet", device, pretrained_encoder=True)
    except Exception as exception:
        raise FinalTestEvaluationError(f"Could not construct the locked S06 ResNet34 U-Net: {exception}") from exception
    expected_counts = _checkpoint_parameter_counts(lock.config)
    actual_counts = baseline.parameter_counts(model)
    if dict(actual_counts) != dict(expected_counts):
        raise FinalTestEvaluationError(
            f"S06 model parameter counts differ from final_model_config: expected={expected_counts}, actual={actual_counts}."
        )
    try:
        checkpoint = torch.load(lock.checkpoint_path, map_location=device, weights_only=True)
    except TypeError as exception:
        raise FinalTestEvaluationError("The runtime must support torch.load(weights_only=True) for checkpoint safety.") from exception
    except (OSError, RuntimeError, ValueError) as exception:
        raise FinalTestEvaluationError(f"Could not load the locked S06 checkpoint: {exception}") from exception
    checkpoint_map = _mapping(checkpoint, "S06 checkpoint")
    if "model_state_dict" not in checkpoint_map:
        raise FinalTestEvaluationError("S06 checkpoint is missing model_state_dict.")
    if checkpoint_map.get("model_name") != "resnet34_unet":
        raise FinalTestEvaluationError("S06 checkpoint model_name does not match the locked architecture.")
    if str(checkpoint_map.get("experiment_id")) not in {"custom", "S06"}:
        raise FinalTestEvaluationError("S06 checkpoint experiment identity is not the approved custom S06 run.")
    if not _same_json(checkpoint_map.get("manifest"), manifest.fingerprints):
        raise FinalTestEvaluationError("S06 checkpoint manifest fingerprints differ from the current manifest.")
    if not _same_json(checkpoint_map.get("split_counts"), manifest.split_counts):
        raise FinalTestEvaluationError("S06 checkpoint split counts differ from the current manifest.")
    if checkpoint_map.get("parameter_counts") is not None and not _same_json(checkpoint_map.get("parameter_counts"), expected_counts):
        raise FinalTestEvaluationError("S06 checkpoint parameter counts differ from final_model_config.")
    architecture = _mapping(checkpoint_map.get("architecture", {}), "S06 checkpoint.architecture")
    if _parse_resolution(architecture.get("image_size", architecture.get("input_size")), "S06 checkpoint image size") != (COMMON_RESOLUTION, COMMON_RESOLUTION):
        raise FinalTestEvaluationError("S06 checkpoint architecture is not 256x256.")
    if architecture.get("pretrained_encoder") is not True:
        raise FinalTestEvaluationError("S06 checkpoint does not certify a pretrained encoder.")
    if _nonnegative_int(architecture.get("input_channels"), "S06 checkpoint input channels") != 1 or _nonnegative_int(architecture.get("output_channels"), "S06 checkpoint output channels") != 1:
        raise FinalTestEvaluationError("S06 checkpoint channel configuration is incompatible with the locked model.")
    try:
        incompatible = model.load_state_dict(checkpoint_map["model_state_dict"], strict=True)
    except RuntimeError as exception:
        raise FinalTestEvaluationError(f"Strict S06 checkpoint restore failed: {exception}") from exception
    if list(getattr(incompatible, "missing_keys", ())) or list(getattr(incompatible, "unexpected_keys", ())):
        raise FinalTestEvaluationError("Strict S06 checkpoint restore reported incompatible keys.")
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Single-pass inference and metric contracts
# ---------------------------------------------------------------------------


def enforce_locked_threshold(value: Any) -> float:
    threshold = _finite(value, "selected threshold")
    if abs(threshold - LOCKED_THRESHOLD) > 1e-12:
        raise FinalTestEvaluationError("Test predictions must use the locked Phase 11.9 threshold 0.50.")
    return LOCKED_THRESHOLD


def _autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    return nullcontext()


def run_test_inference(
    model: nn.Module,
    dataset: FinalTestSegmentationDataset,
    samples_by_id: Mapping[str, segmentation_eda.ActiveSample],
    device: torch.device,
    *,
    batch_size: int,
    num_workers: int,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[list[RawPrediction], JsonDict]:
    """Run exactly one deterministic sequential prediction pass."""
    if batch_size < 1 or num_workers < 0:
        raise FinalTestEvaluationError("Inference batch_size must be positive and num_workers nonnegative.")
    expected_ids = tuple(sample.sample_id for sample in dataset.samples)
    if expected_ids != tuple(sorted(expected_ids)) or len(set(expected_ids)) != len(expected_ids):
        raise FinalTestEvaluationError("Test inference input IDs are not unique sorted IDs.")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(seed),
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        worker_init_fn=experiment.seed_worker,
    )
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    records: list[RawPrediction] = []
    seen_ids: list[str] = []
    inference_seconds = 0.0
    with torch.inference_mode():
        for images, masks, sample_ids, class_labels, manifest_fractions in loader:
            if not isinstance(images, Tensor) or not isinstance(masks, Tensor):
                raise FinalTestEvaluationError("Test loader yielded invalid tensor types.")
            if tuple(images.shape[1:]) != (1, COMMON_RESOLUTION, COMMON_RESOLUTION) or tuple(masks.shape[1:]) != (1, COMMON_RESOLUTION, COMMON_RESOLUTION):
                raise FinalTestEvaluationError("Test preprocessing did not produce 1x256x256 tensors.")
            if not torch.isfinite(images).all().item() or not torch.isfinite(masks).all().item():
                raise FinalTestEvaluationError("Test preprocessing produced non-finite tensors.")
            batch_ids = tuple(str(value) for value in sample_ids)
            expected_batch = expected_ids[len(seen_ids) : len(seen_ids) + len(batch_ids)]
            if batch_ids != expected_batch:
                raise FinalTestEvaluationError("Test DataLoader changed the approved sample ID order.")
            batch_labels = tuple(str(value) for value in class_labels)
            seen_ids.extend(batch_ids)
            images_device = images.to(device, non_blocking=device.type == "cuda")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            with _autocast_context(device):
                logits = model(images_device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_seconds += time.perf_counter() - started
            if tuple(logits.shape) != tuple(masks.shape):
                raise FinalTestEvaluationError("S06 output geometry does not match the Test target geometry.")
            logits_float = logits.float()
            if not torch.isfinite(logits_float).all().item():
                raise FinalTestEvaluationError("S06 produced non-finite logits on Test.")
            probabilities = torch.sigmoid(logits_float)
            if not torch.isfinite(probabilities).all().item():
                raise FinalTestEvaluationError("S06 produced non-finite probabilities on Test.")
            image_array = np.rint((images.detach().cpu().numpy()[:, 0] * 255.0).clip(0, 255)).astype(np.uint8)
            target_array = (masks.detach().cpu().numpy()[:, 0] >= 0.5).astype(bool, copy=False)
            probability_array = probabilities.detach().cpu().numpy()[:, 0].astype(np.float32, copy=True)
            for index, (sample_id, class_label, fraction) in enumerate(zip(batch_ids, batch_labels, manifest_fractions)):
                sample = samples_by_id.get(sample_id)
                if sample is None or class_label != sample.class_label:
                    raise FinalTestEvaluationError(f"Test loader metadata disagrees with manifest for {sample_id}.")
                records.append(
                    RawPrediction(
                        sample=sample,
                        image=image_array[index].copy(),
                        target=target_array[index].copy(),
                        probability=probability_array[index].copy(),
                    )
                )
    if tuple(seen_ids) != expected_ids or len(records) != len(expected_ids):
        raise FinalTestEvaluationError("Test inference did not cover every approved Test ID exactly once.")
    peak_memory = None
    if device.type == "cuda":
        peak_memory = float(torch.cuda.max_memory_allocated(device) / (1024**2))
    return records, {
        "model_eval_applied": True,
        "torch_inference_mode_applied": True,
        "cuda_fp16_autocast": device.type == "cuda",
        "augmentation_disabled": bool(getattr(dataset, "augment", False) is False),
        "single_sequential_inference_pass": True,
        "sample_id_order_verified": True,
        "sample_count": len(records),
        "inference_time_seconds": float(inference_seconds),
        "peak_gpu_memory_mb": peak_memory,
        "device": str(device),
        "prediction_dtype_in_memory": "float32",
    }


def _as_binary_array(value: Any, label: str) -> np.ndarray:
    if isinstance(value, Tensor):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise FinalTestEvaluationError(f"{label} must be a two-dimensional mask.")
    return array >= 0.5


def _as_probability_array(value: Any) -> np.ndarray:
    if isinstance(value, Tensor):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise FinalTestEvaluationError("Probability map must be two-dimensional.")
    array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all() or np.any(array < 0.0) or np.any(array > 1.0):
        raise FinalTestEvaluationError("Probability map must contain finite values in [0,1].")
    return array


def compute_pixel_metrics(probability: Any, target: Any, threshold: float = LOCKED_THRESHOLD) -> JsonDict:
    """Compute the Phase 11.7/11.8 pixel metric contract for one image."""
    threshold = enforce_locked_threshold(threshold)
    probability_array = _as_probability_array(probability)
    truth = _as_binary_array(target, "target")
    if probability_array.shape != truth.shape:
        raise FinalTestEvaluationError("Probability and target geometries differ.")
    prediction = probability_array >= threshold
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
    # Existing official policy makes the otherwise undefined empty cases
    # explicit instead of silently turning them into arbitrary zeros.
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
        "sensitivity": float(recall),
        "specificity": float(specificity),
        "pixel_accuracy": float((tp + tn) / total if total else 0.0),
        "empty_prediction": predicted_count == 0,
        "empty_ground_truth": truth_count == 0,
        "ground_truth_foreground_pixels": truth_count,
        "predicted_foreground_pixels": predicted_count,
        "tp_pixels": tp,
        "fp_pixels": fp,
        "fn_pixels": fn,
        "tn_pixels": tn,
        "ground_truth_area_ratio": truth_count / int(truth.size),
        "predicted_area_ratio": predicted_count / int(prediction.size),
        "tumor_area_ratio": truth_count / int(truth.size),
    }


def compute_boundary_metrics(target: Any, prediction: Any, *, tolerance_pixels: float = BOUNDARY_TOLERANCE_PIXELS) -> JsonDict:
    """Compute pixel-space HD95, ASSD, and boundary F1 with explicit undefined values."""
    truth = _as_binary_array(target, "boundary target")
    pred = _as_binary_array(prediction, "boundary prediction")
    if truth.shape != pred.shape:
        raise FinalTestEvaluationError("Boundary target and prediction geometries differ.")
    truth_boundary = truth & ~ndimage.binary_erosion(truth, border_value=0)
    pred_boundary = pred & ~ndimage.binary_erosion(pred, border_value=0)
    truth_count = int(np.count_nonzero(truth_boundary))
    pred_count = int(np.count_nonzero(pred_boundary))
    if truth_count == 0 and pred_count == 0:
        return {
            "hd95": None,
            "assd": None,
            "boundary_f1": 1.0,
            "gt_boundary_pixels": 0,
            "pred_boundary_pixels": 0,
            "boundary_metric_defined": False,
            "boundary_undefined_reason": "both_boundaries_empty; distance_metrics_undefined",
        }
    if truth_count == 0 or pred_count == 0:
        return {
            "hd95": None,
            "assd": None,
            "boundary_f1": 0.0,
            "gt_boundary_pixels": truth_count,
            "pred_boundary_pixels": pred_count,
            "boundary_metric_defined": False,
            "boundary_undefined_reason": "one_boundary_empty; distance_metrics_undefined",
        }
    distance_to_truth = ndimage.distance_transform_edt(~truth_boundary)
    distance_to_prediction = ndimage.distance_transform_edt(~pred_boundary)
    pred_to_truth = distance_to_truth[pred_boundary].astype(np.float64, copy=False)
    truth_to_pred = distance_to_prediction[truth_boundary].astype(np.float64, copy=False)
    hd95 = float(max(np.quantile(pred_to_truth, 0.95), np.quantile(truth_to_pred, 0.95)))
    assd = float(np.concatenate((pred_to_truth, truth_to_pred)).mean())
    tolerance = _finite(tolerance_pixels, "boundary tolerance")
    if tolerance < 0:
        raise FinalTestEvaluationError("Boundary tolerance must be nonnegative.")
    precision = float(np.mean(pred_to_truth <= tolerance))
    recall = float(np.mean(truth_to_pred <= tolerance))
    boundary_f1 = 1.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))
    return {
        "hd95": hd95,
        "assd": assd,
        "boundary_f1": boundary_f1,
        "gt_boundary_pixels": truth_count,
        "pred_boundary_pixels": pred_count,
        "boundary_metric_defined": True,
        "boundary_undefined_reason": "",
    }


# Backwards-readable metric aliases.
calculate_metrics = compute_pixel_metrics
calculate_boundary_metrics = compute_boundary_metrics


def evaluate_raw_predictions(raw_predictions: Sequence[RawPrediction], manifest: ManifestContext, threshold: float = LOCKED_THRESHOLD) -> list[TestCase]:
    threshold = enforce_locked_threshold(threshold)
    expected_ids = manifest.test_ids
    observed_ids = tuple(item.sample.sample_id for item in raw_predictions)
    if observed_ids != expected_ids:
        raise FinalTestEvaluationError("Prediction records are not aligned to the sorted Test manifest IDs.")
    cases: list[TestCase] = []
    for raw in raw_predictions:
        if raw.target.shape != raw.probability.shape or raw.target.shape != (COMMON_RESOLUTION, COMMON_RESOLUTION):
            raise FinalTestEvaluationError(f"Prediction/ground-truth geometry mismatch for {raw.sample.sample_id}.")
        prediction = raw.probability >= threshold
        metrics = compute_pixel_metrics(raw.probability, raw.target, threshold)
        boundary = compute_boundary_metrics(raw.target, prediction)
        boundary_failure = bool(
            boundary["boundary_f1"] < BOUNDARY_FAILURE_F1_THRESHOLD
            or (boundary["hd95"] is not None and boundary["hd95"] > BOUNDARY_FAILURE_HD95_PIXELS)
            or (boundary["assd"] is not None and boundary["assd"] > BOUNDARY_FAILURE_ASSD_PIXELS)
        )
        boundary = dict(boundary) | {
            "boundary_failure": boundary_failure,
            "boundary_failure_rule": "boundary_f1 < 0.50 or HD95 > 10 px or ASSD > 3 px; undefined distance is not imputed",
        }
        size_bin = segmentation_eda.assign_size_bin(raw.sample.foreground_fraction, manifest.size_bins)
        cases.append(
            TestCase(
                sample=raw.sample,
                size_bin=size_bin,
                image=raw.image,
                target=raw.target,
                probability=raw.probability,
                prediction=prediction,
                metrics=metrics,
                boundary=boundary,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# Aggregation and statistical analysis
# ---------------------------------------------------------------------------


MEAN_METRICS = ("dice", "iou", "precision", "recall", "specificity", "pixel_accuracy")
DISTRIBUTION_METRICS = ("dice", "iou")
OVERALL_FIELDS = (
    "sample_count", "mean_dice", "mean_iou", "precision", "recall", "sensitivity", "specificity", "pixel_accuracy",
    "class_macro_dice", "worst_class_dice", "class_dice_gap", "glioma_dice", "meningioma_dice", "pituitary_dice",
    "empty_prediction_rate", "empty_ground_truth_rate", "dice_median", "dice_std", "dice_q1", "dice_q3", "dice_min", "dice_max",
    "iou_median", "iou_std", "iou_q1", "iou_q3", "iou_min", "iou_max", "mean_hd95", "mean_assd", "mean_boundary_f1",
    "boundary_metric_defined_rate", "inference_time_seconds", "peak_gpu_memory_mb",
)
GROUP_FIELDS = (
    "sample_count", "mean_dice", "mean_iou", "mean_precision", "precision", "mean_recall", "recall", "sensitivity",
    "mean_specificity", "specificity", "mean_pixel_accuracy", "pixel_accuracy", "empty_prediction_rate", "empty_ground_truth_rate",
    "dice_median", "dice_std", "dice_q1", "dice_q3", "dice_min", "dice_max", "iou_median", "iou_std", "iou_q1", "iou_q3",
    "iou_min", "iou_max", "mean_hd95", "mean_assd", "mean_boundary_f1", "boundary_metric_defined_rate",
)
PER_IMAGE_FIELDS = (
    "sample_id", "class_label", "size_bin", "manifest_foreground_fraction", "ground_truth_foreground_pixels", "predicted_foreground_pixels",
    "ground_truth_area_ratio", "predicted_area_ratio", "tumor_area_ratio", "dice", "iou", "precision", "recall", "sensitivity",
    "specificity", "pixel_accuracy", "empty_prediction", "empty_ground_truth", "tp_pixels", "fp_pixels", "fn_pixels", "tn_pixels",
    "hd95", "assd", "boundary_f1", "gt_boundary_pixels", "pred_boundary_pixels", "boundary_metric_defined", "boundary_failure",
)
BOUNDARY_FIELDS = (
    "sample_id", "class_label", "size_bin", "hd95", "assd", "boundary_f1", "gt_boundary_pixels", "pred_boundary_pixels",
    "boundary_metric_defined", "boundary_undefined_reason", "boundary_failure",
)
BOOTSTRAP_FIELDS = (
    "scope", "group", "metric", "sample_count", "observed_mean", "ci_lower", "ci_upper", "repetitions", "seed",
    "confidence_level", "bootstrap_unit", "defined", "undefined_reason",
)
COMPARISON_FIELDS = ("scope", "group", "metric", "validation_value", "test_value", "delta_test_minus_validation", "note")
FAILURE_FIELDS = (
    "sample_id", "class_label", "size_bin", "dice", "iou", "fp_pixels", "fn_pixels", "empty_prediction", "empty_ground_truth",
    "boundary_f1", "hd95", "assd", "boundary_failure", "failure_categories", "selection_note",
)


def _distribution(values: Sequence[float]) -> JsonDict:
    if not values:
        return {"median": None, "std": None, "q1": None, "q3": None, "min": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "median": float(np.median(array)),
        "std": float(np.std(array, ddof=0)),
        "q1": float(np.quantile(array, 0.25)),
        "q3": float(np.quantile(array, 0.75)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def _aggregate_subset(cases: Sequence[TestCase]) -> JsonDict:
    result: JsonDict = {"sample_count": len(cases)}
    for field in MEAN_METRICS:
        values = [float(case.metrics[field]) for case in cases]
        result[f"mean_{field}"] = float(np.mean(values)) if values else None
    result["precision"] = result["mean_precision"]
    result["recall"] = result["mean_recall"]
    result["sensitivity"] = result["mean_recall"]
    result["specificity"] = result["mean_specificity"]
    result["pixel_accuracy"] = result["mean_pixel_accuracy"]
    result["empty_prediction_rate"] = float(np.mean([bool(case.metrics["empty_prediction"]) for case in cases])) if cases else None
    result["empty_ground_truth_rate"] = float(np.mean([bool(case.metrics["empty_ground_truth"]) for case in cases])) if cases else None
    for metric in DISTRIBUTION_METRICS:
        values = [float(case.metrics[metric]) for case in cases]
        distribution = _distribution(values)
        result.update({f"{metric}_{key}": value for key, value in distribution.items()})
    for field, output in (("hd95", "mean_hd95"), ("assd", "mean_assd"), ("boundary_f1", "mean_boundary_f1")):
        values = [float(case.boundary[field]) for case in cases if case.boundary[field] is not None and math.isfinite(float(case.boundary[field]))]
        result[output] = float(np.mean(values)) if values else None
    result["boundary_metric_defined_rate"] = (
        float(np.mean([bool(case.boundary["boundary_metric_defined"]) for case in cases])) if cases else None
    )
    return result


def aggregate_test_cases(cases: Sequence[TestCase], runtime: Mapping[str, Any] | None = None) -> tuple[JsonDict, list[JsonDict], list[JsonDict], JsonDict]:
    if not cases:
        raise FinalTestEvaluationError("Cannot aggregate an empty Test evaluation.")
    overall = _aggregate_subset(cases)
    class_rows: list[JsonDict] = []
    for class_name in CLASS_NAMES:
        subset = [case for case in cases if case.sample.class_label == class_name]
        class_rows.append({"class_label": class_name, **_aggregate_subset(subset)})
    size_rows: list[JsonDict] = []
    for size_bin in SIZE_BINS:
        subset = [case for case in cases if case.size_bin == size_bin]
        size_rows.append({"size_bin": size_bin, **_aggregate_subset(subset)})
    valid_class_rows = [row for row in class_rows if int(row["sample_count"]) > 0 and row.get("mean_dice") is not None]
    if len(valid_class_rows) == len(CLASS_NAMES):
        class_dices = [float(row["mean_dice"]) for row in valid_class_rows]
        overall["class_macro_dice"] = float(np.mean(class_dices))
        overall["worst_class_dice"] = float(np.min(class_dices))
        overall["class_dice_gap"] = float(np.max(class_dices) - np.min(class_dices))
        for class_name in CLASS_NAMES:
            overall[f"{class_name.replace('_tumor', '')}_dice"] = float(next(row["mean_dice"] for row in class_rows if row["class_label"] == class_name))
    else:
        overall["class_macro_dice"] = None
        overall["worst_class_dice"] = None
        overall["class_dice_gap"] = None
        for class_name in CLASS_NAMES:
            overall[f"{class_name.replace('_tumor', '')}_dice"] = None
    runtime = dict(runtime or {})
    overall["inference_time_seconds"] = runtime.get("inference_time_seconds")
    overall["peak_gpu_memory_mb"] = runtime.get("peak_gpu_memory_mb")
    failure_rates = {
        "false_positive_rate": float(np.mean([case.metrics["fp_pixels"] > 0 for case in cases])),
        "false_negative_rate": float(np.mean([case.metrics["fn_pixels"] > 0 for case in cases])),
        "empty_prediction_rate": overall["empty_prediction_rate"],
        "empty_ground_truth_rate": overall["empty_ground_truth_rate"],
        "boundary_failure_rate": float(np.mean([bool(case.boundary["boundary_failure"]) for case in cases])),
        "any_failure_rate": float(
            np.mean([case.metrics["fp_pixels"] > 0 or case.metrics["fn_pixels"] > 0 or bool(case.boundary["boundary_failure"]) for case in cases])
        ),
    }
    return overall, class_rows, size_rows, failure_rates


def per_image_rows(cases: Sequence[TestCase]) -> list[JsonDict]:
    rows: list[JsonDict] = []
    for case in cases:
        row = {
            "sample_id": case.sample.sample_id,
            "class_label": case.sample.class_label,
            "size_bin": case.size_bin,
            "manifest_foreground_fraction": case.sample.foreground_fraction,
            **dict(case.metrics),
            **dict(case.boundary),
        }
        rows.append(row)
    return rows


def boundary_rows(cases: Sequence[TestCase]) -> list[JsonDict]:
    return [
        {
            "sample_id": case.sample.sample_id,
            "class_label": case.sample.class_label,
            "size_bin": case.size_bin,
            **dict(case.boundary),
        }
        for case in cases
    ]


def bootstrap_confidence_interval(values: Sequence[float], *, repetitions: int = BOOTSTRAP_REPETITIONS, seed: int = BOOTSTRAP_SEED, confidence_level: float = CONFIDENCE_LEVEL) -> JsonDict:
    """Return a reproducible image-level percentile bootstrap interval."""
    if repetitions < 1 or seed < 0:
        raise FinalTestEvaluationError("Bootstrap repetitions must be positive and seed nonnegative.")
    confidence_level = _finite(confidence_level, "bootstrap confidence level")
    if not 0 < confidence_level < 1:
        raise FinalTestEvaluationError("Bootstrap confidence level must be in (0,1).")
    finite_values = np.asarray([float(value) for value in values], dtype=np.float64)
    if finite_values.size == 0:
        return {
            "sample_count": 0,
            "observed_mean": None,
            "ci_lower": None,
            "ci_upper": None,
            "repetitions": repetitions,
            "seed": seed,
            "confidence_level": confidence_level,
            "bootstrap_unit": "Test image",
            "defined": False,
            "undefined_reason": "no_samples",
        }
    if not np.isfinite(finite_values).all():
        raise FinalTestEvaluationError("Bootstrap values must be finite.")
    rng = np.random.default_rng(seed)
    bootstrapped = np.empty(repetitions, dtype=np.float64)
    chunk_size = 256
    for start in range(0, repetitions, chunk_size):
        stop = min(start + chunk_size, repetitions)
        indexes = rng.integers(0, len(finite_values), size=(stop - start, len(finite_values)))
        bootstrapped[start:stop] = finite_values[indexes].mean(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(bootstrapped, [alpha, 1.0 - alpha])
    return {
        "sample_count": int(finite_values.size),
        "observed_mean": float(np.mean(finite_values)),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "repetitions": repetitions,
        "seed": seed,
        "confidence_level": confidence_level,
        "bootstrap_unit": "Test image",
        "defined": True,
        "undefined_reason": "",
    }


def build_bootstrap_rows(cases: Sequence[TestCase], *, repetitions: int = BOOTSTRAP_REPETITIONS, seed: int = BOOTSTRAP_SEED) -> list[JsonDict]:
    rows: list[JsonDict] = []
    specifications: list[tuple[str, str, str, Sequence[TestCase]]] = [
        ("overall", "overall", "dice", cases),
        ("overall", "overall", "iou", cases),
    ]
    for class_name in CLASS_NAMES:
        specifications.append(("classwise", class_name, "dice", [case for case in cases if case.sample.class_label == class_name]))
    for size_bin in SIZE_BINS:
        specifications.append(("sizewise", size_bin, "dice", [case for case in cases if case.size_bin == size_bin]))
    for index, (scope, group, metric, subset) in enumerate(specifications):
        values = [float(case.metrics[metric]) for case in subset]
        result = bootstrap_confidence_interval(values, repetitions=repetitions, seed=seed + index)
        rows.append({"scope": scope, "group": group, "metric": metric, **result})
    return rows


def _validation_metrics_from_lock(lock: FinalModelLock) -> tuple[JsonDict, Mapping[str, Mapping[str, Any]]]:
    validation = dict(_mapping(lock.config.get("validation_metrics"), "final_model_config.validation_metrics"))
    classwise = _mapping(validation.get("classwise"), "final_model_config.validation_metrics.classwise")
    if set(classwise) != set(CLASS_NAMES):
        raise FinalTestEvaluationError("Phase 11.9 validation metrics do not cover all three classes.")
    return validation, classwise


def build_validation_test_comparison(lock: FinalModelLock, overall: Mapping[str, Any], class_rows: Sequence[Mapping[str, Any]]) -> list[JsonDict]:
    validation, validation_classes = _validation_metrics_from_lock(lock)
    rows: list[JsonDict] = []
    overall_fields = (
        ("mean_dice", "mean_dice"), ("mean_iou", "mean_iou"), ("precision", "precision"), ("recall", "recall"),
        ("specificity", "specificity"), ("pixel_accuracy", "pixel_accuracy"), ("class_macro_dice", "class_macro_dice"),
        ("worst_class_dice", "worst_class_dice"), ("class_dice_gap", "class_dice_gap"), ("empty_prediction_rate", "empty_prediction_rate"),
    )
    for metric, validation_key in overall_fields:
        validation_value = _finite(validation.get(validation_key), f"Validation metric {validation_key}")
        test_value = overall.get(metric)
        if test_value is None:
            continue
        test_value = _finite(test_value, f"Test metric {metric}")
        rows.append({
            "scope": "overall", "group": "overall", "metric": metric, "validation_value": validation_value,
            "test_value": test_value, "delta_test_minus_validation": test_value - validation_value,
            "note": "Validation value copied from Phase 11.9 final_model_config; Test value is independent evaluation.",
        })
    class_by_name = {str(row["class_label"]): row for row in class_rows}
    class_fields = (
        ("mean_dice", "mean_dice"), ("mean_iou", "mean_iou"), ("mean_precision", "mean_precision"),
        ("mean_recall", "mean_recall"), ("mean_specificity", "mean_specificity"), ("mean_pixel_accuracy", "mean_pixel_accuracy"),
        ("empty_prediction_rate", "empty_prediction_rate"),
    )
    for class_name in CLASS_NAMES:
        current = class_by_name[class_name]
        for metric, validation_key in class_fields:
            raw_validation_value = validation_classes[class_name].get(validation_key)
            if raw_validation_value is None and validation_key in (
                "mean_specificity", "mean_pixel_accuracy"
            ):
                continue
            validation_value = _finite(raw_validation_value, f"Validation {class_name}.{validation_key}")
            test_value = current.get(metric)
            if test_value is None:
                continue
            test_value = _finite(test_value, f"Test {class_name}.{metric}")
            rows.append({
                "scope": "classwise", "group": class_name, "metric": metric, "validation_value": validation_value,
                "test_value": test_value, "delta_test_minus_validation": test_value - validation_value,
                "note": "No patient-level generalization claim; patient identifiers are unavailable.",
            })
    return rows


def failure_case_rows(cases: Sequence[TestCase]) -> list[JsonDict]:
    rows: list[JsonDict] = []
    for case in cases:
        categories: list[str] = []
        if int(case.metrics["fp_pixels"]) > 0:
            categories.append("false_positive")
        if int(case.metrics["fn_pixels"]) > 0:
            categories.append("false_negative")
        if bool(case.metrics["empty_prediction"]):
            categories.append("empty_prediction")
        if bool(case.boundary["boundary_failure"]):
            categories.append("boundary_failure")
        if not categories:
            continue
        rows.append({
            "sample_id": case.sample.sample_id, "class_label": case.sample.class_label, "size_bin": case.size_bin,
            "dice": case.metrics["dice"], "iou": case.metrics["iou"], "fp_pixels": case.metrics["fp_pixels"],
            "fn_pixels": case.metrics["fn_pixels"], "empty_prediction": case.metrics["empty_prediction"],
            "empty_ground_truth": case.metrics["empty_ground_truth"], "boundary_f1": case.boundary["boundary_f1"],
            "hd95": case.boundary["hd95"], "assd": case.boundary["assd"], "boundary_failure": case.boundary["boundary_failure"],
            "failure_categories": "|".join(categories), "selection_note": "All cases with at least one deterministic failure flag are retained.",
        })
    return rows


# ---------------------------------------------------------------------------
# Figures and MRI galleries
# ---------------------------------------------------------------------------


def _save_figure(figure: Any, figures_dir: Path, stem: str) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png = figures_dir / f"{stem}.png"
    svg = figures_dir / f"{stem}.svg"
    figure.tight_layout()
    figure.savefig(png, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="#ffffff")
    figure.savefig(svg, format="svg", bbox_inches="tight", facecolor="#ffffff")
    plt.close(figure)
    return [f"figures/{png.name}", f"figures/{svg.name}"]


def _no_data(axis: Any, message: str = "No defined cases") -> None:
    axis.text(0.5, 0.5, message, ha="center", va="center", color="#64748b")
    axis.set_axis_off()


def _class_label(value: str) -> str:
    return value.replace("_tumor", "").replace("_", " ").title()


def make_figures(
    overall: Mapping[str, Any],
    class_rows: Sequence[Mapping[str, Any]],
    size_rows: Sequence[Mapping[str, Any]],
    cases: Sequence[TestCase],
    bootstrap_rows: Sequence[Mapping[str, Any]],
    comparison_rows: Sequence[Mapping[str, Any]],
    failure_rates: Mapping[str, Any],
    runtime: Mapping[str, Any],
    figures_dir: Path,
) -> list[str]:
    paths: list[str] = []
    # Overall Test Performance
    figure, axis = plt.subplots(figsize=(9, 5))
    names = ["Dice", "IoU", "Precision", "Recall", "Specificity", "Pixel Accuracy", "Macro Dice", "Worst Class"]
    keys = ["mean_dice", "mean_iou", "precision", "recall", "specificity", "pixel_accuracy", "class_macro_dice", "worst_class_dice"]
    values = [overall.get(key) for key in keys]
    valid = [(name, float(value)) for name, value in zip(names, values) if value is not None]
    if valid:
        bars = axis.bar([item[0] for item in valid], [item[1] for item in valid], color="#0f766e")
        axis.bar_label(bars, fmt="%.3f", padding=3)
        axis.set_ylim(0, 1)
        axis.tick_params(axis="x", rotation=30)
        axis.set_ylabel("Score")
    else:
        _no_data(axis)
    axis.set_title("Overall Test Performance")
    paths.extend(_save_figure(figure, figures_dir, "overall_test_performance"))

    # Validation versus Test Performance
    figure, axis = plt.subplots(figsize=(9, 5))
    comparison_overall = [row for row in comparison_rows if row["scope"] == "overall" and row["group"] == "overall" and row["metric"] in {"mean_dice", "mean_iou", "precision", "recall"}]
    if comparison_overall:
        labels = [str(row["metric"]).replace("mean_", "").replace("_", " ").title() for row in comparison_overall]
        x = np.arange(len(labels))
        width = 0.36
        axis.bar(x - width / 2, [float(row["validation_value"]) for row in comparison_overall], width, label="Validation", color="#7c3aed")
        axis.bar(x + width / 2, [float(row["test_value"]) for row in comparison_overall], width, label="Test", color="#0891b2")
        axis.set_xticks(x, labels)
        axis.set_ylim(0, 1)
        axis.legend()
    else:
        _no_data(axis)
    axis.set_title("Validation vs Test Performance")
    paths.extend(_save_figure(figure, figures_dir, "validation_vs_test_performance"))

    # Class-wise Dice and IoU
    figure, axis = plt.subplots(figsize=(8, 5))
    labels = [_class_label(str(row["class_label"])) for row in class_rows]
    dice_values = [row.get("mean_dice") for row in class_rows]
    iou_values = [row.get("mean_iou") for row in class_rows]
    x = np.arange(len(labels))
    axis.bar(x - 0.18, [float(value) if value is not None else np.nan for value in dice_values], 0.36, label="Dice", color="#0f766e")
    axis.bar(x + 0.18, [float(value) if value is not None else np.nan for value in iou_values], 0.36, label="IoU", color="#2563eb")
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1)
    axis.legend()
    axis.set_title("Class-wise Dice and IoU")
    paths.extend(_save_figure(figure, figures_dir, "classwise_dice_iou"))

    # Class-wise performance distribution
    figure, axes = plt.subplots(1, 2, figsize=(10, 5))
    for axis, metric in zip(axes, ("dice", "iou")):
        labeled_values = [
            (_class_label(name), [float(case.metrics[metric]) for case in cases if case.sample.class_label == name])
            for name in CLASS_NAMES
        ]
        labeled_values = [(label, values) for label, values in labeled_values if values]
        if labeled_values:
            axis.boxplot([values for _, values in labeled_values], tick_labels=[label for label, _ in labeled_values], showmeans=True)
            axis.set_ylim(0, 1)
            axis.tick_params(axis="x", rotation=25)
            axis.set_ylabel(metric.upper())
        else:
            _no_data(axis)
        axis.set_title(f"Class-wise {metric.upper()} Distribution")
    paths.extend(_save_figure(figure, figures_dir, "classwise_performance_distribution"))

    # Tumor-size performance
    figure, axis = plt.subplots(figsize=(8, 5))
    valid_size = [row for row in size_rows if int(row["sample_count"]) > 0 and row.get("mean_dice") is not None]
    if valid_size:
        bars = axis.bar([str(row["size_bin"]).title() for row in valid_size], [float(row["mean_dice"]) for row in valid_size], color=["#2563eb", "#0f766e", "#ea580c"][: len(valid_size)])
        axis.bar_label(bars, fmt="%.3f", padding=3)
        axis.set_ylim(0, 1)
        axis.set_ylabel("Mean per-image Dice")
    else:
        _no_data(axis)
    axis.set_title("Tumor Size Performance")
    paths.extend(_save_figure(figure, figures_dir, "tumor_size_performance"))

    # Dice histogram
    figure, axis = plt.subplots(figsize=(8, 5))
    if cases:
        axis.hist([float(case.metrics["dice"]) for case in cases], bins=min(30, max(5, len(cases))), color="#0f766e", alpha=0.85)
        axis.set_xlabel("Dice")
        axis.set_ylabel("Test samples")
    else:
        _no_data(axis)
    axis.set_title("Test Dice Histogram")
    paths.extend(_save_figure(figure, figures_dir, "dice_histogram"))

    # Dice box plot
    figure, axis = plt.subplots(figsize=(8, 5))
    groups = [[float(case.metrics["dice"]) for case in cases]]
    labels = ["Overall"]
    for row in class_rows:
        group = [float(case.metrics["dice"]) for case in cases if case.sample.class_label == row["class_label"]]
        if group:
            groups.append(group)
            labels.append(_class_label(str(row["class_label"])))
    for row in size_rows:
        group = [float(case.metrics["dice"]) for case in cases if case.size_bin == row["size_bin"]]
        if group:
            groups.append(group)
            labels.append(str(row["size_bin"]).title())
    axis.boxplot(groups, tick_labels=labels, showmeans=True)
    axis.set_ylim(0, 1)
    axis.tick_params(axis="x", rotation=35)
    axis.set_ylabel("Dice")
    axis.set_title("Dice Box Plot")
    paths.extend(_save_figure(figure, figures_dir, "dice_box_plot"))

    # Precision versus recall scatter
    figure, axis = plt.subplots(figsize=(7, 6))
    if cases:
        colors = {name: color for name, color in zip(CLASS_NAMES, ("#2563eb", "#ea580c", "#7c3aed"))}
        for name in CLASS_NAMES:
            subset = [case for case in cases if case.sample.class_label == name]
            if subset:
                axis.scatter([case.metrics["precision"] for case in subset], [case.metrics["recall"] for case in subset], label=_class_label(name), alpha=0.7, s=24, c=colors[name])
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel("Precision")
        axis.set_ylabel("Recall / Sensitivity")
        axis.legend()
    else:
        _no_data(axis)
    axis.set_title("Precision vs Recall")
    paths.extend(_save_figure(figure, figures_dir, "precision_vs_recall_scatter"))

    # Tumor area ratio versus Dice
    figure, axis = plt.subplots(figsize=(7, 6))
    if cases:
        axis.scatter([case.metrics["tumor_area_ratio"] for case in cases], [case.metrics["dice"] for case in cases], alpha=0.65, s=24, color="#0f766e")
        axis.set_xlabel("Ground-truth tumor area ratio")
        axis.set_ylabel("Dice")
        axis.set_ylim(0, 1)
    else:
        _no_data(axis)
    axis.set_title("Tumor Area Ratio vs Dice")
    paths.extend(_save_figure(figure, figures_dir, "tumor_area_ratio_vs_dice_scatter"))

    # Boundary metric distribution
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for axis, field, title in zip(axes, ("hd95", "assd", "boundary_f1"), ("HD95 (pixels)", "ASSD (pixels)", "Boundary F1")):
        values = [float(case.boundary[field]) for case in cases if case.boundary[field] is not None]
        if values:
            axis.boxplot(values, tick_labels=["Test"], showmeans=True)
            if field == "boundary_f1":
                axis.set_ylim(0, 1)
        else:
            _no_data(axis, "No defined boundary distances")
        axis.set_title(title)
    paths.extend(_save_figure(figure, figures_dir, "boundary_metric_distribution"))

    # Bootstrap confidence intervals
    figure, axis = plt.subplots(figsize=(10, 6))
    valid_bootstrap = [row for row in bootstrap_rows if row.get("defined") and row.get("ci_lower") is not None]
    if valid_bootstrap:
        labels = [f"{row['scope']}:{row['group']} {row['metric']}" for row in valid_bootstrap]
        positions = np.arange(len(labels))
        means = [float(row["observed_mean"]) for row in valid_bootstrap]
        lower = np.asarray(means) - np.asarray([float(row["ci_lower"]) for row in valid_bootstrap])
        upper = np.asarray([float(row["ci_upper"]) for row in valid_bootstrap]) - np.asarray(means)
        axis.errorbar(means, positions, xerr=[lower, upper], fmt="o", color="#0f766e", capsize=3)
        axis.set_yticks(positions, labels)
        axis.set_xlim(0, 1)
        axis.set_xlabel("Score with percentile 95% CI")
    else:
        _no_data(axis)
    axis.set_title("Bootstrap Confidence Intervals")
    paths.extend(_save_figure(figure, figures_dir, "bootstrap_confidence_intervals"))

    # Failure-rate analysis
    figure, axis = plt.subplots(figsize=(8, 5))
    names = ["False positive", "False negative", "Empty prediction", "Boundary failure", "Any failure"]
    keys = ["false_positive_rate", "false_negative_rate", "empty_prediction_rate", "boundary_failure_rate", "any_failure_rate"]
    values = [float(failure_rates.get(key, 0.0) or 0.0) for key in keys]
    bars = axis.bar(names, values, color="#ea580c")
    axis.bar_label(bars, fmt="%.1%", padding=3)
    axis.set_ylim(0, 1)
    axis.tick_params(axis="x", rotation=25)
    axis.set_ylabel("Rate")
    axis.set_title("Failure Rate Analysis")
    paths.extend(_save_figure(figure, figures_dir, "failure_rate_analysis"))

    # Class x size heatmap
    figure, axis = plt.subplots(figsize=(7, 5))
    matrix = np.full((len(CLASS_NAMES), len(SIZE_BINS)), np.nan, dtype=float)
    for row_index, class_name in enumerate(CLASS_NAMES):
        for col_index, size_bin in enumerate(SIZE_BINS):
            subset = [case for case in cases if case.sample.class_label == class_name and case.size_bin == size_bin]
            if subset:
                matrix[row_index, col_index] = float(np.mean([case.metrics["dice"] for case in subset]))
    masked = np.ma.masked_invalid(matrix)
    image = axis.imshow(masked, vmin=0, vmax=1, cmap="viridis")
    axis.set_xticks(range(len(SIZE_BINS)), [name.title() for name in SIZE_BINS])
    axis.set_yticks(range(len(CLASS_NAMES)), [_class_label(name) for name in CLASS_NAMES])
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix[row_index, col_index]
            axis.text(col_index, row_index, "n/a" if np.isnan(value) else f"{value:.3f}", ha="center", va="center", color="white" if not np.isnan(value) and value < 0.55 else "black")
    figure.colorbar(image, ax=axis, label="Mean Dice")
    axis.set_title("Class × Tumor Size Performance Heatmap")
    paths.extend(_save_figure(figure, figures_dir, "class_x_tumor_size_performance_heatmap"))

    # Inference efficiency summary
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.axis("off")
    inference_seconds = runtime.get("inference_time_seconds")
    peak_memory = runtime.get("peak_gpu_memory_mb")
    throughput = len(cases) / float(inference_seconds) if inference_seconds not in (None, 0) else None
    text = "\n".join(
        (
            "Inference Efficiency Summary",
            f"Test samples: {len(cases)}",
            f"Model forward time: {'n/a' if inference_seconds is None else f'{float(inference_seconds):.3f} s'}",
            f"Images per second: {'n/a' if throughput is None else f'{throughput:.2f}'}",
            f"Peak GPU memory: {'n/a' if peak_memory is None else f'{float(peak_memory):.1f} MiB'}",
            "Timing excludes checkpoint construction and metric post-processing.",
        )
    )
    axis.text(0.05, 0.85, text, va="top", fontsize=13, family="DejaVu Sans Mono")
    paths.extend(_save_figure(figure, figures_dir, "inference_efficiency_summary"))
    return paths


def _overlay(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.42) -> np.ndarray:
    base = np.stack((image, image, image), axis=-1).astype(np.float32)
    output = base.copy()
    color_array = np.asarray(color, dtype=np.float32)
    output[mask] = (1.0 - alpha) * output[mask] + alpha * color_array
    return np.clip(output, 0, 255).astype(np.uint8)


def _combined_overlay(image: np.ndarray, truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    output = np.stack((image, image, image), axis=-1).astype(np.float32)
    output[truth] = 0.60 * output[truth] + 0.40 * np.asarray((15, 118, 110), dtype=np.float32)
    output[prediction] = 0.60 * output[prediction] + 0.40 * np.asarray((234, 88, 12), dtype=np.float32)
    return np.clip(output, 0, 255).astype(np.uint8)


def _error_map(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    output = np.zeros((*truth.shape, 3), dtype=np.uint8)
    output[truth & prediction] = (15, 118, 110)
    output[~truth & prediction] = (220, 38, 38)
    output[truth & ~prediction] = (37, 99, 235)
    return output


def _boundary_comparison(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    truth_boundary = truth & ~ndimage.binary_erosion(truth, border_value=0)
    prediction_boundary = prediction & ~ndimage.binary_erosion(prediction, border_value=0)
    output = np.zeros((*truth.shape, 3), dtype=np.uint8)
    output[truth_boundary] = (15, 118, 110)
    output[prediction_boundary] = (234, 88, 12)
    output[truth_boundary & prediction_boundary] = (245, 158, 11)
    return output


def _gallery_slug(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "sample"
    return f"{normalized[:64]}_{hashlib.sha256(value.encode('utf-8')).hexdigest()[:10]}"


def save_case_gallery(case: TestCase, destination: Path, title: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(3, 3, figsize=(11, 11), squeeze=False)
    panels: tuple[tuple[np.ndarray, str, str | None], ...] = (
        (case.image, "Original MRI · preprocessed 256×256", "gray"),
        (case.target.astype(np.uint8), "Ground Truth Mask", "Greens"),
        (case.prediction.astype(np.uint8), "Predicted Mask · threshold 0.50", "Oranges"),
        (case.probability, "Probability Heatmap", "magma"),
        (_overlay(case.image, case.target, (15, 118, 110)), "Ground Truth Overlay", None),
        (_overlay(case.image, case.prediction, (234, 88, 12)), "Prediction Overlay", None),
        (_boundary_comparison(case.target, case.prediction), "Boundary Comparison", None),
        (_error_map(case.target, case.prediction), "TP teal · FP red · FN blue", None),
    )
    for axis in axes.ravel():
        axis.axis("off")
    for axis, (panel, label, cmap) in zip(axes.ravel(), panels):
        if cmap is None:
            axis.imshow(panel)
        elif cmap == "gray":
            axis.imshow(panel, cmap=cmap, vmin=0, vmax=255)
        else:
            axis.imshow(panel, cmap=cmap, vmin=0, vmax=1)
        axis.set_title(label, fontsize=9)
        axis.axis("off")
    metrics_text = (
        f"sample_id: {case.sample.sample_id}\n"
        f"class: {_class_label(case.sample.class_label)} · size: {case.size_bin.title()}\n"
        f"Dice: {float(case.metrics['dice']):.4f} · IoU: {float(case.metrics['iou']):.4f}\n"
        f"GT area ratio: {float(case.metrics['ground_truth_area_ratio']):.4%} · predicted: {float(case.metrics['predicted_area_ratio']):.4%}\n"
        f"HD95: {'undefined' if case.boundary['hd95'] is None else f'{float(case.boundary['hd95']):.2f} px'} · ASSD: {'undefined' if case.boundary['assd'] is None else f'{float(case.boundary['assd']):.2f} px'}\n"
        f"Boundary F1: {float(case.boundary['boundary_f1']):.4f}"
    )
    axes[2, 2].text(0.02, 0.98, metrics_text, va="top", ha="left", fontsize=9, family="DejaVu Sans Mono", transform=axes[2, 2].transAxes)
    figure.suptitle(title, fontsize=13, fontweight="semibold")
    figure.tight_layout()
    figure.savefig(destination, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="#ffffff")
    plt.close(figure)


def _select_gallery_cases(cases: Sequence[TestCase], gallery_id: str) -> tuple[list[TestCase], str]:
    if gallery_id == "best_prediction_cases":
        candidates = list(cases)
        candidates.sort(key=lambda case: (-float(case.metrics["dice"]), case.sample.sample_id))
        return candidates[:GALLERY_SIZE], "highest Dice, then sample_id"
    if gallery_id == "median_prediction_cases":
        median = float(np.median([case.metrics["dice"] for case in cases])) if cases else 0.0
        candidates = list(cases)
        candidates.sort(key=lambda case: (abs(float(case.metrics["dice"]) - median), case.sample.sample_id))
        return candidates[:GALLERY_SIZE], f"closest to overall Dice median {median:.6f}, then sample_id"
    if gallery_id == "worst_prediction_cases":
        candidates = list(cases)
        candidates.sort(key=lambda case: (float(case.metrics["dice"]), case.sample.sample_id))
        return candidates[:GALLERY_SIZE], "lowest Dice, then sample_id"
    class_map = {f"{name.replace('_tumor', '')}_cases": name for name in CLASS_NAMES}
    if gallery_id in class_map:
        class_name = class_map[gallery_id]
        candidates = [case for case in cases if case.sample.class_label == class_name]
        candidates.sort(key=lambda case: (float(case.metrics["dice"]), case.sample.sample_id))
        return candidates[:GALLERY_SIZE], f"lowest Dice within {_class_label(class_name)}, then sample_id"
    if gallery_id.endswith("_tumor_cases"):
        # Defensive fallback for a future class label; no arbitrary cases are selected.
        return [], "unsupported class gallery"
    if gallery_id.endswith("_tumor_size_cases"):
        size_bin = gallery_id.replace("_tumor_size_cases", "")
        candidates = [case for case in cases if case.size_bin == size_bin]
        candidates.sort(key=lambda case: (float(case.metrics["dice"]), case.sample.sample_id))
        return candidates[:GALLERY_SIZE], f"lowest Dice within Train-derived {size_bin} size bin, then sample_id"
    predicates = {
        "false_positive_cases": (lambda case: int(case.metrics["fp_pixels"]) > 0, "any false-positive pixel, then lowest Dice"),
        "false_negative_cases": (lambda case: int(case.metrics["fn_pixels"]) > 0, "any false-negative pixel, then lowest Dice"),
        "empty_prediction_cases": (lambda case: bool(case.metrics["empty_prediction"]), "empty prediction, then lowest Dice"),
        "boundary_failure_cases": (lambda case: bool(case.boundary["boundary_failure"]), "deterministic boundary-failure rule, then lowest Dice"),
    }
    if gallery_id in predicates:
        predicate, reason = predicates[gallery_id]
        candidates = [case for case in cases if predicate(case)]
        candidates.sort(key=lambda case: (float(case.metrics["dice"]), case.sample.sample_id))
        return candidates[:GALLERY_SIZE], reason
    return [], "unknown gallery"


def build_galleries(cases: Sequence[TestCase], galleries_dir: Path) -> tuple[list[JsonDict], list[JsonDict]]:
    gallery_ids = (
        "best_prediction_cases", "median_prediction_cases", "worst_prediction_cases",
        "glioma_cases", "meningioma_cases", "pituitary_cases",
        "small_tumor_size_cases", "medium_tumor_size_cases", "large_tumor_size_cases",
        "false_positive_cases", "false_negative_cases", "empty_prediction_cases", "boundary_failure_cases",
    )
    titles = {gallery_id: gallery_id.replace("_", " ").title() for gallery_id in gallery_ids}
    entries: list[JsonDict] = []
    manifest_rows: list[JsonDict] = []
    for gallery_id in gallery_ids:
        selected, selection_reason = _select_gallery_cases(cases, gallery_id)
        gallery_paths: list[str] = []
        for rank, case in enumerate(selected, start=1):
            relative = Path("galleries") / gallery_id / f"{rank:02d}_{_gallery_slug(case.sample.sample_id)}.png"
            destination = galleries_dir.parent / relative
            save_case_gallery(case, destination, f"{titles[gallery_id]} · rank {rank}")
            gallery_paths.append(relative.as_posix())
            manifest_rows.append({
                "gallery_id": gallery_id, "title": titles[gallery_id], "sample_count": len(selected),
                "sample_id": case.sample.sample_id, "selection_reason": selection_reason, "figure_path": relative.as_posix(),
            })
        if not selected:
            manifest_rows.append({
                "gallery_id": gallery_id, "title": titles[gallery_id], "sample_count": 0, "sample_id": "",
                "selection_reason": selection_reason, "figure_path": "",
            })
        entries.append({
            "gallery_id": gallery_id, "title": titles[gallery_id], "sample_count": len(selected),
            "selection_reason": selection_reason, "paths": gallery_paths,
            "empty_result": not bool(selected),
            "empty_message": "No Test cases matched this deterministic criterion." if not selected else "",
        })
    _write_csv(galleries_dir / "gallery_manifest.csv", ("gallery_id", "title", "sample_count", "sample_id", "selection_reason", "figure_path"), manifest_rows)
    return entries, manifest_rows


def write_prediction_artifact(cases: Sequence[TestCase], predictions_dir: Path) -> JsonDict:
    """Persist reusable probability maps and packed masks without pickle/object arrays."""
    if not cases:
        raise FinalTestEvaluationError("Cannot write a prediction artifact without Test cases.")
    predictions_dir.mkdir(parents=True, exist_ok=True)
    sample_ids = [case.sample.sample_id for case in cases]
    if len(set(sample_ids)) != len(sample_ids):
        raise FinalTestEvaluationError("Prediction artifact would contain duplicate sample IDs.")
    max_id_length = max(len(sample_id) for sample_id in sample_ids)
    probability_maps = np.stack([case.probability for case in cases]).astype(np.float16, copy=False)
    prediction_masks_packed = np.stack([np.packbits(case.prediction.reshape(-1), bitorder="little") for case in cases]).astype(np.uint8, copy=False)
    ground_truth_masks_packed = np.stack([np.packbits(case.target.reshape(-1), bitorder="little") for case in cases]).astype(np.uint8, copy=False)
    npz_path = predictions_dir / "test_predictions.npz"
    temporary = npz_path.with_name(f".{npz_path.name}.tmp")
    with temporary.open("wb") as sink:
        np.savez_compressed(
            sink,
            sample_ids=np.asarray(sample_ids, dtype=f"<U{max_id_length}"),
            probability_maps=probability_maps,
            prediction_masks_packed=prediction_masks_packed,
            ground_truth_masks_packed=ground_truth_masks_packed,
            mask_shape=np.asarray([COMMON_RESOLUTION, COMMON_RESOLUTION], dtype=np.int32),
        )
    os.replace(temporary, npz_path)
    metadata = {
        "format": "npz_compressed",
        "file": "predictions/test_predictions.npz",
        "sample_count": len(cases),
        "sample_ids_sha256": _path_hash(sample_ids),
        "sample_id_order": "sorted active-manifest Test sample_id order",
        "probability_maps": {"dtype": "float16", "shape": list(probability_maps.shape), "semantic": "foreground sigmoid probability; metrics computed from float32 in memory"},
        "prediction_masks": {"encoding": "numpy.packbits", "bitorder": "little", "dtype": "uint8", "shape": list(prediction_masks_packed.shape)},
        "ground_truth_masks": {"encoding": "numpy.packbits", "bitorder": "little", "dtype": "uint8", "shape": list(ground_truth_masks_packed.shape)},
        "mask_resolution": [COMMON_RESOLUTION, COMMON_RESOLUTION],
        "threshold": LOCKED_THRESHOLD,
        "generated_from_single_inference_pass": True,
    }
    metadata["npz_fingerprint"] = _fingerprint(npz_path, "test prediction NPZ")
    _write_json(predictions_dir / "prediction_metadata.json", metadata)
    return metadata


# ---------------------------------------------------------------------------
# Report rendering and publication
# ---------------------------------------------------------------------------


def _safe_asset(bundle_root: Path, reference: str, suffix: str) -> Path:
    relative = PurePosixPath(str(reference))
    if not relative.parts or any(part in {"", ".", ".."} for part in relative.parts) or relative.parts[0] not in {"figures", "galleries"}:
        raise FinalTestEvaluationError(f"Unsafe report asset reference: {reference}")
    if relative.suffix.casefold() != suffix.casefold():
        raise FinalTestEvaluationError(f"Report asset has unexpected type: {reference}")
    candidate = bundle_root.joinpath(*relative.parts)
    if candidate.is_symlink() or not candidate.is_file():
        raise FinalTestEvaluationError(f"Missing report asset: {candidate}")
    try:
        candidate.resolve().relative_to(bundle_root.resolve())
    except ValueError as exception:
        raise FinalTestEvaluationError(f"Report asset escapes bundle: {candidate}") from exception
    return candidate


def _png_data_uri(bundle_root: Path, reference: str) -> str:
    path = _safe_asset(bundle_root, reference, ".png")
    try:
        with Image.open(path) as image:
            image.verify()
    except (UnidentifiedImageError, OSError) as exception:
        raise FinalTestEvaluationError(f"Invalid report PNG: {path}") from exception
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    head = "".join(f"<th>{html.escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_report(summary: Mapping[str, Any], bundle_root: Path) -> str:
    """Render a self-contained HTML report from already-created artifacts."""
    figure_references = [str(reference) for reference in summary.get("figures", [])]
    png_figures = [reference for reference in figure_references if reference.casefold().endswith(".png")]
    svg_figures = [reference for reference in figure_references if reference.casefold().endswith(".svg")]
    figure_cards = "".join(
        f'<article class="figure-card"><h3>{html.escape(Path(reference).stem.replace("_", " ").title())}</h3><img src="{html.escape(_png_data_uri(bundle_root, reference), quote=True)}" alt="{html.escape(reference, quote=True)}"></article>'
        for reference in png_figures
    )
    for reference in svg_figures:
        _safe_asset(bundle_root, reference, ".svg")
    gallery_cards: list[str] = []
    for gallery in summary.get("galleries", []):
        gallery_map = _mapping(gallery, "gallery entry")
        paths = [str(path) for path in gallery_map.get("paths", [])]
        images = "".join(
            f'<img src="{html.escape(_png_data_uri(bundle_root, path), quote=True)}" alt="{html.escape(path, quote=True)}">'
            for path in paths
        )
        message = html.escape(str(gallery_map.get("empty_message", "")))
        gallery_cards.append(
            f'<article class="gallery-card"><h3>{html.escape(str(gallery_map.get("title", gallery_map.get("gallery_id", "Gallery"))))}</h3>'
            f'<p>{int(gallery_map.get("sample_count", 0))} selected. {html.escape(str(gallery_map.get("selection_reason", "")))} {message}</p>{images}</article>'
        )
    overall = _mapping(summary.get("overall_metrics", {}), "summary.overall_metrics")
    metric_rows = [
        ("Mean Dice", overall.get("mean_dice")), ("Mean IoU", overall.get("mean_iou")), ("Precision", overall.get("precision")),
        ("Recall / Sensitivity", overall.get("recall")), ("Class Macro Dice", overall.get("class_macro_dice")),
        ("Worst Class Dice", overall.get("worst_class_dice")), ("Empty Prediction Rate", overall.get("empty_prediction_rate")),
        ("Inference seconds", overall.get("inference_time_seconds")), ("Peak GPU MiB", overall.get("peak_gpu_memory_mb")),
    ]
    metrics_html = "".join(
        f'<article class="metric"><strong>{html.escape("n/a" if value is None else f"{float(value):.4f}" if isinstance(value, (float, int)) else str(value))}</strong><span>{html.escape(label)}</span></article>'
        for label, value in metric_rows
    )
    class_rows = summary.get("classwise_metrics", [])
    class_table = _html_table(
        ("Class", "N", "Mean Dice", "Mean IoU", "Precision", "Recall", "Empty rate"),
        [[row.get("class_label"), row.get("sample_count"), row.get("mean_dice"), row.get("mean_iou"), row.get("precision"), row.get("recall"), row.get("empty_prediction_rate")] for row in class_rows],
    )
    integrity = html.escape(json.dumps(_json_safe(summary.get("evaluation_integrity_checks", {})), ensure_ascii=False, indent=2), quote=False)
    limitations = " ".join(str(item) for item in summary.get("known_limitations", []))
    payload = html.escape(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), quote=False)
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroScope-AI · Phase 12 Final Segmentation Test Evaluation</title>
<style>
:root {{ --navy:#071b35; --teal:#0f766e; --blue:#2563eb; --violet:#7c3aed; --bg:#f5f8fc; --panel:#fff; --line:#d9e3ed; --muted:#64748b; --amber:#ea580c; }}
* {{ box-sizing:border-box; }} body {{ margin:0; overflow-x:hidden; color:#17263d; background:var(--bg); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }}
header {{ padding:34px max(24px,calc((100vw - 1500px)/2)); color:#fff; background:linear-gradient(120deg,#071b35,#123a5e 60%,#0f766e); border-bottom:4px solid #30b4ac; }} h1 {{ margin:0; font-size:31px; }} header p {{ max-width:1150px; color:#dce9f3; }} main {{ max-width:1500px; margin:auto; padding:26px; }} section {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; box-shadow:0 4px 18px rgba(8,35,63,.06); padding:18px; margin:20px 0; min-width:0; max-width:100%; }} h2 {{ color:var(--navy); margin:0 0 9px; }} h3 {{ color:#23405e; margin:8px 0; font-size:16px; }} .notice {{ border-left:5px solid var(--amber); color:#6f4208; }} .metric-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; }} .metric {{ border:1px solid var(--line); border-radius:12px; padding:14px; }} .metric strong {{ display:block; color:var(--navy); font-size:24px; overflow-wrap:anywhere; }} .metric span {{ color:var(--muted); font-size:12px; }} .figure-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; align-items:start; min-width:0; max-width:100%; }} .figure-card, .gallery-card {{ min-width:0; max-width:100%; overflow:hidden; border:1px solid var(--line); border-radius:12px; padding:10px; background:#fff; }} .figure-card img, .gallery-card img {{ display:block; width:100%; max-width:100%; height:auto; object-fit:contain; border-radius:8px; margin:6px 0; }} table {{ width:100%; border-collapse:collapse; font-size:13px; table-layout:fixed; min-width:0; max-width:100%; }} th,td {{ border:1px solid var(--line); padding:7px 8px; text-align:left; vertical-align:top; overflow-wrap:anywhere; word-break:break-word; }} th {{ background:#eef4f9; color:var(--navy); }} pre {{ max-height:520px; overflow:auto; background:#f8fafc; border:1px solid var(--line); border-radius:10px; padding:13px; font-size:12px; white-space:pre-wrap; overflow-wrap:anywhere; }} .gallery-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }} .pass {{ color:#0f766e; font-weight:700; }} @media (max-width:900px) {{ .figure-grid,.gallery-grid {{ grid-template-columns:minmax(0,1fr); }} main {{ padding:18px; }} }} @media (max-width:480px) {{ main {{ padding:12px; }} section {{ padding:13px; }} }}
</style></head><body>
<header><h1>NeuroScope-AI · Phase 12 Final Segmentation Test Evaluation</h1><p>Locked S06 pretrained ResNet34 U-Net, BCE + Dice loss, class-balanced training, 256×256 metric resolution, and the Phase 11.9 threshold. Test results were not used for model or threshold optimization.</p></header>
<main>
<section class="notice"><strong>Generalization boundary.</strong> Validation and Test are reported as separate split summaries. Patient identifiers are unavailable, so the confidence intervals use image-level bootstrap and do not establish patient-level generalization.</section>
<section><h2>Locked evaluation</h2><div class="metric-grid"><article class="metric"><strong>{html.escape(str(summary.get("selected_model_id", SELECTED_MODEL_ID)))}</strong><span>Selected model</span></article><article class="metric"><strong>{html.escape(str(summary.get("selected_threshold", LOCKED_THRESHOLD)))}</strong><span>Locked threshold</span></article><article class="metric"><strong>{html.escape(str(summary.get("test_sample_count", "n/a")))}</strong><span>Test samples</span></article><article class="metric"><strong class="pass">{html.escape(str(summary.get("integrity_checks_pass")))}</strong><span>Integrity checks passed</span></article></div><p><code>retraining_performed = false</code>, <code>threshold_optimization_performed = false</code>, and <code>test_based_model_selection_performed = false</code>.</p></section>
<section><h2>Overall Test Performance</h2><div class="metric-grid">{metrics_html}</div></section>
<section><h2>Class-wise Metrics</h2>{class_table}</section>
<section><h2>Performance Figures</h2><div class="figure-grid">{figure_cards}</div><p>PNG figures are embedded as Base64 data URIs. SVG sidecars remain in <code>figures/</code> for publication and inspection.</p></section>
<section><h2>MRI Visual Galleries</h2><div class="gallery-grid">{''.join(gallery_cards)}</div><p>Gallery selection rules and empty galleries are recorded in <code>galleries/gallery_manifest.csv</code>. Gallery panels reuse the single-pass prediction artifacts.</p></section>
<section><h2>Integrity and Reproducibility</h2><pre>{integrity}</pre></section>
<section><h2>Known Limitations</h2><p>{html.escape(limitations)}</p></section>
<section><h2>Stored Summary</h2><pre>{payload}</pre></section>
</main></body></html>'''


def _bundle_non_report_inventory(bundle_root: Path) -> Mapping[str, JsonDict]:
    inventory: dict[str, JsonDict] = {}
    for path in sorted(bundle_root.rglob("*")):
        if not path.is_file() or path.name == "final_test_report.html" or path.is_symlink():
            continue
        inventory[path.relative_to(bundle_root).as_posix()] = _fingerprint(path, f"Final Test bundle file {path}")
    return dict(sorted(inventory.items()))


def regenerate_report(output_dir: Path) -> Path:
    """Regenerate only HTML from a completed bundle, without inference."""
    output = _safe_output_path(output_dir, existing=True)
    summary = _read_json(output / "final_test_summary.json", "existing final_test_summary.json")
    config = _read_json(output / "final_test_config.json", "existing final_test_config.json")
    integrity = _read_json(output / "evaluation_integrity_checks.json", "existing Final Test integrity checks")
    if summary.get("report_version") != REPORT_VERSION or config.get("report_version") != REPORT_VERSION:
        raise FinalTestEvaluationError("Existing output is not a Phase 12 final Test bundle.")
    if summary.get("status") != "completed_test_evaluation" or integrity.get("overall_pass") is not True:
        raise FinalTestEvaluationError("Existing Phase 12 output is not a completed bundle with passing integrity.")
    before = _bundle_non_report_inventory(output)
    report_path = output / "final_test_report.html"
    _write_text(report_path, render_report(summary, output))
    after = _bundle_non_report_inventory(output)
    if before != after:
        raise FinalTestEvaluationError("Report-only regeneration changed a non-report artifact.")
    return report_path


# ---------------------------------------------------------------------------
# Evaluation orchestration
# ---------------------------------------------------------------------------


def _source_paths_for_run(lock: FinalModelLock, manifest: ManifestContext) -> list[Path]:
    paths = [lock.config_path, lock.selection_directory / "final_selection_summary.json", lock.selection_directory / "evaluation_integrity_checks.json", lock.checkpoint_path]
    paths.extend(manifest.directory / name for name in (
        segmentation_eda.ACTIVE_MANIFEST_FILENAME,
        segmentation_eda.FINAL_MANIFEST_FILENAME,
        segmentation_eda.EXCLUSIONS_FILENAME,
        segmentation_eda.MANIFEST_SUMMARY_FILENAME,
    ))
    input_artifacts = lock.summary.get("input_artifacts", {})
    training_directories = input_artifacts.get("training_directories", {}) if isinstance(input_artifacts, Mapping) else {}
    training_directory = training_directories.get(SELECTED_MODEL_ID) if isinstance(training_directories, Mapping) else None
    if training_directory:
        directory = Path(str(training_directory))
        for name in ("training_config.json", "training_summary.json"):
            candidate = directory / name
            if candidate.exists() and not candidate.is_symlink():
                paths.append(candidate)
    unique: dict[str, Path] = {}
    for path in paths:
        resolved = _resolve_path(path, "Phase 12 source artifact", directory=False)
        unique[_relative(resolved)] = resolved
    return [unique[key] for key in sorted(unique)]


def _source_inventory(paths: Sequence[Path]) -> Mapping[str, JsonDict]:
    return {key: _fingerprint(path, f"Phase 12 source artifact {key}") for path in sorted(paths, key=lambda item: _relative(item)) for key in (_relative(path),)}


def _pair_inventory_equal(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    return _same_json(before, after)


def build_integrity_checks(
    *,
    output_absent_before_run: bool,
    lock: FinalModelLock,
    manifest: ManifestContext,
    runtime: Mapping[str, Any],
    pair_inventory_before: Mapping[str, Any],
    pair_inventory_after: Mapping[str, Any],
    source_inventory_before: Mapping[str, Any],
    source_inventory_after: Mapping[str, Any],
    cases: Sequence[TestCase],
    expected_ids: Sequence[str],
    preprocessing_consistent: bool,
    metric_resolution_consistent: bool,
) -> JsonDict:
    observed_ids = [case.sample.sample_id for case in cases]
    duplicate_prediction = len(observed_ids) != len(set(observed_ids))
    missing_prediction = set(expected_ids) != set(observed_ids)
    alignment = (
        tuple(observed_ids) == tuple(expected_ids)
        and all(case.sample.class_label in CLASS_NAMES and case.size_bin in SIZE_BINS for case in cases)
    )
    source_unchanged = _same_json(source_inventory_before, source_inventory_after)
    pairs_unchanged = _pair_inventory_equal(pair_inventory_before, pair_inventory_after)
    checks: JsonDict = {
        "schema_version": "1.0",
        "phase": PHASE,
        "output_directory_absent_before_run": output_absent_before_run,
        "selected_model_id": lock.config.get("selected_model_id"),
        "selected_threshold": lock.config.get("selected_threshold"),
        "phase119_integrity_check_passed": lock.integrity.get("overall_pass") is True and lock.phase119_source_inventory_verified,
        "checkpoint_fingerprint_verified_before_inference": True,
        "manifest_fingerprint_verified_before_inference": _same_json(manifest.fingerprints, lock.config.get("manifest_fingerprint")),
        "test_sample_count": len(expected_ids),
        "test_sample_ids": list(expected_ids),
        "test_sample_ids_sha256": _path_hash(tuple(expected_ids)),
        "test_sample_ids_unique": len(set(expected_ids)) == len(expected_ids),
        "duplicate_prediction": duplicate_prediction,
        "missing_prediction": missing_prediction,
        "prediction_ground_truth_alignment": alignment,
        "preprocessing_consistency": preprocessing_consistent,
        "metric_resolution_consistency": metric_resolution_consistent,
        "source_artifacts_modified": not source_unchanged or not pairs_unchanged,
        "source_artifacts_unchanged": source_unchanged and pairs_unchanged,
        "source_inventory": {"before": dict(source_inventory_before), "after": dict(source_inventory_after), "unchanged": source_unchanged},
        "test_pair_inventory": {"before": dict(pair_inventory_before), "after": dict(pair_inventory_after), "unchanged": pairs_unchanged},
        "inference": dict(runtime),
        "augmentation_disabled": runtime.get("augmentation_disabled") is True,
        "single_sequential_inference_pass": runtime.get("single_sequential_inference_pass") is True,
        "predictions_reused_for_analysis_and_visualization": True,
        "retraining_performed": False,
        "threshold_optimization_performed": False,
        "test_based_model_selection_performed": False,
        "validation_test_patient_independence_verified": False,
        "warnings": [
            "Validation and Test are compared descriptively; independent patient groups were not verified.",
            "Bootstrap confidence intervals resample images because patient identifiers are unavailable.",
            "HD95 and ASSD are recorded in pixels because physical spacing metadata is unavailable.",
        ],
    }
    checks["overall_pass"] = bool(
        output_absent_before_run
        and checks["selected_model_id"] == SELECTED_MODEL_ID
        and abs(float(checks["selected_threshold"]) - LOCKED_THRESHOLD) <= 1e-12
        and checks["phase119_integrity_check_passed"]
        and checks["checkpoint_fingerprint_verified_before_inference"]
        and checks["manifest_fingerprint_verified_before_inference"]
        and checks["test_sample_count"] > 0
        and checks["test_sample_ids_unique"]
        and not duplicate_prediction
        and not missing_prediction
        and alignment
        and preprocessing_consistent
        and metric_resolution_consistent
        and checks["source_artifacts_unchanged"]
        and checks["retraining_performed"] is False
        and checks["threshold_optimization_performed"] is False
        and checks["test_based_model_selection_performed"] is False
    )
    return checks


def _cli_payload(args: argparse.Namespace) -> JsonDict:
    return {key: _json_safe(value) for key, value in vars(args).items()}


def build_final_test_config(
    args: argparse.Namespace,
    lock: FinalModelLock,
    manifest: ManifestContext,
    runtime: Mapping[str, Any],
    prediction_metadata: Mapping[str, Any],
    bootstrap_rows: Sequence[Mapping[str, Any]],
    galleries: Sequence[Mapping[str, Any]],
) -> JsonDict:
    return {
        "schema_version": "1.0",
        "phase": PHASE,
        "report_version": REPORT_VERSION,
        "created_at_utc": utc_now(),
        "cli": _cli_payload(args),
        "final_model_config_source": _relative(lock.config_path),
        "selected_model_id": SELECTED_MODEL_ID,
        "selected_threshold": LOCKED_THRESHOLD,
        "checkpoint_fingerprint": dict(lock.checkpoint_fingerprint),
        "manifest_directory": _relative(manifest.directory),
        "manifest_fingerprints": dict(manifest.fingerprints),
        "manifest_split_counts": dict(manifest.split_counts),
        "test_sample_count": len(manifest.test_ids),
        "test_sample_ids": list(manifest.test_ids),
        "test_sample_ids_sha256": _path_hash(manifest.test_ids),
        "train_derived_size_bin_definition": dict(manifest.size_bin_definition),
        "evaluation_protocol": {
            "model_architecture": "pretrained_resnet34_unet",
            "sampling": "Phase 11.9 locked S06 class-balanced Train sampling; no Test sampling",
            "loss": "BCE + Dice loss from the locked checkpoint; no retraining",
            "model_eval": True,
            "torch_inference_mode": True,
            "cuda_fp16_autocast": True,
            "augmentation": False,
            "image_preprocessing": "grayscale, EXIF transpose, [0,1] tensor, bilinear antialias resize to 256x256",
            "mask_preprocessing": "EXIF transpose, nearest-neighbor resize to 256x256, mask > 0",
            "metric_output_resolution": [COMMON_RESOLUTION, COMMON_RESOLUTION],
            "probability_processing": "logits -> float32 sigmoid foreground probability map",
            "threshold_source": "final_model_config.selected_threshold; fixed at 0.50",
            "one_sequential_inference_pass": True,
        },
        "empty_mask_policy": {
            "dice_iou_both_empty": 1.0,
            "dice_iou_one_sided_empty": 0.0,
            "precision_empty_prediction": "1 only when ground truth is empty, otherwise 0",
            "recall_empty_ground_truth": "1 only when prediction is empty, otherwise 0",
            "specificity_no_negative_truth": "1 when false positives are zero, otherwise 0",
            "boundary_f1_both_boundaries_empty": 1.0,
            "boundary_f1_one_boundary_empty": 0.0,
            "hd95_assd_undefined": "null; never imputed as zero",
        },
        "boundary_protocol": {
            "distance_unit": "pixel",
            "physical_spacing_available": False,
            "hd95_definition": "maximum of the two directed 95th-percentile boundary distances",
            "assd_definition": "mean of both directed boundary distances",
            "boundary_f1_tolerance_pixels": BOUNDARY_TOLERANCE_PIXELS,
            "failure_rule": "boundary_f1 < 0.50 or HD95 > 10 px or ASSD > 3 px; undefined distance is not imputed",
        },
        "bootstrap": {
            "repetitions": BOOTSTRAP_REPETITIONS,
            "seed": BOOTSTRAP_SEED,
            "confidence_level": CONFIDENCE_LEVEL,
            "unit": "Test image",
            "scopes": ["overall Dice", "overall IoU", "class-wise Dice", "size-wise Dice"],
            "patient_identifier_available": False,
        },
        "prediction_storage": dict(prediction_metadata),
        "runtime": dict(runtime),
        "gallery_selection": [dict(entry) for entry in galleries],
        "retraining_performed": False,
        "threshold_optimization_performed": False,
        "test_based_model_selection_performed": False,
        "test_results_used_for_optimization": False,
        "source_artifacts_modified": False,
        "bootstrap_rows": len(bootstrap_rows),
    }


def run_evaluation(args: argparse.Namespace) -> Path:
    output = _safe_output_path(args.output_dir, existing=False)
    output_absent_before_run = not output.exists()
    if args.batch_size < 1 or args.num_workers < 0:
        raise FinalTestEvaluationError("--batch-size must be positive and --num-workers nonnegative.")
    if args.bootstrap_repetitions != BOOTSTRAP_REPETITIONS:
        raise FinalTestEvaluationError("Phase 12 requires exactly 2,000 bootstrap repetitions.")
    if args.bootstrap_seed != BOOTSTRAP_SEED:
        raise FinalTestEvaluationError(f"Phase 12 requires the fixed bootstrap seed {BOOTSTRAP_SEED}.")
    lock = load_final_selection_lock(args.final_model_config)
    config_manifest = _mapping(lock.config.get("manifest_fingerprint"), "final_model_config.manifest_fingerprint")
    expected_counts = None
    summary_manifest = lock.summary.get("manifest")
    if isinstance(summary_manifest, Mapping):
        expected_counts = summary_manifest.get("split_counts")
    manifest = load_manifest_context(args.manifest_dir, expected_fingerprints=config_manifest, expected_split_counts=expected_counts)
    pairs_root, pair_inventory_before = resolve_test_pair_inventory(manifest, args.pairs_dir)
    source_paths = _source_paths_for_run(lock, manifest)
    source_inventory_before = _source_inventory(source_paths)
    verify_checkpoint_fingerprint(lock.checkpoint_path, lock.config["checkpoint_fingerprint"])
    expected_ids = manifest.test_ids
    samples_by_id = {sample.sample_id: sample for sample in manifest.samples_by_split["Test"]}
    preprocessing_consistent = True
    metric_resolution_consistent = True
    device = torch.device("cuda") if torch.cuda.is_available() else None
    if device is None:
        raise FinalTestEvaluationError("CUDA is required for the real Phase 12 Test inference. Run synthetic tests locally instead.")
    dataset = FinalTestSegmentationDataset(manifest.samples_by_split["Test"], pairs_root)
    model = load_s06_checkpoint(lock, manifest, device)
    try:
        raw_predictions, runtime = run_test_inference(
            model, dataset, samples_by_id, device, batch_size=args.batch_size, num_workers=args.num_workers, seed=args.inference_seed
        )
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cases = evaluate_raw_predictions(raw_predictions, manifest, enforce_locked_threshold(lock.config.get("selected_threshold")))
    overall, class_rows, size_rows, failure_rates = aggregate_test_cases(cases, runtime)
    bootstrap_rows = build_bootstrap_rows(cases, repetitions=BOOTSTRAP_REPETITIONS, seed=args.bootstrap_seed)
    comparison_rows = build_validation_test_comparison(lock, overall, class_rows)
    failures = failure_case_rows(cases)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".final_test_evaluation_v1_", dir=output.parent))
    try:
        figures_dir = staging / "figures"
        galleries_dir = staging / "galleries"
        predictions_dir = staging / "predictions"
        prediction_metadata = write_prediction_artifact(cases, predictions_dir)
        figure_paths = make_figures(overall, class_rows, size_rows, cases, bootstrap_rows, comparison_rows, failure_rates, runtime, figures_dir)
        gallery_entries, gallery_manifest_rows = build_galleries(cases, galleries_dir)
        pair_inventory_after = resolve_test_pair_inventory(manifest, pairs_root)[1]
        source_inventory_after = _source_inventory(source_paths)
        integrity = build_integrity_checks(
            output_absent_before_run=output_absent_before_run and not output.exists(),
            lock=lock,
            manifest=manifest,
            runtime=runtime,
            pair_inventory_before=pair_inventory_before,
            pair_inventory_after=pair_inventory_after,
            source_inventory_before=source_inventory_before,
            source_inventory_after=source_inventory_after,
            cases=cases,
            expected_ids=expected_ids,
            preprocessing_consistent=preprocessing_consistent,
            metric_resolution_consistent=metric_resolution_consistent,
        )
        if not integrity["overall_pass"]:
            raise FinalTestEvaluationError("Phase 12 integrity checks failed; no completed bundle was published.", details=integrity)
        final_config = build_final_test_config(args, lock, manifest, runtime, prediction_metadata, bootstrap_rows, gallery_entries)
        summary: JsonDict = {
            "schema_version": "1.0",
            "phase": PHASE,
            "report_version": REPORT_VERSION,
            "status": "completed_test_evaluation",
            "generated_at_utc": utc_now(),
            "selected_model_id": SELECTED_MODEL_ID,
            "selected_threshold": LOCKED_THRESHOLD,
            "test_evaluation_performed": True,
            "test_sample_count": len(cases),
            "test_sample_ids": list(expected_ids),
            "test_sample_ids_sha256": _path_hash(expected_ids),
            "overall_metrics": overall,
            "classwise_metrics": class_rows,
            "sizewise_metrics": size_rows,
            "failure_rates": failure_rates,
            "bootstrap_confidence_intervals": bootstrap_rows,
            "validation_test_comparison": comparison_rows,
            "runtime": dict(runtime),
            "evaluation_integrity_checks": integrity,
            "integrity_checks_pass": bool(integrity["overall_pass"]),
            "figures": list(figure_paths),
            "galleries": gallery_entries,
            "gallery_manifest_rows": gallery_manifest_rows,
            "artifacts": [
                "final_test_config.json", "final_test_summary.json", "overall_metrics.csv", "classwise_metrics.csv", "sizewise_metrics.csv",
                "per_image_metrics.csv", "boundary_metrics.csv", "bootstrap_confidence_intervals.csv", "validation_test_comparison.csv",
                "failure_cases.csv", "evaluation_integrity_checks.json", "final_test_report.html", "figures/", "galleries/", "predictions/",
            ],
            "known_limitations": [
                "Validation and Test split membership is reported from the approved manifest; independent patient groups were not verified.",
                "Patient identifiers are unavailable, so all confidence intervals resample images rather than patients.",
                "HD95 and ASSD are pixel distances because physical spacing metadata is unavailable.",
                "Undefined distance metrics for empty boundaries remain null and are not replaced with zero.",
                "The locked threshold and S06 checkpoint were selected before Test evaluation and were not changed here.",
                "Gallery images show the preprocessed 256x256 grayscale MRI used by the official metric protocol.",
            ],
        }
        _write_json(staging / "final_test_config.json", final_config)
        _write_json(staging / "final_test_summary.json", summary)
        _write_csv(staging / "overall_metrics.csv", OVERALL_FIELDS, [overall])
        _write_csv(staging / "classwise_metrics.csv", ("class_label", *GROUP_FIELDS), class_rows)
        _write_csv(staging / "sizewise_metrics.csv", ("size_bin", *GROUP_FIELDS), size_rows)
        _write_csv(staging / "per_image_metrics.csv", PER_IMAGE_FIELDS, per_image_rows(cases))
        _write_csv(staging / "boundary_metrics.csv", BOUNDARY_FIELDS, boundary_rows(cases))
        _write_csv(staging / "bootstrap_confidence_intervals.csv", BOOTSTRAP_FIELDS, bootstrap_rows)
        _write_csv(staging / "validation_test_comparison.csv", COMPARISON_FIELDS, comparison_rows)
        _write_csv(staging / "failure_cases.csv", FAILURE_FIELDS, failures)
        _write_json(staging / "evaluation_integrity_checks.json", integrity)
        _write_text(staging / "final_test_report.html", render_report(summary, staging))
        expected_top_level = {
            "final_test_config.json", "final_test_summary.json", "overall_metrics.csv", "classwise_metrics.csv", "sizewise_metrics.csv",
            "per_image_metrics.csv", "boundary_metrics.csv", "bootstrap_confidence_intervals.csv", "validation_test_comparison.csv",
            "failure_cases.csv", "evaluation_integrity_checks.json", "final_test_report.html", "figures", "galleries", "predictions",
        }
        actual_top_level = {item.name for item in staging.iterdir()}
        if actual_top_level != expected_top_level:
            raise FinalTestEvaluationError(f"Unexpected Phase 12 output set: expected={sorted(expected_top_level)}, found={sorted(actual_top_level)}")
        if output.exists():
            raise FinalTestEvaluationError(f"Final Test output appeared during execution; refusing to overwrite: {output}")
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
    parser = argparse.ArgumentParser(description="Run the locked Phase 12 S06 segmentation Test evaluation without retraining or threshold optimization.")
    parser.add_argument("--final-model-config", type=Path, default=DEFAULT_FINAL_MODEL_CONFIG)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--pairs-dir", type=Path, default=DEFAULT_PAIRS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--inference-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--bootstrap-repetitions", type=int, default=BOOTSTRAP_REPETITIONS)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--report-only", action="store_true", help="Regenerate only final_test_report.html from an existing completed bundle; never run inference.")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative.")
    if args.inference_seed < 0 or args.bootstrap_seed < 0:
        parser.error("Seeds must be nonnegative.")
    if args.bootstrap_seed != BOOTSTRAP_SEED:
        parser.error(f"--bootstrap-seed must be the fixed Phase 12 seed {BOOTSTRAP_SEED}.")
    if args.bootstrap_repetitions != BOOTSTRAP_REPETITIONS:
        parser.error("--bootstrap-repetitions must be exactly 2000.")
    return args


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        if args.report_only:
            report = regenerate_report(args.output_dir)
            LOGGER.info("Phase 12 HTML report regenerated without inference: %s", report)
            return 0
        output = run_evaluation(args)
    except (FinalTestEvaluationError, OSError, ValueError, RuntimeError, csv.Error, json.JSONDecodeError) as exception:
        if isinstance(exception, FinalTestEvaluationError) and exception.details:
            LOGGER.error("Phase 12 details: %s", json.dumps(_json_safe(exception.details), ensure_ascii=False, indent=2))
        LOGGER.error("Phase 12 Final Test Evaluation did not complete: %s", exception)
        return 2
    LOGGER.info("Phase 12 Final Test Evaluation created: %s", output)
    LOGGER.info("S06 and threshold 0.50 were consumed from Phase 11.9 without retraining or Test-based optimization.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
