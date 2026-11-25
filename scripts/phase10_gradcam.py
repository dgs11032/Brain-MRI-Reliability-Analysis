#!/usr/bin/env python3
"""Verified, Validation-only Grad-CAM infrastructure for NeuroScope-AI Phase 10B.

This module deliberately keeps Phase 10B separate from completed training,
Phase 08, and Phase 09B scripts.  It validates immutable approved Validation
inputs and existing best-checkpoint evidence before producing a small pilot.
It never reads Test prediction artifacts and never resolves or decodes a raw
image unless its frozen approved assignment bucket is Validation.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import os
import shutil
import stat
import tempfile
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import Tensor, nn
from torch.nn import functional as functional
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

import build_multi_model_intelligence as phase09b
import final_strategy_b_dataset as final_dataset
import generate_baseline_intelligence as phase08
import train_classification_advanced as advanced
import train_classification_baseline as baseline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
EXPLAINABILITY_DIR = REPORTS_DIR / "explainability"
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "classification"
DEFAULT_APPROVAL_DIR = (
    REPORTS_DIR
    / "split_v2"
    / "approvals"
    / "final_dataset_candidate_v1_approval_20261124"
)
DEFAULT_PILOT_OUTPUT_DIR = EXPLAINABILITY_DIR / "phase10b_gradcam_pilot_v1"
DEFAULT_PREFLIGHT_OUTPUT_DIR = EXPLAINABILITY_DIR / "phase10b_gradcam_preflight_v1"

PHASE_VERSION = "neuroscope-phase10b-verified-gradcam-pilot-v1"
SCHEMA_VERSION = "1.0"
PILOT_CASE_COUNT = 16
EXPECTED_VALIDATION_COUNT = 411
PARITY_ABSOLUTE_TOLERANCE = 1e-5
PARITY_RELATIVE_DENOMINATOR = 1e-12
CAM_EPSILON = 1e-12
DISPLAY_SIZE = (224, 224)
DEFAULT_MAX_IMAGE_PIXELS = 50_000_000
INCOMPLETE_MARKER = ".incomplete_phase10b_gradcam_bundle"

# These are planning values supplied by the Phase 10B approval.  They are not
# generated or asserted as new research results by this module.
FULL_SCALE_PLANNING_EXPECTATIONS = {
    "predicted_class_maps": 2055,
    "additional_ground_truth_class_maps": 96,
    "unique_physical_cam_computations": 2151,
    "logical_explanation_records": 6165,
    "incorrect_predictions_by_experiment": {"E00": 24, "E01": 16, "E02": 21, "E03": 18, "E04": 17},
}

PREPROCESSING_SPEC = {
    "image_loader": "PIL.Image.open",
    "image_mode": "RGB",
    "exif_transpose_applied_to_model_input": False,
    "resize": {
        "height": 224,
        "width": 224,
        "interpolation": "bilinear",
        "aspect_ratio_preserved": False,
    },
    "to_tensor": True,
    "normalization": {
        "mean": list(baseline.IMAGENET_MEAN),
        "std": list(baseline.IMAGENET_STD),
    },
    "augmentation": "none",
}

PARITY_FIELDS = (
    "experiment_id",
    "canonical_source_path",
    "case_id",
    "true_class_name",
    "true_class_index",
    "stored_predicted_class_name",
    "stored_predicted_class_index",
    "reproduced_predicted_class_name",
    "reproduced_predicted_class_index",
    "stored_is_correct",
    "reproduced_is_correct",
    *(f"stored_probability_{index}_{phase08.INDEX_TO_CLASS[index]}" for index in range(4)),
    *(f"reproduced_probability_{index}_{phase08.INDEX_TO_CLASS[index]}" for index in range(4)),
    "max_absolute_probability_difference",
    "max_relative_probability_difference",
    "l1_probability_difference",
    "predicted_class_matches",
    "correctness_matches",
    "within_absolute_tolerance",
    "runtime_precision_mode",
    "batch_size",
    "model_input_tensor_sha256",
    "source_file_sha256",
    "decoded_pixel_sha256",
    "status",
)

SELECTED_CASE_FIELDS = (
    "case_id",
    "canonical_source_path",
    "true_class_name",
    "true_class_index",
    "selection_order",
    "selection_reasons",
    "cohort_membership",
    "model_count_incorrect",
    "models_disagree",
    "common_failure",
    "shared_tumor_false_negative",
)

PHYSICAL_INDEX_FIELDS = (
    "physical_id",
    "case_id",
    "canonical_source_path",
    "experiment_id",
    "architecture",
    "target_class_index",
    "target_class_name",
    "logical_modes",
    "artifact_directory",
    "artifact_metadata_path",
    "native_cam_path",
    "normalized_cam_path",
    "heatmap_preview_path",
    "overlay_preview_path",
    "native_cam_sha256",
    "normalized_cam_sha256",
    "heatmap_preview_sha256",
    "overlay_preview_sha256",
    "native_height",
    "native_width",
    "degenerate_map",
    "spatial_comparable",
    "normalization_method",
    "bytes_total",
)

LOGICAL_INDEX_FIELDS = (
    "logical_id",
    "case_id",
    "canonical_source_path",
    "experiment_id",
    "architecture",
    "target_mode",
    "target_class_index",
    "target_class_name",
    "target_class_source",
    "retrospective_research_analysis_only",
    "physical_id",
)


class Phase10BError(RuntimeError):
    """Raised when a Phase 10B integrity or scope gate fails."""


class PredictionParityError(Phase10BError):
    """Raised only after detailed parity diagnostics have been retained in memory."""


@dataclass(frozen=True)
class ValidationProjection:
    """Hash-bound Validation-only view of the frozen approved manifest."""

    approval_dir: Path
    approval_record_path: Path
    approved_manifest_path: Path
    approval_record: Mapping[str, Any]
    approval_metadata: Mapping[str, Any]
    final_assignment_fingerprint: str
    validation_samples: Mapping[str, phase08.ApprovedValidationSample]
    bucket_counts: Mapping[str, int]

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Expose Phase 08/09B-compatible approval metadata without path resolution."""
        return self.approval_metadata


@dataclass(frozen=True)
class TargetLayerResolution:
    """One architecture-aware target layer resolved from a reconstructed model."""

    architecture: str
    resolved_target_layer_path: str
    module_class: str
    expected_channels: int
    expected_native_height: int
    expected_native_width: int


@dataclass(frozen=True)
class ExperimentRun:
    """Immutable existing evidence for one registry-selected experiment."""

    spec: phase09b.ExperimentSpec
    training_dir: Path
    config: Mapping[str, Any]
    summary: Mapping[str, Any]
    history: tuple[Mapping[str, Any], ...]
    records: tuple[Mapping[str, Any], ...]
    input_fingerprints: Mapping[str, Any]
    checkpoint_path: Path
    checkpoint_fingerprint: Mapping[str, Any]


@dataclass(frozen=True)
class LoadedValidationInput:
    """One approved Validation image in the exact model-input representation."""

    canonical_source_path: str
    case_id: str
    tensor: Tensor
    display_rgb: np.ndarray
    source_file_sha256: str
    decoded_pixel_sha256: str
    model_input_tensor_sha256: str


@dataclass(frozen=True)
class CamResult:
    """One physical Grad-CAM result before it is written as artifacts."""

    target_class_index: int
    target_class_name: str
    logits_probabilities_fp32: tuple[float, ...]
    predicted_class_index_fp32: int
    activation_shape: tuple[int, ...]
    gradient_shape: tuple[int, ...]
    native_cam: np.ndarray
    normalized_cam_224: np.ndarray
    activation_statistics: Mapping[str, float]
    gradient_statistics: Mapping[str, float]
    cam_statistics: Mapping[str, float]
    native_resolution: tuple[int, int]
    degenerate_map: bool
    degenerate_reason: str | None
    spatial_comparable: bool
    normalization_method: str


@dataclass(frozen=True)
class ParityReport:
    """Complete stored-prediction reproduction evidence for one experiment."""

    experiment_id: str
    records: tuple[Mapping[str, Any], ...]
    elapsed_seconds: float
    runtime_precision_mode: str
    batch_size: int
    accepted: bool
    mismatch_count: int


@dataclass(frozen=True)
class PilotSelection:
    """Deterministic selected-case evidence and absent cohort disclosure."""

    selected_rows: tuple[Mapping[str, Any], ...]
    available_cohorts: Mapping[str, int]
    empty_cohorts: tuple[str, ...]


@dataclass(frozen=True)
class PhysicalExplanationPlan:
    """One deduplicated case/model/target-class Grad-CAM computation."""

    physical_id: str
    case_id: str
    canonical_source_path: str
    experiment_id: str
    architecture: str
    target_class_index: int
    target_class_name: str
    logical_modes: tuple[str, ...]


@dataclass(frozen=True)
class LogicalExplanationPlan:
    """One logical target policy pointing to a physical CAM asset."""

    logical_id: str
    physical_id: str
    case_id: str
    canonical_source_path: str
    experiment_id: str
    architecture: str
    target_mode: str
    target_class_index: int
    target_class_name: str
    target_class_source: str
    retrospective_research_analysis_only: bool


def utc_now() -> str:
    """Return an explicit UTC timestamp for Phase 10B provenance."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def project_relative(path: Path) -> str:
    """Render project-contained paths without leaking a workstation home path."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize deterministic JSON used only for fingerprints and provenance."""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(content: bytes) -> str:
    """Return one lowercase SHA-256 digest."""
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    """Hash one regular local file incrementally without changing it."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def require_regular_file(path: Path, label: str) -> Path:
    """Require one non-symlink regular file before it becomes evidence."""
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise Phase10BError(f"{label} must be a regular non-symlink file: {candidate}")
    return candidate.resolve()


def file_fingerprint(path: Path, label: str) -> dict[str, Any]:
    """Capture immutable metadata for a Phase 10B input or output artifact."""
    checked = require_regular_file(path, label)
    return {
        "path": project_relative(checked),
        "sha256": sha256_file(checked),
        "size_bytes": checked.stat().st_size,
    }


def case_identifier(canonical_source_path: str) -> str:
    """Create a collision-resistant deterministic identifier without using paths as filenames."""
    normalized = phase08.require_text(canonical_source_path, "canonical_source_path")
    return "case_" + sha256_bytes(normalized.encode("utf-8"))


def physical_identifier(case_id: str, experiment_id: str, target_class_index: int) -> str:
    """Create the physical deduplication key for one model-case-target computation."""
    return "cam_" + sha256_bytes(
        f"{case_id}\x00{experiment_id}\x00{target_class_index}".encode("utf-8")
    )


def logical_identifier(case_id: str, experiment_id: str, target_mode: str) -> str:
    """Create one stable logical-policy identifier."""
    return "logical_" + sha256_bytes(
        f"{case_id}\x00{experiment_id}\x00{target_mode}".encode("utf-8")
    )


def preprocessing_fingerprint() -> str:
    """Fingerprint the fixed model-input preprocessing contract."""
    return sha256_bytes(canonical_json_bytes(PREPROCESSING_SPEC))


def runtime_versions() -> dict[str, str]:
    """Return the relevant local numerical runtime versions for provenance."""
    return {
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "cuda_available": str(torch.cuda.is_available()),
    }


def _safe_logical_path(value: str, field: str) -> str:
    """Validate a logical source path without resolving it on disk."""
    normalized = phase08.require_text(value, field)
    if "\\" in normalized:
        raise Phase10BError(f"{field} must use POSIX separators.")
    relative = PurePosixPath(normalized)
    if (
        not relative.parts
        or relative.is_absolute()
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise Phase10BError(f"{field} is not a safe relative path.")
    return relative.as_posix()


def _require_manifest_text(value: Any, field: str, row_number: int) -> str:
    try:
        return phase08.require_text(value, f"approved manifest row {row_number} {field}")
    except phase08.BaselineIntelligenceError as exception:
        raise Phase10BError(str(exception)) from exception


def _require_manifest_sha256(value: Any, field: str, row_number: int) -> str:
    try:
        return phase08.require_sha256(value, f"approved manifest row {row_number} {field}")
    except phase08.BaselineIntelligenceError as exception:
        raise Phase10BError(str(exception)) from exception


def _parse_manifest_bool(value: Any, field: str, row_number: int) -> bool:
    try:
        return phase08.parse_explicit_bool(value, field, row_number)
    except phase08.BaselineIntelligenceError as exception:
        raise Phase10BError(str(exception)) from exception


def load_validation_projection(
    approval_dir: Path,
    *,
    expected_validation_count: int = EXPECTED_VALIDATION_COUNT,
    expected_bucket_counts: Mapping[str, int] | None = None,
) -> ValidationProjection:
    """Load a hash-bound frozen manifest without resolving non-Validation images.

    The full CSV is read only to validate the frozen assignment contract and select
    the approved Validation rows.  This function deliberately does not call the
    Phase 08 full-manifest loader because that helper resolves paths for Test and
    Excluded rows.  No raw source path is resolved here.
    """
    if isinstance(expected_validation_count, bool) or not isinstance(expected_validation_count, int) or expected_validation_count < 1:
        raise Phase10BError("expected_validation_count must be a positive integer.")
    root = Path(approval_dir)
    if root.is_symlink() or not root.is_dir():
        raise Phase10BError(f"Approval directory is missing or unsafe: {root}")
    root = root.resolve()
    approval_record_path = require_regular_file(root / phase08.APPROVAL_RECORD_FILENAME, "approval_record.json")
    manifest_path = require_regular_file(root / phase08.APPROVED_MANIFEST_FILENAME, "approved_final_split_manifest.csv")
    try:
        approval_record = phase08.read_json_object(approval_record_path, "approval_record.json")
        approval_metadata = phase08.validate_approval_record(approval_record, approval_record_path, manifest_path)
        rows = phase08.read_csv_exact(
            manifest_path,
            final_dataset.APPROVED_MANIFEST_FIELDS,
            "approved_final_split_manifest.csv",
        )
    except phase08.BaselineIntelligenceError as exception:
        raise Phase10BError(str(exception)) from exception
    if not rows:
        raise Phase10BError("approved_final_split_manifest.csv must not be empty.")

    samples: dict[str, phase08.ApprovedValidationSample] = {}
    seen_paths: set[str] = set()
    seen_groups: set[str] = set()
    assignment_fingerprints: set[str] = set()
    bucket_counts: Counter[str] = Counter()
    approved_buckets = {"Train", "Validation", "Test", "Excluded"}

    for row_number, row in enumerate(rows, start=2):
        if row.get("approval_version") != final_dataset.APPROVAL_VERSION:
            raise Phase10BError(f"Approved manifest row {row_number} has an invalid approval_version.")
        if row.get("approval_status") != final_dataset.APPROVAL_STATUS:
            raise Phase10BError(f"Approved manifest row {row_number} is not frozen and approved.")
        if row.get("final_candidate_version") != final_dataset.FINAL_CANDIDATE_VERSION:
            raise Phase10BError(f"Approved manifest row {row_number} has an invalid final_candidate_version.")
        if row.get("final_policy_version") != final_dataset.FINAL_POLICY_VERSION:
            raise Phase10BError(f"Approved manifest row {row_number} has an invalid final_policy_version.")
        if row.get("parent_strategy_id") != final_dataset.split_v2.STRATEGY_B:
            raise Phase10BError(f"Approved manifest row {row_number} has an invalid parent_strategy_id.")

        canonical_path = _safe_logical_path(
            _require_manifest_text(row.get("canonical_source_path"), "canonical_source_path", row_number),
            f"approved manifest row {row_number} canonical_source_path",
        )
        class_name = _require_manifest_text(row.get("class_name"), "class_name", row_number)
        if class_name not in phase08.CLASS_TO_INDEX:
            raise Phase10BError(f"Approved manifest row {row_number} has an unknown class name: {class_name}")
        pixel_sha256 = _require_manifest_sha256(row.get("pixel_sha256"), "pixel_sha256", row_number)
        exact_group_id = _require_manifest_text(row.get("exact_group_id"), "exact_group_id", row_number)
        assignment_fingerprint = _require_manifest_sha256(
            row.get("final_assignment_fingerprint"), "final_assignment_fingerprint", row_number
        )
        bucket = _require_manifest_text(row.get("approved_assignment_bucket"), "approved_assignment_bucket", row_number)
        if bucket not in approved_buckets:
            raise Phase10BError(f"Approved manifest row {row_number} has an invalid assignment bucket.")
        include = _parse_manifest_bool(row.get("include_in_approved_manifest"), "include_in_approved_manifest", row_number)
        if include != (bucket in {"Train", "Validation", "Test"}):
            raise Phase10BError(
                f"Approved manifest row {row_number} inclusion does not match assignment bucket."
            )
        if canonical_path in seen_paths:
            raise Phase10BError("Approved manifest repeats a canonical_source_path.")
        if exact_group_id in seen_groups:
            raise Phase10BError("Approved manifest repeats an exact_group_id.")
        seen_paths.add(canonical_path)
        seen_groups.add(exact_group_id)
        assignment_fingerprints.add(assignment_fingerprint)
        bucket_counts[bucket] += 1

        # Crucially, no raw source image is resolved, decoded, hashed, or opened
        # for non-Validation rows.  The path text is audit metadata only.
        if bucket == "Validation":
            samples[canonical_path] = phase08.ApprovedValidationSample(
                canonical_source_path=canonical_path,
                class_name=class_name,
                class_index=phase08.CLASS_TO_INDEX[class_name],
                exact_group_id=exact_group_id,
                pixel_sha256=pixel_sha256,
            )

    if len(assignment_fingerprints) != 1:
        raise Phase10BError("Approved manifest has inconsistent assignment fingerprints.")
    if len(samples) != expected_validation_count:
        raise Phase10BError(
            "Approved manifest does not expose the expected number of Validation samples: "
            f"expected={expected_validation_count}, found={len(samples)}."
        )
    if expected_bucket_counts is not None:
        actual = {bucket: bucket_counts[bucket] for bucket in expected_bucket_counts}
        if actual != dict(expected_bucket_counts):
            raise Phase10BError(
                f"Approved manifest bucket counts differ from the required contract: {actual}."
            )

    return ValidationProjection(
        approval_dir=root,
        approval_record_path=approval_record_path,
        approved_manifest_path=manifest_path,
        approval_record=approval_record,
        approval_metadata=approval_metadata,
        final_assignment_fingerprint=next(iter(assignment_fingerprints)),
        validation_samples=dict(sorted(samples.items())),
        bucket_counts={bucket: bucket_counts[bucket] for bucket in ("Train", "Validation", "Test", "Excluded")},
    )


def resolve_validation_image_path(
    projection: ValidationProjection,
    data_root: Path,
    canonical_source_path: str,
    *,
    row_number: int = 0,
) -> Path:
    """Resolve exactly one approved Validation image and reject every other path."""
    path = _safe_logical_path(canonical_source_path, "canonical_source_path")
    if path not in projection.validation_samples:
        raise Phase10BError(
            "Phase 10B may only resolve approved Validation images; the requested "
            f"path is not in the frozen Validation projection: {path}"
        )
    try:
        return phase08.resolve_raw_image_path(data_root, path, row_number)
    except phase08.BaselineIntelligenceError as exception:
        raise Phase10BError(str(exception)) from exception


def validation_transform() -> transforms.Compose:
    """Reuse the completed training Validation transform without alteration."""
    _, transform = baseline.build_transforms()
    return transform


def _tensor_fingerprint(tensor: Tensor) -> str:
    """Fingerprint the exact contiguous float tensor supplied to a model."""
    value = tensor.detach().cpu().contiguous().to(dtype=torch.float32)
    return sha256_bytes(value.numpy().tobytes())


def _direct_rgb_and_identity(
    image_path: Path,
    expected_pixel_sha256: str,
    *,
    maximum_pixels: int,
) -> tuple[Image.Image, str]:
    """Load RGB for inference without EXIF transposition and verify frozen pixel identity."""
    Image.MAX_IMAGE_PIXELS = maximum_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(image_path) as opened:
                if opened.width * opened.height > maximum_pixels:
                    raise ValueError("image_exceeds_pixel_limit")
                opened.load()
                # The frozen pixel identity follows the existing Phase 08 rule.
                # This is intentionally separate from the direct, non-transposed
                # model-input orientation below.
                identity_image = ImageOps.exif_transpose(opened)
                identity_image.load()
                decoded_hash = phase08.planner.decoded_pixel_sha256(identity_image)
                model_image = opened.convert("RGB").copy()
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Warning,
        Image.DecompressionBombError,
    ) as exception:
        raise Phase10BError(
            f"Approved Validation source image cannot be safely decoded: {image_path} ({exception.__class__.__name__})"
        ) from exception
    if decoded_hash != expected_pixel_sha256:
        raise Phase10BError(
            "Approved Validation source image decoded-pixel hash differs from the frozen manifest: "
            f"{image_path}"
        )
    return model_image, decoded_hash


def _display_resample() -> int:
    """Use PIL bilinear resampling for a display image in the exact input geometry."""
    return getattr(Image, "Resampling", Image).BILINEAR


def load_validation_input(
    projection: ValidationProjection,
    data_root: Path,
    canonical_source_path: str,
    *,
    transform: transforms.Compose | None = None,
    maximum_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    row_number: int = 0,
) -> LoadedValidationInput:
    """Load one allowed Validation image into the original model-input contract."""
    logical_path = _safe_logical_path(canonical_source_path, "canonical_source_path")
    sample = projection.validation_samples.get(logical_path)
    if sample is None:
        raise Phase10BError(f"Image is not an approved Validation case: {logical_path}")
    image_path = resolve_validation_image_path(projection, data_root, logical_path, row_number=row_number)
    model_image, decoded_hash = _direct_rgb_and_identity(
        image_path,
        sample.pixel_sha256,
        maximum_pixels=maximum_pixels,
    )
    transform = transform or validation_transform()
    tensor = transform(model_image)
    if not isinstance(tensor, Tensor) or tuple(tensor.shape) != (3, 224, 224):
        raise Phase10BError("Validation preprocessing did not create the required 3x224x224 tensor.")
    if not torch.isfinite(tensor).all().item():
        raise Phase10BError("Validation preprocessing produced non-finite input values.")
    display = np.asarray(model_image.resize(DISPLAY_SIZE, resample=_display_resample()), dtype=np.uint8)
    if display.shape != (224, 224, 3):
        raise Phase10BError("Model-input display image does not have the required 224x224 RGB geometry.")
    return LoadedValidationInput(
        canonical_source_path=logical_path,
        case_id=case_identifier(logical_path),
        tensor=tensor,
        display_rgb=display,
        source_file_sha256=sha256_file(image_path),
        decoded_pixel_sha256=decoded_hash,
        model_input_tensor_sha256=_tensor_fingerprint(tensor),
    )


def snapshot_validation_sources(
    projection: ValidationProjection,
    data_root: Path,
    *,
    maximum_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> dict[str, Any]:
    """Fingerprint only the frozen Validation images in deterministic path order."""
    digest = hashlib.sha256()
    file_count = 0
    total_size = 0
    for row_number, path in enumerate(sorted(projection.validation_samples), start=1):
        loaded = load_validation_input(
            projection,
            data_root,
            path,
            maximum_pixels=maximum_pixels,
            row_number=row_number,
        )
        source = resolve_validation_image_path(projection, data_root, path, row_number=row_number)
        size = source.stat().st_size
        total_size += size
        file_count += 1
        digest.update(
            (
                f"{path}\t{size}\t{loaded.source_file_sha256}\t{loaded.decoded_pixel_sha256}"
                f"\t{loaded.model_input_tensor_sha256}\n"
            ).encode("utf-8")
        )
    return {
        "scope": "approved_validation_images_only",
        "file_count": file_count,
        "total_size_bytes": total_size,
        "tree_sha256": digest.hexdigest(),
        "decoded_pixel_hashes_verified": True,
        "model_input_tensor_fingerprints_verified": True,
        "preprocessing_fingerprint": preprocessing_fingerprint(),
    }


@dataclass(frozen=True)
class GradCamArchitectureAdapter:
    """Architecture-specific reconstruction and target-layer policy."""

    architecture: str
    expected_channels: int
    expected_native_height: int = 7
    expected_native_width: int = 7

    def build_model(self, device: torch.device) -> nn.Module:
        """Construct the trained architecture without downloading pretrained weights."""
        if self.architecture == "resnet18":
            model = models.resnet18(weights=None)
            if not isinstance(model.fc, nn.Linear):
                raise Phase10BError("Unexpected ResNet18 classifier structure during Phase 10B reconstruction.")
            model.fc = nn.Linear(model.fc.in_features, len(phase08.CLASS_TO_INDEX))
        elif self.architecture == "convnext_tiny":
            model = models.convnext_tiny(weights=None)
            advanced.replace_classifier_tail(model, "classifier")
        elif self.architecture == "efficientnet_b0":
            model = models.efficientnet_b0(weights=None)
            advanced.replace_classifier_tail(model, "classifier")
        else:  # Defensive guard for a future registry change.
            raise Phase10BError(f"No Phase 10B Grad-CAM adapter exists for architecture {self.architecture!r}.")
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        return model.to(device)

    def target_module(self, model: nn.Module) -> nn.Module:
        """Resolve the approved architecture-specific final spatial feature layer."""
        if self.architecture == "resnet18":
            layer4 = getattr(model, "layer4", None)
            if not isinstance(layer4, nn.Sequential) or not layer4:
                raise Phase10BError("Unexpected ResNet18 layer4 structure for approved Grad-CAM target.")
            return layer4[-1]
        features = getattr(model, "features", None)
        if not isinstance(features, nn.Sequential) or not features:
            raise Phase10BError(
                f"Unexpected {self.architecture} features structure for approved Grad-CAM target."
            )
        return features[-1]

    def resolve(self, model: nn.Module) -> TargetLayerResolution:
        """Resolve and describe the target layer without any silent fallback."""
        target = self.target_module(model)
        paths = [name for name, module in model.named_modules() if module is target]
        if len(paths) != 1:
            raise Phase10BError(
                f"Could not resolve one stable target module path for {self.architecture}; found={paths!r}."
            )
        return TargetLayerResolution(
            architecture=self.architecture,
            resolved_target_layer_path=paths[0],
            module_class=f"{target.__class__.__module__}.{target.__class__.__qualname__}",
            expected_channels=self.expected_channels,
            expected_native_height=self.expected_native_height,
            expected_native_width=self.expected_native_width,
        )


ADAPTERS: Mapping[str, GradCamArchitectureAdapter] = {
    "resnet18": GradCamArchitectureAdapter("resnet18", expected_channels=512),
    "convnext_tiny": GradCamArchitectureAdapter("convnext_tiny", expected_channels=768),
    "efficientnet_b0": GradCamArchitectureAdapter("efficientnet_b0", expected_channels=1280),
}


def adapter_for_architecture(architecture: str) -> GradCamArchitectureAdapter:
    """Return the approved adapter and reject unsupported/fallback selection."""
    try:
        return ADAPTERS[architecture]
    except KeyError as exception:
        raise Phase10BError(f"Unsupported Phase 10B architecture: {architecture!r}") from exception


def validate_target_tensor(
    tensor: Tensor,
    resolution: TargetLayerResolution,
    *,
    label: str,
) -> tuple[int, ...]:
    """Require the architecture-specific NCHW target tensor contract."""
    if not isinstance(tensor, Tensor) or tensor.ndim != 4:
        raise Phase10BError(f"{label} must be a four-dimensional NCHW tensor.")
    shape = tuple(int(value) for value in tensor.shape)
    if shape[0] != 1:
        raise Phase10BError(f"{label} must use Grad-CAM batch size 1; found shape={shape}.")
    if shape[1] != resolution.expected_channels:
        raise Phase10BError(
            f"{label} channel count differs from approved {resolution.architecture} target: "
            f"expected={resolution.expected_channels}, found={shape[1]}."
        )
    if shape[2:] != (resolution.expected_native_height, resolution.expected_native_width):
        raise Phase10BError(
            f"{label} native spatial resolution differs from the approved 224x224 contract: "
            f"expected={(resolution.expected_native_height, resolution.expected_native_width)}, found={shape[2:]}."
        )
    if not torch.isfinite(tensor).all().item():
        raise Phase10BError(f"{label} contains non-finite values.")
    return shape


def _parse_finite_number(value: Any, field: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exception:
        raise Phase10BError(f"{field} must be numeric.") from exception
    if not math.isfinite(parsed):
        raise Phase10BError(f"{field} must be finite.")
    return parsed


def _parse_int(value: Any, field: str, *, lower: int = 0) -> int:
    if isinstance(value, bool):
        raise Phase10BError(f"{field} must be an integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exception:
        raise Phase10BError(f"{field} must be an integer.") from exception
    if parsed < lower:
        raise Phase10BError(f"{field} must be at least {lower}.")
    return parsed


def _assert_close(left: Any, right: Any, field: str, *, tolerance: float = 1e-6) -> None:
    left_number = _parse_finite_number(left, field)
    right_number = _parse_finite_number(right, field)
    if not math.isclose(left_number, right_number, rel_tol=0.0, abs_tol=tolerance):
        raise Phase10BError(
            f"{field} differs from immutable training evidence: {left_number} versus {right_number}."
        )


def _checkpoint_payload(path: Path) -> Mapping[str, Any]:
    """Load only the named checkpoint using PyTorch's restricted weights-only mode."""
    checked = require_regular_file(path, "best_model.pt")
    try:
        payload = torch.load(checked, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as exception:
        raise Phase10BError(f"Could not load best_model.pt with weights_only=True: {exception}") from exception
    if not isinstance(payload, Mapping):
        raise Phase10BError("best_model.pt must contain a mapping payload.")
    return payload


def validate_checkpoint_payload(
    run: ExperimentRun,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify one best checkpoint against history, summary, registry, and class mapping."""
    spec = run.spec
    if payload.get("schema_version") != "1.0":
        raise Phase10BError(f"{spec.identifier} best_model.pt has unsupported schema_version.")
    if payload.get("model_name") != spec.architecture:
        raise Phase10BError(
            f"{spec.identifier} best_model.pt model_name is {payload.get('model_name')!r}; "
            f"expected {spec.architecture!r}."
        )
    mapping = payload.get("class_to_index")
    if not isinstance(mapping, Mapping) or dict(mapping) != dict(phase08.CLASS_TO_INDEX):
        raise Phase10BError(f"{spec.identifier} best_model.pt class mapping does not match the approved mapping.")
    if spec.experiment_name is not None:
        if payload.get("experiment_id") != spec.identifier or payload.get("experiment") != spec.experiment_name:
            raise Phase10BError(f"{spec.identifier} best_model.pt experiment identity is inconsistent.")

    checkpoint_epoch = _parse_int(payload.get("epoch"), f"{spec.identifier} checkpoint epoch", lower=1)
    checkpoint_best_epoch = _parse_int(payload.get("best_epoch"), f"{spec.identifier} checkpoint best_epoch", lower=1)
    summary_early = run.summary.get("early_stopping")
    if not isinstance(summary_early, Mapping):
        raise Phase10BError(f"{spec.identifier} training summary is missing early_stopping.")
    summary_best_epoch = _parse_int(summary_early.get("best_epoch"), f"{spec.identifier} summary best_epoch", lower=1)
    if checkpoint_epoch != checkpoint_best_epoch or checkpoint_best_epoch != summary_best_epoch:
        raise Phase10BError(f"{spec.identifier} checkpoint epoch does not identify the selected best epoch.")
    if checkpoint_epoch > len(run.history):
        raise Phase10BError(f"{spec.identifier} checkpoint best epoch is outside history.csv.")

    history_best = max(float(row["validation_macro_f1"]) for row in run.history)
    first_maximum_epoch = next(
        int(row["epoch"]) for row in run.history if float(row["validation_macro_f1"]) == history_best
    )
    if checkpoint_best_epoch != first_maximum_epoch:
        raise Phase10BError(
            f"{spec.identifier} checkpoint best epoch is not the first maximum Validation macro F1 epoch."
        )
    _assert_close(
        payload.get("best_validation_macro_f1"),
        history_best,
        f"{spec.identifier} checkpoint best_validation_macro_f1",
    )
    _assert_close(
        summary_early.get("best_validation_macro_f1"),
        history_best,
        f"{spec.identifier} training_summary best_validation_macro_f1",
    )

    metrics = payload.get("epoch_metrics")
    if not isinstance(metrics, Mapping):
        raise Phase10BError(f"{spec.identifier} checkpoint epoch_metrics must be a mapping.")
    history_row = run.history[checkpoint_epoch - 1]
    for field in baseline.HISTORY_FIELDS:
        if field not in metrics:
            raise Phase10BError(f"{spec.identifier} checkpoint epoch_metrics is missing {field}.")
        if field == "epoch":
            if _parse_int(metrics[field], f"{spec.identifier} checkpoint epoch_metrics epoch", lower=1) != int(history_row[field]):
                raise Phase10BError(f"{spec.identifier} checkpoint epoch_metrics epoch differs from history.csv.")
        else:
            _assert_close(metrics[field], history_row[field], f"{spec.identifier} checkpoint epoch_metrics {field}")

    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise Phase10BError(f"{spec.identifier} best_model.pt is missing a nonempty model_state_dict.")
    return {
        "schema_version": payload["schema_version"],
        "model_name": payload["model_name"],
        "experiment_id": payload.get("experiment_id"),
        "experiment": payload.get("experiment"),
        "checkpoint_epoch": checkpoint_epoch,
        "best_epoch": checkpoint_best_epoch,
        "best_validation_macro_f1": float(payload["best_validation_macro_f1"]),
        "first_maximum_validation_macro_f1_epoch": first_maximum_epoch,
        "class_mapping_verified": True,
        "best_epoch_verified": True,
        "first_maximum_validation_macro_f1_verified": True,
    }


def _run_input_fingerprints(training_dir: Path, projection: ValidationProjection, checkpoint_path: Path) -> dict[str, Any]:
    """Extend Phase 08 immutable snapshots with the actual selected best checkpoint."""
    try:
        fingerprints = dict(phase08.input_fingerprints_from_paths(training_dir, projection.approval_dir))
    except phase08.BaselineIntelligenceError as exception:
        raise Phase10BError(str(exception)) from exception
    fingerprints["best_model_pt"] = file_fingerprint(checkpoint_path, "best_model.pt")
    return fingerprints


def load_experiment_run(
    spec: phase09b.ExperimentSpec,
    training_dir: Path,
    projection: ValidationProjection,
    data_root: Path,
    *,
    expected_validation_count: int = EXPECTED_VALIDATION_COUNT,
) -> ExperimentRun:
    """Load immutable existing run evidence without loading a model checkpoint yet."""
    directory = Path(training_dir)
    if directory.is_symlink() or not directory.is_dir():
        raise Phase10BError(f"{spec.identifier} training directory is missing or unsafe: {directory}")
    directory = directory.resolve()
    checkpoint_path = require_regular_file(directory / "best_model.pt", f"{spec.identifier} best_model.pt")
    fingerprints_before = _run_input_fingerprints(directory, projection, checkpoint_path)
    try:
        history = phase08.load_history(directory / phase08.HISTORY_FILENAME)
        summary = phase08.load_training_summary(directory / phase08.TRAINING_SUMMARY_FILENAME, history)
        config = phase08.read_json_object(directory / phase08.TRAINING_CONFIG_FILENAME, "training_config.json")
        # This is the authoritative Phase 09B registry/provenance gate.  The
        # ValidationProjection intentionally exposes the same approved-manifest
        # identity fields without resolving any Test source image.
        phase09b.validate_experiment_config(spec, config, summary, projection)
        raw_predictions = phase08.read_validation_predictions(directory / phase08.PREDICTIONS_FILENAME)
        records = phase08.validate_prediction_rows(
            raw_predictions,
            projection.validation_samples,
            data_root,
            expected_validation_sample_count=expected_validation_count,
        )
        phase09b._build_model_analysis(records, summary, history, phase09b.DEFAULT_HIGH_CONFIDENCE_THRESHOLD)
    except (phase08.BaselineIntelligenceError, phase09b.MultiModelIntelligenceError) as exception:
        raise Phase10BError(str(exception)) from exception
    if len(records) != expected_validation_count:
        raise Phase10BError(
            f"{spec.identifier} does not contain exactly {expected_validation_count} validated prediction records."
        )
    fingerprints_after = _run_input_fingerprints(directory, projection, checkpoint_path)
    if fingerprints_before != fingerprints_after:
        raise Phase10BError(f"{spec.identifier} immutable inputs changed while loading run evidence.")
    return ExperimentRun(
        spec=spec,
        training_dir=directory,
        config=config,
        summary=summary,
        history=tuple(history),
        records=tuple(records),
        input_fingerprints=fingerprints_before,
        checkpoint_path=checkpoint_path,
        checkpoint_fingerprint=fingerprints_before["best_model_pt"],
    )


def validate_cross_run_alignment(
    runs: Sequence[ExperimentRun],
    projection: ValidationProjection,
    *,
    expected_validation_count: int = EXPECTED_VALIDATION_COUNT,
) -> None:
    """Require canonical-path keyed identical Validation coverage across E00–E04."""
    if len(runs) != len(phase09b.EXPERIMENT_REGISTRY):
        raise Phase10BError("Phase 10B requires exactly the authoritative five-experiment registry.")
    expected_paths = set(projection.validation_samples)
    if len(expected_paths) != expected_validation_count:
        raise Phase10BError("Frozen Validation projection has an unexpected case count.")
    for run in runs:
        by_path = {str(row["canonical_source_path"]): row for row in run.records}
        if len(by_path) != expected_validation_count or set(by_path) != expected_paths:
            raise Phase10BError(f"{run.spec.identifier} does not align to the frozen Validation projection.")
        for path, sample in projection.validation_samples.items():
            row = by_path[path]
            if row["true_class_name"] != sample.class_name or int(row["true_class_index"]) != sample.class_index:
                raise Phase10BError(f"{run.spec.identifier} ground truth differs from frozen Validation evidence: {path}")
    baseline_by_path = {str(row["canonical_source_path"]): row for row in runs[0].records}
    for run in runs[1:]:
        current_by_path = {str(row["canonical_source_path"]): row for row in run.records}
        for path in expected_paths:
            left, right = baseline_by_path[path], current_by_path[path]
            if left["true_class_name"] != right["true_class_name"] or int(left["true_class_index"]) != int(right["true_class_index"]):
                raise Phase10BError(f"Cross-model ground truth mismatch for {path}.")


def load_verified_model(
    run: ExperimentRun,
    device: torch.device,
    *,
    model_builder: Callable[[str, torch.device], nn.Module] | None = None,
) -> tuple[nn.Module, TargetLayerResolution, dict[str, Any]]:
    """Strictly reconstruct and load one registry-approved best checkpoint."""
    current_checkpoint_fingerprint = file_fingerprint(run.checkpoint_path, "best_model.pt")
    if current_checkpoint_fingerprint != dict(run.checkpoint_fingerprint):
        raise Phase10BError(
            f"{run.spec.identifier} best_model.pt changed after Phase 10B input validation."
        )
    payload = _checkpoint_payload(run.checkpoint_path)
    payload_identity = validate_checkpoint_payload(run, payload)
    builder = model_builder or (lambda architecture, target_device: adapter_for_architecture(architecture).build_model(target_device))
    model = builder(run.spec.architecture, device)
    if not isinstance(model, nn.Module):
        raise Phase10BError("Phase 10B model builder did not return a torch.nn.Module.")
    try:
        incompatibility = model.load_state_dict(payload["model_state_dict"], strict=True)
    except RuntimeError as exception:
        raise Phase10BError(f"{run.spec.identifier} strict model_state_dict load failed: {exception}") from exception
    missing = list(getattr(incompatibility, "missing_keys", ()))
    unexpected = list(getattr(incompatibility, "unexpected_keys", ()))
    if missing or unexpected:
        raise Phase10BError(
            f"{run.spec.identifier} strict model_state_dict load reported keys: missing={missing}, unexpected={unexpected}."
        )
    model.eval()
    resolution = adapter_for_architecture(run.spec.architecture).resolve(model)
    provenance = {
        **payload_identity,
        "experiment_id": run.spec.identifier,
        "architecture": run.spec.architecture,
        "training_directory": project_relative(run.training_dir),
        "best_checkpoint": dict(run.checkpoint_fingerprint),
        "strict_state_dict_load_passed": True,
        "missing_keys": [],
        "unexpected_keys": [],
        "target_layer": asdict(resolution),
        "runtime_versions": runtime_versions(),
        "training_config_fingerprint": run.input_fingerprints["training_config_json"],
        "training_summary_fingerprint": run.input_fingerprints["training_summary_json"],
        "history_fingerprint": run.input_fingerprints["history_csv"],
        "validation_predictions_fingerprint": run.input_fingerprints["validation_predictions_csv"],
    }
    return model, resolution, provenance


class ActivationGradientCapture:
    """Capture one target layer's activation and tensor gradient safely per forward pass."""

    def __init__(self, target_module: nn.Module) -> None:
        self._target_module = target_module
        self._forward_handle: Any | None = None
        self._gradient_handle: Any | None = None
        self.activation: Tensor | None = None
        self.gradient: Tensor | None = None

    def __enter__(self) -> "ActivationGradientCapture":
        if self._forward_handle is not None:
            raise Phase10BError("Grad-CAM capture cannot be entered twice.")
        self._forward_handle = self._target_module.register_forward_hook(self._forward_hook)
        return self

    def _forward_hook(self, _: nn.Module, __: tuple[Any, ...], output: Any) -> None:
        self.clear_case()
        if not isinstance(output, Tensor):
            raise Phase10BError("Approved Grad-CAM target module did not emit a Tensor.")
        if not output.requires_grad:
            raise Phase10BError("Approved Grad-CAM target activation does not require gradients.")
        self.activation = output
        self._gradient_handle = output.register_hook(self._gradient_hook)

    def _gradient_hook(self, gradient: Tensor) -> Tensor:
        self.gradient = gradient
        return gradient

    def clear_case(self) -> None:
        """Remove the per-forward tensor hook and release graph-held references."""
        if self._gradient_handle is not None:
            self._gradient_handle.remove()
            self._gradient_handle = None
        self.activation = None
        self.gradient = None

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.clear_case()
        if self._forward_handle is not None:
            self._forward_handle.remove()
            self._forward_handle = None


def _synchronize(device: torch.device) -> None:
    """Synchronize CUDA only when needed for accurate phase timing."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _precision_mode(device: torch.device, use_amp: bool) -> str:
    if device.type == "cuda" and use_amp:
        return "cuda_fp16_autocast"
    if device.type == "cuda":
        return "cuda_fp32"
    return "cpu_fp32_test_only"


def _device_autocast(device: torch.device, *, enabled: bool):
    """Return a CUDA autocast context or a disabled context for non-CUDA tests."""
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=bool(enabled and device.type == "cuda"),
    )


def reproduce_stored_predictions(
    model: nn.Module,
    run: ExperimentRun,
    projection: ValidationProjection,
    data_root: Path,
    device: torch.device,
    *,
    maximum_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    use_amp: bool = True,
    expected_validation_count: int = EXPECTED_VALIDATION_COUNT,
) -> ParityReport:
    """Reproduce every stored Validation probability before any CAM is accepted."""
    batch_size = _parse_int(
        run.config.get("training", {}).get("batch_size") if isinstance(run.config.get("training"), Mapping) else None,
        f"{run.spec.identifier} training batch_size",
        lower=1,
    )
    records_by_path = {str(row["canonical_source_path"]): row for row in run.records}
    paths = sorted(records_by_path)
    if len(paths) != expected_validation_count or set(paths) != set(projection.validation_samples):
        raise Phase10BError(f"{run.spec.identifier} prediction evidence is not a complete frozen Validation set.")

    model.eval()
    transform = validation_transform()
    result_rows: list[dict[str, Any]] = []
    _synchronize(device)
    started = time.perf_counter()
    with torch.no_grad():
        for offset in range(0, len(paths), batch_size):
            batch_paths = paths[offset:offset + batch_size]
            loaded = [
                load_validation_input(
                    projection,
                    data_root,
                    path,
                    transform=transform,
                    maximum_pixels=maximum_pixels,
                    row_number=offset + position + 1,
                )
                for position, path in enumerate(batch_paths)
            ]
            images = torch.stack([item.tensor for item in loaded], dim=0).to(device, non_blocking=False)
            with _device_autocast(device, enabled=use_amp):
                logits = model(images)
            if not isinstance(logits, Tensor) or logits.ndim != 2 or logits.shape != (len(loaded), len(phase08.CLASS_NAMES)):
                raise Phase10BError(
                    f"{run.spec.identifier} parity forward returned an invalid logit shape: {getattr(logits, 'shape', None)}"
                )
            if not torch.isfinite(logits).all().item():
                raise Phase10BError(f"{run.spec.identifier} parity forward produced non-finite logits.")
            probabilities = torch.softmax(logits.detach().float(), dim=1).cpu().numpy()
            for loaded_item, reproduced in zip(loaded, probabilities):
                stored = records_by_path[loaded_item.canonical_source_path]
                stored_values = np.asarray(stored["probabilities"], dtype=np.float64)
                reproduced_values = np.asarray(reproduced, dtype=np.float64)
                differences = np.abs(stored_values - reproduced_values)
                relative = differences / np.maximum(np.abs(stored_values), PARITY_RELATIVE_DENOMINATOR)
                reproduced_prediction = int(np.argmax(reproduced_values))
                stored_prediction = int(stored["predicted_class_index"])
                reproduced_correctness = reproduced_prediction == int(stored["true_class_index"])
                stored_correctness = bool(stored["is_correct"])
                within_tolerance = bool(float(differences.max()) <= PARITY_ABSOLUTE_TOLERANCE)
                prediction_matches = reproduced_prediction == stored_prediction
                correctness_matches = reproduced_correctness == stored_correctness
                row: dict[str, Any] = {
                    "experiment_id": run.spec.identifier,
                    "canonical_source_path": loaded_item.canonical_source_path,
                    "case_id": loaded_item.case_id,
                    "true_class_name": stored["true_class_name"],
                    "true_class_index": int(stored["true_class_index"]),
                    "stored_predicted_class_name": stored["predicted_class_name"],
                    "stored_predicted_class_index": stored_prediction,
                    "reproduced_predicted_class_name": phase08.INDEX_TO_CLASS[reproduced_prediction],
                    "reproduced_predicted_class_index": reproduced_prediction,
                    "stored_is_correct": stored_correctness,
                    "reproduced_is_correct": reproduced_correctness,
                    **{
                        f"stored_probability_{index}_{phase08.INDEX_TO_CLASS[index]}": float(stored_values[index])
                        for index in range(len(phase08.CLASS_NAMES))
                    },
                    **{
                        f"reproduced_probability_{index}_{phase08.INDEX_TO_CLASS[index]}": float(reproduced_values[index])
                        for index in range(len(phase08.CLASS_NAMES))
                    },
                    "max_absolute_probability_difference": float(differences.max()),
                    "max_relative_probability_difference": float(relative.max()),
                    "l1_probability_difference": float(differences.sum()),
                    "predicted_class_matches": prediction_matches,
                    "correctness_matches": correctness_matches,
                    "within_absolute_tolerance": within_tolerance,
                    "runtime_precision_mode": _precision_mode(device, use_amp),
                    "batch_size": batch_size,
                    "model_input_tensor_sha256": loaded_item.model_input_tensor_sha256,
                    "source_file_sha256": loaded_item.source_file_sha256,
                    "decoded_pixel_sha256": loaded_item.decoded_pixel_sha256,
                    "status": "accepted" if prediction_matches and correctness_matches and within_tolerance else "mismatch",
                }
                result_rows.append(row)
    _synchronize(device)
    elapsed = time.perf_counter() - started
    mismatch_count = sum(1 for row in result_rows if row["status"] != "accepted")
    return ParityReport(
        experiment_id=run.spec.identifier,
        records=tuple(result_rows),
        elapsed_seconds=elapsed,
        runtime_precision_mode=_precision_mode(device, use_amp),
        batch_size=batch_size,
        accepted=mismatch_count == 0,
        mismatch_count=mismatch_count,
    )


def assert_parity_accepted(report: ParityReport) -> None:
    """Fail closed without changing the configured tolerance policy."""
    if not report.accepted:
        raise PredictionParityError(
            f"{report.experiment_id} prediction parity failed for {report.mismatch_count} Validation records; "
            "the Phase 10B pilot cannot be accepted without explicit review."
        )


def _statistics(tensor: Tensor) -> dict[str, float]:
    """Record finite tensor statistics without retaining the tensor itself."""
    value = tensor.detach().float()
    if not torch.isfinite(value).all().item():
        raise Phase10BError("Grad-CAM intermediate tensor contains non-finite values.")
    return {
        "minimum": float(value.min().item()),
        "maximum": float(value.max().item()),
        "mean": float(value.mean().item()),
        "sum": float(value.sum().item()),
    }


def compute_gradcam(
    model: nn.Module,
    resolution: TargetLayerResolution,
    adapter: GradCamArchitectureAdapter,
    image: Tensor,
    target_class_index: int,
    device: torch.device,
) -> CamResult:
    """Compute one standard Grad-CAM map from a target-class logit in FP32.

    This function performs one forward/backward pass only.  It never retains a
    graph for a second target and always removes both module and tensor hooks.
    """
    if not 0 <= target_class_index < len(phase08.CLASS_NAMES):
        raise Phase10BError("Grad-CAM target class index is outside the approved four-class mapping.")
    if tuple(image.shape) != (3, 224, 224):
        raise Phase10BError("Grad-CAM requires one preprocessed 3x224x224 image tensor.")
    target_module = adapter.target_module(model)
    image_batch = image.unsqueeze(0).to(device, non_blocking=False)
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        with ActivationGradientCapture(target_module) as capture:
            # Grad-CAM gradients use a full-precision forward.  The original AMP
            # probability path remains separately recorded by the parity gate.
            with _device_autocast(device, enabled=False):
                logits = model(image_batch)
            if not isinstance(logits, Tensor) or tuple(logits.shape) != (1, len(phase08.CLASS_NAMES)):
                raise Phase10BError(f"Grad-CAM forward returned invalid logit shape: {getattr(logits, 'shape', None)}")
            if not torch.isfinite(logits).all().item():
                raise Phase10BError("Grad-CAM forward produced non-finite logits.")
            target_logit = logits[0, target_class_index]
            if not torch.isfinite(target_logit).item():
                raise Phase10BError("Grad-CAM target logit is non-finite.")
            target_logit.backward()
            activation = capture.activation
            gradient = capture.gradient
            if activation is None or gradient is None:
                raise Phase10BError("Grad-CAM capture did not receive both activation and gradient tensors.")
            activation_shape = validate_target_tensor(activation, resolution, label="Grad-CAM activation")
            gradient_shape = validate_target_tensor(gradient, resolution, label="Grad-CAM gradient")
            activation_stats = _statistics(activation)
            gradient_stats = _statistics(gradient)
            channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
            native_tensor = torch.relu((channel_weights * activation).sum(dim=1, keepdim=True))
            if not torch.isfinite(native_tensor).all().item():
                raise Phase10BError("Grad-CAM weighted activation sum produced non-finite values.")
            native = native_tensor.detach().squeeze(0).squeeze(0).float().cpu().numpy().astype(np.float32, copy=True)
            if native.shape != (resolution.expected_native_height, resolution.expected_native_width):
                raise Phase10BError(f"Grad-CAM native map shape is invalid: {native.shape}")
            native_min = float(np.min(native))
            native_max = float(np.max(native))
            positive_mass = float(np.maximum(native, 0.0).sum())
            positive_count = int(np.count_nonzero(native > CAM_EPSILON))
            degenerate = (native_max - native_min) <= CAM_EPSILON or positive_mass <= CAM_EPSILON
            if degenerate:
                normalized_native = np.zeros_like(native, dtype=np.float32)
                reason = "zero_or_near_constant_nonnegative_cam"
                normalization_method = "degenerate_zero_display_preserving_native_cam"
            else:
                normalized_native = ((native - native_min) / (native_max - native_min)).astype(np.float32, copy=False)
                reason = None
                normalization_method = "per_map_minmax_native_then_bilinear_224_align_corners_false"
            normalized_tensor = torch.from_numpy(normalized_native).reshape(1, 1, *normalized_native.shape)
            normalized_224 = functional.interpolate(
                normalized_tensor,
                size=DISPLAY_SIZE,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0).numpy().astype(np.float32, copy=True)
            probabilities = torch.softmax(logits.detach().float(), dim=1)[0].cpu().tolist()
            predicted_index = int(np.argmax(np.asarray(probabilities, dtype=np.float64)))
            cam_stats = {
                "native_minimum": native_min,
                "native_maximum": native_max,
                "positive_activation_mass": positive_mass,
                "positive_pixel_count": float(positive_count),
                "normalized_display_minimum": float(np.min(normalized_224)),
                "normalized_display_maximum": float(np.max(normalized_224)),
            }
            return CamResult(
                target_class_index=target_class_index,
                target_class_name=phase08.INDEX_TO_CLASS[target_class_index],
                logits_probabilities_fp32=tuple(float(value) for value in probabilities),
                predicted_class_index_fp32=predicted_index,
                activation_shape=activation_shape,
                gradient_shape=gradient_shape,
                native_cam=native,
                normalized_cam_224=normalized_224,
                activation_statistics=activation_stats,
                gradient_statistics=gradient_stats,
                cam_statistics=cam_stats,
                native_resolution=(native.shape[0], native.shape[1]),
                degenerate_map=degenerate,
                degenerate_reason=reason,
                spatial_comparable=not degenerate,
                normalization_method=normalization_method,
            )
    finally:
        model.zero_grad(set_to_none=True)
        del image_batch


def fp32_prediction_diagnostics(
    cam_result: CamResult,
    parity_row: Mapping[str, Any],
) -> dict[str, Any]:
    """Keep full-precision Grad-CAM probabilities separate from stored AMP predictions."""
    stored = np.asarray(
        [parity_row[f"stored_probability_{index}_{phase08.INDEX_TO_CLASS[index]}"] for index in range(4)],
        dtype=np.float64,
    )
    fp32 = np.asarray(cam_result.logits_probabilities_fp32, dtype=np.float64)
    differences = np.abs(fp32 - stored)
    return {
        "fp32_gradcam_predicted_class_index": cam_result.predicted_class_index_fp32,
        "fp32_gradcam_predicted_class_matches_stored": (
            cam_result.predicted_class_index_fp32 == int(parity_row["stored_predicted_class_index"])
        ),
        "fp32_gradcam_probabilities": [float(value) for value in fp32],
        "fp32_vs_stored_max_absolute_probability_difference": float(differences.max()),
        "fp32_vs_stored_l1_probability_difference": float(differences.sum()),
        "stored_amp_probabilities_substituted": False,
    }


PILOT_COHORTS = (
    "single_model_failure",
    "multi_model_failure",
    "all_model_failure",
    "high_confidence_error",
    "model_disagreement",
    "baseline_corrected",
    "new_error_introduced",
    "shared_tumor_false_negative",
    "class_specific_confusion_pattern",
)


def build_verified_case_evidence(
    runs: Sequence[ExperimentRun],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Reuse Phase 09B case logic after Phase 10B validation has aligned every run."""
    shims = [SimpleNamespace(spec=run.spec, records=run.records) for run in runs]
    case_rows, _, _ = phase09b.build_case_comparison(shims)
    shared_tumor_false_negatives = sorted(
        set.intersection(
            *(
                {
                    str(record["canonical_source_path"])
                    for record in run.records
                    if bool(record["tumor_false_negative"])
                }
                for run in runs
            )
        )
    )
    return case_rows, {"shared_tumor_false_negative": shared_tumor_false_negatives}


def _case_tags(case: Mapping[str, Any], shared_tumor_false_negative_paths: set[str]) -> set[str]:
    """Derive deterministic Phase 09B-compatible cohort tags for one aligned case."""
    tags: set[str] = set()
    incorrect_count = int(case["model_count_incorrect"])
    if incorrect_count == 1:
        tags.add("single_model_failure")
    elif 2 <= incorrect_count < len(phase09b.EXPERIMENT_REGISTRY):
        tags.add("multi_model_failure")
    elif incorrect_count == len(phase09b.EXPERIMENT_REGISTRY):
        tags.add("all_model_failure")
    if bool(case["models_disagree"]):
        tags.add("model_disagreement")
    if case.get("baseline_corrected_by"):
        tags.add("baseline_corrected")
    if case.get("new_error_introduced_by"):
        tags.add("new_error_introduced")
    if str(case["canonical_source_path"]) in shared_tumor_false_negative_paths:
        tags.add("shared_tumor_false_negative")

    predictions = case.get("predictions")
    if not isinstance(predictions, Mapping):
        raise Phase10BError("Phase 09B case evidence is missing prediction details.")
    true_name = str(case["true_class_name"])
    has_confusion = False
    for identifier, prediction in predictions.items():
        if not isinstance(prediction, Mapping):
            raise Phase10BError("Phase 09B case evidence contains an invalid prediction detail.")
        if bool(prediction.get("is_high_confidence_error")):
            tags.add("high_confidence_error")
        predicted_name = str(prediction["predicted_class_name"])
        if predicted_name != true_name:
            has_confusion = True
            tags.add(f"confusion:{true_name}->{predicted_name}")
            tags.add(f"confusion_model:{identifier}:{true_name}->{predicted_name}")
    if has_confusion:
        tags.add("class_specific_confusion_pattern")
    return tags


def select_pilot_cases(
    case_rows: Sequence[Mapping[str, Any]],
    shared_tumor_false_negative_paths: Sequence[str],
    *,
    count: int = PILOT_CASE_COUNT,
) -> PilotSelection:
    """Select exactly 16 canonical Validation cases using deterministic cohort coverage.

    Four class anchors are selected first, preferring all-model-correct cases.  The
    remaining slots use a greedy, deterministic maximum-new-coverage policy with
    canonical source path as the final tie-breaker.
    """
    if count != PILOT_CASE_COUNT:
        raise Phase10BError(f"Phase 10B pilot case count is fixed at {PILOT_CASE_COUNT}.")
    if len(case_rows) < count:
        raise Phase10BError("Phase 10B cannot select 16 pilot cases from an undersized Validation set.")
    by_path: dict[str, Mapping[str, Any]] = {}
    shared = set(str(path) for path in shared_tumor_false_negative_paths)
    tagged: dict[str, set[str]] = {}
    for case in case_rows:
        path = _safe_logical_path(str(case.get("canonical_source_path", "")), "Phase 09B canonical_source_path")
        if path in by_path:
            raise Phase10BError("Phase 09B case evidence repeats a canonical source path.")
        true_name = str(case.get("true_class_name", ""))
        if true_name not in phase08.CLASS_TO_INDEX:
            raise Phase10BError("Phase 09B case evidence contains an unknown ground-truth class.")
        by_path[path] = case
        tagged[path] = _case_tags(case, shared)

    available = {tag: sum(tag in tags for tags in tagged.values()) for tag in PILOT_COHORTS}
    empty = tuple(tag for tag in PILOT_COHORTS if available[tag] == 0)
    selected: list[str] = []
    reasons: dict[str, list[str]] = defaultdict(list)

    # One anchor per class.  A Testing-looking source path is still valid here
    # if the frozen approved assignment is Validation, because membership came
    # from the projection rather than the historical path prefix.
    for class_name in phase08.CLASS_NAMES:
        candidates = [
            path for path, case in by_path.items() if str(case["true_class_name"]) == class_name and path not in selected
        ]
        candidates.sort(
            key=lambda path: (
                not bool(by_path[path]["all_models_correct"]),
                int(by_path[path]["model_count_incorrect"]),
                path,
            )
        )
        if not candidates:
            raise Phase10BError(f"No Phase 10B Validation case exists for class {class_name}.")
        chosen = candidates[0]
        selected.append(chosen)
        reasons[chosen].append(
            "class_anchor_all_models_correct" if bool(by_path[chosen]["all_models_correct"]) else "class_anchor_fallback"
        )

    covered: set[str] = set()
    for path in selected:
        covered.update(tagged[path] & set(PILOT_COHORTS))

    while len(selected) < count:
        candidates = [path for path in sorted(by_path) if path not in selected]
        if not candidates:
            raise Phase10BError("Pilot candidate inventory ended before 16 cases were selected.")

        def candidate_score(path: str) -> tuple[int, int, int, str]:
            tags = tagged[path]
            new_primary = len((tags & set(PILOT_COHORTS)) - covered)
            new_confusions = len({tag for tag in tags if tag.startswith("confusion:")})
            # Higher failure count is a deterministic secondary priority once
            # cohort coverage is equal; path remains the final stable tie-breaker.
            return (-new_primary, -new_confusions, -int(by_path[path]["model_count_incorrect"]), path)

        chosen = min(candidates, key=candidate_score)
        new_tags = sorted((tagged[chosen] & set(PILOT_COHORTS)) - covered)
        if new_tags:
            reasons[chosen].extend(f"coverage:{tag}" for tag in new_tags)
        else:
            reasons[chosen].append("deterministic_coverage_fill")
        selected.append(chosen)
        covered.update(tagged[chosen] & set(PILOT_COHORTS))

    rows: list[dict[str, Any]] = []
    for position, path in enumerate(selected, start=1):
        case = by_path[path]
        tags = sorted(tagged[path])
        rows.append(
            {
                "case_id": case_identifier(path),
                "canonical_source_path": path,
                "true_class_name": case["true_class_name"],
                "true_class_index": int(case["true_class_index"]),
                "selection_order": position,
                "selection_reasons": "|".join(reasons[path]),
                "cohort_membership": "|".join(tags),
                "model_count_incorrect": int(case["model_count_incorrect"]),
                "models_disagree": bool(case["models_disagree"]),
                "common_failure": bool(case["common_failure"]),
                "shared_tumor_false_negative": path in shared,
            }
        )
    return PilotSelection(
        selected_rows=tuple(rows),
        available_cohorts=available,
        empty_cohorts=empty,
    )


def build_explanation_plans(
    selection: PilotSelection,
    runs: Sequence[ExperimentRun],
) -> tuple[tuple[PhysicalExplanationPlan, ...], tuple[LogicalExplanationPlan, ...]]:
    """Create 240 logical policy records while deduplicating physical target maps."""
    if len(selection.selected_rows) != PILOT_CASE_COUNT:
        raise Phase10BError("Phase 10B requires exactly 16 selected pilot cases.")
    records_by_experiment = {
        run.spec.identifier: {str(record["canonical_source_path"]): record for record in run.records}
        for run in runs
    }
    physical_modes: dict[str, set[str]] = defaultdict(set)
    physical_seed: dict[str, tuple[str, str, str, str, int, str]] = {}
    logicals: list[LogicalExplanationPlan] = []

    for selected in selection.selected_rows:
        path = str(selected["canonical_source_path"])
        case_id = str(selected["case_id"])
        truth_index = int(selected["true_class_index"])
        for run in runs:
            record = records_by_experiment[run.spec.identifier].get(path)
            if record is None:
                raise Phase10BError(f"Selected case is absent from {run.spec.identifier} validated predictions: {path}")
            predicted_index = int(record["predicted_class_index"])
            mode_targets = (
                ("predicted_class", predicted_index, "verified_stored_prediction", False),
                ("ground_truth_class", truth_index, "frozen_approved_ground_truth", True),
                ("common_target_class", truth_index, "common_target_ground_truth", True),
            )
            for mode, target_index, source, retrospective in mode_targets:
                target_name = phase08.INDEX_TO_CLASS[target_index]
                physical_id = physical_identifier(case_id, run.spec.identifier, target_index)
                physical_modes[physical_id].add(mode)
                physical_seed.setdefault(
                    physical_id,
                    (case_id, path, run.spec.identifier, run.spec.architecture, target_index, target_name),
                )
                logicals.append(
                    LogicalExplanationPlan(
                        logical_id=logical_identifier(case_id, run.spec.identifier, mode),
                        physical_id=physical_id,
                        case_id=case_id,
                        canonical_source_path=path,
                        experiment_id=run.spec.identifier,
                        architecture=run.spec.architecture,
                        target_mode=mode,
                        target_class_index=target_index,
                        target_class_name=target_name,
                        target_class_source=source,
                        retrospective_research_analysis_only=retrospective,
                    )
                )

    expected_logical_count = PILOT_CASE_COUNT * len(runs) * 3
    if len(logicals) != expected_logical_count or len({item.logical_id for item in logicals}) != expected_logical_count:
        raise Phase10BError("Phase 10B logical explanation plan is incomplete or duplicated.")
    physical: list[PhysicalExplanationPlan] = []
    for physical_id in sorted(physical_seed):
        case_id, path, experiment_id, architecture, target_index, target_name = physical_seed[physical_id]
        physical.append(
            PhysicalExplanationPlan(
                physical_id=physical_id,
                case_id=case_id,
                canonical_source_path=path,
                experiment_id=experiment_id,
                architecture=architecture,
                target_class_index=target_index,
                target_class_name=target_name,
                logical_modes=tuple(sorted(physical_modes[physical_id])),
            )
        )
    return tuple(physical), tuple(sorted(logicals, key=lambda item: item.logical_id))



def _atomic_write_bytes(path: Path, content: bytes) -> None:
    """Write one staged artifact atomically without following an existing leaf."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write deterministic JSON to a staged Phase 10B artifact."""
    _atomic_write_bytes(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n")


def write_csv_atomic(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    """Write a schema-locked CSV atomically in a staging directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def write_text_atomic(path: Path, text: str) -> None:
    """Write one UTF-8 text artifact atomically in a staging directory."""
    _atomic_write_bytes(path, text.encode("utf-8"))


def write_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    """Write compact non-pickle NumPy arrays atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(output, **arrays)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def load_npz_array(path: Path, key: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    """Load a compact CAM array with pickle disabled and strict shape checks."""
    checked = require_regular_file(path, f"CAM array {path.name}")
    try:
        with np.load(checked, allow_pickle=False) as archive:
            if set(archive.files) != {key}:
                raise Phase10BError(f"{checked.name} does not contain exactly the expected array {key}.")
            array = np.asarray(archive[key], dtype=np.float32)
    except (OSError, ValueError) as exception:
        if isinstance(exception, Phase10BError):
            raise
        raise Phase10BError(f"Could not load compact CAM artifact {checked}: {exception}") from exception
    if tuple(array.shape) != expected_shape or not np.isfinite(array).all():
        raise Phase10BError(f"CAM array {checked.name} has invalid shape or non-finite content.")
    return array


def _heatmap_rgb(normalized: np.ndarray) -> np.ndarray:
    """Render a bounded deterministic heatmap without changing numeric CAM data."""
    values = np.clip(np.asarray(normalized, dtype=np.float32), 0.0, 1.0)
    # A simple perceptually ordered dark-blue -> cyan -> yellow -> red palette.
    red = np.clip(255.0 * (1.75 * values - 0.35), 0.0, 255.0)
    green = np.clip(255.0 * (1.6 - np.abs(2.0 * values - 1.0) * 1.65), 0.0, 255.0)
    blue = np.clip(255.0 * (1.15 - 1.4 * values), 0.0, 255.0)
    return np.stack((red, green, blue), axis=-1).astype(np.uint8)


def _overlay_rgb(source_rgb: np.ndarray, heatmap_rgb: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend only same-geometry model-input RGB and heatmap previews."""
    source = np.asarray(source_rgb, dtype=np.uint8)
    heatmap = np.asarray(heatmap_rgb, dtype=np.uint8)
    if source.shape != (224, 224, 3) or heatmap.shape != source.shape:
        raise Phase10BError("MRI overlay inputs must both use exact 224x224 RGB model-input geometry.")
    return np.clip((1.0 - alpha) * source.astype(np.float32) + alpha * heatmap.astype(np.float32), 0, 255).astype(np.uint8)


def _png_bytes(rgb: np.ndarray) -> bytes:
    """Encode one trusted RGB preview as deterministic PNG bytes."""
    from io import BytesIO

    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def write_case_input_preview(staging_root: Path, loaded: LoadedValidationInput) -> dict[str, Any]:
    """Write one model-input geometry image once per selected case."""
    relative = Path("case_assets") / loaded.case_id / "model_input_224.png"
    destination = staging_root / relative
    if not destination.exists():
        _atomic_write_bytes(destination, _png_bytes(loaded.display_rgb))
    fingerprint = _hash_and_size(destination, "model-input preview")
    return {"path": relative.as_posix(), **fingerprint}


def write_physical_cam_artifact(
    staging_root: Path,
    plan: PhysicalExplanationPlan,
    result: CamResult,
    loaded: LoadedValidationInput,
    *,
    run: ExperimentRun,
    target_layer: TargetLayerResolution,
    checkpoint_provenance: Mapping[str, Any],
    parity_row: Mapping[str, Any],
) -> dict[str, Any]:
    """Persist one deduplicated physical CAM computation and its integrity metadata."""
    base_relative = Path("physical_cam_assets") / plan.physical_id
    base = staging_root / base_relative
    base.mkdir(parents=True, exist_ok=False)
    native_relative = base_relative / "cam_native.npz"
    normalized_relative = base_relative / "cam_normalized_224.npz"
    heatmap_relative = base_relative / "heatmap_preview.png"
    overlay_relative = base_relative / "overlay_preview.png"
    metadata_relative = base_relative / "artifact.json"

    write_npz_atomic(staging_root / native_relative, cam_native=result.native_cam.astype(np.float32, copy=False))
    write_npz_atomic(
        staging_root / normalized_relative,
        cam_normalized_224=result.normalized_cam_224.astype(np.float32, copy=False),
    )
    heatmap = _heatmap_rgb(result.normalized_cam_224)
    overlay = _overlay_rgb(loaded.display_rgb, heatmap)
    _atomic_write_bytes(staging_root / heatmap_relative, _png_bytes(heatmap))
    _atomic_write_bytes(staging_root / overlay_relative, _png_bytes(overlay))

    native_meta = _hash_and_size(staging_root / native_relative, "native CAM")
    normalized_meta = _hash_and_size(staging_root / normalized_relative, "normalized CAM")
    heatmap_meta = _hash_and_size(staging_root / heatmap_relative, "heatmap preview")
    overlay_meta = _hash_and_size(staging_root / overlay_relative, "overlay preview")
    fp32_diagnostics = fp32_prediction_diagnostics(result, parity_row)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "physical_id": plan.physical_id,
        "case_id": plan.case_id,
        "canonical_source_path": plan.canonical_source_path,
        "source_identity": {
            "source_file_sha256": loaded.source_file_sha256,
            "decoded_pixel_sha256": loaded.decoded_pixel_sha256,
            "model_input_tensor_sha256": loaded.model_input_tensor_sha256,
        },
        "experiment": {
            "id": run.spec.identifier,
            "architecture": run.spec.architecture,
            "training_directory": project_relative(run.training_dir),
        },
        "checkpoint": dict(run.checkpoint_fingerprint),
        "target": {
            "class_index": plan.target_class_index,
            "class_name": plan.target_class_name,
            "logical_modes": list(plan.logical_modes),
            "gradient_source": "target_class_logit",
        },
        "target_layer": asdict(target_layer),
        "runtime_versions": runtime_versions(),
        "activation_shape": list(result.activation_shape),
        "gradient_shape": list(result.gradient_shape),
        "native_cam_resolution": list(result.native_resolution),
        "display_cam_resolution": [224, 224],
        "interpolation": {"mode": "bilinear", "align_corners": False},
        "activation_statistics": dict(result.activation_statistics),
        "gradient_statistics": dict(result.gradient_statistics),
        "cam_statistics": dict(result.cam_statistics),
        "degenerate_map": result.degenerate_map,
        "degenerate_reason": result.degenerate_reason,
        "spatial_comparable": result.spatial_comparable,
        "normalization_method": result.normalization_method,
        "fp32_gradcam_prediction_diagnostics": fp32_diagnostics,
        "artifacts": {
            "native_cam": {"path": native_relative.as_posix(), **native_meta},
            "normalized_cam": {"path": normalized_relative.as_posix(), **normalized_meta},
            "heatmap_preview": {"path": heatmap_relative.as_posix(), **heatmap_meta},
            "overlay_preview": {"path": overlay_relative.as_posix(), **overlay_meta},
        },
        "checkpoint_provenance_reference": f"checkpoint_provenance/{run.spec.identifier}.json",
        "generated_at_utc": utc_now(),
    }
    write_json_atomic(staging_root / metadata_relative, metadata)
    metadata_file = _hash_and_size(staging_root / metadata_relative, "physical CAM artifact metadata")
    bytes_total = sum(
        int(item["size_bytes"])
        for item in (native_meta, normalized_meta, heatmap_meta, overlay_meta, metadata_file)
    )
    return {
        "physical_id": plan.physical_id,
        "case_id": plan.case_id,
        "canonical_source_path": plan.canonical_source_path,
        "experiment_id": run.spec.identifier,
        "architecture": run.spec.architecture,
        "target_class_index": plan.target_class_index,
        "target_class_name": plan.target_class_name,
        "logical_modes": "|".join(plan.logical_modes),
        "artifact_directory": base_relative.as_posix(),
        "artifact_metadata_path": metadata_relative.as_posix(),
        "native_cam_path": native_relative.as_posix(),
        "normalized_cam_path": normalized_relative.as_posix(),
        "heatmap_preview_path": heatmap_relative.as_posix(),
        "overlay_preview_path": overlay_relative.as_posix(),
        "native_cam_sha256": native_meta["sha256"],
        "normalized_cam_sha256": normalized_meta["sha256"],
        "heatmap_preview_sha256": heatmap_meta["sha256"],
        "overlay_preview_sha256": overlay_meta["sha256"],
        "native_height": result.native_resolution[0],
        "native_width": result.native_resolution[1],
        "degenerate_map": result.degenerate_map,
        "spatial_comparable": result.spatial_comparable,
        "normalization_method": result.normalization_method,
        "bytes_total": bytes_total,
    }


def logical_index_rows(logical_plans: Sequence[LogicalExplanationPlan]) -> list[dict[str, Any]]:
    """Serialize logical policies that explicitly reference a deduplicated asset."""
    return [
        {
            "logical_id": plan.logical_id,
            "case_id": plan.case_id,
            "canonical_source_path": plan.canonical_source_path,
            "experiment_id": plan.experiment_id,
            "architecture": plan.architecture,
            "target_mode": plan.target_mode,
            "target_class_index": plan.target_class_index,
            "target_class_name": plan.target_class_name,
            "target_class_source": plan.target_class_source,
            "retrospective_research_analysis_only": plan.retrospective_research_analysis_only,
            "physical_id": plan.physical_id,
        }
        for plan in logical_plans
    ]


@dataclass
class BenchmarkAccumulator:
    """Collect actual Phase 10B timing, memory, and artifact-size observations."""

    model_load_seconds: dict[str, float]
    parity_seconds: dict[str, float]
    warmup_seconds: dict[str, float]
    cam_seconds: dict[str, list[float]]
    artifact_write_seconds: dict[str, list[float]]
    artifact_bytes: dict[str, list[int]]
    peak_allocated_bytes: dict[str, int]
    peak_reserved_bytes: dict[str, int]
    started_at: float

    @classmethod
    def create(cls) -> "BenchmarkAccumulator":
        return cls(
            model_load_seconds={},
            parity_seconds={},
            warmup_seconds={},
            cam_seconds=defaultdict(list),
            artifact_write_seconds=defaultdict(list),
            artifact_bytes=defaultdict(list),
            peak_allocated_bytes={},
            peak_reserved_bytes={},
            started_at=time.perf_counter(),
        )

    def reset_cuda_peak(self, experiment_id: str, device: torch.device) -> None:
        """Reset peak CUDA counters before a sequential architecture segment."""
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            self.peak_allocated_bytes[experiment_id] = 0
            self.peak_reserved_bytes[experiment_id] = 0

    def observe_cuda_peak(self, experiment_id: str, device: torch.device) -> None:
        """Retain maximum allocated and reserved GPU memory seen so far."""
        if device.type == "cuda":
            self.peak_allocated_bytes[experiment_id] = max(
                self.peak_allocated_bytes.get(experiment_id, 0),
                int(torch.cuda.max_memory_allocated(device)),
            )
            self.peak_reserved_bytes[experiment_id] = max(
                self.peak_reserved_bytes.get(experiment_id, 0),
                int(torch.cuda.max_memory_reserved(device)),
            )

    def report(self) -> dict[str, Any]:
        """Summarize observed pilot timing without fabricating absent measurements."""
        models_report: dict[str, Any] = {}
        estimate_seconds = 0.0
        for spec in phase09b.EXPERIMENT_REGISTRY:
            identifier = spec.identifier
            times = np.asarray(self.cam_seconds.get(identifier, []), dtype=float)
            writes = np.asarray(self.artifact_write_seconds.get(identifier, []), dtype=float)
            sizes = np.asarray(self.artifact_bytes.get(identifier, []), dtype=float)
            if len(times):
                median_cam = float(np.median(times))
                p95_cam = float(np.percentile(times, 95))
                expected_count = 411 + int(FULL_SCALE_PLANNING_EXPECTATIONS["incorrect_predictions_by_experiment"][identifier])
                estimate_seconds += expected_count * (median_cam + (float(np.median(writes)) if len(writes) else 0.0))
            else:
                median_cam = None
                p95_cam = None
                expected_count = None
            models_report[identifier] = {
                "model_load_seconds": self.model_load_seconds.get(identifier),
                "prediction_parity_seconds": self.parity_seconds.get(identifier),
                "warmup_cam_seconds": self.warmup_seconds.get(identifier),
                "cam_computation_count": int(len(times)),
                "cam_seconds_median": median_cam,
                "cam_seconds_p95": p95_cam,
                "artifact_write_seconds_median": float(np.median(writes)) if len(writes) else None,
                "bytes_per_physical_explanation_median": int(np.median(sizes)) if len(sizes) else None,
                "bytes_per_physical_explanation_p95": int(np.percentile(sizes, 95)) if len(sizes) else None,
                "peak_allocated_gpu_bytes": self.peak_allocated_bytes.get(identifier) if identifier in self.peak_allocated_bytes else None,
                "peak_reserved_gpu_bytes": self.peak_reserved_bytes.get(identifier) if identifier in self.peak_reserved_bytes else None,
                "full_scale_planning_expected_physical_maps": expected_count,
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "phase_version": PHASE_VERSION,
            "measurement_source": "actual_phase10b_pilot_only",
            "models": models_report,
            "total_pilot_runtime_seconds": time.perf_counter() - self.started_at,
            "full_scale_planning_expectations": FULL_SCALE_PLANNING_EXPECTATIONS,
            "estimated_full_scale_seconds_from_pilot_medians": estimate_seconds if estimate_seconds else None,
            "estimate_is_not_a_generated_research_result": True,
        }


def _relative_reference(path: str) -> str:
    """Escape generated artifact references for a local static pilot review page."""
    value = PurePosixPath(path)
    if value.is_absolute() or any(part in {"", ".", ".."} for part in value.parts):
        raise Phase10BError(f"Unsafe generated pilot artifact reference: {path}")
    return value.as_posix()


def render_pilot_review_html(
    selection: PilotSelection,
    logical_rows: Sequence[Mapping[str, Any]],
    physical_rows: Sequence[Mapping[str, Any]],
    case_input_assets: Mapping[str, Mapping[str, Any]],
    runs: Sequence[ExperimentRun],
) -> str:
    """Render a compact readable pilot review page, not a final dashboard."""
    physical_by_id = {str(row["physical_id"]): row for row in physical_rows}
    logical_by_case_experiment_mode = {
        (str(row["case_id"]), str(row["experiment_id"]), str(row["target_mode"])): row
        for row in logical_rows
    }
    cards: list[str] = []
    for selected in selection.selected_rows:
        case_id = str(selected["case_id"])
        source_reference = _relative_reference(str(case_input_assets[case_id]["path"]))
        models_html: list[str] = []
        for run in runs:
            path = str(selected["canonical_source_path"])
            record = next(item for item in run.records if str(item["canonical_source_path"]) == path)
            predicted = logical_by_case_experiment_mode[(case_id, run.spec.identifier, "predicted_class")]
            truth = logical_by_case_experiment_mode[(case_id, run.spec.identifier, "ground_truth_class")]
            predicted_asset = physical_by_id[str(predicted["physical_id"])]
            truth_asset = physical_by_id[str(truth["physical_id"])]
            pred_heatmap = _relative_reference(str(predicted_asset["heatmap_preview_path"]))
            pred_overlay = _relative_reference(str(predicted_asset["overlay_preview_path"]))
            truth_heatmap = _relative_reference(str(truth_asset["heatmap_preview_path"]))
            truth_overlay = _relative_reference(str(truth_asset["overlay_preview_path"]))
            confidence = float(record["max_softmax_probability"])
            pred_degenerate = "Yes" if bool(predicted_asset["degenerate_map"]) else "No"
            truth_degenerate = "Yes" if bool(truth_asset["degenerate_map"]) else "No"
            models_html.append(
                "<article class=\"model-card\">"
                f"<h3>{html.escape(run.spec.identifier)} · {html.escape(run.spec.display_name)}</h3>"
                f"<p><strong>Prediction:</strong> {html.escape(str(record['predicted_class_name']))} "
                f"({confidence:.4f}) · <strong>Correct:</strong> {html.escape(str(bool(record['is_correct'])))}</p>"
                "<div class=\"mode-grid\">"
                "<section><h4>Predicted-class target</h4>"
                f"<p>Target: {html.escape(str(predicted['target_class_name']))} · Native CAM: {int(predicted_asset['native_height'])}×{int(predicted_asset['native_width'])} · Degenerate: {pred_degenerate}</p>"
                f"<img src=\"{html.escape(pred_heatmap, quote=True)}\" alt=\"Predicted-class Grad-CAM heatmap\">"
                f"<img src=\"{html.escape(pred_overlay, quote=True)}\" alt=\"Predicted-class Grad-CAM overlay\"></section>"
                "<section><h4>Ground-truth target <span class=\"retrospective\">Retrospective research only</span></h4>"
                f"<p>Target: {html.escape(str(truth['target_class_name']))} · Native CAM: {int(truth_asset['native_height'])}×{int(truth_asset['native_width'])} · Degenerate: {truth_degenerate}</p>"
                f"<img src=\"{html.escape(truth_heatmap, quote=True)}\" alt=\"Ground-truth Grad-CAM heatmap\">"
                f"<img src=\"{html.escape(truth_overlay, quote=True)}\" alt=\"Ground-truth Grad-CAM overlay\"></section>"
                "</div></article>"
            )
        cards.append(
            "<section class=\"case\">"
            f"<div class=\"case-heading\"><div><h2>{html.escape(case_id)}</h2>"
            f"<p>Ground truth: <strong>{html.escape(str(selected['true_class_name']))}</strong> · "
            f"Selection: {html.escape(str(selected['selection_reasons']))}</p>"
            f"<p class=\"muted\">Cohorts: {html.escape(str(selected['cohort_membership'])) or 'none'}</p>"
            "</div>"
            f"<img class=\"source\" src=\"{html.escape(source_reference, quote=True)}\" alt=\"Model-input MRI geometry\"></div>"
            f"<div class=\"models\">{''.join(models_html)}</div></section>"
        )
    empty = ", ".join(selection.empty_cohorts) if selection.empty_cohorts else "None"
    return f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">
<title>NeuroScope-AI · Phase 10B Grad-CAM Pilot Review</title>
<style>
:root{{--navy:#071b35;--teal:#0f766e;--line:#d9e3ed;--bg:#f4f7fb;--panel:#fff;--muted:#64748b;--amber:#92400e}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:#15233a;font:15px/1.5 -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,Arial,sans-serif}}header{{padding:30px max(20px,calc((100vw - 1600px)/2));background:linear-gradient(124deg,#06162d,#11375a 65%,#0d5670);color:#fff;border-bottom:4px solid #30b4ac}}header h1{{margin:0;font-size:30px}}header p{{max-width:1050px;color:#dce9f3}}main{{max-width:1600px;margin:auto;padding:24px}}.notice{{border-left:5px solid var(--amber);background:#fff8ed;color:#72420b;padding:12px 14px;border-radius:9px;margin:0 0 18px}}.case{{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px;margin:18px 0;box-shadow:0 4px 15px #0823490d}}.case-heading{{display:grid;grid-template-columns:minmax(0,1fr) 224px;gap:20px;align-items:start}}.case h2,.model-card h3{{margin:0;color:var(--navy)}}.case p{{margin:6px 0}}.source{{display:block;width:224px;height:224px;object-fit:contain;background:#edf3f7;border:1px solid var(--line);border-radius:10px}}.models{{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:16px;margin-top:18px}}.model-card{{border:1px solid var(--line);border-top:4px solid var(--teal);border-radius:11px;padding:14px;background:#fcfeff;min-width:0}}.mode-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:12px}}.mode-grid section{{min-width:0;border:1px solid #e2eaf0;border-radius:9px;padding:10px;background:#fff}}h4{{margin:0;color:#17375b;font-size:14px}}.mode-grid p{{font-size:12px;color:#40546a;min-height:56px}}.mode-grid img{{display:block;width:100%;height:auto;aspect-ratio:1/1;object-fit:contain;border:1px solid var(--line);border-radius:7px;margin-top:8px;background:#eef3f7}}.retrospective{{display:inline-block;font-size:10px;color:#92400e;background:#fff3cd;border-radius:999px;padding:2px 6px}}.muted{{color:var(--muted);font-size:12px}}@media(max-width:850px){{.case-heading,.mode-grid{{grid-template-columns:1fr}}.source{{width:224px;max-width:100%}}.models{{grid-template-columns:1fr}}}}</style>
</head><body><header><h1>NeuroScope-AI · Phase 10B Grad-CAM Pilot Review</h1><p>Validation-only, five-model pilot. Predicted-class maps explain a verified stored prediction. Ground-truth maps are retrospective research analysis only. Grad-CAM is not a segmentation mask or proof of causal reasoning.</p></header><main><section class=\"notice\"><strong>Scope:</strong> 16 selected approved Validation cases. No Test images or Test prediction artifacts are used. Empty requested cohorts: {html.escape(empty)}.</section>{''.join(cards)}</main></body></html>"""


@dataclass(frozen=True)
class Phase10Preflight:
    """All verified inputs needed before a Phase 10B pilot may generate CAMs."""

    projection: ValidationProjection
    runs: tuple[ExperimentRun, ...]
    checkpoint_provenance: Mapping[str, Mapping[str, Any]]
    parity_reports: tuple[ParityReport, ...]
    source_snapshot_before: Mapping[str, Any]
    source_snapshot_after_parity: Mapping[str, Any]
    pilot_selection: PilotSelection | None
    benchmark: BenchmarkAccumulator

    @property
    def parity_accepted(self) -> bool:
        return all(report.accepted for report in self.parity_reports)


def phase10_input_fingerprints(preflight: Phase10Preflight) -> dict[str, Any]:
    """Produce the complete Phase 10B immutable input snapshot."""
    return {
        "approval": {
            "approval_record": file_fingerprint(preflight.projection.approval_record_path, "approval_record.json"),
            "approved_manifest": file_fingerprint(preflight.projection.approved_manifest_path, "approved_final_split_manifest.csv"),
        },
        "experiments": {
            run.spec.identifier: dict(run.input_fingerprints) for run in preflight.runs
        },
        "validation_source_snapshot_before": dict(preflight.source_snapshot_before),
        "preprocessing_fingerprint": preprocessing_fingerprint(),
        "runtime_versions": runtime_versions(),
    }


def run_preflight(
    approval_dir: Path,
    data_root: Path,
    device: torch.device,
    *,
    maximum_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    expected_validation_count: int = EXPECTED_VALIDATION_COUNT,
    expected_bucket_counts: Mapping[str, int] | None = phase08.EXPECTED_BUCKET_COUNTS,
    model_builder: Callable[[str, torch.device], nn.Module] | None = None,
) -> Phase10Preflight:
    """Verify all five checkpoints and reproduce 2,055 stored Validation predictions.

    The function intentionally performs no Grad-CAM generation.  It is the gate
    that must complete before Phase 10B accepts an explanation.
    """
    projection = load_validation_projection(
        approval_dir,
        expected_validation_count=expected_validation_count,
        expected_bucket_counts=expected_bucket_counts,
    )
    source_before = snapshot_validation_sources(projection, data_root, maximum_pixels=maximum_pixels)
    runs = tuple(
        load_experiment_run(
            spec,
            spec.default_training_dir,
            projection,
            data_root,
            expected_validation_count=expected_validation_count,
        )
        for spec in phase09b.EXPERIMENT_REGISTRY
    )
    validate_cross_run_alignment(runs, projection, expected_validation_count=expected_validation_count)

    benchmark = BenchmarkAccumulator.create()
    provenance: dict[str, Mapping[str, Any]] = {}
    parity_reports: list[ParityReport] = []
    for run in runs:
        _synchronize(device)
        started = time.perf_counter()
        model, _, model_provenance = load_verified_model(run, device, model_builder=model_builder)
        _synchronize(device)
        benchmark.model_load_seconds[run.spec.identifier] = time.perf_counter() - started
        try:
            parity = reproduce_stored_predictions(
                model,
                run,
                projection,
                data_root,
                device,
                maximum_pixels=maximum_pixels,
                use_amp=True,
                expected_validation_count=expected_validation_count,
            )
            benchmark.parity_seconds[run.spec.identifier] = parity.elapsed_seconds
            parity_reports.append(parity)
            provenance[run.spec.identifier] = model_provenance
        finally:
            model.to("cpu")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    source_after_parity = snapshot_validation_sources(projection, data_root, maximum_pixels=maximum_pixels)
    if source_before != source_after_parity:
        raise Phase10BError("Approved Validation sources changed while checkpoint parity was being evaluated.")

    if all(report.accepted for report in parity_reports):
        case_rows, evidence = build_verified_case_evidence(runs)
        selection = select_pilot_cases(case_rows, evidence["shared_tumor_false_negative"])
    else:
        selection = None
    return Phase10Preflight(
        projection=projection,
        runs=runs,
        checkpoint_provenance=provenance,
        parity_reports=tuple(parity_reports),
        source_snapshot_before=source_before,
        source_snapshot_after_parity=source_after_parity,
        pilot_selection=selection,
        benchmark=benchmark,
    )


def parity_rows(preflight: Phase10Preflight) -> list[dict[str, Any]]:
    """Flatten all per-experiment reproduction records into one stable CSV order."""
    return sorted(
        [dict(row) for report in preflight.parity_reports for row in report.records],
        key=lambda row: (str(row["experiment_id"]), str(row["canonical_source_path"])),
    )


def reproducibility_report(preflight: Phase10Preflight) -> dict[str, Any]:
    """Summarize full prediction-parity status without replacing source predictions."""
    reports = {
        report.experiment_id: {
            "accepted": report.accepted,
            "mismatch_count": report.mismatch_count,
            "record_count": len(report.records),
            "elapsed_seconds": report.elapsed_seconds,
            "runtime_precision_mode": report.runtime_precision_mode,
            "batch_size": report.batch_size,
        }
        for report in preflight.parity_reports
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "validation_only": True,
        "approved_validation_case_count": len(preflight.projection.validation_samples),
        "expected_parity_record_count": len(phase09b.EXPERIMENT_REGISTRY) * len(preflight.projection.validation_samples),
        "actual_parity_record_count": sum(len(report.records) for report in preflight.parity_reports),
        "strict_absolute_probability_tolerance": PARITY_ABSOLUTE_TOLERANCE,
        "automatic_tolerance_relaxation_performed": False,
        "reports": reports,
        "all_models_accepted": preflight.parity_accepted,
        "stored_predictions_modified": False,
        "test_prediction_artifacts_loaded": False,
        "test_images_decoded_or_inferred": False,
        "source_snapshot_before": dict(preflight.source_snapshot_before),
        "source_snapshot_after_parity": dict(preflight.source_snapshot_after_parity),
    }


def _write_json_lines(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write a deterministic event journal in a staging directory."""
    content = "".join(
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        for row in rows
    )
    write_text_atomic(path, content)


def _relative_output_path(value: str) -> Path:
    """Validate an internal generated output reference."""
    candidate = PurePosixPath(value)
    if candidate.is_absolute() or not candidate.parts or any(part in {"", ".", ".."} for part in candidate.parts):
        raise Phase10BError(f"Unsafe generated output reference: {value}")
    return Path(*candidate.parts)


def _hash_and_size(path: Path, label: str) -> dict[str, Any]:
    """Return portable output metadata without retaining temporary staging paths."""
    checked = require_regular_file(path, label)
    return {"sha256": sha256_file(checked), "size_bytes": checked.stat().st_size}


def verify_physical_asset(root: Path, index_row: Mapping[str, Any]) -> dict[str, Any]:
    """Verify file hashes and non-pickle NumPy content for one physical CAM asset."""
    physical_id = str(index_row["physical_id"])
    metadata_path = root / _relative_output_path(str(index_row["artifact_metadata_path"]))
    try:
        metadata = json.loads(require_regular_file(metadata_path, "physical CAM artifact metadata").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exception:
        raise Phase10BError(f"Could not read physical CAM metadata for {physical_id}: {exception}") from exception
    if not isinstance(metadata, Mapping) or metadata.get("physical_id") != physical_id:
        raise Phase10BError(f"Physical CAM metadata identity mismatch for {physical_id}.")
    native_shape = (int(index_row["native_height"]), int(index_row["native_width"]))
    native_path = root / _relative_output_path(str(index_row["native_cam_path"]))
    normalized_path = root / _relative_output_path(str(index_row["normalized_cam_path"]))
    native = load_npz_array(native_path, "cam_native", native_shape)
    normalized = load_npz_array(normalized_path, "cam_normalized_224", (224, 224))
    if np.any(native < -CAM_EPSILON):
        raise Phase10BError(f"Physical CAM {physical_id} contains negative native values after ReLU.")
    for key, index_key in (
        ("native_cam", "native_cam_sha256"),
        ("normalized_cam", "normalized_cam_sha256"),
        ("heatmap_preview", "heatmap_preview_sha256"),
        ("overlay_preview", "overlay_preview_sha256"),
    ):
        artifact = metadata.get("artifacts", {}).get(key) if isinstance(metadata.get("artifacts"), Mapping) else None
        if not isinstance(artifact, Mapping):
            raise Phase10BError(f"Physical CAM {physical_id} metadata lacks artifact {key}.")
        target = root / _relative_output_path(str(artifact.get("path", "")))
        actual_hash = sha256_file(require_regular_file(target, f"{physical_id} {key}"))
        if actual_hash != str(artifact.get("sha256")) or actual_hash != str(index_row[index_key]):
            raise Phase10BError(f"Physical CAM {physical_id} hash mismatch for {key}.")
    return {
        "physical_id": physical_id,
        "native_shape": list(native.shape),
        "normalized_shape": list(normalized.shape),
        "degenerate_map": bool(metadata.get("degenerate_map")),
        "verified": True,
    }


def _read_csv_exact(path: Path, fields: Sequence[str], label: str) -> list[dict[str, str]]:
    try:
        return phase08.read_csv_exact(path, fields, label)
    except phase08.BaselineIntelligenceError as exception:
        raise Phase10BError(str(exception)) from exception


def verify_pilot_bundle(output_dir: Path, *, verify_output_fingerprints: bool = True) -> dict[str, Any]:
    """Verify a completed Phase 10B pilot without loading models or source images."""
    root = Path(output_dir)
    if root.is_symlink() or not root.is_dir():
        raise Phase10BError(f"Pilot output directory is missing or unsafe: {root}")
    root = root.resolve()
    if (root / INCOMPLETE_MARKER).exists():
        raise Phase10BError("Phase 10B pilot bundle is incomplete and cannot be accepted or resumed.")
    summary_path = require_regular_file(root / "final_summary.json", "final_summary.json")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exception:
        raise Phase10BError(f"Could not read final_summary.json: {exception}") from exception
    if not isinstance(summary, Mapping) or summary.get("status") != "completed_validation_only_pilot":
        raise Phase10BError("Phase 10B final summary does not identify a completed Validation-only pilot.")
    selected = _read_csv_exact(root / "selected_cases.csv", SELECTED_CASE_FIELDS, "selected_cases.csv")
    if len(selected) != PILOT_CASE_COUNT or len({row["case_id"] for row in selected}) != PILOT_CASE_COUNT:
        raise Phase10BError("Pilot selected-case manifest does not contain exactly 16 unique cases.")
    selected_by_case = {row["case_id"]: row for row in selected}
    physical_rows = _read_csv_exact(root / "physical_cam_asset_index.csv", PHYSICAL_INDEX_FIELDS, "physical_cam_asset_index.csv")
    logical_rows = _read_csv_exact(root / "logical_explanation_index.csv", LOGICAL_INDEX_FIELDS, "logical_explanation_index.csv")
    expected_logical_count = PILOT_CASE_COUNT * len(phase09b.EXPERIMENT_REGISTRY) * 3
    if len(logical_rows) != expected_logical_count:
        raise Phase10BError(f"Pilot logical explanation index does not contain {expected_logical_count} records.")
    physical_ids = {row["physical_id"] for row in physical_rows}
    if len(physical_ids) != len(physical_rows):
        raise Phase10BError("Pilot physical CAM asset index repeats a physical identifier.")
    physical_by_id = {row["physical_id"]: row for row in physical_rows}
    expected_logical_keys = {
        (case_id, spec.identifier, mode)
        for case_id in selected_by_case
        for spec in phase09b.EXPERIMENT_REGISTRY
        for mode in ("predicted_class", "ground_truth_class", "common_target_class")
    }
    logical_keys = {(row["case_id"], row["experiment_id"], row["target_mode"]) for row in logical_rows}
    if logical_keys != expected_logical_keys:
        raise Phase10BError("Pilot logical explanation index does not provide exact 16-case × five-model × three-mode coverage.")
    modes_by_physical: dict[str, set[str]] = defaultdict(set)
    for row in logical_rows:
        case = selected_by_case.get(row["case_id"])
        physical = physical_by_id.get(row["physical_id"])
        if case is None or physical is None:
            raise Phase10BError("Pilot logical explanation index references an unknown case or physical CAM asset.")
        if row["canonical_source_path"] != case["canonical_source_path"]:
            raise Phase10BError("Pilot logical explanation canonical path does not match selected-case evidence.")
        if row["canonical_source_path"] != physical["canonical_source_path"] or row["experiment_id"] != physical["experiment_id"]:
            raise Phase10BError("Pilot logical explanation does not match its physical CAM asset identity.")
        if int(row["target_class_index"]) != int(physical["target_class_index"]):
            raise Phase10BError("Pilot logical explanation target class does not match its physical CAM asset.")
        if row["target_mode"] in {"ground_truth_class", "common_target_class"}:
            if row["retrospective_research_analysis_only"].casefold() not in {"true", "1"}:
                raise Phase10BError("Ground-truth-targeted logical explanation lacks its retrospective-only label.")
        modes_by_physical[row["physical_id"]].add(row["target_mode"])
    for physical_id, physical in physical_by_id.items():
        actual_modes = set(str(physical["logical_modes"]).split("|")) if physical["logical_modes"] else set()
        if actual_modes != modes_by_physical[physical_id]:
            raise Phase10BError("Physical CAM logical-mode references do not match the logical explanation index.")
    checks = [verify_physical_asset(root, row) for row in physical_rows]
    output_fingerprints_verified = False
    if verify_output_fingerprints:
        try:
            output_fingerprint_payload = json.loads(
                require_regular_file(root / "output_asset_fingerprints.json", "output_asset_fingerprints.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exception:
            raise Phase10BError(f"Could not read output asset fingerprints: {exception}") from exception
        if not isinstance(output_fingerprint_payload, Mapping) or not isinstance(output_fingerprint_payload.get("files"), list):
            raise Phase10BError("output_asset_fingerprints.json has an invalid schema.")
        expected_output_files = list(output_fingerprint_payload["files"])
        actual_output_files = _output_fingerprints(root, excluded_names={"output_asset_fingerprints.json"})
        if expected_output_files != actual_output_files:
            raise Phase10BError("Phase 10B output artifact fingerprints do not match the completed bundle.")
        output_fingerprints_verified = True
    return {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "completed_bundle_verified": True,
        "selected_case_count": len(selected),
        "logical_explanation_count": len(logical_rows),
        "physical_explanation_count": len(physical_rows),
        "physical_assets": checks,
        "output_artifact_fingerprints_verified": output_fingerprints_verified,
        "test_prediction_artifacts_loaded": False,
        "test_images_decoded_or_inferred": False,
    }



def _copy_tree_create_only(source: Path, destination: Path) -> None:
    """Copy staged content into a new destination without overwrite-capable operations."""
    if source.is_symlink():
        raise Phase10BError(f"Staged output may not be a symlink: {source}")
    if source.is_dir():
        try:
            destination.mkdir()
        except FileExistsError as exception:
            raise Phase10BError(f"Output child already exists: {destination}") from exception
        for child in sorted(source.iterdir(), key=lambda item: item.name):
            _copy_tree_create_only(child, destination / child.name)
        return
    if not source.is_file():
        raise Phase10BError(f"Staged output must be a regular file or directory: {source}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(destination, flags, 0o644)
    except FileExistsError as exception:
        raise Phase10BError(f"Output child already exists: {destination}") from exception
    try:
        with source.open("rb") as input_stream, os.fdopen(descriptor, "wb", closefd=True) as output_stream:
            while chunk := input_stream.read(1024 * 1024):
                output_stream.write(chunk)
            output_stream.flush()
            os.fsync(output_stream.fileno())
    except Exception:
        raise


def publish_staged_bundle(staging: Path, output_dir: Path, *, completed: bool) -> Path:
    """Publish a new create-only bundle and leave a marker on failed/incomplete output."""
    output = Path(output_dir)
    if output.exists():
        raise Phase10BError(f"Refusing to overwrite an existing Phase 10B output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.mkdir()
    except FileExistsError as exception:
        raise Phase10BError(f"Output appeared during publication: {output}") from exception
    marker = output / INCOMPLETE_MARKER
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(marker, flags, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8", closefd=True) as handle:
            handle.write("Phase 10B Grad-CAM bundle publication incomplete\n")
            handle.flush()
            os.fsync(handle.fileno())
        for child in sorted(staging.iterdir(), key=lambda item: item.name):
            _copy_tree_create_only(child, output / child.name)
        if completed:
            marker.unlink()
        return output
    except Exception:
        # Preserve the marker and every safely copied child rather than silently
        # deleting or replacing a partial research bundle.
        raise


def _output_fingerprints(root: Path, *, excluded_names: set[str]) -> list[dict[str, Any]]:
    """Fingerprint every completed output except explicitly self-referential summary files."""
    rows: list[dict[str, Any]] = []
    for candidate in sorted(root.rglob("*"), key=lambda path: path.as_posix()):
        if candidate.is_dir() or candidate.name in excluded_names:
            continue
        if candidate.is_symlink() or not candidate.is_file():
            raise Phase10BError(f"Generated output contains an unsafe non-regular file: {candidate}")
        rows.append(
            {
                "path": candidate.relative_to(root).as_posix(),
                "sha256": sha256_file(candidate),
                "size_bytes": candidate.stat().st_size,
            }
        )
    return rows


def _run_manifest(
    preflight: Phase10Preflight,
    *,
    mode: str,
    status: str,
    selection: PilotSelection | None,
) -> dict[str, Any]:
    """Create durable Phase 10B scope and provenance metadata."""
    return {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "mode": mode,
        "status": status,
        "generated_at_utc": utc_now(),
        "validation_only": True,
        "approved_validation_case_count": len(preflight.projection.validation_samples),
        "approval": {
            "approval_directory": project_relative(preflight.projection.approval_dir),
            "approval_version": preflight.projection.approval_record.get("approval_version"),
            "approval_status": preflight.projection.approval_record.get("approval_status"),
            "final_assignment_fingerprint": preflight.projection.final_assignment_fingerprint,
            "approval_record": file_fingerprint(preflight.projection.approval_record_path, "approval_record.json"),
            "approved_manifest": file_fingerprint(preflight.projection.approved_manifest_path, "approved_final_split_manifest.csv"),
        },
        "experiments": [
            {
                "id": run.spec.identifier,
                "display_name": run.spec.display_name,
                "architecture": run.spec.architecture,
                "training_directory": project_relative(run.training_dir),
                "checkpoint": dict(run.checkpoint_fingerprint),
            }
            for run in preflight.runs
        ],
        "preprocessing": {
            "specification": PREPROCESSING_SPEC,
            "fingerprint": preprocessing_fingerprint(),
        },
        "target_policy": {
            "modes": ["predicted_class", "ground_truth_class", "common_target_class"],
            "common_target_policy": "ground_truth",
            "ground_truth_and_common_target_retrospective_research_only": True,
        },
        "gradcam": {
            "method": "standard_gradcam",
            "gradient_source": "target_class_logit",
            "interpolation": {"mode": "bilinear", "align_corners": False},
            "native_cam_storage": "npz_compressed_allow_pickle_false",
            "normalization": "per_map_minmax_with_degenerate_preservation",
        },
        "selection": None if selection is None else {
            "selected_case_count": len(selection.selected_rows),
            "empty_requested_cohorts": list(selection.empty_cohorts),
            "available_requested_cohorts": dict(selection.available_cohorts),
        },
        "planning_expectations": FULL_SCALE_PLANNING_EXPECTATIONS,
        "runtime_versions": runtime_versions(),
        "resume_supported": False,
        "interrupted_run_policy": "Interrupted runs require a new output directory; incompatible artifacts are never resumed.",
        "safety_flags": {
            "model_training_performed": False,
            "model_parameters_modified": False,
            "stored_predictions_modified": False,
            "test_prediction_artifacts_loaded": False,
            "test_images_resolved_decoded_or_inferred": False,
            "dataset_assignments_modified": False,
            "final_model_selected": False,
        },
    }


def _preflight_summary(preflight: Phase10Preflight) -> dict[str, Any]:
    """Build a concise completed or failed preflight summary."""
    return {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "status": "completed_validation_only_preflight" if preflight.parity_accepted else "failed_prediction_parity",
        "validation_only": True,
        "parity_accepted": preflight.parity_accepted,
        "parity_report_count": len(preflight.parity_reports),
        "parity_record_count": sum(len(report.records) for report in preflight.parity_reports),
        "source_identity_unchanged_during_parity": preflight.source_snapshot_before == preflight.source_snapshot_after_parity,
        "safety": {
            "test_prediction_artifacts_loaded": False,
            "test_images_decoded_or_inferred": False,
            "model_training_performed": False,
            "stored_predictions_overwritten": False,
        },
    }


def write_preflight_bundle(preflight: Phase10Preflight, output_dir: Path) -> Path:
    """Publish parity diagnostics as a new create-only preflight bundle."""
    if Path(output_dir).exists():
        raise Phase10BError(f"Refusing to overwrite existing Phase 10B output: {output_dir}")
    output_parent = Path(output_dir).parent
    output_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".phase10b_preflight_", dir=output_parent))
    try:
        write_json_atomic(
            staging / "run_manifest.json",
            _run_manifest(
                preflight,
                mode="preflight",
                status="completed" if preflight.parity_accepted else "failed_prediction_parity",
                selection=preflight.pilot_selection,
            ),
        )
        (staging / "checkpoint_provenance").mkdir()
        for identifier, provenance in sorted(preflight.checkpoint_provenance.items()):
            write_json_atomic(staging / "checkpoint_provenance" / f"{identifier}.json", provenance)
        write_csv_atomic(staging / "prediction_parity.csv", PARITY_FIELDS, parity_rows(preflight))
        write_json_atomic(staging / "reproducibility_report.json", reproducibility_report(preflight))
        write_json_atomic(staging / "input_fingerprints.json", phase10_input_fingerprints(preflight))
        write_json_atomic(staging / "benchmark_report.json", preflight.benchmark.report())
        if preflight.pilot_selection is not None:
            write_csv_atomic(staging / "selected_cases.csv", SELECTED_CASE_FIELDS, preflight.pilot_selection.selected_rows)
        write_json_atomic(staging / "final_summary.json", _preflight_summary(preflight))
        return publish_staged_bundle(staging, output_dir, completed=preflight.parity_accepted)
    finally:
        shutil.rmtree(staging, ignore_errors=True)



def current_immutable_evidence_fingerprints(preflight: Phase10Preflight) -> dict[str, Any]:
    """Re-fingerprint immutable non-image inputs to detect mid-run replacement."""
    return {
        "approval": {
            "approval_record": file_fingerprint(preflight.projection.approval_record_path, "approval_record.json"),
            "approved_manifest": file_fingerprint(preflight.projection.approved_manifest_path, "approved_final_split_manifest.csv"),
        },
        "experiments": {
            run.spec.identifier: _run_input_fingerprints(
                run.training_dir,
                preflight.projection,
                run.checkpoint_path,
            )
            for run in preflight.runs
        },
    }


def _release_model(model: nn.Module, device: torch.device) -> None:
    """Release one sequential model before another architecture is loaded."""
    model.to("cpu")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_pilot(
    preflight: Phase10Preflight,
    data_root: Path,
    device: torch.device,
    output_dir: Path,
    *,
    maximum_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    model_builder: Callable[[str, torch.device], nn.Module] | None = None,
) -> Path:
    """Generate only the approved 16-case Phase 10B pilot after parity passes."""
    if not preflight.parity_accepted:
        raise PredictionParityError("Phase 10B pilot generation is blocked because full stored-prediction parity failed.")
    if preflight.pilot_selection is None:
        raise Phase10BError("Phase 10B pilot selection is unavailable despite accepted prediction parity.")
    if Path(output_dir).exists():
        raise Phase10BError(f"Refusing to overwrite existing Phase 10B output: {output_dir}")
    selection = preflight.pilot_selection
    physical_plans, logical_plans = build_explanation_plans(selection, preflight.runs)
    initial_immutable_inputs = current_immutable_evidence_fingerprints(preflight)
    output_parent = Path(output_dir).parent
    output_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".phase10b_gradcam_pilot_", dir=output_parent))
    events: list[dict[str, Any]] = []
    try:
        write_json_atomic(
            staging / "run_manifest.json",
            _run_manifest(preflight, mode="pilot", status="generating", selection=selection),
        )
        (staging / "checkpoint_provenance").mkdir()
        for identifier, provenance in sorted(preflight.checkpoint_provenance.items()):
            write_json_atomic(staging / "checkpoint_provenance" / f"{identifier}.json", provenance)
        write_csv_atomic(staging / "prediction_parity.csv", PARITY_FIELDS, parity_rows(preflight))
        write_json_atomic(staging / "reproducibility_report.json", reproducibility_report(preflight))
        write_json_atomic(staging / "input_fingerprints.json", phase10_input_fingerprints(preflight))
        write_csv_atomic(staging / "selected_cases.csv", SELECTED_CASE_FIELDS, selection.selected_rows)

        parity_by_experiment_path = {
            (str(row["experiment_id"]), str(row["canonical_source_path"])): row
            for row in parity_rows(preflight)
        }
        plans_by_experiment: dict[str, list[PhysicalExplanationPlan]] = defaultdict(list)
        for plan in physical_plans:
            plans_by_experiment[plan.experiment_id].append(plan)
        for plans in plans_by_experiment.values():
            plans.sort(key=lambda item: (item.canonical_source_path, item.target_class_index))

        physical_rows: list[dict[str, Any]] = []
        case_input_assets: dict[str, Mapping[str, Any]] = {}
        cached_inputs: dict[str, LoadedValidationInput] = {}
        first_generated_by_experiment: set[str] = set()

        for run in preflight.runs:
            identifier = run.spec.identifier
            preflight.benchmark.reset_cuda_peak(identifier, device)
            _synchronize(device)
            model_started = time.perf_counter()
            model, target_layer, refreshed_provenance = load_verified_model(run, device, model_builder=model_builder)
            _synchronize(device)
            # Preserve the separate generation load measurement while retaining
            # preflight verification provenance in a second explicit field.
            preflight.benchmark.model_load_seconds[identifier] = (
                preflight.benchmark.model_load_seconds.get(identifier, 0.0) + time.perf_counter() - model_started
            )
            events.append(
                {
                    "timestamp_utc": utc_now(),
                    "event": "model_loaded_for_gradcam",
                    "experiment_id": identifier,
                    "checkpoint_sha256": run.checkpoint_fingerprint["sha256"],
                    "target_layer": refreshed_provenance["target_layer"],
                }
            )
            try:
                adapter = adapter_for_architecture(run.spec.architecture)
                for plan in plans_by_experiment[identifier]:
                    loaded = cached_inputs.get(plan.canonical_source_path)
                    if loaded is None:
                        loaded = load_validation_input(
                            preflight.projection,
                            data_root,
                            plan.canonical_source_path,
                            maximum_pixels=maximum_pixels,
                        )
                        cached_inputs[plan.canonical_source_path] = loaded
                    if loaded.case_id != plan.case_id:
                        raise Phase10BError("Phase 10B case identifier changed while generating a physical CAM.")
                    case_input_assets.setdefault(plan.case_id, write_case_input_preview(staging, loaded))
                    parity_row = parity_by_experiment_path.get((identifier, plan.canonical_source_path))
                    if parity_row is None:
                        raise Phase10BError("Physical CAM generation lacks required prediction parity evidence.")
                    _synchronize(device)
                    cam_started = time.perf_counter()
                    result = compute_gradcam(
                        model,
                        target_layer,
                        adapter,
                        loaded.tensor,
                        plan.target_class_index,
                        device,
                    )
                    _synchronize(device)
                    cam_elapsed = time.perf_counter() - cam_started
                    if result.predicted_class_index_fp32 != int(parity_row["stored_predicted_class_index"]):
                        raise Phase10BError(
                            f"{identifier} FP32 Grad-CAM forward changed the predicted class for "
                            f"{plan.canonical_source_path}; explanation acceptance is blocked."
                        )
                    preflight.benchmark.observe_cuda_peak(identifier, device)
                    if identifier not in first_generated_by_experiment:
                        preflight.benchmark.warmup_seconds[identifier] = cam_elapsed
                        first_generated_by_experiment.add(identifier)
                    else:
                        preflight.benchmark.cam_seconds[identifier].append(cam_elapsed)
                    artifact_started = time.perf_counter()
                    row = write_physical_cam_artifact(
                        staging,
                        plan,
                        result,
                        loaded,
                        run=run,
                        target_layer=target_layer,
                        checkpoint_provenance=refreshed_provenance,
                        parity_row=parity_row,
                    )
                    artifact_elapsed = time.perf_counter() - artifact_started
                    preflight.benchmark.artifact_write_seconds[identifier].append(artifact_elapsed)
                    preflight.benchmark.artifact_bytes[identifier].append(int(row["bytes_total"]))
                    physical_rows.append(row)
                    events.append(
                        {
                            "timestamp_utc": utc_now(),
                            "event": "physical_cam_generated",
                            "physical_id": plan.physical_id,
                            "case_id": plan.case_id,
                            "experiment_id": identifier,
                            "target_class_index": plan.target_class_index,
                            "target_class_name": plan.target_class_name,
                            "cam_seconds": cam_elapsed,
                            "artifact_write_seconds": artifact_elapsed,
                            "degenerate_map": result.degenerate_map,
                            "spatial_comparable": result.spatial_comparable,
                        }
                    )
            finally:
                _release_model(model, device)
                events.append({"timestamp_utc": utc_now(), "event": "model_released", "experiment_id": identifier})

        if len(physical_rows) != len(physical_plans):
            raise Phase10BError("Phase 10B pilot did not generate every planned deduplicated physical CAM asset.")
        if len(case_input_assets) != PILOT_CASE_COUNT:
            raise Phase10BError("Phase 10B pilot did not write one model-input preview for every selected case.")

        source_after = snapshot_validation_sources(preflight.projection, data_root, maximum_pixels=maximum_pixels)
        if source_after != preflight.source_snapshot_before:
            raise Phase10BError("Approved Validation source images changed while the Phase 10B pilot was generated.")
        immutable_after = current_immutable_evidence_fingerprints(preflight)
        if immutable_after != initial_immutable_inputs:
            raise Phase10BError("Checkpoint, training, approval, or prediction inputs changed during Phase 10B generation.")

        logical_rows = logical_index_rows(logical_plans)
        write_csv_atomic(staging / "physical_cam_asset_index.csv", PHYSICAL_INDEX_FIELDS, sorted(physical_rows, key=lambda row: row["physical_id"]))
        write_csv_atomic(staging / "logical_explanation_index.csv", LOGICAL_INDEX_FIELDS, logical_rows)
        _write_json_lines(staging / "generation_events.jsonl", events)
        write_json_atomic(staging / "benchmark_report.json", preflight.benchmark.report())
        write_text_atomic(
            staging / "pilot_review.html",
            render_pilot_review_html(selection, logical_rows, physical_rows, case_input_assets, preflight.runs),
        )
        provisional_summary = {
            "schema_version": SCHEMA_VERSION,
            "phase_version": PHASE_VERSION,
            "status": "completed_validation_only_pilot",
            "validation_only": True,
            "selected_case_count": len(selection.selected_rows),
            "logical_explanation_count": len(logical_rows),
            "physical_explanation_count": len(physical_rows),
            "physical_artifact_deduplication_verified": len(physical_rows) <= len(logical_rows),
            "source_identity_unchanged": source_after == preflight.source_snapshot_before,
            "input_fingerprints_unchanged": immutable_after == initial_immutable_inputs,
            "source_snapshot_before": dict(preflight.source_snapshot_before),
            "source_snapshot_after": source_after,
            "common_target_policy": "ground_truth",
            "ground_truth_and_common_target_retrospective_research_only": True,
            "safety": {
                "model_training_performed": False,
                "model_parameters_modified": False,
                "stored_predictions_modified": False,
                "test_prediction_artifacts_loaded": False,
                "test_images_resolved_decoded_or_inferred": False,
                "full_scale_generation_performed": False,
                "spatial_agreement_analysis_performed": False,
                "final_dashboard_generated": False,
                "final_model_selected": False,
            },
            "outputs": {
                "pilot_review": "pilot_review.html",
                "physical_index": "physical_cam_asset_index.csv",
                "logical_index": "logical_explanation_index.csv",
                "prediction_parity": "prediction_parity.csv",
                "benchmark": "benchmark_report.json",
                "generation_events": "generation_events.jsonl",
            },
        }
        write_json_atomic(staging / "final_summary.json", provisional_summary)
        integrity = verify_pilot_bundle(staging, verify_output_fingerprints=False)
        write_json_atomic(staging / "artifact_integrity_report.json", integrity)
        # Replace the initial manifest only after every artifact and integrity
        # check has completed in staging.  Publication remains create-only.
        write_json_atomic(
            staging / "run_manifest.json",
            _run_manifest(preflight, mode="pilot", status="completed", selection=selection),
        )
        write_json_atomic(
            staging / "output_asset_fingerprints.json",
            {
                "schema_version": SCHEMA_VERSION,
                "phase_version": PHASE_VERSION,
                "files": _output_fingerprints(staging, excluded_names={"output_asset_fingerprints.json"}),
            },
        )
        return publish_staged_bundle(staging, output_dir, completed=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)



def verify_preflight_bundle(output_dir: Path) -> dict[str, Any]:
    """Verify a completed parity-only Phase 10B bundle without opening data or models."""
    root = Path(output_dir)
    if root.is_symlink() or not root.is_dir():
        raise Phase10BError(f"Preflight output directory is missing or unsafe: {root}")
    root = root.resolve()
    if (root / INCOMPLETE_MARKER).exists():
        raise Phase10BError("Phase 10B preflight bundle is incomplete or parity failed; it cannot be accepted.")
    try:
        manifest = json.loads(require_regular_file(root / "run_manifest.json", "run_manifest.json").read_text(encoding="utf-8"))
        summary = json.loads(require_regular_file(root / "final_summary.json", "final_summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exception:
        raise Phase10BError(f"Could not read completed preflight metadata: {exception}") from exception
    if not isinstance(manifest, Mapping) or manifest.get("mode") != "preflight":
        raise Phase10BError("Output is not a Phase 10B preflight bundle.")
    if not isinstance(summary, Mapping) or summary.get("status") != "completed_validation_only_preflight":
        raise Phase10BError("Preflight bundle is not a completed accepted parity report.")
    parity = _read_csv_exact(root / "prediction_parity.csv", PARITY_FIELDS, "prediction_parity.csv")
    expected_count = int(manifest.get("approved_validation_case_count", 0)) * len(phase09b.EXPERIMENT_REGISTRY)
    if len(parity) != expected_count:
        raise Phase10BError("Preflight parity CSV count does not match five-model approved Validation coverage.")
    if any(row["status"] != "accepted" for row in parity):
        raise Phase10BError("Completed preflight bundle contains a non-accepted parity record.")
    provenance_dir = root / "checkpoint_provenance"
    expected_names = {f"{spec.identifier}.json" for spec in phase09b.EXPERIMENT_REGISTRY}
    if provenance_dir.is_symlink() or not provenance_dir.is_dir() or {item.name for item in provenance_dir.iterdir()} != expected_names:
        raise Phase10BError("Preflight checkpoint provenance set does not match the authoritative five-model registry.")
    return {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "completed_preflight_bundle_verified": True,
        "parity_record_count": len(parity),
        "checkpoint_provenance_count": len(expected_names),
        "test_prediction_artifacts_loaded": False,
        "test_images_decoded_or_inferred": False,
    }


def verify_phase10b_bundle(output_dir: Path) -> dict[str, Any]:
    """Dispatch safe offline verification based on the already-generated bundle mode."""
    root = Path(output_dir)
    try:
        manifest = json.loads(require_regular_file(root / "run_manifest.json", "run_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exception:
        raise Phase10BError(f"Could not read Phase 10B run manifest: {exception}") from exception
    if not isinstance(manifest, Mapping):
        raise Phase10BError("Phase 10B run manifest must be a JSON object.")
    if manifest.get("mode") == "preflight":
        return verify_preflight_bundle(root)
    if manifest.get("mode") == "pilot":
        return verify_pilot_bundle(root)
    raise Phase10BError("Phase 10B run manifest has an unsupported bundle mode.")
