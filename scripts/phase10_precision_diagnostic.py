#!/usr/bin/env python3
"""Validation-only Phase 10B.1 numerical precision and batch-sensitivity diagnostic.

This module is intentionally separate from the Phase 10B Grad-CAM acceptance gate.
It diagnoses six explicit inference conditions after a completed Phase 10B
preflight, without changing checkpoints, stored predictions, datasets, or CAM
policy.  No raw image is resolved unless it belongs to the frozen Validation
projection.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

import build_multi_model_intelligence as phase09b
import final_strategy_b_dataset as final_dataset
import generate_baseline_intelligence as phase08
import phase10_gradcam as phase10


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
EXPLAINABILITY_DIR = REPORTS_DIR / "explainability"
DEFAULT_APPROVAL_DIR = phase10.DEFAULT_APPROVAL_DIR
DEFAULT_DATA_ROOT = phase10.DATA_ROOT
DEFAULT_PREFLIGHT_DIR = phase10.DEFAULT_PREFLIGHT_OUTPUT_DIR
DEFAULT_FOCUSED_OUTPUT_DIR = EXPLAINABILITY_DIR / "phase10b1_precision_focused_v1"
DEFAULT_FULL_OUTPUT_DIR = EXPLAINABILITY_DIR / "phase10b1_precision_full_v1"

PHASE_VERSION = "neuroscope-phase10b1-numerical-precision-batch-sensitivity-v1"
SCHEMA_VERSION = "1.0"
INCOMPLETE_MARKER = ".incomplete_phase10b1_precision_diagnostic_bundle"
EXPECTED_VALIDATION_COUNT = 411
ORIGINAL_VALIDATION_BATCH_SIZE = 32
MAX_IMAGE_PIXELS = phase10.DEFAULT_MAX_IMAGE_PIXELS
STRICT_PARITY_TOLERANCE = phase10.PARITY_ABSOLUTE_TOLERANCE

FOCUSED_EXPERIMENT_ID = "E04"
FOCUSED_CANONICAL_SOURCE_PATH = "Training/meningioma_tumor/m (133).jpg"


@dataclass(frozen=True)
class DiagnosticCondition:
    """One explicitly approved numerical diagnostic inference condition."""

    identifier: str
    description: str
    autocast_fp16: bool
    batch_size: int
    gradients_enabled: bool


CONDITIONS: tuple[DiagnosticCondition, ...] = (
    DiagnosticCondition("A", "FP16 autocast, batch size 32, gradients disabled", True, 32, False),
    DiagnosticCondition("B", "FP16 autocast, batch size 1, gradients disabled", True, 1, False),
    DiagnosticCondition("C", "FP32, batch size 32, gradients disabled", False, 32, False),
    DiagnosticCondition("D", "FP32, batch size 1, gradients disabled", False, 1, False),
    DiagnosticCondition("E", "FP16 autocast, batch size 1, gradients enabled", True, 1, True),
    DiagnosticCondition("F", "FP32, batch size 1, gradients enabled", False, 1, True),
)
CONDITION_BY_ID = {condition.identifier: condition for condition in CONDITIONS}

CONDITION_COMPARISONS = (
    ("A", "B", "batch_size_sensitivity_under_amp"),
    ("A", "C", "precision_sensitivity_at_batch_32"),
    ("B", "D", "precision_sensitivity_at_batch_1"),
    ("B", "E", "gradient_enabled_execution_under_amp"),
    ("D", "F", "gradient_enabled_execution_under_fp32"),
    ("C", "D", "batch_size_sensitivity_under_fp32"),
)

DIAGNOSTIC_FIELDS = (
    "scope",
    "experiment_id",
    "architecture",
    "canonical_source_path",
    "case_id",
    "true_class_name",
    "true_class_index",
    "stored_predicted_class_name",
    "stored_predicted_class_index",
    "stored_is_correct",
    "predicted_class_matches_stored",
    "correctness_matches_stored",
    "within_strict_stored_probability_tolerance",
    *(f"stored_probability_{index}_{phase08.INDEX_TO_CLASS[index]}" for index in range(4)),
    "condition_id",
    "condition_description",
    "autocast_fp16",
    "gradients_enabled",
    "runtime_precision_mode",
    "batch_size",
    "batch_id",
    "batch_position",
    "batch_composition_id",
    "input_dtype",
    "model_parameter_dtype",
    "logits_dtype",
    "probabilities_dtype",
    "logits_require_grad",
    *(f"logit_{index}_{phase08.INDEX_TO_CLASS[index]}" for index in range(4)),
    *(f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}" for index in range(4)),
    "predicted_class_name",
    "predicted_class_index",
    "is_correct",
    "top_1_probability",
    "top_2_probability",
    "top_1_top_2_margin",
    "max_absolute_probability_difference_vs_stored",
    "l1_probability_difference_vs_stored",
    "condition_a_available",
    "max_absolute_probability_difference_vs_a",
    "l1_probability_difference_vs_a",
    "class_changed_relative_to_a",
    "condition_batch_runtime_seconds",
    "condition_batch_peak_allocated_gpu_bytes",
    "condition_batch_peak_reserved_gpu_bytes",
    "source_file_sha256",
    "decoded_pixel_sha256",
    "model_input_tensor_sha256",
)

BATCH_COMPOSITION_FIELDS = (
    "scope",
    "experiment_id",
    "condition_id",
    "batch_id",
    "batch_size",
    "batch_position",
    "batch_case_count",
    "batch_canonical_source_paths_json",
    "contains_focused_case",
)

COMPARISON_FIELDS = (
    "scope",
    "experiment_id",
    "architecture",
    "canonical_source_path",
    "case_id",
    "true_class_name",
    "true_class_index",
    "comparison_id",
    "comparison_description",
    "left_condition_id",
    "right_condition_id",
    "left_predicted_class_index",
    "right_predicted_class_index",
    "class_changed_between_conditions",
    "left_top_1_top_2_margin",
    "right_top_1_top_2_margin",
    "margin_difference_right_minus_left",
    "max_absolute_probability_difference",
    "l1_probability_difference",
)

MODEL_SUMMARY_FIELDS = (
    "experiment_id",
    "architecture",
    "condition_id",
    "sample_count",
    "class_flip_count_relative_to_a",
    "class_flip_rate_relative_to_a",
    "mean_max_absolute_probability_difference_vs_a",
    "median_max_absolute_probability_difference_vs_a",
    "p95_max_absolute_probability_difference_vs_a",
    "mean_l1_probability_difference_vs_a",
    "median_l1_probability_difference_vs_a",
)

CLASS_SUMMARY_FIELDS = (
    "experiment_id",
    "architecture",
    "condition_id",
    "true_class_name",
    "true_class_index",
    "sample_count",
    "class_flip_count_relative_to_a",
    "class_flip_rate_relative_to_a",
    "mean_max_absolute_probability_difference_vs_a",
    "median_max_absolute_probability_difference_vs_a",
    "mean_l1_probability_difference_vs_a",
)

DISTRIBUTION_FIELDS = (
    "experiment_id",
    "architecture",
    "condition_id",
    "metric",
    "sample_count",
    "minimum",
    "maximum",
    "mean",
    "median",
    "p95",
)

MARGIN_FLIP_FIELDS = (
    "experiment_id",
    "architecture",
    "condition_id",
    "flip_status_relative_to_a",
    "sample_count",
    "mean_condition_a_margin",
    "median_condition_a_margin",
    "mean_condition_margin",
    "median_condition_margin",
)


class PrecisionDiagnosticError(RuntimeError):
    """Raised when Phase 10B.1 scope, integrity, or output guarantees fail."""


@dataclass(frozen=True)
class DiagnosticInputs:
    """Validated source evidence required by either focused or full scope."""

    scope: str
    preflight_dir: Path
    preflight_verification: Mapping[str, Any]
    projection: phase10.ValidationProjection
    runs: tuple[phase10.ExperimentRun, ...]
    input_fingerprints: Mapping[str, Any]
    ordered_paths_by_experiment: Mapping[str, tuple[str, ...]]
    selected_paths_by_experiment: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True)
class DiagnosticExecution:
    """In-memory result of evaluating all six approved diagnostic conditions."""

    inputs: DiagnosticInputs
    rows: tuple[Mapping[str, Any], ...]
    batch_rows: tuple[Mapping[str, Any], ...]
    comparison_rows: tuple[Mapping[str, Any], ...]
    checkpoint_provenance: Mapping[str, Mapping[str, Any]]
    source_snapshot_before: Mapping[str, Any]
    source_snapshot_after: Mapping[str, Any]
    runtime_seconds: float


def utc_now() -> str:
    """Return an explicit UTC timestamp for diagnostic provenance."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def project_relative(path: Path) -> str:
    """Render paths without exposing a local absolute workstation path."""
    return phase10.project_relative(path)


def _require_scope(scope: str) -> str:
    if scope not in {"focused", "full"}:
        raise PrecisionDiagnosticError("Diagnostic scope must be focused or full.")
    return scope


def _require_cuda_device(device: torch.device) -> None:
    if device.type != "cuda":
        raise PrecisionDiagnosticError("Real Phase 10B.1 diagnostics require CUDA.")


def _json_read(path: Path, label: str) -> Mapping[str, Any]:
    checked = phase10.require_regular_file(path, label)
    try:
        payload = json.loads(checked.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exception:
        raise PrecisionDiagnosticError(f"Could not read {label}: {exception}") from exception
    if not isinstance(payload, Mapping):
        raise PrecisionDiagnosticError(f"{label} must contain a JSON object.")
    return payload


def _recorded_batch_size(run: phase10.ExperimentRun) -> int:
    training = run.config.get("training")
    if not isinstance(training, Mapping):
        raise PrecisionDiagnosticError(f"{run.spec.identifier} training_config lacks a training object.")
    value = training.get("batch_size")
    if isinstance(value, bool):
        raise PrecisionDiagnosticError(f"{run.spec.identifier} training batch_size is invalid.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exception:
        raise PrecisionDiagnosticError(f"{run.spec.identifier} training batch_size is invalid.") from exception
    if parsed != ORIGINAL_VALIDATION_BATCH_SIZE:
        raise PrecisionDiagnosticError(
            f"{run.spec.identifier} recorded batch_size is {parsed}, not the approved original validation batch size {ORIGINAL_VALIDATION_BATCH_SIZE}."
        )
    return parsed


def _preflight_reference(preflight_dir: Path) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Require an accepted prior Phase 10B preflight before precision diagnosis."""
    try:
        verification = phase10.verify_preflight_bundle(preflight_dir)
    except phase10.Phase10BError as exception:
        raise PrecisionDiagnosticError(str(exception)) from exception
    inputs = _json_read(Path(preflight_dir) / "input_fingerprints.json", "preflight input_fingerprints.json")
    return verification, inputs


def _current_input_fingerprints(
    projection: phase10.ValidationProjection,
    runs: Sequence[phase10.ExperimentRun],
) -> dict[str, Any]:
    return {
        "approval": {
            "approval_record": phase10.file_fingerprint(projection.approval_record_path, "approval_record.json"),
            "approved_manifest": phase10.file_fingerprint(projection.approved_manifest_path, "approved_final_split_manifest.csv"),
        },
        "experiments": {run.spec.identifier: dict(run.input_fingerprints) for run in runs},
        "preprocessing_fingerprint": phase10.preprocessing_fingerprint(),
    }


def prepare_diagnostic_inputs(
    scope: str,
    approval_dir: Path,
    data_root: Path,
    preflight_dir: Path,
) -> DiagnosticInputs:
    """Revalidate current Validation evidence against the accepted preflight bundle."""
    scope = _require_scope(scope)
    preflight_verification, preflight_inputs = _preflight_reference(preflight_dir)
    try:
        projection = phase10.load_validation_projection(
            approval_dir,
            expected_validation_count=EXPECTED_VALIDATION_COUNT,
            expected_bucket_counts=phase08.EXPECTED_BUCKET_COUNTS,
        )
    except phase10.Phase10BError as exception:
        raise PrecisionDiagnosticError(str(exception)) from exception

    registry = (
        (phase09b.SPEC_BY_ID[FOCUSED_EXPERIMENT_ID],)
        if scope == "focused"
        else phase09b.EXPERIMENT_REGISTRY
    )
    try:
        runs = tuple(
            phase10.load_experiment_run(
                spec,
                spec.default_training_dir,
                projection,
                data_root,
                expected_validation_count=EXPECTED_VALIDATION_COUNT,
            )
            for spec in registry
        )
        if scope == "full":
            phase10.validate_cross_run_alignment(runs, projection, expected_validation_count=EXPECTED_VALIDATION_COUNT)
    except phase10.Phase10BError as exception:
        raise PrecisionDiagnosticError(str(exception)) from exception
    for run in runs:
        _recorded_batch_size(run)

    current = _current_input_fingerprints(projection, runs)
    if preflight_inputs.get("approval") != current["approval"]:
        raise PrecisionDiagnosticError("Current approval artifacts differ from the accepted Phase 10B preflight.")
    previous_experiments = preflight_inputs.get("experiments")
    if not isinstance(previous_experiments, Mapping):
        raise PrecisionDiagnosticError("Accepted Phase 10B preflight lacks experiment fingerprints.")
    for run in runs:
        if previous_experiments.get(run.spec.identifier) != current["experiments"][run.spec.identifier]:
            raise PrecisionDiagnosticError(
                f"{run.spec.identifier} current immutable evidence differs from the accepted Phase 10B preflight."
            )
    if preflight_inputs.get("preprocessing_fingerprint") != current["preprocessing_fingerprint"]:
        raise PrecisionDiagnosticError("Current preprocessing contract differs from the accepted Phase 10B preflight.")

    ordered: dict[str, tuple[str, ...]] = {}
    selected: dict[str, tuple[str, ...]] = {}
    for run in runs:
        paths = tuple(sorted(str(record["canonical_source_path"]) for record in run.records))
        if len(paths) != EXPECTED_VALIDATION_COUNT or set(paths) != set(projection.validation_samples):
            raise PrecisionDiagnosticError(f"{run.spec.identifier} does not cover the frozen 411-case Validation projection.")
        ordered[run.spec.identifier] = paths
        if scope == "focused":
            if FOCUSED_CANONICAL_SOURCE_PATH not in set(paths):
                raise PrecisionDiagnosticError(
                    "The required E04 focused failing case is absent from approved Validation prediction evidence."
                )
            selected[run.spec.identifier] = (FOCUSED_CANONICAL_SOURCE_PATH,)
        else:
            selected[run.spec.identifier] = paths
    return DiagnosticInputs(
        scope=scope,
        preflight_dir=Path(preflight_dir).resolve(),
        preflight_verification=preflight_verification,
        projection=projection,
        runs=runs,
        input_fingerprints=current,
        ordered_paths_by_experiment=ordered,
        selected_paths_by_experiment=selected,
    )


def _source_snapshot_for_paths(
    projection: phase10.ValidationProjection,
    data_root: Path,
    paths: Sequence[str],
    *,
    maximum_pixels: int,
) -> dict[str, Any]:
    """Fingerprint only diagnostic Validation images in deterministic order."""
    digest = hashlib.sha256()
    unique_paths = tuple(sorted(set(paths)))
    for position, path in enumerate(unique_paths, start=1):
        try:
            loaded = phase10.load_validation_input(
                projection,
                data_root,
                path,
                maximum_pixels=maximum_pixels,
                row_number=position,
            )
        except phase10.Phase10BError as exception:
            raise PrecisionDiagnosticError(str(exception)) from exception
        digest.update(
            (
                f"{path}\t{loaded.source_file_sha256}\t{loaded.decoded_pixel_sha256}"
                f"\t{loaded.model_input_tensor_sha256}\n"
            ).encode("utf-8")
        )
    return {
        "scope": "approved_validation_diagnostic_paths_only",
        "file_count": len(unique_paths),
        "tree_sha256": digest.hexdigest(),
        "preprocessing_fingerprint": phase10.preprocessing_fingerprint(),
    }


def _batch_groups(
    ordered_paths: Sequence[str],
    selected_paths: Sequence[str],
    condition: DiagnosticCondition,
    scope: str,
) -> tuple[tuple[str, ...], ...]:
    """Construct original ordered 32-case batches or one-case diagnostic batches."""
    if condition.batch_size == ORIGINAL_VALIDATION_BATCH_SIZE:
        chunks = tuple(
            tuple(ordered_paths[offset:offset + ORIGINAL_VALIDATION_BATCH_SIZE])
            for offset in range(0, len(ordered_paths), ORIGINAL_VALIDATION_BATCH_SIZE)
        )
        if scope == "focused":
            target = selected_paths[0]
            matching = [chunk for chunk in chunks if target in chunk]
            if len(matching) != 1:
                raise PrecisionDiagnosticError("Focused case does not belong to exactly one reconstructed original batch.")
            return (matching[0],)
        return chunks
    if condition.batch_size != 1:
        raise PrecisionDiagnosticError("Phase 10B.1 defines only batch sizes 32 and 1.")
    return tuple((path,) for path in selected_paths)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _condition_precision_mode(condition: DiagnosticCondition, device: torch.device) -> str:
    if device.type == "cuda" and condition.autocast_fp16:
        return "cuda_fp16_autocast"
    if device.type == "cuda":
        return "cuda_fp32"
    return "cpu_fp32_synthetic_test_only"


def _dtype_name(value: Any) -> str:
    return str(getattr(value, "dtype", "unavailable")).replace("torch.", "")


def _run_condition_batch(
    model: nn.Module,
    run: phase10.ExperimentRun,
    inputs: DiagnosticInputs,
    data_root: Path,
    condition: DiagnosticCondition,
    batch_paths: Sequence[str],
    device: torch.device,
    *,
    batch_id: str,
    batch_position: int,
    maximum_pixels: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one explicit condition batch without backward or parameter updates."""
    records_by_path = {str(record["canonical_source_path"]): record for record in run.records}
    loaded: list[phase10.LoadedValidationInput] = []
    for position, path in enumerate(batch_paths, start=1):
        try:
            loaded.append(
                phase10.load_validation_input(
                    inputs.projection,
                    data_root,
                    path,
                    maximum_pixels=maximum_pixels,
                    row_number=position,
                )
            )
        except phase10.Phase10BError as exception:
            raise PrecisionDiagnosticError(str(exception)) from exception
    image_batch = torch.stack([item.tensor for item in loaded], dim=0).to(device, non_blocking=False)
    model.eval()
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(device)
    started = time.perf_counter()
    try:
        grad_context = torch.enable_grad() if condition.gradients_enabled else torch.no_grad()
        with grad_context:
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=bool(condition.autocast_fp16 and device.type == "cuda"),
            ):
                logits = model(image_batch)
        if not isinstance(logits, Tensor) or tuple(logits.shape) != (len(loaded), len(phase08.CLASS_NAMES)):
            raise PrecisionDiagnosticError(
                f"{run.spec.identifier} {condition.identifier} returned invalid logits shape {getattr(logits, 'shape', None)}."
            )
        if not torch.isfinite(logits).all().item():
            raise PrecisionDiagnosticError(f"{run.spec.identifier} {condition.identifier} produced non-finite logits.")
        probabilities = torch.softmax(logits.detach().float(), dim=1)
        if not torch.isfinite(probabilities).all().item():
            raise PrecisionDiagnosticError(f"{run.spec.identifier} {condition.identifier} produced non-finite probabilities.")
        predicted_indices = probabilities.argmax(dim=1).detach().cpu().tolist()
        probabilities_cpu = probabilities.detach().cpu().numpy()
        logits_cpu = logits.detach().float().cpu().numpy()
    finally:
        _synchronize(device)
        model.zero_grad(set_to_none=True)
    elapsed = time.perf_counter() - started
    peak_allocated = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    peak_reserved = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    parameter = next(model.parameters(), None)
    parameter_dtype = _dtype_name(parameter) if parameter is not None else "unavailable"
    batch_composition_id = f"{run.spec.identifier}:{condition.identifier}:{batch_position:03d}"
    batch_paths_json = json.dumps(list(batch_paths), ensure_ascii=False, separators=(",", ":"))
    rows: list[dict[str, Any]] = []
    for in_batch_position, (path, source, predicted_index, probability_values, logit_values) in enumerate(
        zip(batch_paths, loaded, predicted_indices, probabilities_cpu, logits_cpu), start=1
    ):
        stored = records_by_path[path]
        stored_probabilities = np.asarray(stored["probabilities"], dtype=np.float64)
        reproduced_probabilities = np.asarray(probability_values, dtype=np.float64)
        differences = np.abs(reproduced_probabilities - stored_probabilities)
        ordered_probabilities = np.sort(reproduced_probabilities)[::-1]
        if len(ordered_probabilities) != 4:
            raise PrecisionDiagnosticError("Diagnostic probability vector does not contain four classes.")
        rows.append(
            {
                "scope": inputs.scope,
                "experiment_id": run.spec.identifier,
                "architecture": run.spec.architecture,
                "canonical_source_path": path,
                "case_id": source.case_id,
                "true_class_name": stored["true_class_name"],
                "true_class_index": int(stored["true_class_index"]),
                "stored_predicted_class_name": stored["predicted_class_name"],
                "stored_predicted_class_index": int(stored["predicted_class_index"]),
                "stored_is_correct": bool(stored["is_correct"]),
                "predicted_class_matches_stored": int(predicted_index) == int(stored["predicted_class_index"]),
                "correctness_matches_stored": (int(predicted_index) == int(stored["true_class_index"])) == bool(stored["is_correct"]),
                "within_strict_stored_probability_tolerance": bool(float(differences.max()) <= STRICT_PARITY_TOLERANCE),
                **{
                    f"stored_probability_{index}_{phase08.INDEX_TO_CLASS[index]}": float(stored_probabilities[index])
                    for index in range(4)
                },
                "condition_id": condition.identifier,
                "condition_description": condition.description,
                "autocast_fp16": condition.autocast_fp16,
                "gradients_enabled": condition.gradients_enabled,
                "runtime_precision_mode": _condition_precision_mode(condition, device),
                "batch_size": condition.batch_size,
                "batch_id": batch_id,
                "batch_position": in_batch_position,
                "batch_composition_id": batch_composition_id,
                "input_dtype": _dtype_name(image_batch),
                "model_parameter_dtype": parameter_dtype,
                "logits_dtype": _dtype_name(logits),
                "probabilities_dtype": _dtype_name(probabilities),
                "logits_require_grad": bool(logits.requires_grad),
                **{f"logit_{index}_{phase08.INDEX_TO_CLASS[index]}": float(logit_values[index]) for index in range(4)},
                **{f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}": float(reproduced_probabilities[index]) for index in range(4)},
                "predicted_class_name": phase08.INDEX_TO_CLASS[int(predicted_index)],
                "predicted_class_index": int(predicted_index),
                "is_correct": int(predicted_index) == int(stored["true_class_index"]),
                "top_1_probability": float(ordered_probabilities[0]),
                "top_2_probability": float(ordered_probabilities[1]),
                "top_1_top_2_margin": float(ordered_probabilities[0] - ordered_probabilities[1]),
                "max_absolute_probability_difference_vs_stored": float(differences.max()),
                "l1_probability_difference_vs_stored": float(differences.sum()),
                "condition_a_available": False,
                "max_absolute_probability_difference_vs_a": None,
                "l1_probability_difference_vs_a": None,
                "class_changed_relative_to_a": None,
                "condition_batch_runtime_seconds": elapsed,
                "condition_batch_peak_allocated_gpu_bytes": peak_allocated,
                "condition_batch_peak_reserved_gpu_bytes": peak_reserved,
                "source_file_sha256": source.source_file_sha256,
                "decoded_pixel_sha256": source.decoded_pixel_sha256,
                "model_input_tensor_sha256": source.model_input_tensor_sha256,
            }
        )
    composition = {
        "scope": inputs.scope,
        "experiment_id": run.spec.identifier,
        "condition_id": condition.identifier,
        "batch_id": batch_id,
        "batch_size": condition.batch_size,
        "batch_position": batch_position,
        "batch_case_count": len(batch_paths),
        "batch_canonical_source_paths_json": batch_paths_json,
        "contains_focused_case": FOCUSED_CANONICAL_SOURCE_PATH in set(batch_paths),
    }
    model.zero_grad(set_to_none=True)
    del image_batch
    return rows, composition



def _annotate_condition_a(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Add independent condition-A differences without changing any numerical policy."""
    baseline_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        if row["condition_id"] == "A":
            key = (str(row["experiment_id"]), str(row["canonical_source_path"]))
            if key in baseline_by_key:
                raise PrecisionDiagnosticError("Diagnostic condition A contains duplicate case records.")
            baseline_by_key[key] = row
    annotated: list[dict[str, Any]] = []
    for original in rows:
        row = dict(original)
        key = (str(row["experiment_id"]), str(row["canonical_source_path"]))
        baseline = baseline_by_key.get(key)
        if baseline is None:
            raise PrecisionDiagnosticError("Every diagnostic case must have a condition A reference.")
        baseline_probabilities = np.asarray(
            [baseline[f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}"] for index in range(4)], dtype=np.float64
        )
        current_probabilities = np.asarray(
            [row[f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}"] for index in range(4)], dtype=np.float64
        )
        differences = np.abs(current_probabilities - baseline_probabilities)
        row["condition_a_available"] = True
        row["max_absolute_probability_difference_vs_a"] = float(differences.max())
        row["l1_probability_difference_vs_a"] = float(differences.sum())
        row["class_changed_relative_to_a"] = int(row["predicted_class_index"]) != int(baseline["predicted_class_index"])
        annotated.append(row)
    return annotated


def build_condition_comparisons(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build the six approved pairwise condition comparisons independently."""
    by_key = {
        (str(row["experiment_id"]), str(row["canonical_source_path"]), str(row["condition_id"])): row
        for row in rows
    }
    result: list[dict[str, Any]] = []
    case_keys = sorted({(str(row["experiment_id"]), str(row["canonical_source_path"])) for row in rows})
    for experiment_id, path in case_keys:
        for left_id, right_id, description in CONDITION_COMPARISONS:
            left = by_key.get((experiment_id, path, left_id))
            right = by_key.get((experiment_id, path, right_id))
            if left is None or right is None:
                raise PrecisionDiagnosticError(
                    f"Missing required diagnostic comparison condition {left_id}/{right_id} for {experiment_id} {path}."
                )
            left_probabilities = np.asarray(
                [left[f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}"] for index in range(4)], dtype=np.float64
            )
            right_probabilities = np.asarray(
                [right[f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}"] for index in range(4)], dtype=np.float64
            )
            differences = np.abs(left_probabilities - right_probabilities)
            result.append(
                {
                    "scope": left["scope"],
                    "experiment_id": experiment_id,
                    "architecture": left["architecture"],
                    "canonical_source_path": path,
                    "case_id": left["case_id"],
                    "true_class_name": left["true_class_name"],
                    "true_class_index": left["true_class_index"],
                    "comparison_id": f"{left_id}_vs_{right_id}",
                    "comparison_description": description,
                    "left_condition_id": left_id,
                    "right_condition_id": right_id,
                    "left_predicted_class_index": left["predicted_class_index"],
                    "right_predicted_class_index": right["predicted_class_index"],
                    "class_changed_between_conditions": int(left["predicted_class_index"]) != int(right["predicted_class_index"]),
                    "left_top_1_top_2_margin": left["top_1_top_2_margin"],
                    "right_top_1_top_2_margin": right["top_1_top_2_margin"],
                    "margin_difference_right_minus_left": float(right["top_1_top_2_margin"]) - float(left["top_1_top_2_margin"]),
                    "max_absolute_probability_difference": float(differences.max()),
                    "l1_probability_difference": float(differences.sum()),
                }
            )
    return result


def _release_model(model: nn.Module, device: torch.device) -> None:
    model.to("cpu")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def execute_diagnostic(
    inputs: DiagnosticInputs,
    data_root: Path,
    device: torch.device,
    *,
    maximum_pixels: int = MAX_IMAGE_PIXELS,
    model_loader: Any | None = None,
    full_execution_approved: bool = False,
) -> DiagnosticExecution:
    """Run all six conditions for focused E04 or full E00–E04 scope.

    No backward pass occurs in gradient-enabled conditions.  The failed Phase 10B
    pilot observed a class change before its Grad-CAM backward pass, so this
    isolates whether autograd-enabled forward execution changes outputs while
    leaving parameters and optimizer state untouched.
    """
    _require_scope(inputs.scope)
    if inputs.scope == "full" and not full_execution_approved:
        raise PrecisionDiagnosticError(
            "Full Phase 10B.1 execution requires an explicit approval flag from the caller."
        )
    started = time.perf_counter()
    all_diagnostic_path_set = {
        path
        for paths in inputs.selected_paths_by_experiment.values()
        for path in paths
    }
    if inputs.scope == "focused":
        for run in inputs.runs:
            all_diagnostic_path_set.update(
                _batch_groups(
                    inputs.ordered_paths_by_experiment[run.spec.identifier],
                    inputs.selected_paths_by_experiment[run.spec.identifier],
                    CONDITION_BY_ID["A"],
                    "focused",
                )[0]
            )
    all_diagnostic_paths = sorted(all_diagnostic_path_set)
    source_before = _source_snapshot_for_paths(
        inputs.projection,
        data_root,
        all_diagnostic_paths,
        maximum_pixels=maximum_pixels,
    )
    all_rows: list[dict[str, Any]] = []
    all_batches: list[dict[str, Any]] = []
    provenance: dict[str, Mapping[str, Any]] = {}
    loader = model_loader or phase10.load_verified_model

    for run in inputs.runs:
        try:
            model, _, checkpoint_provenance = loader(run, device)
        except phase10.Phase10BError as exception:
            raise PrecisionDiagnosticError(str(exception)) from exception
        provenance[run.spec.identifier] = checkpoint_provenance
        try:
            ordered_paths = inputs.ordered_paths_by_experiment[run.spec.identifier]
            selected_paths = inputs.selected_paths_by_experiment[run.spec.identifier]
            for condition in CONDITIONS:
                groups = _batch_groups(ordered_paths, selected_paths, condition, inputs.scope)
                for position, batch_paths in enumerate(groups, start=1):
                    batch_id = f"{run.spec.identifier}:{condition.identifier}:{position:03d}"
                    batch_rows, composition = _run_condition_batch(
                        model,
                        run,
                        inputs,
                        data_root,
                        condition,
                        batch_paths,
                        device,
                        batch_id=batch_id,
                        batch_position=position,
                        maximum_pixels=maximum_pixels,
                    )
                    if inputs.scope == "focused":
                        # A and C compute the original 32-image batch, but the
                        # diagnostic records only the approved focused case. The
                        # complete batch composition is retained separately.
                        batch_rows = [
                            row for row in batch_rows
                            if row["canonical_source_path"] == FOCUSED_CANONICAL_SOURCE_PATH
                        ]
                    all_rows.extend(batch_rows)
                    all_batches.append(composition)
        finally:
            _release_model(model, device)

    annotated = _annotate_condition_a(all_rows)
    comparisons = build_condition_comparisons(annotated)
    expected_case_count = 1 if inputs.scope == "focused" else EXPECTED_VALIDATION_COUNT
    expected_rows = expected_case_count * len(inputs.runs) * len(CONDITIONS)
    if len(annotated) != expected_rows:
        raise PrecisionDiagnosticError(
            f"Diagnostic output coverage is incomplete: expected={expected_rows}, found={len(annotated)}."
        )
    source_after = _source_snapshot_for_paths(
        inputs.projection,
        data_root,
        all_diagnostic_paths,
        maximum_pixels=maximum_pixels,
    )
    if source_before != source_after:
        raise PrecisionDiagnosticError("Approved Validation diagnostic source inputs changed during execution.")
    return DiagnosticExecution(
        inputs=inputs,
        rows=tuple(sorted(annotated, key=lambda row: (row["experiment_id"], row["canonical_source_path"], row["condition_id"]))),
        batch_rows=tuple(sorted(all_batches, key=lambda row: (row["experiment_id"], row["condition_id"], int(row["batch_position"])))),
        comparison_rows=tuple(sorted(comparisons, key=lambda row: (row["experiment_id"], row["canonical_source_path"], row["comparison_id"]))),
        checkpoint_provenance=provenance,
        source_snapshot_before=source_before,
        source_snapshot_after=source_after,
        runtime_seconds=time.perf_counter() - started,
    )



def _finite_values(rows: Sequence[Mapping[str, Any]], field: str) -> np.ndarray:
    values = np.asarray([float(row[field]) for row in rows if row.get(field) is not None], dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise PrecisionDiagnosticError(f"Diagnostic field {field} lacks finite values.")
    return values


def _distribution(values: np.ndarray) -> dict[str, float]:
    return {
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
    }


def full_scope_summaries(execution: DiagnosticExecution) -> dict[str, list[dict[str, Any]]]:
    """Build descriptive full-scope summaries only; no model selection is performed."""
    if execution.inputs.scope != "full":
        raise PrecisionDiagnosticError("Full-scope summary outputs are unavailable for focused diagnostics.")
    rows = execution.rows
    model_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    probability_rows: list[dict[str, Any]] = []
    margin_rows: list[dict[str, Any]] = []
    by_model_condition: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    by_model_condition_class: dict[tuple[str, str, str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (str(row["experiment_id"]), str(row["condition_id"]))
        by_model_condition[key].append(row)
        by_model_condition_class[
            (str(row["experiment_id"]), str(row["condition_id"]), str(row["true_class_name"]), int(row["true_class_index"]))
        ].append(row)
    for (experiment_id, condition_id), values in sorted(by_model_condition.items()):
        max_differences = _finite_values(values, "max_absolute_probability_difference_vs_a")
        l1_differences = _finite_values(values, "l1_probability_difference_vs_a")
        flips = sum(bool(row["class_changed_relative_to_a"]) for row in values)
        architecture = str(values[0]["architecture"])
        model_rows.append(
            {
                "experiment_id": experiment_id,
                "architecture": architecture,
                "condition_id": condition_id,
                "sample_count": len(values),
                "class_flip_count_relative_to_a": flips,
                "class_flip_rate_relative_to_a": flips / len(values),
                "mean_max_absolute_probability_difference_vs_a": float(np.mean(max_differences)),
                "median_max_absolute_probability_difference_vs_a": float(np.median(max_differences)),
                "p95_max_absolute_probability_difference_vs_a": float(np.percentile(max_differences, 95)),
                "mean_l1_probability_difference_vs_a": float(np.mean(l1_differences)),
                "median_l1_probability_difference_vs_a": float(np.median(l1_differences)),
            }
        )
        for metric, metric_values in (
            ("max_absolute_probability_difference_vs_a", max_differences),
            ("l1_probability_difference_vs_a", l1_differences),
        ):
            probability_rows.append(
                {
                    "experiment_id": experiment_id,
                    "architecture": architecture,
                    "condition_id": condition_id,
                    "sample_count": len(values),
                    **_distribution(metric_values),
                    "metric": metric,
                }
            )
        baseline_by_path = {
            str(row["canonical_source_path"]): row
            for row in rows
            if row["experiment_id"] == experiment_id and row["condition_id"] == "A"
        }
        for flip_status in (False, True):
            group = [row for row in values if bool(row["class_changed_relative_to_a"]) is flip_status]
            if not group:
                continue
            base_margins = np.asarray(
                [float(baseline_by_path[str(row["canonical_source_path"])]["top_1_top_2_margin"]) for row in group],
                dtype=float,
            )
            current_margins = _finite_values(group, "top_1_top_2_margin")
            margin_rows.append(
                {
                    "experiment_id": experiment_id,
                    "architecture": architecture,
                    "condition_id": condition_id,
                    "flip_status_relative_to_a": "class_flip" if flip_status else "no_class_flip",
                    "sample_count": len(group),
                    "mean_condition_a_margin": float(np.mean(base_margins)),
                    "median_condition_a_margin": float(np.median(base_margins)),
                    "mean_condition_margin": float(np.mean(current_margins)),
                    "median_condition_margin": float(np.median(current_margins)),
                }
            )
    for (experiment_id, condition_id, class_name, class_index), values in sorted(by_model_condition_class.items()):
        max_differences = _finite_values(values, "max_absolute_probability_difference_vs_a")
        l1_differences = _finite_values(values, "l1_probability_difference_vs_a")
        flips = sum(bool(row["class_changed_relative_to_a"]) for row in values)
        class_rows.append(
            {
                "experiment_id": experiment_id,
                "architecture": str(values[0]["architecture"]),
                "condition_id": condition_id,
                "true_class_name": class_name,
                "true_class_index": class_index,
                "sample_count": len(values),
                "class_flip_count_relative_to_a": flips,
                "class_flip_rate_relative_to_a": flips / len(values),
                "mean_max_absolute_probability_difference_vs_a": float(np.mean(max_differences)),
                "median_max_absolute_probability_difference_vs_a": float(np.median(max_differences)),
                "mean_l1_probability_difference_vs_a": float(np.mean(l1_differences)),
            }
        )
    return {
        "model_summary": model_rows,
        "class_summary": class_rows,
        "probability_distributions": probability_rows,
        "margin_flip_analysis": margin_rows,
    }


def _import_pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exception:  # pragma: no cover - dependency configuration.
        raise PrecisionDiagnosticError("Matplotlib is required for full-scope compact diagnostic figures.") from exception
    return plt


def _write_figure(figure: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    figure.tight_layout()
    figure.savefig(temporary, format="png", dpi=180, bbox_inches="tight", facecolor="white")
    temporary.replace(path)


def create_full_scope_figures(staging: Path, summaries: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    """Create compact descriptive figures for full scope only."""
    plt = _import_pyplot()
    figures_dir = staging / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    model_rows = list(summaries["model_summary"])
    labels = [f"{row['experiment_id']}:{row['condition_id']}" for row in model_rows]
    flip_rates = [float(row["class_flip_rate_relative_to_a"]) for row in model_rows]
    figure, axis = plt.subplots(figsize=(11, 4.8))
    axis.bar(range(len(labels)), flip_rates, color="#0f766e")
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Class-flip rate versus A")
    axis.set_title("Phase 10B.1 class-flip rates by model and condition")
    axis.grid(axis="y", alpha=0.25)
    flip_path = figures_dir / "class_flip_rates.png"
    _write_figure(figure, flip_path)
    plt.close(figure)
    paths.append(f"figures/{flip_path.name}")

    distribution_rows = [row for row in summaries["probability_distributions"] if row["metric"] == "max_absolute_probability_difference_vs_a"]
    labels = [f"{row['experiment_id']}:{row['condition_id']}" for row in distribution_rows]
    medians = [float(row["median"]) for row in distribution_rows]
    p95s = [float(row["p95"]) for row in distribution_rows]
    figure, axis = plt.subplots(figsize=(11, 4.8))
    positions = np.arange(len(labels))
    axis.bar(positions, medians, label="Median", color="#2563eb")
    axis.scatter(positions, p95s, label="P95", color="#b42318", zorder=3)
    axis.set_xticks(positions, labels, rotation=45, ha="right")
    axis.set_ylabel("Maximum absolute probability difference versus A")
    axis.set_title("Phase 10B.1 probability-difference distribution summaries")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    probability_path = figures_dir / "probability_difference_summaries.png"
    _write_figure(figure, probability_path)
    plt.close(figure)
    paths.append(f"figures/{probability_path.name}")

    margin_rows = list(summaries["margin_flip_analysis"])
    figure, axis = plt.subplots(figsize=(10.5, 4.8))
    colors = {"no_class_flip": "#0f766e", "class_flip": "#b42318"}
    for row in margin_rows:
        axis.scatter(
            float(row["median_condition_a_margin"]),
            float(row["median_condition_margin"]),
            color=colors[str(row["flip_status_relative_to_a"])],
            label=str(row["flip_status_relative_to_a"]),
            alpha=0.8,
        )
    handles, labels_seen = axis.get_legend_handles_labels()
    unique = dict(zip(labels_seen, handles))
    axis.legend(unique.values(), unique.keys())
    axis.set_xlabel("Median condition-A top-1/top-2 margin")
    axis.set_ylabel("Median current-condition top-1/top-2 margin")
    axis.set_title("Phase 10B.1 margin summaries by class-flip status")
    axis.grid(alpha=0.25)
    margin_path = figures_dir / "margin_flip_analysis.png"
    _write_figure(figure, margin_path)
    plt.close(figure)
    paths.append(f"figures/{margin_path.name}")
    return paths



def _write_bytes_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _write_bytes_atomic(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n")


def _write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def _copy_tree_create_only(source: Path, destination: Path) -> None:
    if source.is_symlink():
        raise PrecisionDiagnosticError(f"Staged diagnostic output may not be a symlink: {source}")
    if source.is_dir():
        try:
            destination.mkdir()
        except FileExistsError as exception:
            raise PrecisionDiagnosticError(f"Diagnostic output child exists: {destination}") from exception
        for child in sorted(source.iterdir(), key=lambda item: item.name):
            _copy_tree_create_only(child, destination / child.name)
        return
    if not source.is_file():
        raise PrecisionDiagnosticError(f"Staged diagnostic output is not regular: {source}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(destination, flags, 0o644)
    except FileExistsError as exception:
        raise PrecisionDiagnosticError(f"Diagnostic output child exists: {destination}") from exception
    with source.open("rb") as input_stream, os.fdopen(descriptor, "wb", closefd=True) as output_stream:
        while chunk := input_stream.read(1024 * 1024):
            output_stream.write(chunk)
        output_stream.flush()
        os.fsync(output_stream.fileno())


def publish_staged_bundle(staging: Path, output_dir: Path) -> Path:
    """Publish a completed create-only diagnostic bundle."""
    output = Path(output_dir)
    if output.exists():
        raise PrecisionDiagnosticError(f"Refusing to overwrite existing diagnostic output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.mkdir()
    except FileExistsError as exception:
        raise PrecisionDiagnosticError(f"Diagnostic output appeared during publication: {output}") from exception
    marker = output / INCOMPLETE_MARKER
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(marker, flags, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8", closefd=True) as handle:
        handle.write("Phase 10B.1 precision diagnostic publication incomplete\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        for child in sorted(staging.iterdir(), key=lambda item: item.name):
            _copy_tree_create_only(child, output / child.name)
        marker.unlink()
        return output
    except Exception:
        # Keep the marker and any safely copied diagnostics rather than silently
        # replacing a partial research record.
        raise


def _output_fingerprints(root: Path, *, excluded_names: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_dir() or path.name in excluded_names:
            continue
        if path.is_symlink() or not path.is_file():
            raise PrecisionDiagnosticError(f"Diagnostic output contains an unsafe file: {path}")
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": phase10.sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return rows


def _diagnostic_manifest(execution: DiagnosticExecution, *, status: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "status": status,
        "generated_at_utc": utc_now(),
        "scope": execution.inputs.scope,
        "validation_only": True,
        "preflight_bundle": project_relative(execution.inputs.preflight_dir),
        "preflight_verification": dict(execution.inputs.preflight_verification),
        "approved_validation_case_count": EXPECTED_VALIDATION_COUNT,
        "focused_case": FOCUSED_CANONICAL_SOURCE_PATH if execution.inputs.scope == "focused" else None,
        "conditions": [asdict(condition) for condition in CONDITIONS],
        "condition_comparisons": [
            {"left": left, "right": right, "description": description}
            for left, right, description in CONDITION_COMPARISONS
        ],
        "original_validation_batch_size": ORIGINAL_VALIDATION_BATCH_SIZE,
        "input_fingerprints": dict(execution.inputs.input_fingerprints),
        "environment": {
            **phase10.runtime_versions(),
            "device": "cuda" if torch.cuda.is_available() else "unavailable",
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "safety": {
            "test_prediction_artifacts_loaded": False,
            "test_images_resolved_decoded_or_inferred": False,
            "checkpoint_modified": False,
            "model_parameters_updated": False,
            "optimizer_state_loaded_or_updated": False,
            "stored_predictions_modified": False,
            "dataset_assignments_modified": False,
            "tolerance_relaxed": False,
            "failing_case_excluded": False,
            "final_model_selected": False,
            "gradcam_acceptance_policy_modified": False,
        },
    }


def _focused_case_report(execution: DiagnosticExecution) -> dict[str, Any]:
    if execution.inputs.scope != "focused":
        raise PrecisionDiagnosticError("Focused report requested for non-focused execution.")
    rows = [dict(row) for row in execution.rows if row["canonical_source_path"] == FOCUSED_CANONICAL_SOURCE_PATH]
    if len(rows) != len(CONDITIONS):
        raise PrecisionDiagnosticError("Focused diagnostic does not contain all six conditions for the required case.")
    return {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "scope": "focused",
        "experiment_id": FOCUSED_EXPERIMENT_ID,
        "canonical_source_path": FOCUSED_CANONICAL_SOURCE_PATH,
        "condition_records": rows,
        "comparisons": [dict(row) for row in execution.comparison_rows],
        "batch_compositions": [dict(row) for row in execution.batch_rows],
        "interpretation_boundary": [
            "This diagnostic measures numerical precision, batch composition, and autograd-enabled forward sensitivity only.",
            "It does not alter the Phase 10B Grad-CAM acceptance gate or establish a replacement precision policy.",
            "It does not establish clinical correctness, model reasoning, or a final model selection.",
        ],
    }


def _read_csv_exact(path: Path, fields: Sequence[str], label: str) -> list[dict[str, str]]:
    try:
        return phase08.read_csv_exact(path, fields, label)
    except phase08.BaselineIntelligenceError as exception:
        raise PrecisionDiagnosticError(str(exception)) from exception


def verify_diagnostic_bundle(output_dir: Path) -> dict[str, Any]:
    """Verify a completed diagnostic bundle without loading models or raw images."""
    root = Path(output_dir)
    if root.is_symlink() or not root.is_dir():
        raise PrecisionDiagnosticError(f"Diagnostic output directory is missing or unsafe: {root}")
    root = root.resolve()
    if (root / INCOMPLETE_MARKER).exists():
        raise PrecisionDiagnosticError("Diagnostic bundle is incomplete and cannot be accepted.")
    manifest = _json_read(root / "run_manifest.json", "run_manifest.json")
    summary = _json_read(root / "final_summary.json", "final_summary.json")
    scope = _require_scope(str(manifest.get("scope")))
    if summary.get("status") != "completed_validation_only_precision_diagnostic":
        raise PrecisionDiagnosticError("Diagnostic final summary is not completed.")
    rows = _read_csv_exact(root / "diagnostic_records.csv", DIAGNOSTIC_FIELDS, "diagnostic_records.csv")
    batch_rows = _read_csv_exact(root / "batch_compositions.csv", BATCH_COMPOSITION_FIELDS, "batch_compositions.csv")
    comparison_rows = _read_csv_exact(root / "condition_comparisons.csv", COMPARISON_FIELDS, "condition_comparisons.csv")
    expected_experiments = (FOCUSED_EXPERIMENT_ID,) if scope == "focused" else tuple(spec.identifier for spec in phase09b.EXPERIMENT_REGISTRY)
    expected_cases = 1 if scope == "focused" else EXPECTED_VALIDATION_COUNT
    expected_rows = len(expected_experiments) * expected_cases * len(CONDITIONS)
    if len(rows) != expected_rows:
        raise PrecisionDiagnosticError(f"Diagnostic record coverage mismatch: expected={expected_rows}, found={len(rows)}.")
    expected_comparisons = len(expected_experiments) * expected_cases * len(CONDITION_COMPARISONS)
    if len(comparison_rows) != expected_comparisons:
        raise PrecisionDiagnosticError("Diagnostic comparison coverage is incomplete.")
    condition_keys = {(row["experiment_id"], row["canonical_source_path"], row["condition_id"]) for row in rows}
    if len(condition_keys) != len(rows):
        raise PrecisionDiagnosticError("Diagnostic records repeat a model/case/condition key.")
    if {row["condition_id"] for row in rows} != set(CONDITION_BY_ID):
        raise PrecisionDiagnosticError("Diagnostic records do not contain all six approved conditions.")
    if scope == "focused":
        if {row["experiment_id"] for row in rows} != {FOCUSED_EXPERIMENT_ID} or {row["canonical_source_path"] for row in rows} != {FOCUSED_CANONICAL_SOURCE_PATH}:
            raise PrecisionDiagnosticError("Focused diagnostic contains an unapproved model or case.")
        if not any(int(row["batch_case_count"]) == ORIGINAL_VALIDATION_BATCH_SIZE for row in batch_rows):
            raise PrecisionDiagnosticError("Focused diagnostic does not retain an original 32-case batch composition.")
        _json_read(root / "focused_case_report.json", "focused_case_report.json")
    else:
        for filename, fields in (
            ("model_condition_summary.csv", MODEL_SUMMARY_FIELDS),
            ("class_condition_summary.csv", CLASS_SUMMARY_FIELDS),
            ("probability_difference_distributions.csv", DISTRIBUTION_FIELDS),
            ("margin_flip_analysis.csv", MARGIN_FLIP_FIELDS),
        ):
            _read_csv_exact(root / filename, fields, filename)
        figures = root / "figures"
        if figures.is_symlink() or not figures.is_dir() or not any(figures.iterdir()):
            raise PrecisionDiagnosticError("Full diagnostic lacks compact figures.")
    provenance_dir = root / "checkpoint_provenance"
    expected_provenance = {f"{identifier}.json" for identifier in expected_experiments}
    if provenance_dir.is_symlink() or not provenance_dir.is_dir() or {path.name for path in provenance_dir.iterdir()} != expected_provenance:
        raise PrecisionDiagnosticError("Diagnostic checkpoint provenance does not match the requested scope.")
    fingerprint_payload = _json_read(root / "output_asset_fingerprints.json", "output_asset_fingerprints.json")
    expected_files = fingerprint_payload.get("files")
    if not isinstance(expected_files, list):
        raise PrecisionDiagnosticError("Diagnostic output fingerprints have an invalid schema.")
    actual_files = _output_fingerprints(root, excluded_names={"output_asset_fingerprints.json"})
    if expected_files != actual_files:
        raise PrecisionDiagnosticError("Diagnostic output fingerprints do not match the completed bundle.")
    return {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "completed_diagnostic_bundle_verified": True,
        "scope": scope,
        "diagnostic_record_count": len(rows),
        "comparison_record_count": len(comparison_rows),
        "batch_composition_count": len(batch_rows),
        "output_artifact_fingerprints_verified": True,
        "test_prediction_artifacts_loaded": False,
        "test_images_decoded_or_inferred": False,
    }



def write_diagnostic_bundle(execution: DiagnosticExecution, output_dir: Path) -> Path:
    """Write one complete create-only focused or full diagnostic bundle."""
    output = Path(output_dir)
    if output.exists():
        raise PrecisionDiagnosticError(f"Refusing to overwrite existing diagnostic output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".phase10b1_precision_", dir=output.parent))
    try:
        _write_json(staging / "run_manifest.json", _diagnostic_manifest(execution, status="generating"))
        _write_json(staging / "environment.json", _diagnostic_manifest(execution, status="generating")["environment"])
        _write_json(staging / "input_fingerprints.json", dict(execution.inputs.input_fingerprints))
        _write_json(staging / "source_snapshot_before.json", dict(execution.source_snapshot_before))
        _write_json(staging / "source_snapshot_after.json", dict(execution.source_snapshot_after))
        (staging / "checkpoint_provenance").mkdir()
        for identifier, provenance in sorted(execution.checkpoint_provenance.items()):
            _write_json(staging / "checkpoint_provenance" / f"{identifier}.json", provenance)
        _write_csv(staging / "diagnostic_records.csv", DIAGNOSTIC_FIELDS, execution.rows)
        _write_csv(staging / "batch_compositions.csv", BATCH_COMPOSITION_FIELDS, execution.batch_rows)
        _write_csv(staging / "condition_comparisons.csv", COMPARISON_FIELDS, execution.comparison_rows)
        outputs: dict[str, Any] = {
            "diagnostic_records": "diagnostic_records.csv",
            "batch_compositions": "batch_compositions.csv",
            "condition_comparisons": "condition_comparisons.csv",
            "checkpoint_provenance": "checkpoint_provenance/",
        }
        if execution.inputs.scope == "focused":
            _write_json(staging / "focused_case_report.json", _focused_case_report(execution))
            outputs["focused_case_report"] = "focused_case_report.json"
        else:
            summaries = full_scope_summaries(execution)
            _write_csv(staging / "model_condition_summary.csv", MODEL_SUMMARY_FIELDS, summaries["model_summary"])
            _write_csv(staging / "class_condition_summary.csv", CLASS_SUMMARY_FIELDS, summaries["class_summary"])
            _write_csv(
                staging / "probability_difference_distributions.csv",
                DISTRIBUTION_FIELDS,
                summaries["probability_distributions"],
            )
            _write_csv(staging / "margin_flip_analysis.csv", MARGIN_FLIP_FIELDS, summaries["margin_flip_analysis"])
            outputs.update(
                {
                    "model_condition_summary": "model_condition_summary.csv",
                    "class_condition_summary": "class_condition_summary.csv",
                    "probability_difference_distributions": "probability_difference_distributions.csv",
                    "margin_flip_analysis": "margin_flip_analysis.csv",
                    "figures": create_full_scope_figures(staging, summaries),
                }
            )
        summary = {
            "schema_version": SCHEMA_VERSION,
            "phase_version": PHASE_VERSION,
            "status": "completed_validation_only_precision_diagnostic",
            "scope": execution.inputs.scope,
            "validation_only": True,
            "experiment_ids": [run.spec.identifier for run in execution.inputs.runs],
            "diagnostic_record_count": len(execution.rows),
            "comparison_record_count": len(execution.comparison_rows),
            "batch_composition_count": len(execution.batch_rows),
            "runtime_seconds": execution.runtime_seconds,
            "source_identity_unchanged": execution.source_snapshot_before == execution.source_snapshot_after,
            "strict_condition_a_parity_policy": {
                "maximum_absolute_probability_difference_tolerance": STRICT_PARITY_TOLERANCE,
                "tolerance_relaxed": False,
                "condition_a_records_within_strict_tolerance": sum(
                    bool(float(row["max_absolute_probability_difference_vs_stored"]) <= STRICT_PARITY_TOLERANCE)
                    for row in execution.rows
                    if row["condition_id"] == "A"
                ),
                "condition_a_stored_predicted_class_agreement_count": sum(
                    bool(row["predicted_class_matches_stored"])
                    for row in execution.rows
                    if row["condition_id"] == "A"
                ),
                "condition_a_stored_correctness_agreement_count": sum(
                    bool(row["correctness_matches_stored"])
                    for row in execution.rows
                    if row["condition_id"] == "A"
                ),
                "condition_a_record_count": sum(1 for row in execution.rows if row["condition_id"] == "A"),
            },
            "outputs": outputs,
            "limitations": [
                "This diagnostic measures numerical precision, batch composition, and autograd-enabled forward sensitivity only.",
                "It does not alter the existing Phase 10B Grad-CAM acceptance gate or establish a replacement precision policy.",
                "Gradient-enabled conditions perform no backward pass, optimizer step, or parameter update because the reported pilot discrepancy occurred before Grad-CAM backward propagation.",
                "No Test prediction artifact or Test image is loaded, decoded, or inferred.",
                "No final model selection or clinical claim is produced.",
            ],
            "safety": _diagnostic_manifest(execution, status="completed")["safety"],
        }
        _write_json(staging / "final_summary.json", summary)
        _write_json(staging / "run_manifest.json", _diagnostic_manifest(execution, status="completed"))
        _write_json(
            staging / "output_asset_fingerprints.json",
            {
                "schema_version": SCHEMA_VERSION,
                "phase_version": PHASE_VERSION,
                "files": _output_fingerprints(staging, excluded_names={"output_asset_fingerprints.json"}),
            },
        )
        # Verify staged output before any create-only publication.
        verification = verify_diagnostic_bundle(staging)
        _write_json(staging / "artifact_integrity_report.json", verification)
        # The report was added after the first fingerprint pass. Recalculate the
        # final output inventory once, excluding only the self-referential file.
        _write_json(
            staging / "output_asset_fingerprints.json",
            {
                "schema_version": SCHEMA_VERSION,
                "phase_version": PHASE_VERSION,
                "files": _output_fingerprints(staging, excluded_names={"output_asset_fingerprints.json"}),
            },
        )
        return publish_staged_bundle(staging, output)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
