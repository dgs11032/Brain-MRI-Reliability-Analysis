#!/usr/bin/env python3
"""Verified precision-aware Grad-CAM pilot for NeuroScope-AI Phase 10B.2.

Phase 10B.2 is intentionally separate from the original Phase 10B Grad-CAM
acceptance path. It binds an accepted Phase 10B preflight and completed Phase
10B.1 full precision diagnostic, then records AMP and FP32 execution contracts
without silently substituting predictions or relaxing the original tolerance.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import os
import shutil
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from scipy.stats import rankdata
from torch import Tensor, nn
from torch.nn import functional as functional

import build_multi_model_intelligence as phase09b
import final_strategy_b_dataset as final_dataset
import generate_baseline_intelligence as phase08
import phase10_gradcam as phase10
import phase10_precision_diagnostic as diagnostic


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
EXPLAINABILITY_DIR = REPORTS_DIR / "explainability"
DEFAULT_APPROVAL_DIR = phase10.DEFAULT_APPROVAL_DIR
DEFAULT_DATA_ROOT = phase10.DATA_ROOT
DEFAULT_PREFLIGHT_DIR = phase10.DEFAULT_PREFLIGHT_OUTPUT_DIR
DEFAULT_DIAGNOSTIC_DIR = diagnostic.DEFAULT_FULL_OUTPUT_DIR
DEFAULT_OUTPUT_DIR = EXPLAINABILITY_DIR / "phase10b2_precision_gradcam_pilot_v1"

PHASE_VERSION = "neuroscope-phase10b2-precision-aware-gradcam-pilot-v1"
FIGURE_NAMING_VERSION = "pilot_case_id_target_v2"
SCHEMA_VERSION = "1.0"
INCOMPLETE_MARKER = ".incomplete_phase10b2_precision_gradcam_bundle"
EXPECTED_VALIDATION_COUNT = 411
STRICT_PARITY_TOLERANCE = phase10.PARITY_ABSOLUTE_TOLERANCE
CAM_EPSILON = phase10.CAM_EPSILON
MAX_IMAGE_PIXELS = phase10.DEFAULT_MAX_IMAGE_PIXELS
PILOT_CASE_COUNT = 12
LOW_MARGIN_QUANTILE = 0.10

PRECISION_SENSITIVE_E04_PATHS = (
    "Testing/meningioma_tumor/image(37).jpg",
    "Training/glioma_tumor/gg (500).jpg",
    "Training/meningioma_tumor/m (124).jpg",
    "Training/meningioma_tumor/m (133).jpg",
)


@dataclass(frozen=True)
class GradCamExecutionContract:
    """One explicit precision/batch/autograd contract for a B.2 Grad-CAM map."""

    identifier: str
    display_name: str
    autocast_fp16: bool
    batch_size: int
    original_batch_composition: bool
    b1_reference_condition: str | None


CONTRACTS: tuple[GradCamExecutionContract, ...] = (
    GradCamExecutionContract(
        "original_amp_batch32",
        "Original-contract AMP Grad-CAM",
        True,
        32,
        True,
        "A",
    ),
    GradCamExecutionContract(
        "single_amp_batch1",
        "Single-image AMP Grad-CAM",
        True,
        1,
        False,
        "E",
    ),
    GradCamExecutionContract(
        "single_fp32_batch1",
        "Single-image FP32 Grad-CAM",
        False,
        1,
        False,
        "F",
    ),
)
CONTRACT_BY_ID = {contract.identifier: contract for contract in CONTRACTS}

PILOT_CASE_FIELDS = (
    "pilot_case_id",
    "case_id",
    "experiment_id",
    "architecture",
    "canonical_source_path",
    "true_class_name",
    "true_class_index",
    "stored_predicted_class_name",
    "stored_predicted_class_index",
    "stored_is_correct",
    "selection_order",
    "selection_reasons",
    "cohort_membership",
    "precision_sensitive_case",
    "low_margin_threshold",
    "condition_a_margin",
)

EXECUTION_FIELDS = (
    "pilot_case_id",
    "case_id",
    "experiment_id",
    "architecture",
    "canonical_source_path",
    "true_class_name",
    "true_class_index",
    "stored_predicted_class_name",
    "stored_predicted_class_index",
    "stored_is_correct",
    *(f"stored_probability_{index}_{phase08.INDEX_TO_CLASS[index]}" for index in range(4)),
    "preflight_amp_batch32_predicted_class_name",
    "preflight_amp_batch32_predicted_class_index",
    *(f"preflight_amp_batch32_probability_{index}_{phase08.INDEX_TO_CLASS[index]}" for index in range(4)),
    "contract_id",
    "contract_display_name",
    "autocast_fp16",
    "batch_size",
    "original_batch_composition",
    "gradients_enabled",
    "batch_id",
    "batch_position",
    "batch_canonical_source_paths_json",
    "runtime_precision_mode",
    "input_dtype",
    "model_parameter_dtype",
    "logits_dtype",
    "probabilities_dtype",
    "logits_require_grad",
    *(f"logit_{index}_{phase08.INDEX_TO_CLASS[index]}" for index in range(4)),
    *(f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}" for index in range(4)),
    "execution_predicted_class_name",
    "execution_predicted_class_index",
    "execution_is_correct",
    "top_1_probability",
    "top_2_probability",
    "top_1_top_2_margin",
    "max_absolute_probability_difference_vs_stored",
    "l1_probability_difference_vs_stored",
    "max_absolute_probability_difference_vs_preflight_amp",
    "l1_probability_difference_vs_preflight_amp",
    "reference_b1_condition",
    "max_absolute_probability_difference_vs_b1_reference",
    "l1_probability_difference_vs_b1_reference",
    "stored_prediction_parity_status",
    "execution_contract_verification_status",
    "source_file_sha256",
    "decoded_pixel_sha256",
    "model_input_tensor_sha256",
    "forward_runtime_seconds",
    "peak_allocated_gpu_bytes",
    "peak_reserved_gpu_bytes",
)

ROLE_FIELDS = (
    "role_id",
    "pilot_case_id",
    "case_id",
    "experiment_id",
    "canonical_source_path",
    "role",
    "execution_contract_id",
    "target_class_name",
    "target_class_index",
    "target_class_source",
    "retrospective_research_analysis_only",
    "physical_id",
    "left_physical_id",
    "right_physical_id",
    "role_status",
    "role_status_reason",
)

PHYSICAL_FIELDS = (
    "physical_id",
    "pilot_case_id",
    "case_id",
    "experiment_id",
    "architecture",
    "canonical_source_path",
    "execution_contract_id",
    "target_class_name",
    "target_class_index",
    "artifact_status",
    "artifact_status_reason",
    "stored_prediction_parity_status",
    "execution_contract_verification_status",
    "target_class_verification_status",
    "activation_valid",
    "gradient_valid",
    "gradient_nonzero",
    "cam_numerical_valid",
    "spatial_comparable",
    "native_height",
    "native_width",
    "activation_dtype",
    "gradient_dtype",
    "aggregation_dtype",
    "gradient_scaler_used",
    "gradient_unscaling",
    "native_cam_path",
    "normalized_cam_path",
    "heatmap_path",
    "overlay_path",
    "metadata_path",
    "native_cam_sha256",
    "normalized_cam_sha256",
    "heatmap_sha256",
    "overlay_sha256",
    "bytes_total",
)

PREDICTION_AGREEMENT_FIELDS = (
    "pilot_case_id",
    "case_id",
    "experiment_id",
    "canonical_source_path",
    "stored_predicted_class_name",
    "preflight_amp_batch32_predicted_class_name",
    "original_amp_batch32_predicted_class_name",
    "single_amp_batch1_predicted_class_name",
    "single_fp32_batch1_predicted_class_name",
    "stored_vs_preflight_agree",
    "stored_vs_original_amp_agree",
    "original_amp_vs_single_amp_agree",
    "single_amp_vs_single_fp32_agree",
    "precision_sensitive_execution_flip",
)

SPATIAL_FIELDS = (
    "comparison_id",
    "pilot_case_id",
    "case_id",
    "experiment_id",
    "canonical_source_path",
    "target_class_name",
    "target_class_index",
    "left_contract_id",
    "right_contract_id",
    "left_physical_id",
    "right_physical_id",
    "spatial_comparable",
    "exclusion_reason",
    "pearson_correlation",
    "spearman_correlation",
    "cosine_similarity",
    "mean_absolute_difference",
    "top_10_percent_iou",
    "top_20_percent_iou",
    "top_10_threshold_left",
    "top_10_threshold_right",
    "top_20_threshold_left",
    "top_20_threshold_right",
    "tie_handling",
)

NUMERICAL_FIELDS = (
    "physical_id",
    "activation_minimum",
    "activation_maximum",
    "activation_mean",
    "activation_sum",
    "gradient_minimum",
    "gradient_maximum",
    "gradient_mean",
    "gradient_sum",
    "gradient_nonzero_count",
    "gradient_abs_maximum",
    "native_cam_minimum",
    "native_cam_maximum",
    "native_cam_positive_mass",
    "native_cam_positive_pixel_count",
    "degenerate_map",
    "degenerate_reason",
    "underflow_or_zero_gradient_indicator",
    "overflow_or_nonfinite_indicator",
)


class PrecisionAwareGradCamError(RuntimeError):
    """Raised for B.2 integrity, execution, or artifact-contract failures."""


@dataclass(frozen=True)
class B2Inputs:
    """Freshly revalidated Phase 10B and 10B.1 evidence bound to a B.2 pilot."""

    preflight_dir: Path
    diagnostic_dir: Path
    projection: phase10.ValidationProjection
    runs: tuple[phase10.ExperimentRun, ...]
    preflight_inputs: Mapping[str, Any]
    diagnostic_inputs: Mapping[str, Any]
    preflight_parity_by_key: Mapping[tuple[str, str], Mapping[str, Any]]
    diagnostic_by_key: Mapping[tuple[str, str, str], Mapping[str, Any]]
    input_fingerprints: Mapping[str, Any]


@dataclass(frozen=True)
class B2PilotSelection:
    """Deterministic model-case selection for the limited B.2 pilot."""

    rows: tuple[Mapping[str, Any], ...]
    empty_requested_cohorts: tuple[str, ...]
    low_margin_thresholds: Mapping[str, float]


@dataclass(frozen=True)
class ContractForward:
    """One target-case prediction under an explicit Grad-CAM execution contract."""

    contract: GradCamExecutionContract
    pilot_case_id: str
    case_id: str
    experiment_id: str
    canonical_source_path: str
    selected_index: int
    batch_paths: tuple[str, ...]
    logits: tuple[float, ...]
    probabilities: tuple[float, ...]
    predicted_class_index: int
    is_correct: bool
    input_dtype: str
    model_parameter_dtype: str
    logits_dtype: str
    probabilities_dtype: str
    logits_require_grad: bool
    runtime_precision_mode: str
    forward_runtime_seconds: float
    peak_allocated_gpu_bytes: int | None
    peak_reserved_gpu_bytes: int | None


@dataclass(frozen=True)
class PrecisionCamResult:
    """One condition-qualified Grad-CAM result and acceptance facts."""

    target_class_index: int
    target_class_name: str
    forward: ContractForward
    activation_shape: tuple[int, ...]
    gradient_shape: tuple[int, ...]
    activation_dtype: str
    gradient_dtype: str
    native_cam: np.ndarray
    normalized_cam_224: np.ndarray
    activation_statistics: Mapping[str, float]
    gradient_statistics: Mapping[str, float]
    cam_statistics: Mapping[str, float]
    gradient_nonzero_count: int
    gradient_abs_maximum: float
    degenerate_map: bool
    degenerate_reason: str | None
    spatial_comparable: bool
    normalization_method: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PrecisionAwareGradCamError(f"{label} must be a JSON object.")
    return value


def _json_object(path: Path, label: str) -> Mapping[str, Any]:
    checked = phase10.require_regular_file(path, label)
    try:
        payload = json.loads(checked.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exception:
        raise PrecisionAwareGradCamError(f"Could not read {label}: {exception}") from exception
    return _require_mapping(payload, label)


def _safe_relative(value: str) -> Path:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise PrecisionAwareGradCamError(f"Unsafe generated artifact path: {value}")
    return Path(*path.parts)


def _case_key(experiment_id: str, path: str) -> tuple[str, str]:
    return experiment_id, path


def _b2_physical_id(case_id: str, experiment_id: str, contract_id: str, target_class_index: int) -> str:
    return "b2cam_" + phase10.sha256_bytes(
        f"{case_id}\x00{experiment_id}\x00{contract_id}\x00{target_class_index}".encode("utf-8")
    )


def _role_id(pilot_case_id: str, role: str, contract_id: str, target_class_index: int) -> str:
    return "b2role_" + phase10.sha256_bytes(
        f"{pilot_case_id}\x00{role}\x00{contract_id}\x00{target_class_index}".encode("utf-8")
    )


def _pilot_case_id(experiment_id: str, canonical_source_path: str) -> str:
    return "b2case_" + phase10.sha256_bytes(
        f"{experiment_id}\x00{canonical_source_path}".encode("utf-8")
    )



def _read_exact_csv(path: Path, fields: Sequence[str], label: str) -> list[dict[str, str]]:
    try:
        return phase08.read_csv_exact(path, fields, label)
    except phase08.BaselineIntelligenceError as exception:
        raise PrecisionAwareGradCamError(str(exception)) from exception


def _compare_preflight_and_diagnostic_inputs(
    preflight_inputs: Mapping[str, Any],
    diagnostic_inputs: Mapping[str, Any],
    fresh_inputs: Mapping[str, Any],
) -> None:
    """Bind the B.2 pilot to identical approval, model, and preprocessing evidence."""
    for label, candidate in (("Phase 10B.1 diagnostic", diagnostic_inputs), ("fresh B.2 inputs", fresh_inputs)):
        if candidate.get("approval") != preflight_inputs.get("approval"):
            raise PrecisionAwareGradCamError(f"{label} approval fingerprints differ from Phase 10B preflight.")
        if candidate.get("experiments") != preflight_inputs.get("experiments"):
            raise PrecisionAwareGradCamError(f"{label} experiment fingerprints differ from Phase 10B preflight.")
        if candidate.get("preprocessing_fingerprint") != preflight_inputs.get("preprocessing_fingerprint"):
            raise PrecisionAwareGradCamError(f"{label} preprocessing fingerprint differs from Phase 10B preflight.")


def load_b2_inputs(
    approval_dir: Path,
    data_root: Path,
    preflight_dir: Path,
    diagnostic_dir: Path,
) -> B2Inputs:
    """Verify B.1 full diagnostics and freshly bind them to current Validation evidence."""
    try:
        preflight_verification = phase10.verify_preflight_bundle(preflight_dir)
    except phase10.Phase10BError as exception:
        raise PrecisionAwareGradCamError(str(exception)) from exception
    try:
        diagnostic_verification = diagnostic.verify_diagnostic_bundle(diagnostic_dir)
    except diagnostic.PrecisionDiagnosticError as exception:
        raise PrecisionAwareGradCamError(str(exception)) from exception
    if not bool(preflight_verification.get("completed_preflight_bundle_verified")):
        raise PrecisionAwareGradCamError("Phase 10B preflight verification did not complete.")
    if diagnostic_verification.get("scope") != "full" or int(diagnostic_verification.get("diagnostic_record_count", 0)) != 12_330:
        raise PrecisionAwareGradCamError(
            "Phase 10B.2 requires the completed Phase 10B.1 full diagnostic with 12,330 records."
        )

    preflight_root = Path(preflight_dir).resolve()
    diagnostic_root = Path(diagnostic_dir).resolve()
    preflight_inputs = _json_object(preflight_root / "input_fingerprints.json", "Phase 10B input_fingerprints.json")
    diagnostic_inputs = _json_object(diagnostic_root / "input_fingerprints.json", "Phase 10B.1 input_fingerprints.json")
    diagnostic_manifest = _json_object(diagnostic_root / "run_manifest.json", "Phase 10B.1 run_manifest.json")
    if diagnostic_manifest.get("scope") != "full":
        raise PrecisionAwareGradCamError("Phase 10B.1 diagnostic manifest is not full scope.")

    # This fresh loader reuses the existing 10B.1 full evidence contract. It
    # revalidates only approved Validation membership, never Test prediction data.
    try:
        diagnostic_inputs_fresh = diagnostic.prepare_diagnostic_inputs(
            "full", approval_dir, data_root, preflight_dir
        )
    except diagnostic.PrecisionDiagnosticError as exception:
        raise PrecisionAwareGradCamError(str(exception)) from exception
    fresh_fingerprints = {
        **dict(diagnostic_inputs_fresh.input_fingerprints),
        "preprocessing_fingerprint": phase10.preprocessing_fingerprint(),
    }
    _compare_preflight_and_diagnostic_inputs(preflight_inputs, diagnostic_inputs, fresh_fingerprints)

    preflight_rows = _read_exact_csv(preflight_root / "prediction_parity.csv", phase10.PARITY_FIELDS, "Phase 10B prediction_parity.csv")
    if len(preflight_rows) != EXPECTED_VALIDATION_COUNT * len(phase09b.EXPERIMENT_REGISTRY):
        raise PrecisionAwareGradCamError("Phase 10B preflight parity CSV does not contain 2,055 records.")
    parity_by_key = {
        _case_key(str(row["experiment_id"]), str(row["canonical_source_path"])): row
        for row in preflight_rows
    }
    if len(parity_by_key) != len(preflight_rows):
        raise PrecisionAwareGradCamError("Phase 10B preflight parity CSV repeats an experiment/path record.")

    diagnostic_rows = _read_exact_csv(
        diagnostic_root / "diagnostic_records.csv", diagnostic.DIAGNOSTIC_FIELDS, "Phase 10B.1 diagnostic_records.csv"
    )
    expected_diagnostic_keys = EXPECTED_VALIDATION_COUNT * len(phase09b.EXPERIMENT_REGISTRY) * len(diagnostic.CONDITIONS)
    if len(diagnostic_rows) != expected_diagnostic_keys:
        raise PrecisionAwareGradCamError("Phase 10B.1 diagnostics do not provide complete six-condition coverage.")
    diagnostic_by_key = {
        (str(row["experiment_id"]), str(row["canonical_source_path"]), str(row["condition_id"])): row
        for row in diagnostic_rows
    }
    if len(diagnostic_by_key) != len(diagnostic_rows):
        raise PrecisionAwareGradCamError("Phase 10B.1 diagnostic CSV repeats a model/path/condition record.")

    return B2Inputs(
        preflight_dir=preflight_root,
        diagnostic_dir=diagnostic_root,
        projection=diagnostic_inputs_fresh.projection,
        runs=diagnostic_inputs_fresh.runs,
        preflight_inputs=preflight_inputs,
        diagnostic_inputs=diagnostic_inputs,
        preflight_parity_by_key=parity_by_key,
        diagnostic_by_key=diagnostic_by_key,
        input_fingerprints=fresh_fingerprints,
    )


def _probabilities_from_b1(row: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(
        [float(row[f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}"]) for index in range(4)],
        dtype=np.float64,
    )


def _prediction_from_b1(row: Mapping[str, Any]) -> int:
    return int(row["predicted_class_index"])


def _case_record(run: phase10.ExperimentRun, path: str) -> Mapping[str, Any]:
    matches = [record for record in run.records if str(record["canonical_source_path"]) == path]
    if len(matches) != 1:
        raise PrecisionAwareGradCamError(f"Expected one validated prediction record for {run.spec.identifier} {path}.")
    return matches[0]


def _low_margin_threshold(inputs: B2Inputs, experiment_id: str) -> float:
    values = [
        float(row["top_1_top_2_margin"])
        for (identifier, _, condition), row in inputs.diagnostic_by_key.items()
        if identifier == experiment_id and condition == "A"
    ]
    if len(values) != EXPECTED_VALIDATION_COUNT:
        raise PrecisionAwareGradCamError(f"{experiment_id} Phase 10B.1 condition A coverage is incomplete.")
    return float(np.quantile(np.asarray(values, dtype=float), LOW_MARGIN_QUANTILE, method="linear"))


def _e04_precision_sensitive_confirmed(inputs: B2Inputs, path: str) -> bool:
    records = {
        condition: inputs.diagnostic_by_key.get(("E04", path, condition))
        for condition in ("A", "B", "C", "D", "E", "F")
    }
    if any(record is None for record in records.values()):
        raise PrecisionAwareGradCamError(f"Phase 10B.1 lacks complete E04 condition records for confirmed case {path}.")
    a_prediction = _prediction_from_b1(records["A"])
    c_prediction = _prediction_from_b1(records["C"])
    d_prediction = _prediction_from_b1(records["D"])
    f_prediction = _prediction_from_b1(records["F"])
    b_prediction = _prediction_from_b1(records["B"])
    e_prediction = _prediction_from_b1(records["E"])
    return (
        c_prediction != a_prediction
        and d_prediction == c_prediction
        and f_prediction == c_prediction
        and b_prediction == a_prediction
        and e_prediction == a_prediction
    )


def _candidate_tags(
    inputs: B2Inputs,
    run: phase10.ExperimentRun,
    path: str,
    low_margin_threshold: float,
    *,
    precision_sensitive: bool,
) -> set[str]:
    record = _case_record(run, path)
    tags: set[str] = {"precision_sensitive" if precision_sensitive else "precision_stable"}
    if bool(record["is_correct"]):
        tags.add("correct_prediction")
    else:
        tags.add("incorrect_prediction")
    if bool(record.get("is_high_confidence_error")):
        tags.add("high_confidence_error")
    b1_a = inputs.diagnostic_by_key[(run.spec.identifier, path, "A")]
    if float(b1_a["top_1_top_2_margin"]) <= low_margin_threshold:
        tags.add("low_margin_prediction")
    return tags


def _select_one(
    candidates: Sequence[tuple[str, set[str]]],
    covered: set[str],
    *,
    require_stable: bool,
) -> tuple[str, set[str], list[str]]:
    """Choose a stable candidate by new coverage, tag richness, then path."""
    filtered = [item for item in candidates if ("precision_stable" in item[1]) == require_stable]
    if not filtered:
        raise PrecisionAwareGradCamError("No eligible candidate exists for the required B.2 pilot selection stratum.")
    selected_path, selected_tags = min(
        filtered,
        key=lambda item: (
            -len((item[1] & {"correct_prediction", "incorrect_prediction", "high_confidence_error", "low_margin_prediction"}) - covered),
            -len(item[1]),
            item[0],
        ),
    )
    new_tags = sorted((selected_tags & {"correct_prediction", "incorrect_prediction", "high_confidence_error", "low_margin_prediction"}) - covered)
    return selected_path, selected_tags, new_tags


def select_precision_aware_pilot(inputs: B2Inputs) -> B2PilotSelection:
    """Select four required E04-sensitive plus stable E04 and E00–E03 representatives."""
    runs_by_id = {run.spec.identifier: run for run in inputs.runs}
    if set(runs_by_id) != {spec.identifier for spec in phase09b.EXPERIMENT_REGISTRY}:
        raise PrecisionAwareGradCamError("Phase 10B.2 selection requires all authoritative E00–E04 runs.")
    for path in PRECISION_SENSITIVE_E04_PATHS:
        if path not in inputs.projection.validation_samples:
            raise PrecisionAwareGradCamError(f"Confirmed precision-sensitive path is not approved Validation membership: {path}")
        if not _e04_precision_sensitive_confirmed(inputs, path):
            raise PrecisionAwareGradCamError(
                f"Phase 10B.1 findings for confirmed precision-sensitive E04 case do not match the required C/D/F flip pattern: {path}"
            )

    thresholds = {identifier: _low_margin_threshold(inputs, identifier) for identifier in runs_by_id}
    requested_cohorts = {"correct_prediction", "incorrect_prediction", "high_confidence_error", "low_margin_prediction"}
    available_across_validation: set[str] = set()
    for identifier, run in runs_by_id.items():
        for path in inputs.projection.validation_samples:
            available_across_validation.update(
                _candidate_tags(
                    inputs,
                    run,
                    path,
                    thresholds[identifier],
                    precision_sensitive=(identifier == "E04" and path in PRECISION_SENSITIVE_E04_PATHS),
                )
            )
    rows: list[dict[str, Any]] = []
    covered: set[str] = set()
    selection_order = 0

    def append_case(run: phase10.ExperimentRun, path: str, tags: set[str], reasons: Sequence[str], sensitive: bool) -> None:
        nonlocal selection_order
        selection_order += 1
        record = _case_record(run, path)
        b1_a = inputs.diagnostic_by_key[(run.spec.identifier, path, "A")]
        rows.append(
            {
                "pilot_case_id": _pilot_case_id(run.spec.identifier, path),
                "case_id": phase10.case_identifier(path),
                "experiment_id": run.spec.identifier,
                "architecture": run.spec.architecture,
                "canonical_source_path": path,
                "true_class_name": record["true_class_name"],
                "true_class_index": int(record["true_class_index"]),
                "stored_predicted_class_name": record["predicted_class_name"],
                "stored_predicted_class_index": int(record["predicted_class_index"]),
                "stored_is_correct": bool(record["is_correct"]),
                "selection_order": selection_order,
                "selection_reasons": "|".join(reasons),
                "cohort_membership": "|".join(sorted(tags)),
                "precision_sensitive_case": sensitive,
                "low_margin_threshold": thresholds[run.spec.identifier],
                "condition_a_margin": float(b1_a["top_1_top_2_margin"]),
            }
        )
        covered.update(tags & {"correct_prediction", "incorrect_prediction", "high_confidence_error", "low_margin_prediction"})

    e04 = runs_by_id["E04"]
    for path in PRECISION_SENSITIVE_E04_PATHS:
        tags = _candidate_tags(inputs, e04, path, thresholds["E04"], precision_sensitive=True)
        append_case(e04, path, tags, ("required_confirmed_precision_sensitive_e04_case",), True)

    e04_stable_candidates = [
        (path, _candidate_tags(inputs, e04, path, thresholds["E04"], precision_sensitive=False))
        for path in sorted(inputs.projection.validation_samples)
        if path not in PRECISION_SENSITIVE_E04_PATHS
    ]
    selected_e04_stable: set[str] = set()
    for _ in range(4):
        candidates = [item for item in e04_stable_candidates if item[0] not in selected_e04_stable]
        path, tags, new_tags = _select_one(candidates, covered, require_stable=True)
        selected_e04_stable.add(path)
        append_case(e04, path, tags, tuple(["representative_stable_e04", *(f"coverage:{tag}" for tag in new_tags)]), False)

    for identifier in ("E00", "E01", "E02", "E03"):
        run = runs_by_id[identifier]
        candidates = [
            (path, _candidate_tags(inputs, run, path, thresholds[identifier], precision_sensitive=False))
            for path in sorted(inputs.projection.validation_samples)
        ]
        path, tags, new_tags = _select_one(candidates, covered, require_stable=True)
        append_case(run, path, tags, tuple([f"representative_{identifier}", *(f"coverage:{tag}" for tag in new_tags)]), False)

    if len(rows) != PILOT_CASE_COUNT or len({row["pilot_case_id"] for row in rows}) != PILOT_CASE_COUNT:
        raise PrecisionAwareGradCamError("Phase 10B.2 pilot selection is incomplete or duplicated.")
    # Report only cohorts absent from the verified full Validation evidence;
    # lack of selection is never misreported as cohort absence.
    empty = tuple(sorted(requested_cohorts - available_across_validation))
    return B2PilotSelection(rows=tuple(rows), empty_requested_cohorts=empty, low_margin_thresholds=thresholds)



def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _dtype_name(value: Any) -> str:
    return str(getattr(value, "dtype", "unavailable")).replace("torch.", "")


def _precision_mode(contract: GradCamExecutionContract, device: torch.device) -> str:
    if device.type == "cuda" and contract.autocast_fp16:
        return "cuda_fp16_autocast"
    if device.type == "cuda":
        return "cuda_fp32"
    return "cpu_fp32_synthetic_test_only"


def _original_batch_paths(run: phase10.ExperimentRun, path: str) -> tuple[str, ...]:
    ordered = tuple(sorted(str(record["canonical_source_path"]) for record in run.records))
    if len(ordered) != EXPECTED_VALIDATION_COUNT:
        raise PrecisionAwareGradCamError(f"{run.spec.identifier} does not expose 411 Validation paths.")
    try:
        position = ordered.index(path)
    except ValueError as exception:
        raise PrecisionAwareGradCamError(f"Pilot case is absent from {run.spec.identifier} Validation records: {path}") from exception
    start = (position // 32) * 32
    return ordered[start:start + 32]


def _load_contract_batch(
    inputs: B2Inputs,
    data_root: Path,
    run: phase10.ExperimentRun,
    selected_path: str,
    contract: GradCamExecutionContract,
    *,
    maximum_pixels: int,
) -> tuple[list[phase10.LoadedValidationInput], int]:
    paths = _original_batch_paths(run, selected_path) if contract.original_batch_composition else (selected_path,)
    loaded: list[phase10.LoadedValidationInput] = []
    for position, path in enumerate(paths, start=1):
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
            raise PrecisionAwareGradCamError(str(exception)) from exception
    selected_indices = [index for index, item in enumerate(loaded) if item.canonical_source_path == selected_path]
    if len(selected_indices) != 1:
        raise PrecisionAwareGradCamError("Selected pilot image is absent or duplicated in its execution-contract batch.")
    return loaded, selected_indices[0]


def _finite_stats(tensor: Tensor, label: str) -> dict[str, float]:
    value = tensor.detach().float()
    if not torch.isfinite(value).all().item():
        raise PrecisionAwareGradCamError(f"{label} contains non-finite values.")
    return {
        "minimum": float(value.min().item()),
        "maximum": float(value.max().item()),
        "mean": float(value.mean().item()),
        "sum": float(value.sum().item()),
    }


def _normalize_cam(native: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, str | None, str, dict[str, float]]:
    if native.shape != (7, 7):
        raise PrecisionAwareGradCamError(f"Native CAM must be 7x7; found {native.shape}.")
    if not np.isfinite(native).all():
        raise PrecisionAwareGradCamError("Native CAM contains non-finite values.")
    minimum = float(native.min())
    maximum = float(native.max())
    positive = np.maximum(native, 0.0)
    positive_mass = float(positive.sum())
    positive_count = int(np.count_nonzero(positive > CAM_EPSILON))
    degenerate = (maximum - minimum) <= CAM_EPSILON or positive_mass <= CAM_EPSILON
    if degenerate:
        normalized_native = np.zeros_like(native, dtype=np.float32)
        reason = "zero_or_near_constant_nonnegative_cam"
        normalization = "degenerate_zero_display_preserving_native_cam"
    else:
        normalized_native = ((native - minimum) / (maximum - minimum)).astype(np.float32, copy=False)
        reason = None
        normalization = "per_map_minmax_native_then_bilinear_224_align_corners_false"
    normalized_224 = functional.interpolate(
        torch.from_numpy(normalized_native).reshape(1, 1, 7, 7),
        size=(224, 224),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0).numpy().astype(np.float32, copy=True)
    stats = {
        "native_cam_minimum": minimum,
        "native_cam_maximum": maximum,
        "native_cam_positive_mass": positive_mass,
        "native_cam_positive_pixel_count": float(positive_count),
    }
    return native, normalized_224, degenerate, reason, normalization, stats


def _forward_contract(
    model: nn.Module,
    contract: GradCamExecutionContract,
    loaded: Sequence[phase10.LoadedValidationInput],
    selected_index: int,
    run: phase10.ExperimentRun,
    device: torch.device,
) -> ContractForward:
    """Run one contract forward with gradients enabled, but without backward propagation."""
    images = torch.stack([item.tensor for item in loaded], dim=0).to(device, non_blocking=False)
    model.eval()
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(device)
    started = time.perf_counter()
    try:
        with torch.enable_grad():
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=bool(contract.autocast_fp16 and device.type == "cuda"),
            ):
                logits = model(images)
        if not isinstance(logits, Tensor) or tuple(logits.shape) != (len(loaded), len(phase08.CLASS_NAMES)):
            raise PrecisionAwareGradCamError(
                f"{run.spec.identifier} {contract.identifier} produced invalid logits shape {getattr(logits, 'shape', None)}."
            )
        if not torch.isfinite(logits).all().item():
            raise PrecisionAwareGradCamError(f"{run.spec.identifier} {contract.identifier} produced non-finite logits.")
        probabilities = torch.softmax(logits.detach().float(), dim=1)
        if not torch.isfinite(probabilities).all().item():
            raise PrecisionAwareGradCamError(f"{run.spec.identifier} {contract.identifier} produced non-finite probabilities.")
        selected_logits = tuple(float(value) for value in logits[selected_index].detach().float().cpu().tolist())
        selected_probabilities = tuple(float(value) for value in probabilities[selected_index].detach().cpu().tolist())
        predicted = int(np.argmax(np.asarray(selected_probabilities, dtype=np.float64)))
        stored = _case_record(run, loaded[selected_index].canonical_source_path)
    finally:
        _synchronize(device)
        model.zero_grad(set_to_none=True)
    elapsed = time.perf_counter() - started
    parameter = next(model.parameters(), None)
    return ContractForward(
        contract=contract,
        pilot_case_id="",
        case_id=loaded[selected_index].case_id,
        experiment_id=run.spec.identifier,
        canonical_source_path=loaded[selected_index].canonical_source_path,
        selected_index=selected_index,
        batch_paths=tuple(item.canonical_source_path for item in loaded),
        logits=selected_logits,
        probabilities=selected_probabilities,
        predicted_class_index=predicted,
        is_correct=predicted == int(stored["true_class_index"]),
        input_dtype=_dtype_name(images),
        model_parameter_dtype=_dtype_name(parameter) if parameter is not None else "unavailable",
        logits_dtype=_dtype_name(logits),
        probabilities_dtype=_dtype_name(probabilities),
        logits_require_grad=bool(logits.requires_grad),
        runtime_precision_mode=_precision_mode(contract, device),
        forward_runtime_seconds=elapsed,
        peak_allocated_gpu_bytes=(int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None),
        peak_reserved_gpu_bytes=(int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None),
    )


def compute_precision_aware_cam(
    model: nn.Module,
    adapter: phase10.GradCamArchitectureAdapter,
    resolution: phase10.TargetLayerResolution,
    contract: GradCamExecutionContract,
    loaded: Sequence[phase10.LoadedValidationInput],
    selected_index: int,
    run: phase10.ExperimentRun,
    target_class_index: int,
    device: torch.device,
) -> PrecisionCamResult:
    """Compute one condition-qualified Grad-CAM map without substituting precision.

    Captured AMP activations and gradients retain their execution-contract forward
    values. They are converted to FP32 only for the standard Grad-CAM weighted
    aggregation. No GradScaler is used because no optimizer step occurs; this is
    explicitly recorded as not applicable rather than silently unscaled.
    """
    if not 0 <= target_class_index < len(phase08.CLASS_NAMES):
        raise PrecisionAwareGradCamError("B.2 target class index is outside the four-class mapping.")
    target_module = adapter.target_module(model)
    images = torch.stack([item.tensor for item in loaded], dim=0).to(device, non_blocking=False)
    model.eval()
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _synchronize(device)
    started = time.perf_counter()
    try:
        with phase10.ActivationGradientCapture(target_module) as capture:
            with torch.enable_grad():
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=bool(contract.autocast_fp16 and device.type == "cuda"),
                ):
                    logits = model(images)
            if not isinstance(logits, Tensor) or tuple(logits.shape) != (len(loaded), len(phase08.CLASS_NAMES)):
                raise PrecisionAwareGradCamError("B.2 Grad-CAM forward returned invalid logits shape.")
            if not torch.isfinite(logits).all().item():
                raise PrecisionAwareGradCamError("B.2 Grad-CAM forward produced non-finite logits.")
            probabilities = torch.softmax(logits.detach().float(), dim=1)
            selected_probabilities = tuple(float(value) for value in probabilities[selected_index].detach().cpu().tolist())
            selected_logits = tuple(float(value) for value in logits[selected_index].detach().float().cpu().tolist())
            predicted = int(np.argmax(np.asarray(selected_probabilities, dtype=np.float64)))
            target_logit = logits[selected_index, target_class_index]
            if not torch.isfinite(target_logit).item():
                raise PrecisionAwareGradCamError("B.2 selected target logit is non-finite.")
            target_logit.backward()
            activation = capture.activation
            gradient = capture.gradient
            if activation is None or gradient is None:
                raise PrecisionAwareGradCamError("B.2 Grad-CAM hook did not capture activation and gradient tensors.")
            if activation.ndim != 4 or gradient.ndim != 4 or activation.shape != gradient.shape:
                raise PrecisionAwareGradCamError("B.2 Grad-CAM activation/gradient tensors have inconsistent shapes.")
            selected_activation = activation[selected_index:selected_index + 1]
            selected_gradient = gradient[selected_index:selected_index + 1]
            activation_shape = phase10.validate_target_tensor(selected_activation, resolution, label="B.2 selected activation")
            gradient_shape = phase10.validate_target_tensor(selected_gradient, resolution, label="B.2 selected gradient")
            activation_stats = _finite_stats(selected_activation, "B.2 selected activation")
            gradient_stats = _finite_stats(selected_gradient, "B.2 selected gradient")
            # Preserve the AMP forward/backward execution contract while doing
            # numerically stable standard Grad-CAM aggregation in FP32.
            activation_fp32 = selected_activation.detach().float()
            gradient_fp32 = selected_gradient.detach().float()
            gradient_nonzero = int(torch.count_nonzero(gradient_fp32).item())
            gradient_abs_maximum = float(gradient_fp32.abs().max().item())
            weights = gradient_fp32.mean(dim=(2, 3), keepdim=True)
            native_tensor = torch.relu((weights * activation_fp32).sum(dim=1, keepdim=True))
            if not torch.isfinite(native_tensor).all().item():
                raise PrecisionAwareGradCamError("B.2 Grad-CAM aggregation produced non-finite values.")
            native = native_tensor.detach().squeeze(0).squeeze(0).cpu().numpy().astype(np.float32, copy=True)
            native, normalized_224, degenerate, reason, normalization, cam_stats = _normalize_cam(native)
            if gradient_nonzero == 0:
                degenerate = True
                reason = "zero_gradient_underflow_or_zero_sensitivity"
                normalization = "degenerate_zero_display_preserving_native_cam"
                normalized_224 = np.zeros((224, 224), dtype=np.float32)
                cam_stats["native_cam_positive_mass"] = float(np.maximum(native, 0.0).sum())
            stored = _case_record(run, loaded[selected_index].canonical_source_path)
        _synchronize(device)
        elapsed = time.perf_counter() - started
        parameter = next(model.parameters(), None)
        forward = ContractForward(
            contract=contract,
            pilot_case_id="",
            case_id=loaded[selected_index].case_id,
            experiment_id=run.spec.identifier,
            canonical_source_path=loaded[selected_index].canonical_source_path,
            selected_index=selected_index,
            batch_paths=tuple(item.canonical_source_path for item in loaded),
            logits=selected_logits,
            probabilities=selected_probabilities,
            predicted_class_index=predicted,
            is_correct=predicted == int(stored["true_class_index"]),
            input_dtype=_dtype_name(images),
            model_parameter_dtype=_dtype_name(parameter) if parameter is not None else "unavailable",
            logits_dtype=_dtype_name(logits),
            probabilities_dtype=_dtype_name(probabilities),
            logits_require_grad=bool(logits.requires_grad),
            runtime_precision_mode=_precision_mode(contract, device),
            forward_runtime_seconds=elapsed,
            peak_allocated_gpu_bytes=(int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None),
            peak_reserved_gpu_bytes=(int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None),
        )
        return PrecisionCamResult(
            target_class_index=target_class_index,
            target_class_name=phase08.INDEX_TO_CLASS[target_class_index],
            forward=forward,
            activation_shape=activation_shape,
            gradient_shape=gradient_shape,
            activation_dtype=_dtype_name(selected_activation),
            gradient_dtype=_dtype_name(selected_gradient),
            native_cam=native,
            normalized_cam_224=normalized_224,
            activation_statistics=activation_stats,
            gradient_statistics=gradient_stats,
            cam_statistics=cam_stats,
            gradient_nonzero_count=gradient_nonzero,
            gradient_abs_maximum=gradient_abs_maximum,
            degenerate_map=degenerate,
            degenerate_reason=reason,
            spatial_comparable=not degenerate,
            normalization_method=normalization,
        )
    finally:
        model.zero_grad(set_to_none=True)
        del images


@dataclass(frozen=True)
class PendingPhysicalCam:
    """One condition-qualified physical CAM, including a retained failure state."""

    physical_id: str
    pilot_case: Mapping[str, Any]
    contract: GradCamExecutionContract
    target_class_index: int
    forward: ContractForward | None
    result: PrecisionCamResult | None
    loaded_selected: phase10.LoadedValidationInput | None
    stored_parity_status: str
    execution_verification_status: str
    target_verification_status: str
    failure_reason: str | None


@dataclass(frozen=True)
class B2Execution:
    """All in-memory B.2 output needed for atomic artifact publication."""

    inputs: B2Inputs
    selection: B2PilotSelection
    execution_rows: tuple[Mapping[str, Any], ...]
    pending_physical: tuple[PendingPhysicalCam, ...]
    role_rows: tuple[Mapping[str, Any], ...]
    prediction_agreement_rows: tuple[Mapping[str, Any], ...]
    source_snapshot_before: Mapping[str, Any]
    source_snapshot_after: Mapping[str, Any]
    input_fingerprints_before: Mapping[str, Any]
    input_fingerprints_after: Mapping[str, Any]
    checkpoint_provenance: Mapping[str, Mapping[str, Any]]
    events: tuple[Mapping[str, Any], ...]
    runtime_seconds: float

    @property
    def has_failures(self) -> bool:
        return any(item.result is None for item in self.pending_physical)


def _probability_difference(first: Sequence[float], second: Sequence[float]) -> tuple[float, float]:
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    diff = np.abs(left - right)
    return float(diff.max()), float(diff.sum())


def _stored_parity_status(
    forward: ContractForward,
    stored: Mapping[str, Any],
    *,
    require_strict_probability: bool,
) -> tuple[str, float, float]:
    stored_probabilities = [float(value) for value in stored["probabilities"]]
    maximum, l1 = _probability_difference(forward.probabilities, stored_probabilities)
    class_match = forward.predicted_class_index == int(stored["predicted_class_index"])
    correctness_match = forward.is_correct == bool(stored["is_correct"])
    if class_match and correctness_match and (not require_strict_probability or maximum <= STRICT_PARITY_TOLERANCE):
        return "verified", maximum, l1
    if not class_match or not correctness_match:
        return "prediction_mismatch_unverified", maximum, l1
    return "strict_probability_mismatch_unverified", maximum, l1


def _b1_reference_status(
    forward: ContractForward,
    b1_row: Mapping[str, Any] | None,
) -> tuple[str, float | None, float | None]:
    if b1_row is None:
        return "not_applicable", None, None
    b1_probabilities = _probabilities_from_b1(b1_row)
    maximum, l1 = _probability_difference(forward.probabilities, b1_probabilities)
    if forward.predicted_class_index == _prediction_from_b1(b1_row) and maximum <= STRICT_PARITY_TOLERANCE:
        return "verified_against_b1", maximum, l1
    return "mismatch_against_b1", maximum, l1


def _execution_row(
    pilot_case: Mapping[str, Any],
    forward: ContractForward,
    stored: Mapping[str, Any],
    preflight_row: Mapping[str, Any],
    b1_row: Mapping[str, Any] | None,
    stored_status: str,
    stored_maximum: float,
    stored_l1: float,
    b1_status: str,
    b1_maximum: float | None,
    b1_l1: float | None,
) -> dict[str, Any]:
    preflight_probabilities = [
        float(preflight_row[f"reproduced_probability_{index}_{phase08.INDEX_TO_CLASS[index]}"])
        for index in range(4)
    ]
    preflight_maximum, preflight_l1 = _probability_difference(forward.probabilities, preflight_probabilities)
    ordered = np.sort(np.asarray(forward.probabilities, dtype=np.float64))[::-1]
    return {
        "pilot_case_id": pilot_case["pilot_case_id"],
        "case_id": pilot_case["case_id"],
        "experiment_id": forward.experiment_id,
        "architecture": pilot_case["architecture"],
        "canonical_source_path": forward.canonical_source_path,
        "true_class_name": stored["true_class_name"],
        "true_class_index": int(stored["true_class_index"]),
        "stored_predicted_class_name": stored["predicted_class_name"],
        "stored_predicted_class_index": int(stored["predicted_class_index"]),
        "stored_is_correct": bool(stored["is_correct"]),
        **{f"stored_probability_{index}_{phase08.INDEX_TO_CLASS[index]}": float(stored["probabilities"][index]) for index in range(4)},
        "preflight_amp_batch32_predicted_class_name": preflight_row["reproduced_predicted_class_name"],
        "preflight_amp_batch32_predicted_class_index": int(preflight_row["reproduced_predicted_class_index"]),
        **{
            f"preflight_amp_batch32_probability_{index}_{phase08.INDEX_TO_CLASS[index]}": preflight_probabilities[index]
            for index in range(4)
        },
        "contract_id": forward.contract.identifier,
        "contract_display_name": forward.contract.display_name,
        "autocast_fp16": forward.contract.autocast_fp16,
        "batch_size": forward.contract.batch_size,
        "original_batch_composition": forward.contract.original_batch_composition,
        "gradients_enabled": True,
        "batch_id": f"{forward.experiment_id}:{forward.contract.identifier}:{phase10.case_identifier(forward.canonical_source_path)}",
        "batch_position": forward.selected_index + 1,
        "batch_canonical_source_paths_json": json.dumps(list(forward.batch_paths), ensure_ascii=False, separators=(",", ":")),
        "runtime_precision_mode": forward.runtime_precision_mode,
        "input_dtype": forward.input_dtype,
        "model_parameter_dtype": forward.model_parameter_dtype,
        "logits_dtype": forward.logits_dtype,
        "probabilities_dtype": forward.probabilities_dtype,
        "logits_require_grad": forward.logits_require_grad,
        **{f"logit_{index}_{phase08.INDEX_TO_CLASS[index]}": forward.logits[index] for index in range(4)},
        **{f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}": forward.probabilities[index] for index in range(4)},
        "execution_predicted_class_name": phase08.INDEX_TO_CLASS[forward.predicted_class_index],
        "execution_predicted_class_index": forward.predicted_class_index,
        "execution_is_correct": forward.is_correct,
        "top_1_probability": float(ordered[0]),
        "top_2_probability": float(ordered[1]),
        "top_1_top_2_margin": float(ordered[0] - ordered[1]),
        "max_absolute_probability_difference_vs_stored": stored_maximum,
        "l1_probability_difference_vs_stored": stored_l1,
        "max_absolute_probability_difference_vs_preflight_amp": preflight_maximum,
        "l1_probability_difference_vs_preflight_amp": preflight_l1,
        "reference_b1_condition": forward.contract.b1_reference_condition or "",
        "max_absolute_probability_difference_vs_b1_reference": b1_maximum,
        "l1_probability_difference_vs_b1_reference": b1_l1,
        "stored_prediction_parity_status": stored_status,
        "execution_contract_verification_status": b1_status,
        "source_file_sha256": "",  # Filled from the selected loaded input below.
        "decoded_pixel_sha256": "",
        "model_input_tensor_sha256": "",
        "forward_runtime_seconds": forward.forward_runtime_seconds,
        "peak_allocated_gpu_bytes": forward.peak_allocated_gpu_bytes,
        "peak_reserved_gpu_bytes": forward.peak_reserved_gpu_bytes,
    }


def _current_fingerprints(inputs: B2Inputs) -> dict[str, Any]:
    return {
        "approval": {
            "approval_record": phase10.file_fingerprint(inputs.projection.approval_record_path, "approval_record.json"),
            "approved_manifest": phase10.file_fingerprint(inputs.projection.approved_manifest_path, "approved_final_split_manifest.csv"),
        },
        "experiments": {run.spec.identifier: dict(run.input_fingerprints) for run in inputs.runs},
        "preprocessing_fingerprint": phase10.preprocessing_fingerprint(),
    }


def _source_snapshot_for_b2_paths(
    inputs: B2Inputs,
    data_root: Path,
    paths: Sequence[str],
    *,
    maximum_pixels: int,
) -> dict[str, Any]:
    digest = hashlib.sha256()
    for index, path in enumerate(sorted(set(paths)), start=1):
        try:
            loaded = phase10.load_validation_input(
                inputs.projection, data_root, path, maximum_pixels=maximum_pixels, row_number=index
            )
        except phase10.Phase10BError as exception:
            raise PrecisionAwareGradCamError(str(exception)) from exception
        digest.update(
            f"{path}\t{loaded.source_file_sha256}\t{loaded.decoded_pixel_sha256}\t{loaded.model_input_tensor_sha256}\n".encode("utf-8")
        )
    return {
        "scope": "approved_validation_b2_pilot_paths_only",
        "file_count": len(set(paths)),
        "tree_sha256": digest.hexdigest(),
        "preprocessing_fingerprint": phase10.preprocessing_fingerprint(),
    }



def _target_sources(
    stored: Mapping[str, Any],
    forwards: Mapping[str, ContractForward],
) -> dict[int, set[str]]:
    """Return every explicit target class required to preserve B.2 semantics."""
    result: dict[int, set[str]] = defaultdict(set)
    stored_index = int(stored["predicted_class_index"])
    truth_index = int(stored["true_class_index"])
    result[stored_index].add("original_stored_predicted_class")
    result[truth_index].add("ground_truth_class")
    result[forwards["single_amp_batch1"].predicted_class_index].add("amp_execution_predicted_class")
    result[forwards["single_fp32_batch1"].predicted_class_index].add("fp32_execution_predicted_class")
    return dict(result)


def _execution_agreement_row(
    pilot_case: Mapping[str, Any],
    stored: Mapping[str, Any],
    preflight: Mapping[str, Any],
    forwards: Mapping[str, ContractForward],
) -> dict[str, Any]:
    original = forwards["original_amp_batch32"]
    amp = forwards["single_amp_batch1"]
    fp32 = forwards["single_fp32_batch1"]
    return {
        "pilot_case_id": pilot_case["pilot_case_id"],
        "case_id": pilot_case["case_id"],
        "experiment_id": pilot_case["experiment_id"],
        "canonical_source_path": pilot_case["canonical_source_path"],
        "stored_predicted_class_name": stored["predicted_class_name"],
        "preflight_amp_batch32_predicted_class_name": preflight["reproduced_predicted_class_name"],
        "original_amp_batch32_predicted_class_name": phase08.INDEX_TO_CLASS[original.predicted_class_index],
        "single_amp_batch1_predicted_class_name": phase08.INDEX_TO_CLASS[amp.predicted_class_index],
        "single_fp32_batch1_predicted_class_name": phase08.INDEX_TO_CLASS[fp32.predicted_class_index],
        "stored_vs_preflight_agree": int(stored["predicted_class_index"]) == int(preflight["reproduced_predicted_class_index"]),
        "stored_vs_original_amp_agree": int(stored["predicted_class_index"]) == original.predicted_class_index,
        "original_amp_vs_single_amp_agree": original.predicted_class_index == amp.predicted_class_index,
        "single_amp_vs_single_fp32_agree": amp.predicted_class_index == fp32.predicted_class_index,
        "precision_sensitive_execution_flip": amp.predicted_class_index != fp32.predicted_class_index,
    }


def execute_precision_aware_pilot(
    inputs: B2Inputs,
    selection: B2PilotSelection,
    data_root: Path,
    device: torch.device,
    *,
    maximum_pixels: int = MAX_IMAGE_PIXELS,
    model_loader: Any | None = None,
) -> B2Execution:
    """Generate a limited condition-qualified Grad-CAM pilot without altering Phase 10B."""
    if len(selection.rows) != PILOT_CASE_COUNT:
        raise PrecisionAwareGradCamError("B.2 execution requires the fixed 12-case pilot selection.")
    started = time.perf_counter()
    paths_to_snapshot: set[str] = set()
    for pilot_case in selection.rows:
        run = next(run for run in inputs.runs if run.spec.identifier == pilot_case["experiment_id"])
        paths_to_snapshot.add(str(pilot_case["canonical_source_path"]))
        paths_to_snapshot.update(_original_batch_paths(run, str(pilot_case["canonical_source_path"])))
    source_before = _source_snapshot_for_b2_paths(inputs, data_root, sorted(paths_to_snapshot), maximum_pixels=maximum_pixels)
    fingerprints_before = _current_fingerprints(inputs)
    execution_rows: list[dict[str, Any]] = []
    pending: list[PendingPhysicalCam] = []
    agreement_rows: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    provenance: dict[str, Mapping[str, Any]] = {}
    loader = model_loader or phase10.load_verified_model

    cases_by_experiment: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in selection.rows:
        cases_by_experiment[str(row["experiment_id"])].append(row)

    for run in inputs.runs:
        model_cases = sorted(cases_by_experiment.get(run.spec.identifier, []), key=lambda row: int(row["selection_order"]))
        if not model_cases:
            continue
        try:
            model, resolution, checkpoint_provenance = loader(run, device)
        except phase10.Phase10BError as exception:
            raise PrecisionAwareGradCamError(str(exception)) from exception
        provenance[run.spec.identifier] = checkpoint_provenance
        adapter = phase10.adapter_for_architecture(run.spec.architecture)
        events.append({"timestamp_utc": utc_now(), "event": "model_loaded", "experiment_id": run.spec.identifier})
        try:
            for pilot_case in model_cases:
                path = str(pilot_case["canonical_source_path"])
                stored = _case_record(run, path)
                preflight = inputs.preflight_parity_by_key.get(_case_key(run.spec.identifier, path))
                if preflight is None:
                    raise PrecisionAwareGradCamError("Selected B.2 case lacks Phase 10B preflight parity evidence.")
                forwards: dict[str, ContractForward] = {}
                loaded_by_contract: dict[str, tuple[list[phase10.LoadedValidationInput], int]] = {}
                for contract in CONTRACTS:
                    loaded, selected_index = _load_contract_batch(
                        inputs, data_root, run, path, contract, maximum_pixels=maximum_pixels
                    )
                    loaded_by_contract[contract.identifier] = (loaded, selected_index)
                    forward = _forward_contract(model, contract, loaded, selected_index, run, device)
                    forward = replace(forward, pilot_case_id=str(pilot_case["pilot_case_id"]))
                    forwards[contract.identifier] = forward
                    b1_reference = inputs.diagnostic_by_key.get(
                        (run.spec.identifier, path, contract.b1_reference_condition or "")
                    )
                    require_stored = contract.identifier == "original_amp_batch32"
                    stored_status, stored_maximum, stored_l1 = _stored_parity_status(
                        forward, stored, require_strict_probability=require_stored
                    )
                    b1_status, b1_maximum, b1_l1 = _b1_reference_status(forward, b1_reference)
                    row = _execution_row(
                        pilot_case,
                        forward,
                        stored,
                        preflight,
                        b1_reference,
                        stored_status,
                        stored_maximum,
                        stored_l1,
                        b1_status,
                        b1_maximum,
                        b1_l1,
                    )
                    selected_loaded = loaded[selected_index]
                    row["source_file_sha256"] = selected_loaded.source_file_sha256
                    row["decoded_pixel_sha256"] = selected_loaded.decoded_pixel_sha256
                    row["model_input_tensor_sha256"] = selected_loaded.model_input_tensor_sha256
                    execution_rows.append(row)
                agreement_rows.append(_execution_agreement_row(pilot_case, stored, preflight, forwards))
                target_sources = _target_sources(stored, forwards)
                for contract in CONTRACTS:
                    loaded, selected_index = loaded_by_contract[contract.identifier]
                    base_forward = forwards[contract.identifier]
                    b1_reference = inputs.diagnostic_by_key.get(
                        (run.spec.identifier, path, contract.b1_reference_condition or "")
                    )
                    require_stored = contract.identifier == "original_amp_batch32"
                    stored_status, _, _ = _stored_parity_status(base_forward, stored, require_strict_probability=require_stored)
                    b1_status, _, _ = _b1_reference_status(base_forward, b1_reference)
                    for target_index in sorted(target_sources):
                        physical_id = _b2_physical_id(
                            str(pilot_case["case_id"]), run.spec.identifier, contract.identifier, target_index
                        )
                        try:
                            result = compute_precision_aware_cam(
                                model,
                                adapter,
                                resolution,
                                contract,
                                loaded,
                                selected_index,
                                run,
                                target_index,
                                device,
                            )
                            result = replace(
                                result,
                                forward=replace(result.forward, pilot_case_id=str(pilot_case["pilot_case_id"])),
                            )
                            map_forward_match = (
                                result.forward.predicted_class_index == base_forward.predicted_class_index
                                and _probability_difference(result.forward.probabilities, base_forward.probabilities)[0]
                                <= STRICT_PARITY_TOLERANCE
                            )
                            target_status = "verified" if 0 <= target_index < len(phase08.CLASS_NAMES) else "invalid_target"
                            execution_status = b1_status if map_forward_match else f"{b1_status};map_forward_mismatch"
                            pending.append(
                                PendingPhysicalCam(
                                    physical_id=physical_id,
                                    pilot_case=pilot_case,
                                    contract=contract,
                                    target_class_index=target_index,
                                    forward=result.forward,
                                    result=result,
                                    loaded_selected=loaded[selected_index],
                                    stored_parity_status=stored_status,
                                    execution_verification_status=execution_status,
                                    target_verification_status=target_status,
                                    failure_reason=None,
                                )
                            )
                            events.append(
                                {
                                    "timestamp_utc": utc_now(),
                                    "event": "physical_cam_generated",
                                    "physical_id": physical_id,
                                    "experiment_id": run.spec.identifier,
                                    "contract": contract.identifier,
                                    "target_class_index": target_index,
                                    "degenerate_map": result.degenerate_map,
                                }
                            )
                        except (PrecisionAwareGradCamError, phase10.Phase10BError, RuntimeError) as exception:
                            pending.append(
                                PendingPhysicalCam(
                                    physical_id=physical_id,
                                    pilot_case=pilot_case,
                                    contract=contract,
                                    target_class_index=target_index,
                                    forward=base_forward,
                                    result=None,
                                    loaded_selected=loaded[selected_index],
                                    stored_parity_status=stored_status,
                                    execution_verification_status=b1_status,
                                    target_verification_status="failed",
                                    failure_reason=str(exception),
                                )
                            )
                            events.append(
                                {
                                    "timestamp_utc": utc_now(),
                                    "event": "physical_cam_failed",
                                    "physical_id": physical_id,
                                    "experiment_id": run.spec.identifier,
                                    "contract": contract.identifier,
                                    "target_class_index": target_index,
                                    "failure": str(exception),
                                }
                            )
        finally:
            model.to("cpu")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            events.append({"timestamp_utc": utc_now(), "event": "model_released", "experiment_id": run.spec.identifier})

    source_after = _source_snapshot_for_b2_paths(inputs, data_root, sorted(paths_to_snapshot), maximum_pixels=maximum_pixels)
    if source_before != source_after:
        raise PrecisionAwareGradCamError("Approved Validation source inputs changed during B.2 execution.")
    fingerprints_after = _current_fingerprints(inputs)
    if fingerprints_before != fingerprints_after:
        raise PrecisionAwareGradCamError("Approval, checkpoint, training, or prediction evidence changed during B.2 execution.")
    role_rows = build_explanation_roles(pending, inputs)
    expected_execution = len(selection.rows) * len(CONTRACTS)
    if len(execution_rows) != expected_execution:
        raise PrecisionAwareGradCamError("B.2 execution-contract records are incomplete.")
    return B2Execution(
        inputs=inputs,
        selection=selection,
        execution_rows=tuple(sorted(execution_rows, key=lambda row: (row["experiment_id"], row["canonical_source_path"], row["contract_id"]))),
        pending_physical=tuple(sorted(pending, key=lambda item: item.physical_id)),
        role_rows=tuple(sorted(role_rows, key=lambda row: row["role_id"])),
        prediction_agreement_rows=tuple(sorted(agreement_rows, key=lambda row: (row["experiment_id"], row["canonical_source_path"]))),
        source_snapshot_before=source_before,
        source_snapshot_after=source_after,
        input_fingerprints_before=fingerprints_before,
        input_fingerprints_after=fingerprints_after,
        checkpoint_provenance=provenance,
        events=tuple(events),
        runtime_seconds=time.perf_counter() - started,
    )



def build_explanation_roles(
    pending: Sequence[PendingPhysicalCam],
    inputs: B2Inputs,
) -> list[dict[str, Any]]:
    """Preserve semantic roles independently from condition-qualified physical assets."""
    by_case_contract_target = {
        (item.pilot_case["pilot_case_id"], item.contract.identifier, item.target_class_index): item
        for item in pending
    }
    cases = {str(item.pilot_case["pilot_case_id"]): item.pilot_case for item in pending}
    roles: list[dict[str, Any]] = []
    for pilot_case_id, pilot_case in sorted(cases.items()):
        experiment_id = str(pilot_case["experiment_id"])
        path = str(pilot_case["canonical_source_path"])
        run = next(run for run in inputs.runs if run.spec.identifier == experiment_id)
        stored = _case_record(run, path)
        target_index_by_role = {
            "original_stored_predicted_class": int(stored["predicted_class_index"]),
            "amp_execution_predicted_class": next(
                item.forward.predicted_class_index
                for item in pending
                if item.pilot_case["pilot_case_id"] == pilot_case_id and item.contract.identifier == "single_amp_batch1" and item.forward is not None
            ),
            "fp32_execution_predicted_class": next(
                item.forward.predicted_class_index
                for item in pending
                if item.pilot_case["pilot_case_id"] == pilot_case_id and item.contract.identifier == "single_fp32_batch1" and item.forward is not None
            ),
            "ground_truth_class": int(stored["true_class_index"]),
        }
        role_contracts = (
            ("original_stored_predicted_class", "original_amp_batch32", "stored_prediction", False),
            ("amp_execution_predicted_class", "single_amp_batch1", "amp_execution_prediction", False),
            ("fp32_execution_predicted_class", "single_fp32_batch1", "fp32_execution_prediction", False),
            ("ground_truth_class", "original_amp_batch32", "frozen_ground_truth", True),
            ("ground_truth_class", "single_amp_batch1", "frozen_ground_truth", True),
            ("ground_truth_class", "single_fp32_batch1", "frozen_ground_truth", True),
        )
        for role, contract_id, source, retrospective in role_contracts:
            target_index = target_index_by_role[role]
            physical = by_case_contract_target.get((pilot_case_id, contract_id, target_index))
            if physical is None:
                status, reason, physical_id = "unavailable", "physical_plan_missing", ""
            elif physical.result is None:
                status, reason, physical_id = "unavailable", physical.failure_reason or "physical_cam_failure", physical.physical_id
            elif role == "original_stored_predicted_class" and physical.stored_parity_status != "verified":
                status, reason, physical_id = "unverified_original_contract", physical.stored_parity_status, physical.physical_id
            elif role in {"amp_execution_predicted_class", "fp32_execution_predicted_class"} and physical.stored_parity_status != "verified":
                status, reason, physical_id = "available_condition_specific_not_original_exact", physical.stored_parity_status, physical.physical_id
            elif physical.result.degenerate_map:
                status, reason, physical_id = "degenerate", physical.result.degenerate_reason or "degenerate_cam", physical.physical_id
            else:
                status, reason, physical_id = "available", "", physical.physical_id
            roles.append(
                {
                    "role_id": _role_id(pilot_case_id, role, contract_id, target_index),
                    "pilot_case_id": pilot_case_id,
                    "case_id": pilot_case["case_id"],
                    "experiment_id": experiment_id,
                    "canonical_source_path": path,
                    "role": role,
                    "execution_contract_id": contract_id,
                    "target_class_name": phase08.INDEX_TO_CLASS[target_index],
                    "target_class_index": target_index,
                    "target_class_source": source,
                    "retrospective_research_analysis_only": retrospective,
                    "physical_id": physical_id,
                    "left_physical_id": "",
                    "right_physical_id": "",
                    "role_status": status,
                    "role_status_reason": reason,
                }
            )
        target_indices = sorted(
            {
                item.target_class_index
                for item in pending
                if item.pilot_case["pilot_case_id"] == pilot_case_id
            }
        )
        for target_index in target_indices:
            left = by_case_contract_target.get((pilot_case_id, "single_amp_batch1", target_index))
            right = by_case_contract_target.get((pilot_case_id, "single_fp32_batch1", target_index))
            if left is None or right is None:
                status, reason = "unavailable", "same_target_physical_plan_missing"
            elif left.result is None or right.result is None:
                status, reason = "unavailable", "same_target_physical_cam_failure"
            elif left.result.degenerate_map or right.result.degenerate_map:
                status, reason = "excluded_from_spatial", "degenerate_same_target_cam"
            else:
                status, reason = "available_for_same_target_comparison", ""
            roles.append(
                {
                    "role_id": _role_id(pilot_case_id, "same_target_precision_comparison", "single_amp_batch1__single_fp32_batch1", target_index),
                    "pilot_case_id": pilot_case_id,
                    "case_id": pilot_case["case_id"],
                    "experiment_id": experiment_id,
                    "canonical_source_path": path,
                    "role": "same_target_precision_comparison",
                    "execution_contract_id": "single_amp_batch1__single_fp32_batch1",
                    "target_class_name": phase08.INDEX_TO_CLASS[target_index],
                    "target_class_index": target_index,
                    "target_class_source": "same_explicit_target_across_precision_contracts",
                    "retrospective_research_analysis_only": False,
                    "physical_id": "",
                    "left_physical_id": "" if left is None else left.physical_id,
                    "right_physical_id": "" if right is None else right.physical_id,
                    "role_status": status,
                    "role_status_reason": reason,
                }
            )
    return roles


def _top_percent_mask(values: np.ndarray, fraction: float) -> tuple[np.ndarray, float]:
    """Select exactly ceil(fraction*N) pixels with row-major deterministic tie breaks."""
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(flat).all():
        raise PrecisionAwareGradCamError("Spatial comparison received non-finite normalized CAM values.")
    count = max(1, int(math.ceil(fraction * flat.size)))
    # lexsort uses the final key as primary: descending value, ascending flat index.
    order = np.lexsort((np.arange(flat.size), -flat))
    selected = order[:count]
    mask = np.zeros(flat.size, dtype=bool)
    mask[selected] = True
    return mask.reshape(values.shape), float(flat[selected[-1]])


def _spatial_row(left: PendingPhysicalCam, right: PendingPhysicalCam) -> dict[str, Any]:
    """Compute preliminary same-target AMP-versus-FP32 similarity, excluding degenerate maps."""
    if left.target_class_index != right.target_class_index:
        raise PrecisionAwareGradCamError("Spatial comparison requires exactly the same target class.")
    base = {
        "comparison_id": f"{left.physical_id}__{right.physical_id}",
        "pilot_case_id": left.pilot_case["pilot_case_id"],
        "case_id": left.pilot_case["case_id"],
        "experiment_id": left.pilot_case["experiment_id"],
        "canonical_source_path": left.pilot_case["canonical_source_path"],
        "target_class_name": phase08.INDEX_TO_CLASS[left.target_class_index],
        "target_class_index": left.target_class_index,
        "left_contract_id": left.contract.identifier,
        "right_contract_id": right.contract.identifier,
        "left_physical_id": left.physical_id,
        "right_physical_id": right.physical_id,
        "tie_handling": "exact_top_k_rank_descending_value_then_row_major_index",
    }
    if left.result is None or right.result is None:
        return {**base, "spatial_comparable": False, "exclusion_reason": "physical_cam_failure", **{field: "" for field in SPATIAL_FIELDS[13:-1]}}
    if left.result.degenerate_map or right.result.degenerate_map:
        reason = "left_degenerate" if left.result.degenerate_map else "right_degenerate"
        if left.result.degenerate_map and right.result.degenerate_map:
            reason = "both_degenerate"
        return {**base, "spatial_comparable": False, "exclusion_reason": reason, **{field: "" for field in SPATIAL_FIELDS[13:-1]}}
    left_map = np.asarray(left.result.normalized_cam_224, dtype=np.float64)
    right_map = np.asarray(right.result.normalized_cam_224, dtype=np.float64)
    left_flat = left_map.reshape(-1)
    right_flat = right_map.reshape(-1)
    if np.std(left_flat) <= CAM_EPSILON or np.std(right_flat) <= CAM_EPSILON:
        return {**base, "spatial_comparable": False, "exclusion_reason": "zero_variance_normalized_map", **{field: "" for field in SPATIAL_FIELDS[13:-1]}}
    pearson = float(np.corrcoef(left_flat, right_flat)[0, 1])
    left_ranks = rankdata(left_flat, method="average")
    right_ranks = rankdata(right_flat, method="average")
    spearman = float(np.corrcoef(left_ranks, right_ranks)[0, 1])
    denominator = float(np.linalg.norm(left_flat) * np.linalg.norm(right_flat))
    cosine = float(np.dot(left_flat, right_flat) / denominator) if denominator > CAM_EPSILON else float("nan")
    left10, left10_threshold = _top_percent_mask(left_map, 0.10)
    right10, right10_threshold = _top_percent_mask(right_map, 0.10)
    left20, left20_threshold = _top_percent_mask(left_map, 0.20)
    right20, right20_threshold = _top_percent_mask(right_map, 0.20)
    def iou(first: np.ndarray, second: np.ndarray) -> float:
        union = np.count_nonzero(first | second)
        return float(np.count_nonzero(first & second) / union) if union else float("nan")
    return {
        **base,
        "spatial_comparable": True,
        "exclusion_reason": "",
        "pearson_correlation": pearson,
        "spearman_correlation": spearman,
        "cosine_similarity": cosine,
        "mean_absolute_difference": float(np.mean(np.abs(left_map - right_map))),
        "top_10_percent_iou": iou(left10, right10),
        "top_20_percent_iou": iou(left20, right20),
        "top_10_threshold_left": left10_threshold,
        "top_10_threshold_right": right10_threshold,
        "top_20_threshold_left": left20_threshold,
        "top_20_threshold_right": right20_threshold,
    }


def spatial_comparisons(pending: Sequence[PendingPhysicalCam]) -> list[dict[str, Any]]:
    by_key = {(item.pilot_case["pilot_case_id"], item.contract.identifier, item.target_class_index): item for item in pending}
    rows: list[dict[str, Any]] = []
    cases = sorted({str(item.pilot_case["pilot_case_id"]) for item in pending})
    for case_id in cases:
        targets = sorted({item.target_class_index for item in pending if item.pilot_case["pilot_case_id"] == case_id})
        for target in targets:
            left = by_key.get((case_id, "single_amp_batch1", target))
            right = by_key.get((case_id, "single_fp32_batch1", target))
            if left is None or right is None:
                continue
            rows.append(_spatial_row(left, right))
    return rows



def _hash_size(path: Path, label: str) -> dict[str, Any]:
    checked = phase10.require_regular_file(path, label)
    return {"sha256": phase10.sha256_file(checked), "size_bytes": checked.stat().st_size}


def _png_bytes(rgb: np.ndarray) -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _heatmap_rgb(values: np.ndarray) -> np.ndarray:
    """Render a fixed 0..1 numeric display scale for B.2 previews."""
    normalized = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    red = np.clip(255.0 * (1.75 * normalized - 0.35), 0.0, 255.0)
    green = np.clip(255.0 * (1.6 - np.abs(2.0 * normalized - 1.0) * 1.65), 0.0, 255.0)
    blue = np.clip(255.0 * (1.15 - 1.4 * normalized), 0.0, 255.0)
    return np.stack((red, green, blue), axis=-1).astype(np.uint8)


def _overlay(source: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    if source.shape != (224, 224, 3) or heatmap.shape != source.shape:
        raise PrecisionAwareGradCamError("B.2 overlays require same-geometry 224x224 RGB arrays.")
    return np.clip((1.0 - alpha) * source.astype(np.float32) + alpha * heatmap.astype(np.float32), 0, 255).astype(np.uint8)


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as output:
        output.write(data)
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


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    _write_bytes_atomic(
        path,
        "".join(json.dumps(dict(row), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode("utf-8"),
    )


def _write_case_source(staging: Path, loaded: phase10.LoadedValidationInput) -> str:
    relative = Path("figures") / f"{loaded.case_id}__original_mri.png"
    target = staging / relative
    if not target.exists():
        _write_bytes_atomic(target, _png_bytes(loaded.display_rgb))
    return relative.as_posix()


def _physical_artifact(
    staging: Path,
    pending: PendingPhysicalCam,
    checkpoint_provenance: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write one B.2 CAM asset or retain a structured failed physical record."""
    base = {
        "physical_id": pending.physical_id,
        "pilot_case_id": pending.pilot_case["pilot_case_id"],
        "case_id": pending.pilot_case["case_id"],
        "experiment_id": pending.pilot_case["experiment_id"],
        "architecture": pending.pilot_case["architecture"],
        "canonical_source_path": pending.pilot_case["canonical_source_path"],
        "execution_contract_id": pending.contract.identifier,
        "target_class_name": phase08.INDEX_TO_CLASS[pending.target_class_index],
        "target_class_index": pending.target_class_index,
        "stored_prediction_parity_status": pending.stored_parity_status,
        "execution_contract_verification_status": pending.execution_verification_status,
        "target_class_verification_status": pending.target_verification_status,
        "gradient_scaler_used": False,
        "gradient_unscaling": "not_applicable_no_gradscaler_or_optimizer_step",
    }
    if pending.result is None:
        row = {
            **base,
            "artifact_status": "failed",
            "artifact_status_reason": pending.failure_reason or "physical_cam_failure",
            "activation_valid": False,
            "gradient_valid": False,
            "gradient_nonzero": False,
            "cam_numerical_valid": False,
            "spatial_comparable": False,
            "native_height": "",
            "native_width": "",
            "activation_dtype": "",
            "gradient_dtype": "",
            "aggregation_dtype": "float32",
            "native_cam_path": "",
            "normalized_cam_path": "",
            "heatmap_path": "",
            "overlay_path": "",
            "metadata_path": "",
            "native_cam_sha256": "",
            "normalized_cam_sha256": "",
            "heatmap_sha256": "",
            "overlay_sha256": "",
            "bytes_total": 0,
        }
        numerical = {field: "" for field in NUMERICAL_FIELDS}
        numerical["physical_id"] = pending.physical_id
        numerical["overflow_or_nonfinite_indicator"] = True
        return row, numerical

    result = pending.result
    directory_relative = Path("cams") / pending.physical_id
    directory = staging / directory_relative
    directory.mkdir(parents=True, exist_ok=False)
    native_relative = directory_relative / "native_cam.npz"
    normalized_relative = directory_relative / "normalized_cam_224.npz"
    heatmap_relative = directory_relative / "heatmap.png"
    overlay_relative = directory_relative / "overlay.png"
    metadata_relative = directory_relative / "artifact.json"
    phase10.write_npz_atomic(staging / native_relative, native_cam=result.native_cam.astype(np.float32, copy=False))
    phase10.write_npz_atomic(staging / normalized_relative, normalized_cam_224=result.normalized_cam_224.astype(np.float32, copy=False))
    heatmap = _heatmap_rgb(result.normalized_cam_224)
    overlay = _overlay(pending.loaded_selected.display_rgb if pending.loaded_selected is not None else np.zeros((224, 224, 3), dtype=np.uint8), heatmap)
    _write_bytes_atomic(staging / heatmap_relative, _png_bytes(heatmap))
    _write_bytes_atomic(staging / overlay_relative, _png_bytes(overlay))
    native_meta = _hash_size(staging / native_relative, "B.2 native CAM")
    normalized_meta = _hash_size(staging / normalized_relative, "B.2 normalized CAM")
    heatmap_meta = _hash_size(staging / heatmap_relative, "B.2 heatmap")
    overlay_meta = _hash_size(staging / overlay_relative, "B.2 overlay")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "physical_id": pending.physical_id,
        "pilot_case": dict(pending.pilot_case),
        "execution_contract": asdict(pending.contract),
        "target": {
            "class_index": pending.target_class_index,
            "class_name": result.target_class_name,
            "gradient_source": "selected_image_target_class_logit",
        },
        "acceptance": {
            "stored_prediction_parity_status": pending.stored_parity_status,
            "execution_contract_verification_status": pending.execution_verification_status,
            "target_class_verification_status": pending.target_verification_status,
            "activation_valid": True,
            "gradient_valid": True,
            "gradient_nonzero": result.gradient_nonzero_count > 0,
            "cam_numerical_valid": True,
            "spatial_comparable": result.spatial_comparable,
        },
        "source_identity": {
            "source_file_sha256": pending.loaded_selected.source_file_sha256 if pending.loaded_selected else "",
            "decoded_pixel_sha256": pending.loaded_selected.decoded_pixel_sha256 if pending.loaded_selected else "",
            "model_input_tensor_sha256": pending.loaded_selected.model_input_tensor_sha256 if pending.loaded_selected else "",
        },
        "checkpoint_provenance": checkpoint_provenance,
        "runtime_versions": phase10.runtime_versions(),
        "forward": asdict(result.forward),
        "target_layer": checkpoint_provenance.get("target_layer", {}),
        "activation_shape": list(result.activation_shape),
        "gradient_shape": list(result.gradient_shape),
        "activation_dtype": result.activation_dtype,
        "gradient_dtype": result.gradient_dtype,
        "aggregation_dtype": "float32",
        "gradient_scaling": {"used": False, "unscaling": "not_applicable_no_gradscaler_or_optimizer_step"},
        "activation_statistics": dict(result.activation_statistics),
        "gradient_statistics": dict(result.gradient_statistics),
        "cam_statistics": dict(result.cam_statistics),
        "gradient_nonzero_count": result.gradient_nonzero_count,
        "gradient_abs_maximum": result.gradient_abs_maximum,
        "degenerate_map": result.degenerate_map,
        "degenerate_reason": result.degenerate_reason,
        "normalization_method": result.normalization_method,
        "interpolation": {"mode": "bilinear", "align_corners": False},
        "artifacts": {
            "native_cam": {"path": native_relative.as_posix(), **native_meta},
            "normalized_cam": {"path": normalized_relative.as_posix(), **normalized_meta},
            "heatmap": {"path": heatmap_relative.as_posix(), **heatmap_meta},
            "overlay": {"path": overlay_relative.as_posix(), **overlay_meta},
        },
    }
    _write_json(staging / metadata_relative, metadata)
    metadata_meta = _hash_size(staging / metadata_relative, "B.2 metadata")
    row = {
        **base,
        "artifact_status": "degenerate" if result.degenerate_map else "valid",
        "artifact_status_reason": result.degenerate_reason or "",
        "activation_valid": True,
        "gradient_valid": True,
        "gradient_nonzero": result.gradient_nonzero_count > 0,
        "cam_numerical_valid": True,
        "spatial_comparable": result.spatial_comparable,
        "native_height": result.native_cam.shape[0],
        "native_width": result.native_cam.shape[1],
        "activation_dtype": result.activation_dtype,
        "gradient_dtype": result.gradient_dtype,
        "aggregation_dtype": "float32",
        "native_cam_path": native_relative.as_posix(),
        "normalized_cam_path": normalized_relative.as_posix(),
        "heatmap_path": heatmap_relative.as_posix(),
        "overlay_path": overlay_relative.as_posix(),
        "metadata_path": metadata_relative.as_posix(),
        "native_cam_sha256": native_meta["sha256"],
        "normalized_cam_sha256": normalized_meta["sha256"],
        "heatmap_sha256": heatmap_meta["sha256"],
        "overlay_sha256": overlay_meta["sha256"],
        "bytes_total": sum(int(item["size_bytes"]) for item in (native_meta, normalized_meta, heatmap_meta, overlay_meta, metadata_meta)),
    }
    numerical = {
        "physical_id": pending.physical_id,
        "activation_minimum": result.activation_statistics["minimum"],
        "activation_maximum": result.activation_statistics["maximum"],
        "activation_mean": result.activation_statistics["mean"],
        "activation_sum": result.activation_statistics["sum"],
        "gradient_minimum": result.gradient_statistics["minimum"],
        "gradient_maximum": result.gradient_statistics["maximum"],
        "gradient_mean": result.gradient_statistics["mean"],
        "gradient_sum": result.gradient_statistics["sum"],
        "gradient_nonzero_count": result.gradient_nonzero_count,
        "gradient_abs_maximum": result.gradient_abs_maximum,
        "native_cam_minimum": result.cam_statistics["native_cam_minimum"],
        "native_cam_maximum": result.cam_statistics["native_cam_maximum"],
        "native_cam_positive_mass": result.cam_statistics["native_cam_positive_mass"],
        "native_cam_positive_pixel_count": result.cam_statistics["native_cam_positive_pixel_count"],
        "degenerate_map": result.degenerate_map,
        "degenerate_reason": result.degenerate_reason or "",
        "underflow_or_zero_gradient_indicator": result.gradient_nonzero_count == 0,
        "overflow_or_nonfinite_indicator": False,
    }
    return row, numerical



def _import_pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exception:  # pragma: no cover
        raise PrecisionAwareGradCamError("Matplotlib is required for B.2 case-level figures.") from exception
    return plt


def _save_figure(figure: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    figure.tight_layout()
    figure.savefig(temporary, format="png", dpi=180, bbox_inches="tight", facecolor="white")
    temporary.replace(path)


def create_case_figures(
    staging: Path,
    pending: Sequence[PendingPhysicalCam],
    execution_rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Render preliminary same-target AMP/FP32 case panels, not a final dashboard."""
    plt = _import_pyplot()
    figures: list[str] = []
    emitted_comparison_paths: set[str] = set()
    by_key = {(item.pilot_case["pilot_case_id"], item.contract.identifier, item.target_class_index): item for item in pending}
    execution_by_case_contract = {
        (str(row["pilot_case_id"]), str(row["contract_id"])): row for row in execution_rows
    }
    case_ids = sorted({str(item.pilot_case["pilot_case_id"]) for item in pending})
    for pilot_case_id in case_ids:
        items = [item for item in pending if item.pilot_case["pilot_case_id"] == pilot_case_id]
        if not items:
            continue
        source = next((item.loaded_selected for item in items if item.loaded_selected is not None), None)
        if source is None:
            continue
        source_relative = _write_case_source(staging, source)
        if source_relative not in figures:
            figures.append(source_relative)
        targets = sorted({item.target_class_index for item in items})
        for target in targets:
            amp = by_key.get((pilot_case_id, "single_amp_batch1", target))
            fp32 = by_key.get((pilot_case_id, "single_fp32_batch1", target))
            if amp is None or fp32 is None or amp.result is None or fp32.result is None:
                continue
            amp_row = execution_by_case_contract.get((pilot_case_id, "single_amp_batch1"))
            fp32_row = execution_by_case_contract.get((pilot_case_id, "single_fp32_batch1"))
            if amp_row is None or fp32_row is None:
                continue
            difference = np.abs(amp.result.normalized_cam_224 - fp32.result.normalized_cam_224)
            figure, axes = plt.subplots(2, 4, figsize=(15, 8))
            source_rgb = source.display_rgb
            amp_heatmap = _heatmap_rgb(amp.result.normalized_cam_224)
            fp32_heatmap = _heatmap_rgb(fp32.result.normalized_cam_224)
            panels = (
                (axes[0, 0], source_rgb, "Original MRI · exact 224×224 model input"),
                (axes[0, 1], amp_heatmap, f"Single-image AMP · target {phase08.INDEX_TO_CLASS[target]}"),
                (axes[0, 2], fp32_heatmap, f"Single-image FP32 · target {phase08.INDEX_TO_CLASS[target]}"),
                (axes[0, 3], difference, "Same-target absolute difference", "magma"),
                (axes[1, 0], _overlay(source_rgb, amp_heatmap), "AMP overlay"),
                (axes[1, 1], _overlay(source_rgb, fp32_heatmap), "FP32 overlay"),
            )
            for panel in panels:
                axis, image, title, *optional_cmap = panel
                if optional_cmap:
                    axis.imshow(image, cmap=optional_cmap[0], vmin=0, vmax=1)
                else:
                    axis.imshow(image, vmin=0, vmax=255)
                axis.set_title(title, fontsize=9)
                axis.axis("off")
            class_labels = [name.replace("_tumor", "") for name in phase08.CLASS_NAMES]
            positions = np.arange(4)
            axes[1, 2].bar(positions - 0.18, [amp_row[f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}"] for index in range(4)], width=0.36, label="AMP", color="#0f766e")
            axes[1, 2].bar(positions + 0.18, [fp32_row[f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}"] for index in range(4)], width=0.36, label="FP32", color="#7c3aed")
            axes[1, 2].set_ylim(0, 1)
            axes[1, 2].set_xticks(positions, class_labels, rotation=35, ha="right", fontsize=7)
            axes[1, 2].set_title("Four-class probability comparison", fontsize=9)
            axes[1, 2].legend(fontsize=8)
            axes[1, 2].grid(axis="y", alpha=0.25)
            agreement = int(amp_row["execution_predicted_class_index"]) == int(fp32_row["execution_predicted_class_index"])
            axes[1, 3].axis("off")
            axes[1, 3].text(
                0.02,
                0.95,
                "Execution contracts\n\n"
                f"AMP prediction: {amp_row['execution_predicted_class_name']}\n"
                f"FP32 prediction: {fp32_row['execution_predicted_class_name']}\n"
                f"Prediction agreement: {agreement}\n"
                f"Precision-sensitive: {not agreement}\n"
                f"Target class: {phase08.INDEX_TO_CLASS[target]}\n"
                f"AMP degenerate: {amp.result.degenerate_map}\n"
                f"FP32 degenerate: {fp32.result.degenerate_map}",
                va="top",
                fontsize=9,
            )
            figure.suptitle(
                f"{items[0].pilot_case['experiment_id']} · {items[0].pilot_case['canonical_source_path']} · same explicit target comparison",
                fontsize=11,
            )
            relative = Path("figures") / f"{pilot_case_id}__target_{target}_precision_comparison.png"
            relative_text = relative.as_posix()
            if relative_text in emitted_comparison_paths or (staging / relative).exists():
                plt.close(figure)
                raise PrecisionAwareGradCamError(
                    f"Duplicate B.2 comparison figure path is forbidden: {relative_text}"
                )
            _save_figure(figure, staging / relative)
            plt.close(figure)
            emitted_comparison_paths.add(relative_text)
            figures.append(relative_text)
    return figures


def _copy_tree_create_only(source: Path, destination: Path) -> None:
    if source.is_symlink():
        raise PrecisionAwareGradCamError(f"Staged B.2 output may not be a symlink: {source}")
    if source.is_dir():
        try:
            destination.mkdir()
        except FileExistsError as exception:
            raise PrecisionAwareGradCamError(f"B.2 output child exists: {destination}") from exception
        for child in sorted(source.iterdir(), key=lambda item: item.name):
            _copy_tree_create_only(child, destination / child.name)
        return
    if not source.is_file():
        raise PrecisionAwareGradCamError(f"Staged B.2 output is not regular: {source}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(destination, flags, 0o644)
    except FileExistsError as exception:
        raise PrecisionAwareGradCamError(f"B.2 output child exists: {destination}") from exception
    with source.open("rb") as input_stream, os.fdopen(descriptor, "wb", closefd=True) as output_stream:
        while chunk := input_stream.read(1024 * 1024):
            output_stream.write(chunk)
        output_stream.flush()
        os.fsync(output_stream.fileno())


def _publish(staging: Path, output_dir: Path, *, completed: bool) -> Path:
    output = Path(output_dir)
    if output.exists():
        raise PrecisionAwareGradCamError(f"Refusing to overwrite existing B.2 output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.mkdir()
    except FileExistsError as exception:
        raise PrecisionAwareGradCamError(f"B.2 output appeared during publication: {output}") from exception
    marker = output / INCOMPLETE_MARKER
    _write_bytes_atomic(marker, b"Phase 10B.2 precision-aware Grad-CAM publication incomplete\n")
    try:
        for child in sorted(staging.iterdir(), key=lambda item: item.name):
            _copy_tree_create_only(child, output / child.name)
        if completed:
            marker.unlink()
        return output
    except Exception:
        raise


def _output_fingerprints(root: Path, *, excluded: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_dir() or path.name in excluded:
            continue
        if path.is_symlink() or not path.is_file():
            raise PrecisionAwareGradCamError(f"B.2 output contains unsafe artifact: {path}")
        rows.append({"path": path.relative_to(root).as_posix(), "sha256": phase10.sha256_file(path), "size_bytes": path.stat().st_size})
    return rows



def _manifest(execution: B2Execution, *, status: str, figures: Sequence[str] = ()) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "status": status,
        "generated_at_utc": utc_now(),
        "validation_only": True,
        "pilot_case_count": len(execution.selection.rows),
        "preflight_directory": phase10.project_relative(execution.inputs.preflight_dir),
        "diagnostic_directory": phase10.project_relative(execution.inputs.diagnostic_dir),
        "preflight_input_fingerprints": execution.inputs.preflight_inputs,
        "diagnostic_input_fingerprints": execution.inputs.diagnostic_inputs,
        "current_input_fingerprints": execution.inputs.input_fingerprints,
        "execution_contracts": [asdict(contract) for contract in CONTRACTS],
        "strict_original_amp_parity_tolerance": STRICT_PARITY_TOLERANCE,
        "gradient_scaling": {"used": False, "unscaling": "not_applicable_no_gradscaler_or_optimizer_step"},
        "selection": {
            "required_e04_precision_sensitive_cases": list(PRECISION_SENSITIVE_E04_PATHS),
            "empty_requested_cohorts": list(execution.selection.empty_requested_cohorts),
            "low_margin_thresholds": dict(execution.selection.low_margin_thresholds),
        },
        "figures": list(figures),
        "figure_naming_version": FIGURE_NAMING_VERSION,
        "safety": {
            "test_prediction_artifacts_loaded": False,
            "test_images_resolved_decoded_or_inferred": False,
            "test_inference_performed": False,
            "training_performed": False,
            "optimizer_step_performed": False,
            "checkpoint_modified": False,
            "stored_predictions_modified": False,
            "dataset_assignments_modified": False,
            "tolerance_relaxed": False,
            "precision_sensitive_cases_excluded": False,
            "final_model_selected": False,
            "clinical_claims_generated": False,
            "original_phase10b_gradcam_acceptance_policy_modified": False,
        },
    }


def _verify_one_b2_physical(root: Path, row: Mapping[str, Any]) -> None:
    """Verify B.2 CAM semantic identity, numeric bounds, and artifact hashes."""
    if row["artifact_status"] not in {"valid", "degenerate"}:
        raise PrecisionAwareGradCamError("Completed B.2 bundle contains a failed or unknown physical CAM status.")
    native: np.ndarray | None = None
    normalized: np.ndarray | None = None
    for field, expected_key, npz_key, shape in (
        ("native_cam_path", "native_cam_sha256", "native_cam", (int(row["native_height"]), int(row["native_width"]))),
        ("normalized_cam_path", "normalized_cam_sha256", "normalized_cam_224", (224, 224)),
    ):
        target = root / _safe_relative(str(row[field]))
        actual = phase10.sha256_file(phase10.require_regular_file(target, field))
        if actual != str(row[expected_key]):
            raise PrecisionAwareGradCamError(f"B.2 physical CAM hash mismatch for {row['physical_id']} {field}.")
        array = phase10.load_npz_array(target, npz_key, shape)
        if field == "native_cam_path":
            native = array
        else:
            normalized = array
    assert native is not None and normalized is not None
    if np.any(native < -phase10.CAM_EPSILON):
        raise PrecisionAwareGradCamError("B.2 native post-ReLU CAM contains negative values.")
    if np.any(normalized < -phase10.CAM_EPSILON) or np.any(normalized > 1.0 + phase10.CAM_EPSILON):
        raise PrecisionAwareGradCamError("B.2 normalized CAM is outside its declared [0, 1] display range.")
    artifact_fields = (
        ("heatmap_path", "heatmap_sha256", "heatmap"),
        ("overlay_path", "overlay_sha256", "overlay"),
    )
    for field, expected_key, _ in artifact_fields:
        target = root / _safe_relative(str(row[field]))
        actual = phase10.sha256_file(phase10.require_regular_file(target, field))
        if actual != str(row[expected_key]):
            raise PrecisionAwareGradCamError(f"B.2 physical image hash mismatch for {row['physical_id']} {field}.")
    metadata = _json_object(root / _safe_relative(str(row["metadata_path"])), "B.2 physical metadata")
    if metadata.get("physical_id") != row["physical_id"]:
        raise PrecisionAwareGradCamError("B.2 physical metadata identity mismatch.")
    pilot_case = _require_mapping(metadata.get("pilot_case"), "B.2 physical metadata pilot_case")
    contract = _require_mapping(metadata.get("execution_contract"), "B.2 physical metadata execution_contract")
    target_info = _require_mapping(metadata.get("target"), "B.2 physical metadata target")
    if (
        pilot_case.get("pilot_case_id") != row["pilot_case_id"]
        or pilot_case.get("case_id") != row["case_id"]
        or pilot_case.get("experiment_id") != row["experiment_id"]
        or pilot_case.get("canonical_source_path") != row["canonical_source_path"]
        or contract.get("identifier") != row["execution_contract_id"]
        or int(target_info.get("class_index", -1)) != int(row["target_class_index"])
        or target_info.get("class_name") != row["target_class_name"]
    ):
        raise PrecisionAwareGradCamError("B.2 physical metadata semantic fields differ from physical manifest.")
    artifacts = _require_mapping(metadata.get("artifacts"), "B.2 physical metadata artifacts")
    expected_artifacts = {
        "native_cam": ("native_cam_path", "native_cam_sha256"),
        "normalized_cam": ("normalized_cam_path", "normalized_cam_sha256"),
        "heatmap": ("heatmap_path", "heatmap_sha256"),
        "overlay": ("overlay_path", "overlay_sha256"),
    }
    for artifact_name, (path_field, hash_field) in expected_artifacts.items():
        artifact = _require_mapping(artifacts.get(artifact_name), f"B.2 metadata artifact {artifact_name}")
        if artifact.get("path") != row[path_field] or artifact.get("sha256") != row[hash_field]:
            raise PrecisionAwareGradCamError("B.2 metadata artifact reference differs from physical manifest.")


def verify_b2_bundle(
    output_dir: Path,
    *,
    require_figure_integrity: bool = True,
) -> dict[str, Any]:
    """Verify only a completed B.2 bundle without reading models or source images."""
    root = Path(output_dir)
    if root.is_symlink() or not root.is_dir():
        raise PrecisionAwareGradCamError(f"B.2 output is missing or unsafe: {root}")
    root = root.resolve()
    if (root / INCOMPLETE_MARKER).exists():
        raise PrecisionAwareGradCamError("B.2 bundle is incomplete or contains retained failure diagnostics; it is not successfully verified.")
    manifest = _json_object(root / "run_manifest.json", "B.2 run_manifest.json")
    summary = _json_object(root / "final_summary.json", "B.2 final_summary.json")
    if manifest.get("phase_version") != PHASE_VERSION or manifest.get("status") != "completed":
        raise PrecisionAwareGradCamError("B.2 manifest is not a completed B.2 pilot.")
    if summary.get("status") != "completed_validation_only_precision_aware_gradcam_pilot":
        raise PrecisionAwareGradCamError("B.2 final summary is not completed.")
    selection = _read_exact_csv(root / "pilot_case_manifest.csv", PILOT_CASE_FIELDS, "pilot_case_manifest.csv")
    if len(selection) != PILOT_CASE_COUNT or len({row["pilot_case_id"] for row in selection}) != PILOT_CASE_COUNT:
        raise PrecisionAwareGradCamError("B.2 pilot selection does not contain exactly 12 unique model-case records.")
    sensitive_selected = {
        row["canonical_source_path"]
        for row in selection
        if row["experiment_id"] == "E04" and row["precision_sensitive_case"].casefold() in {"true", "1"}
    }
    if sensitive_selected != set(PRECISION_SENSITIVE_E04_PATHS):
        raise PrecisionAwareGradCamError("B.2 pilot omitted or changed a required E04 precision-sensitive case.")
    execution_rows = _read_exact_csv(root / "execution_contract_records.csv", EXECUTION_FIELDS, "execution_contract_records.csv")
    if len(execution_rows) != PILOT_CASE_COUNT * len(CONTRACTS):
        raise PrecisionAwareGradCamError("B.2 execution-contract coverage is incomplete.")
    execution_keys = {(row["pilot_case_id"], row["contract_id"]) for row in execution_rows}
    if len(execution_keys) != len(execution_rows):
        raise PrecisionAwareGradCamError("B.2 execution-contract records repeat a case/contract key.")
    if {row["contract_id"] for row in execution_rows} != set(CONTRACT_BY_ID):
        raise PrecisionAwareGradCamError("B.2 execution-contract records do not contain all approved contracts.")
    role_rows = _read_exact_csv(root / "explanation_role_manifest.csv", ROLE_FIELDS, "explanation_role_manifest.csv")
    roles_by_case: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in role_rows:
        roles_by_case[row["pilot_case_id"]].append(row)
    required_roles = {
        ("original_stored_predicted_class", "original_amp_batch32"),
        ("amp_execution_predicted_class", "single_amp_batch1"),
        ("fp32_execution_predicted_class", "single_fp32_batch1"),
        ("ground_truth_class", "original_amp_batch32"),
        ("ground_truth_class", "single_amp_batch1"),
        ("ground_truth_class", "single_fp32_batch1"),
    }
    for selected in selection:
        roles = roles_by_case.get(selected["pilot_case_id"], [])
        available_roles = {(row["role"], row["execution_contract_id"]) for row in roles}
        if not required_roles.issubset(available_roles):
            raise PrecisionAwareGradCamError("B.2 role manifest lacks required explicit target semantics for a pilot case.")
        if not any(row["role"] == "same_target_precision_comparison" for row in roles):
            raise PrecisionAwareGradCamError("B.2 role manifest lacks a same-target precision comparison role.")
        for row in roles:
            if row["role"] == "ground_truth_class" and row["retrospective_research_analysis_only"].casefold() not in {"true", "1"}:
                raise PrecisionAwareGradCamError("B.2 ground-truth role lacks its retrospective-only label.")
    physical_rows = _read_exact_csv(root / "physical_cam_manifest.csv", PHYSICAL_FIELDS, "physical_cam_manifest.csv")
    if len({row["physical_id"] for row in physical_rows}) != len(physical_rows):
        raise PrecisionAwareGradCamError("B.2 physical manifest repeats a physical identifier.")
    physical_semantic_keys = {
        (row["pilot_case_id"], row["execution_contract_id"], row["target_class_index"])
        for row in physical_rows
    }
    if len(physical_semantic_keys) != len(physical_rows):
        raise PrecisionAwareGradCamError("B.2 physical manifest repeats a pilot-case/contract/target semantic key.")
    physical_by_id = {row["physical_id"]: row for row in physical_rows}
    for row in role_rows:
        if row["physical_id"]:
            physical = physical_by_id.get(row["physical_id"])
            if physical is None:
                raise PrecisionAwareGradCamError("B.2 role references a missing physical CAM.")
            if (
                physical["pilot_case_id"] != row["pilot_case_id"]
                or physical["target_class_index"] != row["target_class_index"]
                or physical["execution_contract_id"] != row["execution_contract_id"]
            ):
                raise PrecisionAwareGradCamError("B.2 role physical CAM does not match its case, target, or contract semantics.")
        for field, expected_contract in (("left_physical_id", "single_amp_batch1"), ("right_physical_id", "single_fp32_batch1")):
            if row[field]:
                physical = physical_by_id.get(row[field])
                if physical is None:
                    raise PrecisionAwareGradCamError("B.2 same-target role references a missing physical CAM.")
                if (
                    physical["pilot_case_id"] != row["pilot_case_id"]
                    or physical["target_class_index"] != row["target_class_index"]
                    or physical["execution_contract_id"] != expected_contract
                ):
                    raise PrecisionAwareGradCamError("B.2 same-target role physical CAM semantics are inconsistent.")
    for row in physical_rows:
        _verify_one_b2_physical(root, row)
    _read_exact_csv(root / "prediction_agreement.csv", PREDICTION_AGREEMENT_FIELDS, "prediction_agreement.csv")
    spatial_rows = _read_exact_csv(root / "spatial_comparison.csv", SPATIAL_FIELDS, "spatial_comparison.csv")
    _read_exact_csv(root / "numerical_diagnostics.csv", NUMERICAL_FIELDS, "numerical_diagnostics.csv")
    provenance_dir = root / "checkpoint_provenance"
    expected_provenance = {f"{identifier}.json" for identifier in {row["experiment_id"] for row in selection}}
    if provenance_dir.is_symlink() or not provenance_dir.is_dir() or {path.name for path in provenance_dir.iterdir()} != expected_provenance:
        raise PrecisionAwareGradCamError("B.2 checkpoint provenance does not match pilot experiment coverage.")
    figure_audit = _b2_figure_audit(root, manifest, summary, selection, spatial_rows)
    if summary.get("figure_naming_version", manifest.get("figure_naming_version")) != manifest.get("figure_naming_version"):
        figure_audit = {**figure_audit, "summary_figure_naming_version_matches": False}
    else:
        figure_audit = {**figure_audit, "summary_figure_naming_version_matches": True}
    figure_errors = _figure_audit_errors(figure_audit)
    if figure_audit["summary_figure_naming_version_matches"] is not True:
        figure_errors.append("summary_figure_naming_version_matches")
    if require_figure_integrity and figure_errors:
        raise PrecisionAwareGradCamError(
            "B.2 figure inventory is incomplete or inconsistent: " + ", ".join(sorted(set(figure_errors)))
        )
    fingerprints = _json_object(root / "output_asset_fingerprints.json", "B.2 output_asset_fingerprints.json")
    expected_files = fingerprints.get("files")
    if not isinstance(expected_files, list):
        raise PrecisionAwareGradCamError("B.2 output fingerprint schema is invalid.")
    actual_files = _output_fingerprints(root, excluded={"output_asset_fingerprints.json"})
    if expected_files != actual_files:
        raise PrecisionAwareGradCamError("B.2 output artifact fingerprints do not match the bundle.")
    return {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "completed_b2_bundle_verified": True,
        "pilot_case_count": len(selection),
        "execution_contract_record_count": len(execution_rows),
        "physical_cam_count": len(physical_rows),
        "role_count": len(role_rows),
        "figure_audit": figure_audit,
        "figure_integrity_required": require_figure_integrity,
        "test_prediction_artifacts_loaded": False,
        "test_images_decoded_or_inferred": False,
    }


def write_b2_bundle(execution: B2Execution, output_dir: Path) -> Path:
    """Publish B.2 assets create-only; failed maps retain an incomplete diagnostic bundle."""
    output = Path(output_dir)
    if output.exists():
        raise PrecisionAwareGradCamError(f"Refusing to overwrite existing B.2 output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".phase10b2_precision_gradcam_", dir=output.parent))
    try:
        _write_json(staging / "run_manifest.json", _manifest(execution, status="generating"))
        _write_json(staging / "environment.json", {**phase10.runtime_versions(), "cuda_available": torch.cuda.is_available()})
        _write_json(staging / "input_fingerprints.json", dict(execution.inputs.input_fingerprints))
        _write_json(staging / "source_snapshot_before.json", dict(execution.source_snapshot_before))
        _write_json(staging / "source_snapshot_after.json", dict(execution.source_snapshot_after))
        _write_csv(staging / "pilot_case_manifest.csv", PILOT_CASE_FIELDS, execution.selection.rows)
        _write_csv(staging / "execution_contract_records.csv", EXECUTION_FIELDS, execution.execution_rows)
        _write_csv(staging / "explanation_role_manifest.csv", ROLE_FIELDS, execution.role_rows)
        _write_csv(staging / "prediction_agreement.csv", PREDICTION_AGREEMENT_FIELDS, execution.prediction_agreement_rows)
        (staging / "checkpoint_provenance").mkdir()
        for identifier, provenance in sorted(execution.checkpoint_provenance.items()):
            _write_json(staging / "checkpoint_provenance" / f"{identifier}.json", provenance)

        physical_rows: list[dict[str, Any]] = []
        numerical_rows: list[dict[str, Any]] = []
        for pending in execution.pending_physical:
            row, numerical = _physical_artifact(
                staging,
                pending,
                execution.checkpoint_provenance[str(pending.pilot_case["experiment_id"])],
            )
            physical_rows.append(row)
            numerical_rows.append(numerical)
        _write_csv(staging / "physical_cam_manifest.csv", PHYSICAL_FIELDS, physical_rows)
        _write_csv(staging / "numerical_diagnostics.csv", NUMERICAL_FIELDS, numerical_rows)
        spatial_rows = spatial_comparisons(execution.pending_physical)
        _write_csv(staging / "spatial_comparison.csv", SPATIAL_FIELDS, spatial_rows)
        figures = create_case_figures(staging, execution.pending_physical, execution.execution_rows)
        _write_jsonl(staging / "generation_events.jsonl", execution.events)

        completed = not execution.has_failures
        summary = {
            "schema_version": SCHEMA_VERSION,
            "phase_version": PHASE_VERSION,
            "status": "completed_validation_only_precision_aware_gradcam_pilot" if completed else "failed_physical_cam_generation",
            "validation_only": True,
            "pilot_case_count": len(execution.selection.rows),
            "execution_contract_record_count": len(execution.execution_rows),
            "physical_cam_count": len(physical_rows),
            "physical_cam_failure_count": sum(row["artifact_status"] == "failed" for row in physical_rows),
            "spatial_comparison_count": len(spatial_rows),
            "source_identity_unchanged": execution.source_snapshot_before == execution.source_snapshot_after,
            "input_fingerprints_unchanged": execution.input_fingerprints_before == execution.input_fingerprints_after,
            "runtime_seconds": execution.runtime_seconds,
            "figures": figures,
            "figure_naming_version": FIGURE_NAMING_VERSION,
            "limitations": [
                "A precision-induced class flip is recorded as an execution-contract finding, not proof that FP32 is universally superior.",
                "An FP32 explanation whose prediction differs from the original stored AMP prediction is not labelled as an exact explanation of the original AMP execution.",
                "Same-target spatial similarity describes aligned Grad-CAM maps only. It is not clinical localization accuracy or causal explanation quality.",
                "No Test prediction artifact or Test image is loaded, decoded, or inferred.",
                "No final model selection or clinical claim is produced.",
            ],
            "safety": _manifest(execution, status="completed")["safety"],
        }
        _write_json(staging / "final_summary.json", summary)
        _write_json(staging / "run_manifest.json", _manifest(execution, status="completed" if completed else "failed" , figures=figures))
        if completed:
            _write_json(
                staging / "output_asset_fingerprints.json",
                {"schema_version": SCHEMA_VERSION, "phase_version": PHASE_VERSION, "files": _output_fingerprints(staging, excluded={"output_asset_fingerprints.json"})},
            )
            verification = verify_b2_bundle(staging)
            _write_json(staging / "artifact_integrity_report.json", verification)
            _write_json(
                staging / "output_asset_fingerprints.json",
                {"schema_version": SCHEMA_VERSION, "phase_version": PHASE_VERSION, "files": _output_fingerprints(staging, excluded={"output_asset_fingerprints.json"})},
            )
        else:
            _write_json(
                staging / "artifact_integrity_report.json",
                {"schema_version": SCHEMA_VERSION, "phase_version": PHASE_VERSION, "completed_b2_bundle_verified": False, "reason": "physical_cam_failure_retained_in_incomplete_bundle"},
            )
        return _publish(staging, output, completed=completed)
    finally:
        shutil.rmtree(staging, ignore_errors=True)



def _csv_bool(value: Any) -> bool:
    return str(value).strip().casefold() in {"true", "1"}


def _b2_figure_audit(
    root: Path,
    manifest: Mapping[str, Any],
    summary: Mapping[str, Any],
    selection: Sequence[Mapping[str, str]],
    spatial_rows: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    """Prove figure inventory completeness from semantic comparison records.

    Legacy v1 paths are reconstructed with case_id and therefore reveal the
    historical cross-experiment collision. New generation uses pilot_case_id.
    """
    naming_version = str(manifest.get("figure_naming_version") or "legacy_case_id_target_v1")
    source_paths = {
        f"figures/{row['case_id']}__original_mri.png"
        for row in selection
    }
    comparison_by_path: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in spatial_rows:
        # Every spatial record corresponds to one requested AMP/FP32 comparison
        # panel when both physical maps were generated. A completed bundle has no
        # failed physical assets, so the semantic record is authoritative.
        if naming_version == FIGURE_NAMING_VERSION:
            path = f"figures/{row['pilot_case_id']}__target_{row['target_class_index']}_precision_comparison.png"
        else:
            path = f"figures/{row['case_id']}__target_{row['target_class_index']}_precision_comparison.png"
        comparison_by_path[path].append(row)
    expected_comparison_paths = set(comparison_by_path)
    expected_paths = source_paths | expected_comparison_paths
    duplicate_semantic_paths = {
        path: [
            {
                "pilot_case_id": item["pilot_case_id"],
                "experiment_id": item["experiment_id"],
                "target_class_index": item["target_class_index"],
                "comparison_id": item["comparison_id"],
            }
            for item in rows
        ]
        for path, rows in comparison_by_path.items()
        if len(rows) > 1
    }
    missing_semantic_comparison_records = [
        {
            "pilot_case_id": item["pilot_case_id"],
            "experiment_id": item["experiment_id"],
            "target_class_index": item["target_class_index"],
            "comparison_id": item["comparison_id"],
            "collided_path": path,
        }
        for path, rows in comparison_by_path.items()
        for item in rows[1:]
    ]
    manifest_figures = manifest.get("figures")
    summary_figures = summary.get("figures")
    manifest_paths = [str(path) for path in manifest_figures] if isinstance(manifest_figures, list) else []
    summary_paths = [str(path) for path in summary_figures] if isinstance(summary_figures, list) else []
    figures_root = root / "figures"
    actual_paths: set[str] = set()
    unsafe_figure_entries: list[str] = []
    if figures_root.is_symlink() or not figures_root.is_dir():
        unsafe_figure_entries.append("figures_directory_missing_or_unsafe")
    else:
        for path in figures_root.rglob("*"):
            if path.is_dir():
                continue
            if path.is_symlink() or not path.is_file() or path.suffix.casefold() != ".png":
                unsafe_figure_entries.append(path.relative_to(root).as_posix())
                continue
            actual_paths.add(path.relative_to(root).as_posix())
    duplicate_manifest_paths = sorted({path for path in manifest_paths if manifest_paths.count(path) > 1})
    duplicate_summary_paths = sorted({path for path in summary_paths if summary_paths.count(path) > 1})
    return {
        "figure_naming_version": naming_version,
        "expected_source_figure_count": len(source_paths),
        "expected_comparison_figure_count": len(spatial_rows),
        "expected_unique_comparison_figure_count": len(expected_comparison_paths),
        "expected_unique_figure_count": len(expected_paths),
        "actual_png_figure_count": len(actual_paths),
        "manifest_figure_entry_count": len(manifest_paths),
        "summary_figure_entry_count": len(summary_paths),
        "duplicate_semantic_comparison_paths": duplicate_semantic_paths,
        "missing_semantic_comparison_records": missing_semantic_comparison_records,
        "duplicate_manifest_paths": duplicate_manifest_paths,
        "duplicate_summary_paths": duplicate_summary_paths,
        "missing_expected_paths": sorted(expected_paths - actual_paths),
        "unexpected_actual_paths": sorted(actual_paths - expected_paths),
        "manifest_paths_match_expected_set": set(manifest_paths) == expected_paths,
        "summary_paths_match_expected_set": set(summary_paths) == expected_paths,
        "manifest_summary_paths_match": manifest_paths == summary_paths,
        "unsafe_figure_entries": unsafe_figure_entries,
    }


def _figure_audit_errors(audit: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in (
        "duplicate_semantic_comparison_paths",
        "missing_semantic_comparison_records",
        "duplicate_manifest_paths",
        "duplicate_summary_paths",
        "missing_expected_paths",
        "unexpected_actual_paths",
        "unsafe_figure_entries",
    ):
        if audit.get(key):
            errors.append(key)
    for key in ("manifest_paths_match_expected_set", "summary_paths_match_expected_set", "manifest_summary_paths_match"):
        if audit.get(key) is not True:
            errors.append(key)
    return errors
