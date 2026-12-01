#!/usr/bin/env python3
"""Read-only Phase 10B.2 v2 figure repair and native-CAM stability analysis.

This module consumes an immutable completed B.2 v1 artifact bundle. It never
loads a model, checkpoint, raw MRI, Validation manifest, or Test artifact. It
rebuilds only derived figures and stability tables into a new create-only v2
bundle using verified v1 CAM arrays and source-preview PNGs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.stats import rankdata

import final_strategy_b_dataset as final_dataset
import generate_baseline_intelligence as phase08
import phase10_gradcam as phase10
import phase10b2_precision_gradcam as b2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
EXPLAINABILITY_DIR = REPORTS_DIR / "explainability"
DEFAULT_SOURCE_DIR = b2.DEFAULT_OUTPUT_DIR
DEFAULT_OUTPUT_DIR = EXPLAINABILITY_DIR / "phase10b2_precision_gradcam_pilot_v2"

PHASE_VERSION = "neuroscope-phase10b2-artifact-repair-native-cam-stability-v2"
SCHEMA_VERSION = "1.0"
INCOMPLETE_MARKER = ".incomplete_phase10b2_artifact_repair_v2_bundle"
TOP_K_FRACTION = 0.10
MAX_IMAGE_PIXELS = phase10.DEFAULT_MAX_IMAGE_PIXELS

STABILITY_FIELDS = (
    "comparison_id",
    "pilot_case_id",
    "case_id",
    "experiment_id",
    "canonical_source_path",
    "target_class_name",
    "target_class_index",
    "left_physical_id",
    "right_physical_id",
    "representation",
    "value_scale",
    "height",
    "width",
    "spatial_comparable",
    "exclusion_reason",
    "pearson_correlation",
    "spearman_correlation",
    "cosine_similarity",
    "mean_absolute_difference",
    "maximum_absolute_difference",
    "top_k_fraction",
    "top_k_count",
    "top_k_overlap_iou",
    "left_top_k_threshold",
    "right_top_k_threshold",
    "tie_handling",
    "source_spatial_pearson",
    "source_spatial_spearman",
    "source_spatial_cosine",
    "source_spatial_mad",
    "source_spatial_iou_10",
    "source_metric_consistency_status",
)

STABILITY_SUMMARY_FIELDS = (
    "representation",
    "value_scale",
    "pair_count",
    "valid_pair_count",
    "excluded_pair_count",
    "median_pearson_correlation",
    "median_spearman_correlation",
    "median_cosine_similarity",
    "median_mean_absolute_difference",
    "median_maximum_absolute_difference",
    "median_top_k_overlap_iou",
)

REPAIR_FIGURE_FIELDS = (
    "comparison_id",
    "pilot_case_id",
    "case_id",
    "experiment_id",
    "canonical_source_path",
    "target_class_name",
    "target_class_index",
    "left_physical_id",
    "right_physical_id",
    "source_preview_path",
    "repair_figure_path",
    "repair_figure_sha256",
    "repair_figure_size_bytes",
    "status",
    "reason",
)


class B2ArtifactRepairError(RuntimeError):
    """Raised when immutable B.2 v1 input or v2 output integrity fails."""


@dataclass(frozen=True)
class SourceB2Artifacts:
    """Verified numeric B.2 v1 inputs admitted to the v2 repair workflow."""

    root: Path
    manifest: Mapping[str, Any]
    summary: Mapping[str, Any]
    selection: tuple[Mapping[str, str], ...]
    execution_rows: tuple[Mapping[str, str], ...]
    physical_rows: tuple[Mapping[str, str], ...]
    spatial_rows: tuple[Mapping[str, str], ...]
    source_output_fingerprint: Mapping[str, Any]
    source_figure_audit: Mapping[str, Any]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise B2ArtifactRepairError(f"{label} must be a JSON object.")
    return value


def _read_json(path: Path, label: str) -> Mapping[str, Any]:
    checked = phase10.require_regular_file(path, label)
    try:
        return _require_mapping(json.loads(checked.read_text(encoding="utf-8")), label)
    except (OSError, json.JSONDecodeError) as exception:
        raise B2ArtifactRepairError(f"Could not read {label}: {exception}") from exception


def _read_csv(path: Path, fields: Sequence[str], label: str) -> list[dict[str, str]]:
    try:
        return phase08.read_csv_exact(path, fields, label)
    except phase08.BaselineIntelligenceError as exception:
        raise B2ArtifactRepairError(str(exception)) from exception


def _safe_relative(value: str) -> Path:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise B2ArtifactRepairError(f"Unsafe artifact-relative path: {value}")
    return Path(*path.parts)


def _csv_bool(value: Any) -> bool:
    return str(value).strip().casefold() in {"true", "1"}


def _source_fingerprint(root: Path) -> dict[str, Any]:
    return phase10.file_fingerprint(root / "output_asset_fingerprints.json", "source B.2 output_asset_fingerprints.json")


def load_verified_v1_artifacts(source_dir: Path) -> SourceB2Artifacts:
    """Read B.2 v1 numeric artifacts while recording, not accepting, figure defects."""
    root = Path(source_dir)
    try:
        verification = b2.verify_b2_bundle(root, require_figure_integrity=False)
    except b2.PrecisionAwareGradCamError as exception:
        raise B2ArtifactRepairError(str(exception)) from exception
    if not bool(verification.get("completed_b2_bundle_verified")):
        raise B2ArtifactRepairError("Source B.2 bundle failed numeric artifact verification.")
    root = root.resolve()
    manifest = _read_json(root / "run_manifest.json", "source B.2 run_manifest.json")
    summary = _read_json(root / "final_summary.json", "source B.2 final_summary.json")
    selection = tuple(_read_csv(root / "pilot_case_manifest.csv", b2.PILOT_CASE_FIELDS, "source pilot_case_manifest.csv"))
    execution_rows = tuple(_read_csv(root / "execution_contract_records.csv", b2.EXECUTION_FIELDS, "source execution_contract_records.csv"))
    physical_rows = tuple(_read_csv(root / "physical_cam_manifest.csv", b2.PHYSICAL_FIELDS, "source physical_cam_manifest.csv"))
    spatial_rows = tuple(_read_csv(root / "spatial_comparison.csv", b2.SPATIAL_FIELDS, "source spatial_comparison.csv"))
    return SourceB2Artifacts(
        root=root,
        manifest=manifest,
        summary=summary,
        selection=selection,
        execution_rows=execution_rows,
        physical_rows=physical_rows,
        spatial_rows=spatial_rows,
        source_output_fingerprint=_source_fingerprint(root),
        source_figure_audit=verification.get("figure_audit", {}),
    )


def _load_array(root: Path, row: Mapping[str, str], field: str, key: str, shape: tuple[int, int]) -> np.ndarray:
    try:
        return phase10.load_npz_array(root / _safe_relative(row[field]), key, shape)
    except phase10.Phase10BError as exception:
        raise B2ArtifactRepairError(str(exception)) from exception


def _minmax(array: np.ndarray) -> tuple[np.ndarray, bool, str | None]:
    values = np.asarray(array, dtype=np.float32)
    if not np.isfinite(values).all():
        raise B2ArtifactRepairError("CAM array contains non-finite values.")
    minimum = float(values.min())
    maximum = float(values.max())
    if maximum - minimum <= phase10.CAM_EPSILON:
        return np.zeros_like(values, dtype=np.float32), True, "zero_or_near_constant_map"
    return ((values - minimum) / (maximum - minimum)).astype(np.float32, copy=False), False, None


def _top_k_mask(values: np.ndarray, fraction: float = TOP_K_FRACTION) -> tuple[np.ndarray, int, float]:
    """Select an exact deterministic top-k region using row-major tie breaks."""
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(flat).all():
        raise B2ArtifactRepairError("Top-k selection received non-finite CAM values.")
    count = max(1, int(math.ceil(fraction * flat.size)))
    order = np.lexsort((np.arange(flat.size), -flat))
    selected = order[:count]
    mask = np.zeros(flat.size, dtype=bool)
    mask[selected] = True
    return mask.reshape(values.shape), count, float(flat[selected[-1]])


def _metrics(
    left: np.ndarray,
    right: np.ndarray,
    *,
    representation: str,
    value_scale: str,
    base: Mapping[str, str],
    source_spatial: Mapping[str, str],
) -> dict[str, Any]:
    if left.shape != right.shape or left.ndim != 2:
        raise B2ArtifactRepairError("Stability comparison requires equal two-dimensional CAM arrays.")
    left_values = np.asarray(left, dtype=np.float64)
    right_values = np.asarray(right, dtype=np.float64)
    if not np.isfinite(left_values).all() or not np.isfinite(right_values).all():
        raise B2ArtifactRepairError("Stability comparison received non-finite CAM values.")
    base_row = {
        "comparison_id": base["comparison_id"],
        "pilot_case_id": base["pilot_case_id"],
        "case_id": base["case_id"],
        "experiment_id": base["experiment_id"],
        "canonical_source_path": base["canonical_source_path"],
        "target_class_name": base["target_class_name"],
        "target_class_index": base["target_class_index"],
        "left_physical_id": base["left_physical_id"],
        "right_physical_id": base["right_physical_id"],
        "representation": representation,
        "value_scale": value_scale,
        "height": left_values.shape[0],
        "width": left_values.shape[1],
        "top_k_fraction": TOP_K_FRACTION,
        "tie_handling": "exact_top_k_descending_value_then_row_major_index",
        "source_spatial_pearson": source_spatial.get("pearson_correlation", ""),
        "source_spatial_spearman": source_spatial.get("spearman_correlation", ""),
        "source_spatial_cosine": source_spatial.get("cosine_similarity", ""),
        "source_spatial_mad": source_spatial.get("mean_absolute_difference", ""),
        "source_spatial_iou_10": source_spatial.get("top_10_percent_iou", ""),
    }
    left_flat, right_flat = left_values.reshape(-1), right_values.reshape(-1)
    if np.std(left_flat) <= phase10.CAM_EPSILON or np.std(right_flat) <= phase10.CAM_EPSILON:
        return {
            **base_row,
            "spatial_comparable": False,
            "exclusion_reason": "zero_variance_map",
            "pearson_correlation": "",
            "spearman_correlation": "",
            "cosine_similarity": "",
            "mean_absolute_difference": "",
            "maximum_absolute_difference": "",
            "top_k_count": "",
            "top_k_overlap_iou": "",
            "left_top_k_threshold": "",
            "right_top_k_threshold": "",
            "source_metric_consistency_status": "excluded",
        }
    left_mask, count, left_threshold = _top_k_mask(left_values)
    right_mask, _, right_threshold = _top_k_mask(right_values)
    union = int(np.count_nonzero(left_mask | right_mask))
    iou = float(np.count_nonzero(left_mask & right_mask) / union) if union else float("nan")
    denominator = float(np.linalg.norm(left_flat) * np.linalg.norm(right_flat))
    cosine = float(np.dot(left_flat, right_flat) / denominator) if denominator > phase10.CAM_EPSILON else float("nan")
    pearson = float(np.corrcoef(left_flat, right_flat)[0, 1])
    spearman = float(np.corrcoef(rankdata(left_flat, method="average"), rankdata(right_flat, method="average"))[0, 1])
    source_pearson = source_spatial.get("pearson_correlation")
    if representation == "normalized_interpolated_224x224" and source_pearson not in {None, ""}:
        consistent = math.isclose(pearson, float(source_pearson), rel_tol=0.0, abs_tol=1e-6)
        consistency = "matches_v1_spatial_record" if consistent else "differs_from_v1_spatial_record"
    else:
        consistency = "not_applicable"
    return {
        **base_row,
        "spatial_comparable": True,
        "exclusion_reason": "",
        "pearson_correlation": pearson,
        "spearman_correlation": spearman,
        "cosine_similarity": cosine,
        "mean_absolute_difference": float(np.mean(np.abs(left_values - right_values))),
        "maximum_absolute_difference": float(np.max(np.abs(left_values - right_values))),
        "top_k_count": count,
        "top_k_overlap_iou": iou,
        "left_top_k_threshold": left_threshold,
        "right_top_k_threshold": right_threshold,
        "source_metric_consistency_status": consistency,
    }



def compute_native_cam_stability(source: SourceB2Artifacts) -> tuple[list[dict[str, Any]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Reuse v1 CAM arrays to compare AMP/FP32 same-target stability at two scales."""
    physical_by_id = {row["physical_id"]: row for row in source.physical_rows}
    result_rows: list[dict[str, Any]] = []
    normalized_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for spatial in source.spatial_rows:
        left = physical_by_id.get(spatial["left_physical_id"])
        right = physical_by_id.get(spatial["right_physical_id"])
        if left is None or right is None:
            raise B2ArtifactRepairError("Source spatial comparison references a missing physical CAM.")
        if (
            left["pilot_case_id"] != spatial["pilot_case_id"]
            or right["pilot_case_id"] != spatial["pilot_case_id"]
            or left["target_class_index"] != spatial["target_class_index"]
            or right["target_class_index"] != spatial["target_class_index"]
            or left["execution_contract_id"] != "single_amp_batch1"
            or right["execution_contract_id"] != "single_fp32_batch1"
        ):
            raise B2ArtifactRepairError("Source spatial comparison semantics do not match its AMP/FP32 physical CAMs.")
        if not _csv_bool(spatial["spatial_comparable"]):
            for representation, scale, shape in (
                ("native_raw_7x7", "raw_native", (7, 7)),
                ("native_minmax_7x7", "per_map_minmax_native", (7, 7)),
                ("normalized_interpolated_224x224", "existing_v1_normalized_display", (224, 224)),
            ):
                result_rows.append(
                    {
                        "comparison_id": spatial["comparison_id"],
                        "pilot_case_id": spatial["pilot_case_id"],
                        "case_id": spatial["case_id"],
                        "experiment_id": spatial["experiment_id"],
                        "canonical_source_path": spatial["canonical_source_path"],
                        "target_class_name": spatial["target_class_name"],
                        "target_class_index": spatial["target_class_index"],
                        "left_physical_id": spatial["left_physical_id"],
                        "right_physical_id": spatial["right_physical_id"],
                        "representation": representation,
                        "value_scale": scale,
                        "height": shape[0],
                        "width": shape[1],
                        "spatial_comparable": False,
                        "exclusion_reason": f"source_v1_excluded:{spatial['exclusion_reason']}",
                        "pearson_correlation": "",
                        "spearman_correlation": "",
                        "cosine_similarity": "",
                        "mean_absolute_difference": "",
                        "maximum_absolute_difference": "",
                        "top_k_fraction": TOP_K_FRACTION,
                        "top_k_count": "",
                        "top_k_overlap_iou": "",
                        "left_top_k_threshold": "",
                        "right_top_k_threshold": "",
                        "tie_handling": "exact_top_k_descending_value_then_row_major_index",
                        "source_spatial_pearson": spatial.get("pearson_correlation", ""),
                        "source_spatial_spearman": spatial.get("spearman_correlation", ""),
                        "source_spatial_cosine": spatial.get("cosine_similarity", ""),
                        "source_spatial_mad": spatial.get("mean_absolute_difference", ""),
                        "source_spatial_iou_10": spatial.get("top_10_percent_iou", ""),
                        "source_metric_consistency_status": "source_excluded",
                    }
                )
            continue
        native_left = _load_array(source.root, left, "native_cam_path", "native_cam", (int(left["native_height"]), int(left["native_width"])))
        native_right = _load_array(source.root, right, "native_cam_path", "native_cam", (int(right["native_height"]), int(right["native_width"])))
        if np.any(native_left < -phase10.CAM_EPSILON) or np.any(native_right < -phase10.CAM_EPSILON):
            raise B2ArtifactRepairError("Source native CAM violates nonnegative post-ReLU semantics.")
        normalized_native_left, left_degenerate, left_reason = _minmax(native_left)
        normalized_native_right, right_degenerate, right_reason = _minmax(native_right)
        normalized_display_left = _load_array(source.root, left, "normalized_cam_path", "normalized_cam_224", (224, 224))
        normalized_display_right = _load_array(source.root, right, "normalized_cam_path", "normalized_cam_224", (224, 224))
        if np.any(normalized_display_left < -phase10.CAM_EPSILON) or np.any(normalized_display_left > 1.0 + phase10.CAM_EPSILON):
            raise B2ArtifactRepairError("Source AMP normalized display CAM is outside [0,1].")
        if np.any(normalized_display_right < -phase10.CAM_EPSILON) or np.any(normalized_display_right > 1.0 + phase10.CAM_EPSILON):
            raise B2ArtifactRepairError("Source FP32 normalized display CAM is outside [0,1].")
        if left_degenerate or right_degenerate:
            reason = left_reason if left_degenerate else right_reason
            for representation, scale, left_map, right_map in (
                ("native_raw_7x7", "raw_native", native_left, native_right),
                ("native_minmax_7x7", "per_map_minmax_native", normalized_native_left, normalized_native_right),
                ("normalized_interpolated_224x224", "existing_v1_normalized_display", normalized_display_left, normalized_display_right),
            ):
                result_rows.append(
                    {
                        "comparison_id": spatial["comparison_id"],
                        "pilot_case_id": spatial["pilot_case_id"],
                        "case_id": spatial["case_id"],
                        "experiment_id": spatial["experiment_id"],
                        "canonical_source_path": spatial["canonical_source_path"],
                        "target_class_name": spatial["target_class_name"],
                        "target_class_index": spatial["target_class_index"],
                        "left_physical_id": spatial["left_physical_id"],
                        "right_physical_id": spatial["right_physical_id"],
                        "representation": representation,
                        "value_scale": scale,
                        "height": left_map.shape[0],
                        "width": left_map.shape[1],
                        "spatial_comparable": False,
                        "exclusion_reason": f"derived_native_degenerate:{reason}",
                        "pearson_correlation": "",
                        "spearman_correlation": "",
                        "cosine_similarity": "",
                        "mean_absolute_difference": "",
                        "maximum_absolute_difference": "",
                        "top_k_fraction": TOP_K_FRACTION,
                        "top_k_count": "",
                        "top_k_overlap_iou": "",
                        "left_top_k_threshold": "",
                        "right_top_k_threshold": "",
                        "tie_handling": "exact_top_k_descending_value_then_row_major_index",
                        "source_spatial_pearson": spatial.get("pearson_correlation", ""),
                        "source_spatial_spearman": spatial.get("spearman_correlation", ""),
                        "source_spatial_cosine": spatial.get("cosine_similarity", ""),
                        "source_spatial_mad": spatial.get("mean_absolute_difference", ""),
                        "source_spatial_iou_10": spatial.get("top_10_percent_iou", ""),
                        "source_metric_consistency_status": "excluded",
                    }
                )
            continue
        result_rows.append(_metrics(native_left, native_right, representation="native_raw_7x7", value_scale="raw_native", base=spatial, source_spatial=spatial))
        result_rows.append(_metrics(normalized_native_left, normalized_native_right, representation="native_minmax_7x7", value_scale="per_map_minmax_native", base=spatial, source_spatial=spatial))
        display_row = _metrics(normalized_display_left, normalized_display_right, representation="normalized_interpolated_224x224", value_scale="existing_v1_normalized_display", base=spatial, source_spatial=spatial)
        result_rows.append(display_row)
        normalized_pairs[spatial["comparison_id"]] = (normalized_display_left, normalized_display_right)
    return result_rows, normalized_pairs


def summarize_stability(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["representation"]), str(row["value_scale"])), []).append(row)
    summary: list[dict[str, Any]] = []
    for (representation, scale), group in sorted(grouped.items()):
        valid = [row for row in group if _csv_bool(row["spatial_comparable"])]
        def median(field: str) -> float | str:
            values = [float(row[field]) for row in valid if row[field] not in {"", None}]
            return float(np.median(np.asarray(values, dtype=float))) if values else ""
        summary.append(
            {
                "representation": representation,
                "value_scale": scale,
                "pair_count": len(group),
                "valid_pair_count": len(valid),
                "excluded_pair_count": len(group) - len(valid),
                "median_pearson_correlation": median("pearson_correlation"),
                "median_spearman_correlation": median("spearman_correlation"),
                "median_cosine_similarity": median("cosine_similarity"),
                "median_mean_absolute_difference": median("mean_absolute_difference"),
                "median_maximum_absolute_difference": median("maximum_absolute_difference"),
                "median_top_k_overlap_iou": median("top_k_overlap_iou"),
            }
        )
    return summary



def _import_pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exception:  # pragma: no cover
        raise B2ArtifactRepairError("Matplotlib is required for v2 repaired figures.") from exception
    return plt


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


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    _write_bytes_atomic(path, "".join(json.dumps(dict(row), sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode("utf-8"))


def _safe_source_preview(source: SourceB2Artifacts, case_id: str) -> tuple[np.ndarray, str]:
    relative = Path("figures") / f"{case_id}__original_mri.png"
    path = source.root / relative
    checked = phase10.require_regular_file(path, "source B.2 model-input preview")
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(checked) as opened:
            if opened.format != "PNG" or opened.width != 224 or opened.height != 224:
                raise B2ArtifactRepairError("Source B.2 model-input preview must be a 224x224 PNG.")
            opened.load()
            image = opened.convert("RGB")
            result = np.asarray(image, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exception:
        if isinstance(exception, B2ArtifactRepairError):
            raise
        raise B2ArtifactRepairError(f"Could not decode source B.2 model-input preview: {exception}") from exception
    if result.shape != (224, 224, 3):
        raise B2ArtifactRepairError("Source B.2 preview has invalid RGB geometry.")
    return result, relative.as_posix()


def _execution_probability_map(source: SourceB2Artifacts) -> dict[tuple[str, str], Mapping[str, str]]:
    return {(row["pilot_case_id"], row["contract_id"]): row for row in source.execution_rows}


def _save_figure(figure: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    figure.tight_layout()
    figure.savefig(temporary, format="png", dpi=180, bbox_inches="tight", facecolor="white")
    temporary.replace(path)


def create_repair_figures(
    staging: Path,
    source: SourceB2Artifacts,
    normalized_pairs: Mapping[str, tuple[np.ndarray, np.ndarray]],
) -> list[dict[str, Any]]:
    """Regenerate every semantic AMP/FP32 comparison with collision-proof paths."""
    plt = _import_pyplot()
    physical = {row["physical_id"]: row for row in source.physical_rows}
    execution = _execution_probability_map(source)
    rows: list[dict[str, Any]] = []
    emitted: set[str] = set()
    for spatial in source.spatial_rows:
        comparison_id = spatial["comparison_id"]
        output_relative = Path("repair_figures") / f"{spatial['pilot_case_id']}__target_{spatial['target_class_index']}_amp_fp32.png"
        output_text = output_relative.as_posix()
        if output_text in emitted:
            raise B2ArtifactRepairError(f"v2 repair figure path collision: {output_text}")
        emitted.add(output_text)
        if not _csv_bool(spatial["spatial_comparable"]):
            rows.append(
                {
                    "comparison_id": comparison_id,
                    "pilot_case_id": spatial["pilot_case_id"],
                    "case_id": spatial["case_id"],
                    "experiment_id": spatial["experiment_id"],
                    "canonical_source_path": spatial["canonical_source_path"],
                    "target_class_name": spatial["target_class_name"],
                    "target_class_index": spatial["target_class_index"],
                    "left_physical_id": spatial["left_physical_id"],
                    "right_physical_id": spatial["right_physical_id"],
                    "source_preview_path": "",
                    "repair_figure_path": "",
                    "repair_figure_sha256": "",
                    "repair_figure_size_bytes": "",
                    "status": "excluded",
                    "reason": f"source_v1_spatial_exclusion:{spatial['exclusion_reason']}",
                }
            )
            continue
        left = physical[spatial["left_physical_id"]]
        right = physical[spatial["right_physical_id"]]
        amp, fp32 = normalized_pairs.get(comparison_id, (None, None))
        if amp is None or fp32 is None:
            raise B2ArtifactRepairError("Missing verified normalized CAM pair for repair figure.")
        source_image, source_relative = _safe_source_preview(source, spatial["case_id"])
        amp_execution = execution.get((spatial["pilot_case_id"], "single_amp_batch1"))
        fp32_execution = execution.get((spatial["pilot_case_id"], "single_fp32_batch1"))
        if amp_execution is None or fp32_execution is None:
            raise B2ArtifactRepairError("Source B.2 execution records lack AMP or FP32 probability evidence.")
        figure, axes = plt.subplots(2, 4, figsize=(15, 8))
        panels = (
            (axes[0, 0], source_image, "Original MRI · v1 model-input preview", None),
            (axes[0, 1], amp, "AMP normalized CAM", "turbo"),
            (axes[0, 2], fp32, "FP32 normalized CAM", "turbo"),
            (axes[0, 3], np.abs(amp - fp32), "Same-target absolute difference", "magma"),
        )
        for axis, image, title, cmap in panels:
            if cmap:
                axis.imshow(image, cmap=cmap, vmin=0, vmax=1)
            else:
                axis.imshow(image)
            axis.set_title(title, fontsize=9)
            axis.axis("off")
        axes[1, 0].imshow(source_image)
        axes[1, 0].imshow(amp, cmap="turbo", vmin=0, vmax=1, alpha=0.45)
        axes[1, 0].set_title("AMP overlay", fontsize=9)
        axes[1, 0].axis("off")
        axes[1, 1].imshow(source_image)
        axes[1, 1].imshow(fp32, cmap="turbo", vmin=0, vmax=1, alpha=0.45)
        axes[1, 1].set_title("FP32 overlay", fontsize=9)
        axes[1, 1].axis("off")
        labels = [name.replace("_tumor", "") for name in phase08.CLASS_NAMES]
        positions = np.arange(4)
        axes[1, 2].bar(positions - 0.18, [float(amp_execution[f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}"]) for index in range(4)], width=0.36, color="#0f766e", label="AMP")
        axes[1, 2].bar(positions + 0.18, [float(fp32_execution[f"probability_{index}_{phase08.INDEX_TO_CLASS[index]}"]) for index in range(4)], width=0.36, color="#7c3aed", label="FP32")
        axes[1, 2].set_ylim(0, 1)
        axes[1, 2].set_xticks(positions, labels, rotation=35, ha="right", fontsize=7)
        axes[1, 2].set_title("Four-class probability comparison", fontsize=9)
        axes[1, 2].legend(fontsize=8)
        axes[1, 2].grid(axis="y", alpha=0.25)
        agreement = int(amp_execution["execution_predicted_class_index"]) == int(fp32_execution["execution_predicted_class_index"])
        axes[1, 3].axis("off")
        axes[1, 3].text(
            0.02, 0.95,
            f"Target: {spatial['target_class_name']}\n"
            f"AMP prediction: {amp_execution['execution_predicted_class_name']}\n"
            f"FP32 prediction: {fp32_execution['execution_predicted_class_name']}\n"
            f"Prediction agreement: {agreement}\n"
            f"Native CAM: {left['native_height']}×{left['native_width']}\n"
            "Derived from immutable v1 artifacts",
            va="top", fontsize=9,
        )
        figure.suptitle(
            f"{spatial['experiment_id']} · {spatial['canonical_source_path']} · same explicit target", fontsize=11
        )
        _save_figure(figure, staging / output_relative)
        plt.close(figure)
        metadata = {"sha256": phase10.sha256_file(staging / output_relative), "size_bytes": (staging / output_relative).stat().st_size}
        rows.append(
            {
                "comparison_id": comparison_id,
                "pilot_case_id": spatial["pilot_case_id"],
                "case_id": spatial["case_id"],
                "experiment_id": spatial["experiment_id"],
                "canonical_source_path": spatial["canonical_source_path"],
                "target_class_name": spatial["target_class_name"],
                "target_class_index": spatial["target_class_index"],
                "left_physical_id": spatial["left_physical_id"],
                "right_physical_id": spatial["right_physical_id"],
                "source_preview_path": source_relative,
                "repair_figure_path": output_text,
                "repair_figure_sha256": metadata["sha256"],
                "repair_figure_size_bytes": metadata["size_bytes"],
                "status": "generated",
                "reason": "",
            }
        )
    return rows



def _copy_tree_create_only(source: Path, destination: Path) -> None:
    if source.is_symlink():
        raise B2ArtifactRepairError(f"Staged v2 artifact may not be a symlink: {source}")
    if source.is_dir():
        try:
            destination.mkdir()
        except FileExistsError as exception:
            raise B2ArtifactRepairError(f"v2 output child already exists: {destination}") from exception
        for child in sorted(source.iterdir(), key=lambda item: item.name):
            _copy_tree_create_only(child, destination / child.name)
        return
    if not source.is_file():
        raise B2ArtifactRepairError(f"Staged v2 artifact is not regular: {source}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(destination, flags, 0o644)
    except FileExistsError as exception:
        raise B2ArtifactRepairError(f"v2 output child already exists: {destination}") from exception
    with source.open("rb") as input_stream, os.fdopen(descriptor, "wb", closefd=True) as output_stream:
        while chunk := input_stream.read(1024 * 1024):
            output_stream.write(chunk)
        output_stream.flush()
        os.fsync(output_stream.fileno())


def _publish(staging: Path, output_dir: Path) -> Path:
    output = Path(output_dir)
    if output.exists():
        raise B2ArtifactRepairError(f"Refusing to overwrite existing v2 output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.mkdir()
    except FileExistsError as exception:
        raise B2ArtifactRepairError(f"v2 output appeared during publication: {output}") from exception
    marker = output / INCOMPLETE_MARKER
    _write_bytes_atomic(marker, b"Phase 10B.2 v2 artifact repair publication incomplete\n")
    try:
        for child in sorted(staging.iterdir(), key=lambda item: item.name):
            _copy_tree_create_only(child, output / child.name)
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
            raise B2ArtifactRepairError(f"v2 output contains unsafe artifact: {path}")
        rows.append({"path": path.relative_to(root).as_posix(), "sha256": phase10.sha256_file(path), "size_bytes": path.stat().st_size})
    return rows


def _repair_manifest(source: SourceB2Artifacts, stability_rows: Sequence[Mapping[str, Any]], figure_rows: Sequence[Mapping[str, Any],]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "status": "completed",
        "generated_at_utc": utc_now(),
        "source_b2_bundle": {
            "path": phase10.project_relative(source.root),
            "phase_version": source.manifest.get("phase_version"),
            "source_output_fingerprint": source.source_output_fingerprint,
            "source_figure_audit": source.source_figure_audit,
        },
        "analysis": {
            "models_loaded": False,
            "gpu_inference_performed": False,
            "raw_images_resolved_or_decoded": False,
            "test_prediction_artifacts_loaded": False,
            "test_images_resolved_decoded_or_inferred": False,
            "native_cam_source": "v1 cams/*/native_cam.npz",
            "normalized_display_source": "v1 cams/*/normalized_cam_224.npz",
            "derived_normalized_native": "per-map min-max of v1 raw native CAM",
            "top_k_fraction": TOP_K_FRACTION,
            "tie_handling": "exact_top_k_descending_value_then_row_major_index",
            "stability_row_count": len(stability_rows),
            "repair_figure_row_count": len(figure_rows),
        },
        "safety": {
            "source_v1_artifacts_modified": False,
            "model_checkpoints_loaded": False,
            "model_inference_performed": False,
            "model_training_performed": False,
            "stored_predictions_modified": False,
            "dataset_assignments_modified": False,
            "test_accessed": False,
            "acceptance_policy_modified": False,
            "final_model_selected": False,
            "clinical_claims_generated": False,
        },
    }


def verify_v2_bundle(output_dir: Path) -> dict[str, Any]:
    root = Path(output_dir)
    if root.is_symlink() or not root.is_dir():
        raise B2ArtifactRepairError(f"v2 output is missing or unsafe: {root}")
    root = root.resolve()
    if (root / INCOMPLETE_MARKER).exists():
        raise B2ArtifactRepairError("v2 repair bundle is incomplete and cannot be accepted.")
    manifest = _read_json(root / "run_manifest.json", "v2 run_manifest.json")
    summary = _read_json(root / "final_summary.json", "v2 final_summary.json")
    if manifest.get("phase_version") != PHASE_VERSION or summary.get("status") != "completed_v1_artifact_repair_and_native_cam_stability":
        raise B2ArtifactRepairError("v2 bundle is not a completed B.2 artifact-repair analysis.")
    stability = _read_csv(root / "native_cam_stability.csv", STABILITY_FIELDS, "native_cam_stability.csv")
    summary_rows = _read_csv(root / "native_cam_stability_summary.csv", STABILITY_SUMMARY_FIELDS, "native_cam_stability_summary.csv")
    figures = _read_csv(root / "repair_figure_manifest.csv", REPAIR_FIGURE_FIELDS, "repair_figure_manifest.csv")
    expected_paths = {
        f"repair_figures/{row['pilot_case_id']}__target_{row['target_class_index']}_amp_fp32.png"
        for row in figures
        if row["status"] == "generated"
    }
    generated_paths = [row["repair_figure_path"] for row in figures if row["status"] == "generated"]
    if len(generated_paths) != len(set(generated_paths)) or set(generated_paths) != expected_paths:
        raise B2ArtifactRepairError("v2 repair figure manifest has duplicate or semantically inconsistent paths.")
    actual_paths: set[str] = set()
    figures_root = root / "repair_figures"
    if figures_root.is_symlink() or not figures_root.is_dir():
        raise B2ArtifactRepairError("v2 repair_figures directory is missing or unsafe.")
    for path in figures_root.rglob("*"):
        if path.is_dir():
            continue
        if path.is_symlink() or not path.is_file() or path.suffix.casefold() != ".png":
            raise B2ArtifactRepairError("v2 repair_figures contains an unsafe or non-PNG artifact.")
        actual_paths.add(path.relative_to(root).as_posix())
    if actual_paths != expected_paths:
        raise B2ArtifactRepairError("v2 repair figure files do not match the semantic figure manifest.")
    for row in figures:
        if row["status"] != "generated":
            continue
        path = root / _safe_relative(row["repair_figure_path"])
        actual_hash = phase10.sha256_file(phase10.require_regular_file(path, "v2 repair figure"))
        if actual_hash != row["repair_figure_sha256"]:
            raise B2ArtifactRepairError("v2 repair figure hash mismatch.")
    if not stability or not summary_rows:
        raise B2ArtifactRepairError("v2 stability output is empty.")
    fingerprints = _read_json(root / "output_asset_fingerprints.json", "v2 output_asset_fingerprints.json")
    files = fingerprints.get("files")
    if not isinstance(files, list) or files != _output_fingerprints(root, excluded={"output_asset_fingerprints.json"}):
        raise B2ArtifactRepairError("v2 output fingerprints do not match the completed bundle.")
    return {
        "schema_version": SCHEMA_VERSION,
        "phase_version": PHASE_VERSION,
        "completed_v2_bundle_verified": True,
        "stability_row_count": len(stability),
        "stability_summary_row_count": len(summary_rows),
        "repair_figure_count": len(generated_paths),
    }


def run_v2_repair(source_dir: Path, output_dir: Path) -> Path:
    """Create a v2 derived bundle from immutable v1 artifacts with no inference."""
    source = load_verified_v1_artifacts(source_dir)
    if Path(output_dir).exists():
        raise B2ArtifactRepairError(f"Refusing to overwrite existing v2 output: {output_dir}")
    source_before = _source_fingerprint(source.root)
    stability_rows, normalized_pairs = compute_native_cam_stability(source)
    stability_summary = summarize_stability(stability_rows)
    output = Path(output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".phase10b2_repair_v2_", dir=output.parent))
    try:
        figure_rows = create_repair_figures(staging, source, normalized_pairs)
        source_after = _source_fingerprint(source.root)
        if source_before != source_after:
            raise B2ArtifactRepairError("Source B.2 output fingerprint inventory changed during v2 repair analysis.")
        _write_csv(staging / "native_cam_stability.csv", STABILITY_FIELDS, stability_rows)
        _write_csv(staging / "native_cam_stability_summary.csv", STABILITY_SUMMARY_FIELDS, stability_summary)
        _write_csv(staging / "repair_figure_manifest.csv", REPAIR_FIGURE_FIELDS, figure_rows)
        _write_json(staging / "source_v1_figure_audit.json", dict(source.source_figure_audit))
        _write_json(staging / "source_artifact_fingerprint_before.json", source_before)
        _write_json(staging / "source_artifact_fingerprint_after.json", source_after)
        _write_jsonl(staging / "generation_events.jsonl", [
            {"timestamp_utc": utc_now(), "event": "v1_numeric_artifacts_verified", "source": phase10.project_relative(source.root)},
            {"timestamp_utc": utc_now(), "event": "native_cam_stability_computed", "row_count": len(stability_rows)},
            {"timestamp_utc": utc_now(), "event": "repair_figures_generated", "row_count": len(figure_rows)},
        ])
        manifest = _repair_manifest(source, stability_rows, figure_rows)
        _write_json(staging / "run_manifest.json", manifest)
        summary = {
            "schema_version": SCHEMA_VERSION,
            "phase_version": PHASE_VERSION,
            "status": "completed_v1_artifact_repair_and_native_cam_stability",
            "source_bundle": phase10.project_relative(source.root),
            "source_figure_audit": source.source_figure_audit,
            "stability_row_count": len(stability_rows),
            "stability_summary_row_count": len(stability_summary),
            "repair_figure_count": sum(row["status"] == "generated" for row in figure_rows),
            "source_v1_artifacts_modified": False,
            "models_loaded": False,
            "gpu_inference_performed": False,
            "raw_images_resolved_or_decoded": False,
            "test_accessed": False,
            "limitations": [
                "v2 recomputes derived figures and stability measures from immutable v1 CAM artifacts only.",
                "Raw native CAM and derived normalized native CAM are reported separately.",
                "Top-k overlap is a deterministic spatial similarity measure, not clinical localization accuracy or causal explanation quality.",
                "No model, checkpoint, raw MRI, Validation manifest, or Test artifact is loaded by this repair workflow.",
            ],
        }
        _write_json(staging / "final_summary.json", summary)
        _write_json(staging / "output_asset_fingerprints.json", {"schema_version": SCHEMA_VERSION, "phase_version": PHASE_VERSION, "files": _output_fingerprints(staging, excluded={"output_asset_fingerprints.json"})})
        verification = verify_v2_bundle(staging)
        _write_json(staging / "artifact_integrity_report.json", verification)
        _write_json(staging / "output_asset_fingerprints.json", {"schema_version": SCHEMA_VERSION, "phase_version": PHASE_VERSION, "files": _output_fingerprints(staging, excluded={"output_asset_fingerprints.json"})})
        return _publish(staging, output)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
