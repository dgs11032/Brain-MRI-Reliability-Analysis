#!/usr/bin/env python3
"""Lock the final Phase 11.9 segmentation model and threshold.

This stage is deliberately report-only with respect to model execution.  It
reads the completed Phase 11.7 and 11.8 Validation artifacts, the approved
manifest metadata, and the formal S03/S06 training metadata.  It fingerprints
existing checkpoints but never loads a checkpoint into PyTorch, opens an image
or mask, runs inference, trains a model, or evaluates Test data.

The stage fails closed when an input artifact, schema, fingerprint, baseline
reproduction, or selection rationale cannot be verified.  A final bundle is
published only after all source fingerprints are unchanged from intake to
publication.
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
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
SEGMENTATION_DIR = REPORTS_DIR / "segmentation"
TRAINING_DIR = SEGMENTATION_DIR / "training"
DEFAULT_COMPARISON_DIR = SEGMENTATION_DIR / "comparison" / "experiment_comparison_v3"
DEFAULT_THRESHOLD_DIR = SEGMENTATION_DIR / "threshold_optimization" / "threshold_optimization_v1"
DEFAULT_MANIFEST_DIR = SEGMENTATION_DIR / "final_manifest_v1"
DEFAULT_OUTPUT_DIR = SEGMENTATION_DIR / "final_selection" / "final_selection_v1"

PHASE = "Phase 11.9"
REPORT_VERSION = "segmentation-final-selection-v1"
COMMON_RESOLUTION = 256
EXPECTED_VALIDATION_COUNT = 247
BASELINE_THRESHOLD = 0.50
THRESHOLDS = tuple(round(index * 0.05, 2) for index in range(1, 20))
COMPARISON_TOLERANCE = 1e-4
DEFAULT_MIN_MEAN_DICE_IMPROVEMENT = 0.01
MAX_IMAGE_PIXELS = 50_000_000
FIGURE_DPI = 240
MODEL_IDS = ("S03", "S06")
CLASS_NAMES = ("glioma_tumor", "meningioma_tumor", "pituitary_tumor")
CANDIDATE_NAMES = (
    "highest_mean_dice",
    "highest_class_macro_dice",
    "highest_worst_class_dice",
    "highest_glioma_dice",
    "lowest_class_dice_gap",
    "lowest_empty_prediction_rate",
)

ANALYSIS_METRICS = (
    "mean_dice",
    "mean_iou",
    "class_macro_dice",
    "worst_class_dice",
    "glioma_dice",
    "meningioma_dice",
    "pituitary_dice",
    "class_dice_gap",
    "empty_prediction_rate",
    "precision",
    "recall",
    "specificity",
    "pixel_accuracy",
)
THRESHOLD_METRICS = (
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
BOOTSTRAP_SCOPES = ("overall", "classwise")
HIGHER_IS_BETTER = {
    "mean_dice",
    "mean_iou",
    "class_macro_dice",
    "worst_class_dice",
    "glioma_dice",
    "meningioma_dice",
    "pituitary_dice",
    "precision",
    "recall",
    "specificity",
    "pixel_accuracy",
}
MODEL_PRIORITY = (
    # The requested priorities are explicit.  These are used only when neither
    # model dominates the other on the complete performance evidence.
    "glioma_dice",
    "class_macro_dice",
    "worst_class_dice",
    "class_dice_gap",
    "empty_prediction_rate",
    "mean_dice",
    "mean_iou",
    "precision",
    "recall",
)
LOGGER = logging.getLogger("neuroscope.final_segmentation_selection")
JsonDict = dict[str, Any]


class FinalSelectionError(RuntimeError):
    """Raised when Phase 11.9 evidence is incomplete or unsafe."""

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = dict(details or {})


@dataclass(frozen=True)
class ManifestEvidence:
    directory: Path
    fingerprints: Mapping[str, Any]
    split_counts: Mapping[str, int]
    validation_ids: tuple[str, ...]
    validation_class_counts: Mapping[str, int]
    validation_ids_sha256: str
    size_bin_definition: Mapping[str, Any]


@dataclass(frozen=True)
class ComparisonEvidence:
    directory: Path
    summary: JsonDict
    integrity: JsonDict
    models: Mapping[str, JsonDict]
    class_rows: Mapping[str, Mapping[str, JsonDict]]
    source_files: tuple[Path, ...]


@dataclass(frozen=True)
class ThresholdEvidence:
    directory: Path
    summary: JsonDict
    config: JsonDict
    integrity: JsonDict
    threshold_rows: Mapping[str, Mapping[float, JsonDict]]
    class_rows: Mapping[tuple[str, float], Mapping[str, JsonDict]]
    baseline_rows: Mapping[tuple[str, str], JsonDict]
    bootstrap_rows: Mapping[tuple[str, str, str, str], JsonDict]
    candidates: Mapping[str, Mapping[str, JsonDict]]
    source_files: tuple[Path, ...]


@dataclass(frozen=True)
class ModelEvidence:
    model_id: str
    directory: Path
    config: JsonDict
    summary: JsonDict
    checkpoint_path: Path
    checkpoint_fingerprint: JsonDict
    model_name: str
    input_resolution: tuple[int, int]
    parameter_counts: Mapping[str, int]
    manifest_fingerprints: Mapping[str, Any]
    split_counts: Mapping[str, int]
    preprocessing_config: Mapping[str, Any]
    comparison_row: JsonDict


@dataclass(frozen=True)
class SelectionDecision:
    selected_model_id: str
    model_rationale: JsonDict
    selected_threshold: float
    threshold_rationale: JsonDict
    threshold_rows: tuple[JsonDict, ...]


# ---------------------------------------------------------------------------
# Generic validation, paths, and serialization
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
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FinalSelectionError("Non-finite value cannot be serialized.")
        return value
    return value


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise FinalSelectionError(f"{label} must be a JSON object.")
    return value


def _finite(value: Any, label: str) -> float:
    if value in (None, ""):
        raise FinalSelectionError(f"{label} is missing.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exception:
        raise FinalSelectionError(f"{label} must be numeric.") from exception
    if not math.isfinite(parsed):
        raise FinalSelectionError(f"{label} must be finite.")
    return parsed


def _optional_finite(value: Any, label: str) -> float | None:
    if value in (None, ""):
        return None
    return _finite(value, label)


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise FinalSelectionError(f"{label} must be a positive integer.")
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError) as exception:
        raise FinalSelectionError(f"{label} must be a positive integer.") from exception
    if parsed < 1:
        raise FinalSelectionError(f"{label} must be a positive integer.")
    return parsed


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise FinalSelectionError(f"{label} must be a nonnegative integer.")
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError) as exception:
        raise FinalSelectionError(f"{label} must be a nonnegative integer.") from exception
    if parsed < 0:
        raise FinalSelectionError(f"{label} must be a nonnegative integer.")
    return parsed


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _within(root: Path, candidate: Path) -> bool:
    root_resolved = root.resolve()
    candidate_resolved = candidate.resolve()
    return candidate_resolved == root_resolved or root_resolved in candidate_resolved.parents


def _reject_symlink_components(path: Path, label: str) -> None:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    try:
        relative = candidate.absolute().relative_to(PROJECT_ROOT.absolute())
    except ValueError as exception:
        raise FinalSelectionError(f"{label} must remain inside the project workspace: {candidate}") from exception
    current = PROJECT_ROOT
    for component in relative.parts:
        current = current / component
        if current.is_symlink():
            raise FinalSelectionError(f"{label} contains an unsafe symlink component: {current}")


def _resolve_existing(value: Path, label: str, *, directory: bool, root: Path | None = None) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    _reject_symlink_components(candidate, label)
    resolved = candidate.resolve()
    if root is not None and not _within(root, resolved):
        raise FinalSelectionError(f"{label} must remain below {root}: {candidate}")
    if directory:
        if not resolved.is_dir() or resolved.is_symlink():
            raise FinalSelectionError(f"{label} must be a regular directory: {candidate}")
    elif not resolved.is_file() or resolved.is_symlink():
        raise FinalSelectionError(f"{label} must be a regular file: {candidate}")
    return resolved


def _resolve_output(value: Path, *, existing: bool) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    _reject_symlink_components(candidate, "final selection output")
    resolved = candidate.resolve()
    expected_parent = SEGMENTATION_DIR.resolve() / "final_selection"
    if resolved.parent != expected_parent:
        raise FinalSelectionError(
            "Final selection output must be reports/segmentation/final_selection/<new-directory>."
        )
    if existing:
        if not resolved.is_dir() or resolved.is_symlink():
            raise FinalSelectionError(f"Existing final selection output is not a regular directory: {resolved}")
    elif resolved.exists():
        raise FinalSelectionError(f"Refusing to overwrite existing final selection output: {resolved}")
    return resolved


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path: Path, label: str) -> JsonDict:
    candidate = _resolve_existing(path, label, directory=False)
    return {
        "path": _relative(candidate),
        "sha256": _sha256(candidate),
        "size_bytes": int(candidate.stat().st_size),
    }


def _read_json(path: Path, label: str) -> JsonDict:
    candidate = _resolve_existing(path, label, directory=False)
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exception:
        raise FinalSelectionError(f"Could not read {label}: {exception}") from exception
    return dict(_mapping(value, label))


def _read_csv(path: Path, label: str) -> tuple[list[JsonDict], tuple[str, ...]]:
    candidate = _resolve_existing(path, label, directory=False)
    try:
        with candidate.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            fields = tuple(reader.fieldnames or ())
            if not fields:
                raise FinalSelectionError(f"{label} has no header.")
            rows: list[JsonDict] = []
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise FinalSelectionError(f"{label} row {row_number} has extra fields.")
                rows.append({str(key): value for key, value in row.items() if key is not None})
    except (OSError, csv.Error) as exception:
        raise FinalSelectionError(f"Could not read {label}: {exception}") from exception
    return rows, fields


def _require_fields(fields: Sequence[str], required: Sequence[str], label: str) -> None:
    missing = [field for field in required if field not in fields]
    if missing:
        raise FinalSelectionError(f"{label} is missing fields: {missing}.")


def _pick(row: Mapping[str, Any], canonical: str, aliases: Sequence[str], label: str, *, required: bool = True) -> Any:
    names = (canonical, *aliases)
    present = [(name, row.get(name)) for name in names if name in row and row.get(name) not in (None, "")]
    if not present:
        if required:
            raise FinalSelectionError(f"{label} is missing {canonical}.")
        return None
    first_name, first_value = present[0]
    if len(present) > 1:
        for other_name, other_value in present[1:]:
            try:
                same = abs(float(first_value) - float(other_value)) <= COMPARISON_TOLERANCE
            except (TypeError, ValueError):
                same = str(first_value).strip() == str(other_value).strip()
            if not same:
                raise FinalSelectionError(
                    f"{label} has conflicting aliases for {canonical}: {first_name}={first_value!r}, {other_name}={other_value!r}."
                )
    return first_value


def _text(value: Any, label: str) -> str:
    if value is None:
        raise FinalSelectionError(f"{label} is missing.")
    result = str(value).strip()
    if not result:
        raise FinalSelectionError(f"{label} must not be blank.")
    return result


def _same_json(first: Any, second: Any, tolerance: float = COMPARISON_TOLERANCE) -> bool:
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        if set(first) != set(second):
            return False
        return all(_same_json(first[key], second[key], tolerance) for key in first)
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(_same_json(a, b, tolerance) for a, b in zip(first, second))
    if isinstance(first, (int, float)) and isinstance(second, (int, float)) and not isinstance(first, bool) and not isinstance(second, bool):
        return math.isfinite(float(first)) and math.isfinite(float(second)) and abs(float(first) - float(second)) <= tolerance
    return first == second


def _parse_bool(value: Any, label: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise FinalSelectionError(f"{label} must be true or false.")


def _parse_resolution(value: Any, label: str) -> tuple[int, int]:
    if isinstance(value, Mapping):
        if "height" in value and "width" in value:
            return (_positive_int(value["height"], f"{label}.height"), _positive_int(value["width"], f"{label}.width"))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (_positive_int(value[0], f"{label}[0]"), _positive_int(value[1], f"{label}[1]"))
    text = str(value).strip()
    if text.isdigit():
        parsed = int(text)
        return (parsed, parsed)
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        decoded = None
    if decoded is not None and decoded != value:
        return _parse_resolution(decoded, label)
    for separator in ("x", "X", ","):
        if separator in text:
            pieces = [piece.strip().strip("[]()") for piece in text.split(separator)]
            if len(pieces) == 2:
                return (_positive_int(pieces[0], f"{label}[0]"), _positive_int(pieces[1], f"{label}[1]"))
    raise FinalSelectionError(f"{label} is not a supported resolution: {value!r}.")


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


def _path_hash(values: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Manifest and training provenance
# ---------------------------------------------------------------------------


def _manifest_rows(manifest_dir: Path) -> tuple[list[JsonDict], tuple[Path, ...]]:
    names = {
        "active_manifest": "segmentation_active_manifest.csv",
        "final_manifest": "segmentation_final_manifest.csv",
        "exclusions": "segmentation_exclusions.csv",
        "manifest_summary": "manifest_summary.json",
    }
    paths = {key: manifest_dir / name for key, name in names.items()}
    source_files = tuple(paths.values())
    active_rows, fields = _read_csv(paths["active_manifest"], "segmentation_active_manifest.csv")
    required = (
        "sample_id",
        "class_label",
        "split",
        "width",
        "height",
        "foreground_pixels",
        "foreground_fraction",
        "segmentation_image_path",
        "segmentation_mask_path",
    )
    _require_fields(fields, required, "segmentation_active_manifest.csv")
    normalized: list[JsonDict] = []
    seen: set[str] = set()
    for row_number, row in enumerate(active_rows, start=2):
        sample_id = _text(row.get("sample_id"), f"active manifest row {row_number}.sample_id")
        if sample_id in seen:
            raise FinalSelectionError(f"Active manifest repeats sample_id {sample_id!r}.")
        seen.add(sample_id)
        class_label = _text(row.get("class_label"), f"active manifest row {row_number}.class_label")
        split = _text(row.get("split"), f"active manifest row {row_number}.split")
        if class_label not in CLASS_NAMES or split not in {"Train", "Validation", "Test"}:
            raise FinalSelectionError(f"Active manifest row {row_number} has unsupported class or split.")
        fraction = _finite(row.get("foreground_fraction"), f"active manifest row {row_number}.foreground_fraction")
        if not 0.0 <= fraction <= 1.0:
            raise FinalSelectionError(f"Active manifest row {row_number}.foreground_fraction is outside [0,1].")
        normalized.append(
            {
                "sample_id": sample_id,
                "class_label": class_label,
                "split": split,
                "width": _positive_int(row.get("width"), f"active manifest row {row_number}.width"),
                "height": _positive_int(row.get("height"), f"active manifest row {row_number}.height"),
                "foreground_pixels": _nonnegative_int(row.get("foreground_pixels"), f"active manifest row {row_number}.foreground_pixels"),
                "foreground_fraction": fraction,
                # These paths are retained as text only.  They are never resolved.
                "segmentation_image_path": _text(row.get("segmentation_image_path"), f"active manifest row {row_number}.segmentation_image_path"),
                "segmentation_mask_path": _text(row.get("segmentation_mask_path"), f"active manifest row {row_number}.segmentation_mask_path"),
            }
        )
    exclusion_rows, _ = _read_csv(paths["exclusions"], "segmentation_exclusions.csv")
    _read_json(paths["manifest_summary"], "manifest_summary.json")
    split_counts = dict(Counter(row["split"] for row in normalized))
    split_counts["Excluded"] = len(exclusion_rows)
    validation = sorted((row for row in normalized if row["split"] == "Validation"), key=lambda row: row["sample_id"])
    if len(validation) != EXPECTED_VALIDATION_COUNT:
        raise FinalSelectionError(
            f"Current final manifest must contain exactly {EXPECTED_VALIDATION_COUNT} Validation rows; found {len(validation)}."
        )
    validation_ids = tuple(row["sample_id"] for row in validation)
    validation_class_counts = Counter(row["class_label"] for row in validation)
    if set(validation_class_counts) != set(CLASS_NAMES):
        raise FinalSelectionError("Validation manifest does not cover all approved tumor classes.")
    train_values = np.asarray([row["foreground_fraction"] for row in normalized if row["split"] == "Train"], dtype=float)
    if train_values.size == 0:
        raise FinalSelectionError("Current final manifest has no Train rows for size-bin provenance.")
    lower, upper = np.quantile(train_values, [1 / 3, 2 / 3], method="linear")
    size_bin_definition = {
        "definition_scope": "Train_only",
        "measure": "foreground_fraction",
        "quantiles": {"small_medium_boundary": float(lower), "medium_large_boundary": float(upper)},
        "tie_handling": "small <= q33; medium > q33 and <= q67; large > q67",
    }
    fingerprints = {
        key: _fingerprint(path, f"{key} manifest artifact") for key, path in paths.items()
    }
    return normalized, source_files, fingerprints, split_counts, validation_ids, validation_class_counts, size_bin_definition


def load_manifest_evidence(manifest_dir: Path) -> tuple[ManifestEvidence, tuple[Path, ...]]:
    directory = _resolve_existing(manifest_dir, "segmentation final manifest directory", directory=True, root=SEGMENTATION_DIR)
    if directory.name != "final_manifest_v1":
        raise FinalSelectionError(f"Expected final_manifest_v1, found {directory.name!r}.")
    _, source_files, fingerprints, split_counts, validation_ids, class_counts, size_definition = _manifest_rows(directory)
    return (
        ManifestEvidence(
            directory=directory,
            fingerprints=fingerprints,
            split_counts=split_counts,
            validation_ids=validation_ids,
            validation_class_counts=dict(class_counts),
            validation_ids_sha256=_path_hash(validation_ids),
            size_bin_definition=size_definition,
        ),
        source_files,
    )


def _extract_manifest_fingerprints(config: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    data = _mapping(config.get("data"), f"{label}.data")
    return _mapping(data.get("manifest_fingerprints"), f"{label}.data.manifest_fingerprints")


def _extract_split_counts(config: Mapping[str, Any], label: str) -> dict[str, int]:
    data = _mapping(config.get("data"), f"{label}.data")
    raw = _mapping(data.get("manifest_split_counts"), f"{label}.data.manifest_split_counts")
    return {str(key): _nonnegative_int(value, f"{label}.manifest_split_counts.{key}") for key, value in raw.items()}


def _check_split_counts(observed: Mapping[str, int], expected: Mapping[str, int], label: str) -> None:
    for split in ("Train", "Validation", "Test", "Excluded"):
        if split in expected and observed.get(split) != expected[split]:
            raise FinalSelectionError(f"{label} split count for {split} does not match final_manifest_v1.")


def _discover_training_directory(identifier: str, training_dir: Path) -> Path:
    matches: list[Path] = []
    for child in sorted(training_dir.iterdir(), key=lambda item: item.name):
        if child.is_symlink() or not child.is_dir():
            continue
        if any(token in child.name.casefold() for token in ("smoke", "recheck", "common_resolution")):
            continue
        if not (child / "training_config.json").is_file() or not (child / "training_summary.json").is_file():
            continue
        try:
            config = _read_json(child / "training_config.json", f"{child.name}.training_config.json")
            summary = _read_json(child / "training_summary.json", f"{child.name}.training_summary.json")
            config_experiment = _mapping(config.get("experiment"), f"{child.name}.experiment")
            summary_experiment = _mapping(summary.get("experiment"), f"{child.name}.summary.experiment")
            model = _mapping(config.get("model"), f"{child.name}.model")
            training = _mapping(config.get("training"), f"{child.name}.training")
            sampling = _mapping(training.get("sampling"), f"{child.name}.sampling")
        except FinalSelectionError:
            continue
        expected_id = "S03" if identifier == "S03" else "custom"
        policy = str(sampling.get("policy", "")).casefold()
        name_ok = identifier == "S03" or "custom" in child.name.casefold() or "s06" in child.name.casefold()
        sampling_ok = "uniform" in policy if identifier == "S03" else ("class_balanced" in policy or "inverse_frequency" in policy)
        if (
            str(config_experiment.get("id")) == expected_id
            and str(summary_experiment.get("id")) == expected_id
            and model.get("name") == "resnet34_unet"
            and model.get("pretrained_encoder") is True
            and sampling_ok
            and name_ok
            and _mapping(config.get("training"), f"{child.name}.training").get("smoke_test") is False
            and summary.get("smoke_test") is False
        ):
            matches.append(child.resolve())
    if len(matches) != 1:
        raise FinalSelectionError(f"Could not uniquely discover formal {identifier}; found {[str(path) for path in matches]}.")
    return matches[0]


def _resolve_training_directory(value: Path | None, identifier: str, training_dir: Path) -> Path:
    if value is None:
        return _discover_training_directory(identifier, training_dir)
    return _resolve_existing(value, f"{identifier} formal training directory", directory=True, root=training_dir)


def _checkpoint_recorded_in_threshold_integrity(integrity: Mapping[str, Any], model_id: str) -> Mapping[str, Any] | None:
    models = integrity.get("models")
    if isinstance(models, Mapping) and isinstance(models.get(model_id), Mapping):
        item = models[model_id]
        if isinstance(item.get("checkpoint"), Mapping):
            return item["checkpoint"]
    return None


def _preprocessing_config(config: Mapping[str, Any], model: Mapping[str, Any], training: Mapping[str, Any], data: Mapping[str, Any]) -> JsonDict:
    return {
        "image_mode": data.get("image_mode"),
        "image_normalization": data.get("image_normalization"),
        "image_resize": data.get("image_resize"),
        "mask_resize": data.get("mask_resize"),
        "mask_binarization": data.get("mask_binarization"),
        "validation_augmentation": data.get("validation_augmentation"),
        "metric_output_resolution": data.get("common_evaluation_resolution", COMMON_RESOLUTION),
        "model_input_resolution": model.get("input_resolution"),
        "prediction_threshold_in_training_artifact": training.get("prediction_threshold"),
        "posthoc_threshold_selection": True,
    }


def load_model_evidence(
    model_id: str,
    directory: Path,
    manifest: ManifestEvidence,
    comparison_row: JsonDict,
    threshold_integrity: Mapping[str, Any],
) -> ModelEvidence:
    if any(token in directory.name.casefold() for token in ("smoke", "recheck", "common_resolution")):
        raise FinalSelectionError(f"{model_id} source directory is not a formal training run: {directory}")
    config = _read_json(directory / "training_config.json", f"{model_id} training_config.json")
    summary = _read_json(directory / "training_summary.json", f"{model_id} training_summary.json")
    expected_experiment_id = "S03" if model_id == "S03" else "custom"
    config_experiment = _mapping(config.get("experiment"), f"{model_id}.training_config.experiment")
    summary_experiment = _mapping(summary.get("experiment"), f"{model_id}.training_summary.experiment")
    if str(config_experiment.get("id")) != expected_experiment_id or str(summary_experiment.get("id")) != expected_experiment_id:
        raise FinalSelectionError(f"{model_id} config/summary identity is not {expected_experiment_id!r}.")
    if summary.get("status") != "completed_train_validation_only" or summary.get("report_version") != "segmentation-experiment-v1":
        raise FinalSelectionError(f"{model_id} training summary is not the approved Train/Validation-only schema.")
    data = _mapping(config.get("data"), f"{model_id}.training_config.data")
    summary_data = _mapping(summary.get("data"), f"{model_id}.training_summary.data")
    training = _mapping(config.get("training"), f"{model_id}.training_config.training")
    summary_test = _mapping(summary.get("test_evaluation"), f"{model_id}.training_summary.test_evaluation")
    if (
        training.get("smoke_test") is not False
        or summary.get("smoke_test") is not False
        or training.get("test_inference_or_evaluation_performed") is not False
        or data.get("test_images_masks_loaded") is not False
        or data.get("excluded_images_masks_loaded") is not False
        or summary_test.get("performed") is not False
    ):
        raise FinalSelectionError(f"{model_id} metadata does not certify Train/Validation-only scope.")
    config_fingerprints = dict(_extract_manifest_fingerprints(config, f"{model_id}.training_config"))
    summary_fingerprints = dict(_extract_manifest_fingerprints(summary, f"{model_id}.training_summary"))
    if config_fingerprints != summary_fingerprints or config_fingerprints != dict(manifest.fingerprints):
        raise FinalSelectionError(f"{model_id} manifest fingerprints do not match final_manifest_v1.")
    config_counts = _extract_split_counts(config, f"{model_id}.training_config")
    summary_counts = _extract_split_counts(summary, f"{model_id}.training_summary")
    if config_counts != summary_counts:
        raise FinalSelectionError(f"{model_id} config and summary split counts disagree.")
    _check_split_counts(config_counts, manifest.split_counts, model_id)
    if _positive_int(data.get("loaded_validation_samples"), f"{model_id}.loaded_validation_samples") != EXPECTED_VALIDATION_COUNT:
        raise FinalSelectionError(f"{model_id} metadata does not record {EXPECTED_VALIDATION_COUNT} Validation samples.")
    if _positive_int(summary_data.get("loaded_validation_samples"), f"{model_id}.summary.loaded_validation_samples") != EXPECTED_VALIDATION_COUNT:
        raise FinalSelectionError(f"{model_id} summary does not record {EXPECTED_VALIDATION_COUNT} Validation samples.")
    if not _same_json(data.get("size_bin_definition"), manifest.size_bin_definition) or not _same_json(summary_data.get("size_bin_definition"), manifest.size_bin_definition):
        raise FinalSelectionError(f"{model_id} Train-derived size-bin definition differs from final_manifest_v1.")
    model = _mapping(config.get("model"), f"{model_id}.training_config.model")
    model_name = _text(model.get("name"), f"{model_id}.model.name")
    input_resolution = _parse_resolution(model.get("input_resolution"), f"{model_id}.model.input_resolution")
    if model_name != "resnet34_unet" or input_resolution != (COMMON_RESOLUTION, COMMON_RESOLUTION):
        raise FinalSelectionError(f"{model_id} is not the approved pretrained ResNet34 U-Net at 256x256.")
    if model.get("pretrained_encoder") is not True or _nonnegative_int(model.get("input_channels"), f"{model_id}.model.input_channels") != 1 or _nonnegative_int(model.get("output_channels"), f"{model_id}.model.output_channels") != 1:
        raise FinalSelectionError(f"{model_id} model configuration is incompatible with the approved architecture.")
    loss = _mapping(training.get("loss"), f"{model_id}.training.loss")
    if str(loss.get("name")) != "bce_dice":
        raise FinalSelectionError(f"{model_id} loss is not bce_dice.")
    if abs(_finite(training.get("prediction_threshold"), f"{model_id}.prediction_threshold") - BASELINE_THRESHOLD) > COMPARISON_TOLERANCE:
        raise FinalSelectionError(f"{model_id} training artifact prediction threshold is not 0.50.")
    sampling = _mapping(training.get("sampling"), f"{model_id}.training.sampling")
    policy = str(sampling.get("policy", "")).casefold()
    if model_id == "S03" and "uniform" not in policy:
        raise FinalSelectionError("S03 does not certify uniform Train sampling.")
    if model_id == "S06" and "class_balanced" not in policy and "inverse_frequency" not in policy:
        raise FinalSelectionError("S06 does not certify class-balanced Train sampling.")
    parameter_raw = _mapping(model.get("parameter_counts"), f"{model_id}.model.parameter_counts")
    parameter_counts = {
        str(key): (
            _nonnegative_int(value, f"{model_id}.parameter_counts.{key}")
            if str(key) == "non_trainable"
            else _positive_int(value, f"{model_id}.parameter_counts.{key}")
        )
        for key, value in parameter_raw.items()
    }
    checkpoint_path = _resolve_existing(directory / "best_model.pt", f"{model_id} best_model.pt", directory=False)
    checkpoint_fingerprint = _fingerprint(checkpoint_path, f"{model_id} best_model.pt")
    recorded_checkpoint = _checkpoint_recorded_in_threshold_integrity(threshold_integrity, model_id)
    if recorded_checkpoint is None:
        raise FinalSelectionError(f"Phase 11.8 integrity does not contain a checkpoint fingerprint for {model_id}.")
    if str(recorded_checkpoint.get("sha256")) != checkpoint_fingerprint["sha256"] or int(recorded_checkpoint.get("size_bytes", -1)) != checkpoint_fingerprint["size_bytes"]:
        raise FinalSelectionError(f"{model_id} checkpoint fingerprint differs from Phase 11.8 evidence.")
    comparison_resolution = _parse_resolution(comparison_row.get("input_resolution"), f"comparison {model_id}.input_resolution")
    metric_resolution = _parse_resolution(comparison_row.get("metric_output_resolution"), f"comparison {model_id}.metric_output_resolution")
    if comparison_resolution != input_resolution or metric_resolution != (COMMON_RESOLUTION, COMMON_RESOLUTION):
        raise FinalSelectionError(f"{model_id} comparison resolution does not match the approved 256x256 protocol.")
    comparison_parameter_count = comparison_row.get("parameter_count_total")
    if comparison_parameter_count not in (None, "") and int(float(comparison_parameter_count)) != parameter_counts.get("total"):
        raise FinalSelectionError(f"{model_id} comparison parameter count disagrees with training metadata.")
    inference_time = _finite(comparison_row.get("validation_inference_time_seconds"), f"comparison {model_id}.validation_inference_time_seconds")
    if inference_time < 0:
        raise FinalSelectionError(f"{model_id} validation inference time must not be negative.")
    preprocessing = _preprocessing_config(config, model, training, data)
    return ModelEvidence(
        model_id=model_id,
        directory=directory,
        config=config,
        summary=summary,
        checkpoint_path=checkpoint_path,
        checkpoint_fingerprint=checkpoint_fingerprint,
        model_name=model_name,
        input_resolution=input_resolution,
        parameter_counts=parameter_counts,
        manifest_fingerprints=config_fingerprints,
        split_counts=config_counts,
        preprocessing_config=preprocessing,
        comparison_row=comparison_row,
    )


# ---------------------------------------------------------------------------
# Phase 11.7 comparison reader
# ---------------------------------------------------------------------------


def _normalize_comparison_model(row: Mapping[str, Any], label: str, efficiency: Mapping[str, Any] | None = None) -> JsonDict:
    model_id = _text(_pick(row, "experiment_id", ("model_id",), label), f"{label}.experiment_id")
    metrics: JsonDict = {}
    for output_field, aliases in {
        "mean_dice": (),
        "mean_iou": (),
        "class_macro_dice": (),
        "worst_class_dice": (),
        "class_dice_gap": (),
        "empty_prediction_rate": (),
        "precision": ("mean_precision",),
        "recall": ("mean_recall",),
        "specificity": ("mean_specificity",),
        "pixel_accuracy": ("mean_pixel_accuracy",),
        "glioma_dice": (),
    }.items():
        metrics[output_field] = _finite(_pick(row, output_field, aliases, label), f"{label}.{output_field}")
    result: JsonDict = {
        "model_id": model_id,
        "experiment_name": _pick(row, "experiment_name", (), label, required=False) or model_id,
        "model_name": _text(_pick(row, "model_name", ("model_architecture", "architecture"), label), f"{label}.model_name"),
        "input_resolution": _pick(row, "input_resolution", (), label),
        "metric_output_resolution": _pick(row, "metric_output_resolution", ("output_resolution",), label),
        "evaluation_directory": _pick(row, "evaluation_directory", (), label, required=False),
        "metrics": metrics,
        "parameter_count_total": _optional_finite(_pick(row, "parameter_count_total", ("parameter_count",), label, required=False), f"{label}.parameter_count_total"),
        "parameter_count_trainable": _optional_finite(_pick(row, "parameter_count_trainable", (), label, required=False), f"{label}.parameter_count_trainable"),
        "validation_inference_time_seconds": _optional_finite(_pick(row, "validation_inference_time_seconds", ("validation_inference_seconds", "inference_time_seconds"), label, required=False), f"{label}.validation_inference_time_seconds"),
        "peak_gpu_memory_mb": _optional_finite(_pick(row, "peak_gpu_memory_mb", (), label, required=False), f"{label}.peak_gpu_memory_mb"),
    }
    if efficiency is not None:
        if result["parameter_count_total"] is None:
            result["parameter_count_total"] = _optional_finite(_pick(efficiency, "parameter_count_total", ("parameter_count",), f"{label}.efficiency", required=False), f"{label}.efficiency.parameter_count_total")
        if result["validation_inference_time_seconds"] is None:
            result["validation_inference_time_seconds"] = _optional_finite(_pick(efficiency, "validation_inference_time_seconds", ("validation_inference_seconds", "inference_time_seconds"), f"{label}.efficiency", required=False), f"{label}.efficiency.validation_inference_time_seconds")
    if model_id in ("S03", "S06") and result["validation_inference_time_seconds"] is None:
        raise FinalSelectionError(f"{label} has no validation inference time; model efficiency cannot be verified.")
    return result


def _normalize_comparison_class(row: Mapping[str, Any], label: str) -> JsonDict:
    class_label = _text(_pick(row, "class_label", ("class",), label), f"{label}.class_label")
    if class_label not in CLASS_NAMES:
        raise FinalSelectionError(f"{label} has unsupported class {class_label!r}.")
    result: JsonDict = {"class_label": class_label, "sample_count": _nonnegative_int(_pick(row, "sample_count", (), label), f"{label}.sample_count")}
    for field in ("mean_dice", "mean_iou", "empty_prediction_rate"):
        result[field] = _finite(_pick(row, field, (), label), f"{label}.{field}")
    return result


def load_comparison_evidence(comparison_dir: Path) -> tuple[ComparisonEvidence, tuple[Path, ...]]:
    directory = _resolve_existing(comparison_dir, "Phase 11.7 comparison directory", directory=True, root=SEGMENTATION_DIR)
    if directory.name != "experiment_comparison_v3":
        raise FinalSelectionError(f"Expected experiment_comparison_v3, found {directory.name!r}.")
    summary = _read_json(directory / "comparison_summary.json", "comparison_summary.json")
    integrity = _read_json(directory / "evaluation_integrity_checks.json", "evaluation_integrity_checks.json")
    if summary.get("phase") not in ("Phase 11.7", None) or summary.get("integrity_checks_pass") is not True or integrity.get("overall_pass") is not True:
        raise FinalSelectionError("Phase 11.7 comparison integrity checks are not passing.")
    experiment_rows, experiment_fields = _read_csv(directory / "experiment_comparison.csv", "experiment_comparison.csv")
    _require_fields(experiment_fields, ("input_resolution", "metric_output_resolution"), "experiment_comparison.csv")
    efficiency: dict[str, JsonDict] = {}
    efficiency_path = directory / "computational_efficiency.csv"
    if efficiency_path.is_file() and not efficiency_path.is_symlink():
        efficiency_rows, efficiency_fields = _read_csv(efficiency_path, "computational_efficiency.csv")
        _require_fields(efficiency_fields, ("experiment_id",), "computational_efficiency.csv")
        for index, row in enumerate(efficiency_rows, start=2):
            model_id = _text(_pick(row, "experiment_id", ("model_id",), f"computational_efficiency row {index}"), f"computational_efficiency row {index}.experiment_id")
            if model_id in efficiency:
                raise FinalSelectionError(f"computational_efficiency.csv repeats {model_id}.")
            efficiency[model_id] = dict(row)
    models: dict[str, JsonDict] = {}
    for index, row in enumerate(experiment_rows, start=2):
        row_model_id = str(row.get("experiment_id", row.get("model_id", "")))
        normalized = _normalize_comparison_model(row, f"experiment_comparison row {index}", efficiency.get(row_model_id))
        model_id = normalized["model_id"]
        if model_id in models:
            raise FinalSelectionError(f"experiment_comparison.csv repeats {model_id}.")
        if model_id in MODEL_IDS:
            models[model_id] = normalized
    if set(models) != set(MODEL_IDS):
        raise FinalSelectionError(f"Phase 11.7 comparison must contain exactly S03 and S06 evidence; found {sorted(models)}.")
    class_rows_raw, class_fields = _read_csv(directory / "classwise_comparison.csv", "classwise_comparison.csv")
    _require_fields(class_fields, ("class_label", "sample_count", "mean_dice"), "classwise_comparison.csv")
    class_rows: dict[str, dict[str, JsonDict]] = {model_id: {} for model_id in MODEL_IDS}
    for index, row in enumerate(class_rows_raw, start=2):
        model_id = _text(_pick(row, "experiment_id", ("model_id",), f"classwise row {index}"), f"classwise row {index}.experiment_id")
        if model_id not in class_rows:
            continue
        normalized = _normalize_comparison_class(row, f"classwise row {index}")
        class_label = normalized["class_label"]
        if class_label in class_rows[model_id]:
            raise FinalSelectionError(f"classwise_comparison.csv repeats {model_id}/{class_label}.")
        class_rows[model_id][class_label] = normalized
    for model_id in MODEL_IDS:
        if set(class_rows[model_id]) != set(CLASS_NAMES):
            raise FinalSelectionError(f"classwise_comparison.csv does not cover all classes for {model_id}.")
        dice_values = [class_rows[model_id][name]["mean_dice"] for name in CLASS_NAMES]
        model_metrics = models[model_id]["metrics"]
        expected = {
            "class_macro_dice": float(np.mean(dice_values)),
            "worst_class_dice": float(np.min(dice_values)),
            "class_dice_gap": float(np.max(dice_values) - np.min(dice_values)),
            "glioma_dice": class_rows[model_id]["glioma_tumor"]["mean_dice"],
        }
        for field, expected_value in expected.items():
            if abs(model_metrics[field] - expected_value) > COMPARISON_TOLERANCE:
                raise FinalSelectionError(f"Phase 11.7 {model_id}.{field} disagrees with classwise comparison.")
        model_metrics["meningioma_dice"] = class_rows[model_id]["meningioma_tumor"]["mean_dice"]
        model_metrics["pituitary_dice"] = class_rows[model_id]["pituitary_tumor"]["mean_dice"]
    source_names = (
        "comparison_summary.json",
        "evaluation_integrity_checks.json",
        "experiment_comparison.csv",
        "classwise_comparison.csv",
    )
    if efficiency_path.is_file() and not efficiency_path.is_symlink():
        source_names += ("computational_efficiency.csv",)
    source_files = tuple(directory / name for name in source_names)
    return ComparisonEvidence(directory, summary, integrity, models, class_rows, source_files), source_files


# ---------------------------------------------------------------------------
# Phase 11.8 threshold reader
# ---------------------------------------------------------------------------


def _normalize_threshold_row(row: Mapping[str, Any], label: str) -> JsonDict:
    model_id = _text(_pick(row, "model_id", ("experiment_id",), label), f"{label}.model_id")
    threshold = round(_finite(_pick(row, "threshold", (), label), f"{label}.threshold"), 2)
    result: JsonDict = {"model_id": model_id, "threshold": threshold, "sample_count": _nonnegative_int(_pick(row, "sample_count", (), label), f"{label}.sample_count")}
    for field in THRESHOLD_METRICS:
        result[field] = _finite(_pick(row, field, (), label), f"{label}.{field}")
    result["objective_value"] = _optional_finite(_pick(row, "objective_value", (), label, required=False), f"{label}.objective_value")
    return result


def _normalize_threshold_class(row: Mapping[str, Any], label: str) -> JsonDict:
    model_id = _text(_pick(row, "model_id", ("experiment_id",), label), f"{label}.model_id")
    threshold = round(_finite(_pick(row, "threshold", (), label), f"{label}.threshold"), 2)
    class_label = _text(_pick(row, "class_label", (), label), f"{label}.class_label")
    if class_label not in CLASS_NAMES:
        raise FinalSelectionError(f"{label}.class_label is unsupported: {class_label!r}.")
    result: JsonDict = {"model_id": model_id, "threshold": threshold, "class_label": class_label, "sample_count": _nonnegative_int(_pick(row, "sample_count", (), label), f"{label}.sample_count")}
    for field in ("mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_specificity", "mean_pixel_accuracy", "empty_prediction_rate"):
        result[field] = _finite(_pick(row, field, (), label), f"{label}.{field}")
    return result


def _normalize_baseline_row(row: Mapping[str, Any], label: str) -> JsonDict:
    model_id = _text(_pick(row, "model_id", ("experiment_id",), label), f"{label}.model_id")
    candidate_name = _text(_pick(row, "candidate_name", (), label), f"{label}.candidate_name")
    if candidate_name not in CANDIDATE_NAMES:
        raise FinalSelectionError(f"{label}.candidate_name is unsupported: {candidate_name!r}.")
    result: JsonDict = {
        "model_id": model_id,
        "candidate_name": candidate_name,
        "baseline_threshold": round(_finite(_pick(row, "baseline_threshold", (), label), f"{label}.baseline_threshold"), 2),
        "candidate_threshold": round(_finite(_pick(row, "candidate_threshold", (), label), f"{label}.candidate_threshold"), 2),
    }
    for field in THRESHOLD_METRICS:
        result[f"baseline_{field}"] = _finite(_pick(row, f"baseline_{field}", (), label), f"{label}.baseline_{field}")
        result[f"candidate_{field}"] = _finite(_pick(row, f"candidate_{field}", (), label), f"{label}.candidate_{field}")
        result[f"delta_{field}"] = _finite(_pick(row, f"delta_{field}", (), label), f"{label}.delta_{field}")
    return result


def _normalize_bootstrap_row(row: Mapping[str, Any], label: str) -> JsonDict:
    model_id = _text(_pick(row, "model_id", ("experiment_id",), label), f"{label}.model_id")
    candidate_name = _text(_pick(row, "candidate_name", (), label), f"{label}.candidate_name")
    scope = _text(_pick(row, "scope", (), label), f"{label}.scope")
    class_label = str(row.get("class_label", "")).strip()
    if candidate_name not in CANDIDATE_NAMES or scope not in BOOTSTRAP_SCOPES or (scope == "classwise" and class_label not in CLASS_NAMES) or (scope == "overall" and class_label):
        raise FinalSelectionError(f"{label} has an unsupported candidate/bootstrap scope.")
    result: JsonDict = {
        "model_id": model_id,
        "candidate_name": candidate_name,
        "candidate_threshold": round(_finite(_pick(row, "candidate_threshold", (), label), f"{label}.candidate_threshold"), 2),
        "scope": scope,
        "class_label": class_label,
        "metric": _text(_pick(row, "metric", (), label), f"{label}.metric"),
        "sample_count": _positive_int(_pick(row, "sample_count", (), label), f"{label}.sample_count"),
        "baseline_mean": _finite(_pick(row, "baseline_mean", (), label), f"{label}.baseline_mean"),
        "candidate_mean": _finite(_pick(row, "candidate_mean", (), label), f"{label}.candidate_mean"),
        "delta_mean": _finite(_pick(row, "delta_mean", (), label), f"{label}.delta_mean"),
        "ci_lower": _finite(_pick(row, "ci_lower", (), label), f"{label}.ci_lower"),
        "ci_upper": _finite(_pick(row, "ci_upper", (), label), f"{label}.ci_upper"),
        "repetitions": _positive_int(_pick(row, "repetitions", (), label), f"{label}.repetitions"),
        "seed": _nonnegative_int(_pick(row, "seed", (), label), f"{label}.seed"),
        "confidence_level": _finite(_pick(row, "confidence_level", (), label), f"{label}.confidence_level"),
        "bootstrap_unit": _text(_pick(row, "bootstrap_unit", (), label), f"{label}.bootstrap_unit"),
    }
    if result["metric"].casefold() != "dice":
        raise FinalSelectionError(f"{label}.metric must be Dice for Phase 11.8 bootstrap evidence.")
    if result["ci_lower"] > result["ci_upper"]:
        raise FinalSelectionError(f"{label} has an inverted confidence interval.")
    return result


def _candidate_map(payload: Mapping[str, Any]) -> Mapping[str, Mapping[str, JsonDict]]:
    raw_models = _mapping(payload.get("models"), "threshold_selection_candidates.models")
    result: dict[str, Mapping[str, JsonDict]] = {}
    for model_id in MODEL_IDS:
        raw_model = _mapping(raw_models.get(model_id), f"threshold_selection_candidates.models.{model_id}")
        raw_candidates = _mapping(raw_model.get("candidates"), f"threshold_selection_candidates.models.{model_id}.candidates")
        if set(raw_candidates) != set(CANDIDATE_NAMES):
            raise FinalSelectionError(f"Threshold candidate map for {model_id} does not contain exactly the six approved candidates.")
        result[model_id] = {name: dict(_mapping(raw_candidates[name], f"candidate {model_id}/{name}")) for name in CANDIDATE_NAMES}
    return result


def load_threshold_evidence(threshold_dir: Path) -> tuple[ThresholdEvidence, tuple[Path, ...]]:
    directory = _resolve_existing(threshold_dir, "Phase 11.8 threshold optimization directory", directory=True, root=SEGMENTATION_DIR)
    if directory.name != "threshold_optimization_v1":
        raise FinalSelectionError(f"Expected threshold_optimization_v1, found {directory.name!r}.")
    summary = _read_json(directory / "threshold_optimization_summary.json", "threshold_optimization_summary.json")
    config = _read_json(directory / "threshold_optimization_config.json", "threshold_optimization_config.json")
    integrity = _read_json(directory / "evaluation_integrity_checks.json", "threshold evaluation_integrity_checks.json")
    if summary.get("report_version") != "segmentation-threshold-optimization-v1" or config.get("report_version") != "segmentation-threshold-optimization-v1":
        raise FinalSelectionError("Input is not a Phase 11.8 threshold_optimization_v1 bundle.")
    if summary.get("status") != "completed_validation_only" or summary.get("integrity_checks_pass") is not True or integrity.get("overall_pass") is not True:
        raise FinalSelectionError("Phase 11.8 threshold bundle is not completed with passing integrity checks.")
    if summary.get("final_model_selected") is not False or summary.get("final_threshold_selected") is not False:
        raise FinalSelectionError("Phase 11.8 input unexpectedly contains a final selection.")
    scope = _mapping(integrity.get("scope"), "Phase 11.8 integrity.scope")
    forbidden_true = ("test_images_masks_loaded", "test_inference_performed", "model_retraining_performed")
    if any(scope.get(field) is not False for field in forbidden_true):
        raise FinalSelectionError("Phase 11.8 scope does not certify Validation-only, no-retraining execution.")
    evaluation = _mapping(config.get("evaluation"), "threshold_optimization_config.evaluation")
    configured_thresholds = tuple(round(_finite(value, "configured threshold"), 2) for value in evaluation.get("thresholds", ()))
    if configured_thresholds != THRESHOLDS or round(_finite(evaluation.get("baseline_threshold"), "configured baseline threshold"), 2) != BASELINE_THRESHOLD:
        raise FinalSelectionError("Phase 11.8 threshold grid is not the fixed 19-value grid with baseline 0.50.")
    candidate_payload = _read_json(directory / "threshold_selection_candidates.json", "threshold_selection_candidates.json")
    candidates = _candidate_map(candidate_payload)
    threshold_raw, threshold_fields = _read_csv(directory / "threshold_metrics.csv", "threshold_metrics.csv")
    _require_fields(threshold_fields, ("model_id", "threshold", "sample_count", "mean_dice", "mean_iou"), "threshold_metrics.csv")
    threshold_rows: dict[str, dict[float, JsonDict]] = {model_id: {} for model_id in MODEL_IDS}
    for index, row in enumerate(threshold_raw, start=2):
        normalized = _normalize_threshold_row(row, f"threshold_metrics row {index}")
        if normalized["model_id"] not in threshold_rows:
            continue
        threshold = normalized["threshold"]
        if threshold in threshold_rows[normalized["model_id"]]:
            raise FinalSelectionError(f"threshold_metrics.csv repeats {normalized['model_id']}/{threshold:.2f}.")
        threshold_rows[normalized["model_id"]][threshold] = normalized
    for model_id in MODEL_IDS:
        if tuple(sorted(threshold_rows[model_id])) != THRESHOLDS:
            raise FinalSelectionError(f"threshold_metrics.csv must contain exactly 19 thresholds for {model_id}.")
    class_raw, class_fields = _read_csv(directory / "classwise_threshold_metrics.csv", "classwise_threshold_metrics.csv")
    _require_fields(class_fields, ("model_id", "threshold", "class_label", "sample_count", "mean_dice"), "classwise_threshold_metrics.csv")
    class_rows: dict[tuple[str, float], dict[str, JsonDict]] = {}
    for index, row in enumerate(class_raw, start=2):
        normalized = _normalize_threshold_class(row, f"classwise_threshold_metrics row {index}")
        key = (normalized["model_id"], normalized["threshold"])
        if normalized["model_id"] not in MODEL_IDS:
            continue
        class_rows.setdefault(key, {})[normalized["class_label"]] = normalized
    for model_id in MODEL_IDS:
        for threshold in THRESHOLDS:
            if set(class_rows.get((model_id, threshold), {})) != set(CLASS_NAMES):
                raise FinalSelectionError(f"classwise threshold metrics do not cover all classes for {model_id}/{threshold:.2f}.")
            dice_values = [class_rows[(model_id, threshold)][name]["mean_dice"] for name in CLASS_NAMES]
            overall = threshold_rows[model_id][threshold]
            derived = {
                "class_macro_dice": float(np.mean(dice_values)),
                "worst_class_dice": float(np.min(dice_values)),
                "class_dice_gap": float(np.max(dice_values) - np.min(dice_values)),
                "glioma_dice": class_rows[(model_id, threshold)]["glioma_tumor"]["mean_dice"],
            }
            for field, expected in derived.items():
                if abs(overall[field] - expected) > COMPARISON_TOLERANCE:
                    raise FinalSelectionError(f"Phase 11.8 {model_id}/{threshold:.2f}.{field} disagrees with classwise threshold metrics.")
    baseline_raw, baseline_fields = _read_csv(directory / "threshold_baseline_comparison.csv", "threshold_baseline_comparison.csv")
    _require_fields(baseline_fields, ("model_id", "candidate_name", "baseline_threshold", "candidate_threshold"), "threshold_baseline_comparison.csv")
    baseline_rows: dict[tuple[str, str], JsonDict] = {}
    for index, row in enumerate(baseline_raw, start=2):
        normalized = _normalize_baseline_row(row, f"threshold_baseline_comparison row {index}")
        key = (normalized["model_id"], normalized["candidate_name"])
        if normalized["model_id"] not in MODEL_IDS:
            continue
        if key in baseline_rows:
            raise FinalSelectionError(f"threshold_baseline_comparison.csv repeats {key}.")
        baseline_rows[key] = normalized
    for model_id in MODEL_IDS:
        if {candidate for current_model, candidate in baseline_rows if current_model == model_id} != set(CANDIDATE_NAMES):
            raise FinalSelectionError(f"threshold baseline comparison does not cover all candidates for {model_id}.")
        for candidate_name in CANDIDATE_NAMES:
            row = baseline_rows[(model_id, candidate_name)]
            if row["baseline_threshold"] != BASELINE_THRESHOLD or row["candidate_threshold"] not in THRESHOLDS:
                raise FinalSelectionError(f"Invalid threshold baseline row for {model_id}/{candidate_name}.")
            candidate_metric = threshold_rows[model_id][row["candidate_threshold"]]
            baseline_metric = threshold_rows[model_id][BASELINE_THRESHOLD]
            for field in THRESHOLD_METRICS:
                if abs(row[f"candidate_{field}"] - candidate_metric[field]) > COMPARISON_TOLERANCE or abs(row[f"baseline_{field}"] - baseline_metric[field]) > COMPARISON_TOLERANCE or abs(row[f"delta_{field}"] - (candidate_metric[field] - baseline_metric[field])) > COMPARISON_TOLERANCE:
                    raise FinalSelectionError(f"Phase 11.8 baseline comparison disagrees with threshold_metrics for {model_id}/{candidate_name}/{field}.")
            candidate_detail = candidates[model_id][candidate_name]
            if round(_finite(candidate_detail.get("threshold"), f"candidate {model_id}/{candidate_name}.threshold"), 2) != row["candidate_threshold"]:
                raise FinalSelectionError(f"Candidate JSON threshold disagrees with baseline comparison for {model_id}/{candidate_name}.")
    bootstrap_raw, bootstrap_fields = _read_csv(directory / "paired_bootstrap_results.csv", "paired_bootstrap_results.csv")
    _require_fields(bootstrap_fields, ("model_id", "candidate_name", "candidate_threshold", "scope", "class_label", "metric", "ci_lower", "ci_upper"), "paired_bootstrap_results.csv")
    bootstrap_rows: dict[tuple[str, str, str, str], JsonDict] = {}
    for index, row in enumerate(bootstrap_raw, start=2):
        normalized = _normalize_bootstrap_row(row, f"paired_bootstrap_results row {index}")
        if normalized["model_id"] not in MODEL_IDS:
            continue
        key = (normalized["model_id"], normalized["candidate_name"], normalized["scope"], normalized["class_label"])
        if key in bootstrap_rows:
            raise FinalSelectionError(f"paired_bootstrap_results.csv repeats {key}.")
        bootstrap_rows[key] = normalized
    for model_id in MODEL_IDS:
        for candidate_name in CANDIDATE_NAMES:
            candidate_threshold = baseline_rows[(model_id, candidate_name)]["candidate_threshold"]
            for scope, class_label in (("overall", ""), *[("classwise", name) for name in CLASS_NAMES]):
                key = (model_id, candidate_name, scope, class_label)
                if key not in bootstrap_rows:
                    raise FinalSelectionError(f"Missing paired bootstrap row {key}.")
                if bootstrap_rows[key]["candidate_threshold"] != candidate_threshold:
                    raise FinalSelectionError(f"Bootstrap candidate threshold disagrees for {key}.")
    source_names = (
        "threshold_optimization_summary.json",
        "threshold_optimization_config.json",
        "evaluation_integrity_checks.json",
        "threshold_metrics.csv",
        "classwise_threshold_metrics.csv",
        "threshold_selection_candidates.json",
        "threshold_baseline_comparison.csv",
        "paired_bootstrap_results.csv",
    )
    source_files = tuple(directory / name for name in source_names)
    return ThresholdEvidence(directory, summary, config, integrity, threshold_rows, class_rows, baseline_rows, bootstrap_rows, candidates, source_files), source_files


# ---------------------------------------------------------------------------
# Selection policy and output tables
# ---------------------------------------------------------------------------


def _metric_value(model: Mapping[str, Any], field: str) -> float:
    return float(model["metrics"][field])


def _directionally_at_least(first: float, second: float, field: str) -> bool:
    if field in HIGHER_IS_BETTER:
        return first >= second - COMPARISON_TOLERANCE
    return first <= second + COMPARISON_TOLERANCE


def _directionally_strictly_better(first: float, second: float, field: str) -> bool:
    if field in HIGHER_IS_BETTER:
        return first > second + COMPARISON_TOLERANCE
    return first < second - COMPARISON_TOLERANCE


def _model_dominance(first: Mapping[str, Any], second: Mapping[str, Any]) -> tuple[bool, bool, dict[str, float]]:
    fields = ("mean_dice", "mean_iou", "class_macro_dice", "worst_class_dice", "glioma_dice", "class_dice_gap", "empty_prediction_rate", "precision", "recall")
    deltas = {field: _metric_value(first, field) - _metric_value(second, field) for field in fields}
    first_dominates = all(_directionally_at_least(_metric_value(first, field), _metric_value(second, field), field) for field in fields) and any(_directionally_strictly_better(_metric_value(first, field), _metric_value(second, field), field) for field in fields)
    second_dominates = all(_directionally_at_least(_metric_value(second, field), _metric_value(first, field), field) for field in fields) and any(_directionally_strictly_better(_metric_value(second, field), _metric_value(first, field), field) for field in fields)
    return first_dominates, second_dominates, deltas


def _model_selection(models: Mapping[str, JsonDict]) -> tuple[str, JsonDict]:
    s03 = models["S03"]
    s06 = models["S06"]
    s06_dominates, s03_dominates, deltas = _model_dominance(s06, s03)
    if s06_dominates:
        selected = "S06"
        decision = "S06 directionally dominates S03 across the required performance metrics within tolerance."
    elif s03_dominates:
        selected = "S03"
        decision = "S03 directionally dominates S06 across the required performance metrics within tolerance."
    else:
        selected = "S06"
        decision = "Neither model dominates the other; the explicit Glioma/class-balance priority order selected S06 unless a higher-priority metric favored S03."
        for field in MODEL_PRIORITY:
            delta = deltas[field]
            if abs(delta) <= COMPARISON_TOLERANCE:
                continue
            selected = "S06" if (delta > 0 if field in HIGHER_IS_BETTER else delta < 0) else "S03"
            decision = f"The models are non-dominated; {field} is the first non-tied metric in the declared priority order and favors {selected}."
            break
    efficiency = {
        "S03": {
            "checkpoint_size_bytes": None,
            "parameter_count_total": s03.get("parameter_count_total"),
            "validation_inference_time_seconds": s03.get("validation_inference_time_seconds"),
        },
        "S06": {
            "checkpoint_size_bytes": None,
            "parameter_count_total": s06.get("parameter_count_total"),
            "validation_inference_time_seconds": s06.get("validation_inference_time_seconds"),
        },
    }
    strengths: list[str] = []
    limitations: list[str] = []
    other = "S03" if selected == "S06" else "S06"
    for field in MODEL_PRIORITY:
        selected_value = _metric_value(models[selected], field)
        other_value = _metric_value(models[other], field)
        if _directionally_strictly_better(selected_value, other_value, field):
            strengths.append(f"{field}={selected_value:.6f} exceeds {other}={other_value:.6f}.")
        elif _directionally_strictly_better(other_value, selected_value, field):
            limitations.append(f"{field}={selected_value:.6f} is below {other}={other_value:.6f}.")
    selected_time = models[selected].get("validation_inference_time_seconds")
    other_time = models[other].get("validation_inference_time_seconds")
    if selected_time is not None and other_time is not None:
        if selected_time > other_time + COMPARISON_TOLERANCE:
            limitations.append(f"Validation inference time is slower ({selected_time:.6f}s vs {other} {other_time:.6f}s).")
        elif selected_time < other_time - COMPARISON_TOLERANCE:
            strengths.append(f"Validation inference time is faster ({selected_time:.6f}s vs {other} {other_time:.6f}s).")
    selected_size = models[selected].get("checkpoint_size_bytes")
    other_size = models[other].get("checkpoint_size_bytes")
    if selected_size is not None and other_size is not None:
        if selected_size > other_size:
            limitations.append(f"Checkpoint payload is larger ({int(selected_size)} bytes vs {other} {int(other_size)} bytes).")
        elif selected_size < other_size:
            strengths.append(f"Checkpoint payload is smaller ({int(selected_size)} bytes vs {other} {int(other_size)} bytes).")
    rationale: JsonDict = {
        "selected_model_id": selected,
        "decision": decision,
        "policy": {
            "dominance_metrics": ["mean_dice", "mean_iou", "class_macro_dice", "worst_class_dice", "glioma_dice", "class_dice_gap", "empty_prediction_rate", "precision", "recall"],
            "non_dominated_priority": list(MODEL_PRIORITY),
            "higher_is_better": sorted(HIGHER_IS_BETTER),
            "no_weighted_composite_score": True,
            "s06_priority_is_not_an_override": True,
        },
        "metric_deltas_s06_minus_s03": deltas,
        "dominance": {"s06_dominates_s03": s06_dominates, "s03_dominates_s06": s03_dominates, "non_dominated_tradeoff": not s06_dominates and not s03_dominates},
        "strengths": strengths,
        "tradeoffs_or_limitations": limitations,
        "efficiency_evidence": efficiency,
        "evidence_source": "Phase 11.7 experiment_comparison.csv plus formal training metadata and checkpoint fingerprints",
    }
    return selected, rationale


def _validate_baseline_equivalence(comparison: ComparisonEvidence, threshold: ThresholdEvidence) -> JsonDict:
    checks: dict[str, JsonDict] = {}
    for model_id in MODEL_IDS:
        comparison_model = comparison.models[model_id]
        threshold_row = threshold.threshold_rows[model_id][BASELINE_THRESHOLD]
        field_pairs = {
            "mean_dice": (comparison_model["metrics"]["mean_dice"], threshold_row["mean_dice"]),
            "mean_iou": (comparison_model["metrics"]["mean_iou"], threshold_row["mean_iou"]),
            "class_macro_dice": (comparison_model["metrics"]["class_macro_dice"], threshold_row["class_macro_dice"]),
            "worst_class_dice": (comparison_model["metrics"]["worst_class_dice"], threshold_row["worst_class_dice"]),
            "glioma_dice": (comparison_model["metrics"]["glioma_dice"], threshold_row["glioma_dice"]),
            "class_dice_gap": (comparison_model["metrics"]["class_dice_gap"], threshold_row["class_dice_gap"]),
            "empty_prediction_rate": (comparison_model["metrics"]["empty_prediction_rate"], threshold_row["empty_prediction_rate"]),
            "precision": (comparison_model["metrics"]["precision"], threshold_row["mean_precision"]),
            "recall": (comparison_model["metrics"]["recall"], threshold_row["mean_recall"]),
        }
        deltas = {field: abs(first - second) for field, (first, second) in field_pairs.items()}
        class_checks: dict[str, float] = {}
        for class_label in CLASS_NAMES:
            comparison_value = comparison.class_rows[model_id][class_label]["mean_dice"]
            threshold_value = threshold.class_rows[(model_id, BASELINE_THRESHOLD)][class_label]["mean_dice"]
            class_checks[class_label] = abs(comparison_value - threshold_value)
        matches = max((*deltas.values(), *class_checks.values()), default=0.0) <= COMPARISON_TOLERANCE
        checks[model_id] = {
            "matches": matches,
            "tolerance": COMPARISON_TOLERANCE,
            "metric_abs_deltas": deltas,
            "class_dice_abs_deltas": class_checks,
            "comparison_source": _relative(comparison.directory / "experiment_comparison.csv"),
            "threshold_source": _relative(threshold.directory / "threshold_metrics.csv"),
        }
    if not all(item["matches"] for item in checks.values()):
        raise FinalSelectionError("Threshold 0.50 does not reproduce Phase 11.7 metrics within 1e-4.")
    return checks


def _candidate_decision_rows(
    model_id: str,
    threshold: ThresholdEvidence,
    minimum_improvement: float,
) -> list[JsonDict]:
    rows: list[JsonDict] = []
    for candidate_name in CANDIDATE_NAMES:
        baseline = threshold.baseline_rows[(model_id, candidate_name)]
        candidate_threshold = baseline["candidate_threshold"]
        overall_bootstrap = threshold.bootstrap_rows[(model_id, candidate_name, "overall", "")]
        glioma_bootstrap = threshold.bootstrap_rows[(model_id, candidate_name, "classwise", "glioma_tumor")]
        baseline_class = threshold.class_rows[(model_id, BASELINE_THRESHOLD)]
        candidate_class = threshold.class_rows[(model_id, candidate_threshold)]
        classwise_noninferior = all(
            candidate_class[class_name]["mean_dice"] >= baseline_class[class_name]["mean_dice"] - COMPARISON_TOLERANCE
            for class_name in CLASS_NAMES
        )
        classwise_noninferior = classwise_noninferior and baseline["candidate_class_dice_gap"] <= baseline["baseline_class_dice_gap"] + COMPARISON_TOLERANCE
        classwise_noninferior = classwise_noninferior and baseline["candidate_empty_prediction_rate"] <= baseline["baseline_empty_prediction_rate"] + COMPARISON_TOLERANCE
        material = baseline["delta_mean_dice"] >= minimum_improvement
        overall_supported = overall_bootstrap["ci_lower"] > 0.0
        glioma_supported = baseline["delta_glioma_dice"] <= COMPARISON_TOLERANCE or glioma_bootstrap["ci_lower"] > 0.0
        eligible = candidate_threshold != BASELINE_THRESHOLD and material and overall_supported and glioma_supported and classwise_noninferior
        reasons: list[str] = []
        if candidate_threshold == BASELINE_THRESHOLD:
            reasons.append("candidate threshold is the 0.50 baseline")
        if not material:
            reasons.append(f"mean Dice improvement {baseline['delta_mean_dice']:.6f} is below the material threshold {minimum_improvement:.6f}")
        if not overall_supported:
            reasons.append(f"overall bootstrap CI [{overall_bootstrap['ci_lower']:.6f}, {overall_bootstrap['ci_upper']:.6f}] includes 0 or is not positive")
        if not glioma_supported:
            reasons.append(f"Glioma bootstrap CI [{glioma_bootstrap['ci_lower']:.6f}, {glioma_bootstrap['ci_upper']:.6f}] does not support the observed Glioma improvement")
        if not classwise_noninferior:
            reasons.append("class-wise Dice, class Dice gap, or empty prediction rate is worse than baseline")
        if not reasons:
            reasons.append("material, bootstrap-supported improvement with no class-balance regression")
        row: JsonDict = {
            "model_id": model_id,
            "candidate_name": candidate_name,
            "baseline_threshold": BASELINE_THRESHOLD,
            "candidate_threshold": candidate_threshold,
            "material_mean_dice_improvement": material,
            "overall_bootstrap_supported": overall_supported,
            "glioma_bootstrap_supported": glioma_supported,
            "classwise_noninferior": classwise_noninferior,
            "eligible": eligible,
            "decision_reason": "; ".join(reasons),
            "overall_bootstrap_delta_mean": overall_bootstrap["delta_mean"],
            "overall_ci_lower": overall_bootstrap["ci_lower"],
            "overall_ci_upper": overall_bootstrap["ci_upper"],
            "glioma_ci_lower": glioma_bootstrap["ci_lower"],
            "glioma_ci_upper": glioma_bootstrap["ci_upper"],
        }
        for field in THRESHOLD_METRICS:
            row[f"baseline_{field}"] = baseline[f"baseline_{field}"]
            row[f"candidate_{field}"] = baseline[f"candidate_{field}"]
            row[f"delta_{field}"] = baseline[f"delta_{field}"]
        row["decision_status"] = "eligible_candidate" if eligible else "not_selected"
        rows.append(row)
    return rows


def _candidate_rank(row: Mapping[str, Any]) -> tuple[float, ...]:
    return (
        float(row["candidate_mean_dice"]),
        float(row["candidate_class_macro_dice"]),
        float(row["candidate_worst_class_dice"]),
        float(row["candidate_glioma_dice"]),
        -float(row["candidate_class_dice_gap"]),
        -float(row["candidate_empty_prediction_rate"]),
        -abs(float(row["candidate_threshold"]) - BASELINE_THRESHOLD),
        -float(row["candidate_threshold"]),
    )


def _threshold_selection(
    model_id: str,
    threshold: ThresholdEvidence,
    minimum_improvement: float,
) -> tuple[float, JsonDict, list[JsonDict]]:
    candidate_rows = _candidate_decision_rows(model_id, threshold, minimum_improvement)
    eligible = [row for row in candidate_rows if row["eligible"]]
    if eligible:
        selected_row = sorted(eligible, key=_candidate_rank, reverse=True)[0]
        selected_threshold = float(selected_row["candidate_threshold"])
        selected_candidate = selected_row["candidate_name"]
        decision = "A non-baseline candidate passed the material-improvement, bootstrap, and class-balance gates."
    else:
        selected_row = None
        selected_threshold = BASELINE_THRESHOLD
        selected_candidate = None
        decision = "No non-baseline candidate passed every conservative gate; threshold 0.50 was retained."
    for row in candidate_rows:
        row["decision_status"] = "selected_final_candidate" if selected_row is not None and row is selected_row else "not_selected"
    rationale: JsonDict = {
        "selected_threshold": selected_threshold,
        "selected_candidate_name": selected_candidate,
        "decision": decision,
        "policy": {
            "baseline_threshold": BASELINE_THRESHOLD,
            "fixed_threshold_grid": list(THRESHOLDS),
            "minimum_mean_dice_improvement": minimum_improvement,
            "overall_bootstrap_gate": "candidate overall paired-bootstrap 95% CI lower bound must be > 0",
            "glioma_bootstrap_gate": "if Glioma Dice improves, its classwise paired-bootstrap 95% CI lower bound must be > 0",
            "class_balance_gate": "each class Dice must be non-inferior; class Dice gap and empty prediction rate must not increase",
            "selection_rule_among_eligible": ["candidate mean Dice", "candidate class macro Dice", "candidate worst class Dice", "candidate Glioma Dice", "lower class Dice gap", "lower empty prediction rate", "closest to 0.50", "lower threshold"],
            "default_behavior": "retain 0.50 when improvement is immaterial or bootstrap evidence includes 0",
        },
        "candidate_evidence": candidate_rows,
        "selection_bias_warning": "Checkpoint and threshold selection use the same Validation split; this is not independent Test evidence.",
    }
    baseline_row = threshold.threshold_rows[model_id][BASELINE_THRESHOLD]
    grid_rows = [dict(threshold.threshold_rows[model_id][value]) for value in THRESHOLDS]
    for row in grid_rows:
        row["is_baseline_threshold"] = row["threshold"] == BASELINE_THRESHOLD
        row["is_selected_threshold"] = row["threshold"] == selected_threshold
        row["candidate_names"] = [name for name in CANDIDATE_NAMES if threshold.baseline_rows[(model_id, name)]["candidate_threshold"] == row["threshold"]]
    rationale["baseline_metrics"] = baseline_row
    return selected_threshold, rationale, candidate_rows


def _model_csv_rows(models: Mapping[str, ModelEvidence], selected_model_id: str) -> list[JsonDict]:
    rows: list[JsonDict] = []
    for model_id in MODEL_IDS:
        evidence = models[model_id]
        source = evidence.comparison_row
        metrics = source["metrics"]
        row: JsonDict = {
            "model_id": model_id,
            "model_architecture": evidence.model_name,
            "input_resolution": "x".join(str(value) for value in evidence.input_resolution),
            "metric_output_resolution": COMMON_RESOLUTION,
            "selected_model": model_id == selected_model_id,
            "checkpoint_path": _relative(evidence.checkpoint_path),
            "checkpoint_size_bytes": evidence.checkpoint_fingerprint["size_bytes"],
            "parameter_count_total": evidence.parameter_counts.get("total"),
            "parameter_count_trainable": evidence.parameter_counts.get("trainable"),
            "validation_inference_time_seconds": source["validation_inference_time_seconds"],
            "peak_gpu_memory_mb": source.get("peak_gpu_memory_mb"),
            "sampling_policy": _mapping(evidence.config["training"], f"{model_id}.training")["sampling"].get("policy"),
        }
        row.update(metrics)
        rows.append(row)
    return rows


def _threshold_csv_rows(candidate_rows_by_model: Mapping[str, Sequence[JsonDict]], selected_model_id: str, selected_threshold: float) -> list[JsonDict]:
    rows: list[JsonDict] = []
    for model_id in MODEL_IDS:
        model_rows = list(candidate_rows_by_model[model_id])
        for row in model_rows:
            row = dict(row)
            row["final_selected_threshold"] = row["candidate_threshold"] == selected_threshold and model_id == selected_model_id and row["eligible"]
            rows.append(row)
        baseline = {
            "model_id": model_id,
            "candidate_name": "baseline_0_50",
            "baseline_threshold": BASELINE_THRESHOLD,
            "candidate_threshold": BASELINE_THRESHOLD,
            "candidate_mean_dice": model_rows[0]["baseline_mean_dice"],
            "delta_mean_dice": 0.0,
            "material_mean_dice_improvement": False,
            "overall_bootstrap_supported": False,
            "glioma_bootstrap_supported": False,
            "classwise_noninferior": True,
            "eligible": True,
            "decision_reason": "Reference/default threshold 0.50.",
            "overall_bootstrap_delta_mean": 0.0,
            "overall_ci_lower": None,
            "overall_ci_upper": None,
            "glioma_ci_lower": None,
            "glioma_ci_upper": None,
            "decision_status": "selected_final_baseline" if model_id == selected_model_id and selected_threshold == BASELINE_THRESHOLD else "baseline_reference",
            "final_selected_threshold": model_id == selected_model_id and selected_threshold == BASELINE_THRESHOLD,
        }
        for field in THRESHOLD_METRICS:
            baseline[f"baseline_{field}"] = model_rows[0][f"baseline_{field}"]
            baseline[f"candidate_{field}"] = model_rows[0][f"baseline_{field}"]
            baseline[f"delta_{field}"] = 0.0
        rows.append(baseline)
    return rows


# ---------------------------------------------------------------------------
# Figure generation and self-contained HTML
# ---------------------------------------------------------------------------


def _save_figure(figure: Any, figures_dir: Path, stem: str) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png = figures_dir / f"{stem}.png"
    svg = figures_dir / f"{stem}.svg"
    figure.tight_layout()
    figure.savefig(png, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    figure.savefig(svg, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return [f"figures/{png.name}", f"figures/{svg.name}"]


def _plot_model_comparison(model_rows: Sequence[Mapping[str, Any]], figures_dir: Path) -> list[str]:
    fields = ("mean_dice", "mean_iou", "class_macro_dice", "worst_class_dice", "glioma_dice", "precision", "recall")
    labels = ("Mean Dice", "Mean IoU", "Class Macro Dice", "Worst Class Dice", "Glioma Dice", "Precision", "Recall")
    figure, axis = plt.subplots(figsize=(11.0, 5.8))
    positions = np.arange(len(fields))
    width = 0.36
    colors = {"S03": "#7c3aed", "S06": "#0891b2"}
    for offset, model_id in enumerate(MODEL_IDS):
        row = next(item for item in model_rows if item["model_id"] == model_id)
        axis.bar(positions + (offset - 0.5) * width, [float(row[field]) for field in fields], width=width, label=model_id, color=colors[model_id])
    axis.set_xticks(positions, labels, rotation=25, ha="right")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Validation metric")
    axis.set_title("Final model comparison at Validation threshold 0.50")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    return _save_figure(figure, figures_dir, "s03_vs_s06_final_model_comparison")


def _plot_classwise(model_rows: Sequence[Mapping[str, Any]], comparison: ComparisonEvidence, figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(9.0, 5.6))
    positions = np.arange(len(CLASS_NAMES))
    width = 0.36
    colors = {"S03": "#7c3aed", "S06": "#0891b2"}
    labels = [name.replace("_tumor", "").capitalize() for name in CLASS_NAMES]
    for offset, model_id in enumerate(MODEL_IDS):
        values = [comparison.class_rows[model_id][name]["mean_dice"] for name in CLASS_NAMES]
        axis.bar(positions + (offset - 0.5) * width, values, width=width, label=model_id, color=colors[model_id])
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Mean Dice")
    axis.set_title("Class-wise Dice comparison")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    return _save_figure(figure, figures_dir, "classwise_dice_comparison")


def _plot_balance(model_rows: Sequence[Mapping[str, Any]], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(8.0, 5.8))
    colors = {"S03": "#7c3aed", "S06": "#0891b2"}
    for row in model_rows:
        model_id = str(row["model_id"])
        axis.scatter(float(row["mean_dice"]), float(row["class_dice_gap"]), s=150, color=colors[model_id], label=model_id)
        axis.annotate(model_id, (float(row["mean_dice"]), float(row["class_dice_gap"])), xytext=(7, 5), textcoords="offset points")
    axis.set_xlabel("Mean Dice, higher is better")
    axis.set_ylabel("Class Dice Gap, lower is better")
    axis.set_title("Overall performance versus class balance")
    axis.grid(alpha=0.25)
    axis.legend()
    return _save_figure(figure, figures_dir, "overall_performance_vs_class_balance")


def _plot_threshold_decision(
    model_id: str,
    threshold_rows: Sequence[Mapping[str, Any]],
    selected_threshold: float,
    figures_dir: Path,
) -> list[str]:
    figure, axis = plt.subplots(figsize=(10.0, 5.8))
    colors = {"mean_dice": "#071b35", "class_macro_dice": "#2563eb", "worst_class_dice": "#0f766e", "glioma_dice": "#ea580c"}
    labels = {"mean_dice": "Mean Dice", "class_macro_dice": "Class Macro Dice", "worst_class_dice": "Worst Class Dice", "glioma_dice": "Glioma Dice"}
    x = [float(row["threshold"]) for row in threshold_rows]
    for field in colors:
        axis.plot(x, [float(row[field]) for row in threshold_rows], marker="o", linewidth=1.8, label=labels[field], color=colors[field])
    axis.axvline(BASELINE_THRESHOLD, color="#64748b", linestyle="--", linewidth=1.2, label="Baseline 0.50")
    if selected_threshold != BASELINE_THRESHOLD:
        axis.axvline(selected_threshold, color="#dc2626", linestyle=":", linewidth=1.8, label=f"Selected {selected_threshold:.2f}")
    axis.set_xticks(list(THRESHOLDS))
    axis.set_ylim(0, 1)
    axis.set_xlabel("Foreground probability threshold")
    axis.set_ylabel("Validation metric")
    axis.set_title(f"Final threshold decision evidence for {model_id}")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2)
    return _save_figure(figure, figures_dir, "final_threshold_decision_comparison")


def _plot_strengths_limitations(
    selected_model_id: str,
    model_rationale: Mapping[str, Any],
    threshold_rationale: Mapping[str, Any],
    limitations: Sequence[str],
    figures_dir: Path,
) -> list[str]:
    figure, axis = plt.subplots(figsize=(11.0, 7.0))
    axis.axis("off")
    strengths = list(model_rationale.get("strengths", [])) or ["No strictly better metric was observed within the comparison tolerance."]
    tradeoffs = list(model_rationale.get("tradeoffs_or_limitations", [])) or ["No model-specific trade-off was observed in the supplied metrics."]
    threshold_text = str(threshold_rationale.get("decision", ""))
    lines = [f"Selected model: {selected_model_id}", "", "Strengths supported by Validation evidence:"]
    lines.extend(f"• {item}" for item in strengths)
    lines.extend(["", "Model trade-offs:"])
    lines.extend(f"• {item}" for item in tradeoffs)
    lines.extend(["", "Threshold decision:", f"• {threshold_text}", "", "Known limitations:"])
    lines.extend(f"• {item}" for item in limitations)
    axis.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=10.5, wrap=True, color="#17263d")
    axis.set_title("Final model strengths and limitations", loc="left", pad=12, color="#071b35")
    return _save_figure(figure, figures_dir, "final_model_strengths_and_limitations")


def _safe_png(bundle_root: Path, reference: str) -> Path:
    relative = PurePosixPath(reference)
    if not relative.parts or relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts) or relative.parts[0] != "figures" or relative.suffix.casefold() != ".png":
        raise FinalSelectionError(f"Unsafe final-selection report image reference: {reference}")
    path = bundle_root.joinpath(*relative.parts)
    if path.is_symlink() or not path.is_file():
        raise FinalSelectionError(f"Final-selection report image is missing or unsafe: {path}")
    try:
        path.resolve().relative_to(bundle_root.resolve())
    except ValueError as exception:
        raise FinalSelectionError(f"Final-selection report image escapes bundle root: {path}") from exception
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(path) as opened:
            if opened.format != "PNG" or opened.width * opened.height > MAX_IMAGE_PIXELS:
                raise FinalSelectionError(f"Final-selection report image is not a bounded PNG: {path}")
            opened.verify()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exception:
        raise FinalSelectionError(f"Could not safely decode final-selection report image: {path}") from exception
    return path


def _png_data_uri(bundle_root: Path, reference: str) -> str:
    path = _safe_png(bundle_root, reference)
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _html_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    header_markup = "".join(f"<th>{html.escape(str(header))}</th>" for header in headers)
    body_markup = "".join(
        "<tr>" + "".join(f"<td>{html.escape(_html_value(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{header_markup}</tr></thead><tbody>{body_markup}</tbody></table>"


def render_report(summary: Mapping[str, Any], bundle_root: Path) -> str:
    figure_paths = [str(path) for path in summary.get("figures", [])]
    png_references = [path for path in figure_paths if path.casefold().endswith(".png")]
    if len(png_references) != 5:
        raise FinalSelectionError("Final-selection summary must list exactly five PNG figures.")
    image_uris = {reference: _png_data_uri(bundle_root, reference) for reference in png_references}
    cards = "".join(
        f'<div class="figure-card"><h3>{html.escape(Path(reference).stem.replace("_", " ").title())}</h3><img src="{html.escape(uri, quote=True)}" alt="{html.escape(Path(reference).stem, quote=True)}"></div>'
        for reference, uri in image_uris.items()
    )
    model_rows = summary.get("model_selection_rows", [])
    model_table = _html_table(
        ("Model", "Mean Dice", "Mean IoU", "Macro Dice", "Worst Class", "Glioma", "Class Gap", "Empty Rate", "Precision", "Recall", "Checkpoint bytes", "Inference seconds", "Selected"),
        [
            [row.get("model_id"), row.get("mean_dice"), row.get("mean_iou"), row.get("class_macro_dice"), row.get("worst_class_dice"), row.get("glioma_dice"), row.get("class_dice_gap"), row.get("empty_prediction_rate"), row.get("precision"), row.get("recall"), row.get("checkpoint_size_bytes"), row.get("validation_inference_time_seconds"), row.get("selected_model")]
            for row in model_rows
        ],
    )
    threshold_rows = summary.get("threshold_selection_rows", [])
    threshold_table = _html_table(
        ("Model", "Candidate", "Threshold", "Δ Mean Dice", "Overall CI", "Glioma CI", "Class balance", "Eligible", "Decision"),
        [
            [row.get("model_id"), row.get("candidate_name"), row.get("candidate_threshold"), row.get("delta_mean_dice"), f"[{row.get('overall_ci_lower')}, {row.get('overall_ci_upper')}]", f"[{row.get('glioma_ci_lower')}, {row.get('glioma_ci_upper')}]",
             row.get("classwise_noninferior"), row.get("eligible"), row.get("decision_status")]
            for row in threshold_rows
        ],
    )
    selected_model = html.escape(str(summary.get("selected_model_id", "")))
    selected_threshold = html.escape(str(summary.get("selected_threshold", "")))
    model_rationale = html.escape(json.dumps(summary.get("model_selection_rationale", {}), ensure_ascii=False, indent=2), quote=False)
    threshold_rationale = html.escape(json.dumps(summary.get("threshold_selection_rationale", {}), ensure_ascii=False, indent=2), quote=False)
    integrity = html.escape(json.dumps(summary.get("evaluation_integrity_checks", {}), ensure_ascii=False, indent=2), quote=False)
    limitations = " ".join(str(item) for item in summary.get("known_limitations", []))
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroScope-AI · Phase 11.9 Final Segmentation Selection</title>
<style>
:root {{ --navy:#071b35; --teal:#0f766e; --blue:#2563eb; --violet:#7c3aed; --bg:#f5f8fc; --panel:#fff; --line:#d9e3ed; --muted:#64748b; --amber:#ea580c; }}
* {{ box-sizing:border-box; }} body {{ margin:0; overflow-x:hidden; color:#17263d; background:var(--bg); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }} header {{ padding:34px max(24px,calc((100vw - 1500px)/2)); color:#fff; background:linear-gradient(120deg,#071b35,#123a5e 60%,#0f766e); border-bottom:4px solid #30b4ac; }} h1 {{ margin:0; font-size:31px; }} header p {{ max-width:1150px; color:#dce9f3; }} main {{ max-width:1500px; margin:auto; padding:26px; }} section {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; box-shadow:0 4px 18px rgba(8,35,63,.06); padding:18px; margin:20px 0; min-width:0; max-width:100%; }} h2 {{ color:var(--navy); margin:0 0 9px; }} h3 {{ color:#23405e; margin:8px 0; font-size:16px; }} .notice {{ border-left:5px solid var(--amber); color:#6f4208; }} .metric-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; }} .metric {{ border:1px solid var(--line); border-radius:12px; padding:14px; }} .metric strong {{ display:block; color:var(--navy); font-size:24px; }} .metric span {{ color:var(--muted); font-size:12px; }} .figure-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; align-items:start; min-width:0; max-width:100%; }} .figure-card {{ min-width:0; max-width:100%; overflow:hidden; border:1px solid var(--line); border-radius:12px; padding:10px; background:#fff; }} .figure-card h3 {{ min-width:0; overflow-wrap:anywhere; word-break:break-word; }} .figure-card img {{ display:block; width:100%; max-width:100%; height:auto; object-fit:contain; border-radius:8px; }} table {{ width:100%; border-collapse:collapse; font-size:13px; table-layout:fixed; min-width:0; max-width:100%; }} th,td {{ border:1px solid var(--line); padding:7px 8px; text-align:left; vertical-align:top; overflow-wrap:anywhere; word-break:break-word; }} th {{ background:#eef4f9; color:var(--navy); }} pre {{ max-height:460px; overflow:auto; background:#f8fafc; border:1px solid var(--line); border-radius:10px; padding:13px; font-size:12px; white-space:pre-wrap; overflow-wrap:anywhere; }} code {{ color:#0f766e; }} .pass {{ color:#0f766e; font-weight:700; }} @media (max-width:900px) {{ .figure-grid {{ grid-template-columns:minmax(0,1fr); }} main {{ padding:18px; }} }} @media (max-width:480px) {{ main {{ padding:12px; }} section {{ padding:13px; }} }}
</style></head><body>
<header><h1>NeuroScope-AI · Phase 11.9 Final Segmentation Selection</h1><p>Validation-evidence lock for the formal S03/S06 segmentation model and post-hoc foreground threshold. This bundle does not retrain, rerun GPU inference, open Test images or masks, or calculate Test performance.</p></header>
<main>
<section class="notice"><strong>Selection-bias boundary.</strong> The checkpoints and threshold were selected using the same Validation split. This final lock is therefore operational and provenance-bound, not independent Test evidence or confirmatory statistical evidence.</section>
<section><h2>Final lock</h2><div class="metric-grid"><article class="metric"><strong>{selected_model}</strong><span>Selected model</span></article><article class="metric"><strong>{selected_threshold}</strong><span>Selected threshold</span></article><article class="metric"><strong class="pass">{html.escape(str(summary.get("integrity_checks_pass")))}</strong><span>Integrity checks passed</span></article><article class="metric"><strong>{html.escape(str(summary.get("validation_sample_count")))}</strong><span>Validation rows in evidence</span></article></div><p><code>test_evaluation_performed = false</code>. The final configuration is intended to be consumed by the independent Test evaluation stage.</p></section>
<section><h2>Model selection comparison</h2>{model_table}<h3>Decision rationale</h3><pre>{model_rationale}</pre></section>
<section><h2>Threshold selection comparison</h2>{threshold_table}<h3>Decision rationale</h3><pre>{threshold_rationale}</pre></section>
<section><h2>Figures</h2><div class="figure-grid">{cards}</div><p class="muted">PNG figures are embedded as Base64 data URIs. SVG sidecars remain in <code>figures/</code> for inspection and are not external HTML dependencies.</p></section>
<section><h2>Validation configuration</h2><pre>{html.escape(json.dumps(summary.get("final_model_config", {}), ensure_ascii=False, indent=2), quote=False)}</pre></section>
<section><h2>Integrity checks</h2><pre>{integrity}</pre></section>
<section><h2>Known limitations</h2><p>{html.escape(limitations)}</p></section>
<section><h2>Scope and next step</h2><p>The independent Test stage must load this configuration, revalidate its checkpoint and manifest fingerprints, use the locked preprocessing and threshold, and then set <code>test_evaluation_performed</code> in its own evaluation artifact. Phase 11.9 itself did not perform that evaluation.</p></section>
</main></body></html>'''


# ---------------------------------------------------------------------------
# Bundle construction and publication
# ---------------------------------------------------------------------------


def _fingerprint_inventory(paths: Sequence[Path]) -> dict[str, JsonDict]:
    inventory: dict[str, JsonDict] = {}
    for path in paths:
        resolved = _resolve_existing(path, "Phase 11.9 source artifact", directory=False)
        key = _relative(resolved)
        if key not in inventory:
            inventory[key] = _fingerprint(resolved, f"Phase 11.9 source artifact {key}")
    return dict(sorted(inventory.items()))


def _final_validation_metrics(threshold: ThresholdEvidence, model_id: str, selected_threshold: float) -> JsonDict:
    overall = threshold.threshold_rows[model_id][selected_threshold]
    classes = threshold.class_rows[(model_id, selected_threshold)]
    result = {
        "threshold": selected_threshold,
        "sample_count": overall["sample_count"],
        "mean_dice": overall["mean_dice"],
        "mean_iou": overall["mean_iou"],
        "class_macro_dice": overall["class_macro_dice"],
        "worst_class_dice": overall["worst_class_dice"],
        "class_dice_gap": overall["class_dice_gap"],
        "glioma_dice": overall["glioma_dice"],
        "meningioma_dice": classes["meningioma_tumor"]["mean_dice"],
        "pituitary_dice": classes["pituitary_tumor"]["mean_dice"],
        "precision": overall["mean_precision"],
        "recall": overall["mean_recall"],
        "specificity": overall["mean_specificity"],
        "pixel_accuracy": overall["mean_pixel_accuracy"],
        "empty_prediction_rate": overall["empty_prediction_rate"],
        "classwise": {
            class_name: {
                "sample_count": classes[class_name]["sample_count"],
                "mean_dice": classes[class_name]["mean_dice"],
                "mean_iou": classes[class_name]["mean_iou"],
                "mean_precision": classes[class_name]["mean_precision"],
                "mean_recall": classes[class_name]["mean_recall"],
                "empty_prediction_rate": classes[class_name]["empty_prediction_rate"],
            }
            for class_name in CLASS_NAMES
        },
        "source": "Phase 11.8 threshold_metrics.csv and classwise_threshold_metrics.csv",
    }
    return result


def _known_limitations() -> list[str]:
    return [
        "Model checkpoint and threshold were selected using the same Validation split; the selection has selection-bias risk.",
        "Phase 11.9 did not load Test images or masks, perform Test inference, or calculate Test metrics.",
        "The Phase 11.8 paired bootstrap resamples Validation images rather than patients because patient identifiers are unavailable.",
        "The checkpoint fingerprint identifies the exact best_model.pt artifact but does not prove clinical validity or calibration.",
        "Checkpoint byte size includes the stored training checkpoint payload; parameter count is the architecture-size measure.",
        "S03 and S06 differ in sampling policy and are not a single-factor architectural comparison.",
        "The locked threshold is a Validation operating point and must not be treated as independently calibrated on Test data.",
    ]


def _build_final_model_config(
    selected_model_id: str,
    selected_threshold: float,
    models: Mapping[str, ModelEvidence],
    manifest: ManifestEvidence,
    threshold: ThresholdEvidence,
    model_rationale: Mapping[str, Any],
    threshold_rationale: Mapping[str, Any],
    source_inventory: Mapping[str, Any],
) -> JsonDict:
    selected = models[selected_model_id]
    return {
        "schema_version": "1.0",
        "phase": PHASE,
        "report_version": REPORT_VERSION,
        "created_at_utc": utc_now(),
        "selected_model_id": selected_model_id,
        "model_architecture": selected.model_name,
        "checkpoint_path": _relative(selected.checkpoint_path),
        "checkpoint_fingerprint": dict(selected.checkpoint_fingerprint),
        "manifest_fingerprint": dict(manifest.fingerprints),
        "selected_threshold": selected_threshold,
        "input_resolution": list(selected.input_resolution),
        "metric_output_resolution": COMMON_RESOLUTION,
        "preprocessing_config": dict(selected.preprocessing_config),
        "validation_metrics": _final_validation_metrics(threshold, selected_model_id, selected_threshold),
        "validation_metrics_at_threshold_0_50": _final_validation_metrics(threshold, selected_model_id, BASELINE_THRESHOLD),
        "model_selection_rationale": dict(model_rationale),
        "threshold_selection_rationale": dict(threshold_rationale),
        "known_limitations": _known_limitations(),
        "test_evaluation_performed": False,
        "selection_bias_present": True,
        "source_artifact_fingerprints": dict(source_inventory),
        "model_parameter_counts": dict(selected.parameter_counts),
        "model_size": {
            "checkpoint_size_bytes": selected.checkpoint_fingerprint["size_bytes"],
            "checkpoint_size_source": "best_model.pt fingerprint; includes stored checkpoint state",
            "parameter_counts": dict(selected.parameter_counts),
        },
        "validation_inference_time_seconds": selected.comparison_row["validation_inference_time_seconds"],
        "sampling_policy": _mapping(selected.config.get("training"), f"{selected_model_id}.training").get("sampling", {}).get("policy"),
        "loss_name": _mapping(_mapping(selected.config.get("training"), f"{selected_model_id}.training").get("loss"), f"{selected_model_id}.loss").get("name"),
    }


def _build_integrity_checks(
    *,
    output_absent: bool,
    manifest: ManifestEvidence,
    comparison: ComparisonEvidence,
    threshold: ThresholdEvidence,
    models: Mapping[str, ModelEvidence],
    baseline_equivalence: Mapping[str, Any],
    source_before: Mapping[str, Any],
    source_after: Mapping[str, Any],
) -> JsonDict:
    model_checks = {
        model_id: {
            "training_directory": _relative(model.directory),
            "training_config": _fingerprint(model.directory / "training_config.json", f"{model_id} training_config.json"),
            "training_summary": _fingerprint(model.directory / "training_summary.json", f"{model_id} training_summary.json"),
            "checkpoint": dict(model.checkpoint_fingerprint),
            "manifest_fingerprints_match_current": _same_json(model.manifest_fingerprints, manifest.fingerprints),
            "train_validation_only_metadata": model.summary.get("test_evaluation", {}).get("performed") is False,
            "pretrained_resnet34_256": model.model_name == "resnet34_unet" and model.input_resolution == (COMMON_RESOLUTION, COMMON_RESOLUTION),
            "parameter_count_total": model.parameter_counts.get("total"),
        }
        for model_id, model in models.items()
    }
    source_unchanged = dict(source_before) == dict(source_after)
    checks: JsonDict = {
        "output_directory_absent_before_run": output_absent,
        "scope": {
            "validation_only": True,
            "test_images_masks_loaded": False,
            "test_inference_performed": False,
            "test_metrics_calculated": False,
            "model_retraining_performed": False,
            "checkpoints_loaded_into_model": False,
            "gpu_inference_performed": False,
            "raw_images_or_masks_opened": False,
            "manifest_paths_resolved": False,
            "existing_artifacts_modified": False,
            "existing_artifacts_overwritten": False,
        },
        "manifest": {
            "directory": _relative(manifest.directory),
            "fingerprints": dict(manifest.fingerprints),
            "validation_sample_count": len(manifest.validation_ids),
            "expected_validation_sample_count": EXPECTED_VALIDATION_COUNT,
            "validation_ids_unique": len(set(manifest.validation_ids)) == len(manifest.validation_ids),
            "validation_ids_sha256": manifest.validation_ids_sha256,
            "class_counts": dict(manifest.validation_class_counts),
            "test_manifest_rows_read_as_text_only": True,
        },
        "phase117": {
            "directory": _relative(comparison.directory),
            "summary_integrity_checks_pass": comparison.summary.get("integrity_checks_pass") is True,
            "evaluation_integrity_overall_pass": comparison.integrity.get("overall_pass") is True,
            "csv_metric_naming_adapter_used": True,
        },
        "phase118": {
            "directory": _relative(threshold.directory),
            "summary_integrity_checks_pass": threshold.summary.get("integrity_checks_pass") is True,
            "evaluation_integrity_overall_pass": threshold.integrity.get("overall_pass") is True,
            "threshold_count_per_model": {model_id: len(threshold.threshold_rows[model_id]) for model_id in MODEL_IDS},
            "threshold_grid": list(THRESHOLDS),
            "baseline_threshold": BASELINE_THRESHOLD,
            "candidate_bootstrap_rows_validated": True,
        },
        "models": model_checks,
        "baseline_equivalence": dict(baseline_equivalence),
        "source_inventory": {
            "before_publish": dict(source_before),
            "after_validation": dict(source_after),
            "unchanged": source_unchanged,
        },
        "warnings": [
            "Final model and threshold selection use the same Validation split as checkpoint selection; independent Test evidence is intentionally absent.",
            "The candidate bootstrap is a paired Validation-image bootstrap and is not patient-level evidence.",
        ],
    }
    checks["overall_pass"] = bool(
        output_absent
        and len(manifest.validation_ids) == EXPECTED_VALIDATION_COUNT
        and len(set(manifest.validation_ids)) == EXPECTED_VALIDATION_COUNT
        and all(bool(item["manifest_fingerprints_match_current"]) and bool(item["train_validation_only_metadata"]) and bool(item["pretrained_resnet34_256"]) for item in model_checks.values())
        and all(bool(item.get("matches")) for item in baseline_equivalence.values())
        and source_unchanged
        and checks["phase117"]["summary_integrity_checks_pass"]
        and checks["phase117"]["evaluation_integrity_overall_pass"]
        and checks["phase118"]["summary_integrity_checks_pass"]
        and checks["phase118"]["evaluation_integrity_overall_pass"]
        and checks["scope"]["test_images_masks_loaded"] is False
        and checks["scope"]["test_inference_performed"] is False
        and checks["scope"]["test_metrics_calculated"] is False
    )
    return checks


MODEL_OUTPUT_FIELDS = (
    "model_id",
    "model_architecture",
    "input_resolution",
    "metric_output_resolution",
    "selected_model",
    "checkpoint_path",
    "checkpoint_size_bytes",
    "parameter_count_total",
    "parameter_count_trainable",
    "validation_inference_time_seconds",
    "peak_gpu_memory_mb",
    "sampling_policy",
    *ANALYSIS_METRICS,
)
THRESHOLD_OUTPUT_FIELDS = (
    "model_id",
    "candidate_name",
    "baseline_threshold",
    "candidate_threshold",
    *tuple(item for metric in THRESHOLD_METRICS for item in (f"baseline_{metric}", f"candidate_{metric}", f"delta_{metric}")),
    "material_mean_dice_improvement",
    "overall_bootstrap_supported",
    "glioma_bootstrap_supported",
    "classwise_noninferior",
    "eligible",
    "overall_bootstrap_delta_mean",
    "overall_ci_lower",
    "overall_ci_upper",
    "glioma_ci_lower",
    "glioma_ci_upper",
    "decision_reason",
    "decision_status",
    "final_selected_threshold",
)


def _publish_bundle(staging: Path, output: Path) -> None:
    if output.exists():
        raise FinalSelectionError(f"Final selection output appeared during execution; refusing to overwrite: {output}")
    staging.replace(output)


def run_selection(args: argparse.Namespace) -> Path:
    output = _resolve_output(args.output_dir, existing=False)
    if args.minimum_mean_dice_improvement < 0:
        raise FinalSelectionError("--minimum-mean-dice-improvement must be nonnegative.")
    manifest, manifest_sources = load_manifest_evidence(args.manifest_dir)
    comparison, comparison_sources = load_comparison_evidence(args.comparison_dir)
    threshold, threshold_sources = load_threshold_evidence(args.threshold_dir)
    baseline_equivalence = _validate_baseline_equivalence(comparison, threshold)
    training_dir = _resolve_existing(args.training_dir, "segmentation training artifact directory", directory=True, root=SEGMENTATION_DIR)
    directories = {
        model_id: _resolve_training_directory(getattr(args, f"{model_id.lower()}_dir"), model_id, training_dir)
        for model_id in MODEL_IDS
    }
    models: dict[str, ModelEvidence] = {}
    for model_id in MODEL_IDS:
        models[model_id] = load_model_evidence(model_id, directories[model_id], manifest, comparison.models[model_id], threshold.integrity)
        for class_label, expected_count in manifest.validation_class_counts.items():
            observed_count = comparison.class_rows[model_id][class_label]["sample_count"]
            if observed_count != expected_count:
                raise FinalSelectionError(f"Phase 11.7 {model_id}/{class_label} sample count differs from final manifest.")
        for class_label in CLASS_NAMES:
            if threshold.class_rows[(model_id, BASELINE_THRESHOLD)][class_label]["sample_count"] != manifest.validation_class_counts[class_label]:
                raise FinalSelectionError(f"Phase 11.8 {model_id}/{class_label} baseline sample count differs from final manifest.")
        if threshold.threshold_rows[model_id][BASELINE_THRESHOLD]["sample_count"] != EXPECTED_VALIDATION_COUNT:
            raise FinalSelectionError(f"Phase 11.8 {model_id} baseline sample count is not {EXPECTED_VALIDATION_COUNT}.")
    model_rows = _model_csv_rows(models, selected_model_id="")
    selection_models = {model_id: dict(comparison.models[model_id]) for model_id in MODEL_IDS}
    for model_id in MODEL_IDS:
        selection_models[model_id]["checkpoint_size_bytes"] = models[model_id].checkpoint_fingerprint["size_bytes"]
        selection_models[model_id]["parameter_count_total"] = models[model_id].parameter_counts.get("total")
    selected_model_id, model_rationale = _model_selection(selection_models)
    model_rationale["efficiency_evidence"]["S03"]["checkpoint_size_bytes"] = models["S03"].checkpoint_fingerprint["size_bytes"]
    model_rationale["efficiency_evidence"]["S06"]["checkpoint_size_bytes"] = models["S06"].checkpoint_fingerprint["size_bytes"]
    model_rows = _model_csv_rows(models, selected_model_id=selected_model_id)
    selected_threshold, selected_threshold_rationale, selected_candidate_rows = _threshold_selection(
        selected_model_id, threshold, args.minimum_mean_dice_improvement
    )
    all_candidate_rows: dict[str, list[JsonDict]] = {selected_model_id: selected_candidate_rows}
    nonselected_model_id = "S03" if selected_model_id == "S06" else "S06"
    _, nonselected_rationale, nonselected_candidate_rows = _threshold_selection(
        nonselected_model_id, threshold, args.minimum_mean_dice_improvement
    )
    for row in nonselected_candidate_rows:
        row["decision_status"] = "not_selected_model"
    all_candidate_rows[nonselected_model_id] = nonselected_candidate_rows
    selected_threshold_rationale["nonselected_model_threshold_analysis"] = nonselected_rationale
    threshold_output_rows = _threshold_csv_rows(all_candidate_rows, selected_model_id, selected_threshold)
    source_files = tuple(
        dict.fromkeys(
            (
                *manifest_sources,
                *comparison_sources,
                *threshold_sources,
                *(model.directory / name for model in models.values() for name in ("training_config.json", "training_summary.json", "best_model.pt")),
            )
        )
    )
    source_before = _fingerprint_inventory(source_files)
    output.parent.mkdir(parents=True, exist_ok=True)
    figures_temp = Path(tempfile.mkdtemp(prefix=".final_selection_figures_"))
    staging: Path | None = None
    try:
        figure_paths: list[str] = []
        figure_paths.extend(_plot_model_comparison(model_rows, figures_temp))
        figure_paths.extend(_plot_classwise(model_rows, comparison, figures_temp))
        figure_paths.extend(_plot_balance(model_rows, figures_temp))
        figure_paths.extend(_plot_threshold_decision(selected_model_id, [threshold.threshold_rows[selected_model_id][value] for value in THRESHOLDS], selected_threshold, figures_temp))
        figure_paths.extend(_plot_strengths_limitations(selected_model_id, model_rationale, selected_threshold_rationale, _known_limitations(), figures_temp))
        source_after = _fingerprint_inventory(source_files)
        if source_before != source_after:
            raise FinalSelectionError("A source artifact changed during Phase 11.9; publication was stopped.")
        integrity = _build_integrity_checks(
            output_absent=not output.exists(),
            manifest=manifest,
            comparison=comparison,
            threshold=threshold,
            models=models,
            baseline_equivalence=baseline_equivalence,
            source_before=source_before,
            source_after=source_after,
        )
        if not integrity["overall_pass"]:
            raise FinalSelectionError("Phase 11.9 integrity checks did not pass; no final bundle was published.", details=integrity)
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".final_selection_v1_", dir=output.parent))
        shutil.copytree(figures_temp, staging / "figures")
        final_config = _build_final_model_config(
            selected_model_id,
            selected_threshold,
            models,
            manifest,
            threshold,
            model_rationale,
            selected_threshold_rationale,
            source_before,
        )
        model_rows = _model_csv_rows(models, selected_model_id=selected_model_id)
        threshold_rows_for_summary = threshold_output_rows
        summary: JsonDict = {
            "schema_version": "1.0",
            "phase": PHASE,
            "report_version": REPORT_VERSION,
            "status": "completed_validation_only_final_selection",
            "generated_at_utc": utc_now(),
            "selected_model_id": selected_model_id,
            "selected_threshold": selected_threshold,
            "final_model_selected": True,
            "final_threshold_selected": True,
            "test_evaluation_performed": False,
            "validation_sample_count": len(manifest.validation_ids),
            "validation_ids_sha256": manifest.validation_ids_sha256,
            "validation_class_counts": dict(manifest.validation_class_counts),
            "final_model_config": final_config,
            "model_selection_rationale": model_rationale,
            "threshold_selection_rationale": selected_threshold_rationale,
            "model_selection_rows": model_rows,
            "threshold_selection_rows": threshold_rows_for_summary,
            "selected_model_threshold_grid": [dict(threshold.threshold_rows[selected_model_id][value]) | {"is_selected_threshold": value == selected_threshold, "is_baseline_threshold": value == BASELINE_THRESHOLD} for value in THRESHOLDS],
            "manifest": {"directory": _relative(manifest.directory), "fingerprints": dict(manifest.fingerprints), "split_counts": dict(manifest.split_counts), "validation_ids_sha256": manifest.validation_ids_sha256},
            "input_artifacts": {"phase117_comparison": _relative(comparison.directory), "phase118_threshold_optimization": _relative(threshold.directory), "training_directories": {model_id: _relative(models[model_id].directory) for model_id in MODEL_IDS}},
            "evaluation_integrity_checks": integrity,
            "integrity_checks_pass": bool(integrity["overall_pass"]),
            "figures": list(figure_paths),
            "known_limitations": _known_limitations(),
            "artifacts": [
                "final_model_config.json",
                "final_selection_summary.json",
                "model_selection_comparison.csv",
                "threshold_selection_comparison.csv",
                "evaluation_integrity_checks.json",
                "final_selection_report.html",
                "figures/",
            ],
        }
        _write_json(staging / "final_model_config.json", final_config)
        _write_json(staging / "final_selection_summary.json", summary)
        _write_csv(staging / "model_selection_comparison.csv", MODEL_OUTPUT_FIELDS, model_rows)
        _write_csv(staging / "threshold_selection_comparison.csv", THRESHOLD_OUTPUT_FIELDS, threshold_rows_for_summary)
        _write_json(staging / "evaluation_integrity_checks.json", integrity)
        _write_text(staging / "final_selection_report.html", render_report(summary, staging))
        expected = {
            "final_model_config.json",
            "final_selection_summary.json",
            "model_selection_comparison.csv",
            "threshold_selection_comparison.csv",
            "evaluation_integrity_checks.json",
            "final_selection_report.html",
            "figures",
        }
        actual = {item.name for item in staging.iterdir()}
        if actual != expected:
            raise FinalSelectionError(f"Unexpected Phase 11.9 output set: expected={sorted(expected)}, found={sorted(actual)}")
        _publish_bundle(staging, output)
        staging = None
        return output
    finally:
        shutil.rmtree(figures_temp, ignore_errors=True)
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def _resolve_existing_output(value: Path) -> Path:
    return _resolve_output(value, existing=True)


def regenerate_report(output_dir: Path) -> Path:
    """Regenerate only the final HTML from a completed Phase 11.9 bundle."""
    output = _resolve_existing_output(output_dir)
    summary = _read_json(output / "final_selection_summary.json", "existing final_selection_summary.json")
    config = _read_json(output / "final_model_config.json", "existing final_model_config.json")
    integrity = _read_json(output / "evaluation_integrity_checks.json", "existing final-selection integrity checks")
    if summary.get("report_version") != REPORT_VERSION or config.get("report_version") != REPORT_VERSION:
        raise FinalSelectionError("Existing output is not a Phase 11.9 final selection bundle.")
    if summary.get("status") != "completed_validation_only_final_selection" or integrity.get("overall_pass") is not True or summary.get("test_evaluation_performed") is not False:
        raise FinalSelectionError("Existing Phase 11.9 output is not a completed, passing, Test-free bundle.")
    for reference in summary.get("figures", []):
        relative = PurePosixPath(str(reference))
        if relative.suffix.casefold() == ".svg":
            if not relative.parts or relative.parts[0] != "figures" or any(part in {"", ".", ".."} for part in relative.parts):
                raise FinalSelectionError(f"Unsafe SVG report reference: {reference}")
            path = output.joinpath(*relative.parts)
            if path.is_symlink() or not path.is_file():
                raise FinalSelectionError(f"Missing SVG report sidecar: {path}")
    report_path = output / "final_selection_report.html"
    _write_text(report_path, render_report(summary, output))
    return report_path


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lock the final Phase 11.9 segmentation model and threshold from existing Validation artifacts only.")
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON_DIR, help="Completed Phase 11.7 experiment_comparison_v3 bundle.")
    parser.add_argument("--threshold-dir", "--threshold-optimization-dir", dest="threshold_dir", type=Path, default=DEFAULT_THRESHOLD_DIR, help="Completed Phase 11.8 threshold_optimization_v1 bundle.")
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR, help="Approved final_manifest_v1 directory.")
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR, help="Formal S03/S06 training artifact parent.")
    parser.add_argument("--s03-dir", type=Path, default=None, help="Optional explicit formal S03 directory.")
    parser.add_argument("--s06-dir", type=Path, default=None, help="Optional explicit formal S06 custom-run directory.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="New final_selection output directory.")
    parser.add_argument("--minimum-mean-dice-improvement", type=float, default=DEFAULT_MIN_MEAN_DICE_IMPROVEMENT, help="Material threshold improvement gate; default is one Dice percentage point.")
    parser.add_argument("--report-only", action="store_true", help="Regenerate only final_selection_report.html from an existing Phase 11.9 bundle; never read source checkpoints or manifests.")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args(argv)
    if args.minimum_mean_dice_improvement < 0:
        parser.error("--minimum-mean-dice-improvement must be nonnegative.")
    return args


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        if args.report_only:
            report = regenerate_report(args.output_dir)
            LOGGER.info("Phase 11.9 final-selection HTML report regenerated without source evaluation: %s", report)
            return 0
        output = run_selection(args)
    except (FinalSelectionError, OSError, ValueError, RuntimeError, csv.Error, json.JSONDecodeError) as exception:
        if isinstance(exception, FinalSelectionError) and exception.details:
            LOGGER.error("Phase 11.9 details: %s", json.dumps(_json_safe(exception.details), ensure_ascii=False, indent=2))
        LOGGER.error("Phase 11.9 final selection did not complete: %s", exception)
        return 2
    LOGGER.info("Phase 11.9 final segmentation selection created: %s", output)
    LOGGER.info("No retraining, GPU inference, Test asset access, or Test metric calculation was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
