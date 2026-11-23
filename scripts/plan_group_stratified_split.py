#!/usr/bin/env python3
"""Create a non-materialized, leakage-safe Classification split plan in SageMaker.

The script reads the validated quality, exact-duplicate, near-duplicate, and
leakage reports. It then rebuilds a read-only local image inventory in
``data/raw/classification`` so singleton paths are never invented. It writes
manifests and figures only; it never moves, copies, deletes, renames, relabels,
or otherwise changes an MRI source image or its original folder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import random
import stat
import struct
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SAGEMAKER_PROJECT_ROOT = Path("/home/sagemaker-user/NeuroScope-AI")
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "classification"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
QUALITY_REPORT_PATH = REPORTS_DIR / "classification_quality_report.json"
EXACT_DUPLICATES_PATH = REPORTS_DIR / "exact_duplicates.csv"
NEAR_DUPLICATES_PATH = REPORTS_DIR / "near_duplicates.csv"
LEAKAGE_REPORT_PATH = REPORTS_DIR / "leakage_analysis_report.json"
SOURCE_MANIFEST_PATH = REPORTS_DIR / "classification_source_manifest.csv"
SPLIT_MANIFEST_PATH = REPORTS_DIR / "classification_group_split_plan.csv"
PLAN_REPORT_PATH = REPORTS_DIR / "group_split_plan_report.json"
CROSS_CLASS_REVIEW_PATH = REPORTS_DIR / "near_duplicate_cross_class_review.csv"
CROSS_PROVENANCE_REVIEW_PATH = REPORTS_DIR / "near_duplicate_cross_provenance_review.csv"
PLANNED_CROSS_SPLIT_REVIEW_PATH = REPORTS_DIR / "near_duplicate_planned_cross_split_review.csv"
SPLITS = ("Train", "Validation", "Test")
SPLIT_RATIOS = {"Train": 0.70, "Validation": 0.15, "Test": 0.15}
SPLIT_TIE_ORDER = {"Train": 0, "Validation": 1, "Test": 2}
DEFAULT_SEED = 20261123
DEFAULT_MAX_GALLERY_PAIRS = 12
PIXEL_HASH_VERSION = "decoded-pixels-sha256-v1"
SAGEMAKER_ENVIRONMENT_MARKERS = (
    "SAGEMAKER_APP_TYPE",
    "SAGEMAKER_INTERNAL_IMAGE_URI",
    "SAGEMAKER_SPACE_NAME",
    "SAGEMAKER_DOMAIN_ID",
    "SAGEMAKER_REGION",
    "SM_CURRENT_HOST",
)
REQUIRED_EXACT_COLUMNS = {
    "group_id",
    "pixel_sha256",
    "group_size",
    "path",
    "split",
    "class_name",
    "width",
    "height",
    "mode",
    "file_size_bytes",
    "cross_class",
    "train_test_leakage",
    "review_status",
}
REQUIRED_NEAR_COLUMNS = {
    "candidate_id",
    "path_a",
    "split_a",
    "class_a",
    "pixel_sha256_a",
    "path_b",
    "split_b",
    "class_b",
    "pixel_sha256_b",
    "hamming_distance",
    "similarity",
    "cross_class",
    "train_test_candidate",
    "review_status",
}
ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg"}
LOGGER = logging.getLogger("neuroscope.group_split_plan")

JsonDict = dict[str, Any]


class PlanInputError(ValueError):
    """Raised when a plan cannot be safely produced from the supplied evidence."""


@dataclass(frozen=True)
class SourceImage:
    """One read-only source image record rebuilt in SageMaker."""

    relative_path: str
    class_name: str
    provenance_split: str
    pixel_sha256: str


@dataclass(frozen=True)
class CanonicalGroup:
    """One indivisible exact-SHA group used as a split unit."""

    group_id: str
    pixel_sha256: str
    class_name: str
    member_paths: tuple[str, ...]
    canonical_path: str
    is_exact_duplicate_group: bool

    @property
    def member_count(self) -> int:
        return len(self.member_paths)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse local CLI settings without opening source images or reports."""
    parser = argparse.ArgumentParser(
        description=(
            "Create a SageMaker-only, non-materialized 70/15/15 group-stratified "
            "Classification split plan from validated analysis artifacts."
        )
    )
    parser.add_argument("--quality-report", type=Path, default=QUALITY_REPORT_PATH)
    parser.add_argument("--exact-duplicates", type=Path, default=EXACT_DUPLICATES_PATH)
    parser.add_argument("--near-duplicates", type=Path, default=NEAR_DUPLICATES_PATH)
    parser.add_argument("--leakage-report", type=Path, default=LEAKAGE_REPORT_PATH)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-gallery-pairs", type=int, default=DEFAULT_MAX_GALLERY_PAIRS)
    parser.add_argument(
        "--overwrite-plan-output",
        action="store_true",
        help="Allow replacement of prior plan outputs only; input reports are never overwritten.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Use terminal-only logging and never create a log file beside data."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def is_within(root: Path, candidate: Path) -> bool:
    """Check path containment after resolving existing components."""
    root = root.resolve()
    candidate = candidate.resolve()
    return candidate == root or root in candidate.parents


def project_relative(path: Path) -> str:
    """Render paths in reports without hard-coding the SageMaker home directory."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def ensure_sagemaker_runtime() -> None:
    """Fail before opening data unless this is the expected SageMaker project clone."""
    if PROJECT_ROOT.resolve() != EXPECTED_SAGEMAKER_PROJECT_ROOT.resolve():
        raise RuntimeError(
            "This split planner may only run from "
            f"{EXPECTED_SAGEMAKER_PROJECT_ROOT}; detected {PROJECT_ROOT.resolve()}."
        )
    has_marker = any(os.environ.get(name) for name in SAGEMAKER_ENVIRONMENT_MARKERS)
    if not has_marker and not Path("/opt/ml").exists():
        raise RuntimeError("SageMaker runtime markers were not found.")


def resolve_project_path(path: Path, *, must_exist: bool, directory: bool = False) -> Path:
    """Resolve a local path inside the project and enforce its expected kind."""
    candidate = path.expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if not is_within(PROJECT_ROOT, resolved):
        raise PlanInputError(f"Path is outside the project: {path}")
    if must_exist:
        is_expected_type = resolved.is_dir() if directory else resolved.is_file()
        if not is_expected_type:
            noun = "directory" if directory else "file"
            raise PlanInputError(f"Required {noun} does not exist: {resolved}")
    return resolved


def output_paths() -> tuple[Path, ...]:
    """Return all new plan artifacts; none overlaps an input report."""
    return (
        SOURCE_MANIFEST_PATH,
        SPLIT_MANIFEST_PATH,
        PLAN_REPORT_PATH,
        CROSS_CLASS_REVIEW_PATH,
        CROSS_PROVENANCE_REVIEW_PATH,
        PLANNED_CROSS_SPLIT_REVIEW_PATH,
        FIGURES_DIR / "split_plan_class_distribution.png",
        FIGURES_DIR / "split_plan_duplicate_reduction.png",
        FIGURES_DIR / "split_plan_group_size_distribution.png",
        FIGURES_DIR / "split_plan_near_review_summary.png",
    )


def validate_arguments(args: argparse.Namespace) -> JsonDict:
    """Validate all local paths and output safety before data inventory begins."""
    if args.max_gallery_pairs < 1:
        raise PlanInputError("--max-gallery-pairs must be at least 1.")
    inputs = {
        "quality": resolve_project_path(args.quality_report, must_exist=True),
        "exact": resolve_project_path(args.exact_duplicates, must_exist=True),
        "near": resolve_project_path(args.near_duplicates, must_exist=True),
        "leakage": resolve_project_path(args.leakage_report, must_exist=True),
        "data_root": resolve_project_path(args.data_root, must_exist=True, directory=True),
    }
    outputs = [resolve_project_path(path, must_exist=False) for path in output_paths()]
    if any(not is_within(REPORTS_DIR, path) for path in outputs):
        raise PlanInputError("Plan artifacts must be written only below reports/.")
    if not args.overwrite_plan_output:
        existing = [path for path in outputs if path.exists()]
        if existing:
            names = ", ".join(project_relative(path) for path in existing)
            raise PlanInputError(
                "Existing plan outputs would be overwritten. Review or remove them, "
                f"or use --overwrite-plan-output: {names}"
            )
    return {**inputs, "outputs": outputs}


def sha256_file(path: Path) -> str:
    """Hash a report artifact incrementally for provenance validation."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_bool(value: str, field: str, row_number: int) -> bool:
    """Parse explicit CSV boolean values without accepting ambiguous strings."""
    normalized = (value or "").strip().casefold()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise PlanInputError(f"Row {row_number}: {field} must be true or false.")


def parse_nonnegative_int(value: str, field: str, row_number: int) -> int:
    """Parse a non-negative integer field from a CSV row."""
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exception:
        raise PlanInputError(f"Row {row_number}: {field} must be an integer.") from exception
    if parsed < 0:
        raise PlanInputError(f"Row {row_number}: {field} must not be negative.")
    return parsed


def parse_nonnegative_float(value: str, field: str, row_number: int) -> float:
    """Parse a bounded near-candidate similarity field."""
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exception:
        raise PlanInputError(f"Row {row_number}: {field} must be numeric.") from exception
    if not 0.0 <= parsed <= 1.0:
        raise PlanInputError(f"Row {row_number}: {field} must be between 0 and 1.")
    return parsed


def safe_relative_path(value: str, field: str, row_number: int) -> str:
    """Reject CSV paths that could escape the Classification source root."""
    path = PurePosixPath((value or "").strip())
    if not path.parts or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise PlanInputError(f"Row {row_number}: {field} must be a safe relative path.")
    return path.as_posix()


def read_json_object(path: Path, label: str) -> JsonDict:
    """Read a report JSON object without mutating it."""
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict):
        raise PlanInputError(f"{label} must contain a JSON object.")
    return payload


def read_csv_rows(path: Path, required_columns: set[str], label: str) -> list[dict[str, str]]:
    """Read CSV rows after checking all columns used by this planner."""
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = sorted(required_columns - set(reader.fieldnames or []))
        if missing:
            raise PlanInputError(f"{label} is missing required columns: {', '.join(missing)}")
        return list(reader)


def require_mapping(value: Any, field: str) -> dict[str, Any]:
    """Validate a required object in an existing report schema."""
    if not isinstance(value, dict):
        raise PlanInputError(f"{field} must be a JSON object.")
    return value


def require_json_int(value: Any, field: str) -> int:
    """Validate a non-negative report count."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PlanInputError(f"{field} must be a non-negative integer.")
    return value


def quality_info(payload: JsonDict) -> JsonDict:
    """Extract and validate report fields that define the source inventory contract."""
    if payload.get("schema_version") != "1.0":
        raise PlanInputError("Unsupported classification quality-report schema_version.")
    inventory = require_mapping(payload.get("inventory"), "inventory")
    inputs = require_mapping(payload.get("inputs"), "inputs")
    distribution = require_mapping(payload.get("class_distribution"), "class_distribution")
    splits = require_mapping(distribution.get("splits"), "class_distribution.splits")
    counts: dict[str, int] = {}
    class_totals: dict[str, int] = {}
    for split_name in ("Training", "Testing"):
        split = require_mapping(splits.get(split_name), f"class_distribution.splits.{split_name}")
        split_total = require_json_int(split.get("total_images"), f"{split_name}.total_images")
        classes = split.get("classes")
        if not isinstance(classes, list):
            raise PlanInputError(f"{split_name}.classes must be a list.")
        class_sum = 0
        for entry in classes:
            entry = require_mapping(entry, f"{split_name}.classes item")
            class_name = entry.get("class_name")
            image_count = require_json_int(entry.get("image_count"), f"{split_name}.image_count")
            if not isinstance(class_name, str) or not class_name:
                raise PlanInputError(f"{split_name}.class_name must be non-empty.")
            key = f"{split_name}:{class_name}"
            if key in counts:
                raise PlanInputError(f"Duplicate class entry in quality report: {key}")
            counts[key] = image_count
            class_totals[class_name] = class_totals.get(class_name, 0) + image_count
            class_sum += image_count
        if class_sum != split_total:
            raise PlanInputError(f"{split_name} class counts do not equal total_images.")
    total_images = require_json_int(inventory.get("jpeg_candidates"), "inventory.jpeg_candidates")
    if sum(counts.values()) != total_images:
        raise PlanInputError("Training and Testing totals do not equal inventory.jpeg_candidates.")
    maximum_pixels = require_json_int(inputs.get("maximum_decoded_pixels"), "inputs.maximum_decoded_pixels")
    exact = require_mapping(payload.get("exact_duplicates"), "exact_duplicates")
    near = require_mapping(payload.get("near_duplicates"), "near_duplicates")
    if not isinstance(near.get("candidate_search_complete"), bool):
        raise PlanInputError("near_duplicates.candidate_search_complete must be boolean.")
    return {
        "total_images": total_images,
        "class_totals": class_totals,
        "maximum_decoded_pixels": maximum_pixels,
        "exact": exact,
        "near": near,
    }


def validate_leakage_provenance(
    leakage: JsonDict,
    quality_path: Path,
    exact_path: Path,
    near_path: Path,
) -> None:
    """Ensure the three current source artifacts match the leakage report's recorded hashes."""
    if leakage.get("schema_version") != "1.0":
        raise PlanInputError("Unsupported leakage-report schema_version.")
    validation = require_mapping(leakage.get("validation"), "leakage.validation")
    if validation.get("status") != "passed":
        raise PlanInputError("Leakage report validation.status is not passed.")
    metadata = require_mapping(leakage.get("input_artifact_metadata"), "leakage.input_artifact_metadata")
    expected = {
        "quality_report": quality_path,
        "exact_duplicates_csv": exact_path,
        "near_duplicates_csv": near_path,
    }
    for key, path in expected.items():
        entry = require_mapping(metadata.get(key), f"input_artifact_metadata.{key}")
        digest = entry.get("sha256")
        size = entry.get("size_bytes")
        if not isinstance(digest, str) or len(digest) != 64:
            raise PlanInputError(f"Missing valid SHA-256 for {key} in leakage report.")
        if size != path.stat().st_size or digest != sha256_file(path):
            raise PlanInputError(
                f"{key} no longer matches the artifact hash recorded in leakage_analysis_report.json."
            )


def parse_exact_groups(rows: Iterable[dict[str, str]]) -> dict[str, JsonDict]:
    """Validate exact CSV membership and return one group per decoded-pixel SHA-256."""
    by_group_id: dict[str, JsonDict] = {}
    seen_paths: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        group_id = (row.get("group_id") or "").strip()
        pixel_sha256 = (row.get("pixel_sha256") or "").strip().lower()
        if not group_id or len(pixel_sha256) != 64 or any(char not in "0123456789abcdef" for char in pixel_sha256):
            raise PlanInputError(f"Row {row_number}: invalid exact duplicate group identifier.")
        path = safe_relative_path(row.get("path") or "", "path", row_number)
        if path in seen_paths:
            raise PlanInputError(f"Row {row_number}: duplicate source path in exact CSV.")
        seen_paths.add(path)
        group_size = parse_nonnegative_int(row.get("group_size") or "", "group_size", row_number)
        if group_size < 2:
            raise PlanInputError(f"Row {row_number}: exact duplicate group_size must be at least two.")
        class_name = (row.get("class_name") or "").strip()
        split = (row.get("split") or "").strip()
        if not class_name or split not in {"Training", "Testing"}:
            raise PlanInputError(f"Row {row_number}: invalid exact class or provenance split.")
        declared_cross_class = parse_bool(
            row.get("cross_class") or "", "cross_class", row_number
        )
        declared_leakage = parse_bool(
            row.get("train_test_leakage") or "", "train_test_leakage", row_number
        )
        group = by_group_id.setdefault(
            group_id,
            {
                "group_id": group_id,
                "pixel_sha256": pixel_sha256,
                "declared_size": group_size,
                "members": [],
                "declared_cross_class": declared_cross_class,
                "declared_leakage": declared_leakage,
            },
        )
        if (
            group["pixel_sha256"] != pixel_sha256
            or group["declared_size"] != group_size
            or group["declared_cross_class"] != declared_cross_class
            or group["declared_leakage"] != declared_leakage
        ):
            raise PlanInputError(f"Row {row_number}: inconsistent exact group metadata for {group_id}.")
        group["members"].append({"path": path, "class_name": class_name, "split": split})

    by_hash: dict[str, JsonDict] = {}
    for group in by_group_id.values():
        members = sorted(group["members"], key=lambda member: member["path"])
        if len(members) != group["declared_size"]:
            raise PlanInputError(f"Exact group {group['group_id']} has an inconsistent row count.")
        classes = {member["class_name"] for member in members}
        splits = {member["split"] for member in members}
        if len(classes) != 1:
            raise PlanInputError(
                f"Exact group {group['group_id']} is cross-class and requires manual adjudication."
            )
        if group["declared_cross_class"] or group["declared_leakage"] != (
            "Training" in splits and "Testing" in splits
        ):
            raise PlanInputError(f"Exact group {group['group_id']} has inconsistent flags.")
        if group["pixel_sha256"] in by_hash:
            raise PlanInputError("Multiple exact group IDs map to the same SHA-256.")
        by_hash[group["pixel_sha256"]] = {
            "group_id": group["group_id"],
            "pixel_sha256": group["pixel_sha256"],
            "class_name": next(iter(classes)),
            "member_paths": tuple(member["path"] for member in members),
        }
    return by_hash


def exact_duplicate_metrics_from_groups(exact_by_hash: dict[str, JsonDict]) -> JsonDict:
    """Calculate validated exact-group counts from the parser's member_paths contract."""
    member_count = sum(len(group["member_paths"]) for group in exact_by_hash.values())
    additional_count = sum(
        len(group["member_paths"]) - 1 for group in exact_by_hash.values()
    )
    return {
        "group_count": len(exact_by_hash),
        "member_image_count": member_count,
        "additional_image_count": additional_count,
    }


def validate_exact_evidence(
    quality: JsonDict,
    leakage: JsonDict,
    exact_by_hash: dict[str, JsonDict],
) -> JsonDict:
    """Cross-check parsed exact groups against both existing JSON report summaries."""
    metrics = exact_duplicate_metrics_from_groups(exact_by_hash)
    quality_exact = quality["exact"]
    leakage_exact = require_mapping(
        leakage.get("exact_duplicate_analysis"), "leakage.exact_duplicate_analysis"
    )
    expected_values = (
        ("quality exact group count", quality_exact.get("group_count"), metrics["group_count"]),
        (
            "quality exact member count",
            quality_exact.get("duplicate_image_count"),
            metrics["member_image_count"],
        ),
        ("leakage exact group count", leakage_exact.get("group_count"), metrics["group_count"]),
        (
            "leakage exact member count",
            leakage_exact.get("images_in_duplicate_groups"),
            metrics["member_image_count"],
        ),
        (
            "leakage additional duplicate count",
            leakage_exact.get("additional_images_due_to_duplicates"),
            metrics["additional_image_count"],
        ),
    )
    for field, reported_value, calculated_value in expected_values:
        if require_json_int(reported_value, field) != calculated_value:
            raise PlanInputError(f"{field} does not match parsed exact duplicate groups.")
    return metrics


def parse_near_candidates(rows: Iterable[dict[str, str]]) -> list[JsonDict]:
    """Validate review candidates without treating any pHash pair as confirmed duplicate."""
    candidates: list[JsonDict] = []
    seen_ids: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        candidate_id = (row.get("candidate_id") or "").strip()
        if not candidate_id or candidate_id in seen_ids:
            raise PlanInputError(f"Row {row_number}: invalid or duplicate near candidate_id.")
        seen_ids.add(candidate_id)
        path_a = safe_relative_path(row.get("path_a") or "", "path_a", row_number)
        path_b = safe_relative_path(row.get("path_b") or "", "path_b", row_number)
        if path_a == path_b:
            raise PlanInputError(f"Row {row_number}: near candidate endpoints must differ.")
        hamming_distance = parse_nonnegative_int(
            row.get("hamming_distance") or "", "hamming_distance", row_number
        )
        if hamming_distance > 64:
            raise PlanInputError(f"Row {row_number}: hamming_distance exceeds 64.")
        similarity = parse_nonnegative_float(row.get("similarity") or "", "similarity", row_number)
        if abs(similarity - (1 - hamming_distance / 64)) > 0.00001:
            raise PlanInputError(f"Row {row_number}: similarity does not match hamming_distance.")
        split_a = (row.get("split_a") or "").strip()
        split_b = (row.get("split_b") or "").strip()
        class_a = (row.get("class_a") or "").strip()
        class_b = (row.get("class_b") or "").strip()
        if not all((split_a, split_b, class_a, class_b)):
            raise PlanInputError(f"Row {row_number}: near candidate split/class data is missing.")
        cross_class = parse_bool(row.get("cross_class") or "", "cross_class", row_number)
        provenance_cross_split = parse_bool(
            row.get("train_test_candidate") or "", "train_test_candidate", row_number
        )
        if cross_class != (class_a != class_b):
            raise PlanInputError(f"Row {row_number}: cross_class flag is inconsistent.")
        if provenance_cross_split != ({split_a, split_b} == {"Training", "Testing"}):
            raise PlanInputError(f"Row {row_number}: train_test_candidate flag is inconsistent.")
        pixel_sha256_a = (row.get("pixel_sha256_a") or "").strip().lower()
        pixel_sha256_b = (row.get("pixel_sha256_b") or "").strip().lower()
        for field, digest in (("pixel_sha256_a", pixel_sha256_a), ("pixel_sha256_b", pixel_sha256_b)):
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise PlanInputError(f"Row {row_number}: {field} is not a valid SHA-256 value.")
        if pixel_sha256_a == pixel_sha256_b:
            raise PlanInputError(
                f"Row {row_number}: an exact duplicate pair must not appear in near candidates."
            )
        candidates.append(
            {
                "candidate_id": candidate_id,
                "path_a": path_a,
                "split_a": split_a,
                "class_a": class_a,
                "pixel_sha256_a": pixel_sha256_a,
                "path_b": path_b,
                "split_b": split_b,
                "class_b": class_b,
                "pixel_sha256_b": pixel_sha256_b,
                "hamming_distance": hamming_distance,
                "similarity": similarity,
                "cross_class": cross_class,
                "provenance_cross_split": provenance_cross_split,
            }
        )
    return candidates


def decoded_pixel_sha256(image: Any) -> str:
    """Use the same EXIF-normalized decoded-pixel exact hash definition as the audit."""
    mode_bytes = image.mode.encode("utf-8")
    digest = hashlib.sha256()
    digest.update(PIXEL_HASH_VERSION.encode("ascii"))
    digest.update(b"\0")
    digest.update(struct.pack(">I", len(mode_bytes)))
    digest.update(mode_bytes)
    digest.update(struct.pack(">II", image.width, image.height))
    digest.update(image.tobytes())
    return digest.hexdigest()


def parse_source_layout(path: Path, data_root: Path) -> tuple[str, str]:
    """Parse original Training/Testing provenance and class from a source path."""
    parts = path.relative_to(data_root).parts
    if len(parts) < 3 or parts[0] not in {"Training", "Testing"} or not parts[1]:
        raise PlanInputError(
            "Every source JPEG must be under Training/<class>/ or Testing/<class>/: "
            f"{path.relative_to(data_root)}"
        )
    return parts[0], parts[1]


def inventory_source_images(data_root: Path, maximum_pixels: int) -> list[SourceImage]:
    """Rebuild every source path and exact hash in SageMaker without changing image files."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    Image.MAX_IMAGE_PIXELS = maximum_pixels
    paths: list[Path] = []
    for directory_name, directory_names, file_names in os.walk(data_root, followlinks=False):
        directory = Path(directory_name)
        directory_names[:] = [
            name for name in sorted(directory_names) if not (directory / name).is_symlink()
        ]
        for file_name in sorted(file_names):
            path = directory / file_name
            if path.suffix.casefold() not in ALLOWED_IMAGE_SUFFIXES:
                continue
            if not stat.S_ISREG(os.lstat(path).st_mode):
                raise PlanInputError(f"Source image is not a regular file: {path}")
            paths.append(path)

    images: list[SourceImage] = []
    errors: list[str] = []
    for index, path in enumerate(paths, start=1):
        try:
            provenance_split, class_name = parse_source_layout(path, data_root)
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(path) as opened:
                    if opened.width * opened.height > maximum_pixels:
                        raise PlanInputError(f"Image exceeds maximum pixels: {path}")
                    opened.load()
                    image = ImageOps.exif_transpose(opened)
                    image.load()
                    pixel_sha256 = decoded_pixel_sha256(image)
            images.append(
                SourceImage(
                    relative_path=path.relative_to(data_root).as_posix(),
                    class_name=class_name,
                    provenance_split=provenance_split,
                    pixel_sha256=pixel_sha256,
                )
            )
        except (UnidentifiedImageError, OSError, ValueError, Warning) as exception:
            errors.append(f"{path.relative_to(data_root)}: {exception.__class__.__name__}")
        if index % 100 == 0 or index == len(paths):
            print(f"Inventoried {index}/{len(paths)} JPEG files", flush=True)
    if errors:
        examples = "; ".join(errors[:10])
        raise PlanInputError(
            f"Source inventory has {len(errors)} unreadable or invalid JPEGs; plan not created. {examples}"
        )
    return images


def validate_inventory(
    images: list[SourceImage],
    quality: JsonDict,
    expected_exact_by_hash: dict[str, JsonDict],
) -> list[CanonicalGroup]:
    """Cross-check current source images against report evidence and build group units."""
    if len(images) != quality["total_images"]:
        raise PlanInputError(
            f"Current source inventory has {len(images)} images, expected {quality['total_images']}."
        )
    path_map = {image.relative_path: image for image in images}
    if len(path_map) != len(images):
        raise PlanInputError("Source inventory contains duplicate relative paths.")
    actual_class_counts = Counter(image.class_name for image in images)
    if dict(actual_class_counts) != quality["class_totals"]:
        raise PlanInputError("Current source class counts do not match classification_quality_report.json.")

    actual_by_hash: dict[str, list[SourceImage]] = defaultdict(list)
    for image in images:
        actual_by_hash[image.pixel_sha256].append(image)
    actual_duplicate_hashes = {digest for digest, members in actual_by_hash.items() if len(members) > 1}
    if actual_duplicate_hashes != set(expected_exact_by_hash):
        raise PlanInputError("Current exact-SHA duplicate groups do not match exact_duplicates.csv.")

    for digest, expected in expected_exact_by_hash.items():
        actual_members = sorted(member.relative_path for member in actual_by_hash[digest])
        if actual_members != list(expected["member_paths"]):
            raise PlanInputError(
                f"Exact duplicate group {expected['group_id']} paths no longer match the source inventory."
            )
        actual_classes = {member.class_name for member in actual_by_hash[digest]}
        if actual_classes != {expected["class_name"]}:
            raise PlanInputError(
                f"Exact duplicate group {expected['group_id']} no longer has a homogeneous class label."
            )

    groups: list[CanonicalGroup] = []
    for digest, members in actual_by_hash.items():
        sorted_members = sorted(members, key=lambda image: image.relative_path)
        classes = {member.class_name for member in sorted_members}
        if len(classes) != 1:
            raise PlanInputError(
                f"Exact SHA group {digest} spans classes and requires manual adjudication."
            )
        expected = expected_exact_by_hash.get(digest)
        groups.append(
            CanonicalGroup(
                group_id=expected["group_id"] if expected else f"singleton_{digest}",
                pixel_sha256=digest,
                class_name=next(iter(classes)),
                member_paths=tuple(member.relative_path for member in sorted_members),
                canonical_path=sorted_members[0].relative_path,
                is_exact_duplicate_group=expected is not None,
            )
        )
    return sorted(groups, key=lambda group: (group.class_name.casefold(), group.group_id))


def apportion_global_targets(total: int) -> dict[str, int]:
    """Apportion 70/15/15 targets deterministically using largest remainders."""
    quotas = {split: total * SPLIT_RATIOS[split] for split in SPLITS}
    targets = {split: math.floor(quotas[split]) for split in SPLITS}
    remaining = total - sum(targets.values())
    for split in sorted(
        SPLITS,
        key=lambda name: (-(quotas[name] - targets[name]), SPLIT_TIE_ORDER[name]),
    )[:remaining]:
        targets[split] += 1
    return targets


def apportion_class_targets(
    class_counts: dict[str, int],
    global_targets: dict[str, int],
) -> dict[str, dict[str, int]]:
    """Allocate integer class targets that preserve class ratios and global totals."""
    quotas = {
        class_name: {split: count * SPLIT_RATIOS[split] for split in SPLITS}
        for class_name, count in class_counts.items()
    }
    targets = {
        class_name: {split: math.floor(quotas[class_name][split]) for split in SPLITS}
        for class_name in class_counts
    }
    class_remaining = {
        class_name: class_counts[class_name] - sum(targets[class_name].values())
        for class_name in class_counts
    }
    global_remaining = {
        split: global_targets[split] - sum(targets[class_name][split] for class_name in class_counts)
        for split in SPLITS
    }
    candidates = sorted(
        (
            (
                quotas[class_name][split] - targets[class_name][split],
                class_name,
                split,
            )
            for class_name in class_counts
            for split in SPLITS
        ),
        key=lambda item: (-item[0], item[1].casefold(), SPLIT_TIE_ORDER[item[2]]),
    )
    for _, class_name, split in candidates:
        if class_remaining[class_name] and global_remaining[split]:
            targets[class_name][split] += 1
            class_remaining[class_name] -= 1
            global_remaining[split] -= 1
    if any(class_remaining.values()) or any(global_remaining.values()):
        raise PlanInputError("Could not satisfy class and global integer split targets.")
    return targets


def deterministic_group_assignment(
    groups: Iterable[CanonicalGroup],
    targets: dict[str, dict[str, int]],
    seed: int,
) -> dict[str, str]:
    """Assign every canonical group exactly once with a stable per-class PRNG seed."""
    by_class: dict[str, list[CanonicalGroup]] = defaultdict(list)
    for group in groups:
        by_class[group.class_name].append(group)
    assignments: dict[str, str] = {}
    for class_name, class_groups in by_class.items():
        expected = sum(targets[class_name].values())
        if len(class_groups) != expected:
            raise PlanInputError(f"Canonical group count mismatch for class {class_name}.")
        ordered = sorted(class_groups, key=lambda group: group.group_id)
        class_seed = int.from_bytes(
            hashlib.sha256(f"{seed}:{class_name}".encode("utf-8")).digest()[:8], "big"
        )
        random.Random(class_seed).shuffle(ordered)
        cursor = 0
        for split in SPLITS:
            for group in ordered[cursor : cursor + targets[class_name][split]]:
                if group.group_id in assignments:
                    raise PlanInputError(f"Group assigned more than once: {group.group_id}")
                assignments[group.group_id] = split
            cursor += targets[class_name][split]
    if len(assignments) != sum(len(groups_for_class) for groups_for_class in by_class.values()):
        raise PlanInputError("Not every canonical group received a split assignment.")
    return assignments


def source_manifest_rows(
    groups: Iterable[CanonicalGroup],
    assignments: dict[str, str],
    provenance_by_path: dict[str, SourceImage],
) -> list[JsonDict]:
    """Trace all original source paths, including noncanonical retained-on-disk copies."""
    rows: list[JsonDict] = []
    for group in groups:
        planned_split = assignments[group.group_id]
        for path in group.member_paths:
            source = provenance_by_path[path]
            is_canonical = path == group.canonical_path
            rows.append(
                {
                    "source_path": path,
                    "class_name": group.class_name,
                    "source_split_provenance": source.provenance_split,
                    "pixel_sha256": group.pixel_sha256,
                    "group_id": group.group_id,
                    "group_size": group.member_count,
                    "is_exact_duplicate_group": group.is_exact_duplicate_group,
                    "canonical_source_path": group.canonical_path,
                    "is_canonical": is_canonical,
                    "proposed_split": planned_split,
                    "include_in_training_manifest": is_canonical,
                    "exclusion_reason": "" if is_canonical else "exact_duplicate_noncanonical",
                    "manual_review_status": (
                        "exact_group_review_recommended"
                        if group.is_exact_duplicate_group
                        else "not_required_by_exact_hash"
                    ),
                }
            )
    return sorted(rows, key=lambda row: row["source_path"])


def split_manifest_rows(
    groups: Iterable[CanonicalGroup],
    assignments: dict[str, str],
    seed: int,
) -> list[JsonDict]:
    """Return canonical-only proposed training rows; no image is materialized or moved."""
    return sorted(
        [
            {
                "canonical_source_path": group.canonical_path,
                "class_name": group.class_name,
                "pixel_sha256": group.pixel_sha256,
                "group_id": group.group_id,
                "group_size": group.member_count,
                "is_exact_duplicate_group": group.is_exact_duplicate_group,
                "proposed_split": assignments[group.group_id],
                "split_seed": seed,
                "manifest_status": "proposed_requires_validation",
            }
            for group in groups
        ],
        key=lambda row: (row["proposed_split"], row["class_name"], row["canonical_source_path"]),
    )


def near_review_rows(
    candidates: Iterable[JsonDict],
    source_by_path: dict[str, SourceImage],
    group_by_hash: dict[str, CanonicalGroup],
    assignments: dict[str, str],
) -> tuple[list[JsonDict], list[JsonDict], list[JsonDict]]:
    """Create review-only lists; pHash never alters canonical or split assignment."""
    all_rows: list[JsonDict] = []
    for candidate in candidates:
        left = source_by_path.get(candidate["path_a"])
        right = source_by_path.get(candidate["path_b"])
        if left is None or right is None:
            raise PlanInputError(
                f"Near candidate {candidate['candidate_id']} references a path absent from source inventory."
            )
        if left.class_name != candidate["class_a"] or right.class_name != candidate["class_b"]:
            raise PlanInputError(f"Near candidate {candidate['candidate_id']} class labels no longer match source inventory.")
        if (
            left.pixel_sha256 != candidate["pixel_sha256_a"]
            or right.pixel_sha256 != candidate["pixel_sha256_b"]
        ):
            raise PlanInputError(
                f"Near candidate {candidate['candidate_id']} exact hashes no longer match source inventory."
            )
        left_group = group_by_hash[left.pixel_sha256]
        right_group = group_by_hash[right.pixel_sha256]
        planned_cross_split = assignments[left_group.group_id] != assignments[right_group.group_id]
        all_rows.append(
            {
                "candidate_id": candidate["candidate_id"],
                "path_a": candidate["path_a"],
                "class_a": candidate["class_a"],
                "source_split_a": candidate["split_a"],
                "group_id_a": left_group.group_id,
                "proposed_split_a": assignments[left_group.group_id],
                "path_b": candidate["path_b"],
                "class_b": candidate["class_b"],
                "source_split_b": candidate["split_b"],
                "group_id_b": right_group.group_id,
                "proposed_split_b": assignments[right_group.group_id],
                "hamming_distance": candidate["hamming_distance"],
                "similarity": candidate["similarity"],
                "cross_class": candidate["cross_class"],
                "source_provenance_cross_split": candidate["provenance_cross_split"],
                "planned_cross_split": planned_cross_split,
                "automatic_action": "none",
                "review_status": "manual_review_required",
            }
        )
    return (
        [row for row in all_rows if row["cross_class"]],
        [row for row in all_rows if row["source_provenance_cross_split"]],
        [row for row in all_rows if row["planned_cross_split"]],
    )


def split_counts(rows: Iterable[JsonDict]) -> dict[str, dict[str, int]]:
    """Count canonical training rows by class and proposed split."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {split: 0 for split in SPLITS})
    for row in rows:
        counts[row["class_name"]][row["proposed_split"]] += 1
    return {class_name: dict(values) for class_name, values in counts.items()}


def duplicate_metrics(groups: Iterable[CanonicalGroup]) -> JsonDict:
    """Summarize exact duplicate reduction implied by canonical representative selection."""
    group_list = list(groups)
    duplicate_groups = [group for group in group_list if group.is_exact_duplicate_group]
    raw_by_class = Counter()
    canonical_by_class = Counter()
    size_distribution = Counter()
    for group in group_list:
        raw_by_class[group.class_name] += group.member_count
        canonical_by_class[group.class_name] += 1
        if group.is_exact_duplicate_group:
            size_distribution[group.member_count] += 1
    classes = sorted(raw_by_class, key=str.casefold)
    return {
        "raw_image_count": sum(raw_by_class.values()),
        "canonical_image_count": len(group_list),
        "noncanonical_exact_duplicate_count": sum(group.member_count - 1 for group in duplicate_groups),
        "exact_duplicate_group_count": len(duplicate_groups),
        "group_size_distribution": [
            {"group_size": size, "group_count": count}
            for size, count in sorted(size_distribution.items())
        ],
        "by_class": [
            {
                "class_name": class_name,
                "raw_image_count": raw_by_class[class_name],
                "canonical_image_count": canonical_by_class[class_name],
                "noncanonical_exact_duplicate_count": raw_by_class[class_name]
                - canonical_by_class[class_name],
            }
            for class_name in classes
        ],
    }


def import_pyplot() -> Any:
    """Load a headless plotting backend only during SageMaker plan execution."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_figure(figure: Any, path: Path) -> None:
    """Atomically write a new PNG under reports/figures."""
    plt = import_pyplot()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    figure.tight_layout()
    figure.savefig(temporary, format="png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    temporary.replace(path)


def create_figures(
    duplicate: JsonDict,
    class_targets: dict[str, dict[str, int]],
    near_review_counts: JsonDict,
) -> dict[str, str]:
    """Visualize planned class balance and duplicate/review burden without changing data."""
    plt = import_pyplot()
    paths = {
        "class_distribution": FIGURES_DIR / "split_plan_class_distribution.png",
        "duplicate_reduction": FIGURES_DIR / "split_plan_duplicate_reduction.png",
        "group_size_distribution": FIGURES_DIR / "split_plan_group_size_distribution.png",
        "near_review_summary": FIGURES_DIR / "split_plan_near_review_summary.png",
    }
    classes = [row["class_name"] for row in duplicate["by_class"]]
    positions = list(range(len(classes)))

    figure, axis = plt.subplots(figsize=(max(9, len(classes) * 2.1), 5))
    width = 0.24
    for offset, split, color in ((-width, "Train", "#3178c6"), (0, "Validation", "#e6812f"), (width, "Test", "#5e9e6f")):
        axis.bar(
            [position + offset for position in positions],
            [class_targets[class_name][split] for class_name in classes],
            width,
            label=split,
            color=color,
        )
    axis.set_xticks(positions, classes, rotation=25, ha="right")
    axis.set_ylabel("Canonical images")
    axis.set_title("Proposed group-stratified canonical split", fontweight="bold")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, paths["class_distribution"])

    figure, axis = plt.subplots(figsize=(max(9, len(classes) * 2.1), 5))
    width = 0.28
    raw = [row["raw_image_count"] for row in duplicate["by_class"]]
    canonical = [row["canonical_image_count"] for row in duplicate["by_class"]]
    removed = [row["noncanonical_exact_duplicate_count"] for row in duplicate["by_class"]]
    axis.bar([position - width for position in positions], raw, width, label="Raw", color="#737373")
    axis.bar(positions, canonical, width, label="Canonical", color="#3178c6")
    axis.bar([position + width for position in positions], removed, width, label="Noncanonical duplicates", color="#c95f5f")
    axis.set_xticks(positions, classes, rotation=25, ha="right")
    axis.set_ylabel("Image count")
    axis.set_title("Exact duplicate reduction plan by class", fontweight="bold")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, paths["duplicate_reduction"])

    group_rows = duplicate["group_size_distribution"]
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.bar([str(row["group_size"]) for row in group_rows], [row["group_count"] for row in group_rows], color="#7658a6")
    axis.set_xlabel("Images per exact duplicate group")
    axis.set_ylabel("Group count")
    axis.set_title("Exact duplicate group-size distribution", fontweight="bold")
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, paths["group_size_distribution"])

    figure, axis = plt.subplots(figsize=(8, 4.5))
    labels = ["Cross-class", "Original cross-split", "Planned cross-split"]
    values = [
        near_review_counts["cross_class"],
        near_review_counts["source_provenance_cross_split"],
        near_review_counts["planned_cross_split"],
    ]
    axis.bar(labels, values, color=["#c95f5f", "#d28436", "#4d9b92"])
    axis.set_ylabel("pHash candidate pairs")
    axis.set_title("Near-duplicate manual-review queues", fontweight="bold")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, paths["near_review_summary"])
    return {name: project_relative(path) for name, path in paths.items()}


def write_csv_new(path: Path, fieldnames: list[str], rows: Iterable[JsonDict], overwrite: bool) -> None:
    """Write a plan CSV atomically without silently replacing prior plan outputs."""
    if path.exists() and not overwrite:
        raise PlanInputError(f"Refusing to overwrite existing plan output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json_new(path: Path, payload: JsonDict, overwrite: bool) -> None:
    """Write the plan report atomically without touching input reports."""
    if path.exists() and not overwrite:
        raise PlanInputError(f"Refusing to overwrite existing plan output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temporary.replace(path)


def build_plan(args: argparse.Namespace, paths: JsonDict) -> tuple[JsonDict, dict[str, list[JsonDict]]]:
    """Build a complete, non-materialized canonical split plan after all validation passes."""
    quality_payload = read_json_object(paths["quality"], "classification_quality_report.json")
    leakage_payload = read_json_object(paths["leakage"], "leakage_analysis_report.json")
    validate_leakage_provenance(
        leakage_payload,
        paths["quality"],
        paths["exact"],
        paths["near"],
    )
    quality = quality_info(quality_payload)
    exact_rows = read_csv_rows(paths["exact"], REQUIRED_EXACT_COLUMNS, "exact_duplicates.csv")
    near_rows = read_csv_rows(paths["near"], REQUIRED_NEAR_COLUMNS, "near_duplicates.csv")
    exact_by_hash = parse_exact_groups(exact_rows)
    near_candidates = parse_near_candidates(near_rows)
    exact_evidence = validate_exact_evidence(quality, leakage_payload, exact_by_hash)

    expected_near = quality["near"]
    if require_json_int(expected_near.get("candidate_count"), "near_duplicates.candidate_count") != len(near_candidates):
        raise PlanInputError("Near duplicate candidate count does not match quality report.")
    if require_json_int(
        expected_near.get("train_test_candidate_count"), "near_duplicates.train_test_candidate_count"
    ) != sum(candidate["provenance_cross_split"] for candidate in near_candidates):
        raise PlanInputError("Near duplicate cross-split count does not match quality report.")
    if require_json_int(
        expected_near.get("cross_class_candidate_count"), "near_duplicates.cross_class_candidate_count"
    ) != sum(candidate["cross_class"] for candidate in near_candidates):
        raise PlanInputError("Near duplicate cross-class count does not match quality report.")

    images = inventory_source_images(paths["data_root"], quality["maximum_decoded_pixels"])
    groups = validate_inventory(images, quality, exact_by_hash)
    expected_canonical_count = (
        quality["total_images"] - exact_evidence["additional_image_count"]
    )
    if len(groups) != expected_canonical_count:
        raise PlanInputError(
            f"Canonical group count is {len(groups)}, expected {expected_canonical_count}."
        )

    class_counts = Counter(group.class_name for group in groups)
    global_targets = apportion_global_targets(len(groups))
    class_targets = apportion_class_targets(dict(class_counts), global_targets)
    assignments = deterministic_group_assignment(groups, class_targets, args.seed)
    provenance_by_path = {image.relative_path: image for image in images}
    group_by_hash = {group.pixel_sha256: group for group in groups}
    source_rows = source_manifest_rows(groups, assignments, provenance_by_path)
    split_rows = split_manifest_rows(groups, assignments, args.seed)
    cross_class_rows, provenance_cross_split_rows, planned_cross_split_rows = near_review_rows(
        near_candidates,
        provenance_by_path,
        group_by_hash,
        assignments,
    )

    duplicate = duplicate_metrics(groups)
    actual_targets = split_counts(split_rows)
    for class_name in class_targets:
        if actual_targets.get(class_name) != class_targets[class_name]:
            raise PlanInputError(f"Planned assignment does not match class target for {class_name}.")
    if Counter(row["proposed_split"] for row in split_rows) != Counter(global_targets):
        raise PlanInputError("Planned assignment does not match global targets.")

    near_review_counts = {
        "all_candidates": len(near_candidates),
        "cross_class": len(cross_class_rows),
        "source_provenance_cross_split": len(provenance_cross_split_rows),
        "planned_cross_split": len(planned_cross_split_rows),
    }
    report: JsonDict = {
        "schema_version": "1.0",
        "plan_status": "proposed_requires_validation",
        "generated_at_utc": utc_now(),
        "inputs": {
            "quality_report": project_relative(paths["quality"]),
            "exact_duplicates_csv": project_relative(paths["exact"]),
            "near_duplicates_csv": project_relative(paths["near"]),
            "leakage_report": project_relative(paths["leakage"]),
            "data_root": project_relative(paths["data_root"]),
            "seed": args.seed,
            "target_ratios": {split: SPLIT_RATIOS[split] for split in SPLITS},
        },
        "input_artifact_sha256": {
            "quality_report": sha256_file(paths["quality"]),
            "exact_duplicates_csv": sha256_file(paths["exact"]),
            "near_duplicates_csv": sha256_file(paths["near"]),
            "leakage_report": sha256_file(paths["leakage"]),
        },
        "execution_scope": {
            "sagemaker_only": True,
            "source_images_read_only": True,
            "source_images_modified_or_deleted": False,
            "source_images_moved_or_copied": False,
            "labels_modified": False,
            "new_split_materialized": False,
            "model_training_performed": False,
        },
        "input_exact_evidence": exact_evidence,
        "canonicalization": duplicate,
        "split_targets": {
            "global": global_targets,
            "by_class": class_targets,
            "actual_by_class": actual_targets,
        },
        "near_duplicate_review": {
            **near_review_counts,
            "candidate_search_complete": expected_near.get("candidate_search_complete"),
            "automatic_deletion_or_relabeling": False,
            "interpretation": "Near duplicate candidates remain manual-review evidence only.",
        },
        "validation_requirements": [
            "Each exact SHA-256 group must have exactly one proposed split.",
            "Only one canonical source path may be included per exact SHA-256 group.",
            "Every original source path must be traceable in classification_source_manifest.csv.",
            "The proposed split manifest must be validated before it is used for model training.",
        ],
        "limitations": [
            "Existing Training/Testing folders are provenance only because their independence was compromised by exact duplicate leakage.",
            "No patient, study, accession, acquisition, or series ID is available; patient-level independence is not guaranteed.",
            "Near duplicate candidates are not automatic duplicates, exclusion decisions, split constraints, or label corrections.",
            "This report is a plan. No source image, directory, or materialized split was changed.",
        ],
        "outputs": {},
        "completed_at_utc": utc_now(),
    }
    output_rows = {
        "source_manifest": source_rows,
        "split_manifest": split_rows,
        "cross_class_review": cross_class_rows,
        "source_provenance_cross_split_review": provenance_cross_split_rows,
        "planned_cross_split_review": planned_cross_split_rows,
    }
    return report, output_rows


def write_plan_outputs(
    report: JsonDict,
    rows: dict[str, list[JsonDict]],
    overwrite: bool,
) -> None:
    """Write all plan artifacts after safe planning succeeds; never touch input reports."""
    source_fields = [
        "source_path", "class_name", "source_split_provenance", "pixel_sha256", "group_id",
        "group_size", "is_exact_duplicate_group", "canonical_source_path", "is_canonical",
        "proposed_split", "include_in_training_manifest", "exclusion_reason", "manual_review_status",
    ]
    split_fields = [
        "canonical_source_path", "class_name", "pixel_sha256", "group_id", "group_size",
        "is_exact_duplicate_group", "proposed_split", "split_seed", "manifest_status",
    ]
    review_fields = [
        "candidate_id", "path_a", "class_a", "source_split_a", "group_id_a", "proposed_split_a",
        "path_b", "class_b", "source_split_b", "group_id_b", "proposed_split_b", "hamming_distance",
        "similarity", "cross_class", "source_provenance_cross_split", "planned_cross_split",
        "automatic_action", "review_status",
    ]
    write_csv_new(SOURCE_MANIFEST_PATH, source_fields, rows["source_manifest"], overwrite)
    write_csv_new(SPLIT_MANIFEST_PATH, split_fields, rows["split_manifest"], overwrite)
    write_csv_new(CROSS_CLASS_REVIEW_PATH, review_fields, rows["cross_class_review"], overwrite)
    write_csv_new(
        CROSS_PROVENANCE_REVIEW_PATH,
        review_fields,
        rows["source_provenance_cross_split_review"],
        overwrite,
    )
    write_csv_new(
        PLANNED_CROSS_SPLIT_REVIEW_PATH,
        review_fields,
        rows["planned_cross_split_review"],
        overwrite,
    )
    report["outputs"] = {
        "source_manifest": project_relative(SOURCE_MANIFEST_PATH),
        "split_manifest": project_relative(SPLIT_MANIFEST_PATH),
        "cross_class_near_review": project_relative(CROSS_CLASS_REVIEW_PATH),
        "source_provenance_cross_split_near_review": project_relative(CROSS_PROVENANCE_REVIEW_PATH),
        "planned_cross_split_near_review": project_relative(PLANNED_CROSS_SPLIT_REVIEW_PATH),
        "figures": create_figures(
            report["canonicalization"],
            report["split_targets"]["by_class"],
            report["near_duplicate_review"],
        ),
    }
    write_json_new(PLAN_REPORT_PATH, report, overwrite)


def print_summary(report: JsonDict) -> None:
    """Print only plan counts and status after a SageMaker execution."""
    canonical = report["canonicalization"]
    targets = report["split_targets"]["global"]
    print("NeuroScope AI Group-Stratified Split Plan")
    print(f"Raw images: {canonical['raw_image_count']}")
    print(f"Canonical images: {canonical['canonical_image_count']}")
    print(f"Noncanonical exact duplicates: {canonical['noncanonical_exact_duplicate_count']}")
    print(f"Targets: Train={targets['Train']}, Validation={targets['Validation']}, Test={targets['Test']}")
    print(f"Plan report: {PLAN_REPORT_PATH}")


def main(argv: list[str] | None = None) -> int:
    """Create only a proposed plan; a separate validator must approve it before use."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        ensure_sagemaker_runtime()
        paths = validate_arguments(args)
        report, rows = build_plan(args, paths)
        write_plan_outputs(report, rows, args.overwrite_plan_output)
    except (PlanInputError, RuntimeError, OSError, json.JSONDecodeError, csv.Error) as exception:
        LOGGER.error("Split plan was not created: %s", exception)
        return 2
    print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
