#!/usr/bin/env python3
"""Quantify Classification exact duplicates, train/test leakage, and pHash candidates.

The script runs only from the SageMaker project clone at
/home/sagemaker-user/NeuroScope-AI. It reads the previously generated quality
report and duplicate CSVs, plus a small bounded set of source images for review
galleries. It never accesses S3, changes MRI images, changes labels, moves files,
or creates a new data split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import stat
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SAGEMAKER_PROJECT_ROOT = Path("/home/sagemaker-user/NeuroScope-AI")
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "classification"
REPORTS_DIR = PROJECT_ROOT / "reports"
QUALITY_REPORT_PATH = REPORTS_DIR / "classification_quality_report.json"
EXACT_DUPLICATES_PATH = REPORTS_DIR / "exact_duplicates.csv"
NEAR_DUPLICATES_PATH = REPORTS_DIR / "near_duplicates.csv"
OUTPUT_REPORT_PATH = REPORTS_DIR / "leakage_analysis_report.json"
FIGURES_DIR = REPORTS_DIR / "figures"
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
    "width_a",
    "height_a",
    "mode_a",
    "pixel_sha256_a",
    "phash_a",
    "path_b",
    "split_b",
    "class_b",
    "width_b",
    "height_b",
    "mode_b",
    "pixel_sha256_b",
    "phash_b",
    "hamming_distance",
    "similarity",
    "cross_class",
    "train_test_candidate",
    "review_status",
}
DEFAULT_MAX_GALLERY_PAIRS = 12
LOGGER = logging.getLogger("neuroscope.duplicate_leakage")

JsonDict = dict[str, Any]


class InputSchemaError(ValueError):
    """Raised when prior quality-audit artifacts do not match the expected contract."""


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse local paths and visualization settings without reading data."""
    parser = argparse.ArgumentParser(
        description=(
            "Read-only SageMaker analysis of Classification duplicate and train/test "
            "leakage evidence from existing quality-audit artifacts."
        )
    )
    parser.add_argument(
        "--quality-report",
        type=Path,
        default=QUALITY_REPORT_PATH,
        help=f"Quality-audit JSON input (default: {QUALITY_REPORT_PATH}).",
    )
    parser.add_argument(
        "--exact-duplicates",
        type=Path,
        default=EXACT_DUPLICATES_PATH,
        help=f"Exact-duplicate CSV input (default: {EXACT_DUPLICATES_PATH}).",
    )
    parser.add_argument(
        "--near-duplicates",
        type=Path,
        default=NEAR_DUPLICATES_PATH,
        help=f"Near-duplicate CSV input (default: {NEAR_DUPLICATES_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_REPORT_PATH,
        help=f"Leakage-analysis JSON output (default: {OUTPUT_REPORT_PATH}).",
    )
    parser.add_argument(
        "--max-gallery-pairs",
        type=int,
        default=DEFAULT_MAX_GALLERY_PAIRS,
        help=f"Maximum representative pairs per gallery (default: {DEFAULT_MAX_GALLERY_PAIRS}).",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Console log level (default: INFO).",
    )
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Write concise diagnostics to the terminal only."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def utc_now() -> str:
    """Return a JSON-safe UTC timestamp."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def is_within(root: Path, candidate: Path) -> bool:
    """Check containment after resolving existing path components."""
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    return resolved_candidate == resolved_root or resolved_root in resolved_candidate.parents


def project_relative(path: Path) -> str:
    """Return a portable project-relative path when possible."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def ensure_sagemaker_runtime() -> None:
    """Reject local execution before opening reports or MRI image files."""
    actual_root = PROJECT_ROOT.resolve()
    expected_root = EXPECTED_SAGEMAKER_PROJECT_ROOT.resolve()
    if actual_root != expected_root:
        raise RuntimeError(
            "This analysis may only run from "
            f"{EXPECTED_SAGEMAKER_PROJECT_ROOT}; detected {actual_root}."
        )
    has_marker = any(os.environ.get(name) for name in SAGEMAKER_ENVIRONMENT_MARKERS)
    if not has_marker and not Path("/opt/ml").exists():
        raise RuntimeError(
            "SageMaker runtime markers were not found. Run this script in SageMaker JupyterLab."
        )


def resolve_project_path(path: Path, must_exist: bool) -> Path:
    """Resolve a path inside the project and optionally require a regular file."""
    candidate = path.expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if not is_within(PROJECT_ROOT, resolved):
        raise ValueError(f"Path must remain inside the project: {path}")
    if must_exist and (not resolved.exists() or not resolved.is_file()):
        raise ValueError(f"Required input file does not exist: {resolved}")
    return resolved


def validate_arguments(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    """Validate report paths and output safety before analysing any input artifact."""
    if args.max_gallery_pairs < 1:
        raise ValueError("--max-gallery-pairs must be at least 1.")
    quality_path = resolve_project_path(args.quality_report, must_exist=True)
    exact_path = resolve_project_path(args.exact_duplicates, must_exist=True)
    near_path = resolve_project_path(args.near_duplicates, must_exist=True)
    output_path = resolve_project_path(args.output, must_exist=False)
    if output_path in {quality_path, exact_path, near_path}:
        raise ValueError("The output report must not overwrite an input artifact.")
    if not is_within(REPORTS_DIR, output_path):
        raise ValueError("The leakage report must be written below the reports directory.")
    return quality_path, exact_path, near_path, output_path


def exception_details(exception: Exception) -> JsonDict:
    """Store non-secret error details for reproducible diagnosis."""
    return {
        "error_type": exception.__class__.__name__,
        "exception_message": str(exception),
    }


def add_error(
    report: JsonDict,
    operation: str,
    message: str,
    *,
    path: Path | str | None = None,
    exception: Exception | None = None,
) -> JsonDict:
    """Append an error while allowing independent artifact checks to continue."""
    entry: JsonDict = {"operation": operation, "message": message}
    if path is not None:
        entry["path"] = project_relative(path) if isinstance(path, Path) else path
    if exception is not None:
        entry.update(exception_details(exception))
    report["errors"].append(entry)
    LOGGER.error("%s: %s", operation, message)
    return entry


def add_anomaly(report: JsonDict, code: str, message: str, **details: Any) -> None:
    """Record a non-fatal finding that requires researcher interpretation."""
    entry: JsonDict = {"code": code, "message": message}
    if details:
        entry["details"] = details
    report["anomalies"].append(entry)


def hash_file(path: Path) -> str:
    """Calculate a SHA-256 digest for an input artifact, not for source images."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_metadata(path: Path) -> JsonDict:
    """Record an input path and digest so related runs can be compared later."""
    return {
        "path": project_relative(path),
        "sha256": hash_file(path),
        "size_bytes": path.stat().st_size,
    }


def parse_bool(value: str, field: str, row_number: int) -> bool:
    """Accept explicit CSV boolean values and reject ambiguous truthiness."""
    normalized = value.strip().casefold()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise InputSchemaError(f"Row {row_number}: {field} must be true or false.")


def parse_nonnegative_int(value: str, field: str, row_number: int) -> int:
    """Parse a non-negative integer CSV field."""
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exception:
        raise InputSchemaError(f"Row {row_number}: {field} must be an integer.") from exception
    if parsed < 0:
        raise InputSchemaError(f"Row {row_number}: {field} must not be negative.")
    return parsed


def parse_float(value: str, field: str, row_number: int) -> float:
    """Parse a finite floating-point CSV field."""
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exception:
        raise InputSchemaError(f"Row {row_number}: {field} must be numeric.") from exception
    if not 0.0 <= parsed <= 1.0:
        raise InputSchemaError(f"Row {row_number}: {field} must be between 0 and 1.")
    return parsed


def validate_relative_image_path(value: str, field: str, row_number: int) -> str:
    """Ensure CSV image paths cannot escape data/raw/classification when rendered."""
    path = PurePosixPath(value)
    if not value or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise InputSchemaError(f"Row {row_number}: {field} is not a safe relative path.")
    return path.as_posix()


def read_json(path: Path) -> JsonDict:
    """Load a JSON object and reject non-object top-level payloads."""
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict):
        raise InputSchemaError("Quality report must contain a JSON object.")
    return payload


def read_csv_rows(path: Path, required_columns: set[str], label: str) -> list[dict[str, str]]:
    """Load CSV rows only after requiring the producer's expected columns."""
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        headers = set(reader.fieldnames or [])
        missing = sorted(required_columns - headers)
        if missing:
            raise InputSchemaError(f"{label} CSV is missing required columns: {', '.join(missing)}")
        return list(reader)


def require_mapping(value: Any, field: str) -> dict[str, Any]:
    """Validate one required JSON object section."""
    if not isinstance(value, dict):
        raise InputSchemaError(f"{field} must be a JSON object.")
    return value


def require_nonnegative_json_int(value: Any, field: str) -> int:
    """Validate a non-negative integer stored in the quality JSON report."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InputSchemaError(f"{field} must be a non-negative integer.")
    return value


def class_counts_from_quality(section: dict[str, Any], split_name: str) -> dict[str, int]:
    """Extract all-JPEG class counts from the producer's split summary."""
    classes = section.get("classes")
    if not isinstance(classes, list):
        raise InputSchemaError(f"class_distribution.splits.{split_name}.classes must be a list.")
    counts: dict[str, int] = {}
    for index, entry in enumerate(classes, start=1):
        entry_mapping = require_mapping(entry, f"{split_name}.classes[{index}]")
        class_name = entry_mapping.get("class_name")
        if not isinstance(class_name, str) or not class_name.strip():
            raise InputSchemaError(f"{split_name}.classes[{index}].class_name must be non-empty.")
        if class_name in counts:
            raise InputSchemaError(f"{split_name} contains duplicate class name: {class_name}")
        counts[class_name] = require_nonnegative_json_int(
            entry_mapping.get("image_count"),
            f"{split_name}.classes[{index}].image_count",
        )
    return counts


def validate_quality_report(payload: JsonDict) -> JsonDict:
    """Validate only fields required for leakage denominators and CSV cross-checks."""
    if payload.get("schema_version") != "1.0":
        raise InputSchemaError("Unsupported quality-report schema_version; expected '1.0'.")

    inventory = require_mapping(payload.get("inventory"), "inventory")
    class_distribution = require_mapping(payload.get("class_distribution"), "class_distribution")
    splits = require_mapping(class_distribution.get("splits"), "class_distribution.splits")
    training = require_mapping(splits.get("Training"), "class_distribution.splits.Training")
    testing = require_mapping(splits.get("Testing"), "class_distribution.splits.Testing")
    exact = require_mapping(payload.get("exact_duplicates"), "exact_duplicates")
    near = require_mapping(payload.get("near_duplicates"), "near_duplicates")

    training_counts = class_counts_from_quality(training, "Training")
    testing_counts = class_counts_from_quality(testing, "Testing")
    training_total = require_nonnegative_json_int(training.get("total_images"), "Training.total_images")
    testing_total = require_nonnegative_json_int(testing.get("total_images"), "Testing.total_images")
    if sum(training_counts.values()) != training_total:
        raise InputSchemaError("Training class counts do not equal Training.total_images.")
    if sum(testing_counts.values()) != testing_total:
        raise InputSchemaError("Testing class counts do not equal Testing.total_images.")

    candidate_search_complete = near.get("candidate_search_complete")
    if not isinstance(candidate_search_complete, bool):
        raise InputSchemaError("near_duplicates.candidate_search_complete must be boolean.")

    return {
        "jpeg_candidates": require_nonnegative_json_int(
            inventory.get("jpeg_candidates"), "inventory.jpeg_candidates"
        ),
        "training_counts": training_counts,
        "testing_counts": testing_counts,
        "training_total": training_total,
        "testing_total": testing_total,
        "exact_reported": {
            key: require_nonnegative_json_int(exact.get(key), f"exact_duplicates.{key}")
            for key in (
                "group_count",
                "duplicate_image_count",
                "train_test_leakage_group_count",
                "cross_class_group_count",
            )
        },
        "near_reported": {
            key: require_nonnegative_json_int(near.get(key), f"near_duplicates.{key}")
            for key in (
                "candidate_count",
                "train_test_candidate_count",
                "cross_class_candidate_count",
            )
        },
        "candidate_search_complete": candidate_search_complete,
        "quality_report_generated_at_utc": payload.get("generated_at_utc"),
    }


def parse_exact_groups(rows: Iterable[dict[str, str]]) -> list[JsonDict]:
    """Validate exact CSV rows and aggregate one evidence group per SHA-256 digest."""
    groups: dict[str, JsonDict] = {}
    seen_paths: set[str] = set()

    for row_number, row in enumerate(rows, start=2):
        group_id = row["group_id"].strip()
        pixel_sha256 = row["pixel_sha256"].strip().lower()
        if not group_id or len(pixel_sha256) != 64 or any(character not in "0123456789abcdef" for character in pixel_sha256):
            raise InputSchemaError(f"Row {row_number}: invalid group_id or pixel_sha256.")
        relative_path = validate_relative_image_path(row["path"].strip(), "path", row_number)
        if relative_path in seen_paths:
            raise InputSchemaError(f"Row {row_number}: image path appears in more than one exact group.")
        seen_paths.add(relative_path)

        group_size = parse_nonnegative_int(row["group_size"], "group_size", row_number)
        if group_size < 2:
            raise InputSchemaError(f"Row {row_number}: exact group_size must be at least 2.")
        split = row["split"].strip()
        class_name = row["class_name"].strip()
        if not split or not class_name:
            raise InputSchemaError(f"Row {row_number}: split and class_name must be non-empty.")
        member = {
            "path": relative_path,
            "split": split,
            "class_name": class_name,
            "width": parse_nonnegative_int(row["width"], "width", row_number),
            "height": parse_nonnegative_int(row["height"], "height", row_number),
            "mode": row["mode"].strip(),
            "file_size_bytes": parse_nonnegative_int(
                row["file_size_bytes"], "file_size_bytes", row_number
            ),
        }
        declared_cross_class = parse_bool(row["cross_class"], "cross_class", row_number)
        declared_train_test = parse_bool(
            row["train_test_leakage"], "train_test_leakage", row_number
        )

        group = groups.setdefault(
            group_id,
            {
                "group_id": group_id,
                "pixel_sha256": pixel_sha256,
                "declared_group_size": group_size,
                "declared_cross_class": declared_cross_class,
                "declared_train_test_leakage": declared_train_test,
                "members": [],
            },
        )
        if (
            group["pixel_sha256"] != pixel_sha256
            or group["declared_group_size"] != group_size
            or group["declared_cross_class"] != declared_cross_class
            or group["declared_train_test_leakage"] != declared_train_test
        ):
            raise InputSchemaError(f"Row {row_number}: inconsistent values within exact group {group_id}.")
        group["members"].append(member)

    validated_groups: list[JsonDict] = []
    for group in groups.values():
        members = sorted(group["members"], key=lambda item: item["path"])
        if len(members) != group["declared_group_size"]:
            raise InputSchemaError(
                f"Exact group {group['group_id']} declares {group['declared_group_size']} members "
                f"but contains {len(members)} CSV rows."
            )
        splits = sorted({member["split"] for member in members})
        classes = sorted({member["class_name"] for member in members})
        cross_class = len(classes) > 1
        train_test_leakage = "Training" in splits and "Testing" in splits
        if cross_class != group["declared_cross_class"]:
            raise InputSchemaError(f"Exact group {group['group_id']} has inconsistent cross_class value.")
        if train_test_leakage != group["declared_train_test_leakage"]:
            raise InputSchemaError(
                f"Exact group {group['group_id']} has inconsistent train_test_leakage value."
            )
        validated_groups.append(
            {
                "group_id": group["group_id"],
                "pixel_sha256": group["pixel_sha256"],
                "member_count": len(members),
                "members": members,
                "splits": splits,
                "classes": classes,
                "cross_class": cross_class,
                "train_test_leakage": train_test_leakage,
            }
        )
    return sorted(validated_groups, key=lambda item: item["group_id"])


def parse_near_candidates(rows: Iterable[dict[str, str]]) -> list[JsonDict]:
    """Validate pHash candidate rows while retaining their candidate-only status."""
    candidates: list[JsonDict] = []
    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()

    for row_number, row in enumerate(rows, start=2):
        candidate_id = row["candidate_id"].strip()
        if not candidate_id or candidate_id in seen_ids:
            raise InputSchemaError(f"Row {row_number}: candidate_id is missing or duplicated.")
        seen_ids.add(candidate_id)
        path_a = validate_relative_image_path(row["path_a"].strip(), "path_a", row_number)
        path_b = validate_relative_image_path(row["path_b"].strip(), "path_b", row_number)
        if path_a == path_b:
            raise InputSchemaError(f"Row {row_number}: a near-duplicate pair must contain two paths.")
        pair_key = tuple(sorted((path_a, path_b)))
        if pair_key in seen_pairs:
            raise InputSchemaError(f"Row {row_number}: duplicate near-duplicate candidate pair.")
        seen_pairs.add(pair_key)

        hamming_distance = parse_nonnegative_int(
            row["hamming_distance"], "hamming_distance", row_number
        )
        if hamming_distance > 64:
            raise InputSchemaError(f"Row {row_number}: hamming_distance must not exceed 64.")
        similarity = parse_float(row["similarity"], "similarity", row_number)
        expected_similarity = 1 - hamming_distance / 64
        if abs(similarity - expected_similarity) > 0.00001:
            raise InputSchemaError(f"Row {row_number}: similarity does not match hamming_distance.")

        split_a = row["split_a"].strip()
        split_b = row["split_b"].strip()
        class_a = row["class_a"].strip()
        class_b = row["class_b"].strip()
        if not all((split_a, split_b, class_a, class_b)):
            raise InputSchemaError(f"Row {row_number}: split and class fields must be non-empty.")
        cross_class = parse_bool(row["cross_class"], "cross_class", row_number)
        train_test_candidate = parse_bool(
            row["train_test_candidate"], "train_test_candidate", row_number
        )
        if cross_class != (class_a != class_b):
            raise InputSchemaError(f"Row {row_number}: cross_class does not match class labels.")
        if train_test_candidate != ({split_a, split_b} == {"Training", "Testing"}):
            raise InputSchemaError(
                f"Row {row_number}: train_test_candidate does not match split labels."
            )
        if row["pixel_sha256_a"].strip().lower() == row["pixel_sha256_b"].strip().lower():
            raise InputSchemaError(
                f"Row {row_number}: exact duplicate pair must not appear in near-duplicate candidates."
            )
        try:
            int(row["phash_a"].strip(), 16)
            int(row["phash_b"].strip(), 16)
        except ValueError as exception:
            raise InputSchemaError(f"Row {row_number}: pHash values must be hexadecimal.") from exception

        candidates.append(
            {
                "candidate_id": candidate_id,
                "path_a": path_a,
                "split_a": split_a,
                "class_a": class_a,
                "path_b": path_b,
                "split_b": split_b,
                "class_b": class_b,
                "hamming_distance": hamming_distance,
                "similarity": similarity,
                "cross_class": cross_class,
                "train_test_candidate": train_test_candidate,
            }
        )
    return sorted(
        candidates,
        key=lambda item: (item["hamming_distance"], item["path_a"], item["path_b"]),
    )


def verify_report_counts(
    quality: JsonDict,
    exact_groups: list[JsonDict],
    near_candidates: list[JsonDict],
) -> None:
    """Refuse to combine JSON and CSV files whose reported totals disagree."""
    exact_reported = quality["exact_reported"]
    near_reported = quality["near_reported"]
    exact_row_count = sum(group["member_count"] for group in exact_groups)
    exact_train_test_count = sum(group["train_test_leakage"] for group in exact_groups)
    exact_cross_class_count = sum(group["cross_class"] for group in exact_groups)
    checks = {
        "group_count": len(exact_groups),
        "duplicate_image_count": exact_row_count,
        "train_test_leakage_group_count": exact_train_test_count,
        "cross_class_group_count": exact_cross_class_count,
    }
    for key, calculated in checks.items():
        if exact_reported[key] != calculated:
            raise InputSchemaError(
                f"Quality report exact_duplicates.{key} ({exact_reported[key]}) does not match CSV ({calculated})."
            )

    near_checks = {
        "candidate_count": len(near_candidates),
        "train_test_candidate_count": sum(
            candidate["train_test_candidate"] for candidate in near_candidates
        ),
        "cross_class_candidate_count": sum(
            candidate["cross_class"] for candidate in near_candidates
        ),
    }
    for key, calculated in near_checks.items():
        if near_reported[key] != calculated:
            raise InputSchemaError(
                f"Quality report near_duplicates.{key} ({near_reported[key]}) does not match CSV ({calculated})."
            )


def calculate_exact_metrics(
    groups: Iterable[JsonDict],
    expected_classes: Iterable[str],
) -> JsonDict:
    """Quantify group sizes, redundant copies, classes, and split membership."""
    group_list = list(groups)
    size_distribution = Counter(group["member_count"] for group in group_list)
    class_member_counts = Counter()
    class_group_ids: dict[str, set[str]] = defaultdict(set)
    split_member_counts = Counter()
    split_group_ids: dict[str, set[str]] = defaultdict(set)

    for group in group_list:
        for member in group["members"]:
            class_member_counts[member["class_name"]] += 1
            class_group_ids[member["class_name"]].add(group["group_id"])
            split_member_counts[member["split"]] += 1
            split_group_ids[member["split"]].add(group["group_id"])

    all_classes = sorted(set(expected_classes) | set(class_member_counts), key=str.casefold)
    all_splits = ["Training", "Testing"] + sorted(
        split for split in split_member_counts if split not in {"Training", "Testing"}
    )
    return {
        "group_count": len(group_list),
        "images_in_duplicate_groups": sum(group["member_count"] for group in group_list),
        "additional_images_due_to_duplicates": sum(group["member_count"] - 1 for group in group_list),
        "group_size_distribution": [
            {"group_size": size, "group_count": count}
            for size, count in sorted(size_distribution.items())
        ],
        "by_class": [
            {
                "class_name": class_name,
                "images_in_duplicate_groups": class_member_counts[class_name],
                "duplicate_group_memberships": len(class_group_ids[class_name]),
            }
            for class_name in all_classes
        ],
        "by_split": [
            {
                "split": split,
                "images_in_duplicate_groups": split_member_counts[split],
                "duplicate_group_memberships": len(split_group_ids[split]),
            }
            for split in all_splits
        ],
    }


def calculate_leakage_metrics(groups: Iterable[JsonDict], quality: JsonDict) -> JsonDict:
    """Quantify exact duplicate groups that span Training and Testing."""
    leakage_groups = [group for group in groups if group["train_test_leakage"]]
    training_members = [
        member
        for group in leakage_groups
        for member in group["members"]
        if member["split"] == "Training"
    ]
    testing_members = [
        member
        for group in leakage_groups
        for member in group["members"]
        if member["split"] == "Testing"
    ]
    testing_counts = quality["testing_counts"]
    class_group_ids: dict[str, set[str]] = defaultdict(set)
    training_by_class = Counter(member["class_name"] for member in training_members)
    testing_by_class = Counter(member["class_name"] for member in testing_members)
    for group in leakage_groups:
        for member in group["members"]:
            class_group_ids[member["class_name"]].add(group["group_id"])

    classes = sorted(set(testing_counts) | set(training_by_class) | set(testing_by_class), key=str.casefold)
    per_class = []
    for class_name in classes:
        denominator = testing_counts.get(class_name, 0)
        testing_leakage_images = testing_by_class[class_name]
        if denominator == 0 and testing_leakage_images:
            ratio: float | None = None
        else:
            ratio = round(testing_leakage_images / denominator * 100, 6) if denominator else 0.0
        per_class.append(
            {
                "class_name": class_name,
                "leakage_group_memberships": len(class_group_ids[class_name]),
                "training_leakage_images": training_by_class[class_name],
                "testing_leakage_images": testing_leakage_images,
                "testing_images_total": denominator,
                "testing_leakage_percentage": ratio,
            }
        )

    testing_total = quality["testing_total"]
    affected_testing = len({member["path"] for member in testing_members})
    overall_ratio = round(affected_testing / testing_total * 100, 6) if testing_total else 0.0
    return {
        "exact_train_test_leakage_group_count": len(leakage_groups),
        "training_images_in_leakage_groups": len({member["path"] for member in training_members}),
        "testing_images_in_leakage_groups": affected_testing,
        "testing_images_total": testing_total,
        "testing_images_affected_percentage": overall_ratio,
        "per_class": per_class,
        "leakage_groups": [
            {
                "group_id": group["group_id"],
                "pixel_sha256": group["pixel_sha256"],
                "member_count": group["member_count"],
                "classes": group["classes"],
                "training_image_count": sum(
                    member["split"] == "Training" for member in group["members"]
                ),
                "testing_image_count": sum(
                    member["split"] == "Testing" for member in group["members"]
                ),
            }
            for group in leakage_groups
        ],
    }


def calculate_near_metrics(candidates: Iterable[JsonDict], search_complete: bool) -> JsonDict:
    """Summarize pHash candidate evidence without treating it as confirmed duplication."""
    candidate_list = list(candidates)
    distance_distribution = Counter(
        candidate["hamming_distance"] for candidate in candidate_list
    )
    return {
        "candidate_count": len(candidate_list),
        "candidate_search_complete": search_complete,
        "hamming_distance_distribution": [
            {"hamming_distance": distance, "candidate_count": count}
            for distance, count in sorted(distance_distribution.items())
        ],
        "train_test_candidate_count": sum(
            candidate["train_test_candidate"] for candidate in candidate_list
        ),
        "cross_class_candidate_count": sum(
            candidate["cross_class"] for candidate in candidate_list
        ),
        "interpretation": "pHash matches are human-review candidates, not confirmed duplicates or label errors.",
    }


def save_figure(figure: Any, path: Path) -> None:
    """Write one PNG atomically under reports/figures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    figure.tight_layout()
    figure.savefig(temporary, format="png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    temporary.replace(path)


def save_placeholder(path: Path, title: str, message: str) -> None:
    """Create a valid PNG when an input category has no rows."""
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.axis("off")
    axis.set_title(title, fontweight="bold")
    axis.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    save_figure(figure, path)


def create_class_split_figure(quality: JsonDict, path: Path) -> None:
    """Render source Training/Testing image counts by class."""
    training = quality["training_counts"]
    testing = quality["testing_counts"]
    classes = sorted(set(training) | set(testing), key=str.casefold)
    if not classes:
        save_placeholder(path, "Class split distribution", "No Training or Testing classes were supplied.")
        return
    positions = list(range(len(classes)))
    width = 0.38
    figure, axis = plt.subplots(figsize=(max(9, len(classes) * 1.5), 5))
    axis.bar(
        [position - width / 2 for position in positions],
        [training.get(class_name, 0) for class_name in classes],
        width,
        label="Training",
        color="#3178c6",
    )
    axis.bar(
        [position + width / 2 for position in positions],
        [testing.get(class_name, 0) for class_name in classes],
        width,
        label="Testing",
        color="#e6812f",
    )
    axis.set_xticks(positions, classes, rotation=25, ha="right")
    axis.set_ylabel("JPEG image count")
    axis.set_title("Classification image distribution by split and class", fontweight="bold")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, path)


def create_group_size_figure(exact: JsonDict, path: Path) -> None:
    """Render exact-duplicate group-size frequencies."""
    rows = exact["group_size_distribution"]
    if not rows:
        save_placeholder(path, "Exact duplicate group sizes", "No exact duplicate groups were found.")
        return
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.bar(
        [str(row["group_size"]) for row in rows],
        [row["group_count"] for row in rows],
        color="#7658a6",
    )
    axis.set_xlabel("Images per exact duplicate group")
    axis.set_ylabel("Group count")
    axis.set_title("Exact duplicate group-size distribution", fontweight="bold")
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, path)


def create_class_duplicate_figure(exact: JsonDict, path: Path) -> None:
    """Render class-level exact-duplicate member counts."""
    rows = exact["by_class"]
    if not rows:
        save_placeholder(path, "Exact duplicate images by class", "No exact duplicate groups were found.")
        return
    figure, axis = plt.subplots(figsize=(max(9, len(rows) * 1.5), 4.5))
    axis.bar(
        [row["class_name"] for row in rows],
        [row["images_in_duplicate_groups"] for row in rows],
        color="#c95f5f",
    )
    axis.set_ylabel("Images in exact duplicate groups")
    axis.set_title("Exact duplicate images by class", fontweight="bold")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, path)


def create_leakage_rate_figure(leakage: JsonDict, path: Path) -> None:
    """Render Testing leakage percentage by class from exact-duplicate evidence."""
    rows = leakage["per_class"]
    if not rows:
        save_placeholder(path, "Testing leakage rate by class", "No class-level leakage data is available.")
        return
    values = [row["testing_leakage_percentage"] or 0.0 for row in rows]
    figure, axis = plt.subplots(figsize=(9, max(4, len(rows) * 0.8)))
    axis.barh([row["class_name"] for row in rows], values, color="#d28436")
    axis.set_xlabel("Testing images affected by exact leakage (%)")
    axis.set_title("Exact Train/Test leakage rate by class", fontweight="bold")
    axis.grid(axis="x", alpha=0.25)
    save_figure(figure, path)


def create_hamming_figure(near: JsonDict, path: Path) -> None:
    """Render the pHash Hamming-distance distribution for review candidates."""
    rows = near["hamming_distance_distribution"]
    if not rows:
        save_placeholder(path, "pHash Hamming-distance distribution", "No near-duplicate candidates were found.")
        return
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.bar(
        [str(row["hamming_distance"]) for row in rows],
        [row["candidate_count"] for row in rows],
        color="#4d9b92",
    )
    axis.set_xlabel("pHash Hamming distance")
    axis.set_ylabel("Candidate pair count")
    axis.set_title("Near-duplicate candidate distance distribution", fontweight="bold")
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, path)


def safe_image_path(relative_path: str) -> Path | None:
    """Map a validated CSV path to a source image path without traversal."""
    relative = PurePosixPath(relative_path)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        return None
    candidate = DATA_ROOT.joinpath(*relative.parts)
    return candidate if is_within(DATA_ROOT, candidate) else None


def render_gallery_image(axis: Any, relative_path: str, split: str, class_name: str) -> bool:
    """Render a read-only thumbnail, or mark a missing/unreadable source image."""
    image_path = safe_image_path(relative_path)
    try:
        if image_path is None or not image_path.is_file():
            raise FileNotFoundError(relative_path)
        with Image.open(image_path) as opened_image:
            opened_image.load()
            image = ImageOps.exif_transpose(opened_image).convert("RGB")
            image.thumbnail((420, 300))
            axis.imshow(image)
        axis.set_title(f"{split} / {class_name}\n{relative_path}", fontsize=8)
        axis.axis("off")
        return True
    except Exception as exception:
        axis.text(
            0.5,
            0.5,
            f"Thumbnail unavailable\n{exception.__class__.__name__}",
            ha="center",
            va="center",
        )
        axis.set_title(relative_path, fontsize=8)
        axis.axis("off")
        return False


def create_pair_gallery(
    pairs: list[JsonDict],
    path: Path,
    title: str,
    max_pairs: int,
) -> int:
    """Render a bounded two-image-per-row gallery and return thumbnail failures."""
    selected = pairs[:max_pairs]
    if not selected:
        save_placeholder(path, title, "No candidate pairs were available for review.")
        return 0

    figure, axes = plt.subplots(len(selected), 2, figsize=(12, max(4, len(selected) * 4)))
    if len(selected) == 1:
        axes = [axes]
    failures = 0
    for row_axes, pair in zip(axes, selected):
        failures += not render_gallery_image(
            row_axes[0], pair["path_a"], pair["split_a"], pair["class_a"]
        )
        failures += not render_gallery_image(
            row_axes[1], pair["path_b"], pair["split_b"], pair["class_b"]
        )
        row_axes[0].set_xlabel(pair["label"], fontsize=8)
    figure.suptitle(title, fontweight="bold", y=1.01)
    save_figure(figure, path)
    return failures


def select_exact_gallery_pairs(groups: Iterable[JsonDict]) -> list[JsonDict]:
    """Prioritize exact groups that span Training and Testing for visual review."""
    pairs: list[JsonDict] = []
    ordered = sorted(
        groups,
        key=lambda group: (
            not group["train_test_leakage"],
            not group["cross_class"],
            -group["member_count"],
            group["group_id"],
        ),
    )
    for group in ordered:
        members = group["members"]
        training = next((member for member in members if member["split"] == "Training"), None)
        testing = next((member for member in members if member["split"] == "Testing"), None)
        if training is not None and testing is not None:
            left, right = training, testing
        else:
            left, right = members[0], members[1]
        pairs.append(
            {
                "label": (
                    f"{group['group_id']} | SHA-256 {group['pixel_sha256'][:12]}… | "
                    f"train/test leakage={group['train_test_leakage']}"
                ),
                "path_a": left["path"],
                "split_a": left["split"],
                "class_a": left["class_name"],
                "path_b": right["path"],
                "split_b": right["split"],
                "class_b": right["class_name"],
            }
        )
    return pairs


def select_near_gallery_pairs(candidates: Iterable[JsonDict]) -> list[JsonDict]:
    """Prioritize cross-split, low-distance pHash candidates for human review."""
    pairs: list[JsonDict] = []
    ordered = sorted(
        candidates,
        key=lambda candidate: (
            not candidate["train_test_candidate"],
            candidate["hamming_distance"],
            not candidate["cross_class"],
            candidate["candidate_id"],
        ),
    )
    for candidate in ordered:
        pairs.append(
            {
                "label": (
                    f"{candidate['candidate_id']} | pHash distance={candidate['hamming_distance']} | "
                    f"similarity={candidate['similarity']:.3f} | review candidate only"
                ),
                "path_a": candidate["path_a"],
                "split_a": candidate["split_a"],
                "class_a": candidate["class_a"],
                "path_b": candidate["path_b"],
                "split_b": candidate["split_b"],
                "class_b": candidate["class_b"],
            }
        )
    return pairs


def create_figures(
    quality: JsonDict,
    exact: JsonDict,
    leakage: JsonDict,
    near: JsonDict,
    exact_groups: list[JsonDict],
    near_candidates: list[JsonDict],
    max_gallery_pairs: int,
    report: JsonDict,
) -> JsonDict:
    """Create all requested charts and bounded MRI comparison galleries."""
    paths = {
        "class_split_distribution": FIGURES_DIR / "leakage_class_split_distribution.png",
        "exact_group_size_distribution": FIGURES_DIR / "leakage_exact_group_size_distribution.png",
        "class_exact_duplicates": FIGURES_DIR / "leakage_class_exact_duplicates.png",
        "class_train_test_leakage_rate": FIGURES_DIR / "leakage_class_train_test_rate.png",
        "phash_hamming_distribution": FIGURES_DIR / "leakage_phash_hamming_distribution.png",
        "exact_duplicate_gallery": FIGURES_DIR / "leakage_exact_duplicate_gallery.png",
        "near_duplicate_gallery": FIGURES_DIR / "leakage_near_duplicate_gallery.png",
    }
    generators = {
        "class_split_distribution": lambda: create_class_split_figure(
            quality, paths["class_split_distribution"]
        ),
        "exact_group_size_distribution": lambda: create_group_size_figure(
            exact, paths["exact_group_size_distribution"]
        ),
        "class_exact_duplicates": lambda: create_class_duplicate_figure(
            exact, paths["class_exact_duplicates"]
        ),
        "class_train_test_leakage_rate": lambda: create_leakage_rate_figure(
            leakage, paths["class_train_test_leakage_rate"]
        ),
        "phash_hamming_distribution": lambda: create_hamming_figure(
            near, paths["phash_hamming_distribution"]
        ),
    }
    generated: JsonDict = {}
    for name, generator in generators.items():
        try:
            generator()
            generated[name] = project_relative(paths[name])
        except Exception as exception:
            add_error(
                report,
                "Generate visualization",
                f"Could not create {name}.",
                path=paths[name],
                exception=exception,
            )

    gallery_specs = {
        "exact_duplicate_gallery": (
            select_exact_gallery_pairs(exact_groups),
            "Representative exact duplicate comparison gallery",
        ),
        "near_duplicate_gallery": (
            select_near_gallery_pairs(near_candidates),
            "Representative pHash near-duplicate candidate gallery",
        ),
    }
    for name, (pairs, title) in gallery_specs.items():
        try:
            failures = create_pair_gallery(pairs, paths[name], title, max_gallery_pairs)
            generated[name] = project_relative(paths[name])
            if failures:
                add_anomaly(
                    report,
                    "gallery_source_images_unavailable",
                    "Some representative gallery source images could not be opened.",
                    gallery=name,
                    image_count=failures,
                )
        except Exception as exception:
            add_error(
                report,
                "Generate duplicate gallery",
                f"Could not create {name}.",
                path=paths[name],
                exception=exception,
            )
    return generated


def write_json(path: Path, report: JsonDict) -> None:
    """Write the leakage report atomically without touching input artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temporary.replace(path)


def new_report(
    quality_path: Path,
    exact_path: Path,
    near_path: Path,
    output_path: Path,
) -> JsonDict:
    """Create a report envelope that never contains assumed analysis results."""
    return {
        "schema_version": "1.0",
        "analysis_status": "invalid_input",
        "generated_at_utc": utc_now(),
        "inputs": {
            "quality_report": project_relative(quality_path),
            "exact_duplicates_csv": project_relative(exact_path),
            "near_duplicates_csv": project_relative(near_path),
            "output_report": project_relative(output_path),
        },
        "execution_scope": {
            "sagemaker_only": True,
            "expected_project_root": str(EXPECTED_SAGEMAKER_PROJECT_ROOT),
            "s3_access_performed": False,
            "input_artifacts_read_only": True,
            "source_mri_images_modified_or_deleted": False,
            "training_testing_folders_modified": False,
            "new_data_split_created": False,
            "model_training_performed": False,
        },
        "input_artifact_metadata": {},
        "validation": {},
        "exact_duplicate_analysis": None,
        "train_test_leakage_analysis": None,
        "near_duplicate_analysis": None,
        "outputs": {},
        "limitations": [
            "Exact duplicate findings use the producer's decoded-pixel SHA-256 definition; they are not raw JPEG-byte checksums.",
            "pHash results are review candidates only. They do not confirm duplicate identity, data leakage, or a label error.",
            "These artifacts contain no patient, study, or acquisition identifiers, so patient-level independence cannot be assessed.",
            "The JSON report and CSV inputs can be cross-checked for counts but cannot prove they were generated in the same prior run.",
        ],
        "errors": [],
        "anomalies": [],
    }


def build_report(
    quality_path: Path,
    exact_path: Path,
    near_path: Path,
    output_path: Path,
    max_gallery_pairs: int,
) -> JsonDict:
    """Validate artifact compatibility, calculate metrics, and create review figures."""
    report = new_report(quality_path, exact_path, near_path, output_path)
    try:
        report["input_artifact_metadata"] = {
            "quality_report": artifact_metadata(quality_path),
            "exact_duplicates_csv": artifact_metadata(exact_path),
            "near_duplicates_csv": artifact_metadata(near_path),
        }
        quality_payload = read_json(quality_path)
        quality = validate_quality_report(quality_payload)
        exact_rows = read_csv_rows(exact_path, REQUIRED_EXACT_COLUMNS, "Exact duplicate")
        near_rows = read_csv_rows(near_path, REQUIRED_NEAR_COLUMNS, "Near duplicate")
        exact_groups = parse_exact_groups(exact_rows)
        near_candidates = parse_near_candidates(near_rows)
        verify_report_counts(quality, exact_groups, near_candidates)
    except (
        OSError,
        json.JSONDecodeError,
        csv.Error,
        InputSchemaError,
        KeyError,
        TypeError,
        AttributeError,
    ) as exception:
        add_error(
            report,
            "Validate quality-audit artifacts",
            "Input artifacts are absent, malformed, or inconsistent. No quantitative analysis was calculated.",
            exception=exception,
        )
        report["validation"] = {"status": "failed"}
        report["completed_at_utc"] = utc_now()
        return report

    exact = calculate_exact_metrics(
        exact_groups,
        set(quality["training_counts"]) | set(quality["testing_counts"]),
    )
    leakage = calculate_leakage_metrics(exact_groups, quality)
    near = calculate_near_metrics(near_candidates, quality["candidate_search_complete"])
    report["validation"] = {
        "status": "passed",
        "quality_report_schema_version": "1.0",
        "exact_csv_row_count": sum(group["member_count"] for group in exact_groups),
        "near_csv_row_count": len(near_candidates),
        "near_candidate_search_complete": quality["candidate_search_complete"],
    }
    report["exact_duplicate_analysis"] = exact
    report["train_test_leakage_analysis"] = leakage
    report["near_duplicate_analysis"] = near

    if not quality["candidate_search_complete"]:
        add_anomaly(
            report,
            "near_duplicate_search_incomplete",
            "The source quality audit reached a near-duplicate safety cap; candidate metrics are incomplete.",
        )
    if any(row["testing_leakage_percentage"] is None for row in leakage["per_class"]):
        add_anomaly(
            report,
            "missing_testing_class_denominator",
            "A leakage class appears in exact CSVs but has no Testing denominator in the quality report.",
        )

    report["outputs"]["figures"] = create_figures(
        quality=quality,
        exact=exact,
        leakage=leakage,
        near=near,
        exact_groups=exact_groups,
        near_candidates=near_candidates,
        max_gallery_pairs=max_gallery_pairs,
        report=report,
    )
    report["analysis_status"] = "complete_with_warnings" if report["errors"] or report["anomalies"] else "complete"
    report["completed_at_utc"] = utc_now()
    return report


def print_terminal_summary(report: JsonDict, output_path: Path) -> None:
    """Print an evidence-focused summary after a SageMaker execution."""
    print("NeuroScope AI Duplicate and Leakage Analysis")
    print(f"Analysis status: {report['analysis_status']}")
    if report["analysis_status"] != "invalid_input":
        exact = report["exact_duplicate_analysis"]
        leakage = report["train_test_leakage_analysis"]
        near = report["near_duplicate_analysis"]
        print(f"Exact duplicate groups: {exact['group_count']}")
        print(f"Additional images from exact duplicates: {exact['additional_images_due_to_duplicates']}")
        print(f"Exact Train/Test leakage groups: {leakage['exact_train_test_leakage_group_count']}")
        print(
            "Testing images affected by exact leakage: "
            f"{leakage['testing_images_in_leakage_groups']} "
            f"({leakage['testing_images_affected_percentage']}%)"
        )
        print(
            f"Near-duplicate candidates: {near['candidate_count']} "
            f"(complete search: {near['candidate_search_complete']})"
        )
    if report["errors"]:
        print(f"Errors: {len(report['errors'])}")
    if report["anomalies"]:
        print(f"Findings requiring review: {len(report['anomalies'])}")
    print(f"JSON report: {output_path}")


def main(argv: list[str] | None = None) -> int:
    """Run the SageMaker-only artifact analysis without generating any source data."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        ensure_sagemaker_runtime()
        quality_path, exact_path, near_path, output_path = validate_arguments(args)
    except (RuntimeError, ValueError) as exception:
        LOGGER.error("Local safety check failed: %s", exception)
        return 2

    report = build_report(
        quality_path=quality_path,
        exact_path=exact_path,
        near_path=near_path,
        output_path=output_path,
        max_gallery_pairs=args.max_gallery_pairs,
    )
    try:
        write_json(output_path, report)
    except OSError as exception:
        LOGGER.error("Could not write leakage-analysis report: %s", exception)
        return 2

    print_terminal_summary(report, output_path)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
