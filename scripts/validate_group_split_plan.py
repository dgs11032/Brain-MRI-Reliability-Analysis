#!/usr/bin/env python3
"""Validate a proposed Classification canonical-group split plan without changing data.

This validator reads only reports and manifests produced by
plan_group_stratified_split.py. It confirms exact-SHA group disjointness and
class/split targets before a separate, explicitly approved training workflow
may consume the canonical split manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SAGEMAKER_PROJECT_ROOT = Path("/home/sagemaker-user/NeuroScope-AI")
REPORTS_DIR = PROJECT_ROOT / "reports"
SOURCE_MANIFEST_PATH = REPORTS_DIR / "classification_source_manifest.csv"
SPLIT_MANIFEST_PATH = REPORTS_DIR / "classification_group_split_plan.csv"
PLAN_REPORT_PATH = REPORTS_DIR / "group_split_plan_report.json"
VALIDATION_REPORT_PATH = REPORTS_DIR / "group_split_validation_report.json"
SPLITS = {"Train", "Validation", "Test"}
SAGEMAKER_ENVIRONMENT_MARKERS = (
    "SAGEMAKER_APP_TYPE",
    "SAGEMAKER_INTERNAL_IMAGE_URI",
    "SAGEMAKER_SPACE_NAME",
    "SAGEMAKER_DOMAIN_ID",
    "SAGEMAKER_REGION",
    "SM_CURRENT_HOST",
)
SOURCE_COLUMNS = {
    "source_path",
    "class_name",
    "source_split_provenance",
    "pixel_sha256",
    "group_id",
    "group_size",
    "is_exact_duplicate_group",
    "canonical_source_path",
    "is_canonical",
    "proposed_split",
    "include_in_training_manifest",
    "exclusion_reason",
    "manual_review_status",
}
SPLIT_COLUMNS = {
    "canonical_source_path",
    "class_name",
    "pixel_sha256",
    "group_id",
    "group_size",
    "is_exact_duplicate_group",
    "proposed_split",
    "split_seed",
    "manifest_status",
}
LOGGER = logging.getLogger("neuroscope.group_split_validation")

JsonDict = dict[str, Any]


class ValidationError(ValueError):
    """Raised when a split plan cannot be approved for downstream use."""


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse paths without reading manifests or source images."""
    parser = argparse.ArgumentParser(
        description="Validate a SageMaker-only proposed group-stratified Classification split plan."
    )
    parser.add_argument("--source-manifest", type=Path, default=SOURCE_MANIFEST_PATH)
    parser.add_argument("--split-manifest", type=Path, default=SPLIT_MANIFEST_PATH)
    parser.add_argument("--plan-report", type=Path, default=PLAN_REPORT_PATH)
    parser.add_argument("--output", type=Path, default=VALIDATION_REPORT_PATH)
    parser.add_argument(
        "--overwrite-validation-output",
        action="store_true",
        help="Allow replacement of a prior validation report only.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Configure terminal-only diagnostics."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def is_within(root: Path, candidate: Path) -> bool:
    """Check project containment after resolving path components."""
    root = root.resolve()
    candidate = candidate.resolve()
    return candidate == root or root in candidate.parents


def project_relative(path: Path) -> str:
    """Make report paths portable across SageMaker environments."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def ensure_sagemaker_runtime() -> None:
    """Require the approved SageMaker project clone before opening manifests."""
    if PROJECT_ROOT.resolve() != EXPECTED_SAGEMAKER_PROJECT_ROOT.resolve():
        raise RuntimeError(
            "This validator may only run from "
            f"{EXPECTED_SAGEMAKER_PROJECT_ROOT}; detected {PROJECT_ROOT.resolve()}."
        )
    has_marker = any(os.environ.get(name) for name in SAGEMAKER_ENVIRONMENT_MARKERS)
    if not has_marker and not Path("/opt/ml").exists():
        raise RuntimeError("SageMaker runtime markers were not found.")


def resolve_project_path(path: Path, *, must_exist: bool) -> Path:
    """Resolve a required file below the project root."""
    candidate = path.expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if not is_within(PROJECT_ROOT, resolved):
        raise ValidationError(f"Path is outside the project: {path}")
    if must_exist and (not resolved.exists() or not resolved.is_file()):
        raise ValidationError(f"Required file does not exist: {resolved}")
    return resolved


def validate_arguments(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    """Validate input/output safety before validation starts."""
    source = resolve_project_path(args.source_manifest, must_exist=True)
    split = resolve_project_path(args.split_manifest, must_exist=True)
    plan = resolve_project_path(args.plan_report, must_exist=True)
    output = resolve_project_path(args.output, must_exist=False)
    if output in {source, split, plan}:
        raise ValidationError("Validation output must not overwrite an input manifest or report.")
    if not is_within(REPORTS_DIR, output):
        raise ValidationError("Validation report must be written below reports/.")
    if output.exists() and not args.overwrite_validation_output:
        raise ValidationError(
            f"Refusing to overwrite existing validation report: {project_relative(output)}"
        )
    return source, split, plan, output


def sha256_file(path: Path) -> str:
    """Hash a manifest/report for validation provenance."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_json_object(path: Path) -> JsonDict:
    """Read a JSON object without modifying the input report."""
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict):
        raise ValidationError("Plan report must be a JSON object.")
    return payload


def read_csv_rows(path: Path, required: set[str], label: str) -> list[dict[str, str]]:
    """Read a CSV only after checking all required manifest columns."""
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValidationError(f"{label} is missing required columns: {', '.join(missing)}")
        return list(reader)


def parse_bool(value: str, field: str, row_number: int) -> bool:
    """Parse explicit CSV booleans."""
    normalized = (value or "").strip().casefold()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValidationError(f"Row {row_number}: {field} must be true or false.")


def parse_positive_int(value: str, field: str, row_number: int) -> int:
    """Parse a strictly positive manifest integer."""
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exception:
        raise ValidationError(f"Row {row_number}: {field} must be an integer.") from exception
    if parsed < 1:
        raise ValidationError(f"Row {row_number}: {field} must be positive.")
    return parsed


def require_mapping(value: Any, field: str) -> dict[str, Any]:
    """Validate one required JSON mapping."""
    if not isinstance(value, dict):
        raise ValidationError(f"{field} must be a JSON object.")
    return value


def parse_targets(plan_report: JsonDict) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """Read expected global and per-class targets from the plan report."""
    if plan_report.get("schema_version") != "1.0":
        raise ValidationError("Unsupported group split plan schema_version.")
    if plan_report.get("plan_status") != "proposed_requires_validation":
        raise ValidationError("Plan report does not have proposed_requires_validation status.")
    split_targets = require_mapping(plan_report.get("split_targets"), "split_targets")
    global_targets = require_mapping(split_targets.get("global"), "split_targets.global")
    class_targets = require_mapping(split_targets.get("by_class"), "split_targets.by_class")
    parsed_global: dict[str, int] = {}
    for split in SPLITS:
        value = global_targets.get(split)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValidationError(f"split_targets.global.{split} must be a non-negative integer.")
        parsed_global[split] = value
    parsed_class: dict[str, dict[str, int]] = {}
    for class_name, values in class_targets.items():
        mapping = require_mapping(values, f"split_targets.by_class.{class_name}")
        parsed_class[class_name] = {}
        for split in SPLITS:
            value = mapping.get(split)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValidationError(
                    f"split_targets.by_class.{class_name}.{split} must be a non-negative integer."
                )
            parsed_class[class_name][split] = value
    return parsed_global, parsed_class


def parse_canonicalization_expectations(plan_report: JsonDict) -> JsonDict:
    """Read raw, canonical, and noncanonical counts declared by the plan."""
    canonicalization = require_mapping(plan_report.get("canonicalization"), "canonicalization")
    expected: JsonDict = {}
    for key in (
        "raw_image_count",
        "canonical_image_count",
        "noncanonical_exact_duplicate_count",
        "exact_duplicate_group_count",
    ):
        value = canonicalization.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValidationError(f"canonicalization.{key} must be a non-negative integer.")
        expected[key] = value
    return expected


def validate_manifest_rows(
    source_rows: Iterable[dict[str, str]],
    split_rows: Iterable[dict[str, str]],
    global_targets: dict[str, int],
    class_targets: dict[str, dict[str, int]],
    canonicalization_expectations: JsonDict,
) -> JsonDict:
    """Validate group disjointness, canonical selection, coverage, and targets."""
    source_rows = list(source_rows)
    split_rows = list(split_rows)
    groups: dict[str, JsonDict] = {}
    seen_source_paths: set[str] = set()

    for row_number, row in enumerate(source_rows, start=2):
        source_path = (row.get("source_path") or "").strip()
        group_id = (row.get("group_id") or "").strip()
        pixel_sha256 = (row.get("pixel_sha256") or "").strip().lower()
        class_name = (row.get("class_name") or "").strip()
        canonical_path = (row.get("canonical_source_path") or "").strip()
        proposed_split = (row.get("proposed_split") or "").strip()
        if not all((source_path, group_id, pixel_sha256, class_name, canonical_path)):
            raise ValidationError(f"Row {row_number}: required source manifest value is missing.")
        if source_path in seen_source_paths:
            raise ValidationError(f"Row {row_number}: source_path appears more than once.")
        seen_source_paths.add(source_path)
        if proposed_split not in SPLITS:
            raise ValidationError(f"Row {row_number}: invalid proposed_split {proposed_split}.")
        if len(pixel_sha256) != 64 or any(char not in "0123456789abcdef" for char in pixel_sha256):
            raise ValidationError(f"Row {row_number}: invalid pixel_sha256.")
        group_size = parse_positive_int(row.get("group_size") or "", "group_size", row_number)
        is_exact_duplicate_group = parse_bool(
            row.get("is_exact_duplicate_group") or "", "is_exact_duplicate_group", row_number
        )
        if is_exact_duplicate_group != (group_size > 1):
            raise ValidationError(
                f"Row {row_number}: exact-duplicate flag must agree with group_size."
            )
        is_canonical = parse_bool(row.get("is_canonical") or "", "is_canonical", row_number)
        included = parse_bool(
            row.get("include_in_training_manifest") or "", "include_in_training_manifest", row_number
        )
        if is_canonical != included:
            raise ValidationError(f"Row {row_number}: canonical and inclusion flags must match.")
        exclusion_reason = (row.get("exclusion_reason") or "").strip()
        if is_canonical and exclusion_reason:
            raise ValidationError(f"Row {row_number}: canonical row must not have an exclusion reason.")
        if not is_canonical and exclusion_reason != "exact_duplicate_noncanonical":
            raise ValidationError(f"Row {row_number}: noncanonical row must state exact_duplicate_noncanonical.")

        group = groups.setdefault(
            group_id,
            {
                "pixel_sha256": pixel_sha256,
                "class_name": class_name,
                "canonical_path": canonical_path,
                "group_size": group_size,
                "is_exact_duplicate_group": is_exact_duplicate_group,
                "proposed_split": proposed_split,
                "rows": [],
            },
        )
        if any(
            (
                group["pixel_sha256"] != pixel_sha256,
                group["class_name"] != class_name,
                group["canonical_path"] != canonical_path,
                group["group_size"] != group_size,
                group["is_exact_duplicate_group"] != is_exact_duplicate_group,
                group["proposed_split"] != proposed_split,
            )
        ):
            raise ValidationError(f"Row {row_number}: group {group_id} has inconsistent metadata or split.")
        group["rows"].append({"source_path": source_path, "is_canonical": is_canonical})

    canonical_by_group: dict[str, JsonDict] = {}
    for group_id, group in groups.items():
        if len(group["rows"]) != group["group_size"]:
            raise ValidationError(f"Group {group_id} row count differs from group_size.")
        canonical_rows = [row for row in group["rows"] if row["is_canonical"]]
        if len(canonical_rows) != 1:
            raise ValidationError(f"Group {group_id} must have exactly one canonical row.")
        if canonical_rows[0]["source_path"] != group["canonical_path"]:
            raise ValidationError(f"Group {group_id} canonical path does not point to its canonical row.")
        canonical_by_group[group_id] = group

    if len(source_rows) != canonicalization_expectations["raw_image_count"]:
        raise ValidationError("Source manifest row count does not match the plan's raw image count.")
    if len(canonical_by_group) != canonicalization_expectations["canonical_image_count"]:
        raise ValidationError("Canonical group count does not match the plan report.")
    if len(source_rows) - len(canonical_by_group) != canonicalization_expectations[
        "noncanonical_exact_duplicate_count"
    ]:
        raise ValidationError("Noncanonical duplicate count does not match the plan report.")
    exact_group_count = sum(
        group["is_exact_duplicate_group"] for group in canonical_by_group.values()
    )
    if exact_group_count != canonicalization_expectations["exact_duplicate_group_count"]:
        raise ValidationError("Exact duplicate group count does not match the plan report.")

    seen_plan_groups: set[str] = set()
    seen_canonical_paths: set[str] = set()
    actual_global = Counter()
    actual_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    for row_number, row in enumerate(split_rows, start=2):
        group_id = (row.get("group_id") or "").strip()
        split = (row.get("proposed_split") or "").strip()
        canonical_path = (row.get("canonical_source_path") or "").strip()
        class_name = (row.get("class_name") or "").strip()
        pixel_sha256 = (row.get("pixel_sha256") or "").strip().lower()
        group_size = parse_positive_int(row.get("group_size") or "", "group_size", row_number)
        is_exact_duplicate_group = parse_bool(
            row.get("is_exact_duplicate_group") or "", "is_exact_duplicate_group", row_number
        )
        if (row.get("manifest_status") or "").strip() != "proposed_requires_validation":
            raise ValidationError(f"Row {row_number}: invalid manifest_status.")
        if group_id in seen_plan_groups or canonical_path in seen_canonical_paths:
            raise ValidationError(f"Row {row_number}: duplicate canonical group or canonical path in split manifest.")
        seen_plan_groups.add(group_id)
        seen_canonical_paths.add(canonical_path)
        if split not in SPLITS:
            raise ValidationError(f"Row {row_number}: invalid split manifest split {split}.")
        group = canonical_by_group.get(group_id)
        if group is None:
            raise ValidationError(f"Row {row_number}: split manifest group is absent from source manifest.")
        if (
            group["canonical_path"] != canonical_path
            or group["class_name"] != class_name
            or group["pixel_sha256"] != pixel_sha256
            or group["group_size"] != group_size
            or group["is_exact_duplicate_group"] != is_exact_duplicate_group
            or group["proposed_split"] != split
        ):
            raise ValidationError(f"Row {row_number}: split manifest does not match source manifest group data.")
        actual_global[split] += 1
        actual_by_class[class_name][split] += 1

    if set(canonical_by_group) != seen_plan_groups:
        raise ValidationError("Split manifest does not contain every canonical group exactly once.")
    actual_global_by_split = {split: actual_global[split] for split in SPLITS}
    if actual_global_by_split != {split: global_targets[split] for split in SPLITS}:
        raise ValidationError("Actual global split counts do not equal plan targets.")
    if set(actual_by_class) != set(class_targets):
        raise ValidationError("Actual split classes do not equal plan target classes.")
    for class_name, targets in class_targets.items():
        actual = {split: actual_by_class[class_name][split] for split in SPLITS}
        if actual != targets:
            raise ValidationError(f"Class split counts do not match targets for {class_name}.")

    sha_to_split: dict[str, str] = {}
    for group in canonical_by_group.values():
        previous = sha_to_split.setdefault(group["pixel_sha256"], group["proposed_split"])
        if previous != group["proposed_split"]:
            raise ValidationError("The same exact SHA-256 appears in more than one split.")

    return {
        "source_manifest_rows": len(source_rows),
        "canonical_group_count": len(canonical_by_group),
        "exact_duplicate_group_count": exact_group_count,
        "canonical_training_rows": len(split_rows),
        "global_split_counts": {split: actual_global[split] for split in sorted(SPLITS)},
        "class_split_counts": {
            class_name: {split: actual_by_class[class_name][split] for split in sorted(SPLITS)}
            for class_name in sorted(actual_by_class, key=str.casefold)
        },
        "exact_group_disjointness": "passed",
        "exact_sha_disjointness": "passed",
        "canonical_coverage": "passed",
    }


def build_validation_report(source_path: Path, split_path: Path, plan_path: Path) -> JsonDict:
    """Validate the plan and return a JSON payload without mutating input files."""
    plan_report = read_json_object(plan_path)
    global_targets, class_targets = parse_targets(plan_report)
    canonicalization_expectations = parse_canonicalization_expectations(plan_report)
    source_rows = read_csv_rows(source_path, SOURCE_COLUMNS, "Source manifest")
    split_rows = read_csv_rows(split_path, SPLIT_COLUMNS, "Split manifest")
    metrics = validate_manifest_rows(
        source_rows,
        split_rows,
        global_targets,
        class_targets,
        canonicalization_expectations,
    )
    return {
        "schema_version": "1.0",
        "validation_status": "passed",
        "generated_at_utc": utc_now(),
        "inputs": {
            "source_manifest": project_relative(source_path),
            "split_manifest": project_relative(split_path),
            "plan_report": project_relative(plan_path),
        },
        "input_sha256": {
            "source_manifest": sha256_file(source_path),
            "split_manifest": sha256_file(split_path),
            "plan_report": sha256_file(plan_path),
        },
        "validation": metrics,
        "limitations": [
            "Passing group-level exact-hash checks does not establish patient-level, study-level, or acquisition-level independence.",
            "Near duplicate review candidates are not confirmed duplicates and are not used to automatically change the proposed split.",
            "This validator does not materialize, copy, move, delete, relabel, or modify any MRI image or original Training/Testing folder.",
        ],
        "completed_at_utc": utc_now(),
    }


def write_json_new(path: Path, report: JsonDict, overwrite: bool) -> None:
    """Write a new validation report atomically, without changing plan inputs."""
    if path.exists() and not overwrite:
        raise ValidationError(f"Refusing to overwrite existing validation output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temporary.replace(path)


def print_summary(report: JsonDict, output_path: Path) -> None:
    """Print the conditions that permit a future workflow to use the plan manifest."""
    validation = report["validation"]
    counts = validation["global_split_counts"]
    print("NeuroScope AI Group Split Validation")
    print(f"Canonical groups: {validation['canonical_group_count']}")
    print(f"Train={counts['Train']}, Validation={counts['Validation']}, Test={counts['Test']}")
    print("Exact group disjointness: passed")
    print(f"Validation report: {output_path}")


def main(argv: list[str] | None = None) -> int:
    """Validate a proposed plan; never create or modify an image split itself."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        ensure_sagemaker_runtime()
        source_path, split_path, plan_path, output_path = validate_arguments(args)
        report = build_validation_report(source_path, split_path, plan_path)
        write_json_new(output_path, report, args.overwrite_validation_output)
    except (ValidationError, RuntimeError, OSError, json.JSONDecodeError, csv.Error) as exception:
        LOGGER.error("Split plan validation failed: %s", exception)
        return 2
    print_summary(report, output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
