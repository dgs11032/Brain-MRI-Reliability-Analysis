"""Create the Strategy B final-review dashboard and import reviewed ledger drafts safely.

This module is intentionally limited to read-only dashboard construction, HTML-only
refresh, and explicit append-only decision import. It never changes Strategy B,
source MRI images, labels, candidate manifests, CSV/JSON evidence, or model state.
A browser dashboard can export a ledger-compatible review draft, but cannot persist
it. A separate explicitly requested import action validates and appends the draft.
"""

from __future__ import annotations

import argparse
import csv
import errno
import hashlib
import html
import json
import logging
import math
import os
import shutil
import tempfile
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote

import dashboard_asset_embedding as asset_embedding
import data_integrity_review as integrity
import generate_leakage_safe_split_v2 as split_v2
import generate_near_duplicate_review as near_review
import plan_group_stratified_split as planner


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "classification"
V2_ROOT = REPORTS_DIR / "split_v2"
DEFAULT_STRATEGY_B_DIR = V2_ROOT / "strategy_b"
DEFAULT_OUTPUT_DIR = V2_ROOT / "final_strategy_b_review_v1"
DASHBOARD_FILENAME = "strategy_b_final_review.html"
DASHBOARD_REPORT_FILENAME = "strategy_b_final_review_report.json"
DASHBOARD_VERSION = "strategy-b-final-review-v1"
DASHBOARD_STATUS = "review_dashboard_candidate_not_dataset_approval"

QUALITY_REPORT_PATH = REPORTS_DIR / "classification_quality_report.json"
EXACT_DUPLICATES_PATH = REPORTS_DIR / "exact_duplicates.csv"
NEAR_DUPLICATES_PATH = REPORTS_DIR / "near_duplicates.csv"
LEAKAGE_REPORT_PATH = REPORTS_DIR / "leakage_analysis_report.json"
DECISION_LEDGER_PATH = REPORTS_DIR / "data_integrity_review_decisions.csv"
LEGACY_REVIEW_QUEUE_PATH = REPORTS_DIR / "near_duplicate_review_queue.csv"
COMPONENT_REPORT_PATH = REPORTS_DIR / "near_duplicate_component_report.json"
REFERENCE_SOURCE_MANIFEST_PATH = REPORTS_DIR / "classification_source_manifest.csv"
REFERENCE_SPLIT_MANIFEST_PATH = REPORTS_DIR / "classification_group_split_plan.csv"
REFERENCE_PLAN_REPORT_PATH = REPORTS_DIR / "group_split_plan_report.json"
REFERENCE_VALIDATION_REPORT_PATH = REPORTS_DIR / "group_split_validation_report.json"
REFERENCE_CROSS_CLASS_REVIEW_PATH = REPORTS_DIR / "near_duplicate_cross_class_review.csv"
REFERENCE_CROSS_PROVENANCE_REVIEW_PATH = REPORTS_DIR / "near_duplicate_cross_provenance_review.csv"
REFERENCE_PLANNED_CROSS_SPLIT_REVIEW_PATH = (
    REPORTS_DIR / "near_duplicate_planned_cross_split_review.csv"
)

FIGURE_REFERENCES = (
    "figures/class_distribution.png",
    "figures/risk_reduction.png",
    "figures/optimization_convergence.png",
)
DEFAULT_PAGE_SIZE = 24
MAX_DASHBOARD_SUBJECTS = 500
LOGGER = logging.getLogger("neuroscope.strategy_b_final_review")

JsonDict = dict[str, Any]


class FinalReviewError(ValueError):
    """Raised when Strategy B final-review evidence is malformed or unsafe."""


def utc_now() -> str:
    """Return an explicit UTC timestamp for new dashboard metadata and import audits."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def configure_logging(level: str) -> None:
    """Use terminal-only logs for SageMaker review actions."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def project_relative(path: Path) -> str:
    """Render a path relative to the repository when it remains inside the project."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def resolve_project_path(path: Path, *, must_exist: bool, directory: bool = False) -> Path:
    """Resolve a project-contained input/output path without allowing traversal."""
    try:
        return split_v2.resolve_project_path(path, must_exist=must_exist, directory=directory)
    except split_v2.SplitV2InputError as exception:
        raise FinalReviewError(str(exception)) from exception


def resolve_reports_artifact_path(path: Path, *, must_exist: bool, directory: bool = False) -> Path:
    """Resolve a non-symlink reports-contained artifact, including write targets."""
    try:
        split_v2.reject_symlink_components(path)
    except split_v2.SplitV2InputError as exception:
        raise FinalReviewError(str(exception)) from exception
    resolved = resolve_project_path(path, must_exist=must_exist, directory=directory)
    if not split_v2.is_within(REPORTS_DIR, resolved):
        raise FinalReviewError(f"Artifact must remain below reports/: {path}")
    return resolved


def sha256_file(path: Path) -> str:
    """Hash one regular file incrementally."""
    return split_v2.sha256_file(path)


def artifact_metadata(path: Path, *, optional: bool = False) -> JsonDict:
    """Capture immutable source metadata without mutating an artifact."""
    try:
        return split_v2.artifact_metadata(path, optional=optional)
    except split_v2.SplitV2InputError as exception:
        raise FinalReviewError(str(exception)) from exception


def require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    """Require a JSON mapping at a documented schema path."""
    if not isinstance(value, Mapping):
        raise FinalReviewError(f"{field} must be a JSON object.")
    return value


def require_text(value: Any, field: str) -> str:
    """Require one nonempty line-safe text value."""
    if not isinstance(value, str):
        raise FinalReviewError(f"{field} must be text.")
    normalized = value.strip()
    if not normalized or "\x00" in normalized or "\r" in normalized or "\n" in normalized:
        raise FinalReviewError(f"{field} must be nonempty line-safe text.")
    return normalized


def parse_bool(value: Any, field: str, row_number: int) -> bool:
    """Parse one explicit CSV boolean without accepting ambiguous values."""
    normalized = str(value or "").strip().casefold()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise FinalReviewError(f"{field} in row {row_number} must be true or false.")


def parse_int(value: Any, field: str, row_number: int, *, lower: int = 0, upper: int | None = None) -> int:
    """Parse a bounded integer from a CSV field."""
    try:
        parsed = int(str(value))
    except (TypeError, ValueError) as exception:
        raise FinalReviewError(f"{field} in row {row_number} must be an integer.") from exception
    if parsed < lower or (upper is not None and parsed > upper):
        range_text = f"at least {lower}" if upper is None else f"between {lower} and {upper}"
        raise FinalReviewError(f"{field} in row {row_number} must be {range_text}.")
    return parsed


def parse_similarity(value: Any, row_number: int, hamming_distance: int) -> float:
    """Validate the source pHash similarity formula before dashboard display."""
    try:
        similarity = float(str(value))
    except (TypeError, ValueError) as exception:
        raise FinalReviewError(f"similarity in row {row_number} must be numeric.") from exception
    expected = 1 - hamming_distance / 64
    if not 0 <= similarity <= 1 or abs(similarity - expected) > 0.00001:
        raise FinalReviewError(f"similarity in row {row_number} does not match hamming_distance.")
    return similarity


def safe_source_path(value: Any, field: str, row_number: int) -> str:
    """Validate a logical MRI path before it reaches HTML or an embedding helper."""
    try:
        return asset_embedding.safe_relative_path(str(value or ""), f"{field} row {row_number}")
    except asset_embedding.AssetEmbeddingError as exception:
        raise FinalReviewError(str(exception)) from exception


def read_json_object(path: Path, label: str) -> JsonDict:
    """Read a JSON object from a regular non-symlink evidence file."""
    if path.is_symlink() or not path.is_file():
        raise FinalReviewError(f"{label} must be a regular file: {path}")
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict):
        raise FinalReviewError(f"{label} must be a JSON object.")
    return payload


def read_csv_exact(path: Path, fields: Sequence[str], label: str) -> list[dict[str, str]]:
    """Read a CSV only if it exactly matches its create-only Strategy B schema."""
    if path.is_symlink() or not path.is_file():
        raise FinalReviewError(f"{label} must be a regular file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(fields):
            raise FinalReviewError(
                f"{label} columns do not match the expected stable schema: {', '.join(fields)}"
            )
        rows: list[dict[str, str]] = []
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise FinalReviewError(f"{label} row {row_number} has extra values.")
            rows.append({field: row.get(field, "") for field in fields})
    return rows


def strategy_b_paths(strategy_b_dir: Path) -> JsonDict:
    """Return the immutable expected sidecars below one Strategy B candidate directory."""
    root = strategy_b_dir.resolve()
    return {
        "strategy_b_dir": root,
        "validation": root / "validation_report.json",
        "evaluation": root / "evaluation_report.json",
        "risk": root / "unresolved_near_duplicate_risk.csv",
        "confirmed": root / "confirmed_same_image_constraints.csv",
        "cross_class": root / "cross_class_conflicts.csv",
        "split_manifest": root / "classification_split_manifest_v2.csv",
        "source_manifest": root / "classification_source_manifest_v2.csv",
        "optimization_log": root / "risk_optimization_log.csv",
        "comparison_json": root.parent / split_v2.COMPARISON_JSON_NAME,
        "comparison_csv": root.parent / split_v2.COMPARISON_CSV_NAME,
        "generation_report": root.parent / "candidate_generation_report.json",
    }


def normalize_split_manifest(rows: Iterable[Mapping[str, str]]) -> dict[str, JsonDict]:
    """Validate and index Strategy B canonical split assignments by exact group ID."""
    indexed: dict[str, JsonDict] = {}
    for row_number, row in enumerate(rows, start=2):
        if row.get("candidate_version") != split_v2.CANDIDATE_VERSION:
            raise FinalReviewError(f"Split manifest row {row_number} has an unexpected candidate version.")
        if row.get("candidate_status") != split_v2.CANDIDATE_STATUS:
            raise FinalReviewError(f"Split manifest row {row_number} is not a non-activated candidate.")
        if row.get("strategy_id") != split_v2.STRATEGY_B:
            raise FinalReviewError(f"Split manifest row {row_number} is not Strategy B.")
        group_id = require_text(row.get("exact_group_id"), f"split manifest row {row_number} exact_group_id")
        if group_id in indexed:
            raise FinalReviewError(f"Split manifest has duplicate exact_group_id: {group_id}")
        canonical_path = safe_source_path(
            row.get("canonical_source_path"), "canonical_source_path", row_number
        )
        class_name = require_text(row.get("class_name"), f"split manifest row {row_number} class_name")
        digest = require_text(row.get("pixel_sha256"), f"split manifest row {row_number} pixel_sha256").lower()
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise FinalReviewError(f"Split manifest row {row_number} pixel_sha256 is invalid.")
        proposed_split = require_text(row.get("proposed_split"), f"split manifest row {row_number} proposed_split")
        if proposed_split not in split_v2.ALL_ASSIGNMENT_BUCKETS:
            raise FinalReviewError(f"Split manifest row {row_number} has an invalid proposed_split.")
        include = parse_bool(row.get("include_in_candidate_manifest"), "include_in_candidate_manifest", row_number)
        if include != (proposed_split in split_v2.SPLITS):
            raise FinalReviewError(
                f"Split manifest row {row_number} inclusion does not match its assignment bucket."
            )
        indexed[group_id] = {
            "exact_group_id": group_id,
            "canonical_source_path": canonical_path,
            "class_name": class_name,
            "pixel_sha256": digest,
            "exact_group_size": parse_int(row.get("exact_group_size"), "exact_group_size", row_number, lower=1),
            "is_exact_duplicate_group": parse_bool(
                row.get("is_exact_duplicate_group"), "is_exact_duplicate_group", row_number
            ),
            "assignment_unit_id": require_text(
                row.get("assignment_unit_id"), f"split manifest row {row_number} assignment_unit_id"
            ),
            "proposed_split": proposed_split,
            "include_in_candidate_manifest": include,
            "exclusion_or_quarantine_reason": (row.get("exclusion_or_quarantine_reason") or "").strip(),
            "split_seed": parse_int(row.get("split_seed"), "split_seed", row_number, lower=0),
        }
    if not indexed:
        raise FinalReviewError("Strategy B split manifest must contain canonical groups.")
    return indexed


def normalize_source_manifest(
    rows: Iterable[Mapping[str, str]], split_by_group: Mapping[str, Mapping[str, Any]]
) -> dict[str, JsonDict]:
    """Validate Strategy B source traceability before trusting candidate endpoint metadata."""
    by_path: dict[str, JsonDict] = {}
    canonical_by_group: Counter[str] = Counter()
    group_sizes: dict[str, int] = {}
    for row_number, row in enumerate(rows, start=2):
        if any(
            (
                row.get("candidate_version") != split_v2.CANDIDATE_VERSION,
                row.get("candidate_status") != split_v2.CANDIDATE_STATUS,
                row.get("strategy_id") != split_v2.STRATEGY_B,
            )
        ):
            raise FinalReviewError(f"Source manifest row {row_number} is not Strategy B v2 evidence.")
        source_path = safe_source_path(row.get("source_path"), "source_path", row_number)
        if source_path in by_path:
            raise FinalReviewError(f"Source manifest has duplicate source_path: {source_path}")
        group_id = require_text(row.get("exact_group_id"), f"source manifest row {row_number} exact_group_id")
        split = split_by_group.get(group_id)
        if split is None:
            raise FinalReviewError(f"Source manifest row {row_number} references an unknown split-manifest group.")
        class_name = require_text(row.get("class_name"), f"source manifest row {row_number} class_name")
        provenance = require_text(row.get("source_split_provenance"), f"source manifest row {row_number} source_split_provenance")
        parts = source_path.split("/")
        if len(parts) < 3 or parts[0] != provenance or parts[1] != class_name or provenance not in {"Training", "Testing"}:
            raise FinalReviewError(f"Source manifest row {row_number} path, class, or provenance is inconsistent.")
        digest = require_text(row.get("pixel_sha256"), f"source manifest row {row_number} pixel_sha256").lower()
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise FinalReviewError(f"Source manifest row {row_number} pixel_sha256 is invalid.")
        canonical_path = safe_source_path(
            row.get("canonical_source_path"), "canonical_source_path", row_number
        )
        is_canonical = parse_bool(row.get("is_canonical"), "is_canonical", row_number)
        include = parse_bool(row.get("include_in_candidate_manifest"), "include_in_candidate_manifest", row_number)
        proposed_split = require_text(row.get("proposed_split"), f"source manifest row {row_number} proposed_split")
        group_size = parse_int(row.get("exact_group_size"), "exact_group_size", row_number, lower=1)
        if any(
            (
                proposed_split != split["proposed_split"],
                class_name != split["class_name"],
                digest != split["pixel_sha256"],
                canonical_path != split["canonical_source_path"],
                group_size != split["exact_group_size"],
                include != (is_canonical and proposed_split in split_v2.SPLITS),
            )
        ):
            raise FinalReviewError(f"Source manifest row {row_number} disagrees with the Strategy B split manifest.")
        previous_size = group_sizes.setdefault(group_id, group_size)
        if previous_size != group_size:
            raise FinalReviewError(f"Source manifest exact group {group_id} has inconsistent group_size.")
        canonical_by_group[group_id] += int(is_canonical)
        by_path[source_path] = {
            "source_path": source_path,
            "class_name": class_name,
            "source_split_provenance": provenance,
            "pixel_sha256": digest,
            "exact_group_id": group_id,
            "canonical_source_path": canonical_path,
            "exact_group_size": group_size,
            "is_exact_duplicate_group": parse_bool(
                row.get("is_exact_duplicate_group"), "is_exact_duplicate_group", row_number
            ),
            "is_canonical": is_canonical,
            "include_in_candidate_manifest": include,
            "proposed_split": proposed_split,
        }
    if set(group_sizes) != set(split_by_group):
        raise FinalReviewError("Source manifest does not cover every Strategy B exact group.")
    for group_id, size in group_sizes.items():
        members = [row for row in by_path.values() if row["exact_group_id"] == group_id]
        if len(members) != size or canonical_by_group[group_id] != 1:
            raise FinalReviewError(f"Source manifest exact group {group_id} has invalid member or canonical coverage.")
    return by_path


def derive_strategy_b_manifest_evaluation(
    split_by_group: Mapping[str, Mapping[str, Any]], source_by_path: Mapping[str, Mapping[str, Any]]
) -> JsonDict:
    """Recompute displayed Strategy B count and class facts from immutable manifests."""
    canonical_by_split = Counter()
    raw_by_bucket = Counter()
    canonical_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    raw_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    quarantined_groups = 0
    exact_duplicate_groups = 0
    for group_id, split_row in split_by_group.items():
        split = split_row["proposed_split"]
        if split_row["is_exact_duplicate_group"]:
            exact_duplicate_groups += 1
        if split == split_v2.QUARANTINE_SPLIT:
            quarantined_groups += 1
        if split in split_v2.SPLITS and split_row["include_in_candidate_manifest"]:
            canonical_by_split[split] += 1
            canonical_by_class[split_row["class_name"]][split] += 1
    noncanonical_exact_paths = 0
    for source in source_by_path.values():
        bucket = source["proposed_split"]
        raw_by_bucket[bucket] += 1
        raw_by_class[source["class_name"]][bucket] += 1
        if bucket in split_v2.SPLITS and not source["is_canonical"]:
            noncanonical_exact_paths += 1
    classes = sorted({source["class_name"] for source in source_by_path.values()}, key=str.casefold)
    return {
        "included_canonical_model_image_count": sum(canonical_by_split.values()),
        "canonical_group_count": len(split_by_group),
        "raw_source_path_count": len(source_by_path),
        "split_counts": {
            **{
                split: {
                    "canonical_model_images": canonical_by_split[split],
                    "canonical_model_image_proportion": (
                        canonical_by_split[split] / sum(canonical_by_split.values())
                        if sum(canonical_by_split.values())
                        else 0.0
                    ),
                    "raw_source_paths_associated": raw_by_bucket[split],
                }
                for split in split_v2.SPLITS
            },
            split_v2.QUARANTINE_SPLIT: {
                "canonical_model_images": 0,
                "canonical_model_image_proportion": 0.0,
                "raw_source_paths_associated": raw_by_bucket[split_v2.QUARANTINE_SPLIT],
                "quarantined_canonical_groups": quarantined_groups,
            },
        },
        "class_distribution": [
            {
                "class_name": class_name,
                "canonical_model_images_by_split": {
                    split: canonical_by_class[class_name][split] for split in split_v2.SPLITS
                },
                "raw_source_paths_by_bucket": {
                    split: raw_by_class[class_name][split]
                    for split in (*split_v2.SPLITS, split_v2.QUARANTINE_SPLIT)
                },
                "included_canonical_model_images": sum(
                    canonical_by_class[class_name][split] for split in split_v2.SPLITS
                ),
            }
            for class_name in classes
        ],
        "excluded_or_quarantined": {
            "noncanonical_exact_duplicate_paths_excluded_from_candidate_manifest": noncanonical_exact_paths,
            "quarantined_canonical_groups": quarantined_groups,
            "quarantined_raw_source_paths": raw_by_bucket[split_v2.QUARANTINE_SPLIT],
        },
        "exact_duplicate_group_count": exact_duplicate_groups,
    }


def validate_evaluation_manifest_counts(
    evaluation: Mapping[str, Any], derived: Mapping[str, Any]
) -> None:
    """Reject an evaluation report whose displayed counts do not derive from its manifests."""
    for field in ("included_canonical_model_image_count", "canonical_group_count", "raw_source_path_count"):
        if evaluation.get(field) != derived[field]:
            raise FinalReviewError(f"Strategy B evaluation {field} does not match its manifests.")
    actual_splits = require_mapping(evaluation.get("split_counts"), "Strategy B evaluation split_counts")
    for split, expected in derived["split_counts"].items():
        actual = require_mapping(actual_splits.get(split), f"Strategy B evaluation split_counts.{split}")
        for field, expected_value in expected.items():
            actual_value = actual.get(field)
            if isinstance(expected_value, float):
                if not isinstance(actual_value, (int, float)) or abs(actual_value - expected_value) > 0.0000001:
                    raise FinalReviewError(f"Strategy B evaluation split count {split}.{field} does not match manifests.")
            elif actual_value != expected_value:
                raise FinalReviewError(f"Strategy B evaluation split count {split}.{field} does not match manifests.")
    actual_classes = {
        row.get("class_name"): row
        for row in evaluation.get("class_distribution", [])
        if isinstance(row, Mapping) and isinstance(row.get("class_name"), str)
    }
    if set(actual_classes) != {row["class_name"] for row in derived["class_distribution"]}:
        raise FinalReviewError("Strategy B evaluation class distribution does not match its manifests.")
    for expected in derived["class_distribution"]:
        actual = actual_classes[expected["class_name"]]
        for field in ("canonical_model_images_by_split", "raw_source_paths_by_bucket", "included_canonical_model_images"):
            if actual.get(field) != expected[field]:
                raise FinalReviewError(
                    f"Strategy B evaluation class distribution differs from manifests for {expected['class_name']}."
                )
    actual_exclusions = require_mapping(evaluation.get("excluded_or_quarantined"), "Strategy B evaluation exclusions")
    for field, expected_value in derived["excluded_or_quarantined"].items():
        if actual_exclusions.get(field) != expected_value:
            raise FinalReviewError(f"Strategy B evaluation exclusion count {field} does not match manifests.")


def _normalize_common_candidate_row(row: Mapping[str, str], row_number: int, label: str) -> JsonDict:
    """Normalize fields shared by Strategy B risk and cross-class evidence sidecars."""
    candidate_id = require_text(row.get("candidate_id"), f"{label} row {row_number} candidate_id")
    priority = require_text(row.get("integrity_priority"), f"{label} row {row_number} integrity_priority")
    if priority not in split_v2.RISK_WEIGHTS:
        raise FinalReviewError(f"{label} row {row_number} has an invalid integrity_priority.")
    hamming_distance = parse_int(
        row.get("hamming_distance"), "hamming_distance", row_number, lower=0, upper=64
    )
    result = {
        "candidate_id": candidate_id,
        "decision_state": require_text(row.get("decision_state"), f"{label} row {row_number} decision_state"),
        "integrity_priority": priority,
        "image_a_path": safe_source_path(row.get("image_a_path"), "image_a_path", row_number),
        "class_a": require_text(row.get("class_a"), f"{label} row {row_number} class_a"),
        "exact_group_id_a": require_text(row.get("exact_group_id_a"), f"{label} row {row_number} exact_group_id_a"),
        "assignment_unit_id_a": require_text(row.get("assignment_unit_id_a"), f"{label} row {row_number} assignment_unit_id_a"),
        "proposed_split_a": require_text(row.get("proposed_split_a"), f"{label} row {row_number} proposed_split_a"),
        "image_b_path": safe_source_path(row.get("image_b_path"), "image_b_path", row_number),
        "class_b": require_text(row.get("class_b"), f"{label} row {row_number} class_b"),
        "exact_group_id_b": require_text(row.get("exact_group_id_b"), f"{label} row {row_number} exact_group_id_b"),
        "assignment_unit_id_b": require_text(row.get("assignment_unit_id_b"), f"{label} row {row_number} assignment_unit_id_b"),
        "proposed_split_b": require_text(row.get("proposed_split_b"), f"{label} row {row_number} proposed_split_b"),
        "hamming_distance": hamming_distance,
        "similarity": parse_similarity(row.get("similarity"), row_number, hamming_distance),
    }
    for side in ("a", "b"):
        if result[f"proposed_split_{side}"] not in split_v2.ALL_ASSIGNMENT_BUCKETS:
            raise FinalReviewError(f"{label} row {row_number} has an invalid proposed split.")
    return result


def normalize_risk_rows(
    rows: Iterable[Mapping[str, str]],
    split_by_group: Mapping[str, Mapping[str, Any]],
    source_by_path: Mapping[str, Mapping[str, Any]],
) -> list[JsonDict]:
    """Validate all unresolved direct evidence and calculate its persisted placement."""
    normalized: list[JsonDict] = []
    seen: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        if row.get("candidate_version") != split_v2.CANDIDATE_VERSION or row.get("strategy_id") != split_v2.STRATEGY_B:
            raise FinalReviewError(f"Risk row {row_number} is not Strategy B v2 evidence.")
        record = _normalize_common_candidate_row(row, row_number, "risk CSV")
        candidate_id = record["candidate_id"]
        if candidate_id in seen:
            raise FinalReviewError(f"Risk CSV has duplicate candidate_id: {candidate_id}")
        seen.add(candidate_id)
        if record["decision_state"] not in split_v2.UNRESOLVED_DECISION_STATES:
            raise FinalReviewError(f"Risk CSV row {row_number} is not an unresolved direct candidate.")
        risk_weight = parse_int(row.get("risk_weight"), "risk_weight", row_number, lower=1)
        if risk_weight != split_v2.RISK_WEIGHTS[record["integrity_priority"]]:
            raise FinalReviewError(f"Risk CSV row {row_number} does not use the shared v2 weighting definition.")
        cross_class = parse_bool(row.get("cross_class"), "cross_class", row_number)
        if cross_class != (record["class_a"] != record["class_b"]):
            raise FinalReviewError(f"Risk CSV row {row_number} cross_class is inconsistent with labels.")
        source_cross = parse_bool(
            row.get("source_provenance_cross_split"), "source_provenance_cross_split", row_number
        )
        placement = require_text(
            row.get("direct_relationship_placement"), f"risk CSV row {row_number} direct_relationship_placement"
        )
        expected_placement = (
            "quarantine_involved"
            if split_v2.QUARANTINE_SPLIT in {record["proposed_split_a"], record["proposed_split_b"]}
            else "within_candidate_split"
            if record["proposed_split_a"] == record["proposed_split_b"]
            else "cross_candidate_split"
        )
        if placement != expected_placement:
            raise FinalReviewError(f"Risk CSV row {row_number} has an inconsistent direct placement.")
        is_cross_split_risk = parse_bool(row.get("is_cross_split_risk"), "is_cross_split_risk", row_number)
        if is_cross_split_risk != (placement == "cross_candidate_split"):
            raise FinalReviewError(f"Risk CSV row {row_number} has an inconsistent cross-split risk flag.")
        if row.get("automatic_action") != "none" or row.get("identity_interpretation") != "unresolved_direct_phash_candidate_only":
            raise FinalReviewError(f"Risk CSV row {row_number} has an unsafe automatic identity action.")
        for side in ("a", "b"):
            group = split_by_group.get(record[f"exact_group_id_{side}"])
            source = source_by_path.get(record[f"image_{side}_path"])
            if group is None or source is None:
                raise FinalReviewError(f"Risk CSV row {row_number} references a group or path absent from Strategy B manifests.")
            if any(
                (
                    group["proposed_split"] != record[f"proposed_split_{side}"],
                    source["exact_group_id"] != record[f"exact_group_id_{side}"],
                    source["class_name"] != record[f"class_{side}"],
                    source["proposed_split"] != record[f"proposed_split_{side}"],
                )
            ):
                raise FinalReviewError(f"Risk CSV row {row_number} disagrees with Strategy B source/split assignments.")
        normalized.append(
            {
                **record,
                "risk_weight": risk_weight,
                "cross_class": cross_class,
                "source_provenance_cross_split": source_cross,
                "direct_relationship_placement": placement,
                "is_cross_split_risk": is_cross_split_risk,
                "decision_sources": row.get("decision_sources") or "[]",
                "evidence_references": row.get("evidence_references") or "[]",
            }
        )
    return sorted(normalized, key=lambda record: record["candidate_id"])


def normalize_cross_class_rows(
    rows: Iterable[Mapping[str, str]],
    split_by_group: Mapping[str, Mapping[str, Any]],
    source_by_path: Mapping[str, Mapping[str, Any]],
) -> list[JsonDict]:
    """Validate preserved cross-class evidence without resolving or relabeling it."""
    normalized: list[JsonDict] = []
    seen: set[str] = set()
    allowed_states = split_v2.UNRESOLVED_DECISION_STATES | split_v2.FINAL_DIRECT_CANDIDATE_STATES
    for row_number, row in enumerate(rows, start=2):
        if row.get("candidate_version") != split_v2.CANDIDATE_VERSION or row.get("strategy_id") != split_v2.STRATEGY_B:
            raise FinalReviewError(f"Cross-class row {row_number} is not Strategy B v2 evidence.")
        record = _normalize_common_candidate_row(row, row_number, "cross-class CSV")
        candidate_id = record["candidate_id"]
        if candidate_id in seen:
            raise FinalReviewError(f"Cross-class CSV has duplicate candidate_id: {candidate_id}")
        seen.add(candidate_id)
        if record["decision_state"] not in allowed_states or record["class_a"] == record["class_b"]:
            raise FinalReviewError(f"Cross-class CSV row {row_number} has inconsistent decision or class fields.")
        placement = require_text(
            row.get("direct_relationship_placement"), f"cross-class CSV row {row_number} direct_relationship_placement"
        )
        expected_placement = (
            "quarantine_involved"
            if split_v2.QUARANTINE_SPLIT in {record["proposed_split_a"], record["proposed_split_b"]}
            else "within_candidate_split"
            if record["proposed_split_a"] == record["proposed_split_b"]
            else "cross_candidate_split"
        )
        if placement != expected_placement:
            raise FinalReviewError(f"Cross-class CSV row {row_number} has an inconsistent direct placement.")
        if row.get("automatic_label_action") != "none":
            raise FinalReviewError(f"Cross-class CSV row {row_number} attempts an automatic label action.")
        for side in ("a", "b"):
            group = split_by_group.get(record[f"exact_group_id_{side}"])
            source = source_by_path.get(record[f"image_{side}_path"])
            if group is None or source is None or any(
                (
                    group["proposed_split"] != record[f"proposed_split_{side}"],
                    source["exact_group_id"] != record[f"exact_group_id_{side}"],
                    source["class_name"] != record[f"class_{side}"],
                    source["proposed_split"] != record[f"proposed_split_{side}"],
                )
            ):
                raise FinalReviewError(f"Cross-class CSV row {row_number} disagrees with Strategy B source/split manifests.")
        normalized.append(
            {
                **record,
                "cross_class": True,
                "direct_relationship_placement": placement,
                "review_status": require_text(row.get("review_status"), f"cross-class row {row_number} review_status"),
                "decision_sources": row.get("decision_sources") or "[]",
                "evidence_references": row.get("evidence_references") or "[]",
            }
        )
    return sorted(normalized, key=lambda record: record["candidate_id"])


def normalize_confirmed_rows(
    rows: Iterable[Mapping[str, str]],
    split_by_group: Mapping[str, Mapping[str, Any]],
    source_by_path: Mapping[str, Mapping[str, Any]],
) -> list[JsonDict]:
    """Validate every direct human-confirmed same-image constraint sidecar row."""
    normalized: list[JsonDict] = []
    seen: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        if row.get("candidate_version") != split_v2.CANDIDATE_VERSION or row.get("strategy_id") != split_v2.STRATEGY_B:
            raise FinalReviewError(f"Confirmed-constraint row {row_number} is not Strategy B v2 evidence.")
        candidate_id = require_text(row.get("candidate_id"), f"confirmed row {row_number} candidate_id")
        if candidate_id in seen:
            raise FinalReviewError(f"Confirmed-constraint CSV repeats candidate_id: {candidate_id}")
        seen.add(candidate_id)
        if row.get("decision_state") != "same_image_variant":
            raise FinalReviewError(f"Confirmed-constraint row {row_number} lacks same_image_variant decision state.")
        record: JsonDict = {"candidate_id": candidate_id, "decision_state": "same_image_variant"}
        for side in ("a", "b"):
            image_path = safe_source_path(row.get(f"image_{side}_path"), f"image_{side}_path", row_number)
            group_id = require_text(row.get(f"exact_group_id_{side}"), f"confirmed row {row_number} exact_group_id_{side}")
            source = source_by_path.get(image_path)
            split = split_by_group.get(group_id)
            proposed_split = require_text(row.get(f"proposed_split_{side}"), f"confirmed row {row_number} proposed_split_{side}")
            if source is None or split is None or any(
                (
                    source["exact_group_id"] != group_id,
                    source["class_name"] != row.get(f"class_{side}"),
                    split["proposed_split"] != proposed_split,
                    source["proposed_split"] != proposed_split,
                )
            ):
                raise FinalReviewError(f"Confirmed-constraint row {row_number} disagrees with Strategy B manifests.")
            record.update(
                {
                    f"image_{side}_path": image_path,
                    f"class_{side}": source["class_name"],
                    f"exact_group_id_{side}": group_id,
                    f"proposed_split_{side}": proposed_split,
                }
            )
        if not parse_bool(row.get("same_split_constraint_satisfied"), "same_split_constraint_satisfied", row_number):
            raise FinalReviewError(f"Confirmed-constraint row {row_number} is not same-split satisfied.")
        if record["proposed_split_a"] != record["proposed_split_b"]:
            raise FinalReviewError(f"Confirmed-constraint row {row_number} spans Strategy B assignments.")
        normalized.append(record)
    return sorted(normalized, key=lambda record: record["candidate_id"])


def normalize_optimization_rows(rows: Iterable[Mapping[str, str]]) -> list[JsonDict]:
    """Validate and sort the accepted Strategy B risk-reduction operations."""
    normalized: list[JsonDict] = []
    previous_after: int | None = None
    for row_number, row in enumerate(rows, start=2):
        before = parse_int(
            row.get("weighted_cross_split_risk_before"),
            "weighted_cross_split_risk_before",
            row_number,
            lower=0,
        )
        after = parse_int(
            row.get("weighted_cross_split_risk_after"),
            "weighted_cross_split_risk_after",
            row_number,
            lower=0,
        )
        delta = parse_int(
            row.get("weighted_cross_split_risk_delta"),
            "weighted_cross_split_risk_delta",
            row_number,
            lower=-10**12,
            upper=10**12,
        )
        if after - before != delta or delta >= 0:
            raise FinalReviewError(f"Optimization row {row_number} has an invalid risk delta.")
        if previous_after is not None and before != previous_after:
            raise FinalReviewError("Optimization log is not a continuous accepted-operation history.")
        previous_after = after
        normalized.append(
            {
                "pass_index": parse_int(row.get("pass_index"), "pass_index", row_number, lower=1),
                "trigger_candidate_id": require_text(row.get("trigger_candidate_id"), f"optimization row {row_number} trigger_candidate_id"),
                "operation_kind": require_text(row.get("operation_kind"), f"optimization row {row_number} operation_kind"),
                "operation_key": require_text(row.get("operation_key"), f"optimization row {row_number} operation_key"),
                "weighted_cross_split_risk_before": before,
                "weighted_cross_split_risk_after": after,
                "weighted_cross_split_risk_delta": delta,
                "changed_assignment_units": row.get("changed_assignment_units") or "[]",
                "affected_direct_candidate_ids": row.get("affected_direct_candidate_ids") or "[]",
            }
        )
    return normalized


def validate_direct_candidate_catalog(
    near_duplicates_path: Path,
    risk_rows: Sequence[Mapping[str, Any]],
    cross_class_rows: Sequence[Mapping[str, Any]],
) -> dict[str, JsonDict]:
    """Reconcile dashboard sidecars to the immutable pHash candidate catalog by candidate ID."""
    try:
        near_rows = planner.read_csv_rows(
            near_duplicates_path, planner.REQUIRED_NEAR_COLUMNS, "near_duplicates.csv"
        )
        near_candidates = planner.parse_near_candidates(near_rows)
    except (planner.PlanInputError, OSError, csv.Error) as exception:
        raise FinalReviewError(f"Could not validate the current Near Duplicate candidate catalog: {exception}") from exception
    by_id = {candidate["candidate_id"]: candidate for candidate in near_candidates}
    if len(by_id) != len(near_candidates):
        raise FinalReviewError("Near Duplicate candidate catalog has duplicate IDs.")
    expected_cross_class = {
        candidate_id for candidate_id, candidate in by_id.items() if candidate["cross_class"]
    }
    actual_cross_class = {row["candidate_id"] for row in cross_class_rows}
    if actual_cross_class != expected_cross_class:
        raise FinalReviewError("Cross-class sidecar candidate IDs do not match the immutable Near Duplicate catalog.")
    for row in [*risk_rows, *cross_class_rows]:
        candidate = by_id.get(row["candidate_id"])
        if candidate is None:
            raise FinalReviewError(f"Strategy B sidecar references unknown Near Duplicate candidate: {row['candidate_id']}")
        expected = (
            ("image_a_path", candidate["path_a"]),
            ("image_b_path", candidate["path_b"]),
            ("class_a", candidate["class_a"]),
            ("class_b", candidate["class_b"]),
            ("hamming_distance", candidate["hamming_distance"]),
        )
        if any(row[field] != value for field, value in expected) or abs(row["similarity"] - candidate["similarity"]) > 0.00001:
            raise FinalReviewError(
                f"Strategy B sidecar candidate facts differ from near_duplicates.csv: {row['candidate_id']}"
            )
        if bool(row.get("cross_class", row["class_a"] != row["class_b"])) != bool(candidate["cross_class"]):
            raise FinalReviewError(f"Strategy B sidecar cross-class flag differs from near_duplicates.csv: {row['candidate_id']}")
    return by_id


def validate_current_candidate_state_partition(
    candidate_catalog: Mapping[str, Mapping[str, Any]],
    candidate_states: Mapping[str, Mapping[str, Any]],
    risk_rows: Sequence[Mapping[str, Any]],
    confirmed_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Require the Strategy B candidate state sidecars to cover every current direct state."""
    if set(candidate_states) != set(candidate_catalog):
        raise FinalReviewError("Current integrity decision catalog does not match near_duplicates.csv.")
    expected_unresolved = {
        candidate_id
        for candidate_id, state in candidate_states.items()
        if state.get("decision_state") in split_v2.UNRESOLVED_DECISION_STATES
    }
    expected_confirmed = {
        candidate_id
        for candidate_id, state in candidate_states.items()
        if state.get("decision_state") == "same_image_variant"
    }
    if {row["candidate_id"] for row in risk_rows} != expected_unresolved:
        raise FinalReviewError(
            "Strategy B unresolved-risk CSV does not cover every current unresolved direct candidate."
        )
    if {row["candidate_id"] for row in confirmed_rows} != expected_confirmed:
        raise FinalReviewError(
            "Strategy B confirmed-constraint CSV does not cover every current direct same-image decision."
        )


def load_strategy_b_bundle(
    strategy_b_dir: Path,
    *,
    near_duplicates_path: Path = NEAR_DUPLICATES_PATH,
    candidate_states: Mapping[str, Mapping[str, Any]] | None = None,
) -> JsonDict:
    """Load and cross-check the immutable Strategy B evidence sidecars at runtime."""
    paths = strategy_b_paths(strategy_b_dir)
    bundle_root = paths["strategy_b_dir"].parent
    if not paths["strategy_b_dir"].is_dir() or (bundle_root / ".incomplete_candidate_bundle").exists():
        raise FinalReviewError("Strategy B candidate bundle is incomplete or not a regular directory.")
    for key, path in paths.items():
        if key == "strategy_b_dir":
            continue
        if not path.is_file() or path.is_symlink():
            raise FinalReviewError(f"Required Strategy B artifact is missing or unsafe: {path}")
    validation = read_json_object(paths["validation"], "Strategy B validation report")
    evaluation_report = read_json_object(paths["evaluation"], "Strategy B evaluation report")
    comparison = read_json_object(paths["comparison_json"], "v2 comparison report")
    generation = read_json_object(paths["generation_report"], "v2 candidate generation report")
    if any(
        (
            generation.get("schema_version") != "2.0",
            generation.get("candidate_version") != split_v2.CANDIDATE_VERSION,
            generation.get("candidate_status") != split_v2.CANDIDATE_STATUS,
        )
    ):
        raise FinalReviewError("Strategy B parent generation report is not a supported non-activated v2 bundle.")
    activation = require_mapping(generation.get("activation"), "v2 generation activation")
    if activation.get("strategy_selected") is not False or activation.get("split_activated") is not False:
        raise FinalReviewError("Strategy B parent generation report does not represent a non-activated bundle.")
    if any(
        (
            validation.get("schema_version") != "2.0",
            validation.get("candidate_version") != split_v2.CANDIDATE_VERSION,
            validation.get("strategy_id") != split_v2.STRATEGY_B,
            validation.get("candidate_status") != split_v2.CANDIDATE_STATUS,
            validation.get("validation_status") != "passed_candidate_constraints",
        )
    ):
        raise FinalReviewError("Strategy B validation report is not a passed non-activated v2 candidate.")
    if any(
        (
            evaluation_report.get("schema_version") != "2.0",
            evaluation_report.get("candidate_version") != split_v2.CANDIDATE_VERSION,
            evaluation_report.get("strategy_id") != split_v2.STRATEGY_B,
            evaluation_report.get("candidate_status") != split_v2.CANDIDATE_STATUS,
        )
    ):
        raise FinalReviewError("Strategy B evaluation report is not a supported v2 candidate.")
    split_by_group = normalize_split_manifest(
        read_csv_exact(paths["split_manifest"], split_v2.SPLIT_MANIFEST_FIELDS, "Strategy B split manifest")
    )
    source_by_path = normalize_source_manifest(
        read_csv_exact(paths["source_manifest"], split_v2.SOURCE_MANIFEST_FIELDS, "Strategy B source manifest"),
        split_by_group,
    )
    risk_rows = normalize_risk_rows(
        read_csv_exact(paths["risk"], split_v2.RISK_FIELDS, "Strategy B unresolved risk CSV"),
        split_by_group,
        source_by_path,
    )
    cross_class_rows = normalize_cross_class_rows(
        read_csv_exact(paths["cross_class"], split_v2.CROSS_CLASS_FIELDS, "Strategy B cross-class CSV"),
        split_by_group,
        source_by_path,
    )
    confirmed_rows = normalize_confirmed_rows(
        read_csv_exact(paths["confirmed"], split_v2.CONFIRMED_FIELDS, "Strategy B confirmed constraint CSV"),
        split_by_group,
        source_by_path,
    )
    candidate_catalog = validate_direct_candidate_catalog(
        near_duplicates_path, risk_rows, cross_class_rows
    )
    if candidate_states is not None:
        validate_current_candidate_state_partition(
            candidate_catalog, candidate_states, risk_rows, confirmed_rows
        )
    optimization = normalize_optimization_rows(
        read_csv_exact(paths["optimization_log"], split_v2.OPTIMIZATION_FIELDS, "Strategy B optimization log")
    )
    split_v2.validate_comparison_payload(comparison)
    comparison_rows = split_v2.read_comparison_csv(paths["comparison_csv"])
    evaluation = require_mapping(evaluation_report.get("evaluation"), "Strategy B evaluation_report.evaluation")
    derived_manifest_evaluation = derive_strategy_b_manifest_evaluation(split_by_group, source_by_path)
    validate_evaluation_manifest_counts(evaluation, derived_manifest_evaluation)
    validate_shared_risk_weighting(evaluation, "Strategy B evaluation report")
    for label, comparison_evaluation in (
        ("Existing validated split", require_mapping(comparison.get("reference_existing_validated_split"), "comparison reference evaluation")),
        ("Strategy A", require_mapping(comparison.get("strategy_a"), "comparison Strategy A evaluation")),
        ("Strategy B", require_mapping(comparison.get("strategy_b"), "comparison Strategy B evaluation")),
    ):
        validate_shared_risk_weighting(comparison_evaluation, label)
    risk_metrics = require_mapping(evaluation.get("unresolved_near_duplicate_risk"), "Strategy B risk metrics")
    cross_count = sum(row["is_cross_split_risk"] for row in risk_rows)
    weighted_risk = sum(row["risk_weight"] for row in risk_rows if row["is_cross_split_risk"])
    if risk_metrics.get("cross_split_candidate_relationship_count") != cross_count or risk_metrics.get("weighted_cross_split_risk") != weighted_risk:
        raise FinalReviewError("Strategy B evaluation risk totals do not match the shared direct-risk CSV weighting.")
    cross_metrics = require_mapping(evaluation.get("cross_class_conflicts"), "Strategy B cross-class metrics")
    unresolved_cross_class = [
        row for row in cross_class_rows if row["decision_state"] in split_v2.UNRESOLVED_DECISION_STATES
    ]
    if any(
        (
            cross_metrics.get("automatic_direct_cross_class_candidate_count") != len(cross_class_rows),
            cross_metrics.get("unresolved_direct_cross_class_candidate_count") != len(unresolved_cross_class),
            cross_metrics.get("unresolved_direct_cross_class_candidates_spanning_splits")
            != sum(row["direct_relationship_placement"] == "cross_candidate_split" for row in unresolved_cross_class),
        )
    ):
        raise FinalReviewError("Strategy B cross-class evaluation totals do not match its preserved cross-class CSV.")
    optimization_report = require_mapping(
        evaluation_report.get("risk_aware_optimization"), "Strategy B risk-aware optimization"
    )
    if optimization_report.get("accepted_operation_count") != len(optimization):
        raise FinalReviewError("Strategy B optimization report does not match its accepted-operation log.")
    if optimization and optimization_report.get("final_weighted_cross_split_risk") != optimization[-1]["weighted_cross_split_risk_after"]:
        raise FinalReviewError("Strategy B optimization final risk does not match the log.")
    assignments = {group_id: row["proposed_split"] for group_id, row in split_by_group.items()}
    if evaluation.get("assignment_fingerprint") != split_v2.assignment_fingerprint(assignments):
        raise FinalReviewError("Strategy B evaluation assignment fingerprint does not match its split manifest.")
    comparison_strategy_b = require_mapping(comparison.get("strategy_b"), "comparison Strategy B evaluation")
    if json.dumps(comparison_strategy_b, ensure_ascii=False, sort_keys=True) != json.dumps(evaluation, ensure_ascii=False, sort_keys=True):
        raise FinalReviewError("Root comparison Strategy B evaluation differs from Strategy B evaluation_report.json.")
    generation_strategy_b = require_mapping(generation.get("strategy_b"), "generation Strategy B")
    if json.dumps(generation_strategy_b.get("evaluation"), ensure_ascii=False, sort_keys=True) != json.dumps(evaluation, ensure_ascii=False, sort_keys=True):
        raise FinalReviewError("Candidate generation report Strategy B evaluation differs from evaluation_report.json.")
    generation_validation = require_mapping(generation_strategy_b.get("validation"), "generation Strategy B validation")
    for key in ("schema_version", "candidate_version", "strategy_id", "candidate_status", "validation_status", "checks", "limitations"):
        if generation_validation.get(key) != validation.get(key):
            raise FinalReviewError("Candidate generation report Strategy B validation differs from validation_report.json.")
    expected_comparison_rows = split_v2.comparison_rows(
        require_mapping(comparison.get("reference_existing_validated_split"), "comparison reference evaluation"),
        require_mapping(comparison.get("strategy_a"), "comparison Strategy A evaluation"),
        evaluation,
    )
    normalized_expected_rows = [
        {key: str(value) for key, value in expected.items()} for expected in expected_comparison_rows
    ]
    if comparison_rows != normalized_expected_rows:
        raise FinalReviewError("Root comparison CSV does not match the shared v2 comparison weighting and evaluations.")
    return {
        "paths": paths,
        "validation": validation,
        "evaluation_report": evaluation_report,
        "evaluation": evaluation,
        "comparison": comparison,
        "generation_report": generation,
        "comparison_rows": comparison_rows,
        "split_by_group": split_by_group,
        "source_by_path": source_by_path,
        "candidate_catalog": candidate_catalog,
        "risk_rows": risk_rows,
        "confirmed_rows": confirmed_rows,
        "cross_class_rows": cross_class_rows,
        "optimization_rows": optimization,
        "artifact_metadata": {
            **{
                key: artifact_metadata(path)
                for key, path in paths.items()
                if key != "strategy_b_dir"
            },
            "near_duplicates_catalog": artifact_metadata(near_duplicates_path),
        },
    }


def current_ledger_overlay(
    subjects: Iterable[Mapping[str, Any]], ledger_path: Path
) -> dict[str, JsonDict]:
    """Read existing candidate ledger events without replacing the ledger or queue."""
    candidate_ids = {subject["candidate_id"] for subject in subjects}
    if not candidate_ids or not ledger_path.exists():
        return {}
    try:
        entries = integrity.read_decision_ledger(ledger_path)
    except integrity.DataIntegrityReviewError as exception:
        raise FinalReviewError(f"Decision ledger is invalid: {exception}") from exception
    relevant = [
        {**entry, "decision_source": "data_integrity_review_decision_ledger"}
        for entry in entries
        if entry["subject_type"] == "candidate" and entry["subject_id"] in candidate_ids
    ]
    resolutions = integrity.resolve_decision_states(
        {"candidate": candidate_ids, "component": set(), "exact_group": set()}, relevant
    )
    events_by_id: dict[str, list[JsonDict]] = defaultdict(list)
    for event in relevant:
        events_by_id[event["subject_id"]].append(event)
    overlay: dict[str, JsonDict] = {}
    for candidate_id in candidate_ids:
        events = sorted(
            events_by_id[candidate_id], key=lambda event: (event["reviewed_at_utc"], event["event_id"])
        )
        if not events:
            continue
        resolution = resolutions[("candidate", candidate_id)]
        overlay[candidate_id] = {
            "review_decision_state": resolution["decision_state"],
            "reviewed": resolution["reviewed"],
            "review_events": [
                {
                    key: event[key]
                    for key in integrity.DECISION_LEDGER_FIELDS
                }
                for event in events
            ],
            "review_state_source": "data_integrity_review_decision_ledger",
        }
    return overlay


def _assert_overlap_consistency(existing: Mapping[str, Any], incoming: Mapping[str, Any]) -> None:
    """Reject conflicting duplicate candidate evidence instead of choosing one sidecar."""
    for field in (
        "image_a_path",
        "image_b_path",
        "class_a",
        "class_b",
        "exact_group_id_a",
        "exact_group_id_b",
        "proposed_split_a",
        "proposed_split_b",
        "hamming_distance",
        "similarity",
        "decision_state",
        "integrity_priority",
    ):
        if existing.get(field) != incoming.get(field):
            raise FinalReviewError(
                f"Strategy B sidecars disagree for candidate {existing.get('candidate_id')} field {field}."
            )


def build_review_subjects(bundle: Mapping[str, Any], ledger_path: Path) -> list[JsonDict]:
    """Deduplicate residual-risk and cross-class review subjects by candidate ID."""
    subjects: dict[str, JsonDict] = {}
    for risk in bundle["risk_rows"]:
        if not risk["is_cross_split_risk"]:
            continue
        subject = {
            **risk,
            "is_residual_cross_split": True,
            "is_cross_class_review": bool(risk["cross_class"]),
            "subject_sources": ["unresolved_near_duplicate_risk"],
        }
        subjects[subject["candidate_id"]] = subject
    for conflict in bundle["cross_class_rows"]:
        candidate_id = conflict["candidate_id"]
        if candidate_id in subjects:
            _assert_overlap_consistency(subjects[candidate_id], conflict)
            subjects[candidate_id]["is_cross_class_review"] = True
            subjects[candidate_id]["subject_sources"].append("cross_class_conflicts")
            continue
        subjects[candidate_id] = {
            **conflict,
            "risk_weight": split_v2.RISK_WEIGHTS[conflict["integrity_priority"]],
            "source_provenance_cross_split": False,
            "is_cross_split_risk": conflict["direct_relationship_placement"] == "cross_candidate_split",
            "is_residual_cross_split": conflict["direct_relationship_placement"] == "cross_candidate_split",
            "is_cross_class_review": True,
            "subject_sources": ["cross_class_conflicts"],
        }
    if len(subjects) > MAX_DASHBOARD_SUBJECTS:
        raise FinalReviewError(
            "Final review subject count exceeds the bounded dashboard maximum. Narrow the "
            "review policy rather than embedding unbounded MRI thumbnails."
        )
    overlay = current_ledger_overlay(subjects.values(), ledger_path)
    records: list[JsonDict] = []
    for candidate_id, subject in subjects.items():
        output = dict(subject)
        output.update(overlay.get(candidate_id, {}))
        output.setdefault("review_decision_state", output["decision_state"])
        output.setdefault("reviewed", output["decision_state"] in split_v2.FINAL_DIRECT_CANDIDATE_STATES)
        output.setdefault("review_events", [])
        output.setdefault("review_state_source", "strategy_b_candidate_snapshot")
        records.append(output)
    return sorted(
        records,
        key=lambda record: (
            0 if record["is_residual_cross_split"] else 1,
            {"P1": 1, "P2": 2, "P3": 3}[record["integrity_priority"]],
            record["hamming_distance"],
            record["candidate_id"],
        ),
    )


def dashboard_image_url(html_path: Path, data_root: Path, logical_path: str) -> str:
    """Create a safe served-file original-image link for a nested dashboard location."""
    path = asset_embedding.safe_relative_path(logical_path, "MRI image path")
    relative_root = os.path.relpath(data_root.resolve(), html_path.parent.resolve()).replace(os.sep, "/")
    if relative_root.startswith("/"):
        raise FinalReviewError("Dashboard image root must resolve to a relative URL path.")
    return relative_root.rstrip("/") + "/" + quote(path, safe="/")


def verify_dashboard_source_images(
    subjects: Iterable[Mapping[str, Any]],
    source_by_path: Mapping[str, Mapping[str, Any]],
    data_root: Path,
    max_image_pixels: int,
) -> JsonDict:
    """Verify every displayed MRI's current decoded pixels against Strategy B source evidence.

    Final-review decisions must never be based on a replacement image rendered with stale
    class/group metadata. This performs the same EXIF-normalized decoded-pixel hash check
    used by the group planner, without rerunning pHash discovery.
    """
    from PIL import Image, ImageOps, UnidentifiedImageError

    Image.MAX_IMAGE_PIXELS = max_image_pixels
    paths = sorted(
        {
            subject[f"image_{side}_path"]
            for subject in subjects
            for side in ("a", "b")
        }
    )
    fingerprint = hashlib.sha256()
    for logical_path in paths:
        source = source_by_path.get(logical_path)
        if source is None:
            raise FinalReviewError(f"Displayed review image is absent from Strategy B source manifest: {logical_path}")
        path = asset_embedding.safe_regular_file(data_root, logical_path)
        if path is None:
            raise FinalReviewError(f"Displayed review image is missing or unsafe: {logical_path}")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(path) as opened:
                    if opened.width * opened.height > max_image_pixels:
                        raise ValueError("image_exceeds_pixel_limit")
                    opened.load()
                    image = ImageOps.exif_transpose(opened)
                    image.load()
                    decoded_digest = planner.decoded_pixel_sha256(image)
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Warning,
            Image.DecompressionBombError,
        ) as exception:
            raise FinalReviewError(
                f"Displayed review image cannot be safely verified: {logical_path} ({exception.__class__.__name__})"
            ) from exception
        if decoded_digest != source["pixel_sha256"]:
            raise FinalReviewError(
                f"Displayed review image decoded-pixel hash differs from Strategy B evidence: {logical_path}"
            )
        raw_digest = sha256_file(path)
        fingerprint.update(f"{logical_path}\t{path.stat().st_size}\t{raw_digest}\t{decoded_digest}\n".encode("utf-8"))
    return {
        "displayed_image_count": len(paths),
        "displayed_source_fingerprint": fingerprint.hexdigest(),
        "decoded_pixel_hashes_verified": True,
    }


def strategy_b_artifact_fingerprint(bundle: Mapping[str, Any]) -> str:
    """Fingerprint the exact Strategy B sidecars that feed dashboard review content."""
    metadata = bundle["artifact_metadata"]
    encoded = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def add_dashboard_image_urls(subjects: Iterable[Mapping[str, Any]], html_path: Path, data_root: Path) -> list[JsonDict]:
    """Attach derived original-file links; raw URLs are never accepted from sidecar data."""
    records: list[JsonDict] = []
    for subject in subjects:
        output = dict(subject)
        for side in ("a", "b"):
            output[f"image_{side}_path"] = asset_embedding.safe_relative_path(
                str(output[f"image_{side}_path"]), f"image_{side}_path"
            )
            output[f"image_{side}_url"] = dashboard_image_url(
                html_path, data_root, output[f"image_{side}_path"]
            )
        records.append(output)
    return records


def embedding_options_from_args(args: argparse.Namespace) -> asset_embedding.EmbeddingOptions:
    """Create bounded thumbnail and figure embedding options from explicit CLI inputs."""
    options = asset_embedding.EmbeddingOptions(
        thumbnail_max_width=args.thumbnail_max_width,
        thumbnail_max_height=args.thumbnail_max_height,
        thumbnail_jpeg_quality=args.thumbnail_jpeg_quality,
        max_thumbnail_bytes=args.max_thumbnail_bytes,
        max_figure_bytes=args.max_embedded_figure_bytes,
        max_total_bytes=args.max_embedded_total_bytes,
        max_image_pixels=args.max_image_pixels,
    )
    try:
        options.validate()
    except asset_embedding.AssetEmbeddingError as exception:
        raise FinalReviewError(f"Invalid embedding options: {exception}") from exception
    return options


def prepare_dashboard_assets(
    subjects: Iterable[Mapping[str, Any]],
    data_root: Path,
    figures_root: Path,
    options: asset_embedding.EmbeddingOptions,
) -> JsonDict:
    """Embed only deduplicated bounded thumbnails and dashboard-owned PNG figures."""
    image_paths = sorted(
        {
            subject[f"image_{side}_path"]
            for subject in subjects
            for side in ("a", "b")
        }
    )
    try:
        return asset_embedding.prepare_embedded_assets(
            data_root=data_root,
            figures_root=figures_root,
            image_paths=image_paths,
            figure_references=FIGURE_REFERENCES,
            options=options,
        )
    except asset_embedding.AssetEmbeddingError as exception:
        raise FinalReviewError(f"Could not prepare final-review embedded assets: {exception}") from exception


def _comparison_evaluations(comparison: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any], str]]:
    """Read the three actual comparison evaluations using the shared v2 JSON schema."""
    return [
        ("Existing validated split", require_mapping(comparison["reference_existing_validated_split"], "reference evaluation"), "#64748b"),
        ("Strategy A", require_mapping(comparison["strategy_a"], "Strategy A evaluation"), "#2563eb"),
        ("Strategy B", require_mapping(comparison["strategy_b"], "Strategy B evaluation"), "#059669"),
    ]


def create_dashboard_figures(
    figures_dir: Path, bundle: Mapping[str, Any]
) -> dict[str, str]:
    """Create new dashboard-only figures without overwriting candidate evidence PNGs."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exception:  # pragma: no cover - deployment dependency.
        raise FinalReviewError("Matplotlib is required to create final-review visualizations.") from exception
    figures_dir.mkdir(parents=True, exist_ok=True)
    comparison = bundle["comparison"]
    evaluations = _comparison_evaluations(comparison)
    class_names = sorted(
        {
            row["class_name"]
            for _, evaluation, _ in evaluations
            for row in evaluation.get("class_distribution", [])
        },
        key=str.casefold,
    )
    figure, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    width = 0.23
    for axis, (label, evaluation, color) in zip(axes, evaluations):
        by_class = {
            row["class_name"]: row["canonical_model_images_by_split"]
            for row in evaluation.get("class_distribution", [])
        }
        positions = list(range(len(class_names)))
        for offset, split, shade in ((-width, "Train", color), (0, "Validation", "#f59e0b"), (width, "Test", "#8b5cf6")):
            axis.bar(
                [position + offset for position in positions],
                [by_class.get(class_name, {}).get(split, 0) for class_name in class_names],
                width,
                label=split,
                color=shade,
            )
        axis.set_title(label)
        axis.set_xticks(positions, class_names, rotation=28, ha="right")
        axis.set_ylabel("Canonical model images")
    axes[0].legend()
    figure.suptitle("Class distribution from the v2 comparison evidence", fontweight="bold")
    figure.tight_layout()
    class_path = figures_dir / "class_distribution.png"
    figure.savefig(class_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    figure, left = plt.subplots(figsize=(10, 5))
    labels = [label for label, _, _ in evaluations]
    counts = [
        require_mapping(evaluation.get("unresolved_near_duplicate_risk"), "risk metrics")[
            "cross_split_candidate_relationship_count"
        ]
        for _, evaluation, _ in evaluations
    ]
    weights = [
        require_mapping(evaluation.get("unresolved_near_duplicate_risk"), "risk metrics")[
            "weighted_cross_split_risk"
        ]
        for _, evaluation, _ in evaluations
    ]
    positions = list(range(len(labels)))
    bars = left.bar(positions, counts, color=[color for _, _, color in evaluations])
    left.set_xticks(positions, labels)
    left.set_ylabel("Unresolved direct relationships spanning splits")
    left.set_title("Strategy B direct-risk reduction", fontweight="bold")
    for bar, count in zip(bars, counts):
        left.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(count), ha="center", va="bottom")
    right = left.twinx()
    right.plot(positions, weights, marker="o", linewidth=2, color="#b45309")
    right.set_ylabel("Shared P1/P2/P3 weighted cross-split risk")
    figure.tight_layout()
    risk_path = figures_dir / "risk_reduction.png"
    figure.savefig(risk_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    rows = bundle["optimization_rows"]
    final_risk = require_mapping(
        bundle["evaluation"].get("unresolved_near_duplicate_risk"), "Strategy B risk metrics"
    )["weighted_cross_split_risk"]
    figure, axis = plt.subplots(figsize=(10, 4.5))
    if rows:
        x_values = [0, *range(1, len(rows) + 1)]
        y_values = [rows[0]["weighted_cross_split_risk_before"], *[row["weighted_cross_split_risk_after"] for row in rows]]
        axis.step(x_values, y_values, where="post", color="#059669", linewidth=2)
        axis.scatter(x_values, y_values, color="#047857", s=22)
        axis.set_xlabel("Accepted optimization operation")
    else:
        axis.scatter([0], [final_risk], color="#059669")
        axis.set_xlabel("Accepted optimization operation")
    axis.set_ylabel("Weighted direct cross-split risk")
    axis.set_title("Strategy B optimization convergence", fontweight="bold")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    convergence_path = figures_dir / "optimization_convergence.png"
    figure.savefig(convergence_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return {reference: reference for reference in FIGURE_REFERENCES}


def validate_shared_risk_weighting(evaluation: Mapping[str, Any], label: str) -> None:
    """Require every compared strategy to use v2's documented P1/P2/P3 weights."""
    risk = require_mapping(evaluation.get("unresolved_near_duplicate_risk"), f"{label} risk")
    by_priority = require_mapping(risk.get("by_integrity_priority"), f"{label} risk by priority")
    total_count = 0
    total_weight = 0
    for priority, weight in split_v2.RISK_WEIGHTS.items():
        record = require_mapping(by_priority.get(priority), f"{label} {priority} risk")
        count = record.get("cross_split_relationship_count")
        weighted = record.get("weighted_cross_split_risk")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise FinalReviewError(f"{label} {priority} cross-split count is invalid.")
        if weighted != count * weight:
            raise FinalReviewError(f"{label} {priority} does not use the shared Strategy B risk weight.")
        total_count += count
        total_weight += weighted
    if risk.get("cross_split_candidate_relationship_count") != total_count or risk.get("weighted_cross_split_risk") != total_weight:
        raise FinalReviewError(f"{label} risk totals do not reconcile with P1/P2/P3 weighting.")


def dashboard_metrics(bundle: Mapping[str, Any], subjects: Sequence[Mapping[str, Any]]) -> JsonDict:
    """Compute display metrics strictly from actual sidecars and current ledger overlay."""
    evaluation = bundle["evaluation"]
    risk = require_mapping(evaluation.get("unresolved_near_duplicate_risk"), "Strategy B risk")
    conflicts = require_mapping(evaluation.get("cross_class_conflicts"), "Strategy B cross-class")
    optimization = require_mapping(
        bundle["evaluation_report"].get("risk_aware_optimization"), "Strategy B optimization"
    )
    decisions = Counter(subject["review_decision_state"] for subject in subjects)
    priorities = Counter(subject["integrity_priority"] for subject in subjects)
    return {
        "canonical_model_images": evaluation.get("included_canonical_model_image_count"),
        "split_counts": evaluation.get("split_counts"),
        "residual_cross_split_relationships": risk.get("cross_split_candidate_relationship_count"),
        "residual_weighted_risk": risk.get("weighted_cross_split_risk"),
        "residual_by_priority": risk.get("by_integrity_priority"),
        "unresolved_cross_class_candidates": conflicts.get("unresolved_direct_cross_class_candidate_count"),
        "cross_class_candidates_spanning_splits": conflicts.get(
            "unresolved_direct_cross_class_candidates_spanning_splits"
        ),
        "accepted_optimization_operations": optimization.get("accepted_operation_count"),
        "completed_optimization_passes": optimization.get("completed_passes"),
        "review_subject_count": len(subjects),
        "review_subject_priority_counts": {priority: priorities[priority] for priority in ("P1", "P2", "P3")},
        "review_progress": {
            "reviewed": sum(count for state, count in decisions.items() if state != "pending"),
            "pending": decisions["pending"],
            "same_image_variant": decisions["same_image_variant"],
            "distinct_images": decisions["distinct_images"],
            "likely_related": decisions["likely_related"],
            "uncertain": decisions["uncertain"],
            "conflicting_human_decisions": decisions["conflicting_human_decisions"],
        },
    }


def render_dashboard_html(
    subjects: Sequence[Mapping[str, Any]],
    bundle: Mapping[str, Any],
    metrics: Mapping[str, Any],
    assets: Mapping[str, Any],
    *,
    page_size: int,
) -> str:
    """Render an interactive, self-contained review dashboard using DOM-safe JS only."""
    payload = {
        "dashboardVersion": DASHBOARD_VERSION,
        "dashboardStatus": DASHBOARD_STATUS,
        "reviewSubjects": [dict(subject) for subject in subjects],
        "comparison": bundle["comparison"],
        "comparisonRows": bundle["comparison_rows"],
        "strategyEvaluation": bundle["evaluation"],
        "optimization": bundle["evaluation_report"]["risk_aware_optimization"],
        "metrics": dict(metrics),
        "pageSize": page_size,
        "allowedDecisions": list(integrity.ALLOWED_DECISIONS),
        "ledgerFields": integrity.DECISION_LEDGER_FIELDS,
        "embeddedFigures": assets["figures"],
        "embeddedImages": assets["images"],
        "assetEmbedding": assets["metrics"],
        "strategyBArtifactMetadata": bundle.get("artifact_metadata", {}),
        "strategyBArtifactFingerprint": (
            strategy_b_artifact_fingerprint(bundle) if "artifact_metadata" in bundle else ""
        ),
        "sourceVerification": bundle.get("source_verification", {}),
    }
    embedded_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\">
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
{near_review.dashboard_document_base_markup()}
<title>NeuroScope AI Strategy B Final Review</title>
<style>
:root {{ --ink:#172033; --muted:#64748b; --line:#d8e1ed; --bg:#f4f7fb; --panel:#fff; --p1:#991b1b; --p2:#b45309; --p3:#0f766e; }}
* {{ box-sizing:border-box; }} body {{ margin:0; color:var(--ink); background:var(--bg); font:14px/1.45 -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif; }}
header {{ padding:26px max(18px,calc((100vw - 1550px)/2)); background:#0f172a; color:#fff; }} h1 {{ margin:0 0 8px; font-size:26px; }} h2 {{ margin:24px 0 10px; }} .note {{ max-width:1180px; color:#dbeafe; }} main {{ max-width:1550px; margin:0 auto; padding:18px; }}
.notice {{ border-left:5px solid #b45309; padding:12px; background:#fff7ed; border-radius:7px; margin:0 0 16px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; }} .metric {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px; box-shadow:0 1px 2px #0f172a12; }} .metric .value {{ display:block; font-size:22px; font-weight:750; }} .metric .label {{ color:var(--muted); font-size:12px; }}
#comparisonTable table {{ width:100%; border-collapse:collapse; background:#fff; }} #comparisonTable th,#comparisonTable td {{ border:1px solid var(--line); padding:7px; text-align:left; overflow-wrap:anywhere; }} #comparisonTable th {{ background:#e8eef5; }}
.charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; }} .charts figure {{ margin:0; background:#fff; border:1px solid var(--line); border-radius:10px; padding:9px; }} .charts img {{ width:100%; height:255px; object-fit:contain; display:block; background:#fbfdff; }} .chartUnavailable {{ min-height:255px; display:grid; place-items:center; text-align:center; padding:12px; color:var(--muted); background:#fbfdff; }}
.controls,.reviewTools {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:11px; padding:14px; background:#fff; border:1px solid var(--line); border-radius:10px; }} label {{ display:grid; gap:4px; font-weight:650; }} input,select,textarea,button {{ font:inherit; border:1px solid #b8c5d5; border-radius:7px; padding:8px; background:#fff; }} textarea {{ min-height:70px; resize:vertical; }} button {{ cursor:pointer; font-weight:650; background:#edf3f9; }} button:disabled {{ cursor:not-allowed; opacity:.55; }}
.status {{ margin:12px 0; color:var(--muted); }} .pagination {{ display:flex; align-items:center; justify-content:space-between; gap:12px; margin:16px 0; }} #cards {{ display:grid; gap:16px; }} .subject {{ background:#fff; border:1px solid var(--line); border-left:7px solid var(--p3); border-radius:10px; padding:15px; }} .subject.p1 {{ border-left-color:var(--p1); }} .subject.p2 {{ border-left-color:var(--p2); }} .head {{ display:flex; gap:8px; align-items:baseline; flex-wrap:wrap; }} .badge {{ font-size:12px; border-radius:999px; background:#e8eef5; padding:3px 8px; }} .priority {{ font-weight:800; }}
.images {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; margin-top:13px; }} figure {{ margin:0; border:1px solid var(--line); border-radius:8px; padding:8px; background:#fbfdff; }} .images img {{ display:block; width:100%; height:260px; object-fit:contain; cursor:zoom-in; background:#e8edf4; }} figcaption {{ margin-top:8px; overflow-wrap:anywhere; }} .unavailable {{ min-height:260px; display:grid; place-items:center; padding:10px; text-align:center; color:#991b1b; background:#fef2f2; border:1px dashed #ef4444; }} .meta {{ display:grid; grid-template-columns:max-content 1fr; gap:3px 9px; margin:0; }} .meta dt {{ color:var(--muted); }} .meta dd {{ margin:0; overflow-wrap:anywhere; }} .decision {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; margin-top:14px; padding-top:12px; border-top:1px solid var(--line); }} .decision textarea {{ grid-column:span 2; }} .decision .wide {{ grid-column:span 3; }}
dialog {{ max-width:min(96vw,1000px); width:auto; border:1px solid var(--line); border-radius:10px; padding:14px; }} dialog::backdrop {{ background:#0f172acc; }} dialog img {{ max-width:88vw; max-height:76vh; object-fit:contain; display:block; margin:auto; }} .dialogHead {{ display:flex; justify-content:space-between; align-items:center; gap:14px; margin-bottom:10px; }}
@media (max-width:800px) {{ .images,.decision {{ grid-template-columns:1fr; }} .decision textarea,.decision .wide {{ grid-column:span 1; }} .images img {{ height:220px; }} }}
</style>
</head>
<body>
<header><h1>NeuroScope AI · Strategy B Final Review</h1><div class=\"note\">This dashboard reviews direct pHash candidate evidence after Strategy B. It does not confirm duplicates, relabel classes, infer patients, activate a dataset, or train a model. Visible images are bounded Data URIs to avoid JupyterLab blob-frame image-request failures. Browser decision edits are drafts only until you explicitly export and import them through the server-side append-only ledger action.</div></header>
<main>
<div class=\"notice\"><strong>Dataset approval remains blocked.</strong> Review residual direct cross-split and cross-class evidence. Exporting a decision CSV does not persist it. Use the documented SageMaker import command for validation and append-only ledger recording.</div>
<section class=\"cards\" id=\"executiveCards\" aria-live=\"polite\"></section>
<h2>Existing split vs Strategy A vs Strategy B</h2>
<div id=\"comparisonTable\" aria-live=\"polite\"></div>
<h2>Evidence visualizations</h2>
<section class=\"charts\" aria-label=\"Strategy B evidence visualizations\">
<figure data-figure-reference=\"figures/class_distribution.png\"><a href=\"figures/class_distribution.png\" target=\"_blank\" rel=\"noopener\"><div class=\"chartUnavailable\" data-chart-asset role=\"img\" aria-label=\"Class distribution visualization\">Embedded chart unavailable.</div></a><figcaption>Existing split, Strategy A, and Strategy B class distribution</figcaption></figure>
<figure data-figure-reference=\"figures/risk_reduction.png\"><a href=\"figures/risk_reduction.png\" target=\"_blank\" rel=\"noopener\"><div class=\"chartUnavailable\" data-chart-asset role=\"img\" aria-label=\"Risk reduction visualization\">Embedded chart unavailable.</div></a><figcaption>Shared P1/P2/P3 direct-risk comparison</figcaption></figure>
<figure data-figure-reference=\"figures/optimization_convergence.png\"><a href=\"figures/optimization_convergence.png\" target=\"_blank\" rel=\"noopener\"><div class=\"chartUnavailable\" data-chart-asset role=\"img\" aria-label=\"Optimization convergence visualization\">Embedded chart unavailable.</div></a><figcaption>Accepted Strategy B optimization operations</figcaption></figure>
</section>
<h2 id=\"reviewHeading\">Remaining review subjects</h2>
<section class=\"controls\" aria-label=\"Review subject filters\">
<label>Review section<select id=\"sectionFilter\"><option value=\"all\">All deduplicated subjects</option><option value=\"residual\">Residual cross-split gallery</option><option value=\"p1\">High-priority P1 review</option><option value=\"crossClass\">Cross-class conflict gallery</option></select></label>
<label>Search<input id=\"search\" placeholder=\"candidate ID, path, class, group\"></label>
<label>Class<select id=\"classFilter\"><option value=\"\">All classes</option></select></label>
<label>Priority<select id=\"priorityFilter\"><option value=\"\">All priorities</option></select></label>
<label>Decision state<select id=\"decisionFilter\"><option value=\"\">All states</option></select></label>
<label>Sort<select id=\"sort\"><option value=\"priority\">Residual risk / priority</option><option value=\"distance\">pHash distance</option><option value=\"similarity\">Similarity</option><option value=\"candidate\">Candidate ID</option></select></label>
</section>
<section class=\"reviewTools\" aria-label=\"Decision draft tools\" style=\"margin-top:12px\">
<label>Import a previously exported draft<input id=\"draftImport\" type=\"file\" accept=\".csv,text/csv\"></label>
<label>Draft status<span id=\"draftStatus\" class=\"status\">No unpersisted draft decisions.</span></label>
<div><button id=\"exportDraft\" type=\"button\">Export ledger-compatible decision draft</button></div>
</section>
<p id=\"filterStatus\" class=\"status\"></p>
<div class=\"pagination\"><button id=\"previous\" type=\"button\">Previous</button><span id=\"page\"></span><button id=\"next\" type=\"button\">Next</button></div>
<section id=\"cards\"></section>
<div class=\"pagination\"><button id=\"previousBottom\" type=\"button\">Previous</button><span></span><button id=\"nextBottom\" type=\"button\">Next</button></div>
</main>
<dialog id=\"zoomDialog\"><div class=\"dialogHead\"><strong id=\"zoomTitle\"></strong><button id=\"zoomClose\" type=\"button\">Close</button></div><img id=\"zoomImage\" alt=\"Expanded embedded MRI image\"><p><a id=\"zoomOriginal\" target=\"_blank\" rel=\"noopener\">Open original image in a new tab</a></p></dialog>
<script id=\"strategy-b-final-review-data\" type=\"application/json\">{embedded_json}</script>
<script>
(() => {{
  const data = JSON.parse(document.getElementById('strategy-b-final-review-data').textContent);
  const state = {{ page: 0, drafts: new Map() }};
  const $ = (id) => document.getElementById(id);
  const assetUrl = (value) => new URL(value, document.baseURI).href;
  const text = (value) => value === null || value === undefined || value === '' ? 'Unavailable' : String(value);
  const option = (select, value, label) => {{ const node=document.createElement('option'); node.value=value; node.textContent=label; select.append(node); }};
  const csvCell = (value) => `"${{String(value ?? '').replaceAll('"','""')}}"`;
  const selectedState = (subject) => state.drafts.get(subject.candidate_id)?.decision || subject.review_decision_state || subject.decision_state;
  const knownIds = new Set(data.reviewSubjects.map(subject => subject.candidate_id));
  const zoomDialog = $('zoomDialog');
  $('zoomClose').addEventListener('click', () => zoomDialog.close());
  const zoom = (source, title, originalUrl) => {{ $('zoomImage').src=source; $('zoomTitle').textContent=title; $('zoomOriginal').href=assetUrl(originalUrl); zoomDialog.showModal(); }};
  document.querySelectorAll('[data-figure-reference]').forEach((figure) => {{
    const reference=figure.dataset.figureReference; const holder=figure.querySelector('[data-chart-asset]'); const anchor=figure.querySelector('a'); const asset=data.embeddedFigures[reference];
    if (anchor) anchor.href=assetUrl(reference); if (!holder) return;
    if (asset && asset.status==='embedded') {{ const image=document.createElement('img'); image.src=asset.data_uri; image.alt=holder.getAttribute('aria-label') || 'Embedded final-review figure'; holder.replaceWith(image); }}
    else holder.textContent=`Embedded chart unavailable: ${{asset && asset.reason ? asset.reason : 'not_embedded'}}`;
  }});
  [...new Set(data.reviewSubjects.flatMap(subject => [subject.class_a,subject.class_b]))].sort((a,b)=>a.localeCompare(b)).forEach(value => option($('classFilter'),value,value));
  ['P1','P2','P3'].forEach(value => option($('priorityFilter'),value,value));
  [...new Set(data.reviewSubjects.map(subject => subject.review_decision_state || subject.decision_state))].sort().forEach(value => option($('decisionFilter'),value,value));
  function filtered() {{
    const query=$('search').value.trim().toLowerCase(); const section=$('sectionFilter').value; const className=$('classFilter').value; const priority=$('priorityFilter').value; const decision=$('decisionFilter').value;
    const rows=data.reviewSubjects.filter(subject => {{
      const searchable=[subject.candidate_id,subject.image_a_path,subject.image_b_path,subject.class_a,subject.class_b,subject.exact_group_id_a,subject.exact_group_id_b].join(' ').toLowerCase();
      const sectionMatch=section==='all' || (section==='residual' && subject.is_residual_cross_split) || (section==='p1' && subject.integrity_priority==='P1') || (section==='crossClass' && subject.is_cross_class_review);
      return sectionMatch && (!query || searchable.includes(query)) && (!className || subject.class_a===className || subject.class_b===className) && (!priority || subject.integrity_priority===priority) && (!decision || selectedState(subject)===decision);
    }});
    rows.sort((a,b) => {{ const sort=$('sort').value; if (sort==='candidate') return a.candidate_id.localeCompare(b.candidate_id); if (sort==='distance') return a.hamming_distance-b.hamming_distance || a.candidate_id.localeCompare(b.candidate_id); if (sort==='similarity') return b.similarity-a.similarity || a.candidate_id.localeCompare(b.candidate_id); return Number(b.is_residual_cross_split)-Number(a.is_residual_cross_split) || a.integrity_priority.localeCompare(b.integrity_priority) || a.hamming_distance-b.hamming_distance || a.candidate_id.localeCompare(b.candidate_id); }});
    return rows;
  }}
  function detail(label,value) {{ const dt=document.createElement('dt'); dt.textContent=label; const dd=document.createElement('dd'); dd.textContent=text(value); return [dt,dd]; }}
  function imagePanel(subject,side) {{
    const figure=document.createElement('figure'); const sourcePath=subject[`image_${{side}}_path`]; const originalUrl=subject[`image_${{side}}_url`]; const asset=data.embeddedImages[sourcePath];
    if (asset && asset.status==='embedded') {{ const image=document.createElement('img'); image.src=asset.data_uri; image.loading='lazy'; image.decoding='async'; image.alt=`${{subject.candidate_id}} image ${{side.toUpperCase()}} embedded thumbnail`; image.addEventListener('click',()=>zoom(asset.data_uri,`${{subject.candidate_id}} image ${{side.toUpperCase()}}`,originalUrl)); figure.append(image); }}
    else {{ const unavailable=document.createElement('div'); unavailable.className='unavailable'; unavailable.textContent=`Embedded thumbnail unavailable: ${{asset && asset.reason ? asset.reason : sourcePath}}`; figure.append(unavailable); }}
    const direct=document.createElement('a'); direct.href=assetUrl(originalUrl); direct.target='_blank'; direct.rel='noopener'; direct.textContent='Open original image in a new tab'; figure.append(direct);
    const caption=document.createElement('figcaption'); const list=document.createElement('dl'); list.className='meta'; [['Path',sourcePath],['Class',subject[`class_${{side}}`]],['Proposed split',subject[`proposed_split_${{side}}`]],['Exact group',subject[`exact_group_id_${{side}}`]],['Assignment unit',subject[`assignment_unit_id_${{side}}`]]].forEach(([label,value])=>list.append(...detail(label,value))); caption.append(list); figure.append(caption); return figure;
  }}
  function draftFor(subject) {{ return state.drafts.get(subject.candidate_id) || {{ decision:'', reviewerId:'', notes:'', evidence:`reports/split_v2/strategy_b/unresolved_near_duplicate_risk.csv#candidate_id=${{subject.candidate_id}}` }}; }}
  function decisionEditor(subject) {{
    const draft=draftFor(subject); const area=document.createElement('section'); area.className='decision';
    const decisionLabel=document.createElement('label'); decisionLabel.textContent='Draft decision'; const decision=document.createElement('select'); option(decision,'','No new decision'); data.allowedDecisions.forEach(value=>option(decision,value,value)); decision.value=draft.decision; decisionLabel.append(decision);
    const reviewerLabel=document.createElement('label'); reviewerLabel.textContent='Reviewer ID'; const reviewer=document.createElement('input'); reviewer.value=draft.reviewerId; reviewer.placeholder='reviewer@example.org'; reviewerLabel.append(reviewer);
    const notesLabel=document.createElement('label'); notesLabel.textContent='Reviewer notes'; const notes=document.createElement('textarea'); notes.value=draft.notes; notes.placeholder='Optional review rationale'; notesLabel.append(notes);
    const evidenceLabel=document.createElement('label'); evidenceLabel.textContent='Evidence references'; evidenceLabel.className='wide'; const evidence=document.createElement('input'); evidence.value=draft.evidence; evidenceLabel.append(evidence);
    const update=() => {{ state.drafts.set(subject.candidate_id,{{decision:decision.value,reviewerId:reviewer.value,notes:notes.value,evidence:evidence.value}}); updateDraftStatus(); }};
    [decision,reviewer,notes,evidence].forEach(node=>node.addEventListener('input',update)); area.append(decisionLabel,reviewerLabel,notesLabel,evidenceLabel); return area;
  }}
  function subjectCard(subject) {{
    const card=document.createElement('article'); card.className=`subject ${{subject.integrity_priority.toLowerCase()}}`; const head=document.createElement('div'); head.className='head'; const title=document.createElement('strong'); title.textContent=subject.candidate_id; head.append(title);
    [[`priority`,subject.integrity_priority],[`badge`,`pHash distance ${{subject.hamming_distance}}`],[`badge`,`similarity ${{subject.similarity}}`],[`badge`,subject.is_residual_cross_split?'residual cross-split':'not residual cross-split'],[`badge`,subject.is_cross_class_review?'cross-class review':'same-class'],[`badge`,`decision ${{selectedState(subject)}}`],[`badge`,`sources ${{subject.subject_sources.join(', ')}}`]].forEach(([kind,value])=>{{const badge=document.createElement('span'); badge.className=`badge ${{kind}}`; badge.textContent=value; head.append(badge);}}); card.append(head);
    const evidence=document.createElement('p'); evidence.textContent=`Direct candidate relationship. Proposed assignments: ${{subject.proposed_split_a}} / ${{subject.proposed_split_b}}. The pHash value is a review signal only; no identity, patient, or label conclusion is inferred.`; card.append(evidence);
    const images=document.createElement('div'); images.className='images'; images.append(imagePanel(subject,'a'),imagePanel(subject,'b')); card.append(images); card.append(decisionEditor(subject)); return card;
  }}
  function updateDraftStatus() {{ const count=[...state.drafts.values()].filter(draft=>draft.decision).length; $('draftStatus').textContent=count ? `${{count}} unpersisted draft decision(s). Export then run the SageMaker import command.` : 'No unpersisted draft decisions.'; }}
  function renderComparisonTable() {{ const host=$('comparisonTable'); host.replaceChildren(); const table=document.createElement('table'); const head=document.createElement('thead'); const headRow=document.createElement('tr'); ['Metric','Existing validated split','Strategy A','Strategy B'].forEach(value=>{{const cell=document.createElement('th');cell.textContent=value;headRow.append(cell);}}); head.append(headRow); const body=document.createElement('tbody'); const wanted=new Set(['included_canonical_model_images','Train_canonical_model_images','Validation_canonical_model_images','Test_canonical_model_images','unresolved_direct_candidate_relationships_spanning_splits','weighted_unresolved_cross_split_risk','unresolved_cross_class_candidates_spanning_splits','quarantined_canonical_groups']); (data.comparisonRows || []).filter(row=>wanted.has(row.metric)).forEach(row=>{{const tr=document.createElement('tr'); [row.metric,row.existing_validated_split,row.strategy_a_confirmed_group_baseline,row.strategy_b_direct_pair_risk_aware].forEach(value=>{{const cell=document.createElement('td');cell.textContent=text(value);tr.append(cell);}});body.append(tr);}}); table.append(head,body); host.append(table); }}
  function renderExecutive() {{ const metrics=data.metrics; const cards=[['Canonical model images',metrics.canonical_model_images],['Residual cross-split relationships',metrics.residual_cross_split_relationships],['Residual weighted risk',metrics.residual_weighted_risk],['Unresolved cross-class candidates',metrics.unresolved_cross_class_candidates],['Cross-class candidates spanning splits',metrics.cross_class_candidates_spanning_splits],['Accepted optimization operations',metrics.accepted_optimization_operations],['Completed optimization passes',metrics.completed_optimization_passes],['Deduplicated review subjects',metrics.review_subject_count]]; const host=$('executiveCards'); host.replaceChildren(); cards.forEach(([label,value])=>{{const card=document.createElement('div'); card.className='metric'; const number=document.createElement('span'); number.className='value'; number.textContent=text(value); const caption=document.createElement('span'); caption.className='label'; caption.textContent=label; card.append(number,caption); host.append(card);}}); }}
  function render() {{ const rows=filtered(); const pageCount=Math.max(1,Math.ceil(rows.length/data.pageSize)); state.page=Math.min(state.page,pageCount-1); const visible=rows.slice(state.page*data.pageSize,(state.page+1)*data.pageSize); const cards=$('cards'); cards.replaceChildren(); visible.forEach(subject=>cards.append(subjectCard(subject))); const section=$('sectionFilter').selectedOptions[0].textContent; $('reviewHeading').textContent=section; $('filterStatus').textContent=`Showing ${{visible.length}} of ${{rows.length}} filtered subjects; ${{data.reviewSubjects.length}} unique candidate IDs across residual-risk and cross-class evidence.`; $('page').textContent=`Page ${{state.page+1}} / ${{pageCount}}`; $('previous').disabled=$('previousBottom').disabled=state.page===0; $('next').disabled=$('nextBottom').disabled=state.page>=pageCount-1; updateDraftStatus(); }}
  const controls=['sectionFilter','search','classFilter','priorityFilter','decisionFilter','sort'].map($); controls.forEach(control=>control.addEventListener(control.id==='search'?'input':'change',()=>{{state.page=0;render();}})); [['previous',-1],['previousBottom',-1],['next',1],['nextBottom',1]].forEach(([id,delta])=>$ (id).addEventListener('click',()=>{{state.page=Math.max(0,state.page+delta);render();}}));
  function parseCsv(textValue) {{ const rows=[]; let row=[]; let field=''; let quoted=false; for(let index=0; index<textValue.length; index+=1) {{ const char=textValue[index]; if(quoted) {{ if(char==='"' && textValue[index+1]==='"') {{field+='"'; index+=1;}} else if(char==='"') quoted=false; else field+=char; }} else if(char==='"') quoted=true; else if(char===',') {{row.push(field);field='';}} else if(char==='\n') {{row.push(field);rows.push(row);row=[];field='';}} else if(char!=='\r') field+=char; }} if(quoted) throw new Error('CSV has an unterminated quoted field.'); if(field || row.length) {{row.push(field);rows.push(row);}} return rows; }}
  function validateImportedDraft(fileText) {{ const rows=parseCsv(fileText); if(rows.length<2) throw new Error('Decision draft has no data rows.'); const headers=rows[0]; if(JSON.stringify(headers)!==JSON.stringify(data.ledgerFields)) throw new Error('Decision draft columns do not match the append-only ledger schema.'); const seen=new Set(); return rows.slice(1).map((values,index)=>{{if(values.length!==headers.length) throw new Error(`Decision draft row ${{index+2}} has an invalid column count.`); const record=Object.fromEntries(headers.map((header,column)=>[header,values[column]])); if(record.subject_type!=='candidate' || !knownIds.has(record.subject_id)) throw new Error(`Decision draft row ${{index+2}} has an unknown review subject.`); if(!data.allowedDecisions.includes(record.decision)) throw new Error(`Decision draft row ${{index+2}} has an unsupported decision.`); if(!record.reviewed_at_utc.endsWith('Z') || Number.isNaN(Date.parse(record.reviewed_at_utc))) throw new Error(`Decision draft row ${{index+2}} has an invalid UTC timestamp.`); if(!record.event_id || seen.has(record.event_id) || !record.evidence_references || record.review_status!=='recorded') throw new Error(`Decision draft row ${{index+2}} is missing a required append-only ledger value.`); seen.add(record.event_id); return record; }}); }}
  $('draftImport').addEventListener('change',async event=>{{ const file=event.target.files[0]; if(!file) return; try {{ const records=validateImportedDraft(await file.text()); records.forEach(record=>state.drafts.set(record.subject_id,{{decision:record.decision,reviewerId:record.reviewer_id,notes:record.reviewer_notes,evidence:record.evidence_references,eventId:record.event_id,reviewedAt:record.reviewed_at_utc}})); state.page=0; render(); $('draftStatus').textContent=`Validated ${{records.length}} imported draft(s). They remain browser-only until server import.`; }} catch(error) {{ $('draftStatus').textContent=`Draft import rejected: ${{error.message}}`; }} finally {{ event.target.value=''; }} }});
  $('exportDraft').addEventListener('click',()=>{{ const timestamp=new Date().toISOString(); const records=[]; state.drafts.forEach((draft,candidateId)=>{{ if(!draft.decision) return; if(!data.allowedDecisions.includes(draft.decision)) throw new Error('Select a supported decision.'); const eventId=draft.eventId || `strategy_b_review_${{timestamp.replaceAll(/[^0-9]/g,'')}}_${{candidateId}}_${{crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2)}}`; records.push({{event_id:eventId,subject_type:'candidate',subject_id:candidateId,decision:draft.decision,reviewer_notes:draft.notes || '',reviewer_id:draft.reviewerId || '',reviewed_at_utc:draft.reviewedAt || timestamp,evidence_references:draft.evidence || `reports/split_v2/strategy_b/unresolved_near_duplicate_risk.csv#candidate_id=${{candidateId}}`,review_status:'recorded'}}); }}); if(!records.length) {{ $('draftStatus').textContent='No selected draft decisions to export.'; return; }} const body=[data.ledgerFields.join(','),...records.map(record=>data.ledgerFields.map(field=>csvCell(record[field])).join(','))].join('\r\n')+'\r\n'; const blob=new Blob([body],{{type:'text/csv;charset=utf-8'}}); const url=URL.createObjectURL(blob); const link=document.createElement('a'); link.href=url; link.download=`strategy_b_review_decisions_${{timestamp.replaceAll(/[^0-9]/g,'')}}.csv`; document.body.append(link); link.click(); link.remove(); URL.revokeObjectURL(url); $('draftStatus').textContent=`Exported ${{records.length}} decision draft(s). This did not write server-side evidence.`; }});
  renderExecutive(); renderComparisonTable(); render();
}})();
</script>
</body>
</html>
"""


def json_write(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a staged JSON output atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temporary.replace(path)


def text_write(path: Path, text: str) -> None:
    """Write a staged HTML output atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def build_dashboard_payload(
    strategy_b_dir: Path,
    output_dir: Path,
    data_root: Path,
    ledger_path: Path,
    options: asset_embedding.EmbeddingOptions,
    near_duplicates_path: Path = NEAR_DUPLICATES_PATH,
    candidate_states: Mapping[str, Mapping[str, Any]] | None = None,
) -> JsonDict:
    """Build dashboard data from authoritative Strategy B sidecars and verified raw pixels."""
    bundle = load_strategy_b_bundle(
        strategy_b_dir,
        near_duplicates_path=near_duplicates_path,
        candidate_states=candidate_states,
    )
    html_path = output_dir / DASHBOARD_FILENAME
    subjects = add_dashboard_image_urls(
        build_review_subjects(bundle, ledger_path), html_path, data_root
    )
    source_verification = verify_dashboard_source_images(
        subjects, bundle["source_by_path"], data_root, options.max_image_pixels
    )
    return {
        "bundle": bundle,
        "subjects": subjects,
        "metrics": dashboard_metrics(bundle, subjects),
        "source_verification": source_verification,
        "strategy_b_artifact_fingerprint": strategy_b_artifact_fingerprint(bundle),
    }


def write_dashboard_output(
    output_dir: Path,
    payload: Mapping[str, Any],
    strategy_b_dir: Path,
    data_root: Path,
    ledger_path: Path,
    options: asset_embedding.EmbeddingOptions,
    near_duplicates_path: Path = NEAR_DUPLICATES_PATH,
    candidate_states: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    page_size: int,
) -> None:
    """Create a new final-review directory without replacing existing generated evidence."""
    if output_dir.exists():
        raise FinalReviewError(f"Refusing to overwrite existing final-review output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".strategy_b_final_review_", dir=output_dir.parent))
    try:
        figures = create_dashboard_figures(staging / "figures", payload["bundle"])
        # Asset Data URIs use only figures created in this new staging directory and trusted
        # source image paths. No visible HTML image uses a raw source URL.
        assets = prepare_dashboard_assets(
            payload["subjects"], data_root, staging / "figures", options
        )
        source_verification_after = verify_dashboard_source_images(
            payload["subjects"], payload["bundle"]["source_by_path"], data_root, options.max_image_pixels
        )
        if source_verification_after != payload["source_verification"]:
            raise FinalReviewError("Displayed source images changed while the dashboard was prepared.")
        latest_bundle = load_strategy_b_bundle(
            strategy_b_dir,
            near_duplicates_path=near_duplicates_path,
            candidate_states=candidate_states,
        )
        if strategy_b_artifact_fingerprint(latest_bundle) != payload["strategy_b_artifact_fingerprint"]:
            raise FinalReviewError("Strategy B evidence changed while the dashboard was prepared.")
        html_bundle = {**payload["bundle"], "source_verification": payload["source_verification"]}
        html_text = render_dashboard_html(
            payload["subjects"], html_bundle, payload["metrics"], assets, page_size=page_size
        )
        report = {
            "schema_version": "1.0",
            "dashboard_version": DASHBOARD_VERSION,
            "dashboard_status": DASHBOARD_STATUS,
            "generated_at_utc": utc_now(),
            "inputs": {
                "strategy_b_dir": project_relative(strategy_b_dir),
                "data_root": project_relative(data_root),
                "decision_ledger": artifact_metadata(ledger_path, optional=True),
                "strategy_b_artifacts": payload["bundle"]["artifact_metadata"],
            },
            "review_subjects": {
                "deduplicated_candidate_count": len(payload["subjects"]),
                "residual_cross_split_count": sum(subject["is_residual_cross_split"] for subject in payload["subjects"]),
                "cross_class_count": sum(subject["is_cross_class_review"] for subject in payload["subjects"]),
            },
            "metrics": payload["metrics"],
            "strategy_b_artifact_fingerprint": payload["strategy_b_artifact_fingerprint"],
            "source_verification": payload["source_verification"],
            "asset_embedding": assets["metrics"],
            "safety": {
                "source_images_modified_or_deleted": False,
                "labels_modified": False,
                "strategy_b_artifacts_modified": False,
                "decision_ledger_modified": False,
                "static_html_persists_decisions": False,
                "dataset_activated": False,
                "model_training_performed": False,
            },
            "limitations": [
                "pHash evidence remains a direct review signal, not confirmed duplicate or patient identity.",
                "Cross-class records are retained for human review; this dashboard never relabels data.",
                "Browser edits are export-only drafts. Use the explicit server-side import command to append validated decisions.",
                "Patient-level independence is unverified.",
            ],
            "outputs": {
                "dashboard_html": DASHBOARD_FILENAME,
                "figures": figures,
            },
            "completed_at_utc": utc_now(),
        }
        json_write(staging / DASHBOARD_REPORT_FILENAME, report)
        text_write(staging / DASHBOARD_FILENAME, html_text)
        split_v2._publish_staged_bundle(staging, output_dir)
        shutil.rmtree(staging, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def normalize_dashboard_payload_subjects(payload: Mapping[str, Any], html_path: Path, data_root: Path) -> tuple[list[JsonDict], JsonDict, JsonDict, JsonDict, int]:
    """Validate an existing inert payload before an HTML-only refresh uses it."""
    if payload.get("dashboardVersion") != DASHBOARD_VERSION:
        raise FinalReviewError("Existing final-review HTML has an unsupported dashboard version.")
    raw_subjects = payload.get("reviewSubjects")
    metrics = payload.get("metrics")
    comparison = payload.get("comparison")
    comparison_rows = payload.get("comparisonRows", [])
    evaluation = payload.get("strategyEvaluation")
    page_size = payload.get("pageSize")
    if (
        not isinstance(raw_subjects, list)
        or not all(isinstance(subject, dict) for subject in raw_subjects)
        or not isinstance(metrics, dict)
        or not isinstance(comparison, dict)
        or not isinstance(comparison_rows, list)
        or not all(isinstance(row, dict) for row in comparison_rows)
        or not isinstance(evaluation, dict)
        or isinstance(page_size, bool)
        or not isinstance(page_size, int)
        or page_size < 1
    ):
        raise FinalReviewError("Existing final-review HTML payload has an unsupported schema.")
    seen: set[str] = set()
    subjects: list[JsonDict] = []
    for index, raw in enumerate(raw_subjects, start=1):
        candidate_id = require_text(raw.get("candidate_id"), f"dashboard subject {index} candidate_id")
        if candidate_id in seen:
            raise FinalReviewError("Existing final-review HTML repeats a candidate ID.")
        seen.add(candidate_id)
        subject = dict(raw)
        for side in ("a", "b"):
            subject[f"image_{side}_path"] = safe_source_path(
                subject.get(f"image_{side}_path"), f"image_{side}_path", index
            )
            subject[f"image_{side}_url"] = dashboard_image_url(
                html_path, data_root, subject[f"image_{side}_path"]
            )
        priority = require_text(subject.get("integrity_priority"), f"dashboard subject {index} priority")
        if priority not in split_v2.RISK_WEIGHTS:
            raise FinalReviewError("Existing final-review HTML has an invalid integrity priority.")
        subjects.append(subject)
    return subjects, metrics, comparison, evaluation, page_size


def preserve_embedded_figure_bytes_or_fail(
    previous_payload: Mapping[str, Any], refreshed_assets: Mapping[str, Any]
) -> None:
    """Reject a refresh that would silently replace one already embedded dashboard figure."""
    previous = previous_payload.get("embeddedFigures", {})
    refreshed = refreshed_assets.get("figures", {})
    if not isinstance(previous, Mapping) or not isinstance(refreshed, Mapping):
        raise FinalReviewError("Existing final-review HTML has invalid embedded figure metadata.")
    for reference, previous_asset in previous.items():
        if not isinstance(previous_asset, Mapping) or previous_asset.get("status") != "embedded":
            continue
        current_asset = refreshed.get(reference)
        if (
            not isinstance(current_asset, Mapping)
            or current_asset.get("status") != "embedded"
            or current_asset.get("data_uri") != previous_asset.get("data_uri")
        ):
            raise FinalReviewError(
                "Final-review figure bytes differ from the version bound into existing HTML; "
                "create a new versioned dashboard rather than refreshing it."
            )


def refresh_dashboard_html(
    html_path: Path,
    strategy_b_dir: Path,
    data_root: Path,
    ledger_path: Path,
    options: asset_embedding.EmbeddingOptions,
    near_duplicates_path: Path = NEAR_DUPLICATES_PATH,
    candidate_states: Mapping[str, Mapping[str, Any]] | None = None,
) -> JsonDict:
    """Refresh only HTML after rebuilding the authoritative Strategy B review catalog.

    The old HTML contributes only its self-contained asset map and content-version guard.
    Review subjects, assignments, decision states, source hashes, and comparison values are
    always rebuilt from current immutable sidecars and current raw source pixels.
    """
    if html_path.is_symlink() or not html_path.is_file():
        raise FinalReviewError(f"Final-review HTML must be a regular file: {html_path}")
    expected_sha256 = sha256_file(html_path)
    try:
        previous_payload = near_review.read_embedded_dashboard_payload(
            html_path, "strategy-b-final-review-data"
        )
    except near_review.ReviewInputError as exception:
        raise FinalReviewError(f"Could not parse final-review HTML payload: {exception}") from exception
    _, _, _, _, page_size = normalize_dashboard_payload_subjects(
        previous_payload, html_path, data_root
    )
    previous_metadata = previous_payload.get("strategyBArtifactMetadata")
    previous_fingerprint = previous_payload.get("strategyBArtifactFingerprint")
    if not isinstance(previous_metadata, dict) or not isinstance(previous_fingerprint, str):
        raise FinalReviewError("Existing final-review HTML lacks provenance-bound Strategy B metadata.")
    bundle = load_strategy_b_bundle(
        strategy_b_dir,
        near_duplicates_path=near_duplicates_path,
        candidate_states=candidate_states,
    )
    bundle_fingerprint = strategy_b_artifact_fingerprint(bundle)
    if previous_metadata != bundle["artifact_metadata"] or previous_fingerprint != bundle_fingerprint:
        raise FinalReviewError(
            "Strategy B sidecars differ from the evidence bound into the existing dashboard; "
            "create a new versioned review output instead of refreshing it."
        )
    subjects = add_dashboard_image_urls(
        build_review_subjects(bundle, ledger_path), html_path, data_root
    )
    source_before = verify_dashboard_source_images(
        subjects, bundle["source_by_path"], data_root, options.max_image_pixels
    )
    assets = prepare_dashboard_assets(subjects, data_root, html_path.parent / "figures", options)
    source_after = verify_dashboard_source_images(
        subjects, bundle["source_by_path"], data_root, options.max_image_pixels
    )
    if source_before != source_after:
        raise FinalReviewError("Displayed source images changed while final-review HTML was refreshed.")
    latest_bundle = load_strategy_b_bundle(
        strategy_b_dir,
        near_duplicates_path=near_duplicates_path,
        candidate_states=candidate_states,
    )
    if strategy_b_artifact_fingerprint(latest_bundle) != bundle_fingerprint:
        raise FinalReviewError("Strategy B sidecars changed while final-review HTML was refreshed.")
    try:
        near_review.preserve_previously_embedded_assets_or_fail(previous_payload, assets)
    except near_review.ReviewInputError as exception:
        raise FinalReviewError(str(exception)) from exception
    preserve_embedded_figure_bytes_or_fail(previous_payload, assets)
    if sha256_file(html_path) != expected_sha256:
        raise FinalReviewError("Final-review HTML changed while refresh inputs were read.")
    metrics = dashboard_metrics(bundle, subjects)
    html_bundle = {**bundle, "source_verification": source_before}
    try:
        near_review.write_refreshed_html_if_unchanged(
            html_path,
            render_dashboard_html(subjects, html_bundle, metrics, assets, page_size=page_size),
            expected_sha256,
        )
    except near_review.ReviewInputError as exception:
        raise FinalReviewError(str(exception)) from exception
    return {
        **assets["metrics"],
        "html_path": project_relative(html_path),
        "ledger": artifact_metadata(ledger_path, optional=True),
        "source_verification": source_before,
        "strategy_b_artifact_fingerprint": bundle_fingerprint,
    }


def integrity_paths_from_args(args: argparse.Namespace) -> JsonDict:
    """Resolve the current validated evidence needed before importing decision records."""
    required = {
        "quality": args.quality_report,
        "exact": args.exact_duplicates,
        "near": args.near_duplicates,
        "leakage": args.leakage_report,
        "reference_source_manifest": args.reference_source_manifest,
        "reference_split_manifest": args.reference_split_manifest,
        "reference_plan_report": args.reference_plan_report,
        "reference_validation_report": args.reference_validation_report,
        "reference_cross_class_review": args.reference_cross_class_review,
        "reference_cross_provenance_review": args.reference_cross_provenance_review,
        "reference_planned_cross_split_review": args.reference_planned_cross_split_review,
    }
    paths = {key: resolve_project_path(value, must_exist=True) for key, value in required.items()}
    paths["decision_ledger"] = resolve_reports_artifact_path(
        args.decision_ledger, must_exist=False
    )
    for key, value in {
        "legacy_review_queue": args.legacy_review_queue,
        "component_report": args.component_report,
    }.items():
        paths[key] = resolve_reports_artifact_path(value, must_exist=False)
    return paths


def current_integrity_summary_from_args(args: argparse.Namespace) -> JsonDict:
    """Build current decision evidence read-only from the validated baseline/reference bundle."""
    paths = integrity_paths_from_args(args)
    try:
        return split_v2.build_current_integrity_summary(paths)
    except split_v2.SplitV2InputError as exception:
        raise FinalReviewError(str(exception)) from exception


def current_import_catalog(args: argparse.Namespace) -> tuple[dict[str, set[str]], JsonDict]:
    """Build a hash-bound current review catalog before validating or appending a draft."""
    summary = current_integrity_summary_from_args(args)
    paths = integrity_paths_from_args(args)
    catalog = require_mapping(summary.get("review_subject_catalog"), "current integrity review subject catalog")
    known: dict[str, set[str]] = {}
    normalized_catalog: dict[str, list[str]] = {}
    for subject_type in integrity.ALLOWED_SUBJECT_TYPES:
        values = catalog.get(f"{subject_type}_ids")
        if not isinstance(values, list) or not all(isinstance(value, str) and value for value in values):
            raise FinalReviewError(f"Current integrity catalog has invalid {subject_type} IDs.")
        normalized = sorted(values)
        known[subject_type] = set(normalized)
        normalized_catalog[f"{subject_type}_ids"] = normalized
    provenance = require_mapping(summary.get("provenance"), "current integrity provenance")
    snapshot_inputs = {
        "integrity_input_artifact_metadata": provenance.get("input_artifact_metadata"),
        "decision_ledger": artifact_metadata(paths["decision_ledger"], optional=True),
        "legacy_review_queue": artifact_metadata(paths["legacy_review_queue"], optional=True),
        "component_report": artifact_metadata(paths["component_report"], optional=True),
        "review_subject_catalog": normalized_catalog,
    }
    encoded = json.dumps(snapshot_inputs, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return known, {
        "catalog_fingerprint": hashlib.sha256(encoded).hexdigest(),
        "snapshot_inputs": snapshot_inputs,
    }


def known_subjects_from_current_evidence(args: argparse.Namespace) -> dict[str, set[str]]:
    """Expose only the catalog for callers that do not need its freshness fingerprint."""
    return current_import_catalog(args)[0]


def current_candidate_states_from_args(args: argparse.Namespace) -> dict[str, JsonDict]:
    """Return direct candidate decision states from a fresh read-only integrity build."""
    try:
        return split_v2.extract_candidate_decisions(current_integrity_summary_from_args(args))
    except split_v2.SplitV2InputError as exception:
        raise FinalReviewError(str(exception)) from exception


def validate_import_file(import_path: Path, ledger_path: Path, known_subjects: Mapping[str, set[str]]) -> list[JsonDict]:
    """Preflight all decision rows before any append-only ledger write begins."""
    if import_path.is_symlink() or not import_path.is_file():
        raise FinalReviewError(f"Decision import must be a regular CSV file: {import_path}")
    try:
        entries = integrity.validate_decision_ledger(import_path, known_subjects=known_subjects)
        existing = integrity.read_decision_ledger(ledger_path, known_subjects=known_subjects)
    except integrity.DataIntegrityReviewError as exception:
        raise FinalReviewError(f"Decision import validation failed: {exception}") from exception
    existing_ids = {entry["event_id"] for entry in existing}
    for entry in entries:
        if entry["review_status"] != integrity.LEDGER_REVIEW_STATUS:
            raise FinalReviewError(
                "Imported decision rows must use review_status=recorded so append_decision preserves "
                "their exact durable status."
            )
        if entry["event_id"] in existing_ids:
            raise FinalReviewError(f"Decision import event_id already exists in the ledger: {entry['event_id']}")
    return entries


def fsync_directory_if_supported(directory: Path) -> None:
    """Request durable directory-entry publication where the current filesystem supports it."""
    descriptor: int | None = None
    try:
        descriptor = os.open(directory, os.O_RDONLY)
        os.fsync(descriptor)
    except OSError as exception:
        # macOS commonly rejects fsync on a directory. The staged file itself is still
        # synced before publication; SageMaker/Linux filesystems generally support this.
        if exception.errno not in {errno.EINVAL, errno.ENOTSUP}:
            raise
    finally:
        if descriptor is not None:
            os.close(descriptor)


def write_json_create_only(path: Path, payload: Mapping[str, Any]) -> None:
    """Publish a small audit JSON using atomic create-if-absent semantics."""
    if path.exists():
        raise FinalReviewError(f"Refusing to overwrite existing audit record: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as output:
        temporary = Path(output.name)
        json.dump(payload, output, ensure_ascii=False, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    try:
        os.link(temporary, path)
        fsync_directory_if_supported(path.parent)
    except FileExistsError as exception:
        raise FinalReviewError(f"Refusing to overwrite concurrently created audit record: {path}") from exception
    finally:
        temporary.unlink(missing_ok=True)


def import_decisions(args: argparse.Namespace) -> JsonDict:
    """Validate a ledger-compatible draft, then append it only with explicit approval.

    A create-only import intent is written before the first append. A separate create-only
    result record is attempted in all outcomes, so a failed multi-row append leaves an
    auditable recovery trail rather than an unexplained partial import.
    """
    known_subjects, catalog_snapshot = current_import_catalog(args)
    try:
        split_v2.reject_symlink_components(args.import_decisions)
    except split_v2.SplitV2InputError as exception:
        raise FinalReviewError(str(exception)) from exception
    import_path = resolve_project_path(args.import_decisions, must_exist=True)
    import_metadata = artifact_metadata(import_path)
    ledger_path = resolve_reports_artifact_path(args.decision_ledger, must_exist=False)
    entries = validate_import_file(import_path, ledger_path, known_subjects)
    if artifact_metadata(import_path) != import_metadata:
        raise FinalReviewError("Decision draft changed while it was validated; import is blocked.")
    import_digest = import_metadata["sha256"]
    audit_dir = resolve_reports_artifact_path(
        args.import_audit_dir or (args.output_dir / "decision_imports"), must_exist=False
    )
    if not split_v2.is_within(REPORTS_DIR, audit_dir):
        raise FinalReviewError("Decision-import audit output must remain below reports/.")
    intent_path = audit_dir / f"import_{import_digest}_intent.json"
    result_path = audit_dir / f"import_{import_digest}_result.json"
    if intent_path.exists() or result_path.exists():
        raise FinalReviewError(
            "An import intent or result already exists for this exact draft; refusing replay."
        )
    before = artifact_metadata(ledger_path, optional=True)
    if not args.apply_import:
        return {
            "status": "validated_dry_run_no_ledger_write",
            "import_path": project_relative(import_path),
            "import_sha256": import_digest,
            "validated_event_count": len(entries),
            "ledger_before": before,
        }
    current_known_subjects, current_catalog_snapshot = current_import_catalog(args)
    if current_known_subjects != known_subjects or current_catalog_snapshot != catalog_snapshot:
        raise FinalReviewError(
            "Validated review catalog or its immutable evidence changed before append intent publication; import is blocked."
        )
    if artifact_metadata(import_path) != import_metadata:
        raise FinalReviewError("Decision draft changed before append intent publication; import is blocked.")
    intent = {
        "schema_version": "1.0",
        "action": "append_only_strategy_b_final_review_decision_import_intent",
        "import_path": project_relative(import_path),
        "import_sha256": import_digest,
        "import_metadata": import_metadata,
        "review_catalog_snapshot": catalog_snapshot,
        "validated_event_ids": [entry["event_id"] for entry in entries],
        "validated_event_count": len(entries),
        "ledger_before": before,
        "created_at_utc": utc_now(),
        "ledger_overwritten": False,
    }
    write_json_create_only(intent_path, intent)
    appended: list[JsonDict] = []
    failure: Exception | None = None
    try:
        for entry in entries:
            appended.append(
                integrity.append_decision(
                    ledger_path,
                    subject_type=entry["subject_type"],
                    subject_id=entry["subject_id"],
                    decision=entry["decision"],
                    reviewer_notes=entry["reviewer_notes"],
                    reviewer_id=entry["reviewer_id"],
                    evidence_references=entry["evidence_references"],
                    reviewed_at_utc=entry["reviewed_at_utc"],
                    event_id=entry["event_id"],
                    known_subjects=known_subjects,
                )
            )
    except Exception as exception:  # Preserve a recovery record for every ordinary append failure.
        failure = exception
    try:
        after = artifact_metadata(ledger_path, optional=True)
    except Exception as exception:  # The result record must still explain that after-state is unavailable.
        after = {"status": "unavailable_after_import", "error_type": exception.__class__.__name__}
        if failure is None:
            failure = exception
    audit = {
        "schema_version": "1.0",
        "action": "append_only_strategy_b_final_review_decision_import_result",
        "import_path": project_relative(import_path),
        "import_sha256": import_digest,
        "import_metadata": import_metadata,
        "review_catalog_snapshot": catalog_snapshot,
        "intent_path": project_relative(intent_path),
        "validated_event_count": len(entries),
        "appended_event_ids": [entry["event_id"] for entry in appended],
        "ledger_before": before,
        "ledger_after": after,
        "ledger_overwritten": False,
        "status": "appended" if failure is None else "partial_failure_append_only_rows_preserved",
        "failure_type": "" if failure is None else failure.__class__.__name__,
        "requires_integrity_summary_refresh": bool(appended),
        "generated_at_utc": utc_now(),
    }
    try:
        write_json_create_only(result_path, audit)
    except Exception as audit_exception:
        raise FinalReviewError(
            "Decision import completed or partially completed, but its create-only result audit "
            f"could not be written. Intent: {intent_path}. Appended rows: {len(appended)}. "
            f"Audit error: {audit_exception}"
        ) from audit_exception
    if failure is not None:
        raise FinalReviewError(
            "Decision import stopped after append-only preservation of prior rows. "
            f"Appended before failure: {len(appended)}. Recovery audit: {result_path}. "
            f"Error: {failure}"
        ) from failure
    return {"status": "appended", **audit, "audit_path": project_relative(result_path)}


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse dashboard, refresh, and explicit import actions without reading artifacts."""
    parser = argparse.ArgumentParser(
        description="Create or refresh the non-activated Strategy B final-review dashboard."
    )
    parser.add_argument("--strategy-b-dir", type=Path, default=DEFAULT_STRATEGY_B_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--decision-ledger", type=Path, default=DECISION_LEDGER_PATH)
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--refresh-html-only", action="store_true")
    parser.add_argument("--import-decisions", type=Path)
    parser.add_argument("--apply-import", action="store_true")
    parser.add_argument("--import-audit-dir", type=Path)
    parser.add_argument("--thumbnail-max-width", type=int, default=asset_embedding.DEFAULT_THUMBNAIL_MAX_WIDTH)
    parser.add_argument("--thumbnail-max-height", type=int, default=asset_embedding.DEFAULT_THUMBNAIL_MAX_HEIGHT)
    parser.add_argument("--thumbnail-jpeg-quality", type=int, default=asset_embedding.DEFAULT_THUMBNAIL_JPEG_QUALITY)
    parser.add_argument("--max-thumbnail-bytes", type=int, default=asset_embedding.DEFAULT_MAX_THUMBNAIL_BYTES)
    parser.add_argument("--max-embedded-figure-bytes", type=int, default=asset_embedding.DEFAULT_MAX_FIGURE_BYTES)
    parser.add_argument("--max-embedded-total-bytes", type=int, default=asset_embedding.DEFAULT_MAX_EMBEDDED_TOTAL_BYTES)
    parser.add_argument("--max-image-pixels", type=int, default=asset_embedding.DEFAULT_MAX_IMAGE_PIXELS)
    # These inputs are needed only by the explicit server-side import action.
    parser.add_argument("--quality-report", type=Path, default=QUALITY_REPORT_PATH)
    parser.add_argument("--exact-duplicates", type=Path, default=EXACT_DUPLICATES_PATH)
    parser.add_argument("--near-duplicates", type=Path, default=NEAR_DUPLICATES_PATH)
    parser.add_argument("--leakage-report", type=Path, default=LEAKAGE_REPORT_PATH)
    parser.add_argument("--legacy-review-queue", type=Path, default=LEGACY_REVIEW_QUEUE_PATH)
    parser.add_argument("--component-report", type=Path, default=COMPONENT_REPORT_PATH)
    parser.add_argument("--reference-source-manifest", type=Path, default=REFERENCE_SOURCE_MANIFEST_PATH)
    parser.add_argument("--reference-split-manifest", type=Path, default=REFERENCE_SPLIT_MANIFEST_PATH)
    parser.add_argument("--reference-plan-report", type=Path, default=REFERENCE_PLAN_REPORT_PATH)
    parser.add_argument("--reference-validation-report", type=Path, default=REFERENCE_VALIDATION_REPORT_PATH)
    parser.add_argument("--reference-cross-class-review", type=Path, default=REFERENCE_CROSS_CLASS_REVIEW_PATH)
    parser.add_argument("--reference-cross-provenance-review", type=Path, default=REFERENCE_CROSS_PROVENANCE_REVIEW_PATH)
    parser.add_argument("--reference-planned-cross-split-review", type=Path, default=REFERENCE_PLANNED_CROSS_SPLIT_REVIEW_PATH)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def ensure_sagemaker_runtime() -> None:
    """Use the established approved SageMaker execution boundary."""
    planner.ensure_sagemaker_runtime()


def main(argv: list[str] | None = None) -> int:
    """Execute exactly one explicit final-review action in the approved SageMaker clone."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        ensure_sagemaker_runtime()
        if args.import_decisions is not None:
            if args.refresh_html_only:
                raise FinalReviewError("--import-decisions cannot be combined with --refresh-html-only.")
            result = import_decisions(args)
            print(f"Decision import: {result['status']}")
            print(f"Validated events: {result['validated_event_count']}")
            if result["status"] == "appended":
                print(f"Audit: {result['audit_path']}")
                print("Refresh reports/data_integrity_summary.json before final candidate generation.")
            return 0
        if args.apply_import:
            raise FinalReviewError("--apply-import requires --import-decisions.")
        if args.page_size < 1:
            raise FinalReviewError("--page-size must be positive.")
        options = embedding_options_from_args(args)
        output_dir = resolve_reports_artifact_path(args.output_dir, must_exist=False)
        data_root = resolve_project_path(args.data_root, must_exist=True, directory=True)
        ledger_path = resolve_reports_artifact_path(args.decision_ledger, must_exist=False)
        near_duplicates_path = resolve_reports_artifact_path(args.near_duplicates, must_exist=True)
        strategy_b_dir = resolve_reports_artifact_path(args.strategy_b_dir, must_exist=True, directory=True)
        candidate_states = current_candidate_states_from_args(args)
        if args.refresh_html_only:
            html_path = output_dir / DASHBOARD_FILENAME
            result = refresh_dashboard_html(
                html_path, strategy_b_dir, data_root, ledger_path, options, near_duplicates_path, candidate_states
            )
            print("Strategy B final-review HTML refreshed")
            print(f"HTML: {html_path}")
            print(
                "Embedded figures / MRI thumbnails: "
                f"{result['figure_embedded_count']} / {result['thumbnail_embedded_count']}"
            )
            return 0
        if output_dir.exists():
            raise FinalReviewError(
                f"Refusing to overwrite existing final-review output: {project_relative(output_dir)}"
            )
        if not split_v2.is_within(REPORTS_DIR, output_dir):
            raise FinalReviewError("Final-review output must remain below reports/.")
        payload = build_dashboard_payload(
            strategy_b_dir, output_dir, data_root, ledger_path, options, near_duplicates_path, candidate_states
        )
        write_dashboard_output(
            output_dir,
            payload,
            strategy_b_dir,
            data_root,
            ledger_path,
            options,
            near_duplicates_path,
            candidate_states,
            page_size=args.page_size,
        )
        print("Strategy B final-review dashboard created")
        print(f"HTML: {output_dir / DASHBOARD_FILENAME}")
        print("Dashboard decisions are export-only drafts; no ledger entry was written.")
        return 0
    except (
        FinalReviewError,
        split_v2.SplitV2InputError,
        integrity.DataIntegrityReviewError,
        near_review.ReviewInputError,
        RuntimeError,
        OSError,
        ValueError,
        json.JSONDecodeError,
        csv.Error,
    ) as exception:
        LOGGER.error("Strategy B final review was not completed: %s", exception)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
