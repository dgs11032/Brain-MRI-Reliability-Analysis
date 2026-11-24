#!/usr/bin/env python3
"""Build a read-only Near Duplicate graph and component-review gallery.

The graph starts with pHash candidate edges and augments only the exact-duplicate
memberships incident to those candidates.  Exact groups remain immutable evidence:
they are linked for connectivity and collapsed for canonical-group metrics, but are
never merged, relabelled, moved, or used to change the proposed split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import posixpath
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
from urllib.parse import unquote

import dashboard_asset_embedding as asset_embedding
import generate_near_duplicate_review as near_review


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SAGEMAKER_PROJECT_ROOT = Path("/home/sagemaker-user/NeuroScope-AI")
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "classification"
QUALITY_REPORT_PATH = REPORTS_DIR / "classification_quality_report.json"
EXACT_DUPLICATES_PATH = REPORTS_DIR / "exact_duplicates.csv"
NEAR_DUPLICATES_PATH = REPORTS_DIR / "near_duplicates.csv"
LEAKAGE_REPORT_PATH = REPORTS_DIR / "leakage_analysis_report.json"
SOURCE_MANIFEST_PATH = REPORTS_DIR / "classification_source_manifest.csv"
SPLIT_MANIFEST_PATH = REPORTS_DIR / "classification_group_split_plan.csv"
PLAN_REPORT_PATH = REPORTS_DIR / "group_split_plan_report.json"
VALIDATION_REPORT_PATH = REPORTS_DIR / "group_split_validation_report.json"
CROSS_CLASS_PLAN_REVIEW_PATH = REPORTS_DIR / "near_duplicate_cross_class_review.csv"
CROSS_PROVENANCE_PLAN_REVIEW_PATH = REPORTS_DIR / "near_duplicate_cross_provenance_review.csv"
PLANNED_CROSS_SPLIT_REVIEW_PATH = REPORTS_DIR / "near_duplicate_planned_cross_split_review.csv"
COMPONENTS_CSV_PATH = REPORTS_DIR / "near_duplicate_components.csv"
COMPONENT_REPORT_PATH = REPORTS_DIR / "near_duplicate_component_report.json"
COMPONENT_HTML_PATH = REPORTS_DIR / "near_duplicate_components.html"
INTEGRITY_DECISION_LEDGER_PATH = REPORTS_DIR / "data_integrity_review_decisions.csv"
INTEGRITY_DECISION_LEDGER_FIELDS = [
    "event_id",
    "subject_type",
    "subject_id",
    "decision",
    "reviewer_notes",
    "reviewer_id",
    "reviewed_at_utc",
    "evidence_references",
    "review_status",
]

FIGURE_PATHS = {
    "component_size_distribution": FIGURES_DIR
    / "near_duplicate_component_size_distribution.png",
    "class_conflict_distribution": FIGURES_DIR
    / "near_duplicate_component_class_conflicts.png",
    "cross_split_distribution": FIGURES_DIR
    / "near_duplicate_component_cross_split_distribution.png",
    "graph_overview": FIGURES_DIR / "near_duplicate_graph_overview.png",
    "top_risk_component_networks": FIGURES_DIR
    / "near_duplicate_component_top_risk_networks.png",
}
FIGURE_REFERENCES = {name: f"figures/{path.name}" for name, path in FIGURE_PATHS.items()}

SAGEMAKER_ENVIRONMENT_MARKERS = (
    "SAGEMAKER_APP_TYPE",
    "SAGEMAKER_INTERNAL_IMAGE_URI",
    "SAGEMAKER_SPACE_NAME",
    "SAGEMAKER_DOMAIN_ID",
    "SAGEMAKER_REGION",
    "SM_CURRENT_HOST",
)
REQUIRED_PLAN_CANONICAL_COLUMNS = {
    "source_path",
    "canonical_source_path",
    "is_canonical",
}
DEFAULT_PAGE_SIZE = 20
DEFAULT_MAX_IMAGE_PIXELS = 50_000_000
DEFAULT_MAX_NETWORK_COMPONENTS = 12
PRIORITY_RULE_VERSION = "near-component-priority-v1"
PRIORITY_LABELS = {
    1: "cross_split_and_cross_class",
    2: "cross_split_component",
    3: "cross_class_component",
    4: "high_similarity_component",
}
PRIORITY_COLORS = {
    1: "#991b1b",
    2: "#b45309",
    3: "#6d28d9",
    4: "#0f766e",
}
LOGGER = logging.getLogger("neuroscope.near_duplicate_components")

JsonDict = dict[str, Any]


class ComponentInputError(ValueError):
    """Raised when component analysis evidence is malformed or inconsistent."""


class UnionFind:
    """Deterministic union-find for connected-component membership only."""

    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        # Using the lexical root makes membership deterministic regardless of CSV row order.
        if left_root < right_root:
            self.parent[right_root] = left_root
        else:
            self.parent[left_root] = right_root


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options without opening source images or report artifacts."""
    parser = argparse.ArgumentParser(
        description=(
            "Create a SageMaker-only, read-only Near Duplicate connected-component "
            "analysis and component-review HTML gallery."
        )
    )
    parser.add_argument("--quality-report", type=Path, default=QUALITY_REPORT_PATH)
    parser.add_argument("--exact-duplicates", type=Path, default=EXACT_DUPLICATES_PATH)
    parser.add_argument("--near-duplicates", type=Path, default=NEAR_DUPLICATES_PATH)
    parser.add_argument("--leakage-report", type=Path, default=LEAKAGE_REPORT_PATH)
    parser.add_argument("--source-manifest", type=Path, default=SOURCE_MANIFEST_PATH)
    parser.add_argument("--split-manifest", type=Path, default=SPLIT_MANIFEST_PATH)
    parser.add_argument("--plan-report", type=Path, default=PLAN_REPORT_PATH)
    parser.add_argument("--validation-report", type=Path, default=VALIDATION_REPORT_PATH)
    parser.add_argument("--cross-class-review", type=Path, default=CROSS_CLASS_PLAN_REVIEW_PATH)
    parser.add_argument(
        "--cross-provenance-review",
        type=Path,
        default=CROSS_PROVENANCE_PLAN_REVIEW_PATH,
    )
    parser.add_argument(
        "--planned-cross-split-review",
        type=Path,
        default=PLANNED_CROSS_SPLIT_REVIEW_PATH,
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--decision-ledger",
        type=Path,
        default=INTEGRITY_DECISION_LEDGER_PATH,
        help=(
            "Append-only Data Integrity Review ledger to read only when refreshing HTML. "
            "Component decision state is merged into the dashboard without changing the ledger."
        ),
    )
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--max-image-pixels", type=int, default=DEFAULT_MAX_IMAGE_PIXELS)
    parser.add_argument(
        "--thumbnail-max-width",
        type=int,
        default=asset_embedding.DEFAULT_THUMBNAIL_MAX_WIDTH,
        help="Maximum embedded MRI thumbnail width in pixels.",
    )
    parser.add_argument(
        "--thumbnail-max-height",
        type=int,
        default=asset_embedding.DEFAULT_THUMBNAIL_MAX_HEIGHT,
        help="Maximum embedded MRI thumbnail height in pixels.",
    )
    parser.add_argument(
        "--thumbnail-jpeg-quality",
        type=int,
        default=asset_embedding.DEFAULT_THUMBNAIL_JPEG_QUALITY,
        help="JPEG quality for embedded MRI thumbnails.",
    )
    parser.add_argument(
        "--max-thumbnail-bytes",
        type=int,
        default=asset_embedding.DEFAULT_MAX_THUMBNAIL_BYTES,
        help="Maximum binary byte size for each embedded MRI thumbnail.",
    )
    parser.add_argument(
        "--max-embedded-figure-bytes",
        type=int,
        default=asset_embedding.DEFAULT_MAX_FIGURE_BYTES,
        help="Maximum binary byte size for each embedded PNG figure.",
    )
    parser.add_argument(
        "--max-embedded-total-bytes",
        type=int,
        default=asset_embedding.DEFAULT_MAX_EMBEDDED_TOTAL_BYTES,
        help="Maximum aggregate binary byte size embedded into one HTML dashboard.",
    )
    parser.add_argument(
        "--max-network-components",
        type=int,
        default=DEFAULT_MAX_NETWORK_COMPONENTS,
        help="Maximum highest-priority components shown in the network figure.",
    )
    parser.add_argument(
        "--allow-missing-plan",
        action="store_true",
        help=(
            "Generate a provenance-only component review when the complete validated "
            "split-plan artifact set is unavailable. Proposed split fields stay unavailable."
        ),
    )
    parser.add_argument(
        "--skip-image-verification",
        action="store_true",
        help="Do not open MRI images to verify gallery path availability and metadata.",
    )
    parser.add_argument(
        "--refresh-html-only",
        action="store_true",
        help=(
            "Regenerate only the existing component HTML from its embedded JSON payload. "
            "CSV, JSON, figures, and source images are not changed."
        ),
    )
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="Allow replacement of prior component-analysis outputs only.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Use concise terminal-only logs and never write beside MRI images."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp suitable for JSON reports."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def is_within(root: Path, candidate: Path) -> bool:
    """Check containment after resolving existing path components."""
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    return resolved_candidate == resolved_root or resolved_root in resolved_candidate.parents


def project_relative(path: Path) -> str:
    """Render a portable project-relative artifact path whenever possible."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def ensure_sagemaker_runtime() -> None:
    """Require the approved SageMaker clone before opening evidence or MRI files."""
    if PROJECT_ROOT.resolve() != EXPECTED_SAGEMAKER_PROJECT_ROOT.resolve():
        raise RuntimeError(
            "This component analysis may only run from "
            f"{EXPECTED_SAGEMAKER_PROJECT_ROOT}; detected {PROJECT_ROOT.resolve()}."
        )
    if not any(os.environ.get(name) for name in SAGEMAKER_ENVIRONMENT_MARKERS) and not Path(
        "/opt/ml"
    ).exists():
        raise RuntimeError("SageMaker runtime markers were not found.")


def resolve_project_path(path: Path, *, must_exist: bool, directory: bool = False) -> Path:
    """Resolve a path below the project root and prevent traversal or type confusion."""
    candidate = path.expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if not is_within(PROJECT_ROOT, resolved):
        raise ComponentInputError(f"Path is outside the project: {path}")
    if must_exist:
        valid = resolved.is_dir() if directory else resolved.is_file()
        if not valid:
            noun = "directory" if directory else "file"
            raise ComponentInputError(f"Required {noun} does not exist: {resolved}")
    return resolved


def output_paths() -> tuple[Path, ...]:
    """Return only new component-analysis outputs, never an upstream artifact."""
    return (
        COMPONENTS_CSV_PATH,
        COMPONENT_REPORT_PATH,
        COMPONENT_HTML_PATH,
        *FIGURE_PATHS.values(),
    )


def validate_arguments(args: argparse.Namespace) -> JsonDict:
    """Validate safe inputs and prevent accidental replacement of review outputs."""
    if args.page_size < 1 or args.max_image_pixels < 1 or args.max_network_components < 1:
        raise ComponentInputError(
            "Page size, image pixel limit, and network component limit must be positive."
        )
    embedding_options_from_args(args)
    paths = {
        "quality": resolve_project_path(args.quality_report, must_exist=True),
        "exact": resolve_project_path(args.exact_duplicates, must_exist=True),
        "near": resolve_project_path(args.near_duplicates, must_exist=True),
        "leakage": resolve_project_path(args.leakage_report, must_exist=True),
        "source_manifest": resolve_project_path(args.source_manifest, must_exist=False),
        "split_manifest": resolve_project_path(args.split_manifest, must_exist=False),
        "plan_report": resolve_project_path(args.plan_report, must_exist=False),
        "validation_report": resolve_project_path(args.validation_report, must_exist=False),
        "cross_class_review": resolve_project_path(args.cross_class_review, must_exist=False),
        "cross_provenance_review": resolve_project_path(
            args.cross_provenance_review, must_exist=False
        ),
        "planned_cross_split_review": resolve_project_path(
            args.planned_cross_split_review, must_exist=False
        ),
        "data_root": resolve_project_path(args.data_root, must_exist=False),
    }
    outputs = tuple(resolve_project_path(path, must_exist=False) for path in output_paths())
    if any(not is_within(REPORTS_DIR, path) for path in outputs):
        raise ComponentInputError("Component-analysis outputs must remain below reports/.")
    if not args.overwrite_output:
        existing = [path for path in outputs if path.exists()]
        if existing:
            names = ", ".join(project_relative(path) for path in existing)
            raise ComponentInputError(
                "Component-analysis outputs already exist. Review them first or use "
                f"--overwrite-output: {names}"
            )
    return {**paths, "outputs": outputs}


def require_nonnegative_int(value: Any, field: str) -> int:
    """Require an integer metric while rejecting boolean values."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ComponentInputError(f"{field} must be a non-negative integer.")
    return value


def require_mapping(value: Any, field: str) -> JsonDict:
    """Require a JSON object section used by this analysis."""
    if not isinstance(value, dict):
        raise ComponentInputError(f"{field} must be a JSON object.")
    return value


def parse_sha256(value: str, field: str, row_number: int) -> str:
    """Validate a lower-case decoded-pixel SHA-256 digest."""
    digest = (value or "").strip().lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ComponentInputError(f"Row {row_number}: {field} is not a SHA-256 digest.")
    return digest


def parse_optional_positive_int(value: str | None, field: str, row_number: int) -> int | None:
    """Read optional image metadata without requiring fields absent from older CSVs."""
    if value is None or not value.strip():
        return None
    try:
        parsed = int(value)
    except ValueError as exception:
        raise ComponentInputError(f"Row {row_number}: {field} must be an integer.") from exception
    if parsed < 1:
        raise ComponentInputError(f"Row {row_number}: {field} must be positive.")
    return parsed


def parse_exact_groups(rows: Iterable[dict[str, str]]) -> JsonDict:
    """Validate immutable exact-group evidence and index every exact-group member."""
    groups_by_id: dict[str, JsonDict] = {}
    member_by_path: dict[str, JsonDict] = {}
    group_by_sha: dict[str, JsonDict] = {}

    for row_number, row in enumerate(rows, start=2):
        group_id = (row.get("group_id") or "").strip()
        if not group_id:
            raise ComponentInputError(f"Row {row_number}: exact group_id is missing.")
        path = near_review.safe_relative_path(row.get("path") or "", "path", row_number)
        if path in member_by_path:
            raise ComponentInputError(f"Row {row_number}: path appears in more than one exact group.")
        pixel_sha256 = parse_sha256(row.get("pixel_sha256") or "", "pixel_sha256", row_number)
        group_size = near_review.parse_int(
            row.get("group_size") or "", "group_size", row_number, 2, 1_000_000
        )
        class_name = (row.get("class_name") or "").strip()
        source_provenance = (row.get("split") or "").strip()
        if not class_name or source_provenance not in {"Training", "Testing"}:
            raise ComponentInputError(
                f"Row {row_number}: exact member class or source provenance is invalid."
            )
        declared_cross_class = near_review.parse_bool(
            row.get("cross_class") or "", "cross_class", row_number
        )
        declared_train_test = near_review.parse_bool(
            row.get("train_test_leakage") or "", "train_test_leakage", row_number
        )
        group = groups_by_id.setdefault(
            group_id,
            {
                "group_id": group_id,
                "pixel_sha256": pixel_sha256,
                "group_size": group_size,
                "declared_cross_class": declared_cross_class,
                "declared_train_test_leakage": declared_train_test,
                "members": [],
            },
        )
        if any(
            (
                group["pixel_sha256"] != pixel_sha256,
                group["group_size"] != group_size,
                group["declared_cross_class"] != declared_cross_class,
                group["declared_train_test_leakage"] != declared_train_test,
            )
        ):
            raise ComponentInputError(
                f"Row {row_number}: exact group {group_id} has inconsistent metadata."
            )
        member = {
            "path": path,
            "pixel_sha256": pixel_sha256,
            "class_name": class_name,
            "source_provenance": source_provenance,
            "width": parse_optional_positive_int(row.get("width"), "width", row_number),
            "height": parse_optional_positive_int(row.get("height"), "height", row_number),
            "mode": (row.get("mode") or "").strip() or None,
            "group_id": group_id,
            "group_size": group_size,
        }
        group["members"].append(member)
        member_by_path[path] = member

    for group_id, group in groups_by_id.items():
        members = sorted(group["members"], key=lambda item: item["path"])
        if len(members) != group["group_size"]:
            raise ComponentInputError(
                f"Exact group {group_id} declares {group['group_size']} members but has {len(members)} rows."
            )
        classes = {member["class_name"] for member in members}
        provenances = {member["source_provenance"] for member in members}
        if group["declared_cross_class"] != (len(classes) > 1):
            raise ComponentInputError(f"Exact group {group_id} has an inconsistent cross_class flag.")
        if group["declared_train_test_leakage"] != (
            provenances == {"Training", "Testing"}
        ):
            raise ComponentInputError(
                f"Exact group {group_id} has an inconsistent train_test_leakage flag."
            )
        if group["pixel_sha256"] in group_by_sha:
            raise ComponentInputError(
                "Multiple exact group IDs map to one decoded-pixel SHA-256 digest."
            )
        group["members"] = members
        group["member_paths"] = [member["path"] for member in members]
        group["canonical_source_path"] = members[0]["path"]
        group_by_sha[group["pixel_sha256"]] = group

    return {
        "groups_by_id": groups_by_id,
        "member_by_path": member_by_path,
        "group_by_sha": group_by_sha,
    }


def validate_exact_summary(quality: JsonDict, exact_registry: JsonDict) -> None:
    """Cross-check exact evidence counts without changing the established groups."""
    summary = require_mapping(quality.get("exact_duplicates"), "quality.exact_duplicates")
    group_count = len(exact_registry["groups_by_id"])
    member_count = len(exact_registry["member_by_path"])
    checks = {
        "group_count": group_count,
        "duplicate_image_count": member_count,
    }
    for field, calculated in checks.items():
        if require_nonnegative_int(summary.get(field), f"quality.exact_duplicates.{field}") != calculated:
            raise ComponentInputError(
                f"quality.exact_duplicates.{field} does not match exact_duplicates.csv."
            )


def parse_near_candidates_allowing_duplicate_edges(
    rows: Iterable[dict[str, str]],
) -> list[JsonDict]:
    """Parse valid candidate rows while retaining repeat edges for later normalization.

    Existing producer output has unique unordered path pairs.  Parsing one row at a
    time preserves that schema validation while permitting a repeated edge from an
    externally regenerated CSV to be explicitly normalized rather than silently
    influencing connectivity more than once.
    """
    candidates: list[JsonDict] = []
    seen_ids: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        try:
            parsed = near_review.parse_near_candidates([row])
        except near_review.ReviewInputError as exception:
            raise ComponentInputError(
                f"Near Duplicate source row {row_number} is invalid: {exception}"
            ) from exception
        candidate = parsed[0]
        candidate_id = candidate["pair_id"]
        if candidate_id in seen_ids:
            raise ComponentInputError(
                f"Near Duplicate source row {row_number} has a duplicate candidate_id."
            )
        seen_ids.add(candidate_id)
        candidates.append(candidate)
    return sorted(candidates, key=lambda item: item["pair_id"])


def validate_near_summary(near_summary: JsonDict, candidates: Iterable[JsonDict]) -> None:
    """Confirm source CSV candidate totals and flags match the quality report."""
    candidate_list = list(candidates)
    checks = {
        "candidate_count": len(candidate_list),
        "cross_class_candidate_count": sum(
            bool(candidate["cross_class"]) for candidate in candidate_list
        ),
        "train_test_candidate_count": sum(
            bool(candidate["source_provenance_cross_split"])
            for candidate in candidate_list
        ),
    }
    for field, calculated in checks.items():
        expected = require_nonnegative_int(near_summary.get(field), f"quality.near_duplicates.{field}")
        if expected != calculated:
            raise ComponentInputError(
                f"quality.near_duplicates.{field} does not match near_duplicates.csv."
            )


def exact_index_for_plan(exact_registry: JsonDict) -> dict[tuple[str, str], JsonDict]:
    """Adapt validated exact evidence to the existing plan-enrichment helper contract."""
    return {
        (member["path"], member["pixel_sha256"]): {
            "group_id": member["group_id"],
            "group_size": member["group_size"],
            "class_name": member["class_name"],
        }
        for member in exact_registry["member_by_path"].values()
    }


def load_plan_canonical_metadata(
    source_manifest_path: Path,
    plan_by_path: dict[str, JsonDict],
) -> dict[str, JsonDict]:
    """Read canonical flags needed to distinguish raw and canonical graph nodes."""
    rows = near_review.read_csv_rows(
        source_manifest_path,
        REQUIRED_PLAN_CANONICAL_COLUMNS,
        "source manifest",
    )
    metadata_by_path: dict[str, JsonDict] = {}
    canonical_count_by_group: Counter[str] = Counter()
    canonical_path_by_group: dict[str, str] = {}
    for row_number, row in enumerate(rows, start=2):
        path = near_review.safe_relative_path(row.get("source_path") or "", "source_path", row_number)
        canonical_path = near_review.safe_relative_path(
            row.get("canonical_source_path") or "", "canonical_source_path", row_number
        )
        is_canonical = near_review.parse_bool(
            row.get("is_canonical") or "", "is_canonical", row_number
        )
        source = plan_by_path.get(path)
        if source is None:
            raise ComponentInputError(
                f"Source manifest canonical row {path} is absent from validated enrichment data."
            )
        if path in metadata_by_path:
            raise ComponentInputError(f"Source manifest contains duplicate path: {path}")
        group_id = source["group_id"]
        metadata_by_path[path] = {
            "canonical_source_path": canonical_path,
            "is_canonical": is_canonical,
        }
        if canonical_path_by_group.setdefault(group_id, canonical_path) != canonical_path:
            raise ComponentInputError(
                f"Source manifest group {group_id} has inconsistent canonical_source_path values."
            )
        if is_canonical:
            canonical_count_by_group[group_id] += 1
            if canonical_path != path:
                raise ComponentInputError(
                    f"Source manifest canonical flag does not match canonical_source_path for {path}."
                )

    for path, source in plan_by_path.items():
        if path not in metadata_by_path:
            raise ComponentInputError(
                f"Validated source enrichment path is absent from the source manifest: {path}"
            )
        group_id = source["group_id"]
        canonical_path = canonical_path_by_group.get(group_id)
        if canonical_path is None or canonical_count_by_group[group_id] != 1:
            raise ComponentInputError(
                f"Source manifest group {group_id} must have exactly one canonical image."
            )
        if canonical_path not in metadata_by_path:
            raise ComponentInputError(
                f"Source manifest group {group_id} canonical path is not present."
            )
    return metadata_by_path


def validate_candidate_endpoint_consistency(candidates: Iterable[JsonDict]) -> dict[str, JsonDict]:
    """Ensure repeated references to one raw path retain immutable source metadata."""
    endpoint_by_path: dict[str, JsonDict] = {}
    for candidate in candidates:
        for side in ("a", "b"):
            path = candidate[f"image_{side}_path"]
            endpoint = {
                "path": path,
                "pixel_sha256": candidate[f"pixel_sha256_{side}"],
                "class_name": candidate[f"class_{side}"],
                "source_provenance": candidate[f"source_provenance_{side}"],
                "width": candidate[f"width_{side}"],
                "height": candidate[f"height_{side}"],
                "mode": candidate[f"mode_{side}"],
                "phash": candidate[f"phash_{side}"],
            }
            previous = endpoint_by_path.setdefault(path, endpoint)
            if previous != endpoint:
                raise ComponentInputError(
                    f"Near Duplicate CSV has inconsistent metadata for source path: {path}"
                )
    return endpoint_by_path


def build_node_index(
    candidates: Iterable[JsonDict],
    exact_registry: JsonDict,
    plan_by_path: dict[str, JsonDict] | None,
    canonical_metadata_by_path: dict[str, JsonDict] | None,
) -> dict[str, JsonDict]:
    """Build raw image-path nodes and annotate immutable canonical-group identity."""
    candidate_list = list(candidates)
    endpoint_by_path = validate_candidate_endpoint_consistency(candidate_list)
    member_by_path = exact_registry["member_by_path"]
    group_by_sha = exact_registry["group_by_sha"]

    singleton_paths_by_sha: dict[str, set[str]] = defaultdict(set)
    for endpoint in endpoint_by_path.values():
        if endpoint["path"] not in member_by_path:
            singleton_paths_by_sha[endpoint["pixel_sha256"]].add(endpoint["path"])
    ambiguous_singletons = [
        digest for digest, paths in singleton_paths_by_sha.items() if len(paths) > 1
    ]
    if ambiguous_singletons:
        raise ComponentInputError(
            "Near Duplicate paths share a pixel SHA-256 but are absent from exact_duplicates.csv."
        )

    active_exact_group_ids = {
        member_by_path[path]["group_id"]
        for path in endpoint_by_path
        if path in member_by_path
    }
    source_records: dict[str, JsonDict] = dict(endpoint_by_path)
    for group_id in active_exact_group_ids:
        for member in exact_registry["groups_by_id"][group_id]["members"]:
            existing = source_records.get(member["path"])
            comparison = {
                "path": member["path"],
                "pixel_sha256": member["pixel_sha256"],
                "class_name": member["class_name"],
                "source_provenance": member["source_provenance"],
                "width": member["width"],
                "height": member["height"],
                "mode": member["mode"],
            }
            if existing is not None:
                for key, value in comparison.items():
                    if key in existing and existing[key] not in {None, ""} and value not in {None, ""}:
                        if existing[key] != value:
                            raise ComponentInputError(
                                f"Exact and Near Duplicate evidence disagree for {member['path']}."
                            )
            else:
                source_records[member["path"]] = comparison

    nodes: dict[str, JsonDict] = {}
    for path, source in sorted(source_records.items()):
        exact_member = member_by_path.get(path)
        if exact_member is not None:
            if any(
                (
                    exact_member["pixel_sha256"] != source["pixel_sha256"],
                    exact_member["class_name"] != source["class_name"],
                    exact_member["source_provenance"] != source["source_provenance"],
                )
            ):
                raise ComponentInputError(f"Exact and Near Duplicate evidence disagree for {path}.")
            exact_group_id = exact_member["group_id"]
            inferred_canonical_source_path = exact_registry["groups_by_id"][exact_group_id][
                "canonical_source_path"
            ]
            group_size = exact_member["group_size"]
        else:
            if source["pixel_sha256"] in group_by_sha:
                raise ComponentInputError(
                    f"Near Duplicate path {path} is missing from its exact duplicate group."
                )
            exact_group_id = ""
            inferred_canonical_source_path = path
            group_size = 1

        if plan_by_path is None:
            canonical_group_id = exact_group_id or f"singleton_{source['pixel_sha256']}"
            proposed_split = ""
            canonical_source_path = inferred_canonical_source_path
            is_canonical = path == canonical_source_path
        else:
            plan_source = plan_by_path.get(path)
            canonical_metadata = (
                canonical_metadata_by_path.get(path)
                if canonical_metadata_by_path is not None
                else None
            )
            if plan_source is None or canonical_metadata is None:
                raise ComponentInputError(
                    f"Near Duplicate graph node is absent from validated source manifest: {path}"
                )
            if any(
                (
                    plan_source["pixel_sha256"] != source["pixel_sha256"],
                    plan_source["class_name"] != source["class_name"],
                    plan_source["source_provenance"] != source["source_provenance"],
                )
            ):
                raise ComponentInputError(
                    f"Validated source manifest metadata disagrees with graph evidence for {path}."
                )
            if exact_group_id and plan_source["group_id"] != exact_group_id:
                raise ComponentInputError(
                    f"Validated plan group does not match exact group evidence for {path}."
                )
            canonical_group_id = plan_source["group_id"]
            proposed_split = plan_source["proposed_split"]
            canonical_source_path = canonical_metadata["canonical_source_path"]
            is_canonical = canonical_metadata["is_canonical"]
            if exact_group_id and canonical_source_path not in exact_registry["groups_by_id"][
                exact_group_id
            ]["member_paths"]:
                raise ComponentInputError(
                    f"Validated canonical path is outside exact group evidence for {path}."
                )

        nodes[path] = {
            "path": path,
            "class_name": source["class_name"],
            "source_provenance": source["source_provenance"],
            "proposed_split": proposed_split,
            "exact_group_id": exact_group_id,
            "canonical_group_id": canonical_group_id,
            "canonical_source_path": canonical_source_path,
            "is_canonical": is_canonical,
            "raw_node_role": (
                "canonical_representative"
                if is_canonical
                else "exact_duplicate_noncanonical"
            ),
            "pixel_sha256": source["pixel_sha256"],
            "width": source.get("width"),
            "height": source.get("height"),
            "mode": source.get("mode"),
            "phash": source.get("phash") or "",
            "exact_group_size": group_size,
        }

    canonical_groups: dict[str, list[JsonDict]] = defaultdict(list)
    for node in nodes.values():
        canonical_groups[node["canonical_group_id"]].append(node)
    for group_id, group_nodes in canonical_groups.items():
        sha_values = {node["pixel_sha256"] for node in group_nodes}
        if len(sha_values) != 1:
            raise ComponentInputError(
                f"Canonical group {group_id} contains more than one pixel SHA-256."
            )
        canonical_paths = {node["canonical_source_path"] for node in group_nodes}
        canonical_nodes = [node for node in group_nodes if node["is_canonical"]]
        if len(canonical_paths) != 1 or len(canonical_nodes) != 1:
            raise ComponentInputError(
                f"Canonical group {group_id} must expose exactly one canonical raw node."
            )
        if canonical_nodes[0]["path"] != next(iter(canonical_paths)):
            raise ComponentInputError(
                f"Canonical group {group_id} has an invalid canonical source path."
            )
    return nodes


def normalize_near_edges(
    candidates: Iterable[JsonDict], nodes: dict[str, JsonDict]
) -> tuple[list[JsonDict], int]:
    """Coalesce repeated raw-path pHash relationships before graph connectivity."""
    edge_by_paths: dict[tuple[str, str], JsonDict] = {}
    for candidate in candidates:
        left = candidate["image_a_path"]
        right = candidate["image_b_path"]
        if left not in nodes or right not in nodes:
            raise ComponentInputError("Near Duplicate edge endpoint is absent from the node index.")
        path_a, path_b = sorted((left, right))
        if path_a == path_b:
            raise ComponentInputError("Near Duplicate graph edge cannot connect one raw path to itself.")
        node_a = nodes[path_a]
        node_b = nodes[path_b]
        key = (path_a, path_b)
        planned_cross_split: bool | None
        if node_a["proposed_split"] and node_b["proposed_split"]:
            planned_cross_split = node_a["proposed_split"] != node_b["proposed_split"]
        else:
            planned_cross_split = None
        edge = edge_by_paths.setdefault(
            key,
            {
                "path_a": path_a,
                "path_b": path_b,
                "candidate_ids": [],
                "candidate_count": 0,
                "hamming_distance": candidate["hamming_distance"],
                "similarity": candidate["similarity"],
                "cross_class": node_a["class_name"] != node_b["class_name"],
                "source_provenance_cross_split": (
                    {node_a["source_provenance"], node_b["source_provenance"]}
                    == {"Training", "Testing"}
                ),
                "planned_cross_split": planned_cross_split,
            },
        )
        if (
            edge["hamming_distance"] != candidate["hamming_distance"]
            or abs(edge["similarity"] - candidate["similarity"]) > 0.00001
        ):
            raise ComponentInputError(
                f"Repeated Near Duplicate edge {path_a} / {path_b} has conflicting pHash evidence."
            )
        edge["candidate_ids"].append(candidate["pair_id"])
        edge["candidate_count"] += 1

    edges = []
    for edge in edge_by_paths.values():
        edge["candidate_ids"].sort()
        edges.append(edge)
    edges.sort(key=lambda item: (item["path_a"], item["path_b"]))
    duplicate_count = sum(edge["candidate_count"] - 1 for edge in edges)
    return edges, duplicate_count


def exact_logical_edges(
    nodes: dict[str, JsonDict], exact_registry: JsonDict
) -> list[JsonDict]:
    """Link active immutable exact-group members with a spanning tree, not a clique."""
    active_group_ids = sorted(
        {
            node["exact_group_id"]
            for node in nodes.values()
            if node["exact_group_id"]
        }
    )
    edges: list[JsonDict] = []
    for group_id in active_group_ids:
        group = exact_registry["groups_by_id"][group_id]
        member_paths = group["member_paths"]
        if any(path not in nodes for path in member_paths):
            raise ComponentInputError(
                f"Active exact group {group_id} was not fully represented in the raw graph."
            )
        root = nodes[member_paths[0]]["canonical_source_path"]
        if root not in member_paths:
            raise ComponentInputError(f"Exact group {group_id} has an invalid canonical root.")
        for path in member_paths:
            if path == root:
                continue
            edges.append(
                {
                    "path_a": root,
                    "path_b": path,
                    "exact_group_id": group_id,
                    "kind": "exact_group_link",
                }
            )
    return sorted(edges, key=lambda item: (item["path_a"], item["path_b"]))


def normalize_canonical_near_edges(
    near_edges: Iterable[JsonDict], nodes: dict[str, JsonDict]
) -> tuple[list[JsonDict], int]:
    """Collapse parallel raw pHash edges between the same canonical exact groups."""
    edge_by_groups: dict[tuple[str, str], JsonDict] = {}
    for edge in near_edges:
        group_a = nodes[edge["path_a"]]["canonical_group_id"]
        group_b = nodes[edge["path_b"]]["canonical_group_id"]
        if group_a == group_b:
            raise ComponentInputError(
                "A Near Duplicate edge incorrectly collapses into one canonical exact group."
            )
        key = tuple(sorted((group_a, group_b)))
        canonical_edge = edge_by_groups.setdefault(
            key,
            {
                "canonical_group_a": key[0],
                "canonical_group_b": key[1],
                "raw_edge_count": 0,
                "raw_candidate_count": 0,
                "candidate_ids": [],
                "minimum_hamming_distance": edge["hamming_distance"],
                "maximum_hamming_distance": edge["hamming_distance"],
                "raw_edge_paths": [],
            },
        )
        canonical_edge["raw_edge_count"] += 1
        canonical_edge["raw_candidate_count"] += edge["candidate_count"]
        canonical_edge["candidate_ids"].extend(edge["candidate_ids"])
        canonical_edge["minimum_hamming_distance"] = min(
            canonical_edge["minimum_hamming_distance"], edge["hamming_distance"]
        )
        canonical_edge["maximum_hamming_distance"] = max(
            canonical_edge["maximum_hamming_distance"], edge["hamming_distance"]
        )
        canonical_edge["raw_edge_paths"].append([edge["path_a"], edge["path_b"]])

    canonical_edges = []
    for edge in edge_by_groups.values():
        edge["candidate_ids"].sort()
        edge["raw_edge_paths"].sort()
        canonical_edges.append(edge)
    canonical_edges.sort(
        key=lambda item: (item["canonical_group_a"], item["canonical_group_b"])
    )
    collapsed_count = sum(edge["raw_edge_count"] - 1 for edge in canonical_edges)
    return canonical_edges, collapsed_count


def build_graph(
    candidates: Iterable[JsonDict],
    exact_registry: JsonDict,
    plan_by_path: dict[str, JsonDict] | None = None,
    canonical_metadata_by_path: dict[str, JsonDict] | None = None,
) -> JsonDict:
    """Create the raw-path graph, its exact links, and normalized edge views."""
    candidate_list = list(candidates)
    nodes = build_node_index(
        candidate_list,
        exact_registry,
        plan_by_path,
        canonical_metadata_by_path,
    )
    near_edges, raw_duplicate_near_edge_count = normalize_near_edges(candidate_list, nodes)
    exact_edges = exact_logical_edges(nodes, exact_registry)
    canonical_near_edges, canonical_group_duplicate_edge_count = normalize_canonical_near_edges(
        near_edges, nodes
    )

    union_find = UnionFind(nodes)
    for edge in near_edges:
        union_find.union(edge["path_a"], edge["path_b"])
    for edge in exact_edges:
        union_find.union(edge["path_a"], edge["path_b"])
    node_paths_by_root: dict[str, list[str]] = defaultdict(list)
    for path in nodes:
        node_paths_by_root[union_find.find(path)].append(path)
    for paths in node_paths_by_root.values():
        paths.sort()

    return {
        "nodes": nodes,
        "near_edges": near_edges,
        "exact_edges": exact_edges,
        "canonical_near_edges": canonical_near_edges,
        "node_paths_by_root": dict(node_paths_by_root),
        "raw_candidate_count": len(candidate_list),
        "raw_duplicate_near_edge_count": raw_duplicate_near_edge_count,
        "canonical_group_duplicate_edge_count": canonical_group_duplicate_edge_count,
    }


def canonical_distribution(
    nodes: Iterable[JsonDict], field: str
) -> dict[str, int]:
    """Count each canonical group once per observed label or proposed split value."""
    values_by_group: dict[str, set[str]] = defaultdict(set)
    for node in nodes:
        value = node[field]
        if value:
            values_by_group[node["canonical_group_id"]].add(value)
    counts: Counter[str] = Counter()
    for values in values_by_group.values():
        counts.update(values)
    return dict(sorted(counts.items(), key=lambda item: item[0].casefold()))


def raw_distribution(nodes: Iterable[JsonDict], field: str) -> dict[str, int]:
    """Count raw paths separately so exact-copy inflation remains visible but distinct."""
    counts = Counter(node[field] for node in nodes if node[field])
    return dict(sorted(counts.items(), key=lambda item: item[0].casefold()))


def component_id_for(canonical_group_ids: Iterable[str]) -> str:
    """Create a stable content-derived component identifier independent of CSV row order."""
    identity = "\n".join(sorted(canonical_group_ids)).encode("utf-8")
    return "component_" + hashlib.sha256(identity).hexdigest()[:20]


def derive_component_priority(
    *, cross_class: bool, cross_split_for_priority: bool
) -> tuple[int, str]:
    """Apply the required component-level manual-review ordering."""
    if cross_class and cross_split_for_priority:
        return 1, PRIORITY_LABELS[1]
    if cross_split_for_priority:
        return 2, PRIORITY_LABELS[2]
    if cross_class:
        return 3, PRIORITY_LABELS[3]
    return 4, PRIORITY_LABELS[4]


def component_sort_key(component: JsonDict) -> tuple[Any, ...]:
    """Order components by mandated risk tier then direct pHash evidence strength."""
    return (
        component["review_priority"],
        component["minimum_hamming_distance"],
        -component["canonical_group_count"],
        -component["node_count"],
        component["component_id"],
    )


def analyze_components(graph: JsonDict, plan_enrichment_status: str) -> list[JsonDict]:
    """Calculate review-only summaries for every connected raw-path component."""
    nodes: dict[str, JsonDict] = graph["nodes"]
    component_paths = graph["node_paths_by_root"]
    path_to_root = {
        path: root for root, paths in component_paths.items() for path in paths
    }
    near_by_root: dict[str, list[JsonDict]] = defaultdict(list)
    exact_by_root: dict[str, list[JsonDict]] = defaultdict(list)
    canonical_near_by_root: dict[str, list[JsonDict]] = defaultdict(list)

    for edge in graph["near_edges"]:
        roots = {path_to_root[edge["path_a"]], path_to_root[edge["path_b"]]}
        if len(roots) != 1:
            raise ComponentInputError("A normalized Near Duplicate edge spans components.")
        near_by_root[next(iter(roots))].append(edge)
    for edge in graph["exact_edges"]:
        roots = {path_to_root[edge["path_a"]], path_to_root[edge["path_b"]]}
        if len(roots) != 1:
            raise ComponentInputError("An exact-group link spans components.")
        exact_by_root[next(iter(roots))].append(edge)
    for edge in graph["canonical_near_edges"]:
        member_paths = [
            path
            for path, node in nodes.items()
            if node["canonical_group_id"] == edge["canonical_group_a"]
        ]
        if not member_paths:
            raise ComponentInputError("Canonical Near Duplicate edge has no raw graph member.")
        canonical_near_by_root[path_to_root[member_paths[0]]].append(edge)

    components: list[JsonDict] = []
    for root, paths in component_paths.items():
        member_nodes = [nodes[path] for path in paths]
        group_ids = sorted({node["canonical_group_id"] for node in member_nodes})
        near_edges = sorted(
            near_by_root[root], key=lambda item: (item["path_a"], item["path_b"])
        )
        exact_edges = sorted(
            exact_by_root[root], key=lambda item: (item["path_a"], item["path_b"])
        )
        canonical_near_edges = sorted(
            canonical_near_by_root[root],
            key=lambda item: (item["canonical_group_a"], item["canonical_group_b"]),
        )
        if not near_edges:
            raise ComponentInputError(
                "Graph scope must not include an exact-only component without a Near Duplicate edge."
            )
        class_values = {node["class_name"] for node in member_nodes}
        proposed_split_values = {
            node["proposed_split"] for node in member_nodes if node["proposed_split"]
        }
        cross_class = len(class_values) > 1
        cross_class_near_edge_count = sum(edge["cross_class"] for edge in near_edges)
        source_cross_split = {
            node["source_provenance"] for node in member_nodes
        } == {"Training", "Testing"}
        source_cross_split_near_edge_count = sum(
            edge["source_provenance_cross_split"] for edge in near_edges
        )
        if plan_enrichment_status == "validated":
            cross_split: bool | None = len(proposed_split_values) > 1
            cross_split_near_edge_count = sum(
                edge["planned_cross_split"] is True for edge in near_edges
            )
            cross_split_basis = "validated_proposed_split"
            cross_split_for_priority = bool(cross_split)
        else:
            cross_split = None
            cross_split_near_edge_count = source_cross_split_near_edge_count
            cross_split_basis = "unavailable_use_source_provenance_for_priority"
            cross_split_for_priority = source_cross_split
        priority, priority_label = derive_component_priority(
            cross_class=cross_class,
            cross_split_for_priority=cross_split_for_priority,
        )
        hamming_distances = [edge["hamming_distance"] for edge in near_edges]
        component = {
            "component_id": component_id_for(group_ids),
            "node_count": len(member_nodes),
            "canonical_group_count": len(group_ids),
            "edge_count": len(near_edges) + len(exact_edges),
            "near_edge_count": len(near_edges),
            "raw_candidate_count": sum(edge["candidate_count"] for edge in near_edges),
            "canonical_near_edge_count": len(canonical_near_edges),
            "exact_logical_edge_count": len(exact_edges),
            # This counts canonical groups, not raw image copies.  A cross-labelled
            # exact group may contribute once to each observed class by design.
            "class_distribution": canonical_distribution(member_nodes, "class_name"),
            "raw_class_distribution": raw_distribution(member_nodes, "class_name"),
            "proposed_split_distribution": (
                canonical_distribution(member_nodes, "proposed_split")
                if plan_enrichment_status == "validated"
                else {}
            ),
            "raw_proposed_split_distribution": (
                raw_distribution(member_nodes, "proposed_split")
                if plan_enrichment_status == "validated"
                else {}
            ),
            "cross_class": cross_class,
            "cross_class_near_edge_count": cross_class_near_edge_count,
            "has_cross_class_near_edge": cross_class_near_edge_count > 0,
            "cross_class_without_direct_near_edge": cross_class and cross_class_near_edge_count == 0,
            "cross_split": cross_split,
            "cross_split_basis": cross_split_basis,
            "cross_split_near_edge_count": cross_split_near_edge_count,
            "has_cross_split_near_edge": cross_split_near_edge_count > 0,
            "cross_split_without_direct_near_edge": (
                bool(cross_split_for_priority) and cross_split_near_edge_count == 0
            ),
            "source_provenance_cross_split": source_cross_split,
            "source_provenance_cross_split_near_edge_count": source_cross_split_near_edge_count,
            "minimum_hamming_distance": min(hamming_distances),
            "maximum_hamming_distance": max(hamming_distances),
            "review_priority": priority,
            "review_priority_label": priority_label,
            "review_priority_basis": {
                "component_spans_classes": cross_class,
                "component_cross_split_for_priority": cross_split_for_priority,
                "cross_split_basis": cross_split_basis,
                "direct_cross_class_near_edge_count": cross_class_near_edge_count,
                "direct_cross_split_near_edge_count": cross_split_near_edge_count,
            },
            "member_image_paths": paths,
            "canonical_group_ids": group_ids,
            "review_status": "pending_human_component_review",
            "reviewer_decision": "",
            "reviewer_notes": "",
            "reviewer_id": "",
            "reviewed_at_utc": "",
            "members": sorted(member_nodes, key=lambda item: item["path"]),
            "near_edges": near_edges,
            "exact_edges": exact_edges,
            "canonical_near_edges": canonical_near_edges,
        }
        components.append(component)
    return sorted(components, key=component_sort_key)


def validate_graph_integrity(
    graph: JsonDict, components: Iterable[JsonDict], candidates: Iterable[JsonDict]
) -> JsonDict:
    """Prove exact one-component coverage and source-CSV aggregate consistency."""
    component_list = list(components)
    candidate_list = list(candidates)
    component_by_path: dict[str, str] = {}
    component_by_candidate_id: dict[str, str] = {}
    graph_edge_count = 0
    for component in component_list:
        graph_edge_count += component["edge_count"]
        for path in component["member_image_paths"]:
            if path in component_by_path:
                raise ComponentInputError(f"Raw graph node appears in multiple components: {path}")
            component_by_path[path] = component["component_id"]
        for edge in component["near_edges"]:
            if component_by_path.get(edge["path_a"]) != component["component_id"] or component_by_path.get(
                edge["path_b"]
            ) != component["component_id"]:
                raise ComponentInputError("Near Duplicate edge is assigned outside its component.")
            for candidate_id in edge["candidate_ids"]:
                if candidate_id in component_by_candidate_id:
                    raise ComponentInputError(
                        f"Near Duplicate candidate is assigned to multiple components: {candidate_id}"
                    )
                component_by_candidate_id[candidate_id] = component["component_id"]
        for edge in component["exact_edges"]:
            if component_by_path.get(edge["path_a"]) != component["component_id"] or component_by_path.get(
                edge["path_b"]
            ) != component["component_id"]:
                raise ComponentInputError("Exact logical edge is assigned outside its component.")

    expected_paths = set(graph["nodes"])
    if set(component_by_path) != expected_paths or len(component_by_path) != len(expected_paths):
        raise ComponentInputError("Not every raw graph node belongs to exactly one component.")
    expected_candidate_ids = {candidate["pair_id"] for candidate in candidate_list}
    if set(component_by_candidate_id) != expected_candidate_ids or len(component_by_candidate_id) != len(
        expected_candidate_ids
    ):
        raise ComponentInputError(
            "Not every Near Duplicate candidate edge belongs to exactly one component."
        )
    if len(expected_candidate_ids) != len(candidate_list):
        raise ComponentInputError("Near Duplicate candidate IDs are not unique.")
    if sum(component["raw_candidate_count"] for component in component_list) != len(
        candidate_list
    ):
        raise ComponentInputError("Component candidate totals do not match near_duplicates.csv.")
    if sum(component["near_edge_count"] for component in component_list) != len(
        graph["near_edges"]
    ):
        raise ComponentInputError("Component normalized Near Duplicate edge totals are inconsistent.")
    if sum(component["exact_logical_edge_count"] for component in component_list) != len(
        graph["exact_edges"]
    ):
        raise ComponentInputError("Component exact logical edge totals are inconsistent.")
    if graph_edge_count != len(graph["near_edges"]) + len(graph["exact_edges"]):
        raise ComponentInputError("Component graph edge totals are inconsistent.")

    source_cross_class_count = sum(bool(candidate["cross_class"]) for candidate in candidate_list)
    edge_cross_class_count = sum(
        edge["candidate_count"] for edge in graph["near_edges"] if edge["cross_class"]
    )
    source_cross_provenance_count = sum(
        bool(candidate["source_provenance_cross_split"]) for candidate in candidate_list
    )
    edge_cross_provenance_count = sum(
        edge["candidate_count"]
        for edge in graph["near_edges"]
        if edge["source_provenance_cross_split"]
    )
    if source_cross_class_count != edge_cross_class_count:
        raise ComponentInputError("Cross-class candidate totals differ after edge normalization.")
    if source_cross_provenance_count != edge_cross_provenance_count:
        raise ComponentInputError("Cross-provenance candidate totals differ after edge normalization.")

    return {
        "status": "passed",
        "all_near_duplicate_edges_exactly_one_component": True,
        "all_raw_graph_nodes_exactly_one_component": True,
        "component_candidate_total_matches_source_csv": True,
        "component_normalized_edge_total_matches_graph": True,
        "source_candidate_count": len(candidate_list),
        "normalized_raw_near_edge_count": len(graph["near_edges"]),
        "exact_logical_edge_count": len(graph["exact_edges"]),
        "graph_edge_count": graph_edge_count,
        "raw_graph_node_count": len(graph["nodes"]),
        "source_cross_class_candidate_count": source_cross_class_count,
        "source_cross_provenance_cross_split_candidate_count": source_cross_provenance_count,
        "raw_duplicate_near_edge_count_normalized": graph["raw_duplicate_near_edge_count"],
        "canonical_group_parallel_near_edge_count_normalized": graph[
            "canonical_group_duplicate_edge_count"
        ],
    }


def component_size_distribution(components: Iterable[JsonDict]) -> list[JsonDict]:
    """Return a stable raw-node component-size distribution for reports and charts."""
    counts = Counter(component["node_count"] for component in components)
    return [
        {"node_count": node_count, "component_count": counts[node_count]}
        for node_count in sorted(counts)
    ]


def graph_metrics(
    graph: JsonDict,
    components: Iterable[JsonDict],
    near_summary: JsonDict,
    plan_enrichment_status: str,
) -> JsonDict:
    """Create aggregate metrics while preserving raw and canonical counts separately."""
    component_list = list(components)
    canonical_group_count = len(
        {node["canonical_group_id"] for node in graph["nodes"].values()}
    )
    priority_counts = Counter(component["review_priority"] for component in component_list)
    return {
        "graph_scope": (
            "Near Duplicate candidate endpoints plus every member of an exact group "
            "incident to a candidate endpoint. Exact-only groups with no Near Duplicate "
            "candidate are intentionally outside this review graph."
        ),
        "candidate_search_complete": near_summary["candidate_search_complete"],
        "raw_near_candidate_count": graph["raw_candidate_count"],
        "normalized_raw_near_edge_count": len(graph["near_edges"]),
        "raw_duplicate_near_edge_count_normalized": graph["raw_duplicate_near_edge_count"],
        "normalized_canonical_group_near_edge_count": len(graph["canonical_near_edges"]),
        "canonical_group_parallel_near_edge_count_normalized": graph[
            "canonical_group_duplicate_edge_count"
        ],
        "raw_graph_node_count": len(graph["nodes"]),
        "canonical_group_count": canonical_group_count,
        "component_count": len(component_list),
        "graph_edge_count": len(graph["near_edges"]) + len(graph["exact_edges"]),
        "component_edge_count_definition": (
            "Each component edge_count is normalized raw Near Duplicate edges plus "
            "a spanning-tree set of logical exact-group links."
        ),
        "exact_logical_edge_count": len(graph["exact_edges"]),
        "components_with_cross_class_members": sum(
            component["cross_class"] for component in component_list
        ),
        "components_with_direct_cross_class_near_edge": sum(
            component["has_cross_class_near_edge"] for component in component_list
        ),
        "components_with_cross_split_members": sum(
            component["cross_split"] is True for component in component_list
        ),
        "components_with_direct_cross_split_near_edge": sum(
            component["has_cross_split_near_edge"] for component in component_list
        ),
        "components_with_source_provenance_cross_split_members": sum(
            component["source_provenance_cross_split"] for component in component_list
        ),
        "review_priority_distribution": {
            f"P{priority}": priority_counts[priority] for priority in sorted(PRIORITY_LABELS)
        },
        "component_size_distribution": component_size_distribution(component_list),
        "plan_enrichment_status": plan_enrichment_status,
    }


def image_url(relative_path: str) -> str:
    """Return a path relative to reports/ that preserves SageMaker base URL prefixes."""
    return near_review.image_url(relative_path)


def embedding_options_from_args(args: argparse.Namespace) -> asset_embedding.EmbeddingOptions:
    """Build validated bounded Data-URI limits from component dashboard CLI options."""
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
        raise ComponentInputError(f"Invalid HTML asset embedding option: {exception}") from exception
    return options


def component_image_paths(records: Iterable[JsonDict]) -> list[str]:
    """Collect deduplicated raw MRI paths from client-ready component records."""
    paths: set[str] = set()
    for record in records:
        members = record.get("members")
        if not isinstance(members, list):
            raise ComponentInputError("Component dashboard record is missing member images.")
        for member in members:
            if not isinstance(member, dict) or not isinstance(member.get("path"), str):
                raise ComponentInputError("Component dashboard member is missing an image path.")
            paths.add(member["path"])
    return sorted(paths)


def prepare_component_embedded_assets(
    records: Iterable[JsonDict],
    data_root: Path,
    options: asset_embedding.EmbeddingOptions,
) -> JsonDict:
    """Embed trusted local figures and deduplicated MRI thumbnails for one component page."""
    try:
        return asset_embedding.prepare_embedded_assets(
            data_root=data_root,
            figures_root=FIGURES_DIR,
            image_paths=component_image_paths(records),
            figure_references=FIGURE_REFERENCES.values(),
            options=options,
        )
    except asset_embedding.AssetEmbeddingError as exception:
        raise ComponentInputError(f"Could not prepare embedded dashboard assets: {exception}") from exception


def verify_node_images(
    nodes: Iterable[JsonDict], data_root: Path, max_pixels: int
) -> dict[str, JsonDict]:
    """Read each gallery image once without changing it, recording display availability."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    Image.MAX_IMAGE_PIXELS = max_pixels
    statuses: dict[str, JsonDict] = {}
    for node in nodes:
        relative_path = node["path"]
        source_path = near_review.safe_source_image_path(data_root, relative_path)
        if source_path is None:
            statuses[relative_path] = {
                "status": "unavailable",
                "reason": "missing_or_unsafe_path",
            }
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(source_path) as opened:
                    if opened.width * opened.height > max_pixels:
                        raise ValueError("image_exceeds_pixel_limit")
                    opened.load()
                    image = ImageOps.exif_transpose(opened)
                    image.load()
                    actual = (image.width, image.height, image.mode)
            expected = (node.get("width"), node.get("height"), node.get("mode"))
            known_expected = all(value not in {None, ""} for value in expected)
            if known_expected and actual != expected:
                statuses[relative_path] = {
                    "status": "metadata_mismatch",
                    "expected": {
                        "width": expected[0],
                        "height": expected[1],
                        "mode": expected[2],
                    },
                    "actual": {"width": actual[0], "height": actual[1], "mode": actual[2]},
                }
            else:
                statuses[relative_path] = {"status": "available"}
        except (UnidentifiedImageError, OSError, ValueError, Warning) as exception:
            statuses[relative_path] = {
                "status": "unavailable",
                "reason": exception.__class__.__name__,
            }
    return statuses


def validate_html_relative_paths(nodes: Iterable[JsonDict]) -> JsonDict:
    """Statically prove report-relative image and figure URLs resolve inside the clone."""
    html_path = PurePosixPath(project_relative(COMPONENT_HTML_PATH))
    html_directory = html_path.parent
    expected_figure_paths = {
        name: PurePosixPath(project_relative(path)) for name, path in FIGURE_PATHS.items()
    }
    for name, figure_path in expected_figure_paths.items():
        resolved = PurePosixPath(
            posixpath.normpath((html_directory / f"figures/{figure_path.name}").as_posix())
        )
        if resolved != figure_path:
            raise ComponentInputError(
                f"Relative chart URL for {name} does not resolve below reports/figures/."
            )
    checked = 0
    for node in nodes:
        url = image_url(node["path"])
        if not url.startswith("../data/raw/classification/") or url.startswith("/"):
            raise ComponentInputError("MRI image URL must be a safe relative reports/ URL.")
        resolved = PurePosixPath(posixpath.normpath((html_directory / unquote(url)).as_posix()))
        expected = PurePosixPath("data/raw/classification") / PurePosixPath(node["path"])
        if resolved != expected:
            raise ComponentInputError(
                f"MRI image URL does not resolve to the expected data path: {node['path']}"
            )
        checked += 1
    return {
        "status": "passed",
        "html_report_path": html_path.as_posix(),
        "chart_url_prefix": "figures/",
        "mri_image_url_prefix": "../data/raw/classification/",
        "checked_mri_node_urls": checked,
        "sagemaker_jupyterlab_requirement": (
            "Open reports/near_duplicate_components.html as a served file, such as "
            "JupyterLab Open in New Tab, rather than an editor preview. Relative URLs "
            "retain the SageMaker Studio or Jupyter Server base path."
        ),
    }


def html_components(
    components: Iterable[JsonDict], image_status: dict[str, JsonDict]
) -> list[JsonDict]:
    """Prepare safe JSON payload records for the client-side component gallery."""
    records: list[JsonDict] = []
    for component in components:
        record = {
            key: component[key]
            for key in (
                "component_id",
                "node_count",
                "canonical_group_count",
                "edge_count",
                "near_edge_count",
                "raw_candidate_count",
                "canonical_near_edge_count",
                "exact_logical_edge_count",
                "class_distribution",
                "raw_class_distribution",
                "proposed_split_distribution",
                "cross_class",
                "cross_class_near_edge_count",
                "has_cross_class_near_edge",
                "cross_class_without_direct_near_edge",
                "cross_split",
                "cross_split_basis",
                "cross_split_near_edge_count",
                "has_cross_split_near_edge",
                "cross_split_without_direct_near_edge",
                "source_provenance_cross_split",
                "source_provenance_cross_split_near_edge_count",
                "minimum_hamming_distance",
                "maximum_hamming_distance",
                "review_priority",
                "review_priority_label",
                "review_priority_basis",
                "member_image_paths",
                "canonical_group_ids",
                "review_status",
                "reviewer_decision",
                "reviewer_notes",
                "reviewer_id",
                "reviewed_at_utc",
            )
        }
        record["members"] = []
        for node in component["members"]:
            member = dict(node)
            member["image_url"] = image_url(node["path"])
            member["image_availability"] = image_status.get(node["path"], {"status": "not_checked"})
            record["members"].append(member)
        record["near_edges"] = [
            {
                "path_a": edge["path_a"],
                "path_b": edge["path_b"],
                "candidate_ids": edge["candidate_ids"],
                "hamming_distance": edge["hamming_distance"],
                "candidate_count": edge["candidate_count"],
                "cross_class": edge["cross_class"],
                "planned_cross_split": edge["planned_cross_split"],
                "source_provenance_cross_split": edge["source_provenance_cross_split"],
            }
            for edge in component["near_edges"]
        ]
        record["exact_edges"] = [
            {
                "path_a": edge["path_a"],
                "path_b": edge["path_b"],
                "exact_group_id": edge["exact_group_id"],
            }
            for edge in component["exact_edges"]
        ]
        records.append(record)
    return records


def normalize_component_html_records(records: Iterable[JsonDict]) -> list[JsonDict]:
    """Rebuild original-image links from validated member paths on HTML-only refresh."""
    normalized: list[JsonDict] = []
    for component_index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ComponentInputError(f"Component dashboard record {component_index} is not an object.")
        members = record.get("members")
        if not isinstance(members, list):
            raise ComponentInputError(
                f"Component dashboard record {component_index} is missing member images."
            )
        output = dict(record)
        output_members: list[JsonDict] = []
        for member_index, member in enumerate(members, start=1):
            if not isinstance(member, dict):
                raise ComponentInputError(
                    f"Component {component_index} member {member_index} is not an object."
                )
            output_member = dict(member)
            path = near_review.safe_relative_path(
                output_member.get("path") or "",
                "member.path",
                member_index,
            )
            output_member["path"] = path
            output_member["image_url"] = image_url(path)
            availability = output_member.get("image_availability")
            output_member["image_availability"] = (
                availability if isinstance(availability, dict) else {"status": "not_checked"}
            )
            output_members.append(output_member)
        output["members"] = output_members
        output["reviewer_decision"] = near_review.validate_reviewer_decision(
            output.get("reviewer_decision"), allow_blank=True
        )
        output["review_status"] = str(
            output.get("review_status") or "pending_human_component_review"
        ).strip() or "pending_human_component_review"
        output["reviewer_notes"] = str(output.get("reviewer_notes") or "")
        output["reviewer_id"] = str(output.get("reviewer_id") or "")
        output["reviewed_at_utc"] = str(output.get("reviewed_at_utc") or "")
        normalized.append(output)
    return normalized


def _ledger_text(value: Any, field: str, *, allow_blank: bool = False) -> str:
    """Validate a ledger text field before it becomes dashboard decision state."""
    if not isinstance(value, str):
        raise ComponentInputError(f"{field} must be text in the decision ledger.")
    text = value.strip()
    if not text and not allow_blank:
        raise ComponentInputError(f"{field} must not be blank in the decision ledger.")
    if "\x00" in text or "\r" in text or "\n" in text:
        raise ComponentInputError(
            f"{field} must not contain control line breaks in the decision ledger."
        )
    return text


def _validate_integrity_ledger_timestamp(value: Any, field: str) -> str:
    """Require the canonical explicit UTC timestamp used by the integrity ledger."""
    timestamp = _ledger_text(value, field)
    if not timestamp.endswith("Z"):
        raise ComponentInputError(f"{field} must have an explicit UTC Z suffix.")
    try:
        parsed = datetime.fromisoformat(timestamp[:-1] + "+00:00")
    except ValueError as exception:
        raise ComponentInputError(f"{field} must be ISO-8601 UTC.") from exception
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ComponentInputError(f"{field} must be UTC.")
    return timestamp


def _validate_integrity_ledger_event(row: dict[str, str], row_number: int) -> JsonDict:
    """Apply the decision-ledger contract before rendering any event as reviewed."""
    event_id = _ledger_text(row.get("event_id"), f"Decision ledger row {row_number} event_id")
    subject_type = _ledger_text(
        row.get("subject_type"), f"Decision ledger row {row_number} subject_type"
    )
    if subject_type not in {"candidate", "component", "exact_group"}:
        raise ComponentInputError(
            f"Decision ledger row {row_number} has an unsupported subject_type."
        )
    subject_id = _ledger_text(
        row.get("subject_id"), f"Decision ledger row {row_number} subject_id"
    )
    decision = near_review.validate_reviewer_decision(row.get("decision"))
    review_status = _ledger_text(
        row.get("review_status"), f"Decision ledger row {row_number} review_status"
    )
    if review_status not in {"recorded", "reviewed"}:
        raise ComponentInputError(
            f"Decision ledger row {row_number} has an unsupported review_status."
        )
    return {
        "event_id": event_id,
        "subject_type": subject_type,
        "subject_id": subject_id,
        "decision": decision,
        "reviewer_notes": _ledger_text(
            row.get("reviewer_notes", ""),
            f"Decision ledger row {row_number} reviewer_notes",
            allow_blank=True,
        ),
        "reviewer_id": _ledger_text(
            row.get("reviewer_id", ""),
            f"Decision ledger row {row_number} reviewer_id",
            allow_blank=True,
        ),
        "reviewed_at_utc": _validate_integrity_ledger_timestamp(
            row.get("reviewed_at_utc"),
            f"Decision ledger row {row_number} reviewed_at_utc",
        ),
        "evidence_references": _ledger_text(
            row.get("evidence_references"),
            f"Decision ledger row {row_number} evidence_references",
        ),
        "review_status": review_status,
    }


def merge_component_decision_ledger(
    records: Iterable[JsonDict], ledger_path: Path
) -> list[JsonDict]:
    """Merge component-only ledger decisions without modifying the append-only ledger.

    Every nonblank component decision must target the rendered component set.  When
    more than one distinct human decision exists for a component, the dashboard
    shows a conflict state rather than choosing a newer decision automatically.
    Candidate and exact-group ledger events are deliberately ignored here because
    they are rendered in their own pair-level or integrity-summary contexts.
    """
    record_list = list(records)
    component_ids = {record.get("component_id") for record in record_list}
    if not all(isinstance(component_id, str) and component_id for component_id in component_ids):
        raise ComponentInputError("Component dashboard records are missing valid component IDs.")
    if not ledger_path.is_file() or ledger_path.is_symlink():
        raise ComponentInputError(f"Decision ledger is not a regular file: {ledger_path}")
    with ledger_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != INTEGRITY_DECISION_LEDGER_FIELDS:
            raise ComponentInputError(
                "Decision ledger columns do not match the Data Integrity Review schema."
            )
        events_by_component: dict[str, list[JsonDict]] = defaultdict(list)
        seen_event_ids: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ComponentInputError(
                    f"Decision ledger row {row_number} has more values than its schema permits."
                )
            event = _validate_integrity_ledger_event(row, row_number)
            if event["event_id"] in seen_event_ids:
                raise ComponentInputError(
                    f"Decision ledger row {row_number} has a duplicate event_id."
                )
            seen_event_ids.add(event["event_id"])
            if event["subject_type"] != "component":
                continue
            component_id = event["subject_id"]
            if component_id not in component_ids:
                raise ComponentInputError(
                    f"Decision ledger row {row_number} references an unknown component_id: {component_id}."
                )
            events_by_component[component_id].append(event)

    merged: list[JsonDict] = []
    for record in record_list:
        component_id = record["component_id"]
        events = sorted(
            events_by_component[component_id],
            key=lambda event: (event["reviewed_at_utc"], event["event_id"]),
        )
        decisions = sorted({event["decision"] for event in events})
        if not decisions:
            state = "pending"
            displayed_decision = ""
            review_status = "pending_human_component_review"
        elif len(decisions) == 1:
            state = decisions[0]
            displayed_decision = state
            review_status = "reviewed"
        else:
            state = "conflicting_human_decisions"
            displayed_decision = ""
            review_status = state
        output = dict(record)
        output.update(
            {
                "review_status": review_status,
                "reviewer_decision": displayed_decision,
                "review_decision_state": state,
                "reviewer_notes": " | ".join(
                    event["reviewer_notes"] for event in events if event["reviewer_notes"]
                ),
                "reviewer_id": ", ".join(
                    sorted({event["reviewer_id"] for event in events if event["reviewer_id"]})
                ),
                "reviewed_at_utc": max(
                    (event["reviewed_at_utc"] for event in events), default=""
                ),
                "review_events": [
                    {
                        key: event[key]
                        for key in (
                            "event_id",
                            "decision",
                            "reviewer_notes",
                            "reviewer_id",
                            "reviewed_at_utc",
                            "evidence_references",
                            "review_status",
                        )
                    }
                    for event in events
                ],
                "review_state_source": "data_integrity_review_decision_ledger",
            }
        )
        merged.append(output)
    return merged


def render_html(
    components: list[JsonDict],
    metrics: JsonDict,
    page_size: int,
    embedded_assets: JsonDict | None = None,
) -> str:
    """Render a self-contained component gallery with Data-URI assets and safe DOM APIs."""
    embedded_assets = embedded_assets or {
        "figures": {},
        "images": {},
        "metrics": {"status": "not_embedded"},
    }
    payload = {
        "components": components,
        "metrics": metrics,
        "pageSize": page_size,
        "priorityLabels": PRIORITY_LABELS,
        "allowedDecisions": near_review.ALLOWED_REVIEWER_DECISIONS,
        "embeddedFigures": embedded_assets["figures"],
        "embeddedImages": embedded_assets["images"],
        "assetEmbedding": embedded_assets["metrics"],
    }
    embedded_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    template = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
__DASHBOARD_DOCUMENT_BASE__
<title>NeuroScope AI Near Duplicate Component Review</title>
<style>
:root { color-scheme:light; --ink:#172033; --muted:#60708a; --line:#d7e0ec; --panel:#fff; --bg:#f4f7fb; --p1:#991b1b; --p2:#b45309; --p3:#6d28d9; --p4:#0f766e; }
* { box-sizing:border-box; } body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
header { background:#0f172a; color:#fff; padding:26px max(20px,calc((100vw - 1600px)/2)); } h1 { font-size:26px; margin:0 0 8px; } .note { color:#dbeafe; max-width:1180px; } main { max-width:1600px; padding:20px; margin:0 auto; }
.controls,.summary,.card { background:var(--panel); border:1px solid var(--line); border-radius:12px; box-shadow:0 1px 2px #0f172a12; } .controls { display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; padding:16px; } label { display:grid; gap:4px; font-weight:650; } input,select,button { font:inherit; border:1px solid #b9c7d9; border-radius:7px; background:#fff; padding:8px; } button { cursor:pointer; background:#eef3f9; font-weight:650; } button:disabled { cursor:not-allowed; opacity:.5; }
.summary { display:flex; flex-wrap:wrap; gap:15px; padding:12px; margin:16px 0; } .summary span { white-space:nowrap; } .charts { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; margin:16px 0; } .charts figure { margin:0; background:#fff; border:1px solid var(--line); border-radius:10px; padding:8px; } .charts img { display:block; width:100%; height:270px; object-fit:contain; background:#fbfdff; } .chartAsset { width:100%; min-height:270px; display:grid; place-items:center; padding:14px; background:#fbfdff; color:var(--muted); text-align:center; }
#cards { display:grid; gap:18px; } .card { border-left:7px solid var(--p4); padding:16px; overflow:hidden; } .p1 { border-left-color:var(--p1); } .p2 { border-left-color:var(--p2); } .p3 { border-left-color:var(--p3); } .cardHead { display:flex; flex-wrap:wrap; align-items:baseline; gap:9px; } .componentId { font-size:17px; overflow-wrap:anywhere; } .badge { display:inline-block; border-radius:999px; padding:3px 9px; background:#e9eff6; font-size:12px; } .priority { font-weight:800; }
.componentGrid { display:grid; grid-template-columns:minmax(300px,.9fr) minmax(420px,1.5fr); gap:14px; margin-top:14px; } .facts { border:1px solid var(--line); border-radius:9px; padding:11px; background:#fbfdff; } .facts dl { display:grid; grid-template-columns:max-content 1fr; gap:5px 10px; margin:0; } .facts dt { color:var(--muted); } .facts dd { margin:0; overflow-wrap:anywhere; } .networkWrap { border:1px solid var(--line); border-radius:9px; padding:8px; background:#fbfdff; } .networkTitle { color:var(--muted); margin:0 0 5px; font-size:12px; font-weight:650; } .network { width:100%; min-height:260px; display:block; } .gallery { display:grid; grid-template-columns:repeat(auto-fill,minmax(215px,1fr)); gap:12px; margin-top:14px; } .gallery figure { margin:0; border:1px solid var(--line); border-radius:8px; padding:8px; background:#fbfdff; } .gallery img { display:block; height:190px; width:100%; object-fit:contain; background:#e8edf4; cursor:zoom-in; } .gallery figcaption { margin-top:8px; overflow-wrap:anywhere; } .meta { display:grid; grid-template-columns:max-content 1fr; gap:3px 8px; margin:0; } .meta dt { color:var(--muted); } .meta dd { margin:0; overflow-wrap:anywhere; } .unavailable { min-height:190px; display:grid; place-items:center; text-align:center; padding:10px; border:1px dashed #dc2626; color:#991b1b; background:#fef2f2; } .galleryMore { margin-top:12px; } .pagination { display:flex; align-items:center; justify-content:space-between; gap:12px; margin:16px 0; } .legend { color:var(--muted); font-size:12px; margin:9px 0 0; }
@media (max-width:900px) { .componentGrid { grid-template-columns:1fr; } } @media (max-width:600px) { main { padding:12px; } .gallery { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
<h1>NeuroScope AI · Near Duplicate Component Review</h1>
<div class="note">Each connected component is a manual-review candidate group, not proof that every member shares one origin. pHash similarity is not transitive. Exact Duplicate groups remain immutable evidence and are only shown as logical graph links. The review summary distinguishes automatic component evidence from human decisions, including unresolved conflicts. Open this report as a served file in SageMaker JupyterLab, for example <strong>Open in New Tab</strong>, so its relative MRI URLs resolve from <code>reports/</code>.</div>
</header>
<main>
<section class="controls" aria-label="Component filters">
<label>Component ID search<input id="search" placeholder="component_..."></label>
<label>Class<select id="classFilter"><option value="">All classes</option></select></label>
<label>Cross-class<select id="crossClassFilter"><option value="">Any</option><option value="true">Yes</option><option value="false">No</option></select></label>
<label>Cross-split<select id="crossSplitFilter"><option value="">Any</option><option value="true">Yes</option><option value="false">No</option><option value="unavailable">Unavailable</option></select></label>
<label>Priority<select id="priorityFilter"><option value="">All priorities</option></select></label>
<label>Sort<select id="sort"><option value="priority">Review priority</option><option value="sizeDesc">Component size (largest)</option><option value="sizeAsc">Component size (smallest)</option><option value="similarity">Highest similarity</option><option value="id">Component ID</option></select></label>
</section>
<section id="summary" class="summary" aria-live="polite"></section>
<section class="charts" aria-label="Component analysis charts">
<figure data-figure-reference="figures/near_duplicate_component_size_distribution.png"><a href="figures/near_duplicate_component_size_distribution.png" target="_blank" rel="noopener"><div class="chartAsset" data-chart-asset role="img" aria-label="Near Duplicate connected component size distribution">Embedded graph unavailable.</div></a><figcaption>Component size distribution</figcaption></figure>
<figure data-figure-reference="figures/near_duplicate_component_class_conflicts.png"><a href="figures/near_duplicate_component_class_conflicts.png" target="_blank" rel="noopener"><div class="chartAsset" data-chart-asset role="img" aria-label="Component class conflict distribution">Embedded graph unavailable.</div></a><figcaption>Class conflict and direct-edge evidence</figcaption></figure>
<figure data-figure-reference="figures/near_duplicate_component_cross_split_distribution.png"><a href="figures/near_duplicate_component_cross_split_distribution.png" target="_blank" rel="noopener"><div class="chartAsset" data-chart-asset role="img" aria-label="Component cross-split distribution">Embedded graph unavailable.</div></a><figcaption>Cross-split and direct-edge evidence</figcaption></figure>
<figure data-figure-reference="figures/near_duplicate_graph_overview.png"><a href="figures/near_duplicate_graph_overview.png" target="_blank" rel="noopener"><div class="chartAsset" data-chart-asset role="img" aria-label="Near Duplicate graph overview">Embedded graph unavailable.</div></a><figcaption>Near Duplicate graph overview</figcaption></figure>
<figure data-figure-reference="figures/near_duplicate_component_top_risk_networks.png"><a href="figures/near_duplicate_component_top_risk_networks.png" target="_blank" rel="noopener"><div class="chartAsset" data-chart-asset role="img" aria-label="Top risk component network graphs">Embedded graph unavailable.</div></a><figcaption>Highest-risk component network graphs</figcaption></figure>
</section>
<div class="pagination"><button id="previous">Previous</button><span id="page"></span><button id="next">Next</button></div>
<section id="cards"></section>
<div class="pagination"><button id="previousBottom">Previous</button><span></span><button id="nextBottom">Next</button></div>
</main>
<script id="component-data" type="application/json">__COMPONENT_PAYLOAD__</script>
<script>
(() => {
  const data = JSON.parse(document.getElementById('component-data').textContent);
  const state = { page: 0 };
  const $ = (id) => document.getElementById(id);
  const assetUrl = (value) => new URL(value, document.baseURI).href;
  const hydrateEmbeddedFigures = () => {
    document.querySelectorAll('[data-figure-reference]').forEach((figure) => {
      const reference=figure.dataset.figureReference; const anchor=figure.querySelector('a'); const holder=figure.querySelector('[data-chart-asset]'); const asset=data.embeddedFigures[reference];
      if (anchor) anchor.href=assetUrl(reference);
      if (!holder) return;
      if (asset && asset.status==='embedded') { const image=document.createElement('img'); image.src=asset.data_uri; image.alt=holder.getAttribute('aria-label') || 'Embedded dashboard figure'; holder.replaceWith(image); }
      else { holder.textContent=`Embedded graph unavailable: ${asset && asset.reason ? asset.reason : 'not_embedded'}`; }
    });
  };
  hydrateEmbeddedFigures();
  const controls = ['search','classFilter','crossClassFilter','crossSplitFilter','priorityFilter','sort'].map($);
  const svgNs = 'http://www.w3.org/2000/svg';
  const palette = ['#2563eb','#dc2626','#059669','#7c3aed','#d97706','#0891b2','#be123c','#4d7c0f'];
  const allClasses = [...new Set(data.components.flatMap(component => component.members.map(member => member.class_name)))].sort((a,b) => a.localeCompare(b));
  const classColors = new Map(allClasses.map((name,index) => [name,palette[index % palette.length]]));
  const option = (select, value, text) => { const node=document.createElement('option'); node.value=value; node.textContent=text; select.append(node); };
  allClasses.forEach(value => option($('classFilter'), value, value));
  [...new Set(data.components.map(component => component.review_priority))].sort((a,b) => a-b).forEach(value => option($('priorityFilter'), String(value), `P${value} · ${data.priorityLabels[value]}`));
  const displayValue = (value) => value === null || value === undefined || value === '' ? 'Unavailable' : String(value);
  const boolMatch = (filter, value) => !filter || (filter === 'unavailable' ? value === null || value === undefined : String(value) === filter);
  function filtered() {
    const query=$('search').value.trim().toLowerCase(); const classValue=$('classFilter').value;
    const crossClass=$('crossClassFilter').value; const crossSplit=$('crossSplitFilter').value; const priority=$('priorityFilter').value;
    const rows=data.components.filter(component => (!query || component.component_id.toLowerCase().includes(query)) && (!classValue || component.members.some(member => member.class_name===classValue)) && boolMatch(crossClass,component.cross_class) && boolMatch(crossSplit,component.cross_split) && (!priority || String(component.review_priority)===priority));
    rows.sort((a,b) => {
      const sort=$('sort').value;
      if (sort==='sizeDesc') return b.node_count-a.node_count || a.review_priority-b.review_priority || a.component_id.localeCompare(b.component_id);
      if (sort==='sizeAsc') return a.node_count-b.node_count || a.review_priority-b.review_priority || a.component_id.localeCompare(b.component_id);
      if (sort==='similarity') return a.minimum_hamming_distance-b.minimum_hamming_distance || a.review_priority-b.review_priority || a.component_id.localeCompare(b.component_id);
      if (sort==='id') return a.component_id.localeCompare(b.component_id);
      return a.review_priority-b.review_priority || a.minimum_hamming_distance-b.minimum_hamming_distance || b.canonical_group_count-a.canonical_group_count || a.component_id.localeCompare(b.component_id);
    });
    return rows;
  }
  const supportedDecision = (component) => {
    const decision=String(component.reviewer_decision || '').trim();
    return data.allowedDecisions.includes(decision) ? decision : '';
  };
  const reviewStats = (records) => {
    const stats={total:records.length,reviewed:0,pending:0,pendingP1:0,sameImageVariant:0,likelyRelated:0,distinctImages:0,uncertain:0,decisionConflicts:0,crossClass:0,unresolvedCrossClass:0,crossSplit:0,nonDistinctCrossSplit:0};
    records.forEach(component => {
      const decision=supportedDecision(component);
      const hasHumanDecision=Boolean(decision) || component.review_decision_state==='conflicting_human_decisions';
      if (hasHumanDecision) stats.reviewed+=1; else stats.pending+=1;
      if (component.review_priority===1 && !hasHumanDecision) stats.pendingP1+=1;
      if (component.review_decision_state==='conflicting_human_decisions') stats.decisionConflicts+=1;
      if (decision==='same_image_variant') stats.sameImageVariant+=1;
      if (decision==='likely_related') stats.likelyRelated+=1;
      if (decision==='distinct_images') stats.distinctImages+=1;
      if (decision==='uncertain') stats.uncertain+=1;
      if (component.cross_class) { stats.crossClass+=1; if (decision!=='distinct_images') stats.unresolvedCrossClass+=1; }
      const crossSplitForReview=component.cross_split===true || (component.cross_split===null && component.source_provenance_cross_split===true);
      if (crossSplitForReview) { stats.crossSplit+=1; if (decision!=='distinct_images') stats.nonDistinctCrossSplit+=1; }
    });
    return stats;
  };
  function detail(label,value) { const dt=document.createElement('dt'); dt.textContent=label; const dd=document.createElement('dd'); dd.textContent=displayValue(value); return [dt,dd]; }
  function makeSvg(name, attributes={}) { const node=document.createElementNS(svgNs,name); Object.entries(attributes).forEach(([key,value]) => node.setAttribute(key,String(value))); return node; }
  function addSvgTitle(node, text) { const title=makeSvg('title'); title.textContent=text; node.append(title); }
  function renderNetwork(component) {
    const wrap=document.createElement('div'); wrap.className='networkWrap'; const title=document.createElement('p'); title.className='networkTitle'; title.textContent='Relationship graph: solid lines are pHash Near Duplicate candidate links; dashed lines logically connect immutable Exact Duplicate group members.'; wrap.append(title);
    const svg=makeSvg('svg',{class:'network',viewBox:'0 0 760 290',role:'img','aria-label':`Relationship graph for ${component.component_id}`}); const nodes=[...component.members].sort((a,b) => a.path.localeCompare(b.path)); const positions=new Map(); const count=nodes.length;
    nodes.forEach((node,index) => { const angle=(Math.PI*2*index/count)-Math.PI/2; positions.set(node.path,{x:380+Math.cos(angle)*Math.min(280,110+count*4),y:145+Math.sin(angle)*Math.min(95,50+count*2)}); });
    const drawLine=(edge,dashed) => { const a=positions.get(edge.path_a); const b=positions.get(edge.path_b); if (!a || !b) return; const conflict=edge.cross_class || edge.planned_cross_split===true || edge.source_provenance_cross_split===true; const line=makeSvg('line',{x1:a.x,y1:a.y,x2:b.x,y2:b.y,stroke:dashed?'#94a3b8':conflict?'#dc2626':'#4f6d8f','stroke-width':dashed?1.4:2.3,'stroke-dasharray':dashed?'5 4':'none','stroke-linecap':'round',opacity:dashed ? .75 : .85}); addSvgTitle(line,dashed?`Exact group link: ${edge.exact_group_id}`:`Near candidate(s): ${edge.candidate_ids.join(', ')} · pHash distance ${edge.hamming_distance}`); svg.append(line); };
    component.exact_edges.forEach(edge => drawLine(edge,true)); component.near_edges.forEach(edge => drawLine(edge,false));
    nodes.forEach((node,index) => { const point=positions.get(node.path); const group=makeSvg('g'); const circle=makeSvg('circle',{cx:point.x,cy:point.y,r:10,fill:classColors.get(node.class_name) || '#475569',stroke:node.is_canonical?'#0f172a':'#94a3b8','stroke-width':node.is_canonical?2.5:1.2}); addSvgTitle(circle,`${node.path}\nClass: ${node.class_name}\nProposed split: ${displayValue(node.proposed_split)}\nRole: ${node.raw_node_role}`); group.append(circle); if (count<=18) { const label=makeSvg('text',{x:point.x+13,y:point.y+4,fill:'#334155','font-size':'10'}); label.textContent=String(index+1); group.append(label); } svg.append(group); });
    wrap.append(svg); const legend=document.createElement('p'); legend.className='legend'; legend.textContent=`Nodes: ${component.node_count} raw images / ${component.canonical_group_count} canonical groups. Direct cross-class pHash edges: ${component.cross_class_near_edge_count}. Direct cross-split pHash edges: ${component.cross_split_near_edge_count}.`; wrap.append(legend); return wrap;
  }
  function memberPanel(member) {
    const figure=document.createElement('figure'); const availability=member.image_availability || {status:'not_checked'}; const resourceUrl=assetUrl(member.image_url); const embedded=data.embeddedImages[member.path];
    if (embedded && embedded.status==='embedded') { const link=document.createElement('a'); link.href=resourceUrl; link.target='_blank'; link.rel='noopener'; link.title='Open original image in a new tab'; const image=document.createElement('img'); image.src=embedded.data_uri; image.loading='lazy'; image.decoding='async'; image.alt=`MRI image thumbnail ${member.path}`; image.addEventListener('error', () => { const unavailable=document.createElement('div'); unavailable.className='unavailable'; unavailable.textContent=`Embedded thumbnail unavailable: ${member.path}`; link.replaceWith(unavailable); const direct=document.createElement('a'); direct.href=resourceUrl; direct.target='_blank'; direct.rel='noopener'; direct.textContent='Open original image in a new tab'; figure.prepend(direct); }); link.append(image); figure.append(link); }
    else { const unavailable=document.createElement('div'); unavailable.className='unavailable'; const reason=embedded && embedded.reason ? embedded.reason : availability.status; unavailable.textContent=`Image thumbnail unavailable (${reason}): ${member.path}`; figure.append(unavailable); const direct=document.createElement('a'); direct.href=resourceUrl; direct.target='_blank'; direct.rel='noopener'; direct.textContent='Open original image in a new tab'; figure.append(direct); }
    const caption=document.createElement('figcaption'); const list=document.createElement('dl'); list.className='meta'; [['Path',member.path],['Class',member.class_name],['Original provenance',member.source_provenance],['Proposed split',member.proposed_split || 'Unavailable'],['Exact group ID',member.exact_group_id || 'No exact duplicate group'],['Canonical group ID',member.canonical_group_id],['Role',member.raw_node_role],['Pixel SHA-256',member.pixel_sha256]].forEach(([label,value]) => list.append(...detail(label,value))); caption.append(list); figure.append(caption); return figure;
  }
  function factPanel(component) {
    const box=document.createElement('section'); box.className='facts'; const list=document.createElement('dl'); const classEvidence=component.has_cross_class_near_edge ? `Yes (${component.cross_class_near_edge_count} direct pHash edge(s))` : component.cross_class ? 'Yes (member labels differ, but no direct cross-class pHash edge)' : 'No'; const splitEvidence=component.cross_split===null ? `Unavailable for proposed split; source provenance spans Training/Testing: ${component.source_provenance_cross_split}` : component.has_cross_split_near_edge ? `Yes (${component.cross_split_near_edge_count} direct pHash edge(s))` : component.cross_split ? 'Yes (member splits differ, but no direct cross-split pHash edge)' : 'No';
    [['Raw images',component.node_count],['Canonical groups',component.canonical_group_count],['Graph edges',component.edge_count],['Near candidate rows',component.raw_candidate_count],['pHash distance range',`${component.minimum_hamming_distance}–${component.maximum_hamming_distance}`],['Canonical class distribution',JSON.stringify(component.class_distribution)],['Proposed split distribution',component.cross_split===null?'Unavailable':JSON.stringify(component.proposed_split_distribution)],['Cross-class component',classEvidence],['Cross-split component',splitEvidence],['Priority basis',component.cross_split_basis],['Review status',component.review_status],['Reviewer decision',component.review_decision_state || component.reviewer_decision || 'Pending']].forEach(([label,value]) => list.append(...detail(label,value))); box.append(list); return box;
  }
  function componentCard(component) {
    const card=document.createElement('article'); card.className=`card p${component.review_priority}`; const head=document.createElement('div'); head.className='cardHead'; const name=document.createElement('strong'); name.className='componentId'; name.textContent=component.component_id; head.append(name);
    const decision=supportedDecision(component); [[`priority`, `P${component.review_priority} · ${component.review_priority_label}`],[`badge`,`${component.node_count} raw nodes`],[`badge`,`${component.canonical_group_count} canonical groups`],[`badge`,`pHash ${component.minimum_hamming_distance}–${component.maximum_hamming_distance}`],[`badge`,`cross-class ${component.cross_class}`],[`badge`,`cross-split ${displayValue(component.cross_split)}`],[`badge`,`review ${component.review_status || 'pending'}`],[`badge`,decision ? `decision ${decision}` : component.review_decision_state==='conflicting_human_decisions' ? 'decision conflict' : 'decision pending']].forEach(([kind,text]) => { const badge=document.createElement('span'); badge.className=`badge ${kind}`; badge.textContent=text; head.append(badge); }); card.append(head);
    const grid=document.createElement('div'); grid.className='componentGrid'; grid.append(factPanel(component),renderNetwork(component)); card.append(grid); const gallery=document.createElement('div'); gallery.className='gallery'; const firstMembers=component.members.slice(0,18); firstMembers.forEach(member => gallery.append(memberPanel(member))); card.append(gallery); if (component.members.length>firstMembers.length) { const more=document.createElement('button'); more.className='galleryMore'; more.textContent=`Show all ${component.members.length} MRI images`; more.addEventListener('click',() => { component.members.slice(firstMembers.length).forEach(member => gallery.append(memberPanel(member))); more.remove(); }); card.append(more); } return card;
  }
  function render() {
    const rows=filtered(); const pageCount=Math.max(1,Math.ceil(rows.length/data.pageSize)); state.page=Math.min(state.page,pageCount-1); const start=state.page*data.pageSize; const visible=rows.slice(start,start+data.pageSize); const cards=$('cards'); cards.replaceChildren(); visible.forEach(component => cards.append(componentCard(component)));
    const metrics=data.metrics; const allStats=reviewStats(data.components); const filteredStats=reviewStats(rows); const summary=$('summary'); summary.replaceChildren(); [['Filtered components',rows.length],['All components',metrics.component_count],['Review progress',`${allStats.reviewed} reviewed / ${allStats.pending} pending`],['Pending P1 reviews',allStats.pendingP1],['Confirmed same-image variants',allStats.sameImageVariant],['Confirmed distinct images',allStats.distinctImages],['Likely related',allStats.likelyRelated],['Uncertain decisions',allStats.uncertain],['Conflicting decisions',allStats.decisionConflicts],['Cross-class components / unresolved',`${allStats.crossClass} / ${allStats.unresolvedCrossClass}`],['Cross-split components / non-distinct risk',`${allStats.crossSplit} / ${allStats.nonDistinctCrossSplit}`],['Filtered reviewed / pending',`${filteredStats.reviewed} / ${filteredStats.pending}`],['Raw graph nodes',metrics.raw_graph_node_count],['Canonical groups',metrics.canonical_group_count],['Near candidate rows',metrics.raw_near_candidate_count],['Candidate search complete',metrics.candidate_search_complete],['Plan enrichment',metrics.plan_enrichment_status]].forEach(([label,value]) => { const item=document.createElement('span'); item.textContent=`${label}: ${displayValue(value)}`; summary.append(item); });
    $('page').textContent=`Page ${state.page+1} / ${pageCount} · showing ${visible.length} of ${rows.length}`; $('previous').disabled=$('previousBottom').disabled=state.page===0; $('next').disabled=$('nextBottom').disabled=state.page>=pageCount-1;
  }
  controls.forEach(control => control.addEventListener(control.id==='search'?'input':'change',() => { state.page=0; render(); }));
  [['previous',-1],['previousBottom',-1],['next',1],['nextBottom',1]].forEach(([id,delta]) => $(id).addEventListener('click',() => { state.page+=delta; render(); window.scrollTo({top:0,behavior:'smooth'}); }));
  render();
})();
</script>
</body>
</html>
"""
    return (
        template.replace(
            "__DASHBOARD_DOCUMENT_BASE__", near_review.dashboard_document_base_markup()
        ).replace("__COMPONENT_PAYLOAD__", embedded_json)
    )


def refresh_component_html(
    html_path: Path,
    data_root: Path,
    options: asset_embedding.EmbeddingOptions,
    decision_ledger_path: Path | None = None,
) -> JsonDict:
    """Refresh HTML and optionally import component ledger decisions read-only."""
    expected_sha256 = near_review.sha256_file(html_path)
    payload = near_review.read_embedded_dashboard_payload(html_path, "component-data")
    if near_review.sha256_file(html_path) != expected_sha256:
        raise ComponentInputError("Dashboard changed while its refresh payload was being read.")
    components = payload.get("components")
    metrics = payload.get("metrics")
    page_size = payload.get("pageSize")
    if (
        not isinstance(components, list)
        or not all(isinstance(component, dict) for component in components)
        or not isinstance(metrics, dict)
        or isinstance(page_size, bool)
        or not isinstance(page_size, int)
        or page_size < 1
    ):
        raise ComponentInputError("Existing component dashboard payload has an unsupported schema.")
    components = normalize_component_html_records(components)
    if decision_ledger_path is not None:
        components = merge_component_decision_ledger(components, decision_ledger_path)
    before_bytes = html_path.stat().st_size
    embedded_assets = prepare_component_embedded_assets(components, data_root, options)
    try:
        near_review.preserve_previously_embedded_assets_or_fail(payload, embedded_assets)
    except near_review.ReviewInputError as exception:
        raise ComponentInputError(str(exception)) from exception
    try:
        near_review.write_refreshed_html_if_unchanged(
            html_path,
            render_html(components, metrics, page_size, embedded_assets),
            expected_sha256,
        )
    except near_review.ReviewInputError as exception:
        raise ComponentInputError(str(exception)) from exception
    after_bytes = html_path.stat().st_size
    return {
        **embedded_assets["metrics"],
        "html_size_before_bytes": before_bytes,
        "html_size_after_bytes": after_bytes,
        "html_size_delta_bytes": after_bytes - before_bytes,
    }


def component_csv_rows(components: Iterable[JsonDict]) -> list[JsonDict]:
    """Serialize required component fields into unambiguous CSV JSON cells."""
    rows: list[JsonDict] = []
    for component in components:
        rows.append(
            {
                "component_id": component["component_id"],
                "node_count": component["node_count"],
                "canonical_group_count": component["canonical_group_count"],
                "edge_count": component["edge_count"],
                "near_edge_count": component["near_edge_count"],
                "raw_candidate_count": component["raw_candidate_count"],
                "canonical_near_edge_count": component["canonical_near_edge_count"],
                "exact_logical_edge_count": component["exact_logical_edge_count"],
                "class_distribution": json.dumps(
                    component["class_distribution"], ensure_ascii=False, sort_keys=True
                ),
                "raw_class_distribution": json.dumps(
                    component["raw_class_distribution"], ensure_ascii=False, sort_keys=True
                ),
                "proposed_split_distribution": json.dumps(
                    component["proposed_split_distribution"], ensure_ascii=False, sort_keys=True
                ),
                "raw_proposed_split_distribution": json.dumps(
                    component["raw_proposed_split_distribution"], ensure_ascii=False, sort_keys=True
                ),
                "cross_class": component["cross_class"],
                "cross_class_near_edge_count": component["cross_class_near_edge_count"],
                "has_cross_class_near_edge": component["has_cross_class_near_edge"],
                "cross_class_without_direct_near_edge": component[
                    "cross_class_without_direct_near_edge"
                ],
                "cross_split": (
                    "unavailable" if component["cross_split"] is None else component["cross_split"]
                ),
                "cross_split_basis": component["cross_split_basis"],
                "cross_split_near_edge_count": component["cross_split_near_edge_count"],
                "has_cross_split_near_edge": component["has_cross_split_near_edge"],
                "cross_split_without_direct_near_edge": component[
                    "cross_split_without_direct_near_edge"
                ],
                "source_provenance_cross_split": component[
                    "source_provenance_cross_split"
                ],
                "source_provenance_cross_split_near_edge_count": component[
                    "source_provenance_cross_split_near_edge_count"
                ],
                "minimum_hamming_distance": component["minimum_hamming_distance"],
                "maximum_hamming_distance": component["maximum_hamming_distance"],
                "review_priority": component["review_priority"],
                "review_priority_label": component["review_priority_label"],
                "review_priority_basis": json.dumps(
                    component["review_priority_basis"], ensure_ascii=False, sort_keys=True
                ),
                "member_image_paths": json.dumps(
                    component["member_image_paths"], ensure_ascii=False
                ),
                "canonical_group_ids": json.dumps(
                    component["canonical_group_ids"], ensure_ascii=False
                ),
                "review_status": component["review_status"],
            }
        )
    return rows


def component_csv_fieldnames() -> list[str]:
    """Expose a stable CSV schema with the required component-review fields first."""
    return [
        "component_id",
        "node_count",
        "canonical_group_count",
        "edge_count",
        "near_edge_count",
        "raw_candidate_count",
        "canonical_near_edge_count",
        "exact_logical_edge_count",
        "class_distribution",
        "raw_class_distribution",
        "proposed_split_distribution",
        "raw_proposed_split_distribution",
        "cross_class",
        "cross_class_near_edge_count",
        "has_cross_class_near_edge",
        "cross_class_without_direct_near_edge",
        "cross_split",
        "cross_split_basis",
        "cross_split_near_edge_count",
        "has_cross_split_near_edge",
        "cross_split_without_direct_near_edge",
        "source_provenance_cross_split",
        "source_provenance_cross_split_near_edge_count",
        "minimum_hamming_distance",
        "maximum_hamming_distance",
        "review_priority",
        "review_priority_label",
        "review_priority_basis",
        "member_image_paths",
        "canonical_group_ids",
        "review_status",
    ]


def import_pyplot() -> Any:
    """Load Matplotlib's noninteractive backend only during figure generation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_figure(figure: Any, path: Path) -> None:
    """Save a high-resolution PNG atomically below reports/figures/."""
    plt = import_pyplot()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    figure.tight_layout()
    figure.savefig(temporary, format="png", dpi=300, bbox_inches="tight")
    plt.close(figure)
    temporary.replace(path)


def draw_component_network(axis: Any, component: JsonDict, *, show_labels: bool) -> None:
    """Draw one deterministic component network using raw nodes and typed links."""
    nodes = sorted(component["members"], key=lambda item: item["path"])
    count = len(nodes)
    positions: dict[str, tuple[float, float]] = {}
    for index, node in enumerate(nodes):
        angle = (2 * math.pi * index / count) - math.pi / 2
        positions[node["path"]] = (math.cos(angle), math.sin(angle))
    for edge in component["exact_edges"]:
        left, right = positions[edge["path_a"]], positions[edge["path_b"]]
        axis.plot(
            [left[0], right[0]],
            [left[1], right[1]],
            color="#94a3b8",
            linewidth=0.8,
            linestyle=(0, (3, 3)),
            zorder=1,
        )
    for edge in component["near_edges"]:
        left, right = positions[edge["path_a"]], positions[edge["path_b"]]
        is_conflict = (
            edge["cross_class"]
            or edge["planned_cross_split"] is True
            or edge["source_provenance_cross_split"]
        )
        axis.plot(
            [left[0], right[0]],
            [left[1], right[1]],
            color="#dc2626" if is_conflict else "#456a91",
            linewidth=1.25,
            alpha=0.85,
            zorder=2,
        )
    class_names = sorted({node["class_name"] for node in nodes}, key=str.casefold)
    colors = {
        class_name: ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2"][
            index % 6
        ]
        for index, class_name in enumerate(class_names)
    }
    for index, node in enumerate(nodes, start=1):
        x_value, y_value = positions[node["path"]]
        axis.scatter(
            [x_value],
            [y_value],
            s=56 if node["is_canonical"] else 33,
            color=colors[node["class_name"]],
            edgecolor="#0f172a" if node["is_canonical"] else "#94a3b8",
            linewidth=0.8,
            zorder=3,
        )
        if show_labels:
            axis.text(x_value, y_value, str(index), fontsize=7, ha="center", va="center", zorder=4)
    axis.set_aspect("equal")
    axis.set_xlim(-1.35, 1.35)
    axis.set_ylim(-1.35, 1.35)
    axis.axis("off")


def create_component_size_figure(components: list[JsonDict], path: Path) -> None:
    """Plot raw node counts per connected component."""
    plt = import_pyplot()
    distribution = component_size_distribution(components)
    figure, axis = plt.subplots(figsize=(10, 5.5))
    if not distribution:
        axis.text(0.5, 0.5, "No Near Duplicate components", ha="center", va="center")
        axis.set_axis_off()
    elif len(distribution) <= 30:
        x_values = [row["node_count"] for row in distribution]
        axis.bar([str(value) for value in x_values], [row["component_count"] for row in distribution], color="#2563eb")
        axis.set_xlabel("Raw image-path nodes per component")
        axis.set_ylabel("Component count")
        axis.grid(axis="y", alpha=0.25)
    else:
        sizes = [component["node_count"] for component in components]
        axis.hist(sizes, bins=min(30, max(sizes)), color="#2563eb", edgecolor="#dbeafe")
        axis.set_xlabel("Raw image-path nodes per component")
        axis.set_ylabel("Component count")
        axis.grid(axis="y", alpha=0.25)
    axis.set_title("Near Duplicate component size distribution", fontweight="bold")
    save_figure(figure, path)


def create_class_conflict_figure(components: list[JsonDict], path: Path) -> None:
    """Separate member-level class variation from direct pHash conflict links."""
    plt = import_pyplot()
    categories = {
        "No cross-class\nmembers": sum(not component["cross_class"] for component in components),
        "Cross-class members,\nno direct pHash edge": sum(
            component["cross_class_without_direct_near_edge"] for component in components
        ),
        "Direct cross-class\npHash edge": sum(
            component["has_cross_class_near_edge"] for component in components
        ),
    }
    figure, axis = plt.subplots(figsize=(10, 5.5))
    axis.bar(list(categories), list(categories.values()), color=["#64748b", "#a855f7", "#dc2626"])
    axis.set_ylabel("Component count")
    axis.set_title("Class variation versus direct Near Duplicate edge evidence", fontweight="bold")
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, path)


def create_cross_split_figure(components: list[JsonDict], path: Path) -> None:
    """Separate proposed-split component variation from direct candidate evidence."""
    plt = import_pyplot()
    unavailable = sum(component["cross_split"] is None for component in components)
    categories = {
        "Proposed split\nunavailable": unavailable,
        "No cross-split\nmembers": sum(component["cross_split"] is False for component in components),
        "Cross-split members,\nno direct pHash edge": sum(
            component["cross_split"] is True
            and component["cross_split_without_direct_near_edge"]
            for component in components
        ),
        "Direct cross-split\npHash edge": sum(
            component["cross_split"] is True and component["has_cross_split_near_edge"]
            for component in components
        ),
    }
    figure, axis = plt.subplots(figsize=(11, 5.5))
    axis.bar(
        list(categories),
        list(categories.values()),
        color=["#94a3b8", "#64748b", "#f59e0b", "#dc2626"],
    )
    axis.set_ylabel("Component count")
    axis.set_title("Proposed split variation versus direct Near Duplicate edge evidence", fontweight="bold")
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, path)


def create_graph_overview_figure(components: list[JsonDict], path: Path) -> None:
    """Draw every component in a deterministic grid as a whole-graph overview."""
    plt = import_pyplot()
    if not components:
        figure, axis = plt.subplots(figsize=(9, 6))
        axis.text(0.5, 0.5, "No Near Duplicate components", ha="center", va="center")
        axis.set_axis_off()
        save_figure(figure, path)
        return
    count = len(components)
    columns = max(1, math.ceil(math.sqrt(count)))
    rows = math.ceil(count / columns)
    figure, axis = plt.subplots(
        figsize=(max(11, min(32, columns * 1.4)), max(8, min(32, rows * 1.4)))
    )
    for index, component in enumerate(components):
        col = index % columns
        row = index // columns
        center_x, center_y = col, -row
        nodes = sorted(component["members"], key=lambda item: item["path"])
        positions: dict[str, tuple[float, float]] = {}
        radius = 0.38
        for node_index, node in enumerate(nodes):
            angle = (2 * math.pi * node_index / len(nodes)) - math.pi / 2
            positions[node["path"]] = (
                center_x + radius * math.cos(angle),
                center_y + radius * math.sin(angle),
            )
        for edge in component["exact_edges"]:
            left, right = positions[edge["path_a"]], positions[edge["path_b"]]
            axis.plot(
                [left[0], right[0]],
                [left[1], right[1]],
                color="#cbd5e1",
                linewidth=0.25,
                linestyle=(0, (2, 2)),
                zorder=1,
            )
        for edge in component["near_edges"]:
            left, right = positions[edge["path_a"]], positions[edge["path_b"]]
            axis.plot(
                [left[0], right[0]],
                [left[1], right[1]],
                color=PRIORITY_COLORS[component["review_priority"]],
                linewidth=0.45,
                alpha=0.7,
                zorder=2,
            )
        axis.scatter(
            [positions[node["path"]][0] for node in nodes],
            [positions[node["path"]][1] for node in nodes],
            s=6,
            color=PRIORITY_COLORS[component["review_priority"]],
            edgecolors="none",
            zorder=3,
        )
    axis.set_title(
        "Near Duplicate graph overview (components arranged independently)", fontweight="bold"
    )
    axis.set_aspect("equal")
    axis.set_axis_off()
    save_figure(figure, path)


def create_top_risk_network_figure(
    components: list[JsonDict], path: Path, max_components: int
) -> None:
    """Draw readable network views for the highest-priority review components."""
    plt = import_pyplot()
    selected = components[:max_components]
    if not selected:
        figure, axis = plt.subplots(figsize=(9, 6))
        axis.text(0.5, 0.5, "No Near Duplicate components", ha="center", va="center")
        axis.set_axis_off()
        save_figure(figure, path)
        return
    columns = min(3, len(selected))
    rows = math.ceil(len(selected) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 5.2, rows * 4.8), squeeze=False)
    for axis, component in zip(axes.flat, selected):
        draw_component_network(axis, component, show_labels=component["node_count"] <= 18)
        axis.set_title(
            f"P{component['review_priority']} · {component['component_id'][-8:]}\n"
            f"{component['node_count']} raw / {component['canonical_group_count']} canonical",
            fontsize=9,
        )
    for axis in list(axes.flat)[len(selected) :]:
        axis.set_axis_off()
    figure.suptitle(
        "Highest-priority Near Duplicate component networks\n"
        "Solid: pHash candidate link; dashed: logical exact-group link; red: direct conflict evidence",
        fontweight="bold",
        y=1.02,
    )
    save_figure(figure, path)


def create_figures(
    components: list[JsonDict], max_network_components: int
) -> dict[str, str]:
    """Generate all required high-resolution component-review PNG outputs."""
    create_component_size_figure(components, FIGURE_PATHS["component_size_distribution"])
    create_class_conflict_figure(components, FIGURE_PATHS["class_conflict_distribution"])
    create_cross_split_figure(components, FIGURE_PATHS["cross_split_distribution"])
    create_graph_overview_figure(components, FIGURE_PATHS["graph_overview"])
    create_top_risk_network_figure(
        components,
        FIGURE_PATHS["top_risk_component_networks"],
        max_network_components,
    )
    return {name: project_relative(path) for name, path in FIGURE_PATHS.items()}


def artifact_metadata(path: Path) -> JsonDict:
    """Record artifact hash metadata without changing an input file."""
    return near_review.artifact_metadata(path)


def component_report_records(components: Iterable[JsonDict]) -> list[JsonDict]:
    """Keep per-image annotations and typed links in the machine-readable report."""
    summary_keys = (
        "component_id",
        "node_count",
        "canonical_group_count",
        "edge_count",
        "near_edge_count",
        "raw_candidate_count",
        "canonical_near_edge_count",
        "exact_logical_edge_count",
        "class_distribution",
        "raw_class_distribution",
        "proposed_split_distribution",
        "raw_proposed_split_distribution",
        "cross_class",
        "cross_class_near_edge_count",
        "has_cross_class_near_edge",
        "cross_class_without_direct_near_edge",
        "cross_split",
        "cross_split_basis",
        "cross_split_near_edge_count",
        "has_cross_split_near_edge",
        "cross_split_without_direct_near_edge",
        "source_provenance_cross_split",
        "source_provenance_cross_split_near_edge_count",
        "minimum_hamming_distance",
        "maximum_hamming_distance",
        "review_priority",
        "review_priority_label",
        "review_priority_basis",
        "member_image_paths",
        "canonical_group_ids",
        "review_status",
    )
    member_keys = (
        "path",
        "class_name",
        "source_provenance",
        "proposed_split",
        "exact_group_id",
        "canonical_group_id",
        "canonical_source_path",
        "is_canonical",
        "raw_node_role",
        "pixel_sha256",
        "width",
        "height",
        "mode",
        "phash",
        "exact_group_size",
    )
    records: list[JsonDict] = []
    for component in components:
        record = {key: component[key] for key in summary_keys}
        record["member_images"] = [
            {key: member[key] for key in member_keys}
            for member in component["members"]
        ]
        record["near_duplicate_edges"] = [dict(edge) for edge in component["near_edges"]]
        record["exact_logical_edges"] = [dict(edge) for edge in component["exact_edges"]]
        record["canonical_near_duplicate_edges"] = [
            dict(edge) for edge in component["canonical_near_edges"]
        ]
        records.append(record)
    return records


def build_component_review(
    args: argparse.Namespace, paths: JsonDict
) -> tuple[JsonDict, list[JsonDict], list[JsonDict], JsonDict]:
    """Validate immutable evidence and construct every component output in memory."""
    quality = near_review.read_json_object(paths["quality"], "classification_quality_report.json")
    leakage = near_review.read_json_object(paths["leakage"], "leakage_analysis_report.json")
    near_summary = near_review.validate_base_provenance(
        quality,
        leakage,
        paths["quality"],
        paths["exact"],
        paths["near"],
    )
    near_rows = near_review.read_csv_rows(
        paths["near"], near_review.REQUIRED_NEAR_COLUMNS, "near_duplicates.csv"
    )
    exact_rows = near_review.read_csv_rows(
        paths["exact"], near_review.REQUIRED_EXACT_COLUMNS, "exact_duplicates.csv"
    )
    candidates = parse_near_candidates_allowing_duplicate_edges(near_rows)
    exact_registry = parse_exact_groups(exact_rows)
    validate_near_summary(near_summary, candidates)
    validate_exact_summary(quality, exact_registry)

    if near_review.plan_artifacts_present(paths):
        plan_enrichment = near_review.validate_plan_enrichment(paths)
        plan_by_path = plan_enrichment["source_by_path"]
        canonical_metadata_by_path = load_plan_canonical_metadata(
            paths["source_manifest"], plan_by_path
        )
        enriched_candidates = near_review.enrich_candidates(
            candidates,
            exact_index_for_plan(exact_registry),
            plan_by_path,
        )
        plan_review_queue_counts = near_review.validate_plan_review_queues(
            enriched_candidates,
            plan_enrichment["review_indices"],
        )
        plan_enrichment_status = "validated"
    elif args.allow_missing_plan:
        plan_enrichment = None
        plan_by_path = None
        canonical_metadata_by_path = None
        plan_review_queue_counts = {}
        plan_enrichment_status = "unavailable"
    else:
        raise ComponentInputError(
            "Validated plan artifacts are required for proposed split analysis. Run with "
            "--allow-missing-plan only for a provenance-only component review."
        )

    graph = build_graph(
        candidates,
        exact_registry,
        plan_by_path=plan_by_path,
        canonical_metadata_by_path=canonical_metadata_by_path,
    )
    components = analyze_components(graph, plan_enrichment_status)
    validation = validate_graph_integrity(graph, components, candidates)
    metrics = graph_metrics(graph, components, near_summary, plan_enrichment_status)
    validation["near_candidate_count_matches_quality_report"] = True
    validation["exact_group_count_matches_quality_report"] = True

    all_nodes = sorted(graph["nodes"].values(), key=lambda item: item["path"])
    relative_path_validation = validate_html_relative_paths(all_nodes)
    if args.skip_image_verification:
        image_status: dict[str, JsonDict] = {}
        image_verification: JsonDict = {"status": "skipped_by_option", "checked_paths": 0}
    elif not paths["data_root"].is_dir():
        image_status = {}
        image_verification = {
            "status": "unavailable_data_root",
            "checked_paths": 0,
            "data_root": project_relative(paths["data_root"]),
        }
    else:
        image_status = verify_node_images(all_nodes, paths["data_root"], args.max_image_pixels)
        image_verification = {
            "status": "completed",
            "checked_paths": len(image_status),
            "available_paths": sum(
                item["status"] == "available" for item in image_status.values()
            ),
            "unavailable_or_mismatched_paths": sum(
                item["status"] != "available" for item in image_status.values()
            ),
        }

    html_records = html_components(components, image_status)
    metadata = {
        "quality_report": artifact_metadata(paths["quality"]),
        "exact_duplicates_csv": artifact_metadata(paths["exact"]),
        "near_duplicates_csv": artifact_metadata(paths["near"]),
        "leakage_report": artifact_metadata(paths["leakage"]),
    }
    if plan_enrichment is not None:
        metadata.update(
            {
                "source_manifest": artifact_metadata(paths["source_manifest"]),
                "split_manifest": artifact_metadata(paths["split_manifest"]),
                "plan_report": artifact_metadata(paths["plan_report"]),
                "validation_report": artifact_metadata(paths["validation_report"]),
            }
        )

    warnings_for_report: list[str] = []
    if not near_summary["candidate_search_complete"]:
        warnings_for_report.append(
            "The upstream pHash candidate search was incomplete, so component coverage is incomplete."
        )
    if plan_enrichment_status != "validated":
        warnings_for_report.append(
            "Validated proposed split data was unavailable; priority falls back to original source provenance."
        )
    if image_verification["status"] != "completed":
        warnings_for_report.append(
            "MRI gallery images were not fully verified in this run."
        )
    elif image_verification["unavailable_or_mismatched_paths"]:
        warnings_for_report.append(
            "Some MRI gallery images are unavailable or have metadata mismatches."
        )

    report: JsonDict = {
        "schema_version": "1.0",
        "analysis_status": (
            "complete_with_warnings" if warnings_for_report else "complete_pending_human_review"
        ),
        "generated_at_utc": utc_now(),
        "inputs": {
            "quality_report": project_relative(paths["quality"]),
            "exact_duplicates_csv": project_relative(paths["exact"]),
            "near_duplicates_csv": project_relative(paths["near"]),
            "leakage_report": project_relative(paths["leakage"]),
            "source_manifest": project_relative(paths["source_manifest"]),
            "split_manifest": project_relative(paths["split_manifest"]),
            "plan_report": project_relative(paths["plan_report"]),
            "validation_report": project_relative(paths["validation_report"]),
            "cross_class_review": project_relative(paths["cross_class_review"]),
            "cross_provenance_review": project_relative(paths["cross_provenance_review"]),
            "planned_cross_split_review": project_relative(paths["planned_cross_split_review"]),
            "data_root": project_relative(paths["data_root"]),
        },
        "input_artifact_metadata": metadata,
        "execution_scope": {
            "sagemaker_only": True,
            "expected_project_root": str(EXPECTED_SAGEMAKER_PROJECT_ROOT),
            "input_artifacts_read_only": True,
            "source_mri_images_modified_or_deleted": False,
            "labels_modified": False,
            "existing_exact_groups_modified": False,
            "split_plan_modified": False,
            "existing_near_duplicate_review_outputs_overwritten": False,
            "automatic_duplicate_decision": False,
        },
        "plan_enrichment_status": plan_enrichment_status,
        "plan_review_queue_counts": plan_review_queue_counts,
        "graph_analysis": metrics,
        "validation": validation,
        "html_relative_path_validation": relative_path_validation,
        "image_verification": image_verification,
        "priority_rule": {
            "version": PRIORITY_RULE_VERSION,
            "tiers": [
                "1: component has cross-class and cross-split members",
                "2: component has cross-split members",
                "3: component has cross-class members",
                "4: remaining high-similarity component, ordered by minimum pHash distance",
            ],
            "cross_split_basis": (
                "validated proposed split when available; otherwise original Training/Testing provenance"
            ),
            "direct_edge_distinction": (
                "Component-level class/split variation and direct conflicting Near Duplicate "
                "edges are reported separately."
            ),
        },
        "top_review_components": [
            {
                key: component[key]
                for key in (
                    "component_id",
                    "node_count",
                    "canonical_group_count",
                    "review_priority",
                    "review_priority_label",
                    "cross_class",
                    "cross_class_near_edge_count",
                    "cross_split",
                    "cross_split_near_edge_count",
                    "minimum_hamming_distance",
                    "maximum_hamming_distance",
                    "member_image_paths",
                )
            }
            for component in components[:25]
        ],
        "components": component_report_records(components),
        "warnings": warnings_for_report,
        "safety": {
            "source_images_modified_or_deleted": False,
            "exact_groups_changed": False,
            "proposed_splits_changed": False,
            "class_labels_changed": False,
            "near_duplicate_review_results_overwritten": False,
            "all_analysis_operations_read_only": True,
        },
        "limitations": [
            "A connected component is a review candidate group, not proof that all members are the same original image or patient study.",
            "pHash similarity is not assumed to be transitive. Connectivity only records a chain of candidate relations.",
            "Exact duplicate relationships are added as logical links but existing exact groups are not merged, split, or otherwise changed.",
            "Canonical-group metrics prevent noncanonical exact copies from inflating component-level counts; raw node counts remain available for auditability.",
            "No patient, study, acquisition, accession, or series identifier is available, so patient-level independence cannot be assessed.",
            "The HTML requires a SageMaker/Jupyter served-file URL. An editor preview or arbitrary local file URL may not resolve relative MRI paths correctly.",
        ],
        "outputs": {},
        "completed_at_utc": utc_now(),
    }
    return report, components, html_records, metrics


def write_csv_new(path: Path, fieldnames: list[str], rows: Iterable[JsonDict], overwrite: bool) -> None:
    """Atomically write a new CSV without replacing an existing review output by default."""
    if path.exists() and not overwrite:
        raise ComponentInputError(f"Refusing to overwrite existing component output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_text_new(path: Path, text: str, overwrite: bool) -> None:
    """Atomically write HTML only after all input analysis has succeeded."""
    if path.exists() and not overwrite:
        raise ComponentInputError(f"Refusing to overwrite existing component output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json_new(path: Path, payload: JsonDict, overwrite: bool) -> None:
    """Atomically write the component report without touching upstream evidence."""
    if path.exists() and not overwrite:
        raise ComponentInputError(f"Refusing to overwrite existing component output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temporary.replace(path)


def write_outputs(
    report: JsonDict,
    components: list[JsonDict],
    html_records: list[JsonDict],
    metrics: JsonDict,
    *,
    data_root: Path,
    embedding_options: asset_embedding.EmbeddingOptions,
    page_size: int,
    max_network_components: int,
    overwrite: bool,
) -> None:
    """Persist component artifacts after embedding bounded trusted local assets in HTML."""
    figures = create_figures(components, max_network_components)
    embedded_assets = prepare_component_embedded_assets(
        html_records,
        data_root,
        embedding_options,
    )
    html_page = render_html(
        html_records,
        metrics,
        page_size=page_size,
        embedded_assets=embedded_assets,
    )
    previous_html_size = COMPONENT_HTML_PATH.stat().st_size if COMPONENT_HTML_PATH.exists() else 0
    write_csv_new(
        COMPONENTS_CSV_PATH,
        component_csv_fieldnames(),
        component_csv_rows(components),
        overwrite,
    )
    write_text_new(COMPONENT_HTML_PATH, html_page, overwrite)
    report["html_asset_embedding"] = {
        **embedded_assets["metrics"],
        "html_size_before_bytes": previous_html_size,
        "html_size_after_bytes": COMPONENT_HTML_PATH.stat().st_size,
        "html_size_delta_bytes": COMPONENT_HTML_PATH.stat().st_size - previous_html_size,
    }
    report["outputs"] = {
        "components_csv": project_relative(COMPONENTS_CSV_PATH),
        "component_report_json": project_relative(COMPONENT_REPORT_PATH),
        "component_gallery_html": project_relative(COMPONENT_HTML_PATH),
        "figures": figures,
    }
    write_json_new(COMPONENT_REPORT_PATH, report, overwrite)


def print_summary(report: JsonDict) -> None:
    """Print a concise evidence and review summary after a successful run."""
    metrics = report["graph_analysis"]
    print("NeuroScope AI Near Duplicate Component Analysis")
    print(f"Components: {metrics['component_count']}")
    print(
        "Raw graph nodes / canonical groups: "
        f"{metrics['raw_graph_node_count']} / {metrics['canonical_group_count']}"
    )
    print(
        "Near candidate rows / normalized raw edges: "
        f"{metrics['raw_near_candidate_count']} / {metrics['normalized_raw_near_edge_count']}"
    )
    print(f"Candidate search complete: {metrics['candidate_search_complete']}")
    print(f"Plan enrichment: {report['plan_enrichment_status']}")
    print(f"Components CSV: {COMPONENTS_CSV_PATH}")
    print(f"Component report: {COMPONENT_REPORT_PATH}")
    print(f"Component gallery: {COMPONENT_HTML_PATH}")
    embedding = report.get("html_asset_embedding")
    if isinstance(embedding, dict):
        print(
            "Embedded figures / MRI thumbnails: "
            f"{embedding['figure_embedded_count']} / {embedding['thumbnail_embedded_count']}"
        )
        print(
            "HTML size before / after: "
            f"{embedding['html_size_before_bytes']} / {embedding['html_size_after_bytes']} bytes"
        )


def main(argv: list[str] | None = None) -> int:
    """Run analysis or explicitly refresh only an existing component HTML gallery."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        ensure_sagemaker_runtime()
        if args.refresh_html_only:
            html_path = resolve_project_path(COMPONENT_HTML_PATH, must_exist=True)
            data_root = resolve_project_path(args.data_root, must_exist=True, directory=True)
            decision_ledger_path = resolve_project_path(args.decision_ledger, must_exist=False)
            if decision_ledger_path.exists() and not decision_ledger_path.is_file():
                raise ComponentInputError(
                    f"Decision ledger is not a regular file: {decision_ledger_path}"
                )
            summary = refresh_component_html(
                html_path,
                data_root,
                embedding_options_from_args(args),
                decision_ledger_path=(
                    decision_ledger_path if decision_ledger_path.is_file() else None
                ),
            )
            print(f"Near Duplicate component HTML gallery refreshed: {html_path}")
            print(
                "Embedded figures / MRI thumbnails: "
                f"{summary['figure_embedded_count']} / {summary['thumbnail_embedded_count']}"
            )
            print(
                "Embedded binary bytes / cap: "
                f"{summary['total_binary_bytes']} / {summary['max_total_bytes']}"
            )
            print(
                "Unavailable figures / MRI thumbnails: "
                f"{summary['figure_unavailable_count']} / {summary['thumbnail_unavailable_count']}"
            )
            print(
                "HTML size before / after: "
                f"{summary['html_size_before_bytes']} / {summary['html_size_after_bytes']} bytes"
            )
            return 0
        paths = validate_arguments(args)
        report, components, html_records, metrics = build_component_review(args, paths)
        write_outputs(
            report,
            components,
            html_records,
            metrics,
            data_root=paths["data_root"],
            embedding_options=embedding_options_from_args(args),
            page_size=args.page_size,
            max_network_components=args.max_network_components,
            overwrite=args.overwrite_output,
        )
    except (
        ComponentInputError,
        near_review.ReviewInputError,
        RuntimeError,
        OSError,
        json.JSONDecodeError,
        csv.Error,
        ValueError,
    ) as exception:
        LOGGER.error("Near Duplicate component analysis was not generated: %s", exception)
        return 2
    print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
