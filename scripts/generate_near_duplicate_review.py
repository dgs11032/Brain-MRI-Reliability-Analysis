#!/usr/bin/env python3
"""Generate a read-only Near Duplicate review queue, HTML gallery, and charts.

The script runs only in the SageMaker clone at
/home/sagemaker-user/NeuroScope-AI. It validates existing analysis artifacts and,
when present, validates the group split plan before showing proposed split values.
It never changes source images, labels, exact duplicate groups, or split plans.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import logging
import os
import stat
import tempfile
from html.parser import HTMLParser
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping
from urllib.parse import quote

import dashboard_asset_embedding as asset_embedding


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
REVIEW_QUEUE_PATH = REPORTS_DIR / "near_duplicate_review_queue.csv"
REVIEW_REPORT_PATH = REPORTS_DIR / "near_duplicate_review_report.json"
REVIEW_HTML_PATH = REPORTS_DIR / "near_duplicate_review.html"
REVIEW_FIGURE_PATHS = {
    "hamming_distance": FIGURES_DIR / "near_duplicate_review_hamming_distance.png",
    "cross_split_distribution": FIGURES_DIR
    / "near_duplicate_review_cross_split_distribution.png",
    "cross_class_matrix": FIGURES_DIR / "near_duplicate_review_cross_class_matrix.png",
    "priority_distribution": FIGURES_DIR
    / "near_duplicate_review_priority_distribution.png",
    "class_candidate_counts": FIGURES_DIR / "near_duplicate_review_class_counts.png",
}
REVIEW_FIGURE_REFERENCES = {
    name: f"figures/{path.name}" for name, path in REVIEW_FIGURE_PATHS.items()
}
SAGEMAKER_ENVIRONMENT_MARKERS = (
    "SAGEMAKER_APP_TYPE",
    "SAGEMAKER_INTERNAL_IMAGE_URI",
    "SAGEMAKER_SPACE_NAME",
    "SAGEMAKER_DOMAIN_ID",
    "SAGEMAKER_REGION",
    "SM_CURRENT_HOST",
)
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
REQUIRED_EXACT_COLUMNS = {
    "group_id",
    "pixel_sha256",
    "group_size",
    "path",
    "split",
    "class_name",
    "cross_class",
    "train_test_leakage",
}
REQUIRED_SOURCE_COLUMNS = {
    "source_path",
    "class_name",
    "source_split_provenance",
    "pixel_sha256",
    "group_id",
    "group_size",
    "is_canonical",
    "proposed_split",
}
REQUIRED_SPLIT_COLUMNS = {
    "canonical_source_path",
    "class_name",
    "pixel_sha256",
    "group_id",
    "proposed_split",
    "manifest_status",
}
REQUIRED_PLAN_REVIEW_COLUMNS = {
    "candidate_id",
    "path_a",
    "class_a",
    "source_split_a",
    "group_id_a",
    "proposed_split_a",
    "path_b",
    "class_b",
    "source_split_b",
    "group_id_b",
    "proposed_split_b",
    "hamming_distance",
    "similarity",
    "cross_class",
    "source_provenance_cross_split",
    "planned_cross_split",
    "automatic_action",
    "review_status",
}
ALLOWED_SPLITS = {"Train", "Validation", "Test"}
ALLOWED_REVIEWER_DECISIONS = (
    "same_image_variant",
    "likely_related",
    "distinct_images",
    "uncertain",
)
PRIORITY_RULE_VERSION = "near-review-priority-v1"
DEFAULT_PAGE_SIZE = 30
DEFAULT_MAX_GALLERY_PAIRS = 80
DEFAULT_MAX_IMAGE_PIXELS = 50_000_000
LOGGER = logging.getLogger("neuroscope.near_duplicate_review")

JsonDict = dict[str, Any]


class ReviewInputError(ValueError):
    """Raised when source artifacts or plan enrichment evidence are invalid."""


class EmbeddedDashboardPayloadParser(HTMLParser):
    """Extract one inert application/json script payload without executing HTML."""

    def __init__(self, element_id: str) -> None:
        super().__init__(convert_charrefs=False)
        self.element_id = element_id
        self._capturing = False
        self._completed = False
        self._fragments: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() != "script":
            return
        if dict(attrs).get("id") != self.element_id:
            return
        if self._capturing or self._completed:
            raise ReviewInputError(f"HTML contains multiple #{self.element_id} JSON payloads.")
        self._capturing = True

    def handle_data(self, data: str) -> None:
        if self._capturing:
            self._fragments.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() == "script" and self._capturing:
            self._capturing = False
            self._completed = True

    def payload_text(self) -> str:
        """Return the captured script data after requiring a complete single element."""
        if self._capturing or not self._completed:
            raise ReviewInputError(f"HTML is missing a complete #{self.element_id} JSON payload.")
        return "".join(self._fragments)


def read_embedded_dashboard_payload(path: Path, element_id: str) -> JsonDict:
    """Read an existing dashboard's JSON data without executing its HTML or scripts."""
    parser = EmbeddedDashboardPayloadParser(element_id)
    parser.feed(path.read_text(encoding="utf-8"))
    parser.close()
    try:
        payload = json.loads(parser.payload_text())
    except json.JSONDecodeError as exception:
        raise ReviewInputError(
            f"Existing dashboard #{element_id} payload is not valid JSON: {path}"
        ) from exception
    if not isinstance(payload, dict):
        raise ReviewInputError(f"Existing dashboard #{element_id} payload must be a JSON object.")
    return payload


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse options without opening reports, images, or network resources."""
    parser = argparse.ArgumentParser(
        description=(
            "Create a SageMaker-only, read-only Near Duplicate review queue and HTML gallery."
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
        "--review-queue",
        type=Path,
        default=REVIEW_QUEUE_PATH,
        help=(
            "Existing Near Duplicate review queue to read only when refreshing HTML. "
            "Its decision fields are merged into the dashboard without changing the queue."
        ),
    )
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--max-gallery-pairs", type=int, default=DEFAULT_MAX_GALLERY_PAIRS)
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
        "--allow-missing-plan",
        action="store_true",
        help=(
            "Create a provenance-only review queue if the complete, validated plan artifact set "
            "is unavailable. Proposed split values remain unavailable rather than inferred."
        ),
    )
    parser.add_argument(
        "--skip-image-verification",
        action="store_true",
        help="Do not open source images to validate their CSV dimensions and modes.",
    )
    parser.add_argument(
        "--refresh-html-only",
        action="store_true",
        help=(
            "Regenerate only the existing HTML gallery from its embedded JSON payload. "
            "CSV queues, JSON reports, figures, and source images are not changed."
        ),
    )
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="Allow replacement of prior Near Duplicate review outputs only.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Use terminal logs only; no source data log file is created."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def utc_now() -> str:
    """Return a JSON-safe UTC timestamp."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def is_within(root: Path, candidate: Path) -> bool:
    """Check containment after resolving existing path components."""
    root = root.resolve()
    candidate = candidate.resolve()
    return candidate == root or root in candidate.parents


def project_relative(path: Path) -> str:
    """Use project-relative paths in reports and HTML metadata."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def ensure_sagemaker_runtime() -> None:
    """Refuse to inspect MRI images outside the intended SageMaker clone."""
    if PROJECT_ROOT.resolve() != EXPECTED_SAGEMAKER_PROJECT_ROOT.resolve():
        raise RuntimeError(
            "This review system may only run from "
            f"{EXPECTED_SAGEMAKER_PROJECT_ROOT}; detected {PROJECT_ROOT.resolve()}."
        )
    has_marker = any(os.environ.get(name) for name in SAGEMAKER_ENVIRONMENT_MARKERS)
    if not has_marker and not Path("/opt/ml").exists():
        raise RuntimeError("SageMaker runtime markers were not found.")


def resolve_project_path(path: Path, *, must_exist: bool, directory: bool = False) -> Path:
    """Resolve an input/output under the project and reject path traversal."""
    candidate = path.expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if not is_within(PROJECT_ROOT, resolved):
        raise ReviewInputError(f"Path is outside the project: {path}")
    if must_exist:
        valid = resolved.is_dir() if directory else resolved.is_file()
        if not valid:
            noun = "directory" if directory else "file"
            raise ReviewInputError(f"Required {noun} does not exist: {resolved}")
    return resolved


def output_paths() -> tuple[Path, ...]:
    """Return every new output generated by this review system."""
    return (
        REVIEW_QUEUE_PATH,
        REVIEW_REPORT_PATH,
        REVIEW_HTML_PATH,
        *REVIEW_FIGURE_PATHS.values(),
    )


def validate_arguments(args: argparse.Namespace) -> JsonDict:
    """Validate safe paths and refuse accidental overwrite of review outputs."""
    if args.page_size < 1 or args.max_gallery_pairs < 1 or args.max_image_pixels < 1:
        raise ReviewInputError("Page size, gallery limit, and image pixel limit must be positive.")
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
    outputs = [resolve_project_path(path, must_exist=False) for path in output_paths()]
    if any(not is_within(REPORTS_DIR, path) for path in outputs):
        raise ReviewInputError("Review outputs must remain below reports/.")
    if args.overwrite_output and REVIEW_QUEUE_PATH.exists():
        has_reviewer_work = review_queue_has_human_decisions(REVIEW_QUEUE_PATH)
        detail = (
            " The queue contains reviewer-managed work."
            if has_reviewer_work
            else " The queue has no recorded reviewer work, but it is still preserved."
        )
        raise ReviewInputError(
            "Refusing to overwrite an existing Near Duplicate review queue." + detail
            + " Use the Data Integrity Review ledger and HTML refresh workflow instead."
        )
    if not args.overwrite_output:
        existing = [path for path in outputs if path.exists()]
        if existing:
            names = ", ".join(project_relative(path) for path in existing)
            raise ReviewInputError(
                "Review outputs already exist. Review them first or use --overwrite-output: " + names
            )
    return {**paths, "outputs": outputs}


def sha256_file(path: Path) -> str:
    """Hash report inputs incrementally for provenance consistency checks."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_bool(value: str, field: str, row_number: int) -> bool:
    """Parse explicit CSV booleans and reject ambiguous values."""
    normalized = (value or "").strip().casefold()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ReviewInputError(f"Row {row_number}: {field} must be true or false.")


def parse_int(value: str, field: str, row_number: int, lower: int, upper: int) -> int:
    """Parse an integer in an inclusive bounded range."""
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exception:
        raise ReviewInputError(f"Row {row_number}: {field} must be an integer.") from exception
    if not lower <= parsed <= upper:
        raise ReviewInputError(f"Row {row_number}: {field} must be between {lower} and {upper}.")
    return parsed


def parse_similarity(value: str, row_number: int, hamming_distance: int) -> float:
    """Validate the similarity formula emitted by the pHash quality audit."""
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exception:
        raise ReviewInputError(f"Row {row_number}: similarity must be numeric.") from exception
    expected = 1 - hamming_distance / 64
    if not 0.0 <= parsed <= 1.0 or abs(parsed - expected) > 0.00001:
        raise ReviewInputError(f"Row {row_number}: similarity does not match hamming_distance.")
    return parsed


def safe_relative_path(value: str, field: str, row_number: int) -> str:
    """Reject an artifact path that could escape data/raw/classification."""
    path = PurePosixPath((value or "").strip())
    if not path.parts or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ReviewInputError(f"Row {row_number}: {field} is not a safe relative image path.")
    return path.as_posix()


def require_mapping(value: Any, field: str) -> JsonDict:
    """Validate an expected JSON mapping."""
    if not isinstance(value, dict):
        raise ReviewInputError(f"{field} must be a JSON object.")
    return value


def require_nonnegative_int(value: Any, field: str) -> int:
    """Validate an integer count in a JSON report."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ReviewInputError(f"{field} must be a non-negative integer.")
    return value


def read_json_object(path: Path, label: str) -> JsonDict:
    """Read a JSON object without altering its source report."""
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict):
        raise ReviewInputError(f"{label} must be a JSON object.")
    return payload


def read_csv_rows(path: Path, required: set[str], label: str) -> list[dict[str, str]]:
    """Read a CSV after requiring the actual schema fields used by this tool."""
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ReviewInputError(f"{label} is missing required columns: {', '.join(missing)}")
        return list(reader)


def review_queue_has_human_decisions(path: Path) -> bool:
    """Fail closed when an existing pair queue contains reviewer-managed work.

    A final decision is not the only reviewer artifact worth preserving. Notes,
    reviewer identity, timestamps, and a non-pending status may record work that has
    not reached a final decision, so regeneration must refuse to replace the queue
    when any of those fields is populated.
    """
    if not path.exists():
        return False
    if path.is_symlink() or not path.is_file():
        raise ReviewInputError(f"Review queue is not a regular file: {path}")
    reviewer_fields = {
        "pair_id",
        "review_status",
        "reviewer_decision",
        "reviewer_notes",
        "reviewer_id",
        "reviewed_at_utc",
    }
    rows = read_csv_rows(path, reviewer_fields, "near_duplicate_review_queue.csv")
    for row_number, row in enumerate(rows, start=2):
        pair_id = (row.get("pair_id") or "").strip()
        if not pair_id:
            raise ReviewInputError(f"Review queue row {row_number} is missing pair_id.")
        decision = validate_reviewer_decision(
            row.get("reviewer_decision"), allow_blank=True
        )
        if decision:
            return True
        if any(
            (row.get(field) or "").strip()
            for field in ("reviewer_notes", "reviewer_id", "reviewed_at_utc")
        ):
            return True
        status = (row.get("review_status") or "").strip()
        if status and status != "pending":
            return True
    return False


def validate_base_provenance(
    quality: JsonDict,
    leakage: JsonDict,
    quality_path: Path,
    exact_path: Path,
    near_path: Path,
) -> JsonDict:
    """Verify the current base artifacts match leakage-report SHA-256 provenance."""
    if quality.get("schema_version") != "1.0" or leakage.get("schema_version") != "1.0":
        raise ReviewInputError("Quality and leakage reports must use schema_version 1.0.")
    validation = require_mapping(leakage.get("validation"), "leakage.validation")
    if validation.get("status") != "passed":
        raise ReviewInputError("leakage_analysis_report.json validation.status must be passed.")
    metadata = require_mapping(leakage.get("input_artifact_metadata"), "input_artifact_metadata")
    expected_paths = {
        "quality_report": quality_path,
        "exact_duplicates_csv": exact_path,
        "near_duplicates_csv": near_path,
    }
    for key, path in expected_paths.items():
        entry = require_mapping(metadata.get(key), f"input_artifact_metadata.{key}")
        if entry.get("size_bytes") != path.stat().st_size or entry.get("sha256") != sha256_file(path):
            raise ReviewInputError(f"{key} differs from the artifact recorded in leakage_analysis_report.json.")
    near_summary = require_mapping(quality.get("near_duplicates"), "quality.near_duplicates")
    if not isinstance(near_summary.get("candidate_search_complete"), bool):
        raise ReviewInputError("quality.near_duplicates.candidate_search_complete must be boolean.")
    return near_summary


def parse_near_candidates(rows: Iterable[dict[str, str]]) -> list[JsonDict]:
    """Parse and validate each actual Near Duplicate candidate exactly once."""
    candidates: list[JsonDict] = []
    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    for row_number, row in enumerate(rows, start=2):
        pair_id = (row.get("candidate_id") or "").strip()
        if not pair_id or pair_id in seen_ids:
            raise ReviewInputError(f"Row {row_number}: candidate_id is missing or duplicated.")
        seen_ids.add(pair_id)
        path_a = safe_relative_path(row.get("path_a") or "", "path_a", row_number)
        path_b = safe_relative_path(row.get("path_b") or "", "path_b", row_number)
        if path_a == path_b:
            raise ReviewInputError(f"Row {row_number}: Near Duplicate endpoints must differ.")
        pair_key = tuple(sorted((path_a, path_b)))
        if pair_key in seen_pairs:
            raise ReviewInputError(f"Row {row_number}: duplicate unordered Near Duplicate pair.")
        seen_pairs.add(pair_key)
        hamming = parse_int(row.get("hamming_distance") or "", "hamming_distance", row_number, 0, 64)
        similarity = parse_similarity(row.get("similarity") or "", row_number, hamming)
        class_a = (row.get("class_a") or "").strip()
        class_b = (row.get("class_b") or "").strip()
        provenance_a = (row.get("split_a") or "").strip()
        provenance_b = (row.get("split_b") or "").strip()
        if not all((class_a, class_b, provenance_a, provenance_b)):
            raise ReviewInputError(f"Row {row_number}: class and provenance fields must be populated.")
        cross_class = parse_bool(row.get("cross_class") or "", "cross_class", row_number)
        provenance_cross_split = parse_bool(
            row.get("train_test_candidate") or "", "train_test_candidate", row_number
        )
        if cross_class != (class_a != class_b):
            raise ReviewInputError(f"Row {row_number}: cross_class does not match endpoint labels.")
        if provenance_cross_split != ({provenance_a, provenance_b} == {"Training", "Testing"}):
            raise ReviewInputError(f"Row {row_number}: train_test_candidate does not match provenance.")
        sha_a = (row.get("pixel_sha256_a") or "").strip().lower()
        sha_b = (row.get("pixel_sha256_b") or "").strip().lower()
        for field, digest in (("pixel_sha256_a", sha_a), ("pixel_sha256_b", sha_b)):
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ReviewInputError(f"Row {row_number}: {field} is not a SHA-256 digest.")
        if sha_a == sha_b:
            raise ReviewInputError(f"Row {row_number}: exact pair appears in Near Duplicate CSV.")
        phash_a = (row.get("phash_a") or "").strip().lower()
        phash_b = (row.get("phash_b") or "").strip().lower()
        try:
            int(phash_a, 16)
            int(phash_b, 16)
        except ValueError as exception:
            raise ReviewInputError(f"Row {row_number}: pHash values must be hexadecimal.") from exception
        candidates.append(
            {
                "pair_id": pair_id,
                "image_a_path": path_a,
                "image_b_path": path_b,
                "class_a": class_a,
                "class_b": class_b,
                "source_provenance_a": provenance_a,
                "source_provenance_b": provenance_b,
                "width_a": parse_int(row.get("width_a") or "", "width_a", row_number, 1, 100000),
                "height_a": parse_int(row.get("height_a") or "", "height_a", row_number, 1, 100000),
                "mode_a": (row.get("mode_a") or "").strip(),
                "pixel_sha256_a": sha_a,
                "phash_a": phash_a,
                "width_b": parse_int(row.get("width_b") or "", "width_b", row_number, 1, 100000),
                "height_b": parse_int(row.get("height_b") or "", "height_b", row_number, 1, 100000),
                "mode_b": (row.get("mode_b") or "").strip(),
                "pixel_sha256_b": sha_b,
                "phash_b": phash_b,
                "hamming_distance": hamming,
                "similarity": similarity,
                "cross_class": cross_class,
                "source_provenance_cross_split": provenance_cross_split,
                "source_review_status": (row.get("review_status") or "").strip(),
            }
        )
    return candidates


def exact_group_index(rows: Iterable[dict[str, str]]) -> dict[tuple[str, str], JsonDict]:
    """Index only verified exact-group members by both path and decoded-pixel SHA."""
    index: dict[tuple[str, str], JsonDict] = {}
    for row_number, row in enumerate(rows, start=2):
        path = safe_relative_path(row.get("path") or "", "path", row_number)
        digest = (row.get("pixel_sha256") or "").strip().lower()
        group_id = (row.get("group_id") or "").strip()
        class_name = (row.get("class_name") or "").strip()
        if not group_id or not class_name or len(digest) != 64:
            raise ReviewInputError(f"Row {row_number}: invalid exact-group metadata.")
        key = (path, digest)
        if key in index:
            raise ReviewInputError(f"Row {row_number}: duplicate exact member path/SHA entry.")
        index[key] = {
            "group_id": group_id,
            "group_size": parse_int(row.get("group_size") or "", "group_size", row_number, 2, 100000),
            "class_name": class_name,
        }
    return index


def artifact_metadata(path: Path) -> JsonDict:
    """Record input digest metadata for reproducible review reports."""
    return {
        "path": project_relative(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def plan_artifacts_present(paths: JsonDict) -> bool:
    """Return true only if the plan, validation, and both manifests all exist."""
    keys = (
        "source_manifest",
        "split_manifest",
        "plan_report",
        "validation_report",
        "cross_class_review",
        "cross_provenance_review",
        "planned_cross_split_review",
    )
    return all(paths[key].is_file() for key in keys)


def read_plan_review_index(path: Path, label: str) -> dict[str, dict[str, str]]:
    """Read one planner-generated review queue and require unique candidate IDs."""
    rows = read_csv_rows(path, REQUIRED_PLAN_REVIEW_COLUMNS, label)
    indexed: dict[str, dict[str, str]] = {}
    for row_number, row in enumerate(rows, start=2):
        candidate_id = (row.get("candidate_id") or "").strip()
        if not candidate_id or candidate_id in indexed:
            raise ReviewInputError(f"{label} row {row_number} has an invalid or duplicate candidate_id.")
        if (row.get("automatic_action") or "").strip() != "none":
            raise ReviewInputError(f"{label} row {row_number} has an unexpected automatic action.")
        if (row.get("review_status") or "").strip() != "manual_review_required":
            raise ReviewInputError(f"{label} row {row_number} has an unexpected review status.")
        indexed[candidate_id] = row
    return indexed


def validate_plan_enrichment(paths: JsonDict) -> JsonDict:
    """Load an all-or-nothing validated plan map for trustworthy proposed splits."""
    required = (
        "source_manifest",
        "split_manifest",
        "plan_report",
        "validation_report",
        "cross_class_review",
        "cross_provenance_review",
        "planned_cross_split_review",
    )
    missing = [key for key in required if not paths[key].is_file()]
    if missing:
        raise ReviewInputError("Missing plan artifacts: " + ", ".join(missing))
    plan = read_json_object(paths["plan_report"], "group_split_plan_report.json")
    validation = read_json_object(paths["validation_report"], "group_split_validation_report.json")
    if plan.get("schema_version") != "1.0" or plan.get("plan_status") != "proposed_requires_validation":
        raise ReviewInputError("Split plan report is not a supported proposed plan.")
    if validation.get("schema_version") != "1.0" or validation.get("validation_status") != "passed":
        raise ReviewInputError("Group split validation report does not have passed status.")

    plan_hashes = require_mapping(plan.get("input_artifact_sha256"), "plan.input_artifact_sha256")
    for key, path_key in (("quality_report", "quality"), ("exact_duplicates_csv", "exact"), ("near_duplicates_csv", "near"), ("leakage_report", "leakage")):
        if plan_hashes.get(key) != sha256_file(paths[path_key]):
            raise ReviewInputError(f"Split plan was created from a different {key} artifact.")
    validation_hashes = require_mapping(validation.get("input_sha256"), "validation.input_sha256")
    expected_validation_inputs = {
        "source_manifest": paths["source_manifest"],
        "split_manifest": paths["split_manifest"],
        "plan_report": paths["plan_report"],
    }
    for key, path in expected_validation_inputs.items():
        if validation_hashes.get(key) != sha256_file(path):
            raise ReviewInputError(f"Validation report does not match current {key}.")

    source_rows = read_csv_rows(paths["source_manifest"], REQUIRED_SOURCE_COLUMNS, "source manifest")
    split_rows = read_csv_rows(paths["split_manifest"], REQUIRED_SPLIT_COLUMNS, "split manifest")
    source_by_path: dict[str, JsonDict] = {}
    for row_number, row in enumerate(source_rows, start=2):
        path = safe_relative_path(row.get("source_path") or "", "source_path", row_number)
        if path in source_by_path:
            raise ReviewInputError(f"Source manifest duplicate path: {path}")
        digest = (row.get("pixel_sha256") or "").strip().lower()
        class_name = (row.get("class_name") or "").strip()
        provenance = (row.get("source_split_provenance") or "").strip()
        group_id = (row.get("group_id") or "").strip()
        proposed_split = (row.get("proposed_split") or "").strip()
        if (
            len(digest) != 64
            or not class_name
            or provenance not in {"Training", "Testing"}
            or not group_id
            or proposed_split not in ALLOWED_SPLITS
        ):
            raise ReviewInputError(f"Source manifest row {row_number} has invalid enrichment fields.")
        source_by_path[path] = {
            "pixel_sha256": digest,
            "class_name": class_name,
            "source_provenance": provenance,
            "group_id": group_id,
            "proposed_split": proposed_split,
        }

    split_by_group: dict[str, JsonDict] = {}
    for row_number, row in enumerate(split_rows, start=2):
        group_id = (row.get("group_id") or "").strip()
        if not group_id or group_id in split_by_group:
            raise ReviewInputError(f"Split manifest row {row_number} has invalid or duplicate group_id.")
        proposed_split = (row.get("proposed_split") or "").strip()
        if proposed_split not in ALLOWED_SPLITS or (row.get("manifest_status") or "").strip() != "proposed_requires_validation":
            raise ReviewInputError(f"Split manifest row {row_number} has invalid status or split.")
        split_by_group[group_id] = {
            "proposed_split": proposed_split,
            "canonical_source_path": (row.get("canonical_source_path") or "").strip(),
            "class_name": (row.get("class_name") or "").strip(),
            "pixel_sha256": (row.get("pixel_sha256") or "").strip().lower(),
        }

    for source in source_by_path.values():
        split_row = split_by_group.get(source["group_id"])
        if (
            split_row is None
            or split_row["proposed_split"] != source["proposed_split"]
            or split_row["class_name"] != source["class_name"]
            or split_row["pixel_sha256"] != source["pixel_sha256"]
        ):
            raise ReviewInputError("Source and split manifests disagree on a group proposed split.")
    review_indices = {
        "cross_class": read_plan_review_index(paths["cross_class_review"], "cross-class review"),
        "source_provenance_cross_split": read_plan_review_index(
            paths["cross_provenance_review"], "source-provenance cross-split review"
        ),
        "planned_cross_split": read_plan_review_index(
            paths["planned_cross_split_review"], "planned cross-split review"
        ),
    }
    return {"source_by_path": source_by_path, "review_indices": review_indices}


def enrich_candidates(
    candidates: Iterable[JsonDict],
    exact_index: dict[tuple[str, str], JsonDict],
    plan_by_path: dict[str, JsonDict] | None,
) -> list[JsonDict]:
    """Attach exact-group evidence and, only if validated, proposed split evidence."""
    enriched: list[JsonDict] = []
    for candidate in candidates:
        record = dict(candidate)
        for side in ("a", "b"):
            path = record[f"image_{side}_path"]
            digest = record[f"pixel_sha256_{side}"]
            exact = exact_index.get((path, digest))
            if exact is not None and exact["class_name"] != record[f"class_{side}"]:
                raise ReviewInputError(
                    f"Near candidate {record['pair_id']} conflicts with exact-group class metadata."
                )
            record[f"exact_group_id_{side}"] = exact["group_id"] if exact else ""
            record[f"exact_group_size_{side}"] = exact["group_size"] if exact else ""
            if plan_by_path is None:
                record[f"proposed_split_{side}"] = ""
            else:
                source = plan_by_path.get(path)
                if source is None:
                    raise ReviewInputError(
                        f"Near candidate {record['pair_id']} is absent from the validated source manifest."
                    )
                if (
                    source["pixel_sha256"] != digest
                    or source["class_name"] != record[f"class_{side}"]
                    or source["source_provenance"] != record[f"source_provenance_{side}"]
                ):
                    raise ReviewInputError(
                        f"Near candidate {record['pair_id']} does not match validated source-manifest metadata."
                    )
                record[f"exact_group_id_{side}"] = source["group_id"]
                record[f"proposed_split_{side}"] = source["proposed_split"]
        if plan_by_path is None:
            record["plan_enrichment_status"] = "unavailable"
            record["planned_cross_split"] = None
        else:
            record["plan_enrichment_status"] = "validated"
            record["planned_cross_split"] = (
                record["proposed_split_a"] != record["proposed_split_b"]
            )
        cross_split = bool(record["source_provenance_cross_split"]) or bool(
            record["planned_cross_split"]
        )
        priority, priority_label = derive_priority(
            cross_split=cross_split,
            cross_class=bool(record["cross_class"]),
            hamming_distance=record["hamming_distance"],
        )
        record["cross_split_for_review"] = cross_split
        record["review_priority"] = priority
        record["review_priority_label"] = priority_label
        record["priority_rule_version"] = PRIORITY_RULE_VERSION
        record["review_status"] = "pending"
        record["reviewer_decision"] = ""
        record["reviewer_notes"] = ""
        record["reviewer_id"] = ""
        record["reviewed_at_utc"] = ""
        enriched.append(record)
    return sorted_review_candidates(enriched)


def validate_plan_review_queues(
    candidates: Iterable[JsonDict],
    review_indices: dict[str, dict[str, dict[str, str]]],
) -> JsonDict:
    """Verify planner review queues are exact filters of the validated candidate set."""
    candidate_by_id = {candidate["pair_id"]: candidate for candidate in candidates}
    predicates = {
        "cross_class": lambda candidate: bool(candidate["cross_class"]),
        "source_provenance_cross_split": lambda candidate: bool(
            candidate["source_provenance_cross_split"]
        ),
        "planned_cross_split": lambda candidate: candidate["planned_cross_split"] is True,
    }
    for queue_name, predicate in predicates.items():
        expected_ids = {
            candidate_id
            for candidate_id, candidate in candidate_by_id.items()
            if predicate(candidate)
        }
        actual_ids = set(review_indices[queue_name])
        if actual_ids != expected_ids:
            raise ReviewInputError(
                f"Planner {queue_name} review queue does not match the validated candidate filter."
            )
        for candidate_id in expected_ids:
            candidate = candidate_by_id[candidate_id]
            row = review_indices[queue_name][candidate_id]
            for field, expected in (
                ("path_a", candidate["image_a_path"]),
                ("class_a", candidate["class_a"]),
                ("source_split_a", candidate["source_provenance_a"]),
                ("group_id_a", candidate["exact_group_id_a"]),
                ("proposed_split_a", candidate["proposed_split_a"]),
                ("path_b", candidate["image_b_path"]),
                ("class_b", candidate["class_b"]),
                ("source_split_b", candidate["source_provenance_b"]),
                ("group_id_b", candidate["exact_group_id_b"]),
                ("proposed_split_b", candidate["proposed_split_b"]),
            ):
                if (row.get(field) or "").strip() != expected:
                    raise ReviewInputError(
                        f"Planner {queue_name} queue has mismatched {field} for {candidate_id}."
                    )
            row_distance = parse_int(
                row.get("hamming_distance") or "", "hamming_distance", 0, 0, 64
            )
            row_similarity = parse_similarity(
                row.get("similarity") or "", 0, row_distance
            )
            if row_distance != candidate["hamming_distance"] or abs(
                row_similarity - candidate["similarity"]
            ) > 0.00001:
                raise ReviewInputError(
                    f"Planner {queue_name} queue has mismatched pHash evidence for {candidate_id}."
                )
            checks = (
                ("cross_class", candidate["cross_class"]),
                (
                    "source_provenance_cross_split",
                    candidate["source_provenance_cross_split"],
                ),
                ("planned_cross_split", candidate["planned_cross_split"]),
            )
            for field, expected in checks:
                if parse_bool(row.get(field) or "", field, 0) != expected:
                    raise ReviewInputError(
                        f"Planner {queue_name} queue has mismatched {field} for {candidate_id}."
                    )
    return {queue_name: len(index) for queue_name, index in review_indices.items()}


def derive_priority(cross_split: bool, cross_class: bool, hamming_distance: int) -> tuple[int, str]:
    """Apply the transparent priority order required for manual review only."""
    if cross_split and cross_class:
        return 1, "cross_split_and_cross_class"
    if cross_split:
        return 2, "cross_split_candidate"
    if cross_class:
        return 3, "cross_class_candidate"
    if hamming_distance == 0:
        return 4, "phash_distance_zero"
    return 5, "other_candidate"


def sorted_review_candidates(candidates: Iterable[JsonDict]) -> list[JsonDict]:
    """Sort deterministically by review priority, evidence strength, and candidate ID."""
    return sorted(
        candidates,
        key=lambda row: (
            row["review_priority"],
            row["hamming_distance"],
            -row["similarity"],
            row["pair_id"],
        ),
    )


def safe_source_image_path(data_root: Path, relative_path: str) -> Path | None:
    """Resolve an HTML image target without permitting traversal or symlink escape."""
    relative = PurePosixPath(relative_path)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        return None
    candidate = data_root.joinpath(*relative.parts)
    if not is_within(data_root, candidate):
        return None
    try:
        mode = os.lstat(candidate).st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(mode):
        return None
    return candidate


def verify_image_endpoints(
    candidates: Iterable[JsonDict],
    data_root: Path,
    max_pixels: int,
) -> dict[str, JsonDict]:
    """Read each unique source image once to verify gallery path and metadata mapping."""
    from PIL import Image, ImageOps

    expected: dict[str, tuple[int, int, str]] = {}
    for candidate in candidates:
        for side in ("a", "b"):
            path = candidate[f"image_{side}_path"]
            metadata = (
                candidate[f"width_{side}"],
                candidate[f"height_{side}"],
                candidate[f"mode_{side}"],
            )
            previous = expected.setdefault(path, metadata)
            if previous != metadata:
                raise ReviewInputError(f"Near candidate metadata disagrees for source path: {path}")

    Image.MAX_IMAGE_PIXELS = max_pixels
    status: dict[str, JsonDict] = {}
    for relative_path, metadata in expected.items():
        path = safe_source_image_path(data_root, relative_path)
        if path is None:
            status[relative_path] = {"status": "unavailable", "reason": "missing_or_unsafe_path"}
            continue
        try:
            with Image.open(path) as opened:
                if opened.width * opened.height > max_pixels:
                    raise ValueError("image_exceeds_pixel_limit")
                opened.load()
                image = ImageOps.exif_transpose(opened)
                image.load()
                actual = (image.width, image.height, image.mode)
            if actual != metadata:
                status[relative_path] = {
                    "status": "metadata_mismatch",
                    "expected": {"width": metadata[0], "height": metadata[1], "mode": metadata[2]},
                    "actual": {"width": actual[0], "height": actual[1], "mode": actual[2]},
                }
            else:
                status[relative_path] = {"status": "available"}
        except Exception as exception:
            status[relative_path] = {
                "status": "unavailable",
                "reason": exception.__class__.__name__,
            }
    return status


def review_metrics(candidates: Iterable[JsonDict]) -> JsonDict:
    """Compute non-overlapping priority counts plus overlap-aware risk metrics."""
    rows = list(candidates)
    hamming = Counter(row["hamming_distance"] for row in rows)
    priorities = Counter(row["review_priority_label"] for row in rows)
    class_counts = Counter()
    matrix: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        class_counts[row["class_a"]] += 1
        class_counts[row["class_b"]] += 1
        if row["cross_class"]:
            left, right = sorted((row["class_a"], row["class_b"]), key=str.casefold)
            matrix[left][right] += 1
            matrix[right][left] += 1
    return {
        "candidate_count": len(rows),
        "planned_cross_split_candidate_count": sum(row["planned_cross_split"] is True for row in rows),
        "source_provenance_cross_split_candidate_count": sum(
            row["source_provenance_cross_split"] for row in rows
        ),
        "cross_split_for_review_candidate_count": sum(row["cross_split_for_review"] for row in rows),
        "cross_class_candidate_count": sum(row["cross_class"] for row in rows),
        "cross_split_and_cross_class_candidate_count": sum(
            row["cross_split_for_review"] and row["cross_class"] for row in rows
        ),
        "hamming_distance_distribution": [
            {"hamming_distance": distance, "candidate_count": count}
            for distance, count in sorted(hamming.items())
        ],
        "priority_distribution": [
            {
                "priority": priority,
                "label": label,
                "candidate_count": priorities[label],
            }
            for priority, label in (
                (1, "cross_split_and_cross_class"),
                (2, "cross_split_candidate"),
                (3, "cross_class_candidate"),
                (4, "phash_distance_zero"),
                (5, "other_candidate"),
            )
        ],
        "class_endpoint_candidate_counts": [
            {"class_name": class_name, "endpoint_count": class_counts[class_name]}
            for class_name in sorted(class_counts, key=str.casefold)
        ],
        "cross_class_matrix": {
            left: {right: count for right, count in sorted(rights.items(), key=lambda item: item[0].casefold())}
            for left, rights in sorted(matrix.items(), key=lambda item: item[0].casefold())
        },
    }


def import_pyplot() -> Any:
    """Load Matplotlib only during SageMaker report generation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_figure(figure: Any, path: Path, overwrite: bool) -> None:
    """Write a high-resolution PNG atomically without overwriting by default."""
    if path.exists() and not overwrite:
        raise ReviewInputError(f"Refusing to overwrite existing figure: {path}")
    plt = import_pyplot()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    figure.tight_layout()
    figure.savefig(temporary, format="png", dpi=300, bbox_inches="tight")
    plt.close(figure)
    temporary.replace(path)


def create_figures(metrics: JsonDict, overwrite: bool) -> dict[str, str]:
    """Create required high-resolution charts from validated metadata only."""
    plt = import_pyplot()
    paths = REVIEW_FIGURE_PATHS

    rows = metrics["hamming_distance_distribution"]
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.bar([str(row["hamming_distance"]) for row in rows], [row["candidate_count"] for row in rows], color="#4d9b92")
    axis.set_xlabel("pHash Hamming distance")
    axis.set_ylabel("Candidate pairs")
    axis.set_title("Near Duplicate Hamming Distance Distribution", fontweight="bold")
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, paths["hamming_distance"], overwrite)

    labels = ["Source Train/Test", "Planned split", "Any review cross-split"]
    values = [
        metrics["source_provenance_cross_split_candidate_count"],
        metrics["planned_cross_split_candidate_count"],
        metrics["cross_split_for_review_candidate_count"],
    ]
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.bar(labels, values, color=["#d28436", "#3178c6", "#7658a6"])
    axis.set_ylabel("Candidate pairs")
    axis.set_title("Cross-split Near Duplicate Candidates", fontweight="bold")
    axis.tick_params(axis="x", rotation=18)
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, paths["cross_split_distribution"], overwrite)

    classes = sorted(
        set(metrics["class_endpoint_candidate_counts"][index]["class_name"] for index in range(len(metrics["class_endpoint_candidate_counts"]))),
        key=str.casefold,
    )
    matrix = [[metrics["cross_class_matrix"].get(left, {}).get(right, 0) for right in classes] for left in classes]
    figure, axis = plt.subplots(figsize=(max(6, len(classes) * 1.6), max(5, len(classes) * 1.4)))
    image = axis.imshow(matrix, cmap="Oranges")
    axis.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    axis.set_yticks(range(len(classes)), classes)
    axis.set_title("Cross-class Near Duplicate Candidate Matrix", fontweight="bold")
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            axis.text(column_index, row_index, str(value), ha="center", va="center")
    figure.colorbar(image, ax=axis, label="Candidate pairs")
    save_figure(figure, paths["cross_class_matrix"], overwrite)

    priority_rows = metrics["priority_distribution"]
    figure, axis = plt.subplots(figsize=(10, 4.5))
    axis.bar(
        [f"P{row['priority']}\n{row['label']}" for row in priority_rows],
        [row["candidate_count"] for row in priority_rows],
        color=["#b94a48", "#d28436", "#7658a6", "#4d9b92", "#737373"],
    )
    axis.set_ylabel("Candidate pairs")
    axis.set_title("Manual Review Priority Distribution", fontweight="bold")
    axis.tick_params(axis="x", rotation=18)
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, paths["priority_distribution"], overwrite)

    class_rows = metrics["class_endpoint_candidate_counts"]
    figure, axis = plt.subplots(figsize=(max(8, len(class_rows) * 1.8), 4.5))
    axis.bar(
        [row["class_name"] for row in class_rows],
        [row["endpoint_count"] for row in class_rows],
        color="#3178c6",
    )
    axis.set_ylabel("Candidate endpoints")
    axis.set_title("Class-wise Near Duplicate Candidate Counts", fontweight="bold")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, paths["class_candidate_counts"], overwrite)
    return {name: project_relative(path) for name, path in paths.items()}


def dashboard_document_base_markup() -> str:
    """Keep dashboard assets relative while repairing a JupyterLab editor-route base.

    JupyterLab's HTML viewer normally injects a ``/files/`` base URL before it
    renders an HTML file in its iframe.  The explicit relative base preserves
    ordinary served-file behavior, while the small runtime fallback derives a
    same-origin file URL only when an editor ``/lab/tree/`` route is the active
    base.  No SageMaker domain, user name, or project path is embedded here.
    """
    return """<base href="./">
<script>
(() => {
  const base = document.querySelector('base');
  let activeBase = null;
  try {
    activeBase = new URL(base.href, document.baseURI);
  } catch (_error) {
    // A blob-backed preview can have no usable document-relative base yet.
  }
  if (activeBase !== null && activeBase.pathname.includes('/files/')) {
    return;
  }

  const locations = [document.baseURI, window.location.href];
  try {
    if (window.parent !== window) {
      locations.push(window.parent.location.href);
    }
  } catch (_error) {
    // A cross-origin container cannot provide a fallback; retain the relative base.
  }
  for (const locationValue of locations) {
    let locationUrl;
    try {
      locationUrl = new URL(locationValue, window.location.href);
    } catch (_error) {
      continue;
    }
    const treeMarker = '/lab/tree/';
    const markerIndex = locationUrl.pathname.indexOf(treeMarker);
    if (markerIndex < 0) {
      continue;
    }
    const workspacePath = locationUrl.pathname.slice(markerIndex + treeMarker.length);
    if (!workspacePath) {
      continue;
    }
    base.href = new URL(
      `${locationUrl.pathname.slice(0, markerIndex)}/files/${workspacePath}`,
      locationUrl.origin,
    ).href;
    return;
  }
})();
</script>"""


def image_url(relative_path: str) -> str:
    """Build a percent-encoded reports-relative MRI URL without copying data."""
    return "../data/raw/classification/" + quote(relative_path, safe="/")


def embedding_options_from_args(args: argparse.Namespace) -> asset_embedding.EmbeddingOptions:
    """Build validated bounded Data-URI limits from the dashboard CLI options."""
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
        raise ReviewInputError(f"Invalid HTML asset embedding option: {exception}") from exception
    return options


def review_image_paths(records: Iterable[JsonDict]) -> list[str]:
    """Collect each raw MRI path once without altering the candidate records."""
    paths: set[str] = set()
    for record in records:
        for side in ("a", "b"):
            path = record.get(f"image_{side}_path")
            if not isinstance(path, str):
                raise ReviewInputError("Dashboard candidate is missing an image path for embedding.")
            paths.add(path)
    return sorted(paths)


def prepare_review_embedded_assets(
    records: Iterable[JsonDict],
    data_root: Path,
    options: asset_embedding.EmbeddingOptions,
) -> JsonDict:
    """Embed trusted local figures and deduplicated MRI thumbnails for one review page."""
    try:
        return asset_embedding.prepare_embedded_assets(
            data_root=data_root,
            figures_root=FIGURES_DIR,
            image_paths=review_image_paths(records),
            figure_references=REVIEW_FIGURE_REFERENCES.values(),
            options=options,
        )
    except asset_embedding.AssetEmbeddingError as exception:
        raise ReviewInputError(f"Could not prepare embedded dashboard assets: {exception}") from exception


def preserve_previously_embedded_assets_or_fail(
    previous_payload: Mapping[str, Any], refreshed_assets: Mapping[str, Any]
) -> None:
    """Refuse an HTML refresh that would replace working Data URIs with placeholders.

    A refresh is allowed to improve unavailable assets, but not to silently discard a
    previously embedded thumbnail or figure because the source became unavailable or
    a tighter budget was supplied. The caller has not written the HTML when this
    validation fails, so the prior self-contained dashboard remains intact.
    """
    asset_sections = (
        ("embeddedFigures", "figures"),
        ("embeddedImages", "images"),
    )
    for payload_key, refreshed_key in asset_sections:
        previous = previous_payload.get(payload_key, {})
        refreshed = refreshed_assets.get(refreshed_key)
        if not isinstance(previous, dict) or not isinstance(refreshed, dict):
            raise ReviewInputError("Existing dashboard has an unsupported embedded asset schema.")
        for reference, previous_asset in previous.items():
            if not isinstance(previous_asset, dict):
                raise ReviewInputError("Existing dashboard has an invalid embedded asset entry.")
            if previous_asset.get("status") != "embedded":
                continue
            refreshed_asset = refreshed.get(reference)
            if not isinstance(refreshed_asset, dict) or refreshed_asset.get("status") != "embedded":
                raise ReviewInputError(
                    "Refusing HTML refresh because a previously embedded asset cannot be "
                    f"regenerated: {reference}"
                )


def html_candidate(record: JsonDict, image_status: dict[str, JsonDict]) -> JsonDict:
    """Build a JSON-safe HTML record with explicit image availability metadata."""
    output = dict(record)
    for side in ("a", "b"):
        path = record[f"image_{side}_path"]
        output[f"image_{side}_url"] = image_url(path)
        output[f"image_{side}_availability"] = image_status.get(path, {"status": "not_checked"})
    return output


def validate_reviewer_decision(value: Any, *, allow_blank: bool = False) -> str:
    """Validate an explicit human decision without inferring one from pHash evidence."""
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ReviewInputError("reviewer_decision must be text.")
    decision = value.strip()
    if not decision and allow_blank:
        return ""
    if decision not in ALLOWED_REVIEWER_DECISIONS:
        allowed = ", ".join(ALLOWED_REVIEWER_DECISIONS)
        raise ReviewInputError(f"reviewer_decision must be one of: {allowed}.")
    return decision


def validate_reviewer_timestamp(value: Any, *, allow_blank: bool = False) -> str:
    """Require an explicit UTC review time before treating a queue decision as final."""
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ReviewInputError("reviewed_at_utc must be text.")
    timestamp = value.strip()
    if not timestamp and allow_blank:
        return ""
    if not timestamp.endswith("Z"):
        raise ReviewInputError("reviewed_at_utc must use an explicit UTC Z suffix.")
    try:
        parsed = datetime.fromisoformat(timestamp[:-1] + "+00:00")
    except ValueError as exception:
        raise ReviewInputError("reviewed_at_utc is not ISO-8601 UTC.") from exception
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ReviewInputError("reviewed_at_utc must be UTC.")
    return timestamp


def merge_review_queue_decisions(
    records: Iterable[JsonDict], queue_path: Path
) -> list[JsonDict]:
    """Read companion queue decisions without rewriting its evidence or reviewer fields.

    An HTML refresh may use the existing persistent pair queue to show current review
    progress.  The queue is accepted only when its IDs exactly cover the dashboard
    candidates; image paths, classes, priority, hashes, and split evidence always
    remain from the already-validated dashboard payload.
    """
    record_list = list(records)
    expected_ids = {record.get("pair_id") for record in record_list}
    if not all(isinstance(pair_id, str) and pair_id for pair_id in expected_ids):
        raise ReviewInputError("Dashboard candidates are missing valid pair IDs.")
    required = {
        "pair_id",
        "review_status",
        "reviewer_decision",
        "reviewer_notes",
        "reviewer_id",
        "reviewed_at_utc",
    }
    rows = read_csv_rows(queue_path, required, "near_duplicate_review_queue.csv")
    queue_by_id: dict[str, JsonDict] = {}
    for row_number, row in enumerate(rows, start=2):
        pair_id = (row.get("pair_id") or "").strip()
        if not pair_id or pair_id in queue_by_id:
            raise ReviewInputError(
                f"Review queue row {row_number} has a missing or duplicate pair_id."
            )
        if pair_id not in expected_ids:
            raise ReviewInputError(
                f"Review queue row {row_number} references an unknown pair_id: {pair_id}."
            )
        reviewer_decision = validate_reviewer_decision(
            row.get("reviewer_decision"), allow_blank=True
        )
        reviewed_at_utc = validate_reviewer_timestamp(
            row.get("reviewed_at_utc"), allow_blank=not bool(reviewer_decision)
        )
        queue_by_id[pair_id] = {
            "review_status": (row.get("review_status") or "").strip() or "pending",
            "reviewer_decision": reviewer_decision,
            "reviewer_notes": row.get("reviewer_notes") or "",
            "reviewer_id": row.get("reviewer_id") or "",
            "reviewed_at_utc": reviewed_at_utc,
        }
    if set(queue_by_id) != expected_ids:
        missing = sorted(expected_ids - set(queue_by_id))
        raise ReviewInputError(
            "Review queue does not cover every dashboard candidate: " + ", ".join(missing[:10])
        )

    merged: list[JsonDict] = []
    for record in record_list:
        output = dict(record)
        output.update(queue_by_id[record["pair_id"]])
        output["review_state_source"] = "near_duplicate_review_queue"
        merged.append(output)
    return merged


def normalize_review_html_records(records: Iterable[JsonDict]) -> list[JsonDict]:
    """Rebuild image URLs from validated paths before an HTML-only refresh.

    Existing dashboard JSON is treated as data, never as a source of executable URLs.
    File-based strings remain in the JSON payload and are later rendered with DOM
    textContent, while direct-link targets are regenerated from safe relative paths.
    """
    normalized: list[JsonDict] = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ReviewInputError(f"Dashboard candidate {index} is not an object.")
        output = dict(record)
        for side in ("a", "b"):
            path = safe_relative_path(
                output.get(f"image_{side}_path") or "",
                f"image_{side}_path",
                index,
            )
            output[f"image_{side}_path"] = path
            output[f"image_{side}_url"] = image_url(path)
            availability = output.get(f"image_{side}_availability")
            output[f"image_{side}_availability"] = (
                availability if isinstance(availability, dict) else {"status": "not_checked"}
            )
        output["reviewer_decision"] = validate_reviewer_decision(
            output.get("reviewer_decision"), allow_blank=True
        )
        output["review_status"] = str(output.get("review_status") or "pending").strip() or "pending"
        output["reviewer_notes"] = str(output.get("reviewer_notes") or "")
        output["reviewer_id"] = str(output.get("reviewer_id") or "")
        output["reviewed_at_utc"] = str(output.get("reviewed_at_utc") or "")
        normalized.append(output)
    return normalized


def render_html(
    candidates: list[JsonDict],
    metrics: JsonDict,
    page_size: int,
    embedded_assets: JsonDict | None = None,
) -> str:
    """Create a self-contained gallery with Data-URI assets and no viewer image fetches."""
    embedded_assets = embedded_assets or {
        "figures": {},
        "images": {},
        "metrics": {"status": "not_embedded"},
    }
    payload = {
        "candidates": candidates,
        "metrics": metrics,
        "pageSize": page_size,
        "allowedDecisions": ALLOWED_REVIEWER_DECISIONS,
        "embeddedFigures": embedded_assets["figures"],
        "embeddedImages": embedded_assets["images"],
        "assetEmbedding": embedded_assets["metrics"],
    }
    embedded_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    decisions = ", ".join(ALLOWED_REVIEWER_DECISIONS)
    return f"""<!doctype html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\">
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
{dashboard_document_base_markup()}
<title>NeuroScope AI Near Duplicate Review</title>
<style>
:root {{ color-scheme: light; --ink:#1f2937; --muted:#64748b; --line:#dbe3ee; --panel:#ffffff; --bg:#f3f6fa; --p1:#8b1e1e; --p2:#b45309; --p3:#6d28d9; --p4:#0f766e; --p5:#475569; }}
* {{ box-sizing:border-box; }} body {{ margin:0; color:var(--ink); background:var(--bg); font:14px/1.45 -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif; }}
header {{ padding:24px max(20px,calc((100vw - 1500px)/2)); background:#0f172a; color:white; }} h1 {{ margin:0 0 6px; font-size:25px; }} .note {{ color:#dbeafe; max-width:1000px; }} main {{ max-width:1500px; margin:0 auto; padding:20px; }}
.controls,.summary,.card {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; box-shadow:0 1px 2px #0f172a12; }} .controls {{ padding:16px; display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; }} label {{ display:grid; gap:4px; font-weight:600; }} input,select,button {{ font:inherit; padding:8px; border:1px solid #b9c5d4; border-radius:7px; background:white; }} button {{ cursor:pointer; background:#eaf0f8; font-weight:600; }} .summary {{ margin:16px 0; padding:12px; display:flex; gap:18px; flex-wrap:wrap; }} .count {{ font-weight:700; }}
#cards {{ display:grid; gap:16px; }} .charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; margin:16px 0; }} .charts figure {{ margin:0; }} .charts img {{ width:100%; max-height:280px; object-fit:contain; background:#fbfdff; }} .chartAsset {{ width:100%; min-height:180px; display:grid; place-items:center; padding:14px; background:#fbfdff; color:var(--muted); text-align:center; }} .card {{ padding:16px; border-left:6px solid var(--p5); }} .p1 {{ border-left-color:var(--p1); }} .p2 {{ border-left-color:var(--p2); }} .p3 {{ border-left-color:var(--p3); }} .p4 {{ border-left-color:var(--p4); }}
.cardHead {{ display:flex; gap:12px; align-items:baseline; flex-wrap:wrap; }} .badge {{ font-size:12px; border-radius:999px; padding:3px 8px; background:#e8edf3; }} .priority {{ font-weight:800; }} .images {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; margin-top:12px; }} figure {{ margin:0; border:1px solid var(--line); border-radius:8px; padding:8px; background:#fbfdff; }} img {{ display:block; width:100%; max-height:520px; object-fit:contain; background:#e8edf3; cursor:zoom-in; }} figcaption {{ margin-top:8px; overflow-wrap:anywhere; }} .meta {{ display:grid; grid-template-columns:max-content 1fr; gap:3px 9px; }} .meta dt {{ color:var(--muted); }} .meta dd {{ margin:0; overflow-wrap:anywhere; }} .unavailable {{ min-height:260px; display:grid; place-items:center; background:#fef2f2; color:#991b1b; border:1px dashed #ef4444; padding:14px; text-align:center; }}
.pagination {{ display:flex; justify-content:space-between; align-items:center; margin:16px 0; }} .hidden {{ display:none; }} @media (max-width:800px) {{ .images {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<header><h1>NeuroScope AI · Near Duplicate Review</h1><div class=\"note\">pHash results are manual-review candidates only. This gallery does not delete images, change labels, merge Exact Duplicate groups, or alter the split plan. The review summary distinguishes automatic candidates from reviewer decisions. Refreshing this HTML with its companion CSV imports decision fields read-only. Allowed reviewer decisions: {html.escape(decisions)}.</div></header>
<main>
<section class=\"controls\">
<label>Search<input id=\"search\" placeholder=\"ID, path, class, SHA\"></label>
<label>Class<select id=\"classFilter\"><option value=\"\">All classes</option></select></label>
<label>Hamming distance<select id=\"distanceFilter\"><option value=\"\">All distances</option></select></label>
<label>Cross-split review<select id=\"crossSplitFilter\"><option value=\"\">Any</option><option value=\"true\">Yes</option><option value=\"false\">No</option></select></label>
<label>Cross-class<select id=\"crossClassFilter\"><option value=\"\">Any</option><option value=\"true\">Yes</option><option value=\"false\">No</option></select></label>
<label>Priority<select id=\"priorityFilter\"><option value=\"\">All priorities</option></select></label>
<label>Sort<select id=\"sort\"><option value=\"priority\">Review priority</option><option value=\"distance\">Hamming distance</option><option value=\"candidate\">Candidate ID</option></select></label>
</section>
<section class=\"summary\" id=\"summary\" aria-live=\"polite\"></section>
<section class=\"charts\" aria-label=\"Review summary charts\">
<figure data-figure-reference=\"figures/near_duplicate_review_hamming_distance.png\"><a href=\"figures/near_duplicate_review_hamming_distance.png\" target=\"_blank\" rel=\"noopener\"><div class=\"chartAsset\" data-chart-asset role=\"img\" aria-label=\"Near Duplicate Hamming distance distribution\">Embedded graph unavailable.</div></a><figcaption>Hamming distance distribution</figcaption></figure>
<figure data-figure-reference=\"figures/near_duplicate_review_cross_split_distribution.png\"><a href=\"figures/near_duplicate_review_cross_split_distribution.png\" target=\"_blank\" rel=\"noopener\"><div class=\"chartAsset\" data-chart-asset role=\"img\" aria-label=\"Cross-split Near Duplicate distribution\">Embedded graph unavailable.</div></a><figcaption>Cross-split candidate distribution</figcaption></figure>
<figure data-figure-reference=\"figures/near_duplicate_review_cross_class_matrix.png\"><a href=\"figures/near_duplicate_review_cross_class_matrix.png\" target=\"_blank\" rel=\"noopener\"><div class=\"chartAsset\" data-chart-asset role=\"img\" aria-label=\"Cross-class Near Duplicate matrix\">Embedded graph unavailable.</div></a><figcaption>Cross-class candidate matrix</figcaption></figure>
<figure data-figure-reference=\"figures/near_duplicate_review_priority_distribution.png\"><a href=\"figures/near_duplicate_review_priority_distribution.png\" target=\"_blank\" rel=\"noopener\"><div class=\"chartAsset\" data-chart-asset role=\"img\" aria-label=\"Review priority distribution\">Embedded graph unavailable.</div></a><figcaption>Review priority distribution</figcaption></figure>
<figure data-figure-reference=\"figures/near_duplicate_review_class_counts.png\"><a href=\"figures/near_duplicate_review_class_counts.png\" target=\"_blank\" rel=\"noopener\"><div class=\"chartAsset\" data-chart-asset role=\"img\" aria-label=\"Class-wise Near Duplicate candidate counts\">Embedded graph unavailable.</div></a><figcaption>Class-wise candidate endpoints</figcaption></figure>
</section>
<div class=\"pagination\"><button id=\"previous\">Previous</button><span id=\"page\"></span><button id=\"next\">Next</button></div>
<section id=\"cards\"></section>
<div class=\"pagination\"><button id=\"previousBottom\">Previous</button><span></span><button id=\"nextBottom\">Next</button></div>
</main>
<script id=\"review-data\" type=\"application/json\">{embedded_json}</script>
<script>
(() => {{
  const data = JSON.parse(document.getElementById('review-data').textContent);
  const state = {{ page: 0 }};
  const $ = (id) => document.getElementById(id);
  const assetUrl = (value) => new URL(value, document.baseURI).href;
  const hydrateEmbeddedFigures = () => {{
    document.querySelectorAll('[data-figure-reference]').forEach((figure) => {{
      const reference=figure.dataset.figureReference; const anchor=figure.querySelector('a'); const holder=figure.querySelector('[data-chart-asset]'); const asset=data.embeddedFigures[reference];
      if (anchor) anchor.href=assetUrl(reference);
      if (!holder) return;
      if (asset && asset.status==='embedded') {{ const image=document.createElement('img'); image.src=asset.data_uri; image.alt=holder.getAttribute('aria-label') || 'Embedded dashboard figure'; holder.replaceWith(image); }}
      else {{ holder.textContent=`Embedded graph unavailable: ${{asset && asset.reason ? asset.reason : 'not_embedded'}}`; }}
    }});
  }};
  hydrateEmbeddedFigures();
  const controls = ['search','classFilter','distanceFilter','crossSplitFilter','crossClassFilter','priorityFilter','sort'].map($);
  const unique = (values) => [...new Set(values)].sort((a,b) => String(a).localeCompare(String(b)));
  const option = (select, value, text) => {{ const node=document.createElement('option'); node.value=value; node.textContent=text; select.append(node); }};
  unique(data.candidates.flatMap(c => [c.class_a,c.class_b])).forEach(value => option($('classFilter'),value,value));
  unique(data.candidates.map(c => c.hamming_distance)).forEach(value => option($('distanceFilter'),String(value),String(value)));
  unique(data.candidates.map(c => c.review_priority)).forEach(value => option($('priorityFilter'),String(value),`P${{value}}`));
  const boolMatch = (filter, value) => !filter || String(value) === filter;
  function filtered() {{
    const query=$('search').value.trim().toLowerCase(); const classValue=$('classFilter').value; const distance=$('distanceFilter').value;
    const crossSplit=$('crossSplitFilter').value; const crossClass=$('crossClassFilter').value;
    const priority=$('priorityFilter').value;
    let rows=data.candidates.filter(c => {{
      const searchable=[c.pair_id,c.image_a_path,c.image_b_path,c.class_a,c.class_b,c.pixel_sha256_a,c.pixel_sha256_b,c.exact_group_id_a,c.exact_group_id_b].join(' ').toLowerCase();
      return (!query || searchable.includes(query)) && (!classValue || c.class_a===classValue || c.class_b===classValue) && (!distance || String(c.hamming_distance)===distance) && boolMatch(crossSplit,c.cross_split_for_review) && boolMatch(crossClass,c.cross_class) && (!priority || String(c.review_priority)===priority);
    }});
    rows.sort((a,b) => {{
      if ($('sort').value==='candidate') return a.pair_id.localeCompare(b.pair_id);
      if ($('sort').value==='distance') return a.hamming_distance-b.hamming_distance || b.similarity-a.similarity || a.pair_id.localeCompare(b.pair_id);
      return a.review_priority-b.review_priority || a.hamming_distance-b.hamming_distance || b.similarity-a.similarity || a.pair_id.localeCompare(b.pair_id);
    }});
    return rows;
  }}
  function detail(label,value) {{ const dt=document.createElement('dt'); dt.textContent=label; const dd=document.createElement('dd'); dd.textContent=value ?? 'Unavailable'; return [dt,dd]; }}
  const supportedDecision = (candidate) => {{
    const decision=String(candidate.reviewer_decision || '').trim();
    return data.allowedDecisions.includes(decision) ? decision : '';
  }};
  const reviewStats = (records) => {{
    const stats={{ total:records.length, reviewed:0, pending:0, pendingP1:0, sameImageVariant:0, likelyRelated:0, distinctImages:0, uncertain:0, crossClass:0, unresolvedCrossClass:0, crossSplit:0, nonDistinctCrossSplit:0 }};
    records.forEach(candidate => {{
      const decision=supportedDecision(candidate);
      if (decision) stats.reviewed+=1; else stats.pending+=1;
      if (candidate.review_priority===1 && !decision) stats.pendingP1+=1;
      if (decision==='same_image_variant') stats.sameImageVariant+=1;
      if (decision==='likely_related') stats.likelyRelated+=1;
      if (decision==='distinct_images') stats.distinctImages+=1;
      if (decision==='uncertain') stats.uncertain+=1;
      if (candidate.cross_class) {{ stats.crossClass+=1; if (decision!=='distinct_images') stats.unresolvedCrossClass+=1; }}
      if (candidate.cross_split_for_review) {{ stats.crossSplit+=1; if (decision!=='distinct_images') stats.nonDistinctCrossSplit+=1; }}
    }});
    return stats;
  }};
  function imagePanel(candidate,side) {{
    const figure=document.createElement('figure'); const sourcePath=candidate[`image_${{side}}_path`]; const availability=candidate[`image_${{side}}_availability`] || {{status:'not_checked'}}; const resourceUrl=assetUrl(candidate[`image_${{side}}_url`]); const embedded=data.embeddedImages[sourcePath];
    if (embedded && embedded.status==='embedded') {{
      const link=document.createElement('a'); link.href=resourceUrl; link.target='_blank'; link.rel='noopener'; link.title='Open original image in a new tab';
      const image=document.createElement('img'); image.src=embedded.data_uri; image.loading='lazy'; image.decoding='async'; image.alt=`${{candidate.pair_id}} image ${{side.toUpperCase()}} thumbnail`;
      image.addEventListener('error', () => {{ const unavailable=document.createElement('div'); unavailable.className='unavailable'; unavailable.textContent=`Embedded thumbnail unavailable: ${{sourcePath}}`; link.replaceWith(unavailable); const direct=document.createElement('a'); direct.href=resourceUrl; direct.target='_blank'; direct.rel='noopener'; direct.textContent='Open original image in a new tab'; figure.prepend(direct); }});
      link.append(image); figure.append(link);
    }} else {{
      const unavailable=document.createElement('div'); unavailable.className='unavailable'; const reason=embedded && embedded.reason ? embedded.reason : availability.status; unavailable.textContent=`Image thumbnail unavailable (${{reason}}): ${{sourcePath}}`; figure.append(unavailable);
      const direct=document.createElement('a'); direct.href=resourceUrl; direct.target='_blank'; direct.rel='noopener'; direct.textContent='Open original image in a new tab'; figure.append(direct);
    }}
    const caption=document.createElement('figcaption'); const list=document.createElement('dl'); list.className='meta';
    [ ['Path',sourcePath], ['Class',candidate[`class_${{side}}`]], ['Original provenance',candidate[`source_provenance_${{side}}`]], ['Proposed split',candidate[`proposed_split_${{side}}`] || 'Unavailable'], ['Exact group ID',candidate[`exact_group_id_${{side}}`] || 'No exact-group match'], ['Exact group size',candidate[`exact_group_size_${{side}}`] || 'N/A'], ['Image metadata',`${{candidate[`width_${{side}}`]}} × ${{candidate[`height_${{side}}`]}} · ${{candidate[`mode_${{side}}`]}}`], ['Pixel SHA-256',candidate[`pixel_sha256_${{side}}`]] ].forEach(([label,value]) => list.append(...detail(label,value))); caption.append(list); figure.append(caption); return figure;
  }}
  function render() {{
    const rows=filtered(); const pageCount=Math.max(1,Math.ceil(rows.length/data.pageSize)); state.page=Math.min(state.page,pageCount-1);
    const start=state.page*data.pageSize; const visible=rows.slice(start,start+data.pageSize); const cards=$('cards'); cards.replaceChildren();
    visible.forEach(candidate => {{
      const card=document.createElement('article'); card.className=`card p${{candidate.review_priority}}`;
      const head=document.createElement('div'); head.className='cardHead';
      const title=document.createElement('strong'); title.textContent=candidate.pair_id; head.append(title);
      const decision=supportedDecision(candidate);
      [['priority',`P${{candidate.review_priority}} · ${{candidate.review_priority_label}}`],['badge',`pHash distance ${{candidate.hamming_distance}}`],['badge',`similarity ${{candidate.similarity}}`],['badge',`cross-split ${{candidate.cross_split_for_review}}`],['badge',`cross-class ${{candidate.cross_class}}`],['badge',`review ${{candidate.review_status || 'pending'}}`],['badge',decision ? `decision ${{decision}}` : 'decision pending'],['badge',`plan ${{candidate.plan_enrichment_status}}`]].forEach(([klass,text]) => {{ const badge=document.createElement('span'); badge.className=`badge ${{klass}}`; badge.textContent=text; head.append(badge); }});
      card.append(head); const images=document.createElement('div'); images.className='images'; images.append(imagePanel(candidate,'a'),imagePanel(candidate,'b')); card.append(images); cards.append(card);
    }});
    const metrics=data.metrics; const allStats=reviewStats(data.candidates); const filteredStats=reviewStats(rows); $('summary').replaceChildren(); [['Filtered candidates',rows.length],['All candidates',metrics.candidate_count],['Review progress',`${{allStats.reviewed}} reviewed / ${{allStats.pending}} pending`],['Pending P1 reviews',allStats.pendingP1],['Confirmed same-image variants',allStats.sameImageVariant],['Confirmed distinct images',allStats.distinctImages],['Likely related',allStats.likelyRelated],['Uncertain decisions',allStats.uncertain],['Cross-class candidates / unresolved',`${{allStats.crossClass}} / ${{allStats.unresolvedCrossClass}}`],['Cross-split candidates / non-distinct risk',`${{allStats.crossSplit}} / ${{allStats.nonDistinctCrossSplit}}`],['Filtered reviewed / pending',`${{filteredStats.reviewed}} / ${{filteredStats.pending}}`]].forEach(([label,value]) => {{ const item=document.createElement('span'); item.textContent=`${{label}}: ${{value}}`; $('summary').append(item); }});
    $('page').textContent=`Page ${{state.page+1}} / ${{pageCount}} · showing ${{visible.length}} of ${{rows.length}}`;
    $('previous').disabled=$('previousBottom').disabled=state.page===0; $('next').disabled=$('nextBottom').disabled=state.page>=pageCount-1;
  }}
  controls.forEach(control => control.addEventListener('input', () => {{ state.page=0; render(); }}));
  [['previous',-1],['previousBottom',-1],['next',1],['nextBottom',1]].forEach(([id,delta]) => $(id).addEventListener('click', () => {{ state.page+=delta; render(); window.scrollTo({{top:0,behavior:'smooth'}}); }}));
  render();
}})();
</script>
</body>
</html>"""


def refresh_review_html(
    html_path: Path,
    data_root: Path,
    options: asset_embedding.EmbeddingOptions,
    review_queue_path: Path | None = None,
) -> JsonDict:
    """Refresh HTML and optionally import companion queue decisions without writing them."""
    expected_sha256 = sha256_file(html_path)
    payload = read_embedded_dashboard_payload(html_path, "review-data")
    if sha256_file(html_path) != expected_sha256:
        raise ReviewInputError("Dashboard changed while its refresh payload was being read.")
    candidates = payload.get("candidates")
    metrics = payload.get("metrics")
    page_size = payload.get("pageSize")
    if (
        not isinstance(candidates, list)
        or not all(isinstance(candidate, dict) for candidate in candidates)
        or not isinstance(metrics, dict)
        or isinstance(page_size, bool)
        or not isinstance(page_size, int)
        or page_size < 1
    ):
        raise ReviewInputError("Existing Near Duplicate dashboard payload has an unsupported schema.")
    candidates = normalize_review_html_records(candidates)
    if review_queue_path is not None:
        candidates = merge_review_queue_decisions(candidates, review_queue_path)
    before_bytes = html_path.stat().st_size
    embedded_assets = prepare_review_embedded_assets(candidates, data_root, options)
    preserve_previously_embedded_assets_or_fail(payload, embedded_assets)
    write_refreshed_html_if_unchanged(
        html_path,
        render_html(candidates, metrics, page_size, embedded_assets),
        expected_sha256,
    )
    after_bytes = html_path.stat().st_size
    return {
        **embedded_assets["metrics"],
        "html_size_before_bytes": before_bytes,
        "html_size_after_bytes": after_bytes,
        "html_size_delta_bytes": after_bytes - before_bytes,
    }


def queue_rows(candidates: Iterable[JsonDict]) -> list[JsonDict]:
    """Create persistent manual-review rows with no automatic dataset decision."""
    rows = []
    for candidate in candidates:
        rows.append(
            {
                "pair_id": candidate["pair_id"],
                "image_a_path": candidate["image_a_path"],
                "image_b_path": candidate["image_b_path"],
                "class_a": candidate["class_a"],
                "class_b": candidate["class_b"],
                "source_provenance_a": candidate["source_provenance_a"],
                "source_provenance_b": candidate["source_provenance_b"],
                "proposed_split_a": candidate["proposed_split_a"],
                "proposed_split_b": candidate["proposed_split_b"],
                "exact_group_id_a": candidate["exact_group_id_a"],
                "exact_group_id_b": candidate["exact_group_id_b"],
                "hamming_distance": candidate["hamming_distance"],
                "similarity": candidate["similarity"],
                "cross_split_for_review": candidate["cross_split_for_review"],
                "cross_class": candidate["cross_class"],
                "review_priority": candidate["review_priority"],
                "review_priority_label": candidate["review_priority_label"],
                "priority_rule_version": candidate["priority_rule_version"],
                "review_status": candidate.get("review_status", "pending") or "pending",
                "reviewer_decision": validate_reviewer_decision(
                    candidate.get("reviewer_decision"), allow_blank=True
                ),
                "reviewer_notes": candidate.get("reviewer_notes", "") or "",
                "reviewer_id": candidate.get("reviewer_id", "") or "",
                "reviewed_at_utc": candidate.get("reviewed_at_utc", "") or "",
            }
        )
    return rows


def write_review_queue_new(
    path: Path, fieldnames: list[str], rows: Iterable[JsonDict]
) -> None:
    """Create the persistent review queue exactly once without replacing any queue.

    The hard-link publication step is an atomic create-if-absent operation on the
    reports filesystem. If a reviewer creates or changes a queue after preflight,
    publication fails rather than replacing that file. Other generated dashboard
    artifacts may be refreshed separately, but this decision-bearing queue is never
    an overwrite target.
    """
    if path.exists():
        raise ReviewInputError(f"Refusing to overwrite existing review queue: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as output:
        temporary = Path(output.name)
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    try:
        os.link(temporary, path)
    except FileExistsError as exception:
        raise ReviewInputError(
            "Refusing to overwrite a review queue created during generation: "
            f"{path}"
        ) from exception
    finally:
        temporary.unlink(missing_ok=True)


def write_csv_new(path: Path, fieldnames: list[str], rows: Iterable[JsonDict], overwrite: bool) -> None:
    """Write a generic review-sidecar CSV atomically without implicit replacement."""
    if path.exists() and not overwrite:
        raise ReviewInputError(f"Refusing to overwrite existing review output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_refreshed_html_if_unchanged(
    path: Path, text: str, expected_sha256: str
) -> None:
    """Publish a refresh only if the dashboard did not change after it was read.

    Refresh operations cooperate through an exclusive advisory lock on the current
    HTML inode. They recheck a content hash while holding that lock, so a stale
    refresh cannot overwrite a newer dashboard that has gained embedded Data URIs
    or newer review-state payload. A unique temporary file avoids shared ``.tmp``
    races between concurrent refreshes.
    """
    if path.is_symlink() or not path.is_file():
        raise ReviewInputError(f"Dashboard HTML is not a regular file: {path}")
    try:
        import fcntl
    except ImportError as exception:  # pragma: no cover - supported SageMaker/macOS runtimes.
        raise ReviewInputError("Dashboard refresh requires advisory file-lock support.") from exception
    with path.open("rb") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        temporary: Path | None = None
        try:
            if sha256_file(path) != expected_sha256:
                raise ReviewInputError(
                    "Dashboard changed during refresh; refusing to replace newer HTML."
                )
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=path.parent,
                delete=False,
            ) as output:
                temporary = Path(output.name)
                output.write(text)
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def write_text_new(path: Path, text: str, overwrite: bool) -> None:
    """Write HTML atomically without replacing an existing review page by default."""
    if path.exists() and not overwrite:
        raise ReviewInputError(f"Refusing to overwrite existing review output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json_new(path: Path, payload: JsonDict, overwrite: bool) -> None:
    """Write the summary report atomically without changing analysis inputs."""
    if path.exists() and not overwrite:
        raise ReviewInputError(f"Refusing to overwrite existing review output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temporary.replace(path)


def build_review(args: argparse.Namespace, paths: JsonDict) -> tuple[JsonDict, list[JsonDict], JsonDict]:
    """Validate evidence, enrich review candidates, and build output content in memory."""
    quality = read_json_object(paths["quality"], "classification_quality_report.json")
    leakage = read_json_object(paths["leakage"], "leakage_analysis_report.json")
    near_summary = validate_base_provenance(
        quality, leakage, paths["quality"], paths["exact"], paths["near"]
    )
    near_rows = read_csv_rows(paths["near"], REQUIRED_NEAR_COLUMNS, "near_duplicates.csv")
    exact_rows = read_csv_rows(paths["exact"], REQUIRED_EXACT_COLUMNS, "exact_duplicates.csv")
    candidates = parse_near_candidates(near_rows)
    exact_index = exact_group_index(exact_rows)
    if require_nonnegative_int(near_summary.get("candidate_count"), "quality.near_duplicates.candidate_count") != len(candidates):
        raise ReviewInputError("Near candidate count does not match classification_quality_report.json.")
    if require_nonnegative_int(
        near_summary.get("cross_class_candidate_count"), "quality.near_duplicates.cross_class_candidate_count"
    ) != sum(candidate["cross_class"] for candidate in candidates):
        raise ReviewInputError("Near cross-class count does not match classification_quality_report.json.")
    if require_nonnegative_int(
        near_summary.get("train_test_candidate_count"), "quality.near_duplicates.train_test_candidate_count"
    ) != sum(candidate["source_provenance_cross_split"] for candidate in candidates):
        raise ReviewInputError("Near provenance cross-split count does not match classification_quality_report.json.")

    if plan_artifacts_present(paths):
        plan_enrichment = validate_plan_enrichment(paths)
        plan_by_path = plan_enrichment["source_by_path"]
        plan_status = "validated"
    elif args.allow_missing_plan:
        plan_enrichment = None
        plan_by_path = None
        plan_status = "unavailable"
    else:
        raise ReviewInputError(
            "Validated plan artifacts are required for proposed split display. "
            "Run with --allow-missing-plan only for a provenance-only review queue."
        )

    enriched = enrich_candidates(candidates, exact_index, plan_by_path)
    plan_review_queue_counts = (
        validate_plan_review_queues(enriched, plan_enrichment["review_indices"])
        if plan_enrichment is not None
        else {}
    )
    if args.skip_image_verification:
        image_status = {}
        image_verification = {"status": "skipped_by_option", "checked_paths": 0}
    elif not paths["data_root"].is_dir():
        image_status = {}
        image_verification = {
            "status": "unavailable_data_root",
            "checked_paths": 0,
            "data_root": project_relative(paths["data_root"]),
        }
    else:
        image_status = verify_image_endpoints(enriched, paths["data_root"], args.max_image_pixels)
        image_verification = {
            "status": "completed",
            "checked_paths": len(image_status),
            "available_paths": sum(item["status"] == "available" for item in image_status.values()),
            "unavailable_or_mismatched_paths": sum(item["status"] != "available" for item in image_status.values()),
        }
    html_records = [html_candidate(candidate, image_status) for candidate in enriched]
    metrics = review_metrics(enriched)
    metrics["plan_enrichment_status"] = plan_status
    metrics["plan_review_queue_counts"] = plan_review_queue_counts
    metrics["image_verification"] = image_verification

    report: JsonDict = {
        "schema_version": "1.0",
        "review_status": "generated_pending_human_review",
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
        "input_artifact_metadata": {
            "quality_report": artifact_metadata(paths["quality"]),
            "exact_duplicates_csv": artifact_metadata(paths["exact"]),
            "near_duplicates_csv": artifact_metadata(paths["near"]),
            "leakage_report": artifact_metadata(paths["leakage"]),
        },
        "plan_enrichment_status": plan_status,
        "analysis": metrics,
        "priority_rule": {
            "version": PRIORITY_RULE_VERSION,
            "tiers": [
                "1: cross-split and cross-class",
                "2: cross-split candidate",
                "3: cross-class candidate",
                "4: pHash Hamming distance 0",
                "5: remaining candidate",
            ],
            "note": "Priority tiers are mutually exclusive; their counts sum to the candidate count.",
        },
        "reviewer_decision_values": list(ALLOWED_REVIEWER_DECISIONS),
        "safety": {
            "source_images_modified_or_deleted": False,
            "labels_modified": False,
            "exact_groups_merged": False,
            "split_plan_modified": False,
            "near_candidates_automatically_deleted": False,
            "automatic_duplicate_decision": False,
        },
        "limitations": [
            "pHash similarity is a manual-review signal, not confirmation of duplicate identity, data leakage, or label error.",
            "Existing Training/Testing fields are original provenance, not evidence of independent evaluation after exact-duplicate leakage.",
            "No patient, study, acquisition, accession, or series identifier is available, so patient-level independence is not established.",
            "Proposed split values are populated only when the complete plan artifact set and validation report are present and mutually consistent.",
        ],
        "outputs": {},
        "completed_at_utc": utc_now(),
    }
    return report, html_records, metrics


def write_outputs(
    report: JsonDict,
    html_records: list[JsonDict],
    metrics: JsonDict,
    *,
    page_size: int,
    data_root: Path,
    embedding_options: asset_embedding.EmbeddingOptions,
    overwrite: bool,
) -> None:
    """Persist new review artifacts after embedding bounded local assets into HTML."""
    queue_fields = [
        "pair_id", "image_a_path", "image_b_path", "class_a", "class_b",
        "source_provenance_a", "source_provenance_b", "proposed_split_a", "proposed_split_b",
        "exact_group_id_a", "exact_group_id_b", "hamming_distance", "similarity",
        "cross_split_for_review", "cross_class", "review_priority", "review_priority_label",
        "priority_rule_version", "review_status", "reviewer_decision", "reviewer_notes",
        "reviewer_id", "reviewed_at_utc",
    ]
    figures = create_figures(metrics, overwrite)
    embedded_assets = prepare_review_embedded_assets(
        html_records,
        data_root,
        embedding_options,
    )
    html_page = render_html(html_records, metrics, page_size, embedded_assets)
    previous_html_size = REVIEW_HTML_PATH.stat().st_size if REVIEW_HTML_PATH.exists() else 0
    rows = queue_rows(html_records)
    write_text_new(REVIEW_HTML_PATH, html_page, overwrite)
    report["html_asset_embedding"] = {
        **embedded_assets["metrics"],
        "html_size_before_bytes": previous_html_size,
        "html_size_after_bytes": REVIEW_HTML_PATH.stat().st_size,
        "html_size_delta_bytes": REVIEW_HTML_PATH.stat().st_size - previous_html_size,
    }
    report["outputs"] = {
        "review_queue": project_relative(REVIEW_QUEUE_PATH),
        "html_gallery": project_relative(REVIEW_HTML_PATH),
        "figures": figures,
    }
    write_json_new(REVIEW_REPORT_PATH, report, overwrite)
    write_review_queue_new(REVIEW_QUEUE_PATH, queue_fields, rows)


def print_summary(report: JsonDict) -> None:
    """Print a concise, non-adjudicative review summary."""
    analysis = report["analysis"]
    print("NeuroScope AI Near Duplicate Review")
    print(f"Candidates: {analysis['candidate_count']}")
    print(f"Cross-class candidates: {analysis['cross_class_candidate_count']}")
    print(f"Cross-split review candidates: {analysis['cross_split_for_review_candidate_count']}")
    print(f"Plan enrichment: {report['plan_enrichment_status']}")
    print(f"Review queue: {REVIEW_QUEUE_PATH}")
    print(f"HTML gallery: {REVIEW_HTML_PATH}")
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
    """Generate review outputs or explicitly refresh only an existing HTML gallery."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        ensure_sagemaker_runtime()
        if args.refresh_html_only:
            html_path = resolve_project_path(REVIEW_HTML_PATH, must_exist=True)
            data_root = resolve_project_path(args.data_root, must_exist=True, directory=True)
            review_queue_path = resolve_project_path(args.review_queue, must_exist=False)
            if review_queue_path.exists() and not review_queue_path.is_file():
                raise ReviewInputError(
                    f"Review queue is not a regular file: {review_queue_path}"
                )
            summary = refresh_review_html(
                html_path,
                data_root,
                embedding_options_from_args(args),
                review_queue_path=review_queue_path if review_queue_path.is_file() else None,
            )
            print(f"Near Duplicate HTML gallery refreshed: {html_path}")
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
        report, html_records, metrics = build_review(args, paths)
        write_outputs(
            report,
            html_records,
            metrics,
            page_size=args.page_size,
            data_root=paths["data_root"],
            embedding_options=embedding_options_from_args(args),
            overwrite=args.overwrite_output,
        )
    except (ReviewInputError, RuntimeError, OSError, json.JSONDecodeError, csv.Error) as exception:
        LOGGER.error("Near Duplicate review was not generated: %s", exception)
        return 2
    print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
