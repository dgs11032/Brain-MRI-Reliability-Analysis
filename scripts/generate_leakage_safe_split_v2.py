"""Generate and evaluate a non-activated leakage-safe classification split v2.

The workflow is intentionally SageMaker-only for real execution.  It reads the
validated duplicate evidence, data-integrity decision state, current source
inventory, and an existing validated split plan.  It creates a separate v2
candidate bundle only after every input has been provenance-checked.

Strategy A keeps decoded-pixel exact groups and direct human-confirmed
same-image relationships together.  It reports unresolved pHash candidates as
risk only.  Strategy B keeps the same hard constraints and applies a bounded,
deterministic, direct-pair-only local search to reduce unresolved cross-split
risk without ever treating pHash candidates or graph connectivity as identity.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import logging
import os
import shutil
import stat
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import dashboard_asset_embedding as asset_embedding
import data_integrity_review as integrity
import generate_near_duplicate_review as near_review
import plan_group_stratified_split as planner


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SAGEMAKER_PROJECT_ROOT = Path("/home/sagemaker-user/NeuroScope-AI")
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "classification"
QUALITY_REPORT_PATH = REPORTS_DIR / "classification_quality_report.json"
EXACT_DUPLICATES_PATH = REPORTS_DIR / "exact_duplicates.csv"
NEAR_DUPLICATES_PATH = REPORTS_DIR / "near_duplicates.csv"
LEAKAGE_REPORT_PATH = REPORTS_DIR / "leakage_analysis_report.json"
INTEGRITY_SUMMARY_PATH = REPORTS_DIR / "data_integrity_summary.json"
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
DEFAULT_OUTPUT_DIR = REPORTS_DIR / "split_v2"
COMPARISON_HTML_NAME = "comparison.html"
COMPARISON_JSON_NAME = "comparison.json"
COMPARISON_CSV_NAME = "comparison.csv"
COMPARISON_FIGURE_REFERENCES = (
    "figures/class_balance_comparison.png",
    "figures/leakage_risk_comparison.png",
)

CANDIDATE_VERSION = "leakage-safe-split-v2"
CANDIDATE_STATUS = "candidate_not_activated_requires_explicit_approval"
STRATEGY_A = "strategy_a_confirmed_group_baseline"
STRATEGY_B = "strategy_b_direct_pair_risk_aware"
REFERENCE_LABEL = "existing_validated_split"
SPLITS = tuple(planner.SPLITS)
QUARANTINE_SPLIT = "Quarantine"
ALL_ASSIGNMENT_BUCKETS = (*SPLITS, QUARANTINE_SPLIT)
SPLIT_ORDER = {split: index for index, split in enumerate(ALL_ASSIGNMENT_BUCKETS)}
DEFAULT_SEED = 20261124
DEFAULT_MAX_RISK_PASSES = 8
DEFAULT_MAX_SWAP_CANDIDATES = 12

UNRESOLVED_DECISION_STATES = frozenset(
    {"pending", "likely_related", "uncertain", "conflicting_human_decisions"}
)
FINAL_DIRECT_CANDIDATE_STATES = frozenset({"same_image_variant", "distinct_images"})
RISK_WEIGHTS = {"P1": 1000, "P2": 100, "P3": 10}
LOGGER = logging.getLogger("neuroscope.leakage_safe_split_v2")

JsonDict = dict[str, Any]


class SplitV2InputError(ValueError):
    """Raised when a candidate cannot be safely generated from current evidence."""


@dataclass(frozen=True)
class SourceArtifactSnapshot:
    """Content fingerprint for every regular source artifact below the data root."""

    records: tuple[tuple[str, int, str], ...]
    tree_sha256: str

    @property
    def file_count(self) -> int:
        return len(self.records)

    @property
    def total_size_bytes(self) -> int:
        return sum(size for _, size, _ in self.records)

    def report_record(self) -> JsonDict:
        return {
            "file_count": self.file_count,
            "total_size_bytes": self.total_size_bytes,
            "tree_sha256": self.tree_sha256,
        }


@dataclass(frozen=True)
class CoassignmentUnit:
    """A split co-assignment unit, not an inferred patient or pHash component."""

    unit_id: str
    group_ids: tuple[str, ...]
    class_name: str | None
    canonical_group_count: int
    raw_source_count: int
    direct_confirmed_candidate_ids: tuple[str, ...]
    quarantine_reason: str

    @property
    def is_quarantined(self) -> bool:
        return bool(self.quarantine_reason)


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp for generated candidate reports."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def configure_logging(level: str) -> None:
    """Configure terminal-only logging without writing beside source data."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def is_within(root: Path, candidate: Path) -> bool:
    """Return whether a resolved candidate remains contained by a resolved root."""
    root = root.resolve()
    candidate = candidate.resolve()
    return candidate == root or root in candidate.parents


def project_relative(path: Path) -> str:
    """Render an artifact path relative to the project when possible."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    """Hash one regular file incrementally."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_metadata(path: Path, *, optional: bool = False) -> JsonDict:
    """Record immutable input metadata without modifying the source artifact."""
    if not path.exists():
        if optional:
            return {"path": project_relative(path), "status": "absent"}
        raise SplitV2InputError(f"Required input artifact does not exist: {path}")
    if path.is_symlink() or not path.is_file():
        raise SplitV2InputError(f"Input artifact must be a regular file: {path}")
    return {
        "path": project_relative(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    """Require a JSON object at a named schema field."""
    if not isinstance(value, Mapping):
        raise SplitV2InputError(f"{field} must be a JSON object.")
    return value


def read_json_object(path: Path, label: str) -> JsonDict:
    """Read a regular JSON object without altering it."""
    if path.is_symlink() or not path.is_file():
        raise SplitV2InputError(f"{label} must be a regular file: {path}")
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict):
        raise SplitV2InputError(f"{label} must contain a JSON object.")
    return payload


def resolve_project_path(path: Path, *, must_exist: bool, directory: bool = False) -> Path:
    """Resolve an input under the repository while rejecting traversal and wrong types."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if not is_within(PROJECT_ROOT, resolved):
        raise SplitV2InputError(f"Path is outside the project: {path}")
    if must_exist:
        expected = resolved.is_dir() if directory else resolved.is_file()
        if not expected:
            noun = "directory" if directory else "file"
            raise SplitV2InputError(f"Required {noun} does not exist: {resolved}")
    return resolved


def reject_symlink_components(path: Path) -> None:
    """Reject any existing lexical path component before a refresh resolves a write target."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    lexical = candidate.absolute()
    try:
        relative = lexical.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exception:
        raise SplitV2InputError(f"Path is outside the project: {path}") from exception
    cursor = PROJECT_ROOT.resolve()
    for part in relative.parts:
        cursor = cursor / part
        try:
            if cursor.is_symlink():
                raise SplitV2InputError(f"Refresh paths must not traverse a symlink: {path}")
        except OSError as exception:
            raise SplitV2InputError(f"Cannot inspect refresh path safely: {path}") from exception


def ensure_sagemaker_runtime() -> None:
    """Apply the established SageMaker boundary before real candidate generation."""
    planner.ensure_sagemaker_runtime()


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse candidate settings without opening any artifact or source image."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate separate, non-activated Leakage-Safe Split v2 candidates from "
            "validated NeuroScope duplicate and integrity-review evidence."
        )
    )
    parser.add_argument("--quality-report", type=Path, default=QUALITY_REPORT_PATH)
    parser.add_argument("--exact-duplicates", type=Path, default=EXACT_DUPLICATES_PATH)
    parser.add_argument("--near-duplicates", type=Path, default=NEAR_DUPLICATES_PATH)
    parser.add_argument("--leakage-report", type=Path, default=LEAKAGE_REPORT_PATH)
    parser.add_argument("--integrity-summary", type=Path, default=INTEGRITY_SUMMARY_PATH)
    parser.add_argument("--decision-ledger", type=Path, default=DECISION_LEDGER_PATH)
    parser.add_argument("--legacy-review-queue", type=Path, default=LEGACY_REVIEW_QUEUE_PATH)
    parser.add_argument("--component-report", type=Path, default=COMPONENT_REPORT_PATH)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--reference-source-manifest", type=Path, default=REFERENCE_SOURCE_MANIFEST_PATH
    )
    parser.add_argument(
        "--reference-split-manifest", type=Path, default=REFERENCE_SPLIT_MANIFEST_PATH
    )
    parser.add_argument("--reference-plan-report", type=Path, default=REFERENCE_PLAN_REPORT_PATH)
    parser.add_argument(
        "--reference-validation-report", type=Path, default=REFERENCE_VALIDATION_REPORT_PATH
    )
    parser.add_argument(
        "--reference-cross-class-review", type=Path, default=REFERENCE_CROSS_CLASS_REVIEW_PATH
    )
    parser.add_argument(
        "--reference-cross-provenance-review",
        type=Path,
        default=REFERENCE_CROSS_PROVENANCE_REVIEW_PATH,
    )
    parser.add_argument(
        "--reference-planned-cross-split-review",
        type=Path,
        default=REFERENCE_PLANNED_CROSS_SPLIT_REVIEW_PATH,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--max-risk-passes",
        type=int,
        default=DEFAULT_MAX_RISK_PASSES,
        help="Maximum bounded direct-pair risk-improvement passes for Strategy B.",
    )
    parser.add_argument(
        "--max-swap-candidates",
        type=int,
        default=DEFAULT_MAX_SWAP_CANDIDATES,
        help="Maximum deterministic compatible swaps considered for one direct pair side.",
    )
    parser.add_argument(
        "--refresh-comparison-html-only",
        action="store_true",
        help=(
            "Refresh only an existing v2 comparison HTML with bounded embedded chart Data URIs. "
            "CSV, JSON, PNG, manifests, decisions, and source images remain unchanged."
        ),
    )
    parser.add_argument(
        "--comparison-html",
        type=Path,
        default=None,
        help="Existing comparison HTML to refresh; defaults below --output-dir.",
    )
    parser.add_argument(
        "--comparison-json",
        type=Path,
        default=None,
        help="Read-only comparison JSON used for an HTML-only refresh.",
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=None,
        help="Read-only comparison CSV used for an HTML-only refresh.",
    )
    parser.add_argument(
        "--max-embedded-figure-bytes",
        type=int,
        default=asset_embedding.DEFAULT_MAX_FIGURE_BYTES,
    )
    parser.add_argument(
        "--max-embedded-total-bytes",
        type=int,
        default=asset_embedding.DEFAULT_MAX_EMBEDDED_TOTAL_BYTES,
    )
    parser.add_argument(
        "--max-image-pixels",
        type=int,
        default=asset_embedding.DEFAULT_MAX_IMAGE_PIXELS,
    )
    parser.add_argument(
        "--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO"
    )
    return parser.parse_args(argv)


def comparison_embedding_options(args: argparse.Namespace) -> asset_embedding.EmbeddingOptions:
    """Build bounded, figure-only embedding options for the v2 comparison page."""
    options = asset_embedding.EmbeddingOptions(
        max_figure_bytes=args.max_embedded_figure_bytes,
        max_total_bytes=args.max_embedded_total_bytes,
        max_image_pixels=args.max_image_pixels,
    )
    try:
        options.validate()
    except asset_embedding.AssetEmbeddingError as exception:
        raise SplitV2InputError(f"Invalid comparison HTML embedding options: {exception}") from exception
    return options


def comparison_paths_from_args(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    """Resolve one coherent v2 comparison bundle for a safe HTML-only refresh.

    A refresh never mixes a same-schema CSV or JSON from another candidate directory.
    Optional path flags exist only to reject accidental mismatches with clear diagnostics.
    """
    reject_symlink_components(args.output_dir)
    raw_output_dir = Path(args.output_dir).expanduser()
    if not raw_output_dir.is_absolute():
        raw_output_dir = PROJECT_ROOT / raw_output_dir
    raw_expected_html = raw_output_dir / COMPARISON_HTML_NAME
    raw_expected_json = raw_output_dir / COMPARISON_JSON_NAME
    raw_expected_csv = raw_output_dir / COMPARISON_CSV_NAME
    for path in (raw_expected_html, raw_expected_json, raw_expected_csv, raw_output_dir / "figures"):
        reject_symlink_components(path)
    for optional_path in (args.comparison_html, args.comparison_json, args.comparison_csv):
        if optional_path is not None:
            reject_symlink_components(optional_path)
    output_dir = resolve_project_path(args.output_dir, must_exist=True, directory=True)
    expected_html = output_dir / COMPARISON_HTML_NAME
    expected_json = output_dir / COMPARISON_JSON_NAME
    expected_csv = output_dir / COMPARISON_CSV_NAME
    if args.comparison_html is not None and resolve_project_path(args.comparison_html, must_exist=True) != expected_html:
        raise SplitV2InputError("--comparison-html must be comparison.html below --output-dir.")
    if args.comparison_json is not None and resolve_project_path(args.comparison_json, must_exist=True) != expected_json:
        raise SplitV2InputError("--comparison-json must be comparison.json below --output-dir.")
    if args.comparison_csv is not None and resolve_project_path(args.comparison_csv, must_exist=True) != expected_csv:
        raise SplitV2InputError("--comparison-csv must be comparison.csv below --output-dir.")
    html_path = resolve_project_path(expected_html, must_exist=True)
    json_path = resolve_project_path(expected_json, must_exist=True)
    csv_path = resolve_project_path(expected_csv, must_exist=True)
    figures_dir = resolve_project_path(output_dir / "figures", must_exist=True, directory=True)
    if not all(is_within(REPORTS_DIR, path) for path in (output_dir, html_path, json_path, csv_path, figures_dir)):
        raise SplitV2InputError("Comparison refresh inputs must remain below reports/.")
    if any(path.is_symlink() for path in (html_path, json_path, csv_path)):
        raise SplitV2InputError("Comparison refresh inputs must be regular non-symlink files.")
    return output_dir, html_path, json_path, csv_path


def validate_arguments(args: argparse.Namespace) -> JsonDict:
    """Validate isolated output safety and all required reference evidence."""
    if args.max_risk_passes < 1:
        raise SplitV2InputError("--max-risk-passes must be at least one.")
    if args.max_swap_candidates < 1:
        raise SplitV2InputError("--max-swap-candidates must be at least one.")

    required_files = {
        "quality": args.quality_report,
        "exact": args.exact_duplicates,
        "near": args.near_duplicates,
        "leakage": args.leakage_report,
        "integrity_summary": args.integrity_summary,
        "reference_source_manifest": args.reference_source_manifest,
        "reference_split_manifest": args.reference_split_manifest,
        "reference_plan_report": args.reference_plan_report,
        "reference_validation_report": args.reference_validation_report,
        "reference_cross_class_review": args.reference_cross_class_review,
        "reference_cross_provenance_review": args.reference_cross_provenance_review,
        "reference_planned_cross_split_review": args.reference_planned_cross_split_review,
    }
    paths: JsonDict = {
        key: resolve_project_path(value, must_exist=True) for key, value in required_files.items()
    }
    paths["data_root"] = resolve_project_path(args.data_root, must_exist=True, directory=True)
    for key, value in {
        "decision_ledger": args.decision_ledger,
        "legacy_review_queue": args.legacy_review_queue,
        "component_report": args.component_report,
    }.items():
        resolved = resolve_project_path(value, must_exist=False)
        if resolved.exists() and (resolved.is_symlink() or not resolved.is_file()):
            raise SplitV2InputError(f"Optional input must be a regular file when present: {resolved}")
        paths[key] = resolved

    output_dir = resolve_project_path(args.output_dir, must_exist=False)
    if not is_within(REPORTS_DIR, output_dir):
        raise SplitV2InputError("The v2 candidate output directory must remain below reports/.")
    if output_dir.exists():
        raise SplitV2InputError(
            "Refusing to overwrite an existing v2 candidate directory. Choose a new versioned "
            f"--output-dir after reviewing it: {project_relative(output_dir)}"
        )
    paths["output_dir"] = output_dir
    return paths


def source_artifact_snapshot(data_root: Path) -> SourceArtifactSnapshot:
    """Fingerprint every regular source artifact so writes can be ruled out before publish.

    The generator only reads data, but a before/after content fingerprint catches accidental
    edits or external mutation while planning. Symlinks are rejected so a snapshot cannot
    silently follow content outside the approved source root.
    """
    root = data_root.resolve()
    records: list[tuple[str, int, str]] = []
    for directory_name, directory_names, file_names in os.walk(root, followlinks=False):
        directory = Path(directory_name)
        safe_directories: list[str] = []
        for name in sorted(directory_names):
            candidate = directory / name
            if candidate.is_symlink():
                raise SplitV2InputError(f"Source tree contains a symlinked directory: {candidate}")
            safe_directories.append(name)
        directory_names[:] = safe_directories
        for name in sorted(file_names):
            candidate = directory / name
            mode = os.lstat(candidate).st_mode
            if stat.S_ISLNK(mode):
                raise SplitV2InputError(f"Source tree contains a symlinked artifact: {candidate}")
            if not stat.S_ISREG(mode):
                raise SplitV2InputError(f"Source tree contains a non-regular artifact: {candidate}")
            relative = candidate.relative_to(root).as_posix()
            records.append((relative, candidate.stat().st_size, sha256_file(candidate)))
    records.sort()
    fingerprint = hashlib.sha256()
    for relative, size, digest in records:
        fingerprint.update(f"{relative}\t{size}\t{digest}\n".encode("utf-8"))
    return SourceArtifactSnapshot(tuple(records), fingerprint.hexdigest())


def _seeded_key(seed: int, *parts: str) -> str:
    """Return a stable seed-sensitive ordering key without shared global PRNG state."""
    payload = ":".join((str(seed), *parts)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _stable_unit_id(group_ids: Iterable[str]) -> str:
    """Create a durable ID for co-assignment constraints, not an identity assertion."""
    material = "\n".join(sorted(group_ids)).encode("utf-8")
    return "coassignment_" + hashlib.sha256(material).hexdigest()[:20]


def _coassignment_union_find(group_ids: Iterable[str]) -> tuple[dict[str, str], Any]:
    """Return a deterministic direct-constraint union operation over exact group IDs."""
    parent = {group_id: group_id for group_id in group_ids}

    def find(group_id: str) -> str:
        root = parent[group_id]
        if root != group_id:
            parent[group_id] = find(root)
        return parent[group_id]

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            parent[right_root] = left_root
        else:
            parent[left_root] = right_root

    return parent, (find, union)


def load_base_evidence(paths: Mapping[str, Path]) -> JsonDict:
    """Reuse validated audit artifacts and rebuild only the source inventory check.

    This never recomputes pHash candidate discovery. The source inventory is re-read to
    confirm that the manifests being proposed still match the verified image paths and
    decoded-pixel SHA-256 evidence.
    """
    quality_payload = planner.read_json_object(paths["quality"], "classification quality report")
    leakage_payload = planner.read_json_object(paths["leakage"], "leakage analysis report")
    planner.validate_leakage_provenance(
        leakage_payload, paths["quality"], paths["exact"], paths["near"]
    )
    quality = planner.quality_info(quality_payload)
    if not quality["near"].get("candidate_search_complete"):
        raise SplitV2InputError(
            "The pHash candidate search is incomplete. A leakage-risk candidate cannot be "
            "evaluated safely from incomplete unresolved-relationship evidence."
        )
    exact_rows = planner.read_csv_rows(
        paths["exact"], planner.REQUIRED_EXACT_COLUMNS, "exact_duplicates.csv"
    )
    near_rows = planner.read_csv_rows(
        paths["near"], planner.REQUIRED_NEAR_COLUMNS, "near_duplicates.csv"
    )
    exact_by_hash = planner.parse_exact_groups(exact_rows)
    near_candidates = planner.parse_near_candidates(near_rows)
    exact_evidence = planner.validate_exact_evidence(quality, leakage_payload, exact_by_hash)
    expected_near = quality["near"]
    checks = {
        "candidate_count": len(near_candidates),
        "train_test_candidate_count": sum(
            bool(candidate["provenance_cross_split"]) for candidate in near_candidates
        ),
        "cross_class_candidate_count": sum(
            bool(candidate["cross_class"]) for candidate in near_candidates
        ),
    }
    for field, calculated in checks.items():
        expected = expected_near.get(field)
        if isinstance(expected, bool) or not isinstance(expected, int) or expected != calculated:
            raise SplitV2InputError(
                f"classification_quality_report.json near_duplicates.{field} does not match "
                "the validated Near Duplicate CSV."
            )

    images = planner.inventory_source_images(paths["data_root"], quality["maximum_decoded_pixels"])
    groups = planner.validate_inventory(images, quality, exact_by_hash)
    expected_group_count = quality["total_images"] - exact_evidence["additional_image_count"]
    if len(groups) != expected_group_count:
        raise SplitV2InputError(
            f"Canonical exact-group count is {len(groups)}, expected {expected_group_count}."
        )
    groups_by_id = {group.group_id: group for group in groups}
    groups_by_hash = {group.pixel_sha256: group for group in groups}
    sources_by_path = {image.relative_path: image for image in images}
    if len(groups_by_id) != len(groups) or len(groups_by_hash) != len(groups):
        raise SplitV2InputError("Canonical exact-group identifiers or decoded hashes are not unique.")
    return {
        "quality_payload": quality_payload,
        "leakage_payload": leakage_payload,
        "quality": quality,
        "exact_by_hash": exact_by_hash,
        "near_candidates": near_candidates,
        "exact_evidence": exact_evidence,
        "images": images,
        "sources_by_path": sources_by_path,
        "groups": groups,
        "groups_by_id": groups_by_id,
        "groups_by_hash": groups_by_hash,
    }


def reference_plan_paths(paths: Mapping[str, Path]) -> JsonDict:
    """Map explicit immutable reference-plan paths to the established enrichment contract."""
    return {
        "quality": paths["quality"],
        "exact": paths["exact"],
        "near": paths["near"],
        "leakage": paths["leakage"],
        "source_manifest": paths["reference_source_manifest"],
        "split_manifest": paths["reference_split_manifest"],
        "plan_report": paths["reference_plan_report"],
        "validation_report": paths["reference_validation_report"],
        "cross_class_review": paths["reference_cross_class_review"],
        "cross_provenance_review": paths["reference_cross_provenance_review"],
        "planned_cross_split_review": paths["reference_planned_cross_split_review"],
    }


def validate_reference_plan(
    paths: Mapping[str, Path], sources_by_path: Mapping[str, planner.SourceImage], groups: Sequence[planner.CanonicalGroup]
) -> JsonDict:
    """Verify the existing validated split read-only and map its assignments by exact group."""
    try:
        enrichment = near_review.validate_plan_enrichment(reference_plan_paths(paths))
    except near_review.ReviewInputError as exception:
        raise SplitV2InputError(
            "The existing validated split cannot be compared safely: " + str(exception)
        ) from exception
    reference_sources = enrichment["source_by_path"]
    if set(reference_sources) != set(sources_by_path):
        missing = sorted(set(sources_by_path) - set(reference_sources))
        extra = sorted(set(reference_sources) - set(sources_by_path))
        raise SplitV2InputError(
            "The existing validated source manifest does not cover the current source inventory "
            f"exactly (missing={len(missing)}, extra={len(extra)})."
        )
    for path, source in sources_by_path.items():
        reference = reference_sources[path]
        if any(
            (
                reference["pixel_sha256"] != source.pixel_sha256,
                reference["class_name"] != source.class_name,
                reference["source_provenance"] != source.provenance_split,
            )
        ):
            raise SplitV2InputError(
                "The existing validated source manifest no longer matches current source evidence: "
                f"{path}"
            )
    group_assignments: dict[str, str] = {}
    for group in groups:
        group_splits = {reference_sources[path]["proposed_split"] for path in group.member_paths}
        if len(group_splits) != 1:
            raise SplitV2InputError(
                f"Existing validated split assigns exact group {group.group_id} to multiple splits."
            )
        group_assignments[group.group_id] = next(iter(group_splits))
    return {
        "plan_enrichment": enrichment,
        "group_assignments": group_assignments,
        "input_metadata": {
            "source_manifest": artifact_metadata(paths["reference_source_manifest"]),
            "split_manifest": artifact_metadata(paths["reference_split_manifest"]),
            "plan_report": artifact_metadata(paths["reference_plan_report"]),
            "validation_report": artifact_metadata(paths["reference_validation_report"]),
            "cross_class_review": artifact_metadata(paths["reference_cross_class_review"]),
            "cross_provenance_review": artifact_metadata(paths["reference_cross_provenance_review"]),
            "planned_cross_split_review": artifact_metadata(
                paths["reference_planned_cross_split_review"]
            ),
        },
    }


def integrity_paths(paths: Mapping[str, Path]) -> JsonDict:
    """Build the read-only path mapping required by the existing integrity reviewer."""
    return {
        **reference_plan_paths(paths),
        "legacy_queue": paths["legacy_review_queue"],
        "component_report": paths["component_report"],
        "decision_ledger": paths["decision_ledger"],
    }


def _metadata_matches(actual: Any, expected: Mapping[str, Any]) -> bool:
    """Compare required immutable metadata fields while allowing portable path strings."""
    return isinstance(actual, Mapping) and all(actual.get(key) == value for key, value in expected.items() if key != "path")


def _record_candidate_state(
    states: dict[str, JsonDict], record: Mapping[str, Any], state: str
) -> None:
    """Add a state from an integrity summary without choosing between contradictory evidence."""
    if record.get("subject_type") != "candidate":
        return
    candidate_id = record.get("subject_id")
    if not isinstance(candidate_id, str) or candidate_id not in states:
        raise SplitV2InputError("Integrity summary references an unknown candidate decision subject.")
    previous = states[candidate_id]["decision_state"]
    if previous != "pending" and previous != state:
        raise SplitV2InputError(
            f"Integrity summary has contradictory final states for candidate {candidate_id}."
        )
    states[candidate_id]["decision_state"] = state
    states[candidate_id]["decision_sources"] = list(record.get("decision_sources", []))
    states[candidate_id]["event_ids"] = list(record.get("event_ids", []))
    states[candidate_id]["evidence_references"] = list(record.get("evidence_references", []))


def extract_candidate_decisions(summary: Mapping[str, Any]) -> dict[str, JsonDict]:
    """Extract direct candidate states and integrity priorities from a validated summary.

    Component decisions are deliberately ignored as pair constraints because a component
    decision does not establish transitive image identity among component members.
    """
    automatic = require_mapping(summary.get("automatic_candidates"), "automatic_candidates")
    raw_candidates = automatic.get("candidates")
    if not isinstance(raw_candidates, list):
        raise SplitV2InputError("Integrity summary automatic_candidates.candidates must be a list.")
    states: dict[str, JsonDict] = {}
    for record in raw_candidates:
        if not isinstance(record, Mapping):
            raise SplitV2InputError("Integrity summary candidate entries must be objects.")
        candidate_id = record.get("candidate_id")
        priority = record.get("integrity_priority")
        if (
            not isinstance(candidate_id, str)
            or not candidate_id
            or candidate_id in states
            or priority not in RISK_WEIGHTS
        ):
            raise SplitV2InputError("Integrity summary candidate IDs or priorities are invalid.")
        states[candidate_id] = {
            "decision_state": "pending",
            "integrity_priority": priority,
            "decision_sources": [],
            "event_ids": [],
            "evidence_references": [],
        }

    confirmed = require_mapping(summary.get("human_confirmed_findings"), "human_confirmed_findings")
    for key, state in (
        ("confirmed_same_image_variants", "same_image_variant"),
        ("confirmed_distinct_images", "distinct_images"),
    ):
        records = confirmed.get(key, [])
        if not isinstance(records, list):
            raise SplitV2InputError(f"Integrity summary {key} must be a list.")
        for record in records:
            if not isinstance(record, Mapping):
                raise SplitV2InputError(f"Integrity summary {key} contains a non-object record.")
            _record_candidate_state(states, record, state)

    unresolved = require_mapping(summary.get("unresolved_cases"), "unresolved_cases")
    for key, state in (
        ("pending_review", "pending"),
        ("human_assessed_likely_related_requires_follow_up", "likely_related"),
        ("human_uncertain", "uncertain"),
        ("conflicting_human_decisions", "conflicting_human_decisions"),
    ):
        records = unresolved.get(key, [])
        if not isinstance(records, list):
            raise SplitV2InputError(f"Integrity summary {key} must be a list.")
        for record in records:
            if not isinstance(record, Mapping):
                raise SplitV2InputError(f"Integrity summary {key} contains a non-object record.")
            _record_candidate_state(states, record, state)

    invalid = {
        state["decision_state"]
        for state in states.values()
        if state["decision_state"] not in UNRESOLVED_DECISION_STATES | FINAL_DIRECT_CANDIDATE_STATES
    }
    if invalid:
        raise SplitV2InputError("Integrity summary contains unsupported candidate decision states.")
    return states


def validate_integrity_summary_snapshot(
    provided: Mapping[str, Any], fresh: Mapping[str, Any], paths: Mapping[str, Path]
) -> dict[str, JsonDict]:
    """Require the stored integrity summary and current decision sources to agree.

    A fresh in-memory build is used only to detect stale human decisions or stale plan
    enrichment. It does not rerun the expensive pHash duplicate search and writes nothing.
    """
    if provided.get("schema_version") != "1.0":
        raise SplitV2InputError("data_integrity_summary.json must use schema_version 1.0.")
    provenance = require_mapping(provided.get("provenance"), "integrity summary provenance")
    if provenance.get("base_artifact_provenance_validation") != "passed":
        raise SplitV2InputError("data_integrity_summary.json lacks passed base-artifact provenance.")
    if provenance.get("plan_enrichment_status") != "validated":
        raise SplitV2InputError(
            "data_integrity_summary.json does not contain a validated existing split assessment."
        )
    metadata = require_mapping(provenance.get("input_artifact_metadata"), "integrity input metadata")
    expected_paths = {
        "quality_report": paths["quality"],
        "exact_duplicates_csv": paths["exact"],
        "near_duplicates_csv": paths["near"],
        "leakage_report": paths["leakage"],
    }
    for key, path in expected_paths.items():
        if not _metadata_matches(metadata.get(key), artifact_metadata(path)):
            raise SplitV2InputError(
                f"data_integrity_summary.json does not match current {key} provenance."
            )

    provided_states = extract_candidate_decisions(provided)
    fresh_states = extract_candidate_decisions(fresh)
    if set(provided_states) != set(fresh_states):
        raise SplitV2InputError(
            "data_integrity_summary.json candidate catalog differs from current validated evidence. "
            "Refresh the integrity summary before generating v2."
        )
    for candidate_id in sorted(fresh_states):
        comparable = ("decision_state", "integrity_priority")
        if any(provided_states[candidate_id][field] != fresh_states[candidate_id][field] for field in comparable):
            raise SplitV2InputError(
                "data_integrity_summary.json is stale relative to current human decisions or "
                f"validated split evidence for {candidate_id}. Refresh it before generating v2."
            )

    provided_counts = require_mapping(provided.get("summary_counts"), "integrity summary counts")
    fresh_counts = require_mapping(fresh.get("summary_counts"), "fresh integrity summary counts")
    for field in (
        "total_near_candidates",
        "cross_class_candidates",
        "confirmed_same_image_variants",
        "confirmed_distinct_images",
        "likely_related",
        "uncertain",
        "conflicting_human_decisions",
        "validated_planned_cross_split_candidates",
        "potential_train_validation_test_leakage_risks",
    ):
        if provided_counts.get(field) != fresh_counts.get(field):
            raise SplitV2InputError(
                f"data_integrity_summary.json {field} differs from current integrity evidence."
            )
    provided_safety = require_mapping(
        provided.get("split_safety_assessment"), "integrity split safety assessment"
    )
    fresh_safety = require_mapping(
        fresh.get("split_safety_assessment"), "fresh integrity split safety assessment"
    )
    provided_risks = require_mapping(
        provided_safety.get("potential_train_validation_test_leakage_risks"),
        "integrity planned leakage risks",
    )
    fresh_risks = require_mapping(
        fresh_safety.get("potential_train_validation_test_leakage_risks"),
        "fresh integrity planned leakage risks",
    )
    for field in ("candidate_count", "component_count", "exact_group_count"):
        if provided_risks.get(field) != fresh_risks.get(field):
            raise SplitV2InputError(
                "data_integrity_summary.json planned leakage-risk counts differ from the "
                f"current validated reference plan ({field})."
            )
    return fresh_states


def build_current_integrity_summary(paths: Mapping[str, Path]) -> JsonDict:
    """Reconcile decision evidence with the immutable validated reference plan in memory."""
    try:
        return integrity.build_integrity_review(
            integrity_paths(paths),
            allow_missing_plan=False,
            decision_ledger_path=paths["decision_ledger"],
            legacy_queue_path=paths["legacy_review_queue"],
        )
    except (
        integrity.DataIntegrityReviewError,
        near_review.ReviewInputError,
        ValueError,
        OSError,
        json.JSONDecodeError,
        csv.Error,
    ) as exception:
        raise SplitV2InputError(
            "Current integrity evidence could not be reconciled read-only: " + str(exception)
        ) from exception


def build_direct_candidate_records(
    near_candidates: Iterable[Mapping[str, Any]],
    states: Mapping[str, Mapping[str, Any]],
    groups_by_hash: Mapping[str, planner.CanonicalGroup],
    sources_by_path: Mapping[str, planner.SourceImage],
) -> list[JsonDict]:
    """Attach direct exact-group endpoints and human decision state to pHash candidates."""
    records: list[JsonDict] = []
    seen: set[str] = set()
    for candidate in near_candidates:
        candidate_id = str(candidate["candidate_id"])
        if candidate_id in seen or candidate_id not in states:
            raise SplitV2InputError(f"Near candidate lacks one validated integrity state: {candidate_id}")
        seen.add(candidate_id)
        left_path, right_path = candidate["path_a"], candidate["path_b"]
        left_source = sources_by_path.get(left_path)
        right_source = sources_by_path.get(right_path)
        left_group = groups_by_hash.get(candidate["pixel_sha256_a"])
        right_group = groups_by_hash.get(candidate["pixel_sha256_b"])
        if left_source is None or right_source is None or left_group is None or right_group is None:
            raise SplitV2InputError(
                f"Near candidate {candidate_id} endpoint is absent from the current source inventory."
            )
        if any(
            (
                left_source.pixel_sha256 != candidate["pixel_sha256_a"],
                right_source.pixel_sha256 != candidate["pixel_sha256_b"],
                left_source.class_name != candidate["class_a"],
                right_source.class_name != candidate["class_b"],
                left_source.provenance_split != candidate["split_a"],
                right_source.provenance_split != candidate["split_b"],
            )
        ):
            raise SplitV2InputError(
                f"Near candidate {candidate_id} no longer matches current source inventory evidence."
            )
        state = states[candidate_id]
        records.append(
            {
                "candidate_id": candidate_id,
                "image_a_path": left_path,
                "image_b_path": right_path,
                "class_a": candidate["class_a"],
                "class_b": candidate["class_b"],
                "source_provenance_a": candidate["split_a"],
                "source_provenance_b": candidate["split_b"],
                "group_id_a": left_group.group_id,
                "group_id_b": right_group.group_id,
                "pixel_sha256_a": candidate["pixel_sha256_a"],
                "pixel_sha256_b": candidate["pixel_sha256_b"],
                "hamming_distance": candidate["hamming_distance"],
                "similarity": candidate["similarity"],
                "cross_class": bool(candidate["cross_class"]),
                "source_provenance_cross_split": bool(candidate["provenance_cross_split"]),
                "decision_state": state["decision_state"],
                "integrity_priority": state["integrity_priority"],
                "risk_weight": RISK_WEIGHTS[state["integrity_priority"]],
                "decision_sources": list(state["decision_sources"]),
                "event_ids": list(state["event_ids"]),
                "evidence_references": list(state["evidence_references"]),
            }
        )
    if set(states) != seen:
        missing = sorted(set(states) - seen)
        raise SplitV2InputError(
            "Integrity summary contains candidates absent from near_duplicates.csv: " + ", ".join(missing[:5])
        )
    return sorted(records, key=lambda record: record["candidate_id"])


def build_coassignment_units(
    groups: Sequence[planner.CanonicalGroup], candidate_records: Iterable[Mapping[str, Any]]
) -> tuple[dict[str, CoassignmentUnit], dict[str, str]]:
    """Build hard split co-assignment units from exact groups and direct human decisions.

    Only direct `same_image_variant` candidate decisions produce a hard relationship.
    Unresolved pHash rows and component connectivity do not union groups. A multi-hop
    co-assignment result merely enforces every direct pair's same-split constraint; it is
    not emitted as a claim that all members share one image identity or patient.
    """
    groups_by_id = {group.group_id: group for group in groups}
    parent, operations = _coassignment_union_find(groups_by_id)
    find, union = operations
    confirmed_records: list[Mapping[str, Any]] = []
    for candidate in candidate_records:
        if candidate["decision_state"] != "same_image_variant":
            continue
        left, right = candidate["group_id_a"], candidate["group_id_b"]
        if left not in groups_by_id or right not in groups_by_id:
            raise SplitV2InputError("Confirmed same-image candidate references an unknown exact group.")
        union(left, right)
        confirmed_records.append(candidate)

    grouped_ids: dict[str, list[str]] = defaultdict(list)
    for group_id in groups_by_id:
        grouped_ids[find(group_id)].append(group_id)
    direct_ids_by_root: dict[str, list[str]] = defaultdict(list)
    for candidate in confirmed_records:
        left_root = find(candidate["group_id_a"])
        right_root = find(candidate["group_id_b"])
        if left_root != right_root:
            raise SplitV2InputError("Direct same-image co-assignment union is inconsistent.")
        direct_ids_by_root[left_root].append(candidate["candidate_id"])

    units: dict[str, CoassignmentUnit] = {}
    group_to_unit: dict[str, str] = {}
    for root, member_ids in sorted(grouped_ids.items()):
        group_ids = tuple(sorted(member_ids))
        members = [groups_by_id[group_id] for group_id in group_ids]
        classes = {group.class_name for group in members}
        direct_ids = tuple(sorted(direct_ids_by_root.get(root, [])))
        quarantine_reason = (
            "confirmed_same_image_variant_cross_class_label_conflict"
            if len(classes) > 1
            else ""
        )
        unit = CoassignmentUnit(
            unit_id=_stable_unit_id(group_ids),
            group_ids=group_ids,
            class_name=next(iter(classes)) if len(classes) == 1 else None,
            canonical_group_count=len(group_ids),
            raw_source_count=sum(group.member_count for group in members),
            direct_confirmed_candidate_ids=direct_ids,
            quarantine_reason=quarantine_reason,
        )
        if unit.unit_id in units:
            raise SplitV2InputError("Co-assignment unit ID collision.")
        units[unit.unit_id] = unit
        for group_id in group_ids:
            group_to_unit[group_id] = unit.unit_id
    if set(group_to_unit) != set(groups_by_id):
        raise SplitV2InputError("Every exact group must belong to one v2 co-assignment unit.")
    return units, group_to_unit


def split_targets_for_units(
    groups: Sequence[planner.CanonicalGroup],
    units: Mapping[str, CoassignmentUnit],
    group_to_unit: Mapping[str, str],
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """Derive 70/15/15 canonical-group targets after only conflict quarantines."""
    included_groups = [
        group for group in groups if not units[group_to_unit[group.group_id]].is_quarantined
    ]
    if not included_groups:
        raise SplitV2InputError("All canonical groups are quarantined; no candidate split can be proposed.")
    class_counts = Counter(group.class_name for group in included_groups)
    global_targets = planner.apportion_global_targets(len(included_groups))
    class_targets = planner.apportion_class_targets(dict(class_counts), global_targets)
    return global_targets, class_targets


def assign_units_group_based(
    units: Mapping[str, CoassignmentUnit],
    class_targets: Mapping[str, Mapping[str, int]],
    *,
    seed: int,
    strategy_id: str,
) -> dict[str, str]:
    """Deterministically allocate hard co-assignment units near their class targets.

    Units may contain multiple canonical exact groups because of direct human-confirmed
    relationships. Exact target equality is preserved whenever unit sizes permit it;
    deviations are measured rather than hidden when indivisible unit weights make exact
    apportionment impossible.
    """
    by_class: dict[str, list[CoassignmentUnit]] = defaultdict(list)
    assignments: dict[str, str] = {}
    for unit in units.values():
        if unit.is_quarantined:
            assignments[unit.unit_id] = QUARANTINE_SPLIT
            continue
        if not unit.class_name or unit.class_name not in class_targets:
            raise SplitV2InputError("A non-quarantined unit lacks a valid class target.")
        by_class[unit.class_name].append(unit)

    if set(by_class) != set(class_targets):
        raise SplitV2InputError("Candidate unit classes do not match computed class targets.")
    for class_name, class_units in by_class.items():
        target = class_targets[class_name]
        if sum(unit.canonical_group_count for unit in class_units) != sum(target.values()):
            raise SplitV2InputError(f"Co-assignment unit weights do not cover class {class_name}.")
        current = {split: 0 for split in SPLITS}
        ordered = sorted(
            class_units,
            key=lambda unit: (
                -unit.canonical_group_count,
                _seeded_key(seed, strategy_id, class_name, unit.unit_id),
                unit.unit_id,
            ),
        )
        for unit in ordered:
            options: list[tuple[tuple[int, int, int, int], str]] = []
            for split in SPLITS:
                proposed = dict(current)
                proposed[split] += unit.canonical_group_count
                overflow = sum(max(0, proposed[name] - target[name]) for name in SPLITS)
                l1_deviation = sum(abs(proposed[name] - target[name]) for name in SPLITS)
                remaining_before = target[split] - current[split]
                options.append(
                    (
                        (overflow, l1_deviation, -remaining_before, planner.SPLIT_TIE_ORDER[split]),
                        split,
                    )
                )
            _, selected = min(options)
            assignments[unit.unit_id] = selected
            current[selected] += unit.canonical_group_count
    if set(assignments) != set(units):
        raise SplitV2InputError("Every v2 co-assignment unit must receive one bucket.")
    return assignments


def group_assignments_from_units(
    groups: Iterable[planner.CanonicalGroup],
    group_to_unit: Mapping[str, str],
    unit_assignments: Mapping[str, str],
) -> dict[str, str]:
    """Project one co-assignment assignment back onto every canonical exact group."""
    result: dict[str, str] = {}
    for group in groups:
        unit_id = group_to_unit[group.group_id]
        assignment = unit_assignments.get(unit_id)
        if assignment not in ALL_ASSIGNMENT_BUCKETS:
            raise SplitV2InputError(f"Group {group.group_id} has no valid assignment bucket.")
        result[group.group_id] = assignment
    return result


def _unit_class_counts(
    units: Mapping[str, CoassignmentUnit], assignments: Mapping[str, str]
) -> dict[str, dict[str, int]]:
    """Count included canonical groups by class and split from unit assignments."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {split: 0 for split in SPLITS})
    for unit_id, unit in units.items():
        split = assignments[unit_id]
        if split not in SPLITS:
            continue
        if not unit.class_name:
            raise SplitV2InputError("An included co-assignment unit lacks a class.")
        counts[unit.class_name][split] += unit.canonical_group_count
    return {class_name: dict(values) for class_name, values in counts.items()}


def _class_l1_deviation(
    class_counts: Mapping[str, Mapping[str, int]], class_targets: Mapping[str, Mapping[str, int]]
) -> dict[str, int]:
    """Measure canonical-group target deviation separately for every class."""
    return {
        class_name: sum(
            abs(class_counts.get(class_name, {}).get(split, 0) - class_targets[class_name][split])
            for split in SPLITS
        )
        for class_name in class_targets
    }


def _placement_for_relation(
    relation: Mapping[str, Any], group_assignments: Mapping[str, str]
) -> str:
    """Classify a direct relationship without inferring any new relationship."""
    left = group_assignments[relation["group_id_a"]]
    right = group_assignments[relation["group_id_b"]]
    if QUARANTINE_SPLIT in {left, right}:
        return "quarantine_involved"
    if left == right:
        return "within_candidate_split"
    return "cross_candidate_split"


def _weighted_cross_risk(
    relation: Mapping[str, Any], unit_assignments: Mapping[str, str]
) -> int:
    """Return one direct unresolved pair's weighted cross-split cost."""
    if relation["decision_state"] not in UNRESOLVED_DECISION_STATES:
        return 0
    left = unit_assignments[relation["assignment_unit_a"]]
    right = unit_assignments[relation["assignment_unit_b"]]
    return int(relation["risk_weight"]) if left in SPLITS and right in SPLITS and left != right else 0


def _risk_delta(
    incident_by_unit: Mapping[str, Sequence[Mapping[str, Any]]],
    unit_assignments: Mapping[str, str],
    changes: Mapping[str, str],
) -> tuple[int, list[str]]:
    """Compute a local direct-pair risk delta for a prospective unit operation."""
    affected: dict[str, Mapping[str, Any]] = {}
    for unit_id in changes:
        for relation in incident_by_unit.get(unit_id, []):
            affected[relation["candidate_id"]] = relation
    old_cost = sum(_weighted_cross_risk(relation, unit_assignments) for relation in affected.values())
    projected = dict(unit_assignments)
    projected.update(changes)
    new_cost = sum(_weighted_cross_risk(relation, projected) for relation in affected.values())
    return new_cost - old_cost, sorted(affected)


def _counts_after_changes(
    current_counts: Mapping[str, Mapping[str, int]],
    units: Mapping[str, CoassignmentUnit],
    assignments: Mapping[str, str],
    changes: Mapping[str, str],
) -> dict[str, dict[str, int]]:
    """Apply a small prospective operation to class counts without mutating the input map."""
    projected = {class_name: dict(values) for class_name, values in current_counts.items()}
    for unit_id, new_split in changes.items():
        unit = units[unit_id]
        old_split = assignments[unit_id]
        if old_split == new_split:
            continue
        if not unit.class_name:
            raise SplitV2InputError("A mutable risk-aware unit lacks a class.")
        class_counts = projected.setdefault(unit.class_name, {split: 0 for split in SPLITS})
        if old_split in SPLITS:
            class_counts[old_split] -= unit.canonical_group_count
        if new_split in SPLITS:
            class_counts[new_split] += unit.canonical_group_count
    return projected


def _within_balance_budget(
    projected_counts: Mapping[str, Mapping[str, int]],
    class_targets: Mapping[str, Mapping[str, int]],
    baseline_deviation: Mapping[str, int],
    affected_classes: Iterable[str],
) -> bool:
    """Keep Strategy B's per-class balance no worse than Strategy A's baseline."""
    for class_name in set(affected_classes):
        deviation = sum(
            abs(projected_counts.get(class_name, {}).get(split, 0) - class_targets[class_name][split])
            for split in SPLITS
        )
        if deviation > baseline_deviation[class_name]:
            return False
    return True


def _risk_operation_candidates(
    relation: Mapping[str, Any],
    units: Mapping[str, CoassignmentUnit],
    assignments: Mapping[str, str],
    units_by_class: Mapping[str, Sequence[str]],
    *,
    seed: int,
    pass_index: int,
    max_swap_candidates: int,
) -> list[JsonDict]:
    """Offer bounded, deterministic direct-pair move/swap operations.

    Every operation moves complete hard co-assignment units. It only originates from a
    currently cross-split *direct* unresolved relation. No graph component or unobserved
    transitive edge is introduced.
    """
    operations: list[JsonDict] = []
    for side, other_side in (("a", "b"), ("b", "a")):
        unit_id = relation[f"assignment_unit_{side}"]
        other_unit_id = relation[f"assignment_unit_{other_side}"]
        source_split = assignments[unit_id]
        target_split = assignments[other_unit_id]
        unit = units[unit_id]
        if source_split not in SPLITS or target_split not in SPLITS or source_split == target_split:
            continue
        if unit.is_quarantined or not unit.class_name:
            continue
        operations.append(
            {
                "kind": "move",
                "changes": {unit_id: target_split},
                "operation_key": f"move:{unit_id}:{target_split}",
            }
        )
        peers = [
            peer_id
            for peer_id in units_by_class[unit.class_name]
            if peer_id not in {unit_id, other_unit_id}
            and assignments[peer_id] == target_split
            and not units[peer_id].is_quarantined
        ]
        peers.sort(
            key=lambda peer_id: (
                _seeded_key(
                    seed,
                    STRATEGY_B,
                    str(pass_index),
                    relation["candidate_id"],
                    side,
                    peer_id,
                ),
                peer_id,
            )
        )
        for peer_id in peers[:max_swap_candidates]:
            operations.append(
                {
                    "kind": "swap",
                    "changes": {unit_id: target_split, peer_id: source_split},
                    "operation_key": f"swap:{unit_id}:{peer_id}:{source_split}:{target_split}",
                }
            )
    return operations


def improve_direct_pair_risk(
    base_assignments: Mapping[str, str],
    units: Mapping[str, CoassignmentUnit],
    relations: Iterable[Mapping[str, Any]],
    class_targets: Mapping[str, Mapping[str, int]],
    *,
    seed: int,
    max_passes: int,
    max_swap_candidates: int,
) -> tuple[dict[str, str], list[JsonDict], JsonDict]:
    """Use a bounded local search to reduce direct unresolved cross-split risk.

    Strategy B treats each unresolved pHash row as an independent soft-risk term. It does
    not union candidate endpoints, infer identity, infer patients, or create transitive
    pHash constraints. Its operations are accepted only if direct weighted cross-split risk
    falls and class-target deviation never exceeds Strategy A's deviation.
    """
    assignments = dict(base_assignments)
    if set(assignments) != set(units):
        raise SplitV2InputError("Risk-aware optimization does not cover every co-assignment unit.")
    for assignment in assignments.values():
        if assignment not in ALL_ASSIGNMENT_BUCKETS:
            raise SplitV2InputError("Risk-aware optimization received an invalid bucket.")

    unresolved = [
        dict(relation)
        for relation in relations
        if relation["decision_state"] in UNRESOLVED_DECISION_STATES
    ]
    incident_by_unit: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for relation in unresolved:
        for unit_id in {relation["assignment_unit_a"], relation["assignment_unit_b"]}:
            incident_by_unit[unit_id].append(relation)
    units_by_class: dict[str, list[str]] = defaultdict(list)
    for unit_id, unit in units.items():
        if not unit.is_quarantined and unit.class_name:
            units_by_class[unit.class_name].append(unit_id)
    for unit_ids in units_by_class.values():
        unit_ids.sort()

    current_counts = _unit_class_counts(units, assignments)
    baseline_deviation = _class_l1_deviation(current_counts, class_targets)
    ranked = sorted(
        unresolved,
        key=lambda relation: (
            -int(relation["risk_weight"]),
            int(relation["hamming_distance"]),
            relation["candidate_id"],
        ),
    )
    initial_risk = sum(_weighted_cross_risk(relation, assignments) for relation in unresolved)
    logs: list[JsonDict] = []
    completed_passes = 0
    for pass_index in range(max_passes):
        completed_passes = pass_index + 1
        changed = False
        for relation in ranked:
            if _weighted_cross_risk(relation, assignments) == 0:
                continue
            best: tuple[int, str, JsonDict, dict[str, dict[str, int]], list[str]] | None = None
            for operation in _risk_operation_candidates(
                relation,
                units,
                assignments,
                units_by_class,
                seed=seed,
                pass_index=pass_index,
                max_swap_candidates=max_swap_candidates,
            ):
                changes = operation["changes"]
                projected_counts = _counts_after_changes(
                    current_counts, units, assignments, changes
                )
                affected_classes = [units[unit_id].class_name for unit_id in changes]
                if not _within_balance_budget(
                    projected_counts,
                    class_targets,
                    baseline_deviation,
                    [class_name for class_name in affected_classes if class_name],
                ):
                    continue
                risk_delta, affected_candidate_ids = _risk_delta(
                    incident_by_unit, assignments, changes
                )
                if risk_delta >= 0:
                    continue
                candidate = (
                    risk_delta,
                    operation["operation_key"],
                    operation,
                    projected_counts,
                    affected_candidate_ids,
                )
                if best is None or candidate[:2] < best[:2]:
                    best = candidate
            if best is None:
                continue
            risk_delta, _, operation, projected_counts, affected_candidate_ids = best
            before_risk = sum(_weighted_cross_risk(item, assignments) for item in unresolved)
            previous_assignments = {
                unit_id: assignments[unit_id] for unit_id in operation["changes"]
            }
            assignments.update(operation["changes"])
            current_counts = projected_counts
            after_risk = sum(_weighted_cross_risk(item, assignments) for item in unresolved)
            if after_risk - before_risk != risk_delta:
                raise SplitV2InputError("Risk-aware local delta accounting is inconsistent.")
            logs.append(
                {
                    "pass_index": pass_index + 1,
                    "trigger_candidate_id": relation["candidate_id"],
                    "operation_kind": operation["kind"],
                    "operation_key": operation["operation_key"],
                    "changed_assignment_units": json.dumps(
                        [
                            {
                                "assignment_unit_id": unit_id,
                                "from_split": previous_assignments[unit_id],
                                "to_split": operation["changes"][unit_id],
                            }
                            for unit_id in sorted(operation["changes"])
                        ],
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    "weighted_cross_split_risk_before": before_risk,
                    "weighted_cross_split_risk_after": after_risk,
                    "weighted_cross_split_risk_delta": risk_delta,
                    "affected_direct_candidate_ids": json.dumps(
                        affected_candidate_ids, ensure_ascii=False
                    ),
                }
            )
            changed = True
        if not changed:
            break
    final_risk = sum(_weighted_cross_risk(relation, assignments) for relation in unresolved)
    return assignments, logs, {
        "method": "bounded_deterministic_direct_pair_local_search",
        "max_passes": max_passes,
        "completed_passes": completed_passes,
        "max_swap_candidates_per_direct_pair_side": max_swap_candidates,
        "initial_weighted_cross_split_risk": initial_risk,
        "final_weighted_cross_split_risk": final_risk,
        "weighted_cross_split_risk_reduction": initial_risk - final_risk,
        "accepted_operation_count": len(logs),
        "class_target_deviation_budget": baseline_deviation,
        "uses_phash_transitivity": False,
        "uses_component_identity": False,
        "uses_unresolved_candidates_as_hard_constraints": False,
    }


def attach_assignment_units(
    candidate_records: Iterable[Mapping[str, Any]], group_to_unit: Mapping[str, str]
) -> list[JsonDict]:
    """Add the pre-existing hard unit at each direct candidate endpoint."""
    records: list[JsonDict] = []
    for candidate in candidate_records:
        record = dict(candidate)
        try:
            record["assignment_unit_a"] = group_to_unit[record["group_id_a"]]
            record["assignment_unit_b"] = group_to_unit[record["group_id_b"]]
        except KeyError as exception:
            raise SplitV2InputError("Near candidate group has no v2 co-assignment unit.") from exception
        records.append(record)
    return records


def assignment_fingerprint(group_assignments: Mapping[str, str]) -> str:
    """Fingerprint stable canonical assignments for reproducibility reporting."""
    digest = hashlib.sha256()
    for group_id, split in sorted(group_assignments.items()):
        digest.update(f"{group_id}\t{split}\n".encode("utf-8"))
    return digest.hexdigest()


def _source_row_reason(group: planner.CanonicalGroup, is_canonical: bool, split: str, unit: CoassignmentUnit) -> str:
    """Give every excluded path a transparent non-destructive reason."""
    if split == QUARANTINE_SPLIT:
        return "quarantined_" + unit.quarantine_reason
    if not is_canonical:
        return "exact_duplicate_noncanonical"
    return ""


def _manual_review_status(unit: CoassignmentUnit, unresolved_incident_count: int) -> str:
    """Describe review status without changing source labels or decisions."""
    if unit.is_quarantined:
        return "quarantined_pending_cross_class_label_review"
    if unit.direct_confirmed_candidate_ids:
        return "direct_human_confirmed_same_image_variant_coassigned"
    if unresolved_incident_count:
        return "unresolved_near_duplicate_risk_monitored"
    return "no_additional_direct_same_image_constraint"


def build_manifest_rows(
    strategy_id: str,
    groups: Sequence[planner.CanonicalGroup],
    sources_by_path: Mapping[str, planner.SourceImage],
    units: Mapping[str, CoassignmentUnit],
    group_to_unit: Mapping[str, str],
    group_assignments: Mapping[str, str],
    candidate_records: Iterable[Mapping[str, Any]],
    *,
    seed: int,
) -> tuple[list[JsonDict], list[JsonDict]]:
    """Create full-source and canonical v2 manifests without materializing images."""
    unresolved_incident: Counter[str] = Counter()
    for candidate in candidate_records:
        if candidate["decision_state"] in UNRESOLVED_DECISION_STATES:
            unresolved_incident[candidate["group_id_a"]] += 1
            unresolved_incident[candidate["group_id_b"]] += 1
    source_rows: list[JsonDict] = []
    split_rows: list[JsonDict] = []
    for group in groups:
        unit = units[group_to_unit[group.group_id]]
        split = group_assignments[group.group_id]
        include_canonical = split in SPLITS
        confirmed_ids = json.dumps(unit.direct_confirmed_candidate_ids, ensure_ascii=False)
        basis = (
            "exact_group_plus_direct_human_confirmed_same_image_constraints"
            if unit.direct_confirmed_candidate_ids
            else "exact_group_only"
        )
        for source_path in group.member_paths:
            source = sources_by_path[source_path]
            is_canonical = source_path == group.canonical_path
            source_rows.append(
                {
                    "candidate_version": CANDIDATE_VERSION,
                    "candidate_status": CANDIDATE_STATUS,
                    "strategy_id": strategy_id,
                    "source_path": source_path,
                    "class_name": group.class_name,
                    "source_split_provenance": source.provenance_split,
                    "pixel_sha256": group.pixel_sha256,
                    "exact_group_id": group.group_id,
                    "exact_group_size": group.member_count,
                    "is_exact_duplicate_group": group.is_exact_duplicate_group,
                    "canonical_source_path": group.canonical_path,
                    "is_canonical": is_canonical,
                    "assignment_unit_id": unit.unit_id,
                    "hard_constraint_basis": basis,
                    "direct_confirmed_same_image_candidate_ids": confirmed_ids,
                    "proposed_split": split,
                    "include_in_candidate_manifest": bool(is_canonical and include_canonical),
                    "exclusion_or_quarantine_reason": _source_row_reason(
                        group, is_canonical, split, unit
                    ),
                    "manual_review_status": _manual_review_status(
                        unit, unresolved_incident[group.group_id]
                    ),
                    "unresolved_direct_candidate_incident_count": unresolved_incident[group.group_id],
                }
            )
        split_rows.append(
            {
                "candidate_version": CANDIDATE_VERSION,
                "candidate_status": CANDIDATE_STATUS,
                "strategy_id": strategy_id,
                "canonical_source_path": group.canonical_path,
                "class_name": group.class_name,
                "pixel_sha256": group.pixel_sha256,
                "exact_group_id": group.group_id,
                "exact_group_size": group.member_count,
                "is_exact_duplicate_group": group.is_exact_duplicate_group,
                "assignment_unit_id": unit.unit_id,
                "hard_constraint_basis": basis,
                "direct_confirmed_same_image_candidate_ids": confirmed_ids,
                "proposed_split": split,
                "include_in_candidate_manifest": include_canonical,
                "exclusion_or_quarantine_reason": (
                    "quarantined_" + unit.quarantine_reason
                    if split == QUARANTINE_SPLIT
                    else ""
                ),
                "split_seed": seed,
            }
        )
    source_rows.sort(key=lambda row: row["source_path"])
    split_rows.sort(
        key=lambda row: (
            SPLIT_ORDER[row["proposed_split"]],
            row["class_name"].casefold(),
            row["canonical_source_path"],
        )
    )
    return source_rows, split_rows


def build_unresolved_risk_rows(
    strategy_id: str,
    candidate_records: Iterable[Mapping[str, Any]],
    group_assignments: Mapping[str, str],
    group_to_unit: Mapping[str, str],
) -> list[JsonDict]:
    """Report each unresolved direct pHash relationship without promoting it to identity."""
    rows: list[JsonDict] = []
    for candidate in candidate_records:
        if candidate["decision_state"] not in UNRESOLVED_DECISION_STATES:
            continue
        placement = _placement_for_relation(candidate, group_assignments)
        rows.append(
            {
                "candidate_version": CANDIDATE_VERSION,
                "strategy_id": strategy_id,
                "candidate_id": candidate["candidate_id"],
                "decision_state": candidate["decision_state"],
                "integrity_priority": candidate["integrity_priority"],
                "risk_weight": candidate["risk_weight"],
                "image_a_path": candidate["image_a_path"],
                "class_a": candidate["class_a"],
                "exact_group_id_a": candidate["group_id_a"],
                "assignment_unit_id_a": group_to_unit[candidate["group_id_a"]],
                "proposed_split_a": group_assignments[candidate["group_id_a"]],
                "image_b_path": candidate["image_b_path"],
                "class_b": candidate["class_b"],
                "exact_group_id_b": candidate["group_id_b"],
                "assignment_unit_id_b": group_to_unit[candidate["group_id_b"]],
                "proposed_split_b": group_assignments[candidate["group_id_b"]],
                "hamming_distance": candidate["hamming_distance"],
                "similarity": candidate["similarity"],
                "cross_class": candidate["cross_class"],
                "source_provenance_cross_split": candidate["source_provenance_cross_split"],
                "direct_relationship_placement": placement,
                "is_cross_split_risk": placement == "cross_candidate_split",
                "automatic_action": "none",
                "identity_interpretation": "unresolved_direct_phash_candidate_only",
                "decision_sources": json.dumps(candidate["decision_sources"], ensure_ascii=False),
                "evidence_references": json.dumps(
                    candidate["evidence_references"], ensure_ascii=False
                ),
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            {"P1": 1, "P2": 2, "P3": 3}[row["integrity_priority"]],
            row["hamming_distance"],
            row["candidate_id"],
        ),
    )


def build_confirmed_constraint_rows(
    strategy_id: str,
    candidate_records: Iterable[Mapping[str, Any]],
    group_assignments: Mapping[str, str],
    group_to_unit: Mapping[str, str],
    units: Mapping[str, CoassignmentUnit],
) -> list[JsonDict]:
    """Record direct human-confirmed pair constraints and their preserved provenance."""
    rows: list[JsonDict] = []
    for candidate in candidate_records:
        if candidate["decision_state"] != "same_image_variant":
            continue
        unit_a = group_to_unit[candidate["group_id_a"]]
        unit_b = group_to_unit[candidate["group_id_b"]]
        split_a = group_assignments[candidate["group_id_a"]]
        split_b = group_assignments[candidate["group_id_b"]]
        rows.append(
            {
                "candidate_version": CANDIDATE_VERSION,
                "strategy_id": strategy_id,
                "candidate_id": candidate["candidate_id"],
                "decision_state": candidate["decision_state"],
                "image_a_path": candidate["image_a_path"],
                "class_a": candidate["class_a"],
                "exact_group_id_a": candidate["group_id_a"],
                "assignment_unit_id_a": unit_a,
                "proposed_split_a": split_a,
                "image_b_path": candidate["image_b_path"],
                "class_b": candidate["class_b"],
                "exact_group_id_b": candidate["group_id_b"],
                "assignment_unit_id_b": unit_b,
                "proposed_split_b": split_b,
                "same_split_constraint_satisfied": split_a == split_b,
                "cross_class_label_conflict": candidate["cross_class"],
                "quarantined_for_label_review": (
                    units[unit_a].is_quarantined or units[unit_b].is_quarantined
                ),
                "automatic_label_action": "none",
                "decision_sources": json.dumps(candidate["decision_sources"], ensure_ascii=False),
                "event_ids": json.dumps(candidate["event_ids"], ensure_ascii=False),
                "evidence_references": json.dumps(
                    candidate["evidence_references"], ensure_ascii=False
                ),
            }
        )
    return sorted(rows, key=lambda row: row["candidate_id"])


def build_cross_class_rows(
    strategy_id: str,
    candidate_records: Iterable[Mapping[str, Any]],
    group_assignments: Mapping[str, str],
    group_to_unit: Mapping[str, str],
) -> list[JsonDict]:
    """Retain cross-class direct candidates as review findings without relabeling them."""
    rows: list[JsonDict] = []
    for candidate in candidate_records:
        if not candidate["cross_class"]:
            continue
        placement = _placement_for_relation(candidate, group_assignments)
        rows.append(
            {
                "candidate_version": CANDIDATE_VERSION,
                "strategy_id": strategy_id,
                "candidate_id": candidate["candidate_id"],
                "decision_state": candidate["decision_state"],
                "integrity_priority": candidate["integrity_priority"],
                "image_a_path": candidate["image_a_path"],
                "class_a": candidate["class_a"],
                "exact_group_id_a": candidate["group_id_a"],
                "assignment_unit_id_a": group_to_unit[candidate["group_id_a"]],
                "proposed_split_a": group_assignments[candidate["group_id_a"]],
                "image_b_path": candidate["image_b_path"],
                "class_b": candidate["class_b"],
                "exact_group_id_b": candidate["group_id_b"],
                "assignment_unit_id_b": group_to_unit[candidate["group_id_b"]],
                "proposed_split_b": group_assignments[candidate["group_id_b"]],
                "hamming_distance": candidate["hamming_distance"],
                "similarity": candidate["similarity"],
                "direct_relationship_placement": placement,
                "automatic_label_action": "none",
                "review_status": "preserved_for_human_label_review",
                "decision_sources": json.dumps(candidate["decision_sources"], ensure_ascii=False),
                "evidence_references": json.dumps(
                    candidate["evidence_references"], ensure_ascii=False
                ),
            }
        )
    return sorted(rows, key=lambda row: row["candidate_id"])


def evaluate_group_assignments(
    label: str,
    groups: Sequence[planner.CanonicalGroup],
    group_assignments: Mapping[str, str],
    candidate_records: Iterable[Mapping[str, Any]],
    *,
    class_targets: Mapping[str, Mapping[str, int]] | None,
) -> JsonDict:
    """Evaluate counts, direct risks, exact isolation, and confirmed-pair isolation."""
    if set(group_assignments) != {group.group_id for group in groups}:
        raise SplitV2InputError(f"{label} does not assign every canonical exact group exactly once.")
    if any(split not in ALL_ASSIGNMENT_BUCKETS for split in group_assignments.values()):
        raise SplitV2InputError(f"{label} contains an unsupported assignment bucket.")

    canonical_by_split = Counter()
    raw_by_split = Counter()
    canonical_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    raw_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    exact_duplicate_groups = 0
    noncanonical_excluded = 0
    quarantined_canonical = 0
    quarantined_raw = 0
    for group in groups:
        split = group_assignments[group.group_id]
        raw_by_split[split] += group.member_count
        raw_by_class[group.class_name][split] += group.member_count
        if split in SPLITS:
            canonical_by_split[split] += 1
            canonical_by_class[group.class_name][split] += 1
            noncanonical_excluded += group.member_count - 1
        else:
            quarantined_canonical += 1
            quarantined_raw += group.member_count
        if group.is_exact_duplicate_group:
            exact_duplicate_groups += 1

    included_canonical_total = sum(canonical_by_split.values())
    split_counts = {
        split: {
            "canonical_model_images": canonical_by_split[split],
            "canonical_model_image_proportion": (
                canonical_by_split[split] / included_canonical_total
                if included_canonical_total
                else 0.0
            ),
            "raw_source_paths_associated": raw_by_split[split],
        }
        for split in SPLITS
    }
    split_counts[QUARANTINE_SPLIT] = {
        "canonical_model_images": 0,
        "canonical_model_image_proportion": 0.0,
        "raw_source_paths_associated": raw_by_split[QUARANTINE_SPLIT],
        "quarantined_canonical_groups": quarantined_canonical,
    }
    class_distribution: list[JsonDict] = []
    all_classes = sorted({group.class_name for group in groups}, key=str.casefold)
    for class_name in all_classes:
        included_count = sum(canonical_by_class[class_name][split] for split in SPLITS)
        class_distribution.append(
            {
                "class_name": class_name,
                "canonical_model_images_by_split": {
                    split: canonical_by_class[class_name][split] for split in SPLITS
                },
                "raw_source_paths_by_bucket": {
                    split: raw_by_class[class_name][split] for split in ALL_ASSIGNMENT_BUCKETS
                },
                "included_canonical_model_images": included_count,
                "target_by_split": (
                    {split: class_targets[class_name][split] for split in SPLITS}
                    if class_targets is not None and class_name in class_targets
                    else None
                ),
                "target_l1_deviation": (
                    sum(
                        abs(canonical_by_class[class_name][split] - class_targets[class_name][split])
                        for split in SPLITS
                    )
                    if class_targets is not None and class_name in class_targets
                    else None
                ),
            }
        )

    candidate_list = list(candidate_records)
    confirmed = [
        candidate
        for candidate in candidate_list
        if candidate["decision_state"] == "same_image_variant"
    ]
    confirmed_spanning = [
        candidate
        for candidate in confirmed
        if group_assignments[candidate["group_id_a"]]
        != group_assignments[candidate["group_id_b"]]
    ]
    unresolved = [
        candidate
        for candidate in candidate_list
        if candidate["decision_state"] in UNRESOLVED_DECISION_STATES
    ]
    unresolved_placements = [
        _placement_for_relation(candidate, group_assignments) for candidate in unresolved
    ]
    unresolved_by_priority: dict[str, JsonDict] = {}
    for priority in RISK_WEIGHTS:
        candidates_for_priority = [
            candidate for candidate in unresolved if candidate["integrity_priority"] == priority
        ]
        cross = [
            candidate
            for candidate in candidates_for_priority
            if _placement_for_relation(candidate, group_assignments) == "cross_candidate_split"
        ]
        unresolved_by_priority[priority] = {
            "relationship_count": len(candidates_for_priority),
            "cross_split_relationship_count": len(cross),
            "weighted_cross_split_risk": sum(candidate["risk_weight"] for candidate in cross),
        }
    cross_class = [candidate for candidate in candidate_list if candidate["cross_class"]]
    unresolved_cross_class = [
        candidate
        for candidate in cross_class
        if candidate["decision_state"] in UNRESOLVED_DECISION_STATES
    ]
    cross_split_unresolved_cross_class = [
        candidate
        for candidate in unresolved_cross_class
        if _placement_for_relation(candidate, group_assignments) == "cross_candidate_split"
    ]
    distinct_cross_class = [
        candidate
        for candidate in cross_class
        if candidate["decision_state"] == "distinct_images"
    ]
    same_cross_class = [
        candidate
        for candidate in cross_class
        if candidate["decision_state"] == "same_image_variant"
    ]

    exact_spanning = 0
    # Each item in group_assignments represents all raw members of one decoded-pixel SHA.
    # The explicit zero is retained as a checked evaluation result rather than an assumption.
    for group in groups:
        if group_assignments[group.group_id] not in ALL_ASSIGNMENT_BUCKETS:
            exact_spanning += 1
    if exact_spanning:
        raise SplitV2InputError("Exact group assignment evaluation reached an invalid bucket.")
    return {
        "label": label,
        "candidate_status": CANDIDATE_STATUS if label != REFERENCE_LABEL else "existing_validated_reference_read_only",
        "split_counts": split_counts,
        "class_distribution": class_distribution,
        "exact_duplicate_leakage": {
            "exact_duplicate_group_count": exact_duplicate_groups,
            "exact_duplicate_groups_spanning_assignment_buckets": 0,
            "exact_sha256_values_spanning_assignment_buckets": 0,
            "status": "passed",
        },
        "confirmed_same_image_leakage": {
            "direct_human_confirmed_same_image_relationship_count": len(confirmed),
            "direct_human_confirmed_same_image_relationships_spanning_assignment_buckets": len(
                confirmed_spanning
            ),
            "status": "passed" if not confirmed_spanning else "failed",
        },
        "unresolved_near_duplicate_risk": {
            "interpretation": (
                "Direct pHash candidate relationships only. They remain unresolved review evidence "
                "and are not duplicate, patient, or transitive-graph identity assertions."
            ),
            "unresolved_candidate_relationship_count": len(unresolved),
            "within_candidate_split_relationship_count": unresolved_placements.count(
                "within_candidate_split"
            ),
            "cross_split_candidate_relationship_count": unresolved_placements.count(
                "cross_candidate_split"
            ),
            "quarantine_involved_relationship_count": unresolved_placements.count(
                "quarantine_involved"
            ),
            "weighted_cross_split_risk": sum(
                candidate["risk_weight"]
                for candidate in unresolved
                if _placement_for_relation(candidate, group_assignments)
                == "cross_candidate_split"
            ),
            "by_integrity_priority": unresolved_by_priority,
        },
        "cross_class_conflicts": {
            "automatic_direct_cross_class_candidate_count": len(cross_class),
            "unresolved_direct_cross_class_candidate_count": len(unresolved_cross_class),
            "unresolved_direct_cross_class_candidates_spanning_splits": len(
                cross_split_unresolved_cross_class
            ),
            "human_confirmed_same_image_cross_class_candidate_count": len(same_cross_class),
            "human_confirmed_distinct_cross_class_candidate_count": len(distinct_cross_class),
            "automatic_label_action": "none",
            "class_labels_modified": False,
        },
        "excluded_or_quarantined": {
            "noncanonical_exact_duplicate_paths_excluded_from_candidate_manifest": noncanonical_excluded,
            "quarantined_canonical_groups": quarantined_canonical,
            "quarantined_raw_source_paths": quarantined_raw,
            "source_images_moved_deleted_or_relabelled": False,
        },
        "canonical_group_count": len(groups),
        "raw_source_path_count": sum(group.member_count for group in groups),
        "included_canonical_model_image_count": included_canonical_total,
        "assignment_fingerprint": assignment_fingerprint(group_assignments),
    }


def validate_v2_result(
    strategy_id: str,
    groups: Sequence[planner.CanonicalGroup],
    sources_by_path: Mapping[str, planner.SourceImage],
    units: Mapping[str, CoassignmentUnit],
    group_to_unit: Mapping[str, str],
    group_assignments: Mapping[str, str],
    candidate_records: Iterable[Mapping[str, Any]],
    source_rows: Sequence[Mapping[str, Any]],
    split_rows: Sequence[Mapping[str, Any]],
    risk_rows: Sequence[Mapping[str, Any]],
    evaluation: Mapping[str, Any],
) -> JsonDict:
    """Validate v2's stricter candidate contract before any artifact is published."""
    expected_paths = set(sources_by_path)
    source_by_path: dict[str, Mapping[str, Any]] = {}
    grouped_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in source_rows:
        path = row.get("source_path")
        if not isinstance(path, str) or path in source_by_path:
            raise SplitV2InputError("v2 source manifest has a missing or duplicate source_path.")
        if path not in sources_by_path:
            raise SplitV2InputError("v2 source manifest references a path outside the inventory.")
        source = sources_by_path[path]
        if any(
            (
                row.get("class_name") != source.class_name,
                row.get("source_split_provenance") != source.provenance_split,
                row.get("pixel_sha256") != source.pixel_sha256,
            )
        ):
            raise SplitV2InputError("v2 source manifest changed source labels, provenance, or hashes.")
        source_by_path[path] = row
        grouped_rows[str(row.get("exact_group_id"))].append(row)
    if set(source_by_path) != expected_paths:
        raise SplitV2InputError("v2 source manifest does not trace every source path exactly once.")

    split_by_group: dict[str, Mapping[str, Any]] = {}
    for row in split_rows:
        group_id = row.get("exact_group_id")
        if not isinstance(group_id, str) or group_id in split_by_group:
            raise SplitV2InputError("v2 split manifest has a missing or duplicate exact_group_id.")
        split_by_group[group_id] = row
    if set(split_by_group) != {group.group_id for group in groups}:
        raise SplitV2InputError("v2 split manifest does not contain every exact group exactly once.")

    exact_checks = 0
    for group in groups:
        rows = grouped_rows.get(group.group_id, [])
        split_row = split_by_group[group.group_id]
        expected_split = group_assignments[group.group_id]
        if len(rows) != group.member_count:
            raise SplitV2InputError(f"v2 source manifest has incomplete exact group {group.group_id}.")
        row_splits = {row.get("proposed_split") for row in rows}
        if row_splits != {expected_split} or split_row.get("proposed_split") != expected_split:
            raise SplitV2InputError(f"Exact group {group.group_id} spans v2 assignment buckets.")
        canonical_rows = [row for row in rows if row.get("is_canonical") is True]
        if len(canonical_rows) != 1 or canonical_rows[0].get("source_path") != group.canonical_path:
            raise SplitV2InputError(f"Exact group {group.group_id} does not have one canonical row.")
        if split_row.get("canonical_source_path") != group.canonical_path:
            raise SplitV2InputError(f"v2 split manifest canonical path mismatch for {group.group_id}.")
        expected_include = expected_split in SPLITS
        if bool(split_row.get("include_in_candidate_manifest")) != expected_include:
            raise SplitV2InputError(f"v2 inclusion status mismatch for {group.group_id}.")
        unit = units[group_to_unit[group.group_id]]
        if expected_split == QUARANTINE_SPLIT and not unit.is_quarantined:
            raise SplitV2InputError("A non-conflicting unit was automatically quarantined.")
        exact_checks += 1

    candidate_list = list(candidate_records)
    confirmed = [
        candidate
        for candidate in candidate_list
        if candidate["decision_state"] == "same_image_variant"
    ]
    for candidate in confirmed:
        if group_assignments[candidate["group_id_a"]] != group_assignments[candidate["group_id_b"]]:
            raise SplitV2InputError(
                "A direct human-confirmed same-image variant spans v2 assignment buckets."
            )
    unresolved = [
        candidate
        for candidate in candidate_list
        if candidate["decision_state"] in UNRESOLVED_DECISION_STATES
    ]
    if len(risk_rows) != len(unresolved):
        raise SplitV2InputError("v2 unresolved risk CSV does not account for every unresolved candidate.")
    expected_cross_risk = sum(
        _placement_for_relation(candidate, group_assignments) == "cross_candidate_split"
        for candidate in unresolved
    )
    reported_risk = require_mapping(evaluation.get("unresolved_near_duplicate_risk"), "risk evaluation")
    if reported_risk.get("cross_split_candidate_relationship_count") != expected_cross_risk:
        raise SplitV2InputError("v2 risk report cross-split count is inconsistent with direct candidates.")
    confirmed_metrics = require_mapping(
        evaluation.get("confirmed_same_image_leakage"), "confirmed leakage evaluation"
    )
    if confirmed_metrics.get("direct_human_confirmed_same_image_relationships_spanning_assignment_buckets") != 0:
        raise SplitV2InputError("v2 evaluation reports confirmed same-image leakage.")
    exact_metrics = require_mapping(evaluation.get("exact_duplicate_leakage"), "exact leakage evaluation")
    if exact_metrics.get("exact_duplicate_groups_spanning_assignment_buckets") != 0:
        raise SplitV2InputError("v2 evaluation reports exact duplicate leakage.")
    return {
        "schema_version": "2.0",
        "candidate_version": CANDIDATE_VERSION,
        "strategy_id": strategy_id,
        "candidate_status": CANDIDATE_STATUS,
        "validation_status": "passed_candidate_constraints",
        "checks": {
            "source_manifest_has_complete_immutable_coverage": True,
            "source_labels_provenance_and_hashes_preserved": True,
            "exact_duplicate_group_isolation": True,
            "confirmed_same_image_relationship_isolation": True,
            "unresolved_risk_reporting_consistency": True,
            "no_automatic_cross_class_relabel_or_merge": True,
            "canonical_group_rows_checked": exact_checks,
        },
        "limitations": [
            "Passing this candidate validation does not establish patient, study, acquisition, accession, or series independence.",
            "Unresolved pHash candidates remain direct review evidence only and are not hard identity constraints.",
            "This is not an activation or selection of either candidate strategy.",
        ],
    }


def build_strategy_result(
    strategy_id: str,
    groups: Sequence[planner.CanonicalGroup],
    sources_by_path: Mapping[str, planner.SourceImage],
    units: Mapping[str, CoassignmentUnit],
    group_to_unit: Mapping[str, str],
    unit_assignments: Mapping[str, str],
    candidate_records: Sequence[Mapping[str, Any]],
    class_targets: Mapping[str, Mapping[str, int]],
    *,
    seed: int,
    optimization: Mapping[str, Any] | None = None,
    optimization_log: Sequence[Mapping[str, Any]] = (),
) -> JsonDict:
    """Build, evaluate, and self-validate one separately materialized candidate strategy."""
    group_assignments = group_assignments_from_units(groups, group_to_unit, unit_assignments)
    source_rows, split_rows = build_manifest_rows(
        strategy_id,
        groups,
        sources_by_path,
        units,
        group_to_unit,
        group_assignments,
        candidate_records,
        seed=seed,
    )
    risk_rows = build_unresolved_risk_rows(
        strategy_id, candidate_records, group_assignments, group_to_unit
    )
    confirmed_rows = build_confirmed_constraint_rows(
        strategy_id,
        candidate_records,
        group_assignments,
        group_to_unit,
        units,
    )
    cross_class_rows = build_cross_class_rows(
        strategy_id, candidate_records, group_assignments, group_to_unit
    )
    evaluation = evaluate_group_assignments(
        strategy_id,
        groups,
        group_assignments,
        candidate_records,
        class_targets=class_targets,
    )
    evaluation["reproducibility"] = {
        "fixed_random_seed": seed,
        "assignment_fingerprint": evaluation["assignment_fingerprint"],
        "algorithm_has_global_random_state": False,
    }
    validation = validate_v2_result(
        strategy_id,
        groups,
        sources_by_path,
        units,
        group_to_unit,
        group_assignments,
        candidate_records,
        source_rows,
        split_rows,
        risk_rows,
        evaluation,
    )
    return {
        "strategy_id": strategy_id,
        "unit_assignments": dict(unit_assignments),
        "group_assignments": group_assignments,
        "source_rows": source_rows,
        "split_rows": split_rows,
        "risk_rows": risk_rows,
        "confirmed_rows": confirmed_rows,
        "cross_class_rows": cross_class_rows,
        "optimization": dict(optimization or {}),
        "optimization_log": [dict(row) for row in optimization_log],
        "evaluation": evaluation,
        "validation": validation,
    }


def _candidate_summary_for_comparison(evaluation: Mapping[str, Any]) -> JsonDict:
    """Extract the compact metrics used by CSV, JSON, and HTML comparisons."""
    split_counts = require_mapping(evaluation.get("split_counts"), "split counts")
    risk = require_mapping(evaluation.get("unresolved_near_duplicate_risk"), "risk")
    exact = require_mapping(evaluation.get("exact_duplicate_leakage"), "exact leakage")
    confirmed = require_mapping(evaluation.get("confirmed_same_image_leakage"), "confirmed leakage")
    conflicts = require_mapping(evaluation.get("cross_class_conflicts"), "cross-class conflicts")
    excluded = require_mapping(evaluation.get("excluded_or_quarantined"), "excluded")
    return {
        "included_canonical_model_images": evaluation["included_canonical_model_image_count"],
        "Train_canonical_model_images": split_counts["Train"]["canonical_model_images"],
        "Validation_canonical_model_images": split_counts["Validation"]["canonical_model_images"],
        "Test_canonical_model_images": split_counts["Test"]["canonical_model_images"],
        "Train_canonical_model_image_proportion": split_counts["Train"][
            "canonical_model_image_proportion"
        ],
        "Validation_canonical_model_image_proportion": split_counts["Validation"][
            "canonical_model_image_proportion"
        ],
        "Test_canonical_model_image_proportion": split_counts["Test"][
            "canonical_model_image_proportion"
        ],
        "exact_duplicate_groups_spanning_buckets": exact[
            "exact_duplicate_groups_spanning_assignment_buckets"
        ],
        "confirmed_same_image_relationships_spanning_buckets": confirmed[
            "direct_human_confirmed_same_image_relationships_spanning_assignment_buckets"
        ],
        "unresolved_direct_candidate_relationships_spanning_splits": risk[
            "cross_split_candidate_relationship_count"
        ],
        "weighted_unresolved_cross_split_risk": risk["weighted_cross_split_risk"],
        "automatic_cross_class_candidate_count": conflicts[
            "automatic_direct_cross_class_candidate_count"
        ],
        "unresolved_cross_class_candidates_spanning_splits": conflicts[
            "unresolved_direct_cross_class_candidates_spanning_splits"
        ],
        "quarantined_canonical_groups": excluded["quarantined_canonical_groups"],
        "quarantined_raw_source_paths": excluded["quarantined_raw_source_paths"],
        "noncanonical_exact_duplicate_paths_excluded": excluded[
            "noncanonical_exact_duplicate_paths_excluded_from_candidate_manifest"
        ],
        "assignment_fingerprint": evaluation["assignment_fingerprint"],
    }


def comparison_rows(
    reference: Mapping[str, Any], strategy_a: Mapping[str, Any], strategy_b: Mapping[str, Any]
) -> list[JsonDict]:
    """Create a stable, machine-readable long-format comparison table."""
    summaries = {
        REFERENCE_LABEL: _candidate_summary_for_comparison(reference),
        STRATEGY_A: _candidate_summary_for_comparison(strategy_a),
        STRATEGY_B: _candidate_summary_for_comparison(strategy_b),
    }
    metric_names = sorted({key for summary in summaries.values() for key in summary})
    return [
        {
            "metric": metric,
            REFERENCE_LABEL: summaries[REFERENCE_LABEL].get(metric, ""),
            STRATEGY_A: summaries[STRATEGY_A].get(metric, ""),
            STRATEGY_B: summaries[STRATEGY_B].get(metric, ""),
        }
        for metric in metric_names
    ]


def _html_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Render a small escaped HTML table without executable content."""
    header_html = "".join(f"<th>{html.escape(str(header))}</th>" for header in headers)
    body_html = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{header_html}</tr></thead><tbody>{body_html}</tbody></table>"


def render_comparison_html(
    comparison: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    embedded_assets: Mapping[str, Any] | None = None,
) -> str:
    """Render a self-contained comparison page with embedded chart Data URIs.

    The figure anchors remain available as optional original-file links, but visible chart
    pixels come only from bounded Data URIs. This avoids JupyterLab blob-iframe requests
    to the source PNG paths.
    """
    embedded_assets = embedded_assets or {
        "figures": {},
        "images": {},
        "metrics": {"status": "not_embedded"},
    }
    summary_rows = [
        (
            row["metric"],
            row.get(REFERENCE_LABEL, ""),
            row.get(STRATEGY_A, ""),
            row.get(STRATEGY_B, ""),
        )
        for row in rows
        if row["metric"]
        in {
            "included_canonical_model_images",
            "Train_canonical_model_images",
            "Validation_canonical_model_images",
            "Test_canonical_model_images",
            "exact_duplicate_groups_spanning_buckets",
            "confirmed_same_image_relationships_spanning_buckets",
            "unresolved_direct_candidate_relationships_spanning_splits",
            "weighted_unresolved_cross_split_risk",
            "automatic_cross_class_candidate_count",
            "unresolved_cross_class_candidates_spanning_splits",
            "quarantined_canonical_groups",
            "quarantined_raw_source_paths",
        }
    ]
    inputs = require_mapping(comparison.get("input_provenance"), "comparison input provenance")
    source_immutability = require_mapping(
        comparison.get("source_artifact_immutability"), "source artifact immutability"
    )
    payload = {
        "comparison": dict(comparison),
        "rows": [dict(row) for row in rows],
        "embeddedFigures": embedded_assets["figures"],
        "assetEmbedding": embedded_assets["metrics"],
    }
    embedded_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\">
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
{near_review.dashboard_document_base_markup()}
<title>NeuroScope AI Leakage-Safe Split v2</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif; color: #172033; margin: 2rem auto; max-width: 1180px; line-height: 1.45; padding: 0 1rem; background:#f7fafc; }}
h1, h2 {{ color: #122447; }}
.notice {{ border-left: 5px solid #b45309; background: #fff7ed; padding: 1rem; border-radius:6px; }}
.safe {{ border-left: 5px solid #0f766e; background: #ecfdf5; padding: 1rem; }}
table {{ width: 100%; border-collapse: collapse; margin: 1rem 0 2rem; font-size: .92rem; background:white; }}
th, td {{ border: 1px solid #cbd5e1; padding: .55rem; text-align: left; vertical-align: top; }}
th {{ background: #e2e8f0; }}
.chartGrid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:16px; margin:1rem 0 2rem; }}
.chartGrid figure {{ margin:0; padding:10px; background:white; border:1px solid #cbd5e1; border-radius:8px; }}
.chartGrid img {{ display:block; width:100%; height:300px; object-fit:contain; background:#fbfdff; }}
.chartUnavailable {{ min-height:300px; display:grid; place-items:center; color:#64748b; background:#fbfdff; text-align:center; padding:1rem; }}
code {{ background: #f1f5f9; padding: .12rem .25rem; overflow-wrap:anywhere; }}
</style>
</head>
<body>
<h1>Leakage-Safe Split v2 — Candidate Comparison</h1>
<div class=\"notice\"><strong>Approval required.</strong> Both outputs remain candidates. This report does not select, activate, materialize, or train on either split.</div>
<p>Version: <code>{html.escape(str(comparison.get('candidate_version')))}</code>. Fixed seed: <code>{html.escape(str(comparison.get('seed')))}</code>.</p>
<h2>Comparison</h2>
{_html_table(['Metric', 'Existing validated split', 'Strategy A', 'Strategy B'], summary_rows)}
<h2>Embedded evidence charts</h2>
<div class=\"chartGrid\">
<figure data-figure-reference=\"figures/class_balance_comparison.png\"><a href=\"figures/class_balance_comparison.png\" target=\"_blank\" rel=\"noopener\"><div class=\"chartUnavailable\" data-chart-asset role=\"img\" aria-label=\"Class balance comparison\">Embedded chart unavailable.</div></a><figcaption>Class balance</figcaption></figure>
<figure data-figure-reference=\"figures/leakage_risk_comparison.png\"><a href=\"figures/leakage_risk_comparison.png\" target=\"_blank\" rel=\"noopener\"><div class=\"chartUnavailable\" data-chart-asset role=\"img\" aria-label=\"Direct unresolved leakage risk comparison\">Embedded chart unavailable.</div></a><figcaption>Direct unresolved leakage risk</figcaption></figure>
</div>
<h2>Strategy interpretation</h2>
<ul>
<li><strong>Strategy A:</strong> group-based allocation using exact decoded-pixel groups and only direct human-confirmed same-image co-assignment constraints. Unresolved pHash pairs are measured only.</li>
<li><strong>Strategy B:</strong> begins with the same hard constraints and makes bounded deterministic, pairwise moves or swaps only when they lower direct unresolved cross-split risk without worsening Strategy A's per-class target deviation.</li>
<li>Neither strategy treats pHash similarity as transitive, a connected component as a patient, or a cross-class candidate as a relabeling instruction.</li>
</ul>
<h2>Evidence and safety</h2>
<ul>
<li>Integrity summary provenance: <code>{html.escape(str(inputs.get('integrity_summary')))}</code></li>
<li>Reference split validation: <code>{html.escape(str(inputs.get('reference_validation_report')))}</code></li>
<li>Source artifact fingerprint before/after planning: <code>{html.escape(str(source_immutability.get('before', {}).get('tree_sha256')))}</code> / <code>{html.escape(str(source_immutability.get('after', {}).get('tree_sha256')))}</code></li>
<li>Source immutability status: <strong>{html.escape(str(source_immutability.get('status')))}</strong></li>
</ul>
<p>Review the per-strategy manifests, validation reports, direct-risk CSVs, confirmed-constraint CSVs, and cross-class review CSVs before explicitly approving any future activation.</p>
<script id=\"split-v2-comparison-data\" type=\"application/json\">{embedded_json}</script>
<script>
(() => {{
  const data = JSON.parse(document.getElementById('split-v2-comparison-data').textContent);
  const assetUrl = (value) => new URL(value, document.baseURI).href;
  document.querySelectorAll('[data-figure-reference]').forEach((figure) => {{
    const reference = figure.dataset.figureReference;
    const anchor = figure.querySelector('a');
    const holder = figure.querySelector('[data-chart-asset]');
    const asset = data.embeddedFigures[reference];
    if (anchor) anchor.href = assetUrl(reference);
    if (!holder) return;
    if (asset && asset.status === 'embedded') {{
      const image = document.createElement('img');
      image.src = asset.data_uri;
      image.alt = holder.getAttribute('aria-label') || 'Embedded comparison chart';
      holder.replaceWith(image);
    }} else {{
      holder.textContent = `Embedded chart unavailable: ${{asset && asset.reason ? asset.reason : 'not_embedded'}}`;
    }}
  }});
}})();
</script>
</body>
</html>
"""


def prepare_comparison_embedded_assets(
    figures_root: Path, options: asset_embedding.EmbeddingOptions
) -> JsonDict:
    """Embed only the comparison's trusted candidate figures under a fixed budget."""
    try:
        return asset_embedding.prepare_embedded_assets(
            data_root=figures_root / "__no_source_images__",
            figures_root=figures_root,
            image_paths=(),
            figure_references=COMPARISON_FIGURE_REFERENCES,
            options=options,
        )
    except asset_embedding.AssetEmbeddingError as exception:
        raise SplitV2InputError(f"Could not embed comparison figures: {exception}") from exception


def read_comparison_csv(path: Path) -> list[JsonDict]:
    """Read the immutable comparison CSV with its exact stable column schema."""
    expected = ["metric", REFERENCE_LABEL, STRATEGY_A, STRATEGY_B]
    if path.is_symlink() or not path.is_file():
        raise SplitV2InputError(f"Comparison CSV must be a regular file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != expected:
            raise SplitV2InputError("Comparison CSV columns do not match the v2 comparison schema.")
        rows: list[JsonDict] = []
        seen_metrics: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise SplitV2InputError(f"Comparison CSV row {row_number} has extra fields.")
            metric = (row.get("metric") or "").strip()
            if not metric or metric in seen_metrics:
                raise SplitV2InputError(f"Comparison CSV row {row_number} has an invalid metric.")
            seen_metrics.add(metric)
            rows.append({field: row.get(field, "") for field in expected})
    return rows


def validate_comparison_payload(payload: Mapping[str, Any]) -> None:
    """Check the non-activation and schema facts needed for a safe HTML refresh."""
    if payload.get("schema_version") != "2.0":
        raise SplitV2InputError("comparison.json must use schema_version 2.0.")
    if payload.get("candidate_version") != CANDIDATE_VERSION:
        raise SplitV2InputError("comparison.json is not a Leakage-Safe Split v2 report.")
    selection = require_mapping(payload.get("strategy_selection"), "comparison strategy_selection")
    if selection.get("selected") is not None or selection.get("activation_performed") is not False:
        raise SplitV2InputError("Comparison report no longer represents a non-activated candidate.")
    for key in ("reference_existing_validated_split", "strategy_a", "strategy_b"):
        require_mapping(payload.get(key), f"comparison.{key}")


def comparison_refresh_input_snapshot(
    comparison_json_path: Path, comparison_csv_path: Path, figures_root: Path
) -> JsonDict:
    """Capture the complete immutable input set for one comparison HTML refresh."""
    if figures_root.is_symlink() or not figures_root.is_dir():
        raise SplitV2InputError(f"Comparison figures root must be a regular directory: {figures_root}")
    paths = {
        "comparison_json": comparison_json_path,
        "comparison_csv": comparison_csv_path,
    }
    for reference in COMPARISON_FIGURE_REFERENCES:
        figure = figures_root / asset_embedding.figure_reference_path(reference)
        paths[reference] = figure
    return {key: artifact_metadata(path) for key, path in paths.items()}


def preserve_comparison_figure_bytes_or_fail(
    previous_payload: Mapping[str, Any], refreshed_assets: Mapping[str, Any]
) -> None:
    """Keep an HTML-only comparison refresh from silently changing embedded chart evidence."""
    previous = previous_payload.get("embeddedFigures", {})
    refreshed = refreshed_assets.get("figures", {})
    if not isinstance(previous, Mapping) or not isinstance(refreshed, Mapping):
        raise SplitV2InputError("Existing comparison HTML has invalid embedded figure metadata.")
    for reference, previous_asset in previous.items():
        if not isinstance(previous_asset, Mapping) or previous_asset.get("status") != "embedded":
            continue
        current_asset = refreshed.get(reference)
        if (
            not isinstance(current_asset, Mapping)
            or current_asset.get("status") != "embedded"
            or current_asset.get("data_uri") != previous_asset.get("data_uri")
        ):
            raise SplitV2InputError(
                "Comparison figure bytes differ from existing embedded evidence; create a new "
                "versioned candidate report instead of refreshing this HTML."
            )


def refresh_comparison_html(
    html_path: Path,
    comparison_json_path: Path,
    comparison_csv_path: Path,
    figures_root: Path,
    options: asset_embedding.EmbeddingOptions,
) -> JsonDict:
    """Refresh only comparison.html while retaining all immutable v2 evidence files."""
    if html_path.is_symlink() or not html_path.is_file():
        raise SplitV2InputError(f"Comparison HTML must be a regular file: {html_path}")
    expected_html_sha256 = sha256_file(html_path)
    input_before = comparison_refresh_input_snapshot(
        comparison_json_path, comparison_csv_path, figures_root
    )
    previous_payload: JsonDict | None
    try:
        previous_payload = near_review.read_embedded_dashboard_payload(
            html_path, "split-v2-comparison-data"
        )
    except near_review.ReviewInputError:
        # Existing v2 reports predate the embedded payload. They can be upgraded once from
        # immutable comparison JSON/CSV without trusting executable HTML content.
        previous_payload = None
    comparison = read_json_object(comparison_json_path, "comparison.json")
    validate_comparison_payload(comparison)
    rows = read_comparison_csv(comparison_csv_path)
    assets = prepare_comparison_embedded_assets(figures_root, options)
    if previous_payload is not None:
        near_review.preserve_previously_embedded_assets_or_fail(previous_payload, assets)
        preserve_comparison_figure_bytes_or_fail(previous_payload, assets)
    if sha256_file(html_path) != expected_html_sha256:
        raise SplitV2InputError("Comparison HTML changed while refresh inputs were read.")
    if comparison_refresh_input_snapshot(comparison_json_path, comparison_csv_path, figures_root) != input_before:
        raise SplitV2InputError("Comparison JSON, CSV, or figures changed while refresh inputs were read.")
    near_review.write_refreshed_html_if_unchanged(
        html_path,
        render_comparison_html(comparison, rows, assets),
        expected_html_sha256,
    )
    return {
        **assets["metrics"],
        "html_path": project_relative(html_path),
        "comparison_json_sha256": input_before["comparison_json"]["sha256"],
        "comparison_csv_sha256": input_before["comparison_csv"]["sha256"],
        "input_snapshot": input_before,
    }


def create_figures(
    staging_output_dir: Path,
    reference: Mapping[str, Any],
    strategy_a: Mapping[str, Any],
    strategy_b: Mapping[str, Any],
) -> dict[str, str]:
    """Create candidate-only class-balance and direct-risk PNG charts in staging."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exception:  # pragma: no cover - environment dependency.
        raise SplitV2InputError("Matplotlib is required to create v2 candidate visualizations.") from exception

    figures_dir = staging_output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    series = [
        ("Existing validated split", reference, "#64748b"),
        ("Strategy A", strategy_a, "#2563eb"),
        ("Strategy B", strategy_b, "#059669"),
    ]
    class_names = sorted(
        {
            row["class_name"]
            for evaluation in (reference, strategy_a, strategy_b)
            for row in evaluation["class_distribution"]
        },
        key=str.casefold,
    )
    figure, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    width = 0.23
    for axis, (name, evaluation, color) in zip(axes, series):
        distribution = {
            row["class_name"]: row["canonical_model_images_by_split"]
            for row in evaluation["class_distribution"]
        }
        positions = list(range(len(class_names)))
        for offset, split, shade in ((-width, "Train", color), (0, "Validation", "#f59e0b"), (width, "Test", "#8b5cf6")):
            axis.bar(
                [position + offset for position in positions],
                [distribution.get(class_name, {}).get(split, 0) for class_name in class_names],
                width,
                label=split,
                color=shade,
            )
        axis.set_title(name)
        axis.set_xticks(positions, class_names, rotation=30, ha="right")
        axis.set_ylabel("Canonical candidate images")
    axes[0].legend()
    figure.suptitle("Class balance by candidate split", fontweight="bold")
    figure.tight_layout()
    class_path = figures_dir / "class_balance_comparison.png"
    figure.savefig(class_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    figure, axis_left = plt.subplots(figsize=(10, 5))
    names = [name for name, _, _ in series]
    cross_counts = [
        evaluation["unresolved_near_duplicate_risk"]["cross_split_candidate_relationship_count"]
        for _, evaluation, _ in series
    ]
    weights = [
        evaluation["unresolved_near_duplicate_risk"]["weighted_cross_split_risk"]
        for _, evaluation, _ in series
    ]
    positions = list(range(len(names)))
    bars = axis_left.bar(positions, cross_counts, color=[color for _, _, color in series])
    axis_left.set_xticks(positions, names)
    axis_left.set_ylabel("Unresolved direct relationships spanning splits")
    axis_left.set_title("Direct unresolved leakage risk", fontweight="bold")
    for bar, value in zip(bars, cross_counts):
        axis_left.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(value), ha="center", va="bottom")
    axis_right = axis_left.twinx()
    axis_right.plot(positions, weights, color="#b45309", marker="o", linewidth=2, label="Weighted risk")
    axis_right.set_ylabel("Weighted direct cross-split risk")
    figure.tight_layout()
    risk_path = figures_dir / "leakage_risk_comparison.png"
    figure.savefig(risk_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return {
        "class_balance_comparison": "figures/class_balance_comparison.png",
        "leakage_risk_comparison": "figures/leakage_risk_comparison.png",
    }


def csv_write(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    """Write a candidate output atomically inside an isolated staging directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(fieldnames), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def json_write(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a candidate JSON report atomically inside an isolated staging directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temporary.replace(path)


def text_write(path: Path, text: str) -> None:
    """Write one staged HTML artifact atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


SOURCE_MANIFEST_FIELDS = [
    "candidate_version",
    "candidate_status",
    "strategy_id",
    "source_path",
    "class_name",
    "source_split_provenance",
    "pixel_sha256",
    "exact_group_id",
    "exact_group_size",
    "is_exact_duplicate_group",
    "canonical_source_path",
    "is_canonical",
    "assignment_unit_id",
    "hard_constraint_basis",
    "direct_confirmed_same_image_candidate_ids",
    "proposed_split",
    "include_in_candidate_manifest",
    "exclusion_or_quarantine_reason",
    "manual_review_status",
    "unresolved_direct_candidate_incident_count",
]
SPLIT_MANIFEST_FIELDS = [
    "candidate_version",
    "candidate_status",
    "strategy_id",
    "canonical_source_path",
    "class_name",
    "pixel_sha256",
    "exact_group_id",
    "exact_group_size",
    "is_exact_duplicate_group",
    "assignment_unit_id",
    "hard_constraint_basis",
    "direct_confirmed_same_image_candidate_ids",
    "proposed_split",
    "include_in_candidate_manifest",
    "exclusion_or_quarantine_reason",
    "split_seed",
]
RISK_FIELDS = [
    "candidate_version",
    "strategy_id",
    "candidate_id",
    "decision_state",
    "integrity_priority",
    "risk_weight",
    "image_a_path",
    "class_a",
    "exact_group_id_a",
    "assignment_unit_id_a",
    "proposed_split_a",
    "image_b_path",
    "class_b",
    "exact_group_id_b",
    "assignment_unit_id_b",
    "proposed_split_b",
    "hamming_distance",
    "similarity",
    "cross_class",
    "source_provenance_cross_split",
    "direct_relationship_placement",
    "is_cross_split_risk",
    "automatic_action",
    "identity_interpretation",
    "decision_sources",
    "evidence_references",
]
CONFIRMED_FIELDS = [
    "candidate_version",
    "strategy_id",
    "candidate_id",
    "decision_state",
    "image_a_path",
    "class_a",
    "exact_group_id_a",
    "assignment_unit_id_a",
    "proposed_split_a",
    "image_b_path",
    "class_b",
    "exact_group_id_b",
    "assignment_unit_id_b",
    "proposed_split_b",
    "same_split_constraint_satisfied",
    "cross_class_label_conflict",
    "quarantined_for_label_review",
    "automatic_label_action",
    "decision_sources",
    "event_ids",
    "evidence_references",
]
CROSS_CLASS_FIELDS = [
    "candidate_version",
    "strategy_id",
    "candidate_id",
    "decision_state",
    "integrity_priority",
    "image_a_path",
    "class_a",
    "exact_group_id_a",
    "assignment_unit_id_a",
    "proposed_split_a",
    "image_b_path",
    "class_b",
    "exact_group_id_b",
    "assignment_unit_id_b",
    "proposed_split_b",
    "hamming_distance",
    "similarity",
    "direct_relationship_placement",
    "automatic_label_action",
    "review_status",
    "decision_sources",
    "evidence_references",
]
OPTIMIZATION_FIELDS = [
    "pass_index",
    "trigger_candidate_id",
    "operation_kind",
    "operation_key",
    "changed_assignment_units",
    "weighted_cross_split_risk_before",
    "weighted_cross_split_risk_after",
    "weighted_cross_split_risk_delta",
    "affected_direct_candidate_ids",
]


def _publish_staged_bundle(staging: Path, output_dir: Path) -> None:
    """Reserve a new candidate directory atomically, then move staged entries into it.

    POSIX directory replacement can overwrite an empty directory.  The destination is
    therefore created with exclusive ``mkdir`` rather than used as a rename replacement
    target.  If publication stops partway through, the reserved output retains an
    ``.incomplete_candidate_bundle`` marker and is never auto-replaced on a later run.
    """
    try:
        output_dir.mkdir()
    except FileExistsError as exception:
        raise SplitV2InputError(
            "Candidate output appeared during staging; refusing to overwrite it: "
            f"{output_dir}"
        ) from exception
    marker = output_dir / ".incomplete_candidate_bundle"
    marker.write_text("candidate publication incomplete\n", encoding="utf-8")
    try:
        children = sorted(staging.iterdir(), key=lambda path: path.name)
        report_name = "candidate_generation_report.json"
        children.sort(key=lambda path: (path.name == report_name, path.name))
        for child in children:
            destination = output_dir / child.name
            if destination.exists():
                raise SplitV2InputError(
                    "Candidate output child appeared during publication; refusing to overwrite it: "
                    f"{destination}"
                )
            os.rename(child, destination)
        marker.unlink()
    except Exception:
        # The reserved directory and marker make partial publication visible and prevent
        # a later automated run from replacing anything that was already published.
        raise


def write_candidate_bundle(
    output_dir: Path,
    payload: Mapping[str, Any],
    comparison_csv: Sequence[Mapping[str, Any]],
) -> None:
    """Publish a complete new v2 candidate bundle without touching existing artifacts."""
    if output_dir.exists():
        raise SplitV2InputError(f"Refusing to replace existing candidate output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".split_v2_staging_", dir=output_dir.parent))
    try:
        figures = create_figures(
            staging,
            payload["reference_evaluation"],
            payload["strategy_a"]["evaluation"],
            payload["strategy_b"]["evaluation"],
        )
        for strategy_key in ("strategy_a", "strategy_b"):
            result = payload[strategy_key]
            strategy_dir = staging / strategy_key
            csv_write(
                strategy_dir / "classification_source_manifest_v2.csv",
                SOURCE_MANIFEST_FIELDS,
                result["source_rows"],
            )
            csv_write(
                strategy_dir / "classification_split_manifest_v2.csv",
                SPLIT_MANIFEST_FIELDS,
                result["split_rows"],
            )
            csv_write(
                strategy_dir / "unresolved_near_duplicate_risk.csv", RISK_FIELDS, result["risk_rows"]
            )
            csv_write(
                strategy_dir / "confirmed_same_image_constraints.csv",
                CONFIRMED_FIELDS,
                result["confirmed_rows"],
            )
            csv_write(
                strategy_dir / "cross_class_conflicts.csv",
                CROSS_CLASS_FIELDS,
                result["cross_class_rows"],
            )
            csv_write(
                strategy_dir / "risk_optimization_log.csv",
                OPTIMIZATION_FIELDS,
                result["optimization_log"],
            )
            result_report = {
                "schema_version": "2.0",
                "candidate_version": CANDIDATE_VERSION,
                "candidate_status": CANDIDATE_STATUS,
                "strategy_id": result["strategy_id"],
                "evaluation": result["evaluation"],
                "risk_aware_optimization": result["optimization"],
                "outputs": {
                    "source_manifest": f"{strategy_key}/classification_source_manifest_v2.csv",
                    "split_manifest": f"{strategy_key}/classification_split_manifest_v2.csv",
                    "unresolved_risk_csv": f"{strategy_key}/unresolved_near_duplicate_risk.csv",
                    "confirmed_constraint_csv": f"{strategy_key}/confirmed_same_image_constraints.csv",
                    "cross_class_conflicts_csv": f"{strategy_key}/cross_class_conflicts.csv",
                    "risk_optimization_log_csv": f"{strategy_key}/risk_optimization_log.csv",
                },
                "limitations": payload["limitations"],
            }
            json_write(strategy_dir / "evaluation_report.json", result_report)
            validation_report = {
                **result["validation"],
                "generated_at_utc": utc_now(),
                "inputs": payload["input_provenance"],
                "outputs": result_report["outputs"],
                "source_artifact_immutability": payload["source_artifact_immutability"],
            }
            json_write(strategy_dir / "validation_report.json", validation_report)

        comparison = dict(payload["comparison"])
        comparison["outputs"] = {
            "comparison_csv": "comparison.csv",
            "comparison_json": "comparison.json",
            "comparison_html": "comparison.html",
            "figures": figures,
            "strategy_a": "strategy_a",
            "strategy_b": "strategy_b",
        }
        comparison_assets = prepare_comparison_embedded_assets(
            staging / "figures", asset_embedding.EmbeddingOptions()
        )
        comparison["html_asset_embedding"] = comparison_assets["metrics"]
        csv_write(
            staging / COMPARISON_CSV_NAME,
            ["metric", REFERENCE_LABEL, STRATEGY_A, STRATEGY_B],
            comparison_csv,
        )
        json_write(staging / COMPARISON_JSON_NAME, comparison)
        text_write(
            staging / COMPARISON_HTML_NAME,
            render_comparison_html(comparison, comparison_csv, comparison_assets),
        )
        json_write(
            staging / "candidate_generation_report.json",
            {
                "schema_version": "2.0",
                "candidate_version": CANDIDATE_VERSION,
                "candidate_status": CANDIDATE_STATUS,
                "generated_at_utc": utc_now(),
                "input_provenance": payload["input_provenance"],
                "source_artifact_immutability": payload["source_artifact_immutability"],
                "reference_evaluation": payload["reference_evaluation"],
                "strategy_a": {
                    "evaluation": payload["strategy_a"]["evaluation"],
                    "validation": payload["strategy_a"]["validation"],
                },
                "strategy_b": {
                    "evaluation": payload["strategy_b"]["evaluation"],
                    "validation": payload["strategy_b"]["validation"],
                    "risk_aware_optimization": payload["strategy_b"]["optimization"],
                },
                "limitations": payload["limitations"],
                "activation": {
                    "strategy_selected": False,
                    "split_activated": False,
                    "models_trained": False,
                    "explicit_user_approval_required": True,
                },
                "outputs": comparison["outputs"],
                "completed_at_utc": utc_now(),
            },
        )
        _publish_staged_bundle(staging, output_dir)
        shutil.rmtree(staging, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def build_candidate_payload(paths: Mapping[str, Path], args: argparse.Namespace) -> JsonDict:
    """Build both candidate strategies entirely in memory before output publication."""
    base = load_base_evidence(paths)
    reference = validate_reference_plan(paths, base["sources_by_path"], base["groups"])
    provided_summary = read_json_object(paths["integrity_summary"], "data_integrity_summary.json")
    fresh_summary = build_current_integrity_summary(paths)
    states = validate_integrity_summary_snapshot(provided_summary, fresh_summary, paths)
    candidate_records = build_direct_candidate_records(
        base["near_candidates"], states, base["groups_by_hash"], base["sources_by_path"]
    )
    units, group_to_unit = build_coassignment_units(base["groups"], candidate_records)
    candidate_records = attach_assignment_units(candidate_records, group_to_unit)
    global_targets, class_targets = split_targets_for_units(base["groups"], units, group_to_unit)

    strategy_a_assignments = assign_units_group_based(
        units, class_targets, seed=args.seed, strategy_id=STRATEGY_A
    )
    strategy_b_assignments, optimization_log, optimization = improve_direct_pair_risk(
        strategy_a_assignments,
        units,
        candidate_records,
        class_targets,
        seed=args.seed,
        max_passes=args.max_risk_passes,
        max_swap_candidates=args.max_swap_candidates,
    )

    # Execute the deterministic assignment paths a second time before any output write.
    reproducible_a = assign_units_group_based(
        units, class_targets, seed=args.seed, strategy_id=STRATEGY_A
    )
    reproducible_b, _, _ = improve_direct_pair_risk(
        reproducible_a,
        units,
        candidate_records,
        class_targets,
        seed=args.seed,
        max_passes=args.max_risk_passes,
        max_swap_candidates=args.max_swap_candidates,
    )
    if strategy_a_assignments != reproducible_a or strategy_b_assignments != reproducible_b:
        raise SplitV2InputError("Fixed-seed v2 generation is not deterministic; no candidate was written.")

    strategy_a = build_strategy_result(
        STRATEGY_A,
        base["groups"],
        base["sources_by_path"],
        units,
        group_to_unit,
        strategy_a_assignments,
        candidate_records,
        class_targets,
        seed=args.seed,
        optimization={
            "method": "none_group_based_baseline",
            "uses_unresolved_candidates_as_hard_constraints": False,
            "uses_phash_transitivity": False,
            "uses_component_identity": False,
        },
    )
    strategy_b = build_strategy_result(
        STRATEGY_B,
        base["groups"],
        base["sources_by_path"],
        units,
        group_to_unit,
        strategy_b_assignments,
        candidate_records,
        class_targets,
        seed=args.seed,
        optimization=optimization,
        optimization_log=optimization_log,
    )

    reference_evaluation = evaluate_group_assignments(
        REFERENCE_LABEL,
        base["groups"],
        reference["group_assignments"],
        candidate_records,
        class_targets=class_targets,
    )
    reference_evaluation["reproducibility"] = {
        "fixed_random_seed": None,
        "assignment_fingerprint": reference_evaluation["assignment_fingerprint"],
        "interpretation": "Read-only existing validated split used only for comparison.",
    }
    split_targets = {
        "target_ratios": {split: planner.SPLIT_RATIOS[split] for split in SPLITS},
        "global_canonical_group_targets": global_targets,
        "by_class_canonical_group_targets": class_targets,
    }
    for evaluation in (
        reference_evaluation,
        strategy_a["evaluation"],
        strategy_b["evaluation"],
    ):
        evaluation["split_targets"] = split_targets
    input_provenance = {
        "quality_report": artifact_metadata(paths["quality"]),
        "exact_duplicates_csv": artifact_metadata(paths["exact"]),
        "near_duplicates_csv": artifact_metadata(paths["near"]),
        "leakage_report": artifact_metadata(paths["leakage"]),
        "integrity_summary": artifact_metadata(paths["integrity_summary"]),
        "decision_ledger": artifact_metadata(paths["decision_ledger"], optional=True),
        "legacy_review_queue": artifact_metadata(paths["legacy_review_queue"], optional=True),
        "component_report": artifact_metadata(paths["component_report"], optional=True),
        "reference_validation_report": artifact_metadata(paths["reference_validation_report"]),
        "reference_plan": reference["input_metadata"],
        "integrity_summary_counts": fresh_summary["summary_counts"],
        "candidate_split_targets": split_targets,
        "pHash_candidate_search_complete": True,
        "reference_plan_enrichment_status": "validated",
    }
    comparison = {
        "schema_version": "2.0",
        "candidate_version": CANDIDATE_VERSION,
        "candidate_status": CANDIDATE_STATUS,
        "generated_at_utc": utc_now(),
        "seed": args.seed,
        "strategy_selection": {
            "selected": None,
            "activation_performed": False,
            "approval_required": True,
        },
        "input_provenance": input_provenance,
        "reference_existing_validated_split": reference_evaluation,
        "strategy_a": strategy_a["evaluation"],
        "strategy_b": strategy_b["evaluation"],
        "strategy_b_risk_aware_optimization": strategy_b["optimization"],
        "comparison_interpretation": {
            "strategy_a": "Exact and direct human-confirmed co-assignment constraints only; unresolved direct pHash relations are reported.",
            "strategy_b": "Same hard constraints plus direct-pair soft-risk reduction without pHash identity or transitivity claims.",
            "existing_validated_split": "Read-only comparison baseline; it is never overwritten or activated by this workflow.",
        },
        "limitations": [
            "No patient, study, acquisition, accession, or series identifier is available, so patient-level independence cannot be established.",
            "Unresolved pHash candidates are not confirmed duplicates and do not cause automatic merging, deletion, quarantine, or relabeling.",
            "Only direct human-confirmed candidate decisions are hard same-split constraints. Component decisions remain non-transitive review records.",
            "Cross-class conflicts are retained for review. This workflow never changes a class label.",
            "The v2 manifests are candidate metadata only. They do not materialize image folders, select a split, or train a model.",
        ],
        "completed_at_utc": utc_now(),
    }
    return {
        "base": base,
        "reference_evaluation": reference_evaluation,
        "strategy_a": strategy_a,
        "strategy_b": strategy_b,
        "input_provenance": input_provenance,
        "comparison": comparison,
        "limitations": comparison["limitations"],
    }


def generate_candidate(paths: Mapping[str, Path], args: argparse.Namespace) -> JsonDict:
    """Perform the complete safe generation flow and publish only a new isolated bundle."""
    before = source_artifact_snapshot(paths["data_root"])
    payload = build_candidate_payload(paths, args)
    after = source_artifact_snapshot(paths["data_root"])
    if before != after:
        raise SplitV2InputError(
            "Source artifacts changed during candidate planning. No v2 output was published. "
            "Investigate the concurrent change and rerun after restoring immutable evidence."
        )
    payload["source_artifact_immutability"] = {
        "status": "passed_before_output_publication",
        "before": before.report_record(),
        "after": after.report_record(),
        "source_images_modified_or_deleted": False,
        "labels_modified": False,
        "source_paths_moved": False,
    }
    rows = comparison_rows(
        payload["reference_evaluation"],
        payload["strategy_a"]["evaluation"],
        payload["strategy_b"]["evaluation"],
    )
    payload["comparison"]["source_artifact_immutability"] = payload["source_artifact_immutability"]
    write_candidate_bundle(paths["output_dir"], payload, rows)
    return payload


def print_summary(payload: Mapping[str, Any], output_dir: Path) -> None:
    """Print only candidate results and the explicit non-activation state."""
    strategy_a = payload["strategy_a"]["evaluation"]["unresolved_near_duplicate_risk"]
    strategy_b = payload["strategy_b"]["evaluation"]["unresolved_near_duplicate_risk"]
    print("NeuroScope AI Leakage-Safe Split v2")
    print(f"Candidate status: {CANDIDATE_STATUS}")
    print(
        "Strategy A unresolved direct cross-split relationships: "
        f"{strategy_a['cross_split_candidate_relationship_count']}"
    )
    print(
        "Strategy B unresolved direct cross-split relationships: "
        f"{strategy_b['cross_split_candidate_relationship_count']}"
    )
    print(f"Comparison report: {output_dir / 'comparison.html'}")
    print("No strategy was selected, activated, materialized, or used for model training.")


def main(argv: list[str] | None = None) -> int:
    """Run v2 candidate generation in the approved SageMaker project only."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        ensure_sagemaker_runtime()
        if args.refresh_comparison_html_only:
            output_dir, html_path, comparison_json_path, comparison_csv_path = (
                comparison_paths_from_args(args)
            )
            summary = refresh_comparison_html(
                html_path,
                comparison_json_path,
                comparison_csv_path,
                output_dir / "figures",
                comparison_embedding_options(args),
            )
            print("Leakage-Safe Split v2 comparison HTML refreshed")
            print(f"HTML: {html_path}")
            print(
                "Embedded figures / unavailable figures: "
                f"{summary['figure_embedded_count']} / {summary['figure_unavailable_count']}"
            )
            return 0
        paths = validate_arguments(args)
        payload = generate_candidate(paths, args)
    except (
        SplitV2InputError,
        planner.PlanInputError,
        integrity.DataIntegrityReviewError,
        near_review.ReviewInputError,
        RuntimeError,
        OSError,
        ValueError,
        json.JSONDecodeError,
        csv.Error,
    ) as exception:
        LOGGER.error("Leakage-Safe Split v2 candidate was not generated: %s", exception)
        return 2
    print_summary(payload, paths["output_dir"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
