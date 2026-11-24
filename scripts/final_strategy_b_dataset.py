"""Create a conservative final Strategy B dataset candidate and freeze it after approval.

The candidate action only excludes canonical exact groups from Strategy B's existing
assignments. It never moves or relabels raw images. The approval action is separate,
requires an explicit flag and human metadata, revalidates all current evidence, and
writes a hash-bound approved manifest that remains not activated for model training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import data_integrity_review as integrity
import generate_leakage_safe_split_v2 as split_v2
import plan_group_stratified_split as planner
import strategy_b_final_review as final_review


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "classification"
V2_ROOT = REPORTS_DIR / "split_v2"
DEFAULT_STRATEGY_B_DIR = V2_ROOT / "strategy_b"
DEFAULT_FINAL_CANDIDATE_DIR = V2_ROOT / "final_dataset_candidate_v1"

FINAL_POLICY_VERSION = "strategy-b-conservative-direct-exclusion-v1"
FINAL_CANDIDATE_VERSION = "strategy-b-final-dataset-candidate-v1"
FINAL_CANDIDATE_STATUS = "candidate_not_approved_requires_explicit_approval"
FINAL_VALIDATION_STATUS = "passed_final_candidate_constraints"
APPROVAL_VERSION = "strategy-b-final-dataset-approval-v1"
APPROVAL_STATUS = "approved_frozen_not_activated"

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

FINAL_SOURCE_MANIFEST_FIELDS = [
    "final_candidate_version",
    "final_candidate_status",
    "final_policy_version",
    "parent_candidate_version",
    "parent_strategy_id",
    "source_path",
    "class_name",
    "source_split_provenance",
    "pixel_sha256",
    "exact_group_id",
    "exact_group_size",
    "is_exact_duplicate_group",
    "canonical_source_path",
    "is_canonical",
    "strategy_b_proposed_split",
    "final_assignment_bucket",
    "include_in_final_manifest",
    "exclusion_reasons",
    "evidence_candidate_ids",
]
FINAL_SPLIT_MANIFEST_FIELDS = [
    "final_candidate_version",
    "final_candidate_status",
    "final_policy_version",
    "parent_candidate_version",
    "parent_strategy_id",
    "canonical_source_path",
    "class_name",
    "pixel_sha256",
    "exact_group_id",
    "exact_group_size",
    "is_exact_duplicate_group",
    "strategy_b_proposed_split",
    "final_assignment_bucket",
    "include_in_final_manifest",
    "exclusion_reasons",
    "evidence_candidate_ids",
    "parent_assignment_fingerprint",
]
FINAL_EXCLUSION_FIELDS = [
    "final_candidate_version",
    "final_policy_version",
    "exact_group_id",
    "canonical_source_path",
    "class_name",
    "strategy_b_proposed_split",
    "exclusion_reasons",
    "evidence_candidate_ids",
]
APPROVED_MANIFEST_FIELDS = [
    "approval_version",
    "approval_status",
    "final_candidate_version",
    "final_policy_version",
    "parent_strategy_id",
    "final_assignment_fingerprint",
    "canonical_source_path",
    "class_name",
    "pixel_sha256",
    "exact_group_id",
    "strategy_b_proposed_split",
    "approved_assignment_bucket",
    "include_in_approved_manifest",
    "exclusion_reasons",
    "evidence_candidate_ids",
]

LOGGER = logging.getLogger("neuroscope.final_strategy_b_dataset")
JsonDict = dict[str, Any]


class FinalDatasetError(ValueError):
    """Raised when conservative finalization or approval cannot be performed safely."""


def utc_now() -> str:
    """Return an explicit UTC timestamp for candidate and approval provenance."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def configure_logging(level: str) -> None:
    """Use terminal-only logging for final dataset readiness operations."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def project_relative(path: Path) -> str:
    """Render a project-contained artifact path portably."""
    return split_v2.project_relative(path)


def resolve_project_path(path: Path, *, must_exist: bool, directory: bool = False) -> Path:
    """Use the established project-boundary resolver with finalization-specific errors."""
    try:
        return split_v2.resolve_project_path(path, must_exist=must_exist, directory=directory)
    except split_v2.SplitV2InputError as exception:
        raise FinalDatasetError(str(exception)) from exception


def resolve_reports_artifact_path(path: Path, *, must_exist: bool, directory: bool = False) -> Path:
    """Resolve a reports-contained non-symlink artifact or output target."""
    try:
        split_v2.reject_symlink_components(path)
    except split_v2.SplitV2InputError as exception:
        raise FinalDatasetError(str(exception)) from exception
    resolved = resolve_project_path(path, must_exist=must_exist, directory=directory)
    if not split_v2.is_within(REPORTS_DIR, resolved):
        raise FinalDatasetError(f"Final dataset artifacts must remain below reports/: {path}")
    return resolved


def sha256_file(path: Path) -> str:
    """Hash an artifact incrementally."""
    return split_v2.sha256_file(path)


def artifact_metadata(path: Path, *, optional: bool = False) -> JsonDict:
    """Capture a current immutable input metadata record."""
    try:
        return split_v2.artifact_metadata(path, optional=optional)
    except split_v2.SplitV2InputError as exception:
        raise FinalDatasetError(str(exception)) from exception


def require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    """Require a JSON object where the output schema declares one."""
    if not isinstance(value, Mapping):
        raise FinalDatasetError(f"{field} must be a JSON object.")
    return value


def require_text(value: Any, field: str, *, allow_blank: bool = False) -> str:
    """Reject blank or line-breaking data in approval and manifest fields."""
    if not isinstance(value, str):
        raise FinalDatasetError(f"{field} must be text.")
    normalized = value.strip()
    if not normalized and not allow_blank:
        raise FinalDatasetError(f"{field} must not be blank.")
    if "\x00" in normalized or "\r" in normalized or "\n" in normalized:
        raise FinalDatasetError(f"{field} must not contain line breaks or NUL.")
    return normalized


def parse_bool(value: Any, field: str, row_number: int) -> bool:
    """Parse explicit CSV booleans without accepting implicit truthiness."""
    normalized = str(value or "").strip().casefold()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise FinalDatasetError(f"{field} in row {row_number} must be true or false.")


def read_csv_exact(path: Path, fields: Sequence[str], label: str) -> list[dict[str, str]]:
    """Read one evidence CSV only when its stable schema exactly matches."""
    if path.is_symlink() or not path.is_file():
        raise FinalDatasetError(f"{label} must be a regular file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(fields):
            raise FinalDatasetError(f"{label} does not match the expected stable CSV schema.")
        result: list[dict[str, str]] = []
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise FinalDatasetError(f"{label} row {row_number} has extra fields.")
            result.append({field: row.get(field, "") for field in fields})
    return result


def json_write(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a staged JSON report atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temporary.replace(path)


def csv_write(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    """Write a staged CSV report atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def common_evidence_paths_from_args(args: argparse.Namespace, *, require_data_root: bool) -> JsonDict:
    """Resolve the validated baseline and reference-plan evidence for a final action."""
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
    paths = {key: resolve_reports_artifact_path(value, must_exist=True) for key, value in required.items()}
    paths["data_root"] = resolve_project_path(
        args.data_root, must_exist=require_data_root, directory=True
    )
    for key, value in {
        "decision_ledger": args.decision_ledger,
        "legacy_review_queue": args.legacy_review_queue,
        "component_report": args.component_report,
    }.items():
        resolved = resolve_reports_artifact_path(value, must_exist=False)
        if resolved.exists() and (resolved.is_symlink() or not resolved.is_file()):
            raise FinalDatasetError(f"Optional evidence must be a regular file when present: {resolved}")
        paths[key] = resolved
    return paths


def load_parent_source_manifest(
    source_manifest_path: Path,
    base: Mapping[str, Any],
    split_by_group: Mapping[str, Mapping[str, Any]],
) -> dict[str, JsonDict]:
    """Verify full parent source traceability against the re-inventoried raw dataset."""
    rows = final_review.read_csv_exact(
        source_manifest_path, split_v2.SOURCE_MANIFEST_FIELDS, "Strategy B source manifest"
    )
    sources_by_path = base["sources_by_path"]
    groups_by_id = base["groups_by_id"]
    by_path: dict[str, JsonDict] = {}
    rows_by_group: dict[str, list[JsonDict]] = defaultdict(list)
    for row_number, row in enumerate(rows, start=2):
        if any(
            (
                row.get("candidate_version") != split_v2.CANDIDATE_VERSION,
                row.get("candidate_status") != split_v2.CANDIDATE_STATUS,
                row.get("strategy_id") != split_v2.STRATEGY_B,
            )
        ):
            raise FinalDatasetError(f"Strategy B source manifest row {row_number} is not a current candidate row.")
        source_path = final_review.safe_source_path(row.get("source_path"), "source_path", row_number)
        if source_path in by_path or source_path not in sources_by_path:
            raise FinalDatasetError("Strategy B source manifest does not provide unique current source coverage.")
        source = sources_by_path[source_path]
        group_id = require_text(row.get("exact_group_id"), f"source row {row_number} exact_group_id")
        group = groups_by_id.get(group_id)
        if group is None or source_path not in group.member_paths:
            raise FinalDatasetError(f"Strategy B source manifest row {row_number} has invalid exact-group membership.")
        if any(
            (
                row.get("class_name") != source.class_name,
                row.get("source_split_provenance") != source.provenance_split,
                row.get("pixel_sha256", "").lower() != source.pixel_sha256,
                row.get("canonical_source_path") != group.canonical_path,
                row.get("proposed_split") != split_by_group[group_id]["proposed_split"],
            )
        ):
            raise FinalDatasetError(f"Strategy B source manifest row {row_number} differs from current source evidence.")
        is_canonical = parse_bool(row.get("is_canonical"), "is_canonical", row_number)
        include = parse_bool(row.get("include_in_candidate_manifest"), "include_in_candidate_manifest", row_number)
        expected_canonical = source_path == group.canonical_path
        if is_canonical != expected_canonical or include != (expected_canonical and row.get("proposed_split") in split_v2.SPLITS):
            raise FinalDatasetError(f"Strategy B source manifest row {row_number} has invalid canonical inclusion flags.")
        normalized = {
            **row,
            "source_path": source_path,
            "exact_group_id": group_id,
            "is_canonical": is_canonical,
            "include_in_candidate_manifest": include,
        }
        by_path[source_path] = normalized
        rows_by_group[group_id].append(normalized)
    if set(by_path) != set(sources_by_path):
        raise FinalDatasetError("Strategy B source manifest does not cover the current source inventory exactly.")
    for group_id, group in groups_by_id.items():
        members = rows_by_group.get(group_id, [])
        if len(members) != group.member_count or sum(row["is_canonical"] for row in members) != 1:
            raise FinalDatasetError(f"Strategy B source manifest is incomplete for exact group {group_id}.")
    return by_path


def load_finalization_context(args: argparse.Namespace) -> JsonDict:
    """Reconcile current source and human-review evidence with immutable Strategy B files."""
    paths = common_evidence_paths_from_args(args, require_data_root=True)
    strategy_b_dir = resolve_reports_artifact_path(args.strategy_b_dir, must_exist=True, directory=True)
    try:
        base = split_v2.load_base_evidence(paths)
        reference = split_v2.validate_reference_plan(paths, base["sources_by_path"], base["groups"])
        fresh_summary = split_v2.build_current_integrity_summary(paths)
        states = split_v2.extract_candidate_decisions(fresh_summary)
        records = split_v2.build_direct_candidate_records(
            base["near_candidates"], states, base["groups_by_hash"], base["sources_by_path"]
        )
    except split_v2.SplitV2InputError as exception:
        raise FinalDatasetError(str(exception)) from exception
    try:
        parent = final_review.load_strategy_b_bundle(
            strategy_b_dir, near_duplicates_path=paths["near"]
        )
    except final_review.FinalReviewError as exception:
        raise FinalDatasetError(str(exception)) from exception
    split_by_group = parent["split_by_group"]
    if set(split_by_group) != set(base["groups_by_id"]):
        raise FinalDatasetError("Strategy B split manifest no longer covers the complete current exact-group inventory.")
    parent_source_by_path = load_parent_source_manifest(
        parent["paths"]["source_manifest"], base, split_by_group
    )
    assignments = {group_id: row["proposed_split"] for group_id, row in split_by_group.items()}
    parent_fingerprint = split_v2.assignment_fingerprint(assignments)
    evaluation = parent["evaluation"]
    if evaluation.get("assignment_fingerprint") != parent_fingerprint:
        raise FinalDatasetError("Strategy B evaluation assignment fingerprint does not match its split manifest.")
    return {
        "paths": paths,
        "strategy_b_dir": strategy_b_dir,
        "base": base,
        "reference": reference,
        "fresh_summary": fresh_summary,
        "candidate_records": records,
        "parent": parent,
        "parent_source_by_path": parent_source_by_path,
        "parent_assignments": assignments,
        "parent_assignment_fingerprint": parent_fingerprint,
    }


def derive_conservative_exclusions(context: Mapping[str, Any]) -> tuple[dict[str, list[str]], dict[str, set[str]]]:
    """Derive explicit direct-evidence exclusions without asserting unresolved identity.

    A group is excluded only because an explicit policy governs a known direct risk:
    an unresolved pair still crossing Strategy B splits, an unresolved cross-class pair,
    a new direct confirmed same-image pair crossing the historical B assignment, or a
    parent Strategy B Quarantine bucket. No pHash component or transitive relation is used.
    """
    reasons: dict[str, list[str]] = defaultdict(list)
    evidence_ids: dict[str, set[str]] = defaultdict(set)
    assignments = context["parent_assignments"]
    parent = context["parent"]
    for group_id, parent_row in parent["split_by_group"].items():
        if parent_row["proposed_split"] not in split_v2.SPLITS or not parent_row["include_in_candidate_manifest"]:
            reason = parent_row["exclusion_or_quarantine_reason"] or "parent_strategy_b_quarantine"
            reasons[group_id].append("parent_strategy_b_" + reason)
    for candidate in context["candidate_records"]:
        left, right = candidate["group_id_a"], candidate["group_id_b"]
        left_split, right_split = assignments[left], assignments[right]
        if candidate["decision_state"] in split_v2.UNRESOLVED_DECISION_STATES:
            if left_split in split_v2.SPLITS and right_split in split_v2.SPLITS and left_split != right_split:
                for group_id in (left, right):
                    reasons[group_id].append("unresolved_direct_cross_split_candidate")
                    evidence_ids[group_id].add(candidate["candidate_id"])
            if candidate["cross_class"]:
                for group_id in (left, right):
                    reasons[group_id].append("unresolved_direct_cross_class_candidate")
                    evidence_ids[group_id].add(candidate["candidate_id"])
        elif candidate["decision_state"] == "same_image_variant":
            if candidate["cross_class"]:
                for group_id in (left, right):
                    reasons[group_id].append("confirmed_same_image_variant_cross_class_label_conflict")
                    evidence_ids[group_id].add(candidate["candidate_id"])
            if left_split != right_split:
                for group_id in (left, right):
                    reasons[group_id].append("confirmed_same_image_variant_crosses_parent_strategy_b")
                    evidence_ids[group_id].add(candidate["candidate_id"])
    return (
        {group_id: sorted(set(values)) for group_id, values in reasons.items()},
        {group_id: set(values) for group_id, values in evidence_ids.items()},
    )


def final_assignments_from_exclusions(
    parent_assignments: Mapping[str, str], reasons_by_group: Mapping[str, Sequence[str]]
) -> dict[str, str]:
    """Preserve Strategy B assignments for included groups and mark policy exclusions only."""
    assignments: dict[str, str] = {}
    for group_id, parent_split in parent_assignments.items():
        assignments[group_id] = "Excluded" if reasons_by_group.get(group_id) else parent_split
        if assignments[group_id] not in (*split_v2.SPLITS, "Excluded"):
            raise FinalDatasetError("Final assignment must be a normal split or Excluded.")
    return assignments


def final_assignment_fingerprint(assignments: Mapping[str, str]) -> str:
    """Fingerprint complete final assignment buckets in deterministic exact-group order."""
    digest = hashlib.sha256()
    for group_id, bucket in sorted(assignments.items()):
        digest.update(f"{group_id}\t{bucket}\n".encode("utf-8"))
    return digest.hexdigest()


def evidence_fingerprint(context: Mapping[str, Any]) -> tuple[str, JsonDict]:
    """Fingerprint every current input that can affect a conservative final candidate."""
    paths = context["paths"]
    records = {
        candidate["candidate_id"]: {
            "decision_state": candidate["decision_state"],
            "integrity_priority": candidate["integrity_priority"],
            "cross_class": candidate["cross_class"],
            "group_id_a": candidate["group_id_a"],
            "group_id_b": candidate["group_id_b"],
        }
        for candidate in context["candidate_records"]
    }
    metadata = {
        "quality_report": artifact_metadata(paths["quality"]),
        "exact_duplicates_csv": artifact_metadata(paths["exact"]),
        "near_duplicates_csv": artifact_metadata(paths["near"]),
        "leakage_report": artifact_metadata(paths["leakage"]),
        "decision_ledger": artifact_metadata(paths["decision_ledger"], optional=True),
        "legacy_review_queue": artifact_metadata(paths["legacy_review_queue"], optional=True),
        "component_report": artifact_metadata(paths["component_report"], optional=True),
        "reference_plan": context["reference"]["input_metadata"],
        "strategy_b_artifacts": context["parent"]["artifact_metadata"],
        "parent_assignment_fingerprint": context["parent_assignment_fingerprint"],
        "candidate_decision_states": records,
    }
    canonical = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), metadata


def build_final_manifest_rows(
    context: Mapping[str, Any],
    final_assignments: Mapping[str, str],
    reasons_by_group: Mapping[str, Sequence[str]],
    evidence_ids_by_group: Mapping[str, set[str]],
) -> tuple[list[JsonDict], list[JsonDict], list[JsonDict]]:
    """Build full-source, canonical, and exclusion sidecars without changing source data."""
    source_rows: list[JsonDict] = []
    split_rows: list[JsonDict] = []
    exclusion_rows: list[JsonDict] = []
    base = context["base"]
    parent_assignments = context["parent_assignments"]
    parent_fingerprint = context["parent_assignment_fingerprint"]
    for group in base["groups"]:
        group_id = group.group_id
        final_bucket = final_assignments[group_id]
        reasons = sorted(reasons_by_group.get(group_id, []))
        evidence_ids = sorted(evidence_ids_by_group.get(group_id, set()))
        included = final_bucket in split_v2.SPLITS
        reasons_json = json.dumps(reasons, ensure_ascii=False)
        evidence_json = json.dumps(evidence_ids, ensure_ascii=False)
        for source_path in group.member_paths:
            source = base["sources_by_path"][source_path]
            is_canonical = source_path == group.canonical_path
            row_reasons = list(reasons)
            if not included and not row_reasons:
                row_reasons.append("parent_strategy_b_not_included")
            if included and not is_canonical:
                row_reasons.append("exact_duplicate_noncanonical")
            source_rows.append(
                {
                    "final_candidate_version": FINAL_CANDIDATE_VERSION,
                    "final_candidate_status": FINAL_CANDIDATE_STATUS,
                    "final_policy_version": FINAL_POLICY_VERSION,
                    "parent_candidate_version": split_v2.CANDIDATE_VERSION,
                    "parent_strategy_id": split_v2.STRATEGY_B,
                    "source_path": source_path,
                    "class_name": source.class_name,
                    "source_split_provenance": source.provenance_split,
                    "pixel_sha256": source.pixel_sha256,
                    "exact_group_id": group_id,
                    "exact_group_size": group.member_count,
                    "is_exact_duplicate_group": group.is_exact_duplicate_group,
                    "canonical_source_path": group.canonical_path,
                    "is_canonical": is_canonical,
                    "strategy_b_proposed_split": parent_assignments[group_id],
                    "final_assignment_bucket": final_bucket,
                    "include_in_final_manifest": bool(included and is_canonical),
                    "exclusion_reasons": json.dumps(sorted(set(row_reasons)), ensure_ascii=False),
                    "evidence_candidate_ids": evidence_json,
                }
            )
        split_rows.append(
            {
                "final_candidate_version": FINAL_CANDIDATE_VERSION,
                "final_candidate_status": FINAL_CANDIDATE_STATUS,
                "final_policy_version": FINAL_POLICY_VERSION,
                "parent_candidate_version": split_v2.CANDIDATE_VERSION,
                "parent_strategy_id": split_v2.STRATEGY_B,
                "canonical_source_path": group.canonical_path,
                "class_name": group.class_name,
                "pixel_sha256": group.pixel_sha256,
                "exact_group_id": group_id,
                "exact_group_size": group.member_count,
                "is_exact_duplicate_group": group.is_exact_duplicate_group,
                "strategy_b_proposed_split": parent_assignments[group_id],
                "final_assignment_bucket": final_bucket,
                "include_in_final_manifest": included,
                "exclusion_reasons": reasons_json,
                "evidence_candidate_ids": evidence_json,
                "parent_assignment_fingerprint": parent_fingerprint,
            }
        )
        if not included:
            exclusion_rows.append(
                {
                    "final_candidate_version": FINAL_CANDIDATE_VERSION,
                    "final_policy_version": FINAL_POLICY_VERSION,
                    "exact_group_id": group_id,
                    "canonical_source_path": group.canonical_path,
                    "class_name": group.class_name,
                    "strategy_b_proposed_split": parent_assignments[group_id],
                    "exclusion_reasons": reasons_json,
                    "evidence_candidate_ids": evidence_json,
                }
            )
    source_rows.sort(key=lambda row: row["source_path"])
    split_rows.sort(key=lambda row: (row["final_assignment_bucket"], row["class_name"], row["canonical_source_path"]))
    exclusion_rows.sort(key=lambda row: (row["class_name"], row["canonical_source_path"]))
    return source_rows, split_rows, exclusion_rows


def evaluate_final_candidate(
    context: Mapping[str, Any], final_assignments: Mapping[str, str], reasons_by_group: Mapping[str, Sequence[str]]
) -> JsonDict:
    """Account for all final inclusions and prove direct residual risks lack two included endpoints."""
    groups = context["base"]["groups"]
    by_split = Counter()
    by_class_split: dict[str, Counter[str]] = defaultdict(Counter)
    excluded_by_reason = Counter()
    raw_by_split = Counter()
    for group in groups:
        bucket = final_assignments[group.group_id]
        raw_by_split[bucket] += group.member_count
        if bucket in split_v2.SPLITS:
            by_split[bucket] += 1
            by_class_split[group.class_name][bucket] += 1
        else:
            for reason in reasons_by_group.get(group.group_id, ["parent_strategy_b_not_included"]):
                excluded_by_reason[reason] += 1
    remaining_cross_split: list[str] = []
    remaining_cross_class: list[str] = []
    remaining_confirmed: list[str] = []
    for candidate in context["candidate_records"]:
        left, right = candidate["group_id_a"], candidate["group_id_b"]
        left_bucket, right_bucket = final_assignments[left], final_assignments[right]
        both_included = left_bucket in split_v2.SPLITS and right_bucket in split_v2.SPLITS
        if candidate["decision_state"] in split_v2.UNRESOLVED_DECISION_STATES:
            if both_included and left_bucket != right_bucket:
                remaining_cross_split.append(candidate["candidate_id"])
            if candidate["cross_class"] and both_included:
                remaining_cross_class.append(candidate["candidate_id"])
        elif candidate["decision_state"] == "same_image_variant" and both_included and (
            left_bucket != right_bucket or candidate["cross_class"]
        ):
            remaining_confirmed.append(candidate["candidate_id"])
    if remaining_cross_split or remaining_cross_class or remaining_confirmed:
        raise FinalDatasetError(
            "Conservative final policy left known direct evidence between included samples: "
            f"cross_split={len(remaining_cross_split)}, cross_class={len(remaining_cross_class)}, "
            f"confirmed={len(remaining_confirmed)}."
        )
    b_distribution = {
        row["class_name"]: row["canonical_model_images_by_split"]
        for row in context["parent"]["evaluation"].get("class_distribution", [])
    }
    class_rows = []
    for class_name in sorted({group.class_name for group in groups}, key=str.casefold):
        final_counts = {split: by_class_split[class_name][split] for split in split_v2.SPLITS}
        parent_counts = {split: b_distribution.get(class_name, {}).get(split, 0) for split in split_v2.SPLITS}
        class_rows.append(
            {
                "class_name": class_name,
                "strategy_b_counts": parent_counts,
                "final_counts": final_counts,
                "excluded_canonical_groups": sum(parent_counts.values()) - sum(final_counts.values()),
                "per_split_change": {split: final_counts[split] - parent_counts[split] for split in split_v2.SPLITS},
            }
        )
    return {
        "included_canonical_group_count": sum(by_split.values()),
        "excluded_canonical_group_count": len(groups) - sum(by_split.values()),
        "raw_source_path_count": sum(group.member_count for group in groups),
        "per_split_included_canonical_counts": {split: by_split[split] for split in split_v2.SPLITS},
        "per_split_associated_raw_source_path_counts": {
            bucket: raw_by_split[bucket] for bucket in (*split_v2.SPLITS, "Excluded")
        },
        "class_balance_changes": class_rows,
        "exclusion_reasons": [
            {"reason": reason, "excluded_canonical_group_count": count}
            for reason, count in sorted(excluded_by_reason.items())
        ],
        "remaining_unresolved_direct_cross_split_relationships_between_included_samples": 0,
        "remaining_unresolved_direct_cross_class_relationships_between_included_samples": 0,
        "remaining_confirmed_same_image_relationships_between_included_splits": 0,
        "exact_duplicate_groups_spanning_final_assignment_buckets": 0,
        "phash_transitivity_assumption": False,
        "component_identity_assumption": False,
    }


def validate_final_manifest_rows(
    context: Mapping[str, Any],
    source_rows: Sequence[Mapping[str, Any]],
    split_rows: Sequence[Mapping[str, Any]],
    final_assignments: Mapping[str, str],
) -> JsonDict:
    """Prove persisted final manifest accounting, exact isolation, and exclusion semantics."""
    base = context["base"]
    sources_by_path = base["sources_by_path"]
    groups_by_id = base["groups_by_id"]
    source_by_path: dict[str, Mapping[str, Any]] = {}
    group_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in source_rows:
        source_path = row.get("source_path")
        if not isinstance(source_path, str) or source_path in source_by_path or source_path not in sources_by_path:
            raise FinalDatasetError("Final source manifest has invalid source path coverage.")
        source = sources_by_path[source_path]
        if any(
            (
                row.get("final_candidate_version") != FINAL_CANDIDATE_VERSION,
                row.get("final_candidate_status") != FINAL_CANDIDATE_STATUS,
                row.get("final_policy_version") != FINAL_POLICY_VERSION,
                row.get("class_name") != source.class_name,
                row.get("source_split_provenance") != source.provenance_split,
                row.get("pixel_sha256") != source.pixel_sha256,
            )
        ):
            raise FinalDatasetError("Final source manifest changed immutable source metadata.")
        group_id = row.get("exact_group_id")
        if not isinstance(group_id, str) or group_id not in groups_by_id:
            raise FinalDatasetError("Final source manifest has an unknown exact group.")
        source_by_path[source_path] = row
        group_rows[group_id].append(row)
    if set(source_by_path) != set(sources_by_path):
        raise FinalDatasetError("Final source manifest does not trace every raw source path exactly once.")
    split_by_group = {row.get("exact_group_id"): row for row in split_rows}
    if len(split_by_group) != len(split_rows) or set(split_by_group) != set(groups_by_id):
        raise FinalDatasetError("Final canonical manifest does not cover exact groups exactly once.")
    for group_id, group in groups_by_id.items():
        rows = group_rows[group_id]
        split_row = split_by_group[group_id]
        bucket = final_assignments[group_id]
        if len(rows) != group.member_count or {row.get("final_assignment_bucket") for row in rows} != {bucket}:
            raise FinalDatasetError(f"Exact group {group_id} spans final assignment buckets.")
        canonical = [row for row in rows if row.get("is_canonical") is True]
        if len(canonical) != 1 or canonical[0].get("source_path") != group.canonical_path:
            raise FinalDatasetError(f"Exact group {group_id} has invalid canonical row traceability.")
        included = bucket in split_v2.SPLITS
        if bool(split_row.get("include_in_final_manifest")) != included:
            raise FinalDatasetError(f"Final canonical manifest inclusion is inconsistent for {group_id}.")
        for row in rows:
            expected = included and row.get("is_canonical") is True
            if bool(row.get("include_in_final_manifest")) != expected:
                raise FinalDatasetError(f"Final source inclusion is inconsistent for {group_id}.")
    return {
        "source_manifest_complete_immutable_coverage": True,
        "exact_duplicate_group_isolation": True,
        "one_canonical_row_per_exact_group": True,
        "no_source_images_or_labels_modified": True,
    }


def build_final_candidate(context: Mapping[str, Any]) -> JsonDict:
    """Build a deterministic conservative final candidate entirely in memory."""
    reasons_by_group, evidence_ids_by_group = derive_conservative_exclusions(context)
    final_assignments = final_assignments_from_exclusions(
        context["parent_assignments"], reasons_by_group
    )
    source_rows, split_rows, exclusion_rows = build_final_manifest_rows(
        context, final_assignments, reasons_by_group, evidence_ids_by_group
    )
    evaluation = evaluate_final_candidate(context, final_assignments, reasons_by_group)
    validation_checks = validate_final_manifest_rows(
        context, source_rows, split_rows, final_assignments
    )
    assignment_digest = final_assignment_fingerprint(final_assignments)
    evidence_digest, input_metadata = evidence_fingerprint(context)
    evaluation["final_assignment_fingerprint"] = assignment_digest
    evaluation["current_evidence_fingerprint"] = evidence_digest
    validation = {
        "schema_version": "1.0",
        "final_candidate_version": FINAL_CANDIDATE_VERSION,
        "final_candidate_status": FINAL_CANDIDATE_STATUS,
        "final_policy_version": FINAL_POLICY_VERSION,
        "validation_status": FINAL_VALIDATION_STATUS,
        "checks": {
            **validation_checks,
            "no_known_unresolved_cross_split_direct_candidate_between_included_samples": True,
            "no_known_unresolved_cross_class_direct_candidate_between_included_samples": True,
            "no_confirmed_same_image_relationship_between_included_splits": True,
            "parent_strategy_b_validation_status": "passed_candidate_constraints",
            "shared_weighting_definition_verified": True,
        },
        "limitations": [
            "Passing this final candidate validation does not establish patient, study, acquisition, accession, or series independence.",
            "Excluded unresolved pHash candidates remain unresolved; exclusion is a conservative policy choice, not a duplicate or label conclusion.",
            "This candidate remains unapproved and not activated for model training.",
        ],
    }
    return {
        "final_assignments": final_assignments,
        "reasons_by_group": reasons_by_group,
        "evidence_ids_by_group": evidence_ids_by_group,
        "source_rows": source_rows,
        "split_rows": split_rows,
        "exclusion_rows": exclusion_rows,
        "evaluation": evaluation,
        "validation": validation,
        "input_metadata": input_metadata,
        "assignment_fingerprint": assignment_digest,
        "evidence_fingerprint": evidence_digest,
    }


def write_final_candidate_output(output_dir: Path, context: Mapping[str, Any], candidate: Mapping[str, Any], source_immutability: Mapping[str, Any]) -> None:
    """Publish a new conservative candidate directory without overwriting any prior evidence."""
    if output_dir.exists():
        raise FinalDatasetError(f"Refusing to overwrite existing final candidate output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".final_strategy_b_candidate_", dir=output_dir.parent))
    try:
        csv_write(staging / "final_source_manifest.csv", FINAL_SOURCE_MANIFEST_FIELDS, candidate["source_rows"])
        csv_write(staging / "final_split_manifest.csv", FINAL_SPLIT_MANIFEST_FIELDS, candidate["split_rows"])
        csv_write(staging / "final_exclusions.csv", FINAL_EXCLUSION_FIELDS, candidate["exclusion_rows"])
        validation = {
            **candidate["validation"],
            "generated_at_utc": utc_now(),
            "input_artifact_metadata": candidate["input_metadata"],
            "source_artifact_immutability": source_immutability,
            "assignment_fingerprint": candidate["assignment_fingerprint"],
            "evidence_fingerprint": candidate["evidence_fingerprint"],
            "outputs": {
                "source_manifest": "final_source_manifest.csv",
                "split_manifest": "final_split_manifest.csv",
                "exclusions": "final_exclusions.csv",
            },
        }
        json_write(staging / "final_validation_report.json", validation)
        policy_report = {
            "schema_version": "1.0",
            "final_candidate_version": FINAL_CANDIDATE_VERSION,
            "final_candidate_status": FINAL_CANDIDATE_STATUS,
            "final_policy_version": FINAL_POLICY_VERSION,
            "generated_at_utc": utc_now(),
            "parent_strategy_b": {
                "path": project_relative(context["strategy_b_dir"]),
                "assignment_fingerprint": context["parent_assignment_fingerprint"],
                "candidate_status": split_v2.CANDIDATE_STATUS,
            },
            "policy": {
                "unresolved_direct_cross_split_action": "exclude_both_affected_canonical_groups",
                "unresolved_direct_cross_class_action": "exclude_both_affected_canonical_groups",
                "confirmed_same_image_crossing_parent_strategy_b_action": "exclude_both_affected_canonical_groups",
                "confirmed_same_image_cross_class_action": "exclude_both_affected_canonical_groups",
                "automatic_duplicate_confirmation": False,
                "automatic_label_resolution": False,
                "phash_transitivity_assumption": False,
                "component_identity_assumption": False,
            },
            "input_artifact_metadata": candidate["input_metadata"],
            "source_artifact_immutability": source_immutability,
            "assignment_fingerprint": candidate["assignment_fingerprint"],
            "evidence_fingerprint": candidate["evidence_fingerprint"],
            "evaluation": candidate["evaluation"],
            "validation": candidate["validation"],
            "safety": {
                "strategy_b_candidate_modified": False,
                "source_images_modified_or_deleted": False,
                "labels_modified": False,
                "existing_review_decisions_modified": False,
                "dataset_activated": False,
                "model_training_performed": False,
            },
            "outputs": {
                "source_manifest": "final_source_manifest.csv",
                "split_manifest": "final_split_manifest.csv",
                "exclusions": "final_exclusions.csv",
                "validation": "final_validation_report.json",
            },
            "completed_at_utc": utc_now(),
        }
        json_write(staging / "final_dataset_policy_report.json", policy_report)
        split_v2._publish_staged_bundle(staging, output_dir)
        shutil.rmtree(staging, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def generate_final_candidate(args: argparse.Namespace) -> JsonDict:
    """Generate the policy candidate after source stability checks spanning all evidence reads."""
    initial_paths = common_evidence_paths_from_args(args, require_data_root=True)
    source_before_context = split_v2.source_artifact_snapshot(initial_paths["data_root"])
    context = load_finalization_context(args)
    source_after_context = split_v2.source_artifact_snapshot(context["paths"]["data_root"])
    if source_before_context != source_after_context:
        raise FinalDatasetError(
            "Source artifacts changed while final candidate evidence was inventoried; no output was published."
        )
    candidate = build_final_candidate(context)
    repeated = build_final_candidate(context)
    if candidate["final_assignments"] != repeated["final_assignments"] or candidate["assignment_fingerprint"] != repeated["assignment_fingerprint"]:
        raise FinalDatasetError("Final conservative candidate output is not deterministic.")
    source_before_publication = split_v2.source_artifact_snapshot(context["paths"]["data_root"])
    if source_before_context != source_before_publication:
        raise FinalDatasetError("Source artifacts changed while final candidate was built; no output was published.")
    source_immutability = {
        "status": "passed_before_output_publication",
        "before": source_before_context.report_record(),
        "after": source_before_publication.report_record(),
        "source_images_modified_or_deleted": False,
        "labels_modified": False,
        "source_paths_moved": False,
    }
    output_dir = resolve_reports_artifact_path(args.output_dir, must_exist=False)
    write_final_candidate_output(output_dir, context, candidate, source_immutability)
    return {"context": context, "candidate": candidate, "output_dir": output_dir}


def final_candidate_paths(final_candidate_dir: Path) -> JsonDict:
    """Return every immutable file needed for final-candidate revalidation and approval."""
    root = final_candidate_dir.resolve()
    return {
        "directory": root,
        "policy_report": root / "final_dataset_policy_report.json",
        "validation_report": root / "final_validation_report.json",
        "source_manifest": root / "final_source_manifest.csv",
        "split_manifest": root / "final_split_manifest.csv",
        "exclusions": root / "final_exclusions.csv",
    }


def load_final_candidate_artifacts(final_candidate_dir: Path) -> JsonDict:
    """Read a complete non-approved final candidate without changing it."""
    paths = final_candidate_paths(final_candidate_dir)
    if (paths["directory"] / ".incomplete_candidate_bundle").exists():
        raise FinalDatasetError("Final candidate publication is incomplete and cannot be approved.")
    for key, path in paths.items():
        if key == "directory":
            continue
        if path.is_symlink() or not path.is_file():
            raise FinalDatasetError(f"Final candidate artifact is missing or unsafe: {path}")
    policy = final_review.read_json_object(paths["policy_report"], "final dataset policy report")
    validation = final_review.read_json_object(paths["validation_report"], "final validation report")
    if any(
        (
            policy.get("final_candidate_version") != FINAL_CANDIDATE_VERSION,
            policy.get("final_candidate_status") != FINAL_CANDIDATE_STATUS,
            policy.get("final_policy_version") != FINAL_POLICY_VERSION,
            validation.get("validation_status") != FINAL_VALIDATION_STATUS,
        )
    ):
        raise FinalDatasetError("Final candidate is not an eligible unapproved conservative candidate.")
    checks = require_mapping(validation.get("checks"), "final validation checks")
    required_checks = (
        "source_manifest_complete_immutable_coverage",
        "exact_duplicate_group_isolation",
        "one_canonical_row_per_exact_group",
        "no_known_unresolved_cross_split_direct_candidate_between_included_samples",
        "no_known_unresolved_cross_class_direct_candidate_between_included_samples",
        "no_confirmed_same_image_relationship_between_included_splits",
        "shared_weighting_definition_verified",
    )
    if any(checks.get(key) is not True for key in required_checks):
        raise FinalDatasetError("Final candidate validation does not contain all required passed checks.")
    source_rows = read_csv_exact(paths["source_manifest"], FINAL_SOURCE_MANIFEST_FIELDS, "final source manifest")
    split_rows = read_csv_exact(paths["split_manifest"], FINAL_SPLIT_MANIFEST_FIELDS, "final split manifest")
    exclusions = read_csv_exact(paths["exclusions"], FINAL_EXCLUSION_FIELDS, "final exclusions")
    return {
        "paths": paths,
        "policy": policy,
        "validation": validation,
        "source_rows": source_rows,
        "split_rows": split_rows,
        "exclusions": exclusions,
        "artifact_metadata": {key: artifact_metadata(path) for key, path in paths.items() if key != "directory"},
    }


def final_assignments_from_manifest(split_rows: Iterable[Mapping[str, str]]) -> dict[str, str]:
    """Parse persisted final canonical assignments before approval revalidation."""
    assignments: dict[str, str] = {}
    for row_number, row in enumerate(split_rows, start=2):
        group_id = require_text(row.get("exact_group_id"), f"final split row {row_number} exact_group_id")
        if group_id in assignments:
            raise FinalDatasetError("Final split manifest repeats an exact group.")
        bucket = require_text(row.get("final_assignment_bucket"), f"final split row {row_number} bucket")
        if bucket not in (*split_v2.SPLITS, "Excluded"):
            raise FinalDatasetError("Final split manifest contains an invalid assignment bucket.")
        include = parse_bool(row.get("include_in_final_manifest"), "include_in_final_manifest", row_number)
        if include != (bucket in split_v2.SPLITS):
            raise FinalDatasetError("Final split manifest inclusion does not match assignment bucket.")
        assignments[group_id] = bucket
    return assignments


def _csv_cell(value: Any) -> str:
    """Match csv.DictWriter's stable text representation for exact persisted comparisons."""
    return "" if value is None else str(value)


def assert_persisted_rows_match(
    actual_rows: Sequence[Mapping[str, str]],
    expected_rows: Sequence[Mapping[str, Any]],
    fields: Sequence[str],
    label: str,
) -> None:
    """Reject any final-manifest or exclusion field drift before approval."""
    if len(actual_rows) != len(expected_rows):
        raise FinalDatasetError(f"{label} row count no longer matches the current conservative policy.")
    for row_number, (actual, expected) in enumerate(zip(actual_rows, expected_rows), start=2):
        for field in fields:
            if actual.get(field, "") != _csv_cell(expected.get(field)):
                raise FinalDatasetError(
                    f"{label} row {row_number} differs from current validated evidence at {field}."
                )


def validate_candidate_for_approval(args: argparse.Namespace) -> tuple[JsonDict, JsonDict, JsonDict]:
    """Recompute all critical current evidence and reject stale final candidate inputs."""
    final_dir = resolve_reports_artifact_path(args.final_candidate_dir, must_exist=True, directory=True)
    artifacts = load_final_candidate_artifacts(final_dir)
    data_root = resolve_project_path(args.data_root, must_exist=True, directory=True)
    source_before = split_v2.source_artifact_snapshot(data_root)
    context = load_finalization_context(args)
    current_snapshot = split_v2.source_artifact_snapshot(context["paths"]["data_root"])
    if source_before != current_snapshot:
        raise FinalDatasetError("Source artifacts changed while approval evidence was revalidated; approval is blocked.")
    recorded_snapshot = require_mapping(
        artifacts["policy"].get("source_artifact_immutability"), "final candidate source immutability"
    )
    for label in ("before", "after"):
        recorded = require_mapping(recorded_snapshot.get(label), f"source immutability {label}")
        if recorded.get("tree_sha256") != current_snapshot.tree_sha256:
            raise FinalDatasetError("Final candidate source fingerprint is stale; approval is blocked.")
    current_evidence_fingerprint, current_metadata = evidence_fingerprint(context)
    if artifacts["policy"].get("evidence_fingerprint") != current_evidence_fingerprint:
        raise FinalDatasetError("Final candidate review or input evidence is stale; approval is blocked.")
    persisted_assignments = final_assignments_from_manifest(artifacts["split_rows"])
    if set(persisted_assignments) != set(context["base"]["groups_by_id"]):
        raise FinalDatasetError("Final candidate split manifest no longer covers the current exact-group inventory.")
    expected_reasons, expected_evidence_ids = derive_conservative_exclusions(context)
    expected_assignments = final_assignments_from_exclusions(
        context["parent_assignments"], expected_reasons
    )
    if persisted_assignments != expected_assignments:
        raise FinalDatasetError(
            "Final candidate assignments no longer match the current conservative policy and evidence."
        )
    expected_source_rows, expected_split_rows, expected_exclusions = build_final_manifest_rows(
        context, expected_assignments, expected_reasons, expected_evidence_ids
    )
    assert_persisted_rows_match(
        artifacts["source_rows"], expected_source_rows, FINAL_SOURCE_MANIFEST_FIELDS, "Final source manifest"
    )
    assert_persisted_rows_match(
        artifacts["split_rows"], expected_split_rows, FINAL_SPLIT_MANIFEST_FIELDS, "Final split manifest"
    )
    assert_persisted_rows_match(
        artifacts["exclusions"], expected_exclusions, FINAL_EXCLUSION_FIELDS, "Final exclusions"
    )
    if artifacts["policy"].get("assignment_fingerprint") != final_assignment_fingerprint(persisted_assignments):
        raise FinalDatasetError("Final candidate assignment fingerprint is stale or inconsistent.")
    evaluation = evaluate_final_candidate(context, expected_assignments, expected_reasons)
    source_rows_normalized: list[JsonDict] = []
    for row in expected_source_rows:
        source_rows_normalized.append(dict(row))
    split_rows_normalized: list[JsonDict] = []
    for row in expected_split_rows:
        split_rows_normalized.append(dict(row))
    validate_final_manifest_rows(
        context, source_rows_normalized, split_rows_normalized, expected_assignments
    )
    return artifacts, context, {
        "source_immutability_during_approval": {
            "before": source_before.report_record(),
            "after": current_snapshot.report_record(),
            "status": "passed",
        },
        "current_source_snapshot": current_snapshot.report_record(),
        "current_input_metadata": current_metadata,
        "revalidated_evaluation": evaluation,
    }


def write_approval_output(output_dir: Path, artifacts: Mapping[str, Any], context: Mapping[str, Any], verification: Mapping[str, Any], *, approver_id: str, rationale: str) -> None:
    """Create a new hash-bound approved manifest and approval record without activation."""
    if output_dir.exists():
        raise FinalDatasetError(f"Refusing to overwrite existing approval output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".strategy_b_dataset_approval_", dir=output_dir.parent))
    try:
        assignment_fingerprint = artifacts["policy"]["assignment_fingerprint"]
        approved_rows = []
        for row in artifacts["split_rows"]:
            approved_rows.append(
                {
                    "approval_version": APPROVAL_VERSION,
                    "approval_status": APPROVAL_STATUS,
                    "final_candidate_version": FINAL_CANDIDATE_VERSION,
                    "final_policy_version": FINAL_POLICY_VERSION,
                    "parent_strategy_id": split_v2.STRATEGY_B,
                    "final_assignment_fingerprint": assignment_fingerprint,
                    "canonical_source_path": row["canonical_source_path"],
                    "class_name": row["class_name"],
                    "pixel_sha256": row["pixel_sha256"],
                    "exact_group_id": row["exact_group_id"],
                    "strategy_b_proposed_split": row["strategy_b_proposed_split"],
                    "approved_assignment_bucket": row["final_assignment_bucket"],
                    "include_in_approved_manifest": parse_bool(row["include_in_final_manifest"], "include_in_final_manifest", 0),
                    "exclusion_reasons": row["exclusion_reasons"],
                    "evidence_candidate_ids": row["evidence_candidate_ids"],
                }
            )
        approved_rows.sort(key=lambda row: (row["approved_assignment_bucket"], row["class_name"], row["canonical_source_path"]))
        approved_manifest_path = staging / "approved_final_split_manifest.csv"
        csv_write(approved_manifest_path, APPROVED_MANIFEST_FIELDS, approved_rows)
        approved_manifest_metadata = {
            "path": "approved_final_split_manifest.csv",
            "sha256": sha256_file(approved_manifest_path),
            "size_bytes": approved_manifest_path.stat().st_size,
        }
        record = {
            "schema_version": "1.0",
            "approval_version": APPROVAL_VERSION,
            "approval_status": APPROVAL_STATUS,
            "approved_at_utc": utc_now(),
            "approver_id": approver_id,
            "approval_rationale": rationale,
            "final_candidate": {
                "path": project_relative(artifacts["paths"]["directory"]),
                "final_candidate_version": FINAL_CANDIDATE_VERSION,
                "final_policy_version": FINAL_POLICY_VERSION,
                "assignment_fingerprint": assignment_fingerprint,
                "evidence_fingerprint": artifacts["policy"]["evidence_fingerprint"],
                "artifact_metadata": artifacts["artifact_metadata"],
            },
            "approval_verification": verification,
            "approved_manifest": approved_manifest_metadata,
            "safety": {
                "approval_explicitly_requested": True,
                "dataset_activated": False,
                "dataset_materialized": False,
                "model_training_performed": False,
                "source_images_modified_or_deleted": False,
                "labels_modified": False,
                "final_candidate_modified": False,
                "decision_ledger_modified": False,
            },
            "limitations": [
                "Approval freezes this specific evidence and assignment snapshot but does not establish patient-level independence.",
                "Approved does not mean activated. A separate future consumer must verify this record before materializing or training.",
                "No cryptographic identity signature is implemented; approver_id is an asserted human review identity.",
            ],
            "outputs": {
                "approved_manifest": "approved_final_split_manifest.csv",
                "approval_record": "approval_record.json",
            },
        }
        json_write(staging / "approval_record.json", record)
        split_v2._publish_staged_bundle(staging, output_dir)
        shutil.rmtree(staging, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def approve_final_candidate(args: argparse.Namespace) -> Path:
    """Require explicit approval, then publish a frozen non-activated manifest."""
    if not args.approve:
        raise FinalDatasetError("Approval is blocked until --approve is explicitly supplied.")
    approver_id = require_text(args.approver_id, "--approver-id")
    rationale = require_text(args.approval_rationale, "--approval-rationale")
    artifacts, context, verification = validate_candidate_for_approval(args)
    source_before_publication = split_v2.source_artifact_snapshot(context["paths"]["data_root"])
    if source_before_publication.report_record() != verification["current_source_snapshot"]:
        raise FinalDatasetError("Source artifacts changed after approval revalidation; approval is blocked.")
    current_evidence, _ = evidence_fingerprint(context)
    if current_evidence != artifacts["policy"].get("evidence_fingerprint"):
        raise FinalDatasetError("Review or input evidence changed after approval revalidation; approval is blocked.")
    output_dir = resolve_reports_artifact_path(args.approval_output_dir, must_exist=False)
    write_approval_output(
        output_dir,
        artifacts,
        context,
        verification,
        approver_id=approver_id,
        rationale=rationale,
    )
    return output_dir


def add_common_evidence_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the read-only baseline/reference inputs shared by candidate and approval actions."""
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--quality-report", type=Path, default=QUALITY_REPORT_PATH)
    parser.add_argument("--exact-duplicates", type=Path, default=EXACT_DUPLICATES_PATH)
    parser.add_argument("--near-duplicates", type=Path, default=NEAR_DUPLICATES_PATH)
    parser.add_argument("--leakage-report", type=Path, default=LEAKAGE_REPORT_PATH)
    parser.add_argument("--decision-ledger", type=Path, default=DECISION_LEDGER_PATH)
    parser.add_argument("--legacy-review-queue", type=Path, default=LEGACY_REVIEW_QUEUE_PATH)
    parser.add_argument("--component-report", type=Path, default=COMPONENT_REPORT_PATH)
    parser.add_argument("--reference-source-manifest", type=Path, default=REFERENCE_SOURCE_MANIFEST_PATH)
    parser.add_argument("--reference-split-manifest", type=Path, default=REFERENCE_SPLIT_MANIFEST_PATH)
    parser.add_argument("--reference-plan-report", type=Path, default=REFERENCE_PLAN_REPORT_PATH)
    parser.add_argument("--reference-validation-report", type=Path, default=REFERENCE_VALIDATION_REPORT_PATH)
    parser.add_argument("--reference-cross-class-review", type=Path, default=REFERENCE_CROSS_CLASS_REVIEW_PATH)
    parser.add_argument("--reference-cross-provenance-review", type=Path, default=REFERENCE_CROSS_PROVENANCE_REVIEW_PATH)
    parser.add_argument("--reference-planned-cross-split-review", type=Path, default=REFERENCE_PLANNED_CROSS_SPLIT_REVIEW_PATH)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse separate candidate and explicit-approval actions without opening evidence."""
    parser = argparse.ArgumentParser(
        description="Create or explicitly approve a conservative Strategy B final dataset manifest."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    candidate = subcommands.add_parser("candidate", help="Create an unapproved conservative final candidate.")
    candidate.add_argument("--strategy-b-dir", type=Path, default=DEFAULT_STRATEGY_B_DIR)
    candidate.add_argument("--output-dir", type=Path, default=DEFAULT_FINAL_CANDIDATE_DIR)
    add_common_evidence_arguments(candidate)
    approval = subcommands.add_parser("approve", help="Freeze an eligible candidate after explicit approval.")
    approval.add_argument("--strategy-b-dir", type=Path, default=DEFAULT_STRATEGY_B_DIR)
    approval.add_argument("--final-candidate-dir", type=Path, default=DEFAULT_FINAL_CANDIDATE_DIR)
    approval.add_argument("--approval-output-dir", type=Path, required=True)
    approval.add_argument("--approve", action="store_true")
    approval.add_argument("--approver-id", default="")
    approval.add_argument("--approval-rationale", default="")
    add_common_evidence_arguments(approval)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def ensure_sagemaker_runtime() -> None:
    """Use the established approved SageMaker-only runtime guard."""
    planner.ensure_sagemaker_runtime()


def main(argv: list[str] | None = None) -> int:
    """Run exactly one non-training final dataset action in SageMaker."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        ensure_sagemaker_runtime()
        if args.command == "candidate":
            result = generate_final_candidate(args)
            evaluation = result["candidate"]["evaluation"]
            print("Conservative Strategy B final dataset candidate created")
            print(f"Output: {result['output_dir']}")
            print(f"Included / excluded canonical groups: {evaluation['included_canonical_group_count']} / {evaluation['excluded_canonical_group_count']}")
            print("Candidate remains unapproved and not activated. No model training was performed.")
            return 0
        output_dir = approve_final_candidate(args)
        print("Final dataset manifest approved and frozen")
        print(f"Approval output: {output_dir}")
        print("Approval does not activate a dataset, materialize images, or start model training.")
        return 0
    except (
        FinalDatasetError,
        final_review.FinalReviewError,
        split_v2.SplitV2InputError,
        integrity.DataIntegrityReviewError,
        RuntimeError,
        OSError,
        ValueError,
        json.JSONDecodeError,
        csv.Error,
    ) as exception:
        LOGGER.error("Final Strategy B dataset action was not completed: %s", exception)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
