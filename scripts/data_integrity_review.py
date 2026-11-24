#!/usr/bin/env python3
"""Create a SageMaker-only, read-only data-integrity review summary.

The review consumes the existing quality, exact-duplicate, Near Duplicate, and
leakage artifacts.  It records human adjudications only in an append-only
ledger and never changes MRI images, labels, source reports, or split plans.
Near Duplicate pHash relationships remain review candidates rather than
confirmed duplicate identities.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import analyze_near_duplicate_components as component_analysis
import generate_near_duplicate_review as near_review


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SAGEMAKER_PROJECT_ROOT = Path("/home/sagemaker-user/NeuroScope-AI")
REPORTS_DIR = PROJECT_ROOT / "reports"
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
LEGACY_REVIEW_QUEUE_PATH = REPORTS_DIR / "near_duplicate_review_queue.csv"
COMPONENT_REPORT_PATH = REPORTS_DIR / "near_duplicate_component_report.json"
DECISION_LEDGER_PATH = REPORTS_DIR / "data_integrity_review_decisions.csv"
SUMMARY_PATH = REPORTS_DIR / "data_integrity_summary.json"

ALLOWED_DECISIONS = (
    "same_image_variant",
    "likely_related",
    "distinct_images",
    "uncertain",
)
# Alias the established pair-review terminology for callers that share both workflows.
ALLOWED_REVIEWER_DECISIONS = ALLOWED_DECISIONS
ALLOWED_SUBJECT_TYPES = ("candidate", "component", "exact_group")
LEDGER_REVIEW_STATUS = "recorded"
# ``reviewed`` is accepted for a ledger created by an earlier compatible version.
ALLOWED_LEDGER_REVIEW_STATUSES = (LEDGER_REVIEW_STATUS, "reviewed")
DECISION_LEDGER_FIELDS = [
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
INTEGRITY_PRIORITY_LABELS = {
    "P1": "direct_cross_class_cross_split_or_zero_distance_evidence",
    "P2": "multi_group_ambiguous_component_or_label_consistency_investigation",
    "P3": "remaining_lower_risk_phash_candidate",
}
LOGGER = logging.getLogger("neuroscope.data_integrity_review")

JsonDict = dict[str, Any]


class DataIntegrityReviewError(ValueError):
    """Raised when decision evidence, output safety, or CLI state is invalid."""


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp used by ledger and summary outputs."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def ensure_sagemaker_runtime() -> None:
    """Require the same approved SageMaker runtime as the existing review tools."""
    near_review.ensure_sagemaker_runtime()


def project_relative(path: Path) -> str:
    """Render a project-relative artifact path when the path is inside this project."""
    return near_review.project_relative(path)


def _require_text(value: Any, field: str, *, allow_blank: bool = False) -> str:
    """Validate one CSV-safe text field without permitting line-oriented corruption."""
    if not isinstance(value, str):
        raise DataIntegrityReviewError(f"{field} must be text.")
    normalized = value.strip()
    if not normalized and not allow_blank:
        raise DataIntegrityReviewError(f"{field} must not be blank.")
    if "\x00" in normalized or "\r" in normalized or "\n" in normalized:
        raise DataIntegrityReviewError(f"{field} must not contain control line breaks.")
    return normalized


def validate_decision_value(value: Any, *, allow_blank: bool = False) -> str:
    """Validate one supported human decision without inferring a decision from evidence."""
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise DataIntegrityReviewError("decision must be text.")
    decision = value.strip()
    if not decision and allow_blank:
        return ""
    if decision not in ALLOWED_DECISIONS:
        allowed = ", ".join(ALLOWED_DECISIONS)
        raise DataIntegrityReviewError(f"decision must be one of: {allowed}.")
    return decision


def _validate_subject_type(value: Any) -> str:
    """Validate the stable subject type used to scope an adjudication event."""
    subject_type = _require_text(value, "subject_type")
    if subject_type not in ALLOWED_SUBJECT_TYPES:
        allowed = ", ".join(ALLOWED_SUBJECT_TYPES)
        raise DataIntegrityReviewError(f"subject_type must be one of: {allowed}.")
    return subject_type


def _validate_utc_timestamp(value: Any, field: str) -> str:
    """Require an explicit UTC timestamp instead of a locale-dependent review time."""
    timestamp = _require_text(value, field)
    if not timestamp.endswith("Z"):
        raise DataIntegrityReviewError(f"{field} must use an explicit UTC Z suffix.")
    try:
        parsed = datetime.fromisoformat(timestamp[:-1] + "+00:00")
    except ValueError as exception:
        raise DataIntegrityReviewError(f"{field} is not ISO-8601 UTC.") from exception
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise DataIntegrityReviewError(f"{field} must be in UTC.")
    return timestamp


def _validate_known_subject(
    subject_type: str,
    subject_id: str,
    known_subjects: Mapping[str, set[str]] | None,
) -> None:
    """Reject decisions that cannot be tied to the validated current evidence set."""
    if known_subjects is None:
        return
    known_ids = known_subjects.get(subject_type)
    if known_ids is None or subject_id not in known_ids:
        raise DataIntegrityReviewError(
            f"{subject_type} subject_id is not present in the validated current evidence: {subject_id}"
        )


def _validate_ledger_record(
    row: Mapping[str, Any],
    *,
    row_number: int,
    known_subjects: Mapping[str, set[str]] | None,
) -> JsonDict:
    """Validate one immutable ledger event before it can influence a summary."""
    event_id = _require_text(row.get("event_id"), f"ledger row {row_number} event_id")
    subject_type = _validate_subject_type(row.get("subject_type"))
    subject_id = _require_text(row.get("subject_id"), f"ledger row {row_number} subject_id")
    _validate_known_subject(subject_type, subject_id, known_subjects)
    decision = validate_decision_value(row.get("decision"))
    reviewer_notes = _require_text(
        row.get("reviewer_notes", ""), f"ledger row {row_number} reviewer_notes", allow_blank=True
    )
    reviewer_id = _require_text(
        row.get("reviewer_id", ""), f"ledger row {row_number} reviewer_id", allow_blank=True
    )
    reviewed_at_utc = _validate_utc_timestamp(
        row.get("reviewed_at_utc"), f"ledger row {row_number} reviewed_at_utc"
    )
    evidence_references = _require_text(
        row.get("evidence_references"), f"ledger row {row_number} evidence_references"
    )
    review_status = _require_text(row.get("review_status"), f"ledger row {row_number} review_status")
    if review_status not in ALLOWED_LEDGER_REVIEW_STATUSES:
        allowed = ", ".join(ALLOWED_LEDGER_REVIEW_STATUSES)
        raise DataIntegrityReviewError(
            f"ledger row {row_number} review_status must be one of: {allowed}."
        )
    return {
        "event_id": event_id,
        "subject_type": subject_type,
        "subject_id": subject_id,
        "decision": decision,
        "reviewer_notes": reviewer_notes,
        "reviewer_id": reviewer_id,
        "reviewed_at_utc": reviewed_at_utc,
        "evidence_references": evidence_references,
        "review_status": review_status,
    }


def validate_decision_ledger(
    path: Path,
    *,
    known_subjects: Mapping[str, set[str]] | None = None,
) -> list[JsonDict]:
    """Read and validate an append-only ledger without changing an existing entry.

    A missing ledger is valid and represents no recorded integrity decisions yet.
    Existing ledgers use one stable exact CSV schema so accidental column drift cannot
    silently discard event evidence during an append.
    """
    ledger_path = Path(path)
    if not ledger_path.exists():
        return []
    if ledger_path.is_symlink() or not ledger_path.is_file():
        raise DataIntegrityReviewError(f"Decision ledger is not a regular file: {ledger_path}")
    with ledger_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != DECISION_LEDGER_FIELDS:
            raise DataIntegrityReviewError(
                "Decision ledger columns must exactly match: "
                + ", ".join(DECISION_LEDGER_FIELDS)
            )
        entries: list[JsonDict] = []
        event_ids: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise DataIntegrityReviewError(
                    f"ledger row {row_number} has more values than the stable schema permits."
                )
            entry = _validate_ledger_record(
                row, row_number=row_number, known_subjects=known_subjects
            )
            if entry["event_id"] in event_ids:
                raise DataIntegrityReviewError(
                    f"ledger row {row_number} has a duplicate event_id: {entry['event_id']}"
                )
            event_ids.add(entry["event_id"])
            entries.append(entry)
    return entries


def read_decision_ledger(
    path: Path,
    *,
    known_subjects: Mapping[str, set[str]] | None = None,
) -> list[JsonDict]:
    """Expose validated ledger reads as a read-only operation for offline callers."""
    return validate_decision_ledger(path, known_subjects=known_subjects)


def _new_event_id() -> str:
    """Create a collision-resistant event identifier without replacing older records."""
    return f"integrity_{uuid.uuid4().hex}"


def append_decision(
    path: Path,
    *,
    subject_type: str,
    subject_id: str,
    decision: str,
    reviewer_notes: str = "",
    reviewer_id: str = "",
    evidence_references: str | None = None,
    reviewed_at_utc: str | None = None,
    event_id: str | None = None,
    known_subjects: Mapping[str, set[str]] | None = None,
) -> JsonDict:
    """Append one validated human decision while preserving every prior ledger event.

    The function never opens the file in truncate/write mode.  It validates prior
    entries first, locks cooperating writers when supported, writes exactly one new
    row, flushes it, and requests a filesystem sync before returning.
    """
    normalized_subject_type = _validate_subject_type(subject_type)
    normalized_subject_id = _require_text(subject_id, "subject_id")
    _validate_known_subject(normalized_subject_type, normalized_subject_id, known_subjects)
    entry: JsonDict = {
        "event_id": _require_text(event_id or _new_event_id(), "event_id"),
        "subject_type": normalized_subject_type,
        "subject_id": normalized_subject_id,
        "decision": validate_decision_value(decision),
        "reviewer_notes": _require_text(reviewer_notes, "reviewer_notes", allow_blank=True),
        "reviewer_id": _require_text(reviewer_id, "reviewer_id", allow_blank=True),
        "reviewed_at_utc": _validate_utc_timestamp(
            reviewed_at_utc or utc_now(), "reviewed_at_utc"
        ),
        "evidence_references": _require_text(
            evidence_references
            or f"{normalized_subject_type}:{normalized_subject_id}",
            "evidence_references",
        ),
        "review_status": LEDGER_REVIEW_STATUS,
    }
    # Validate the proposed row through the same strict reader contract used for disk rows.
    entry = _validate_ledger_record(entry, row_number=0, known_subjects=known_subjects)

    ledger_path = Path(path)
    if ledger_path.exists() and (ledger_path.is_symlink() or not ledger_path.is_file()):
        raise DataIntegrityReviewError(f"Decision ledger is not a regular file: {ledger_path}")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)

    # Advisory locking is available on SageMaker/Linux and macOS.  The fallback still
    # uses append mode, which never replaces prior records.
    try:
        import fcntl  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover - SageMaker and test platforms provide fcntl.
        fcntl = None  # type: ignore[assignment]

    with ledger_path.open("a+", encoding="utf-8", newline="") as output:
        if fcntl is not None:
            fcntl.flock(output.fileno(), fcntl.LOCK_EX)
        try:
            if ledger_path.stat().st_size:
                existing = validate_decision_ledger(
                    ledger_path, known_subjects=known_subjects
                )
                if any(record["event_id"] == entry["event_id"] for record in existing):
                    raise DataIntegrityReviewError(
                        f"Decision ledger already contains event_id: {entry['event_id']}"
                    )
            else:
                output.seek(0)
                csv.DictWriter(output, fieldnames=DECISION_LEDGER_FIELDS).writeheader()
            output.seek(0, os.SEEK_END)
            csv.DictWriter(output, fieldnames=DECISION_LEDGER_FIELDS).writerow(entry)
            output.flush()
            os.fsync(output.fileno())
        finally:
            if fcntl is not None:
                fcntl.flock(output.fileno(), fcntl.LOCK_UN)
    return entry


def read_legacy_review_queue_decisions(
    path: Path,
    candidate_ids: set[str],
) -> JsonDict:
    """Read legacy pair decisions without writing or normalizing that legacy queue.

    The existing Near Duplicate queue predates this ledger.  It is a read-only source
    of human decisions when it exists; blank reviewer decisions remain blank and are
    not converted into decisions.  Every nonblank decision must target a current
    validated candidate and use the same four allowed values as the ledger.
    """
    queue_path = Path(path)
    if not queue_path.exists():
        return {
            "status": "absent",
            "path": project_relative(queue_path),
            "rows_read": 0,
            "nonblank_decision_count": 0,
            "events": [],
        }
    if not queue_path.is_file():
        raise DataIntegrityReviewError(f"Legacy Near Duplicate queue is not a file: {queue_path}")
    try:
        rows = near_review.read_csv_rows(
            queue_path,
            {"pair_id", "reviewer_decision", "reviewed_at_utc"},
            "near_duplicate_review_queue.csv",
        )
    except near_review.ReviewInputError as exception:
        raise DataIntegrityReviewError(str(exception)) from exception

    events: list[JsonDict] = []
    seen_ids: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        candidate_id = _require_text(row.get("pair_id"), f"legacy queue row {row_number} pair_id")
        if candidate_id in seen_ids:
            raise DataIntegrityReviewError(
                f"legacy queue row {row_number} repeats candidate ID: {candidate_id}"
            )
        seen_ids.add(candidate_id)
        if candidate_id not in candidate_ids:
            raise DataIntegrityReviewError(
                f"legacy queue row {row_number} references unknown candidate ID: {candidate_id}"
            )
        decision = validate_decision_value(row.get("reviewer_decision", ""), allow_blank=True)
        if not decision:
            continue
        reviewed_at_utc = _validate_utc_timestamp(
            row.get("reviewed_at_utc"), f"legacy queue row {row_number} reviewed_at_utc"
        )
        events.append(
            {
                "event_id": f"legacy_queue_row_{row_number}_{candidate_id}",
                "subject_type": "candidate",
                "subject_id": candidate_id,
                "decision": decision,
                "reviewer_notes": (row.get("reviewer_notes") or "").strip(),
                "reviewer_id": (row.get("reviewer_id") or "").strip(),
                "reviewed_at_utc": reviewed_at_utc,
                "evidence_references": (
                    f"{project_relative(queue_path)}#pair_id={candidate_id}"
                ),
                "review_status": (row.get("review_status") or "legacy_queue").strip()
                or "legacy_queue",
                "decision_source": "legacy_near_duplicate_review_queue",
            }
        )
    return {
        "status": "read_only_loaded",
        "path": project_relative(queue_path),
        "rows_read": len(rows),
        "nonblank_decision_count": len(events),
        "events": events,
    }


def resolve_decision_states(
    known_subjects: Mapping[str, set[str]],
    decision_events: Iterable[Mapping[str, Any]],
) -> dict[tuple[str, str], JsonDict]:
    """Resolve human decision state conservatively across ledger and legacy events.

    Identical decisions from multiple human sources agree.  Two different nonblank
    decisions never use recency, source order, or an automatic rule to choose a
    winner; the subject remains unresolved with a conflict state.
    """
    grouped: dict[tuple[str, str], list[JsonDict]] = defaultdict(list)
    for raw_event in decision_events:
        subject_type = _validate_subject_type(raw_event.get("subject_type"))
        subject_id = _require_text(raw_event.get("subject_id"), "decision event subject_id")
        _validate_known_subject(subject_type, subject_id, known_subjects)
        decision = validate_decision_value(raw_event.get("decision"))
        event = dict(raw_event)
        event["subject_type"] = subject_type
        event["subject_id"] = subject_id
        event["decision"] = decision
        event.setdefault("decision_source", "decision_ledger")
        grouped[(subject_type, subject_id)].append(event)

    resolutions: dict[tuple[str, str], JsonDict] = {}
    for subject_type in ALLOWED_SUBJECT_TYPES:
        for subject_id in sorted(known_subjects.get(subject_type, set())):
            events = sorted(
                grouped.get((subject_type, subject_id), []),
                key=lambda item: (
                    str(item.get("reviewed_at_utc", "")),
                    str(item.get("event_id", "")),
                    str(item.get("decision_source", "")),
                ),
            )
            decisions = sorted({event["decision"] for event in events})
            if not decisions:
                state = "pending"
            elif len(decisions) == 1:
                state = decisions[0]
            else:
                state = "conflicting_human_decisions"
            resolutions[(subject_type, subject_id)] = {
                "subject_type": subject_type,
                "subject_id": subject_id,
                "decision_state": state,
                "reviewed": bool(events),
                "human_decisions": decisions,
                "decision_sources": sorted(
                    {str(event.get("decision_source", "decision_ledger")) for event in events}
                ),
                "event_ids": [str(event.get("event_id", "")) for event in events],
                "evidence_references": sorted(
                    {
                        str(event.get("evidence_references", ""))
                        for event in events
                        if str(event.get("evidence_references", ""))
                    }
                ),
            }
    return resolutions


def decision_state_counts(resolutions: Iterable[JsonDict]) -> JsonDict:
    """Return a partitioned count of pending, agreed, and conflicting human states."""
    resolution_list = list(resolutions)
    states = Counter(item["decision_state"] for item in resolution_list)
    return {
        "subject_count": len(resolution_list),
        "reviewed": sum(bool(item["reviewed"]) for item in resolution_list),
        "pending": states["pending"],
        "same_image_variant": states["same_image_variant"],
        "likely_related": states["likely_related"],
        "distinct_images": states["distinct_images"],
        "uncertain": states["uncertain"],
        "conflicting_human_decisions": states["conflicting_human_decisions"],
    }


def _candidate_has_cross_split_evidence(candidate: Mapping[str, Any]) -> bool:
    """Treat original provenance and validated proposed splits as distinct evidence bases."""
    return bool(candidate["source_provenance_cross_split"]) or candidate.get(
        "planned_cross_split"
    ) is True


def derive_integrity_candidate_priority(
    candidate: Mapping[str, Any],
    component: Mapping[str, Any] | None,
) -> tuple[str, list[str]]:
    """Map existing pair evidence to an integrity P1-P3 review tier.

    P1 is reserved for direct pair evidence.  A component relation only raises a
    lower-risk pair to P2 when it is a network/ambiguous relation, never because a
    connected component is presumed to be one image identity.
    """
    direct_reasons: list[str] = []
    if bool(candidate["cross_class"]):
        direct_reasons.append("direct_cross_class_candidate")
    if bool(candidate["source_provenance_cross_split"]):
        direct_reasons.append("direct_original_training_testing_candidate")
    if candidate.get("planned_cross_split") is True:
        direct_reasons.append("direct_validated_planned_split_candidate")
    if candidate["hamming_distance"] == 0:
        direct_reasons.append("direct_zero_phash_distance_candidate")
    if direct_reasons:
        return "P1", direct_reasons

    if component is not None:
        component_reasons: list[str] = []
        if int(component["canonical_group_count"]) > 2:
            component_reasons.append("multi_group_component_relation")
        if bool(component["cross_class_without_direct_near_edge"]):
            component_reasons.append("component_level_label_inconsistency")
        if bool(component["cross_split_without_direct_near_edge"]):
            component_reasons.append("component_level_split_relation")
        if bool(component["source_provenance_cross_split"]):
            component_reasons.append("component_level_original_provenance_split_relation")
        if component_reasons:
            return "P2", component_reasons
    return "P3", ["remaining_lower_risk_phash_candidate"]


def derive_integrity_component_priority(component: Mapping[str, Any]) -> tuple[str, list[str]]:
    """Map existing component P1-P4 signals into integrity P1-P3 without identity claims."""
    direct_reasons: list[str] = []
    if bool(component["has_cross_class_near_edge"]):
        direct_reasons.append("direct_cross_class_near_edge")
    if bool(component["has_cross_split_near_edge"]):
        direct_reasons.append("direct_cross_split_near_edge")
    if component["minimum_hamming_distance"] == 0:
        direct_reasons.append("direct_zero_phash_distance_near_edge")
    if direct_reasons:
        return "P1", direct_reasons

    component_reasons: list[str] = []
    if int(component["canonical_group_count"]) > 2:
        component_reasons.append("multi_group_component_relation")
    if bool(component["cross_class"]):
        component_reasons.append("component_level_label_inconsistency")
    if component.get("cross_split") is True or bool(component["source_provenance_cross_split"]):
        component_reasons.append("component_level_cross_split_relation")
    if component_reasons:
        return "P2", component_reasons
    return "P3", ["remaining_lower_risk_component"]


def _component_by_candidate_id(components: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Map every Near Duplicate candidate to its one graph component."""
    index: dict[str, str] = {}
    for component in components:
        component_id = _require_text(component.get("component_id"), "component_id")
        near_edges = component.get("near_edges")
        if not isinstance(near_edges, list):
            raise DataIntegrityReviewError(f"Component {component_id} has invalid Near Duplicate edges.")
        for edge in near_edges:
            if not isinstance(edge, dict) or not isinstance(edge.get("candidate_ids"), list):
                raise DataIntegrityReviewError(
                    f"Component {component_id} has invalid Near Duplicate candidate IDs."
                )
            for candidate_id in edge["candidate_ids"]:
                candidate_id = _require_text(candidate_id, "component candidate_id")
                if candidate_id in index:
                    raise DataIntegrityReviewError(
                        f"Near Duplicate candidate appears in multiple components: {candidate_id}"
                    )
                index[candidate_id] = component_id
    return index


def _priority_distribution(records: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Create an explicit zero-filled P1-P3 distribution for integrity review records."""
    counts = Counter(record["integrity_priority"] for record in records)
    return {priority: counts[priority] for priority in ("P1", "P2", "P3")}


def _resolution_public_record(resolution: Mapping[str, Any]) -> JsonDict:
    """Keep human-decision provenance visible without exposing mutable source rows."""
    return {
        "subject_type": resolution["subject_type"],
        "subject_id": resolution["subject_id"],
        "decision_state": resolution["decision_state"],
        "decision_sources": list(resolution["decision_sources"]),
        "event_ids": list(resolution["event_ids"]),
        "evidence_references": list(resolution["evidence_references"]),
    }


def _candidate_safety_record(candidate: Mapping[str, Any], record: Mapping[str, Any]) -> JsonDict:
    """Return compact source/proposed-split evidence for a candidate safety finding."""
    return {
        "candidate_id": candidate["pair_id"],
        "component_id": record["component_id"],
        "integrity_priority": record["integrity_priority"],
        "decision_state": record["decision_state"],
        "image_a_path": candidate["image_a_path"],
        "image_b_path": candidate["image_b_path"],
        "class_a": candidate["class_a"],
        "class_b": candidate["class_b"],
        "source_provenance_a": candidate["source_provenance_a"],
        "source_provenance_b": candidate["source_provenance_b"],
        "proposed_split_a": candidate.get("proposed_split_a", ""),
        "proposed_split_b": candidate.get("proposed_split_b", ""),
        "cross_class": candidate["cross_class"],
        "source_provenance_cross_split": candidate["source_provenance_cross_split"],
        "planned_cross_split": candidate.get("planned_cross_split"),
        "hamming_distance": candidate["hamming_distance"],
        "similarity": candidate["similarity"],
    }


def _component_safety_record(record: Mapping[str, Any]) -> JsonDict:
    """Return compact non-identity component evidence for a split-safety finding."""
    return {
        "component_id": record["component_id"],
        "integrity_priority": record["integrity_priority"],
        "decision_state": record["decision_state"],
        "canonical_group_count": record["canonical_group_count"],
        "node_count": record["node_count"],
        "cross_class": record["cross_class"],
        "has_cross_class_near_edge": record["has_cross_class_near_edge"],
        "cross_class_without_direct_near_edge": record[
            "cross_class_without_direct_near_edge"
        ],
        "cross_split": record["cross_split"],
        "has_cross_split_near_edge": record["has_cross_split_near_edge"],
        "cross_split_without_direct_near_edge": record[
            "cross_split_without_direct_near_edge"
        ],
        "source_provenance_cross_split": record["source_provenance_cross_split"],
        "minimum_hamming_distance": record["minimum_hamming_distance"],
        "member_image_paths": list(record["member_image_paths"]),
    }


def build_split_safety_assessment(
    candidate_records: Iterable[Mapping[str, Any]],
    component_records: Iterable[Mapping[str, Any]],
    exact_registry: Mapping[str, Any],
    exact_resolutions: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    plan_enrichment_status: str,
    plan_by_path: Mapping[str, Mapping[str, Any]] | None,
) -> JsonDict:
    """Describe potential split risks without changing any planned assignment.

    Candidate and component relationships are deliberately reported separately.
    A component is a graph investigation, so it is never treated as proof that all
    connected images share an identity or that pHash similarity is transitive.
    """
    candidates = list(candidate_records)
    components = list(component_records)
    source_cross_split_candidates = [
        record for record in candidates if record["source_provenance_cross_split"]
    ]
    source_confirmed_same = [
        record
        for record in source_cross_split_candidates
        if record["decision_state"] == "same_image_variant"
    ]
    source_unresolved_same = [
        record
        for record in source_cross_split_candidates
        if record["decision_state"]
        in {"pending", "likely_related", "uncertain", "conflicting_human_decisions"}
    ]

    cross_class_findings: list[JsonDict] = []
    for record in candidates:
        if record["cross_class"] and record["decision_state"] != "distinct_images":
            cross_class_findings.append(
                {
                    "finding_type": "direct_cross_class_candidate",
                    **_candidate_safety_record(record["candidate"], record),
                }
            )
    for record in components:
        if (
            record["cross_class_without_direct_near_edge"]
            and record["decision_state"] != "distinct_images"
        ):
            cross_class_findings.append(
                {
                    "finding_type": "component_level_cross_class_relation",
                    **_component_safety_record(record),
                }
            )

    exact_cross_class_findings: list[JsonDict] = []
    exact_train_test_groups: list[JsonDict] = []
    planned_exact_group_conflicts: list[JsonDict] = []
    for group_id, group in sorted(exact_registry["groups_by_id"].items()):
        resolution = exact_resolutions[("exact_group", group_id)]
        record = {
            "exact_group_id": group_id,
            "member_count": len(group["members"]),
            "decision_state": resolution["decision_state"],
            "member_image_paths": list(group["member_paths"]),
        }
        if group["declared_cross_class"] and resolution["decision_state"] != "distinct_images":
            exact_cross_class_findings.append({"finding_type": "exact_group_cross_class", **record})
        if group["declared_train_test_leakage"]:
            exact_train_test_groups.append(record)
        if plan_by_path is not None:
            proposed_splits = {
                plan_by_path[path]["proposed_split"] for path in group["member_paths"]
            }
            if len(proposed_splits) > 1:
                planned_exact_group_conflicts.append(
                    {**record, "proposed_splits": sorted(proposed_splits)}
                )
    cross_class_findings.extend(exact_cross_class_findings)

    component_investigations = [
        _component_safety_record(record)
        for record in components
        if record["integrity_priority"] in {"P1", "P2"}
        and record["decision_state"] != "distinct_images"
    ]
    base_assessment: JsonDict = {
        "automatic_action": "none",
        "component_identity_assumption": False,
        "phash_transitivity_assumption": False,
        "cross_class_conflicts_needing_review": cross_class_findings,
        "component_investigations": component_investigations,
        "original_training_testing_provenance": {
            "source_cross_split_candidate_count": len(source_cross_split_candidates),
            "confirmed_same_image_variant_candidate_relationships": [
                _candidate_safety_record(record["candidate"], record)
                for record in source_confirmed_same
            ],
            "unresolved_candidate_relationships_that_may_be_same_image_variants": [
                _candidate_safety_record(record["candidate"], record)
                for record in source_unresolved_same
            ],
            "exact_sha_groups_spanning_original_training_testing": exact_train_test_groups,
        },
    }

    if plan_enrichment_status != "validated" or plan_by_path is None:
        return {
            "status": "unavailable",
            "reason": (
                "No complete, mutually validated split-plan artifact set is available. "
                "Training/Testing values above are original provenance only, not proposed "
                "Train/Validation/Test assignments."
            ),
            **base_assessment,
            "confirmed_same_image_relationships_spanning_planned_splits": {
                "status": "unavailable",
                "candidate_relationships": [],
            },
            "unresolved_same_image_relationships_spanning_planned_splits": {
                "status": "unavailable",
                "candidate_relationships": [],
            },
            "component_reviews_spanning_planned_splits": {
                "status": "unavailable",
                "same_image_variant_decision_records": [],
                "unresolved_review_records": [],
                "note": (
                    "A component review does not assert a transitive identity relationship "
                    "among all component members."
                ),
            },
            "potential_train_validation_test_leakage_risks": {
                "status": "unavailable",
                "candidate_count": None,
                "component_count": None,
                "exact_group_count": None,
                "candidate_relationships": [],
                "component_investigations": [],
                "exact_group_relationships": [],
            },
            "recommendations_for_future_leakage_safe_split": [
                "Do not treat the original Training/Testing folders as independent evaluation evidence.",
                "Create and validate a group-atomic proposed Train/Validation/Test manifest before assessing planned-split leakage.",
                "Resolve P1 and P2 candidate/component investigations before a future split is materialized or used for model work.",
                "Keep exact SHA-256 groups together and retain this append-only decision ledger as review provenance.",
                "Do not relabel, merge, move, delete, or split images automatically from this review.",
            ],
        }

    planned_cross_split_candidates = [
        record for record in candidates if record["planned_cross_split"] is True
    ]
    planned_confirmed_same = [
        record
        for record in planned_cross_split_candidates
        if record["decision_state"] == "same_image_variant"
    ]
    planned_unresolved_same = [
        record
        for record in planned_cross_split_candidates
        if record["decision_state"]
        in {"pending", "likely_related", "uncertain", "conflicting_human_decisions"}
    ]
    planned_candidate_risks = [
        record
        for record in planned_cross_split_candidates
        if record["decision_state"] != "distinct_images"
    ]
    planned_component_relationships = [
        record for record in components if record["cross_split"] is True
    ]
    planned_component_risks = [
        record
        for record in planned_component_relationships
        if record["decision_state"] != "distinct_images"
    ]
    planned_component_confirmed_same = [
        record
        for record in planned_component_relationships
        if record["decision_state"] == "same_image_variant"
    ]
    planned_component_unresolved = [
        record
        for record in planned_component_relationships
        if record["decision_state"]
        in {"pending", "likely_related", "uncertain", "conflicting_human_decisions"}
    ]

    return {
        "status": "validated_assessment_available",
        **base_assessment,
        "confirmed_same_image_relationships_spanning_planned_splits": {
            "candidate_relationships": [
                _candidate_safety_record(record["candidate"], record)
                for record in planned_confirmed_same
            ],
        },
        "unresolved_same_image_relationships_spanning_planned_splits": {
            "candidate_relationships": [
                _candidate_safety_record(record["candidate"], record)
                for record in planned_unresolved_same
            ],
        },
        "component_reviews_spanning_planned_splits": {
            "same_image_variant_decision_records": [
                _component_safety_record(record) for record in planned_component_confirmed_same
            ],
            "unresolved_review_records": [
                _component_safety_record(record) for record in planned_component_unresolved
            ],
            "note": (
                "These are component-level review records only. They do not confirm that "
                "all connected component members have the same image identity or patient."
            ),
        },
        "potential_train_validation_test_leakage_risks": {
            "status": "review_required",
            "candidate_count": len(planned_candidate_risks),
            "component_count": len(planned_component_risks),
            "exact_group_count": len(planned_exact_group_conflicts),
            "candidate_relationships": [
                _candidate_safety_record(record["candidate"], record)
                for record in planned_candidate_risks
            ],
            "component_investigations": [
                _component_safety_record(record) for record in planned_component_risks
            ],
            "exact_group_relationships": planned_exact_group_conflicts,
        },
        "recommendations_for_future_leakage_safe_split": [
            "Do not change the validated proposed split automatically from these findings.",
            "Resolve confirmed and unresolved same-image-variant relationships that span planned splits before using a future manifest for model work.",
            "After human adjudication, keep confirmed same-image variants and approved related groups in one future split unit.",
            "Resolve cross-class label conflicts through human review before any label correction; this review never relabels images.",
            "Retain exact SHA-256 atomicity, validated provenance, and all ledger events when preparing a future leakage-safe split.",
        ],
    }


def _priority_mapping() -> JsonDict:
    """Document how existing pair/component tiers map into the integrity P1-P3 tiers."""
    return {
        "integrity_tiers": {
            "P1": (
                "Direct candidate evidence: cross-class, original Training/Testing cross-split, "
                "validated planned cross-split, or pHash Hamming distance zero."
            ),
            "P2": (
                "Components spanning three or more canonical groups, component-level relationships "
                "without direct conflicting evidence, and potential label inconsistencies that "
                "require human investigation without asserting a common image identity."
            ),
            "P3": "Remaining lower-risk pHash candidates and simple components.",
        },
        "existing_pair_p1_p5_mapping": {
            "P1_cross_split_and_cross_class": "integrity P1",
            "P2_cross_split_candidate": "integrity P1",
            "P3_cross_class_candidate": "integrity P1",
            "P4_phash_distance_zero": "integrity P1",
            "P5_other_candidate": (
                "integrity P2 only when its component is multi-group or otherwise ambiguous; "
                "otherwise integrity P3"
            ),
        },
        "existing_component_p1_p4_mapping": {
            "P1_cross_split_and_cross_class": (
                "integrity P1 for direct pHash edge evidence; otherwise integrity P2 for a "
                "component-level relation"
            ),
            "P2_cross_split_component": (
                "integrity P1 for direct pHash edge evidence; otherwise integrity P2"
            ),
            "P3_cross_class_component": (
                "integrity P1 for direct pHash edge evidence; otherwise integrity P2"
            ),
            "P4_high_similarity_component": (
                "integrity P2 when multi-group or ambiguous; otherwise integrity P3"
            ),
        },
        "non_identity_rule": (
            "An integrity priority is a manual-review order. It does not confirm a pHash "
            "candidate as a duplicate and does not assume component connectivity or pHash "
            "similarity is transitive."
        ),
    }


def _artifact_metadata(
    paths: Mapping[str, Path],
    *,
    include_plan: bool,
    include_component_report: bool = False,
) -> JsonDict:
    """Capture immutable file metadata for every artifact actually consumed in this run."""
    base = {
        "quality_report": near_review.artifact_metadata(paths["quality"]),
        "exact_duplicates_csv": near_review.artifact_metadata(paths["exact"]),
        "near_duplicates_csv": near_review.artifact_metadata(paths["near"]),
        "leakage_report": near_review.artifact_metadata(paths["leakage"]),
    }
    if include_plan:
        base.update(
            {
                "source_manifest": near_review.artifact_metadata(paths["source_manifest"]),
                "split_manifest": near_review.artifact_metadata(paths["split_manifest"]),
                "plan_report": near_review.artifact_metadata(paths["plan_report"]),
                "validation_report": near_review.artifact_metadata(paths["validation_report"]),
                "cross_class_review": near_review.artifact_metadata(paths["cross_class_review"]),
                "cross_provenance_review": near_review.artifact_metadata(
                    paths["cross_provenance_review"]
                ),
                "planned_cross_split_review": near_review.artifact_metadata(
                    paths["planned_cross_split_review"]
                ),
            }
        )
    if include_component_report:
        component_report_path = paths.get("component_report")
        if component_report_path is None:
            raise DataIntegrityReviewError("Component report metadata was requested without a path.")
        base["near_duplicate_component_report"] = near_review.artifact_metadata(
            component_report_path
        )
    return base


def _require_report_bool(value: Any, field: str) -> bool:
    """Require an actual boolean from a reusable component report."""
    if not isinstance(value, bool):
        raise DataIntegrityReviewError(f"{field} must be boolean in the component report.")
    return value


def _require_report_nonnegative_int(value: Any, field: str) -> int:
    """Require a nonnegative integer while rejecting boolean subclasses."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DataIntegrityReviewError(
            f"{field} must be a non-negative integer in the component report."
        )
    return value


def _component_evidence_fingerprint(components: Iterable[Mapping[str, Any]]) -> str:
    """Hash the stable graph facts that drive component priorities and split safety."""
    component_records: list[JsonDict] = []
    component_fields = (
        "component_id",
        "node_count",
        "canonical_group_count",
        "edge_count",
        "near_edge_count",
        "raw_candidate_count",
        "canonical_near_edge_count",
        "exact_logical_edge_count",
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
    )
    for index, component in enumerate(components, start=1):
        component_id = _require_text(
            component.get("component_id"), f"component fingerprint component {index} ID"
        )
        members = component.get("member_image_paths")
        group_ids = component.get("canonical_group_ids")
        near_edges = component.get("near_edges")
        if (
            not isinstance(members, list)
            or not all(isinstance(member, str) for member in members)
            or not isinstance(group_ids, list)
            or not all(isinstance(group_id, str) for group_id in group_ids)
            or not isinstance(near_edges, list)
        ):
            raise DataIntegrityReviewError(
                f"Component {component_id} has invalid graph data for fingerprinting."
            )
        normalized_edges: list[JsonDict] = []
        for edge_index, edge in enumerate(near_edges, start=1):
            if not isinstance(edge, Mapping):
                raise DataIntegrityReviewError(
                    f"Component {component_id} Near Duplicate edge {edge_index} is invalid."
                )
            candidate_ids = edge.get("candidate_ids")
            if not isinstance(candidate_ids, list) or not candidate_ids or not all(
                isinstance(candidate_id, str) and candidate_id for candidate_id in candidate_ids
            ):
                raise DataIntegrityReviewError(
                    f"Component {component_id} Near Duplicate edge {edge_index} has invalid candidate IDs."
                )
            normalized_edges.append(
                {
                    "path_a": _require_text(
                        edge.get("path_a"), f"component {component_id} edge path_a"
                    ),
                    "path_b": _require_text(
                        edge.get("path_b"), f"component {component_id} edge path_b"
                    ),
                    "candidate_ids": sorted(candidate_ids),
                    "hamming_distance": edge.get("hamming_distance"),
                    "similarity": edge.get("similarity"),
                    "cross_class": edge.get("cross_class"),
                    "source_provenance_cross_split": edge.get(
                        "source_provenance_cross_split"
                    ),
                    "planned_cross_split": edge.get("planned_cross_split"),
                }
            )
        component_records.append(
            {
                **{field: component.get(field) for field in component_fields},
                "component_id": component_id,
                "member_image_paths": sorted(members),
                "canonical_group_ids": sorted(group_ids),
                "near_edges": sorted(
                    normalized_edges,
                    key=lambda edge: (edge["path_a"], edge["path_b"], edge["candidate_ids"]),
                ),
            }
        )
    canonical = json.dumps(
        sorted(component_records, key=lambda record: record["component_id"]),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_reusable_component_report(
    path: Path,
    base_paths: Mapping[str, Path],
    *,
    plan_enrichment_status: str,
    candidate_ids: set[str],
    expected_components: Iterable[Mapping[str, Any]],
) -> JsonDict | None:
    """Use a compatible existing component report rather than re-running its analysis.

    A present component report is a provenance-bound input, not a loose cache.  It
    must have been built from the current immutable base artifacts and have passed
    its own graph validation.  A malformed or stale existing report is rejected
    instead of silently recomputing a different component snapshot.
    """
    report_path = Path(path)
    if not report_path.exists():
        return None
    if report_path.is_symlink() or not report_path.is_file():
        raise DataIntegrityReviewError(f"Component report is not a regular file: {report_path}")
    payload = near_review.read_json_object(report_path, "near_duplicate_component_report.json")
    if payload.get("schema_version") != "1.0":
        raise DataIntegrityReviewError("Component report must use schema_version 1.0.")
    if payload.get("plan_enrichment_status") != plan_enrichment_status:
        raise DataIntegrityReviewError(
            "Component report plan-enrichment status does not match the current integrity review."
        )
    metadata = payload.get("input_artifact_metadata")
    if not isinstance(metadata, dict):
        raise DataIntegrityReviewError("Component report input_artifact_metadata must be an object.")
    for report_key, path_key in (
        ("quality_report", "quality"),
        ("exact_duplicates_csv", "exact"),
        ("near_duplicates_csv", "near"),
        ("leakage_report", "leakage"),
    ):
        entry = metadata.get(report_key)
        expected = near_review.artifact_metadata(base_paths[path_key])
        if not isinstance(entry, dict) or any(entry.get(key) != expected[key] for key in expected):
            raise DataIntegrityReviewError(
                f"Component report does not match current {report_key} provenance."
            )
    if plan_enrichment_status == "validated":
        for report_key, path_key in (
            ("source_manifest", "source_manifest"),
            ("split_manifest", "split_manifest"),
            ("plan_report", "plan_report"),
            ("validation_report", "validation_report"),
        ):
            entry = metadata.get(report_key)
            expected = near_review.artifact_metadata(base_paths[path_key])
            if not isinstance(entry, dict) or any(
                entry.get(key) != expected[key] for key in expected
            ):
                raise DataIntegrityReviewError(
                    f"Component report does not match current {report_key} provenance."
                )
    validation = payload.get("validation")
    metrics = payload.get("graph_analysis")
    raw_components = payload.get("components")
    if not isinstance(validation, dict) or validation.get("status") != "passed":
        raise DataIntegrityReviewError("Component report graph validation must have passed status.")
    if not isinstance(metrics, dict) or not isinstance(raw_components, list):
        raise DataIntegrityReviewError("Component report is missing graph metrics or component records.")
    if metrics.get("raw_near_candidate_count") != len(candidate_ids):
        raise DataIntegrityReviewError(
            "Component report Near Duplicate candidate count differs from current evidence."
        )
    if metrics.get("component_count") != len(raw_components):
        raise DataIntegrityReviewError("Component report component count is inconsistent.")

    required_bool_fields = (
        "cross_class",
        "has_cross_class_near_edge",
        "cross_class_without_direct_near_edge",
        "has_cross_split_near_edge",
        "cross_split_without_direct_near_edge",
        "source_provenance_cross_split",
    )
    normalized: list[JsonDict] = []
    seen_component_ids: set[str] = set()
    for row_number, raw_component in enumerate(raw_components, start=1):
        if not isinstance(raw_component, dict):
            raise DataIntegrityReviewError(
                f"Component report component {row_number} must be an object."
            )
        component_id = _require_text(
            raw_component.get("component_id"), f"component report component {row_number} ID"
        )
        if component_id in seen_component_ids:
            raise DataIntegrityReviewError(
                f"Component report has a duplicate component_id: {component_id}"
            )
        seen_component_ids.add(component_id)
        near_edges = raw_component.get("near_duplicate_edges")
        member_paths = raw_component.get("member_image_paths")
        if not isinstance(near_edges, list) or not isinstance(member_paths, list) or not all(
            isinstance(member_path, str) for member_path in member_paths
        ):
            raise DataIntegrityReviewError(
                f"Component report component {component_id} has invalid edge or member-path data."
            )
        component = dict(raw_component)
        component["near_edges"] = near_edges
        component["member_image_paths"] = list(member_paths)
        for field in ("node_count", "canonical_group_count", "minimum_hamming_distance", "maximum_hamming_distance"):
            _require_report_nonnegative_int(component.get(field), f"component {component_id} {field}")
        if component["node_count"] < 1 or component["canonical_group_count"] < 1:
            raise DataIntegrityReviewError(
                f"Component report component {component_id} has an invalid empty size."
            )
        if component["minimum_hamming_distance"] > component["maximum_hamming_distance"]:
            raise DataIntegrityReviewError(
                f"Component report component {component_id} has an invalid pHash distance range."
            )
        for field in required_bool_fields:
            _require_report_bool(component.get(field), f"component {component_id} {field}")
        cross_split = component.get("cross_split")
        if cross_split is not None and not isinstance(cross_split, bool):
            raise DataIntegrityReviewError(
                f"component {component_id} cross_split must be boolean or null."
            )
        normalized.append(component)

    candidate_component_map = _component_by_candidate_id(normalized)
    if set(candidate_component_map) != candidate_ids:
        raise DataIntegrityReviewError(
            "Component report does not map every current Near Duplicate candidate exactly once."
        )
    if _component_evidence_fingerprint(normalized) != _component_evidence_fingerprint(
        expected_components
    ):
        raise DataIntegrityReviewError(
            "Component report graph evidence does not match the current validated candidates, "
            "exact groups, and split enrichment."
        )
    return {
        "components": normalized,
        "graph_metrics": metrics,
        "graph_validation": validation,
        "path": report_path,
    }


def _human_finding_records(
    resolutions: Iterable[Mapping[str, Any]],
    decision_state: str,
) -> list[JsonDict]:
    """Expose only human-adjudicated findings in the human section of the summary."""
    return [
        _resolution_public_record(resolution)
        for resolution in resolutions
        if resolution["decision_state"] == decision_state
    ]


def build_integrity_review(
    paths: Mapping[str, Path],
    *,
    allow_missing_plan: bool,
    decision_ledger_path: Path | None = None,
    legacy_queue_path: Path | None = None,
) -> JsonDict:
    """Validate evidence and build a data-integrity summary entirely in memory.

    This pure helper intentionally does not call the SageMaker runtime check and does
    not write images, reports, manifests, queues, or ledgers.  ``main`` applies the
    runtime boundary before it calls this function in an actual execution.
    """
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
    # Strict pair parsing retains producer-level duplicate-pair validation.  Graph
    # construction below reuses the component module's normalization and invariants.
    candidates = near_review.parse_near_candidates(near_rows)
    exact_registry = component_analysis.parse_exact_groups(exact_rows)
    component_analysis.validate_near_summary(near_summary, candidates)
    component_analysis.validate_exact_summary(quality, exact_registry)

    plan_artifacts_complete = near_review.plan_artifacts_present(dict(paths))
    plan_enrichment: JsonDict | None
    plan_by_path: dict[str, JsonDict] | None
    canonical_metadata_by_path: dict[str, JsonDict] | None
    if plan_artifacts_complete:
        plan_enrichment = near_review.validate_plan_enrichment(dict(paths))
        plan_by_path = plan_enrichment["source_by_path"]
        canonical_metadata_by_path = component_analysis.load_plan_canonical_metadata(
            paths["source_manifest"], plan_by_path
        )
        plan_enrichment_status = "validated"
    elif allow_missing_plan:
        plan_enrichment = None
        plan_by_path = None
        canonical_metadata_by_path = None
        plan_enrichment_status = "unavailable"
    else:
        raise DataIntegrityReviewError(
            "Validated plan artifacts are required for proposed split assessment. "
            "Use --allow-missing-plan only to generate a provenance-only integrity summary."
        )

    enriched_candidates = near_review.enrich_candidates(
        candidates,
        component_analysis.exact_index_for_plan(exact_registry),
        plan_by_path,
    )
    plan_review_queue_counts = (
        near_review.validate_plan_review_queues(
            enriched_candidates, plan_enrichment["review_indices"]
        )
        if plan_enrichment is not None
        else {}
    )
    graph = component_analysis.build_graph(
        enriched_candidates,
        exact_registry,
        plan_by_path=plan_by_path,
        canonical_metadata_by_path=canonical_metadata_by_path,
    )
    expected_components = component_analysis.analyze_components(
        graph, plan_enrichment_status
    )
    expected_graph_validation = component_analysis.validate_graph_integrity(
        graph, expected_components, enriched_candidates
    )
    expected_graph_metrics = component_analysis.graph_metrics(
        graph, expected_components, near_summary, plan_enrichment_status
    )
    component_report_path = Path(paths.get("component_report", COMPONENT_REPORT_PATH))
    reusable_component_report = load_reusable_component_report(
        component_report_path,
        paths,
        plan_enrichment_status=plan_enrichment_status,
        candidate_ids={candidate["pair_id"] for candidate in enriched_candidates},
        expected_components=expected_components,
    )
    if reusable_component_report is not None:
        components = reusable_component_report["components"]
        component_analysis_source = (
            "reused_component_report_verified_against_current_in_memory_graph"
        )
    else:
        components = expected_components
        component_analysis_source = "computed_in_memory_from_validated_base_artifacts"
    graph_validation = expected_graph_validation
    graph_metrics = expected_graph_metrics

    candidate_by_id = {candidate["pair_id"]: candidate for candidate in enriched_candidates}
    component_by_candidate = _component_by_candidate_id(components)
    if set(component_by_candidate) != set(candidate_by_id):
        raise DataIntegrityReviewError(
            "Validated component graph does not map every Near Duplicate candidate exactly once."
        )
    component_by_id = {component["component_id"]: component for component in components}
    known_subjects: dict[str, set[str]] = {
        "candidate": set(candidate_by_id),
        "component": set(component_by_id),
        "exact_group": set(exact_registry["groups_by_id"]),
    }

    ledger_path = Path(decision_ledger_path or paths.get("decision_ledger", DECISION_LEDGER_PATH))
    queue_path = Path(legacy_queue_path or paths.get("legacy_queue", LEGACY_REVIEW_QUEUE_PATH))
    ledger_entries = read_decision_ledger(ledger_path, known_subjects=known_subjects)
    legacy_queue = read_legacy_review_queue_decisions(queue_path, known_subjects["candidate"])
    decision_events: list[JsonDict] = [
        {**entry, "decision_source": "data_integrity_review_decision_ledger"}
        for entry in ledger_entries
    ]
    decision_events.extend(legacy_queue["events"])
    resolutions = resolve_decision_states(known_subjects, decision_events)

    candidate_records: list[JsonDict] = []
    for candidate in sorted(enriched_candidates, key=lambda item: item["pair_id"]):
        component_id = component_by_candidate[candidate["pair_id"]]
        priority, reasons = derive_integrity_candidate_priority(
            candidate, component_by_id[component_id]
        )
        resolution = resolutions[("candidate", candidate["pair_id"])]
        candidate_records.append(
            {
                "candidate_id": candidate["pair_id"],
                "component_id": component_id,
                "integrity_priority": priority,
                "integrity_priority_label": INTEGRITY_PRIORITY_LABELS[priority],
                "integrity_priority_reasons": reasons,
                "existing_pair_review_priority": candidate["review_priority"],
                "existing_pair_review_priority_label": candidate["review_priority_label"],
                "hamming_distance": candidate["hamming_distance"],
                "similarity": candidate["similarity"],
                "cross_class": candidate["cross_class"],
                "source_provenance_cross_split": candidate[
                    "source_provenance_cross_split"
                ],
                "planned_cross_split": candidate["planned_cross_split"],
                "plan_enrichment_status": candidate["plan_enrichment_status"],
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
                "decision_state": resolution["decision_state"],
                "reviewed": resolution["reviewed"],
                "candidate": candidate,
            }
        )

    component_records: list[JsonDict] = []
    for component in components:
        priority, reasons = derive_integrity_component_priority(component)
        resolution = resolutions[("component", component["component_id"])]
        component_records.append(
            {
                "component_id": component["component_id"],
                "integrity_priority": priority,
                "integrity_priority_label": INTEGRITY_PRIORITY_LABELS[priority],
                "integrity_priority_reasons": reasons,
                "existing_component_review_priority": component["review_priority"],
                "existing_component_review_priority_label": component[
                    "review_priority_label"
                ],
                "node_count": component["node_count"],
                "canonical_group_count": component["canonical_group_count"],
                "cross_class": component["cross_class"],
                "has_cross_class_near_edge": component["has_cross_class_near_edge"],
                "cross_class_without_direct_near_edge": component[
                    "cross_class_without_direct_near_edge"
                ],
                "cross_split": component["cross_split"],
                "has_cross_split_near_edge": component["has_cross_split_near_edge"],
                "cross_split_without_direct_near_edge": component[
                    "cross_split_without_direct_near_edge"
                ],
                "source_provenance_cross_split": component[
                    "source_provenance_cross_split"
                ],
                "minimum_hamming_distance": component["minimum_hamming_distance"],
                "maximum_hamming_distance": component["maximum_hamming_distance"],
                "member_image_paths": component["member_image_paths"],
                "decision_state": resolution["decision_state"],
                "reviewed": resolution["reviewed"],
            }
        )

    candidate_records.sort(
        key=lambda record: (
            int(record["integrity_priority"][1:]),
            record["hamming_distance"],
            -record["similarity"],
            record["candidate_id"],
        )
    )
    component_records.sort(
        key=lambda record: (
            int(record["integrity_priority"][1:]),
            record["minimum_hamming_distance"],
            -record["canonical_group_count"],
            -record["node_count"],
            record["component_id"],
        )
    )

    exact_resolutions = {
        ("exact_group", group_id): resolutions[("exact_group", group_id)]
        for group_id in known_subjects["exact_group"]
    }
    split_safety = build_split_safety_assessment(
        candidate_records,
        component_records,
        exact_registry,
        exact_resolutions,
        plan_enrichment_status=plan_enrichment_status,
        plan_by_path=plan_by_path,
    )

    candidate_resolution_list = [resolutions[("candidate", candidate_id)] for candidate_id in sorted(candidate_by_id)]
    component_resolution_list = [
        resolutions[("component", component_id)] for component_id in sorted(component_by_id)
    ]
    exact_resolution_list = [
        resolutions[("exact_group", group_id)]
        for group_id in sorted(exact_registry["groups_by_id"])
    ]
    all_resolution_list = (
        candidate_resolution_list + component_resolution_list + exact_resolution_list
    )
    candidate_decision_counts = decision_state_counts(candidate_resolution_list)
    component_decision_counts = decision_state_counts(component_resolution_list)
    exact_decision_counts = decision_state_counts(exact_resolution_list)
    all_decision_counts = decision_state_counts(all_resolution_list)

    human_same = _human_finding_records(all_resolution_list, "same_image_variant")
    human_distinct = _human_finding_records(all_resolution_list, "distinct_images")
    human_likely_related = _human_finding_records(all_resolution_list, "likely_related")
    human_uncertain = _human_finding_records(all_resolution_list, "uncertain")
    human_conflicts = _human_finding_records(
        all_resolution_list, "conflicting_human_decisions"
    )
    pending = _human_finding_records(all_resolution_list, "pending")

    missing_plan_artifacts = [
        key
        for key in (
            "source_manifest",
            "split_manifest",
            "plan_report",
            "validation_report",
            "cross_class_review",
            "cross_provenance_review",
            "planned_cross_split_review",
        )
        if not paths[key].is_file()
    ]
    summary_counts = {
        "total_near_candidates": len(candidate_records),
        "cross_class_candidates": sum(record["cross_class"] for record in candidate_records),
        "cross_split_candidates": sum(
            _candidate_has_cross_split_evidence(record["candidate"])
            for record in candidate_records
        ),
        "original_training_testing_cross_split_candidates": sum(
            record["source_provenance_cross_split"] for record in candidate_records
        ),
        "validated_planned_cross_split_candidates": (
            sum(record["planned_cross_split"] is True for record in candidate_records)
            if plan_enrichment_status == "validated"
            else None
        ),
        "components_requiring_manual_review": len(component_records),
        "pending_integrity_p1_candidate_reviews": sum(
            record["integrity_priority"] == "P1" and record["decision_state"] == "pending"
            for record in candidate_records
        ),
        "pending_integrity_p1_component_reviews": sum(
            record["integrity_priority"] == "P1" and record["decision_state"] == "pending"
            for record in component_records
        ),
        "reviewed_subjects": all_decision_counts["reviewed"],
        "pending_subjects": all_decision_counts["pending"],
        "reviewed_candidates": candidate_decision_counts["reviewed"],
        "pending_candidates": candidate_decision_counts["pending"],
        "confirmed_same_image_variants": len(human_same),
        "confirmed_distinct_images": len(human_distinct),
        "likely_related": len(human_likely_related),
        "uncertain": len(human_uncertain),
        "conflicting_human_decisions": len(human_conflicts),
        "unresolved_label_conflicts": len(
            split_safety["cross_class_conflicts_needing_review"]
        ),
        "potential_train_validation_test_leakage_risks": split_safety[
            "potential_train_validation_test_leakage_risks"
        ]["candidate_count"],
    }

    automatic_candidate_rows = [
        {
            key: record[key]
            for key in (
                "candidate_id",
                "component_id",
                "integrity_priority",
                "integrity_priority_label",
                "integrity_priority_reasons",
                "existing_pair_review_priority",
                "existing_pair_review_priority_label",
                "hamming_distance",
                "similarity",
                "cross_class",
                "source_provenance_cross_split",
                "planned_cross_split",
                "image_a_path",
                "image_b_path",
                "class_a",
                "class_b",
                "source_provenance_a",
                "source_provenance_b",
                "proposed_split_a",
                "proposed_split_b",
                "exact_group_id_a",
                "exact_group_id_b",
            )
        }
        for record in candidate_records
    ]
    automatic_component_rows = [
        {
            key: record[key]
            for key in (
                "component_id",
                "integrity_priority",
                "integrity_priority_label",
                "integrity_priority_reasons",
                "existing_component_review_priority",
                "existing_component_review_priority_label",
                "node_count",
                "canonical_group_count",
                "cross_class",
                "has_cross_class_near_edge",
                "cross_class_without_direct_near_edge",
                "cross_split",
                "has_cross_split_near_edge",
                "cross_split_without_direct_near_edge",
                "source_provenance_cross_split",
                "minimum_hamming_distance",
                "maximum_hamming_distance",
                "member_image_paths",
            )
        }
        for record in component_records
    ]

    warnings_for_summary: list[str] = []
    if not near_summary["candidate_search_complete"]:
        warnings_for_summary.append(
            "The upstream pHash candidate search was incomplete, so automatic candidate coverage is incomplete."
        )
    if plan_enrichment_status != "validated":
        warnings_for_summary.append(
            "Validated proposed split assessment is unavailable; original Training/Testing provenance is reported separately."
        )
    if human_conflicts:
        warnings_for_summary.append(
            "Conflicting human decisions remain unresolved and require adjudication."
        )

    return {
        "schema_version": "1.0",
        "analysis_status": (
            "complete_with_unresolved_review" if warnings_for_summary else "complete"
        ),
        "generated_at_utc": utc_now(),
        "provenance": {
            "base_artifact_provenance_validation": "passed",
            "leakage_validation_status": "passed",
            "input_artifact_metadata": _artifact_metadata(
                paths,
                include_plan=plan_enrichment_status == "validated",
                include_component_report=reusable_component_report is not None,
            ),
            "near_candidate_search_complete": near_summary["candidate_search_complete"],
            "plan_enrichment_status": plan_enrichment_status,
            "proposed_split_assessment": (
                "available_from_complete_validated_plan"
                if plan_enrichment_status == "validated"
                else "unavailable"
            ),
            "original_training_testing_provenance_interpretation": (
                "Training/Testing values are source-folder provenance. They do not establish "
                "independent evaluation after detected duplicate evidence."
            ),
            "plan_review_queue_counts": plan_review_queue_counts,
            "incomplete_or_absent_plan_artifacts": (
                [] if plan_enrichment_status == "validated" else missing_plan_artifacts
            ),
            "legacy_near_duplicate_review_queue": {
                key: value for key, value in legacy_queue.items() if key != "events"
            },
            "decision_ledger": {
                "path": project_relative(ledger_path),
                "entry_count": len(ledger_entries),
                "append_only": True,
                "stable_fields": DECISION_LEDGER_FIELDS,
            },
            "component_analysis_source": component_analysis_source,
            "near_duplicate_component_report": (
                project_relative(component_report_path)
                if reusable_component_report is not None
                else "not_available"
            ),
        },
        "summary_counts": summary_counts,
        "automatic_candidates": {
            "interpretation": (
                "pHash rows and connected components are automatic review candidates only. "
                "They are not confirmed duplicates, label errors, merge instructions, or split changes."
            ),
            "near_candidate_count": len(candidate_records),
            "cross_class_candidate_count": sum(
                record["cross_class"] for record in candidate_records
            ),
            "cross_split_candidate_count": summary_counts["cross_split_candidates"],
            "zero_distance_candidate_count": sum(
                record["hamming_distance"] == 0 for record in candidate_records
            ),
            "integrity_priority_distribution": _priority_distribution(candidate_records),
            "candidates": automatic_candidate_rows,
            "components_requiring_manual_review": len(component_records),
            "component_priority_distribution": _priority_distribution(component_records),
            "components": automatic_component_rows,
            "immutable_exact_evidence": {
                "exact_group_count": len(exact_registry["groups_by_id"]),
                "exact_group_member_count": len(exact_registry["member_by_path"]),
                "cross_class_exact_group_count": sum(
                    group["declared_cross_class"]
                    for group in exact_registry["groups_by_id"].values()
                ),
                "original_training_testing_exact_leakage_group_count": sum(
                    group["declared_train_test_leakage"]
                    for group in exact_registry["groups_by_id"].values()
                ),
            },
        },
        "human_confirmed_findings": {
            "interpretation": (
                "Only final explicit human determinations appear here. An automatic pHash "
                "candidate is never promoted to a confirmed duplicate by this summary."
            ),
            "confirmed_same_image_variants": human_same,
            "confirmed_distinct_images": human_distinct,
            "decision_counts_by_subject_type": {
                "candidate": candidate_decision_counts,
                "component": component_decision_counts,
                "exact_group": exact_decision_counts,
                "all_subjects": all_decision_counts,
            },
        },
        "unresolved_cases": {
            "pending_review": pending,
            "human_assessed_likely_related_requires_follow_up": human_likely_related,
            "human_uncertain": human_uncertain,
            "conflicting_human_decisions": human_conflicts,
            "unresolved_label_conflicts": split_safety[
                "cross_class_conflicts_needing_review"
            ],
            "conservative_merge_rule": (
                "Different nonblank human decisions for the same subject remain unresolved; "
                "the review does not choose a latest, majority, or preferred decision."
            ),
        },
        "split_safety_assessment": split_safety,
        "prioritized_review_workflow": {
            "interpretation": (
                "These are manual-review queues derived from automatic evidence. A priority "
                "does not confirm duplicate identity, patient identity, label error, or leakage."
            ),
            **{
                priority: {
                    "candidate_ids": [
                        record["candidate_id"]
                        for record in candidate_records
                        if record["integrity_priority"] == priority
                    ],
                    "component_ids": [
                        record["component_id"]
                        for record in component_records
                        if record["integrity_priority"] == priority
                    ],
                    "pending_candidate_count": sum(
                        record["integrity_priority"] == priority
                        and record["decision_state"] == "pending"
                        for record in candidate_records
                    ),
                    "pending_component_count": sum(
                        record["integrity_priority"] == priority
                        and record["decision_state"] == "pending"
                        for record in component_records
                    ),
                }
                for priority in ("P1", "P2", "P3")
            },
        },
        "priority_mapping": _priority_mapping(),
        "graph_analysis": graph_metrics,
        "graph_validation": graph_validation,
        "review_subject_catalog": {
            "candidate_ids": sorted(known_subjects["candidate"]),
            "component_ids": sorted(known_subjects["component"]),
            "exact_group_ids": sorted(known_subjects["exact_group"]),
        },
        "safety": {
            "sagemaker_only_runtime_enforced_by_main": True,
            "source_mri_images_modified_or_deleted": False,
            "mri_images_written": False,
            "base_quality_or_duplicate_reports_modified": False,
            "source_or_split_manifests_modified": False,
            "labels_modified": False,
            "exact_groups_merged_or_split": False,
            "proposed_splits_changed": False,
            "model_training_performed": False,
            "legacy_near_duplicate_review_queue_written": False,
            "decision_ledger_overwritten": False,
            "automatic_relabel_merge_or_split_change": False,
        },
        "limitations": [
            "pHash similarity is a manual-review signal, not confirmation of duplicate identity, data leakage, or a label error.",
            "A connected component records a chain of candidate/exact evidence for investigation. It does not establish one image identity and pHash similarity is not assumed transitive.",
            "Original Training/Testing values are provenance only. Proposed Train/Validation/Test assessment is populated only from a complete validated plan artifact set.",
            "No patient, study, acquisition, accession, or series identifier is available, so patient-level independence cannot be established.",
            "This review records decisions and recommendations only. It does not materialize, relabel, merge, move, delete, or split MRI data.",
        ],
        "warnings": warnings_for_summary,
        "outputs": {},
        "completed_at_utc": utc_now(),
    }


def _resolve_project_path(path: Path, *, must_exist: bool) -> Path:
    """Reuse the established project-containment rules while exposing local errors."""
    try:
        return near_review.resolve_project_path(path, must_exist=must_exist)
    except near_review.ReviewInputError as exception:
        raise DataIntegrityReviewError(str(exception)) from exception


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse data-integrity options without opening reports, manifests, or images."""
    parser = argparse.ArgumentParser(
        description=(
            "Create a SageMaker-only data-integrity summary from read-only duplicate evidence. "
            "Only the derived summary may be overwritten; decision sources are never replaced."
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
        "--cross-provenance-review", type=Path, default=CROSS_PROVENANCE_PLAN_REVIEW_PATH
    )
    parser.add_argument(
        "--planned-cross-split-review", type=Path, default=PLANNED_CROSS_SPLIT_REVIEW_PATH
    )
    parser.add_argument("--legacy-review-queue", type=Path, default=LEGACY_REVIEW_QUEUE_PATH)
    parser.add_argument(
        "--component-report",
        type=Path,
        default=COMPONENT_REPORT_PATH,
        help=(
            "Existing provenance-validated component report to reuse when present; "
            "otherwise components are derived in memory from the same base evidence."
        ),
    )
    parser.add_argument("--decision-ledger", type=Path, default=DECISION_LEDGER_PATH)
    parser.add_argument("--output", type=Path, default=SUMMARY_PATH)
    parser.add_argument(
        "--allow-missing-plan",
        action="store_true",
        help=(
            "Create a provenance-only summary when the complete validated plan artifact set "
            "is unavailable. Proposed Train/Validation/Test assessment stays unavailable."
        ),
    )
    parser.add_argument(
        "--overwrite-summary",
        "--overwrite-output",
        dest="overwrite_summary",
        action="store_true",
        help=(
            "Allow replacement of the derived data_integrity_summary.json only. "
            "Decision ledgers and legacy queues are never overwritten."
        ),
    )
    parser.add_argument(
        "--record-decision",
        "--decision",
        dest="decision",
        choices=ALLOWED_DECISIONS,
        help="Append exactly one human decision to the durable ledger before writing the summary.",
    )
    parser.add_argument(
        "--decision-subject-type",
        "--subject-type",
        dest="decision_subject_type",
        choices=ALLOWED_SUBJECT_TYPES,
        help="Subject type for --record-decision.",
    )
    parser.add_argument(
        "--decision-subject-id",
        "--subject-id",
        dest="decision_subject_id",
        help="Validated candidate, component, or exact-group ID for --record-decision.",
    )
    parser.add_argument("--reviewer-id", default="", help="Optional reviewer identifier for ledger event.")
    parser.add_argument(
        "--reviewer-notes", default="", help="Optional reviewer notes for ledger event."
    )
    parser.add_argument(
        "--evidence-references",
        default=None,
        help="Optional ledger evidence reference; defaults to subject_type:subject_id.",
    )
    parser.add_argument(
        "--decision-event-id",
        default=None,
        help="Optional unique event ID for an idempotent external review workflow.",
    )
    parser.add_argument(
        "--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO"
    )
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Use terminal-only logs and never create data-adjacent log files."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def validate_arguments(args: argparse.Namespace) -> JsonDict:
    """Validate paths and make summary replacement opt-in before any ledger append."""
    decision_options = (
        args.decision_subject_type,
        args.decision_subject_id,
        args.reviewer_id,
        args.reviewer_notes,
        args.evidence_references,
        args.decision_event_id,
    )
    if args.decision:
        if not args.decision_subject_type or not args.decision_subject_id:
            raise DataIntegrityReviewError(
                "--record-decision requires --decision-subject-type and --decision-subject-id."
            )
    elif any(value not in {None, ""} for value in decision_options):
        raise DataIntegrityReviewError(
            "Decision subject, reviewer, evidence, and event options require --record-decision."
        )

    paths: JsonDict = {
        "quality": _resolve_project_path(args.quality_report, must_exist=True),
        "exact": _resolve_project_path(args.exact_duplicates, must_exist=True),
        "near": _resolve_project_path(args.near_duplicates, must_exist=True),
        "leakage": _resolve_project_path(args.leakage_report, must_exist=True),
        "source_manifest": _resolve_project_path(args.source_manifest, must_exist=False),
        "split_manifest": _resolve_project_path(args.split_manifest, must_exist=False),
        "plan_report": _resolve_project_path(args.plan_report, must_exist=False),
        "validation_report": _resolve_project_path(args.validation_report, must_exist=False),
        "cross_class_review": _resolve_project_path(args.cross_class_review, must_exist=False),
        "cross_provenance_review": _resolve_project_path(
            args.cross_provenance_review, must_exist=False
        ),
        "planned_cross_split_review": _resolve_project_path(
            args.planned_cross_split_review, must_exist=False
        ),
        "legacy_queue": _resolve_project_path(args.legacy_review_queue, must_exist=False),
        "component_report": _resolve_project_path(args.component_report, must_exist=False),
        "decision_ledger": _resolve_project_path(args.decision_ledger, must_exist=False),
        "summary": _resolve_project_path(args.output, must_exist=False),
    }
    for key in ("legacy_queue", "component_report", "decision_ledger", "summary"):
        if not near_review.is_within(REPORTS_DIR, paths[key]):
            raise DataIntegrityReviewError(f"{key} must remain below reports/.")
    immutable_inputs = {
        paths[key]
        for key in (
            "quality",
            "exact",
            "near",
            "leakage",
            "source_manifest",
            "split_manifest",
            "plan_report",
            "validation_report",
            "cross_class_review",
            "cross_provenance_review",
            "planned_cross_split_review",
            "component_report",
        )
    }
    if paths["legacy_queue"] in immutable_inputs:
        raise DataIntegrityReviewError(
            "The legacy queue path must not point at a base artifact or split-plan input."
        )
    if paths["decision_ledger"] in immutable_inputs | {paths["legacy_queue"]}:
        raise DataIntegrityReviewError(
            "The decision ledger path must be distinct from every read-only input and legacy queue."
        )
    protected_inputs = immutable_inputs | {paths["legacy_queue"], paths["decision_ledger"]}
    if paths["summary"] in protected_inputs:
        raise DataIntegrityReviewError(
            "The derived summary path must not overwrite an input, decision ledger, or legacy queue."
        )
    if paths["summary"].exists() and not args.overwrite_summary:
        raise DataIntegrityReviewError(
            "Derived summary already exists. Review it first or use --overwrite-summary; "
            "decision sources remain protected."
        )
    return paths


def _known_subjects_from_summary(summary: Mapping[str, Any]) -> dict[str, set[str]]:
    """Recover the validated subject catalog after a dry in-memory review build."""
    catalog = summary.get("review_subject_catalog")
    if not isinstance(catalog, dict):
        raise DataIntegrityReviewError("Summary did not contain a validated review subject catalog.")
    result: dict[str, set[str]] = {}
    for subject_type in ALLOWED_SUBJECT_TYPES:
        values = catalog.get(f"{subject_type}_ids")
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise DataIntegrityReviewError(
                f"Summary did not contain valid {subject_type} identifiers."
            )
        result[subject_type] = set(values)
    return result


def write_summary(path: Path, summary: JsonDict, *, overwrite: bool) -> None:
    """Atomically write only the derived JSON summary, never a decision source."""
    try:
        near_review.write_json_new(path, summary, overwrite)
    except near_review.ReviewInputError as exception:
        raise DataIntegrityReviewError(str(exception)) from exception


def print_summary(summary: Mapping[str, Any]) -> None:
    """Print concise review status after SageMaker-only output succeeds."""
    counts = summary["summary_counts"]
    split_status = summary["split_safety_assessment"]["status"]
    print("NeuroScope AI Data Integrity Review")
    print(f"Near Duplicate candidates: {counts['total_near_candidates']}")
    print(f"Cross-class candidates: {counts['cross_class_candidates']}")
    print(f"Cross-split candidates: {counts['cross_split_candidates']}")
    print(f"Components requiring manual review: {counts['components_requiring_manual_review']}")
    print(f"Reviewed / pending subjects: {counts['reviewed_subjects']} / {counts['pending_subjects']}")
    print(f"Split safety assessment: {split_status}")


def main(argv: list[str] | None = None) -> int:
    """Run SageMaker-only review generation and optionally append one human decision."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        ensure_sagemaker_runtime()
        paths = validate_arguments(args)
        # Build once before mutation to validate the subject ID against current evidence.
        summary = build_integrity_review(
            paths,
            allow_missing_plan=args.allow_missing_plan,
            decision_ledger_path=paths["decision_ledger"],
            legacy_queue_path=paths["legacy_queue"],
        )
        appended_event: JsonDict | None = None
        if args.decision:
            appended_event = append_decision(
                paths["decision_ledger"],
                subject_type=args.decision_subject_type,
                subject_id=args.decision_subject_id,
                decision=args.decision,
                reviewer_notes=args.reviewer_notes,
                reviewer_id=args.reviewer_id,
                evidence_references=args.evidence_references,
                event_id=args.decision_event_id,
                known_subjects=_known_subjects_from_summary(summary),
            )
            # Rebuild from the immutable inputs plus appended event so the emitted
            # derived summary faithfully records its current decision state.
            summary = build_integrity_review(
                paths,
                allow_missing_plan=args.allow_missing_plan,
                decision_ledger_path=paths["decision_ledger"],
                legacy_queue_path=paths["legacy_queue"],
            )
        summary["outputs"] = {
            "summary": project_relative(paths["summary"]),
            "decision_ledger": project_relative(paths["decision_ledger"]),
            "legacy_near_duplicate_review_queue": project_relative(paths["legacy_queue"]),
            "appended_decision_event_id": appended_event["event_id"] if appended_event else "",
        }
        write_summary(paths["summary"], summary, overwrite=args.overwrite_summary)
    except (
        DataIntegrityReviewError,
        near_review.ReviewInputError,
        component_analysis.ComponentInputError,
        RuntimeError,
        OSError,
        json.JSONDecodeError,
        csv.Error,
        ValueError,
    ) as exception:
        LOGGER.error("Data integrity review was not generated: %s", exception)
        return 2
    print_summary(summary)
    print(f"Summary: {paths['summary']}")
    print(f"Decision ledger: {paths['decision_ledger']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
