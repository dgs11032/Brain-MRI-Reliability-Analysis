"""Focused offline tests for the read-only data-integrity review workflow."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import data_integrity_review as integrity
import analyze_near_duplicate_components as component_analysis
import generate_near_duplicate_review as near_review


def digest(character: str) -> str:
    """Return a fixture SHA-256 value accepted by the existing parsers."""
    return character * 64


def phash_for_digest(value: str) -> str:
    """Keep repeated path metadata compatible across candidate fixture rows."""
    return f"{int(value[0], 16):016x}"


def near_row(
    candidate_id: str,
    path_a: str,
    sha_a: str,
    class_a: str,
    provenance_a: str,
    path_b: str,
    sha_b: str,
    class_b: str,
    provenance_b: str,
    hamming_distance: int = 2,
) -> dict[str, str]:
    """Build one source Near Duplicate CSV row with internally consistent evidence."""
    cross_class = class_a != class_b
    source_cross_split = {provenance_a, provenance_b} == {"Training", "Testing"}
    return {
        "candidate_id": candidate_id,
        "path_a": path_a,
        "split_a": provenance_a,
        "class_a": class_a,
        "width_a": "32",
        "height_a": "32",
        "mode_a": "L",
        "pixel_sha256_a": sha_a,
        "phash_a": phash_for_digest(sha_a),
        "path_b": path_b,
        "split_b": provenance_b,
        "class_b": class_b,
        "width_b": "32",
        "height_b": "32",
        "mode_b": "L",
        "pixel_sha256_b": sha_b,
        "phash_b": phash_for_digest(sha_b),
        "hamming_distance": str(hamming_distance),
        "similarity": f"{1 - hamming_distance / 64:.8f}",
        "cross_class": str(cross_class),
        "train_test_candidate": str(source_cross_split),
        "review_status": "candidate_requires_human_review",
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    """Write a small fixture CSV with the repository's UTF-8/newline convention."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_base_artifacts(
    directory: Path,
    candidates: list[dict[str, str]],
    *,
    exact_rows: list[dict[str, str]] | None = None,
) -> dict[str, Path]:
    """Create a provenance-linked minimum artifact set for pure-helper tests."""
    reports = directory / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    quality_path = reports / "classification_quality_report.json"
    exact_path = reports / "exact_duplicates.csv"
    near_path = reports / "near_duplicates.csv"
    leakage_path = reports / "leakage_analysis_report.json"
    exact_rows = exact_rows or []

    exact_group_ids = {row["group_id"] for row in exact_rows}
    quality = {
        "schema_version": "1.0",
        "near_duplicates": {
            "candidate_search_complete": True,
            "candidate_count": len(candidates),
            "cross_class_candidate_count": sum(
                row["cross_class"] == "True" for row in candidates
            ),
            "train_test_candidate_count": sum(
                row["train_test_candidate"] == "True" for row in candidates
            ),
        },
        "exact_duplicates": {
            "group_count": len(exact_group_ids),
            "duplicate_image_count": len(exact_rows),
        },
    }
    quality_path.write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")
    write_csv(exact_path, sorted(near_review.REQUIRED_EXACT_COLUMNS), exact_rows)
    write_csv(near_path, sorted(near_review.REQUIRED_NEAR_COLUMNS), candidates)

    leakage = {
        "schema_version": "1.0",
        "validation": {"status": "passed"},
        "input_artifact_metadata": {
            "quality_report": near_review.artifact_metadata(quality_path),
            "exact_duplicates_csv": near_review.artifact_metadata(exact_path),
            "near_duplicates_csv": near_review.artifact_metadata(near_path),
        },
    }
    leakage_path.write_text(json.dumps(leakage, indent=2) + "\n", encoding="utf-8")
    return {
        "quality": quality_path,
        "exact": exact_path,
        "near": near_path,
        "leakage": leakage_path,
        "source_manifest": reports / "classification_source_manifest.csv",
        "split_manifest": reports / "classification_group_split_plan.csv",
        "plan_report": reports / "group_split_plan_report.json",
        "validation_report": reports / "group_split_validation_report.json",
        "cross_class_review": reports / "near_duplicate_cross_class_review.csv",
        "cross_provenance_review": reports / "near_duplicate_cross_provenance_review.csv",
        "planned_cross_split_review": reports / "near_duplicate_planned_cross_split_review.csv",
        "legacy_queue": reports / "near_duplicate_review_queue.csv",
        "component_report": reports / "near_duplicate_component_report.json",
        "decision_ledger": reports / "data_integrity_review_decisions.csv",
        "summary": reports / "data_integrity_summary.json",
    }


def write_validated_plan(
    paths: dict[str, Path],
    candidates: list[dict[str, str]],
    proposed_by_path: dict[str, str],
) -> None:
    """Create the complete, mutually consistent plan set expected by pair enrichment."""
    source_by_path: dict[str, dict[str, str]] = {}
    for candidate in candidates:
        for side in ("a", "b"):
            path = candidate[f"path_{side}"]
            source_by_path[path] = {
                "source_path": path,
                "class_name": candidate[f"class_{side}"],
                "source_split_provenance": candidate[f"split_{side}"],
                "pixel_sha256": candidate[f"pixel_sha256_{side}"],
                "group_id": f"singleton_{candidate[f'pixel_sha256_{side}']}",
                "group_size": "1",
                "is_canonical": "True",
                "canonical_source_path": path,
                "proposed_split": proposed_by_path[path],
            }
    source_fields = sorted(near_review.REQUIRED_SOURCE_COLUMNS | {"canonical_source_path"})
    source_rows = [source_by_path[path] for path in sorted(source_by_path)]
    write_csv(paths["source_manifest"], source_fields, source_rows)

    split_rows: list[dict[str, str]] = []
    for source in source_rows:
        split_rows.append(
            {
                "canonical_source_path": source["canonical_source_path"],
                "class_name": source["class_name"],
                "pixel_sha256": source["pixel_sha256"],
                "group_id": source["group_id"],
                "proposed_split": source["proposed_split"],
                "manifest_status": "proposed_requires_validation",
            }
        )
    write_csv(paths["split_manifest"], sorted(near_review.REQUIRED_SPLIT_COLUMNS), split_rows)

    plan = {
        "schema_version": "1.0",
        "plan_status": "proposed_requires_validation",
        "input_artifact_sha256": {
            "quality_report": near_review.sha256_file(paths["quality"]),
            "exact_duplicates_csv": near_review.sha256_file(paths["exact"]),
            "near_duplicates_csv": near_review.sha256_file(paths["near"]),
            "leakage_report": near_review.sha256_file(paths["leakage"]),
        },
    }
    paths["plan_report"].write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    validation = {
        "schema_version": "1.0",
        "validation_status": "passed",
        "input_sha256": {
            "source_manifest": near_review.sha256_file(paths["source_manifest"]),
            "split_manifest": near_review.sha256_file(paths["split_manifest"]),
            "plan_report": near_review.sha256_file(paths["plan_report"]),
        },
    }
    paths["validation_report"].write_text(
        json.dumps(validation, indent=2) + "\n", encoding="utf-8"
    )

    review_rows: list[dict[str, str]] = []
    for candidate in candidates:
        path_a = candidate["path_a"]
        path_b = candidate["path_b"]
        review_rows.append(
            {
                "candidate_id": candidate["candidate_id"],
                "path_a": path_a,
                "class_a": candidate["class_a"],
                "source_split_a": candidate["split_a"],
                "group_id_a": source_by_path[path_a]["group_id"],
                "proposed_split_a": proposed_by_path[path_a],
                "path_b": path_b,
                "class_b": candidate["class_b"],
                "source_split_b": candidate["split_b"],
                "group_id_b": source_by_path[path_b]["group_id"],
                "proposed_split_b": proposed_by_path[path_b],
                "hamming_distance": candidate["hamming_distance"],
                "similarity": candidate["similarity"],
                "cross_class": candidate["cross_class"],
                "source_provenance_cross_split": candidate["train_test_candidate"],
                "planned_cross_split": str(
                    proposed_by_path[path_a] != proposed_by_path[path_b]
                ),
                "automatic_action": "none",
                "review_status": "manual_review_required",
            }
        )
    fields = sorted(near_review.REQUIRED_PLAN_REVIEW_COLUMNS)
    write_csv(
        paths["cross_class_review"],
        fields,
        [row for row in review_rows if row["cross_class"] == "True"],
    )
    write_csv(
        paths["cross_provenance_review"],
        fields,
        [row for row in review_rows if row["source_provenance_cross_split"] == "True"],
    )
    write_csv(
        paths["planned_cross_split_review"],
        fields,
        [row for row in review_rows if row["planned_cross_split"] == "True"],
    )


def write_reusable_component_report(
    paths: dict[str, Path], candidates: list[dict[str, str]]
) -> None:
    """Materialize a provenance-compatible existing component report fixture."""
    quality = near_review.read_json_object(paths["quality"], "quality")
    near_summary = quality["near_duplicates"]
    parsed = near_review.parse_near_candidates(
        near_review.read_csv_rows(paths["near"], near_review.REQUIRED_NEAR_COLUMNS, "near")
    )
    enriched = near_review.enrich_candidates(parsed, {}, plan_by_path=None)
    registry = component_analysis.parse_exact_groups([])
    graph = component_analysis.build_graph(enriched, registry)
    components = component_analysis.analyze_components(graph, "unavailable")
    report = {
        "schema_version": "1.0",
        "plan_enrichment_status": "unavailable",
        "input_artifact_metadata": {
            "quality_report": near_review.artifact_metadata(paths["quality"]),
            "exact_duplicates_csv": near_review.artifact_metadata(paths["exact"]),
            "near_duplicates_csv": near_review.artifact_metadata(paths["near"]),
            "leakage_report": near_review.artifact_metadata(paths["leakage"]),
        },
        "validation": component_analysis.validate_graph_integrity(
            graph, components, enriched
        ),
        "graph_analysis": component_analysis.graph_metrics(
            graph, components, near_summary, "unavailable"
        ),
        "components": component_analysis.component_report_records(components),
    }
    paths["component_report"].write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def write_legacy_queue(path: Path, candidate_id: str, decision: str) -> None:
    """Write a compatible legacy queue row without using it as an output target."""
    write_csv(
        path,
        [
            "pair_id",
            "reviewer_decision",
            "reviewer_notes",
            "reviewer_id",
            "reviewed_at_utc",
            "review_status",
        ],
        [
            {
                "pair_id": candidate_id,
                "reviewer_decision": decision,
                "reviewer_notes": "legacy note",
                "reviewer_id": "legacy-reviewer",
                "reviewed_at_utc": "2027-01-01T00:00:00Z",
                "review_status": "pending",
            }
        ],
    )


class DataIntegrityReviewTests(unittest.TestCase):
    """Exercise decision durability, conservative resolution, and read-only analysis."""

    def test_append_decision_preserves_prior_entries(self) -> None:
        """Appending a new event preserves old events and the stable ledger schema."""
        with TemporaryDirectory() as temporary_directory:
            ledger = Path(temporary_directory) / "reports" / "data_integrity_review_decisions.csv"
            known = {"candidate": {"near_00001"}, "component": set(), "exact_group": set()}
            first = integrity.append_decision(
                ledger,
                subject_type="candidate",
                subject_id="near_00001",
                decision="same_image_variant",
                reviewer_id="r1",
                reviewer_notes="first review",
                evidence_references="near_duplicates.csv#near_00001",
                reviewed_at_utc="2027-01-01T00:00:00Z",
                event_id="event_00001",
                known_subjects=known,
            )
            first_contents = ledger.read_text(encoding="utf-8")
            second = integrity.append_decision(
                ledger,
                subject_type="candidate",
                subject_id="near_00001",
                decision="same_image_variant",
                reviewer_id="r2",
                reviewed_at_utc="2027-01-02T00:00:00Z",
                event_id="event_00002",
                known_subjects=known,
            )
            entries = integrity.read_decision_ledger(ledger, known_subjects=known)

            self.assertEqual(first["event_id"], "event_00001")
            self.assertEqual(second["event_id"], "event_00002")
            self.assertTrue(ledger.read_text(encoding="utf-8").startswith(first_contents))
            self.assertEqual([entry["event_id"] for entry in entries], ["event_00001", "event_00002"])
            with ledger.open("r", encoding="utf-8", newline="") as source:
                self.assertEqual(csv.DictReader(source).fieldnames, integrity.DECISION_LEDGER_FIELDS)

    def test_invalid_decision_is_rejected_without_creating_a_ledger(self) -> None:
        """Unsupported decisions fail before any durable decision source is created."""
        with TemporaryDirectory() as temporary_directory:
            ledger = Path(temporary_directory) / "reports" / "data_integrity_review_decisions.csv"
            known = {"candidate": {"near_00001"}, "component": set(), "exact_group": set()}

            with self.assertRaises(integrity.DataIntegrityReviewError):
                integrity.append_decision(
                    ledger,
                    subject_type="candidate",
                    subject_id="near_00001",
                    decision="merge_images",
                    known_subjects=known,
                )

            self.assertFalse(ledger.exists())

    def test_legacy_queue_decision_is_preserved_and_reported_read_only(self) -> None:
        """A compatible legacy decision is read, never rewritten, and remains human evidence."""
        candidate = near_row(
            "near_00001",
            "Training/Alpha/a.jpg",
            digest("a"),
            "Alpha",
            "Training",
            "Training/Alpha/b.jpg",
            digest("b"),
            "Alpha",
            "Training",
        )
        with TemporaryDirectory() as temporary_directory:
            paths = write_base_artifacts(Path(temporary_directory), [candidate])
            write_legacy_queue(paths["legacy_queue"], "near_00001", "same_image_variant")
            queue_before = paths["legacy_queue"].read_bytes()

            summary = integrity.build_integrity_review(paths, allow_missing_plan=True)

            self.assertEqual(paths["legacy_queue"].read_bytes(), queue_before)
            self.assertEqual(summary["provenance"]["legacy_near_duplicate_review_queue"]["status"], "read_only_loaded")
            self.assertEqual(summary["summary_counts"]["confirmed_same_image_variants"], 1)
            finding = summary["human_confirmed_findings"]["confirmed_same_image_variants"][0]
            self.assertEqual(finding["subject_id"], "near_00001")
            self.assertIn("legacy_near_duplicate_review_queue", finding["decision_sources"])

    def test_conflicting_human_decisions_remain_unresolved(self) -> None:
        """A ledger cannot silently override a different legacy human decision."""
        candidate = near_row(
            "near_00001",
            "Training/Alpha/a.jpg",
            digest("a"),
            "Alpha",
            "Training",
            "Training/Alpha/b.jpg",
            digest("b"),
            "Alpha",
            "Training",
        )
        with TemporaryDirectory() as temporary_directory:
            paths = write_base_artifacts(Path(temporary_directory), [candidate])
            write_legacy_queue(paths["legacy_queue"], "near_00001", "same_image_variant")
            integrity.append_decision(
                paths["decision_ledger"],
                subject_type="candidate",
                subject_id="near_00001",
                decision="distinct_images",
                reviewed_at_utc="2027-01-02T00:00:00Z",
                event_id="event_conflict",
                known_subjects={"candidate": {"near_00001"}, "component": set(), "exact_group": set()},
            )

            summary = integrity.build_integrity_review(paths, allow_missing_plan=True)

            self.assertEqual(summary["summary_counts"]["confirmed_same_image_variants"], 0)
            self.assertEqual(summary["summary_counts"]["confirmed_distinct_images"], 0)
            self.assertEqual(summary["summary_counts"]["conflicting_human_decisions"], 1)
            conflict = summary["unresolved_cases"]["conflicting_human_decisions"][0]
            self.assertEqual(conflict["decision_state"], "conflicting_human_decisions")
            self.assertEqual(conflict["subject_id"], "near_00001")

    def test_summary_counts_partition_candidates_and_mark_missing_plan_unavailable(self) -> None:
        """Automatic candidate totals, priority tiers, and no-plan status remain consistent."""
        candidates = [
            near_row(
                "near_00001",
                "Training/Alpha/a.jpg",
                digest("a"),
                "Alpha",
                "Training",
                "Testing/Beta/b.jpg",
                digest("b"),
                "Beta",
                "Testing",
                hamming_distance=0,
            ),
            near_row(
                "near_00002",
                "Training/Alpha/c.jpg",
                digest("c"),
                "Alpha",
                "Training",
                "Training/Alpha/d.jpg",
                digest("d"),
                "Alpha",
                "Training",
                hamming_distance=3,
            ),
        ]
        with TemporaryDirectory() as temporary_directory:
            paths = write_base_artifacts(Path(temporary_directory), candidates)
            summary = integrity.build_integrity_review(paths, allow_missing_plan=True)
            counts = summary["summary_counts"]
            candidate_decisions = summary["human_confirmed_findings"]["decision_counts_by_subject_type"]["candidate"]

            self.assertEqual(counts["total_near_candidates"], 2)
            self.assertEqual(counts["cross_class_candidates"], 1)
            self.assertEqual(counts["cross_split_candidates"], 1)
            self.assertEqual(counts["components_requiring_manual_review"], 2)
            self.assertEqual(counts["validated_planned_cross_split_candidates"], None)
            self.assertEqual(counts["potential_train_validation_test_leakage_risks"], None)
            self.assertEqual(summary["split_safety_assessment"]["status"], "unavailable")
            self.assertEqual(summary["automatic_candidates"]["integrity_priority_distribution"], {"P1": 1, "P2": 0, "P3": 1})
            self.assertEqual(
                candidate_decisions["pending"] + candidate_decisions["reviewed"],
                counts["total_near_candidates"],
            )
            self.assertIn("existing_pair_p1_p5_mapping", summary["priority_mapping"])
            self.assertIn("existing_component_p1_p4_mapping", summary["priority_mapping"])

    def test_reuses_matching_existing_component_report(self) -> None:
        """A matching component report is consumed as evidence instead of recomputed."""
        candidate = near_row(
            "near_00001",
            "Training/Alpha/a.jpg",
            digest("a"),
            "Alpha",
            "Training",
            "Training/Alpha/b.jpg",
            digest("b"),
            "Alpha",
            "Training",
            hamming_distance=2,
        )
        with TemporaryDirectory() as temporary_directory:
            paths = write_base_artifacts(Path(temporary_directory), [candidate])
            write_reusable_component_report(paths, [candidate])

            summary = integrity.build_integrity_review(paths, allow_missing_plan=True)

            self.assertEqual(
                summary["provenance"]["component_analysis_source"],
                "reused_component_report_verified_against_current_in_memory_graph",
            )
            self.assertEqual(
                summary["provenance"]["near_duplicate_component_report"],
                str(paths["component_report"]),
            )
            self.assertIn(
                "near_duplicate_component_report",
                summary["provenance"]["input_artifact_metadata"],
            )

    def test_rejects_existing_component_report_with_mismatched_graph_evidence(self) -> None:
        """A same-ID but structurally altered report cannot override current graph evidence."""
        candidate = near_row(
            "near_00001",
            "Training/Alpha/a.jpg",
            digest("a"),
            "Alpha",
            "Training",
            "Training/Alpha/b.jpg",
            digest("b"),
            "Alpha",
            "Training",
            hamming_distance=2,
        )
        with TemporaryDirectory() as temporary_directory:
            paths = write_base_artifacts(Path(temporary_directory), [candidate])
            write_reusable_component_report(paths, [candidate])
            payload = json.loads(paths["component_report"].read_text(encoding="utf-8"))
            payload["components"][0]["has_cross_class_near_edge"] = True
            paths["component_report"].write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )

            with self.assertRaises(integrity.DataIntegrityReviewError):
                integrity.build_integrity_review(paths, allow_missing_plan=True)

    def test_reusable_component_report_requires_current_plan_provenance(self) -> None:
        """A plan-enriched component report must bind its manifest/report hashes."""
        candidate = near_row(
            "near_00001",
            "Training/Alpha/a.jpg",
            digest("a"),
            "Alpha",
            "Training",
            "Training/Alpha/b.jpg",
            digest("b"),
            "Alpha",
            "Training",
            hamming_distance=2,
        )
        with TemporaryDirectory() as temporary_directory:
            paths = write_base_artifacts(Path(temporary_directory), [candidate])
            write_validated_plan(
                paths,
                [candidate],
                {"Training/Alpha/a.jpg": "Train", "Training/Alpha/b.jpg": "Test"},
            )
            paths["component_report"].write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "plan_enrichment_status": "validated",
                        "input_artifact_metadata": {
                            "quality_report": near_review.artifact_metadata(paths["quality"]),
                            "exact_duplicates_csv": near_review.artifact_metadata(paths["exact"]),
                            "near_duplicates_csv": near_review.artifact_metadata(paths["near"]),
                            "leakage_report": near_review.artifact_metadata(paths["leakage"]),
                        },
                        "validation": {"status": "passed"},
                        "graph_analysis": {
                            "raw_near_candidate_count": 1,
                            "component_count": 0,
                        },
                        "components": [],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaises(integrity.DataIntegrityReviewError):
                integrity.build_integrity_review(paths, allow_missing_plan=False)

    def test_likely_related_remains_unresolved_not_confirmed(self) -> None:
        """A nonfinal human relation does not become a confirmed identity outcome."""
        candidate = near_row(
            "near_00001",
            "Training/Alpha/a.jpg",
            digest("a"),
            "Alpha",
            "Training",
            "Training/Alpha/b.jpg",
            digest("b"),
            "Alpha",
            "Training",
            hamming_distance=2,
        )
        with TemporaryDirectory() as temporary_directory:
            paths = write_base_artifacts(Path(temporary_directory), [candidate])
            integrity.append_decision(
                paths["decision_ledger"],
                subject_type="candidate",
                subject_id="near_00001",
                decision="likely_related",
                reviewed_at_utc="2027-01-04T00:00:00Z",
                event_id="event_likely_related",
                known_subjects={"candidate": {"near_00001"}, "component": set(), "exact_group": set()},
            )

            summary = integrity.build_integrity_review(paths, allow_missing_plan=True)

            self.assertEqual(summary["summary_counts"]["likely_related"], 1)
            self.assertEqual(summary["human_confirmed_findings"]["confirmed_same_image_variants"], [])
            self.assertEqual(summary["human_confirmed_findings"]["confirmed_distinct_images"], [])
            self.assertNotIn("human_assessed_likely_related", summary["human_confirmed_findings"])
            self.assertEqual(
                summary["unresolved_cases"]["human_assessed_likely_related_requires_follow_up"][0]["subject_id"],
                "near_00001",
            )

    def test_indirect_source_provenance_relation_elevates_candidate_to_p2(self) -> None:
        """A candidate in an indirect source-cross-split component is P2, not P3."""
        candidate = {
            "cross_class": False,
            "source_provenance_cross_split": False,
            "planned_cross_split": False,
            "hamming_distance": 2,
        }
        component = {
            "canonical_group_count": 2,
            "cross_class_without_direct_near_edge": False,
            "cross_split_without_direct_near_edge": False,
            "source_provenance_cross_split": True,
        }
        priority, reasons = integrity.derive_integrity_candidate_priority(candidate, component)

        self.assertEqual(priority, "P2")
        self.assertIn("component_level_original_provenance_split_relation", reasons)

    def test_component_decision_never_becomes_a_transitive_same_image_claim(self) -> None:
        """A component decision stays an investigation record, not a member-wide identity."""
        component_record = {
            "component_id": "component_example",
            "integrity_priority": "P1",
            "decision_state": "same_image_variant",
            "canonical_group_count": 2,
            "node_count": 2,
            "cross_class": False,
            "has_cross_class_near_edge": False,
            "cross_class_without_direct_near_edge": False,
            "cross_split": True,
            "has_cross_split_near_edge": True,
            "cross_split_without_direct_near_edge": False,
            "source_provenance_cross_split": False,
            "minimum_hamming_distance": 0,
            "member_image_paths": ["Training/Alpha/a.jpg", "Training/Alpha/b.jpg"],
        }
        assessment = integrity.build_split_safety_assessment(
            [],
            [component_record],
            {"groups_by_id": {}},
            {},
            plan_enrichment_status="validated",
            plan_by_path={},
        )

        self.assertEqual(
            assessment["confirmed_same_image_relationships_spanning_planned_splits"]["candidate_relationships"],
            [],
        )
        self.assertEqual(
            assessment["component_reviews_spanning_planned_splits"]["same_image_variant_decision_records"][0]["component_id"],
            "component_example",
        )
        self.assertEqual(
            assessment["potential_train_validation_test_leakage_risks"]["component_investigations"][0]["component_id"],
            "component_example",
        )

    def test_validated_plan_split_safety_reports_confirmed_relation_without_mutating_plan(self) -> None:
        """A confirmed candidate across proposed splits is a review finding, not a split edit."""
        candidate = near_row(
            "near_00001",
            "Training/Alpha/a.jpg",
            digest("a"),
            "Alpha",
            "Training",
            "Training/Alpha/b.jpg",
            digest("b"),
            "Alpha",
            "Training",
            hamming_distance=1,
        )
        with TemporaryDirectory() as temporary_directory:
            paths = write_base_artifacts(Path(temporary_directory), [candidate])
            write_validated_plan(
                paths,
                [candidate],
                {"Training/Alpha/a.jpg": "Train", "Training/Alpha/b.jpg": "Test"},
            )
            split_before = paths["split_manifest"].read_bytes()
            integrity.append_decision(
                paths["decision_ledger"],
                subject_type="candidate",
                subject_id="near_00001",
                decision="same_image_variant",
                reviewed_at_utc="2027-01-03T00:00:00Z",
                event_id="event_planned_split",
                known_subjects={"candidate": {"near_00001"}, "component": set(), "exact_group": set()},
            )

            summary = integrity.build_integrity_review(paths, allow_missing_plan=False)
            safety = summary["split_safety_assessment"]

            self.assertEqual(paths["split_manifest"].read_bytes(), split_before)
            self.assertEqual(summary["provenance"]["plan_enrichment_status"], "validated")
            self.assertEqual(summary["summary_counts"]["validated_planned_cross_split_candidates"], 1)
            self.assertEqual(summary["summary_counts"]["potential_train_validation_test_leakage_risks"], 1)
            self.assertEqual(safety["status"], "validated_assessment_available")
            self.assertEqual(
                len(safety["confirmed_same_image_relationships_spanning_planned_splits"]["candidate_relationships"]),
                1,
            )
            self.assertEqual(
                safety["potential_train_validation_test_leakage_risks"]["candidate_count"], 1
            )

    def test_source_image_and_split_manifest_remain_immutable(self) -> None:
        """The pure review reads plan evidence without opening/writing the MRI source image."""
        candidate = near_row(
            "near_00001",
            "Training/Alpha/a.jpg",
            digest("a"),
            "Alpha",
            "Training",
            "Training/Alpha/b.jpg",
            digest("b"),
            "Alpha",
            "Training",
        )
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            paths = write_base_artifacts(directory, [candidate])
            write_validated_plan(
                paths,
                [candidate],
                {"Training/Alpha/a.jpg": "Train", "Training/Alpha/b.jpg": "Validation"},
            )
            source_image = directory / "data" / "raw" / "classification" / candidate["path_a"]
            source_image.parent.mkdir(parents=True)
            Image.new("L", (32, 32), color=127).save(source_image, format="JPEG")
            image_before = source_image.read_bytes()
            source_manifest_before = paths["source_manifest"].read_bytes()
            manifest_before = paths["split_manifest"].read_bytes()
            plan_report_before = paths["plan_report"].read_bytes()

            summary = integrity.build_integrity_review(paths, allow_missing_plan=False)

            self.assertEqual(source_image.read_bytes(), image_before)
            self.assertEqual(paths["source_manifest"].read_bytes(), source_manifest_before)
            self.assertEqual(paths["split_manifest"].read_bytes(), manifest_before)
            self.assertEqual(paths["plan_report"].read_bytes(), plan_report_before)
            self.assertFalse(summary["safety"]["mri_images_written"])
            self.assertFalse(summary["safety"]["source_or_split_manifests_modified"])
            self.assertFalse(summary["safety"]["labels_modified"])
            self.assertFalse(summary["safety"]["exact_groups_merged_or_split"])
            self.assertFalse(summary["safety"]["proposed_splits_changed"])

    def test_legacy_queue_rejects_unknown_id_or_invalid_nonblank_decision(self) -> None:
        """Legacy decisions are validated rather than treated as an untrusted override."""
        candidate = near_row(
            "near_00001",
            "Training/Alpha/a.jpg",
            digest("a"),
            "Alpha",
            "Training",
            "Training/Alpha/b.jpg",
            digest("b"),
            "Alpha",
            "Training",
        )
        with TemporaryDirectory() as temporary_directory:
            paths = write_base_artifacts(Path(temporary_directory), [candidate])
            write_legacy_queue(paths["legacy_queue"], "unknown_pair", "same_image_variant")
            with self.assertRaises(integrity.DataIntegrityReviewError):
                integrity.build_integrity_review(paths, allow_missing_plan=True)

            write_legacy_queue(paths["legacy_queue"], "near_00001", "automatic_duplicate")
            with self.assertRaises(integrity.DataIntegrityReviewError):
                integrity.build_integrity_review(paths, allow_missing_plan=True)


if __name__ == "__main__":
    unittest.main()
