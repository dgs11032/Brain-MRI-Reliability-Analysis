"""Offline tests for the Strategy B final-review dashboard and ledger draft workflow."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

from PIL import Image


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import dashboard_asset_embedding as asset_embedding
import data_integrity_review as integrity
import generate_leakage_safe_split_v2 as split_v2
import plan_group_stratified_split as planner
import strategy_b_final_review as review


class StrategyBFinalReviewTests(unittest.TestCase):
    @staticmethod
    def risk_row(
        candidate_id: str,
        *,
        priority: str = "P1",
        cross_split: bool = True,
        cross_class: bool = False,
        decision_state: str = "pending",
    ) -> dict[str, object]:
        split_a = "Train"
        split_b = "Test" if cross_split else "Train"
        return {
            "candidate_id": candidate_id,
            "decision_state": decision_state,
            "integrity_priority": priority,
            "risk_weight": {"P1": 1000, "P2": 100, "P3": 10}[priority],
            "image_a_path": f"Training/Alpha/{candidate_id}_a.jpg",
            "class_a": "Alpha",
            "exact_group_id_a": f"group_{candidate_id}_a",
            "assignment_unit_id_a": f"unit_{candidate_id}_a",
            "proposed_split_a": split_a,
            "image_b_path": f"Testing/{'Beta' if cross_class else 'Alpha'}/{candidate_id}_b.jpg",
            "class_b": "Beta" if cross_class else "Alpha",
            "exact_group_id_b": f"group_{candidate_id}_b",
            "assignment_unit_id_b": f"unit_{candidate_id}_b",
            "proposed_split_b": split_b,
            "hamming_distance": 1,
            "similarity": 63 / 64,
            "cross_class": cross_class,
            "source_provenance_cross_split": True,
            "direct_relationship_placement": "cross_candidate_split" if cross_split else "within_candidate_split",
            "is_cross_split_risk": cross_split,
            "decision_sources": "[]",
            "evidence_references": "[]",
        }

    @staticmethod
    def conflict_from_risk(row: dict[str, object]) -> dict[str, object]:
        return {
            key: row[key]
            for key in (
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
                "decision_sources",
                "evidence_references",
            )
        } | {"cross_class": True, "review_status": "preserved_for_human_label_review"}

    def minimal_bundle_for_html(self) -> dict[str, object]:
        return {
            "comparison": {
                "schema_version": "2.0",
                "candidate_version": "leakage-safe-split-v2",
                "strategy_selection": {"selected": None, "activation_performed": False},
            },
            "comparison_rows": [],
            "evaluation": {
                "unresolved_near_duplicate_risk": {
                    "cross_split_candidate_relationship_count": 1,
                    "weighted_cross_split_risk": 1000,
                    "by_integrity_priority": {},
                },
                "cross_class_conflicts": {
                    "unresolved_direct_cross_class_candidate_count": 1,
                    "unresolved_direct_cross_class_candidates_spanning_splits": 1,
                },
            },
            "evaluation_report": {
                "risk_aware_optimization": {
                    "accepted_operation_count": 2,
                    "completed_passes": 1,
                }
            },
        }

    def write_synthetic_strategy_b_bundle(self, root: Path) -> tuple[Path, Path]:
        """Write the exact v2 sidecar shape needed for a dashboard integration test."""
        bundle_root = root / "reports" / "split_v2"
        strategy_dir = bundle_root / "strategy_b"
        strategy_dir.mkdir(parents=True)
        candidate_id = "near_runtime"
        split_rows = []
        source_rows = []
        data_root = root / "data" / "raw" / "classification"
        group_specs = [
            ("group_a", "Training/Alpha/a.jpg", "Alpha", "Train", 80),
            ("group_b", "Testing/Beta/b.jpg", "Beta", "Test", 160),
        ]
        groups = []
        for group_id, path, class_name, split_name, color in group_specs:
            image_path = data_root / path
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (64, 48), color=color).save(image_path, format="JPEG")
            with Image.open(image_path) as opened:
                opened.load()
                digest = planner.decoded_pixel_sha256(opened)
            groups.append((group_id, path, class_name, digest, split_name))
        for group_id, path, class_name, digest, split_name in groups:
            split_row = {field: "" for field in split_v2.SPLIT_MANIFEST_FIELDS}
            split_row.update(
                {
                    "candidate_version": split_v2.CANDIDATE_VERSION,
                    "candidate_status": split_v2.CANDIDATE_STATUS,
                    "strategy_id": split_v2.STRATEGY_B,
                    "canonical_source_path": path,
                    "class_name": class_name,
                    "pixel_sha256": digest,
                    "exact_group_id": group_id,
                    "exact_group_size": "1",
                    "is_exact_duplicate_group": "False",
                    "assignment_unit_id": f"unit_{group_id}",
                    "hard_constraint_basis": "exact_group_only",
                    "direct_confirmed_same_image_candidate_ids": "[]",
                    "proposed_split": split_name,
                    "include_in_candidate_manifest": "True",
                    "exclusion_or_quarantine_reason": "",
                    "split_seed": "101",
                }
            )
            split_rows.append(split_row)
            source_row = {field: "" for field in split_v2.SOURCE_MANIFEST_FIELDS}
            source_row.update(
                {
                    "candidate_version": split_v2.CANDIDATE_VERSION,
                    "candidate_status": split_v2.CANDIDATE_STATUS,
                    "strategy_id": split_v2.STRATEGY_B,
                    "source_path": path,
                    "class_name": class_name,
                    "source_split_provenance": path.split("/", 1)[0],
                    "pixel_sha256": digest,
                    "exact_group_id": group_id,
                    "exact_group_size": "1",
                    "is_exact_duplicate_group": "False",
                    "canonical_source_path": path,
                    "is_canonical": "True",
                    "assignment_unit_id": f"unit_{group_id}",
                    "hard_constraint_basis": "exact_group_only",
                    "direct_confirmed_same_image_candidate_ids": "[]",
                    "proposed_split": split_name,
                    "include_in_candidate_manifest": "True",
                    "exclusion_or_quarantine_reason": "",
                    "manual_review_status": "unresolved_near_duplicate_risk_monitored",
                    "unresolved_direct_candidate_incident_count": "1",
                }
            )
            source_rows.append(source_row)
        risk_row = {field: "" for field in split_v2.RISK_FIELDS}
        risk_row.update(
            {
                "candidate_version": split_v2.CANDIDATE_VERSION,
                "strategy_id": split_v2.STRATEGY_B,
                "candidate_id": candidate_id,
                "decision_state": "pending",
                "integrity_priority": "P1",
                "risk_weight": "1000",
                "image_a_path": groups[0][1],
                "class_a": "Alpha",
                "exact_group_id_a": "group_a",
                "assignment_unit_id_a": "unit_group_a",
                "proposed_split_a": "Train",
                "image_b_path": groups[1][1],
                "class_b": "Beta",
                "exact_group_id_b": "group_b",
                "assignment_unit_id_b": "unit_group_b",
                "proposed_split_b": "Test",
                "hamming_distance": "1",
                "similarity": str(63 / 64),
                "cross_class": "True",
                "source_provenance_cross_split": "True",
                "direct_relationship_placement": "cross_candidate_split",
                "is_cross_split_risk": "True",
                "automatic_action": "none",
                "identity_interpretation": "unresolved_direct_phash_candidate_only",
                "decision_sources": "[]",
                "evidence_references": "[]",
            }
        )
        conflict_row = {field: "" for field in split_v2.CROSS_CLASS_FIELDS}
        conflict_row.update(
            {
                key: risk_row[key]
                for key in (
                    "candidate_version", "strategy_id", "candidate_id", "decision_state",
                    "integrity_priority", "image_a_path", "class_a", "exact_group_id_a",
                    "assignment_unit_id_a", "proposed_split_a", "image_b_path", "class_b",
                    "exact_group_id_b", "assignment_unit_id_b", "proposed_split_b",
                    "hamming_distance", "similarity", "direct_relationship_placement",
                    "decision_sources", "evidence_references",
                )
            }
        )
        conflict_row.update({"automatic_label_action": "none", "review_status": "preserved_for_human_label_review"})
        optimization_row = {
            "pass_index": "1",
            "trigger_candidate_id": candidate_id,
            "operation_kind": "swap",
            "operation_key": "swap:test",
            "changed_assignment_units": "[]",
            "weighted_cross_split_risk_before": "2000",
            "weighted_cross_split_risk_after": "1000",
            "weighted_cross_split_risk_delta": "-1000",
            "affected_direct_candidate_ids": json.dumps([candidate_id]),
        }
        def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        write_csv(strategy_dir / "classification_split_manifest_v2.csv", split_v2.SPLIT_MANIFEST_FIELDS, split_rows)
        write_csv(strategy_dir / "classification_source_manifest_v2.csv", split_v2.SOURCE_MANIFEST_FIELDS, source_rows)
        write_csv(strategy_dir / "unresolved_near_duplicate_risk.csv", split_v2.RISK_FIELDS, [risk_row])
        write_csv(strategy_dir / "confirmed_same_image_constraints.csv", split_v2.CONFIRMED_FIELDS, [])
        write_csv(strategy_dir / "cross_class_conflicts.csv", split_v2.CROSS_CLASS_FIELDS, [conflict_row])
        write_csv(strategy_dir / "risk_optimization_log.csv", split_v2.OPTIMIZATION_FIELDS, [optimization_row])
        assignments = {"group_a": "Train", "group_b": "Test"}
        evaluation = {
            "assignment_fingerprint": split_v2.assignment_fingerprint(assignments),
            "included_canonical_model_image_count": 2,
            "canonical_group_count": 2,
            "raw_source_path_count": 2,
            "split_counts": {
                "Train": {"canonical_model_images": 1, "canonical_model_image_proportion": 0.5, "raw_source_paths_associated": 1},
                "Validation": {"canonical_model_images": 0, "canonical_model_image_proportion": 0.0, "raw_source_paths_associated": 0},
                "Test": {"canonical_model_images": 1, "canonical_model_image_proportion": 0.5, "raw_source_paths_associated": 1},
                "Quarantine": {"canonical_model_images": 0, "canonical_model_image_proportion": 0.0, "raw_source_paths_associated": 0, "quarantined_canonical_groups": 0},
            },
            "class_distribution": [
                {
                    "class_name": "Alpha",
                    "canonical_model_images_by_split": {"Train": 1, "Validation": 0, "Test": 0},
                    "raw_source_paths_by_bucket": {"Train": 1, "Validation": 0, "Test": 0, "Quarantine": 0},
                    "included_canonical_model_images": 1,
                },
                {
                    "class_name": "Beta",
                    "canonical_model_images_by_split": {"Train": 0, "Validation": 0, "Test": 1},
                    "raw_source_paths_by_bucket": {"Train": 0, "Validation": 0, "Test": 1, "Quarantine": 0},
                    "included_canonical_model_images": 1,
                },
            ],
            "exact_duplicate_leakage": {"exact_duplicate_groups_spanning_assignment_buckets": 0},
            "confirmed_same_image_leakage": {"direct_human_confirmed_same_image_relationships_spanning_assignment_buckets": 0},
            "unresolved_near_duplicate_risk": {
                "cross_split_candidate_relationship_count": 1,
                "weighted_cross_split_risk": 1000,
                "by_integrity_priority": {
                    "P1": {"cross_split_relationship_count": 1, "weighted_cross_split_risk": 1000},
                    "P2": {"cross_split_relationship_count": 0, "weighted_cross_split_risk": 0},
                    "P3": {"cross_split_relationship_count": 0, "weighted_cross_split_risk": 0},
                },
            },
            "cross_class_conflicts": {
                "automatic_direct_cross_class_candidate_count": 1,
                "unresolved_direct_cross_class_candidate_count": 1,
                "unresolved_direct_cross_class_candidates_spanning_splits": 1,
            },
            "excluded_or_quarantined": {
                "quarantined_canonical_groups": 0,
                "quarantined_raw_source_paths": 0,
                "noncanonical_exact_duplicate_paths_excluded_from_candidate_manifest": 0,
            },
        }
        evaluation_report = {
            "schema_version": "2.0",
            "candidate_version": split_v2.CANDIDATE_VERSION,
            "candidate_status": split_v2.CANDIDATE_STATUS,
            "strategy_id": split_v2.STRATEGY_B,
            "evaluation": evaluation,
            "risk_aware_optimization": {
                "accepted_operation_count": 1,
                "completed_passes": 1,
                "final_weighted_cross_split_risk": 1000,
            },
        }
        validation = {
            "schema_version": "2.0",
            "candidate_version": split_v2.CANDIDATE_VERSION,
            "candidate_status": split_v2.CANDIDATE_STATUS,
            "strategy_id": split_v2.STRATEGY_B,
            "validation_status": "passed_candidate_constraints",
            "checks": {"exact_duplicate_group_isolation": True},
            "limitations": [],
        }
        (strategy_dir / "evaluation_report.json").write_text(json.dumps(evaluation_report), encoding="utf-8")
        (strategy_dir / "validation_report.json").write_text(json.dumps(validation), encoding="utf-8")
        comparison = {
            "schema_version": "2.0",
            "candidate_version": split_v2.CANDIDATE_VERSION,
            "candidate_status": split_v2.CANDIDATE_STATUS,
            "strategy_selection": {"selected": None, "activation_performed": False},
            "reference_existing_validated_split": evaluation,
            "strategy_a": evaluation,
            "strategy_b": evaluation,
        }
        (bundle_root / "comparison.json").write_text(json.dumps(comparison), encoding="utf-8")
        expected_comparison_rows = split_v2.comparison_rows(evaluation, evaluation, evaluation)
        write_csv(
            bundle_root / "comparison.csv",
            ["metric", split_v2.REFERENCE_LABEL, split_v2.STRATEGY_A, split_v2.STRATEGY_B],
            expected_comparison_rows,
        )
        generation = {
            "schema_version": "2.0",
            "candidate_version": split_v2.CANDIDATE_VERSION,
            "candidate_status": split_v2.CANDIDATE_STATUS,
            "activation": {"strategy_selected": False, "split_activated": False},
            "strategy_b": {"evaluation": evaluation, "validation": validation},
        }
        (bundle_root / "candidate_generation_report.json").write_text(
            json.dumps(generation), encoding="utf-8"
        )
        near_path = root / "reports" / "near_duplicates.csv"
        near_fields = sorted(planner.REQUIRED_NEAR_COLUMNS)
        near_row = {field: "" for field in near_fields}
        near_row.update(
            {
                "candidate_id": candidate_id,
                "path_a": groups[0][1],
                "split_a": "Training",
                "class_a": "Alpha",
                "pixel_sha256_a": groups[0][3],
                "path_b": groups[1][1],
                "split_b": "Testing",
                "class_b": "Beta",
                "pixel_sha256_b": groups[1][3],
                "hamming_distance": "1",
                "similarity": str(63 / 64),
                "cross_class": "True",
                "train_test_candidate": "True",
                "review_status": "candidate_requires_human_review",
            }
        )
        write_csv(near_path, near_fields, [near_row])
        return strategy_dir, data_root

    @staticmethod
    def near_catalog_path(strategy_dir: Path) -> Path:
        """Locate the fixture's immutable base Near Duplicate CSV beside split_v2/."""
        return strategy_dir.parents[1] / "near_duplicates.csv"

    def test_runtime_bundle_creates_a_self_contained_dashboard_without_mutating_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            strategy_dir, data_root = self.write_synthetic_strategy_b_bundle(root)
            source_before = (strategy_dir / "unresolved_near_duplicate_risk.csv").read_bytes()
            output = root / "reports" / "split_v2" / "final_review_v1"
            options = asset_embedding.EmbeddingOptions(max_total_bytes=1_000_000)
            payload = review.build_dashboard_payload(
                strategy_dir,
                output,
                data_root,
                root / "absent_ledger.csv",
                options,
                self.near_catalog_path(strategy_dir),
            )
            review.write_dashboard_output(
                output,
                payload,
                strategy_dir,
                data_root,
                root / "absent_ledger.csv",
                options,
                self.near_catalog_path(strategy_dir),
                page_size=10,
            )

            self.assertEqual((strategy_dir / "unresolved_near_duplicate_risk.csv").read_bytes(), source_before)
            html_text = (output / review.DASHBOARD_FILENAME).read_text(encoding="utf-8")
            self.assertIn("data:image/jpeg;base64,", html_text)
            self.assertIn("data:image/png;base64,", html_text)
            self.assertTrue((output / "figures" / "optimization_convergence.png").is_file())


    def test_dashboard_rejects_incomplete_or_incoherent_strategy_b_bundle(self) -> None:
        """A dashboard cannot combine partial or conflicting candidate sidecars."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            strategy_dir, _ = self.write_synthetic_strategy_b_bundle(root)
            (strategy_dir.parent / ".incomplete_candidate_bundle").write_text("incomplete\n", encoding="utf-8")
            with self.assertRaises(review.FinalReviewError):
                review.load_strategy_b_bundle(strategy_dir, near_duplicates_path=self.near_catalog_path(strategy_dir))
            (strategy_dir.parent / ".incomplete_candidate_bundle").unlink()
            comparison_path = strategy_dir.parent / "comparison.json"
            payload = json.loads(comparison_path.read_text(encoding="utf-8"))
            payload["strategy_b"]["unresolved_near_duplicate_risk"]["weighted_cross_split_risk"] = 999
            comparison_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(review.FinalReviewError):
                review.load_strategy_b_bundle(strategy_dir, near_duplicates_path=self.near_catalog_path(strategy_dir))

    def test_dashboard_rejects_source_pixels_that_no_longer_match_strategy_b_manifest(self) -> None:
        """A review dashboard refuses to display a replacement MRI with stale candidate metadata."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            strategy_dir, data_root = self.write_synthetic_strategy_b_bundle(root)
            Image.new("L", (64, 48), color=5).save(
                data_root / "Testing/Beta/b.jpg", format="JPEG"
            )
            with self.assertRaises(review.FinalReviewError):
                review.build_dashboard_payload(
                    strategy_dir,
                    root / "reports" / "split_v2" / "final_review_v1",
                    data_root,
                    root / "absent_ledger.csv",
                    asset_embedding.EmbeddingOptions(max_total_bytes=1_000_000),
                    self.near_catalog_path(strategy_dir),
                )

    def test_residual_and_cross_class_subjects_are_deduplicated_by_candidate_id(self) -> None:
        """Residual and cross-class sidecars form one review subject per candidate ID."""
        residual = self.risk_row("near_001", cross_split=True, cross_class=True)
        non_residual = self.risk_row("near_002", cross_split=False)
        cross_only_risk = self.risk_row("near_003", priority="P2", cross_split=False, cross_class=True)
        bundle = {
            "risk_rows": [residual, non_residual],
            "cross_class_rows": [self.conflict_from_risk(residual), self.conflict_from_risk(cross_only_risk)],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            subjects = review.build_review_subjects(bundle, Path(temporary_directory) / "absent_ledger.csv")

        self.assertEqual([subject["candidate_id"] for subject in subjects], ["near_001", "near_003"])
        first = subjects[0]
        self.assertTrue(first["is_residual_cross_split"])
        self.assertTrue(first["is_cross_class_review"])
        self.assertEqual(first["subject_sources"], ["unresolved_near_duplicate_risk", "cross_class_conflicts"])
        self.assertTrue(subjects[1]["is_cross_class_review"])
        self.assertFalse(subjects[1]["is_residual_cross_split"])

    def test_cross_class_review_rows_are_retained_without_relabeling(self) -> None:
        conflict = self.conflict_from_risk(
            self.risk_row("near_cross", priority="P1", cross_split=False, cross_class=True)
        )
        bundle = {"risk_rows": [], "cross_class_rows": [conflict]}
        with tempfile.TemporaryDirectory() as temporary_directory:
            subjects = review.build_review_subjects(bundle, Path(temporary_directory) / "absent.csv")

        self.assertEqual(len(subjects), 1)
        self.assertEqual(subjects[0]["class_a"], "Alpha")
        self.assertEqual(subjects[0]["class_b"], "Beta")
        self.assertEqual(subjects[0]["review_decision_state"], "pending")

    def test_risk_normalizer_rejects_mismatched_priority_weight(self) -> None:
        row = self.risk_row("near_bad")
        csv_row = {
            "candidate_version": "leakage-safe-split-v2",
            "strategy_id": "strategy_b_direct_pair_risk_aware",
            "candidate_id": row["candidate_id"],
            "decision_state": row["decision_state"],
            "integrity_priority": "P1",
            "risk_weight": "10",
            "image_a_path": row["image_a_path"],
            "class_a": row["class_a"],
            "exact_group_id_a": row["exact_group_id_a"],
            "assignment_unit_id_a": row["assignment_unit_id_a"],
            "proposed_split_a": row["proposed_split_a"],
            "image_b_path": row["image_b_path"],
            "class_b": row["class_b"],
            "exact_group_id_b": row["exact_group_id_b"],
            "assignment_unit_id_b": row["assignment_unit_id_b"],
            "proposed_split_b": row["proposed_split_b"],
            "hamming_distance": "1",
            "similarity": str(63 / 64),
            "cross_class": "False",
            "source_provenance_cross_split": "True",
            "direct_relationship_placement": "cross_candidate_split",
            "is_cross_split_risk": "True",
            "automatic_action": "none",
            "identity_interpretation": "unresolved_direct_phash_candidate_only",
            "decision_sources": "[]",
            "evidence_references": "[]",
        }
        split_by_group = {
            csv_row["exact_group_id_a"]: {"proposed_split": "Train"},
            csv_row["exact_group_id_b"]: {"proposed_split": "Test"},
        }

        with self.assertRaises(review.FinalReviewError):
            review.normalize_risk_rows([csv_row], split_by_group, {})

    def test_embeds_data_uris_and_renders_no_raw_image_src(self) -> None:
        subject = self.risk_row("near_embed")
        subject["is_residual_cross_split"] = True
        subject["is_cross_class_review"] = False
        subject["subject_sources"] = ["unresolved_near_duplicate_risk"]
        subject["review_decision_state"] = "pending"
        subject["review_events"] = []
        subject["image_a_url"] = "../../../data/raw/classification/Training/Alpha/near_embed_a.jpg"
        subject["image_b_url"] = "../../../data/raw/classification/Testing/Alpha/near_embed_b.jpg"
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_root = root / "data"
            figures_root = root / "figures"
            for path in (subject["image_a_path"], subject["image_b_path"]):
                image_path = data_root / str(path)
                image_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("L", (64, 48), color=100).save(image_path, format="JPEG")
            figures_root.mkdir()
            for reference in review.FIGURE_REFERENCES:
                Image.new("RGB", (50, 30), color="navy").save(
                    figures_root / reference.split("/", 1)[1], format="PNG"
                )
            assets = review.prepare_dashboard_assets(
                [subject], data_root, figures_root, asset_embedding.EmbeddingOptions(max_total_bytes=1_000_000)
            )
            metrics = review.dashboard_metrics(self.minimal_bundle_for_html(), [subject])
            page = review.render_dashboard_html(
                [subject], self.minimal_bundle_for_html(), metrics, assets, page_size=10
            )

        self.assertEqual(assets["images"][subject["image_a_path"]]["status"], "embedded")
        self.assertTrue(assets["images"][subject["image_a_path"]]["data_uri"].startswith("data:image/jpeg;base64,"))
        self.assertIn("data:image/jpeg;base64,", page)
        self.assertIn("zoomDialog", page)
        self.assertNotIn("innerHTML", page)

    def test_html_only_refresh_changes_only_html_and_preserves_embedded_assets(self) -> None:
        """Refresh rebuilds authoritative subjects but writes only the existing HTML page."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            strategy_dir, data_root = self.write_synthetic_strategy_b_bundle(root)
            output = root / "reports" / "split_v2" / "final_review_v1"
            options = asset_embedding.EmbeddingOptions(max_total_bytes=1_000_000)
            payload = review.build_dashboard_payload(
                strategy_dir,
                output,
                data_root,
                root / "absent_ledger.csv",
                options,
                self.near_catalog_path(strategy_dir),
            )
            review.write_dashboard_output(
                output, payload, strategy_dir, data_root, root / "absent_ledger.csv", options,
                self.near_catalog_path(strategy_dir), page_size=10
            )
            html_path = output / review.DASHBOARD_FILENAME
            sidecar = output / "unchanged-evidence.csv"
            sidecar.write_text("immutable\n", encoding="utf-8")
            figure_before = (output / "figures" / "class_distribution.png").read_bytes()
            sidecar_before = sidecar.read_bytes()
            ledger = root / "ledger.csv"
            integrity.append_decision(
                ledger,
                subject_type="candidate",
                subject_id="near_runtime",
                decision="distinct_images",
                reviewer_id="reviewer",
                evidence_references="review:test",
                reviewed_at_utc="2027-01-01T00:00:00Z",
                event_id="event_refresh",
                known_subjects={"candidate": {"near_runtime"}, "component": set(), "exact_group": set()},
            )

            result = review.refresh_dashboard_html(
                html_path, strategy_dir, data_root, ledger, options, self.near_catalog_path(strategy_dir)
            )

            self.assertEqual(sidecar.read_bytes(), sidecar_before)
            self.assertEqual((output / "figures" / "class_distribution.png").read_bytes(), figure_before)
            self.assertIn("data:image/jpeg;base64,", html_path.read_text(encoding="utf-8"))
            self.assertEqual(result["html_path"], str(html_path))
            self.assertEqual(result["source_verification"]["displayed_image_count"], 2)

    def test_html_refresh_rejects_changed_embedded_figure_bytes(self) -> None:
        """An HTML refresh cannot silently replace a previously embedded chart image."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            strategy_dir, data_root = self.write_synthetic_strategy_b_bundle(root)
            output = root / "reports" / "split_v2" / "final_review_v1"
            options = asset_embedding.EmbeddingOptions(max_total_bytes=1_000_000)
            payload = review.build_dashboard_payload(
                strategy_dir,
                output,
                data_root,
                root / "absent_ledger.csv",
                options,
                self.near_catalog_path(strategy_dir),
            )
            review.write_dashboard_output(
                output, payload, strategy_dir, data_root, root / "absent_ledger.csv", options,
                self.near_catalog_path(strategy_dir), page_size=10
            )
            Image.new("RGB", (40, 30), color="red").save(
                output / "figures" / "class_distribution.png", format="PNG"
            )
            with self.assertRaises(review.FinalReviewError):
                review.refresh_dashboard_html(
                    output / review.DASHBOARD_FILENAME,
                    strategy_dir,
                    data_root,
                    root / "absent_ledger.csv",
                    options,
                    self.near_catalog_path(strategy_dir),
                )

    def test_import_validation_and_append_preserve_existing_ledger_events(self) -> None:
        known = {"candidate": {"near_001"}, "component": set(), "exact_group": set()}
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            ledger = root / "ledger.csv"
            integrity.append_decision(
                ledger,
                subject_type="candidate",
                subject_id="near_001",
                decision="uncertain",
                evidence_references="prior:review",
                reviewed_at_utc="2027-01-01T00:00:00Z",
                event_id="prior_event",
                known_subjects=known,
            )
            before = ledger.read_bytes()
            import_csv = root / "draft.csv"
            with import_csv.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=integrity.DECISION_LEDGER_FIELDS)
                writer.writeheader()
                writer.writerow(
                    {
                        "event_id": "import_event",
                        "subject_type": "candidate",
                        "subject_id": "near_001",
                        "decision": "distinct_images",
                        "reviewer_notes": "reviewed side by side",
                        "reviewer_id": "reviewer@example.org",
                        "reviewed_at_utc": "2027-01-02T00:00:00Z",
                        "evidence_references": "review:test",
                        "review_status": "recorded",
                    }
                )
            entries = review.validate_import_file(import_csv, ledger, known)
            self.assertEqual(entries[0]["event_id"], "import_event")
            args = SimpleNamespace(
                import_decisions=import_csv,
                decision_ledger=ledger,
                output_dir=root / "review_output",
                import_audit_dir=root / "audit",
                apply_import=True,
            )
            with patch.object(review, "current_import_catalog", return_value=(known, {"catalog_fingerprint": "c" * 64, "snapshot_inputs": {}})), patch.object(
                review, "resolve_project_path", side_effect=lambda path, **_: Path(path)
            ), patch.object(review, "resolve_reports_artifact_path", side_effect=lambda path, **_: Path(path)), patch.object(
                review.split_v2, "reject_symlink_components", return_value=None
            ), patch.object(review.split_v2, "is_within", return_value=True):
                result = review.import_decisions(args)
            self.assertEqual(result["status"], "appended")
            self.assertTrue(ledger.read_bytes().startswith(before))
            self.assertEqual(
                [entry["event_id"] for entry in integrity.read_decision_ledger(ledger, known_subjects=known)],
                ["prior_event", "import_event"],
            )
            self.assertTrue((root / "audit" / f"import_{review.sha256_file(import_csv)}_intent.json").is_file())
            self.assertTrue((root / "audit" / f"import_{review.sha256_file(import_csv)}_result.json").is_file())

    def test_partial_import_writes_intent_and_recovery_audit(self) -> None:
        """A failed later append leaves durable intent/result evidence for safe recovery."""
        known = {"candidate": {"near_001", "near_002"}, "component": set(), "exact_group": set()}
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            ledger = root / "ledger.csv"
            import_csv = root / "draft.csv"
            with import_csv.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=integrity.DECISION_LEDGER_FIELDS)
                writer.writeheader()
                for candidate_id in ("near_001", "near_002"):
                    writer.writerow(
                        {
                            "event_id": f"event_{candidate_id}",
                            "subject_type": "candidate",
                            "subject_id": candidate_id,
                            "decision": "uncertain",
                            "reviewer_notes": "",
                            "reviewer_id": "reviewer",
                            "reviewed_at_utc": "2027-01-02T00:00:00Z",
                            "evidence_references": "review:test",
                            "review_status": "recorded",
                        }
                    )
            args = SimpleNamespace(
                import_decisions=import_csv,
                decision_ledger=ledger,
                output_dir=root / "review_output",
                import_audit_dir=root / "audit",
                apply_import=True,
            )
            original_append = integrity.append_decision
            calls = {"count": 0}
            def append_then_fail(*args, **kwargs):
                calls["count"] += 1
                if calls["count"] == 1:
                    return original_append(*args, **kwargs)
                raise integrity.DataIntegrityReviewError("synthetic append failure")
            with patch.object(review, "current_import_catalog", return_value=(known, {"catalog_fingerprint": "c" * 64, "snapshot_inputs": {}})), patch.object(
                review, "resolve_project_path", side_effect=lambda path, **_: Path(path)
            ), patch.object(review, "resolve_reports_artifact_path", side_effect=lambda path, **_: Path(path)), patch.object(
                review.split_v2, "reject_symlink_components", return_value=None
            ), patch.object(review.split_v2, "is_within", return_value=True), patch.object(
                review.integrity, "append_decision", side_effect=append_then_fail
            ):
                with self.assertRaises(review.FinalReviewError):
                    review.import_decisions(args)
            digest = review.sha256_file(import_csv)
            result = json.loads((root / "audit" / f"import_{digest}_result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "partial_failure_append_only_rows_preserved")
            self.assertEqual(result["appended_event_ids"], ["event_near_001"])
            self.assertTrue((root / "audit" / f"import_{digest}_intent.json").is_file())

    def test_import_rejects_stale_catalog_before_intent_or_ledger_append(self) -> None:
        """A changed validated catalog aborts import before any durable evidence write."""
        known = {"candidate": {"near_001"}, "component": set(), "exact_group": set()}
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            import_csv = root / "draft.csv"
            with import_csv.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=integrity.DECISION_LEDGER_FIELDS)
                writer.writeheader()
                writer.writerow(
                    {
                        "event_id": "event_stale",
                        "subject_type": "candidate",
                        "subject_id": "near_001",
                        "decision": "uncertain",
                        "reviewer_notes": "",
                        "reviewer_id": "reviewer",
                        "reviewed_at_utc": "2027-01-02T00:00:00Z",
                        "evidence_references": "review:test",
                        "review_status": "recorded",
                    }
                )
            args = SimpleNamespace(
                import_decisions=import_csv,
                decision_ledger=root / "ledger.csv",
                output_dir=root / "review_output",
                import_audit_dir=root / "audit",
                apply_import=True,
            )
            snapshots = [
                (known, {"catalog_fingerprint": "a" * 64, "snapshot_inputs": {}}),
                (known, {"catalog_fingerprint": "b" * 64, "snapshot_inputs": {}}),
            ]
            with patch.object(review, "current_import_catalog", side_effect=snapshots), patch.object(
                review, "resolve_project_path", side_effect=lambda path, **_: Path(path)
            ), patch.object(review, "resolve_reports_artifact_path", side_effect=lambda path, **_: Path(path)), patch.object(
                review.split_v2, "reject_symlink_components", return_value=None
            ), patch.object(review.split_v2, "is_within", return_value=True):
                with self.assertRaises(review.FinalReviewError):
                    review.import_decisions(args)
            self.assertFalse((root / "ledger.csv").exists())
            self.assertFalse((root / "audit").exists())

    def test_import_rejects_invalid_decision_before_ledger_change(self) -> None:
        known = {"candidate": {"near_001"}, "component": set(), "exact_group": set()}
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            ledger = root / "ledger.csv"
            bad = root / "bad.csv"
            with bad.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=integrity.DECISION_LEDGER_FIELDS)
                writer.writeheader()
                writer.writerow(
                    {
                        "event_id": "bad_event",
                        "subject_type": "candidate",
                        "subject_id": "near_001",
                        "decision": "auto_merge",
                        "reviewer_notes": "",
                        "reviewer_id": "reviewer",
                        "reviewed_at_utc": "2027-01-02T00:00:00Z",
                        "evidence_references": "review:test",
                        "review_status": "recorded",
                    }
                )
            with self.assertRaises(review.FinalReviewError):
                review.validate_import_file(bad, ledger, known)
            self.assertFalse(ledger.exists())


if __name__ == "__main__":
    unittest.main()
