"""Offline tests for deterministic group split planning and validation helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import plan_group_stratified_split as planner
import validate_group_split_plan as validator


class GroupSplitPlanningTests(unittest.TestCase):
    def test_known_2870_targets_match_70_15_15_apportionment(self) -> None:
        class_counts = {
            "glioma_tumor": 886,
            "meningioma_tumor": 823,
            "no_tumor": 327,
            "pituitary_tumor": 834,
        }

        global_targets = planner.apportion_global_targets(2870)
        class_targets = planner.apportion_class_targets(class_counts, global_targets)

        self.assertEqual(global_targets, {"Train": 2009, "Validation": 431, "Test": 430})
        self.assertEqual(
            class_targets,
            {
                "glioma_tumor": {"Train": 620, "Validation": 133, "Test": 133},
                "meningioma_tumor": {"Train": 576, "Validation": 124, "Test": 123},
                "no_tumor": {"Train": 229, "Validation": 49, "Test": 49},
                "pituitary_tumor": {"Train": 584, "Validation": 125, "Test": 125},
            },
        )

    def test_exact_parser_contract_derives_counts_from_member_paths(self) -> None:
        rows = [
            self._exact_row("exact_a", "a" * 64, 2, "Training/class_a/a.jpg", "Training", True),
            self._exact_row("exact_a", "a" * 64, 2, "Testing/class_a/a.jpg", "Testing", True),
            self._exact_row("exact_b", "b" * 64, 3, "Training/class_b/b1.jpg", "Training", False),
            self._exact_row("exact_b", "b" * 64, 3, "Training/class_b/b2.jpg", "Training", False),
            self._exact_row("exact_b", "b" * 64, 3, "Training/class_b/b3.jpg", "Training", False),
        ]

        exact_by_hash = planner.parse_exact_groups(rows)
        metrics = planner.exact_duplicate_metrics_from_groups(exact_by_hash)

        self.assertEqual(metrics, {"group_count": 2, "member_image_count": 5, "additional_image_count": 3})
        self.assertNotIn("declared_size", exact_by_hash["a" * 64])
        self.assertEqual(len(exact_by_hash["a" * 64]["member_paths"]), 2)
        self.assertEqual(10 - metrics["additional_image_count"], 7)

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[1] / "reports" / "classification_quality_report.json").is_file(),
        "requires local SageMaker-generated report artifacts",
    )
    def test_actual_exact_evidence_matches_report_totals(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        quality_path = project_root / "reports" / "classification_quality_report.json"
        exact_path = project_root / "reports" / "exact_duplicates.csv"
        leakage_path = project_root / "reports" / "leakage_analysis_report.json"

        quality = planner.quality_info(planner.read_json_object(quality_path, "quality"))
        leakage = planner.read_json_object(leakage_path, "leakage")
        exact_by_hash = planner.parse_exact_groups(
            planner.read_csv_rows(exact_path, planner.REQUIRED_EXACT_COLUMNS, "exact")
        )
        metrics = planner.validate_exact_evidence(quality, leakage, exact_by_hash)

        self.assertEqual(metrics["group_count"], 300)
        self.assertEqual(metrics["member_image_count"], 694)
        self.assertEqual(metrics["additional_image_count"], 394)
        self.assertEqual(quality["total_images"] - metrics["additional_image_count"], 2870)

    def test_group_assignment_is_reproducible_and_group_atomic(self) -> None:
        groups = [
            planner.CanonicalGroup("exact_a", "a" * 64, "class_a", ("Training/a.jpg", "Testing/a.jpg"), "Testing/a.jpg", True),
            planner.CanonicalGroup("singleton_b", "b" * 64, "class_a", ("Training/b.jpg",), "Training/b.jpg", False),
            planner.CanonicalGroup("singleton_c", "c" * 64, "class_a", ("Testing/c.jpg",), "Testing/c.jpg", False),
        ]
        targets = {"class_a": {"Train": 1, "Validation": 1, "Test": 1}}

        first = planner.deterministic_group_assignment(groups, targets, seed=101)
        second = planner.deterministic_group_assignment(groups, targets, seed=101)

        self.assertEqual(first, second)
        self.assertEqual(set(first), {"exact_a", "singleton_b", "singleton_c"})
        self.assertEqual(sorted(first.values()), ["Test", "Train", "Validation"])

    def test_validator_accepts_atomic_complete_manifest(self) -> None:
        source_rows = [
            self._source_row("Training/a.jpg", "exact_a", "a" * 64, 2, True, "Training/a.jpg", True, "Train", ""),
            self._source_row("Testing/a.jpg", "exact_a", "a" * 64, 2, True, "Training/a.jpg", False, "Train", "exact_duplicate_noncanonical"),
            self._source_row("Training/b.jpg", "singleton_b", "b" * 64, 1, False, "Training/b.jpg", True, "Validation", ""),
            self._source_row("Testing/c.jpg", "singleton_c", "c" * 64, 1, False, "Testing/c.jpg", True, "Test", ""),
        ]
        split_rows = [
            self._split_row("exact_a", "a" * 64, 2, True, "Training/a.jpg", "Train"),
            self._split_row("singleton_b", "b" * 64, 1, False, "Training/b.jpg", "Validation"),
            self._split_row("singleton_c", "c" * 64, 1, False, "Testing/c.jpg", "Test"),
        ]
        targets = {"class_a": {"Train": 1, "Validation": 1, "Test": 1}}
        expectations = {
            "raw_image_count": 4,
            "canonical_image_count": 3,
            "noncanonical_exact_duplicate_count": 1,
            "exact_duplicate_group_count": 1,
        }

        result = validator.validate_manifest_rows(
            source_rows,
            split_rows,
            {"Train": 1, "Validation": 1, "Test": 1},
            targets,
            expectations,
        )

        self.assertEqual(result["canonical_group_count"], 3)
        self.assertEqual(result["exact_group_disjointness"], "passed")

    def test_validator_rejects_a_group_assigned_to_two_splits(self) -> None:
        source_rows = [
            self._source_row("Training/a.jpg", "exact_a", "a" * 64, 2, True, "Training/a.jpg", True, "Train", ""),
            self._source_row("Testing/a.jpg", "exact_a", "a" * 64, 2, True, "Training/a.jpg", False, "Test", "exact_duplicate_noncanonical"),
        ]
        with self.assertRaises(validator.ValidationError):
            validator.validate_manifest_rows(
                source_rows,
                [],
                {"Train": 0, "Validation": 0, "Test": 0},
                {},
                {
                    "raw_image_count": 2,
                    "canonical_image_count": 1,
                    "noncanonical_exact_duplicate_count": 1,
                    "exact_duplicate_group_count": 1,
                },
            )

    @staticmethod
    def _exact_row(
        group_id: str,
        pixel_sha256: str,
        group_size: int,
        path: str,
        split: str,
        train_test_leakage: bool,
    ) -> dict[str, str]:
        return {
            "group_id": group_id,
            "pixel_sha256": pixel_sha256,
            "group_size": str(group_size),
            "path": path,
            "split": split,
            "class_name": "class_a" if group_id == "exact_a" else "class_b",
            "width": "32",
            "height": "32",
            "mode": "RGB",
            "file_size_bytes": "100",
            "cross_class": "False",
            "train_test_leakage": str(train_test_leakage),
            "review_status": "requires_human_review",
        }

    @staticmethod
    def _source_row(
        source_path: str,
        group_id: str,
        pixel_sha256: str,
        group_size: int,
        is_exact: bool,
        canonical_path: str,
        is_canonical: bool,
        split: str,
        exclusion_reason: str,
    ) -> dict[str, str]:
        return {
            "source_path": source_path,
            "class_name": "class_a",
            "source_split_provenance": "Training",
            "pixel_sha256": pixel_sha256,
            "group_id": group_id,
            "group_size": str(group_size),
            "is_exact_duplicate_group": str(is_exact),
            "canonical_source_path": canonical_path,
            "is_canonical": str(is_canonical),
            "proposed_split": split,
            "include_in_training_manifest": str(is_canonical),
            "exclusion_reason": exclusion_reason,
            "manual_review_status": "not_required_by_exact_hash",
        }

    @staticmethod
    def _split_row(
        group_id: str,
        pixel_sha256: str,
        group_size: int,
        is_exact: bool,
        canonical_path: str,
        split: str,
    ) -> dict[str, str]:
        return {
            "canonical_source_path": canonical_path,
            "class_name": "class_a",
            "pixel_sha256": pixel_sha256,
            "group_id": group_id,
            "group_size": str(group_size),
            "is_exact_duplicate_group": str(is_exact),
            "proposed_split": split,
            "split_seed": "101",
            "manifest_status": "proposed_requires_validation",
        }


if __name__ == "__main__":
    unittest.main()
