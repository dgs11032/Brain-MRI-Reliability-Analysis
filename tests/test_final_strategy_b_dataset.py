"""Offline tests for conservative Strategy B final candidate and explicit approval gates."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import final_strategy_b_dataset as final_dataset
import generate_leakage_safe_split_v2 as split_v2
import plan_group_stratified_split as planner


class FinalStrategyBDatasetTests(unittest.TestCase):
    @staticmethod
    def group(group_id: str, digest_character: str, class_name: str, *paths: str) -> planner.CanonicalGroup:
        return planner.CanonicalGroup(
            group_id=group_id,
            pixel_sha256=digest_character * 64,
            class_name=class_name,
            member_paths=tuple(sorted(paths)),
            canonical_path=sorted(paths)[0],
            is_exact_duplicate_group=len(paths) > 1,
        )

    @staticmethod
    def source_map(groups: list[planner.CanonicalGroup]) -> dict[str, planner.SourceImage]:
        sources: dict[str, planner.SourceImage] = {}
        for group in groups:
            for path in group.member_paths:
                provenance, class_name, _ = path.split("/", 2)
                sources[path] = planner.SourceImage(path, class_name, provenance, group.pixel_sha256)
        return sources

    @staticmethod
    def candidate(
        candidate_id: str,
        left: planner.CanonicalGroup,
        right: planner.CanonicalGroup,
        *,
        state: str = "pending",
        priority: str = "P1",
    ) -> dict[str, object]:
        return {
            "candidate_id": candidate_id,
            "group_id_a": left.group_id,
            "group_id_b": right.group_id,
            "decision_state": state,
            "integrity_priority": priority,
            "risk_weight": split_v2.RISK_WEIGHTS[priority],
            "cross_class": left.class_name != right.class_name,
        }

    def make_context(self, data_root: Path | None = None) -> dict[str, object]:
        groups = [
            self.group(
                "exact_alpha",
                "a",
                "Alpha",
                "Training/Alpha/a.jpg",
                "Testing/Alpha/a_copy.jpg",
            ),
            self.group("alpha_cross", "b", "Alpha", "Training/Alpha/b.jpg"),
            self.group("beta_cross", "c", "Beta", "Testing/Beta/c.jpg"),
            self.group("alpha_safe", "d", "Alpha", "Training/Alpha/d.jpg"),
            self.group("beta_safe", "e", "Beta", "Testing/Beta/e.jpg"),
        ]
        sources = self.source_map(groups)
        parent_assignments = {
            "exact_alpha": "Train",
            "alpha_cross": "Test",
            "beta_cross": "Validation",
            "alpha_safe": "Train",
            "beta_safe": "Test",
        }
        parent_rows = {
            group_id: {
                "proposed_split": split_name,
                "include_in_candidate_manifest": True,
                "exclusion_or_quarantine_reason": "",
            }
            for group_id, split_name in parent_assignments.items()
        }
        distribution = [
            {
                "class_name": "Alpha",
                "canonical_model_images_by_split": {"Train": 2, "Validation": 0, "Test": 1},
            },
            {
                "class_name": "Beta",
                "canonical_model_images_by_split": {"Train": 0, "Validation": 1, "Test": 1},
            },
        ]
        candidates = [
            self.candidate("near_residual", groups[0], groups[1]),
            self.candidate("near_cross_class", groups[1], groups[2], priority="P1"),
        ]
        return {
            "base": {
                "groups": groups,
                "groups_by_id": {group.group_id: group for group in groups},
                "sources_by_path": sources,
            },
            "parent": {"split_by_group": parent_rows, "evaluation": {"class_distribution": distribution}, "artifact_metadata": {}},
            "parent_assignments": parent_assignments,
            "parent_assignment_fingerprint": split_v2.assignment_fingerprint(parent_assignments),
            "candidate_records": candidates,
            "paths": {"data_root": data_root or Path("/tmp/nonexistent")},
            "strategy_b_dir": Path("reports/split_v2/strategy_b"),
            "reference": {"input_metadata": {}},
        }

    def test_conservative_policy_excludes_both_endpoints_for_residual_and_cross_class_risks(self) -> None:
        context = self.make_context()
        reasons, evidence = final_dataset.derive_conservative_exclusions(context)
        assignments = final_dataset.final_assignments_from_exclusions(
            context["parent_assignments"], reasons
        )
        evaluation = final_dataset.evaluate_final_candidate(context, assignments, reasons)

        self.assertEqual(assignments["exact_alpha"], "Excluded")
        self.assertEqual(assignments["alpha_cross"], "Excluded")
        self.assertEqual(assignments["beta_cross"], "Excluded")
        self.assertEqual(assignments["alpha_safe"], "Train")
        self.assertEqual(assignments["beta_safe"], "Test")
        self.assertIn("unresolved_direct_cross_split_candidate", reasons["exact_alpha"])
        self.assertIn("unresolved_direct_cross_class_candidate", reasons["alpha_cross"])
        self.assertEqual(evidence["beta_cross"], {"near_cross_class"})
        self.assertEqual(
            evaluation["remaining_unresolved_direct_cross_split_relationships_between_included_samples"], 0
        )
        self.assertEqual(
            evaluation["remaining_unresolved_direct_cross_class_relationships_between_included_samples"], 0
        )

    def test_confirmed_cross_class_same_image_is_excluded_even_when_parent_splits_match(self) -> None:
        """A direct confirmed cross-class conflict never remains in an included final split."""
        context = self.make_context()
        context["parent_assignments"]["beta_safe"] = "Train"
        context["parent"]["split_by_group"]["beta_safe"]["proposed_split"] = "Train"
        groups = context["base"]["groups_by_id"]
        context["candidate_records"].append(
            self.candidate("near_confirmed_cross", groups["alpha_safe"], groups["beta_safe"], state="same_image_variant")
        )

        reasons, _ = final_dataset.derive_conservative_exclusions(context)
        assignments = final_dataset.final_assignments_from_exclusions(context["parent_assignments"], reasons)
        evaluation = final_dataset.evaluate_final_candidate(context, assignments, reasons)

        self.assertEqual(assignments["alpha_safe"], "Excluded")
        self.assertEqual(assignments["beta_safe"], "Excluded")
        self.assertIn("confirmed_same_image_variant_cross_class_label_conflict", reasons["alpha_safe"])
        self.assertEqual(evaluation["remaining_confirmed_same_image_relationships_between_included_splits"], 0)

    def test_final_approval_rejects_tampered_split_manifest_metadata(self) -> None:
        """Approval rebuilds expected rows and refuses altered class/path/hash provenance."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_root = root / "data"
            context = self.make_context(data_root)
            for source_path in context["base"]["sources_by_path"]:
                target = data_root / source_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(f"immutable:{source_path}".encode("utf-8"))
            reasons, evidence = final_dataset.derive_conservative_exclusions(context)
            assignments = final_dataset.final_assignments_from_exclusions(context["parent_assignments"], reasons)
            source_rows, split_rows, exclusions = final_dataset.build_final_manifest_rows(
                context, assignments, reasons, evidence
            )
            snapshot = split_v2.source_artifact_snapshot(data_root)
            actual_source_rows = [
                {field: str(row[field]) for field in final_dataset.FINAL_SOURCE_MANIFEST_FIELDS}
                for row in source_rows
            ]
            actual_split_rows = [
                {field: str(row[field]) for field in final_dataset.FINAL_SPLIT_MANIFEST_FIELDS}
                for row in split_rows
            ]
            actual_exclusions = [
                {field: str(row[field]) for field in final_dataset.FINAL_EXCLUSION_FIELDS}
                for row in exclusions
            ]
            actual_split_rows[0]["class_name"] = "TamperedLabel"
            final_dir = root / "candidate"
            final_dir.mkdir()
            artifacts = {
                "policy": {
                    "source_artifact_immutability": {
                        "before": snapshot.report_record(),
                        "after": snapshot.report_record(),
                    },
                    "evidence_fingerprint": "e" * 64,
                    "assignment_fingerprint": final_dataset.final_assignment_fingerprint(assignments),
                },
                "split_rows": actual_split_rows,
                "source_rows": actual_source_rows,
                "exclusions": actual_exclusions,
            }
            args = SimpleNamespace(final_candidate_dir=final_dir, data_root=data_root)
            with patch.object(final_dataset, "resolve_project_path", side_effect=lambda path, **_: Path(path)), patch.object(
                final_dataset, "load_final_candidate_artifacts", return_value=artifacts
            ), patch.object(final_dataset, "load_finalization_context", return_value=context), patch.object(
                final_dataset, "evidence_fingerprint", return_value=("e" * 64, {})
            ):
                with self.assertRaises(final_dataset.FinalDatasetError):
                    final_dataset.validate_candidate_for_approval(args)


    def test_final_manifest_keeps_exact_duplicate_group_members_in_one_bucket(self) -> None:
        """Every exact duplicate member retains one final bucket and one canonical row."""
        context = self.make_context()
        reasons, evidence = final_dataset.derive_conservative_exclusions(context)
        assignments = final_dataset.final_assignments_from_exclusions(context["parent_assignments"], reasons)
        source_rows, split_rows, _ = final_dataset.build_final_manifest_rows(
            context, assignments, reasons, evidence
        )
        validation = final_dataset.validate_final_manifest_rows(
            context, source_rows, split_rows, assignments
        )
        exact_rows = [row for row in source_rows if row["exact_group_id"] == "exact_alpha"]

        self.assertEqual({row["final_assignment_bucket"] for row in exact_rows}, {"Excluded"})
        self.assertEqual(sum(row["is_canonical"] for row in exact_rows), 1)
        self.assertTrue(validation["exact_duplicate_group_isolation"])
        self.assertTrue(validation["one_canonical_row_per_exact_group"])

    def test_evidence_fingerprint_tracks_the_existing_legacy_queue_key(self) -> None:
        """Final candidate construction reads the documented legacy review queue path safely."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            context = self.make_context()
            paths = {}
            for key in ("quality", "exact", "near", "leakage"):
                path = root / f"{key}.txt"
                path.write_text(key, encoding="utf-8")
                paths[key] = path
            paths.update(
                {
                    "decision_ledger": root / "ledger.csv",
                    "legacy_review_queue": root / "legacy_queue.csv",
                    "component_report": root / "component.json",
                }
            )
            context["paths"] = paths
            fingerprint, metadata = final_dataset.evidence_fingerprint(context)

            self.assertEqual(len(fingerprint), 64)
            self.assertEqual(metadata["legacy_review_queue"]["status"], "absent")

    def test_build_final_candidate_runs_with_documented_evidence_keys(self) -> None:
        """The complete in-memory final candidate uses current ledger/legacy evidence metadata."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            context = self.make_context(root / "data")
            paths = {}
            for key in ("quality", "exact", "near", "leakage"):
                path = root / f"{key}.txt"
                path.write_text(key, encoding="utf-8")
                paths[key] = path
            paths.update(
                {
                    "decision_ledger": root / "ledger.csv",
                    "legacy_review_queue": root / "legacy_queue.csv",
                    "component_report": root / "component.json",
                    "data_root": root / "data",
                }
            )
            context["paths"] = paths
            candidate = final_dataset.build_final_candidate(context)

            self.assertEqual(candidate["validation"]["validation_status"], final_dataset.FINAL_VALIDATION_STATUS)
            self.assertEqual(
                candidate["evaluation"]["remaining_unresolved_direct_cross_split_relationships_between_included_samples"],
                0,
            )

    def test_final_candidate_derivation_is_deterministic(self) -> None:
        context = self.make_context()
        first_reasons, first_evidence = final_dataset.derive_conservative_exclusions(context)
        second_reasons, second_evidence = final_dataset.derive_conservative_exclusions(context)
        first_assignments = final_dataset.final_assignments_from_exclusions(context["parent_assignments"], first_reasons)
        second_assignments = final_dataset.final_assignments_from_exclusions(context["parent_assignments"], second_reasons)
        first_rows = final_dataset.build_final_manifest_rows(context, first_assignments, first_reasons, first_evidence)
        second_rows = final_dataset.build_final_manifest_rows(context, second_assignments, second_reasons, second_evidence)

        self.assertEqual(first_reasons, second_reasons)
        self.assertEqual(first_evidence, second_evidence)
        self.assertEqual(first_assignments, second_assignments)
        self.assertEqual(first_rows, second_rows)
        self.assertEqual(
            final_dataset.final_assignment_fingerprint(first_assignments),
            final_dataset.final_assignment_fingerprint(second_assignments),
        )

    def test_writing_final_candidate_does_not_modify_source_artifacts_or_overwrite_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_root = root / "data"
            context = self.make_context(data_root)
            for source_path in context["base"]["sources_by_path"]:
                target = data_root / source_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(f"immutable:{source_path}".encode("utf-8"))
            reasons, evidence = final_dataset.derive_conservative_exclusions(context)
            assignments = final_dataset.final_assignments_from_exclusions(context["parent_assignments"], reasons)
            source_rows, split_rows, exclusion_rows = final_dataset.build_final_manifest_rows(
                context, assignments, reasons, evidence
            )
            candidate = {
                "source_rows": source_rows,
                "split_rows": split_rows,
                "exclusion_rows": exclusion_rows,
                "validation": {"validation_status": final_dataset.FINAL_VALIDATION_STATUS},
                "input_metadata": {},
                "assignment_fingerprint": final_dataset.final_assignment_fingerprint(assignments),
                "evidence_fingerprint": "e" * 64,
                "evaluation": final_dataset.evaluate_final_candidate(context, assignments, reasons),
            }
            before = split_v2.source_artifact_snapshot(data_root)
            immutability = {"before": before.report_record(), "after": before.report_record()}
            output = root / "reports" / "final_candidate"

            final_dataset.write_final_candidate_output(output, context, candidate, immutability)
            after = split_v2.source_artifact_snapshot(data_root)

            self.assertEqual(before, after)
            self.assertTrue((output / "final_split_manifest.csv").is_file())
            with self.assertRaises(final_dataset.FinalDatasetError):
                final_dataset.write_final_candidate_output(output, context, candidate, immutability)

    def test_approval_requires_explicit_flag_before_any_other_action(self) -> None:
        args = SimpleNamespace(approve=False, approver_id="", approval_rationale="")
        with self.assertRaises(final_dataset.FinalDatasetError):
            final_dataset.approve_final_candidate(args)

    def test_approval_rejects_stale_source_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            final_dir = root / "final_candidate"
            final_dir.mkdir()
            data_root = root / "data"
            data_root.mkdir()
            (data_root / "source.jpg").write_bytes(b"current-source")
            context = self.make_context(data_root)
            artifacts = {
                "policy": {
                    "source_artifact_immutability": {
                        "before": {"tree_sha256": "stale"},
                        "after": {"tree_sha256": "stale"},
                    }
                }
            }
            args = SimpleNamespace(final_candidate_dir=final_dir, data_root=data_root)
            with patch.object(
                final_dataset, "resolve_project_path", side_effect=lambda path, **_: Path(path)
            ), patch.object(final_dataset, "load_final_candidate_artifacts", return_value=artifacts), patch.object(
                final_dataset, "load_finalization_context", return_value=context
            ):
                with self.assertRaises(final_dataset.FinalDatasetError):
                    final_dataset.validate_candidate_for_approval(args)

    def test_approval_output_is_frozen_and_not_activated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            final_dir = root / "candidate"
            final_dir.mkdir()
            split_row = {
                "exact_group_id": "group_a",
                "canonical_source_path": "Training/Alpha/a.jpg",
                "class_name": "Alpha",
                "pixel_sha256": "a" * 64,
                "strategy_b_proposed_split": "Train",
                "final_assignment_bucket": "Train",
                "include_in_final_manifest": "True",
                "exclusion_reasons": "[]",
                "evidence_candidate_ids": "[]",
            }
            artifacts = {
                "paths": {"directory": final_dir},
                "policy": {
                    "assignment_fingerprint": "f" * 64,
                    "evidence_fingerprint": "e" * 64,
                },
                "artifact_metadata": {},
                "split_rows": [split_row],
            }
            output = root / "approvals" / "approval_v1"
            final_dataset.write_approval_output(
                output,
                artifacts,
                {},
                {"revalidated_evaluation": {"remaining": 0}},
                approver_id="reviewer@example.org",
                rationale="Reviewed conservative exclusion evidence.",
            )
            record = json_load(output / "approval_record.json")
            self.assertEqual(record["approval_status"], final_dataset.APPROVAL_STATUS)
            self.assertFalse(record["safety"]["dataset_activated"])
            self.assertFalse(record["safety"]["model_training_performed"])
            self.assertTrue((output / "approved_final_split_manifest.csv").is_file())


def json_load(path: Path) -> dict[str, object]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
