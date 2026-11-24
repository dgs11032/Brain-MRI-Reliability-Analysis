"""Offline tests for Leakage-Safe Split v2 candidate generation helpers."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import sys

from PIL import Image


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import generate_leakage_safe_split_v2 as split_v2
import plan_group_stratified_split as planner


class LeakageSafeSplitV2Tests(unittest.TestCase):
    def make_group(
        self,
        group_id: str,
        digest_character: str,
        class_name: str,
        *paths: str,
    ) -> planner.CanonicalGroup:
        return planner.CanonicalGroup(
            group_id=group_id,
            pixel_sha256=digest_character * 64,
            class_name=class_name,
            member_paths=tuple(sorted(paths)),
            canonical_path=sorted(paths)[0],
            is_exact_duplicate_group=len(paths) > 1,
        )

    @staticmethod
    def sources_for(groups: list[planner.CanonicalGroup]) -> dict[str, planner.SourceImage]:
        sources: dict[str, planner.SourceImage] = {}
        for group in groups:
            for path in group.member_paths:
                provenance, class_name, _ = path.split("/", 2)
                sources[path] = planner.SourceImage(
                    relative_path=path,
                    class_name=class_name,
                    provenance_split=provenance,
                    pixel_sha256=group.pixel_sha256,
                )
        return sources

    @staticmethod
    def candidate(
        candidate_id: str,
        left: planner.CanonicalGroup,
        right: planner.CanonicalGroup,
        *,
        decision_state: str = "pending",
        priority: str = "P1",
        hamming_distance: int = 1,
    ) -> dict[str, object]:
        return {
            "candidate_id": candidate_id,
            "image_a_path": left.canonical_path,
            "image_b_path": right.canonical_path,
            "class_a": left.class_name,
            "class_b": right.class_name,
            "source_provenance_a": left.canonical_path.split("/", 1)[0],
            "source_provenance_b": right.canonical_path.split("/", 1)[0],
            "group_id_a": left.group_id,
            "group_id_b": right.group_id,
            "pixel_sha256_a": left.pixel_sha256,
            "pixel_sha256_b": right.pixel_sha256,
            "hamming_distance": hamming_distance,
            "similarity": 1 - hamming_distance / 64,
            "cross_class": left.class_name != right.class_name,
            "source_provenance_cross_split": False,
            "decision_state": decision_state,
            "integrity_priority": priority,
            "risk_weight": split_v2.RISK_WEIGHTS[priority],
            "decision_sources": ["synthetic_test"],
            "event_ids": ["test_event"] if decision_state != "pending" else [],
            "evidence_references": [f"candidate:{candidate_id}"],
        }

    def build_result(
        self,
        groups: list[planner.CanonicalGroup],
        candidates: list[dict[str, object]],
        *,
        strategy_id: str = split_v2.STRATEGY_A,
        seed: int = 101,
    ) -> dict[str, object]:
        sources = self.sources_for(groups)
        units, group_to_unit = split_v2.build_coassignment_units(groups, candidates)
        attached = split_v2.attach_assignment_units(candidates, group_to_unit)
        _, class_targets = split_v2.split_targets_for_units(groups, units, group_to_unit)
        assignments = split_v2.assign_units_group_based(
            units, class_targets, seed=seed, strategy_id=strategy_id
        )
        return split_v2.build_strategy_result(
            strategy_id,
            groups,
            sources,
            units,
            group_to_unit,
            assignments,
            attached,
            class_targets,
            seed=seed,
        )

    def test_exact_duplicate_groups_are_isolated_in_manifests(self) -> None:
        """All retained and noncanonical paths of an exact group share one candidate split."""
        groups = [
            self.make_group(
                "exact_a",
                "a",
                "Alpha",
                "Training/Alpha/a.jpg",
                "Testing/Alpha/a_copy.jpg",
            ),
            self.make_group("singleton_b", "b", "Alpha", "Training/Alpha/b.jpg"),
            self.make_group("singleton_c", "c", "Alpha", "Testing/Alpha/c.jpg"),
            self.make_group("singleton_d", "d", "Alpha", "Training/Alpha/d.jpg"),
        ]
        result = self.build_result(groups, [])
        rows = result["source_rows"]
        exact_rows = [row for row in rows if row["exact_group_id"] == "exact_a"]

        self.assertEqual({row["proposed_split"] for row in exact_rows}, {result["group_assignments"]["exact_a"]})
        self.assertEqual(sum(row["is_canonical"] for row in exact_rows), 1)
        self.assertEqual(
            result["evaluation"]["exact_duplicate_leakage"][
                "exact_duplicate_groups_spanning_assignment_buckets"
            ],
            0,
        )
        self.assertEqual(
            result["validation"]["checks"]["exact_duplicate_group_isolation"], True
        )

    def test_direct_confirmed_same_image_relationships_are_hard_same_split_constraints(self) -> None:
        """A direct human-confirmed pair is co-assigned even when it spans exact groups."""
        groups = [
            self.make_group("singleton_a", "a", "Alpha", "Training/Alpha/a.jpg"),
            self.make_group("singleton_b", "b", "Alpha", "Testing/Alpha/b.jpg"),
            self.make_group("singleton_c", "c", "Alpha", "Training/Alpha/c.jpg"),
            self.make_group("singleton_d", "d", "Alpha", "Testing/Alpha/d.jpg"),
        ]
        confirmed = self.candidate(
            "near_confirmed", groups[0], groups[1], decision_state="same_image_variant"
        )
        result = self.build_result(groups, [confirmed])
        assignments = result["group_assignments"]

        self.assertEqual(assignments["singleton_a"], assignments["singleton_b"])
        self.assertEqual(
            result["evaluation"]["confirmed_same_image_leakage"][
                "direct_human_confirmed_same_image_relationships_spanning_assignment_buckets"
            ],
            0,
        )
        self.assertEqual(result["confirmed_rows"][0]["same_split_constraint_satisfied"], True)
        self.assertEqual(
            result["validation"]["checks"]["confirmed_same_image_relationship_isolation"], True
        )

    def test_unresolved_phash_chain_does_not_create_transitive_hard_unit(self) -> None:
        """Direct unresolved pHash edges remain risk only, rather than a connected identity group."""
        groups = [
            self.make_group("singleton_a", "a", "Alpha", "Training/Alpha/a.jpg"),
            self.make_group("singleton_b", "b", "Alpha", "Training/Alpha/b.jpg"),
            self.make_group("singleton_c", "c", "Alpha", "Testing/Alpha/c.jpg"),
        ]
        candidates = [
            self.candidate("near_ab", groups[0], groups[1]),
            self.candidate("near_bc", groups[1], groups[2]),
        ]
        units, group_to_unit = split_v2.build_coassignment_units(groups, candidates)

        self.assertEqual(len(units), 3)
        self.assertEqual(len(set(group_to_unit.values())), 3)
        self.assertTrue(all(not unit.direct_confirmed_candidate_ids for unit in units.values()))

    def test_fixed_seed_generation_and_risk_optimization_are_deterministic(self) -> None:
        """Repeated Strategy A/B paths produce identical assignments and optimization logs."""
        groups = [
            self.make_group("singleton_a", "a", "Alpha", "Training/Alpha/a.jpg"),
            self.make_group("singleton_b", "b", "Alpha", "Testing/Alpha/b.jpg"),
            self.make_group("singleton_c", "c", "Alpha", "Training/Alpha/c.jpg"),
            self.make_group("singleton_d", "d", "Alpha", "Testing/Alpha/d.jpg"),
            self.make_group("singleton_e", "e", "Alpha", "Training/Alpha/e.jpg"),
        ]
        candidates = [self.candidate("near_ab", groups[0], groups[1], priority="P1")]
        units, group_to_unit = split_v2.build_coassignment_units(groups, candidates)
        attached = split_v2.attach_assignment_units(candidates, group_to_unit)
        _, class_targets = split_v2.split_targets_for_units(groups, units, group_to_unit)

        first_a = split_v2.assign_units_group_based(
            units, class_targets, seed=303, strategy_id=split_v2.STRATEGY_A
        )
        second_a = split_v2.assign_units_group_based(
            units, class_targets, seed=303, strategy_id=split_v2.STRATEGY_A
        )
        first_b, first_log, first_summary = split_v2.improve_direct_pair_risk(
            first_a,
            units,
            attached,
            class_targets,
            seed=303,
            max_passes=4,
            max_swap_candidates=6,
        )
        second_b, second_log, second_summary = split_v2.improve_direct_pair_risk(
            second_a,
            units,
            attached,
            class_targets,
            seed=303,
            max_passes=4,
            max_swap_candidates=6,
        )

        self.assertEqual(first_a, second_a)
        self.assertEqual(first_b, second_b)
        self.assertEqual(first_log, second_log)
        self.assertEqual(first_summary, second_summary)

    def test_strategy_b_reduces_direct_risk_when_a_class_balanced_swap_is_feasible(self) -> None:
        """Strategy B performs a direct-pair swap without treating the pair as confirmed identity."""
        groups = [
            self.make_group("singleton_a", "a", "Alpha", "Training/Alpha/a.jpg"),
            self.make_group("singleton_b", "b", "Alpha", "Testing/Alpha/b.jpg"),
            self.make_group("singleton_c", "c", "Alpha", "Training/Alpha/c.jpg"),
        ]
        candidate = self.candidate("near_ab", groups[0], groups[1], priority="P1")
        units, group_to_unit = split_v2.build_coassignment_units(groups, [candidate])
        attached = split_v2.attach_assignment_units([candidate], group_to_unit)
        unit_a = group_to_unit["singleton_a"]
        unit_b = group_to_unit["singleton_b"]
        unit_c = group_to_unit["singleton_c"]
        base = {unit_a: "Train", unit_b: "Test", unit_c: "Test"}
        targets = {"Alpha": {"Train": 1, "Validation": 0, "Test": 2}}

        improved, log, summary = split_v2.improve_direct_pair_risk(
            base,
            units,
            attached,
            targets,
            seed=707,
            max_passes=3,
            max_swap_candidates=5,
        )

        self.assertEqual(improved[unit_a], "Test")
        self.assertEqual(improved[unit_b], "Test")
        self.assertEqual(improved[unit_c], "Train")
        self.assertGreater(summary["weighted_cross_split_risk_reduction"], 0)
        self.assertEqual(summary["uses_unresolved_candidates_as_hard_constraints"], False)
        self.assertTrue(log)

    def test_class_distribution_accounting_covers_all_canonical_groups(self) -> None:
        """Per-class split counts, targets, and model totals remain internally consistent."""
        groups = [
            self.make_group("alpha_a", "a", "Alpha", "Training/Alpha/a.jpg"),
            self.make_group("alpha_b", "b", "Alpha", "Testing/Alpha/b.jpg"),
            self.make_group("alpha_c", "c", "Alpha", "Training/Alpha/c.jpg"),
            self.make_group("beta_a", "d", "Beta", "Training/Beta/a.jpg"),
            self.make_group("beta_b", "e", "Beta", "Testing/Beta/b.jpg"),
            self.make_group("beta_c", "f", "Beta", "Training/Beta/c.jpg"),
        ]
        result = self.build_result(groups, [])
        evaluation = result["evaluation"]

        split_total = sum(
            evaluation["split_counts"][split]["canonical_model_images"]
            for split in split_v2.SPLITS
        )
        class_total = sum(
            item["included_canonical_model_images"] for item in evaluation["class_distribution"]
        )
        self.assertEqual(split_total, len(groups))
        self.assertEqual(class_total, len(groups))
        self.assertTrue(
            all(item["target_l1_deviation"] == 0 for item in evaluation["class_distribution"])
        )

    def test_unresolved_risk_csv_and_evaluation_use_the_same_direct_pair_count(self) -> None:
        """Risk rows reconcile exactly with the reported direct cross-split candidate risk."""
        groups = [
            self.make_group("singleton_a", "a", "Alpha", "Training/Alpha/a.jpg"),
            self.make_group("singleton_b", "b", "Alpha", "Testing/Alpha/b.jpg"),
        ]
        sources = self.sources_for(groups)
        candidate = self.candidate("near_ab", groups[0], groups[1], priority="P1")
        units, group_to_unit = split_v2.build_coassignment_units(groups, [candidate])
        attached = split_v2.attach_assignment_units([candidate], group_to_unit)
        group_assignments = {"singleton_a": "Train", "singleton_b": "Test"}
        unit_assignments = {
            group_to_unit["singleton_a"]: "Train",
            group_to_unit["singleton_b"]: "Test",
        }
        targets = {"Alpha": {"Train": 1, "Validation": 0, "Test": 1}}
        source_rows, split_rows = split_v2.build_manifest_rows(
            split_v2.STRATEGY_A,
            groups,
            sources,
            units,
            group_to_unit,
            group_assignments,
            attached,
            seed=11,
        )
        risk_rows = split_v2.build_unresolved_risk_rows(
            split_v2.STRATEGY_A, attached, group_assignments, group_to_unit
        )
        evaluation = split_v2.evaluate_group_assignments(
            split_v2.STRATEGY_A,
            groups,
            group_assignments,
            attached,
            class_targets=targets,
        )
        validation = split_v2.validate_v2_result(
            split_v2.STRATEGY_A,
            groups,
            sources,
            units,
            group_to_unit,
            group_assignments,
            attached,
            source_rows,
            split_rows,
            risk_rows,
            evaluation,
        )

        self.assertEqual(len(risk_rows), 1)
        self.assertEqual(risk_rows[0]["direct_relationship_placement"], "cross_candidate_split")
        self.assertTrue(risk_rows[0]["is_cross_split_risk"])
        risk = evaluation["unresolved_near_duplicate_risk"]
        self.assertEqual(risk["cross_split_candidate_relationship_count"], 1)
        self.assertEqual(risk["weighted_cross_split_risk"], split_v2.RISK_WEIGHTS["P1"])
        self.assertEqual(validation["checks"]["unresolved_risk_reporting_consistency"], True)

    def test_cross_class_confirmed_relationship_is_quarantined_without_relabeling(self) -> None:
        """Conflicting labels are preserved and quarantined rather than merged or rewritten."""
        groups = [
            self.make_group("alpha_a", "a", "Alpha", "Training/Alpha/a.jpg"),
            self.make_group("beta_a", "b", "Beta", "Testing/Beta/b.jpg"),
            self.make_group("alpha_b", "c", "Alpha", "Training/Alpha/c.jpg"),
        ]
        confirmed_conflict = self.candidate(
            "near_cross_class",
            groups[0],
            groups[1],
            decision_state="same_image_variant",
            priority="P1",
        )
        result = self.build_result(groups, [confirmed_conflict])
        conflict_rows = [
            row
            for row in result["source_rows"]
            if row["exact_group_id"] in {"alpha_a", "beta_a"}
        ]

        self.assertEqual({row["proposed_split"] for row in conflict_rows}, {split_v2.QUARANTINE_SPLIT})
        self.assertTrue(all(not row["include_in_candidate_manifest"] for row in conflict_rows))
        self.assertEqual(
            {row["class_name"] for row in conflict_rows}, {"Alpha", "Beta"}
        )
        self.assertTrue(
            all(
                row["exclusion_or_quarantine_reason"]
                == "quarantined_confirmed_same_image_variant_cross_class_label_conflict"
                for row in conflict_rows
            )
        )
        self.assertEqual(
            result["evaluation"]["cross_class_conflicts"]["automatic_label_action"], "none"
        )
        self.assertEqual(
            result["evaluation"]["excluded_or_quarantined"]["quarantined_canonical_groups"], 2
        )

    def test_candidate_output_writes_do_not_modify_source_artifacts(self) -> None:
        """Publishing a staged candidate bundle leaves every source artifact byte-for-byte intact."""
        groups = [
            self.make_group("singleton_a", "a", "Alpha", "Training/Alpha/a.jpg"),
            self.make_group("singleton_b", "b", "Alpha", "Testing/Alpha/b.jpg"),
            self.make_group("singleton_c", "c", "Alpha", "Training/Alpha/c.jpg"),
        ]
        result_a = self.build_result(groups, [], strategy_id=split_v2.STRATEGY_A)
        result_b = self.build_result(groups, [], strategy_id=split_v2.STRATEGY_B)
        reference_assignments = {
            group.group_id: result_a["group_assignments"][group.group_id] for group in groups
        }
        reference = split_v2.evaluate_group_assignments(
            split_v2.REFERENCE_LABEL,
            groups,
            reference_assignments,
            [],
            class_targets={"Alpha": {"Train": 2, "Validation": 1, "Test": 0}},
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_root = root / "data" / "raw" / "classification"
            for group in groups:
                for relative_path in group.member_paths:
                    source_path = data_root / relative_path
                    source_path.parent.mkdir(parents=True, exist_ok=True)
                    source_path.write_bytes(f"immutable:{relative_path}".encode("utf-8"))
            before = split_v2.source_artifact_snapshot(data_root)
            provenance = {
                "integrity_summary": {"path": "reports/data_integrity_summary.json"},
                "reference_validation_report": {"path": "reports/group_split_validation_report.json"},
            }
            payload = {
                "reference_evaluation": reference,
                "strategy_a": result_a,
                "strategy_b": result_b,
                "input_provenance": provenance,
                "source_artifact_immutability": {
                    "status": "passed_before_output_publication",
                    "before": before.report_record(),
                    "after": before.report_record(),
                },
                "comparison": {
                    "candidate_version": split_v2.CANDIDATE_VERSION,
                    "candidate_status": split_v2.CANDIDATE_STATUS,
                    "seed": 101,
                    "input_provenance": provenance,
                    "source_artifact_immutability": {
                        "status": "passed_before_output_publication",
                        "before": before.report_record(),
                        "after": before.report_record(),
                    },
                },
                "limitations": [],
            }
            rows = split_v2.comparison_rows(
                reference, result_a["evaluation"], result_b["evaluation"]
            )
            split_v2.write_candidate_bundle(root / "reports" / "split_v2", payload, rows)
            after = split_v2.source_artifact_snapshot(data_root)

            self.assertEqual(before, after)
            self.assertTrue((root / "reports" / "split_v2" / "comparison.html").is_file())
            self.assertTrue(
                (root / "reports" / "split_v2" / "strategy_a" / "classification_source_manifest_v2.csv").is_file()
            )

    def test_runtime_gate_failure_returns_clean_nonzero_status(self) -> None:
        """The SageMaker boundary fails closed without a traceback or output publication."""
        with patch.object(
            split_v2,
            "ensure_sagemaker_runtime",
            side_effect=RuntimeError("synthetic SageMaker boundary"),
        ):
            self.assertEqual(split_v2.main(["--output-dir", "reports/split_v2_synthetic"]), 2)

    def test_publication_refuses_an_empty_concurrently_reserved_output_directory(self) -> None:
        """An empty candidate directory is never replaced during final staged publication."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            staging = root / "staging"
            staging.mkdir()
            (staging / "candidate_generation_report.json").write_text("{}\n", encoding="utf-8")
            destination = root / "reports" / "split_v2"
            destination.parent.mkdir(parents=True)
            destination.mkdir()

            with self.assertRaises(split_v2.SplitV2InputError):
                split_v2._publish_staged_bundle(staging, destination)

            self.assertEqual(list(destination.iterdir()), [])
            self.assertTrue((staging / "candidate_generation_report.json").is_file())
    def test_comparison_html_refresh_embeds_charts_without_rewriting_evidence(self) -> None:
        """Comparison refresh replaces only HTML and embeds chart PNGs as Data URIs."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            figures = root / "figures"
            figures.mkdir()
            for reference in split_v2.COMPARISON_FIGURE_REFERENCES:
                Image.new("RGB", (40, 30), color="navy").save(
                    figures / reference.split("/", 1)[1], format="PNG"
                )
            comparison = {
                "schema_version": "2.0",
                "candidate_version": split_v2.CANDIDATE_VERSION,
                "candidate_status": split_v2.CANDIDATE_STATUS,
                "strategy_selection": {"selected": None, "activation_performed": False},
                "input_provenance": {},
                "source_artifact_immutability": {
                    "before": {"tree_sha256": "a" * 64},
                    "after": {"tree_sha256": "a" * 64},
                    "status": "passed",
                },
                "reference_existing_validated_split": {},
                "strategy_a": {},
                "strategy_b": {},
            }
            rows = [
                {
                    "metric": "weighted_unresolved_cross_split_risk",
                    split_v2.REFERENCE_LABEL: "1000",
                    split_v2.STRATEGY_A: "1000",
                    split_v2.STRATEGY_B: "100",
                }
            ]
            html_path = root / "comparison.html"
            json_path = root / "comparison.json"
            csv_path = root / "comparison.csv"
            json_path.write_text(json.dumps(comparison) + "\n", encoding="utf-8")
            with csv_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=["metric", split_v2.REFERENCE_LABEL, split_v2.STRATEGY_A, split_v2.STRATEGY_B],
                )
                writer.writeheader()
                writer.writerows(rows)
            html_path.write_text(split_v2.render_comparison_html(comparison, rows), encoding="utf-8")
            json_before = json_path.read_bytes()
            csv_before = csv_path.read_bytes()
            figure_before = (figures / "class_balance_comparison.png").read_bytes()

            result = split_v2.refresh_comparison_html(
                html_path,
                json_path,
                csv_path,
                figures,
                split_v2.asset_embedding.EmbeddingOptions(max_total_bytes=1_000_000),
            )

            self.assertEqual(json_path.read_bytes(), json_before)
            self.assertEqual(csv_path.read_bytes(), csv_before)
            self.assertEqual((figures / "class_balance_comparison.png").read_bytes(), figure_before)
            self.assertIn("data:image/png;base64,", html_path.read_text(encoding="utf-8"))
            self.assertEqual(result["figure_embedded_count"], 2)
    def test_comparison_refresh_rejects_mixed_bundle_json_or_csv_paths(self) -> None:
        """A comparison refresh cannot combine same-schema evidence from another bundle."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "reports" / "split_v2"
            output.mkdir(parents=True)
            (output / "comparison.html").write_text("html", encoding="utf-8")
            (output / "comparison.json").write_text("{}", encoding="utf-8")
            (output / "comparison.csv").write_text("metric\n", encoding="utf-8")
            (output / "figures").mkdir()
            other_json = root / "other.json"
            other_json.write_text("{}", encoding="utf-8")
            args = SimpleNamespace(
                output_dir=output,
                comparison_html=None,
                comparison_json=other_json,
                comparison_csv=None,
            )
            with patch.object(
                split_v2, "resolve_project_path", side_effect=lambda path, **_: Path(path)
            ), patch.object(split_v2, "is_within", return_value=True):
                with self.assertRaises(split_v2.SplitV2InputError):
                    split_v2.comparison_paths_from_args(args)
    def test_comparison_refresh_rejects_symlinked_bundle_artifacts_before_resolution(self) -> None:
        """A lexical symlink cannot redirect the sole HTML write outside its chosen bundle."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "reports" / "split_v2"
            output.mkdir(parents=True)
            target = root / "reports" / "other" / "comparison.html"
            target.parent.mkdir(parents=True)
            target.write_text("target", encoding="utf-8")
            (output / "comparison.html").symlink_to(target)
            args = SimpleNamespace(
                output_dir=output,
                comparison_html=None,
                comparison_json=None,
                comparison_csv=None,
            )
            with patch.object(split_v2, "PROJECT_ROOT", root):
                with self.assertRaises(split_v2.SplitV2InputError):
                    split_v2.comparison_paths_from_args(args)


if __name__ == "__main__":
    unittest.main()
