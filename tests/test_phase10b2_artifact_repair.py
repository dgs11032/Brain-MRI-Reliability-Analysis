"""Synthetic regression tests for Phase 10B.2 v2 artifact-only repair.

The repair workflow is tested only with temporary v1-style B.2 bundles. It must
not use a model, checkpoint, raw MRI, or Test artifact.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import phase10_gradcam as phase10
import phase10b2_artifact_repair as repair
import phase10b2_precision_gradcam as b2
from test_phase10b2_precision_gradcam import ArtifactAndRoleTests


class FigureAuditRegressionTests(unittest.TestCase):
    def test_legacy_case_id_collision_is_detected_and_pilot_case_names_are_unique(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            figures = root / "figures"
            figures.mkdir()
            Image.new("RGB", (224, 224), color=(10, 20, 30)).save(figures / "same__original_mri.png", format="PNG")
            Image.new("RGB", (16, 16), color=(20, 30, 40)).save(
                figures / "same__target_1_precision_comparison.png", format="PNG"
            )
            selection = [
                {"pilot_case_id": "b2case_e00", "case_id": "same", "experiment_id": "E00"},
                {"pilot_case_id": "b2case_e01", "case_id": "same", "experiment_id": "E01"},
            ]
            spatial = [
                {"comparison_id": "cmp_e00", "pilot_case_id": "b2case_e00", "case_id": "same", "experiment_id": "E00", "target_class_index": "1"},
                {"comparison_id": "cmp_e01", "pilot_case_id": "b2case_e01", "case_id": "same", "experiment_id": "E01", "target_class_index": "1"},
            ]
            legacy = {
                "figures": [
                    "figures/same__original_mri.png",
                    "figures/same__target_1_precision_comparison.png",
                    "figures/same__target_1_precision_comparison.png",
                ]
            }
            audit = b2._b2_figure_audit(root, legacy, legacy, selection, spatial)
            self.assertIn("figures/same__target_1_precision_comparison.png", audit["duplicate_semantic_comparison_paths"])
            self.assertIn("duplicate_manifest_paths", b2._figure_audit_errors(audit))
            self.assertEqual(len(audit["missing_semantic_comparison_records"]), 1)

            Image.new("RGB", (16, 16), color=(20, 30, 40)).save(
                figures / "b2case_e00__target_1_precision_comparison.png", format="PNG"
            )
            Image.new("RGB", (16, 16), color=(30, 40, 50)).save(
                figures / "b2case_e01__target_1_precision_comparison.png", format="PNG"
            )
            current = {
                "figure_naming_version": b2.FIGURE_NAMING_VERSION,
                "figures": [
                    "figures/same__original_mri.png",
                    "figures/b2case_e00__target_1_precision_comparison.png",
                    "figures/b2case_e01__target_1_precision_comparison.png",
                ],
            }
            # Remove the legacy collision file so actual inventory matches the v2 naming contract.
            (figures / "same__target_1_precision_comparison.png").unlink()
            fixed_audit = b2._b2_figure_audit(root, current, current, selection, spatial)
            self.assertFalse(b2._figure_audit_errors(fixed_audit))
            self.assertEqual(fixed_audit["expected_comparison_figure_count"], 2)
            self.assertEqual(fixed_audit["actual_png_figure_count"], 3)


class ArtifactOnlyRepairTests(unittest.TestCase):
    def _v1_bundle(self, root: Path) -> Path:
        fixture = ArtifactAndRoleTests()._execution_fixture(root)
        source = root / "v1"
        b2.write_b2_bundle(fixture, source)
        return source

    def test_v2_reuses_verified_v1_cam_artifacts_without_model_or_raw_image_access(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = self._v1_bundle(root)
            output = root / "v2"
            with patch.object(phase10, "load_validation_input", side_effect=AssertionError("raw image access is forbidden")), patch.object(
                b2, "load_b2_inputs", side_effect=AssertionError("model execution path is forbidden")
            ), patch.object(b2, "execute_precision_aware_pilot", side_effect=AssertionError("inference is forbidden")):
                repair.run_v2_repair(source, output)
            verified = repair.verify_v2_bundle(output)
            self.assertTrue(verified["completed_v2_bundle_verified"])
            self.assertGreater(verified["stability_row_count"], 0)
            self.assertGreater(verified["repair_figure_count"], 0)
            summary = json.loads((output / "final_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["models_loaded"])
            self.assertFalse(summary["raw_images_resolved_or_decoded"])
            self.assertFalse(summary["test_accessed"])
            stability = (output / "native_cam_stability.csv").read_text(encoding="utf-8")
            self.assertIn("native_raw_7x7", stability)
            self.assertIn("native_minmax_7x7", stability)
            self.assertIn("normalized_interpolated_224x224", stability)

    def test_source_inventory_change_during_repair_fails_closed(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = self._v1_bundle(root)
            with patch.object(repair, "_source_fingerprint", side_effect=[{"sha256": "initial"}, {"sha256": "before"}, {"sha256": "after"}]):
                with self.assertRaises(repair.B2ArtifactRepairError):
                    repair.run_v2_repair(source, root / "v2")

    def test_degenerate_native_pair_is_excluded_not_scored(self) -> None:
        left = repair._metrics(
            left=np.zeros((7, 7)),
            right=np.zeros((7, 7)),
            representation="native_minmax_7x7",
            value_scale="per_map_minmax_native",
            base={
                "comparison_id": "cmp", "pilot_case_id": "pilot", "case_id": "case", "experiment_id": "E04",
                "canonical_source_path": "Training/glioma_tumor/a.jpg", "target_class_name": "glioma_tumor", "target_class_index": "0",
                "left_physical_id": "left", "right_physical_id": "right",
            },
            source_spatial={},
        )
        self.assertFalse(left["spatial_comparable"])
        self.assertEqual(left["exclusion_reason"], "zero_variance_map")


if __name__ == "__main__":
    unittest.main()
