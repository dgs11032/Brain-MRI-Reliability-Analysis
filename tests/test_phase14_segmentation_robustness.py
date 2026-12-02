"""Synthetic offline contract tests for Phase 14 robustness analysis.

These tests exercise deterministic corruptions and paired numerical analysis
without loading the S06 checkpoint, opening MRI pairs, using CUDA, or creating
real Test results.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import phase14_segmentation_robustness as phase14
import segmentation_corruptions as corruptions


class Phase14CorruptionTests(unittest.TestCase):
    def test_protocol_values_and_deterministic_noise_scaling(self) -> None:
        protocol = corruptions.protocol_json()
        self.assertEqual(protocol["common_input_resolution"], [256, 256])
        self.assertEqual(len(protocol["corruptions"]), 6)
        image = np.full((32, 32), 0.5, dtype=np.float32)
        low = corruptions.apply_corruption(image, "gaussian_noise", 1, sample_id="case-1")
        high = corruptions.apply_corruption(image, "gaussian_noise", 5, sample_id="case-1")
        repeat = corruptions.apply_corruption(image, "gaussian_noise", 5, sample_id="case-1")
        np.testing.assert_array_equal(high, repeat)
        np.testing.assert_allclose((low - image) / 0.01, (high - image) / 0.12, atol=5e-6)
        different = corruptions.apply_corruption(image, "gaussian_noise", 5, sample_id="case-2")
        self.assertFalse(np.array_equal(high, different))

    def test_all_corruptions_preserve_geometry_and_range(self) -> None:
        image = np.linspace(0.05, 0.95, 32 * 32, dtype=np.float32).reshape(32, 32)
        for corruption in corruptions.CORRUPTION_ORDER:
            transformed = corruptions.apply_corruption(image, corruption, 3, sample_id="case-1")
            self.assertEqual(transformed.shape, image.shape)
            self.assertEqual(transformed.dtype, np.float32)
            self.assertTrue(np.isfinite(transformed).all())
            self.assertGreaterEqual(float(transformed.min()), 0.0)
            self.assertLessEqual(float(transformed.max()), 1.0)

    def test_slider_value_api_matches_declared_ranges(self) -> None:
        image = np.full((32, 32), 0.5, dtype=np.float32)
        for name, definition in corruptions.CORRUPTION_PROTOCOL.items():
            value = definition["slider"]["default"]
            transformed = corruptions.apply_corruption_value(image, name, value, sample_id="slider-case")
            self.assertEqual(transformed.shape, image.shape)
        with self.assertRaises(corruptions.CorruptionValidationError):
            corruptions.apply_corruption_value(image, "brightness", 1.1, sample_id="slider-case")

    def test_invalid_condition_and_noise_identity_are_rejected(self) -> None:
        image = np.full((8, 8), 0.5, dtype=np.float32)
        with self.assertRaises(corruptions.CorruptionValidationError):
            corruptions.apply_corruption(image, "unknown", 1, sample_id="x")
        with self.assertRaises(corruptions.CorruptionValidationError):
            corruptions.apply_corruption(image, "gaussian_noise", 1)
        with self.assertRaises(corruptions.CorruptionValidationError):
            corruptions.apply_corruption(np.full((8, 8), 2.0), "brightness", 1, sample_id="x")


class Phase14MetricTests(unittest.TestCase):
    @staticmethod
    def _clean_sample() -> phase14.CleanSample:
        target = np.zeros((16, 16), dtype=bool)
        target[5:11, 5:11] = True
        probability = np.full((16, 16), 0.1, dtype=np.float32)
        probability[target] = 0.9
        prediction = probability >= 0.5
        uncertainty = phase14.phase13_module.compute_image_uncertainty(probability, prediction)
        metrics = phase14._mask_metrics(target, prediction)
        return phase14.CleanSample(
            sample_id="sample_0",
            class_label="glioma_tumor",
            size_bin="small",
            target=target,
            probability=probability,
            prediction=prediction,
            image=np.full((16, 16), 0.5, dtype=np.float32),
            clean_metrics=metrics,
            clean_uncertainty=uncertainty,
        )

    def test_relative_drop_is_undefined_when_clean_dice_is_zero(self) -> None:
        target = np.zeros((16, 16), dtype=bool)
        target[4:8, 4:8] = True
        clean = np.zeros((16, 16), dtype=np.float32)
        corrupted = np.zeros((16, 16), dtype=np.float32)
        corrupted[target] = 0.9
        row = phase14.compute_robustness_metrics(
            clean,
            corrupted,
            target,
            sample_id="zero-clean",
            class_label="glioma_tumor",
            size_bin="small",
            corruption="brightness",
            severity=1,
            severity_value=0.9,
        )
        self.assertEqual(row["clean_dice"], 0.0)
        self.assertIsNone(row["relative_dice_drop"])
        self.assertFalse(row["relative_dice_drop_defined"])
        self.assertEqual(row["relative_dice_drop_undefined_reason"], "clean_metric_zero")

    def test_paired_rows_aggregate_all_protocol_conditions(self) -> None:
        clean = self._clean_sample()
        rows: list[dict[str, object]] = []
        for corruption in corruptions.CORRUPTION_ORDER:
            for severity in corruptions.SEVERITY_LEVELS:
                corrupted = clean.probability.copy()
                if severity >= 3:
                    corrupted[clean.target] = max(0.1, 0.9 - 0.2 * (severity - 2))
                rows.extend(
                    phase14.analyze_condition_rows(
                        [clean],
                        np.expand_dims(corrupted, axis=0),
                        corruption=corruption,
                        severity=severity,
                        severity_value=corruptions.parameter_for_severity(corruption, severity),
                    )
                )
        result = phase14.aggregate_robustness_rows(rows)
        self.assertEqual(len(result.per_image_rows), 30)
        self.assertEqual(len(result.condition_rows), 30)
        self.assertEqual(len(result.classwise_rows), 30)
        self.assertEqual(len(result.class_corruption_rows), 6)
        self.assertIn("uncertainty_change_vs_dice_degradation", result.summary)
        selections = phase14.select_gallery_cases(result.per_image_rows)
        self.assertEqual(set(selections), {f"corruption_{name}" for name in corruptions.CORRUPTION_ORDER} | {
            "largest_dice_degradation", "most_stable_prediction", "high_confidence_severe_degradation", "large_uncertainty_increase",
            "empty_prediction_after_corruption", "glioma_robustness_failure", "small_tumor_robustness_failure",
        })
        for selected in selections.values():
            self.assertLessEqual(len(selected), 4)

    def test_report_only_regeneration_changes_only_html(self) -> None:
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "robustness_analysis_v1"
            output.mkdir()
            config = {"phase": "Phase 14", "report_version": phase14.REPORT_VERSION}
            summary = {
                "phase": "Phase 14",
                "report_version": phase14.REPORT_VERSION,
                "status": "completed_robustness_analysis",
                "selected_model_id": "S06",
                "selected_threshold": 0.50,
                "test_sample_count": 1,
                "condition_count": 30,
                "clean_baseline": {"mean_clean_dice": 1.0, "mean_corrupted_dice": 0.8},
                "performance_curves": [],
                "figures": [],
                "galleries": [],
                "known_limitations": [],
                "evaluation_integrity_checks": {"overall_pass": True},
            }
            (output / "robustness_config.json").write_text(json.dumps(config), encoding="utf-8")
            (output / "robustness_summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (output / "evaluation_integrity_checks.json").write_text(json.dumps({"overall_pass": True}), encoding="utf-8")
            (output / "sentinel.csv").write_text("sentinel\n", encoding="utf-8")
            before = phase14._bundle_non_report_inventory(output)
            report = phase14.regenerate_report(output)
            after = phase14._bundle_non_report_inventory(output)
            self.assertTrue(report.is_file())
            self.assertEqual(before, after)
            self.assertIn("Phase 14 Segmentation Robustness", report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
