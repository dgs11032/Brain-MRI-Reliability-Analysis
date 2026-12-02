"""Offline synthetic contract tests for Phase 13 segmentation uncertainty.

The tests create a small Phase 12-shaped prediction bundle in a temporary
folder.  They never open MRI pairs, load a checkpoint, use CUDA, or run model
inference.
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import phase13_segmentation_uncertainty as phase13


class Phase13NumericTests(unittest.TestCase):
    def test_binary_entropy_and_probability_clipping(self) -> None:
        clipped = phase13.clip_probability(np.asarray([-0.25, 0.0, 0.5, 1.0, 1.25], dtype=np.float32))
        np.testing.assert_array_equal(clipped, np.asarray([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float32))
        entropy = phase13.binary_predictive_entropy(np.asarray([0.0, 0.5, 1.0], dtype=np.float16))
        self.assertEqual(float(entropy[0]), 0.0)
        self.assertAlmostEqual(float(entropy[1]), 1.0, places=6)
        self.assertEqual(float(entropy[2]), 0.0)
        self.assertTrue(np.isfinite(entropy).all())
        with self.assertRaises(phase13.SegmentationUncertaintyError):
            phase13.binary_predictive_entropy(np.asarray([np.nan], dtype=np.float32))

    def test_empty_prediction_regions_are_explicitly_undefined(self) -> None:
        probability = np.full((4, 4), 0.1, dtype=np.float32)
        uncertainty = phase13.compute_image_uncertainty(probability, np.zeros((4, 4), dtype=bool))
        self.assertFalse(uncertainty["predicted_foreground_entropy_defined"])
        self.assertFalse(uncertainty["predicted_boundary_entropy_defined"])
        self.assertFalse(uncertainty["non_boundary_foreground_entropy_defined"])
        self.assertTrue(uncertainty["background_entropy_defined"])
        self.assertIsNone(uncertainty["foreground_mean_probability"])

    def test_little_endian_packed_mask_decoding_and_trailing_bits(self) -> None:
        mask = np.zeros((1, 3, 5), dtype=bool)
        mask[0, 0, 0] = True
        mask[0, 2, 4] = True
        packed = np.packbits(mask.reshape(1, -1), axis=1, bitorder="little")
        decoded = phase13.decode_packed_masks(packed, (3, 5))
        np.testing.assert_array_equal(decoded, mask)
        bad = packed.copy()
        bad[0, -1] |= 0b10000000
        with self.assertRaises(phase13.SegmentationUncertaintyError):
            phase13.decode_packed_masks(bad, (3, 5))

    def test_boundary_uncertainty_uses_configured_band(self) -> None:
        prediction = np.zeros((7, 7), dtype=bool)
        prediction[2:5, 2:5] = True
        boundary, band = phase13.compute_boundary_masks(prediction, 1)
        self.assertEqual(int(boundary.sum()), 8)
        self.assertGreater(int(band.sum()), int(boundary.sum()))
        uncertainty = phase13.compute_image_uncertainty(np.full((7, 7), 0.5, dtype=np.float32), prediction, boundary_band_width_pixels=1)
        self.assertEqual(uncertainty["predicted_boundary_pixels"], 8)
        self.assertEqual(uncertainty["boundary_band_pixels"], int(band.sum()))

    def test_reliability_calibration_and_class_balanced_metrics(self) -> None:
        accumulator = phase13.ReliabilityAccumulator.create(2)
        accumulator.add(np.asarray([0.1, 0.4, 0.6, 1.0], dtype=np.float32), np.asarray([0, 0, 1, 1], dtype=bool))
        rows = accumulator.bin_rows(scope="all_pixels", calibration_type="foreground_probability")
        self.assertEqual(sum(int(row["count"]) for row in rows), 4)
        metrics = accumulator.metric_values()
        self.assertTrue(metrics["defined"])
        self.assertGreaterEqual(metrics["expected_calibration_error"], 0.0)
        calibration = phase13._calibration_analysis(
            {"all_pixels": accumulator, "foreground_pixels": accumulator, "background_pixels": accumulator},
            accumulator,
            2,
            np.zeros(50, dtype=np.int64),
            np.zeros(50, dtype=np.int64),
            phase13.HISTOGRAM_EDGES,
        )
        self.assertEqual(len(calibration.metrics), 5)
        self.assertTrue(any(row["scope"] == "foreground_background_balanced" for row in calibration.metrics))

    def test_risk_coverage_sorting_and_undefined_correlation(self) -> None:
        rows = [
            {"sample_id": "b", "whole_image_mean_entropy": 0.2, "dice": 0.4},
            {"sample_id": "a", "whole_image_mean_entropy": 0.2, "dice": 0.8},
            {"sample_id": "c", "whole_image_mean_entropy": 0.8, "dice": 0.9},
        ]
        curve, summary = phase13.compute_risk_coverage(rows)
        self.assertEqual([row["sample_id"] for row in curve[1:]], ["a", "b", "c"])
        self.assertEqual(summary["tie_break_policy"].split(";")[1].strip(), "exact ties resolved by ascending sample_id")
        correlation = phase13._spearman_row(rows[:1], scope="test", group="x", group_display_name="x", performance_metric="dice")
        self.assertFalse(correlation["defined"])
        self.assertEqual(correlation["undefined_reason"], "fewer_than_two_images")

    def test_error_detection_metrics_defined_and_undefined_cases(self) -> None:
        rows, details = phase13.compute_error_detection_metrics(
            np.asarray([0.01, 0.2, 0.8, 0.99], dtype=np.float32),
            np.asarray([False, False, True, True]),
        )
        metrics = {row["metric"]: row for row in rows}
        self.assertTrue(metrics["pixel_error_detection_auroc"]["defined"])
        self.assertTrue(metrics["pixel_error_detection_auprc"]["defined"])
        self.assertEqual(details["total_pixels"] if "total_pixels" in details else 4, 4)
        undefined, _ = phase13.compute_error_detection_metrics(np.asarray([0.1, 0.2]), np.asarray([False, False]))
        self.assertFalse(next(row for row in undefined if row["metric"] == "pixel_error_detection_auroc")["defined"])


class Phase13ArtifactTests(unittest.TestCase):
    @staticmethod
    def _mask(shape: tuple[int, int], row: int, col: int) -> np.ndarray:
        mask = np.zeros(shape, dtype=bool)
        mask[row : row + 2, col : col + 2] = True
        return mask

    def _write_phase12_bundle(self, root: Path, *, shape: tuple[int, int] = (8, 8), count: int = 4) -> Path:
        bundle = root / "final_test_evaluation_v1"
        predictions = bundle / "predictions"
        predictions.mkdir(parents=True)
        ids = tuple(f"sample_{index}" for index in range(count))
        probabilities = np.zeros((count, *shape), dtype=np.float16)
        predictions_mask = np.zeros((count, *shape), dtype=bool)
        ground_truth = np.zeros((count, *shape), dtype=bool)
        classes = ("glioma_tumor", "meningioma_tumor", "pituitary_tumor", "glioma_tumor")
        sizes = ("small", "medium", "large", "small")
        for index in range(count):
            target = self._mask(shape, 2, 2)
            ground_truth[index] = target
            probabilities[index, target] = np.float16(0.9)
            if index == 0:
                predictions_mask[index] = target
            elif index == 1:
                predictions_mask[index] = self._mask(shape, 2, 3)
                probabilities[index, predictions_mask[index]] = np.float16(0.8)
            elif index == 2:
                predictions_mask[index] = self._mask(shape, 0, 0)
                probabilities[index, predictions_mask[index]] = np.float16(0.7)
                probabilities[index, 0, 7] = np.float16(0.5)
            else:
                predictions_mask[index] = np.zeros(shape, dtype=bool)
                probabilities[index, target] = np.float16(0.4)
            probabilities[index, ~predictions_mask[index] & ~target] = np.float16(0.1)
        packed_prediction = np.stack([np.packbits(mask.reshape(-1), bitorder="little") for mask in predictions_mask]).astype(np.uint8)
        packed_truth = np.stack([np.packbits(mask.reshape(-1), bitorder="little") for mask in ground_truth]).astype(np.uint8)
        npz_path = predictions / "test_predictions.npz"
        np.savez_compressed(
            npz_path,
            sample_ids=np.asarray(ids, dtype="<U16"),
            probability_maps=probabilities,
            prediction_masks_packed=packed_prediction,
            ground_truth_masks_packed=packed_truth,
            mask_shape=np.asarray(shape, dtype=np.int32),
        )
        metadata = {
            "format": "npz_compressed",
            "file": "predictions/test_predictions.npz",
            "sample_count": count,
            "sample_ids_sha256": phase13._path_hash(ids),
            "sample_id_order": "sorted active-manifest Test sample_id order",
            "probability_maps": {"dtype": "float16", "shape": list(probabilities.shape), "semantic": "foreground sigmoid probability"},
            "prediction_masks": {"encoding": "numpy.packbits", "bitorder": "little", "dtype": "uint8", "shape": list(packed_prediction.shape)},
            "ground_truth_masks": {"encoding": "numpy.packbits", "bitorder": "little", "dtype": "uint8", "shape": list(packed_truth.shape)},
            "mask_resolution": list(shape),
            "threshold": 0.50,
            "generated_from_single_inference_pass": True,
            "npz_fingerprint": phase13._fingerprint(npz_path, "synthetic Phase 12 NPZ"),
        }
        (predictions / "prediction_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        per_image_rows = []
        for sample_id, class_label, size_bin in zip(ids, classes, sizes):
            per_image_rows.append({"sample_id": sample_id, "class_label": class_label, "size_bin": size_bin, "dice": "0.8", "iou": "0.7", "boundary_f1": "0.7"})
        with (bundle / "per_image_metrics.csv").open("w", encoding="utf-8", newline="") as sink:
            writer = csv.DictWriter(sink, fieldnames=("sample_id", "class_label", "size_bin", "dice", "iou", "boundary_f1"))
            writer.writeheader()
            writer.writerows(per_image_rows)
        config = {
            "phase": "Phase 12",
            "report_version": phase13.PHASE12_REPORT_VERSION,
            "selected_model_id": "S06",
            "selected_threshold": 0.50,
            "test_sample_count": count,
            "test_sample_ids": list(ids),
            "test_sample_ids_sha256": phase13._path_hash(ids),
            "test_evaluation_performed": True,
            "retraining_performed": False,
            "threshold_optimization_performed": False,
            "test_based_model_selection_performed": False,
            "cli": {},
            "manifest_split_counts": {},
        }
        summary = {
            "phase": "Phase 12",
            "report_version": phase13.PHASE12_REPORT_VERSION,
            "status": "completed_test_evaluation",
            "test_evaluation_performed": True,
            "integrity_checks_pass": True,
            "test_sample_count": count,
            "test_sample_ids": list(ids),
            "test_sample_ids_sha256": phase13._path_hash(ids),
            "overall_metrics": {"mean_dice": 0.8, "mean_iou": 0.7},
        }
        integrity = {"phase": "Phase 12", "overall_pass": True, "selected_model_id": "S06", "selected_threshold": 0.50, "test_sample_count": count}
        (bundle / "final_test_config.json").write_text(json.dumps(config), encoding="utf-8")
        (bundle / "final_test_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (bundle / "evaluation_integrity_checks.json").write_text(json.dumps(integrity), encoding="utf-8")
        (bundle / "final_test_report.html").write_text("synthetic", encoding="utf-8")
        return bundle

    @staticmethod
    def _args(phase12_dir: Path, output_dir: Path) -> Namespace:
        return Namespace(
            phase12_output_dir=phase12_dir,
            output_dir=output_dir,
            manifest_dir=None,
            pairs_dir=None,
            calibration_bins=5,
            boundary_band_width_pixels=1,
            high_entropy_percentile=95.0,
            skip_original_mri=True,
            report_only=False,
            log_level="WARNING",
        )

    def test_sample_id_alignment_and_probability_validation(self) -> None:
        with TemporaryDirectory() as temporary:
            bundle = self._write_phase12_bundle(Path(temporary))
            loaded = phase13.load_phase12_bundle(bundle, expected_sample_count=4, expected_resolution=(8, 8))
            self.assertEqual(loaded.prediction.sample_ids, ("sample_0", "sample_1", "sample_2", "sample_3"))
            self.assertEqual(loaded.prediction.probability_maps.dtype, np.float16)
            self.assertEqual(loaded.prediction.prediction_masks.dtype, np.bool_)
            self.assertEqual(loaded.prediction.mask_shape, (8, 8))
            self.assertTrue(loaded.source_inventory_before)

    def test_full_synthetic_bundle_html_and_overwrite_prevention(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            phase12_dir = self._write_phase12_bundle(root)
            output = root / "uncertainty_analysis_v1"
            created = phase13.run_analysis(self._args(phase12_dir, output), expected_sample_count=4, expected_resolution=(8, 8))
            self.assertEqual(created, output.resolve())
            required = {
                "uncertainty_config.json", "uncertainty_summary.json", "per_image_uncertainty.csv", "classwise_uncertainty.csv", "sizewise_uncertainty.csv", "class_size_uncertainty.csv", "calibration_metrics.csv", "calibration_bins.csv", "uncertainty_performance_correlations.csv", "risk_coverage.csv", "error_detection_metrics.csv", "gallery_manifest.csv", "evaluation_integrity_checks.json", "uncertainty_report.html", "figures", "galleries", "web_assets",
            }
            self.assertEqual({path.name for path in output.iterdir()}, required)
            figures = list((output / "figures").glob("*.png"))
            self.assertEqual(len(figures), 16)
            self.assertTrue((output / "web_assets" / "asset_manifest.json").is_file())
            self.assertNotIn("test_predictions.npz", {path.name for path in output.rglob("*")})
            report = (output / "uncertainty_report.html").read_text(encoding="utf-8")
            self.assertIn("Phase 13 Segmentation Uncertainty", report)
            self.assertIn("figures/predictive_entropy_distribution.png", report)
            with self.assertRaises(phase13.SegmentationUncertaintyError):
                phase13.run_analysis(self._args(phase12_dir, output), expected_sample_count=4, expected_resolution=(8, 8))
            before = phase13._bundle_non_report_inventory(output)
            phase13.regenerate_report(output)
            after = phase13._bundle_non_report_inventory(output)
            self.assertEqual(before, after)

    def test_invalid_prediction_range_is_rejected(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = self._write_phase12_bundle(root)
            npz_path = bundle / "predictions" / "test_predictions.npz"
            with np.load(npz_path, allow_pickle=False) as archive:
                arrays = {key: np.array(archive[key], copy=True) for key in archive.files}
            arrays["probability_maps"][0, 0, 0] = np.float16(1.5)
            np.savez_compressed(npz_path, **arrays)
            with self.assertRaises(phase13.SegmentationUncertaintyError):
                phase13.load_phase12_bundle(bundle, expected_sample_count=4, expected_resolution=(8, 8))


if __name__ == "__main__":
    unittest.main()
