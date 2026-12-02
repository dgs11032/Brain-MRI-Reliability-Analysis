"""Offline contract tests for Phase 12 Final Segmentation Test Evaluation.

These tests use synthetic masks, manifests, and report assets only. They do not
open the repository's MRI pairs, load the S06 checkpoint, use CUDA, or execute
real Test inference.
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import final_segmentation_selection as phase119
import phase12_final_segmentation_test as phase12
import generate_segmentation_eda as eda


class Phase12ConfigAndIntegrityTests(unittest.TestCase):
    def _config(self, root: Path, *, threshold: float = 0.50) -> Path:
        checkpoint = root / "best_model.pt"
        checkpoint.write_bytes(b"synthetic-checkpoint")
        fingerprint = phase12._fingerprint(checkpoint, "synthetic checkpoint")
        manifest_fingerprints = {
            name: {"path": f"reports/segmentation/final_manifest_v1/{name}.csv", "sha256": "a" * 64, "size_bytes": 1}
            for name in ("active_manifest", "final_manifest", "exclusions", "manifest_summary")
        }
        preprocessing = {
            "image_mode": "grayscale",
            "image_resize": {"size": [256, 256], "interpolation": "bilinear"},
            "mask_resize": {"size": [256, 256], "interpolation": "nearest_neighbor"},
            "mask_binarization": "mask > 0",
            "validation_augmentation": "none",
            "metric_output_resolution": 256,
            "model_input_resolution": [256, 256],
        }
        config = {
            "schema_version": "1.0",
            "phase": "Phase 11.9",
            "report_version": phase12.FINAL_SELECTION_REPORT_VERSION,
            "selected_model_id": "S06",
            "model_architecture": "resnet34_unet",
            "sampling_policy": "class_balanced_inverse_frequency",
            "loss_name": "bce_dice",
            "checkpoint_path": str(checkpoint),
            "checkpoint_fingerprint": fingerprint,
            "manifest_fingerprint": manifest_fingerprints,
            "selected_threshold": threshold,
            "input_resolution": [256, 256],
            "metric_output_resolution": 256,
            "preprocessing_config": preprocessing,
            "model_parameter_counts": {"total": 10, "trainable": 10, "non_trainable": 0},
            "test_evaluation_performed": False,
            "validation_metrics": {
                "mean_dice": 0.8,
                "mean_iou": 0.7,
                "precision": 0.8,
                "recall": 0.8,
                "specificity": 0.99,
                "pixel_accuracy": 0.99,
                "class_macro_dice": 0.8,
                "worst_class_dice": 0.7,
                "class_dice_gap": 0.2,
                "empty_prediction_rate": 0.0,
                "classwise": {
                    name: {
                        "mean_dice": 0.8,
                        "mean_iou": 0.7,
                        "mean_precision": 0.8,
                        "mean_recall": 0.8,
                        "mean_specificity": 0.99,
                        "mean_pixel_accuracy": 0.99,
                        "empty_prediction_rate": 0.0,
                    }
                    for name in phase12.CLASS_NAMES
                },
            },
        }
        path = root / "final_model_config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    def test_final_model_configuration_loading_and_zero_non_trainable(self) -> None:
        with TemporaryDirectory() as temporary:
            config_path = self._config(Path(temporary))
            loaded = phase12.load_final_model_config(config_path)
            self.assertEqual(loaded["selected_model_id"], "S06")
            self.assertEqual(loaded["selected_threshold"], 0.50)
            self.assertEqual(loaded["_validated_parameter_counts"]["non_trainable"], 0)

    def test_fixed_threshold_rejects_any_test_override(self) -> None:
        self.assertEqual(phase12.enforce_locked_threshold(0.50), 0.50)
        with self.assertRaises(phase12.FinalTestEvaluationError):
            phase12.enforce_locked_threshold(0.55)

    def test_checkpoint_fingerprint_mismatch_is_rejected(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint")
            expected = phase12._fingerprint(checkpoint, "checkpoint")
            checkpoint.write_bytes(b"tampered")
            with self.assertRaises(phase12.FinalTestEvaluationError):
                phase12.verify_checkpoint_fingerprint(checkpoint, expected)

    def test_phase119_s03_s06_inference_time_contract_and_non_trainable_regression(self) -> None:
        row = {
            "experiment_id": "S00",
            "model_name": "resnet34_unet",
            "input_resolution": "256",
            "metric_output_resolution": "256",
            "mean_dice": "0.7",
            "mean_iou": "0.6",
            "class_macro_dice": "0.69",
            "worst_class_dice": "0.6",
            "class_dice_gap": "0.15",
            "empty_prediction_rate": "0.01",
            "precision": "0.8",
            "recall": "0.75",
            "specificity": "0.98",
            "pixel_accuracy": "0.99",
            "glioma_dice": "0.65",
        }
        normalized = phase119._normalize_comparison_model(row, "synthetic S00 row")
        self.assertIsNone(normalized["validation_inference_time_seconds"])
        s03 = dict(row)
        s03["experiment_id"] = "S03"
        with self.assertRaises(phase119.FinalSelectionError):
            phase119._normalize_comparison_model(s03, "synthetic S03 row")
        self.assertEqual(phase119._nonnegative_int(0, "non_trainable"), 0)


class Phase12ManifestAndMetricTests(unittest.TestCase):
    @staticmethod
    def _manifest_row(sample_id: str, split: str, class_label: str, foreground_pixels: int = 1) -> dict[str, object]:
        return {
            "sample_id": sample_id,
            "class_label": class_label,
            "split": split,
            "width": 4,
            "height": 4,
            "foreground_pixels": foreground_pixels,
            "foreground_fraction": foreground_pixels / 16,
            "segmentation_image_path": f"Test/{sample_id}.png",
            "segmentation_mask_path": f"Test/{sample_id}_mask.png",
        }

    def _manifest(self, root: Path) -> Path:
        manifest = root / "final_manifest_v1"
        manifest.mkdir()
        fields = list(eda.REQUIRED_MANIFEST_COLUMNS)
        rows = [
            self._manifest_row("z_test", "Test", "glioma_tumor"),
            self._manifest_row("train", "Train", "meningioma_tumor"),
            self._manifest_row("a_test", "Test", "pituitary_tumor"),
        ]
        with (manifest / eda.ACTIVE_MANIFEST_FILENAME).open("w", encoding="utf-8", newline="") as sink:
            writer = csv.DictWriter(sink, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with (manifest / eda.FINAL_MANIFEST_FILENAME).open("w", encoding="utf-8", newline="") as sink:
            writer = csv.DictWriter(sink, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with (manifest / eda.EXCLUSIONS_FILENAME).open("w", encoding="utf-8", newline="") as sink:
            writer = csv.DictWriter(sink, fieldnames=["reason"])
            writer.writeheader()
            writer.writerow({"reason": "synthetic"})
        (manifest / eda.MANIFEST_SUMMARY_FILENAME).write_text("{}", encoding="utf-8")
        return manifest

    def test_test_only_sample_selection_is_sorted_and_train_size_bins_are_reused(self) -> None:
        with TemporaryDirectory() as temporary:
            manifest = self._manifest(Path(temporary))
            context = phase12.load_manifest_context(manifest)
            self.assertEqual(context.test_ids, ("a_test", "z_test"))
            self.assertEqual(context.split_counts["Excluded"], 1)
            self.assertEqual(context.size_bin_definition["definition_scope"], "Train_only")

    def test_manifest_fingerprint_mismatch_is_rejected(self) -> None:
        with TemporaryDirectory() as temporary:
            manifest = self._manifest(Path(temporary))
            fake = {name: {"path": "wrong", "sha256": "a" * 64, "size_bytes": 1} for name in ("active_manifest", "final_manifest", "exclusions", "manifest_summary")}
            with self.assertRaises(phase12.FinalTestEvaluationError):
                phase12.load_manifest_context(manifest, expected_fingerprints=fake)

    def test_metric_empty_masks_and_boundary_undefined_policy(self) -> None:
        empty = np.zeros((4, 4), dtype=np.float32)
        both_empty = phase12.compute_pixel_metrics(empty, empty)
        self.assertEqual(both_empty["dice"], 1.0)
        self.assertEqual(both_empty["iou"], 1.0)
        self.assertEqual(both_empty["precision"], 1.0)
        self.assertTrue(both_empty["empty_prediction"])
        false_positive = phase12.compute_pixel_metrics(np.ones((4, 4), dtype=np.float32), empty)
        self.assertEqual(false_positive["dice"], 0.0)
        self.assertEqual(false_positive["recall"], 0.0)
        boundary = phase12.compute_boundary_metrics(empty, empty)
        self.assertIsNone(boundary["hd95"])
        self.assertIsNone(boundary["assd"])
        self.assertEqual(boundary["boundary_f1"], 1.0)
        square = np.zeros((8, 8), dtype=bool)
        square[2:6, 2:6] = True
        defined = phase12.compute_boundary_metrics(square, square)
        self.assertEqual(defined["hd95"], 0.0)
        self.assertEqual(defined["assd"], 0.0)
        self.assertEqual(defined["boundary_f1"], 1.0)

    def test_bootstrap_is_reproducible(self) -> None:
        values = [0.1, 0.4, 0.8, 0.9]
        first = phase12.bootstrap_confidence_interval(values, repetitions=2000, seed=123)
        second = phase12.bootstrap_confidence_interval(values, repetitions=2000, seed=123)
        self.assertEqual(first, second)
        self.assertEqual(first["repetitions"], 2000)
        self.assertEqual(first["bootstrap_unit"], "Test image")


class Phase12ArtifactAndReportTests(unittest.TestCase):
    def _cases(self) -> list[phase12.TestCase]:
        cases: list[phase12.TestCase] = []
        for index, class_label in enumerate(phase12.CLASS_NAMES):
            sample = eda.ActiveSample(
                sample_id=f"sample_{index}", class_label=class_label, split="Test", width=256, height=256,
                foreground_pixels=16, foreground_fraction=16 / (256 * 256), image_path="x", mask_path="y",
            )
            target = np.zeros((256, 256), dtype=bool)
            target[100:104, 100:104] = True
            probability = np.zeros((256, 256), dtype=np.float32)
            probability[100:104, 100:104] = 0.9
            if index == 1:
                probability[0:2, 0:2] = 0.9
            metrics = phase12.compute_pixel_metrics(probability, target)
            prediction = probability >= 0.5
            boundary = phase12.compute_boundary_metrics(target, prediction)
            boundary["boundary_failure"] = False
            boundary["boundary_failure_rule"] = "synthetic"
            cases.append(phase12.TestCase(sample, "small", np.zeros((256, 256), dtype=np.uint8), target, probability, prediction, metrics, boundary))
        return cases

    def test_prediction_artifact_generation_is_compact_and_id_linked(self) -> None:
        with TemporaryDirectory() as temporary:
            cases = self._cases()
            metadata = phase12.write_prediction_artifact(cases, Path(temporary) / "predictions")
            self.assertEqual(metadata["sample_count"], 3)
            self.assertEqual(metadata["probability_maps"]["dtype"], "float16")
            self.assertEqual(metadata["prediction_masks"]["encoding"], "numpy.packbits")
            self.assertTrue((Path(temporary) / "predictions" / "test_predictions.npz").is_file())
            self.assertTrue((Path(temporary) / "predictions" / "prediction_metadata.json").is_file())

    def test_report_only_regeneration_embeds_png_and_preserves_other_artifacts(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "figures").mkdir()
            Image.new("RGB", (8, 8), color=(20, 40, 60)).save(root / "figures" / "overall.png", format="PNG")
            (root / "figures" / "overall.svg").write_text("<svg></svg>", encoding="utf-8")
            summary = {
                "report_version": phase12.REPORT_VERSION,
                "status": "completed_test_evaluation",
                "integrity_checks_pass": True,
                "selected_model_id": "S06",
                "selected_threshold": 0.5,
                "test_sample_count": 1,
                "overall_metrics": {"mean_dice": 0.5, "mean_iou": 0.4, "precision": 0.6, "recall": 0.7, "class_macro_dice": 0.5, "worst_class_dice": 0.5, "empty_prediction_rate": 0.0},
                "classwise_metrics": [], "figures": ["figures/overall.png", "figures/overall.svg"], "galleries": [],
                "known_limitations": ["synthetic"], "evaluation_integrity_checks": {},
            }
            (root / "final_test_summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (root / "final_test_config.json").write_text(json.dumps({"report_version": phase12.REPORT_VERSION}), encoding="utf-8")
            (root / "evaluation_integrity_checks.json").write_text(json.dumps({"overall_pass": True}), encoding="utf-8")
            original_summary = (root / "final_test_summary.json").read_bytes()
            report = phase12.regenerate_report(root)
            page = report.read_text(encoding="utf-8")
            self.assertIn("data:image/png;base64,", page)
            self.assertIn("Phase 12 Final Segmentation Test Evaluation", page)
            self.assertEqual((root / "final_test_summary.json").read_bytes(), original_summary)

    def test_existing_output_is_not_overwritten(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "existing"
            output.mkdir()
            with self.assertRaises(phase12.FinalTestEvaluationError):
                phase12._safe_output_path(output, existing=False)


if __name__ == "__main__":
    unittest.main()
