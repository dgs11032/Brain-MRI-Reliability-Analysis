"""Focused offline tests for the Phase 08 baseline intelligence dashboard helpers."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageOps

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import generate_baseline_intelligence as intelligence
import generate_near_duplicate_review as near_review


class BaselineIntelligenceTests(unittest.TestCase):
    """Exercise validation-only math, input gates, source safety, and HTML embedding."""

    def make_source(self, directory: Path, logical_path: str) -> Path:
        data_root = directory / "data" / "raw" / "classification"
        image_path = data_root.joinpath(*Path(logical_path).parts)
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (48, 36), color=(50, 110, 150)).save(image_path, format="JPEG")
        return data_root

    @staticmethod
    def sample(path: str, class_index: int = 0) -> intelligence.ApprovedValidationSample:
        return intelligence.ApprovedValidationSample(
            canonical_source_path=path,
            class_name=intelligence.INDEX_TO_CLASS[class_index],
            class_index=class_index,
            exact_group_id=f"group_{class_index}",
            pixel_sha256="a" * 64,
        )

    @staticmethod
    def raw_prediction_row(
        path: str,
        *,
        true_index: int = 0,
        predicted_index: int = 0,
        probabilities: tuple[float, float, float, float] = (0.7, 0.1, 0.1, 0.1),
    ) -> dict[str, object]:
        row: dict[str, object] = {
            "canonical_source_path": path,
            "true_class_name": intelligence.INDEX_TO_CLASS[true_index],
            "true_class_index": true_index,
            "predicted_class_name": intelligence.INDEX_TO_CLASS[predicted_index],
            "predicted_class_index": predicted_index,
            "is_correct": true_index == predicted_index,
        }
        for index, class_name in intelligence.INDEX_TO_CLASS.items():
            row[f"probability_{index}_{class_name}"] = probabilities[index]
        return row

    def validate_one_prediction(
        self,
        directory: Path,
        *,
        row: dict[str, object] | None = None,
        logical_path: str = "Training/glioma_tumor/case_01.jpg",
    ) -> list[dict[str, object]]:
        data_root = self.make_source(directory, logical_path)
        sample = self.sample(logical_path)
        return intelligence.validate_prediction_rows(
            [row or self.raw_prediction_row(logical_path)],
            {logical_path: sample},
            data_root,
            expected_validation_sample_count=1,
        )

    def test_prediction_csv_schema_requires_exact_baseline_columns(self) -> None:
        """A missing or reordered CSV column fails before any report logic runs."""
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "validation_predictions.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(intelligence.PREDICTION_FIELDS[:-1]))
                writer.writeheader()
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                intelligence.read_validation_predictions(path)

    def test_approved_validation_membership_and_complete_coverage_are_enforced(self) -> None:
        """A prediction outside the approved Validation manifest cannot enter analysis."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            logical_path = "Training/glioma_tumor/case_01.jpg"
            data_root = self.make_source(directory, logical_path)
            sample = self.sample(logical_path)
            unapproved = self.raw_prediction_row("Testing/glioma_tumor/not_approved.jpg")
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                intelligence.validate_prediction_rows(
                    [unapproved],
                    {logical_path: sample},
                    data_root,
                    expected_validation_sample_count=1,
                )

            valid = self.raw_prediction_row(logical_path)
            records = intelligence.validate_prediction_rows(
                [valid],
                {logical_path: sample},
                data_root,
                expected_validation_sample_count=1,
            )
            self.assertEqual(len(records), 1)
            self.assertTrue(records[0]["is_correct"])
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                intelligence.validate_prediction_rows(
                    [valid, valid],
                    {logical_path: sample},
                    data_root,
                    expected_validation_sample_count=1,
                )

    def test_probability_validation_rejects_bad_sums_nonfinite_values_and_wrong_argmax(self) -> None:
        """Stored probabilities must be finite, normalized, and agree with hard predictions."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            logical_path = "Training/glioma_tumor/case_01.jpg"
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                self.validate_one_prediction(
                    directory,
                    row=self.raw_prediction_row(logical_path, probabilities=(0.6, 0.1, 0.1, 0.1)),
                    logical_path=logical_path,
                )
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            logical_path = "Training/glioma_tumor/case_01.jpg"
            nonfinite = self.raw_prediction_row(logical_path)
            nonfinite["probability_0_glioma_tumor"] = "nan"
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                self.validate_one_prediction(directory, row=nonfinite, logical_path=logical_path)
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            logical_path = "Training/glioma_tumor/case_01.jpg"
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                self.validate_one_prediction(
                    directory,
                    row=self.raw_prediction_row(
                        logical_path,
                        true_index=0,
                        predicted_index=1,
                        probabilities=(0.0, 0.8, 0.1, 0.1),
                    ),
                    logical_path=logical_path,
                )
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            logical_path = "Training/glioma_tumor/case_01.jpg"
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                self.validate_one_prediction(
                    directory,
                    row=self.raw_prediction_row(
                        logical_path,
                        predicted_index=1,
                        probabilities=(0.7, 0.1, 0.1, 0.1),
                    ),
                    logical_path=logical_path,
                )

    def test_confidence_margin_and_entropy_calculations_use_natural_logs(self) -> None:
        """Derived uncertainty fields match their documented probability definitions."""
        features = intelligence.calculate_prediction_features((0.7, 0.2, 0.1, 0.0))
        expected_entropy = -(0.7 * math.log(0.7) + 0.2 * math.log(0.2) + 0.1 * math.log(0.1))
        self.assertEqual(features["predicted_index_from_argmax"], 0)
        self.assertAlmostEqual(features["max_softmax_probability"], 0.7)
        self.assertAlmostEqual(features["top_2_probability_margin"], 0.5)
        self.assertAlmostEqual(features["prediction_entropy_nats"], expected_entropy)
        self.assertAlmostEqual(features["normalized_prediction_entropy"], expected_entropy / math.log(4))

    def test_calibration_metrics_use_15_equal_width_bins_and_documented_formulas(self) -> None:
        """ECE, MCE, Brier score, and NLL are computed from probabilities without fitting scaling."""
        records = [
            {
                "max_softmax_probability": 0.8,
                "is_correct": True,
                "probabilities": [0.8, 0.1, 0.05, 0.05],
                "true_class_index": 0,
            },
            {
                "max_softmax_probability": 0.7,
                "is_correct": False,
                "probabilities": [0.7, 0.1, 0.1, 0.1],
                "true_class_index": 1,
            },
        ]
        metrics = intelligence.compute_calibration_metrics(records)
        self.assertEqual(metrics["bin_count"], 15)
        self.assertEqual(len(metrics["top_label_bins"]), 15)
        self.assertAlmostEqual(metrics["top_label_ece"], 0.45)
        self.assertAlmostEqual(metrics["maximum_calibration_error"], 0.7)
        self.assertAlmostEqual(metrics["multiclass_brier_score"], (0.055 + 1.32) / 2)
        self.assertAlmostEqual(metrics["negative_log_likelihood"], (-math.log(0.8) - math.log(0.1)) / 2)
        self.assertEqual(sum(row["sample_count"] == 0 for row in metrics["top_label_bins"]), 13)

    def test_binary_tumor_confusion_matrix_uses_derived_hard_predictions(self) -> None:
        """Derived tumor metrics expose every confusion count and binary summary measure."""
        metrics = intelligence.binary_confusion_matrix(
            [True, True, False, False],
            [True, False, True, False],
        )
        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["true_negative"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        for field in ("sensitivity", "specificity", "precision", "negative_predictive_value", "binary_f1", "binary_accuracy"):
            self.assertAlmostEqual(metrics[field], 0.5)

    def test_selective_prediction_curve_groups_tied_confidences_consistently(self) -> None:
        """A tied threshold retains its full score group and AURC uses the documented trapezoid rule."""
        records = [
            {"canonical_source_path": "a.jpg", "max_softmax_probability": 0.9, "is_correct": True},
            {"canonical_source_path": "b.jpg", "max_softmax_probability": 0.9, "is_correct": False},
            {"canonical_source_path": "c.jpg", "max_softmax_probability": 0.6, "is_correct": True},
            {"canonical_source_path": "d.jpg", "max_softmax_probability": 0.6, "is_correct": False},
        ]
        result = intelligence.compute_selective_prediction_curve(records)
        self.assertEqual(len(result["rows"]), 2)
        self.assertEqual(result["rows"][0]["tie_group_size"], 2)
        self.assertEqual(result["rows"][0]["retained_sample_count"], 2)
        self.assertAlmostEqual(result["rows"][0]["coverage"], 0.5)
        self.assertAlmostEqual(result["rows"][0]["retained_error_rate"], 0.5)
        self.assertEqual(result["rows"][1]["retained_sample_count"], 4)
        self.assertAlmostEqual(result["aurc"], 0.375)

    def test_source_path_safety_rejects_traversal_and_symlink_components(self) -> None:
        """No dashboard image path can traverse out of the raw image root."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            logical_path = "Training/glioma_tumor/case_01.jpg"
            data_root = self.make_source(directory, logical_path)
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                intelligence.resolve_raw_image_path(data_root, "../outside.jpg", 2)
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                intelligence.resolve_raw_image_path(data_root, "/tmp/outside.jpg", 2)
            outside = directory / "outside.jpg"
            Image.new("RGB", (10, 10), color="red").save(outside, format="JPEG")
            link = data_root / "Training" / "glioma_tumor" / "linked.jpg"
            link.symlink_to(outside)
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                intelligence.resolve_raw_image_path(data_root, "Training/glioma_tumor/linked.jpg", 2)

    def test_rendered_html_embeds_assets_and_uses_an_inert_payload(self) -> None:
        """The standalone viewer gets data URIs and DOM rendering without external chart/image requests."""
        record = {
            **self.raw_prediction_row("Training/glioma_tumor/case_01.jpg"),
            "probabilities": [0.7, 0.1, 0.1, 0.1],
            "max_softmax_probability": 0.7,
            "top_2_probability_margin": 0.6,
            "prediction_entropy_nats": 0.94,
            "normalized_prediction_entropy": 0.94 / math.log(4),
            "true_class_probability": 0.7,
            "confusion_pair": "glioma_tumor -> glioma_tumor",
            "actual_tumor_present": True,
            "predicted_tumor_present": True,
            "tumor_false_negative": False,
            "tumor_false_positive": False,
            "is_high_confidence_error": False,
            "is_low_confidence_correct": False,
        }
        sample = self.sample(record["canonical_source_path"])
        approved = intelligence.ApprovedManifest(
            approval_dir=Path("/tmp/approval"),
            approval_record_path=Path("/tmp/approval/approval_record.json"),
            approved_manifest_path=Path("/tmp/approval/approved_final_split_manifest.csv"),
            validation_samples={record["canonical_source_path"]: sample},
            bucket_counts=intelligence.EXPECTED_BUCKET_COUNTS,
            final_assignment_fingerprint="f" * 64,
            approval_record={"approval_version": "test", "approval_status": "test"},
            metadata={},
        )
        inputs = intelligence.ValidatedInputs(
            training_dir=Path("/tmp/training"),
            output_dir=Path("/tmp/training/intelligence_v1"),
            data_root=Path("/tmp/data"),
            approved_manifest=approved,
            history=tuple(),
            training_config={},
            training_summary={"epochs_requested": 1, "epochs_completed": 1},
            prediction_records=(record,),
            input_fingerprints={},
            validation_source_snapshot={},
        )
        bins = intelligence.top_label_calibration_bins([0.7], [True])
        class_metrics = [
            {
                "class_name": name,
                "class_index": index,
                "support": 1 if index == 0 else 0,
                "predicted_count": 1 if index == 0 else 0,
                "true_positive": 1 if index == 0 else 0,
                "false_positive": 0,
                "false_negative": 0,
                "true_negative": 0,
                "precision": 1.0 if index == 0 else 0.0,
                "recall": 1.0 if index == 0 else 0.0,
                "f1": 1.0 if index == 0 else 0.0,
                "roc_auc": 1.0,
                "average_precision": 1.0,
            }
            for index, name in enumerate(intelligence.CLASS_NAMES)
        ]
        analysis = {
            "classification": {"accuracy": 1.0, "macro_f1": 0.25, "balanced_accuracy": 0.25, "correct_predictions": 1, "incorrect_predictions": 0, "sample_count": 1, "confusion_matrix": [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]},
            "class_metrics": class_metrics,
            "validation_loss": 0.1,
            "confidence": {"high_confidence_threshold": 0.9, "high_confidence_error_count": 0, "high_confidence_error_rate_among_all_errors": 0.0, "low_confidence_correct_count": 0, "threshold_analysis": [{"threshold": 0.5, "retained_sample_count": 1, "retained_error_count": 0, "retained_error_rate": 0.0}]},
            "calibration": {"bin_count": 15, "top_label_ece": 0.3, "maximum_calibration_error": 0.3, "multiclass_brier_score": 0.12, "negative_log_likelihood": 0.35, "top_label_bins": bins},
            "selective": {"aurc": 0.0, "integration_method": "test", "rows": [{"confidence_threshold": 0.7, "retained_sample_count": 1, "rejected_sample_count": 0, "coverage": 1.0, "retained_correct_count": 1, "retained_error_count": 0, "retained_accuracy": 1.0, "retained_error_rate": 0.0, "tie_group_size": 1, "threshold_comparison": ">="}]},
            "roc_pr": {"macro_roc_auc": 1.0, "macro_average_precision": 1.0},
            "tumor": {"sensitivity": 1.0, "specificity": 0.0, "precision": 1.0, "negative_predictive_value": 0.0, "binary_f1": 1.0, "binary_accuracy": 1.0, "false_negative": 0, "false_positive": 0, "confusion_matrix": [[0, 0], [0, 1]]},
            "best_epoch": 1,
            "early_stopping": {"patience": 5, "stopped_early": False, "best_epoch": 1, "best_validation_macro_f1": 0.25},
        }
        assets = {
            "figures": {reference: {"status": "embedded", "data_uri": "data:image/png;base64,AA=="} for reference in intelligence.FIGURE_REFERENCES},
            "images": {record["canonical_source_path"]: {"status": "embedded", "data_uri": "data:image/jpeg;base64,AA=="}},
            "metrics": {"thumbnail_limits": {}, "max_total_bytes": 1_000_000},
        }
        args = SimpleNamespace(high_confidence_threshold=0.9, low_confidence_correct_threshold=0.6, page_size=24)
        page = intelligence.render_dashboard_html(inputs, analysis, assets, args)
        self.assertIn('id="baseline-intelligence-data"', page)
        self.assertIn("data:image/jpeg;base64,AA==", page)
        self.assertIn("data:image/png;base64,AA==", page)
        self.assertIn("loading = 'lazy'", page)
        self.assertNotIn("innerHTML", page)
        self.assertNotIn("https://", page)
        with TemporaryDirectory() as temporary_directory:
            html_path = Path(temporary_directory) / "baseline_intelligence.html"
            html_path.write_text(page, encoding="utf-8")
            payload = near_review.read_embedded_dashboard_payload(html_path, "baseline-intelligence-data")
        self.assertEqual(payload["predictions"][0]["canonical_source_path"], record["canonical_source_path"])
        self.assertEqual(payload["embeddedImages"][record["canonical_source_path"]]["status"], "embedded")

class BaselineIntelligenceFigureTests(unittest.TestCase):
    """Confirm the complete required chart set can be rendered from stored-style predictions."""

    def test_creates_every_required_publication_chart(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            data_root = directory / "data" / "raw" / "classification"
            samples: dict[str, intelligence.ApprovedValidationSample] = {}
            rows: list[dict[str, object]] = []
            probabilities = (
                (0.25, 0.60, 0.10, 0.05),
                (0.05, 0.80, 0.10, 0.05),
                (0.05, 0.05, 0.85, 0.05),
                (0.05, 0.05, 0.10, 0.80),
            )
            predicted = (1, 1, 2, 3)
            for index, class_name in enumerate(intelligence.CLASS_NAMES):
                logical_path = f"Training/{class_name}/case_{index}.jpg"
                target = data_root.joinpath(*Path(logical_path).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 48), color=(30 + index * 20, 90, 140)).save(target, format="JPEG")
                samples[logical_path] = intelligence.ApprovedValidationSample(
                    canonical_source_path=logical_path,
                    class_name=class_name,
                    class_index=index,
                    exact_group_id=f"g_{index}",
                    pixel_sha256=(str(index) * 64),
                )
                row: dict[str, object] = {
                    "canonical_source_path": logical_path,
                    "true_class_name": class_name,
                    "true_class_index": index,
                    "predicted_class_name": intelligence.INDEX_TO_CLASS[predicted[index]],
                    "predicted_class_index": predicted[index],
                    "is_correct": index == predicted[index],
                }
                for probability_index, probability_class in intelligence.INDEX_TO_CLASS.items():
                    row[f"probability_{probability_index}_{probability_class}"] = probabilities[index][probability_index]
                rows.append(row)
            records = intelligence.validate_prediction_rows(
                rows,
                samples,
                data_root,
                expected_validation_sample_count=4,
            )
            classification = intelligence.compute_classification_metrics(records)
            roc_pr = intelligence.compute_roc_pr_metrics(records)
            analysis = {
                "classification": classification,
                "class_metrics": intelligence.merge_class_and_roc_metrics(classification["class_metrics"], roc_pr),
                "confidence": intelligence.compute_confidence_analysis(records, 0.9),
                "calibration": intelligence.compute_calibration_metrics(records),
                "selective": intelligence.compute_selective_prediction_curve(records),
                "roc_pr": roc_pr,
                "tumor": intelligence.compute_tumor_presence_metrics(records),
                "best_epoch": 1,
                "early_stopping": {"patience": 5, "stopped_early": True, "best_epoch": 1, "best_validation_macro_f1": classification["macro_f1"]},
                "validation_loss": 0.5,
            }
            approved = intelligence.ApprovedManifest(
                approval_dir=directory / "approval",
                approval_record_path=directory / "approval" / "approval_record.json",
                approved_manifest_path=directory / "approval" / "approved_final_split_manifest.csv",
                validation_samples=samples,
                bucket_counts={},
                final_assignment_fingerprint="f" * 64,
                approval_record={},
                metadata={},
            )
            history = (
                {"epoch": 1, "train_loss": 0.5, "train_accuracy": 0.75, "train_macro_f1": 0.7, "validation_loss": 0.5, "validation_accuracy": classification["accuracy"], "validation_macro_f1": classification["macro_f1"], "learning_rate": 0.0001, "epoch_duration_seconds": 1.0, "peak_gpu_memory_mb": 100.0},
                {"epoch": 2, "train_loss": 0.4, "train_accuracy": 0.9, "train_macro_f1": 0.88, "validation_loss": 0.7, "validation_accuracy": 0.75, "validation_macro_f1": 0.7, "learning_rate": 0.0001, "epoch_duration_seconds": 1.0, "peak_gpu_memory_mb": 110.0},
            )
            inputs = intelligence.ValidatedInputs(
                training_dir=directory / "training",
                output_dir=directory / "training" / "intelligence_v1",
                data_root=data_root,
                approved_manifest=approved,
                history=history,
                training_config={},
                training_summary={},
                prediction_records=tuple(records),
                input_fingerprints={},
                validation_source_snapshot={},
            )
            figures = directory / "figures"
            intelligence.create_all_figures(figures, inputs, analysis)
            expected_names = {
                "training_loss_curves.png", "training_accuracy_curves.png", "training_macro_f1_curves.png", "generalization_gap.png",
                "class_support_distribution.png", "class_metrics.png", "confusion_matrix_raw.png", "confusion_matrix_row_normalized.png",
                "confidence_distributions.png", "confidence_boxplot.png", "entropy_distribution.png", "margin_distribution.png",
                "confidence_vs_entropy.png", "confidence_vs_margin.png", "high_confidence_error_threshold_analysis.png",
                "reliability_diagram.png", "calibration_confidence_histogram.png", "classwise_reliability_diagrams.png",
                "risk_coverage_curve.png", "accuracy_coverage_curve.png", "confidence_threshold_retained_samples.png", "confidence_threshold_error_rate.png",
                "roc_curves.png", "precision_recall_curves.png", "tumor_presence_confusion_matrix.png",
            }
            self.assertEqual({path.name for path in figures.iterdir()}, expected_names)


class BaselineIntelligenceSafetyTests(unittest.TestCase):
    """Exercise source-identity and publication controls beyond mathematical helpers."""

    def test_source_snapshot_rejects_replaced_approved_validation_image(self) -> None:
        """A new in-root image with a stale frozen pixel hash fails closed."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            data_root = directory / "data" / "raw" / "classification"
            logical_path = "Training/glioma_tumor/case.jpg"
            image_path = data_root.joinpath(*Path(logical_path).parts)
            image_path.parent.mkdir(parents=True)
            Image.new("RGB", (32, 24), color=(10, 80, 130)).save(image_path, format="JPEG")
            with Image.open(image_path) as opened:
                image = ImageOps.exif_transpose(opened)
                image.load()
                original_hash = intelligence.planner.decoded_pixel_sha256(image)
            sample = intelligence.ApprovedValidationSample(
                canonical_source_path=logical_path,
                class_name="glioma_tumor",
                class_index=0,
                exact_group_id="group_a",
                pixel_sha256=original_hash,
            )
            records = [{"canonical_source_path": logical_path}]
            snapshot = intelligence.validation_source_snapshot(data_root, records, {logical_path: sample})
            self.assertTrue(snapshot["decoded_pixel_hashes_verified"])
            Image.new("RGB", (32, 24), color=(200, 30, 20)).save(image_path, format="JPEG")
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                intelligence.validation_source_snapshot(data_root, records, {logical_path: sample})

    def test_create_only_publication_never_replaces_an_existing_bundle(self) -> None:
        """A completed dashboard output remains untouched when a second publish is attempted."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            first_staging = directory / "first"
            first_staging.mkdir()
            (first_staging / "report.txt").write_text("first", encoding="utf-8")
            output = directory / "intelligence_v1"
            intelligence.publish_staged_bundle(first_staging, output)
            self.assertEqual((output / "report.txt").read_text(encoding="utf-8"), "first")
            second_staging = directory / "second"
            second_staging.mkdir()
            (second_staging / "report.txt").write_text("second", encoding="utf-8")
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                intelligence.publish_staged_bundle(second_staging, output)
            self.assertEqual((output / "report.txt").read_text(encoding="utf-8"), "first")

    def test_custom_high_confidence_threshold_is_present_in_threshold_analysis(self) -> None:
        """The configured high-confidence threshold has matching chart/sidecar statistics."""
        records = [
            {"max_softmax_probability": 0.95, "is_correct": False, "is_low_confidence_correct": False, "prediction_entropy_nats": 0.2, "top_2_probability_margin": 0.8},
            {"max_softmax_probability": 0.80, "is_correct": True, "is_low_confidence_correct": False, "prediction_entropy_nats": 0.5, "top_2_probability_margin": 0.5},
        ]
        analysis = intelligence.compute_confidence_analysis(records, 0.93)
        thresholds = {row["threshold"] for row in analysis["threshold_analysis"]}
        self.assertIn(0.93, thresholds)
        selected = next(row for row in analysis["threshold_analysis"] if row["threshold"] == 0.93)
        self.assertEqual(selected["retained_sample_count"], 1)
        self.assertEqual(selected["retained_error_count"], 1)

    def test_phase08_default_paths_target_the_declared_versioned_training_run(self) -> None:
        """Phase 08 defaults intentionally consume the user-declared resnet18_baseline_v1 run."""
        self.assertEqual(
            intelligence.DEFAULT_TRAINING_DIR,
            intelligence.REPORTS_DIR / "training" / "resnet18_baseline_v1",
        )
        self.assertEqual(
            intelligence.DEFAULT_OUTPUT_DIR,
            intelligence.DEFAULT_TRAINING_DIR / "intelligence_v1",
        )

    def test_build_analysis_rejects_loss_that_disagrees_with_stored_probabilities(self) -> None:
        """The displayed validation loss cannot contradict NLL from validation_predictions.csv."""
        record = {
            "canonical_source_path": "Training/glioma_tumor/case.jpg",
            "true_class_index": 0,
            "predicted_class_index": 0,
            "is_correct": True,
            "probabilities": [0.8, 0.1, 0.05, 0.05],
            "max_softmax_probability": 0.8,
            "top_2_probability_margin": 0.7,
            "prediction_entropy_nats": 0.71,
            "is_low_confidence_correct": False,
            "actual_tumor_present": True,
            "predicted_tumor_present": True,
        }
        mocked_roc_pr = {
            "class_metrics": [
                {
                    "class_name": class_name,
                    "class_index": index,
                    "support": 1 if index == 0 else 0,
                    "negative_support": 0 if index == 0 else 1,
                    "roc_auc": 1.0,
                    "average_precision": 1.0,
                }
                for index, class_name in enumerate(intelligence.CLASS_NAMES)
            ],
            "macro_roc_auc": 1.0,
            "macro_average_precision": 1.0,
        }
        inputs = SimpleNamespace(
            prediction_records=(record,),
            training_summary={
                "best_validation": {"loss": 9.0},
                "early_stopping": {"best_epoch": 1, "stopped_early": False, "patience": 5},
            },
        )
        with patch.object(intelligence, "compute_roc_pr_metrics", return_value=mocked_roc_pr):
            with self.assertRaises(intelligence.BaselineIntelligenceError):
                intelligence.build_analysis(inputs, SimpleNamespace(high_confidence_threshold=0.9))


class BaselineIntelligenceWorkflowTests(unittest.TestCase):
    """Run a compact producer-shaped fixture through validation and create-only publication."""

    def make_phase08_fixture(self, directory: Path) -> tuple[SimpleNamespace, dict[str, Path]]:
        data_root = directory / "data" / "raw" / "classification"
        training_dir = directory / "reports" / "training" / "resnet18_baseline_v1"
        approval_dir = directory / "reports" / "split_v2" / "approvals" / "approval_v1"
        training_dir.mkdir(parents=True)
        approval_dir.mkdir(parents=True)
        buckets = ["Train"] * 1882 + ["Validation"] * 411 + ["Test"] * 399 + ["Excluded"] * 178
        template_path: Path | None = None
        decoded_hash = ""
        manifest_rows: list[dict[str, object]] = []
        prediction_rows: list[dict[str, object]] = []
        validation_support = [0, 0, 0, 0]
        for index, bucket in enumerate(buckets):
            class_index = index % len(intelligence.CLASS_NAMES)
            class_name = intelligence.INDEX_TO_CLASS[class_index]
            logical_path = f"Training/{class_name}/case_{index:04d}.jpg"
            target = data_root.joinpath(*Path(logical_path).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if template_path is None:
                Image.new("RGB", (24, 18), color=(70, 110, 145)).save(target, format="JPEG")
                template_path = target
                with Image.open(target) as opened:
                    image = ImageOps.exif_transpose(opened)
                    image.load()
                    decoded_hash = intelligence.planner.decoded_pixel_sha256(image)
            else:
                os.link(template_path, target)
            manifest_rows.append(
                {
                    "approval_version": intelligence.final_dataset.APPROVAL_VERSION,
                    "approval_status": intelligence.final_dataset.APPROVAL_STATUS,
                    "final_candidate_version": intelligence.final_dataset.FINAL_CANDIDATE_VERSION,
                    "final_policy_version": intelligence.final_dataset.FINAL_POLICY_VERSION,
                    "parent_strategy_id": intelligence.final_dataset.split_v2.STRATEGY_B,
                    "final_assignment_fingerprint": "f" * 64,
                    "canonical_source_path": logical_path,
                    "class_name": class_name,
                    "pixel_sha256": decoded_hash,
                    "exact_group_id": f"exact_{index:04d}",
                    "strategy_b_proposed_split": bucket if bucket != "Excluded" else "Train",
                    "approved_assignment_bucket": bucket,
                    "include_in_approved_manifest": bucket != "Excluded",
                    "exclusion_reasons": "[]",
                    "evidence_candidate_ids": "[]",
                }
            )
            if bucket == "Validation":
                validation_support[class_index] += 1
                probabilities = [0.01, 0.01, 0.01, 0.01]
                probabilities[class_index] = 0.97
                row: dict[str, object] = {
                    "canonical_source_path": logical_path,
                    "true_class_name": class_name,
                    "true_class_index": class_index,
                    "predicted_class_name": class_name,
                    "predicted_class_index": class_index,
                    "is_correct": True,
                }
                for probability_index, probability_class in intelligence.INDEX_TO_CLASS.items():
                    row[f"probability_{probability_index}_{probability_class}"] = probabilities[probability_index]
                prediction_rows.append(row)
        manifest_path = approval_dir / intelligence.APPROVED_MANIFEST_FILENAME
        with manifest_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(intelligence.final_dataset.APPROVED_MANIFEST_FIELDS))
            writer.writeheader()
            writer.writerows(manifest_rows)
        manifest_metadata = {
            "path": intelligence.APPROVED_MANIFEST_FILENAME,
            "sha256": intelligence.sha256_file(manifest_path),
            "size_bytes": manifest_path.stat().st_size,
        }
        approval_record = {
            "schema_version": "1.0",
            "approval_version": intelligence.final_dataset.APPROVAL_VERSION,
            "approval_status": intelligence.final_dataset.APPROVAL_STATUS,
            "approved_at_utc": "2026-11-24T00:00:00Z",
            "approver_id": "reviewer@example.org",
            "approval_rationale": "Approved fixture evidence.",
            "approved_manifest": manifest_metadata,
            "safety": {
                "approval_explicitly_requested": True,
                "dataset_activated": False,
                "dataset_materialized": False,
                "model_training_performed": False,
                "source_images_modified_or_deleted": False,
                "labels_modified": False,
                "final_candidate_modified": False,
                "decision_ledger_modified": False,
            },
            "outputs": {
                "approved_manifest": intelligence.APPROVED_MANIFEST_FILENAME,
                "approval_record": intelligence.APPROVAL_RECORD_FILENAME,
            },
        }
        (approval_dir / intelligence.APPROVAL_RECORD_FILENAME).write_text(
            json.dumps(approval_record), encoding="utf-8"
        )
        config = {
            "schema_version": "1.0",
            "model": {"architecture": "resnet18", "class_to_index": intelligence.CLASS_TO_INDEX},
            "data": {
                "approval_integrity": {
                    "approval_status": intelligence.final_dataset.APPROVAL_STATUS,
                    "approval_version": intelligence.final_dataset.APPROVAL_VERSION,
                    "final_assignment_fingerprint": "f" * 64,
                    "approved_manifest": manifest_metadata,
                    "bucket_counts": intelligence.EXPECTED_BUCKET_COUNTS,
                }
            },
            "training": {"test_inference_or_evaluation_performed": False},
        }
        (training_dir / intelligence.TRAINING_CONFIG_FILENAME).write_text(json.dumps(config), encoding="utf-8")
        loss = -math.log(0.97)
        history_row = {
            "epoch": 1,
            "train_loss": loss,
            "train_accuracy": 1.0,
            "train_macro_f1": 1.0,
            "validation_loss": loss,
            "validation_accuracy": 1.0,
            "validation_macro_f1": 1.0,
            "learning_rate": 0.0001,
            "epoch_duration_seconds": 1.0,
            "peak_gpu_memory_mb": 100.0,
        }
        with (training_dir / intelligence.HISTORY_FILENAME).open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(intelligence.HISTORY_FIELDS))
            writer.writeheader()
            writer.writerow(history_row)
        with (training_dir / intelligence.PREDICTIONS_FILENAME).open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(intelligence.PREDICTION_FIELDS))
            writer.writeheader()
            writer.writerows(prediction_rows)
        summary = {
            "schema_version": "1.0",
            "status": "completed",
            "epochs_requested": 1,
            "epochs_completed": 1,
            "early_stopping": {"patience": 5, "stopped_early": False, "best_epoch": 1, "best_validation_macro_f1": 1.0},
            "best_validation": {
                "loss": loss,
                "accuracy": 1.0,
                "macro_f1": 1.0,
                "class_metrics": [
                    {"class_name": class_name, "support": validation_support[index], "precision": 1.0, "recall": 1.0, "f1": 1.0}
                    for index, class_name in enumerate(intelligence.CLASS_NAMES)
                ],
            },
            "last_epoch": history_row,
            "test_evaluation": {"performed": False},
            "artifacts": [
                intelligence.HISTORY_FILENAME,
                intelligence.TRAINING_CONFIG_FILENAME,
                intelligence.TRAINING_SUMMARY_FILENAME,
                intelligence.PREDICTIONS_FILENAME,
            ],
        }
        (training_dir / intelligence.TRAINING_SUMMARY_FILENAME).write_text(json.dumps(summary), encoding="utf-8")
        args = SimpleNamespace(
            high_confidence_threshold=0.9,
            low_confidence_correct_threshold=0.6,
            max_image_pixels=50_000_000,
            page_size=12,
            thumbnail_max_width=96,
            thumbnail_max_height=96,
            thumbnail_jpeg_quality=70,
            max_thumbnail_bytes=5_000,
            max_embedded_figure_bytes=8_000_000,
            max_embedded_total_bytes=16_000_000,
        )
        return args, {
            "training_dir": training_dir,
            "approval_dir": approval_dir,
            "data_root": data_root,
            "output_dir": training_dir / "intelligence_v1",
        }

    def test_producer_shaped_fixture_validates_and_publishes_all_required_outputs(self) -> None:
        """The artifact-to-dashboard path publishes only a complete validation-only bundle."""
        with TemporaryDirectory() as temporary_directory:
            args, paths = self.make_phase08_fixture(Path(temporary_directory))
            inputs = intelligence.validate_inputs(args, paths)
            analysis = intelligence.build_analysis(inputs, args)
            output_dir = intelligence.write_dashboard_bundle(inputs, analysis, args)
            expected = {
                intelligence.DASHBOARD_FILENAME,
                intelligence.SUMMARY_FILENAME,
                "prediction_analysis.csv",
                "misclassification_analysis.csv",
                "high_confidence_errors.csv",
                "tumor_false_negatives.csv",
                "tumor_false_positives.csv",
                "calibration_bins.csv",
                "selective_prediction_curve.csv",
                "class_metrics.csv",
                "roc_pr_metrics.csv",
                intelligence.FIGURES_DIRECTORY_NAME,
            }
            self.assertEqual({path.name for path in output_dir.iterdir()}, expected)
            self.assertEqual(
                {path.name for path in (output_dir / intelligence.FIGURES_DIRECTORY_NAME).iterdir()},
                {Path(reference).name for reference in intelligence.FIGURE_REFERENCES},
            )
            summary = json.loads((output_dir / intelligence.SUMMARY_FILENAME).read_text(encoding="utf-8"))
            self.assertTrue(summary["validation_only"])
            self.assertEqual(summary["performance_overview"]["validation_sample_count"], 411)
            self.assertTrue(summary["html_asset_embedding"]["all_requested_assets_embedded"])
            payload = near_review.read_embedded_dashboard_payload(
                output_dir / intelligence.DASHBOARD_FILENAME,
                "baseline-intelligence-data",
            )
            self.assertEqual(len(payload["predictions"]), 411)
            self.assertEqual(payload["configuration"]["pageSize"], 12)
            self.assertTrue(all(asset["status"] == "embedded" for asset in payload["embeddedImages"].values()))

    def test_validation_rejects_an_artifact_changed_after_the_initial_snapshot(self) -> None:
        """A replacement between first fingerprinting and parsing cannot receive stale provenance."""
        with TemporaryDirectory() as temporary_directory:
            args, paths = self.make_phase08_fixture(Path(temporary_directory))
            predictions_path = paths["training_dir"] / intelligence.PREDICTIONS_FILENAME
            original_load_history = intelligence.load_history

            def mutate_prediction_then_load_history(path: Path) -> list[dict[str, object]]:
                original_text = predictions_path.read_text(encoding="utf-8")
                predictions_path.write_text(original_text.replace("0.97", "0.970", 1), encoding="utf-8")
                return original_load_history(path)

            with patch.object(intelligence, "load_history", side_effect=mutate_prediction_then_load_history):
                with self.assertRaises(intelligence.BaselineIntelligenceError):
                    intelligence.validate_inputs(args, paths)


if __name__ == "__main__":
    unittest.main()
