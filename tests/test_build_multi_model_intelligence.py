"""Focused offline tests for Phase 09B multi-model classification intelligence."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import unittest
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageOps

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_multi_model_intelligence as intelligence
import generate_baseline_intelligence as phase08
import generate_near_duplicate_review as near_review


class MultiModelFixture:
    """Create complete, lightweight frozen-artifact fixtures without training."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.data_root = root / "data" / "raw" / "classification"
        self.reports = root / "reports"
        self.approval_dir = self.reports / "split_v2" / "approvals" / "fixture_approval"
        self.training_root = self.reports / "training"
        self.experiment_dirs = {
            spec.identifier: self.training_root / spec.directory_name
            for spec in intelligence.EXPERIMENT_REGISTRY
        }
        self.validation_rows: list[dict[str, object]] = []

    @staticmethod
    def args() -> SimpleNamespace:
        return SimpleNamespace(
            high_confidence_threshold=0.90,
            low_confidence_correct_threshold=0.60,
            max_image_pixels=50_000_000,
            page_size=11,
            thumbnail_max_width=64,
            thumbnail_max_height=64,
            thumbnail_jpeg_quality=60,
            max_thumbnail_bytes=5_000,
            max_embedded_figure_bytes=8_000_000,
            max_embedded_total_bytes=96_000_000,
        )

    def create(self) -> tuple[SimpleNamespace, dict[str, object]]:
        self.approval_dir.mkdir(parents=True)
        self.training_root.mkdir(parents=True)
        manifest_rows, decoded_hash = self._create_raw_data_and_manifest_rows()
        manifest_path = self.approval_dir / phase08.APPROVED_MANIFEST_FILENAME
        with manifest_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(phase08.final_dataset.APPROVED_MANIFEST_FIELDS))
            writer.writeheader()
            writer.writerows(manifest_rows)
        metadata = {
            "path": phase08.APPROVED_MANIFEST_FILENAME,
            "sha256": phase08.sha256_file(manifest_path),
            "size_bytes": manifest_path.stat().st_size,
        }
        approval = {
            "schema_version": "1.0",
            "approval_version": phase08.final_dataset.APPROVAL_VERSION,
            "approval_status": phase08.final_dataset.APPROVAL_STATUS,
            "approved_at_utc": "2026-11-24T00:00:00Z",
            "approver_id": "fixture-reviewer@example.org",
            "approval_rationale": "Synthetic offline Phase 09B validation fixture.",
            "approved_manifest": metadata,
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
                "approved_manifest": phase08.APPROVED_MANIFEST_FILENAME,
                "approval_record": phase08.APPROVAL_RECORD_FILENAME,
            },
        }
        (self.approval_dir / phase08.APPROVAL_RECORD_FILENAME).write_text(json.dumps(approval), encoding="utf-8")
        approved = phase08.load_approved_manifest(self.approval_dir, self.data_root)
        for model_index, spec in enumerate(intelligence.EXPERIMENT_REGISTRY):
            self._write_run(spec, model_index, approved, metadata)
        paths: dict[str, object] = {
            "approval_dir": self.approval_dir,
            "data_root": self.data_root,
            "output_dir": self.reports / intelligence.REFINED_OUTPUT_DIRECTORY_NAME,
            "experiment_dirs": self.experiment_dirs,
        }
        return self.args(), paths

    def _create_raw_data_and_manifest_rows(self) -> tuple[list[dict[str, object]], str]:
        buckets = ["Train"] * 1882 + ["Validation"] * 411 + ["Test"] * 399 + ["Excluded"] * 178
        template: Path | None = None
        decoded_hash = ""
        rows: list[dict[str, object]] = []
        validation_index = 0
        for index, bucket in enumerate(buckets):
            class_index = index % len(phase08.CLASS_NAMES)
            class_name = phase08.INDEX_TO_CLASS[class_index]
            # Some Validation cases retain Testing provenance, proving that frozen
            # assignment rather than source directory names determines analysis scope.
            prefix = "Testing" if bucket == "Validation" and validation_index % 7 == 0 else "Training"
            logical_path = f"{prefix}/{class_name}/case_{index:04d}.jpg"
            target = self.data_root.joinpath(*PurePosixPath(logical_path).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if template is None:
                Image.new("RGB", (28, 20), color=(65, 115, 155)).save(target, format="JPEG")
                template = target
                with Image.open(target) as opened:
                    image = ImageOps.exif_transpose(opened)
                    image.load()
                    decoded_hash = phase08.planner.decoded_pixel_sha256(image)
            else:
                os.link(template, target)
            rows.append(
                {
                    "approval_version": phase08.final_dataset.APPROVAL_VERSION,
                    "approval_status": phase08.final_dataset.APPROVAL_STATUS,
                    "final_candidate_version": phase08.final_dataset.FINAL_CANDIDATE_VERSION,
                    "final_policy_version": phase08.final_dataset.FINAL_POLICY_VERSION,
                    "parent_strategy_id": phase08.final_dataset.split_v2.STRATEGY_B,
                    "final_assignment_fingerprint": "f" * 64,
                    "canonical_source_path": logical_path,
                    "class_name": class_name,
                    "pixel_sha256": decoded_hash,
                    "exact_group_id": f"fixture_group_{index:04d}",
                    "strategy_b_proposed_split": bucket if bucket != "Excluded" else "Train",
                    "approved_assignment_bucket": bucket,
                    "include_in_approved_manifest": bucket != "Excluded",
                    "exclusion_reasons": "[]",
                    "evidence_candidate_ids": "[]",
                }
            )
            if bucket == "Validation":
                self.validation_rows.append(
                    {
                        "canonical_source_path": logical_path,
                        "true_class_name": class_name,
                        "true_class_index": class_index,
                        "validation_index": validation_index,
                    }
                )
                validation_index += 1
        return rows, decoded_hash

    @staticmethod
    def _prediction_row(
        row: dict[str, object], model_index: int
    ) -> dict[str, object]:
        true_index = int(row["true_class_index"])
        sample_index = int(row["validation_index"])
        periods = (5, 6, 7, 8, 9)
        wrong = sample_index % periods[model_index] == 0
        predicted_index = (true_index + (model_index % 3) + 1) % 4 if wrong else true_index
        probabilities = [0.03, 0.03, 0.03, 0.03]
        if wrong:
            probabilities = [0.02, 0.02, 0.02, 0.02]
            probabilities[predicted_index] = 0.90
            probabilities[true_index] = 0.06
        else:
            probabilities[true_index] = 0.91
        result: dict[str, object] = {
            "canonical_source_path": row["canonical_source_path"],
            "true_class_name": row["true_class_name"],
            "true_class_index": true_index,
            "predicted_class_name": phase08.INDEX_TO_CLASS[predicted_index],
            "predicted_class_index": predicted_index,
            "is_correct": not wrong,
        }
        for index, class_name in phase08.INDEX_TO_CLASS.items():
            result[f"probability_{index}_{class_name}"] = probabilities[index]
        return result

    @staticmethod
    def _config(spec: intelligence.ExperimentSpec, metadata: dict[str, object]) -> dict[str, object]:
        integrity = {
            "approval_status": phase08.final_dataset.APPROVAL_STATUS,
            "approval_version": phase08.final_dataset.APPROVAL_VERSION,
            "final_assignment_fingerprint": "f" * 64,
            "approved_manifest": metadata,
            "bucket_counts": dict(phase08.EXPECTED_BUCKET_COUNTS),
        }
        base: dict[str, object] = {
            "schema_version": "1.0",
            "seed": 20261124,
            "model": {
                "architecture": spec.architecture,
                "pretrained_weights": "FixtureWeights.IMAGENET1K_V1",
                "class_to_index": dict(phase08.CLASS_TO_INDEX),
            },
            "data": {
                "approval_integrity": integrity,
                "train_augmentation": {"fixture": True},
                "validation_augmentation": "none",
            },
            "training": {
                "batch_size": 8,
                "learning_rate": 1e-4,
                "weight_decay": 1e-4,
                "optimizer": "AdamW",
                "early_stopping": {"monitor": "validation_macro_f1", "patience": 5},
                "test_inference_or_evaluation_performed": False,
            },
        }
        if spec.identifier == "E00":
            base["training"] = {
                **base["training"],
                "loss": "CrossEntropyLoss",
            }
        else:
            base["experiment"] = {"id": spec.identifier, "name": spec.experiment_name, "manual_execution_only": True}
            base["model"] = {
                **base["model"],
                "parameter_counts": {"total": 1_000_000 + int(spec.identifier[-1]) * 100_000, "trainable": 1_000_000 + int(spec.identifier[-1]) * 100_000, "non_trainable": 0},
            }
            base["training"] = {
                **base["training"],
                "training_objective": {"name": "CrossEntropyLoss", "label_smoothing": 0.05, "applies_to": "Train_only"},
                "validation_objective": {"name": "CrossEntropyLoss", "label_smoothing": 0.0, "applies_to": "Validation_only"},
                "scheduler": {"name": "ConstantLR" if spec.identifier == "E01" else "CosineAnnealingLR"},
            }
        return base

    def _write_run(
        self,
        spec: intelligence.ExperimentSpec,
        model_index: int,
        approved: phase08.ApprovedManifest,
        metadata: dict[str, object],
    ) -> None:
        directory = self.experiment_dirs[spec.identifier]
        directory.mkdir()
        raw_predictions = [self._prediction_row(row, model_index) for row in self.validation_rows]
        raw_predictions.sort(key=lambda row: str(row["canonical_source_path"]))
        records = phase08.validate_prediction_rows(
            raw_predictions,
            approved.validation_samples,
            self.data_root,
            expected_validation_sample_count=411,
        )
        classification = phase08.compute_classification_metrics(records)
        calibration = phase08.compute_calibration_metrics(records)
        nll = float(calibration["negative_log_likelihood"])
        macro_f1 = float(classification["macro_f1"])
        accuracy = float(classification["accuracy"])
        history = [
            {
                "epoch": 1,
                "train_loss": max(0.01, nll + 0.22),
                "train_accuracy": min(1.0, accuracy + 0.04),
                "train_macro_f1": min(1.0, macro_f1 + 0.03),
                "validation_loss": nll + 0.12,
                "validation_accuracy": max(0.0, accuracy - 0.02),
                "validation_macro_f1": max(0.0, macro_f1 - 0.02),
                "learning_rate": 1e-4,
                "epoch_duration_seconds": 1.0 + model_index * 0.2,
                "peak_gpu_memory_mb": 100.0 + model_index * 15.0,
            },
            {
                "epoch": 2,
                "train_loss": max(0.01, nll + 0.11),
                "train_accuracy": min(1.0, accuracy + 0.02),
                "train_macro_f1": min(1.0, macro_f1 + 0.02),
                "validation_loss": nll,
                "validation_accuracy": accuracy,
                "validation_macro_f1": macro_f1,
                "learning_rate": 1e-4 if model_index < 2 else 5e-5,
                "epoch_duration_seconds": 1.1 + model_index * 0.2,
                "peak_gpu_memory_mb": 101.0 + model_index * 15.0,
            },
            {
                "epoch": 3,
                "train_loss": max(0.01, nll + 0.08),
                "train_accuracy": min(1.0, accuracy + 0.025),
                "train_macro_f1": min(1.0, macro_f1 + 0.015),
                "validation_loss": nll + 0.03,
                "validation_accuracy": max(0.0, accuracy - 0.005),
                "validation_macro_f1": max(0.0, macro_f1 - 0.01),
                "learning_rate": 1e-4 if model_index < 2 else 1e-5,
                "epoch_duration_seconds": 1.2 + model_index * 0.2,
                "peak_gpu_memory_mb": 102.0 + model_index * 15.0,
            },
        ]
        with (directory / phase08.HISTORY_FILENAME).open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(phase08.HISTORY_FIELDS))
            writer.writeheader()
            writer.writerows(history)
        with (directory / phase08.PREDICTIONS_FILENAME).open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(phase08.PREDICTION_FIELDS))
            writer.writeheader()
            writer.writerows(raw_predictions)
        config = self._config(spec, metadata)
        (directory / phase08.TRAINING_CONFIG_FILENAME).write_text(json.dumps(config), encoding="utf-8")
        summary: dict[str, object] = {
            "schema_version": "1.0",
            "status": "completed",
            "epochs_requested": 3,
            "epochs_completed": 3,
            "early_stopping": {"patience": 5, "stopped_early": False, "best_epoch": 2, "best_validation_macro_f1": macro_f1},
            "best_validation": {
                "loss": nll,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "class_metrics": classification["class_metrics"],
            },
            "last_epoch": history[-1],
            "test_evaluation": {"performed": False},
            "artifacts": [
                phase08.HISTORY_FILENAME,
                phase08.TRAINING_CONFIG_FILENAME,
                phase08.TRAINING_SUMMARY_FILENAME,
                phase08.PREDICTIONS_FILENAME,
            ],
        }
        if spec.identifier != "E00":
            summary["experiment"] = {"id": spec.identifier, "name": spec.experiment_name}
            summary["model"] = {
                "architecture": spec.architecture,
                "parameter_counts": config["model"]["parameter_counts"],
            }
        (directory / phase08.TRAINING_SUMMARY_FILENAME).write_text(json.dumps(summary), encoding="utf-8")


class MultiModelIntelligenceTests(unittest.TestCase):
    """Exercise Phase 09B validation, analysis, HTML, and create-only output controls."""

    @staticmethod
    def raw_row(path: str, *, true_index: int, predicted_index: int, probabilities: tuple[float, float, float, float]) -> dict[str, object]:
        row: dict[str, object] = {
            "canonical_source_path": path,
            "true_class_name": phase08.INDEX_TO_CLASS[true_index],
            "true_class_index": true_index,
            "predicted_class_name": phase08.INDEX_TO_CLASS[predicted_index],
            "predicted_class_index": predicted_index,
            "is_correct": true_index == predicted_index,
        }
        for index, class_name in phase08.INDEX_TO_CLASS.items():
            row[f"probability_{index}_{class_name}"] = probabilities[index]
        return row

    @staticmethod
    def analysis_record(path: str, true_index: int, predicted_index: int, probabilities: tuple[float, float, float, float]) -> dict[str, object]:
        features = phase08.calculate_prediction_features(probabilities)
        true_name = phase08.INDEX_TO_CLASS[true_index]
        predicted_name = phase08.INDEX_TO_CLASS[predicted_index]
        correct = true_index == predicted_index
        return {
            "canonical_source_path": path,
            "true_class_name": true_name,
            "true_class_index": true_index,
            "predicted_class_name": predicted_name,
            "predicted_class_index": predicted_index,
            "is_correct": correct,
            "probabilities": list(probabilities),
            "max_softmax_probability": features["max_softmax_probability"],
            "prediction_entropy_nats": features["prediction_entropy_nats"],
            "normalized_prediction_entropy": features["normalized_prediction_entropy"],
            "top_2_probability_margin": features["top_2_probability_margin"],
            "is_high_confidence_error": not correct and features["max_softmax_probability"] >= 0.9,
            "actual_tumor_present": true_name != "no_tumor",
            "predicted_tumor_present": predicted_name != "no_tumor",
            "tumor_false_negative": true_name != "no_tumor" and predicted_name == "no_tumor",
            "tumor_false_positive": true_name == "no_tumor" and predicted_name != "no_tumor",
        }

    def test_complete_five_run_validation_and_create_only_bundle(self) -> None:
        """The full offline fixture proves E00/E01-E04 schema compatibility and required output generation."""
        with TemporaryDirectory() as temporary_directory:
            fixture = MultiModelFixture(Path(temporary_directory))
            args, paths = fixture.create()
            inputs = intelligence.validate_inputs(args, paths)
            self.assertEqual([run.spec.identifier for run in inputs.model_runs], ["E00", "E01", "E02", "E03", "E04"])
            self.assertTrue(all(len(run.records) == 411 for run in inputs.model_runs))
            self.assertEqual(inputs.model_runs[0].configuration["parameter_counts"]["availability"], "unavailable_in_existing_artifact")
            self.assertEqual(inputs.model_runs[3].configuration["parameter_counts"]["availability"], "recorded")
            analysis = intelligence.build_analysis(inputs)
            self.assertEqual(len(analysis["case_rows"]), 411)
            self.assertEqual(len(analysis["baseline_transition_rows"]), 411 * 4)
            self.assertEqual(len(analysis["agreement_rows"]), 25)
            self.assertEqual(len(analysis["tumor_rows"]), 5)
            self.assertEqual(len(analysis["calibration_rows"]), 5)
            self.assertTrue(any(row["row_type"] == "exact_error_intersection" and row["status"] == "empty" for row in analysis["error_overlap_rows"]))
            output = intelligence.write_dashboard_bundle(inputs, analysis, args)
            expected = {
                intelligence.DASHBOARD_FILENAME,
                intelligence.SUMMARY_FILENAME,
                "model_leaderboard.csv",
                "class_metrics_comparison.csv",
                "calibration_comparison.csv",
                "efficiency_comparison.csv",
                "prediction_agreement_matrix.csv",
                "error_overlap.csv",
                "baseline_transition_analysis.csv",
                "case_comparison.csv",
                "tumor_presence_comparison.csv",
                intelligence.FIGURES_DIRECTORY_NAME,
            }
            self.assertEqual({path.name for path in output.iterdir()}, expected)
            self.assertEqual(
                {path.name for path in (output / intelligence.FIGURES_DIRECTORY_NAME).iterdir()},
                {Path(reference).name for reference in intelligence.FIGURE_REFERENCES},
            )
            summary = json.loads((output / intelligence.SUMMARY_FILENAME).read_text(encoding="utf-8"))
            self.assertTrue(summary["validation_only"])
            self.assertFalse(summary["test_evaluation_performed"])
            self.assertEqual(summary["frozen_approval_validation"]["approved_validation_sample_count"], 411)
            self.assertTrue(summary["html_asset_embedding"]["thumbnail_deduplication_verified"])
            self.assertFalse(summary["performance_overview"]["final_model_selected"])
            payload = near_review.read_embedded_dashboard_payload(
                output / intelligence.DASHBOARD_FILENAME, "multi-model-intelligence-data"
            )
            self.assertEqual(len(payload["cases"]), 411)
            self.assertEqual(len(payload["embeddedImages"]), 411)
            self.assertEqual(payload["assetEmbedding"]["thumbnail_requested_count"], 411)
            page = (output / intelligence.DASHBOARD_FILENAME).read_text(encoding="utf-8")
            self.assertEqual(output.name, intelligence.REFINED_OUTPUT_DIRECTORY_NAME)
            self.assertEqual(
                intelligence.DEFAULT_OUTPUT_DIR,
                intelligence.REPORTS_DIR / "classification_comparison_refined",
            )
            self.assertNotIn("innerHTML", page)
            self.assertNotIn("https://", page)
            self.assertIn("Interactive Multi-Model Case Explorer", page)
            self.assertIn("model-comparison-scroll", page)
            self.assertIn("grid-template-columns:repeat(5,minmax(238px,1fr))", page)
            self.assertIn("white-space:nowrap", page)
            self.assertIn("overflow-x:auto", page)
            self.assertIn("overall_performance_zoom", page)
            self.assertIn("non-zero-anchored", page)
            escaped_analysis = dict(analysis)
            malicious_case = dict(analysis["case_rows"][0])
            malicious_case["canonical_source_path"] = "safe</script><script>alert(1)</script>.jpg"
            malicious_case["source_provenance"] = malicious_case["canonical_source_path"]
            escaped_analysis["case_rows"] = [malicious_case, *analysis["case_rows"][1:]]
            escaped_page = intelligence.render_dashboard_html(
                inputs,
                escaped_analysis,
                {"figures": {}, "images": {}, "metrics": {}},
                args,
            )
            self.assertNotIn("safe</script>", escaped_page)
            self.assertIn("safe<\\/script>", escaped_page)

    def test_prediction_validation_rejects_duplicate_missing_and_bad_probability_rows(self) -> None:
        """Phase 09B relies on Phase 08's strict member, duplicate, and probability validator."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            data_root = directory / "data"
            logical_path = "Testing/glioma_tumor/validated.jpg"
            image_path = data_root.joinpath(*PurePosixPath(logical_path).parts)
            image_path.parent.mkdir(parents=True)
            Image.new("RGB", (12, 12), color=(10, 20, 30)).save(image_path, format="JPEG")
            sample = phase08.ApprovedValidationSample(logical_path, "glioma_tumor", 0, "group", "a" * 64)
            row = self.raw_row(logical_path, true_index=0, predicted_index=0, probabilities=(0.7, 0.1, 0.1, 0.1))
            with self.assertRaises(phase08.BaselineIntelligenceError):
                phase08.validate_prediction_rows([], {logical_path: sample}, data_root, expected_validation_sample_count=1)
            with self.assertRaises(phase08.BaselineIntelligenceError):
                phase08.validate_prediction_rows([row, row], {logical_path: sample}, data_root, expected_validation_sample_count=1)
            bad_sum = dict(row)
            bad_sum["probability_0_glioma_tumor"] = 0.6
            with self.assertRaises(phase08.BaselineIntelligenceError):
                phase08.validate_prediction_rows([bad_sum], {logical_path: sample}, data_root, expected_validation_sample_count=1)
            bad_argmax = dict(row)
            bad_argmax["predicted_class_name"] = "meningioma_tumor"
            bad_argmax["predicted_class_index"] = 1
            bad_argmax["is_correct"] = False
            with self.assertRaises(phase08.BaselineIntelligenceError):
                phase08.validate_prediction_rows([bad_argmax], {logical_path: sample}, data_root, expected_validation_sample_count=1)

    def test_cross_model_ground_truth_alignment_rejects_mismatch(self) -> None:
        """The comparison never aligns model rows by position or accepts disagreeing labels."""
        path = "Training/glioma_tumor/case.jpg"
        first = self.analysis_record(path, 0, 0, (0.8, 0.1, 0.05, 0.05))
        second = dict(first)
        second["true_class_name"] = "meningioma_tumor"
        second["true_class_index"] = 1
        sample = phase08.ApprovedValidationSample(path, "glioma_tumor", 0, "group", "a" * 64)
        runs = [
            SimpleNamespace(spec=intelligence.SPEC_BY_ID["E00"], records=(first,)),
            SimpleNamespace(spec=intelligence.SPEC_BY_ID["E01"], records=(second,)),
        ]
        with self.assertRaises(intelligence.MultiModelIntelligenceError):
            intelligence.validate_cross_model_alignment(runs, SimpleNamespace(validation_samples={path: sample}))

    def test_metric_reconciliation_rejects_inconsistent_best_summary(self) -> None:
        """Stored best-checkpoint claims must reconcile with probabilities and best history epoch."""
        records = [
            self.analysis_record(f"case_{index}.jpg", index, index, tuple(0.91 if column == index else 0.03 for column in range(4)))
            for index in range(4)
        ]
        classification = phase08.compute_classification_metrics(records)
        nll = phase08.compute_calibration_metrics(records)["negative_log_likelihood"]
        history = [
            {"epoch": 1, "train_loss": 0.5, "train_accuracy": 0.9, "train_macro_f1": 0.9, "validation_loss": nll, "validation_accuracy": classification["accuracy"], "validation_macro_f1": classification["macro_f1"], "learning_rate": 1e-4, "epoch_duration_seconds": 1.0, "peak_gpu_memory_mb": 1.0}
        ]
        summary = {
            "best_validation": {
                "loss": nll,
                "accuracy": 0.5,
                "macro_f1": classification["macro_f1"],
                "class_metrics": classification["class_metrics"],
            },
            "early_stopping": {"best_epoch": 1},
        }
        with self.assertRaises(phase08.BaselineIntelligenceError):
            intelligence._build_model_analysis(records, summary, history, 0.9)

    def test_calibration_metrics_and_tied_selective_prediction_are_reused_consistently(self) -> None:
        """Phase 09B retains Phase 08's 15-bin calibration and exact-tie selective rules."""
        records = [
            self.analysis_record("a.jpg", 0, 0, (0.9, 0.05, 0.03, 0.02)),
            self.analysis_record("b.jpg", 1, 0, (0.9, 0.05, 0.03, 0.02)),
            self.analysis_record("c.jpg", 2, 2, (0.1, 0.1, 0.6, 0.2)),
            self.analysis_record("d.jpg", 3, 2, (0.1, 0.1, 0.6, 0.2)),
        ]
        calibration = phase08.compute_calibration_metrics(records)
        selective = phase08.compute_selective_prediction_curve(records)
        self.assertEqual(calibration["bin_count"], 15)
        self.assertEqual(len(calibration["top_label_bins"]), 15)
        self.assertEqual(selective["rows"][0]["tie_group_size"], 2)
        self.assertEqual(selective["rows"][0]["retained_sample_count"], 2)
        self.assertAlmostEqual(selective["aurc"], 0.375)

    def test_agreement_error_intersections_transitions_and_empty_sets(self) -> None:
        """Exact intersections, zero-error sets, agreement, and E00 transitions stay explicit."""
        paths = ["case_a.jpg", "case_b.jpg"]
        run_records: list[SimpleNamespace] = []
        for position, spec in enumerate(intelligence.EXPERIMENT_REGISTRY):
            records = []
            for case_index, path in enumerate(paths):
                # case_a is unanimously correct. E00 is wrong on case_b, E01
                # corrects that baseline error, and the remaining advanced models
                # retain it as a persistent failure.
                correct = case_index == 0 or position == 1
                predicted = case_index if correct else (case_index + 1) % 4
                probability_values = [0.03, 0.03, 0.03, 0.03]
                probability_values[predicted] = 0.91
                records.append(self.analysis_record(path, case_index, predicted, tuple(probability_values)))
            run_records.append(SimpleNamespace(spec=spec, records=tuple(records)))
        cases, transitions, counts = intelligence.build_case_comparison(run_records)
        self.assertEqual(len(cases), 2)
        self.assertEqual(len(transitions), 8)
        self.assertIn("baseline_error_corrected", counts["E01"])
        agreement = intelligence.build_pairwise_agreement(run_records)
        self.assertEqual(len(agreement), 25)
        overlaps = intelligence.build_error_overlap(cases)
        exact = [row for row in overlaps if row["row_type"] == "exact_error_intersection"]
        self.assertEqual(len(exact), 32)
        self.assertTrue(any(row["status"] == "empty" for row in exact))
        # All-correct miniature runs establish the documented both-empty Jaccard behavior.
        all_correct = [SimpleNamespace(spec=spec, records=(self.analysis_record("only.jpg", 0, 0, (0.91, 0.03, 0.03, 0.03)),)) for spec in intelligence.EXPERIMENT_REGISTRY]
        empty_agreement = intelligence.build_pairwise_agreement(all_correct)
        self.assertTrue(all(row["error_jaccard_similarity"] == 1.0 for row in empty_agreement))
        self.assertTrue(all(row["empty_error_set_handling"] == "both_error_sets_empty_defined_as_1.0" for row in empty_agreement))

    def test_configuration_gate_excludes_test_evaluation(self) -> None:
        """A Test-evaluation declaration blocks an experiment before comparison output exists."""
        spec = intelligence.SPEC_BY_ID["E00"]
        approved = SimpleNamespace(
            final_assignment_fingerprint="f" * 64,
            metadata={"approved_manifest": {"sha256": "a" * 64, "size_bytes": 100}},
        )
        config = {
            "schema_version": "1.0",
            "model": {"architecture": "resnet18", "class_to_index": dict(phase08.CLASS_TO_INDEX)},
            "data": {"approval_integrity": {"approval_status": phase08.final_dataset.APPROVAL_STATUS, "approval_version": phase08.final_dataset.APPROVAL_VERSION, "final_assignment_fingerprint": "f" * 64, "approved_manifest": {"sha256": "a" * 64, "size_bytes": 100}, "bucket_counts": dict(phase08.EXPECTED_BUCKET_COUNTS)}},
            "training": {"test_inference_or_evaluation_performed": True},
        }
        summary = {"test_evaluation": {"performed": False}}
        with self.assertRaises(intelligence.MultiModelIntelligenceError):
            intelligence.validate_experiment_config(spec, config, summary, approved)
        invalid_args = MultiModelFixture.args()
        invalid_args.high_confidence_threshold = 0.85
        with self.assertRaises(intelligence.MultiModelIntelligenceError):
            intelligence.validate_arguments(invalid_args)

    def test_refined_output_path_protects_existing_phase09b_destination(self) -> None:
        """The presentation pass accepts only its new create-only destination."""
        def resolve_path(path: Path, **_: object) -> Path:
            return Path(path).resolve()

        with patch.object(intelligence.final_dataset, "resolve_reports_artifact_path", side_effect=resolve_path), patch.object(
            intelligence.final_dataset, "resolve_project_path", side_effect=resolve_path
        ):
            old_args = SimpleNamespace(
                approval_dir=Path("/tmp/approval"),
                data_root=Path("/tmp/data"),
                output_dir=intelligence.REPORTS_DIR / "classification_comparison",
            )
            with self.assertRaises(intelligence.MultiModelIntelligenceError):
                intelligence.resolve_main_paths(old_args)
            refined_args = SimpleNamespace(
                approval_dir=Path("/tmp/approval"),
                data_root=Path("/tmp/data"),
                output_dir=intelligence.DEFAULT_OUTPUT_DIR,
            )
            resolved = intelligence.resolve_main_paths(refined_args)
        self.assertEqual(resolved["output_dir"], intelligence.DEFAULT_OUTPUT_DIR.resolve())

    def test_tumor_presence_and_html_escaping_are_explicit(self) -> None:
        """Derived tumor metrics and untrusted artifact text retain correct safety semantics."""
        records = [
            self.analysis_record("fn.jpg", 0, 2, (0.02, 0.02, 0.92, 0.04)),
            self.analysis_record("fp.jpg", 2, 1, (0.04, 0.92, 0.02, 0.02)),
            self.analysis_record("tp.jpg", 1, 1, (0.02, 0.92, 0.03, 0.03)),
            self.analysis_record("tn.jpg", 2, 2, (0.03, 0.03, 0.91, 0.03)),
        ]
        tumor = phase08.compute_tumor_presence_metrics(records)
        self.assertEqual(tumor["false_negative"], 1)
        self.assertEqual(tumor["false_positive"], 1)
        self.assertAlmostEqual(tumor["sensitivity"], 0.5)
        # JSON payload escaping protects a source string if one were malformed but still reaches presentation.
        raw_payload = json.dumps({"path": "safe</script><script>alert(1)</script>"}).replace("</", "<\\/")
        self.assertNotIn("safe</script>", raw_payload)
        self.assertIn("safe<\\/script>", raw_payload)

    def test_heatmap_annotation_colors_follow_rendered_cell_luminance(self) -> None:
        """Heatmap numbers use contrast from their actual rendered cell colors."""
        class DarkCell:
            @staticmethod
            def norm(value: float) -> float:
                return value

            @staticmethod
            def cmap(value: float) -> tuple[float, float, float, float]:
                return (0.08, 0.16, 0.20, 1.0)

        class LightCell:
            @staticmethod
            def norm(value: float) -> float:
                return value

            @staticmethod
            def cmap(value: float) -> tuple[float, float, float, float]:
                return (0.92, 0.95, 0.90, 1.0)

        self.assertEqual(intelligence._annotation_text_color(DarkCell(), 0.7), "#ffffff")
        self.assertEqual(intelligence._annotation_text_color(LightCell(), 0.7), "#172033")
        self.assertIn("overall_performance_zoom", intelligence.FIGURE_REFERENCE_BY_KEY)

    def test_thumbnail_deduplication_and_create_only_publication(self) -> None:
        """Repeated source references embed once and existing output bundles are never replaced."""
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            data_root = directory / "data"
            figures_root = directory / "figures"
            image_path = data_root / "Training" / "glioma_tumor" / "case.jpg"
            image_path.parent.mkdir(parents=True)
            figures_root.mkdir()
            Image.new("RGB", (48, 48), color=(30, 90, 120)).save(image_path, format="JPEG")
            Image.new("RGB", (48, 48), color=(30, 90, 120)).save(figures_root / "chart.png", format="PNG")
            assets = intelligence.asset_embedding.prepare_embedded_assets(
                data_root=data_root,
                figures_root=figures_root,
                image_paths=["Training/glioma_tumor/case.jpg", "Training/glioma_tumor/case.jpg"],
                figure_references=["figures/chart.png"],
                options=intelligence.asset_embedding.EmbeddingOptions(max_total_bytes=100_000),
            )
            self.assertEqual(assets["metrics"]["thumbnail_requested_count"], 1)
            self.assertEqual(assets["metrics"]["thumbnail_embedded_count"], 1)
            first = directory / "first"
            first.mkdir()
            (first / "report.txt").write_text("first", encoding="utf-8")
            output = directory / "comparison"
            intelligence.publish_staged_bundle(first, output)
            second = directory / "second"
            second.mkdir()
            (second / "report.txt").write_text("second", encoding="utf-8")
            with self.assertRaises(intelligence.MultiModelIntelligenceError):
                intelligence.publish_staged_bundle(second, output)
            self.assertEqual((output / "report.txt").read_text(encoding="utf-8"), "first")


if __name__ == "__main__":
    unittest.main()
