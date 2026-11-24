"""Focused offline tests for Phase 09A controlled classification experiments."""

from __future__ import annotations

import csv
import math
import sys
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torchvision import models

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_classification_advanced as advanced
import train_classification_baseline as baseline
import generate_baseline_intelligence as intelligence


class AdvancedExperimentConfigurationTests(unittest.TestCase):
    """Verify declared experiment policy and artifact-compatible metadata."""

    def test_declared_experiments_match_the_controlled_phase_plan(self) -> None:
        regularized = advanced.experiment_definition("resnet18_regularized")
        scheduled = advanced.experiment_definition("resnet18_scheduled")
        convnext = advanced.experiment_definition("convnext_tiny")
        efficientnet = advanced.experiment_definition("efficientnet_b0")

        self.assertEqual((regularized.identifier, regularized.architecture, regularized.scheduler), ("E01", "resnet18", "constant"))
        self.assertEqual((scheduled.identifier, scheduled.architecture, scheduled.scheduler), ("E02", "resnet18", "cosine_annealing"))
        self.assertEqual((convnext.identifier, convnext.architecture, convnext.scheduler), ("E03", "convnext_tiny", "cosine_annealing"))
        self.assertEqual((efficientnet.identifier, efficientnet.architecture, efficientnet.scheduler), ("E04", "efficientnet_b0", "cosine_annealing"))
        self.assertEqual(
            advanced.default_output_dir(convnext),
            baseline.REPORTS_DIR / "training" / "e03_convnext_tiny",
        )

    def test_cli_defaults_preserve_baseline_seed_and_controlled_settings(self) -> None:
        args = advanced.parse_arguments(["--experiment", "convnext_tiny"])

        self.assertEqual(args.epochs, 20)
        self.assertEqual(args.batch_size, 32)
        self.assertEqual(args.learning_rate, 1e-4)
        self.assertEqual(args.num_workers, 4)
        self.assertEqual(args.seed, baseline.SEED)
        self.assertIsNone(args.output_dir)

    def test_training_config_records_train_only_smoothing_and_validation_contract(self) -> None:
        args = advanced.parse_arguments(["--experiment", "resnet18_scheduled"])
        inputs = SimpleNamespace(
            data_root=Path("/tmp/neuroscope-data"),
            approval_dir=Path("/tmp/neuroscope-approval"),
            approval_integrity={"bucket_counts": {"Train": 1882, "Validation": 411, "Test": 399, "Excluded": 178}},
        )
        config = advanced.training_config(
            args,
            inputs,
            advanced.experiment_definition(args.experiment),
            {"total": 1, "trainable": 1, "non_trainable": 0},
            {"type": "cuda", "amp_dtype": "float16"},
        )

        training = config["training"]
        self.assertEqual(training["optimizer"], "AdamW")
        self.assertEqual(training["weight_decay"], 1e-4)
        self.assertEqual(training["training_objective"]["label_smoothing"], 0.05)
        self.assertEqual(training["training_objective"]["applies_to"], "Train_only")
        self.assertEqual(training["validation_objective"]["label_smoothing"], 0.0)
        self.assertEqual(
            training["validation_objective"]["reported_as"],
            "unsmoothed_cross_entropy_and_negative_log_likelihood",
        )
        self.assertEqual(training["scheduler"]["name"], "CosineAnnealingLR")
        self.assertEqual(training["scheduler"]["minimum_learning_rate"], 1e-6)
        self.assertEqual(training["class_weighting"], {"policy": "none", "matches_baseline": True})
        self.assertFalse(training["test_inference_or_evaluation_performed"])
        self.assertEqual(config["data"]["validation_augmentation"], "none")
        self.assertFalse(config["data"]["source_directory_names_used_as_split_assignments"])

    def test_augmentation_is_conservative_and_validation_transform_matches_baseline(self) -> None:
        train_transform, validation_transform = advanced.build_transforms()
        _, baseline_validation_transform = baseline.build_transforms()
        transform_names = [transform.__class__.__name__ for transform in train_transform.transforms]
        affine = train_transform.transforms[1]
        jitter = train_transform.transforms[2]

        self.assertEqual(
            transform_names,
            ["Resize", "RandomAffine", "ColorJitter", "ToTensor", "Normalize"],
        )
        self.assertEqual(list(affine.degrees), [-10.0, 10.0])
        self.assertEqual(affine.translate, (0.05, 0.05))
        self.assertEqual(jitter.brightness, (0.9, 1.1))
        self.assertEqual(jitter.contrast, (0.9, 1.1))
        self.assertEqual(
            repr(validation_transform),
            repr(baseline_validation_transform),
        )
        description = advanced.augmentation_description()
        self.assertEqual(description["random_horizontal_flip_probability"], 0.0)
        self.assertEqual(description["random_vertical_flip_probability"], 0.0)
        self.assertFalse(description["random_crop"])

    def test_scheduler_policy_is_constant_or_cosine_with_the_declared_minimum(self) -> None:
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.AdamW([parameter], lr=1e-4)

        self.assertIsNone(
            advanced.build_scheduler(
                advanced.experiment_definition("resnet18_regularized"), optimizer, epochs=20
            )
        )
        scheduler = advanced.build_scheduler(
            advanced.experiment_definition("resnet18_scheduled"), optimizer, epochs=20
        )
        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        assert scheduler is not None
        self.assertEqual(scheduler.eta_min, 1e-6)
        self.assertEqual(scheduler.T_max, 19)
        learning_rates: list[float] = []
        for _ in range(20):
            learning_rates.append(float(optimizer.param_groups[0]["lr"]))
            optimizer.step()
            scheduler.step()
        self.assertEqual(learning_rates[0], 1e-4)
        self.assertEqual(learning_rates[-1], 1e-6)

    def test_classifier_tail_supports_the_declared_torchvision_models(self) -> None:
        convnext = models.convnext_tiny(weights=None)
        efficientnet = models.efficientnet_b0(weights=None)

        advanced.replace_classifier_tail(convnext, "classifier")
        advanced.replace_classifier_tail(efficientnet, "classifier")

        self.assertEqual(convnext.classifier[-1].out_features, len(baseline.CLASS_TO_INDEX))
        self.assertEqual(efficientnet.classifier[-1].out_features, len(baseline.CLASS_TO_INDEX))

    def test_e00_baseline_directories_are_reserved_even_if_missing(self) -> None:
        args = SimpleNamespace(output_dir=advanced.E00_BASELINE_DIR)
        with patch.object(
            advanced.baseline,
            "resolve_new_output_dir",
            return_value=advanced.E00_BASELINE_DIR.resolve(),
        ):
            with self.assertRaises(advanced.AdvancedTrainingError):
                advanced.resolve_new_output_dir(
                    args, advanced.experiment_definition("resnet18_regularized")
                )

    def test_artifact_contract_contains_every_requested_file(self) -> None:
        self.assertEqual(
            set(advanced.ARTIFACT_FILENAMES),
            {
                "best_model.pt",
                "last_model.pt",
                "history.csv",
                "training_config.json",
                "training_summary.json",
                "validation_predictions.csv",
                "loss_curve.png",
                "accuracy_curve.png",
                "macro_f1_curve.png",
                "validation_confusion_matrix.png",
                "validation_class_metrics.png",
            },
        )
        self.assertEqual(advanced.HISTORY_FIELDS, baseline.HISTORY_FIELDS)
        self.assertEqual(advanced.PREDICTION_FIELDS, baseline.PREDICTION_FIELDS)


class AdvancedEvaluationTests(unittest.TestCase):
    """Verify validation metrics, error reporting, and write contracts without CUDA training."""

    @staticmethod
    def prediction_row(
        path: str,
        true_index: int,
        predicted_index: int,
        probabilities: tuple[float, float, float, float],
    ) -> dict[str, object]:
        row: dict[str, object] = {
            "canonical_source_path": path,
            "true_class_name": baseline.INDEX_TO_CLASS[true_index],
            "true_class_index": true_index,
            "predicted_class_name": baseline.INDEX_TO_CLASS[predicted_index],
            "predicted_class_index": predicted_index,
            "is_correct": true_index == predicted_index,
        }
        for class_index, class_name in baseline.INDEX_TO_CLASS.items():
            row[f"probability_{class_index}_{class_name}"] = probabilities[class_index]
        return row

    def test_metrics_include_balanced_accuracy_per_class_metrics_and_confusion_matrix(self) -> None:
        metrics = advanced.classification_metrics(
            targets=[0, 0, 1, 2, 3],
            predictions=[0, 1, 1, 2, 2],
        )

        self.assertAlmostEqual(metrics["accuracy"], 0.6)
        self.assertAlmostEqual(metrics["macro_f1"], 0.5)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.625)
        self.assertEqual(
            metrics["confusion_matrix"],
            [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0]],
        )
        self.assertEqual(metrics["class_metrics"][0]["support"], 2)
        self.assertAlmostEqual(metrics["class_metrics"][0]["recall"], 0.5)
        self.assertEqual(metrics["class_metrics"][3]["f1"], 0.0)

    def test_error_analysis_reports_high_confidence_and_tumor_presence_errors(self) -> None:
        predictions = [
            self.prediction_row(
                "Validation/glioma_tumor/fn.jpg", 0, 2, (0.01, 0.01, 0.96, 0.02)
            ),
            self.prediction_row(
                "Validation/no_tumor/fp.jpg", 2, 3, (0.03, 0.03, 0.02, 0.92)
            ),
            self.prediction_row(
                "Validation/meningioma_tumor/low.jpg", 1, 0, (0.45, 0.35, 0.1, 0.1)
            ),
        ]
        analysis = advanced.validation_error_analysis(predictions)

        self.assertEqual(analysis["high_confidence_error_threshold"], 0.90)
        self.assertEqual(analysis["high_confidence_errors"]["count"], 2)
        self.assertEqual(analysis["tumor_false_negatives"]["count"], 1)
        self.assertEqual(analysis["tumor_false_positives"]["count"], 1)
        self.assertEqual(
            analysis["tumor_false_negatives"]["records"][0]["canonical_source_path"],
            "Validation/glioma_tumor/fn.jpg",
        )
        self.assertEqual(
            analysis["tumor_false_positives"]["records"][0]["canonical_source_path"],
            "Validation/no_tumor/fp.jpg",
        )

    def test_nonfinite_values_fail_explicitly(self) -> None:
        with self.assertRaises(advanced.AdvancedTrainingError):
            advanced.require_finite_tensor(torch.tensor([math.nan]), "loss")
        with self.assertRaises(advanced.AdvancedTrainingError):
            advanced.validation_error_analysis([], high_confidence_threshold=math.inf)

    def test_history_and_prediction_writers_keep_the_existing_csv_contract(self) -> None:
        history_row = {
            "epoch": 1,
            "train_loss": 0.8,
            "train_accuracy": 0.7,
            "train_macro_f1": 0.6,
            "validation_loss": 0.5,
            "validation_accuracy": 0.8,
            "validation_macro_f1": 0.75,
            "learning_rate": 1e-4,
            "epoch_duration_seconds": 2.0,
            "peak_gpu_memory_mb": 100.0,
        }
        late = self.prediction_row("z/path.jpg", 0, 0, (0.7, 0.1, 0.1, 0.1))
        early = self.prediction_row("a/path.jpg", 1, 1, (0.1, 0.7, 0.1, 0.1))
        with TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            advanced.write_history([history_row], output_dir)
            advanced.write_predictions([late, early], output_dir)
            dashboard_history = intelligence.load_history(output_dir / "history.csv")
            dashboard_predictions = intelligence.read_validation_predictions(
                output_dir / "validation_predictions.csv"
            )
            with (output_dir / "history.csv").open("r", encoding="utf-8", newline="") as source:
                history_reader = csv.DictReader(source)
                self.assertEqual(tuple(history_reader.fieldnames or ()), advanced.HISTORY_FIELDS)
                self.assertEqual(next(history_reader)["epoch"], "1")
            with (output_dir / "validation_predictions.csv").open(
                "r", encoding="utf-8", newline=""
            ) as source:
                prediction_reader = csv.DictReader(source)
                self.assertEqual(tuple(prediction_reader.fieldnames or ()), advanced.PREDICTION_FIELDS)
                rows = list(prediction_reader)
        self.assertEqual(dashboard_history[0]["epoch"], 1)
        self.assertEqual(len(dashboard_predictions), 2)
        self.assertEqual([row["canonical_source_path"] for row in rows], ["a/path.jpg", "z/path.jpg"])

    def test_train_and_validation_loaders_do_not_construct_or_read_a_test_dataset(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            data_root = Path(temporary_directory)
            train_path = "Training/glioma_tumor/train.jpg"
            validation_path = "Testing/meningioma_tumor/validation.jpg"
            for path in (train_path, validation_path):
                image_path = data_root.joinpath(*Path(path).parts)
                image_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (16, 16), color=(120, 80, 40)).save(image_path, format="JPEG")
            train_sample = baseline.ManifestSample(train_path, "glioma_tumor", 0, "a" * 64, "train", "Train")
            validation_sample = baseline.ManifestSample(
                validation_path, "meningioma_tumor", 1, "b" * 64, "validation", "Validation"
            )
            # The Test path intentionally does not exist. Iterating the two returned
            # loaders proves no Test dataset is created or read by this helper.
            missing_test = baseline.ManifestSample(
                "Testing/pituitary_tumor/missing.jpg", "pituitary_tumor", 3, "c" * 64, "test", "Test"
            )
            inputs = SimpleNamespace(
                data_root=data_root,
                samples_by_bucket={
                    "Train": (train_sample,),
                    "Validation": (validation_sample,),
                    "Test": (missing_test,),
                },
            )
            train_loader, validation_loader = advanced.build_data_loaders(
                inputs, batch_size=1, num_workers=0, seed=baseline.SEED
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*pin_memory.*")
                train_batch = next(iter(train_loader))
                validation_batch = next(iter(validation_loader))

        self.assertEqual(train_batch[1].tolist(), [0])
        self.assertEqual(validation_batch[1].tolist(), [1])
        self.assertEqual(len(train_loader.dataset), 1)
        self.assertEqual(len(validation_loader.dataset), 1)


if __name__ == "__main__":
    unittest.main()
