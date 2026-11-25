"""Synthetic offline tests for Phase 10B verified Grad-CAM infrastructure.

These tests intentionally use disposable tensors, temporary files, and synthetic
manifest rows.  They do not read repository MRI data, SageMaker artifacts,
real checkpoints, or Test prediction artifacts.
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as functional

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_multi_model_intelligence as phase09b
import final_strategy_b_dataset as final_dataset
import generate_baseline_intelligence as phase08
import phase10_gradcam as phase10


class Phase10Fixture:
    """Create a small hash-bound synthetic approval bundle without Test images."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.data_root = root / "data" / "raw" / "classification"
        self.approval_dir = root / "reports" / "split_v2" / "approvals" / "fixture"
        self.validation_path = "Testing/glioma_tumor/approved_validation.jpg"
        self.test_path = "Testing/meningioma_tumor/not_resolved_test.jpg"

    def _decoded_hash(self, path: Path) -> str:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened)
            image.load()
            return phase08.planner.decoded_pixel_sha256(image)

    def create(self) -> tuple[phase10.ValidationProjection, Path]:
        image_path = self.data_root / "Testing" / "glioma_tumor" / "approved_validation.jpg"
        image_path.parent.mkdir(parents=True)
        image = Image.new("RGB", (40, 28), color=(12, 90, 170))
        image.save(image_path, format="JPEG")
        decoded_hash = self._decoded_hash(image_path)
        self.approval_dir.mkdir(parents=True)
        rows = [
            self._row(self.validation_path, "glioma_tumor", decoded_hash, "Validation", "group_validation"),
            # This synthetic Test manifest row intentionally has no source file.
            # A narrow projection must not resolve or decode it.
            self._row(self.test_path, "meningioma_tumor", "b" * 64, "Test", "group_test"),
        ]
        manifest_path = self.approval_dir / phase08.APPROVED_MANIFEST_FILENAME
        with manifest_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(final_dataset.APPROVED_MANIFEST_FIELDS))
            writer.writeheader()
            writer.writerows(rows)
        manifest_metadata = {
            "path": phase08.APPROVED_MANIFEST_FILENAME,
            "sha256": phase08.sha256_file(manifest_path),
            "size_bytes": manifest_path.stat().st_size,
        }
        approval = {
            "schema_version": "1.0",
            "approval_version": final_dataset.APPROVAL_VERSION,
            "approval_status": final_dataset.APPROVAL_STATUS,
            "approved_at_utc": "2026-11-25T00:00:00Z",
            "approver_id": "synthetic-test@example.org",
            "approval_rationale": "Synthetic Phase 10B unit test fixture.",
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
                "approved_manifest": phase08.APPROVED_MANIFEST_FILENAME,
                "approval_record": phase08.APPROVAL_RECORD_FILENAME,
            },
        }
        (self.approval_dir / phase08.APPROVAL_RECORD_FILENAME).write_text(json.dumps(approval), encoding="utf-8")
        projection = phase10.load_validation_projection(
            self.approval_dir,
            expected_validation_count=1,
            expected_bucket_counts=None,
        )
        return projection, image_path

    @staticmethod
    def _row(path: str, class_name: str, pixel_hash: str, bucket: str, group: str) -> dict[str, object]:
        return {
            "approval_version": final_dataset.APPROVAL_VERSION,
            "approval_status": final_dataset.APPROVAL_STATUS,
            "final_candidate_version": final_dataset.FINAL_CANDIDATE_VERSION,
            "final_policy_version": final_dataset.FINAL_POLICY_VERSION,
            "parent_strategy_id": final_dataset.split_v2.STRATEGY_B,
            "final_assignment_fingerprint": "a" * 64,
            "canonical_source_path": path,
            "class_name": class_name,
            "pixel_sha256": pixel_hash,
            "exact_group_id": group,
            "strategy_b_proposed_split": "Validation" if bucket == "Validation" else "Test",
            "approved_assignment_bucket": bucket,
            "include_in_approved_manifest": bucket in {"Train", "Validation", "Test"},
            "exclusion_reasons": "[]",
            "evidence_candidate_ids": "[]",
        }


class ValidationProjectionTests(unittest.TestCase):
    """Verify the Phase 10B narrow frozen-Validation boundary."""

    def test_projection_accepts_validation_with_testing_provenance_without_resolving_test(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            fixture = Phase10Fixture(Path(temporary_directory))
            projection, _ = fixture.create()
            self.assertEqual(set(projection.validation_samples), {fixture.validation_path})
            self.assertNotIn(fixture.test_path, projection.validation_samples)
            self.assertEqual(projection.bucket_counts["Validation"], 1)
            self.assertEqual(projection.bucket_counts["Test"], 1)
            loaded = phase10.load_validation_input(projection, fixture.data_root, fixture.validation_path)
            self.assertEqual(tuple(loaded.tensor.shape), (3, 224, 224))
            self.assertEqual(loaded.display_rgb.shape, (224, 224, 3))
            self.assertTrue(loaded.case_id.startswith("case_"))
            with self.assertRaises(phase10.Phase10BError):
                phase10.resolve_validation_image_path(projection, fixture.data_root, fixture.test_path)

    def test_validation_source_snapshot_is_validation_only_and_stable(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            fixture = Phase10Fixture(Path(temporary_directory))
            projection, _ = fixture.create()
            first = phase10.snapshot_validation_sources(projection, fixture.data_root)
            second = phase10.snapshot_validation_sources(projection, fixture.data_root)
            self.assertEqual(first, second)
            self.assertEqual(first["file_count"], 1)
            self.assertEqual(first["scope"], "approved_validation_images_only")
            self.assertTrue(first["decoded_pixel_hashes_verified"])
            self.assertTrue(first["model_input_tensor_fingerprints_verified"])

    def test_projection_exposes_phase09b_approval_identity_without_full_manifest_image_resolution(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            fixture = Phase10Fixture(Path(temporary_directory))
            projection, _ = fixture.create()
            config = {
                "schema_version": "1.0",
                "model": {"architecture": "resnet18", "class_to_index": dict(phase08.CLASS_TO_INDEX)},
                "data": {
                    "approval_integrity": {
                        "approval_status": final_dataset.APPROVAL_STATUS,
                        "approval_version": final_dataset.APPROVAL_VERSION,
                        "final_assignment_fingerprint": projection.final_assignment_fingerprint,
                        "approved_manifest": projection.metadata["approved_manifest"],
                        "bucket_counts": dict(phase08.EXPECTED_BUCKET_COUNTS),
                    }
                },
                "training": {"test_inference_or_evaluation_performed": False},
            }
            summary = {"test_evaluation": {"performed": False}}
            phase09b.validate_experiment_config(phase09b.SPEC_BY_ID["E00"], config, summary, projection)

    def test_unsafe_or_non_validation_path_is_rejected_before_disk_resolution(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            fixture = Phase10Fixture(Path(temporary_directory))
            projection, _ = fixture.create()
            with self.assertRaises(phase10.Phase10BError):
                phase10.resolve_validation_image_path(projection, fixture.data_root, "../Test/secret.jpg")
            with self.assertRaises(phase10.Phase10BError):
                phase10.load_validation_input(projection, fixture.data_root, fixture.test_path)


class AdapterAndGradCamTests(unittest.TestCase):
    """Exercise architecture adapters and numerical Grad-CAM behavior on synthetic tensors."""

    class ToyFeatures(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(1.0))

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            base = functional.adaptive_avg_pool2d(image[:, :1], (7, 7)) * self.scale
            return torch.cat((base, 2.0 * base), dim=1)

    class ToyCamModel(nn.Module):
        def __init__(self, *, nan_output: bool = False, zero_features: bool = False) -> None:
            super().__init__()
            self.features = AdapterAndGradCamTests.ToyFeatures()
            self.classifier = nn.Linear(2, 4, bias=False)
            with torch.no_grad():
                self.classifier.weight.zero_()
                self.classifier.weight[0] = torch.tensor([1.0, 2.0])
            self.nan_output = nan_output
            self.zero_features = zero_features

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            feature = self.features(image)
            if self.zero_features:
                feature = feature * 0.0
            if self.nan_output:
                feature = feature * torch.tensor(float("nan"), device=feature.device)
            return self.classifier(feature.mean(dim=(2, 3)))

    class ToyAdapter:
        @staticmethod
        def target_module(model: nn.Module) -> nn.Module:
            return getattr(model, "features")

    def test_declared_architecture_adapters_resolve_only_approved_target_modules(self) -> None:
        expected = {
            "resnet18": (512, "layer4.1"),
            "convnext_tiny": (768, "features.7"),
            "efficientnet_b0": (1280, "features.8"),
        }
        for architecture, (channels, expected_path) in expected.items():
            adapter = phase10.adapter_for_architecture(architecture)
            model = adapter.build_model(torch.device("cpu"))
            resolution = adapter.resolve(model)
            self.assertEqual(resolution.expected_channels, channels)
            self.assertEqual(resolution.expected_native_height, 7)
            self.assertEqual(resolution.expected_native_width, 7)
            self.assertEqual(resolution.resolved_target_layer_path, expected_path)
            self.assertEqual(model(torch.zeros(1, 3, 224, 224)).shape, (1, 4))
            del model
        with self.assertRaises(phase10.Phase10BError):
            phase10.adapter_for_architecture("unsupported")

    def test_gradcam_matches_standard_weighted_activation_formula_and_cleans_hooks(self) -> None:
        model = self.ToyCamModel()
        adapter = self.ToyAdapter()
        resolution = phase10.TargetLayerResolution("toy", "features", "ToyFeatures", 2, 7, 7)
        gradient = torch.linspace(0.1, 1.0, 224).repeat(224, 1)
        image = torch.zeros(3, 224, 224)
        image[0] = gradient
        result = phase10.compute_gradcam(model, resolution, adapter, image, 0, torch.device("cpu"))
        expected_base = functional.adaptive_avg_pool2d(image[:1].unsqueeze(0), (7, 7)).squeeze().numpy()
        # d(logit_0)/d(feature channels) = [1/49, 2/49], while features are [base, 2*base].
        expected = expected_base * (5.0 / 49.0)
        np.testing.assert_allclose(result.native_cam, expected.astype(np.float32), rtol=1e-5, atol=1e-6)
        self.assertFalse(result.degenerate_map)
        self.assertTrue(result.spatial_comparable)
        self.assertEqual(result.native_resolution, (7, 7))
        self.assertEqual(result.normalized_cam_224.shape, (224, 224))
        self.assertEqual(len(model.features._forward_hooks), 0)

    def test_degenerate_cam_is_preserved_not_promoted_to_spatial_agreement(self) -> None:
        model = self.ToyCamModel(zero_features=True)
        resolution = phase10.TargetLayerResolution("toy", "features", "ToyFeatures", 2, 7, 7)
        result = phase10.compute_gradcam(model, resolution, self.ToyAdapter(), torch.ones(3, 224, 224), 0, torch.device("cpu"))
        self.assertTrue(result.degenerate_map)
        self.assertFalse(result.spatial_comparable)
        self.assertEqual(result.degenerate_reason, "zero_or_near_constant_nonnegative_cam")
        self.assertTrue(np.array_equal(result.native_cam, np.zeros((7, 7), dtype=np.float32)))

    def test_nonfinite_gradcam_intermediate_is_hard_failure_and_hooks_are_removed(self) -> None:
        model = self.ToyCamModel(nan_output=True)
        resolution = phase10.TargetLayerResolution("toy", "features", "ToyFeatures", 2, 7, 7)
        with self.assertRaises(phase10.Phase10BError):
            phase10.compute_gradcam(model, resolution, self.ToyAdapter(), torch.ones(3, 224, 224), 0, torch.device("cpu"))
        self.assertEqual(len(model.features._forward_hooks), 0)


class CheckpointAndParityTests(unittest.TestCase):
    """Exercise strict checkpoint evidence and stored-prediction reproduction gates."""

    @staticmethod
    def history_row() -> dict[str, object]:
        return {
            "epoch": 1,
            "train_loss": 0.8,
            "train_accuracy": 0.7,
            "train_macro_f1": 0.6,
            "validation_loss": 0.4,
            "validation_accuracy": 0.9,
            "validation_macro_f1": 0.9,
            "learning_rate": 1e-4,
            "epoch_duration_seconds": 1.0,
            "peak_gpu_memory_mb": 100.0,
        }

    def make_run(self, root: Path, *, records: tuple[dict[str, object], ...] = ()) -> phase10.ExperimentRun:
        checkpoint = root / "best_model.pt"
        checkpoint.write_bytes(b"synthetic-checkpoint-fingerprint")
        spec = phase09b.SPEC_BY_ID["E00"]
        return phase10.ExperimentRun(
            spec=spec,
            training_dir=root,
            config={"training": {"batch_size": 2}},
            summary={"early_stopping": {"best_epoch": 1, "best_validation_macro_f1": 0.9}},
            history=(self.history_row(),),
            records=records,
            input_fingerprints={},
            checkpoint_path=checkpoint,
            checkpoint_fingerprint=phase10.file_fingerprint(checkpoint, "best_model.pt"),
        )

    def checkpoint_payload(self, state_dict: dict[str, torch.Tensor] | None = None) -> dict[str, object]:
        return {
            "schema_version": "1.0",
            "model_name": "resnet18",
            "pretrained_weights": "ResNet18_Weights.IMAGENET1K_V1",
            "class_to_index": dict(phase08.CLASS_TO_INDEX),
            "epoch": 1,
            "best_epoch": 1,
            "best_validation_macro_f1": 0.9,
            "epoch_metrics": self.history_row(),
            "model_state_dict": state_dict or {"weight": torch.tensor([1.0])},
        }

    def test_checkpoint_identity_requires_best_epoch_first_maximum_and_mapping(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            run = self.make_run(Path(temporary_directory))
            verified = phase10.validate_checkpoint_payload(run, self.checkpoint_payload())
            self.assertTrue(verified["best_epoch_verified"])
            payload = self.checkpoint_payload()
            payload["model_name"] = "efficientnet_b0"
            with self.assertRaises(phase10.Phase10BError):
                phase10.validate_checkpoint_payload(run, payload)
            payload = self.checkpoint_payload()
            payload["best_epoch"] = 2
            with self.assertRaises(phase10.Phase10BError):
                phase10.validate_checkpoint_payload(run, payload)

    def test_strict_state_dict_load_rejects_missing_keys(self) -> None:
        class TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(1))

            def forward(self, value: torch.Tensor) -> torch.Tensor:
                return value

        class TinyAdapter:
            def resolve(self, _: nn.Module) -> phase10.TargetLayerResolution:
                return phase10.TargetLayerResolution("resnet18", "weight", "TinyModel", 1, 7, 7)

        with TemporaryDirectory() as temporary_directory:
            run = self.make_run(Path(temporary_directory))
            payload = self.checkpoint_payload(state_dict={"unexpected": torch.tensor([1.0])})
            with patch.object(phase10, "_checkpoint_payload", return_value=payload), patch.object(
                phase10, "adapter_for_architecture", return_value=TinyAdapter()
            ):
                with self.assertRaises(phase10.Phase10BError):
                    phase10.load_verified_model(
                        run,
                        torch.device("cpu"),
                        model_builder=lambda _, __: TinyModel(),
                    )

    def _projection_for_parity(self, paths: list[str]) -> phase10.ValidationProjection:
        samples = {
            path: phase08.ApprovedValidationSample(
                canonical_source_path=path,
                class_name="glioma_tumor",
                class_index=0,
                exact_group_id=f"group_{index}",
                pixel_sha256="a" * 64,
            )
            for index, path in enumerate(paths)
        }
        return phase10.ValidationProjection(
            approval_dir=Path("/tmp/approval"),
            approval_record_path=Path("/tmp/approval/approval_record.json"),
            approved_manifest_path=Path("/tmp/approval/approved_final_split_manifest.csv"),
            approval_record={},
            approval_metadata={"approved_manifest": {"sha256": "a" * 64, "size_bytes": 1}},
            final_assignment_fingerprint="b" * 64,
            validation_samples=samples,
            bucket_counts={"Train": 0, "Validation": len(paths), "Test": 0, "Excluded": 0},
        )

    def _record(self, path: str, probabilities: list[float]) -> dict[str, object]:
        prediction = int(np.argmax(probabilities))
        return {
            "canonical_source_path": path,
            "true_class_name": "glioma_tumor",
            "true_class_index": 0,
            "predicted_class_name": phase08.INDEX_TO_CLASS[prediction],
            "predicted_class_index": prediction,
            "is_correct": prediction == 0,
            "probabilities": probabilities,
        }

    def test_prediction_parity_accepts_exact_probabilities_and_rejects_threshold_violation(self) -> None:
        class ParityModel(nn.Module):
            def forward(self, images: torch.Tensor) -> torch.Tensor:
                marker = images[:, 0, 0, 0]
                return torch.stack((marker + 1.0, marker * 0.0, -marker, -marker - 1.0), dim=1)

        paths = ["Training/glioma_tumor/a.jpg", "Testing/glioma_tumor/b.jpg"]
        tensors = {
            paths[0]: torch.zeros(3, 224, 224),
            paths[1]: torch.ones(3, 224, 224),
        }
        model = ParityModel()
        expected = {
            path: torch.softmax(model(tensor.unsqueeze(0)).float(), dim=1)[0].tolist()
            for path, tensor in tensors.items()
        }
        records = tuple(self._record(path, expected[path]) for path in paths)
        with TemporaryDirectory() as temporary_directory:
            run = self.make_run(Path(temporary_directory), records=records)
            projection = self._projection_for_parity(paths)

            def fake_load(_: object, __: object, path: str, **___: object) -> phase10.LoadedValidationInput:
                tensor = tensors[path]
                return phase10.LoadedValidationInput(
                    canonical_source_path=path,
                    case_id=phase10.case_identifier(path),
                    tensor=tensor,
                    display_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
                    source_file_sha256="a" * 64,
                    decoded_pixel_sha256="b" * 64,
                    model_input_tensor_sha256=phase10.sha256_bytes(tensor.numpy().tobytes()),
                )

            with patch.object(phase10, "load_validation_input", side_effect=fake_load):
                report = phase10.reproduce_stored_predictions(
                    model,
                    run,
                    projection,
                    Path("/unused"),
                    torch.device("cpu"),
                    use_amp=False,
                    expected_validation_count=2,
                )
            self.assertTrue(report.accepted)
            self.assertEqual(len(report.records), 2)
            self.assertTrue(all(row["predicted_class_matches"] for row in report.records))
            self.assertEqual(report.runtime_precision_mode, "cpu_fp32_test_only")

            invalid_records = list(records)
            invalid_records[0] = dict(invalid_records[0])
            invalid_records[0]["probabilities"] = [expected[paths[0]][0] + 2e-5, *expected[paths[0]][1:]]
            invalid_run = self.make_run(Path(temporary_directory), records=tuple(invalid_records))
            with patch.object(phase10, "load_validation_input", side_effect=fake_load):
                rejected = phase10.reproduce_stored_predictions(
                    model,
                    invalid_run,
                    projection,
                    Path("/unused"),
                    torch.device("cpu"),
                    use_amp=False,
                    expected_validation_count=2,
                )
            self.assertFalse(rejected.accepted)
            with self.assertRaises(phase10.PredictionParityError):
                phase10.assert_parity_accepted(rejected)


class PilotSelectionAndDeduplicationTests(unittest.TestCase):
    """Verify deterministic 16-case selection and logical/physical separation."""

    @staticmethod
    def case_row(index: int) -> dict[str, object]:
        true_index = index % 4
        incorrect = index % 6
        predictions: dict[str, dict[str, object]] = {}
        for position, spec in enumerate(phase09b.EXPERIMENT_REGISTRY):
            wrong = (incorrect == 1 and position == 0) or (incorrect == 2 and position < 3) or (incorrect == 3) or (index % 7 == 0 and position == 1)
            predicted_index = (true_index + 1) % 4 if wrong else true_index
            predictions[spec.identifier] = {
                "predicted_class_name": phase08.INDEX_TO_CLASS[predicted_index],
                "predicted_class_index": predicted_index,
                "is_correct": not wrong,
                "is_high_confidence_error": wrong and index % 2 == 0,
            }
        error_ids = [identifier for identifier, value in predictions.items() if not bool(value["is_correct"])]
        return {
            "canonical_source_path": f"Training/{phase08.INDEX_TO_CLASS[true_index]}/case_{index:03d}.jpg",
            "true_class_name": phase08.INDEX_TO_CLASS[true_index],
            "true_class_index": true_index,
            "model_count_incorrect": len(error_ids),
            "models_disagree": len({item["predicted_class_name"] for item in predictions.values()}) > 1,
            "common_failure": len(error_ids) == 5,
            "all_models_correct": not error_ids,
            "baseline_corrected_by": ["E01"] if index % 8 == 0 else [],
            "new_error_introduced_by": ["E04"] if index % 9 == 0 else [],
            "predictions": predictions,
        }

    def test_selection_is_deterministic_exactly_sixteen_and_reports_empty_cohorts(self) -> None:
        cases = [self.case_row(index) for index in range(24)]
        first = phase10.select_pilot_cases(cases, [cases[5]["canonical_source_path"]])
        second = phase10.select_pilot_cases(list(reversed(cases)), [cases[5]["canonical_source_path"]])
        self.assertEqual(first.selected_rows, second.selected_rows)
        self.assertEqual(len(first.selected_rows), 16)
        self.assertEqual(len({row["case_id"] for row in first.selected_rows}), 16)
        anchors = [row for row in first.selected_rows if "class_anchor" in str(row["selection_reasons"])]
        self.assertEqual({row["true_class_name"] for row in anchors}, set(phase08.CLASS_NAMES))
        self.assertIn("all_model_failure", first.available_cohorts)

    def test_logical_modes_reference_one_physical_asset_when_targets_match(self) -> None:
        cases = [self.case_row(index) for index in range(24)]
        selection = phase10.select_pilot_cases(cases, [])
        runs: list[phase10.ExperimentRun] = []
        for spec in phase09b.EXPERIMENT_REGISTRY:
            records = []
            for selected in selection.selected_rows:
                true_index = int(selected["true_class_index"])
                predicted_index = true_index
                records.append(
                    {
                        "canonical_source_path": selected["canonical_source_path"],
                        "true_class_name": selected["true_class_name"],
                        "true_class_index": true_index,
                        "predicted_class_name": phase08.INDEX_TO_CLASS[predicted_index],
                        "predicted_class_index": predicted_index,
                        "is_correct": True,
                    }
                )
            runs.append(
                phase10.ExperimentRun(
                    spec=spec,
                    training_dir=Path("/tmp") / spec.identifier,
                    config={},
                    summary={},
                    history=(),
                    records=tuple(records),
                    input_fingerprints={},
                    checkpoint_path=Path("/tmp") / f"{spec.identifier}.pt",
                    checkpoint_fingerprint={"sha256": "a" * 64, "size_bytes": 1, "path": "synthetic"},
                )
            )
        physical, logical = phase10.build_explanation_plans(selection, runs)
        self.assertEqual(len(logical), 240)
        self.assertEqual(len(physical), 80)
        grouped: dict[tuple[str, str], list[phase10.LogicalExplanationPlan]] = {}
        for item in logical:
            grouped.setdefault((item.case_id, item.experiment_id), []).append(item)
        self.assertTrue(all(len({item.physical_id for item in values}) == 1 for values in grouped.values()))
        self.assertTrue(all(item.retrospective_research_analysis_only for item in logical if item.target_mode != "predicted_class"))

    def test_wrong_prediction_creates_one_additional_physical_map_but_common_and_truth_remain_deduplicated(self) -> None:
        cases = [self.case_row(index) for index in range(24)]
        selection = phase10.select_pilot_cases(cases, [])
        first_path = str(selection.selected_rows[0]["canonical_source_path"])
        runs: list[phase10.ExperimentRun] = []
        for spec in phase09b.EXPERIMENT_REGISTRY:
            records = []
            for selected in selection.selected_rows:
                true_index = int(selected["true_class_index"])
                predicted_index = (true_index + 1) % 4 if spec.identifier == "E00" and selected["canonical_source_path"] == first_path else true_index
                records.append(
                    {
                        "canonical_source_path": selected["canonical_source_path"],
                        "true_class_name": selected["true_class_name"],
                        "true_class_index": true_index,
                        "predicted_class_name": phase08.INDEX_TO_CLASS[predicted_index],
                        "predicted_class_index": predicted_index,
                        "is_correct": predicted_index == true_index,
                    }
                )
            runs.append(
                phase10.ExperimentRun(
                    spec=spec, training_dir=Path("/tmp") / spec.identifier, config={}, summary={}, history=(), records=tuple(records),
                    input_fingerprints={}, checkpoint_path=Path("/tmp") / f"{spec.identifier}.pt",
                    checkpoint_fingerprint={"sha256": "a" * 64, "size_bytes": 1, "path": "synthetic"},
                )
            )
        physical, logical = phase10.build_explanation_plans(selection, runs)
        self.assertEqual(len(physical), 81)
        first_e00 = [item for item in logical if item.case_id == phase10.case_identifier(first_path) and item.experiment_id == "E00"]
        by_mode = {item.target_mode: item for item in first_e00}
        self.assertNotEqual(by_mode["predicted_class"].physical_id, by_mode["ground_truth_class"].physical_id)
        self.assertEqual(by_mode["ground_truth_class"].physical_id, by_mode["common_target_class"].physical_id)


class ArtifactSafetyTests(unittest.TestCase):
    """Verify compact asset integrity, previews, and create-only publication behavior."""

    def fake_run(self, root: Path) -> phase10.ExperimentRun:
        checkpoint = root / "checkpoint.pt"
        checkpoint.write_bytes(b"checkpoint")
        return phase10.ExperimentRun(
            spec=phase09b.SPEC_BY_ID["E00"],
            training_dir=root,
            config={},
            summary={},
            history=(),
            records=(),
            input_fingerprints={},
            checkpoint_path=checkpoint,
            checkpoint_fingerprint=phase10.file_fingerprint(checkpoint, "checkpoint"),
        )

    def test_physical_asset_uses_nonpickle_npz_hashes_and_detects_tampering(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            run = self.fake_run(root)
            path = "Training/glioma_tumor/case.jpg"
            plan = phase10.PhysicalExplanationPlan(
                physical_id=phase10.physical_identifier(phase10.case_identifier(path), "E00", 0),
                case_id=phase10.case_identifier(path),
                canonical_source_path=path,
                experiment_id="E00",
                architecture="resnet18",
                target_class_index=0,
                target_class_name="glioma_tumor",
                logical_modes=("predicted_class", "ground_truth_class", "common_target_class"),
            )
            native = np.arange(49, dtype=np.float32).reshape(7, 7)
            normalized = native / native.max()
            result = phase10.CamResult(
                target_class_index=0,
                target_class_name="glioma_tumor",
                logits_probabilities_fp32=(0.8, 0.1, 0.05, 0.05),
                predicted_class_index_fp32=0,
                activation_shape=(1, 512, 7, 7),
                gradient_shape=(1, 512, 7, 7),
                native_cam=native,
                normalized_cam_224=np.asarray(
                    functional.interpolate(torch.from_numpy(normalized).reshape(1, 1, 7, 7), size=(224, 224), mode="bilinear", align_corners=False).squeeze(),
                    dtype=np.float32,
                ),
                activation_statistics={"minimum": 0.0, "maximum": 1.0, "mean": 0.5, "sum": 49.0},
                gradient_statistics={"minimum": 0.0, "maximum": 1.0, "mean": 0.5, "sum": 49.0},
                cam_statistics={"native_minimum": 0.0, "native_maximum": 48.0, "positive_activation_mass": float(native.sum()), "positive_pixel_count": 48.0, "normalized_display_minimum": 0.0, "normalized_display_maximum": 1.0},
                native_resolution=(7, 7),
                degenerate_map=False,
                degenerate_reason=None,
                spatial_comparable=True,
                normalization_method="synthetic-test",
            )
            loaded = phase10.LoadedValidationInput(
                canonical_source_path=path,
                case_id=plan.case_id,
                tensor=torch.zeros(3, 224, 224),
                display_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
                source_file_sha256="a" * 64,
                decoded_pixel_sha256="b" * 64,
                model_input_tensor_sha256="c" * 64,
            )
            resolution = phase10.TargetLayerResolution("resnet18", "layer4.1", "BasicBlock", 512, 7, 7)
            parity_row = {"stored_predicted_class_index": 0, **{f"stored_probability_{index}_{phase08.INDEX_TO_CLASS[index]}": value for index, value in enumerate(result.logits_probabilities_fp32)}}
            row = phase10.write_physical_cam_artifact(
                root,
                plan,
                result,
                loaded,
                run=run,
                target_layer=resolution,
                checkpoint_provenance={},
                parity_row=parity_row,
            )
            verified = phase10.verify_physical_asset(root, row)
            self.assertTrue(verified["verified"])
            native_path = root / row["native_cam_path"]
            with np.load(native_path, allow_pickle=False) as archive:
                self.assertEqual(archive.files, ["cam_native"])
            native_path.write_bytes(b"tampered")
            with self.assertRaises(phase10.Phase10BError):
                phase10.verify_physical_asset(root, row)

    def test_create_only_publisher_never_replaces_an_existing_bundle(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            staging_one = root / "staging_one"
            staging_one.mkdir()
            (staging_one / "record.txt").write_text("first", encoding="utf-8")
            output = root / "phase10b_output"
            phase10.publish_staged_bundle(staging_one, output, completed=True)
            staging_two = root / "staging_two"
            staging_two.mkdir()
            (staging_two / "record.txt").write_text("second", encoding="utf-8")
            with self.assertRaises(phase10.Phase10BError):
                phase10.publish_staged_bundle(staging_two, output, completed=True)
            self.assertEqual((output / "record.txt").read_text(encoding="utf-8"), "first")
    def test_synthetic_full_pilot_bundle_has_readable_review_and_verifies_end_to_end(self) -> None:
        # This intentionally patches every model/data boundary. It exercises the
        # Phase 10B publisher using synthetic tensors only, never a real MRI or
        # checkpoint artifact.
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            cases = [PilotSelectionAndDeduplicationTests.case_row(index) for index in range(24)]
            selection = phase10.select_pilot_cases(cases, [])
            runs: list[phase10.ExperimentRun] = []
            parity_reports: list[phase10.ParityReport] = []
            for spec in phase09b.EXPERIMENT_REGISTRY:
                records = []
                parity = []
                for selected in selection.selected_rows:
                    path = str(selected["canonical_source_path"])
                    truth = int(selected["true_class_index"])
                    predicted_index = 0
                    probabilities = [0.97, 0.01, 0.01, 0.01]
                    records.append({
                        "canonical_source_path": path,
                        "true_class_name": selected["true_class_name"],
                        "true_class_index": truth,
                        "predicted_class_name": phase08.INDEX_TO_CLASS[predicted_index],
                        "predicted_class_index": predicted_index,
                        "is_correct": predicted_index == truth,
                        "max_softmax_probability": 0.97,
                    })
                    parity_row = {
                        "experiment_id": spec.identifier,
                        "canonical_source_path": path,
                        "case_id": selected["case_id"],
                        "true_class_name": selected["true_class_name"],
                        "true_class_index": truth,
                        "stored_predicted_class_name": phase08.INDEX_TO_CLASS[predicted_index],
                        "stored_predicted_class_index": predicted_index,
                        "reproduced_predicted_class_name": phase08.INDEX_TO_CLASS[predicted_index],
                        "reproduced_predicted_class_index": predicted_index,
                        "stored_is_correct": predicted_index == truth,
                        "reproduced_is_correct": predicted_index == truth,
                        **{f"stored_probability_{index}_{phase08.INDEX_TO_CLASS[index]}": probabilities[index] for index in range(4)},
                        **{f"reproduced_probability_{index}_{phase08.INDEX_TO_CLASS[index]}": probabilities[index] for index in range(4)},
                        "max_absolute_probability_difference": 0.0,
                        "max_relative_probability_difference": 0.0,
                        "l1_probability_difference": 0.0,
                        "predicted_class_matches": True,
                        "correctness_matches": True,
                        "within_absolute_tolerance": True,
                        "runtime_precision_mode": "cpu_fp32_test_only",
                        "batch_size": 2,
                        "model_input_tensor_sha256": "c" * 64,
                        "source_file_sha256": "a" * 64,
                        "decoded_pixel_sha256": "b" * 64,
                        "status": "accepted",
                    }
                    parity.append(parity_row)
                checkpoint = root / f"{spec.identifier}.pt"
                checkpoint.write_bytes(spec.identifier.encode("utf-8"))
                runs.append(phase10.ExperimentRun(
                    spec=spec, training_dir=root / spec.identifier, config={}, summary={}, history=(), records=tuple(records),
                    input_fingerprints={}, checkpoint_path=checkpoint,
                    checkpoint_fingerprint=phase10.file_fingerprint(checkpoint, f"{spec.identifier} checkpoint"),
                ))
                parity_reports.append(phase10.ParityReport(spec.identifier, tuple(parity), 0.01, "cpu_fp32_test_only", 2, True, 0))
            approval_dir = root / "approval"
            approval_dir.mkdir()
            approval_record = approval_dir / "approval_record.json"
            manifest = approval_dir / "approved_final_split_manifest.csv"
            approval_record.write_text("{}", encoding="utf-8")
            manifest.write_text("header\\n", encoding="utf-8")
            projection = phase10.ValidationProjection(
                approval_dir=approval_dir,
                approval_record_path=approval_record,
                approved_manifest_path=manifest,
                approval_record={"approval_version": final_dataset.APPROVAL_VERSION, "approval_status": final_dataset.APPROVAL_STATUS},
                approval_metadata={"approved_manifest": {"sha256": "a" * 64, "size_bytes": 1}},
                final_assignment_fingerprint="d" * 64,
                validation_samples={},
                bucket_counts={"Train": 0, "Validation": 16, "Test": 0, "Excluded": 0},
            )
            snapshot = {"scope": "synthetic_test_only", "tree_sha256": "e" * 64, "file_count": 16}
            preflight = phase10.Phase10Preflight(
                projection=projection,
                runs=tuple(runs),
                checkpoint_provenance={spec.identifier: {"target_layer": {"resolved_target_layer_path": "features"}} for spec in phase09b.EXPERIMENT_REGISTRY},
                parity_reports=tuple(parity_reports),
                source_snapshot_before=snapshot,
                source_snapshot_after_parity=snapshot,
                pilot_selection=selection,
                benchmark=phase10.BenchmarkAccumulator.create(),
            )
            resolution = phase10.TargetLayerResolution("toy", "features", "ToyFeatures", 2, 7, 7)
            source_tensor = torch.zeros(3, 224, 224)
            source_tensor[0] = torch.linspace(0.1, 1.0, 224).repeat(224, 1)

            class ToyAdapter:
                @staticmethod
                def target_module(model: nn.Module) -> nn.Module:
                    return getattr(model, "features")

            def fake_model_load(run: phase10.ExperimentRun, _: torch.device, **__: object) -> tuple[nn.Module, phase10.TargetLayerResolution, dict[str, object]]:
                return AdapterAndGradCamTests.ToyCamModel(), resolution, {"target_layer": {"resolved_target_layer_path": "features"}}

            def fake_input(_: object, __: object, path: str, **___: object) -> phase10.LoadedValidationInput:
                return phase10.LoadedValidationInput(
                    canonical_source_path=path,
                    case_id=phase10.case_identifier(path),
                    tensor=source_tensor,
                    display_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
                    source_file_sha256="a" * 64,
                    decoded_pixel_sha256="b" * 64,
                    model_input_tensor_sha256="c" * 64,
                )

            output = root / "pilot_output"
            with patch.object(phase10, "load_verified_model", side_effect=fake_model_load), patch.object(
                phase10, "adapter_for_architecture", return_value=ToyAdapter()
            ), patch.object(phase10, "load_validation_input", side_effect=fake_input), patch.object(
                phase10, "snapshot_validation_sources", return_value=snapshot
            ), patch.object(phase10, "current_immutable_evidence_fingerprints", return_value={"stable": True}):
                result = phase10.run_pilot(preflight, root / "unused", torch.device("cpu"), output)
            self.assertEqual(result, output)
            verified = phase10.verify_pilot_bundle(output)
            self.assertTrue(verified["completed_bundle_verified"])
            self.assertEqual(verified["logical_explanation_count"], 240)
            self.assertGreaterEqual(verified["physical_explanation_count"], 80)
            review = (output / "pilot_review.html").read_text(encoding="utf-8")
            self.assertIn("minmax(430px,1fr)", review)
            self.assertIn("Retrospective research only", review)
            self.assertNotIn(phase10.INCOMPLETE_MARKER, {item.name for item in output.iterdir()})


if __name__ == "__main__":
    unittest.main()
