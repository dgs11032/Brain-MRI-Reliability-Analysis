"""Synthetic offline tests for Phase 10B.2 precision-aware Grad-CAM.

No test opens project MRI data, SageMaker checkpoint artifacts, or Test prediction
artifacts. All source records, tensors, and output bundles are temporary fixtures.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_multi_model_intelligence as phase09b
import phase10_gradcam as phase10
import phase10b2_precision_gradcam as b2


class ToyFeatures(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        base = functional.adaptive_avg_pool2d(image[:, :1], (7, 7)) * self.scale
        return torch.cat((base, 2.0 * base), dim=1)


class ToyModel(nn.Module):
    def __init__(self, *, zero_feature: bool = False, nan_feature: bool = False) -> None:
        super().__init__()
        self.features = ToyFeatures()
        self.classifier = nn.Linear(2, 4, bias=False)
        with torch.no_grad():
            self.classifier.weight.zero_()
            self.classifier.weight[0] = torch.tensor([1.0, 2.0])
            self.classifier.weight[1] = torch.tensor([0.25, 0.0])
        self.zero_feature = zero_feature
        self.nan_feature = nan_feature

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feature = self.features(image)
        if self.zero_feature:
            feature = feature * 0.0
        if self.nan_feature:
            feature = feature * torch.tensor(float("nan"), device=feature.device)
        return self.classifier(feature.mean(dim=(2, 3)))


class ToyAdapter:
    @staticmethod
    def target_module(model: nn.Module) -> nn.Module:
        return getattr(model, "features")


def loaded(path: str, marker: float = 1.0) -> phase10.LoadedValidationInput:
    tensor = torch.zeros(3, 224, 224)
    tensor[0] = torch.linspace(0.1, 1.0, 224).repeat(224, 1) * marker
    return phase10.LoadedValidationInput(
        canonical_source_path=path,
        case_id=phase10.case_identifier(path),
        tensor=tensor,
        display_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
        source_file_sha256="a" * 64,
        decoded_pixel_sha256="b" * 64,
        model_input_tensor_sha256=phase10.sha256_bytes(tensor.numpy().tobytes()),
    )


def run_for(root: Path, identifier: str, records: list[dict[str, object]]) -> phase10.ExperimentRun:
    checkpoint = root / f"{identifier}.pt"
    checkpoint.write_bytes(identifier.encode("utf-8"))
    spec = phase09b.SPEC_BY_ID[identifier]
    return phase10.ExperimentRun(
        spec=spec,
        training_dir=root / identifier,
        config={"training": {"batch_size": 32}},
        summary={},
        history=(),
        records=tuple(records),
        input_fingerprints={"training_config_json": {}, "training_summary_json": {}, "history_csv": {}, "validation_predictions_csv": {}, "best_model_pt": {}},
        checkpoint_path=checkpoint,
        checkpoint_fingerprint=phase10.file_fingerprint(checkpoint, f"{identifier} checkpoint"),
    )


def simple_record(path: str, true_index: int, predicted_index: int, *, high_error: bool = False) -> dict[str, object]:
    probabilities = [0.02, 0.02, 0.02, 0.02]
    probabilities[predicted_index] = 0.90
    if predicted_index != true_index:
        probabilities[true_index] = 0.06
    else:
        probabilities[true_index] = 0.94
    return {
        "canonical_source_path": path,
        "true_class_name": phase10.phase08.INDEX_TO_CLASS[true_index],
        "true_class_index": true_index,
        "predicted_class_name": phase10.phase08.INDEX_TO_CLASS[predicted_index],
        "predicted_class_index": predicted_index,
        "is_correct": predicted_index == true_index,
        "probabilities": probabilities,
        "is_high_confidence_error": high_error,
    }


def b1_row(identifier: str, path: str, true_index: int, predicted_index: int, condition: str, margin: float = 0.1) -> dict[str, object]:
    probabilities = [0.02, 0.02, 0.02, 0.02]
    probabilities[predicted_index] = 0.90
    if predicted_index != true_index:
        probabilities[true_index] = 0.06
    else:
        probabilities[true_index] = 0.94
    return {
        "experiment_id": identifier,
        "canonical_source_path": path,
        "condition_id": condition,
        "predicted_class_index": predicted_index,
        "top_1_top_2_margin": margin,
        **{f"probability_{index}_{phase10.phase08.INDEX_TO_CLASS[index]}": probabilities[index] for index in range(4)},
    }


class PrecisionContractTests(unittest.TestCase):
    def test_contract_qualified_physical_ids_never_collide(self) -> None:
        case_id = phase10.case_identifier("Training/glioma_tumor/example.jpg")
        amp = b2._b2_physical_id(case_id, "E04", "single_amp_batch1", 3)
        fp32 = b2._b2_physical_id(case_id, "E04", "single_fp32_batch1", 3)
        original = b2._b2_physical_id(case_id, "E04", "original_amp_batch32", 3)
        self.assertEqual(len({amp, fp32, original}), 3)
        self.assertEqual([item.identifier for item in b2.CONTRACTS], ["original_amp_batch32", "single_amp_batch1", "single_fp32_batch1"])

    def test_selected_image_activation_and_gradient_are_extracted_from_batch_contract(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first = loaded("Training/glioma_tumor/a.jpg", 0.5)
            selected = loaded("Training/glioma_tumor/b.jpg", 1.0)
            run = run_for(root, "E04", [simple_record(first.canonical_source_path, 0, 0), simple_record(selected.canonical_source_path, 0, 0)])
            resolution = phase10.TargetLayerResolution("toy", "features", "ToyFeatures", 2, 7, 7)
            result = b2.compute_precision_aware_cam(
                ToyModel(),
                ToyAdapter(),
                resolution,
                b2.CONTRACT_BY_ID["original_amp_batch32"],
                [first, selected],
                1,
                run,
                0,
                torch.device("cpu"),
            )
            self.assertEqual(result.activation_shape, (1, 2, 7, 7))
            self.assertEqual(result.gradient_shape, (1, 2, 7, 7))
            self.assertGreater(result.gradient_nonzero_count, 0)
            self.assertEqual(result.forward.selected_index, 1)
            self.assertEqual(result.forward.canonical_source_path, selected.canonical_source_path)
            self.assertFalse(result.degenerate_map)

    def test_degenerate_and_nonfinite_maps_remain_distinguishable(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            sample = loaded("Training/glioma_tumor/a.jpg")
            run = run_for(root, "E04", [simple_record(sample.canonical_source_path, 0, 0)])
            resolution = phase10.TargetLayerResolution("toy", "features", "ToyFeatures", 2, 7, 7)
            degenerate = b2.compute_precision_aware_cam(
                ToyModel(zero_feature=True), ToyAdapter(), resolution, b2.CONTRACT_BY_ID["single_amp_batch1"], [sample], 0, run, 0, torch.device("cpu")
            )
            self.assertTrue(degenerate.degenerate_map)
            self.assertFalse(degenerate.spatial_comparable)
            with self.assertRaises(b2.PrecisionAwareGradCamError):
                b2.compute_precision_aware_cam(
                    ToyModel(nan_feature=True), ToyAdapter(), resolution, b2.CONTRACT_BY_ID["single_fp32_batch1"], [sample], 0, run, 0, torch.device("cpu")
                )

    def test_precision_flip_target_set_preserves_predicted_and_ground_truth_classes(self) -> None:
        path = "Training/meningioma_tumor/m (133).jpg"
        stored = simple_record(path, 1, 3)
        def forward(contract: str, prediction: int) -> b2.ContractForward:
            return b2.ContractForward(
                contract=b2.CONTRACT_BY_ID[contract], pilot_case_id="", case_id=phase10.case_identifier(path), experiment_id="E04", canonical_source_path=path,
                selected_index=0, batch_paths=(path,), logits=(0.0, 0.0, 0.0, 0.0), probabilities=(0.04, 0.45, 0.01, 0.50),
                predicted_class_index=prediction, is_correct=prediction == 1, input_dtype="float32", model_parameter_dtype="float32",
                logits_dtype="float32", probabilities_dtype="float32", logits_require_grad=True, runtime_precision_mode="cpu_fp32_synthetic_test_only",
                forward_runtime_seconds=0.0, peak_allocated_gpu_bytes=None, peak_reserved_gpu_bytes=None,
            )
        targets = b2._target_sources(stored, {
            "original_amp_batch32": forward("original_amp_batch32", 3),
            "single_amp_batch1": forward("single_amp_batch1", 3),
            "single_fp32_batch1": forward("single_fp32_batch1", 1),
        })
        self.assertEqual(set(targets), {1, 3})
        self.assertIn("original_stored_predicted_class", targets[3])
        self.assertIn("fp32_execution_predicted_class", targets[1])
        self.assertIn("ground_truth_class", targets[1])


class SelectionAndSpatialTests(unittest.TestCase):
    def make_inputs(self, root: Path) -> b2.B2Inputs:
        sensitive = list(b2.PRECISION_SENSITIVE_E04_PATHS)
        other = [f"Training/glioma_tumor/case_{index:03d}.jpg" for index in range(407)]
        paths = sensitive + other
        samples = {
            path: phase10.phase08.ApprovedValidationSample(
                canonical_source_path=path,
                class_name="meningioma_tumor" if "meningioma" in path else "glioma_tumor",
                class_index=1 if "meningioma" in path else 0,
                exact_group_id=f"group_{index}", pixel_sha256="a" * 64,
            )
            for index, path in enumerate(paths)
        }
        projection = phase10.ValidationProjection(
            approval_dir=root, approval_record_path=root / "approval.json", approved_manifest_path=root / "manifest.csv",
            approval_record={}, approval_metadata={"approved_manifest": {}}, final_assignment_fingerprint="b" * 64,
            validation_samples=samples, bucket_counts={"Train": 0, "Validation": 411, "Test": 0, "Excluded": 0},
        )
        runs = []
        diagnostics: dict[tuple[str, str, str], dict[str, object]] = {}
        preflight: dict[tuple[str, str], dict[str, object]] = {}
        for spec in phase09b.EXPERIMENT_REGISTRY:
            records = []
            for index, path in enumerate(paths):
                true_index = samples[path].class_index
                a_prediction = 3 if spec.identifier == "E04" and path in sensitive else true_index
                records.append(simple_record(path, true_index, a_prediction, high_error=(a_prediction != true_index and index % 5 == 0)))
                for condition in "ABCDEF":
                    prediction = a_prediction
                    if spec.identifier == "E04" and path in sensitive and condition in {"C", "D", "F"}:
                        prediction = true_index
                    diagnostics[(spec.identifier, path, condition)] = b1_row(spec.identifier, path, true_index, prediction, condition, margin=0.01 if index < 20 else 0.5)
                preflight[(spec.identifier, path)] = {
                    "reproduced_predicted_class_name": phase10.phase08.INDEX_TO_CLASS[a_prediction],
                    "reproduced_predicted_class_index": a_prediction,
                    **{f"reproduced_probability_{item}_{phase10.phase08.INDEX_TO_CLASS[item]}": simple_record(path, true_index, a_prediction)["probabilities"][item] for item in range(4)},
                }
            runs.append(run_for(root, spec.identifier, records))
        return b2.B2Inputs(
            preflight_dir=root, diagnostic_dir=root, projection=projection, runs=tuple(runs), preflight_inputs={"approval": {}, "experiments": {}, "preprocessing_fingerprint": phase10.preprocessing_fingerprint()},
            diagnostic_inputs={"approval": {}, "experiments": {}, "preprocessing_fingerprint": phase10.preprocessing_fingerprint()},
            preflight_parity_by_key=preflight, diagnostic_by_key=diagnostics, input_fingerprints={"approval": {}, "experiments": {}, "preprocessing_fingerprint": phase10.preprocessing_fingerprint()},
        )

    def test_selection_contains_all_confirmed_e04_sensitive_cases_and_all_model_families(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            inputs = self.make_inputs(Path(temporary_directory))
            selection = b2.select_precision_aware_pilot(inputs)
            sensitive = {row["canonical_source_path"] for row in selection.rows if row["experiment_id"] == "E04" and row["precision_sensitive_case"]}
            self.assertEqual(sensitive, set(b2.PRECISION_SENSITIVE_E04_PATHS))
            self.assertEqual(len(selection.rows), b2.PILOT_CASE_COUNT)
            self.assertEqual({row["experiment_id"] for row in selection.rows}, {"E00", "E01", "E02", "E03", "E04"})
            selected_tags = set().union(*(set(str(row["cohort_membership"]).split("|")) for row in selection.rows))
            self.assertTrue({"correct_prediction", "incorrect_prediction", "high_confidence_error", "low_margin_prediction"}.issubset(selected_tags))

    def test_execution_keeps_contracts_separate_and_generates_condition_qualified_maps(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            inputs = self.make_inputs(root)
            selection = b2.select_precision_aware_pilot(inputs)
            snapshot = {"scope": "synthetic", "tree_sha256": "f" * 64, "file_count": 411}
            resolution = phase10.TargetLayerResolution("toy", "features", "ToyFeatures", 2, 7, 7)

            def fake_input(_: object, __: object, path: str, **___: object) -> phase10.LoadedValidationInput:
                return loaded(path, 1.0)

            def fake_loader(_: phase10.ExperimentRun, __: torch.device) -> tuple[nn.Module, phase10.TargetLayerResolution, dict[str, object]]:
                return ToyModel(), resolution, {"target_layer": {"resolved_target_layer_path": "features"}}

            with patch.object(phase10, "load_validation_input", side_effect=fake_input), patch.object(
                b2, "_source_snapshot_for_b2_paths", return_value=snapshot
            ), patch.object(phase10, "adapter_for_architecture", return_value=ToyAdapter()), patch.object(
                b2, "_current_fingerprints", return_value={"stable": True}
            ):
                execution = b2.execute_precision_aware_pilot(
                    inputs, selection, root / "unused", torch.device("cpu"), model_loader=fake_loader
                )
            self.assertEqual(len(execution.execution_rows), 36)
            self.assertGreaterEqual(len(execution.pending_physical), 36)
            self.assertFalse(execution.has_failures)
            self.assertEqual({row["contract_id"] for row in execution.execution_rows}, set(b2.CONTRACT_BY_ID))
            original_rows = [row for row in execution.execution_rows if row["contract_id"] == "original_amp_batch32"]
            original_sizes = [len(json.loads(row["batch_canonical_source_paths_json"])) for row in original_rows]
            self.assertTrue(all(1 <= size <= 32 for size in original_sizes))
            self.assertIn(32, original_sizes)
            self.assertTrue(any(item.target_class_index == 3 for item in execution.pending_physical if item.pilot_case["experiment_id"] == "E04"))

    def test_cross_bundle_fingerprint_mismatch_and_missing_sensitive_validation_case_fail_closed(self) -> None:
        matching = {"approval": {"sha256": "a"}, "experiments": {"E04": {"sha256": "b"}}, "preprocessing_fingerprint": "p"}
        with self.assertRaises(b2.PrecisionAwareGradCamError):
            b2._compare_preflight_and_diagnostic_inputs(matching, {**matching, "approval": {"sha256": "changed"}}, matching)
        with TemporaryDirectory() as temporary_directory:
            inputs = self.make_inputs(Path(temporary_directory))
            reduced_projection = phase10.ValidationProjection(
                inputs.projection.approval_dir, inputs.projection.approval_record_path, inputs.projection.approved_manifest_path,
                inputs.projection.approval_record, inputs.projection.approval_metadata, inputs.projection.final_assignment_fingerprint,
                {path: sample for path, sample in inputs.projection.validation_samples.items() if path != b2.PRECISION_SENSITIVE_E04_PATHS[0]},
                inputs.projection.bucket_counts,
            )
            broken = b2.B2Inputs(
                inputs.preflight_dir, inputs.diagnostic_dir, reduced_projection, inputs.runs, inputs.preflight_inputs, inputs.diagnostic_inputs,
                inputs.preflight_parity_by_key, inputs.diagnostic_by_key, inputs.input_fingerprints,
            )
            with self.assertRaises(b2.PrecisionAwareGradCamError):
                b2.select_precision_aware_pilot(broken)

        path = "Training/glioma_tumor/a.jpg"
        pilot_case = {"pilot_case_id": "pilot", "case_id": phase10.case_identifier(path), "experiment_id": "E04", "architecture": "efficientnet_b0", "canonical_source_path": path}
        forward = b2.ContractForward(
            contract=b2.CONTRACT_BY_ID["single_amp_batch1"], pilot_case_id="pilot", case_id=pilot_case["case_id"], experiment_id="E04", canonical_source_path=path,
            selected_index=0, batch_paths=(path,), logits=(1.0, 0.0, 0.0, 0.0), probabilities=(0.9, 0.03, 0.03, 0.04), predicted_class_index=0,
            is_correct=True, input_dtype="float32", model_parameter_dtype="float32", logits_dtype="float32", probabilities_dtype="float32", logits_require_grad=True,
            runtime_precision_mode="cpu_fp32_synthetic_test_only", forward_runtime_seconds=0.0, peak_allocated_gpu_bytes=None, peak_reserved_gpu_bytes=None,
        )
        native = np.arange(49, dtype=np.float32).reshape(7, 7)
        _, normalized, _, _, _, stats = b2._normalize_cam(native)
        result = b2.PrecisionCamResult(0, "glioma_tumor", forward, (1, 2, 7, 7), (1, 2, 7, 7), "float32", "float32", native, normalized, {"minimum":0.0,"maximum":1.0,"mean":0.5,"sum":1.0}, {"minimum":0.0,"maximum":1.0,"mean":0.5,"sum":1.0}, stats, 10, 1.0, False, None, True, "test")
        left = b2.PendingPhysicalCam("left", pilot_case, b2.CONTRACT_BY_ID["single_amp_batch1"], 0, forward, result, loaded(path), "verified", "verified", "verified", None)
        right = b2.PendingPhysicalCam("right", pilot_case, b2.CONTRACT_BY_ID["single_fp32_batch1"], 0, forward, result, loaded(path), "verified", "verified", "verified", None)
        row = b2._spatial_row(left, right)
        self.assertTrue(row["spatial_comparable"])
        self.assertAlmostEqual(float(row["pearson_correlation"]), 1.0)
        self.assertAlmostEqual(float(row["top_10_percent_iou"]), 1.0)
        degenerate_result = b2.PrecisionCamResult(0, "glioma_tumor", forward, (1,2,7,7), (1,2,7,7), "float32", "float32", np.zeros((7,7), dtype=np.float32), np.zeros((224,224), dtype=np.float32), {"minimum":0.0,"maximum":0.0,"mean":0.0,"sum":0.0}, {"minimum":0.0,"maximum":0.0,"mean":0.0,"sum":0.0}, {"native_cam_minimum":0.0,"native_cam_maximum":0.0,"native_cam_positive_mass":0.0,"native_cam_positive_pixel_count":0.0}, 0, 0.0, True, "zero", False, "degenerate")
        excluded = b2._spatial_row(left, b2.PendingPhysicalCam("right2", pilot_case, b2.CONTRACT_BY_ID["single_fp32_batch1"], 0, forward, degenerate_result, loaded(path), "verified", "verified", "verified", None))
        self.assertFalse(excluded["spatial_comparable"])
        self.assertEqual(excluded["exclusion_reason"], "right_degenerate")


class ArtifactAndRoleTests(unittest.TestCase):
    def _execution_fixture(self, root: Path) -> b2.B2Execution:
        paths = list(b2.PRECISION_SENSITIVE_E04_PATHS) + [
            "Training/glioma_tumor/stable_e04.jpg",
            "Training/meningioma_tumor/stable_e04_2.jpg",
            "Training/glioma_tumor/stable_e04_3.jpg",
            "Training/meningioma_tumor/stable_e04_4.jpg",
            "Training/glioma_tumor/e00.jpg",
            "Training/glioma_tumor/e01.jpg",
            "Training/glioma_tumor/e02.jpg",
            "Training/glioma_tumor/e03.jpg",
        ]
        experiment_ids = ["E04"] * 8 + ["E00", "E01", "E02", "E03"]
        records_by_id: dict[str, list[dict[str, object]]] = {identifier: [] for identifier in {"E00", "E01", "E02", "E03", "E04"}}
        selection_rows: list[dict[str, object]] = []
        for position, (identifier, path) in enumerate(zip(experiment_ids, paths), start=1):
            true_index = 1 if "meningioma" in path else 0
            predicted = 3 if identifier == "E04" and path in b2.PRECISION_SENSITIVE_E04_PATHS else true_index
            records_by_id[identifier].append(simple_record(path, true_index, predicted, high_error=predicted != true_index))
            selection_rows.append({
                "pilot_case_id": b2._pilot_case_id(identifier, path), "case_id": phase10.case_identifier(path), "experiment_id": identifier,
                "architecture": phase09b.SPEC_BY_ID[identifier].architecture, "canonical_source_path": path,
                "true_class_name": phase10.phase08.INDEX_TO_CLASS[true_index], "true_class_index": true_index,
                "stored_predicted_class_name": phase10.phase08.INDEX_TO_CLASS[predicted], "stored_predicted_class_index": predicted,
                "stored_is_correct": predicted == true_index, "selection_order": position,
                "selection_reasons": "synthetic", "cohort_membership": "precision_sensitive" if predicted != true_index else "correct_prediction",
                "precision_sensitive_case": predicted != true_index, "low_margin_threshold": 0.1, "condition_a_margin": 0.1,
            })
        runs = [run_for(root, identifier, values) for identifier, values in records_by_id.items()]
        inputs = b2.B2Inputs(
            preflight_dir=root, diagnostic_dir=root,
            projection=phase10.ValidationProjection(root, root / "a.json", root / "m.csv", {}, {"approved_manifest": {}}, "a" * 64, {}, {"Train":0,"Validation":411,"Test":0,"Excluded":0}),
            runs=tuple(runs), preflight_inputs={"approval": {}, "experiments": {}, "preprocessing_fingerprint": phase10.preprocessing_fingerprint()},
            diagnostic_inputs={"approval": {}, "experiments": {}, "preprocessing_fingerprint": phase10.preprocessing_fingerprint()},
            preflight_parity_by_key={}, diagnostic_by_key={}, input_fingerprints={"approval": {}, "experiments": {}, "preprocessing_fingerprint": phase10.preprocessing_fingerprint()},
        )
        selection = b2.B2PilotSelection(tuple(selection_rows), (), {identifier: 0.1 for identifier in records_by_id})
        pending: list[b2.PendingPhysicalCam] = []
        execution_rows: list[dict[str, object]] = []
        native = np.arange(49, dtype=np.float32).reshape(7, 7)
        _, normalized, _, _, _, stats = b2._normalize_cam(native)
        for case in selection_rows:
            run = next(run for run in runs if run.spec.identifier == case["experiment_id"])
            stored = next(record for record in run.records if record["canonical_source_path"] == case["canonical_source_path"])
            true_index = int(stored["true_class_index"])
            stored_predicted = int(stored["predicted_class_index"])
            target_indices = {stored_predicted, true_index}
            forwards: dict[str, b2.ContractForward] = {}
            for contract in b2.CONTRACTS:
                predicted = true_index if contract.identifier == "single_fp32_batch1" and bool(case["precision_sensitive_case"]) else stored_predicted
                forward = b2.ContractForward(
                    contract=contract, pilot_case_id="", case_id=str(case["case_id"]), experiment_id=str(case["experiment_id"]), canonical_source_path=str(case["canonical_source_path"]),
                    selected_index=0, batch_paths=(str(case["canonical_source_path"]),), logits=(1.0, 0.5, 0.0, -0.5), probabilities=tuple(float(v) for v in stored["probabilities"]),
                    predicted_class_index=predicted, is_correct=predicted == true_index, input_dtype="float32", model_parameter_dtype="float32", logits_dtype="float32", probabilities_dtype="float32",
                    logits_require_grad=True, runtime_precision_mode="cpu_fp32_synthetic_test_only", forward_runtime_seconds=0.01, peak_allocated_gpu_bytes=None, peak_reserved_gpu_bytes=None,
                )
                forwards[contract.identifier] = forward
                row = {field: "" for field in b2.EXECUTION_FIELDS}
                row.update({
                    "pilot_case_id": case["pilot_case_id"], "case_id": case["case_id"], "experiment_id": case["experiment_id"], "architecture": case["architecture"],
                    "canonical_source_path": case["canonical_source_path"], "true_class_name": stored["true_class_name"], "true_class_index": true_index,
                    "stored_predicted_class_name": stored["predicted_class_name"], "stored_predicted_class_index": stored_predicted, "stored_is_correct": stored["is_correct"],
                    "contract_id": contract.identifier, "contract_display_name": contract.display_name, "autocast_fp16": contract.autocast_fp16,
                    "batch_size": contract.batch_size, "original_batch_composition": contract.original_batch_composition, "gradients_enabled": True,
                    "batch_id": f"{case['pilot_case_id']}:{contract.identifier}", "batch_position": 1, "batch_canonical_source_paths_json": "[]",
                    "runtime_precision_mode": forward.runtime_precision_mode, "input_dtype": "float32", "model_parameter_dtype": "float32", "logits_dtype": "float32", "probabilities_dtype": "float32", "logits_require_grad": True,
                    "execution_predicted_class_name": phase10.phase08.INDEX_TO_CLASS[predicted], "execution_predicted_class_index": predicted, "execution_is_correct": predicted == true_index,
                    "top_1_probability": max(stored["probabilities"]), "top_2_probability": sorted(stored["probabilities"])[-2], "top_1_top_2_margin": 0.1,
                    "stored_prediction_parity_status": "verified", "execution_contract_verification_status": "verified_against_b1", "source_file_sha256": "a" * 64, "decoded_pixel_sha256": "b" * 64, "model_input_tensor_sha256": "c" * 64,
                    "forward_runtime_seconds": 0.01, "peak_allocated_gpu_bytes": "", "peak_reserved_gpu_bytes": "",
                })
                for index in range(4):
                    row[f"stored_probability_{index}_{phase10.phase08.INDEX_TO_CLASS[index]}"] = stored["probabilities"][index]
                    row[f"preflight_amp_batch32_probability_{index}_{phase10.phase08.INDEX_TO_CLASS[index]}"] = stored["probabilities"][index]
                    row[f"probability_{index}_{phase10.phase08.INDEX_TO_CLASS[index]}"] = stored["probabilities"][index]
                    row[f"logit_{index}_{phase10.phase08.INDEX_TO_CLASS[index]}"] = forward.logits[index]
                row["preflight_amp_batch32_predicted_class_name"] = stored["predicted_class_name"]
                row["preflight_amp_batch32_predicted_class_index"] = stored_predicted
                row["max_absolute_probability_difference_vs_stored"] = 0.0
                row["l1_probability_difference_vs_stored"] = 0.0
                row["max_absolute_probability_difference_vs_preflight_amp"] = 0.0
                row["l1_probability_difference_vs_preflight_amp"] = 0.0
                row["reference_b1_condition"] = contract.b1_reference_condition or ""
                row["max_absolute_probability_difference_vs_b1_reference"] = 0.0
                row["l1_probability_difference_vs_b1_reference"] = 0.0
                execution_rows.append(row)
                for target in target_indices:
                    result = b2.PrecisionCamResult(
                        target, phase10.phase08.INDEX_TO_CLASS[target], forward, (1,2,7,7), (1,2,7,7), "float32", "float32", native, normalized,
                        {"minimum":0.0,"maximum":1.0,"mean":0.5,"sum":1.0}, {"minimum":0.0,"maximum":1.0,"mean":0.5,"sum":1.0}, stats,
                        10, 1.0, False, None, True, "synthetic",
                    )
                    pending.append(b2.PendingPhysicalCam(
                        b2._b2_physical_id(str(case["case_id"]), str(case["experiment_id"]), contract.identifier, target), case, contract, target,
                        forward, result, loaded(str(case["canonical_source_path"])), "verified", "verified_against_b1", "verified", None,
                    ))
        roles = b2.build_explanation_roles(pending, inputs)
        agreements = []
        for case in selection_rows:
            run = next(run for run in runs if run.spec.identifier == case["experiment_id"])
            stored = next(record for record in run.records if record["canonical_source_path"] == case["canonical_source_path"])
            forwards = {contract.identifier: next(item.forward for item in pending if item.pilot_case["pilot_case_id"] == case["pilot_case_id"] and item.contract.identifier == contract.identifier) for contract in b2.CONTRACTS}
            preflight = {"reproduced_predicted_class_name": stored["predicted_class_name"], "reproduced_predicted_class_index": stored["predicted_class_index"]}
            agreements.append(b2._execution_agreement_row(case, stored, preflight, forwards))
        snapshot = {"scope": "synthetic", "tree_sha256": "d" * 64, "file_count": 12}
        return b2.B2Execution(inputs, selection, tuple(execution_rows), tuple(pending), tuple(roles), tuple(agreements), snapshot, snapshot, {"stable":True}, {"stable":True}, {identifier: {"target_layer": {}} for identifier in records_by_id}, (), 0.1)

    def test_b2_bundle_verifies_and_tampering_is_rejected(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            execution = self._execution_fixture(root)
            output = root / "b2_output"
            b2.write_b2_bundle(execution, output)
            result = b2.verify_b2_bundle(output)
            self.assertTrue(result["completed_b2_bundle_verified"])
            self.assertEqual(result["pilot_case_count"], 12)
            physical_path = next((output / "cams").rglob("native_cam.npz"))
            physical_path.write_bytes(b"tampered")
            with self.assertRaises(b2.PrecisionAwareGradCamError):
                b2.verify_b2_bundle(output)


if __name__ == "__main__":
    unittest.main()
