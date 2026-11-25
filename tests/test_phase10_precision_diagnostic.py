"""Synthetic offline tests for Phase 10B.1 numerical precision diagnostics.

All fixtures use temporary files and generated tensors only.  No repository MRI,
checkpoint, SageMaker artifact, or Test prediction artifact is opened.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_multi_model_intelligence as phase09b
import phase10_gradcam as phase10
import phase10_precision_diagnostic as diagnostic
import run_phase10b1_precision_diagnostic as diagnostic_cli


class SyntheticPrecisionModel(nn.Module):
    """Small parameterized model whose logits retain an autograd graph when enabled."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        marker = images[:, 0, 0, 0] * self.scale
        return torch.stack((marker + 1.0, marker * 0.1, -marker, -marker - 1.0), dim=1)


def synthetic_projection(paths: list[str]) -> phase10.ValidationProjection:
    samples = {
        path: phase10.phase08.ApprovedValidationSample(
            canonical_source_path=path,
            class_name="meningioma_tumor",
            class_index=1,
            exact_group_id=f"group_{position}",
            pixel_sha256="a" * 64,
        )
        for position, path in enumerate(paths)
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


def probability_values(model: nn.Module, tensor: torch.Tensor) -> list[float]:
    with torch.no_grad():
        return torch.softmax(model(tensor.unsqueeze(0)).float(), dim=1)[0].tolist()


def make_run(root: Path, paths: list[str], tensors: dict[str, torch.Tensor]) -> phase10.ExperimentRun:
    checkpoint = root / "e04.pt"
    checkpoint.write_bytes(b"synthetic-e04-checkpoint")
    model = SyntheticPrecisionModel()
    records = []
    for path in paths:
        probabilities = probability_values(model, tensors[path])
        prediction = int(np.argmax(probabilities))
        records.append(
            {
                "canonical_source_path": path,
                "true_class_name": "meningioma_tumor",
                "true_class_index": 1,
                "predicted_class_name": phase10.phase08.INDEX_TO_CLASS[prediction],
                "predicted_class_index": prediction,
                "is_correct": prediction == 1,
                "probabilities": probabilities,
            }
        )
    return phase10.ExperimentRun(
        spec=phase09b.SPEC_BY_ID["E04"],
        training_dir=root / "e04",
        config={"training": {"batch_size": 32}},
        summary={},
        history=(),
        records=tuple(records),
        input_fingerprints={"best_model_pt": {"sha256": "c" * 64, "size_bytes": 1}},
        checkpoint_path=checkpoint,
        checkpoint_fingerprint=phase10.file_fingerprint(checkpoint, "synthetic checkpoint"),
    )


def diagnostic_row(
    *,
    condition_id: str,
    experiment_id: str = "E04",
    path: str = diagnostic.FOCUSED_CANONICAL_SOURCE_PATH,
    true_index: int = 1,
    probability_shift: float = 0.0,
) -> dict[str, object]:
    base = np.asarray([0.04, 0.45, 0.01, 0.50], dtype=float)
    values = base.copy()
    values[0] += probability_shift
    values[3] -= probability_shift
    predicted = int(np.argmax(values))
    condition = diagnostic.CONDITION_BY_ID[condition_id]
    return {
        "scope": "focused",
        "experiment_id": experiment_id,
        "architecture": "efficientnet_b0",
        "canonical_source_path": path,
        "case_id": phase10.case_identifier(path),
        "true_class_name": phase10.phase08.INDEX_TO_CLASS[true_index],
        "true_class_index": true_index,
        "stored_predicted_class_name": "pituitary_tumor",
        "stored_predicted_class_index": 3,
        "stored_is_correct": False,
        "predicted_class_matches_stored": predicted == 3,
        "correctness_matches_stored": (predicted == true_index) is False,
        "within_strict_stored_probability_tolerance": condition_id == "A",
        **{f"stored_probability_{index}_{phase10.phase08.INDEX_TO_CLASS[index]}": float(base[index]) for index in range(4)},
        "condition_id": condition_id,
        "condition_description": condition.description,
        "autocast_fp16": condition.autocast_fp16,
        "gradients_enabled": condition.gradients_enabled,
        "runtime_precision_mode": "cpu_fp32_synthetic_test_only",
        "batch_size": condition.batch_size,
        "batch_id": f"E04:{condition_id}:001",
        "batch_position": 1,
        "batch_composition_id": f"E04:{condition_id}:001",
        "input_dtype": "float32",
        "model_parameter_dtype": "float32",
        "logits_dtype": "float32",
        "probabilities_dtype": "float32",
        "logits_require_grad": condition.gradients_enabled,
        **{f"logit_{index}_{phase10.phase08.INDEX_TO_CLASS[index]}": float(np.log(max(values[index], 1e-8))) for index in range(4)},
        **{f"probability_{index}_{phase10.phase08.INDEX_TO_CLASS[index]}": float(values[index]) for index in range(4)},
        "predicted_class_name": phase10.phase08.INDEX_TO_CLASS[predicted],
        "predicted_class_index": predicted,
        "is_correct": predicted == true_index,
        "top_1_probability": float(np.sort(values)[-1]),
        "top_2_probability": float(np.sort(values)[-2]),
        "top_1_top_2_margin": float(np.sort(values)[-1] - np.sort(values)[-2]),
        "max_absolute_probability_difference_vs_stored": abs(probability_shift),
        "l1_probability_difference_vs_stored": abs(probability_shift) * 2,
        "condition_a_available": True,
        "max_absolute_probability_difference_vs_a": abs(probability_shift),
        "l1_probability_difference_vs_a": abs(probability_shift) * 2,
        "class_changed_relative_to_a": False,
        "condition_batch_runtime_seconds": 0.01,
        "condition_batch_peak_allocated_gpu_bytes": None,
        "condition_batch_peak_reserved_gpu_bytes": None,
        "source_file_sha256": "d" * 64,
        "decoded_pixel_sha256": "e" * 64,
        "model_input_tensor_sha256": "f" * 64,
    }


class ConditionDefinitionTests(unittest.TestCase):
    def test_exact_six_approved_conditions_and_comparison_pairs_are_declared(self) -> None:
        self.assertEqual([condition.identifier for condition in diagnostic.CONDITIONS], ["A", "B", "C", "D", "E", "F"])
        self.assertEqual(diagnostic.CONDITION_BY_ID["A"].batch_size, 32)
        self.assertTrue(diagnostic.CONDITION_BY_ID["A"].autocast_fp16)
        self.assertFalse(diagnostic.CONDITION_BY_ID["A"].gradients_enabled)
        self.assertEqual(diagnostic.CONDITION_BY_ID["F"].batch_size, 1)
        self.assertFalse(diagnostic.CONDITION_BY_ID["F"].autocast_fp16)
        self.assertTrue(diagnostic.CONDITION_BY_ID["F"].gradients_enabled)
        self.assertEqual(
            [(left, right) for left, right, _ in diagnostic.CONDITION_COMPARISONS],
            [("A", "B"), ("A", "C"), ("B", "D"), ("B", "E"), ("D", "F"), ("C", "D")],
        )

    def test_original_batch_reconstruction_preserves_order_and_focuses_only_target_batch(self) -> None:
        paths = [f"Training/meningioma_tumor/case_{index:03d}.jpg" for index in range(35)]
        target = paths[33]
        focused_a = diagnostic._batch_groups(paths, (target,), diagnostic.CONDITION_BY_ID["A"], "focused")
        focused_b = diagnostic._batch_groups(paths, (target,), diagnostic.CONDITION_BY_ID["B"], "focused")
        full_a = diagnostic._batch_groups(paths, tuple(paths), diagnostic.CONDITION_BY_ID["A"], "full")
        self.assertEqual(focused_a, (tuple(paths[32:]),))
        self.assertEqual(focused_b, ((target,),))
        self.assertEqual(full_a, (tuple(paths[:32]), tuple(paths[32:])))


class ExecutionTests(unittest.TestCase):
    """Use a synthetic 32-image batch to exercise all six conditions without CUDA."""

    def test_focused_execution_retains_original_batch_and_records_autograd_state(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            target = diagnostic.FOCUSED_CANONICAL_SOURCE_PATH
            other_paths = [f"Training/meningioma_tumor/synthetic_{index:03d}.jpg" for index in range(31)]
            paths = [*other_paths[:20], target, *other_paths[20:]]
            tensors = {}
            for index, path in enumerate(paths):
                tensor = torch.zeros(3, 224, 224)
                tensor[0, 0, 0] = index / 100.0
                tensors[path] = tensor
            projection = synthetic_projection(paths)
            run = make_run(root, paths, tensors)
            inputs = diagnostic.DiagnosticInputs(
                scope="focused",
                preflight_dir=root,
                preflight_verification={"completed_preflight_bundle_verified": True},
                projection=projection,
                runs=(run,),
                input_fingerprints={"synthetic": True},
                ordered_paths_by_experiment={"E04": tuple(paths)},
                selected_paths_by_experiment={"E04": (target,)},
            )
            snapshot = {"scope": "synthetic", "tree_sha256": "1" * 64, "file_count": 32}

            def fake_input(_: object, __: object, path: str, **___: object) -> phase10.LoadedValidationInput:
                return phase10.LoadedValidationInput(
                    canonical_source_path=path,
                    case_id=phase10.case_identifier(path),
                    tensor=tensors[path],
                    display_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
                    source_file_sha256="a" * 64,
                    decoded_pixel_sha256="b" * 64,
                    model_input_tensor_sha256=phase10.sha256_bytes(tensors[path].numpy().tobytes()),
                )

            def fake_loader(_: phase10.ExperimentRun, __: torch.device) -> tuple[nn.Module, object, dict[str, object]]:
                return SyntheticPrecisionModel(), object(), {"strict_state_dict_load_passed": True}

            with patch.object(phase10, "load_validation_input", side_effect=fake_input), patch.object(
                diagnostic, "_source_snapshot_for_paths", return_value=snapshot
            ):
                execution = diagnostic.execute_diagnostic(
                    inputs,
                    root / "unused",
                    torch.device("cpu"),
                    model_loader=fake_loader,
                )
            self.assertEqual(len(execution.rows), 6)
            self.assertEqual(len(execution.comparison_rows), 6)
            self.assertEqual({row["condition_id"] for row in execution.rows}, set("ABCDEF"))
            batches_by_condition = {row["condition_id"]: row for row in execution.batch_rows}
            self.assertEqual(int(batches_by_condition["A"]["batch_case_count"]), 32)
            self.assertEqual(int(batches_by_condition["C"]["batch_case_count"]), 32)
            self.assertEqual(int(batches_by_condition["B"]["batch_case_count"]), 1)
            self.assertTrue(next(row for row in execution.rows if row["condition_id"] == "E")["logits_require_grad"])
            self.assertFalse(next(row for row in execution.rows if row["condition_id"] == "D")["logits_require_grad"])
            self.assertTrue(all(row["canonical_source_path"] == target for row in execution.rows))

    def test_condition_a_annotation_and_pairwise_comparison_record_class_change(self) -> None:
        rows = [diagnostic_row(condition_id=condition.identifier, probability_shift=(0.06 if condition.identifier == "F" else 0.0)) for condition in diagnostic.CONDITIONS]
        annotated = diagnostic._annotate_condition_a(rows)
        changed = next(row for row in annotated if row["condition_id"] == "F")
        self.assertTrue(changed["class_changed_relative_to_a"])
        comparisons = diagnostic.build_condition_comparisons(annotated)
        self.assertEqual(len(comparisons), 6)
        self.assertTrue(next(row for row in comparisons if row["comparison_id"] == "D_vs_F")["class_changed_between_conditions"])


class BundleAndSummaryTests(unittest.TestCase):
    def _focused_execution(self, root: Path) -> diagnostic.DiagnosticExecution:
        path = diagnostic.FOCUSED_CANONICAL_SOURCE_PATH
        projection = synthetic_projection([path])
        checkpoint = root / "e04.pt"
        checkpoint.write_bytes(b"synthetic")
        run = phase10.ExperimentRun(
            spec=phase09b.SPEC_BY_ID["E04"],
            training_dir=root / "e04",
            config={"training": {"batch_size": 32}},
            summary={},
            history=(),
            records=(),
            input_fingerprints={},
            checkpoint_path=checkpoint,
            checkpoint_fingerprint=phase10.file_fingerprint(checkpoint, "synthetic checkpoint"),
        )
        inputs = diagnostic.DiagnosticInputs(
            scope="focused",
            preflight_dir=root,
            preflight_verification={"completed_preflight_bundle_verified": True},
            projection=projection,
            runs=(run,),
            input_fingerprints={"approval": {}, "experiments": {}},
            ordered_paths_by_experiment={"E04": (path,)},
            selected_paths_by_experiment={"E04": (path,)},
        )
        rows = tuple(diagnostic._annotate_condition_a([diagnostic_row(condition_id=condition.identifier) for condition in diagnostic.CONDITIONS]))
        comparisons = tuple(diagnostic.build_condition_comparisons(rows))
        batches = tuple(
            {
                "scope": "focused",
                "experiment_id": "E04",
                "condition_id": condition.identifier,
                "batch_id": f"E04:{condition.identifier}:001",
                "batch_size": condition.batch_size,
                "batch_position": 1,
                "batch_case_count": 32 if condition.identifier in {"A", "C"} else 1,
                "batch_canonical_source_paths_json": "[]",
                "contains_focused_case": True,
            }
            for condition in diagnostic.CONDITIONS
        )
        snapshot = {"scope": "synthetic", "tree_sha256": "1" * 64, "file_count": 1}
        return diagnostic.DiagnosticExecution(
            inputs=inputs,
            rows=rows,
            batch_rows=batches,
            comparison_rows=comparisons,
            checkpoint_provenance={"E04": {"strict_state_dict_load_passed": True}},
            source_snapshot_before=snapshot,
            source_snapshot_after=snapshot,
            runtime_seconds=0.1,
        )

    def test_focused_bundle_is_create_only_and_verifies_artifact_fingerprints(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            execution = self._focused_execution(root)
            output = root / "focused_output"
            result = diagnostic.write_diagnostic_bundle(execution, output)
            self.assertEqual(result, output)
            verification = diagnostic.verify_diagnostic_bundle(output)
            self.assertTrue(verification["completed_diagnostic_bundle_verified"])
            self.assertEqual(verification["diagnostic_record_count"], 6)
            self.assertEqual(verification["comparison_record_count"], 6)
            with self.assertRaises(diagnostic.PrecisionDiagnosticError):
                diagnostic.write_diagnostic_bundle(execution, output)
            (output / "diagnostic_records.csv").write_text("tampered", encoding="utf-8")
            with self.assertRaises(diagnostic.PrecisionDiagnosticError):
                diagnostic.verify_diagnostic_bundle(output)

    def test_full_scope_summaries_and_compact_figures_use_descriptive_rows_only(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            rows: list[dict[str, object]] = []
            for spec in phase09b.EXPERIMENT_REGISTRY:
                for class_index, class_name in enumerate(phase10.phase08.CLASS_NAMES):
                    path = f"Training/{class_name}/{spec.identifier}_{class_index}.jpg"
                    for condition in diagnostic.CONDITIONS:
                        row = diagnostic_row(
                            condition_id=condition.identifier,
                            experiment_id=spec.identifier,
                            path=path,
                            true_index=class_index,
                            probability_shift=0.02 if condition.identifier == "F" else 0.0,
                        )
                        row["scope"] = "full"
                        row["architecture"] = spec.architecture
                        rows.append(row)
            projection = synthetic_projection([str(row["canonical_source_path"]) for row in rows if row["condition_id"] == "A"])
            inputs = diagnostic.DiagnosticInputs(
                scope="full", preflight_dir=root, preflight_verification={}, projection=projection, runs=(), input_fingerprints={},
                ordered_paths_by_experiment={}, selected_paths_by_experiment={},
            )
            execution = diagnostic.DiagnosticExecution(
                inputs=inputs,
                rows=tuple(rows),
                batch_rows=(),
                comparison_rows=(),
                checkpoint_provenance={},
                source_snapshot_before={}, source_snapshot_after={}, runtime_seconds=0.0,
            )
            summaries = diagnostic.full_scope_summaries(execution)
            self.assertTrue(summaries["model_summary"])
            self.assertTrue(summaries["class_summary"])
            figure_paths = diagnostic.create_full_scope_figures(root, summaries)
            self.assertEqual(len(figure_paths), 3)
            self.assertTrue(all((root / path).is_file() for path in figure_paths))


class CommandGuardTests(unittest.TestCase):
    def test_full_scope_requires_explicit_approval_and_focused_rejects_full_flag(self) -> None:
        with self.assertRaises(diagnostic.PrecisionDiagnosticError):
            diagnostic_cli.validate_arguments(diagnostic_cli.parse_arguments(["--scope", "full"]))
        focused = diagnostic_cli.parse_arguments(["--scope", "focused"])
        diagnostic_cli.validate_arguments(focused)
        with self.assertRaises(diagnostic.PrecisionDiagnosticError):
            diagnostic_cli.validate_arguments(
                diagnostic_cli.parse_arguments(["--scope", "focused", "--approve-full"])
            )
        placeholder = diagnostic.DiagnosticInputs(
            scope="full", preflight_dir=Path("/tmp"), preflight_verification={}, projection=synthetic_projection([]),
            runs=(), input_fingerprints={}, ordered_paths_by_experiment={}, selected_paths_by_experiment={},
        )
        with self.assertRaises(diagnostic.PrecisionDiagnosticError):
            diagnostic.execute_diagnostic(placeholder, Path("/unused"), torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
