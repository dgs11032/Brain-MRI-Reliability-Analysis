"""Offline Phase 15 inference, corruption, comparison, and safety contracts."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.comparison import build_comparison
from backend.errors import ArtifactUnavailableError, InputValidationError
from backend.inference import InferenceEngine, preprocess_uploaded_bytes
from backend.inference_imports import corruption_module, phase12_module, phase13_module
from backend.settings import BackendSettings


class DeterministicModel(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return (images[:, :1] - 0.5) * 12.0


def png_bytes(array: np.ndarray) -> bytes:
    sink = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8), mode="L").save(sink, format="PNG")
    return sink.getvalue()


class Phase15EngineTests(unittest.TestCase):
    def _engine(self, root: Path | None = None) -> InferenceEngine:
        settings = BackendSettings.from_env(project_root=root or Path.cwd())
        return InferenceEngine(settings, model_loader=lambda device: DeterministicModel())

    def test_preprocessing_matches_phase12_grayscale_resize_contract(self) -> None:
        source = np.arange(37 * 19, dtype=np.uint8).reshape(37, 19)
        actual = preprocess_uploaded_bytes(png_bytes(source), "scan.png", max_bytes=1_000_000, max_image_pixels=50_000_000)
        with Image.open(io.BytesIO(png_bytes(source))) as opened:
            reference_image = ImageOps.exif_transpose(opened).convert("L").copy()
        reference = phase12_module.baseline.transform_functional.resize(
            reference_image,
            (256, 256),
            interpolation=phase12_module.baseline.InterpolationMode.BILINEAR,
            antialias=True,
        )
        reference_tensor = phase12_module.baseline.transform_functional.to_tensor(reference).float()
        expected = reference_tensor.numpy()[0].astype(np.float32)
        np.testing.assert_allclose(actual, expected, atol=0.0, rtol=0.0)
        self.assertEqual(actual.shape, (256, 256))
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.isfinite(actual).all())
        self.assertGreaterEqual(float(actual.min()), 0.0)
        self.assertLessEqual(float(actual.max()), 1.0)

    def test_inference_output_range_threshold_entropy_and_model_reuse(self) -> None:
        with TemporaryDirectory() as temporary:
            engine = self._engine(Path(temporary))
            data = png_bytes(np.tile(np.linspace(0, 255, 32, dtype=np.uint8), (32, 1)))
            item = engine._upload_input(data, "scan.png")
            first = engine._infer_once(item)
            expected_prediction = first.probability >= 0.50
            np.testing.assert_array_equal(first.prediction, expected_prediction)
            np.testing.assert_allclose(first.entropy, phase13_module.binary_predictive_entropy(first.probability), atol=0.0, rtol=0.0)
            self.assertEqual(first.probability.shape, (256, 256))
            self.assertEqual(first.entropy.shape, (256, 256))
            self.assertEqual(first.maximum_class_probability.shape, (256, 256))
            self.assertTrue(np.isfinite(first.probability).all())
            self.assertTrue(np.all((first.probability >= 0.0) & (first.probability <= 1.0)))
            engine.infer_upload(data, "scan.png", include_assets=False)
            self.assertEqual(engine.model_info()["load_count"], 1)
            self.assertEqual(engine.model_info()["resolved_device"], "cpu")

    def test_corruption_reproducibility_and_slider_validation(self) -> None:
        image = np.full((256, 256), 0.5, dtype=np.float32)
        first = corruption_module.apply_corruption_value(image, "gaussian_noise", 0.05, sample_id="same")
        second = corruption_module.apply_corruption_value(image, "gaussian_noise", 0.05, sample_id="same")
        np.testing.assert_array_equal(first, second)
        with self.assertRaises(corruption_module.CorruptionValidationError):
            corruption_module.apply_corruption_value(image, "brightness", 1.1, sample_id="same")
        with self.assertRaises(corruption_module.CorruptionValidationError):
            corruption_module.apply_corruption_value(image, "resolution", 64.5, sample_id="same")
        with self.assertRaises(corruption_module.CorruptionValidationError):
            corruption_module.apply_corruption_value(image, "unknown", 0.5, sample_id="same")

    def test_ground_truth_optional_behavior_and_comparison_metrics(self) -> None:
        shape = (16, 16)
        target = np.zeros(shape, dtype=bool)
        target[4:10, 4:10] = True
        original_probability = np.full(shape, 0.1, dtype=np.float32)
        modified_probability = original_probability.copy()
        original_probability[target] = 0.9
        modified_probability[target] = 0.6
        original_prediction = original_probability >= 0.5
        modified_prediction = modified_probability >= 0.5
        original_uncertainty = phase13_module.compute_image_uncertainty(original_probability, original_prediction)
        modified_uncertainty = phase13_module.compute_image_uncertainty(modified_probability, modified_prediction)
        with_gt = build_comparison(
            original_probability=original_probability,
            modified_probability=modified_probability,
            original_prediction=original_prediction,
            modified_prediction=modified_prediction,
            original_uncertainty=original_uncertainty,
            modified_uncertainty=modified_uncertainty,
            original_latency_seconds=0.1,
            modified_latency_seconds=0.2,
            target=target,
        )
        self.assertTrue(with_gt["ground_truth_available"])
        self.assertIsNotNone(with_gt["ground_truth_metrics"])
        self.assertEqual(with_gt["ground_truth_metrics"]["original_dice"], 1.0)
        self.assertEqual(with_gt["ground_truth_metrics"]["modified_dice"], 1.0)
        without_gt = build_comparison(
            original_probability=original_probability,
            modified_probability=modified_probability,
            original_prediction=original_prediction,
            modified_prediction=modified_prediction,
            original_uncertainty=original_uncertainty,
            modified_uncertainty=modified_uncertainty,
            original_latency_seconds=0.1,
            modified_latency_seconds=0.2,
            target=None,
        )
        self.assertFalse(without_gt["ground_truth_available"])
        self.assertIsNone(without_gt["ground_truth_metrics"])

    def test_visualization_assets_are_separate_and_upload_has_no_ground_truth(self) -> None:
        engine = self._engine()
        result = engine.robustness_upload(png_bytes(np.full((8, 8), 128, dtype=np.uint8)), "scan.png", "contrast", 0.8)
        kinds = {asset["kind"] for asset in result["assets"]}
        self.assertIn("original_mri", kinds)
        self.assertIn("modified_mri", kinds)
        self.assertIn("original_probability_map", kinds)
        self.assertIn("modified_uncertainty_map", kinds)
        self.assertIn("prediction_difference_map", kinds)
        self.assertNotIn("modified_error_map", kinds)
        self.assertFalse(result["comparison"]["ground_truth_available"])
        self.assertIsNone(result["comparison"]["ground_truth_metrics"])

    def test_invalid_upload_and_missing_checkpoint_fail_closed(self) -> None:
        with self.assertRaises(InputValidationError):
            preprocess_uploaded_bytes(b"not-an-image", "scan.png", max_bytes=1_000_000, max_image_pixels=50_000_000)
        with TemporaryDirectory() as temporary:
            settings = BackendSettings.from_env(Path(temporary))
            engine = InferenceEngine(settings)
            with self.assertRaises(ArtifactUnavailableError):
                engine.infer_upload(png_bytes(np.zeros((8, 8), dtype=np.uint8)), "scan.png", include_assets=False)


if __name__ == "__main__":
    unittest.main()
