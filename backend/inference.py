"""Reusable S06 interactive inference engine.

The default loader and runner call the existing Phase 12 model-lock,
checkpoint, preprocessing, and inference functions.  Test-only dependency
injection is supported so offline contract tests never need a real checkpoint;
the production app does not inject a fallback model.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import Tensor, nn
from torch.utils.data import Dataset

from .catalog import SampleCatalog, SampleRecord
from .comparison import build_comparison
from .errors import ArtifactUnavailableError, InferenceEngineError, InputValidationError
from .inference_imports import corruption_module, phase12_module, phase13_module, phase14_module, segmentation_eda
from .settings import BackendSettings
from .visualization import build_visualization_assets


ALLOWED_UPLOAD_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"})
ALLOWED_UPLOAD_FORMATS = frozenset({"PNG", "JPEG", "TIFF", "BMP", "WEBP"})


@dataclass(frozen=True)
class InferenceInput:
    sample_id: str
    source: str
    image: np.ndarray
    target: np.ndarray | None
    sample: Any
    filename: str | None = None


@dataclass(frozen=True)
class PredictionResult:
    sample_id: str
    source: str
    image: np.ndarray
    probability: np.ndarray
    prediction: np.ndarray
    entropy: np.ndarray
    maximum_class_probability: np.ndarray
    uncertainty: dict[str, Any]
    latency_seconds: float
    target: np.ndarray | None

    @property
    def predicted_tumor_pixel_count(self) -> int:
        return int(np.count_nonzero(self.prediction))

    @property
    def predicted_tumor_area_ratio(self) -> float:
        return float(np.mean(self.prediction))


class _PreprocessedDataset(Dataset[tuple[Tensor, Tensor, str, str, float]]):
    """In-memory adapter consumed by Phase 12 ``run_test_inference``."""

    def __init__(self, item: InferenceInput) -> None:
        self.sample = item.sample
        self.image = torch.from_numpy(np.ascontiguousarray(item.image, dtype=np.float32)).unsqueeze(0)
        target = np.zeros_like(item.image, dtype=np.float32) if item.target is None else np.asarray(item.target, dtype=np.float32)
        self.target = torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32)).unsqueeze(0)
        self.augment = False
        self.samples = (item.sample,)

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, str, str, float]:
        if index != 0:
            raise IndexError(index)
        return (
            self.image.clone(),
            self.target.clone(),
            str(self.sample.sample_id),
            str(self.sample.class_label),
            float(getattr(self.sample, "foreground_fraction", 0.0)),
        )


def _public_error(exception: Exception) -> str:
    """Keep expected errors useful without leaking host paths or checkpoint data."""
    message = str(exception).splitlines()[0][:240]
    if "/" in message or "\\" in message or "\x00" in message:
        message = "artifact validation failed"
    return f"{exception.__class__.__name__}: {message}"


def _validate_sample_id(sample_id: str) -> str:
    if not isinstance(sample_id, str):
        raise InputValidationError("sample_id must be text")
    value = sample_id.strip()
    if not value or "\x00" in value or "/" in value or "\\" in value or value in {".", ".."}:
        raise InputValidationError("sample_id must be a nonblank identifier, not a filesystem path")
    if any(part == ".." for part in value.split(".")):
        raise InputValidationError("sample_id must not contain path traversal")
    return value


def _preprocess_pil_image(image: Image.Image) -> np.ndarray:
    """Apply the exact Phase 12 grayscale, resize, and tensor conversion."""
    try:
        image = ImageOps.exif_transpose(image).convert("L").copy()
        resized = phase12_module.baseline.transform_functional.resize(
            image,
            (phase12_module.COMMON_RESOLUTION, phase12_module.COMMON_RESOLUTION),
            interpolation=phase12_module.baseline.InterpolationMode.BILINEAR,
            antialias=True,
        )
        tensor = phase12_module.baseline.transform_functional.to_tensor(resized).float()
    except Exception as exception:
        raise InputValidationError(
            "Could not apply Phase 12 grayscale 256x256 preprocessing",
            details={"cause": exception.__class__.__name__},
        ) from exception
    if tuple(tensor.shape) != (1, 256, 256) or not torch.isfinite(tensor).all().item():
        raise InputValidationError("Phase 12 preprocessing did not produce a finite 1x256x256 tensor")
    values = tensor.detach().cpu().numpy()[0].astype(np.float32, copy=True)
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise InputValidationError("Preprocessed image is outside the [0,1] intensity range")
    return values


def preprocess_uploaded_bytes(data: bytes, filename: str, *, max_bytes: int, max_image_pixels: int) -> np.ndarray:
    """Decode one bounded raster upload and apply Phase 12 preprocessing."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise InputValidationError("uploaded image is empty")
    if len(data) > max_bytes:
        raise InputValidationError("uploaded image exceeds the configured byte limit")
    if not isinstance(filename, str) or not filename.strip():
        raise InputValidationError("uploaded image filename is required")
    name = filename.strip()
    if "\x00" in name or "/" in name or "\\" in name:
        raise InputValidationError("uploaded filename must be a simple filename")
    suffix = Path(name).suffix.casefold()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        raise InputValidationError(
            "unsupported image format",
            details={"allowed_extensions": sorted(ALLOWED_UPLOAD_SUFFIXES)},
        )
    Image.MAX_IMAGE_PIXELS = int(max_image_pixels)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(bytes(data))) as opened:
                if opened.format not in ALLOWED_UPLOAD_FORMATS:
                    raise ValueError("unsupported_image_format")
                if opened.width * opened.height > max_image_pixels:
                    raise ValueError("image_exceeds_pixel_limit")
                opened.load()
                return _preprocess_pil_image(opened)
    except (UnidentifiedImageError, OSError, ValueError, Warning, Image.DecompressionBombError) as exception:
        raise InputValidationError(
            "uploaded file is not a supported, decodable bounded raster image",
            details={"cause": exception.__class__.__name__},
        ) from exception


class InferenceEngine:
    """Lazy, reusable S06 inference service with strict artifact failures."""

    def __init__(
        self,
        settings: BackendSettings | None = None,
        *,
        sample_catalog: SampleCatalog | None = None,
        model_loader: Callable[[torch.device], nn.Module] | None = None,
        inference_runner: Callable[..., tuple[list[Any], Mapping[str, Any]]] | None = None,
    ) -> None:
        self.settings = settings or BackendSettings.from_env()
        self.sample_catalog = sample_catalog or SampleCatalog(self.settings)
        self._model_loader = model_loader
        self._inference_runner = inference_runner or phase12_module.run_test_inference
        self._model: nn.Module | None = None
        self._device: torch.device | None = None
        self._lock = threading.RLock()
        self._load_count = 0
        self._checkpoint_fingerprint: dict[str, Any] | None = None
        self._load_error: str | None = None
        self._validated_lock: Any | None = None
        self._validated_manifest: Any | None = None

    def _resolve_device(self) -> torch.device:
        requested = self.settings.device
        if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
            if not torch.cuda.is_available():
                raise ArtifactUnavailableError(
                    "CUDA was requested but is not available; set NEUROSCOPE_PHASE15_DEVICE=cpu for CPU inference.",
                    code="cuda_unavailable",
                )
            return torch.device("cuda")
        return torch.device("cpu")

    def _load_default_model(self, device: torch.device) -> nn.Module:
        try:
            lock = phase12_module.load_final_selection_lock(self.settings.final_model_config)
            expected_counts = lock.summary.get("manifest", {}).get("split_counts") if isinstance(lock.summary.get("manifest"), Mapping) else None
            expected_size = lock.config.get("train_derived_size_bin_definition")
            manifest = phase12_module.load_manifest_context(
                self.settings.manifest_dir,
                expected_fingerprints=lock.config.get("manifest_fingerprint"),
                expected_split_counts=expected_counts,
                expected_size_bin_definition=expected_size,
            )
            model = phase12_module.load_s06_checkpoint(lock, manifest, device)
        except Exception as exception:
            raise ArtifactUnavailableError(
                "S06 checkpoint, final-selection lock, and matching approved manifest are required; no mock prediction was generated.",
                details={"cause": _public_error(exception)},
            ) from exception
        self._validated_lock = lock
        self._validated_manifest = manifest
        self._checkpoint_fingerprint = dict(lock.checkpoint_fingerprint)
        return model

    def ensure_loaded(self) -> tuple[nn.Module, torch.device]:
        if self._model is not None and self._device is not None:
            return self._model, self._device
        with self._lock:
            if self._model is not None and self._device is not None:
                return self._model, self._device
            device = self._resolve_device()
            try:
                model = self._model_loader(device) if self._model_loader is not None else self._load_default_model(device)
                if not isinstance(model, nn.Module):
                    raise TypeError("model loader did not return torch.nn.Module")
                model.eval()
                self._model = model
                self._device = device
                self._load_count += 1
                self._load_error = None
            except ArtifactUnavailableError as exception:
                self._load_error = _public_error(exception)
                raise
            except Exception as exception:
                self._load_error = _public_error(exception)
                raise ArtifactUnavailableError(
                    "S06 model loading failed; no mock prediction was generated.",
                    details={"cause": _public_error(exception)},
                ) from exception
            return model, device

    def model_info(self) -> dict[str, Any]:
        config_available = self.settings.final_model_config.is_file() and not self.settings.final_model_config.is_symlink()
        manifest_available = self.settings.manifest_dir.is_dir() and not self.settings.manifest_dir.is_symlink()
        checkpoint_available = False
        if config_available:
            try:
                payload = json.loads(self.settings.final_model_config.read_text(encoding="utf-8"))
                checkpoint_value = payload.get("checkpoint_path")
                if isinstance(checkpoint_value, str) and checkpoint_value:
                    checkpoint = Path(checkpoint_value).expanduser()
                    if not checkpoint.is_absolute():
                        checkpoint = self.settings.project_root / checkpoint
                    checkpoint_available = checkpoint.is_file() and not checkpoint.is_symlink()
            except (OSError, ValueError, TypeError):
                checkpoint_available = False
        return {
            "model_id": "S06",
            "architecture": "resnet34_unet",
            "threshold": 0.50,
            "checkpoint_fingerprint": self._checkpoint_fingerprint,
            "checkpoint_available": checkpoint_available,
            "final_model_config_available": config_available,
            "manifest_available": manifest_available,
            "loaded": self._model is not None,
            "load_count": self._load_count,
            "requested_device": self.settings.device,
            "resolved_device": None if self._device is None else str(self._device),
            "preprocessing": self.settings.as_public_preprocessing(),
            "configured_artifacts": dict(self.settings.public_paths()),
            "research_scope": "Research and educational demonstration only; not a clinical diagnostic tool.",
            "limitations": self.limitations(),
            "load_error": self._load_error,
        }

    @staticmethod
    def limitations() -> list[str]:
        return [
            "S06 and threshold 0.50 are fixed; this service does not retrain or optimize a threshold.",
            "Normalized binary predictive entropy is a deterministic predictive-ambiguity proxy, not Bayesian uncertainty or clinically validated confidence.",
            "Area is reported as pixels and image-area ratio; no physical spacing is available for mm² or cm².",
            "Corruptions are synthetic stress tests and do not physically reproduce MRI acquisition artifacts.",
            "Ground-truth metrics are returned only for approved dataset samples; upload results never estimate Dice, IoU, accuracy, or error maps.",
        ]

    def _sample_input(self, sample_id: str) -> InferenceInput:
        record = self.sample_catalog.get(_validate_sample_id(sample_id))
        if str(record.sample.split) != "Test":
            raise InputValidationError("interactive dataset inference is restricted to approved Test samples")
        if record.image_path is None:
            raise InputValidationError("the selected sample image is not available in the configured processed pairs")
        try:
            dataset = phase12_module.FinalTestSegmentationDataset((record.sample,), self.settings.pairs_dir)
            image_tensor, target_tensor, returned_id, returned_class, _ = dataset[0]
        except Exception as exception:
            raise InputValidationError(
                "selected sample could not be decoded with Phase 12 preprocessing",
                details={"cause": _public_error(exception)},
            ) from exception
        if str(returned_id) != record.sample_id or str(returned_class) != str(record.sample.class_label):
            raise InputValidationError("selected sample metadata disagrees with the approved manifest")
        image = image_tensor.detach().cpu().numpy()[0].astype(np.float32, copy=True)
        target = (target_tensor.detach().cpu().numpy()[0] >= 0.5).astype(bool, copy=False)
        return InferenceInput(record.sample_id, "dataset_sample", image, target, record.sample)

    def _upload_input(self, data: bytes, filename: str) -> InferenceInput:
        image = preprocess_uploaded_bytes(
            data,
            filename,
            max_bytes=self.settings.max_upload_bytes,
            max_image_pixels=self.settings.max_image_pixels,
        )
        digest = hashlib.sha256(bytes(data)).hexdigest()[:24]
        sample_id = f"upload-{digest}"
        sample = segmentation_eda.ActiveSample(
            sample_id=sample_id,
            class_label="unknown",
            split="Test",
            width=256,
            height=256,
            foreground_pixels=0,
            foreground_fraction=0.0,
            image_path="upload.png",
            mask_path="upload-mask.png",
        )
        return InferenceInput(sample_id, "upload", image, None, sample, filename=Path(filename).name)

    def _infer_once(self, item: InferenceInput) -> PredictionResult:
        model, device = self.ensure_loaded()
        dataset = _PreprocessedDataset(item)
        try:
            records, runtime = self._inference_runner(
                model,
                dataset,
                {str(item.sample.sample_id): item.sample},
                device,
                batch_size=self.settings.batch_size,
                num_workers=self.settings.num_workers,
                seed=corruption_module.NOISE_SEED,
            )
        except Exception as exception:
            raise InferenceEngineError(
                "S06 inference failed; no substitute prediction was generated.",
                details={"cause": _public_error(exception)},
            ) from exception
        if len(records) != 1:
            raise InferenceEngineError("S06 inference returned an unexpected sample count", code="invalid_inference_output")
        probability = np.asarray(records[0].probability, dtype=np.float32)
        if probability.shape != (256, 256) or not np.isfinite(probability).all() or np.any(probability < 0.0) or np.any(probability > 1.0):
            raise InferenceEngineError("S06 produced an invalid 256x256 probability map", code="invalid_inference_output")
        prediction = probability >= 0.50
        maps = phase13_module.compute_pixel_uncertainty(probability)
        uncertainty = phase13_module.compute_image_uncertainty(probability, prediction)
        latency = float(runtime.get("inference_time_seconds", 0.0))
        if not np.isfinite(latency) or latency < 0.0:
            raise InferenceEngineError("S06 returned an invalid inference latency", code="invalid_inference_output")
        return PredictionResult(
            sample_id=item.sample_id,
            source=item.source,
            image=item.image.copy(),
            probability=probability.copy(),
            prediction=prediction.astype(bool, copy=False),
            entropy=np.asarray(maps["normalized_binary_predictive_entropy"], dtype=np.float32).copy(),
            maximum_class_probability=np.asarray(maps["maximum_class_probability"], dtype=np.float32).copy(),
            uncertainty=dict(uncertainty),
            latency_seconds=latency,
            target=None if item.target is None else item.target.copy(),
        )

    def _prediction_payload(self, result: PredictionResult, asset_kinds: Sequence[str]) -> dict[str, Any]:
        ground_truth_metrics: dict[str, Any] | None = None
        if result.target is not None:
            pixel_metrics = phase14_module._mask_metrics(result.target, result.prediction)
            boundary_metrics = phase14_module._boundary_metrics(result.target, result.prediction)
            ground_truth_metrics = {
                "dice": float(pixel_metrics["dice"]),
                "iou": float(pixel_metrics["iou"]),
                "boundary_f1": float(boundary_metrics["boundary_f1"]),
                "tp_pixels": int(pixel_metrics["tp_pixels"]),
                "fp_pixels": int(pixel_metrics["fp_pixels"]),
                "fn_pixels": int(pixel_metrics["fn_pixels"]),
            }
        return {
            "source": result.source,
            "sample_id": result.sample_id,
            "probability_map_mean": float(np.mean(result.probability, dtype=np.float64)),
            "predicted_foreground_uncertainty": result.uncertainty.get("predicted_foreground_mean_entropy"),
            "predicted_foreground_uncertainty_defined": bool(result.uncertainty.get("predicted_foreground_entropy_defined", False)),
            "predicted_boundary_uncertainty": result.uncertainty.get("predicted_boundary_mean_entropy"),
            "predicted_boundary_uncertainty_defined": bool(result.uncertainty.get("predicted_boundary_entropy_defined", False)),
            "whole_image_entropy": float(result.uncertainty["whole_image_mean_entropy"]),
            "mean_maximum_class_probability": float(result.uncertainty["mean_maximum_class_probability"]),
            "predicted_tumor_pixel_count": result.predicted_tumor_pixel_count,
            "predicted_tumor_area_ratio": result.predicted_tumor_area_ratio,
            "inference_latency_seconds": result.latency_seconds,
            "device": "unknown" if self._device is None else str(self._device),
            "asset_kinds": list(asset_kinds),
            "ground_truth_available": result.target is not None,
            "ground_truth_metrics": ground_truth_metrics,
        }

    def infer_sample(self, sample_id: str, *, include_assets: bool = True) -> dict[str, Any]:
        item = self._sample_input(sample_id)
        original = self._infer_once(item)
        assets = build_visualization_assets(
            original_image=original.image,
            modified_image=None,
            original_probability=original.probability,
            modified_probability=None,
            original_prediction=original.prediction,
            modified_prediction=None,
            original_entropy=original.entropy,
            modified_entropy=None,
            original_maximum_class_probability=original.maximum_class_probability,
            modified_maximum_class_probability=None,
            boundary_band=phase13_module.compute_boundary_masks(original.prediction)[1],
            target=original.target,
        ) if include_assets else []
        return self._response(original, None, None, assets, request_id=None, corruption=None)

    def infer_upload(self, data: bytes, filename: str, *, include_assets: bool = True) -> dict[str, Any]:
        item = self._upload_input(data, filename)
        original = self._infer_once(item)
        assets = build_visualization_assets(
            original_image=original.image,
            modified_image=None,
            original_probability=original.probability,
            modified_probability=None,
            original_prediction=original.prediction,
            modified_prediction=None,
            original_entropy=original.entropy,
            modified_entropy=None,
            original_maximum_class_probability=original.maximum_class_probability,
            modified_maximum_class_probability=None,
            boundary_band=phase13_module.compute_boundary_masks(original.prediction)[1],
            target=None,
        ) if include_assets else []
        return self._response(original, None, None, assets, request_id=None, corruption=None)

    def robustness_sample(
        self,
        sample_id: str,
        corruption: str,
        value: float | int,
        *,
        base_seed: int = corruption_module.NOISE_SEED,
        include_assets: bool = True,
    ) -> dict[str, Any]:
        return self._robustness(self._sample_input(sample_id), corruption, value, base_seed=base_seed, include_assets=include_assets)

    def robustness_upload(
        self,
        data: bytes,
        filename: str,
        corruption: str,
        value: float | int,
        *,
        base_seed: int = corruption_module.NOISE_SEED,
        include_assets: bool = True,
    ) -> dict[str, Any]:
        return self._robustness(self._upload_input(data, filename), corruption, value, base_seed=base_seed, include_assets=include_assets)

    def _robustness(
        self,
        item: InferenceInput,
        corruption: str,
        value: float | int,
        *,
        base_seed: int,
        include_assets: bool,
    ) -> dict[str, Any]:
        try:
            name = corruption_module.canonical_corruption_name(corruption)
            if isinstance(base_seed, bool) or not isinstance(base_seed, (int, np.integer)):
                raise ValueError("base_seed must be an integer")
            modified_image = corruption_module.apply_corruption_value(
                item.image,
                name,
                value,
                sample_id=item.sample_id,
                base_seed=int(base_seed),
            )
        except corruption_module.CorruptionValidationError as exception:
            raise InputValidationError(str(exception), code="invalid_corruption_parameter") from exception
        except (TypeError, ValueError) as exception:
            raise InputValidationError(str(exception), code="invalid_corruption_parameter") from exception
        original = self._infer_once(item)
        modified_item = InferenceInput(item.sample_id, item.source, modified_image, item.target, item.sample, item.filename)
        modified = self._infer_once(modified_item)
        comparison = build_comparison(
            original_probability=original.probability,
            modified_probability=modified.probability,
            original_prediction=original.prediction,
            modified_prediction=modified.prediction,
            original_uncertainty=original.uncertainty,
            modified_uncertainty=modified.uncertainty,
            original_latency_seconds=original.latency_seconds,
            modified_latency_seconds=modified.latency_seconds,
            target=item.target,
        )
        assets = build_visualization_assets(
            original_image=original.image,
            modified_image=modified.image,
            original_probability=original.probability,
            modified_probability=modified.probability,
            original_prediction=original.prediction,
            modified_prediction=modified.prediction,
            original_entropy=original.entropy,
            modified_entropy=modified.entropy,
            original_maximum_class_probability=original.maximum_class_probability,
            modified_maximum_class_probability=modified.maximum_class_probability,
            boundary_band=phase13_module.compute_boundary_masks(modified.prediction)[1],
            target=item.target,
        ) if include_assets else []
        protocol = corruption_module.protocol_json()
        definition = next(entry for entry in protocol["corruptions"] if entry["corruption"] == name)
        matched_severity = [
            index + 1 for index, level_value in enumerate(definition["levels"])
            if float(level_value) == float(value)
        ]
        corruption_payload = {
            "corruption": name,
            "display_name": definition["display_name"],
            "parameter": definition["parameter"],
            "unit": definition["unit"],
            "value": float(value) if isinstance(value, (float, np.floating)) else int(value),
            "matched_severity_levels": matched_severity,
            "base_seed": int(base_seed),
            "simultaneous_corruptions": False,
            "synthetic_stress_test": True,
        }
        return self._response(original, modified, comparison, assets, request_id=None, corruption=corruption_payload)

    def _response(
        self,
        original: PredictionResult,
        modified: PredictionResult | None,
        comparison: dict[str, Any] | None,
        assets: Sequence[Mapping[str, Any]],
        *,
        request_id: str | None,
        corruption: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        asset_kinds = [str(asset["kind"]) for asset in assets]
        payload = {
            "schema_version": "phase15.v1",
            "request_id": request_id or "pending",
            "model_id": "S06",
            "threshold": 0.50,
            "preprocessing": self.settings.as_public_preprocessing(),
            "original": self._prediction_payload(original, asset_kinds),
            "modified": None if modified is None else self._prediction_payload(modified, asset_kinds),
            "comparison": comparison,
            "corruption": None if corruption is None else dict(corruption),
            "assets": list(assets),
            "research_scope": "Research and educational demonstration only; not a clinical diagnostic tool.",
            "limitations": self.limitations(),
        }
        return payload


__all__ = [
    "ALLOWED_UPLOAD_SUFFIXES",
    "ALLOWED_UPLOAD_FORMATS",
    "InferenceInput",
    "PredictionResult",
    "InferenceEngine",
    "preprocess_uploaded_bytes",
]
