"""In-memory, layer-separated visualization assets for the future frontend."""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
from PIL import Image


def _finite_array(value: Any, *, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim not in {2, 3} or (array.ndim == 3 and array.shape[-1] != 3):
        raise ValueError(f"{label} must be a two-dimensional scalar or HxWx3 RGB array")
    if not np.isfinite(array.astype(np.float32, copy=False)).all():
        raise ValueError(f"{label} contains non-finite values")
    return array


def _png_data_url(array: np.ndarray, *, mode: str) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array, mode=mode).save(buffer, format="PNG", optimize=False)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _asset(
    kind: str,
    data: np.ndarray,
    *,
    mode: str,
    value_range: tuple[float, float] | None,
    description: str,
) -> dict[str, Any]:
    array = _finite_array(data, label=kind)
    return {
        "kind": kind,
        "mime_type": "image/png",
        "width": int(array.shape[1]),
        "height": int(array.shape[0]),
        "encoding": "data_url",
        "data_url": _png_data_url(array, mode=mode),
        "value_range": None if value_range is None else [float(value_range[0]), float(value_range[1])],
        "description": description,
    }


def _gray(image: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    return np.rint(values * 255.0).astype(np.uint8)


def _mask(mask: np.ndarray) -> np.ndarray:
    return (np.asarray(mask, dtype=bool).astype(np.uint8) * 255).astype(np.uint8)


def _scalar_rgb(values: np.ndarray, *, low: float = 0.0, high: float = 1.0) -> np.ndarray:
    normalized = np.clip((np.asarray(values, dtype=np.float32) - low) / (high - low), 0.0, 1.0)
    # A compact blue-to-magenta-to-yellow map keeps scalar maps readable even
    # when the frontend has not yet attached a custom colormap.
    red = np.clip(2.0 * normalized, 0.0, 1.0)
    green = np.clip(2.0 * (1.0 - np.abs(normalized - 0.5) * 2.0), 0.0, 1.0)
    blue = np.clip(2.0 * (1.0 - normalized), 0.0, 1.0)
    return np.rint(np.stack((red, green, blue), axis=-1) * 255.0).astype(np.uint8)


def _overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.45) -> np.ndarray:
    base = np.repeat(_gray(image)[..., None], 3, axis=2).astype(np.float32)
    foreground = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    selector = np.asarray(mask, dtype=bool)
    base[selector] = (1.0 - alpha) * base[selector] + alpha * foreground
    return np.clip(np.rint(base), 0, 255).astype(np.uint8)


def _overlay_scalar_on_mask(image: np.ndarray, scalar: np.ndarray, mask: np.ndarray) -> np.ndarray:
    base = np.repeat(_gray(image)[..., None], 3, axis=2).astype(np.float32)
    colors = _scalar_rgb(scalar).astype(np.float32)
    selector = np.asarray(mask, dtype=bool)
    base[selector] = 0.25 * base[selector] + 0.75 * colors[selector]
    return np.clip(np.rint(base), 0, 255).astype(np.uint8)


def _error_map(target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    truth = np.asarray(target, dtype=bool)
    pred = np.asarray(prediction, dtype=bool)
    output = np.zeros((*truth.shape, 3), dtype=np.uint8)
    output[truth & pred] = (30, 180, 90)       # true positive
    output[~truth & pred] = (230, 55, 45)      # false positive
    output[truth & ~pred] = (45, 95, 220)      # false negative
    return output


def build_visualization_assets(
    *,
    original_image: np.ndarray,
    modified_image: np.ndarray | None,
    original_probability: np.ndarray,
    modified_probability: np.ndarray | None,
    original_prediction: np.ndarray,
    modified_prediction: np.ndarray | None,
    original_entropy: np.ndarray,
    modified_entropy: np.ndarray | None,
    original_maximum_class_probability: np.ndarray,
    modified_maximum_class_probability: np.ndarray | None,
    boundary_band: np.ndarray,
    target: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Return independent PNG layers without writing user data to disk."""
    assets: list[dict[str, Any]] = []
    assets.append(_asset("original_mri", _gray(original_image), mode="L", value_range=(0.0, 255.0), description="Phase 12 grayscale 256x256 preprocessed MRI."))
    assets.append(_asset("original_segmentation_mask", _mask(original_prediction), mode="L", value_range=(0.0, 255.0), description="Original S06 threshold 0.50 binary prediction mask."))
    assets.append(_asset("original_segmentation_overlay", _overlay_mask(original_image, original_prediction, (225, 55, 45)), mode="RGB", value_range=(0.0, 255.0), description="Original MRI with the prediction mask overlaid; image and mask remain separate."))
    assets.append(_asset("original_probability_map", _scalar_rgb(original_probability), mode="RGB", value_range=(0.0, 1.0), description="Original foreground probability map; RGB is a display encoding of scalar probability."))
    assets.append(_asset("original_uncertainty_map", _scalar_rgb(original_entropy), mode="RGB", value_range=(0.0, 1.0), description="Original normalized binary predictive entropy map from Phase 13."))
    assets.append(_asset("original_boundary_uncertainty_overlay", _overlay_scalar_on_mask(original_image, original_entropy, boundary_band), mode="RGB", value_range=(0.0, 1.0), description="Original MRI with normalized entropy displayed in the predicted boundary band."))
    assets.append(_asset("original_maximum_class_probability_map", _scalar_rgb(original_maximum_class_probability), mode="RGB", value_range=(0.0, 1.0), description="Original maximum class probability map max(p, 1-p)."))

    if modified_image is not None and modified_probability is not None and modified_prediction is not None and modified_entropy is not None and modified_maximum_class_probability is not None:
        assets.extend(
            (
                _asset("modified_mri", _gray(modified_image), mode="L", value_range=(0.0, 255.0), description="Corrupted MRI after the selected Phase 14 transform."),
                _asset("modified_segmentation_mask", _mask(modified_prediction), mode="L", value_range=(0.0, 255.0), description="Modified S06 threshold 0.50 binary prediction mask."),
                _asset("modified_segmentation_overlay", _overlay_mask(modified_image, modified_prediction, (225, 55, 45)), mode="RGB", value_range=(0.0, 255.0), description="Modified MRI with the prediction mask overlaid."),
                _asset("modified_probability_map", _scalar_rgb(modified_probability), mode="RGB", value_range=(0.0, 1.0), description="Modified foreground probability map."),
                _asset("modified_uncertainty_map", _scalar_rgb(modified_entropy), mode="RGB", value_range=(0.0, 1.0), description="Modified normalized binary predictive entropy map from Phase 13."),
                _asset("modified_maximum_class_probability_map", _scalar_rgb(modified_maximum_class_probability), mode="RGB", value_range=(0.0, 1.0), description="Modified maximum class probability map max(p, 1-p)."),
                _asset("prediction_difference_map", _mask(np.asarray(original_prediction, dtype=bool) != np.asarray(modified_prediction, dtype=bool)), mode="L", value_range=(0.0, 255.0), description="Pixels whose binary prediction changed between original and modified inference."),
                _asset("boundary_uncertainty_overlay", _overlay_scalar_on_mask(modified_image, modified_entropy, boundary_band), mode="RGB", value_range=(0.0, 1.0), description="Modified MRI with normalized entropy displayed only in the predicted boundary band."),
            )
        )

    if target is not None:
        truth = np.asarray(target, dtype=bool)
        assets.append(_asset("ground_truth_mask", _mask(truth), mode="L", value_range=(0.0, 255.0), description="Ground-truth mask from the approved dataset sample."))
        assets.append(_asset("original_ground_truth_overlay", _overlay_mask(original_image, truth, (30, 180, 90)), mode="RGB", value_range=(0.0, 255.0), description="Original MRI with the ground-truth mask overlaid."))
        if modified_image is not None and modified_prediction is not None:
            assets.append(_asset("modified_ground_truth_overlay", _overlay_mask(modified_image, truth, (30, 180, 90)), mode="RGB", value_range=(0.0, 255.0), description="Modified MRI with the unchanged ground-truth mask overlaid."))
            assets.append(_asset("original_error_map", _error_map(truth, original_prediction), mode="RGB", value_range=(0.0, 255.0), description="Original TP green, FP red, FN blue error map."))
            assets.append(_asset("modified_error_map", _error_map(truth, modified_prediction), mode="RGB", value_range=(0.0, 255.0), description="Modified TP green, FP red, FN blue error map."))
    return assets


__all__ = ["build_visualization_assets"]
