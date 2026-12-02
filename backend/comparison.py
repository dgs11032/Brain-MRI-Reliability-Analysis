"""Original-versus-modified prediction metrics for interactive inference."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .errors import InferenceEngineError

# Phase 14 already owns the project mask and boundary metric policies.  These
# imports deliberately call those implementations instead of copying policies.
from .inference_imports import phase13_module, phase14_module


def _optional_difference(original: Any, modified: Any) -> float | None:
    if original is None or modified is None:
        return None
    try:
        first = float(original)
        second = float(modified)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(first) or not math.isfinite(second):
        return None
    return float(second - first)


def _as_map(value: Any, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all() or np.any(array < 0.0) or np.any(array > 1.0):
        raise InferenceEngineError(f"{label} must be a finite two-dimensional map in [0,1].", code="invalid_inference_output")
    return array


def _as_mask(value: Any, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2:
        raise InferenceEngineError(f"{label} must be two-dimensional.", code="invalid_inference_output")
    return array.astype(bool, copy=False)


def build_comparison(
    *,
    original_probability: Any,
    modified_probability: Any,
    original_prediction: Any,
    modified_prediction: Any,
    original_uncertainty: dict[str, Any],
    modified_uncertainty: dict[str, Any],
    original_latency_seconds: float,
    modified_latency_seconds: float,
    target: Any | None,
) -> dict[str, Any]:
    """Build prediction-stability metrics and optional GT metrics.

    If ``target`` is absent, this function deliberately emits no GT-derived
    metric.  Prediction stability is a separate quantity and never stands in
    for Dice, IoU, accuracy, or an error map.
    """
    clean_probability = _as_map(original_probability, "original probability")
    changed_probability = _as_map(modified_probability, "modified probability")
    clean_prediction = _as_mask(original_prediction, "original prediction")
    changed_prediction = _as_mask(modified_prediction, "modified prediction")
    if clean_probability.shape != changed_probability.shape or clean_prediction.shape != changed_prediction.shape or clean_probability.shape != clean_prediction.shape:
        raise InferenceEngineError("Original and modified inference geometries differ.", code="invalid_inference_output")

    stability = phase14_module._mask_metrics(clean_prediction, changed_prediction)
    original_area = float(np.mean(clean_prediction))
    modified_area = float(np.mean(changed_prediction))
    comparison: dict[str, Any] = {
        "prediction_mask_dice": float(stability["dice"]),
        "prediction_mask_iou": float(stability["iou"]),
        "changed_pixel_fraction": float(np.mean(clean_prediction != changed_prediction)),
        "predicted_tumor_area_ratio_change": float(modified_area - original_area),
        "probability_map_mean_absolute_difference": float(np.mean(np.abs(clean_probability - changed_probability), dtype=np.float64)),
        "whole_image_entropy_change": float(modified_uncertainty["whole_image_mean_entropy"] - original_uncertainty["whole_image_mean_entropy"]),
        "predicted_foreground_entropy_change": _optional_difference(
            original_uncertainty.get("predicted_foreground_mean_entropy"),
            modified_uncertainty.get("predicted_foreground_mean_entropy"),
        ),
        "predicted_boundary_entropy_change": _optional_difference(
            original_uncertainty.get("predicted_boundary_mean_entropy"),
            modified_uncertainty.get("predicted_boundary_mean_entropy"),
        ),
        "original_inference_latency_seconds": float(original_latency_seconds),
        "modified_inference_latency_seconds": float(modified_latency_seconds),
        "inference_latency_seconds": float(original_latency_seconds + modified_latency_seconds),
        "ground_truth_available": target is not None,
        "ground_truth_metrics": None,
    }

    if target is not None:
        truth = np.asarray(target, dtype=bool)
        if truth.shape != clean_prediction.shape:
            raise InferenceEngineError("Ground-truth geometry differs from inference output.", code="invalid_ground_truth")
        original_gt = phase14_module._mask_metrics(truth, clean_prediction)
        modified_gt = phase14_module._mask_metrics(truth, changed_prediction)
        original_boundary = phase14_module._boundary_metrics(truth, clean_prediction)
        modified_boundary = phase14_module._boundary_metrics(truth, changed_prediction)
        comparison["ground_truth_metrics"] = {
            "original_dice": float(original_gt["dice"]),
            "original_iou": float(original_gt["iou"]),
            "modified_dice": float(modified_gt["dice"]),
            "modified_iou": float(modified_gt["iou"]),
            "dice_drop": float(original_gt["dice"] - modified_gt["dice"]),
            "iou_drop": float(original_gt["iou"] - modified_gt["iou"]),
            "original_boundary_f1": float(original_boundary["boundary_f1"]),
            "modified_boundary_f1": float(modified_boundary["boundary_f1"]),
            "boundary_f1_change": float(modified_boundary["boundary_f1"] - original_boundary["boundary_f1"]),
            "original_tp_pixels": int(original_gt["tp_pixels"]),
            "original_fp_pixels": int(original_gt["fp_pixels"]),
            "original_fn_pixels": int(original_gt["fn_pixels"]),
            "modified_tp_pixels": int(modified_gt["tp_pixels"]),
            "modified_fp_pixels": int(modified_gt["fp_pixels"]),
            "modified_fn_pixels": int(modified_gt["fn_pixels"]),
            "error_asset_kinds": ["original_error_map", "modified_error_map"],
        }
    return comparison


__all__ = ["build_comparison"]
