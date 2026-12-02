"""Versioned API response and JSON request schemas for Phase 15."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


SCHEMA_VERSION = "phase15.v1"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", ser_json_inf_nan="null")


class ErrorResponse(StrictModel):
    schema_version: str = SCHEMA_VERSION
    error: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(StrictModel):
    schema_version: str = SCHEMA_VERSION
    status: Literal["ok", "degraded"]
    service: str = "neuroscope-phase15"
    model_artifact_available: bool
    sample_catalog_available: bool
    model_loaded: bool
    limitations: list[str] = Field(default_factory=list)


class ModelInfoResponse(StrictModel):
    schema_version: str = SCHEMA_VERSION
    model_id: str = "S06"
    architecture: str = "resnet34_unet"
    threshold: float = 0.50
    checkpoint_fingerprint: dict[str, Any] | None = None
    checkpoint_available: bool
    final_model_config_available: bool
    manifest_available: bool
    loaded: bool
    load_count: int
    requested_device: str
    resolved_device: str | None = None
    preprocessing: dict[str, Any]
    configured_artifacts: dict[str, str]
    research_scope: str
    limitations: list[str] = Field(default_factory=list)
    load_error: str | None = None


class CorruptionsResponse(StrictModel):
    schema_version: str = SCHEMA_VERSION
    protocol: dict[str, Any]


class SampleSummary(StrictModel):
    sample_id: str
    class_label: str
    split: Literal["Train", "Validation", "Test"]
    width: int
    height: int
    foreground_pixels: int
    foreground_fraction: float
    ground_truth_available: bool
    image_available: bool
    mask_available: bool
    inference_supported: bool


class SampleListResponse(StrictModel):
    schema_version: str = SCHEMA_VERSION
    samples: list[SampleSummary]
    total: int
    offset: int
    limit: int
    split: str
    catalog_available: bool
    catalog_error: str | None = None


class SampleDetailResponse(StrictModel):
    schema_version: str = SCHEMA_VERSION
    sample: SampleSummary
    preprocessing: dict[str, Any]
    source_policy: str


class VisualizationAsset(StrictModel):
    kind: str
    mime_type: Literal["image/png"] = "image/png"
    width: int = 256
    height: int = 256
    encoding: Literal["data_url"] = "data_url"
    data_url: str
    value_range: list[float] | None = None
    description: str


class GroundTruthPredictionMetrics(StrictModel):
    """Metrics for one prediction against an approved dataset target."""

    dice: float
    iou: float
    boundary_f1: float
    tp_pixels: int
    fp_pixels: int
    fn_pixels: int


class PredictionPayload(StrictModel):
    source: Literal["dataset_sample", "upload"]
    sample_id: str
    probability_map_mean: float
    predicted_foreground_uncertainty: float | None
    predicted_foreground_uncertainty_defined: bool
    predicted_boundary_uncertainty: float | None
    predicted_boundary_uncertainty_defined: bool
    whole_image_entropy: float
    mean_maximum_class_probability: float
    predicted_tumor_pixel_count: int
    predicted_tumor_area_ratio: float
    inference_latency_seconds: float
    device: str
    asset_kinds: list[str] = Field(default_factory=list)
    ground_truth_available: bool
    ground_truth_metrics: GroundTruthPredictionMetrics | None = None


class GroundTruthMetrics(StrictModel):
    original_dice: float
    original_iou: float
    modified_dice: float
    modified_iou: float
    dice_drop: float
    iou_drop: float
    original_boundary_f1: float
    modified_boundary_f1: float
    boundary_f1_change: float
    original_tp_pixels: int
    original_fp_pixels: int
    original_fn_pixels: int
    modified_tp_pixels: int
    modified_fp_pixels: int
    modified_fn_pixels: int
    error_asset_kinds: list[str] = Field(default_factory=list)


class ComparisonMetrics(StrictModel):
    prediction_mask_dice: float
    prediction_mask_iou: float
    changed_pixel_fraction: float
    predicted_tumor_area_ratio_change: float
    probability_map_mean_absolute_difference: float
    whole_image_entropy_change: float
    predicted_foreground_entropy_change: float | None
    predicted_boundary_entropy_change: float | None
    original_inference_latency_seconds: float
    modified_inference_latency_seconds: float
    inference_latency_seconds: float
    ground_truth_available: bool
    ground_truth_metrics: GroundTruthMetrics | None = None


class InferenceResponse(StrictModel):
    schema_version: str = SCHEMA_VERSION
    request_id: str
    model_id: str = "S06"
    threshold: float = 0.50
    preprocessing: dict[str, Any]
    original: PredictionPayload
    modified: PredictionPayload | None = None
    comparison: ComparisonMetrics | None = None
    corruption: dict[str, Any] | None = None
    assets: list[VisualizationAsset] = Field(default_factory=list)
    research_scope: str
    limitations: list[str] = Field(default_factory=list)


class JsonInferenceRequest(StrictModel):
    """JSON alternative to the multipart upload form."""

    sample_id: str | None = None
    image_base64: str | None = None
    filename: str | None = None
    include_assets: bool = True


class JsonRobustnessRequest(JsonInferenceRequest):
    corruption: str
    value: float | int
    base_seed: int | None = None


class ResearchArtifactSummary(StrictModel):
    schema_version: str = SCHEMA_VERSION
    artifact_id: str
    phase: str
    report_version: str | None = None
    status: str | None = None
    available: bool
    integrity_pass: bool | None = None
    capabilities: dict[str, list[str]] = Field(default_factory=dict)
    asset_manifest: dict[str, Any] | None = None
    limitations: list[str] = Field(default_factory=list)
    error: str | None = None


class ResearchArtifactListResponse(StrictModel):
    schema_version: str = SCHEMA_VERSION
    artifacts: list[ResearchArtifactSummary]
    read_only: bool = True


__all__ = [
    "SCHEMA_VERSION",
    "ErrorResponse",
    "HealthResponse",
    "ModelInfoResponse",
    "CorruptionsResponse",
    "SampleSummary",
    "SampleListResponse",
    "SampleDetailResponse",
    "VisualizationAsset",
    "PredictionPayload",
    "GroundTruthPredictionMetrics",
    "GroundTruthMetrics",
    "ComparisonMetrics",
    "InferenceResponse",
    "JsonInferenceRequest",
    "JsonRobustnessRequest",
    "ResearchArtifactSummary",
    "ResearchArtifactListResponse",
]
