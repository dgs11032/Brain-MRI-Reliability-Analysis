export type PageId =
  | 'overview'
  | 'workspace'
  | 'robustness'
  | 'uncertainty'
  | 'research'
  | 'cases'
  | 'methodology';

export type LayerId =
  | 'original'
  | 'segmentation'
  | 'overlay'
  | 'probability'
  | 'uncertainty'
  | 'ground_truth'
  | 'error_map';

export type SourceType = 'dataset' | 'upload';

export interface HealthResponse {
  schema_version: string;
  status: 'ok' | 'degraded';
  service: string;
  model_artifact_available: boolean;
  sample_catalog_available: boolean;
  model_loaded: boolean;
  limitations: string[];
}

export interface ModelInfo {
  schema_version: string;
  model_id: string;
  architecture: string;
  threshold: number;
  checkpoint_fingerprint: Record<string, unknown> | null;
  checkpoint_available: boolean;
  final_model_config_available: boolean;
  manifest_available: boolean;
  loaded: boolean;
  load_count: number;
  requested_device: string;
  resolved_device: string | null;
  preprocessing: Record<string, unknown>;
  configured_artifacts: Record<string, string>;
  research_scope: string;
  limitations: string[];
  load_error: string | null;
}

export interface SampleSummary {
  sample_id: string;
  class_label: string;
  split: 'Train' | 'Validation' | 'Test';
  width: number;
  height: number;
  foreground_pixels: number;
  foreground_fraction: number;
  ground_truth_available: boolean;
  image_available: boolean;
  mask_available: boolean;
  inference_supported: boolean;
}

export interface SamplePage {
  samples: SampleSummary[];
  total: number;
  offset: number;
  limit: number;
  split: string;
  catalog_available: boolean;
  catalog_error: string | null;
}

export interface CorruptionSlider {
  minimum: number;
  maximum: number;
  default: number;
  step: number;
}

export interface CorruptionDefinition {
  corruption: string;
  display_name: string;
  parameter: string;
  unit: string;
  levels: number[];
  slider: CorruptionSlider;
  definition: string;
}

export interface CorruptionProtocol {
  schema_version: string;
  common_input_resolution: number[];
  input_domain: string;
  ground_truth_mask_policy: string;
  simultaneous_corruptions: boolean;
  synthetic_stress_test: boolean;
  physical_mri_claim: string;
  noise_seed_policy: Record<string, unknown>;
  corruptions: CorruptionDefinition[];
}

export interface VisualizationAsset {
  kind: string;
  mime_type: string;
  width: number;
  height: number;
  encoding: 'data_url';
  data_url: string;
  value_range: number[] | null;
  description: string;
}

export interface GroundTruthPredictionMetrics {
  dice: number;
  iou: number;
  boundary_f1: number;
  tp_pixels: number;
  fp_pixels: number;
  fn_pixels: number;
}

export interface PredictionPayload {
  source: 'dataset_sample' | 'upload';
  sample_id: string;
  probability_map_mean: number;
  predicted_foreground_uncertainty: number | null;
  predicted_foreground_uncertainty_defined: boolean;
  predicted_boundary_uncertainty: number | null;
  predicted_boundary_uncertainty_defined: boolean;
  whole_image_entropy: number;
  mean_maximum_class_probability: number;
  predicted_tumor_pixel_count: number;
  predicted_tumor_area_ratio: number;
  inference_latency_seconds: number;
  device: string;
  asset_kinds: string[];
  ground_truth_available: boolean;
  ground_truth_metrics: GroundTruthPredictionMetrics | null;
}

export interface GroundTruthMetrics {
  original_dice: number;
  original_iou: number;
  modified_dice: number;
  modified_iou: number;
  dice_drop: number;
  iou_drop: number;
  original_boundary_f1: number;
  modified_boundary_f1: number;
  boundary_f1_change: number;
  original_tp_pixels: number;
  original_fp_pixels: number;
  original_fn_pixels: number;
  modified_tp_pixels: number;
  modified_fp_pixels: number;
  modified_fn_pixels: number;
  error_asset_kinds: string[];
}

export interface ComparisonMetrics {
  prediction_mask_dice: number;
  prediction_mask_iou: number;
  changed_pixel_fraction: number;
  predicted_tumor_area_ratio_change: number;
  probability_map_mean_absolute_difference: number;
  whole_image_entropy_change: number;
  predicted_foreground_entropy_change: number | null;
  predicted_boundary_entropy_change: number | null;
  original_inference_latency_seconds: number;
  modified_inference_latency_seconds: number;
  inference_latency_seconds: number;
  ground_truth_available: boolean;
  ground_truth_metrics: GroundTruthMetrics | null;
}

export interface InferenceResponse {
  schema_version: string;
  request_id: string;
  model_id: string;
  threshold: number;
  preprocessing: Record<string, unknown>;
  original: PredictionPayload;
  modified: PredictionPayload | null;
  comparison: ComparisonMetrics | null;
  corruption: {
    corruption: string;
    display_name: string;
    parameter: string;
    unit: string;
    value: number;
    matched_severity_levels: number[];
    base_seed: number;
    simultaneous_corruptions: boolean;
    synthetic_stress_test: boolean;
  } | null;
  assets: VisualizationAsset[];
  research_scope: string;
  limitations: string[];
}

export interface ArtifactSummary {
  schema_version: string;
  artifact_id: 'final_segmentation' | 'uncertainty' | 'robustness' | string;
  phase: string;
  report_version: string | null;
  status: string | null;
  available: boolean;
  integrity_pass: boolean | null;
  capabilities: Record<string, string[]>;
  asset_manifest: Record<string, unknown> | null;
  limitations: string[];
  error: string | null;
}

export interface ApiErrorShape {
  schema_version?: string;
  error?: string;
  message?: string;
  details?: Record<string, unknown>;
}

export interface CsvRow {
  [key: string]: string;
}

export interface AppBootstrap {
  health: HealthResponse | null;
  model: ModelInfo | null;
  protocol: CorruptionProtocol | null;
  artifacts: ArtifactSummary[];
}
