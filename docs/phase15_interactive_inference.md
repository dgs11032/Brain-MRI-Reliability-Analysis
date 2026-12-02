# Phase 15 Interactive Segmentation Inference and Backend API

Phase 15 adds a reusable S06 inference engine and a lightweight FastAPI service. It is separate from the Phase 1–14 analysis scripts and does not alter their reports, checkpoint, threshold, or frontend code.

## Research boundary

- The checkpoint remains the Phase 11.9 locked S06 checkpoint.
- The operating threshold remains exactly `0.50`.
- Inference uses the Phase 12 grayscale, EXIF-aware, bilinear-antialiased 256×256 preprocessing and the Phase 12 inference loop.
- Normalized binary predictive entropy is reused from Phase 13. It is a deterministic predictive-ambiguity proxy, not Bayesian uncertainty or clinically validated confidence.
- The six Phase 14 transformations are synthetic image-quality stress tests. They are not physical MRI acquisition simulations.
- Area is reported in pixels and as a fraction of the 256×256 image. No mm² or cm² value is produced because physical spacing is unavailable.
- Ground-truth Dice, IoU, accuracy, and error maps are returned only for approved dataset samples. Upload responses set `ground_truth_available=false` and return no estimated ground-truth metric.
- The service is for research and educational demonstration, not clinical diagnosis.

## New files

- `backend/inference.py`: lazy, thread-safe model reuse, strict S06 checkpoint/fingerprint loading, Phase 12 input adapter and inference runner, CPU/CUDA selection, uncertainty maps, and latency.
- `backend/inference_imports.py`: import boundary for the existing script modules.
- `backend/comparison.py`: prediction-stability and optional ground-truth comparison metrics.
- `backend/visualization.py`: in-memory, layer-separated PNG data URLs. Uploaded images are not written to disk.
- `backend/catalog.py`: read-only approved sample catalog and Phase 12–14 research-artifact catalog.
- `backend/settings.py`: environment-driven artifact paths and bounded upload controls.
- `backend/schemas.py`: versioned response and JSON request models.
- `backend/app.py`: FastAPI application factory and routes.
- `backend/__main__.py`: Uvicorn module entry point.
- `scripts/phase15_inference_smoke_test.py`: real-artifact smoke test with no mock fallback.
- `tests/test_phase15_inference.py`: offline preprocessing, engine, corruption, uncertainty, comparison, and missing-artifact contracts.
- `tests/test_phase15_api.py`: API contract, upload validation, sample handling, and read-only artifact access contracts.
- `tests/test_phase15_artifacts.py`: synthetic Phase 12–14 web_assets and integrity-manifest catalog contracts.

## Existing implementation reused

| Phase 15 behavior | Existing source |
| --- | --- |
| S06 model lock, checkpoint SHA-256/size verification, strict restore, `eval()` | `scripts/phase12_final_segmentation_test.py` |
| Phase 12 grayscale, EXIF transpose, bilinear antialias resize, 256×256 tensor | `FinalTestSegmentationDataset` in `scripts/phase12_final_segmentation_test.py` and its `baseline._safe_open_pair` helper |
| Sequential `torch.inference_mode()` inference, CPU/CUDA handling, CUDA autocast, latency | `run_test_inference()` in `scripts/phase12_final_segmentation_test.py` |
| Normalized binary entropy, maximum class probability, predicted foreground/boundary regions | `scripts/phase13_segmentation_uncertainty.py` |
| Corruption names, ranges, deterministic Gaussian Noise seed, protocol metadata | `scripts/segmentation_corruptions.py` |
| Paired mask and boundary metric policies | `scripts/phase14_segmentation_robustness.py` |
| Existing Phase 12, 13, and 14 report/web asset conventions | Read-only catalog in `backend/catalog.py` |

The backend calls `apply_corruption_value()` for slider values and never replaces a model output with a pre-generated image or map.

## Start the API

Run from the project root after installing `requirements.txt`:

```bash
python3 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

The default configuration follows the existing SageMaker paths under `reports/segmentation/` and `data/processed/segmentation/pairs/`. Override paths with:

```text
NEUROSCOPE_PHASE15_FINAL_MODEL_CONFIG
NEUROSCOPE_PHASE15_MANIFEST_DIR
NEUROSCOPE_PHASE15_PAIRS_DIR
NEUROSCOPE_PHASE15_PHASE12_OUTPUT_DIR
NEUROSCOPE_PHASE15_PHASE13_OUTPUT_DIR
NEUROSCOPE_PHASE15_PHASE14_OUTPUT_DIR
NEUROSCOPE_PHASE15_DEVICE=auto|cpu|cuda
NEUROSCOPE_PHASE15_MAX_UPLOAD_BYTES
NEUROSCOPE_PHASE15_MAX_IMAGE_PIXELS
NEUROSCOPE_PHASE15_MAX_SAMPLE_PAGE_SIZE
```

The service starts in a degraded state when artifacts are absent. It does not create mock predictions. Inference requests return HTTP 503 with `model_artifact_unavailable` until the real lock, checkpoint, matching manifest, and processed pairs are mounted.

## Required endpoints

All successful responses use `schema_version: "phase15.v1"`. Error responses use:

```json
{
  "schema_version": "phase15.v1",
  "error": "invalid_input",
  "message": "human-readable explanation",
  "details": {}
}
```

### `GET /health`

Returns process status and whether the configured model and sample catalog are available. `status` is `ok` only when both are available; otherwise it is `degraded`. This endpoint does not load the model.

### `GET /api/model/info`

Returns the fixed model identity, threshold, preprocessing contract, configured artifact references, artifact availability, lazy-load state, and model load count. A checkpoint fingerprint is present only after the real loader has verified it.

### `GET /api/corruptions`

Returns `segmentation_corruptions.protocol_json()` unchanged as the UI source of truth. Each corruption includes its parameter, unit, five study levels, slider minimum/maximum/default/step, and physical-MRI limitation.

### `GET /api/samples?split=Test&offset=0&limit=50`

Returns approved manifest metadata keyed by `sample_id`. The default split is `Test`, and the service caps `limit` using `NEUROSCOPE_PHASE15_MAX_SAMPLE_PAGE_SIZE`. Paths are never returned. `inference_supported` is true only for a readable approved Test image.

### `GET /api/samples/{sample_id}`

Returns one sample record and the locked preprocessing contract. The route treats the ID as a key, never as a filesystem path. Absolute paths, slashes, backslashes, NULs, and traversal-like IDs are rejected.

### `POST /api/inference`

Accepts either of these request forms:

**JSON, existing sample**

```json
{
  "sample_id": "approved-test-id",
  "include_assets": true
}
```

**JSON, upload**

```json
{
  "image_base64": "iVBORw0KGgo...",
  "filename": "scan.png",
  "include_assets": true
}
```

**Multipart**

- `sample_id`, or `file`/`image`, but not both
- optional `include_assets`
- upload formats: PNG, JPEG, TIFF, BMP, or WEBP
- the upload is decoded, validated, preprocessed, inferred, and discarded in memory

The response contains the original probability map summary, binary mask summary, entropy summaries, maximum-class-probability summary, pixel count, image-area ratio, latency, and separate visualization assets. It does not return ground-truth metrics for uploads.

### `POST /api/robustness/simulate`

Uses the same sample or upload input and adds:

```json
{
  "sample_id": "approved-test-id",
  "corruption": "gaussian_noise",
  "value": 0.05,
  "include_assets": true
}
```

The multipart equivalent uses form fields `sample_id` or `file`, `corruption`, `value`, optional `base_seed`, and `include_assets`. The endpoint runs original inference, applies exactly one `apply_corruption_value()` transform to the preprocessed image, runs modified inference through S06, and then computes the comparison. Gaussian Noise uses the stable sample ID or upload content-derived ID, so repeated requests with the same image, sample ID, value, and base seed reproduce the same corrupted input.

`value` is validated against the protocol slider range. Resolution and JPEG values must be integer-valued. The endpoint rejects unknown corruption names, missing Gaussian Noise IDs, nonfinite values, and out-of-range values.

## Response structure

`InferenceResponse` contains:

- `original`: `PredictionPayload`
- `modified`: a second `PredictionPayload` for robustness simulation, otherwise `null`
- `comparison`: `ComparisonMetrics` for robustness simulation, otherwise `null`
- `corruption`: canonical corruption and value metadata, otherwise `null`
- `assets`: independent `VisualizationAsset` objects
- `limitations`: explicit research interpretation limits

`ComparisonMetrics` separates prediction stability from ground-truth performance:

- Prediction stability: mask Dice/IoU between original and modified predictions, changed-pixel fraction, predicted area-ratio change, probability-map mean absolute difference, entropy changes, and original/modified/total latency.
- Ground-truth performance: present only for a dataset sample, with original and modified Dice/IoU, Dice/IoU drops, Boundary F1 change, TP/FP/FN counts, and error asset references.
- Uploads: `ground_truth_available=false` and `ground_truth_metrics=null`. No accuracy or error map is calculated or estimated.

## Visualization assets

Assets are separate, independent PNG data URLs. The frontend can set visibility and opacity per `kind` without re-running inference:

```text
original_mri
modified_mri
original_segmentation_mask
modified_segmentation_mask
original_segmentation_overlay
modified_segmentation_overlay
original_probability_map
modified_probability_map
original_uncertainty_map
modified_uncertainty_map
original_maximum_class_probability_map
modified_maximum_class_probability_map
boundary_uncertainty_overlay
prediction_difference_map
ground_truth_mask
original_ground_truth_overlay
modified_ground_truth_overlay
original_error_map
modified_error_map
```

Ground-truth and error assets are present only when an approved dataset mask is available. Data URLs are generated in memory and are not persisted.

## Read-only Phase 12–14 artifact access

`GET /api/research/artifacts` and `GET /api/research/artifacts/{artifact_id}` expose a validated catalog for:

- `final_segmentation`: final overall, class-wise, size-wise, and failure-case reports.
- `uncertainty`: uncertainty, calibration, risk-coverage, and gallery assets.
- `robustness`: robustness, class-wise/size-wise robustness, failure-case, and gallery assets.

The catalog uses an explicit allowlist, checks regular non-symlink files and safe relative references, and returns `available=false` for incomplete or missing bundles. It does not serve arbitrary filesystem paths, copy prediction archives, load checkpoints, create a cross-phase artifact, or mutate existing reports. Existing bundle-local `web_assets` manifests remain the source of truth.

## Real SageMaker smoke test

The local checkout intentionally lacks the real checkpoint and dataset. On the approved SageMaker clone, after the Phase 11.9–14 artifacts are present:

```bash
cd /home/sagemaker-user/NeuroScope-AI
export PYTHONPATH="$PWD"
export NEUROSCOPE_PHASE15_DEVICE=cuda
python3 scripts/phase15_inference_smoke_test.py \
  --sample-id '<approved-Test-sample-id>' \
  --corruption gaussian_noise \
  --value 0.05
```

The command verifies one original and one modified real S06 inference, prints runtime-derived prediction stability and ground-truth metrics, and exits without writing uploaded images or research bundles. Omit `--sample-id` to use the first sorted Test sample from the approved manifest. Use `--device cpu` only for a CPU smoke check; no mock fallback exists.

For a direct API smoke check after starting Uvicorn:

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/api/model/info
curl -sS 'http://127.0.0.1:8000/api/samples?split=Test&limit=1'
curl -sS -X POST http://127.0.0.1:8000/api/robustness/simulate \
  -H 'Content-Type: application/json' \
  -d '{"sample_id":"<approved-Test-sample-id>","corruption":"brightness","value":0.8,"include_assets":false}'
```

The response's `ground_truth_metrics` and actual latency values are valid only when returned by the mounted artifacts and model. This documentation contains no fabricated research result.

## Resource expectations

Exact runtime depends on the S06 ResNet34 U-Net implementation, PyTorch/CUDA versions, input size, and device. The service keeps one model instance resident and processes one 256×256 image at a time by default (`batch_size=1`, `num_workers=0`). Approximate planning bounds, not measured project results:

- CPU model memory: roughly 1–2 GB process RSS after the pretrained ResNet34 weights, model, runtime libraries, and Python stack are loaded. CPU latency should be measured on the target SageMaker or local machine rather than assumed.
- CUDA model memory: typically hundreds of MB to about 1 GB for batch-one inference, plus CUDA/PyTorch allocator overhead. `torch.cuda` allocation should be measured by the deployment smoke test.
- A robustness request performs two model passes and one in-memory corruption. Its latency is approximately original inference plus modified inference and serialization of requested assets.
- Returning all PNG data URLs increases response size. Set `include_assets=false` for a latency/contract smoke test and request assets only for visualization.

## Known limits and frontend integration

The backend does not modify the current frontend. A future frontend should:

1. Fetch `/api/corruptions` and build controls from `protocol.slider` rather than copying ranges.
2. Fetch `/api/samples` and use `sample_id` as the stable key.
3. Send either `sample_id` or a file to `/api/inference`.
4. Send the same input plus one corruption/value to `/api/robustness/simulate`.
5. Render each `assets[].kind` as an independent layer and use `comparison` only for the metrics applicable to the input source.
6. Fetch `/api/research/artifacts` for availability and then consume only validated, read-only bundle references through a future explicit asset-serving boundary.

No patient identity, physical spacing, clinical calibration, uncertainty guarantee, acquisition-artifact fidelity, or patient-level independence is introduced by this phase.
