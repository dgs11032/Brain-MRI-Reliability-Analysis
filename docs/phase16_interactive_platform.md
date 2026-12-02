# Phase 16 · NeuroScope AI Interactive Research Platform

Phase 16 adds the Midnight Intelligence research interface around the existing Phase 15 FastAPI service. The implementation is intentionally read-only with respect to Phase 1–15 reports, manifests, checkpoints, and locked evaluation settings.

## Frontend stack

- React 18
- TypeScript 5
- Vite 6
- CSS modules are not required; the design system is defined in `frontend/src/styles.css`.
- No chart dependency is used. The platform renders small SVG charts from validated JSON/CSV rows and keeps larger image artifacts as image assets.
- API calls use relative URLs by default. Set `VITE_API_BASE_URL` only when the API is hosted at a different origin or proxy prefix.

## Routes

| Route | Page |
| --- | --- |
| `/` | Overview |
| `/workspace` | MRI Workspace |
| `/robustness` | Robustness Lab |
| `/uncertainty` | Uncertainty Explorer |
| `/research` | Research Analytics |
| `/cases` | Case Atlas |
| `/methodology` | Methodology |

The selected approved sample is copied to `?sample=<sample_id>` when possible. State is held in the React provider while navigating and is refreshed from the URL on direct access.

## Local development

Install the Python dependencies once, then start the API from the project root:

```bash
python3 -m pip install -r requirements.txt
python3 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In another terminal, start the Vite development server:

```bash
cd frontend
npm install
npm run dev
```

Open the URL printed by Vite. Its development proxy forwards `/health` and `/api` to the locally running API. The checked-in repository does not contain the S06 checkpoint, approved segmentation manifest, processed pairs, or Phase 12–14 segmentation bundles, so local health is expected to be `degraded` and real inference remains unavailable until those approved SageMaker artifacts are mounted.

Run checks with:

```bash
cd frontend
npm run typecheck
npm run build
cd ..
python3 -m unittest discover -s tests -p 'test_*.py'
```

## Production build and single-origin serving

Build the frontend from the project root:

```bash
cd frontend
npm install
npm run build
cd ..
python3 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

`backend.app` mounts `frontend/dist` at `/` only when the production build exists. API routes remain under `/health` and `/api/*`, and the browser still uses relative URLs. This keeps the UI and API on one origin and avoids hard-coded localhost paths under a SageMaker proxy prefix.

## SageMaker JupyterLab

From the SageMaker project directory, mount the Phase 11.9–14 artifacts and checkpoint through the existing environment variables, then run:

```bash
export PYTHONPATH="$PWD"
export NEUROSCOPE_PHASE15_DEVICE=cuda
python3 -m pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
python3 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Use the JupyterLab port/proxy action for port `8000`. Depending on the SageMaker JupyterLab deployment, the resulting URL is usually a proxy URL ending in `/proxy/8000/` or the equivalent port-forwarded URL shown by the IDE. Do not add that prefix to the frontend source; Vite and the FastAPI single-origin build resolve API paths relatively.

Relevant environment overrides are documented in `docs/phase15_interactive_inference.md` and include:

- `NEUROSCOPE_PHASE15_FINAL_MODEL_CONFIG`
- `NEUROSCOPE_PHASE15_MANIFEST_DIR`
- `NEUROSCOPE_PHASE15_PAIRS_DIR`
- `NEUROSCOPE_PHASE15_PHASE12_OUTPUT_DIR`
- `NEUROSCOPE_PHASE15_PHASE13_OUTPUT_DIR`
- `NEUROSCOPE_PHASE15_PHASE14_OUTPUT_DIR`
- `NEUROSCOPE_PHASE15_DEVICE=cuda`

## Phase 16 backend additions

The existing Phase 15 contracts remain available. Phase 16 adds:

- `GET /api/samples/{sample_id}/image` — serves the approved sample after the locked grayscale 256×256 preprocessing. It never serves arbitrary paths.
- `GET /api/research/artifacts/{artifact_id}/resource/{resource_path}` — serves only explicit Phase 12–14 JSON/CSV resources, approved `figures/` and `galleries/` image references, and paths listed by a validated `web_assets/asset_manifest.json`. Traversal, symlinks, checkpoints, prediction archives, and arbitrary files are rejected.
- `PredictionPayload.ground_truth_metrics` — returned only when an approved dataset target exists. Uploads keep this value `null`.
- `original_boundary_uncertainty_overlay` — an in-memory visualization layer for the predicted boundary band.
- Production static serving from `frontend/dist` after a build.

No checkpoint, source research bundle, or upload is copied or modified by these routes.

## Research integrity boundaries

- S06 and threshold `0.50` remain fixed.
- Interactive robustness requests call the real Phase 15 simulation endpoint and use the ranges returned by `/api/corruptions`.
- Slider requests are debounced, deduplicated, abort stale work, and ignore stale responses.
- Population charts use stored Phase 12–14 values. The UI does not interpolate an unmeasured slider value into a population result.
- Ground-truth metrics and error maps are shown only for approved dataset samples with a returned target.
- Uploads are decoded and inferred in memory; they are not persistently stored.
- Missing model, dataset, or research artifacts produce explicit unavailable states rather than synthetic MRI, metrics, or API responses.
- Area is reported in pixels and image-area ratio. No physical area is inferred.
- Predictive entropy is described as a deterministic ambiguity proxy, not Bayesian uncertainty or clinical confidence.
