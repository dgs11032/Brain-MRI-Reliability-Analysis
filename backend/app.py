"""FastAPI application factory for Phase 15 interactive inference."""

from __future__ import annotations

import base64
import binascii
import io
import logging
import mimetypes
import uuid
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import ValidationError

from .catalog import ResearchArtifactsCatalog, SampleCatalog
from .errors import CatalogUnavailableError, Phase15Error, SampleNotFoundError, InputValidationError
from .inference import InferenceEngine, preprocess_uploaded_bytes
from .inference_imports import corruption_module
from .schemas import (
    CorruptionsResponse,
    ErrorResponse,
    HealthResponse,
    InferenceResponse,
    JsonInferenceRequest,
    JsonRobustnessRequest,
    ModelInfoResponse,
    ResearchArtifactListResponse,
    ResearchArtifactSummary,
    SampleDetailResponse,
    SampleListResponse,
    SampleSummary,
)
from .settings import BackendSettings

LOGGER = logging.getLogger("neuroscope.phase15.api")


_INFERENCE_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "sample_id": {"type": "string"},
                        "image_base64": {"type": "string"},
                        "filename": {"type": "string"},
                        "include_assets": {"type": "boolean", "default": True},
                    },
                    "description": "Provide exactly one of sample_id or image_base64.",
                }
            },
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "sample_id": {"type": "string"},
                        "file": {"type": "string", "format": "binary"},
                        "include_assets": {"type": "boolean", "default": True},
                    },
                    "description": "Provide exactly one of sample_id or file.",
                }
            },
        },
    }
}
_ROBUSTNESS_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {
                "schema": {
                    "type": "object",
                    "required": ["corruption", "value"],
                    "properties": {
                        "sample_id": {"type": "string"},
                        "image_base64": {"type": "string"},
                        "filename": {"type": "string"},
                        "corruption": {"type": "string"},
                        "value": {"type": "number"},
                        "base_seed": {"type": "integer"},
                        "include_assets": {"type": "boolean", "default": True},
                    },
                    "description": "Provide exactly one of sample_id or image_base64.",
                }
            },
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["corruption", "value"],
                    "properties": {
                        "sample_id": {"type": "string"},
                        "file": {"type": "string", "format": "binary"},
                        "corruption": {"type": "string"},
                        "value": {"type": "number"},
                        "base_seed": {"type": "integer"},
                        "include_assets": {"type": "boolean", "default": True},
                    },
                    "description": "Provide exactly one of sample_id or file.",
                }
            },
        },
    }
}


def _error_payload(error: str, message: str, details: dict[str, Any] | None = None, *, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "schema_version": "phase15.v1",
            "error": error,
            "message": message,
            "details": details or {},
        },
    )


def _parse_bool(value: Any, *, default: bool = True) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().casefold() in {"1", "true", "yes", "on"}:
        return True
    if isinstance(value, str) and value.strip().casefold() in {"0", "false", "no", "off"}:
        return False
    raise InputValidationError("include_assets must be a boolean")


def _decode_base64(value: str, *, max_bytes: int) -> bytes:
    if not isinstance(value, str) or not value.strip():
        raise InputValidationError("image_base64 must be nonblank text")
    encoded = value.strip()
    if encoded.startswith("data:"):
        if "," not in encoded:
            raise InputValidationError("image data URL is malformed")
        header, encoded = encoded.split(",", 1)
        if ";base64" not in header.casefold():
            raise InputValidationError("image data URL must use base64 encoding")
    if len(encoded) > ((max_bytes + 2) * 4 // 3) + 16:
        raise InputValidationError("base64 upload exceeds the configured byte limit")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exception:
        raise InputValidationError("image_base64 is not valid base64") from exception
    if len(data) > max_bytes:
        raise InputValidationError("decoded upload exceeds the configured byte limit")
    return data


async def _parse_submission(request: Request, settings: BackendSettings, *, robustness: bool) -> dict[str, Any]:
    """Accept either a JSON request or a multipart file upload."""
    content_type = request.headers.get("content-type", "").casefold()
    sample_id: str | None = None
    image_bytes: bytes | None = None
    filename: str | None = None
    include_assets = True
    corruption: str | None = None
    value: float | int | None = None
    base_seed: int | None = None

    if content_type.startswith("multipart/form-data"):
        try:
            form = await request.form()
        except Exception as exception:
            raise InputValidationError("multipart form could not be decoded", details={"cause": exception.__class__.__name__}) from exception
        raw_sample_id = form.get("sample_id")
        sample_id = None if raw_sample_id in (None, "") else str(raw_sample_id)
        include_assets = _parse_bool(form.get("include_assets"), default=True)
        upload = form.get("file") or form.get("image")
        if upload is not None:
            if not hasattr(upload, "read") or not hasattr(upload, "filename"):
                raise InputValidationError("file must be an uploaded image")
            filename = str(getattr(upload, "filename", ""))
            upload_content_type = str(getattr(upload, "content_type", "") or "").casefold()
            if upload_content_type and not upload_content_type.startswith("image/") and upload_content_type != "application/octet-stream":
                raise InputValidationError("uploaded file content type must be an image")
            try:
                image_bytes = await upload.read(settings.max_upload_bytes + 1)
            finally:
                await upload.close()
        raw_base64 = form.get("image_base64")
        if raw_base64 not in (None, ""):
            if image_bytes is not None:
                raise InputValidationError("provide either file or image_base64, not both")
            image_bytes = _decode_base64(str(raw_base64), max_bytes=settings.max_upload_bytes)
            filename = str(form.get("filename") or "upload.png")
        if robustness:
            corruption = None if form.get("corruption") in (None, "") else str(form.get("corruption"))
            raw_value = form.get("value")
            if raw_value not in (None, ""):
                try:
                    value = float(raw_value)
                except (TypeError, ValueError) as exception:
                    raise InputValidationError("corruption value must be numeric") from exception
            raw_seed = form.get("base_seed")
            if raw_seed not in (None, ""):
                try:
                    base_seed = int(raw_seed)
                except (TypeError, ValueError) as exception:
                    raise InputValidationError("base_seed must be an integer") from exception
    elif content_type.startswith("application/json") or not content_type:
        try:
            payload = await request.json()
        except Exception as exception:
            raise InputValidationError("request body must be JSON or multipart/form-data") from exception
        try:
            parsed = JsonRobustnessRequest.model_validate(payload) if robustness else JsonInferenceRequest.model_validate(payload)
        except ValidationError as exception:
            raise InputValidationError("request body does not match the Phase 15 request schema", details={"fields": exception.errors()}) from exception
        sample_id = parsed.sample_id
        include_assets = parsed.include_assets
        if parsed.image_base64 is not None:
            image_bytes = _decode_base64(parsed.image_base64, max_bytes=settings.max_upload_bytes)
            filename = parsed.filename or "upload.png"
        if robustness:
            corruption = parsed.corruption
            value = parsed.value
            base_seed = parsed.base_seed
    else:
        raise InputValidationError("Content-Type must be application/json or multipart/form-data")

    if image_bytes is not None and len(image_bytes) > settings.max_upload_bytes:
        raise InputValidationError("uploaded image exceeds the configured byte limit")
    if sample_id not in (None, "") and image_bytes is not None:
        raise InputValidationError("provide either sample_id or an uploaded image, not both")
    if sample_id in (None, "") and image_bytes is None:
        raise InputValidationError("provide exactly one of sample_id or file/image_base64")
    if robustness and (corruption in (None, "") or value is None):
        raise InputValidationError("robustness simulation requires corruption and value")
    if base_seed is not None and isinstance(base_seed, bool):
        raise InputValidationError("base_seed must be an integer")
    return {
        "sample_id": sample_id,
        "image_bytes": image_bytes,
        "filename": filename,
        "include_assets": include_assets,
        "corruption": corruption,
        "value": value,
        "base_seed": base_seed,
    }


def _with_request_id(payload: dict[str, Any], request_id: str) -> dict[str, Any]:
    result = dict(payload)
    result["request_id"] = request_id
    return result


def create_app(
    settings: BackendSettings | None = None,
    *,
    engine: InferenceEngine | None = None,
    sample_catalog: SampleCatalog | None = None,
    artifacts_catalog: ResearchArtifactsCatalog | None = None,
) -> FastAPI:
    """Build an app with injectable services for offline contract tests."""
    runtime_settings = settings or BackendSettings.from_env()
    catalog = sample_catalog or SampleCatalog(runtime_settings)
    inference_engine = engine or InferenceEngine(runtime_settings, sample_catalog=catalog)
    artifacts = artifacts_catalog or ResearchArtifactsCatalog(runtime_settings)

    app = FastAPI(
        title="NeuroScope-AI Phase 15 Interactive Segmentation API",
        version="phase15.v1",
        description=(
            "Research and educational demonstration API for the fixed S06 segmentation model. "
            "It is not a clinical diagnostic tool. Predictive entropy is a deterministic "
            "ambiguity proxy, and corruption controls are synthetic stress tests."
        ),
    )
    app.state.settings = runtime_settings
    app.state.sample_catalog = catalog
    app.state.inference_engine = inference_engine
    app.state.artifacts_catalog = artifacts

    @app.exception_handler(Phase15Error)
    async def phase15_error_handler(_: Request, exception: Phase15Error) -> JSONResponse:
        return _error_payload(exception.code, str(exception), exception.details, status_code=exception.status_code)

    @app.exception_handler(RequestValidationError)
    async def request_validation_error_handler(_: Request, exception: RequestValidationError) -> JSONResponse:
        return _error_payload("request_validation_error", "request validation failed", {"fields": exception.errors()}, status_code=422)

    @app.exception_handler(Exception)
    async def unexpected_error_handler(_: Request, exception: Exception) -> JSONResponse:
        LOGGER.exception("Unhandled Phase 15 API error")
        return _error_payload("internal_error", "Phase 15 request failed", {"cause": exception.__class__.__name__}, status_code=500)

    @app.get("/health", response_model=HealthResponse, responses={503: {"model": ErrorResponse}})
    async def health() -> dict[str, Any]:
        info = inference_engine.model_info()
        catalog_available = catalog.available
        model_available = bool(info["checkpoint_available"] and info["final_model_config_available"] and info["manifest_available"])
        return {
            "status": "ok" if model_available and catalog_available else "degraded",
            "model_artifact_available": model_available,
            "sample_catalog_available": catalog_available,
            "model_loaded": bool(info["loaded"]),
            "limitations": inference_engine.limitations(),
        }

    @app.get("/api/model/info", response_model=ModelInfoResponse)
    async def model_info() -> dict[str, Any]:
        return inference_engine.model_info()

    @app.get("/api/corruptions", response_model=CorruptionsResponse)
    async def corruptions() -> dict[str, Any]:
        return {"protocol": corruption_module.protocol_json()}

    @app.get("/api/samples", response_model=SampleListResponse, responses={503: {"model": ErrorResponse}})
    async def samples(offset: int = 0, limit: int = 50, split: str = "Test") -> dict[str, Any]:
        if str(split).strip().casefold() not in {"all", "train", "validation", "test"}:
            raise InputValidationError("split must be one of all, Train, Validation, or Test")
        if offset < 0 or limit < 1 or limit > runtime_settings.max_sample_page_size:
            raise InputValidationError(
                "offset must be nonnegative and limit must be within the configured page bound",
                details={"max_limit": runtime_settings.max_sample_page_size},
            )
        rows, total = catalog.list(split=split, offset=offset, limit=limit)
        if not catalog.available:
            raise Phase15Error(
                "Approved segmentation samples are unavailable; no sample records were synthesized.",
                status_code=503,
                code="sample_catalog_unavailable",
                details={"catalog_error": catalog.error},
            )
        return {
            "samples": [row.public() for row in rows],
            "total": total,
            "offset": offset,
            "limit": limit,
            "split": split,
            "catalog_available": True,
            "catalog_error": None,
        }

    @app.get("/api/samples/{sample_id}/image", responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
    async def sample_image(sample_id: str) -> Response:
        """Return the approved sample after the locked 256x256 preprocessing."""
        record = catalog.get(sample_id)
        if record.image_path is None or record.image_path.is_symlink() or not record.image_path.is_file():
            raise CatalogUnavailableError("the selected approved sample image is unavailable", code="sample_image_unavailable")
        try:
            raw = record.image_path.read_bytes()
            processed = preprocess_uploaded_bytes(
                raw,
                record.image_path.name,
                max_bytes=runtime_settings.max_upload_bytes,
                max_image_pixels=runtime_settings.max_image_pixels,
            )
            buffer = io.BytesIO()
            Image.fromarray(np.rint(processed * 255.0).clip(0, 255).astype(np.uint8), mode="L").save(buffer, format="PNG")
        except Exception as exception:
            if isinstance(exception, Phase15Error):
                raise CatalogUnavailableError("the approved sample image could not be decoded", code="sample_image_unavailable") from exception
            raise CatalogUnavailableError("the approved sample image could not be read", code="sample_image_unavailable") from exception
        return Response(
            content=buffer.getvalue(),
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=300"},
        )

    @app.get("/api/samples/{sample_id}", response_model=SampleDetailResponse, responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
    async def sample_detail(sample_id: str) -> dict[str, Any]:
        record = catalog.get(sample_id)
        return {
            "sample": record.public(),
            "preprocessing": runtime_settings.as_public_preprocessing(),
            "source_policy": "Read-only approved manifest and processed pair; inference accepts Test samples only.",
        }

    @app.get("/api/research/artifacts", response_model=ResearchArtifactListResponse)
    async def research_artifacts() -> dict[str, Any]:
        return {"artifacts": artifacts.list(), "read_only": True}

    @app.get("/api/research/artifacts/{artifact_id}", response_model=ResearchArtifactSummary, responses={404: {"model": ErrorResponse}})
    async def research_artifact(artifact_id: str) -> dict[str, Any]:
        if "/" in artifact_id or "\\" in artifact_id or ".." in artifact_id:
            raise SampleNotFoundError("invalid artifact_id", code="artifact_not_found")
        return artifacts.get(artifact_id)

    @app.get("/api/research/artifacts/{artifact_id}/resource/{resource_path:path}", responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
    async def research_artifact_resource(artifact_id: str, resource_path: str) -> FileResponse:
        if "/" in artifact_id or "\\" in artifact_id or ".." in artifact_id:
            raise SampleNotFoundError("invalid artifact_id", code="artifact_not_found")
        path = artifacts.resource_path(artifact_id, resource_path)
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return FileResponse(path, media_type=media_type, filename=None)

    @app.post(
        "/api/inference",
        response_model=InferenceResponse,
        responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        openapi_extra=_INFERENCE_OPENAPI,
    )
    async def inference(request: Request) -> dict[str, Any]:
        submission = await _parse_submission(request, runtime_settings, robustness=False)
        if submission["sample_id"] is not None:
            payload = inference_engine.infer_sample(submission["sample_id"], include_assets=submission["include_assets"])
        else:
            payload = inference_engine.infer_upload(
                submission["image_bytes"],
                submission["filename"] or "upload.png",
                include_assets=submission["include_assets"],
            )
        return _with_request_id(payload, uuid.uuid4().hex)

    @app.post(
        "/api/robustness/simulate",
        response_model=InferenceResponse,
        responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        openapi_extra=_ROBUSTNESS_OPENAPI,
    )
    async def robustness_simulate(request: Request) -> dict[str, Any]:
        submission = await _parse_submission(request, runtime_settings, robustness=True)
        seed = submission["base_seed"] if submission["base_seed"] is not None else corruption_module.NOISE_SEED
        if submission["sample_id"] is not None:
            payload = inference_engine.robustness_sample(
                submission["sample_id"],
                submission["corruption"],
                submission["value"],
                base_seed=seed,
                include_assets=submission["include_assets"],
            )
        else:
            payload = inference_engine.robustness_upload(
                submission["image_bytes"],
                submission["filename"] or "upload.png",
                submission["corruption"],
                submission["value"],
                base_seed=seed,
                include_assets=submission["include_assets"],
            )
        return _with_request_id(payload, uuid.uuid4().hex)

    # A production build is served from the same origin so SageMaker proxy
    # prefixes do not require a hard-coded localhost URL in the browser.
    frontend_dist = runtime_settings.project_root / "frontend" / "dist"
    frontend_index = frontend_dist / "index.html"
    frontend_assets = frontend_dist / "assets"
    if frontend_index.is_file() and not frontend_index.is_symlink():
        if frontend_assets.is_dir() and not frontend_assets.is_symlink():
            app.mount("/assets", StaticFiles(directory=frontend_assets), name="frontend-assets")

        @app.get("/", include_in_schema=False)
        async def frontend_index_route() -> FileResponse:
            return FileResponse(frontend_index, media_type="text/html")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def frontend_spa_fallback(full_path: str) -> FileResponse:
            if full_path == "health" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            return FileResponse(frontend_index, media_type="text/html")

    return app


app = create_app()


__all__ = ["app", "create_app"]
