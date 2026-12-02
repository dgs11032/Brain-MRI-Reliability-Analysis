"""Typed errors used at the Phase 15 HTTP boundary."""

from __future__ import annotations

from typing import Any, Mapping


class Phase15Error(RuntimeError):
    """An expected, user-facing Phase 15 failure."""

    status_code = 400
    code = "phase15_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = int(status_code)
        if code is not None:
            self.code = str(code)
        self.details = dict(details or {})


class InputValidationError(Phase15Error):
    status_code = 400
    code = "invalid_input"


class SampleNotFoundError(Phase15Error):
    status_code = 404
    code = "sample_not_found"


class CatalogUnavailableError(Phase15Error):
    status_code = 503
    code = "sample_catalog_unavailable"


class ArtifactUnavailableError(Phase15Error):
    status_code = 503
    code = "model_artifact_unavailable"


class InferenceEngineError(Phase15Error):
    status_code = 500
    code = "inference_failed"
