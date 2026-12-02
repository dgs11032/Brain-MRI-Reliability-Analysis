"""Reusable synthetic MRI image-quality corruptions for NeuroScope-AI.

The functions in this module operate on the Phase 12 grayscale preprocessing
contract: a two-dimensional float image with intensity values in [0, 1] and a
fixed 256x256 output geometry.  They are synthetic stress tests, not physical
MRI acquisition simulators.
"""

from __future__ import annotations

import hashlib
import io
import math
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage

COMMON_RESOLUTION = 256
NOISE_SEED = 20261125
SEVERITY_LEVELS = (1, 2, 3, 4, 5)
CORRUPTION_ORDER = (
    "gaussian_noise",
    "gaussian_blur",
    "brightness",
    "contrast",
    "resolution",
    "jpeg_compression",
)

# The values are deliberately explicit and immutable at runtime.  The same
# record is written to corruption_protocol.json and the web assets so a future
# UI can use the exact parameter ranges without copying implementation details.
CORRUPTION_PROTOCOL: Mapping[str, Mapping[str, Any]] = {
    "gaussian_noise": {
        "display_name": "Gaussian Noise",
        "parameter": "sigma",
        "unit": "intensity on [0,1]",
        "levels": (0.01, 0.03, 0.05, 0.08, 0.12),
        "slider": {"minimum": 0.0, "maximum": 0.12, "default": 0.0, "step": 0.01},
        "definition": "image + sigma * one deterministic standard-normal realization, then clip to [0,1]",
    },
    "gaussian_blur": {
        "display_name": "Gaussian Blur",
        "parameter": "sigma",
        "unit": "pixels",
        "levels": (0.5, 1.0, 1.5, 2.0, 3.0),
        "slider": {"minimum": 0.0, "maximum": 3.0, "default": 0.0, "step": 0.1},
        "definition": "scipy.ndimage.gaussian_filter with reflect boundary mode",
    },
    "brightness": {
        "display_name": "Brightness",
        "parameter": "factor",
        "unit": "multiplication factor",
        "levels": (0.9, 0.8, 0.7, 0.6, 0.5),
        "slider": {"minimum": 0.5, "maximum": 1.0, "default": 1.0, "step": 0.01},
        "definition": "image * factor, restricted here to decreasing brightness",
    },
    "contrast": {
        "display_name": "Contrast",
        "parameter": "factor",
        "unit": "relative to image mean",
        "levels": (0.9, 0.8, 0.7, 0.6, 0.5),
        "slider": {"minimum": 0.5, "maximum": 1.0, "default": 1.0, "step": 0.01},
        "definition": "image_mean + factor * (image - image_mean), restricted here to decreasing contrast",
    },
    "resolution": {
        "display_name": "Resolution",
        "parameter": "short_side",
        "unit": "pixels before restoration to 256x256",
        "levels": (224, 192, 128, 96, 64),
        "slider": {"minimum": 64, "maximum": 256, "default": 256, "step": 1},
        "definition": "bilinear downsampling to the requested square, then bilinear restoration to 256x256",
    },
    "jpeg_compression": {
        "display_name": "JPEG Compression",
        "parameter": "quality",
        "unit": "Pillow JPEG quality",
        "levels": (90, 70, 50, 30, 10),
        "slider": {"minimum": 10, "maximum": 100, "default": 100, "step": 1},
        "definition": "grayscale float image -> uint8 -> JPEG encode/decode -> float image",
    },
}

_ALIASES = {"jpeg": "jpeg_compression", "jpeg_quality": "jpeg_compression"}


class CorruptionValidationError(ValueError):
    """Raised when a synthetic corruption request violates the protocol."""


def canonical_corruption_name(value: Any) -> str:
    if not isinstance(value, str):
        raise CorruptionValidationError("corruption name must be text")
    name = value.strip().lower().replace("-", "_").replace(" ", "_")
    name = _ALIASES.get(name, name)
    if name not in CORRUPTION_PROTOCOL:
        raise CorruptionValidationError(f"unsupported corruption: {value}")
    return name


def validate_severity(severity: Any) -> int:
    if isinstance(severity, bool):
        raise CorruptionValidationError("severity must be an integer from 1 through 5")
    try:
        parsed = int(severity)
    except (TypeError, ValueError) as exception:
        raise CorruptionValidationError("severity must be an integer from 1 through 5") from exception
    if parsed != severity or parsed not in SEVERITY_LEVELS:
        raise CorruptionValidationError("severity must be an integer from 1 through 5")
    return parsed


def validate_image(image: Any, *, expected_shape: tuple[int, int] | None = None) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 2:
        raise CorruptionValidationError("image must be a two-dimensional grayscale array")
    if expected_shape is not None and tuple(array.shape) != tuple(expected_shape):
        raise CorruptionValidationError(f"image shape must be {expected_shape}, found {array.shape}")
    if not np.isfinite(array).all() or np.any(array < 0.0) or np.any(array > 1.0):
        raise CorruptionValidationError("image must contain finite intensities in [0,1]")
    return array.astype(np.float32, copy=False)


def stable_noise_seed(sample_id: str, *, base_seed: int = NOISE_SEED) -> int:
    """Derive a deterministic seed without Python's process-dependent hash()."""
    if not isinstance(sample_id, str) or not sample_id.strip() or "\x00" in sample_id:
        raise CorruptionValidationError("sample_id must be nonblank text for deterministic noise")
    if isinstance(base_seed, bool) or not isinstance(base_seed, (int, np.integer)):
        raise CorruptionValidationError("base_seed must be an integer")
    payload = f"neuroscope-phase14|{int(base_seed)}|gaussian_noise|{sample_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little", signed=False)


def standard_noise_realization(sample_id: str, shape: tuple[int, int], *, base_seed: int = NOISE_SEED) -> np.ndarray:
    if len(shape) != 2 or any(int(dimension) < 1 for dimension in shape):
        raise CorruptionValidationError("noise shape must contain two positive dimensions")
    generator = np.random.default_rng(stable_noise_seed(sample_id, base_seed=base_seed))
    return generator.standard_normal(tuple(int(dimension) for dimension in shape)).astype(np.float32)


def parameter_for_severity(corruption: Any, severity: Any) -> float | int:
    name = canonical_corruption_name(corruption)
    level = validate_severity(severity)
    return CORRUPTION_PROTOCOL[name]["levels"][level - 1]


def condition_id(corruption: Any, severity: Any) -> str:
    return f"{canonical_corruption_name(corruption)}_severity_{validate_severity(severity)}"


def _pil_from_float(array: np.ndarray) -> Image.Image:
    values = np.rint(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(values, mode="L")


def _float_from_pil(image: Image.Image) -> np.ndarray:
    return (np.asarray(image.convert("L"), dtype=np.uint8).astype(np.float32) / 255.0).astype(np.float32)


def _resize_square(array: np.ndarray, resolution: int) -> np.ndarray:
    if isinstance(resolution, bool) or int(resolution) != resolution or int(resolution) < 1:
        raise CorruptionValidationError("resolution must be a positive integer")
    resolution = int(resolution)
    original = _pil_from_float(array)
    downsampled = original.resize((resolution, resolution), resample=Image.Resampling.BILINEAR)
    restored = downsampled.resize((int(array.shape[1]), int(array.shape[0])), resample=Image.Resampling.BILINEAR)
    return _float_from_pil(restored)


def _jpeg_roundtrip(array: np.ndarray, quality: int) -> np.ndarray:
    if isinstance(quality, bool) or int(quality) != quality or not 1 <= int(quality) <= 100:
        raise CorruptionValidationError("JPEG quality must be an integer from 1 through 100")
    buffer = io.BytesIO()
    _pil_from_float(array).save(
        buffer,
        format="JPEG",
        quality=int(quality),
        optimize=False,
        progressive=False,
        subsampling=0,
    )
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        decoded.load()
        output = _float_from_pil(decoded)
    return output


def apply_corruption(
    image: Any,
    corruption: Any,
    severity: Any,
    *,
    sample_id: str | None = None,
    base_seed: int = NOISE_SEED,
) -> np.ndarray:
    """Apply one protocol condition and return a finite float32 [0,1] image.

    Gaussian-noise calls for the same sample use one standard-normal field and
    scale it for all five severities.  Other transforms are deterministic from
    their input and protocol value.  No ground-truth mask is accepted here, so
    the transform cannot alter it accidentally.
    """
    array = validate_image(image)
    name = canonical_corruption_name(corruption)
    level = validate_severity(severity)
    parameter = parameter_for_severity(name, level)
    if name == "gaussian_noise":
        if sample_id is None:
            raise CorruptionValidationError("sample_id is required for Gaussian Noise")
        noise = standard_noise_realization(sample_id, tuple(array.shape), base_seed=base_seed)
        output = array + float(parameter) * noise
    elif name == "gaussian_blur":
        output = ndimage.gaussian_filter(array, sigma=float(parameter), mode="reflect").astype(np.float32)
    elif name == "brightness":
        output = array * float(parameter)
    elif name == "contrast":
        mean_intensity = float(np.mean(array, dtype=np.float64))
        output = mean_intensity + float(parameter) * (array - mean_intensity)
    elif name == "resolution":
        output = _resize_square(array, int(parameter))
    elif name == "jpeg_compression":
        output = _jpeg_roundtrip(array, int(parameter))
    else:  # pragma: no cover - canonical_corruption_name makes this unreachable.
        raise CorruptionValidationError(f"unsupported corruption: {name}")
    output = np.asarray(output, dtype=np.float32)
    if output.shape != array.shape:
        raise CorruptionValidationError(f"corruption changed image shape from {array.shape} to {output.shape}")
    if not np.isfinite(output).all():
        raise CorruptionValidationError("corruption produced a non-finite image")
    return np.clip(output, 0.0, 1.0).astype(np.float32, copy=False)


def apply_corruption_series(
    image: Any,
    corruption: Any,
    *,
    sample_id: str | None = None,
    base_seed: int = NOISE_SEED,
) -> tuple[np.ndarray, ...]:
    name = canonical_corruption_name(corruption)
    return tuple(
        apply_corruption(image, name, severity, sample_id=sample_id, base_seed=base_seed)
        for severity in SEVERITY_LEVELS
    )


def protocol_json() -> dict[str, Any]:
    """Return JSON-safe protocol metadata for reports and future web clients."""
    corruptions: list[dict[str, Any]] = []
    for name in CORRUPTION_ORDER:
        definition = CORRUPTION_PROTOCOL[name]
        corruptions.append(
            {
                "corruption": name,
                "display_name": definition["display_name"],
                "parameter": definition["parameter"],
                "unit": definition["unit"],
                "levels": [float(value) if isinstance(value, float) else int(value) for value in definition["levels"]],
                "slider": dict(definition["slider"]),
                "definition": definition["definition"],
            }
        )
    return {
        "schema_version": "1.0",
        "common_input_resolution": [COMMON_RESOLUTION, COMMON_RESOLUTION],
        "input_domain": "grayscale float32 intensity in [0,1] after Phase 12 preprocessing",
        "ground_truth_mask_policy": "unchanged; no mask is accepted by apply_corruption",
        "simultaneous_corruptions": False,
        "synthetic_stress_test": True,
        "physical_mri_claim": "These transforms do not physically reproduce MRI acquisition artifacts.",
        "noise_seed_policy": {
            "base_seed": NOISE_SEED,
            "derivation": "SHA-256 of phase14 namespace, base seed, corruption name, and sample_id; Python hash() is not used",
            "severity_policy": "one standard-normal realization per sample is scaled for all severity levels",
        },
        "corruptions": corruptions,
    }


def validate_protocol() -> None:
    """Fail closed if the implementation table drifts from the locked protocol."""
    expected = {
        "gaussian_noise": (0.01, 0.03, 0.05, 0.08, 0.12),
        "gaussian_blur": (0.5, 1.0, 1.5, 2.0, 3.0),
        "brightness": (0.9, 0.8, 0.7, 0.6, 0.5),
        "contrast": (0.9, 0.8, 0.7, 0.6, 0.5),
        "resolution": (224, 192, 128, 96, 64),
        "jpeg_compression": (90, 70, 50, 30, 10),
    }
    if tuple(CORRUPTION_PROTOCOL) != CORRUPTION_ORDER:
        raise CorruptionValidationError("corruption order differs from the locked protocol")
    for name, values in expected.items():
        if tuple(CORRUPTION_PROTOCOL[name]["levels"]) != values:
            raise CorruptionValidationError(f"severity values for {name} differ from the locked protocol")
    for name in CORRUPTION_ORDER:
        if len(CORRUPTION_PROTOCOL[name]["levels"]) != len(SEVERITY_LEVELS):
            raise CorruptionValidationError(f"{name} must define exactly five severity levels")


validate_protocol()

__all__ = [
    "COMMON_RESOLUTION",
    "NOISE_SEED",
    "SEVERITY_LEVELS",
    "CORRUPTION_ORDER",
    "CORRUPTION_PROTOCOL",
    "CorruptionValidationError",
    "canonical_corruption_name",
    "validate_severity",
    "validate_image",
    "stable_noise_seed",
    "standard_noise_realization",
    "parameter_for_severity",
    "condition_id",
    "apply_corruption",
    "apply_corruption_series",
    "protocol_json",
    "validate_protocol",
]


def validate_determinism(sample_id: str = "phase14_determinism_check", shape: tuple[int, int] = (COMMON_RESOLUTION, COMMON_RESOLUTION)) -> None:
    """Run a small deterministic-contract check used by Phase 14 integrity."""
    image = np.full(shape, 0.5, dtype=np.float32)
    low = apply_corruption(image, "gaussian_noise", 1, sample_id=sample_id)
    high = apply_corruption(image, "gaussian_noise", 5, sample_id=sample_id)
    repeat = apply_corruption(image, "gaussian_noise", 5, sample_id=sample_id)
    if not np.array_equal(high, repeat):
        raise CorruptionValidationError("Gaussian Noise is not deterministic for a repeated sample_id")
    noise = standard_noise_realization(sample_id, shape)
    for severity in SEVERITY_LEVELS:
        sigma = float(parameter_for_severity("gaussian_noise", severity))
        actual = apply_corruption(
            image, "gaussian_noise", severity, sample_id=sample_id
        )
        expected = np.clip(
            image + sigma * noise, 0.0, 1.0
        ).astype(np.float32)

        if not np.allclose(actual, expected, atol=1e-7, rtol=0.0):
            raise CorruptionValidationError(
                "Gaussian Noise severity levels do not share one scaled realization"
            )
    for corruption in CORRUPTION_ORDER:
        first = apply_corruption(image, corruption, 3, sample_id=sample_id)
        second = apply_corruption(image, corruption, 3, sample_id=sample_id)
        if not np.array_equal(first, second):
            raise CorruptionValidationError(f"{corruption} is not deterministic")
        if first.shape != shape or not np.isfinite(first).all() or np.any(first < 0.0) or np.any(first > 1.0):
            raise CorruptionValidationError(f"{corruption} failed output shape/range validation")


__all__.append("validate_determinism")


def apply_corruption_value(
    image: Any,
    corruption: Any,
    value: float | int,
    *,
    sample_id: str | None = None,
    base_seed: int = NOISE_SEED,
) -> np.ndarray:
    """Apply a slider value directly instead of one of the five study levels.

    This is the web/inference-backend seam.  The accepted range, default, step,
    unit, and study levels are exposed by :func:`protocol_json`.
    """
    array = validate_image(image)
    name = canonical_corruption_name(corruption)
    slider = CORRUPTION_PROTOCOL[name]["slider"]
    if isinstance(value, bool):
        raise CorruptionValidationError("corruption slider value must be numeric")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exception:
        raise CorruptionValidationError("corruption slider value must be numeric") from exception
    if not math.isfinite(parsed) or parsed < float(slider["minimum"]) or parsed > float(slider["maximum"]):
        raise CorruptionValidationError(f"{name} slider value is outside [{slider['minimum']}, {slider['maximum']}]")
    if name in {"resolution", "jpeg_compression"} and int(parsed) != parsed:
        raise CorruptionValidationError(f"{name} slider value must be an integer")
    if name == "gaussian_noise":
        if sample_id is None:
            raise CorruptionValidationError("sample_id is required for Gaussian Noise")
        output = array + parsed * standard_noise_realization(sample_id, tuple(array.shape), base_seed=base_seed)
    elif name == "gaussian_blur":
        output = array.copy() if parsed == 0.0 else ndimage.gaussian_filter(array, sigma=parsed, mode="reflect").astype(np.float32)
    elif name == "brightness":
        output = array * parsed
    elif name == "contrast":
        mean_intensity = float(np.mean(array, dtype=np.float64))
        output = mean_intensity + parsed * (array - mean_intensity)
    elif name == "resolution":
        output = array.copy() if int(parsed) == int(array.shape[0]) == int(array.shape[1]) else _resize_square(array, int(parsed))
    elif name == "jpeg_compression":
        output = _jpeg_roundtrip(array, int(parsed))
    else:  # pragma: no cover
        raise CorruptionValidationError(f"unsupported corruption: {name}")
    output = np.asarray(output, dtype=np.float32)
    if output.shape != array.shape or not np.isfinite(output).all():
        raise CorruptionValidationError(f"{name} changed shape or produced a non-finite output")
    return np.clip(output, 0.0, 1.0).astype(np.float32, copy=False)


__all__.append("apply_corruption_value")
