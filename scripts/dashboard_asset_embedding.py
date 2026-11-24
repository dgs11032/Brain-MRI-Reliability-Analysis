"""Read-only, bounded Data-URI embedding for local dashboard assets.

The helpers in this module only create data URIs from regular files beneath explicit
trusted roots. They never copy, move, modify, or delete the original MRI or figure
files. Thumbnail bytes are deliberately bounded per image and across one dashboard
so an HTML review page cannot grow without limit.
"""

from __future__ import annotations

import base64
import io
import os
import stat
import warnings
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping


DEFAULT_THUMBNAIL_MAX_WIDTH = 192
DEFAULT_THUMBNAIL_MAX_HEIGHT = 192
DEFAULT_THUMBNAIL_JPEG_QUALITY = 70
DEFAULT_MAX_THUMBNAIL_BYTES = 20_000
DEFAULT_MAX_FIGURE_BYTES = 8_000_000
DEFAULT_MAX_EMBEDDED_TOTAL_BYTES = 32_000_000
DEFAULT_MAX_IMAGE_PIXELS = 50_000_000
MIN_THUMBNAIL_DIMENSION = 48
MIN_THUMBNAIL_JPEG_QUALITY = 35

JsonDict = dict[str, Any]


class AssetEmbeddingError(ValueError):
    """Raised only for invalid embedding options or unsafe configured roots."""


@dataclass(frozen=True)
class EmbeddingOptions:
    """Size and quality limits for a self-contained review dashboard."""

    thumbnail_max_width: int = DEFAULT_THUMBNAIL_MAX_WIDTH
    thumbnail_max_height: int = DEFAULT_THUMBNAIL_MAX_HEIGHT
    thumbnail_jpeg_quality: int = DEFAULT_THUMBNAIL_JPEG_QUALITY
    max_thumbnail_bytes: int = DEFAULT_MAX_THUMBNAIL_BYTES
    max_figure_bytes: int = DEFAULT_MAX_FIGURE_BYTES
    max_total_bytes: int = DEFAULT_MAX_EMBEDDED_TOTAL_BYTES
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS

    def validate(self) -> None:
        """Reject limits that are unsafe, invalid, or unable to make useful thumbnails."""
        if self.thumbnail_max_width < MIN_THUMBNAIL_DIMENSION:
            raise AssetEmbeddingError(
                f"thumbnail_max_width must be at least {MIN_THUMBNAIL_DIMENSION}."
            )
        if self.thumbnail_max_height < MIN_THUMBNAIL_DIMENSION:
            raise AssetEmbeddingError(
                f"thumbnail_max_height must be at least {MIN_THUMBNAIL_DIMENSION}."
            )
        if not MIN_THUMBNAIL_JPEG_QUALITY <= self.thumbnail_jpeg_quality <= 95:
            raise AssetEmbeddingError(
                f"thumbnail_jpeg_quality must be {MIN_THUMBNAIL_JPEG_QUALITY}-95."
            )
        if self.max_thumbnail_bytes < 1_024:
            raise AssetEmbeddingError("max_thumbnail_bytes must be at least 1024 bytes.")
        if self.max_figure_bytes < 1_024:
            raise AssetEmbeddingError("max_figure_bytes must be at least 1024 bytes.")
        if self.max_total_bytes < self.max_thumbnail_bytes:
            raise AssetEmbeddingError(
                "max_total_bytes must be at least max_thumbnail_bytes."
            )
        if self.max_image_pixels < 1:
            raise AssetEmbeddingError("max_image_pixels must be positive.")


def is_within(root: Path, candidate: Path) -> bool:
    """Check containment after resolving every existing symlink component."""
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    return resolved_candidate == resolved_root or resolved_root in resolved_candidate.parents


def safe_relative_path(value: str, field: str) -> str:
    """Require a nonempty POSIX-relative path with no traversal components."""
    path = PurePosixPath((value or "").strip())
    if not path.parts or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise AssetEmbeddingError(f"{field} is not a safe relative path.")
    return path.as_posix()


def safe_regular_file(root: Path, relative_path: str) -> Path | None:
    """Resolve one regular non-symlink file below an already trusted root."""
    try:
        relative = PurePosixPath(safe_relative_path(relative_path, "asset path"))
    except AssetEmbeddingError:
        return None
    candidate = root.joinpath(*relative.parts)
    if not is_within(root, candidate):
        return None
    try:
        mode = os.lstat(candidate).st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(mode):
        return None
    return candidate


def figure_reference_path(reference: str) -> str:
    """Validate an HTML figure reference and return its path relative to figures root."""
    normalized = safe_relative_path(reference, "figure reference")
    parts = PurePosixPath(normalized).parts
    if len(parts) < 2 or parts[0] != "figures" or Path(parts[-1]).suffix.casefold() != ".png":
        raise AssetEmbeddingError(
            "Figure references must be PNG files below reports/figures/."
        )
    return PurePosixPath(*parts[1:]).as_posix()


def data_uri(mime_type: str, content: bytes) -> str:
    """Encode trusted binary content as a compact ASCII Data URI."""
    return f"data:{mime_type};base64," + base64.b64encode(content).decode("ascii")


def thumbnail_jpeg_bytes(path: Path, options: EmbeddingOptions) -> tuple[bytes, int, int] | None:
    """Read one trusted MRI image and return a bounded aspect-preserving JPEG thumbnail."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    Image.MAX_IMAGE_PIXELS = options.max_image_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as opened:
                if opened.width * opened.height > options.max_image_pixels:
                    return None
                opened.load()
                source = ImageOps.exif_transpose(opened)
                source.load()
                source = source.copy()
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Warning,
        Image.DecompressionBombError,
    ):
        return None

    max_width = options.thumbnail_max_width
    max_height = options.thumbnail_max_height
    resample_filter = getattr(Image, "Resampling", Image).LANCZOS
    quality = options.thumbnail_jpeg_quality
    while True:
        thumbnail = source.copy()
        thumbnail.thumbnail((max_width, max_height), resample_filter)
        if thumbnail.mode not in {"RGB", "L"}:
            thumbnail = thumbnail.convert("RGB")
        buffer = io.BytesIO()
        try:
            thumbnail.save(
                buffer,
                format="JPEG",
                quality=quality,
                optimize=True,
                progressive=False,
            )
        except OSError:
            return None
        content = buffer.getvalue()
        if len(content) <= options.max_thumbnail_bytes:
            return content, thumbnail.width, thumbnail.height
        if quality > MIN_THUMBNAIL_JPEG_QUALITY:
            quality = max(MIN_THUMBNAIL_JPEG_QUALITY, quality - 10)
            continue
        if (
            max_width <= MIN_THUMBNAIL_DIMENSION
            and max_height <= MIN_THUMBNAIL_DIMENSION
        ):
            return None
        max_width = max(MIN_THUMBNAIL_DIMENSION, int(max_width * 0.75))
        max_height = max(MIN_THUMBNAIL_DIMENSION, int(max_height * 0.75))
        quality = options.thumbnail_jpeg_quality


def unavailable_asset(reason: str) -> JsonDict:
    """Return the compact status shape consumed by HTML gallery placeholders."""
    return {"status": "unavailable", "reason": reason}


def verified_png_figure_bytes(path: Path, options: EmbeddingOptions) -> tuple[bytes | None, str]:
    """Read a PNG figure only after bounding decoded pixels and validating its format.

    Figure byte limits alone are insufficient because a highly compressed PNG can expand
    to an excessive browser bitmap. The function returns a compact reason rather than
    raising so an individual unsafe figure becomes an explicit dashboard placeholder.
    """
    from PIL import Image, UnidentifiedImageError

    Image.MAX_IMAGE_PIXELS = options.max_image_pixels
    try:
        if path.stat().st_size > options.max_figure_bytes:
            return None, "figure_byte_limit_exceeded"
        content = path.read_bytes()
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as figure:
                if figure.format != "PNG" or figure.width * figure.height > options.max_image_pixels:
                    return None, "invalid_or_oversized_png_figure"
                figure.verify()
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Warning,
        Image.DecompressionBombError,
    ):
        return None, "invalid_or_oversized_png_figure"
    return content, ""


def prepare_embedded_assets(
    *,
    data_root: Path,
    figures_root: Path,
    image_paths: Iterable[str],
    figure_references: Iterable[str],
    options: EmbeddingOptions,
) -> JsonDict:
    """Build one bounded, deduplicated Data-URI map from trusted local files only.

    The returned map is intended for an HTML JSON payload. Repeated image paths are
    encoded once and referenced by path at client render time, preventing pair or
    component membership repetition from duplicating Base64 content.
    """
    options.validate()
    data_root_available = data_root.is_dir()
    figures_root_available = figures_root.is_dir()

    image_references = sorted({safe_relative_path(path, "image path") for path in image_paths})
    figure_references = sorted(
        {safe_relative_path(reference, "figure reference") for reference in figure_references}
    )
    total_binary_bytes = 0
    image_assets: dict[str, JsonDict] = {}
    figure_assets: dict[str, JsonDict] = {}
    metrics: JsonDict = {
        "thumbnail_requested_count": len(image_references),
        "thumbnail_embedded_count": 0,
        "thumbnail_unavailable_count": 0,
        "figure_requested_count": len(figure_references),
        "figure_embedded_count": 0,
        "figure_unavailable_count": 0,
        "thumbnail_binary_bytes": 0,
        "figure_binary_bytes": 0,
        "total_binary_bytes": 0,
        "max_total_bytes": options.max_total_bytes,
        "thumbnail_limits": {
            "max_width": options.thumbnail_max_width,
            "max_height": options.thumbnail_max_height,
            "jpeg_quality": options.thumbnail_jpeg_quality,
            "max_bytes_per_thumbnail": options.max_thumbnail_bytes,
        },
    }

    for reference in figure_references:
        try:
            relative_to_figures = figure_reference_path(reference)
        except AssetEmbeddingError:
            figure_assets[reference] = unavailable_asset("unsafe_figure_reference")
            metrics["figure_unavailable_count"] += 1
            continue
        if not figures_root_available:
            figure_assets[reference] = unavailable_asset("missing_figures_root")
            metrics["figure_unavailable_count"] += 1
            continue
        path = safe_regular_file(figures_root, relative_to_figures)
        if path is None:
            figure_assets[reference] = unavailable_asset("missing_or_unsafe_figure")
            metrics["figure_unavailable_count"] += 1
            continue
        content, reason = verified_png_figure_bytes(path, options)
        if content is None:
            figure_assets[reference] = unavailable_asset(reason)
            metrics["figure_unavailable_count"] += 1
            continue
        if (
            len(content) > options.max_figure_bytes
            or total_binary_bytes + len(content) > options.max_total_bytes
        ):
            figure_assets[reference] = unavailable_asset("embedding_budget_exceeded")
            metrics["figure_unavailable_count"] += 1
            continue
        figure_assets[reference] = {
            "status": "embedded",
            "data_uri": data_uri("image/png", content),
            "byte_count": len(content),
        }
        total_binary_bytes += len(content)
        metrics["figure_embedded_count"] += 1
        metrics["figure_binary_bytes"] += len(content)

    for image_path in image_references:
        if not data_root_available:
            image_assets[image_path] = unavailable_asset("missing_data_root")
            metrics["thumbnail_unavailable_count"] += 1
            continue
        path = safe_regular_file(data_root, image_path)
        if path is None:
            image_assets[image_path] = unavailable_asset("missing_or_unsafe_source_image")
            metrics["thumbnail_unavailable_count"] += 1
            continue
        if total_binary_bytes >= options.max_total_bytes:
            image_assets[image_path] = unavailable_asset("embedding_budget_exceeded")
            metrics["thumbnail_unavailable_count"] += 1
            continue
        thumbnail = thumbnail_jpeg_bytes(path, options)
        if thumbnail is None:
            image_assets[image_path] = unavailable_asset("thumbnail_unavailable_or_exceeds_limit")
            metrics["thumbnail_unavailable_count"] += 1
            continue
        content, width, height = thumbnail
        if total_binary_bytes + len(content) > options.max_total_bytes:
            image_assets[image_path] = unavailable_asset("embedding_budget_exceeded")
            metrics["thumbnail_unavailable_count"] += 1
            continue
        image_assets[image_path] = {
            "status": "embedded",
            "data_uri": data_uri("image/jpeg", content),
            "byte_count": len(content),
            "width": width,
            "height": height,
        }
        total_binary_bytes += len(content)
        metrics["thumbnail_embedded_count"] += 1
        metrics["thumbnail_binary_bytes"] += len(content)

    metrics["total_binary_bytes"] = total_binary_bytes
    metrics["total_base64_characters"] = sum(
        len(asset.get("data_uri", ""))
        for asset in [*figure_assets.values(), *image_assets.values()]
    )
    return {"figures": figure_assets, "images": image_assets, "metrics": metrics}
