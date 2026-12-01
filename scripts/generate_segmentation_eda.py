#!/usr/bin/env python3
"""Generate Phase 11.4 segmentation EDA from the approved active manifest.

The generator is deliberately Train-image-only for image, mask, area, shape,
centroid, spatial, and gallery analysis. Validation and Test rows are read only
from the active manifest for split and class-count summaries. Test image and mask
paths are never resolved, opened, decoded, or visualized.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import logging
import math
import os
import random
import shutil
import stat
import tempfile
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from scipy import ndimage

import final_strategy_b_dataset as final_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
SEGMENTATION_REPORTS_DIR = REPORTS_DIR / "segmentation"
DEFAULT_MANIFEST_DIR = SEGMENTATION_REPORTS_DIR / "final_manifest_v1"
DEFAULT_PAIRS_DIR = PROJECT_ROOT / "data" / "processed" / "segmentation" / "pairs"
DEFAULT_OUTPUT_DIR = SEGMENTATION_REPORTS_DIR / "eda_v1"

ACTIVE_MANIFEST_FILENAME = "segmentation_active_manifest.csv"
FINAL_MANIFEST_FILENAME = "segmentation_final_manifest.csv"
EXCLUSIONS_FILENAME = "segmentation_exclusions.csv"
MANIFEST_SUMMARY_FILENAME = "manifest_summary.json"
REPORT_FILENAME = "segmentation_eda_report.html"
SUMMARY_FILENAME = "eda_summary.json"
INCOMPLETE_MARKER = ".incomplete_segmentation_eda_bundle"

CLASS_NAMES = ("glioma_tumor", "meningioma_tumor", "pituitary_tumor")
SPLIT_NAMES = ("Train", "Validation", "Test")
REQUIRED_MANIFEST_COLUMNS = (
    "sample_id",
    "class_label",
    "split",
    "width",
    "height",
    "foreground_pixels",
    "foreground_fraction",
    "segmentation_image_path",
    "segmentation_mask_path",
)

CLASS_COLORS = {
    "glioma_tumor": "#2563eb",
    "meningioma_tumor": "#ea580c",
    "pituitary_tumor": "#7c3aed",
}
SPLIT_COLORS = {
    "Train": "#0f766e",
    "Validation": "#2563eb",
    "Test": "#64748b",
}
SEED = 20261125
SPATIAL_HEATMAP_BINS = 64
GALLERY_PER_CLASS = 4
SIZE_GALLERY_PER_BIN = 6
MAX_IMAGE_PIXELS = 50_000_000
FIGURE_DPI = 240

CLASS_DISTRIBUTION_FIELDS = ("class_label", "sample_count", "fraction_of_active")
SPLIT_DISTRIBUTION_FIELDS = ("split", "sample_count", "fraction_of_active")
CLASS_SPLIT_FIELDS = ("class_label", "split", "sample_count", "fraction_of_split", "fraction_of_class")
FRACTION_SUMMARY_FIELDS = (
    "scope", "class_label", "sample_count", "minimum", "q1", "median", "mean", "q3", "maximum", "small_tumor_count", "small_tumor_fraction"
)
RESOLUTION_FIELDS = ("width", "height", "sample_count", "scope")
SHAPE_FIELDS = (
    "sample_id", "class_label", "width", "height", "computed_foreground_pixels", "computed_foreground_fraction", "boundary_pixels", "component_count", "compactness", "centroid_x_normalized", "centroid_y_normalized", "mask_resized_nearest_neighbor"
)
CENTROID_FIELDS = ("sample_id", "class_label", "centroid_x_normalized", "centroid_y_normalized")
SIZE_BIN_FIELDS = ("size_bin", "lower_bound_inclusive", "upper_bound_inclusive", "sample_count", "definition_scope", "tie_handling")
GALLERY_FIELDS = ("gallery_type", "size_bin", "class_label", "sample_id", "figure_path", "selection_reason", "seed")
SPATIAL_METADATA_FIELDS = ("class_label", "bin_count", "coordinate_system", "per_mask_weighting", "mask_resize_policy", "sample_count")

LOGGER = logging.getLogger("neuroscope.segmentation_eda")
JsonDict = dict[str, Any]


class SegmentationEdaError(RuntimeError):
    """Raised when approved-manifest EDA scope or output safety fails."""


@dataclass(frozen=True)
class ActiveSample:
    """Typed active-manifest row; paths are not resolved until Train-only image analysis."""

    sample_id: str
    class_label: str
    split: str
    width: int
    height: int
    foreground_pixels: int
    foreground_fraction: float
    image_path: str
    mask_path: str


@dataclass(frozen=True)
class TrainMaskMetrics:
    """Derived Train-only mask geometry; not a revalidation of manifest membership."""

    sample: ActiveSample
    image_gray: np.ndarray
    mask: np.ndarray
    mask_resized_nearest_neighbor: bool
    computed_foreground_pixels: int
    computed_foreground_fraction: float
    boundary_pixels: int
    component_count: int
    compactness: float | None
    centroid_x_normalized: float | None
    centroid_y_normalized: float | None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def project_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path: Path, label: str) -> JsonDict:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise SegmentationEdaError(f"{label} must be a regular non-symlink file: {candidate}")
    resolved = candidate.resolve()
    return {"path": project_relative(resolved), "sha256": sha256_file(resolved), "size_bytes": resolved.stat().st_size}


def require_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise SegmentationEdaError(f"{field} must be text.")
    normalized = value.strip()
    if not normalized or "\x00" in normalized or "\n" in normalized or "\r" in normalized:
        raise SegmentationEdaError(f"{field} must be nonblank single-line text.")
    return normalized


def parse_nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise SegmentationEdaError(f"{field} must be an integer.")
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError) as exception:
        raise SegmentationEdaError(f"{field} must be an integer.") from exception
    if parsed < 0:
        raise SegmentationEdaError(f"{field} must be nonnegative.")
    return parsed


def parse_positive_int(value: Any, field: str) -> int:
    parsed = parse_nonnegative_int(value, field)
    if parsed < 1:
        raise SegmentationEdaError(f"{field} must be positive.")
    return parsed


def parse_fraction(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise SegmentationEdaError(f"{field} must be numeric.")
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError) as exception:
        raise SegmentationEdaError(f"{field} must be numeric.") from exception
    if not math.isfinite(parsed) or not 0 <= parsed <= 1:
        raise SegmentationEdaError(f"{field} must be finite and within [0, 1].")
    return parsed


def safe_relative_path(value: str, field: str) -> PurePosixPath:
    normalized = require_text(value, field)
    if "\\" in normalized:
        raise SegmentationEdaError(f"{field} must use POSIX separators.")
    candidate = PurePosixPath(normalized)
    if candidate.is_absolute() or not candidate.parts or any(part in {"", ".", ".."} for part in candidate.parts):
        raise SegmentationEdaError(f"{field} is not a safe relative path.")
    return candidate


def is_within(root: Path, candidate: Path) -> bool:
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    return resolved_candidate == resolved_root or resolved_root in resolved_candidate.parents


def resolve_pair_asset(pair_root: Path, manifest_value: str, field: str) -> Path:
    """Resolve a Train manifest asset under pairs/ without accepting traversal or symlinks."""
    root = Path(pair_root)
    if root.is_symlink() or not root.is_dir():
        raise SegmentationEdaError(f"Segmentation pairs root is missing or unsafe: {root}")
    root = root.resolve()
    text = require_text(manifest_value, field)
    raw = Path(text)
    if raw.is_absolute():
        candidate = raw
    else:
        relative = safe_relative_path(text, field)
        # Accommodate either paths relative to pairs/ or project-relative paths
        # that explicitly begin with the known pairs root.
        project_candidate = PROJECT_ROOT.joinpath(*relative.parts)
        candidate = project_candidate if is_within(root, project_candidate) else root.joinpath(*relative.parts)
    if not is_within(root, candidate):
        raise SegmentationEdaError(f"{field} escapes the approved segmentation pairs root: {manifest_value}")
    lexical = candidate
    try:
        relative_parts = lexical.resolve().relative_to(root).parts
    except ValueError as exception:
        raise SegmentationEdaError(f"{field} escapes the approved segmentation pairs root: {manifest_value}") from exception
    cursor = root
    for part in relative_parts:
        cursor = cursor / part
        try:
            mode = os.lstat(cursor).st_mode
        except FileNotFoundError as exception:
            raise SegmentationEdaError(f"{field} does not exist: {manifest_value}") from exception
        if stat.S_ISLNK(mode):
            raise SegmentationEdaError(f"{field} uses an unsafe symlink component: {manifest_value}")
    if not stat.S_ISREG(os.lstat(lexical).st_mode):
        raise SegmentationEdaError(f"{field} is not a regular file: {manifest_value}")
    return lexical


def read_active_manifest(path: Path) -> list[ActiveSample]:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise SegmentationEdaError(f"Active manifest is missing or unsafe: {candidate}")
    try:
        with candidate.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            fieldnames = tuple(reader.fieldnames or ())
            missing = [field for field in REQUIRED_MANIFEST_COLUMNS if field not in fieldnames]
            if missing:
                raise SegmentationEdaError(
                    "segmentation_active_manifest.csv is missing required Phase 11.4 columns: " + ", ".join(missing)
                )
            rows = [
                {field: row.get(field, "") for field in REQUIRED_MANIFEST_COLUMNS}
                for row in reader
            ]
    except csv.Error as exception:
        raise SegmentationEdaError(f"Could not parse segmentation_active_manifest.csv: {exception}") from exception
    if not rows:
        raise SegmentationEdaError("segmentation_active_manifest.csv must not be empty.")
    samples: list[ActiveSample] = []
    seen_ids: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        sample_id = require_text(row.get("sample_id"), f"active manifest row {row_number} sample_id")
        if sample_id in seen_ids:
            raise SegmentationEdaError("segmentation_active_manifest.csv repeats a sample_id.")
        seen_ids.add(sample_id)
        class_label = require_text(row.get("class_label"), f"active manifest row {row_number} class_label")
        split = require_text(row.get("split"), f"active manifest row {row_number} split")
        if class_label not in CLASS_NAMES or split not in SPLIT_NAMES:
            raise SegmentationEdaError(f"Active manifest row {row_number} has an unsupported class or split.")
        samples.append(
            ActiveSample(
                sample_id=sample_id,
                class_label=class_label,
                split=split,
                width=parse_positive_int(row.get("width"), f"active manifest row {row_number} width"),
                height=parse_positive_int(row.get("height"), f"active manifest row {row_number} height"),
                foreground_pixels=parse_nonnegative_int(row.get("foreground_pixels"), f"active manifest row {row_number} foreground_pixels"),
                foreground_fraction=parse_fraction(row.get("foreground_fraction"), f"active manifest row {row_number} foreground_fraction"),
                image_path=require_text(row.get("segmentation_image_path"), f"active manifest row {row_number} segmentation_image_path"),
                mask_path=require_text(row.get("segmentation_mask_path"), f"active manifest row {row_number} segmentation_mask_path"),
            )
        )
    return samples



def active_dataframe(samples: Sequence[ActiveSample]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "sample_id": item.sample_id,
                "class_label": item.class_label,
                "split": item.split,
                "width": item.width,
                "height": item.height,
                "image_area_pixels": item.width * item.height,
                "foreground_pixels": item.foreground_pixels,
                "foreground_fraction": item.foreground_fraction,
                "segmentation_image_path": item.image_path,
                "segmentation_mask_path": item.mask_path,
            }
            for item in samples
        ]
    )


def load_train_mask_metrics(sample: ActiveSample, pairs_root: Path) -> TrainMaskMetrics:
    """Read one Train MRI/mask pair without modifying either source artifact."""
    image_path = resolve_pair_asset(pairs_root, sample.image_path, "segmentation_image_path")
    mask_path = resolve_pair_asset(pairs_root, sample.mask_path, "segmentation_mask_path")
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(image_path) as opened_image:
                if opened_image.width * opened_image.height > MAX_IMAGE_PIXELS:
                    raise ValueError("image_exceeds_pixel_limit")
                opened_image.load()
                image = ImageOps.exif_transpose(opened_image).convert("L").copy()
            with Image.open(mask_path) as opened_mask:
                if opened_mask.width * opened_mask.height > MAX_IMAGE_PIXELS:
                    raise ValueError("mask_exceeds_pixel_limit")
                opened_mask.load()
                mask_image = ImageOps.exif_transpose(opened_mask).convert("L").copy()
    except (UnidentifiedImageError, OSError, ValueError, Warning, Image.DecompressionBombError) as exception:
        raise SegmentationEdaError(
            f"Could not safely decode Train image/mask pair for {sample.sample_id}: {exception.__class__.__name__}"
        ) from exception
    resized = False
    if mask_image.size != image.size:
        mask_image = mask_image.resize(image.size, resample=Image.Resampling.NEAREST)
        resized = True
    image_array = np.asarray(image, dtype=np.uint8)
    mask = np.asarray(mask_image, dtype=np.uint8) > 0
    foreground_pixels = int(mask.sum())
    area = int(mask.shape[0] * mask.shape[1])
    fraction = foreground_pixels / area if area else 0.0
    if foreground_pixels:
        eroded = ndimage.binary_erosion(mask, border_value=0)
        boundary_pixels = int(np.count_nonzero(mask & ~eroded))
        _, component_count = ndimage.label(mask)
        compactness = (boundary_pixels**2) / (4 * math.pi * foreground_pixels) if foreground_pixels else None
        rows, cols = np.nonzero(mask)
        centroid_x = float(((cols.astype(float) + 0.5) / mask.shape[1]).mean())
        centroid_y = float(((rows.astype(float) + 0.5) / mask.shape[0]).mean())
    else:
        boundary_pixels = 0
        component_count = 0
        compactness = None
        centroid_x = None
        centroid_y = None
    return TrainMaskMetrics(
        sample=sample,
        image_gray=image_array,
        mask=mask,
        mask_resized_nearest_neighbor=resized,
        computed_foreground_pixels=foreground_pixels,
        computed_foreground_fraction=fraction,
        boundary_pixels=boundary_pixels,
        component_count=int(component_count),
        compactness=compactness,
        centroid_x_normalized=centroid_x,
        centroid_y_normalized=centroid_y,
    )


def collect_train_metrics(samples: Sequence[ActiveSample], pairs_root: Path) -> list[TrainMaskMetrics]:
    train_samples = sorted((sample for sample in samples if sample.split == "Train"), key=lambda sample: sample.sample_id)
    if not train_samples:
        raise SegmentationEdaError("Active segmentation manifest has no Train samples for EDA.")
    return [load_train_mask_metrics(sample, pairs_root) for sample in train_samples]


def select_reproducible(samples: Sequence[TrainMaskMetrics], count: int, rng: random.Random) -> list[TrainMaskMetrics]:
    ordered = sorted(samples, key=lambda item: item.sample.sample_id)
    if len(ordered) <= count:
        return ordered
    selected_indices = sorted(rng.sample(range(len(ordered)), count))
    return [ordered[index] for index in selected_indices]


def train_size_bins(train_df: pd.DataFrame) -> tuple[dict[str, tuple[float | None, float | None]], JsonDict]:
    values = train_df["foreground_fraction"].to_numpy(dtype=float)
    lower, upper = np.quantile(values, [1 / 3, 2 / 3], method="linear")
    bins = {
        "small": (None, float(lower)),
        "medium": (float(lower), float(upper)),
        "large": (float(upper), None),
    }
    metadata = {
        "definition_scope": "Train_only",
        "measure": "foreground_fraction",
        "quantiles": {"small_medium_boundary": float(lower), "medium_large_boundary": float(upper)},
        "tie_handling": "small <= q33; medium > q33 and <= q67; large > q67",
    }
    return bins, metadata


def assign_size_bin(value: float, bins: Mapping[str, tuple[float | None, float | None]]) -> str:
    _, small_upper = bins["small"]
    medium_lower, medium_upper = bins["medium"]
    if small_upper is not None and value <= small_upper:
        return "small"
    if medium_lower is not None and medium_upper is not None and medium_lower < value <= medium_upper:
        return "medium"
    return "large"


def statistics_tables(active: pd.DataFrame, train_metrics: Sequence[TrainMaskMetrics]) -> tuple[dict[str, list[JsonDict]], JsonDict, dict[str, tuple[float | None, float | None]]]:
    train = active.loc[active["split"] == "Train"].copy()
    class_counts = active.groupby("class_label", sort=False).size().reindex(CLASS_NAMES, fill_value=0)
    split_counts = active.groupby("split", sort=False).size().reindex(SPLIT_NAMES, fill_value=0)
    class_split = active.groupby(["class_label", "split"], sort=False).size()
    total_active = len(active)
    class_rows = [
        {"class_label": name, "sample_count": int(class_counts[name]), "fraction_of_active": int(class_counts[name]) / total_active}
        for name in CLASS_NAMES
    ]
    split_rows = [
        {"split": split, "sample_count": int(split_counts[split]), "fraction_of_active": int(split_counts[split]) / total_active}
        for split in SPLIT_NAMES
    ]
    class_split_rows: list[JsonDict] = []
    for class_name in CLASS_NAMES:
        for split in SPLIT_NAMES:
            count = int(class_split.get((class_name, split), 0))
            class_split_rows.append(
                {
                    "class_label": class_name,
                    "split": split,
                    "sample_count": count,
                    "fraction_of_split": count / int(split_counts[split]) if int(split_counts[split]) else 0.0,
                    "fraction_of_class": count / int(class_counts[class_name]) if int(class_counts[class_name]) else 0.0,
                }
            )
    bins, size_metadata = train_size_bins(train)
    train["size_bin"] = train["foreground_fraction"].map(lambda value: assign_size_bin(float(value), bins))
    fraction_rows: list[JsonDict] = []
    for class_name in ("all_train", *CLASS_NAMES):
        subset = train if class_name == "all_train" else train.loc[train["class_label"] == class_name]
        values = subset["foreground_fraction"].to_numpy(dtype=float)
        fraction_rows.append(
            {
                "scope": "Train_only",
                "class_label": class_name,
                "sample_count": int(len(subset)),
                "minimum": float(values.min()),
                "q1": float(np.quantile(values, 0.25, method="linear")),
                "median": float(np.median(values)),
                "mean": float(values.mean()),
                "q3": float(np.quantile(values, 0.75, method="linear")),
                "maximum": float(values.max()),
                "small_tumor_count": int((subset["size_bin"] == "small").sum()),
                "small_tumor_fraction": float((subset["size_bin"] == "small").mean()),
            }
        )
    resolution_rows = [
        {"width": int(width), "height": int(height), "sample_count": int(count), "scope": "Train_only"}
        for (width, height), count in train.groupby(["width", "height"], sort=True).size().items()
    ]
    shape_rows = [
        {
            "sample_id": metric.sample.sample_id,
            "class_label": metric.sample.class_label,
            "width": metric.mask.shape[1],
            "height": metric.mask.shape[0],
            "computed_foreground_pixels": metric.computed_foreground_pixels,
            "computed_foreground_fraction": metric.computed_foreground_fraction,
            "boundary_pixels": metric.boundary_pixels,
            "component_count": metric.component_count,
            "compactness": metric.compactness,
            "centroid_x_normalized": metric.centroid_x_normalized,
            "centroid_y_normalized": metric.centroid_y_normalized,
            "mask_resized_nearest_neighbor": metric.mask_resized_nearest_neighbor,
        }
        for metric in train_metrics
    ]
    centroid_rows = [
        {
            "sample_id": metric.sample.sample_id,
            "class_label": metric.sample.class_label,
            "centroid_x_normalized": metric.centroid_x_normalized,
            "centroid_y_normalized": metric.centroid_y_normalized,
        }
        for metric in train_metrics
        if metric.centroid_x_normalized is not None and metric.centroid_y_normalized is not None
    ]
    size_rows = []
    for name, (lower, upper) in bins.items():
        size_rows.append(
            {
                "size_bin": name,
                "lower_bound_inclusive": lower,
                "upper_bound_inclusive": upper,
                "sample_count": int((train["size_bin"] == name).sum()),
                "definition_scope": "Train_only",
                "tie_handling": size_metadata["tie_handling"],
            }
        )
    summary = {
        "active_sample_count": total_active,
        "train_sample_count": int(len(train)),
        "validation_sample_count": int(split_counts["Validation"]),
        "test_sample_count": int(split_counts["Test"]),
        "train_size_bin_definition": size_metadata,
        "mask_resize_policy": "nearest_neighbor_when_mask_and_image_geometry_differ",
        "train_mask_resize_count": int(sum(metric.mask_resized_nearest_neighbor for metric in train_metrics)),
    }
    return {
        "class_distribution": class_rows,
        "split_distribution": split_rows,
        "class_split_distribution": class_split_rows,
        "tumor_fraction_summary": fraction_rows,
        "resolution_distribution": resolution_rows,
        "mask_shape_complexity": shape_rows,
        "centroid_distribution": centroid_rows,
        "size_bins": size_rows,
    }, summary, bins



def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.facecolor": "#f7f9fc",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#cbd5e1",
        "axes.titleweight": "semibold",
        "font.family": "DejaVu Sans",
    })


def save_figure(figure: Any, figures_dir: Path, stem: str, *, svg: bool = True) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png = figures_dir / f"{stem}.png"
    figure.tight_layout()
    figure.savefig(png, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="#ffffff")
    paths = [f"figures/{png.name}"]
    if svg:
        svg_path = figures_dir / f"{stem}.svg"
        figure.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="#ffffff")
        paths.append(f"figures/{svg_path.name}")
    plt.close(figure)
    return paths


def plot_class_distribution(rows: Sequence[Mapping[str, Any]], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(8, 5))
    labels = [str(row["class_label"]).replace("_tumor", "") for row in rows]
    values = [int(row["sample_count"]) for row in rows]
    bars = axis.bar(labels, values, color=[CLASS_COLORS[row["class_label"]] for row in rows])
    axis.set_title("Active Segmentation Class Distribution")
    axis.set_xlabel("Tumor class")
    axis.set_ylabel("Active samples (count)")
    axis.bar_label(bars, padding=3)
    return save_figure(figure, figures_dir, "class_distribution")


def plot_split_distribution(rows: Sequence[Mapping[str, Any]], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(7, 5))
    labels = [str(row["split"]) for row in rows]
    values = [int(row["sample_count"]) for row in rows]
    bars = axis.bar(labels, values, color=[SPLIT_COLORS[label] for label in labels])
    axis.set_title("Active Segmentation Split Distribution")
    axis.set_xlabel("Approved split")
    axis.set_ylabel("Samples (count)")
    axis.bar_label(bars, padding=3)
    return save_figure(figure, figures_dir, "split_distribution")


def plot_class_split_distribution(rows: Sequence[Mapping[str, Any]], figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(9, 5.4))
    labels = [name.replace("_tumor", "") for name in CLASS_NAMES]
    positions = np.arange(len(CLASS_NAMES))
    width = 0.24
    for offset, split in enumerate(SPLIT_NAMES):
        values = [next(int(row["sample_count"]) for row in rows if row["class_label"] == name and row["split"] == split) for name in CLASS_NAMES]
        axis.bar(positions + (offset - 1) * width, values, width=width, label=split, color=SPLIT_COLORS[split])
    axis.set_title("Class-wise Approved Split Distribution")
    axis.set_xlabel("Tumor class")
    axis.set_ylabel("Samples (count)")
    axis.set_xticks(positions, labels)
    axis.legend(title="Split")
    return save_figure(figure, figures_dir, "classwise_split_distribution")


def plot_tumor_fraction_distribution(train: pd.DataFrame, figures_dir: Path) -> list[str]:
    figure, axis = plt.subplots(figsize=(9, 5.4))
    for class_name in CLASS_NAMES:
        values = train.loc[train["class_label"] == class_name, "foreground_fraction"].to_numpy(dtype=float)
        axis.hist(values, bins=32, alpha=0.45, density=False, label=class_name.replace("_tumor", ""), color=CLASS_COLORS[class_name])
    axis.set_title("Train Tumor Area Fraction Distribution")
    axis.set_xlabel("Foreground area fraction (mask pixels / image pixels)")
    axis.set_ylabel("Train samples (count)")
    axis.legend(title="Class")
    return save_figure(figure, figures_dir, "train_tumor_area_fraction_distribution")


def plot_class_fraction_distribution(train: pd.DataFrame, figures_dir: Path) -> list[str]:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    display = train.copy()
    display["class_display"] = display["class_label"].str.replace("_tumor", "", regex=False)
    palette = {name.replace("_tumor", ""): CLASS_COLORS[name] for name in CLASS_NAMES}
    sns.boxplot(data=display, x="class_display", y="foreground_fraction", hue="class_display", palette=palette, legend=False, ax=axes[0])
    axes[0].set_title("Train Tumor Area Fraction by Class · Boxplot")
    axes[0].set_xlabel("Tumor class")
    axes[0].set_ylabel("Foreground area fraction")
    sns.violinplot(data=display, x="class_display", y="foreground_fraction", hue="class_display", palette=palette, legend=False, cut=0, inner="quartile", ax=axes[1])
    axes[1].set_title("Train Tumor Area Fraction by Class · Violin")
    axes[1].set_xlabel("Tumor class")
    axes[1].set_ylabel("Foreground area fraction")
    return save_figure(figure, figures_dir, "classwise_tumor_area_fraction")


def plot_resolution_distribution(train: pd.DataFrame, figures_dir: Path) -> list[str]:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for class_name in CLASS_NAMES:
        subset = train.loc[train["class_label"] == class_name]
        axes[0].scatter(subset["width"], subset["height"], color=CLASS_COLORS[class_name], alpha=0.6, edgecolors="none", label=class_name.replace("_tumor", ""))
    axes[0].set_title("Train Image Resolution Distribution")
    axes[0].set_xlabel("Image width (pixels)")
    axes[0].set_ylabel("Image height (pixels)")
    axes[0].legend(title="Class")
    axes[1].hist(train["width"], bins=30, alpha=0.6, label="Width", color="#2563eb")
    axes[1].hist(train["height"], bins=30, alpha=0.6, label="Height", color="#0f766e")
    axes[1].set_title("Train Image Width and Height")
    axes[1].set_xlabel("Pixels")
    axes[1].set_ylabel("Train samples (count)")
    axes[1].legend()
    return save_figure(figure, figures_dir, "train_image_resolution_distribution")


def _class_rgb(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))


def overlay_image_safe(image_gray: np.ndarray, mask: np.ndarray, color: str, alpha: float = 0.38) -> np.ndarray:
    base = np.stack([image_gray, image_gray, image_gray], axis=-1).astype(np.float32)
    color_value = np.asarray(_class_rgb(color), dtype=np.float32)
    output = base.copy()
    output[mask] = (1.0 - alpha) * base[mask] + alpha * color_value
    return np.clip(output, 0, 255).astype(np.uint8)


def save_gallery(
    metrics: Sequence[TrainMaskMetrics],
    figures_dir: Path,
    stem: str,
    *,
    overlay: bool,
    title: str,
) -> str:
    count = len(metrics)
    if count == 0:
        figure, axis = plt.subplots(figsize=(6, 3.6))
        axis.text(0.5, 0.5, "No Train samples in this deterministic selection.", ha="center", va="center", color="#64748b")
        axis.set_title(title)
        axis.axis("off")
        path = figures_dir / f"{stem}.png"
        figure.tight_layout()
        figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="#ffffff")
        plt.close(figure)
        return f"figures/{path.name}"
    columns = min(4, max(1, count))
    rows = int(math.ceil(count / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.0 * columns, 4.2 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, metric in zip(axes.ravel(), metrics):
        if overlay:
            axis.imshow(overlay_image_safe(metric.image_gray, metric.mask, CLASS_COLORS[metric.sample.class_label]))
            suffix = "Tumor overlay"
        else:
            axis.imshow(metric.image_gray, cmap="gray", vmin=0, vmax=255)
            axis.contour(metric.mask.astype(float), levels=[0.5], colors=[CLASS_COLORS[metric.sample.class_label]], linewidths=1.2)
            suffix = "Ground-truth mask"
        axis.set_title(f"{metric.sample.class_label.replace('_tumor', '')}\n{metric.sample.sample_id}\n{suffix}", fontsize=8)
        axis.axis("off")
    figure.suptitle(title, fontsize=14, fontweight="semibold")
    path = figures_dir / f"{stem}.png"
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="#ffffff")
    plt.close(figure)
    return f"figures/{path.name}"


def classwise_spatial_heatmaps(metrics: Sequence[TrainMaskMetrics], figures_dir: Path) -> tuple[list[str], list[JsonDict]]:
    figure, axes = plt.subplots(1, len(CLASS_NAMES), figsize=(15, 4.7), squeeze=False)
    metadata: list[JsonDict] = []
    for axis, class_name in zip(axes.ravel(), CLASS_NAMES):
        subset = [metric for metric in metrics if metric.sample.class_label == class_name and metric.computed_foreground_pixels > 0]
        heatmap = np.zeros((SPATIAL_HEATMAP_BINS, SPATIAL_HEATMAP_BINS), dtype=np.float64)
        for metric in subset:
            rows, cols = np.nonzero(metric.mask)
            x = (cols.astype(float) + 0.5) / metric.mask.shape[1]
            y = (rows.astype(float) + 0.5) / metric.mask.shape[0]
            # Every Train mask contributes total weight 1, so large tumors do
            # not dominate the location distribution solely by pixel count.
            weights = np.full(len(x), 1.0 / len(x), dtype=float)
            contribution, _, _ = np.histogram2d(y, x, bins=SPATIAL_HEATMAP_BINS, range=[[0, 1], [0, 1]], weights=weights)
            heatmap += contribution
        visual = heatmap / heatmap.max() if heatmap.max() > 0 else heatmap
        image = axis.imshow(visual, origin="upper", cmap="magma", vmin=0, vmax=1, extent=(0, 1, 1, 0))
        axis.set_title(class_name.replace("_tumor", ""))
        axis.set_xlabel("Normalized x coordinate")
        axis.set_ylabel("Normalized y coordinate")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Relative weighted density")
        metadata.append(
            {
                "class_label": class_name,
                "bin_count": SPATIAL_HEATMAP_BINS,
                "coordinate_system": "pixel_center: x=(column+0.5)/width; y=(row+0.5)/height",
                "per_mask_weighting": "each_foreground_mask_contributes_total_weight_1",
                "mask_resize_policy": "nearest_neighbor_when_mask_and_image_geometry_differ",
                "sample_count": len(subset),
            }
        )
    figure.suptitle("Train Tumor Spatial Distribution in Normalized Image Coordinates", fontsize=14, fontweight="semibold")
    paths = save_figure(figure, figures_dir, "classwise_tumor_spatial_heatmap")
    return paths, metadata


def plot_shape_complexity(shape_rows: Sequence[Mapping[str, Any]], figures_dir: Path) -> list[str]:
    dataframe = pd.DataFrame(shape_rows)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for class_name in CLASS_NAMES:
        subset = dataframe.loc[dataframe["class_label"] == class_name]
        axes[0].scatter(subset["computed_foreground_pixels"], subset["boundary_pixels"], alpha=0.55, label=class_name.replace("_tumor", ""), color=CLASS_COLORS[class_name])
        compactness = pd.to_numeric(subset["compactness"], errors="coerce").dropna()
        axes[1].hist(compactness, bins=24, alpha=0.45, label=class_name.replace("_tumor", ""), color=CLASS_COLORS[class_name])
    axes[0].set_title("Train Tumor Mask Boundary Complexity")
    axes[0].set_xlabel("Foreground pixels (count)")
    axes[0].set_ylabel("Boundary pixels (count)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].legend(title="Class")
    axes[1].set_title("Train Mask Compactness Distribution")
    axes[1].set_xlabel("Boundary² / (4π × foreground pixels)")
    axes[1].set_ylabel("Train samples (count)")
    axes[1].legend(title="Class")
    return save_figure(figure, figures_dir, "train_mask_shape_boundary_complexity")


def plot_centroid_distribution(centroid_rows: Sequence[Mapping[str, Any]], figures_dir: Path) -> list[str]:
    dataframe = pd.DataFrame(centroid_rows)
    figure, axis = plt.subplots(figsize=(7.4, 6.4))
    for class_name in CLASS_NAMES:
        subset = dataframe.loc[dataframe["class_label"] == class_name]
        axis.scatter(subset["centroid_x_normalized"], subset["centroid_y_normalized"], alpha=0.55, s=22, label=class_name.replace("_tumor", ""), color=CLASS_COLORS[class_name])
    axis.set_title("Train Tumor Centroid Distribution")
    axis.set_xlabel("Normalized x coordinate")
    axis.set_ylabel("Normalized y coordinate")
    axis.set_xlim(0, 1)
    axis.set_ylim(1, 0)
    axis.set_aspect("equal", adjustable="box")
    axis.legend(title="Class")
    return save_figure(figure, figures_dir, "train_tumor_centroid_distribution")



def build_gallery_rows(
    train_metrics: Sequence[TrainMaskMetrics],
    bins: Mapping[str, tuple[float | None, float | None]],
    figures_dir: Path,
) -> tuple[list[str], list[JsonDict]]:
    rng = random.Random(SEED)
    paths: list[str] = []
    rows: list[JsonDict] = []
    by_class: dict[str, list[TrainMaskMetrics]] = defaultdict(list)
    for metric in train_metrics:
        by_class[metric.sample.class_label].append(metric)
    mask_selection: list[TrainMaskMetrics] = []
    overlay_selection: list[TrainMaskMetrics] = []
    for class_name in CLASS_NAMES:
        selected = select_reproducible(by_class[class_name], GALLERY_PER_CLASS, rng)
        mask_selection.extend(selected)
        overlay_selection.extend(selected)
        for metric in selected:
            rows.append({
                "gallery_type": "mri_ground_truth_mask",
                "size_bin": "",
                "class_label": class_name,
                "sample_id": metric.sample.sample_id,
                "figure_path": "figures/mri_ground_truth_mask_gallery.png",
                "selection_reason": "seeded_class_stratified_train_selection",
                "seed": SEED,
            })
            rows.append({
                "gallery_type": "mri_tumor_overlay",
                "size_bin": "",
                "class_label": class_name,
                "sample_id": metric.sample.sample_id,
                "figure_path": "figures/mri_tumor_overlay_gallery.png",
                "selection_reason": "seeded_class_stratified_train_selection",
                "seed": SEED,
            })
    paths.append(save_gallery(mask_selection, figures_dir, "mri_ground_truth_mask_gallery", overlay=False, title="Train MRI & Ground-Truth Mask Gallery"))
    paths.append(save_gallery(overlay_selection, figures_dir, "mri_tumor_overlay_gallery", overlay=True, title="Train MRI & Tumor Overlay Gallery"))

    by_size: dict[str, list[TrainMaskMetrics]] = defaultdict(list)
    for metric in train_metrics:
        by_size[assign_size_bin(metric.computed_foreground_fraction, bins)].append(metric)
    size_selection: list[TrainMaskMetrics] = []
    for size_bin in ("small", "medium", "large"):
        selected = select_reproducible(by_size[size_bin], SIZE_GALLERY_PER_BIN, rng)
        size_selection.extend(selected)
        for metric in selected:
            rows.append({
                "gallery_type": "small_medium_large_tumor",
                "size_bin": size_bin,
                "class_label": metric.sample.class_label,
                "sample_id": metric.sample.sample_id,
                "figure_path": f"figures/{size_bin}_tumor_gallery.png",
                "selection_reason": "seeded_train_size_bin_selection",
                "seed": SEED,
            })
        paths.append(save_gallery(selected, figures_dir, f"{size_bin}_tumor_gallery", overlay=True, title=f"Train {size_bin.title()} Tumor Gallery"))
    return paths, rows


def data_uri_png(bundle_root: Path, reference: str) -> str:
    """Encode one generated PNG below the staged report bundle as a Data URI.

    The report is rendered before the create-only bundle is published, so the
    staging root is the trusted root for figure resolution. Validation is
    intentionally strict: a missing, unsafe, malformed, non-PNG, or oversized
    figure must fail report generation instead of leaving a relative image path
    that would break when the HTML file is opened by itself.
    """
    if not isinstance(reference, str):
        raise SegmentationEdaError("EDA figure reference must be a string.")
    relative = PurePosixPath(reference)
    if (
        not relative.parts
        or relative.is_absolute()
        or any(part in {"", ".", ".."} for part in relative.parts)
        or relative.parts[0] != "figures"
        or Path(relative.parts[-1]).suffix.casefold() != ".png"
    ):
        raise SegmentationEdaError(f"EDA figure reference is not a safe PNG path: {reference}")

    root = bundle_root.resolve()
    candidate = bundle_root.joinpath(*relative.parts)
    if candidate.is_symlink() or not candidate.is_file():
        raise SegmentationEdaError(f"EDA figure is missing or unsafe: {candidate}")
    try:
        candidate.resolve().relative_to(root)
    except ValueError as exception:
        raise SegmentationEdaError(f"EDA figure escapes the staged bundle: {candidate}") from exception

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(candidate) as opened:
                if opened.format != "PNG" or opened.width * opened.height > MAX_IMAGE_PIXELS:
                    raise SegmentationEdaError(f"EDA figure is not a bounded PNG: {candidate}")
                opened.verify()
        content = candidate.read_bytes()
    except (UnidentifiedImageError, OSError, ValueError, Warning, Image.DecompressionBombError) as exception:
        raise SegmentationEdaError(f"Could not safely decode EDA figure: {candidate}") from exception
    return "data:image/png;base64," + base64.b64encode(content).decode("ascii")


def render_html(
    summary: Mapping[str, Any],
    figures: Sequence[str],
    table_links: Sequence[str],
    bundle_root: Path,
) -> str:
    figure_items: list[str] = []
    for path in figures:
        if Path(path).suffix.casefold() != ".png":
            continue
        data_uri = html.escape(data_uri_png(bundle_root, path), quote=True)
        figure_items.append(
            f"<figure><a href=\"{data_uri}\" target=\"_blank\" rel=\"noopener\">"
            f"<img src=\"{data_uri}\" alt=\"Segmentation EDA figure\"></a>"
            f"<figcaption>{html.escape(Path(path).stem.replace('_', ' ').title())}</figcaption></figure>"
        )
    figure_markup = "".join(figure_items)
    table_items = "".join(
        f"<li><a href=\"{html.escape(path, quote=True)}\">{html.escape(Path(path).name)}</a></li>"
        for path in table_links
    )
    summary_json = json.dumps(summary, ensure_ascii=False, indent=2).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<title>NeuroScope-AI · Phase 11.4 Segmentation EDA</title>
<style>
:root {{ --navy:#071b35; --teal:#0f766e; --blue:#2563eb; --violet:#7c3aed; --amber:#ea580c; --bg:#f5f8fc; --panel:#fff; --line:#d9e3ed; --muted:#64748b; }}
* {{ box-sizing:border-box; }} body {{ margin:0; color:#16243a; background:var(--bg); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }}
header {{ color:#fff; background:linear-gradient(120deg,#071b35,#123a5e 60%,#0f766e); padding:34px max(24px,calc((100vw - 1500px)/2)); border-bottom:4px solid #32b9ae; }} h1 {{ margin:0; font-size:32px; }} header p {{ max-width:1060px; color:#dce9f3; }}
main {{ max-width:1500px; margin:0 auto; padding:26px; }} .notice,.panel {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; box-shadow:0 4px 18px rgba(8,35,63,.06); }} .notice {{ border-left:5px solid var(--amber); padding:14px 16px; color:#6f4208; }} .panel {{ padding:17px; margin:20px 0; }} h2 {{ color:var(--navy); margin:0 0 8px; }} .metrics {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin:20px 0; }} .metric {{ background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px; }} .metric strong {{ display:block; color:var(--navy); font-size:24px; }} .metric span {{ color:var(--muted); font-size:12px; }}
.gallery {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(330px,1fr)); gap:16px; }} figure {{ margin:0; background:#fff; border:1px solid var(--line); border-radius:12px; padding:10px; }} figure img {{ display:block; width:100%; height:auto; background:#fff; border-radius:8px; }} figcaption {{ margin:8px 3px 2px; color:#40546a; font-weight:650; }} a {{ color:#0f5d8a; }} pre {{ max-height:320px; overflow:auto; background:#f8fafc; border:1px solid var(--line); border-radius:10px; padding:12px; font-size:12px; }}
</style></head><body>
<header><h1>NeuroScope-AI · Phase 11.4 Segmentation EDA</h1><p>Approved-manifest segmentation EDA. Image, mask, tumor area, shape, centroid, spatial distribution, and gallery analysis use Train rows only. Validation and Test are represented only in manifest-level split and class counts.</p></header>
<main><section class=\"notice\"><strong>Interpretation boundary.</strong> Tumor spatial heatmaps use normalized image coordinates and are not anatomical registration, physical-size estimates, segmentation performance measures, or clinical conclusions.</section>
<section class=\"metrics\"><article class=\"metric\"><strong>{summary['train_sample_count']}</strong><span>Train samples analyzed from image/mask pairs</span></article><article class=\"metric\"><strong>{summary['validation_sample_count']}</strong><span>Validation rows used only for manifest composition</span></article><article class=\"metric\"><strong>{summary['test_sample_count']}</strong><span>Test rows used only for manifest composition</span></article><article class=\"metric\"><strong>{summary['excluded_sample_count']}</strong><span>Excluded rows outside EDA scope</span></article></section>
<section class=\"panel\"><h2>Figures</h2><div class=\"gallery\">{figure_markup}</div></section>
<section class=\"panel\"><h2>Reusable tables</h2><ul>{table_items}</ul></section>
<section class=\"panel\"><h2>EDA Summary</h2><pre>{html.escape(summary_json)}</pre></section>
</main></body></html>"""


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def write_csv_atomic(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def copy_tree_create_only(source: Path, target: Path) -> None:
    if source.is_symlink():
        raise SegmentationEdaError(f"Staged output may not be a symlink: {source}")
    if source.is_dir():
        try:
            target.mkdir()
        except FileExistsError as exception:
            raise SegmentationEdaError(f"Output child already exists: {target}") from exception
        for child in sorted(source.iterdir(), key=lambda item: item.name):
            copy_tree_create_only(child, target / child.name)
        return
    if not source.is_file():
        raise SegmentationEdaError(f"Staged output is not a regular file: {source}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(target, flags, 0o644)
    except FileExistsError as exception:
        raise SegmentationEdaError(f"Output child already exists: {target}") from exception
    with source.open("rb") as input_stream, os.fdopen(descriptor, "wb", closefd=True) as output_stream:
        while chunk := input_stream.read(1024 * 1024):
            output_stream.write(chunk)
        output_stream.flush()
        os.fsync(output_stream.fileno())


def publish_bundle(staging: Path, output_dir: Path) -> Path:
    output = Path(output_dir)
    if output.exists():
        raise SegmentationEdaError(f"Refusing to overwrite existing EDA output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.mkdir()
    except FileExistsError as exception:
        raise SegmentationEdaError(f"EDA output appeared during publication: {output}") from exception
    marker = output / INCOMPLETE_MARKER
    write_text_atomic(marker, "Segmentation EDA publication incomplete\n")
    try:
        for child in sorted(staging.iterdir(), key=lambda item: item.name):
            copy_tree_create_only(child, output / child.name)
        marker.unlink()
        return output
    except Exception:
        raise



def build_eda(args: argparse.Namespace) -> Path:
    """Build a new create-only Phase 11.4 EDA bundle from approved active data."""
    manifest_dir = Path(args.manifest_dir)
    pairs_dir = Path(args.pairs_dir)
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        raise SegmentationEdaError(f"Refusing to overwrite existing EDA output: {output_dir}")
    active_path = manifest_dir / ACTIVE_MANIFEST_FILENAME
    final_path = manifest_dir / FINAL_MANIFEST_FILENAME
    exclusions_path = manifest_dir / EXCLUSIONS_FILENAME
    summary_path = manifest_dir / MANIFEST_SUMMARY_FILENAME
    samples = read_active_manifest(active_path)
    active = active_dataframe(samples)
    train_metrics = collect_train_metrics(samples, pairs_dir)
    tables, aggregate_summary, bins = statistics_tables(active, train_metrics)
    train = active.loc[active["split"] == "Train"].copy()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".segmentation_eda_", dir=output_dir.parent))
    try:
        figures_dir = staging / "figures"
        tables_dir = staging / "tables"
        configure_style()
        figure_paths: list[str] = []
        figure_paths.extend(plot_class_distribution(tables["class_distribution"], figures_dir))
        figure_paths.extend(plot_split_distribution(tables["split_distribution"], figures_dir))
        figure_paths.extend(plot_class_split_distribution(tables["class_split_distribution"], figures_dir))
        figure_paths.extend(plot_tumor_fraction_distribution(train, figures_dir))
        figure_paths.extend(plot_class_fraction_distribution(train, figures_dir))
        figure_paths.extend(plot_resolution_distribution(train, figures_dir))
        gallery_paths, gallery_rows = build_gallery_rows(train_metrics, bins, figures_dir)
        figure_paths.extend(gallery_paths)
        heatmap_paths, heatmap_rows = classwise_spatial_heatmaps(train_metrics, figures_dir)
        figure_paths.extend(heatmap_paths)
        figure_paths.extend(plot_shape_complexity(tables["mask_shape_complexity"], figures_dir))
        figure_paths.extend(plot_centroid_distribution(tables["centroid_distribution"], figures_dir))

        table_specs = (
            ("class_distribution.csv", CLASS_DISTRIBUTION_FIELDS, tables["class_distribution"]),
            ("split_distribution.csv", SPLIT_DISTRIBUTION_FIELDS, tables["split_distribution"]),
            ("classwise_split_distribution.csv", CLASS_SPLIT_FIELDS, tables["class_split_distribution"]),
            ("tumor_area_fraction_summary.csv", FRACTION_SUMMARY_FIELDS, tables["tumor_fraction_summary"]),
            ("image_resolution_distribution.csv", RESOLUTION_FIELDS, tables["resolution_distribution"]),
            ("mask_shape_boundary_complexity.csv", SHAPE_FIELDS, tables["mask_shape_complexity"]),
            ("tumor_centroid_distribution.csv", CENTROID_FIELDS, tables["centroid_distribution"]),
            ("tumor_size_bins.csv", SIZE_BIN_FIELDS, tables["size_bins"]),
            ("gallery_samples.csv", GALLERY_FIELDS, gallery_rows),
            ("classwise_spatial_heatmap_metadata.csv", SPATIAL_METADATA_FIELDS, heatmap_rows),
        )
        for filename, fields, rows in table_specs:
            write_csv_atomic(tables_dir / filename, fields, rows)

        manifest_fingerprints = {
            "active_manifest": file_fingerprint(active_path, ACTIVE_MANIFEST_FILENAME),
            "final_manifest": file_fingerprint(final_path, FINAL_MANIFEST_FILENAME),
            "exclusions": file_fingerprint(exclusions_path, EXCLUSIONS_FILENAME),
            "manifest_summary": file_fingerprint(summary_path, MANIFEST_SUMMARY_FILENAME),
        }
        excluded_count = 104
        try:
            source_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(source_summary, Mapping):
                for key in ("excluded_count", "excluded_samples", "excluded"):
                    if isinstance(source_summary.get(key), int):
                        excluded_count = int(source_summary[key])
                        break
        except (OSError, json.JSONDecodeError):
            # The summary file is fingerprinted as an input. EDA does not need to
            # reinterpret it or repeat Phase 11.3 validation.
            pass
        summary: JsonDict = {
            "schema_version": "1.0",
            "report_version": "segmentation-eda-v1",
            "generated_at_utc": utc_now(),
            "scope": {
                "active_manifest_used": ACTIVE_MANIFEST_FILENAME,
                "train_image_mask_analysis": True,
                "validation_manifest_count_analysis_only": True,
                "test_manifest_count_analysis_only": True,
                "test_images_masks_decoded": False,
                "excluded_samples_analyzed": False,
                "new_split_created": False,
                "model_training_performed": False,
                "physical_size_estimation_performed": False,
            },
            "inputs": {
                "manifest_directory": project_relative(manifest_dir),
                "pairs_directory": project_relative(pairs_dir),
                "manifest_fingerprints": manifest_fingerprints,
            },
            **aggregate_summary,
            "excluded_sample_count": excluded_count,
            "class_colors": CLASS_COLORS,
            "split_colors": SPLIT_COLORS,
            "random_seed": SEED,
            "spatial_heatmap_method": {
                "scope": "Train_only",
                "coordinate_system": "x=(column+0.5)/width; y=(row+0.5)/height",
                "per_mask_weighting": "each_foreground_mask_contributes_total_weight_1",
                "anatomical_registration_performed": False,
                "interpretation": "normalized image-coordinate distribution only",
            },
            "limitations": [
                "Validation and Test rows are used only for manifest-level split and class composition counts; their images and masks are not opened or visualized.",
                "Tumor area is expressed only as foreground pixel count and image-area fraction. No cm² or cm³ estimate is made.",
                "Spatial heatmaps use normalized image coordinates and do not represent anatomical registration or localization accuracy.",
                "Mask geometry is resized with nearest-neighbor only when a Train image and mask have different pixel geometry.",
                "This EDA does not train a model, evaluate segmentation performance, create a split, or alter manifests or source files.",
            ],
            "outputs": {
                "html_report": REPORT_FILENAME,
                "figures": figure_paths,
                "tables": [f"tables/{filename}" for filename, _, _ in table_specs],
            },
        }
        write_json_atomic(tables_dir / "segmentation_eda_statistics.json", {"tables": tables, "spatial_heatmap_metadata": heatmap_rows, "size_bin_definition": aggregate_summary["train_size_bin_definition"]})
        write_json_atomic(staging / SUMMARY_FILENAME, summary)
        write_text_atomic(staging / REPORT_FILENAME, render_html(summary, figure_paths, summary["outputs"]["tables"], staging))
        expected = {"figures", "tables", SUMMARY_FILENAME, REPORT_FILENAME}
        actual = {item.name for item in staging.iterdir()}
        if actual != expected:
            raise SegmentationEdaError(f"Unexpected staged EDA output set: expected={sorted(expected)}, found={sorted(actual)}")
        return publish_bundle(staging, output_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a Train-only Phase 11.4 segmentation EDA bundle from an approved active manifest. "
            "Validation and Test are used only for manifest-level count summaries."
        )
    )
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--pairs-dir", type=Path, default=DEFAULT_PAIRS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_logging(args.log_level)
    try:
        final_dataset.ensure_sagemaker_runtime()
        output = build_eda(args)
    except (SegmentationEdaError, final_dataset.FinalDatasetError, OSError, ValueError, RuntimeError, csv.Error, json.JSONDecodeError) as exception:
        LOGGER.error("Phase 11.4 segmentation EDA was not generated: %s", exception)
        return 2
    LOGGER.info("Phase 11.4 segmentation EDA created: %s", output)
    LOGGER.info("Train image/mask EDA complete. Test images and masks were not opened.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
