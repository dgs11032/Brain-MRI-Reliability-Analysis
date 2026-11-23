#!/usr/bin/env python3
"""Audit local brain-MRI classification JPEGs before model training.

Run this script only from the SageMaker clone at
/home/sagemaker-user/NeuroScope-AI. It reads image files below
``data/raw/classification`` and writes the requested reports and figures below
``reports``. It does not access S3, alter source images, modify labels, create
splits, train models, or delete files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import stat
import statistics
import struct
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SAGEMAKER_PROJECT_ROOT = Path("/home/sagemaker-user/NeuroScope-AI")
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "classification"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
QUALITY_REPORT_PATH = REPORTS_DIR / "classification_quality_report.json"
EXACT_DUPLICATES_PATH = REPORTS_DIR / "exact_duplicates.csv"
NEAR_DUPLICATES_PATH = REPORTS_DIR / "near_duplicates.csv"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg"}
EXPECTED_SPLITS = {"training": "Training", "testing": "Testing"}
SAGEMAKER_ENVIRONMENT_MARKERS = (
    "SAGEMAKER_APP_TYPE",
    "SAGEMAKER_INTERNAL_IMAGE_URI",
    "SAGEMAKER_SPACE_NAME",
    "SAGEMAKER_DOMAIN_ID",
    "SAGEMAKER_REGION",
    "SM_CURRENT_HOST",
)
PIXEL_HASH_VERSION = "decoded-pixels-sha256-v1"
PHASH_SIZE = 8
PHASH_HIGHFREQ_FACTOR = 4
PHASH_BITS = PHASH_SIZE * PHASH_SIZE
PHASH_BANDS = 8
MAX_NEAR_COMPARISONS = 1_000_000
DEFAULT_MIN_DIMENSION = 32
DEFAULT_MAX_PIXELS = 50_000_000
DEFAULT_NEAR_DISTANCE_THRESHOLD = 6
DEFAULT_MAX_NEAR_PAIRS = 5_000
DEFAULT_MAX_GALLERY_PAIRS = 20
LOGGER = logging.getLogger("neuroscope.classification_quality")

JsonDict = dict[str, Any]


class ImageTooLargeError(ValueError):
    """Raised when an image exceeds the audit's decoded-pixel safety limit."""


@dataclass(frozen=True)
class ImageRecord:
    """Verified metadata and hashes for one successfully decoded source image."""

    path: Path
    relative_path: str
    split: str
    class_name: str
    file_size_bytes: int
    width: int
    height: int
    mode: str
    pixel_sha256: str
    phash: str
    phash_value: int
    too_small: bool


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse local analysis settings without reading images or network resources."""
    parser = argparse.ArgumentParser(
        description=(
            "Read-only SageMaker audit for MRI classification JPEG quality, "
            "class distribution, exact duplicates, and near-duplicate candidates."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Classification root (default: {DEFAULT_INPUT_DIR}).",
    )
    parser.add_argument(
        "--min-dimension",
        type=int,
        default=DEFAULT_MIN_DIMENSION,
        help=f"Flag valid images whose shorter side is below this value (default: {DEFAULT_MIN_DIMENSION}).",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=DEFAULT_MAX_PIXELS,
        help=f"Skip images above this decoded-pixel limit (default: {DEFAULT_MAX_PIXELS}).",
    )
    parser.add_argument(
        "--near-distance-threshold",
        type=int,
        default=DEFAULT_NEAR_DISTANCE_THRESHOLD,
        help=(
            "Maximum 64-bit pHash Hamming distance for a review candidate "
            f"(0-{PHASH_BANDS - 1}, default: {DEFAULT_NEAR_DISTANCE_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--max-near-pairs",
        type=int,
        default=DEFAULT_MAX_NEAR_PAIRS,
        help=f"Maximum near-duplicate pairs written for review (default: {DEFAULT_MAX_NEAR_PAIRS}).",
    )
    parser.add_argument(
        "--max-gallery-pairs",
        type=int,
        default=DEFAULT_MAX_GALLERY_PAIRS,
        help=f"Maximum pairs displayed in each duplicate gallery (default: {DEFAULT_MAX_GALLERY_PAIRS}).",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Console log level (default: INFO).",
    )
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Configure terminal-only logs; no source or data log file is created."""
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s: %(message)s")


def utc_now() -> str:
    """Return a UTC timestamp in JSON-safe ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def format_bytes(size_bytes: int) -> str:
    """Format a byte count for terminal and JSON output."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    value = float(size_bytes)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        value /= 1024
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}"
    return f"{size_bytes} B"


def is_within(root: Path, candidate: Path) -> bool:
    """Check containment after resolving any existing path components."""
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    return resolved_candidate == resolved_root or resolved_root in resolved_candidate.parents


def project_relative(path: Path) -> str:
    """Render a project-relative path when possible for portable reports."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def ensure_sagemaker_runtime() -> None:
    """Fail before reading data unless running from the approved SageMaker clone."""
    actual_root = PROJECT_ROOT.resolve()
    expected_root = EXPECTED_SAGEMAKER_PROJECT_ROOT.resolve()
    if actual_root != expected_root:
        raise RuntimeError(
            "This quality audit may only run from "
            f"{EXPECTED_SAGEMAKER_PROJECT_ROOT}; detected {actual_root}."
        )

    has_marker = any(os.environ.get(name) for name in SAGEMAKER_ENVIRONMENT_MARKERS)
    if not has_marker and not Path("/opt/ml").exists():
        raise RuntimeError(
            "SageMaker runtime markers were not found. Run this script from "
            "SageMaker JupyterLab with the downloaded local dataset."
        )


def validate_arguments(args: argparse.Namespace) -> Path:
    """Validate local input constraints before scanning any source image."""
    if args.min_dimension < 1:
        raise ValueError("--min-dimension must be at least 1.")
    if args.max_pixels < 1:
        raise ValueError("--max-pixels must be at least 1.")
    if not 0 <= args.near_distance_threshold < PHASH_BANDS:
        raise ValueError(
            f"--near-distance-threshold must be between 0 and {PHASH_BANDS - 1}."
        )
    if args.max_near_pairs < 1 or args.max_gallery_pairs < 1:
        raise ValueError("Pair and gallery limits must be at least 1.")

    input_dir = args.input_dir.expanduser()
    if not input_dir.is_absolute():
        input_dir = PROJECT_ROOT / input_dir
    input_dir = input_dir.resolve()
    if not is_within(PROJECT_ROOT, input_dir):
        raise ValueError("The input directory must be inside the NeuroScope AI project.")
    if not input_dir.is_dir():
        raise ValueError(f"Classification input directory does not exist: {input_dir}")
    if is_within(input_dir, REPORTS_DIR):
        raise ValueError("Reports must not be written inside the source image directory.")
    return input_dir


def exception_details(exception: Exception) -> JsonDict:
    """Return non-secret diagnostics that can be recorded in the JSON report."""
    return {
        "error_type": exception.__class__.__name__,
        "exception_message": str(exception),
    }


def add_error(
    report: JsonDict,
    operation: str,
    path: Path | str | None,
    message: str,
    exception: Exception | None = None,
) -> JsonDict:
    """Record a file-level analysis error without stopping the full audit."""
    entry: JsonDict = {"operation": operation, "message": message}
    if path is not None:
        entry["path"] = project_relative(path) if isinstance(path, Path) else path
    if exception is not None:
        entry.update(exception_details(exception))
    report["errors"].append(entry)
    LOGGER.error("%s: %s", operation, message)
    return entry


def add_anomaly(report: JsonDict, code: str, message: str, **details: Any) -> None:
    """Record a non-fatal finding that needs human review."""
    entry: JsonDict = {"code": code, "message": message}
    if details:
        entry["details"] = details
    report["anomalies"].append(entry)


def local_entry_type(path: Path) -> str:
    """Classify an entry without following symlinks."""
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return "missing"
    if stat.S_ISLNK(mode):
        return "symlink"
    if stat.S_ISREG(mode):
        return "regular_file"
    if stat.S_ISDIR(mode):
        return "directory"
    return "other"


def discover_jpegs(input_dir: Path, report: JsonDict) -> list[Path]:
    """List JPEG source files deterministically without following directory symlinks."""
    paths: list[Path] = []
    skipped_symlink_directories = 0
    skipped_non_regular_files = 0

    for directory_name, directory_names, file_names in os.walk(input_dir, followlinks=False):
        directory = Path(directory_name)
        allowed_directories = []
        for child_name in sorted(directory_names):
            child = directory / child_name
            if child.is_symlink():
                skipped_symlink_directories += 1
            else:
                allowed_directories.append(child_name)
        directory_names[:] = allowed_directories

        for file_name in sorted(file_names):
            path = directory / file_name
            if path.suffix.casefold() not in ALLOWED_EXTENSIONS:
                continue
            if local_entry_type(path) != "regular_file":
                skipped_non_regular_files += 1
                continue
            paths.append(path)

    report["inventory"] = {
        "jpeg_candidates": len(paths),
        "skipped_symlink_directories": skipped_symlink_directories,
        "skipped_non_regular_jpeg_entries": skipped_non_regular_files,
    }
    return paths


def parse_split_and_class(path: Path, input_dir: Path) -> tuple[str, str, bool]:
    """Extract Training/Testing and class names without guessing malformed layouts."""
    parts = path.relative_to(input_dir).parts
    if len(parts) >= 3 and parts[0].casefold() in EXPECTED_SPLITS:
        return EXPECTED_SPLITS[parts[0].casefold()], parts[1], True
    return "Unclassified", "Unclassified", False


def decoded_pixel_sha256(image: Image.Image) -> str:
    """Hash normalized decoded pixels with mode and dimensions to define exact identity."""
    mode_bytes = image.mode.encode("utf-8")
    digest = hashlib.sha256()
    digest.update(PIXEL_HASH_VERSION.encode("ascii"))
    digest.update(b"\0")
    digest.update(struct.pack(">I", len(mode_bytes)))
    digest.update(mode_bytes)
    digest.update(struct.pack(">II", image.width, image.height))
    digest.update(image.tobytes())
    return digest.hexdigest()


def inspect_image(
    path: Path,
    input_dir: Path,
    min_dimension: int,
    max_pixels: int,
) -> ImageRecord:
    """Decode and inspect one JPEG without modifying its source bytes or metadata."""
    split, class_name, _ = parse_split_and_class(path, input_dir)
    file_size_bytes = os.lstat(path).st_size

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as opened_image:
            if opened_image.width * opened_image.height > max_pixels:
                raise ImageTooLargeError(
                    f"Decoded image has {opened_image.width * opened_image.height} pixels; "
                    f"limit is {max_pixels}."
                )
            opened_image.load()
            image = ImageOps.exif_transpose(opened_image)
            if image.width * image.height > max_pixels:
                raise ImageTooLargeError(
                    f"Normalized image has {image.width * image.height} pixels; "
                    f"limit is {max_pixels}."
                )
            image.load()
            pixel_sha256 = decoded_pixel_sha256(image)
            perceptual_hash = imagehash.phash(
                image,
                hash_size=PHASH_SIZE,
                highfreq_factor=PHASH_HIGHFREQ_FACTOR,
            )

    phash = str(perceptual_hash)
    return ImageRecord(
        path=path,
        relative_path=path.relative_to(input_dir).as_posix(),
        split=split,
        class_name=class_name,
        file_size_bytes=file_size_bytes,
        width=image.width,
        height=image.height,
        mode=image.mode,
        pixel_sha256=pixel_sha256,
        phash=phash,
        phash_value=int(phash, 16),
        too_small=min(image.width, image.height) < min_dimension,
    )


def scan_images(
    input_dir: Path,
    args: argparse.Namespace,
    report: JsonDict,
) -> tuple[list[ImageRecord], list[Path]]:
    """Decode every discovered JPEG once and retain only compact analysis metadata."""
    Image.MAX_IMAGE_PIXELS = args.max_pixels
    paths = discover_jpegs(input_dir, report)
    records: list[ImageRecord] = []
    layout_issues: list[str] = []
    oversized_count = 0

    for index, path in enumerate(paths, start=1):
        _, _, valid_layout = parse_split_and_class(path, input_dir)
        if not valid_layout:
            layout_issues.append(path.relative_to(input_dir).as_posix())
        try:
            record = inspect_image(
                path=path,
                input_dir=input_dir,
                min_dimension=args.min_dimension,
                max_pixels=args.max_pixels,
            )
        except ImageTooLargeError as exception:
            oversized_count += 1
            add_error(
                report,
                "Decode image",
                path,
                "Image exceeded the decoded-pixel safety limit and was skipped.",
                exception,
            )
            continue
        except (UnidentifiedImageError, OSError, ValueError, Warning) as exception:
            add_error(
                report,
                "Decode and hash image",
                path,
                "JPEG could not be decoded and hashed; it was excluded from duplicate analysis.",
                exception,
            )
            continue
        except Exception as exception:  # Preserve unexpected file-specific failures.
            add_error(
                report,
                "Decode and hash image",
                path,
                "Unexpected image-analysis failure; the file was excluded from duplicate analysis.",
                exception,
            )
            continue

        records.append(record)
        if index % 100 == 0 or index == len(paths):
            print(f"Processed {index}/{len(paths)} JPEG files", flush=True)

    report["inventory"].update(
        {
            "decoded_images": len(records),
            "decode_or_hash_error_count": len(report["errors"]),
            "oversized_images_skipped": oversized_count,
        }
    )
    if layout_issues:
        add_anomaly(
            report,
            "unexpected_classification_layout",
            "Some JPEGs were not located below Training/<class>/ or Testing/<class>/.",
            file_count=len(layout_issues),
            examples=layout_issues[:20],
        )
    if oversized_count:
        add_anomaly(
            report,
            "oversized_images_skipped",
            "Some JPEGs exceeded the decoded-pixel safety limit.",
            file_count=oversized_count,
            max_pixels=args.max_pixels,
        )
    return records, paths


def distribution_by_split(
    records: Iterable[ImageRecord],
    candidate_paths: Iterable[Path],
    input_dir: Path,
) -> JsonDict:
    """Calculate class counts from all JPEGs and decode-success counts separately."""
    candidate_counts: dict[str, Counter[str]] = {
        "Training": Counter(),
        "Testing": Counter(),
    }
    decoded_counts: dict[str, Counter[str]] = {
        "Training": Counter(),
        "Testing": Counter(),
    }
    unclassified_candidates = 0

    for path in candidate_paths:
        split, class_name, valid_layout = parse_split_and_class(path, input_dir)
        if valid_layout:
            candidate_counts[split][class_name] += 1
        else:
            unclassified_candidates += 1

    for record in records:
        if record.split in decoded_counts:
            decoded_counts[record.split][record.class_name] += 1

    split_summary: JsonDict = {}
    for split_name in ("Training", "Testing"):
        split_candidates = candidate_counts[split_name]
        split_decoded = decoded_counts[split_name]
        candidate_total = sum(split_candidates.values())
        decoded_total = sum(split_decoded.values())
        class_names = sorted(set(split_candidates) | set(split_decoded), key=str.casefold)
        split_summary[split_name] = {
            "total_images": candidate_total,
            "decoded_images": decoded_total,
            "classes": [
                {
                    "class_name": class_name,
                    "image_count": split_candidates[class_name],
                    "decoded_image_count": split_decoded[class_name],
                    "ratio": (
                        round(split_candidates[class_name] / candidate_total, 8)
                        if candidate_total
                        else 0.0
                    ),
                }
                for class_name in class_names
            ],
        }

    class_names = sorted(
        set(candidate_counts["Training"]) | set(candidate_counts["Testing"]),
        key=str.casefold,
    )
    training_total = split_summary["Training"]["total_images"]
    testing_total = split_summary["Testing"]["total_images"]
    comparison = []
    total_variation_distance = 0.0
    for class_name in class_names:
        training_count = candidate_counts["Training"][class_name]
        testing_count = candidate_counts["Testing"][class_name]
        training_ratio = training_count / training_total if training_total else 0.0
        testing_ratio = testing_count / testing_total if testing_total else 0.0
        difference = abs(training_ratio - testing_ratio)
        total_variation_distance += difference
        comparison.append(
            {
                "class_name": class_name,
                "training_count": training_count,
                "testing_count": testing_count,
                "training_ratio": round(training_ratio, 8),
                "testing_ratio": round(testing_ratio, 8),
                "absolute_ratio_difference": round(difference, 8),
            }
        )

    return {
        "splits": split_summary,
        "unclassified_jpeg_candidates": unclassified_candidates,
        "training_testing_comparison": {
            "per_class": comparison,
            "total_variation_distance": round(total_variation_distance / 2, 8),
        },
    }


def file_size_bucket_summary(file_sizes: Iterable[int]) -> list[JsonDict]:
    """Return stable file-size buckets for the JSON report."""
    boundaries = (
        (10 * 1024, "under_10_KiB"),
        (50 * 1024, "10_to_50_KiB"),
        (100 * 1024, "50_to_100_KiB"),
        (500 * 1024, "100_to_500_KiB"),
        (1024 * 1024, "500_KiB_to_1_MiB"),
    )
    counts = Counter()
    for size_bytes in file_sizes:
        for boundary, label in boundaries:
            if size_bytes < boundary:
                counts[label] += 1
                break
        else:
            counts["1_MiB_or_larger"] += 1
    labels = [label for _, label in boundaries] + ["1_MiB_or_larger"]
    return [{"bucket": label, "image_count": counts[label]} for label in labels]


def basic_quality_summary(records: Iterable[ImageRecord], min_dimension: int) -> JsonDict:
    """Build mode, resolution, file-size, and small-image summaries from valid images."""
    record_list = list(records)
    modes = Counter(record.mode for record in record_list)
    resolutions = Counter(f"{record.width}x{record.height}" for record in record_list)
    file_sizes = [record.file_size_bytes for record in record_list]
    too_small = [record for record in record_list if record.too_small]

    if file_sizes:
        file_size_summary: JsonDict = {
            "min_bytes": min(file_sizes),
            "max_bytes": max(file_sizes),
            "mean_bytes": round(statistics.mean(file_sizes), 2),
            "median_bytes": round(statistics.median(file_sizes), 2),
        }
    else:
        file_size_summary = {
            "min_bytes": None,
            "max_bytes": None,
            "mean_bytes": None,
            "median_bytes": None,
        }

    file_size_summary["buckets"] = file_size_bucket_summary(file_sizes)

    return {
        "decoded_images": len(record_list),
        "image_modes": [
            {"mode": mode, "image_count": count}
            for mode, count in sorted(modes.items(), key=lambda item: (-item[1], item[0]))
        ],
        "resolution_distribution": [
            {"resolution": resolution, "image_count": count}
            for resolution, count in sorted(resolutions.items(), key=lambda item: (-item[1], item[0]))
        ],
        "small_images": {
            "minimum_dimension_threshold": min_dimension,
            "image_count": len(too_small),
            "examples": [record.relative_path for record in too_small[:20]],
        },
        "file_size_distribution": file_size_summary,
    }


def exact_duplicate_groups(records: Iterable[ImageRecord]) -> list[JsonDict]:
    """Group images that have identical canonical decoded-pixel SHA-256 values."""
    groups_by_hash: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        groups_by_hash[record.pixel_sha256].append(record)

    groups: list[JsonDict] = []
    for group_index, (pixel_sha256, members) in enumerate(sorted(groups_by_hash.items()), start=1):
        if len(members) < 2:
            continue
        sorted_members = sorted(members, key=lambda item: item.relative_path)
        splits = sorted({member.split for member in sorted_members})
        classes = sorted({member.class_name for member in sorted_members})
        groups.append(
            {
                "group_id": f"exact_{group_index:05d}",
                "pixel_sha256": pixel_sha256,
                "members": sorted_members,
                "member_count": len(sorted_members),
                "splits": splits,
                "classes": classes,
                "cross_class": len(classes) > 1,
                "train_test_leakage": "Training" in splits and "Testing" in splits,
            }
        )
    return groups


def exact_duplicate_rows(groups: Iterable[JsonDict]) -> list[JsonDict]:
    """Create one reviewable CSV row per exact-duplicate group member."""
    rows: list[JsonDict] = []
    for group in groups:
        for member in group["members"]:
            rows.append(
                {
                    "group_id": group["group_id"],
                    "pixel_sha256": group["pixel_sha256"],
                    "group_size": group["member_count"],
                    "path": member.relative_path,
                    "split": member.split,
                    "class_name": member.class_name,
                    "width": member.width,
                    "height": member.height,
                    "mode": member.mode,
                    "file_size_bytes": member.file_size_bytes,
                    "cross_class": group["cross_class"],
                    "train_test_leakage": group["train_test_leakage"],
                    "review_status": "requires_human_review",
                }
            )
    return rows


def hamming_distance(left: int, right: int) -> int:
    """Return the Hamming distance between two fixed-size pHash values."""
    return (left ^ right).bit_count()


def find_near_duplicate_candidates(
    records: Iterable[ImageRecord],
    threshold: int,
    max_pairs: int,
) -> tuple[list[JsonDict], bool, int]:
    """Find pHash candidates with an 8-band index, avoiding an all-pairs scan."""
    sorted_records = sorted(records, key=lambda item: item.relative_path)
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    seen_pairs: set[tuple[int, int]] = set()
    candidates: list[JsonDict] = []
    comparison_count = 0
    truncated = False

    for current_index, current in enumerate(sorted_records):
        for band_index in range(PHASH_BANDS):
            band_value = (current.phash_value >> (band_index * 8)) & 0xFF
            bucket = buckets[(band_index, band_value)]
            for previous_index in bucket:
                previous = sorted_records[previous_index]
                if previous.pixel_sha256 == current.pixel_sha256:
                    continue
                pair_key = (previous_index, current_index)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                comparison_count += 1
                if comparison_count > MAX_NEAR_COMPARISONS:
                    truncated = True
                    return sorted_near_candidates(candidates), truncated, comparison_count

                distance = hamming_distance(previous.phash_value, current.phash_value)
                if distance > threshold:
                    continue
                candidates.append(
                    {
                        "candidate_id": f"near_{len(candidates) + 1:05d}",
                        "left": previous,
                        "right": current,
                        "hamming_distance": distance,
                        "similarity": round(1 - distance / PHASH_BITS, 8),
                        "cross_class": previous.class_name != current.class_name,
                        "train_test_candidate": {previous.split, current.split}
                        == {"Training", "Testing"},
                    }
                )
                if len(candidates) >= max_pairs:
                    truncated = True
                    return sorted_near_candidates(candidates), truncated, comparison_count
            bucket.append(current_index)

    return sorted_near_candidates(candidates), truncated, comparison_count


def sorted_near_candidates(candidates: Iterable[JsonDict]) -> list[JsonDict]:
    """Sort candidate pairs by strongest pHash similarity and stable file paths."""
    return sorted(
        candidates,
        key=lambda item: (
            item["hamming_distance"],
            item["left"].relative_path,
            item["right"].relative_path,
        ),
    )


def near_duplicate_rows(candidates: Iterable[JsonDict]) -> list[JsonDict]:
    """Create one human-review CSV row per pHash candidate pair."""
    rows: list[JsonDict] = []
    for candidate in candidates:
        left: ImageRecord = candidate["left"]
        right: ImageRecord = candidate["right"]
        rows.append(
            {
                "candidate_id": candidate["candidate_id"],
                "path_a": left.relative_path,
                "split_a": left.split,
                "class_a": left.class_name,
                "width_a": left.width,
                "height_a": left.height,
                "mode_a": left.mode,
                "pixel_sha256_a": left.pixel_sha256,
                "phash_a": left.phash,
                "path_b": right.relative_path,
                "split_b": right.split,
                "class_b": right.class_name,
                "width_b": right.width,
                "height_b": right.height,
                "mode_b": right.mode,
                "pixel_sha256_b": right.pixel_sha256,
                "phash_b": right.phash,
                "hamming_distance": candidate["hamming_distance"],
                "similarity": candidate["similarity"],
                "cross_class": candidate["cross_class"],
                "train_test_candidate": candidate["train_test_candidate"],
                "review_status": "candidate_requires_human_review",
            }
        )
    return rows


def exact_group_summary(groups: Iterable[JsonDict]) -> list[JsonDict]:
    """Keep concise duplicate-group evidence in JSON; full membership is in CSV."""
    return [
        {
            "group_id": group["group_id"],
            "pixel_sha256": group["pixel_sha256"],
            "member_count": group["member_count"],
            "splits": group["splits"],
            "classes": group["classes"],
            "cross_class": group["cross_class"],
            "train_test_leakage": group["train_test_leakage"],
        }
        for group in groups
    ]


def choose_exact_gallery_pairs(groups: Iterable[JsonDict]) -> list[JsonDict]:
    """Select one illustrative member pair from each exact-duplicate group."""
    pairs: list[JsonDict] = []
    for group in groups:
        members: list[ImageRecord] = group["members"]
        reference = members[0]
        comparison = next(
            (
                member
                for member in members[1:]
                if member.split != reference.split or member.class_name != reference.class_name
            ),
            members[1],
        )
        pairs.append(
            {
                "label": group["group_id"],
                "left": reference,
                "right": comparison,
                "detail": (
                    f"SHA-256 {group['pixel_sha256'][:12]}… | "
                    f"train/test={group['train_test_leakage']} | cross-class={group['cross_class']}"
                ),
            }
        )
    return pairs


def choose_near_gallery_pairs(candidates: Iterable[JsonDict]) -> list[JsonDict]:
    """Adapt near-candidate records for gallery rendering."""
    return [
        {
            "label": candidate["candidate_id"],
            "left": candidate["left"],
            "right": candidate["right"],
            "detail": (
                f"pHash distance={candidate['hamming_distance']} | "
                f"similarity={candidate['similarity']:.3f}"
            ),
        }
        for candidate in candidates
    ]


def save_figure(figure: Any, path: Path) -> None:
    """Save a PNG atomically so interrupted rendering does not leave a final partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    figure.tight_layout()
    figure.savefig(temporary_path, format="png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    temporary_path.replace(path)


def save_placeholder(path: Path, title: str, message: str) -> None:
    """Create a valid, informative PNG when a requested visualization has no data."""
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.axis("off")
    axis.set_title(title, fontweight="bold")
    axis.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    save_figure(figure, path)


def create_class_distribution_figure(distribution: JsonDict, path: Path) -> None:
    """Render grouped Training/Testing class counts."""
    training = {
        entry["class_name"]: entry["image_count"]
        for entry in distribution["splits"]["Training"]["classes"]
    }
    testing = {
        entry["class_name"]: entry["image_count"]
        for entry in distribution["splits"]["Testing"]["classes"]
    }
    classes = sorted(set(training) | set(testing), key=str.casefold)
    if not classes:
        save_placeholder(path, "Classification image counts", "No valid Training or Testing images found.")
        return

    positions = list(range(len(classes)))
    width = 0.38
    figure, axis = plt.subplots(figsize=(max(9, len(classes) * 1.5), 5))
    axis.bar(
        [position - width / 2 for position in positions],
        [training.get(class_name, 0) for class_name in classes],
        width,
        label="Training",
        color="#3178c6",
    )
    axis.bar(
        [position + width / 2 for position in positions],
        [testing.get(class_name, 0) for class_name in classes],
        width,
        label="Testing",
        color="#e6812f",
    )
    axis.set_xticks(positions, classes, rotation=25, ha="right")
    axis.set_ylabel("Image count")
    axis.set_title("Classification image counts by split and class", fontweight="bold")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, path)


def create_resolution_figure(records: Iterable[ImageRecord], path: Path) -> None:
    """Render width and height distributions for decoded images."""
    record_list = list(records)
    if not record_list:
        save_placeholder(path, "Image resolution distribution", "No successfully decoded images found.")
        return

    widths = [record.width for record in record_list]
    heights = [record.height for record in record_list]
    bins = min(30, max(5, int(math.sqrt(len(record_list)))))
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(widths, bins=bins, color="#3178c6", edgecolor="white")
    axes[0].set_title("Image widths")
    axes[0].set_xlabel("Pixels")
    axes[0].set_ylabel("Image count")
    axes[1].hist(heights, bins=bins, color="#e6812f", edgecolor="white")
    axes[1].set_title("Image heights")
    axes[1].set_xlabel("Pixels")
    axes[1].set_ylabel("Image count")
    figure.suptitle("Decoded image resolution distribution", fontweight="bold")
    save_figure(figure, path)


def create_file_size_figure(records: Iterable[ImageRecord], path: Path) -> None:
    """Render a logarithmic file-size distribution for decoded JPEG sources."""
    sizes_kib = [record.file_size_bytes / 1024 for record in records if record.file_size_bytes > 0]
    if not sizes_kib:
        save_placeholder(path, "JPEG file-size distribution", "No non-empty successfully decoded images found.")
        return

    bins = min(30, max(5, int(math.sqrt(len(sizes_kib)))))
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.hist(sizes_kib, bins=bins, color="#5e9e6f", edgecolor="white")
    axis.set_xscale("log")
    axis.set_xlabel("File size (KiB, logarithmic scale)")
    axis.set_ylabel("Image count")
    axis.set_title("JPEG file-size distribution", fontweight="bold")
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, path)


def render_gallery_image(axis: Any, record: ImageRecord) -> None:
    """Display a read-only thumbnail and label for a previously decoded source image."""
    try:
        with Image.open(record.path) as opened_image:
            opened_image.load()
            image = ImageOps.exif_transpose(opened_image).convert("RGB")
            image.thumbnail((420, 300))
            axis.imshow(image)
        axis.set_title(
            f"{record.split} / {record.class_name}\n{record.relative_path}",
            fontsize=8,
        )
    except Exception as exception:
        axis.text(0.5, 0.5, f"Thumbnail unavailable\n{exception.__class__.__name__}", ha="center", va="center")
        axis.set_title(record.relative_path, fontsize=8)
    axis.axis("off")


def create_pair_gallery(
    pairs: Iterable[JsonDict],
    path: Path,
    title: str,
    max_pairs: int,
) -> None:
    """Render a bounded two-column gallery for exact or near-duplicate review."""
    pair_list = list(pairs)[:max_pairs]
    if not pair_list:
        save_placeholder(path, title, "No candidate pairs were found.")
        return

    figure, axes = plt.subplots(len(pair_list), 2, figsize=(12, max(4, len(pair_list) * 4)))
    if len(pair_list) == 1:
        axes = [axes]
    for row_axes, pair in zip(axes, pair_list):
        render_gallery_image(row_axes[0], pair["left"])
        render_gallery_image(row_axes[1], pair["right"])
        row_axes[0].set_xlabel(f"{pair['label']}\n{pair['detail']}", fontsize=8)
    figure.suptitle(title, fontweight="bold", y=1.01)
    save_figure(figure, path)


def create_figures(
    records: list[ImageRecord],
    distribution: JsonDict,
    exact_groups: list[JsonDict],
    near_candidates: list[JsonDict],
    max_gallery_pairs: int,
    report: JsonDict,
) -> JsonDict:
    """Create the required clean, bounded PNG artifacts and record their paths."""
    figure_paths = {
        "class_distribution": FIGURES_DIR / "class_distribution.png",
        "resolution_distribution": FIGURES_DIR / "resolution_distribution.png",
        "file_size_distribution": FIGURES_DIR / "file_size_distribution.png",
        "exact_duplicates_gallery": FIGURES_DIR / "exact_duplicates_gallery.png",
        "near_duplicates_gallery": FIGURES_DIR / "near_duplicates_gallery.png",
    }
    generators = {
        "class_distribution": lambda: create_class_distribution_figure(
            distribution, figure_paths["class_distribution"]
        ),
        "resolution_distribution": lambda: create_resolution_figure(
            records, figure_paths["resolution_distribution"]
        ),
        "file_size_distribution": lambda: create_file_size_figure(
            records, figure_paths["file_size_distribution"]
        ),
        "exact_duplicates_gallery": lambda: create_pair_gallery(
            choose_exact_gallery_pairs(exact_groups),
            figure_paths["exact_duplicates_gallery"],
            "Exact duplicate review gallery",
            max_gallery_pairs,
        ),
        "near_duplicates_gallery": lambda: create_pair_gallery(
            choose_near_gallery_pairs(near_candidates),
            figure_paths["near_duplicates_gallery"],
            "Near-duplicate candidate review gallery",
            max_gallery_pairs,
        ),
    }

    generated: JsonDict = {}
    for name, generator in generators.items():
        try:
            generator()
            generated[name] = project_relative(figure_paths[name])
        except Exception as exception:
            add_error(
                report,
                "Generate visualization",
                figure_paths[name],
                f"Could not create {name}.",
                exception,
            )
    return generated


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[JsonDict]) -> None:
    """Write a CSV atomically outside the source tree."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def write_json(path: Path, report: JsonDict) -> None:
    """Write the final JSON report atomically outside the source tree."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, ensure_ascii=False, indent=2)
        report_file.write("\n")
    temporary_path.replace(path)


def build_report(args: argparse.Namespace, input_dir: Path) -> JsonDict:
    """Read source images, build all audit artifacts, and return the final report."""
    report: JsonDict = {
        "schema_version": "1.0",
        "generated_at_utc": utc_now(),
        "inputs": {
            "input_dir": project_relative(input_dir),
            "minimum_dimension": args.min_dimension,
            "maximum_decoded_pixels": args.max_pixels,
            "near_duplicate_hamming_threshold": args.near_distance_threshold,
            "max_near_pairs": args.max_near_pairs,
            "max_gallery_pairs": args.max_gallery_pairs,
        },
        "execution_scope": {
            "sagemaker_only": True,
            "expected_project_root": str(EXPECTED_SAGEMAKER_PROJECT_ROOT),
            "input_files_read_only": True,
            "s3_access_performed": False,
            "source_images_modified_or_deleted": False,
            "labels_modified": False,
            "splits_modified": False,
            "zip_extraction_performed": False,
            "model_training_performed": False,
        },
        "hash_methods": {
            "exact_duplicate": {
                "algorithm": "SHA-256",
                "definition": (
                    "SHA-256 over an EXIF-orientation-normalized decoded pixel stream, "
                    "including the hash version, image mode, width, and height."
                ),
                "version": PIXEL_HASH_VERSION,
            },
            "near_duplicate": {
                "algorithm": "pHash",
                "library": "ImageHash",
                "library_version": getattr(imagehash, "__version__", "unknown"),
                "hash_size": PHASH_SIZE,
                "highfreq_factor": PHASH_HIGHFREQ_FACTOR,
                "bit_length": PHASH_BITS,
                "hamming_distance_threshold": args.near_distance_threshold,
                "candidate_only": True,
                "candidate_search": (
                    "Eight-band pHash index; complete for Hamming distance up to 7 "
                    "when the configured candidate or comparison caps are not reached."
                ),
            },
        },
        "inventory": {},
        "quality": {},
        "class_distribution": {},
        "exact_duplicates": {},
        "near_duplicates": {},
        "outputs": {},
        "errors": [],
        "anomalies": [],
    }

    records, candidate_paths = scan_images(input_dir, args, report)
    report["quality"] = basic_quality_summary(records, args.min_dimension)
    report["quality"]["decode_or_hash_error_count"] = len(report["errors"])
    if report["quality"]["small_images"]["image_count"]:
        add_anomaly(
            report,
            "small_images_detected",
            "Some valid images are below the configured minimum dimension threshold.",
            file_count=report["quality"]["small_images"]["image_count"],
            minimum_dimension=args.min_dimension,
        )

    distribution = distribution_by_split(records, candidate_paths, input_dir)
    report["class_distribution"] = distribution

    exact_groups = exact_duplicate_groups(records)
    exact_rows = exact_duplicate_rows(exact_groups)
    exact_train_test_groups = sum(group["train_test_leakage"] for group in exact_groups)
    exact_cross_class_groups = sum(group["cross_class"] for group in exact_groups)
    report["exact_duplicates"] = {
        "group_count": len(exact_groups),
        "duplicate_image_count": len(exact_rows),
        "train_test_leakage_group_count": exact_train_test_groups,
        "cross_class_group_count": exact_cross_class_groups,
        "groups": exact_group_summary(exact_groups),
    }
    if exact_train_test_groups:
        add_anomaly(
            report,
            "exact_train_test_leakage",
            "Exact decoded-pixel duplicate groups span Training and Testing.",
            group_count=exact_train_test_groups,
        )
    if exact_cross_class_groups:
        add_anomaly(
            report,
            "exact_cross_class_duplicates",
            "Exact decoded-pixel duplicate groups span more than one class label.",
            group_count=exact_cross_class_groups,
        )

    near_candidates, near_truncated, comparison_count = find_near_duplicate_candidates(
        records,
        threshold=args.near_distance_threshold,
        max_pairs=args.max_near_pairs,
    )
    near_rows = near_duplicate_rows(near_candidates)
    report["near_duplicates"] = {
        "candidate_count": len(near_candidates),
        "candidate_search_complete": not near_truncated,
        "candidate_comparison_count": comparison_count,
        "comparison_limit": MAX_NEAR_COMPARISONS,
        "max_near_pairs": args.max_near_pairs,
        "train_test_candidate_count": sum(
            candidate["train_test_candidate"] for candidate in near_candidates
        ),
        "cross_class_candidate_count": sum(
            candidate["cross_class"] for candidate in near_candidates
        ),
    }
    if near_truncated:
        add_anomaly(
            report,
            "near_duplicate_candidates_truncated",
            "Near-duplicate candidate generation reached a safety cap; review output is incomplete.",
            max_pairs=args.max_near_pairs,
            max_comparisons=MAX_NEAR_COMPARISONS,
        )

    exact_fields = [
        "group_id",
        "pixel_sha256",
        "group_size",
        "path",
        "split",
        "class_name",
        "width",
        "height",
        "mode",
        "file_size_bytes",
        "cross_class",
        "train_test_leakage",
        "review_status",
    ]
    near_fields = [
        "candidate_id",
        "path_a",
        "split_a",
        "class_a",
        "width_a",
        "height_a",
        "mode_a",
        "pixel_sha256_a",
        "phash_a",
        "path_b",
        "split_b",
        "class_b",
        "width_b",
        "height_b",
        "mode_b",
        "pixel_sha256_b",
        "phash_b",
        "hamming_distance",
        "similarity",
        "cross_class",
        "train_test_candidate",
        "review_status",
    ]

    try:
        write_csv(EXACT_DUPLICATES_PATH, exact_fields, exact_rows)
        write_csv(NEAR_DUPLICATES_PATH, near_fields, near_rows)
        report["outputs"]["exact_duplicates_csv"] = project_relative(EXACT_DUPLICATES_PATH)
        report["outputs"]["near_duplicates_csv"] = project_relative(NEAR_DUPLICATES_PATH)
    except OSError as exception:
        add_error(
            report,
            "Write duplicate CSV outputs",
            REPORTS_DIR,
            "Could not write one or more duplicate-review CSV files.",
            exception,
        )

    report["outputs"]["figures"] = create_figures(
        records=records,
        distribution=distribution,
        exact_groups=exact_groups,
        near_candidates=near_candidates,
        max_gallery_pairs=args.max_gallery_pairs,
        report=report,
    )
    report["completed_at_utc"] = utc_now()
    return report


def print_terminal_summary(report: JsonDict) -> None:
    """Print a concise audit summary without printing image pixels or contents."""
    quality = report["quality"]
    exact = report["exact_duplicates"]
    near = report["near_duplicates"]
    print("NeuroScope AI Classification Quality Audit")
    print(f"JPEG candidates: {report['inventory'].get('jpeg_candidates', 0)}")
    print(f"Decoded images: {quality['decoded_images']}")
    print(f"Decode/hash errors: {quality['decode_or_hash_error_count']}")
    print(f"Small images: {quality['small_images']['image_count']}")
    print(
        "Exact duplicate groups: "
        f"{exact['group_count']} (train/test leakage groups: {exact['train_test_leakage_group_count']})"
    )
    print(
        "Near-duplicate candidates: "
        f"{near['candidate_count']} (complete search: {near['candidate_search_complete']})"
    )
    print(f"JSON report: {QUALITY_REPORT_PATH}")


def main(argv: list[str] | None = None) -> int:
    """Run the read-only SageMaker classification audit."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)

    try:
        ensure_sagemaker_runtime()
        input_dir = validate_arguments(args)
    except (RuntimeError, ValueError) as exception:
        LOGGER.error("Local safety check failed: %s", exception)
        return 2

    try:
        report = build_report(args, input_dir)
        write_json(QUALITY_REPORT_PATH, report)
    except OSError as exception:
        LOGGER.error("Could not write classification-quality outputs: %s", exception)
        return 2

    print_terminal_summary(report)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
