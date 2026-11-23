#!/usr/bin/env python3
"""Inspect NeuroScope AI brain MRI dataset metadata stored in Amazon S3.

The script is intended for execution in AWS SageMaker JupyterLab with temporary
credentials supplied by the SageMaker execution IAM role. It performs only
read-only S3 operations:

* ListObjectsV2 through a paginator for the configured prefixes.
* GetObject only for BRISC README.md and review_summary.json text metadata.

MRI images, masks, and ZIP archives are never downloaded. No S3 object,
metadata, bucket setting, or access policy is created, modified, or deleted.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

import boto3
from botocore.exceptions import BotoCoreError, ClientError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUCKET = "aws-say3-dataset1"
DEFAULT_CLASSIFICATION_PREFIX = "brain-tumor-mri-4class/Brain Tumor(MRI)/"
DEFAULT_SEGMENTATION_PREFIX = "brain-tumor-mri-4class/brisc-mask-review/2026-11-21/"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "data_inspection.json"
S3_PAGE_SIZE = 1000
MAX_METADATA_BYTES = 5 * 1024 * 1024
ALLOWED_METADATA_FILENAMES = {"README.md", "review_summary.json"}
LOGGER = logging.getLogger("neuroscope.s3_inspection")

JsonDict = dict[str, Any]


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments without making any AWS calls."""
    parser = argparse.ArgumentParser(
        description=(
            "Read-only S3 metadata inspection for NeuroScope AI brain MRI datasets. "
            "Use this from SageMaker JupyterLab with an IAM execution role."
        )
    )
    parser.add_argument(
        "--bucket",
        default=DEFAULT_BUCKET,
        help=f"S3 bucket to inspect (default: {DEFAULT_BUCKET}).",
    )
    parser.add_argument(
        "--classification-prefix",
        default=DEFAULT_CLASSIFICATION_PREFIX,
        help="Classification dataset prefix to inspect.",
    )
    parser.add_argument(
        "--segmentation-prefix",
        default=DEFAULT_SEGMENTATION_PREFIX,
        help="BRISC segmentation-validation prefix to inspect.",
    )
    parser.add_argument(
        "--region",
        default=None,
        help=(
            "Optional AWS Region for the S3 client. Leave unset to use the "
            "SageMaker environment's standard boto3 region resolution."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"JSON report destination (default: {DEFAULT_REPORT_PATH}).",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Console log level (default: INFO).",
    )
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Send structured operational errors to the terminal, never to S3."""
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(levelname)s: %(message)s",
    )


def normalize_bucket(bucket: str) -> str:
    """Validate a non-empty bucket name locally."""
    normalized = bucket.strip()
    if not normalized:
        raise ValueError("S3 bucket name must not be empty.")
    return normalized


def normalize_prefix(prefix: str) -> str:
    """Normalize a non-empty S3 prefix while preserving internal spaces."""
    normalized = prefix.strip().lstrip("/")
    if not normalized:
        raise ValueError("S3 prefix must not be empty.")
    return normalized if normalized.endswith("/") else f"{normalized}/"


def utc_now() -> str:
    """Return an ISO-8601 timestamp with an explicit UTC designator."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def to_utc_timestamp(value: Any) -> str | None:
    """Convert a boto3 datetime value to a JSON-safe UTC timestamp."""
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def format_bytes(size_bytes: int) -> str:
    """Format a byte count for the console and JSON report."""
    if size_bytes < 1024:
        return f"{size_bytes} B"

    value = float(size_bytes)
    for unit in ("KiB", "MiB", "GiB", "TiB", "PiB"):
        value /= 1024
        if value < 1024 or unit == "PiB":
            return f"{value:.2f} {unit}"
    return f"{size_bytes} B"


def extension_for_key(key: str) -> str:
    """Return a normalized extension, preserving common compound extensions."""
    filename = PurePosixPath(key).name.lower()
    for extension in (".nii.gz", ".tar.gz", ".tar.bz2", ".tar.xz"):
        if filename.endswith(extension):
            return extension

    suffix = PurePosixPath(filename).suffix.lower()
    return suffix or "[no_extension]"


def relative_key(key: str, prefix: str) -> str:
    """Return an object key relative to the inspected prefix."""
    if key.startswith(prefix):
        return key[len(prefix) :]
    return key


def object_record(source: Mapping[str, Any], prefix: str) -> JsonDict:
    """Convert the S3 object metadata returned by ListObjectsV2 to JSON-safe data."""
    key = str(source.get("Key", ""))
    size_bytes = int(source.get("Size", 0) or 0)
    return {
        "key": key,
        "relative_key": relative_key(key, prefix),
        "size_bytes": size_bytes,
        "extension": extension_for_key(key),
        "last_modified_utc": to_utc_timestamp(source.get("LastModified")),
        "storage_class": source.get("StorageClass", "STANDARD"),
        "is_directory_marker": key.endswith("/"),
    }


def public_file_record(record: Mapping[str, Any]) -> JsonDict:
    """Return an object listing suitable for inclusion in the JSON report."""
    size_bytes = int(record["size_bytes"])
    return {
        "key": record["key"],
        "relative_key": record["relative_key"],
        "size_bytes": size_bytes,
        "size_human_readable": format_bytes(size_bytes),
        "extension": record["extension"],
        "last_modified_utc": record["last_modified_utc"],
        "storage_class": record["storage_class"],
    }


def empty_file_statistics() -> JsonDict:
    """Create a mutable counter for file count, bytes, and extension distribution."""
    return {
        "file_count": 0,
        "total_size_bytes": 0,
        "extensions": {},
    }


def add_file_to_statistics(statistics: JsonDict, record: Mapping[str, Any]) -> None:
    """Add a listed non-directory object to a file statistics counter."""
    size_bytes = int(record["size_bytes"])
    extension = str(record["extension"])
    statistics["file_count"] += 1
    statistics["total_size_bytes"] += size_bytes

    extension_statistics = statistics["extensions"].setdefault(
        extension,
        {"file_count": 0, "total_size_bytes": 0},
    )
    extension_statistics["file_count"] += 1
    extension_statistics["total_size_bytes"] += size_bytes


def finalize_file_statistics(statistics: Mapping[str, Any]) -> JsonDict:
    """Convert mutable file counters to a stable, JSON-ready summary."""
    extension_distribution = []
    for extension, values in statistics["extensions"].items():
        size_bytes = int(values["total_size_bytes"])
        extension_distribution.append(
            {
                "extension": extension,
                "file_count": int(values["file_count"]),
                "total_size_bytes": size_bytes,
                "total_size_human_readable": format_bytes(size_bytes),
            }
        )

    extension_distribution.sort(
        key=lambda item: (-item["file_count"], item["extension"])
    )
    total_size_bytes = int(statistics["total_size_bytes"])
    return {
        "file_count": int(statistics["file_count"]),
        "total_size_bytes": total_size_bytes,
        "total_size_human_readable": format_bytes(total_size_bytes),
        "extension_distribution": extension_distribution,
    }


def summarize_objects(records: Iterable[Mapping[str, Any]]) -> JsonDict:
    """Summarize all listed objects, excluding zero-byte directory markers from files."""
    record_list = list(records)
    files = [record for record in record_list if not record["is_directory_marker"]]
    statistics = empty_file_statistics()
    for record in files:
        add_file_to_statistics(statistics, record)

    summary = finalize_file_statistics(statistics)
    summary["object_count"] = len(record_list)
    summary["directory_marker_count"] = len(record_list) - len(files)
    return summary


def summarize_files(records: Iterable[Mapping[str, Any]]) -> JsonDict:
    """Summarize an already filtered file collection."""
    statistics = empty_file_statistics()
    for record in records:
        add_file_to_statistics(statistics, record)
    return finalize_file_statistics(statistics)


def build_path_composition(records: Iterable[Mapping[str, Any]]) -> list[JsonDict]:
    """Aggregate files by every parent path below an inspected S3 prefix."""
    statistics_by_path: dict[str, JsonDict] = {}

    for record in records:
        key_parts = [
            part for part in str(record["relative_key"]).strip("/").split("/") if part
        ]
        if not key_parts:
            continue

        paths = ["."]
        paths.extend("/".join(key_parts[:depth]) for depth in range(1, len(key_parts)))
        for path in paths:
            statistics = statistics_by_path.setdefault(path, empty_file_statistics())
            add_file_to_statistics(statistics, record)

    composition = []
    for path, statistics in statistics_by_path.items():
        composition.append({"relative_path": path, **finalize_file_statistics(statistics)})
    return sorted(composition, key=lambda item: item["relative_path"])


def exception_details(exception: Exception) -> JsonDict:
    """Extract non-secret diagnostic fields from boto3 and generic exceptions."""
    details: JsonDict = {
        "error_type": exception.__class__.__name__,
        "message": str(exception),
    }
    if isinstance(exception, ClientError):
        error = exception.response.get("Error", {})
        metadata = exception.response.get("ResponseMetadata", {})
        details["aws_error_code"] = error.get("Code")
        details["request_id"] = metadata.get("RequestId")
    return details


def add_error(
    report: JsonDict,
    dataset: str,
    operation: str,
    exception: Exception,
) -> JsonDict:
    """Log a failed read-only operation and preserve its details in the report."""
    details = {
        "dataset": dataset,
        "operation": operation,
        **exception_details(exception),
    }
    report["errors"].append(details)
    LOGGER.error(
        "%s failed for %s [%s]: %s",
        operation,
        dataset,
        details["error_type"],
        details["message"],
    )
    return details


def add_anomaly(result: JsonDict, code: str, message: str, **details: Any) -> None:
    """Record a non-fatal condition that needs researcher review."""
    anomaly: JsonDict = {"code": code, "message": message}
    if details:
        anomaly["details"] = details
    result["anomalies"].append(anomaly)


def new_dataset_result(name: str, prefix: str) -> JsonDict:
    """Create the common report shape used for both dataset prefixes."""
    return {
        "name": name,
        "prefix": prefix,
        "access": {
            "status": "not_started",
            "listing_complete": False,
            "pages_scanned": 0,
            "objects_listed": 0,
        },
        "summary": None,
        "path_composition": [],
        "anomalies": [],
    }


def inspect_prefix(
    s3_client: Any,
    bucket: str,
    name: str,
    prefix: str,
    report: JsonDict,
) -> tuple[JsonDict, list[JsonDict]]:
    """List every object under a prefix using ListObjectsV2 pagination only."""
    result = new_dataset_result(name, prefix)
    records: list[JsonDict] = []
    pages_scanned = 0
    listing_exception: Exception | None = None

    try:
        paginator = s3_client.get_paginator("list_objects_v2")
        page_iterator = paginator.paginate(
            Bucket=bucket,
            Prefix=prefix,
            PaginationConfig={"PageSize": S3_PAGE_SIZE},
        )
        for page in page_iterator:
            pages_scanned += 1
            for source in page.get("Contents", []):
                records.append(object_record(source, prefix))
    except (ClientError, BotoCoreError) as exception:
        listing_exception = exception
    except Exception as exception:  # Preserve unexpected failures in the report.
        listing_exception = exception

    if listing_exception is None:
        status = "success"
        listing_complete = True
    elif pages_scanned:
        status = "partial"
        listing_complete = False
        add_error(report, name, "ListObjectsV2 pagination", listing_exception)
        add_anomaly(
            result,
            "incomplete_listing",
            "Object pagination stopped before the prefix could be fully inspected.",
            pages_scanned=pages_scanned,
        )
    else:
        status = "failed"
        listing_complete = False
        add_error(report, name, "ListObjectsV2 access check", listing_exception)
        add_anomaly(
            result,
            "prefix_access_failed",
            "The prefix could not be listed. Counts and structure are unavailable.",
        )

    result["access"] = {
        "status": status,
        "listing_complete": listing_complete,
        "pages_scanned": pages_scanned,
        "objects_listed": len(records),
        "operation": "ListObjectsV2",
    }
    result["summary"] = summarize_objects(records)

    files = [record for record in records if not record["is_directory_marker"]]
    result["path_composition"] = build_path_composition(files)

    if listing_complete and not files:
        add_anomaly(
            result,
            "no_files_found",
            "The prefix was accessible but did not contain any non-directory objects.",
        )

    return result, files


def build_classification_structure(
    records: Iterable[Mapping[str, Any]],
    listing_complete: bool,
    result: JsonDict,
) -> JsonDict:
    """Describe Training/Testing folders and direct class folders without reading images."""
    top_level_groups: dict[str, list[Mapping[str, Any]]] = {}
    root_files: list[Mapping[str, Any]] = []

    for record in records:
        parts = [
            part for part in str(record["relative_key"]).strip("/").split("/") if part
        ]
        if len(parts) < 2:
            root_files.append(record)
            continue
        top_level_groups.setdefault(parts[0], []).append(record)

    top_level_paths = [
        {"name": name, **summarize_files(group)}
        for name, group in top_level_groups.items()
    ]
    top_level_paths.sort(key=lambda item: item["name"].casefold())

    expected_splits: list[JsonDict] = []
    matched_top_levels: set[str] = set()
    for expected_name in ("Training", "Testing"):
        matching_names = [
            name
            for name in top_level_groups
            if name.casefold() == expected_name.casefold()
        ]
        split_records = [
            record
            for name in matching_names
            for record in top_level_groups[name]
        ]
        matched_top_levels.update(matching_names)

        class_groups: dict[str, list[Mapping[str, Any]]] = {}
        direct_files = 0
        for record in split_records:
            parts = [
                part
                for part in str(record["relative_key"]).strip("/").split("/")
                if part
            ]
            if len(parts) < 3:
                direct_files += 1
            else:
                class_groups.setdefault(parts[1], []).append(record)

        class_folders = [
            {"name": class_name, **summarize_files(group)}
            for class_name, group in class_groups.items()
        ]
        class_folders.sort(key=lambda item: item["name"].casefold())
        expected_splits.append(
            {
                "expected_name": expected_name,
                "present": bool(matching_names),
                "matched_top_level_paths": sorted(matching_names),
                "direct_file_count": direct_files,
                "class_folders": class_folders,
                **summarize_files(split_records),
            }
        )

        if listing_complete and not matching_names:
            add_anomaly(
                result,
                "missing_expected_split",
                f"Expected classification split '{expected_name}' was not found.",
                expected_split=expected_name,
            )

    unexpected_top_levels = [
        {"name": name, **summarize_files(group)}
        for name, group in top_level_groups.items()
        if name not in matched_top_levels
    ]
    unexpected_top_levels.sort(key=lambda item: item["name"].casefold())

    if listing_complete and root_files:
        add_anomaly(
            result,
            "root_level_classification_files",
            "Files were found directly under the classification prefix instead of Training/Testing.",
            file_count=len(root_files),
        )
    if listing_complete and unexpected_top_levels:
        add_anomaly(
            result,
            "unexpected_classification_top_level_paths",
            "Top-level paths other than Training/Testing were found in the classification prefix.",
            paths=[entry["name"] for entry in unexpected_top_levels],
        )

    return {
        "listing_complete": listing_complete,
        "top_level_paths": top_level_paths,
        "root_level_files": summarize_files(root_files),
        "expected_splits": expected_splits,
        "unexpected_top_level_paths": unexpected_top_levels,
    }


def metadata_candidates(
    records: Iterable[Mapping[str, Any]],
    prefix: str,
    filename: str,
) -> tuple[Mapping[str, Any] | None, list[Mapping[str, Any]]]:
    """Select a BRISC metadata object, preferring the exact prefix root path."""
    expected_key = f"{prefix}{filename}"
    record_list = list(records)
    exact = [record for record in record_list if record["key"] == expected_key]
    matching_name = [
        record
        for record in record_list
        if PurePosixPath(str(record["key"])).name == filename
    ]
    case_insensitive = [
        record
        for record in record_list
        if PurePosixPath(str(record["key"])).name.casefold() == filename.casefold()
    ]

    candidates_by_key: dict[str, Mapping[str, Any]] = {}
    for candidate in exact + matching_name + case_insensitive:
        candidates_by_key.setdefault(str(candidate["key"]), candidate)

    candidates = sorted(
        candidates_by_key.values(),
        key=lambda candidate: (
            0 if candidate["key"] == expected_key else 1,
            str(candidate["key"]),
        ),
    )
    selected = candidates[0] if candidates else None
    return selected, candidates


def read_metadata_file(
    s3_client: Any,
    bucket: str,
    prefix: str,
    records: Iterable[Mapping[str, Any]],
    filename: str,
    listing_complete: bool,
    report: JsonDict,
    dataset_result: JsonDict,
) -> JsonDict:
    """Read one small allowed text metadata object, never image or ZIP content."""
    if filename not in ALLOWED_METADATA_FILENAMES:
        raise ValueError(f"Metadata filename is not allowlisted: {filename}")

    selected, candidates = metadata_candidates(records, prefix, filename)
    metadata: JsonDict = {
        "filename": filename,
        "status": "not_inspected",
        "candidates": [public_file_record(candidate) for candidate in candidates],
        "selected_key": selected["key"] if selected else None,
    }

    if selected is None:
        if listing_complete:
            metadata["status"] = "missing"
            add_anomaly(
                dataset_result,
                "required_metadata_missing",
                f"Expected BRISC metadata file '{filename}' was not found.",
                filename=filename,
            )
        else:
            metadata["status"] = "not_determined"
        return metadata

    if len(candidates) > 1:
        add_anomaly(
            dataset_result,
            "ambiguous_metadata_candidates",
            f"Multiple objects named '{filename}' were found; the first preferred candidate was read.",
            filename=filename,
            candidate_keys=[candidate["key"] for candidate in candidates],
        )

    listed_size = int(selected["size_bytes"])
    metadata["listed_size_bytes"] = listed_size
    metadata["listed_size_human_readable"] = format_bytes(listed_size)
    if listed_size > MAX_METADATA_BYTES:
        metadata["status"] = "skipped_oversize"
        add_anomaly(
            dataset_result,
            "metadata_file_exceeds_safety_limit",
            f"'{filename}' exceeds the {format_bytes(MAX_METADATA_BYTES)} metadata safety limit.",
            filename=filename,
            listed_size_bytes=listed_size,
        )
        return metadata

    try:
        response = s3_client.get_object(Bucket=bucket, Key=selected["key"])
        content_length = int(response.get("ContentLength", listed_size) or 0)
        metadata["content_length_bytes"] = content_length
        metadata["content_type"] = response.get("ContentType")

        body = response["Body"]
        if content_length > MAX_METADATA_BYTES:
            body.close()
            metadata["status"] = "skipped_oversize"
            add_anomaly(
                dataset_result,
                "metadata_file_exceeds_safety_limit",
                f"'{filename}' exceeds the {format_bytes(MAX_METADATA_BYTES)} metadata safety limit.",
                filename=filename,
                content_length_bytes=content_length,
            )
            return metadata

        try:
            payload = body.read(MAX_METADATA_BYTES + 1)
        finally:
            body.close()
    except (ClientError, BotoCoreError) as exception:
        metadata["status"] = "read_failed"
        metadata["error"] = add_error(
            report,
            "segmentation_validation",
            f"GetObject for {filename}",
            exception,
        )
        return metadata
    except Exception as exception:  # Preserve unexpected metadata-read failures.
        metadata["status"] = "read_failed"
        metadata["error"] = add_error(
            report,
            "segmentation_validation",
            f"GetObject for {filename}",
            exception,
        )
        return metadata

    if len(payload) > MAX_METADATA_BYTES:
        metadata["status"] = "skipped_oversize"
        add_anomaly(
            dataset_result,
            "metadata_file_exceeds_safety_limit",
            f"'{filename}' exceeded the metadata safety limit while being read.",
            filename=filename,
        )
        return metadata

    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exception:
        metadata["status"] = "decode_failed"
        metadata["error"] = add_error(
            report,
            "segmentation_validation",
            f"UTF-8 decoding for {filename}",
            exception,
        )
        return metadata

    metadata["bytes_read"] = len(payload)
    metadata["status"] = "read"
    if filename == "README.md":
        metadata["line_count"] = len(text.splitlines())
        metadata["content"] = text
        return metadata

    try:
        parsed_json = json.loads(text)
    except json.JSONDecodeError as exception:
        metadata["status"] = "invalid_json"
        metadata["raw_text"] = text
        metadata["error"] = add_error(
            report,
            "segmentation_validation",
            "Parsing review_summary.json",
            exception,
        )
        return metadata

    metadata["parsed_json"] = parsed_json
    if not isinstance(parsed_json, dict):
        add_anomaly(
            dataset_result,
            "unexpected_review_summary_shape",
            "review_summary.json was valid JSON but was not a JSON object.",
            python_type=type(parsed_json).__name__,
        )
    return metadata


def build_validation_package(
    s3_client: Any | None,
    bucket: str,
    prefix: str,
    records: Iterable[Mapping[str, Any]],
    listing_complete: bool,
    report: JsonDict,
    dataset_result: JsonDict,
) -> JsonDict:
    """Build BRISC package inventory and read the two allowlisted metadata files."""
    record_list = list(records)
    file_list = sorted(
        (public_file_record(record) for record in record_list),
        key=lambda item: item["key"],
    )
    package: JsonDict = {
        "listing_complete": listing_complete,
        "file_list": file_list,
        **summarize_files(record_list),
        "metadata_files": {},
    }

    if s3_client is None:
        package["metadata_files"] = {
            filename: {
                "filename": filename,
                "status": "not_inspected",
                "reason": "The S3 client could not be created.",
            }
            for filename in sorted(ALLOWED_METADATA_FILENAMES)
        }
        return package

    for filename in sorted(ALLOWED_METADATA_FILENAMES):
        package["metadata_files"][filename] = read_metadata_file(
            s3_client=s3_client,
            bucket=bucket,
            prefix=prefix,
            records=record_list,
            filename=filename,
            listing_complete=listing_complete,
            report=report,
            dataset_result=dataset_result,
        )
    return package


def collect_anomalies(datasets: Mapping[str, Mapping[str, Any]]) -> list[JsonDict]:
    """Provide one top-level, dataset-labelled view of all non-fatal findings."""
    anomalies: list[JsonDict] = []
    for dataset_name, dataset in datasets.items():
        for anomaly in dataset.get("anomalies", []):
            anomalies.append({"dataset": dataset_name, **anomaly})
    return anomalies


def create_report(args: argparse.Namespace) -> JsonDict:
    """Run the complete read-only inspection and return a JSON-serializable report."""
    bucket = normalize_bucket(args.bucket)
    classification_prefix = normalize_prefix(args.classification_prefix)
    segmentation_prefix = normalize_prefix(args.segmentation_prefix)

    report: JsonDict = {
        "schema_version": "1.0",
        "generated_at_utc": utc_now(),
        "inputs": {
            "bucket": bucket,
            "classification_prefix": classification_prefix,
            "segmentation_prefix": segmentation_prefix,
            "region": args.region,
        },
        "inspection_scope": {
            "read_only": True,
            "s3_listing_operation": "ListObjectsV2 with paginator",
            "metadata_get_object_allowlist": sorted(ALLOWED_METADATA_FILENAMES),
            "mri_image_downloaded": False,
            "zip_archive_downloaded": False,
            "s3_write_or_delete_operation_performed": False,
            "credential_expectation": (
                "Run in SageMaker JupyterLab using the execution IAM role; "
                "no AWS access key, secret key, session token, or local profile is configured by this script."
            ),
        },
        "limitations": [
            "Object listings and metadata cannot establish patient-level independence because patient IDs are not inspected or inferred.",
            "MRI image pixels are not read, so this inspection does not independently verify duplicate-image groups.",
            "MRI images and masks are not read, so this inspection does not independently verify image-mask pairing quality.",
            "Counts and sizes reflect the S3 listing available to the execution role at the time of inspection.",
        ],
        "datasets": {},
        "errors": [],
        "anomalies": [],
    }

    s3_client: Any | None = None
    try:
        # Deliberately use boto3's normal SageMaker role resolution. No profile,
        # access key, secret key, or token is accepted or embedded in this code.
        session = boto3.Session()
        s3_client = session.client("s3", region_name=args.region)
    except Exception as exception:
        add_error(report, "connection", "Create S3 client", exception)

    if s3_client is None:
        classification = new_dataset_result("classification", classification_prefix)
        segmentation = new_dataset_result("segmentation_validation", segmentation_prefix)
        for result in (classification, segmentation):
            result["access"]["status"] = "not_started"
            add_anomaly(
                result,
                "inspection_not_started",
                "The S3 client could not be created, so the prefix was not inspected.",
            )
        classification["training_testing_structure"] = {
            "listing_complete": False,
            "status": "not_inspected",
        }
        segmentation["validation_package"] = build_validation_package(
            s3_client=None,
            bucket=bucket,
            prefix=segmentation_prefix,
            records=[],
            listing_complete=False,
            report=report,
            dataset_result=segmentation,
        )
    else:
        classification, classification_files = inspect_prefix(
            s3_client=s3_client,
            bucket=bucket,
            name="classification",
            prefix=classification_prefix,
            report=report,
        )
        classification["training_testing_structure"] = build_classification_structure(
            records=classification_files,
            listing_complete=classification["access"]["listing_complete"],
            result=classification,
        )

        segmentation, segmentation_files = inspect_prefix(
            s3_client=s3_client,
            bucket=bucket,
            name="segmentation_validation",
            prefix=segmentation_prefix,
            report=report,
        )
        segmentation["validation_package"] = build_validation_package(
            s3_client=s3_client,
            bucket=bucket,
            prefix=segmentation_prefix,
            records=segmentation_files,
            listing_complete=segmentation["access"]["listing_complete"],
            report=report,
            dataset_result=segmentation,
        )

    report["datasets"] = {
        "classification": classification,
        "segmentation_validation": segmentation,
    }
    report["anomalies"] = collect_anomalies(report["datasets"])
    report["completed_at_utc"] = utc_now()
    return report


def write_report(report: Mapping[str, Any], output_path: Path) -> Path:
    """Write the local report atomically after all S3 inspection work finishes."""
    destination = output_path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp")
    with temporary.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, ensure_ascii=False, indent=2)
        report_file.write("\n")
    temporary.replace(destination)
    return destination


def print_dataset_summary(label: str, dataset: Mapping[str, Any]) -> None:
    """Print an intentionally compact terminal view of one dataset inspection."""
    access = dataset["access"]
    summary = dataset["summary"]
    print(f"\n{label}")
    print(f"  Prefix: {dataset['prefix']}")
    print(
        "  Access: "
        f"{access['status']} "
        f"(pages={access['pages_scanned']}, objects={access['objects_listed']}, "
        f"complete={access['listing_complete']})"
    )
    if summary is None:
        return

    print(
        f"  Files: {summary['file_count']} | "
        f"Size: {summary['total_size_human_readable']} "
        f"({summary['total_size_bytes']} bytes)"
    )
    if summary["directory_marker_count"]:
        print(f"  Directory markers: {summary['directory_marker_count']}")

    extensions = summary["extension_distribution"]
    if extensions:
        print("  Extensions:")
        for item in extensions[:10]:
            print(
                f"    {item['extension']}: {item['file_count']} files, "
                f"{item['total_size_human_readable']}"
            )
        if len(extensions) > 10:
            print(f"    ... {len(extensions) - 10} more extension types")


def print_terminal_summary(report: Mapping[str, Any], report_path: Path) -> None:
    """Print primary results without exposing metadata file bodies in the terminal."""
    print("NeuroScope AI S3 Dataset Inspection")
    print(f"Bucket: {report['inputs']['bucket']}")
    print("Mode: read-only metadata inspection; MRI images and ZIP archives were not downloaded.")

    datasets = report["datasets"]
    print_dataset_summary("Classification dataset", datasets["classification"])
    print_dataset_summary("Segmentation validation dataset", datasets["segmentation_validation"])

    training_testing = datasets["classification"].get("training_testing_structure", {})
    if training_testing.get("status") != "not_inspected":
        print("\nClassification Training/Testing structure:")
        for split in training_testing.get("expected_splits", []):
            print(
                f"  {split['expected_name']}: present={split['present']}, "
                f"files={split['file_count']}, classes={len(split['class_folders'])}"
            )

    package = datasets["segmentation_validation"].get("validation_package", {})
    if package:
        print("\nBRISC validation package:")
        print(
            f"  Files listed: {package.get('file_count', 0)} | "
            f"Size: {package.get('total_size_human_readable', 'n/a')}"
        )
        for filename, metadata in package.get("metadata_files", {}).items():
            print(f"  {filename}: {metadata['status']}")

    if report["anomalies"]:
        print(f"\nAnomalies requiring review: {len(report['anomalies'])}")
        for anomaly in report["anomalies"][:10]:
            print(f"  [{anomaly['dataset']}] {anomaly['code']}: {anomaly['message']}")
        if len(report["anomalies"]) > 10:
            print(f"  ... {len(report['anomalies']) - 10} more anomalies in the JSON report")

    if report["errors"]:
        print(f"\nErrors: {len(report['errors'])}")
        for error in report["errors"]:
            print(
                f"  [{error['dataset']}] {error['operation']}: "
                f"{error['error_type']} - {error['message']}"
            )

    print(f"\nJSON report: {report_path}")


def main(argv: list[str] | None = None) -> int:
    """Run the read-only inspection only when this module is executed directly."""
    args = parse_arguments(argv)
    configure_logging(args.log_level)

    try:
        report = create_report(args)
    except ValueError as exception:
        LOGGER.error("Invalid local configuration: %s", exception)
        return 2

    try:
        report_path = write_report(report, args.output)
    except OSError as exception:
        LOGGER.error("Could not write the local JSON report: %s", exception)
        return 2

    print_terminal_summary(report, report_path)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
