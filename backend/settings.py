"""Environment-driven, non-secret Phase 15 runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


DEFAULT_MAX_UPLOAD_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_IMAGE_PIXELS = 50_000_000
DEFAULT_MAX_SAMPLE_PAGE_SIZE = 100
DEFAULT_DEVICE = "auto"


@dataclass(frozen=True)
class BackendSettings:
    """Paths and bounded runtime controls for the read-only API.

    The defaults follow the existing Phase 12--14 script conventions.  The
    service never discovers arbitrary files recursively; every research bundle
    is named explicitly here.
    """

    project_root: Path
    final_model_config: Path
    manifest_dir: Path
    pairs_dir: Path
    phase12_output_dir: Path
    phase13_output_dir: Path
    phase14_output_dir: Path
    device: str = DEFAULT_DEVICE
    batch_size: int = 1
    num_workers: int = 0
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS
    max_sample_page_size: int = DEFAULT_MAX_SAMPLE_PAGE_SIZE

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> "BackendSettings":
        root = (project_root or Path(__file__).resolve().parents[1]).expanduser().resolve()
        segmentation = root / "reports" / "segmentation"

        def path_value(name: str, default: Path) -> Path:
            raw = os.environ.get(name)
            if raw is None or not raw.strip():
                return default
            candidate = Path(raw).expanduser()
            return candidate if candidate.is_absolute() else root / candidate

        def positive_int(name: str, default: int) -> int:
            raw = os.environ.get(name)
            if raw is None or not raw.strip():
                return default
            try:
                value = int(raw)
            except ValueError:
                return default
            return value if value > 0 else default

        device = os.environ.get("NEUROSCOPE_PHASE15_DEVICE", DEFAULT_DEVICE).strip().lower()
        if device not in {"auto", "cpu", "cuda"}:
            device = DEFAULT_DEVICE
        batch_size = positive_int("NEUROSCOPE_PHASE15_BATCH_SIZE", 1)
        try:
            configured_workers = int(os.environ.get("NEUROSCOPE_PHASE15_NUM_WORKERS", "0"))
        except ValueError:
            configured_workers = 0
        num_workers = max(0, configured_workers)
        return cls(
            project_root=root,
            final_model_config=path_value(
                "NEUROSCOPE_PHASE15_FINAL_MODEL_CONFIG",
                segmentation / "final_selection" / "final_selection_v1" / "final_model_config.json",
            ),
            manifest_dir=path_value(
                "NEUROSCOPE_PHASE15_MANIFEST_DIR",
                segmentation / "final_manifest_v1",
            ),
            pairs_dir=path_value(
                "NEUROSCOPE_PHASE15_PAIRS_DIR",
                root / "data" / "processed" / "segmentation" / "pairs",
            ),
            phase12_output_dir=path_value(
                "NEUROSCOPE_PHASE15_PHASE12_OUTPUT_DIR",
                segmentation / "final_test_evaluation" / "final_test_evaluation_v1",
            ),
            phase13_output_dir=path_value(
                "NEUROSCOPE_PHASE15_PHASE13_OUTPUT_DIR",
                segmentation / "uncertainty_analysis" / "uncertainty_analysis_v1",
            ),
            phase14_output_dir=path_value(
                "NEUROSCOPE_PHASE15_PHASE14_OUTPUT_DIR",
                segmentation / "robustness_analysis" / "robustness_analysis_v1",
            ),
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            max_upload_bytes=positive_int("NEUROSCOPE_PHASE15_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES),
            max_image_pixels=positive_int("NEUROSCOPE_PHASE15_MAX_IMAGE_PIXELS", DEFAULT_MAX_IMAGE_PIXELS),
            max_sample_page_size=positive_int("NEUROSCOPE_PHASE15_MAX_SAMPLE_PAGE_SIZE", DEFAULT_MAX_SAMPLE_PAGE_SIZE),
        )

    def display_path(self, path: Path) -> str:
        """Return a project-relative path without exposing host filesystem roots."""
        candidate = Path(path).resolve()
        try:
            return candidate.relative_to(self.project_root.resolve()).as_posix()
        except ValueError:
            return f"configured/{candidate.name}"

    def as_public_preprocessing(self) -> dict[str, object]:
        return {
            "image_mode": "grayscale",
            "image_intensity_range": [0.0, 1.0],
            "image_resize": {
                "size": [256, 256],
                "interpolation": "bilinear",
                "antialias": True,
            },
            "mask_resize": {
                "size": [256, 256],
                "interpolation": "nearest_neighbor",
            },
            "augmentation": False,
            "threshold": 0.50,
            "source": "Phase 12 FinalTestSegmentationDataset and run_test_inference contract",
        }

    def public_paths(self) -> Mapping[str, str]:
        return {
            "final_model_config": self.display_path(self.final_model_config),
            "manifest_directory": self.display_path(self.manifest_dir),
            "phase12_bundle": self.display_path(self.phase12_output_dir),
            "phase13_bundle": self.display_path(self.phase13_output_dir),
            "phase14_bundle": self.display_path(self.phase14_output_dir),
        }
