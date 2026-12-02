"""Centralized imports for the existing script modules used by Phase 15."""

from __future__ import annotations

import sys
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import generate_segmentation_eda as segmentation_eda  # noqa: E402
import phase12_final_segmentation_test as phase12_module  # noqa: E402
import phase13_segmentation_uncertainty as phase13_module  # noqa: E402
import phase14_segmentation_robustness as phase14_module  # noqa: E402
import segmentation_corruptions as corruption_module  # noqa: E402

__all__ = [
    "SCRIPTS_DIR",
    "segmentation_eda",
    "phase12_module",
    "phase13_module",
    "phase14_module",
    "corruption_module",
]
