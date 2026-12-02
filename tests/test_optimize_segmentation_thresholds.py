import base64
import re
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import optimize_segmentation_thresholds as optimization
import train_segmentation_unet_baseline as baseline


class ThresholdMetricTests(unittest.TestCase):
    """Exercise the threshold-specific rules without CUDA or model artifacts."""

    def test_explicit_threshold_matches_authoritative_half_threshold_metric(self) -> None:
        probability = np.asarray([[0.1, 0.5], [0.9, 0.0]], dtype=np.float32)
        target = np.asarray([[False, True], [True, False]])
        current = optimization._threshold_metric(probability, target, 0.5)
        reference = baseline.per_image_metrics(
            torch.from_numpy(probability[None, None]),
            torch.from_numpy(target.astype(np.float32)[None, None]),
        )[0]
        for field in ("dice", "iou", "precision", "recall", "specificity", "pixel_accuracy"):
            self.assertAlmostEqual(current[field], reference[field], places=12)
        self.assertEqual(current["empty_prediction"], reference["empty_prediction"])
        self.assertEqual(current["predicted_foreground_pixels"], reference["predicted_foreground_pixels"])

    def test_candidate_tie_rule_is_deterministic(self) -> None:
        rows = [
            {"threshold": 0.40, "mean_dice": 0.8},
            {"threshold": 0.60, "mean_dice": 0.8},
            {"threshold": 0.50, "mean_dice": 0.79},
        ]
        selected = optimization._select_candidate_row(rows, "highest_mean_dice")
        self.assertEqual(selected["threshold"], 0.40)


class StandaloneHtmlTests(unittest.TestCase):
    """Confirm generated image assets are directly embedded and sidecars remain."""

    def test_report_embeds_png_assets_and_preserves_svg_sidecars(self) -> None:
        figure_stems = (
            "threshold_mean_dice",
            "threshold_mean_iou",
            "threshold_class_macro_dice",
            "threshold_worst_class_dice",
            "threshold_glioma_dice",
            "threshold_class_dice_gap",
            "threshold_empty_prediction_rate",
            "threshold_precision_recall",
            "precision_recall_tradeoff",
            "threshold_class_dice_heatmap",
            "threshold_size_dice_heatmap",
            "mean_dice_vs_class_dice_gap_pareto",
            "s03_vs_s06_threshold_performance",
            "threshold_baseline_candidate_improvement",
            "classwise_improvement_comparison",
            "per_image_dice_improvement_distribution",
            "paired_bootstrap_confidence_intervals",
        )
        gallery_stems = (
            "threshold_mask_gallery_s03",
            "threshold_overlay_gallery_s03",
            "threshold_mask_gallery_s06",
            "threshold_overlay_gallery_s06",
            "glioma_improvement_gallery",
            "improved_cases_gallery",
            "degraded_cases_gallery",
            "empty_prediction_recovery_gallery",
        )
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "figures").mkdir()
            (root / "galleries").mkdir()
            figure_paths = []
            for index, stem in enumerate(figure_stems):
                png = root / "figures" / f"{stem}.png"
                svg = root / "figures" / f"{stem}.svg"
                Image.new("RGB", (4, 4), color=(index + 1, 20, 40)).save(png, format="PNG")
                svg.write_text("<svg>sidecar</svg>", encoding="utf-8")
                figure_paths.extend((f"figures/{png.name}", f"figures/{svg.name}"))
            gallery_paths = []
            for index, stem in enumerate(gallery_stems):
                png = root / "galleries" / f"{stem}.png"
                Image.new("RGB", (4, 4), color=(40, index + 1, 20)).save(png, format="PNG")
                gallery_paths.append(f"galleries/{png.name}")
            page = optimization.render_report(
                {
                    "validation_evidence": {"sample_count": 1},
                    "models": [],
                    "integrity_checks_pass": True,
                    "evaluation_protocol": {},
                    "integrity_checks": {},
                    "baseline_equivalence": {},
                    "bootstrap_rows": [],
                    "baseline_comparison_rows": [],
                    "gallery_selection": {},
                    "limitations": [],
                },
                figure_paths,
                gallery_paths,
                root,
            )
            self.assertEqual(page.count('src="data:image/png;base64,'), len(figure_stems) + len(gallery_stems))
            self.assertEqual(page.count('href="data:image/png;base64,'), len(gallery_stems))
            self.assertIn("max-width:100%", page)
            self.assertIn("min-width:0", page)
            self.assertIn("@media (max-width:900px)", page)
            self.assertNotIn('src="figures/', page)
            self.assertNotIn('src="galleries/', page)
            encoded = re.search(r"data:image/png;base64,([^\"]+)", page)
            self.assertIsNotNone(encoded)
            self.assertEqual(base64.b64decode(encoded.group(1)), (root / "figures" / "threshold_mean_dice.png").read_bytes())
            self.assertEqual((root / "figures" / "threshold_mean_dice.svg").read_text(encoding="utf-8"), "<svg>sidecar</svg>")


if __name__ == "__main__":
    unittest.main()
