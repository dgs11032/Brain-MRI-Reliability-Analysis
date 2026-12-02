"""Offline tests for Phase 11.9 artifact-only final selection."""

from __future__ import annotations

import base64
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import final_segmentation_selection as final_selection


class ModelSelectionTests(unittest.TestCase):
    def _model(self, *, mean_dice: float, macro: float, worst: float, glioma: float, gap: float, empty: float) -> dict:
        metrics = {
            "mean_dice": mean_dice,
            "mean_iou": mean_dice - 0.08,
            "class_macro_dice": macro,
            "worst_class_dice": worst,
            "glioma_dice": glioma,
            "meningioma_dice": macro,
            "pituitary_dice": macro + 0.01,
            "class_dice_gap": gap,
            "empty_prediction_rate": empty,
            "precision": 0.8,
            "recall": 0.75,
            "specificity": 0.98,
            "pixel_accuracy": 0.99,
        }
        return {"metrics": metrics, "validation_inference_time_seconds": 1.0, "parameter_count_total": 1_000}

    def test_s06_priority_is_used_only_for_non_dominated_tradeoff(self) -> None:
        models = {
            "S03": self._model(mean_dice=0.80, macro=0.79, worst=0.70, glioma=0.70, gap=0.20, empty=0.04),
            "S06": self._model(mean_dice=0.78, macro=0.81, worst=0.75, glioma=0.78, gap=0.12, empty=0.03),
        }
        selected, rationale = final_selection._model_selection(models)
        self.assertEqual(selected, "S06")
        self.assertTrue(rationale["dominance"]["non_dominated_tradeoff"])
        self.assertEqual(rationale["policy"]["non_dominated_priority"][0], "glioma_dice")

    def test_dominating_s03_overrides_s06_default_priority(self) -> None:
        models = {
            "S03": self._model(mean_dice=0.85, macro=0.84, worst=0.80, glioma=0.82, gap=0.08, empty=0.01),
            "S06": self._model(mean_dice=0.78, macro=0.75, worst=0.70, glioma=0.70, gap=0.18, empty=0.05),
        }
        selected, rationale = final_selection._model_selection(models)
        self.assertEqual(selected, "S03")
        self.assertTrue(rationale["dominance"]["s03_dominates_s06"])


class ThresholdDecisionTests(unittest.TestCase):
    def _threshold_evidence(self, *, bootstrap_lower: float) -> final_selection.ThresholdEvidence:
        threshold_rows = {model_id: {} for model_id in final_selection.MODEL_IDS}
        class_rows = {}
        baseline_rows = {}
        bootstrap_rows = {}
        candidates = {model_id: {} for model_id in final_selection.MODEL_IDS}
        for model_id in final_selection.MODEL_IDS:
            for threshold in final_selection.THRESHOLDS:
                mean_dice = 0.60
                if model_id == "S06" and threshold == 0.60:
                    mean_dice = 0.63
                class_values = {
                    "glioma_tumor": 0.60 if threshold != 0.60 or model_id != "S06" else 0.62,
                    "meningioma_tumor": 0.61 if threshold != 0.60 or model_id != "S06" else 0.63,
                    "pituitary_tumor": 0.59 if threshold != 0.60 or model_id != "S06" else 0.61,
                }
                row = {
                    "model_id": model_id,
                    "threshold": threshold,
                    "sample_count": 247,
                    "mean_dice": mean_dice,
                    "mean_iou": 0.50,
                    "mean_precision": 0.80,
                    "mean_recall": 0.75,
                    "mean_specificity": 0.98,
                    "mean_pixel_accuracy": 0.99,
                    "empty_prediction_rate": 0.02,
                    "class_macro_dice": sum(class_values.values()) / 3,
                    "worst_class_dice": min(class_values.values()),
                    "class_dice_gap": max(class_values.values()) - min(class_values.values()),
                    "glioma_dice": class_values["glioma_tumor"],
                    "objective_value": mean_dice,
                }
                threshold_rows[model_id][threshold] = row
                class_rows[(model_id, threshold)] = {
                    name: {
                        "model_id": model_id,
                        "threshold": threshold,
                        "class_label": name,
                        "sample_count": 247 // 3,
                        "mean_dice": value,
                        "mean_iou": 0.50,
                        "mean_precision": 0.80,
                        "mean_recall": 0.75,
                        "mean_specificity": 0.98,
                        "mean_pixel_accuracy": 0.99,
                        "empty_prediction_rate": 0.02,
                    }
                    for name, value in class_values.items()
                }
            for candidate_index, candidate_name in enumerate(final_selection.CANDIDATE_NAMES):
                candidate_threshold = 0.60 if candidate_name == "highest_mean_dice" else 0.50
                baseline = threshold_rows[model_id][0.50]
                candidate = threshold_rows[model_id][candidate_threshold]
                base = {
                    "model_id": model_id,
                    "candidate_name": candidate_name,
                    "baseline_threshold": 0.50,
                    "candidate_threshold": candidate_threshold,
                }
                for field in final_selection.THRESHOLD_METRICS:
                    base[f"baseline_{field}"] = baseline[field]
                    base[f"candidate_{field}"] = candidate[field]
                    base[f"delta_{field}"] = candidate[field] - baseline[field]
                baseline_rows[(model_id, candidate_name)] = base
                candidates[model_id][candidate_name] = {"threshold": candidate_threshold}
                for scope, class_label in (("overall", ""), ("classwise", "glioma_tumor"), ("classwise", "meningioma_tumor"), ("classwise", "pituitary_tumor")):
                    lower = bootstrap_lower if candidate_name == "highest_mean_dice" and candidate_threshold != 0.50 else -0.01
                    bootstrap_rows[(model_id, candidate_name, scope, class_label)] = {
                        "model_id": model_id,
                        "candidate_name": candidate_name,
                        "candidate_threshold": candidate_threshold,
                        "scope": scope,
                        "class_label": class_label,
                        "metric": "dice",
                        "sample_count": 247,
                        "baseline_mean": 0.60,
                        "candidate_mean": 0.63,
                        "delta_mean": 0.03,
                        "ci_lower": lower,
                        "ci_upper": 0.05,
                        "repetitions": 2000,
                        "seed": 1 + candidate_index,
                        "confidence_level": 0.95,
                        "bootstrap_unit": "Validation image",
                    }
        return final_selection.ThresholdEvidence(
            directory=Path("threshold_optimization_v1"),
            summary={},
            config={},
            integrity={},
            threshold_rows=threshold_rows,
            class_rows=class_rows,
            baseline_rows=baseline_rows,
            bootstrap_rows=bootstrap_rows,
            candidates=candidates,
            source_files=(),
        )

    def test_material_bootstrap_supported_candidate_is_selected(self) -> None:
        evidence = self._threshold_evidence(bootstrap_lower=0.01)
        selected, rationale, rows = final_selection._threshold_selection("S06", evidence, 0.01)
        self.assertEqual(selected, 0.60)
        self.assertEqual(rationale["selected_candidate_name"], "highest_mean_dice")
        self.assertTrue(next(row for row in rows if row["candidate_name"] == "highest_mean_dice")["eligible"])

    def test_ci_that_contains_zero_keeps_baseline(self) -> None:
        evidence = self._threshold_evidence(bootstrap_lower=-0.001)
        selected, rationale, rows = final_selection._threshold_selection("S06", evidence, 0.01)
        self.assertEqual(selected, final_selection.BASELINE_THRESHOLD)
        self.assertIsNone(rationale["selected_candidate_name"])
        candidate = next(row for row in rows if row["candidate_name"] == "highest_mean_dice")
        self.assertFalse(candidate["eligible"])
        self.assertIn("includes 0", candidate["decision_reason"])


class SchemaAndReportTests(unittest.TestCase):
    def test_existing_integrated_metric_names_are_read_without_renaming_source_csv(self) -> None:
        row = {
            "experiment_id": "S03",
            "experiment_name": "S03",
            "model_name": "resnet34_unet",
            "input_resolution": "256",
            "metric_output_resolution": "256",
            "mean_dice": "0.7",
            "mean_iou": "0.6",
            "class_macro_dice": "0.69",
            "worst_class_dice": "0.6",
            "class_dice_gap": "0.15",
            "empty_prediction_rate": "0.01",
            "precision": "0.8",
            "recall": "0.75",
            "specificity": "0.98",
            "pixel_accuracy": "0.99",
            "glioma_dice": "0.65",
            "validation_inference_time_seconds": "1.2",
        }
        normalized = final_selection._normalize_comparison_model(row, "synthetic comparison row")
        self.assertEqual(normalized["metrics"]["precision"], 0.8)
        self.assertEqual(normalized["metrics"]["recall"], 0.75)
        self.assertEqual(normalized["input_resolution"], "256")

    def test_html_embeds_five_png_figures_and_keeps_svg_sidecars(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            figures = root / "figures"
            figures.mkdir()
            references = []
            for index in range(5):
                stem = f"figure_{index}"
                png = figures / f"{stem}.png"
                svg = figures / f"{stem}.svg"
                Image.new("RGB", (4, 4), color=(index + 1, 20, 40)).save(png, format="PNG")
                svg.write_text("<svg></svg>", encoding="utf-8")
                references.extend((f"figures/{stem}.png", f"figures/{stem}.svg"))
            summary = {
                "report_version": final_selection.REPORT_VERSION,
                "selected_model_id": "S06",
                "selected_threshold": 0.5,
                "integrity_checks_pass": True,
                "validation_sample_count": 247,
                "figures": references,
                "model_selection_rows": [],
                "threshold_selection_rows": [],
                "model_selection_rationale": {},
                "threshold_selection_rationale": {},
                "evaluation_integrity_checks": {},
                "final_model_config": {},
                "known_limitations": ["Validation selection bias"],
            }
            page = final_selection.render_report(summary, root)
            self.assertEqual(page.count('src="data:image/png;base64,'), 5)
            self.assertNotIn('src="figures/', page)
            self.assertIn("same Validation split", page)
            encoded = page.split("data:image/png;base64,", 1)[1].split('"', 1)[0]
            self.assertEqual(base64.b64decode(encoded), (figures / "figure_0.png").read_bytes())
            self.assertEqual((figures / "figure_0.svg").read_text(encoding="utf-8"), "<svg></svg>")


if __name__ == "__main__":
    unittest.main()
