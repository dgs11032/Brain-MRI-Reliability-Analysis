"""Offline tests for Near Duplicate review parsing, priority, and safe HTML rendering."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urljoin


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import generate_near_duplicate_review as review


class NearDuplicateReviewTests(unittest.TestCase):
    def test_priority_order_is_mutually_exclusive(self) -> None:
        cases = [
            (True, True, 0, (1, "cross_split_and_cross_class")),
            (True, False, 0, (2, "cross_split_candidate")),
            (False, True, 0, (3, "cross_class_candidate")),
            (False, False, 0, (4, "phash_distance_zero")),
            (False, False, 2, (5, "other_candidate")),
        ]
        for cross_split, cross_class, distance, expected in cases:
            self.assertEqual(
                review.derive_priority(cross_split, cross_class, distance), expected
            )

    def test_parse_and_enrich_near_candidate_without_plan(self) -> None:
        raw = self._near_row(
            candidate_id="near_00001",
            path_a="Training/class_a/a.jpg",
            path_b="Testing/class_b/b.jpg",
            class_a="class_a",
            class_b="class_b",
            split_a="Training",
            split_b="Testing",
            cross_class="True",
            train_test_candidate="True",
            hamming_distance="0",
        )
        candidate = review.parse_near_candidates([raw])[0]
        exact = {
            ("Training/class_a/a.jpg", "a" * 64): {
                "group_id": "exact_a",
                "group_size": 2,
                "class_name": "class_a",
            }
        }

        enriched = review.enrich_candidates([candidate], exact, plan_by_path=None)[0]

        self.assertEqual(enriched["review_priority"], 1)
        self.assertEqual(enriched["review_status"], "pending")
        self.assertEqual(enriched["exact_group_id_a"], "exact_a")
        self.assertEqual(enriched["exact_group_id_b"], "")
        self.assertEqual(enriched["proposed_split_a"], "")
        self.assertEqual(enriched["plan_enrichment_status"], "unavailable")

    def test_validated_plan_enrichment_sets_proposed_splits(self) -> None:
        raw = self._near_row(
            candidate_id="near_00002",
            path_a="Training/class_a/a.jpg",
            path_b="Testing/class_a/b.jpg",
            class_a="class_a",
            class_b="class_a",
            split_a="Training",
            split_b="Testing",
            cross_class="False",
            train_test_candidate="True",
            hamming_distance="2",
        )
        candidate = review.parse_near_candidates([raw])[0]
        plan_by_path = {
            "Training/class_a/a.jpg": {
                "pixel_sha256": "a" * 64,
                "class_name": "class_a",
                "source_provenance": "Training",
                "group_id": "singleton_a",
                "proposed_split": "Train",
            },
            "Testing/class_a/b.jpg": {
                "pixel_sha256": "b" * 64,
                "class_name": "class_a",
                "source_provenance": "Testing",
                "group_id": "singleton_b",
                "proposed_split": "Test",
            },
        }

        enriched = review.enrich_candidates([candidate], {}, plan_by_path=plan_by_path)[0]

        self.assertEqual(enriched["plan_enrichment_status"], "validated")
        self.assertEqual(enriched["proposed_split_a"], "Train")
        self.assertEqual(enriched["proposed_split_b"], "Test")
        self.assertTrue(enriched["planned_cross_split"])
        self.assertEqual(enriched["review_priority"], 2)

        review_indices = {
            "cross_class": {},
            "source_provenance_cross_split": {
                enriched["pair_id"]: self._planner_review_row(enriched)
            },
            "planned_cross_split": {
                enriched["pair_id"]: self._planner_review_row(enriched)
            },
        }
        self.assertEqual(
            review.validate_plan_review_queues([enriched], review_indices),
            {
                "cross_class": 0,
                "source_provenance_cross_split": 1,
                "planned_cross_split": 1,
            },
        )

    def test_parser_rejects_duplicate_unordered_pair(self) -> None:
        first = self._near_row(
            candidate_id="near_00001",
            path_a="Training/class_a/a.jpg",
            path_b="Testing/class_a/b.jpg",
            class_a="class_a",
            class_b="class_a",
            split_a="Training",
            split_b="Testing",
            cross_class="False",
            train_test_candidate="True",
            hamming_distance="2",
        )
        second = self._near_row(
            candidate_id="near_00002",
            path_a="Testing/class_a/b.jpg",
            path_b="Training/class_a/a.jpg",
            class_a="class_a",
            class_b="class_a",
            split_a="Testing",
            split_b="Training",
            cross_class="False",
            train_test_candidate="True",
            hamming_distance="2",
        )
        with self.assertRaises(review.ReviewInputError):
            review.parse_near_candidates([first, second])

    def test_html_uses_controls_and_escaped_embedded_data(self) -> None:
        candidate = review.enrich_candidates(
            [
                review.parse_near_candidates(
                    [
                        self._near_row(
                            candidate_id="near_</script>",
                            path_a="Training/class_a/a.jpg",
                            path_b="Testing/class_a/b.jpg",
                            class_a="class_a",
                            class_b="class_a",
                            split_a="Training",
                            split_b="Testing",
                            cross_class="False",
                            train_test_candidate="True",
                            hamming_distance="4",
                        )
                    ]
                )[0]
            ],
            {},
            plan_by_path=None,
        )
        page = review.render_html(candidate, review.review_metrics(candidate), page_size=25)

        self.assertIn('id="search"', page)
        self.assertIn('id="classFilter"', page)
        self.assertIn('id="distanceFilter"', page)
        self.assertIn('id="crossSplitFilter"', page)
        self.assertIn('id="crossClassFilter"', page)
        self.assertIn('id="priorityFilter"', page)
        self.assertIn('id="sort"', page)
        self.assertIn("figures/near_duplicate_review_hamming_distance.png", page)
        self.assertIn("figures/near_duplicate_review_priority_distribution.png", page)
        self.assertIn("textContent", page)
        self.assertNotIn("innerHTML", page)
        self.assertNotIn("</script>", page.split('id="review-data"')[1].split("</script>")[0])
        self.assertIn('<base href="./">', page)
        self.assertIn("new URL(value, document.baseURI)", page)
        self.assertIn("link.href=resourceUrl", page)
        self.assertIn("image.src=resourceUrl", page)

    def test_dashboard_urls_resolve_through_sagemaker_file_route(self) -> None:
        """Keep chart and MRI URLs under the current JupyterLab file-handler prefix."""
        dashboard_url = (
            "https://example.invalid/jupyterlab/default/files/NeuroScope-AI/"
            "reports/near_duplicate_review.html"
        )
        base_url = urljoin(dashboard_url, "./")
        chart_reference = "figures/near_duplicate_review_hamming_distance.png"
        mri_reference = review.image_url(
            "Training/glioma_tumor/gg (152) #?.jpg"
        )

        self.assertEqual(
            urljoin(base_url, chart_reference),
            "https://example.invalid/jupyterlab/default/files/NeuroScope-AI/"
            "reports/figures/near_duplicate_review_hamming_distance.png",
        )
        self.assertEqual(
            mri_reference,
            "../data/raw/classification/Training/glioma_tumor/"
            "gg%20%28152%29%20%23%3F.jpg",
        )
        self.assertEqual(
            urljoin(base_url, mri_reference),
            "https://example.invalid/jupyterlab/default/files/NeuroScope-AI/"
            "data/raw/classification/Training/glioma_tumor/"
            "gg%20%28152%29%20%23%3F.jpg",
        )
        base_markup = review.dashboard_document_base_markup()
        self.assertIn("/lab/tree/", base_markup)
        self.assertIn("/files/", base_markup)
        self.assertNotIn("/jupyterlab/default/files/NeuroScope-AI", base_markup)

    def test_html_only_refresh_preserves_csv_and_json_artifacts(self) -> None:
        """Refreshing URL markup rewrites only the requested existing HTML file."""
        candidates = review.enrich_candidates(
            [
                review.parse_near_candidates(
                    [
                        self._near_row(
                            candidate_id="near_00001",
                            path_a="Training/class_a/a.jpg",
                            path_b="Testing/class_a/b.jpg",
                            class_a="class_a",
                            class_b="class_a",
                            split_a="Training",
                            split_b="Testing",
                            cross_class="False",
                            train_test_candidate="True",
                            hamming_distance="2",
                        )
                    ]
                )[0]
            ],
            {},
            plan_by_path=None,
        )
        metrics = review.review_metrics(candidates)
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            html_path = directory / "near_duplicate_review.html"
            csv_path = directory / "near_duplicate_review_queue.csv"
            json_path = directory / "near_duplicate_review_report.json"
            csv_path.write_text("reviewer decision\nkeep\n", encoding="utf-8")
            json_path.write_text('{"review_status":"preserved"}\n', encoding="utf-8")
            legacy_page = review.render_html(candidates, metrics, page_size=25).replace(
                review.dashboard_document_base_markup(), ""
            )
            html_path.write_text(legacy_page, encoding="utf-8")

            review.refresh_review_html(html_path)

            refreshed = html_path.read_text(encoding="utf-8")
            self.assertIn('<base href="./">', refreshed)
            self.assertIn("new URL(value, document.baseURI)", refreshed)
            self.assertEqual(csv_path.read_text(encoding="utf-8"), "reviewer decision\nkeep\n")
            self.assertEqual(
                json_path.read_text(encoding="utf-8"),
                '{"review_status":"preserved"}\n',
            )
            payload = review.read_embedded_dashboard_payload(html_path, "review-data")
            self.assertEqual(payload["candidates"], candidates)
            self.assertEqual(payload["metrics"], metrics)
            self.assertEqual(payload["pageSize"], 25)

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[1] / "reports" / "near_duplicates.csv").is_file(),
        "requires local quality-audit report artifacts",
    )
    def test_actual_near_csv_schema_and_counts(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        rows = review.read_csv_rows(
            project_root / "reports" / "near_duplicates.csv",
            review.REQUIRED_NEAR_COLUMNS,
            "near",
        )
        candidates = review.parse_near_candidates(rows)
        metrics = review.review_metrics(
            review.enrich_candidates(candidates, {}, plan_by_path=None)
        )

        self.assertEqual(len(candidates), 1633)
        self.assertEqual(metrics["cross_class_candidate_count"], 116)
        self.assertEqual(metrics["source_provenance_cross_split_candidate_count"], 148)
        self.assertEqual(metrics["cross_split_and_cross_class_candidate_count"], 15)

    @staticmethod
    def _planner_review_row(candidate: dict[str, object]) -> dict[str, str]:
        return {
            "candidate_id": str(candidate["pair_id"]),
            "path_a": str(candidate["image_a_path"]),
            "class_a": str(candidate["class_a"]),
            "source_split_a": str(candidate["source_provenance_a"]),
            "group_id_a": str(candidate["exact_group_id_a"]),
            "proposed_split_a": str(candidate["proposed_split_a"]),
            "path_b": str(candidate["image_b_path"]),
            "class_b": str(candidate["class_b"]),
            "source_split_b": str(candidate["source_provenance_b"]),
            "group_id_b": str(candidate["exact_group_id_b"]),
            "proposed_split_b": str(candidate["proposed_split_b"]),
            "hamming_distance": str(candidate["hamming_distance"]),
            "similarity": str(candidate["similarity"]),
            "cross_class": str(candidate["cross_class"]),
            "source_provenance_cross_split": str(candidate["source_provenance_cross_split"]),
            "planned_cross_split": str(candidate["planned_cross_split"]),
            "automatic_action": "none",
            "review_status": "manual_review_required",
        }

    @staticmethod
    def _near_row(
        *,
        candidate_id: str,
        path_a: str,
        path_b: str,
        class_a: str,
        class_b: str,
        split_a: str,
        split_b: str,
        cross_class: str,
        train_test_candidate: str,
        hamming_distance: str,
    ) -> dict[str, str]:
        distance = int(hamming_distance)
        return {
            "candidate_id": candidate_id,
            "path_a": path_a,
            "split_a": split_a,
            "class_a": class_a,
            "width_a": "100",
            "height_a": "100",
            "mode_a": "RGB",
            "pixel_sha256_a": "a" * 64,
            "phash_a": "0" * 16,
            "path_b": path_b,
            "split_b": split_b,
            "class_b": class_b,
            "width_b": "100",
            "height_b": "100",
            "mode_b": "RGB",
            "pixel_sha256_b": "b" * 64,
            "phash_b": "f" * 16,
            "hamming_distance": hamming_distance,
            "similarity": str(1 - distance / 64),
            "cross_class": cross_class,
            "train_test_candidate": train_test_candidate,
            "review_status": "candidate_requires_human_review",
        }


if __name__ == "__main__":
    unittest.main()
