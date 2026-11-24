"""Offline tests for Near Duplicate review parsing, priority, and safe HTML rendering."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import urljoin

from PIL import Image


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
        embedded_assets = {
            "figures": {
                "figures/near_duplicate_review_hamming_distance.png": {
                    "status": "embedded",
                    "data_uri": "data:image/png;base64,cG5n",
                    "byte_count": 3,
                }
            },
            "images": {
                "Training/class_a/a.jpg": {
                    "status": "embedded",
                    "data_uri": "data:image/jpeg;base64,amVwZw==",
                    "byte_count": 4,
                    "width": 100,
                    "height": 100,
                },
                "Testing/class_a/b.jpg": {
                    "status": "embedded",
                    "data_uri": "data:image/jpeg;base64,amVwZw==",
                    "byte_count": 4,
                    "width": 100,
                    "height": 100,
                },
            },
            "metrics": {"thumbnail_embedded_count": 2, "figure_embedded_count": 1},
        }
        page = review.render_html(
            candidate,
            review.review_metrics(candidate),
            page_size=25,
            embedded_assets=embedded_assets,
        )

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
        self.assertIn("image.src=embedded.data_uri", page)
        self.assertIn("image.loading='lazy'", page)
        self.assertIn("hydrateEmbeddedFigures", page)
        self.assertIn("embeddedFigures", page)
        self.assertIn("embeddedImages", page)
        self.assertIn("data:image/png;base64,cG5n", page)
        self.assertIn("data:image/jpeg;base64,amVwZw==", page)
        self.assertNotIn('src=\"figures/', page)
        self.assertNotIn("image.src=resourceUrl", page)
        self.assertIn("Open original image in a new tab", page)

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

            summary = review.refresh_review_html(
                html_path,
                directory / "data" / "raw" / "classification",
                review.asset_embedding.EmbeddingOptions(),
            )

            refreshed = html_path.read_text(encoding="utf-8")
            self.assertIn('<base href="./">', refreshed)
            self.assertIn("new URL(value, document.baseURI)", refreshed)
            self.assertIn("embeddedImages", refreshed)
            self.assertGreater(summary["html_size_after_bytes"], 0)
            self.assertEqual(csv_path.read_text(encoding="utf-8"), "reviewer decision\nkeep\n")
            self.assertEqual(
                json_path.read_text(encoding="utf-8"),
                '{"review_status":"preserved"}\n',
            )
            payload = review.read_embedded_dashboard_payload(html_path, "review-data")
            self.assertEqual(
                payload["candidates"], review.normalize_review_html_records(candidates)
            )
            self.assertEqual(payload["metrics"], metrics)
            self.assertEqual(payload["pageSize"], 25)
            self.assertEqual(
                payload["embeddedImages"]["Training/class_a/a.jpg"]["status"],
                "unavailable",
            )

    def test_html_only_refresh_embeds_local_thumbnails_and_figures(self) -> None:
        """Refresh embeds trusted local assets, grows HTML, and leaves review sidecars unchanged."""
        candidates = review.enrich_candidates(
            [
                review.parse_near_candidates(
                    [
                        self._near_row(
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
                    ]
                )[0]
            ],
            {},
            plan_by_path=None,
        )
        metrics = review.review_metrics(candidates)
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            data_root = directory / "data" / "raw" / "classification"
            figures_root = directory / "reports" / "figures"
            first_image = data_root / "Training" / "class_a" / "a.jpg"
            second_image = data_root / "Testing" / "class_a" / "b.jpg"
            first_image.parent.mkdir(parents=True)
            second_image.parent.mkdir(parents=True)
            figures_root.mkdir(parents=True)
            Image.new("L", (640, 320), color=128).save(first_image, format="JPEG")
            Image.new("L", (320, 640), color=96).save(second_image, format="JPEG")
            Image.new("RGB", (40, 20), color=(20, 100, 180)).save(
                figures_root / "chart.png", format="PNG"
            )
            html_path = directory / "near_duplicate_review.html"
            csv_path = directory / "near_duplicate_review_queue.csv"
            json_path = directory / "near_duplicate_review_report.json"
            html_path.write_text(review.render_html(candidates, metrics, 25), encoding="utf-8")
            csv_path.write_text("reviewer decision\npreserved\n", encoding="utf-8")
            json_path.write_text('{"status":"preserved"}\n', encoding="utf-8")
            before_bytes = html_path.stat().st_size
            with patch.object(review, "FIGURES_DIR", figures_root), patch.object(
                review, "REVIEW_FIGURE_REFERENCES", {"chart": "figures/chart.png"}
            ):
                summary = review.refresh_review_html(
                    html_path,
                    data_root,
                    review.asset_embedding.EmbeddingOptions(
                        thumbnail_max_width=128,
                        thumbnail_max_height=128,
                        max_thumbnail_bytes=20_000,
                        max_figure_bytes=20_000,
                        max_total_bytes=100_000,
                    ),
                )
            payload = review.read_embedded_dashboard_payload(html_path, "review-data")
            self.assertEqual(payload["embeddedFigures"]["figures/chart.png"]["status"], "embedded")
            self.assertEqual(
                payload["embeddedImages"]["Training/class_a/a.jpg"]["status"], "embedded"
            )
            self.assertTrue(
                payload["embeddedImages"]["Training/class_a/a.jpg"]["data_uri"].startswith(
                    "data:image/jpeg;base64,"
                )
            )
            self.assertGreater(summary["html_size_after_bytes"], before_bytes)
            self.assertEqual(summary["html_size_before_bytes"], before_bytes)
            self.assertEqual(csv_path.read_text(encoding="utf-8"), "reviewer decision\npreserved\n")
            self.assertEqual(json_path.read_text(encoding="utf-8"), '{"status":"preserved"}\n')

    def test_html_refresh_preserves_existing_embedded_assets_or_fails_without_writing(self) -> None:
        """A failed asset refresh leaves a previously self-contained gallery untouched."""
        candidates = review.enrich_candidates(
            [
                review.parse_near_candidates(
                    [
                        self._near_row(
                            candidate_id="near_00005",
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
        embedded_assets = {
            "figures": {},
            "images": {
                "Training/class_a/a.jpg": {
                    "status": "embedded",
                    "data_uri": "data:image/jpeg;base64,amVwZw==",
                    "byte_count": 4,
                    "width": 1,
                    "height": 1,
                }
            },
            "metrics": {},
        }
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            html_path = directory / "near_duplicate_review.html"
            html_path.write_text(
                review.render_html(
                    candidates, review.review_metrics(candidates), 25, embedded_assets
                ),
                encoding="utf-8",
            )
            before = html_path.read_bytes()

            with self.assertRaises(review.ReviewInputError):
                review.refresh_review_html(
                    html_path,
                    directory / "data" / "raw" / "classification",
                    review.asset_embedding.EmbeddingOptions(),
                )

            self.assertEqual(html_path.read_bytes(), before)

    def test_html_refresh_refuses_to_replace_newer_dashboard_content(self) -> None:
        """A stale refresh cannot overwrite content written after its payload snapshot."""
        candidates = review.enrich_candidates(
            [
                review.parse_near_candidates(
                    [
                        self._near_row(
                            candidate_id="near_00008",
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
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            html_path = directory / "near_duplicate_review.html"
            html_path.write_text(
                review.render_html(candidates, review.review_metrics(candidates), 25),
                encoding="utf-8",
            )
            newer_content = "<html><body>newer dashboard</body></html>"

            def publish_newer_dashboard(*_args: object, **_kwargs: object) -> None:
                html_path.write_text(newer_content, encoding="utf-8")

            with patch.object(
                review,
                "preserve_previously_embedded_assets_or_fail",
                side_effect=publish_newer_dashboard,
            ), self.assertRaises(review.ReviewInputError):
                review.refresh_review_html(
                    html_path,
                    directory / "data" / "raw" / "classification",
                    review.asset_embedding.EmbeddingOptions(),
                )

            self.assertEqual(html_path.read_text(encoding="utf-8"), newer_content)

    def test_dashboard_summary_merges_existing_queue_decisions_read_only(self) -> None:
        """Refreshing the gallery displays queue decisions without changing the CSV."""
        candidates = review.enrich_candidates(
            [
                review.parse_near_candidates(
                    [
                        self._near_row(
                            candidate_id="near_00003",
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
            queue_path = directory / "near_duplicate_review_queue.csv"
            rows = review.queue_rows(candidates)
            rows[0]["review_status"] = "reviewed"
            rows[0]["reviewer_decision"] = "same_image_variant"
            rows[0]["reviewer_notes"] = "reviewed from the existing queue"
            rows[0]["reviewer_id"] = "reviewer-1"
            rows[0]["reviewed_at_utc"] = "2027-01-01T00:00:00Z"
            review.write_csv_new(queue_path, list(rows[0]), rows, overwrite=False)
            queue_before = queue_path.read_bytes()
            html_path.write_text(review.render_html(candidates, metrics, 25), encoding="utf-8")

            review.refresh_review_html(
                html_path,
                directory / "data" / "raw" / "classification",
                review.asset_embedding.EmbeddingOptions(),
                review_queue_path=queue_path,
            )

            page = html_path.read_text(encoding="utf-8")
            payload = review.read_embedded_dashboard_payload(html_path, "review-data")
            self.assertIn("reviewStats", page)
            self.assertIn("Review progress", page)
            self.assertIn("Pending P1 reviews", page)
            self.assertIn("Confirmed same-image variants", page)
            self.assertIn("Uncertain decisions", page)
            self.assertIn("Cross-class candidates / unresolved", page)
            self.assertIn("Cross-split candidates / non-distinct risk", page)
            self.assertEqual(payload["candidates"][0]["reviewer_decision"], "same_image_variant")
            self.assertEqual(payload["candidates"][0]["review_status"], "reviewed")
            self.assertEqual(queue_path.read_bytes(), queue_before)

    def test_existing_reviewer_work_blocks_queue_replacement_guard(self) -> None:
        """Any staged reviewer field makes the overwrite guard fail closed."""
        candidates = review.enrich_candidates(
            [
                review.parse_near_candidates(
                    [
                        self._near_row(
                            candidate_id="near_00004",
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
        with TemporaryDirectory() as temporary_directory:
            queue_path = Path(temporary_directory) / "near_duplicate_review_queue.csv"
            rows = review.queue_rows(candidates)
            self.assertFalse(review.review_queue_has_human_decisions(queue_path))
            rows[0]["reviewer_notes"] = "staged review notes"
            review.write_csv_new(queue_path, list(rows[0]), rows, overwrite=False)
            self.assertTrue(review.review_queue_has_human_decisions(queue_path))
            rows[0]["reviewer_notes"] = ""
            rows[0]["review_status"] = "in_progress"
            review.write_csv_new(queue_path, list(rows[0]), rows, overwrite=True)
            self.assertTrue(review.review_queue_has_human_decisions(queue_path))

    def test_queue_publication_never_replaces_an_existing_queue(self) -> None:
        """Atomic review-queue publication fails instead of replacing a late queue."""
        candidates = review.enrich_candidates(
            [
                review.parse_near_candidates(
                    [
                        self._near_row(
                            candidate_id="near_00006",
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
        with TemporaryDirectory() as temporary_directory:
            queue_path = Path(temporary_directory) / "near_duplicate_review_queue.csv"
            rows = review.queue_rows(candidates)
            review.write_review_queue_new(queue_path, list(rows[0]), rows)
            before = queue_path.read_bytes()
            rows[0]["reviewer_notes"] = "created after preflight"

            with self.assertRaises(review.ReviewInputError):
                review.write_review_queue_new(queue_path, list(rows[0]), rows)

            self.assertEqual(queue_path.read_bytes(), before)

    def test_pair_dashboard_rejects_final_decision_without_utc_timestamp(self) -> None:
        """A queue decision cannot be rendered as final without its review timestamp."""
        candidates = review.enrich_candidates(
            [
                review.parse_near_candidates(
                    [
                        self._near_row(
                            candidate_id="near_00007",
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
        with TemporaryDirectory() as temporary_directory:
            queue_path = Path(temporary_directory) / "near_duplicate_review_queue.csv"
            rows = review.queue_rows(candidates)
            rows[0]["reviewer_decision"] = "uncertain"
            review.write_csv_new(queue_path, list(rows[0]), rows, overwrite=False)

            with self.assertRaises(review.ReviewInputError):
                review.merge_review_queue_decisions(candidates, queue_path)

    def test_queue_is_published_only_after_html_and_report_are_ready(self) -> None:
        """A failed queue publication cannot strand a queue without its sidecars."""
        candidates = review.enrich_candidates(
            [
                review.parse_near_candidates(
                    [
                        self._near_row(
                            candidate_id="near_00009",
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
            reports = directory / "reports"
            queue_path = reports / "near_duplicate_review_queue.csv"
            html_path = reports / "near_duplicate_review.html"
            report_path = reports / "near_duplicate_review_report.json"

            def reject_queue_publication(*_args: object, **_kwargs: object) -> None:
                self.assertTrue(html_path.is_file())
                self.assertTrue(report_path.is_file())
                raise review.ReviewInputError("simulated queue publication conflict")

            with patch.object(review, "REVIEW_QUEUE_PATH", queue_path), patch.object(
                review, "REVIEW_HTML_PATH", html_path
            ), patch.object(review, "REVIEW_REPORT_PATH", report_path), patch.object(
                review, "create_figures", return_value={}
            ), patch.object(
                review,
                "prepare_review_embedded_assets",
                return_value={"figures": {}, "images": {}, "metrics": {}},
            ), patch.object(
                review, "write_review_queue_new", side_effect=reject_queue_publication
            ), self.assertRaises(review.ReviewInputError):
                review.write_outputs(
                    {},
                    [review.html_candidate(candidates[0], {})],
                    metrics,
                    page_size=25,
                    data_root=directory / "data" / "raw" / "classification",
                    embedding_options=review.asset_embedding.EmbeddingOptions(),
                    overwrite=False,
                )

            self.assertFalse(queue_path.exists())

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
