"""Synthetic tests for read-only Near Duplicate graph component analysis."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import urljoin

from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_near_duplicate_components as component_analysis


def digest(character: str) -> str:
    """Return a valid, visually distinguishable SHA-256 fixture digest."""
    return character * 64


def phash_for_digest(value: str) -> str:
    """Keep repeated endpoint fixtures consistent regardless of edge orientation."""
    return f"{int(value[0], 16):016x}"


def candidate(
    candidate_id: str,
    path_a: str,
    sha_a: str,
    class_a: str,
    provenance_a: str,
    path_b: str,
    sha_b: str,
    class_b: str,
    provenance_b: str,
    hamming_distance: int = 2,
) -> dict[str, object]:
    """Build a parsed Near Duplicate candidate fixture."""
    return {
        "pair_id": candidate_id,
        "image_a_path": path_a,
        "image_b_path": path_b,
        "class_a": class_a,
        "class_b": class_b,
        "source_provenance_a": provenance_a,
        "source_provenance_b": provenance_b,
        "width_a": 128,
        "height_a": 128,
        "mode_a": "L",
        "pixel_sha256_a": sha_a,
        "phash_a": phash_for_digest(sha_a),
        "width_b": 128,
        "height_b": 128,
        "mode_b": "L",
        "pixel_sha256_b": sha_b,
        "phash_b": phash_for_digest(sha_b),
        "hamming_distance": hamming_distance,
        "similarity": 1 - hamming_distance / 64,
        "cross_class": class_a != class_b,
        "source_provenance_cross_split": {provenance_a, provenance_b}
        == {"Training", "Testing"},
        "source_review_status": "candidate_requires_human_review",
    }


def exact_row(
    group_id: str,
    pixel_sha256: str,
    group_size: int,
    path: str,
    class_name: str,
    split: str,
    *,
    cross_class: bool = False,
    train_test_leakage: bool = False,
) -> dict[str, str]:
    """Build one exact-duplicate CSV row fixture."""
    return {
        "group_id": group_id,
        "pixel_sha256": pixel_sha256,
        "group_size": str(group_size),
        "path": path,
        "split": split,
        "class_name": class_name,
        "width": "128",
        "height": "128",
        "mode": "L",
        "file_size_bytes": "1024",
        "cross_class": str(cross_class),
        "train_test_leakage": str(train_test_leakage),
        "review_status": "requires_human_review",
    }


class NearDuplicateComponentAnalysisTests(unittest.TestCase):
    """Test component connectivity, canonicalization, priorities, and gallery safety."""

    def empty_exact_registry(self) -> dict[str, object]:
        return component_analysis.parse_exact_groups([])

    def analyze(
        self,
        candidates: list[dict[str, object]],
        exact_rows: list[dict[str, str]] | None = None,
        *,
        plan_by_path: dict[str, dict[str, object]] | None = None,
        canonical_metadata: dict[str, dict[str, object]] | None = None,
        plan_status: str = "unavailable",
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        registry = component_analysis.parse_exact_groups(exact_rows or [])
        graph = component_analysis.build_graph(
            candidates,
            registry,
            plan_by_path=plan_by_path,
            canonical_metadata_by_path=canonical_metadata,
        )
        components = component_analysis.analyze_components(graph, plan_status)
        component_analysis.validate_graph_integrity(graph, components, candidates)
        return graph, components

    def test_chain_edges_make_one_deterministic_component(self) -> None:
        """A-B and B-C candidates form one component even without an A-C candidate."""
        image_a = "Training/Alpha/a.jpg"
        image_b = "Training/Alpha/b.jpg"
        image_c = "Training/Alpha/c.jpg"
        candidates = [
            candidate("near_00001", image_a, digest("a"), "Alpha", "Training", image_b, digest("b"), "Alpha", "Training", 1),
            candidate("near_00002", image_b, digest("b"), "Alpha", "Training", image_c, digest("c"), "Alpha", "Training", 3),
        ]
        graph, components = self.analyze(candidates)

        self.assertEqual(len(components), 1)
        component = components[0]
        self.assertEqual(component["node_count"], 3)
        self.assertEqual(component["canonical_group_count"], 3)
        self.assertEqual(component["near_edge_count"], 2)
        self.assertEqual(component["edge_count"], 2)
        self.assertEqual(component["minimum_hamming_distance"], 1)
        self.assertEqual(component["maximum_hamming_distance"], 3)
        self.assertEqual(component["review_priority"], 4)
        self.assertEqual(component["member_image_paths"], [image_a, image_b, image_c])
        self.assertEqual(graph["raw_candidate_count"], 2)

        shuffled_graph, shuffled_components = self.analyze(list(reversed(candidates)))
        self.assertEqual(component["component_id"], shuffled_components[0]["component_id"])
        self.assertEqual(graph["nodes"], shuffled_graph["nodes"])

    def test_exact_group_members_expand_raw_nodes_but_not_canonical_counts(self) -> None:
        """Noncanonical exact copies are visible but cannot inflate canonical metrics."""
        image_a = "Training/Alpha/a.jpg"
        image_a_copy = "Testing/Alpha/a_copy.jpg"
        image_b = "Training/Alpha/b.jpg"
        exact_rows = [
            exact_row("exact_00001", digest("a"), 2, image_a, "Alpha", "Training", train_test_leakage=True),
            exact_row("exact_00001", digest("a"), 2, image_a_copy, "Alpha", "Testing", train_test_leakage=True),
        ]
        candidates = [
            candidate("near_00001", image_a, digest("a"), "Alpha", "Training", image_b, digest("b"), "Alpha", "Training")
        ]
        graph, components = self.analyze(candidates, exact_rows)
        component = components[0]

        self.assertEqual(graph["nodes"].keys(), {image_a, image_a_copy, image_b})
        self.assertEqual(component["node_count"], 3)
        self.assertEqual(component["canonical_group_count"], 2)
        self.assertEqual(component["exact_logical_edge_count"], 1)
        self.assertEqual(component["edge_count"], 2)
        self.assertEqual(component["class_distribution"], {"Alpha": 2})
        self.assertEqual(component["raw_class_distribution"], {"Alpha": 3})
        self.assertEqual(
            graph["nodes"][image_a]["raw_node_role"], "exact_duplicate_noncanonical"
        )
        self.assertEqual(
            graph["nodes"][image_a_copy]["raw_node_role"], "canonical_representative"
        )

    def test_parallel_canonical_edges_are_normalized(self) -> None:
        """Distinct raw copy pairs reduce to one canonical-group relationship."""
        a_one = "Training/Alpha/a_one.jpg"
        a_two = "Testing/Alpha/a_two.jpg"
        b_one = "Training/Beta/b_one.jpg"
        b_two = "Testing/Beta/b_two.jpg"
        exact_rows = [
            exact_row("exact_a", digest("a"), 2, a_one, "Alpha", "Training", train_test_leakage=True),
            exact_row("exact_a", digest("a"), 2, a_two, "Alpha", "Testing", train_test_leakage=True),
            exact_row("exact_b", digest("b"), 2, b_one, "Beta", "Training", train_test_leakage=True),
            exact_row("exact_b", digest("b"), 2, b_two, "Beta", "Testing", train_test_leakage=True),
        ]
        candidates = [
            candidate("near_00001", a_one, digest("a"), "Alpha", "Training", b_one, digest("b"), "Beta", "Training"),
            candidate("near_00002", a_two, digest("a"), "Alpha", "Testing", b_two, digest("b"), "Beta", "Testing"),
        ]
        graph, components = self.analyze(candidates, exact_rows)

        self.assertEqual(len(graph["near_edges"]), 2)
        self.assertEqual(len(graph["canonical_near_edges"]), 1)
        self.assertEqual(graph["canonical_group_duplicate_edge_count"], 1)
        self.assertEqual(components[0]["canonical_near_edge_count"], 1)
        self.assertEqual(components[0]["raw_candidate_count"], 2)

    def test_repeated_raw_edge_is_normalized_and_all_candidate_ids_are_covered(self) -> None:
        """Repeated raw paths retain both source candidate IDs but one graph edge."""
        image_a = "Training/Alpha/a.jpg"
        image_b = "Training/Alpha/b.jpg"
        first = candidate("near_00001", image_a, digest("a"), "Alpha", "Training", image_b, digest("b"), "Alpha", "Training")
        second = candidate("near_00002", image_b, digest("b"), "Alpha", "Training", image_a, digest("a"), "Alpha", "Training")
        graph, components = self.analyze([first, second])

        self.assertEqual(graph["raw_candidate_count"], 2)
        self.assertEqual(len(graph["near_edges"]), 1)
        self.assertEqual(graph["raw_duplicate_near_edge_count"], 1)
        self.assertEqual(components[0]["near_edge_count"], 1)
        self.assertEqual(components[0]["raw_candidate_count"], 2)
        self.assertEqual(components[0]["near_edges"][0]["candidate_ids"], ["near_00001", "near_00002"])

    def test_component_level_class_difference_can_lack_direct_cross_class_edge(self) -> None:
        """Report class variation from an immutable cross-class exact group separately."""
        image_a = "Training/Alpha/a.jpg"
        image_a_copy = "Training/Beta/a_copy.jpg"
        image_b = "Training/Alpha/b.jpg"
        exact_rows = [
            exact_row("exact_00001", digest("a"), 2, image_a, "Alpha", "Training", cross_class=True),
            exact_row("exact_00001", digest("a"), 2, image_a_copy, "Beta", "Training", cross_class=True),
        ]
        candidates = [
            candidate("near_00001", image_a, digest("a"), "Alpha", "Training", image_b, digest("b"), "Alpha", "Training")
        ]
        _, components = self.analyze(candidates, exact_rows)
        component = components[0]

        self.assertTrue(component["cross_class"])
        self.assertEqual(component["cross_class_near_edge_count"], 0)
        self.assertTrue(component["cross_class_without_direct_near_edge"])
        self.assertEqual(component["review_priority"], 3)

    def test_validated_plan_controls_cross_split_priority_and_direct_edge_flag(self) -> None:
        """A proposed split conflict becomes P1 only with combined component evidence."""
        image_a = "Training/Alpha/a.jpg"
        image_b = "Testing/Beta/b.jpg"
        sha_a = digest("a")
        sha_b = digest("b")
        candidates = [
            candidate("near_00001", image_a, sha_a, "Alpha", "Training", image_b, sha_b, "Beta", "Testing")
        ]
        plan_by_path = {
            image_a: {
                "pixel_sha256": sha_a,
                "class_name": "Alpha",
                "source_provenance": "Training",
                "group_id": f"singleton_{sha_a}",
                "proposed_split": "Train",
            },
            image_b: {
                "pixel_sha256": sha_b,
                "class_name": "Beta",
                "source_provenance": "Testing",
                "group_id": f"singleton_{sha_b}",
                "proposed_split": "Test",
            },
        }
        canonical_metadata = {
            image_a: {"canonical_source_path": image_a, "is_canonical": True},
            image_b: {"canonical_source_path": image_b, "is_canonical": True},
        }
        _, components = self.analyze(
            candidates,
            plan_by_path=plan_by_path,
            canonical_metadata=canonical_metadata,
            plan_status="validated",
        )
        component = components[0]

        self.assertTrue(component["cross_class"])
        self.assertTrue(component["cross_split"])
        self.assertTrue(component["has_cross_split_near_edge"])
        self.assertEqual(component["cross_split_near_edge_count"], 1)
        self.assertEqual(component["review_priority"], 1)
        self.assertEqual(component["proposed_split_distribution"], {"Test": 1, "Train": 1})

    def test_html_payload_escapes_component_data_and_relative_urls_resolve(self) -> None:
        """Gallery embeds untrusted path text safely and keeps SageMaker-relative URLs."""
        image_a = "Training/Alpha/near_</script>.jpg"
        image_b = "Training/Alpha/regular image.jpg"
        candidates = [
            candidate("near_00001", image_a, digest("a"), "Alpha", "Training", image_b, digest("b"), "Alpha", "Training")
        ]
        graph, components = self.analyze(candidates)
        records = component_analysis.html_components(components, {})
        embedded_assets = {
            "figures": {
                "figures/near_duplicate_graph_overview.png": {
                    "status": "embedded",
                    "data_uri": "data:image/png;base64,cG5n",
                    "byte_count": 3,
                }
            },
            "images": {
                image_a: {
                    "status": "embedded",
                    "data_uri": "data:image/jpeg;base64,amVwZw==",
                    "byte_count": 4,
                    "width": 100,
                    "height": 100,
                },
                image_b: {
                    "status": "embedded",
                    "data_uri": "data:image/jpeg;base64,amVwZw==",
                    "byte_count": 4,
                    "width": 100,
                    "height": 100,
                },
            },
            "metrics": {"thumbnail_embedded_count": 2, "figure_embedded_count": 1},
        }
        page = component_analysis.render_html(
            records,
            {
                "component_count": 1,
                "raw_graph_node_count": 2,
                "canonical_group_count": 2,
                "raw_near_candidate_count": 1,
                "candidate_search_complete": True,
                "plan_enrichment_status": "unavailable",
            },
            20,
            embedded_assets,
        )

        self.assertIn("near_<\\/script>.jpg", page)
        self.assertNotIn("innerHTML", page)
        self.assertIn('data-figure-reference="figures/near_duplicate_graph_overview.png"', page)
        self.assertEqual(
            component_analysis.image_url(image_b),
            "../data/raw/classification/Training/Alpha/regular%20image.jpg",
        )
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
        for control_id in (
            "search",
            "classFilter",
            "crossClassFilter",
            "crossSplitFilter",
            "priorityFilter",
            "sort",
            "previous",
            "next",
        ):
            self.assertIn(f'id="{control_id}"', page)
        self.assertIn("renderNetwork", page)
        self.assertIn("galleryMore", page)
        self.assertEqual(
            component_analysis.image_url("Training/glioma_tumor/gg (152).jpg"),
            "../data/raw/classification/Training/glioma_tumor/gg%20%28152%29.jpg",
        )
        dashboard_url = (
            "https://example.invalid/jupyterlab/default/files/NeuroScope-AI/"
            "reports/near_duplicate_components.html"
        )
        base_url = urljoin(dashboard_url, "./")
        self.assertEqual(
            urljoin(base_url, "figures/near_duplicate_graph_overview.png"),
            "https://example.invalid/jupyterlab/default/files/NeuroScope-AI/"
            "reports/figures/near_duplicate_graph_overview.png",
        )
        self.assertEqual(
            urljoin(
                base_url,
                component_analysis.image_url(
                    "Training/glioma_tumor/gg (152).jpg"
                ),
            ),
            "https://example.invalid/jupyterlab/default/files/NeuroScope-AI/"
            "data/raw/classification/Training/glioma_tumor/gg%20%28152%29.jpg",
        )
        self.assertNotIn(
            "/jupyterlab/default/files/NeuroScope-AI",
            component_analysis.near_review.dashboard_document_base_markup(),
        )
        relative_validation = component_analysis.validate_html_relative_paths(
            graph["nodes"].values()
        )
        self.assertEqual(relative_validation["status"], "passed")
        self.assertEqual(relative_validation["checked_mri_node_urls"], 2)

    def test_html_only_refresh_preserves_component_csv_and_json(self) -> None:
        """Refreshing component URL markup writes only the existing HTML dashboard."""
        image_a = "Training/Alpha/a.jpg"
        image_b = "Training/Alpha/b.jpg"
        _, components = self.analyze(
            [
                candidate(
                    "near_00001",
                    image_a,
                    digest("a"),
                    "Alpha",
                    "Training",
                    image_b,
                    digest("b"),
                    "Alpha",
                    "Training",
                )
            ]
        )
        records = component_analysis.html_components(components, {})
        metrics = {
            "component_count": 1,
            "raw_graph_node_count": 2,
            "canonical_group_count": 2,
            "raw_near_candidate_count": 1,
            "candidate_search_complete": True,
            "plan_enrichment_status": "unavailable",
        }
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            html_path = directory / "near_duplicate_components.html"
            csv_path = directory / "near_duplicate_components.csv"
            json_path = directory / "near_duplicate_component_report.json"
            csv_path.write_text("reviewer state\npreserve\n", encoding="utf-8")
            json_path.write_text('{"analysis":"preserved"}\n', encoding="utf-8")
            legacy_page = component_analysis.render_html(records, metrics, 20).replace(
                component_analysis.near_review.dashboard_document_base_markup(), ""
            )
            html_path.write_text(legacy_page, encoding="utf-8")

            summary = component_analysis.refresh_component_html(
                html_path,
                directory / "data" / "raw" / "classification",
                component_analysis.asset_embedding.EmbeddingOptions(),
            )

            refreshed = html_path.read_text(encoding="utf-8")
            self.assertIn('<base href="./">', refreshed)
            self.assertIn("new URL(value, document.baseURI)", refreshed)
            self.assertIn("embeddedImages", refreshed)
            self.assertGreater(summary["html_size_after_bytes"], 0)
            self.assertEqual(csv_path.read_text(encoding="utf-8"), "reviewer state\npreserve\n")
            self.assertEqual(
                json_path.read_text(encoding="utf-8"), '{"analysis":"preserved"}\n'
            )
            payload = component_analysis.near_review.read_embedded_dashboard_payload(
                html_path, "component-data"
            )
            self.assertEqual(payload["components"], records)
            self.assertEqual(payload["metrics"], metrics)
            self.assertEqual(payload["pageSize"], 20)
            self.assertEqual(
                payload["embeddedImages"][image_a]["status"], "unavailable"
            )

    def test_component_html_refresh_preserves_existing_embedded_assets_or_fails(self) -> None:
        """A failed asset rebuild cannot replace a self-contained component dashboard."""
        image_a = "Training/Alpha/a.jpg"
        image_b = "Training/Alpha/b.jpg"
        _, components = self.analyze(
            [
                candidate(
                    "near_00004",
                    image_a,
                    digest("a"),
                    "Alpha",
                    "Training",
                    image_b,
                    digest("b"),
                    "Alpha",
                    "Training",
                )
            ]
        )
        records = component_analysis.html_components(components, {})
        metrics = {
            "component_count": 1,
            "raw_graph_node_count": 2,
            "canonical_group_count": 2,
            "raw_near_candidate_count": 1,
            "candidate_search_complete": True,
            "plan_enrichment_status": "unavailable",
        }
        embedded_assets = {
            "figures": {},
            "images": {
                image_a: {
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
            html_path = directory / "near_duplicate_components.html"
            html_path.write_text(
                component_analysis.render_html(records, metrics, 20, embedded_assets),
                encoding="utf-8",
            )
            before = html_path.read_bytes()

            with self.assertRaises(component_analysis.ComponentInputError):
                component_analysis.refresh_component_html(
                    html_path,
                    directory / "data" / "raw" / "classification",
                    component_analysis.asset_embedding.EmbeddingOptions(),
                )

            self.assertEqual(html_path.read_bytes(), before)

    def test_component_html_refresh_refuses_to_replace_newer_dashboard_content(self) -> None:
        """A stale component refresh cannot overwrite a newer dashboard publication."""
        image_a = "Training/Alpha/a.jpg"
        image_b = "Training/Alpha/b.jpg"
        _, components = self.analyze(
            [
                candidate(
                    "near_00006",
                    image_a,
                    digest("a"),
                    "Alpha",
                    "Training",
                    image_b,
                    digest("b"),
                    "Alpha",
                    "Training",
                )
            ]
        )
        records = component_analysis.html_components(components, {})
        metrics = {
            "component_count": 1,
            "raw_graph_node_count": 2,
            "canonical_group_count": 2,
            "raw_near_candidate_count": 1,
            "candidate_search_complete": True,
            "plan_enrichment_status": "unavailable",
        }
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            html_path = directory / "near_duplicate_components.html"
            html_path.write_text(component_analysis.render_html(records, metrics, 20), encoding="utf-8")
            newer_content = "<html><body>newer component dashboard</body></html>"

            def publish_newer_dashboard(*_args: object, **_kwargs: object) -> None:
                html_path.write_text(newer_content, encoding="utf-8")

            with patch.object(
                component_analysis.near_review,
                "preserve_previously_embedded_assets_or_fail",
                side_effect=publish_newer_dashboard,
            ), self.assertRaises(component_analysis.ComponentInputError):
                component_analysis.refresh_component_html(
                    html_path,
                    directory / "data" / "raw" / "classification",
                    component_analysis.asset_embedding.EmbeddingOptions(),
                )

            self.assertEqual(html_path.read_text(encoding="utf-8"), newer_content)

    def test_component_dashboard_rejects_invalid_ledger_metadata(self) -> None:
        """The dashboard rejects an event that lacks the ledger's audit requirements."""
        image_a = "Training/Alpha/a.jpg"
        image_b = "Training/Alpha/b.jpg"
        _, components = self.analyze(
            [
                candidate(
                    "near_00005",
                    image_a,
                    digest("a"),
                    "Alpha",
                    "Training",
                    image_b,
                    digest("b"),
                    "Alpha",
                    "Training",
                )
            ]
        )
        records = component_analysis.html_components(components, {})
        with TemporaryDirectory() as temporary_directory:
            ledger_path = Path(temporary_directory) / "data_integrity_review_decisions.csv"
            with ledger_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output, fieldnames=component_analysis.INTEGRITY_DECISION_LEDGER_FIELDS
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "event_id": "integrity_component_invalid",
                        "subject_type": "component",
                        "subject_id": records[0]["component_id"],
                        "decision": "uncertain",
                        "reviewer_notes": "",
                        "reviewer_id": "reviewer-1",
                        "reviewed_at_utc": "not-a-timestamp",
                        "evidence_references": "",
                        "review_status": "not-recorded",
                    }
                )
            ledger_before = ledger_path.read_bytes()

            with self.assertRaises(component_analysis.ComponentInputError):
                component_analysis.merge_component_decision_ledger(records, ledger_path)

            self.assertEqual(ledger_path.read_bytes(), ledger_before)

    def test_component_dashboard_merges_ledger_decisions_read_only(self) -> None:
        """The component refresh displays ledger state without replacing its history."""
        image_a = "Training/Alpha/a.jpg"
        image_b = "Testing/Beta/b.jpg"
        _, components = self.analyze(
            [
                candidate(
                    "near_00003",
                    image_a,
                    digest("a"),
                    "Alpha",
                    "Training",
                    image_b,
                    digest("b"),
                    "Beta",
                    "Testing",
                    0,
                )
            ]
        )
        records = component_analysis.html_components(components, {})
        metrics = {
            "component_count": 1,
            "raw_graph_node_count": 2,
            "canonical_group_count": 2,
            "raw_near_candidate_count": 1,
            "candidate_search_complete": True,
            "plan_enrichment_status": "unavailable",
        }
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            html_path = directory / "near_duplicate_components.html"
            ledger_path = directory / "data_integrity_review_decisions.csv"
            with ledger_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output, fieldnames=component_analysis.INTEGRITY_DECISION_LEDGER_FIELDS
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "event_id": "integrity_component_1",
                        "subject_type": "component",
                        "subject_id": records[0]["component_id"],
                        "decision": "uncertain",
                        "reviewer_notes": "needs another review",
                        "reviewer_id": "reviewer-1",
                        "reviewed_at_utc": "2027-01-01T00:00:00Z",
                        "evidence_references": "component_report#component_1",
                        "review_status": "recorded",
                    }
                )
            ledger_before = ledger_path.read_bytes()
            html_path.write_text(component_analysis.render_html(records, metrics, 20), encoding="utf-8")

            component_analysis.refresh_component_html(
                html_path,
                directory / "data" / "raw" / "classification",
                component_analysis.asset_embedding.EmbeddingOptions(),
                decision_ledger_path=ledger_path,
            )

            page = html_path.read_text(encoding="utf-8")
            payload = component_analysis.near_review.read_embedded_dashboard_payload(
                html_path, "component-data"
            )
            self.assertIn("reviewStats", page)
            self.assertIn("Review progress", page)
            self.assertIn("Pending P1 reviews", page)
            self.assertIn("Confirmed same-image variants", page)
            self.assertIn("Uncertain decisions", page)
            self.assertIn("Cross-class components / unresolved", page)
            self.assertIn("Cross-split components / non-distinct risk", page)
            self.assertEqual(payload["components"][0]["reviewer_decision"], "uncertain")
            self.assertEqual(payload["components"][0]["review_status"], "reviewed")
            self.assertEqual(
                payload["components"][0]["review_events"][0]["evidence_references"],
                "component_report#component_1",
            )
            self.assertEqual(ledger_path.read_bytes(), ledger_before)

    def test_html_only_refresh_embeds_local_component_assets(self) -> None:
        """Component refresh embeds local thumbnails and figures without touching sidecars."""
        image_a = "Training/Alpha/a.jpg"
        image_b = "Training/Alpha/b.jpg"
        _, components = self.analyze(
            [
                candidate(
                    "near_00002",
                    image_a,
                    digest("a"),
                    "Alpha",
                    "Training",
                    image_b,
                    digest("b"),
                    "Alpha",
                    "Training",
                )
            ]
        )
        records = component_analysis.html_components(components, {})
        metrics = {
            "component_count": 1,
            "raw_graph_node_count": 2,
            "canonical_group_count": 2,
            "raw_near_candidate_count": 1,
            "candidate_search_complete": True,
            "plan_enrichment_status": "unavailable",
        }
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            data_root = directory / "data" / "raw" / "classification"
            figures_root = directory / "reports" / "figures"
            first_image = data_root / image_a
            second_image = data_root / image_b
            first_image.parent.mkdir(parents=True)
            second_image.parent.mkdir(parents=True, exist_ok=True)
            figures_root.mkdir(parents=True)
            Image.new("L", (640, 320), color=120).save(first_image, format="JPEG")
            Image.new("L", (320, 640), color=80).save(second_image, format="JPEG")
            Image.new("RGB", (40, 20), color=(20, 100, 180)).save(
                figures_root / "chart.png", format="PNG"
            )
            html_path = directory / "near_duplicate_components.html"
            csv_path = directory / "near_duplicate_components.csv"
            json_path = directory / "near_duplicate_component_report.json"
            html_path.write_text(
                component_analysis.render_html(records, metrics, 20), encoding="utf-8"
            )
            csv_path.write_text("reviewer state\npreserved\n", encoding="utf-8")
            json_path.write_text('{"status":"preserved"}\n', encoding="utf-8")
            before_bytes = html_path.stat().st_size
            with patch.object(component_analysis, "FIGURES_DIR", figures_root), patch.object(
                component_analysis, "FIGURE_REFERENCES", {"chart": "figures/chart.png"}
            ):
                summary = component_analysis.refresh_component_html(
                    html_path,
                    data_root,
                    component_analysis.asset_embedding.EmbeddingOptions(
                        thumbnail_max_width=128,
                        thumbnail_max_height=128,
                        max_thumbnail_bytes=20_000,
                        max_figure_bytes=20_000,
                        max_total_bytes=100_000,
                    ),
                )
            payload = component_analysis.near_review.read_embedded_dashboard_payload(
                html_path, "component-data"
            )
            self.assertEqual(payload["embeddedFigures"]["figures/chart.png"]["status"], "embedded")
            self.assertEqual(payload["embeddedImages"][image_a]["status"], "embedded")
            self.assertTrue(
                payload["embeddedImages"][image_a]["data_uri"].startswith(
                    "data:image/jpeg;base64,"
                )
            )
            self.assertGreater(summary["html_size_after_bytes"], before_bytes)
            self.assertEqual(summary["html_size_before_bytes"], before_bytes)
            self.assertEqual(csv_path.read_text(encoding="utf-8"), "reviewer state\npreserved\n")
            self.assertEqual(json_path.read_text(encoding="utf-8"), '{"status":"preserved"}\n')

    def test_component_csv_has_required_summary_and_member_fields(self) -> None:
        """CSV rows expose the requested summary columns and unambiguous member paths."""
        image_a = "Training/Alpha/a.jpg"
        image_b = "Training/Alpha/b.jpg"
        _, components = self.analyze(
            [candidate("near_00001", image_a, digest("a"), "Alpha", "Training", image_b, digest("b"), "Alpha", "Training")]
        )
        row = component_analysis.component_csv_rows(components)[0]
        fields = component_analysis.component_csv_fieldnames()

        for required in (
            "component_id",
            "node_count",
            "canonical_group_count",
            "edge_count",
            "class_distribution",
            "proposed_split_distribution",
            "cross_class",
            "cross_split",
            "minimum_hamming_distance",
            "maximum_hamming_distance",
            "review_priority",
            "member_image_paths",
        ):
            self.assertIn(required, fields)
            self.assertIn(required, row)
        self.assertEqual(json.loads(row["member_image_paths"]), [image_a, image_b])
        report_record = component_analysis.component_report_records(components)[0]
        self.assertEqual(report_record["member_images"][0]["pixel_sha256"], digest("a"))
        self.assertEqual(report_record["near_duplicate_edges"][0]["candidate_ids"], ["near_00001"])

    def test_high_resolution_png_figures_are_created_for_synthetic_component(self) -> None:
        """All required visualizations render as PNGs from a synthetic graph."""
        image_a = "Training/Alpha/a.jpg"
        image_b = "Testing/Beta/b.jpg"
        _, components = self.analyze(
            [
                candidate(
                    "near_00001",
                    image_a,
                    digest("a"),
                    "Alpha",
                    "Training",
                    image_b,
                    digest("b"),
                    "Beta",
                    "Testing",
                )
            ]
        )
        with TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            figure_paths = {
                name: temporary_path / f"{name}.png"
                for name in component_analysis.FIGURE_PATHS
            }
            with patch.object(component_analysis, "FIGURE_PATHS", figure_paths):
                generated = component_analysis.create_figures(components, max_network_components=3)
            self.assertEqual(set(generated), set(figure_paths))
            for path in figure_paths.values():
                self.assertTrue(path.is_file())
                self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
