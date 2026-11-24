# Near Duplicate Review System

The Near Duplicate Review System creates a **read-only** HTML gallery, review queue, quantitative report, and PNG charts for Classification pHash candidates. It does not delete, move, relabel, merge, or re-split MRI data.

## Required SageMaker inputs

Run after the quality audit, group split planner, and group split validator have produced these files:

```text
reports/classification_quality_report.json
reports/exact_duplicates.csv
reports/near_duplicates.csv
reports/leakage_analysis_report.json
reports/classification_source_manifest.csv
reports/classification_group_split_plan.csv
reports/group_split_plan_report.json
reports/group_split_validation_report.json
reports/near_duplicate_cross_class_review.csv
reports/near_duplicate_cross_provenance_review.csv
reports/near_duplicate_planned_cross_split_review.csv
```

The review script requires the plan report to have `plan_status: proposed_requires_validation` and the validation report to have `validation_status: passed`. It verifies report hashes, CSV schemas, candidate metadata, exact-group relationships, and proposed-split consistency before filling plan-derived fields.

## SageMaker command

From the SageMaker project root:

```bash
cd /home/sagemaker-user/NeuroScope-AI
python scripts/generate_near_duplicate_review.py
```

The default behavior refuses to overwrite an existing review queue, HTML gallery, report, or chart. The review queue is immutable once created. `--overwrite-output` can replace only non-queue generated artifacts when no queue exists; do not use it to reset a review workflow:

```bash
python scripts/generate_near_duplicate_review.py --overwrite-output
```

A provenance-only queue can be created when the complete plan artifact set is unavailable. It leaves proposed split fields unavailable rather than inferring them from the original Training/Testing folders:

```bash
python scripts/generate_near_duplicate_review.py --allow-missing-plan
```

Use `--skip-image-verification` only when a metadata-only review is needed. By default, the script reads each unique referenced source image in SageMaker and checks its dimensions and mode against `near_duplicates.csv`.

## Outputs

```text
reports/near_duplicate_review_queue.csv
reports/near_duplicate_review_report.json
reports/near_duplicate_review.html
reports/figures/near_duplicate_review_hamming_distance.png
reports/figures/near_duplicate_review_cross_split_distribution.png
reports/figures/near_duplicate_review_cross_class_matrix.png
reports/figures/near_duplicate_review_priority_distribution.png
reports/figures/near_duplicate_review_class_counts.png
```

`near_duplicate_review_queue.csv` starts with `review_status=pending`. Reviewers may use only these decision values:

```text
same_image_variant
likely_related
distinct_images
uncertain
```

A reviewer decision is evidence for future governance review. It does not automatically change source images, classes, Exact Duplicate groups, or proposed split assignments.
## Review progress dashboard

The pair gallery now displays review progress, pending existing-P1 pair count, explicit human decision counts, cross-class conflict overview, and cross-split risk overview. These counts distinguish automatic candidates from reviewer decisions.

To update the gallery after reviewers edit the existing queue, use the HTML-only refresh path:

```bash
python scripts/generate_near_duplicate_review.py \
  --refresh-html-only \
  --review-queue reports/near_duplicate_review_queue.csv
```

The refresh reads the companion queue only to display its `review_status`, `reviewer_decision`, `reviewer_notes`, `reviewer_id`, and `reviewed_at_utc` fields. It validates pair-ID coverage, allowed decisions, and an explicit UTC timestamp for every nonblank decision, then rewrites only the requested HTML file with embedded Data URI assets. It does not modify the CSV queue, review JSON, charts, MRI files, labels, Exact Duplicate groups, or split plan.

`--overwrite-output` remains opt-in for non-queue generated artifacts, but it never replaces an existing pair queue. If a queue already exists, whether or not it contains reviewer work, use the Data Integrity Review ledger and the HTML-only refresh path instead.
If a previously embedded MRI thumbnail or figure cannot be regenerated under the current source availability or embedding limits, the refresh fails before replacing the existing HTML. It never silently replaces a working Data URI with a placeholder.
The HTML-only refresh uses a content-version check and a cooperating file lock. If another dashboard refresh or generator updates the HTML while the refresh is preparing assets, the stale refresh stops rather than replacing newer review state or newly embedded Data URIs.
Initial queue publication occurs only after the generated HTML and JSON sidecars are ready. If the first run stops before the queue is published, no decision-bearing queue is left behind, so a safe rerun can rebuild the incomplete generated sidecars. Once the queue exists, use the refresh and ledger workflows rather than regeneration.