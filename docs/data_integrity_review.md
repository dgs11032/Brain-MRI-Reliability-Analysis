# Data Integrity Review Workflow

This workflow turns the existing duplicate and split-planning evidence into a reproducible **manual review** process before any model training. It does not train or retrain models. It does not modify, move, copy, delete, relabel, merge, or re-split MRI data.

## Evidence consumed

The integrity summary reads these immutable baseline artifacts:

```text
reports/classification_quality_report.json
reports/exact_duplicates.csv
reports/near_duplicates.csv
reports/leakage_analysis_report.json
```

It verifies the leakage report's passed provenance hashes before using the baseline evidence. If the complete validated proposed-split artifact set exists, it also verifies and uses:

```text
reports/classification_source_manifest.csv
reports/classification_group_split_plan.csv
reports/group_split_plan_report.json
reports/group_split_validation_report.json
reports/near_duplicate_cross_class_review.csv
reports/near_duplicate_cross_provenance_review.csv
reports/near_duplicate_planned_cross_split_review.csv
```

The workflow reuses `reports/near_duplicate_component_report.json` only when its baseline provenance, relevant validated-plan provenance, and deterministic graph-evidence fingerprint match the current evidence. It computes the current graph in memory for that comparison; if the report is unavailable, it uses that same in-memory component evidence. It never writes a replacement component report.

`Training` and `Testing` are always reported as **original source-folder provenance**. They are not treated as proposed `Train`/`Validation`/`Test` assignments.

## Priority mapping

The existing pair dashboard has P1–P5 and the component dashboard has P1–P4. The integrity workflow retains those fields and adds an explicitly documented P1–P3 ordering:

| Integrity tier | Review scope | Mapping to existing evidence |
| --- | --- | --- |
| **P1** | Direct cross-class evidence, original Training/Testing or validated planned-split evidence, and direct pHash distance 0 evidence | Existing pair P1–P4 map to integrity P1. Existing component direct conflicting edges and direct distance-0 edges map to integrity P1. |
| **P2** | Components spanning three or more canonical groups, component-level original-provenance or proposed-split relationships without a direct conflicting edge, and potential label-consistency investigations | Existing pair P5 can become P2 only because its component is ambiguous. Existing component P1–P4 can map to P2 when the risk is component-level rather than a direct edge. |
| **P3** | Remaining lower-risk pHash candidates and simple components | Existing pair P5 and component P4 remain lower priority when no P1/P2 condition applies. |

A P1/P2/P3 tier is a review order only. It does **not** confirm duplicate identity, patient identity, label error, or leakage. Connected pHash components are never treated as transitive identity claims.

## Decision ledger

The durable append-only ledger is:

```text
reports/data_integrity_review_decisions.csv
```

Each event records:

```text
event_id
subject_type                 # candidate, component, or exact_group
subject_id
reviewer decision            # same_image_variant, likely_related, distinct_images, uncertain
reviewer_notes               # optional
reviewer_id                  # optional
reviewed_at_utc
evidence_references
review_status
```

The CSV field is named `decision`; it uses the same four decision values as the existing pair-review queue. New decisions are appended, never replaced. If two human sources give different nonblank decisions for the same subject, the summary reports `conflicting_human_decisions` as unresolved rather than selecting a winner.

The workflow also reads `reports/near_duplicate_review_queue.csv` when it exists. That queue remains read-only to this workflow, and its nonblank pair decisions are included in the summary only when they include a valid `reviewed_at_utc` timestamp. Do not change pair evidence columns when recording a reviewer decision.

## SageMaker commands

Run commands from the approved SageMaker clone:

```bash
cd /home/sagemaker-user/NeuroScope-AI
```

Generate the summary when the complete validated split-plan artifact set exists:

```bash
python scripts/data_integrity_review.py
```

If plan artifacts are intentionally unavailable, make that limitation explicit:

```bash
python scripts/data_integrity_review.py --allow-missing-plan
```

On later summary refreshes, only replace the derived summary, never a decision source:

```bash
python scripts/data_integrity_review.py --overwrite-summary
```

Append a component decision and regenerate the derived summary:

```bash
python scripts/data_integrity_review.py \
  --record-decision uncertain \
  --decision-subject-type component \
  --decision-subject-id 'component_<id-from-summary>' \
  --reviewer-id 'reviewer@example.org' \
  --reviewer-notes 'Direct relationships require a second expert review.' \
  --evidence-references 'reports/near_duplicate_component_report.json#component_<id-from-summary>' \
  --overwrite-summary
```

Append a candidate decision to the ledger when a unified integrity record is needed:

```bash
python scripts/data_integrity_review.py \
  --record-decision same_image_variant \
  --decision-subject-type candidate \
  --decision-subject-id 'near_00001' \
  --reviewer-id 'reviewer@example.org' \
  --evidence-references 'reports/near_duplicates.csv#candidate_id=near_00001' \
  --overwrite-summary
```

For pair-gallery progress, record the human decision in the existing `near_duplicate_review_queue.csv` reviewer fields, then refresh only the HTML. The refresh reads the queue but does not rewrite it, its report JSON, figures, source images, labels, or split plan:

```bash
python scripts/generate_near_duplicate_review.py \
  --refresh-html-only \
  --review-queue reports/near_duplicate_review_queue.csv
```

Refresh the component dashboard after ledger component decisions. This modifies only `reports/near_duplicate_components.html` and retains embedded Data URI rendering. If an asset that was already embedded cannot be regenerated under the current source availability and embedding limits, the refresh fails before replacing the existing HTML:

```bash
python scripts/analyze_near_duplicate_components.py \
  --refresh-html-only \
  --decision-ledger reports/data_integrity_review_decisions.csv
```

Open the resulting HTML files as served SageMaker/JupyterLab files, such as **Open in New Tab**. Do not rely on an editor preview for MRI URLs.

## Summary interpretation

`reports/data_integrity_summary.json` keeps three separate sections:

- `automatic_candidates`: detected pHash candidates, components, priority reasons, and immutable exact-evidence aggregates. These are not confirmations.
- `human_confirmed_findings`: only final human determinations (`same_image_variant` or `distinct_images`) from the append-only ledger or existing pair queue.
- `unresolved_cases`: pending, uncertain, likely-related, conflicting, and cross-class findings that still require human assessment.

The `split_safety_assessment` distinguishes original Training/Testing provenance from a validated proposed `Train`/`Validation`/`Test` plan. It lists confirmed or unresolved same-image-variant relationships spanning a validated proposed split, cross-class cases needing review, component investigations, and potential leakage risks. Its recommendations are future-split guidance only; it never changes the validated plan.

The component-dashboard refresh validates the ledger's complete event schema, allowed decision, UTC timestamp, evidence reference, and `recorded`/`reviewed` status before it shows a component as reviewed. It carries component event IDs, notes, timestamps, evidence references, and statuses in its embedded audit payload. Invalid ledger content stops the refresh without modifying the existing HTML or ledger.

Both HTML-only refresh commands use a content-version check and a cooperating advisory lock. A stale concurrent refresh fails instead of replacing newer review-state content or a newly embedded Data URI with an unavailable placeholder.

For split safety, only direct candidate relationships are reported as confirmed or unresolved same-image relationships. A component-level decision is kept under `component_reviews_spanning_planned_splits` and `component_investigations`; it never asserts that every member of a connected component has the same image or belongs to one patient.
A `same_image_variant` decision recorded against a component remains scoped to that component review record. It is not a transitive finding about every component member; direct candidate evidence remains the only source for pair-level same-image relationships in the split-safety assessment.