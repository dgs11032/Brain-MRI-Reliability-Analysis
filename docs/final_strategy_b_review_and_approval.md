# Final Strategy B Review and Dataset Approval

This workflow prepares a **conservative, non-activated** final dataset candidate from the existing Leakage-Safe Split v2 Strategy B evidence. It does not move, delete, copy, relabel, or materialize MRI images. It does not train a model.

The commands must run only from the approved SageMaker clone:

```text
/home/sagemaker-user/NeuroScope-AI
```

The local macOS checkout is for code development and offline tests only.

## Evidence inputs

The review dashboard reads the existing Strategy B sidecars at runtime:

```text
reports/split_v2/strategy_b/validation_report.json
reports/split_v2/strategy_b/evaluation_report.json
reports/split_v2/strategy_b/unresolved_near_duplicate_risk.csv
reports/split_v2/strategy_b/cross_class_conflicts.csv
reports/split_v2/strategy_b/classification_split_manifest_v2.csv
```

It also verifies the Strategy B source manifest, optimization log, root comparison JSON/CSV, candidate status, and the current EXIF-normalized decoded-pixel SHA-256 of every MRI displayed for review. The final candidate and approval actions revalidate the original baseline evidence, current source inventory, current append-only ledger, reference split-plan bundle, and Strategy B bundle.

The observed SageMaker counts belong in the reports generated from those inputs. They are not embedded in the implementation.

## 1. Repair the v2 comparison HTML rendering

The refresh replaces **only** `comparison.html`. It reads `comparison.json`, `comparison.csv`, and the existing PNG figures, then renders chart pixels from bounded Data URIs. This avoids external image fetches from a JupyterLab blob iframe.

```bash
cd /home/sagemaker-user/NeuroScope-AI
python scripts/generate_leakage_safe_split_v2.py \
  --output-dir reports/split_v2 \
  --refresh-comparison-html-only
```

The command does not overwrite `comparison.json`, `comparison.csv`, manifests, validation reports, PNGs, review queues, the decision ledger, or source images. A stale concurrent HTML refresh fails rather than replacing newer HTML. If an image that was already embedded cannot be embedded again, the refresh fails and preserves the prior page.

## 2. Create the Strategy B final-review dashboard

```bash
python scripts/strategy_b_final_review.py \
  --strategy-b-dir reports/split_v2/strategy_b \
  --output-dir reports/split_v2/final_strategy_b_review_v1
```

Open the generated page as a served file in SageMaker JupyterLab, such as **Open in New Tab**:

```text
reports/split_v2/final_strategy_b_review_v1/strategy_b_final_review.html
```

The dashboard includes:

- Strategy B executive counts from the actual evaluation report
- Existing validated split, Strategy A, and Strategy B comparison table
- Class distribution, risk reduction, and optimization convergence charts
- One deduplicated review subject per candidate ID across residual cross-split and cross-class evidence
- Filters for residual risk, P1, cross-class, class, decision state, text search, sorting, and pagination
- Side-by-side bounded MRI thumbnails, modal zoom, original-image links, labels, exact groups, proposed splits, pHash distance, and similarity
- Current ledger decision-state overlay when a relevant append-only ledger event exists
- Browser-only decision draft import/export controls

Visible images and charts are embedded Data URIs. Original MRI links are optional explicit actions; they are not used as image `src` values for normal dashboard rendering.

The dashboard is a review interface only. It does not establish duplicate identity, patient identity, a label correction, or an approved dataset.

### HTML-only dashboard refresh

After ledger decisions are imported, refresh only the dashboard HTML:

```bash
python scripts/strategy_b_final_review.py \
  --output-dir reports/split_v2/final_strategy_b_review_v1 \
  --refresh-html-only
```

This refresh does not rewrite dashboard JSON, figures, Strategy B CSV/JSON files, source images, labels, review queues, or the ledger.

## 3. Record decisions with the existing ledger schema

The browser can export selected draft decisions as a CSV with the exact existing ledger fields:

```text
event_id
subject_type
subject_id
decision
reviewer_notes
reviewer_id
reviewed_at_utc
evidence_references
review_status
```

Allowed decisions remain unchanged:

```text
same_image_variant
likely_related
distinct_images
uncertain
```

Exporting a CSV from static HTML does **not** write any server-side file. Upload or place the draft below the SageMaker project, then run a dry validation first:

```bash
python scripts/strategy_b_final_review.py \
  --import-decisions reports/split_v2/final_strategy_b_review_v1/decision_drafts/review.csv \
  --output-dir reports/split_v2/final_strategy_b_review_v1
```

Only after reviewing the dry-run result, append it explicitly:

```bash
python scripts/strategy_b_final_review.py \
  --import-decisions reports/split_v2/final_strategy_b_review_v1/decision_drafts/review.csv \
  --apply-import \
  --output-dir reports/split_v2/final_strategy_b_review_v1
```

The importer rebuilds the current validated review catalog, requires the exact ledger schema, validates all rows before its first append, rejects duplicate event IDs and unsupported subject IDs or decisions, and calls the existing append-only `append_decision()` function. It writes a create-only import intent before the first append and a create-only result record after success or partial failure, so any partial append remains auditable. It never replaces the ledger or the legacy pair-review queue.

After an append, regenerate the derived integrity summary explicitly:

```bash
python scripts/data_integrity_review.py --overwrite-summary
```

A conflicting human decision remains `conflicting_human_decisions`. The workflow does not choose a latest or majority result.

## 4. Create the conservative final dataset candidate

The policy is `strategy-b-conservative-direct-exclusion-v1`.

It preserves Strategy B assignments for included groups and excludes an entire affected canonical exact group when:

1. a current unresolved **direct** candidate still crosses Strategy B Train/Validation/Test splits;
2. a current unresolved direct cross-class candidate affects the group;
3. a direct human-confirmed same-image relationship crosses the historical Strategy B assignment **or has conflicting class labels**; or
4. Strategy B already assigned the group to `Quarantine`.

Exclusion is an auditable conservative policy action. It does not claim an unresolved pHash pair is a confirmed duplicate, does not use pHash transitivity, does not treat graph components as patients, and does not relabel any class.

Use a new output directory for each candidate run:

```bash
python scripts/final_strategy_b_dataset.py candidate \
  --strategy-b-dir reports/split_v2/strategy_b \
  --output-dir reports/split_v2/final_dataset_candidate_v1
```

The candidate output contains:

```text
reports/split_v2/final_dataset_candidate_v1/
├── final_source_manifest.csv
├── final_split_manifest.csv
├── final_exclusions.csv
├── final_validation_report.json
└── final_dataset_policy_report.json
```

It reports included and excluded canonical groups, exclusions and evidence candidate IDs, per-class and per-split counts, class-balance changes, zero remaining known unresolved direct cross-split relationships between included samples, zero remaining unresolved direct cross-class relationships between included samples, exact-group isolation, source before/after fingerprints, assignment fingerprint, and current evidence fingerprint.

The generator is create-only. It refuses existing output directories and leaves an `.incomplete_candidate_bundle` marker if publication is interrupted.

## 5. Explicit approval and freeze

Review the final policy and validation reports before approval. Approval requires a fresh source snapshot, matching current review/input evidence fingerprint, unchanged parent Strategy B artifacts, final-manifest integrity, passed final checks, and an explicit human command.

```bash
python scripts/final_strategy_b_dataset.py approve \
  --strategy-b-dir reports/split_v2/strategy_b \
  --final-candidate-dir reports/split_v2/final_dataset_candidate_v1 \
  --approval-output-dir reports/split_v2/approvals/final_dataset_candidate_v1_approval_20261124 \
  --approve \
  --approver-id reviewer@example.org \
  --approval-rationale 'Reviewed final exclusions, residual direct-risk checks, and evidence fingerprints.'
```

The command creates a new create-only directory containing:

```text
approved_final_split_manifest.csv
approval_record.json
```

The approved manifest has status `approved_frozen_not_activated`. It is hash-bound to the final candidate, current evidence, source fingerprint, and approval metadata. Approval does not materialize a dataset, activate a training input, modify the final candidate, alter source images, or start model training.

## Remaining limitations

- Patient, study, acquisition, accession, and series independence remain unverified because no such identifiers are present in the evidence.
- pHash remains a direct visual-similarity review signal, not duplicate identity proof.
- The approval record asserts the supplied approver ID but does not implement a cryptographic signature or external authorization system.
- A future dataset materialization or training consumer must require and revalidate `approval_record.json`. No such consumer is introduced by this workflow.
