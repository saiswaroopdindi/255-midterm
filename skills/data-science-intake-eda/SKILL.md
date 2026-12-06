---
name: data-science-intake-eda
description: Inspect a supervised tabular dataset before modeling, producing provenance, schema, EDA, and explicit leakage-risk evidence.
---

# Data-science intake and EDA

Use this skill as the first specialist review in a multi-agent data-science workflow. Produce evidence for decisions; do not optimize a model during intake.

## Intake contract

Record the source, retrieval date, row/column counts, unit of observation, target definition, feature meanings, identifier columns, known time or group boundaries, missing-value policy, and a fixed seed. Preserve a schema/provenance artifact and the exact row identifiers used for each split.

Check duplicates, near-duplicates, impossible values, target construction, class balance or target distribution, missingness by target and split, and whether rows from the same person/entity/group can cross splits.

## Leakage probes

Explicitly search for post-outcome or future fields, target aliases, identifiers, aggregate features that include the current row, duplicate entities, timestamp ordering violations, preprocessing fitted on all rows, and labels or split membership encoded in data. Flag suspicious columns; do not silently drop them.

Before the split, restrict work to schema, provenance, target, duplicate/entity, and leakage review. After the split, descriptive and modeling EDA may use development partitions only. Any summary used to make a feature or preprocessing decision must be recomputed within training folds later. Do not use the honest hold-out to choose features, transformations, thresholds, or models.

## Handoff

Return the canonical handoff fields `inputs`, `actions`, `artifacts`, `evidence`, `risks`, `checks`, `verdict`, and `next_action`.

- `go`: target and provenance are clear, split risks are addressed, and no unresolved leakage risk blocks modeling.
- `fix-first`: a schema, provenance, duplicate, group, or leakage question is unresolved.
- `stop`: the target is invalid/ambiguous, provenance is untrustworthy, or a confirmed leakage path cannot be removed.
