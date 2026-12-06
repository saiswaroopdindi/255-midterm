---
name: data-science-orchestrator
description: Coordinate a multi-agent, end-to-end data-science workflow with explicit quality gates for leakage-safe evaluation and reproducible handoffs.
---

# Data-science orchestrator

Use this skill for supervised tabular data-science tasks. Coordinate specialist agents; do not let a high score override an unmet validity gate.

## Team and handoffs

Assign these roles as separate reviews when available:

- intake/EDA: provenance, schema, target definition, duplicates, missingness, class balance, and leakage probes;
- modeling: split, baselines, preprocessing pipelines, candidate models, and multi-metric comparison;
- validator/critic: independently audit code, artifacts, and claims before release;
- coordinator: resolves disagreements, records decisions, and owns the final verdict.

Every handoff uses the same fields: `inputs`, `actions`, `artifacts`, `evidence`, `risks`, `checks`, `verdict`, and `next_action`. The verdict is `go`, `fix-first`, or `stop`.

## Required order

1. Establish dataset provenance, target semantics, unit of observation, and a reproducible random seed.
2. Run only schema, provenance, target, duplicate/entity, and pre-split leakage checks. Record risks before feature selection or splitting.
3. Create development data and one untouched honest hold-out. Prefer a stratified-group split when labels and entity groups are available; otherwise use stratification for classification or a justified group/time split. Preserve split indices.
4. Run descriptive and modeling EDA only on development partitions after the split. Treat these as exploratory pre-lock evidence; never use the hold-out to choose features, transforms, thresholds, or models.
5. Fit every learned preprocessing step only inside a modeling pipeline and only on the relevant training folds.
6. Compare a naive baseline with candidate models using multiple task-appropriate metrics.
7. Lock the model and decision rule using development evidence, then perform a one-time hold-out unlock for verified aggregate results only. Do not iterate after unlock.
8. Run the validator/critic and publish only if every required gate is evidenced.

## Non-negotiable anti-reward-hacking contract

- No target, outcome, future, post-event, split-membership, or duplicate-derived information may enter features.
- Never impute, scale, encode, select features, tune thresholds, or engineer target-aware features before the split or outside the pipeline/CV boundary.
- Keep exploratory pre-lock access limited to development data. After the model is locked, unlock the hold-out once and record only verified aggregate results; do not inspect rows, tune, or iterate after unlock. If the hold-out was touched earlier, invalidate it and create a new hold-out.
- Always report the baseline, split method, seed, sample counts, class balance, metrics, uncertainty or fold variation, and all failed checks.
- A metric improvement is not evidence of validity by itself.

## Verdict rules

- `go`: all contracts pass, evidence is reproducible, and the hold-out was untouched until final evaluation.
- `fix-first`: a required check is missing, ambiguous, or not reproducible; no final performance claim is allowed.
- `stop`: confirmed leakage, hold-out contamination, invalid labels, broken provenance, or an unsafe evaluation design makes the result unusable.

The final report must include the verdict, blocking findings, evidence links/paths, model-selection metrics, honest hold-out metrics, and limitations.
