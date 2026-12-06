---
name: data-science-modeling
description: Build and compare leakage-safe supervised tabular models with stratified splits, pipeline-only preprocessing, baselines, multi-metric evaluation, and an honest hold-out.
---

# Data-science modeling

Use this skill after intake/EDA has defined a valid target and split unit. Keep all modeling decisions reproducible and auditable.

## Evaluation design

When entity groups and labels are available, prefer a reproducible stratified-group split or `StratifiedGroupKFold` so related rows cannot cross partitions. Without groups, use stratified train/validation splitting or stratified cross-validation for classification. For temporal data, use a time-aware split. If group and stratification constraints cannot be combined, document the trade-off and preserve indices. Keep one independent hold-out untouched until the final locked evaluation.

Create a simple baseline first: majority-class or prior predictor for classification, and mean/median predictor for regression. Compare candidates against it with multiple task-appropriate metrics. Classification should normally include balanced accuracy, precision, recall, F1, and ROC-AUC or PR-AUC when defined; regression should normally include MAE, RMSE, and R². State which metric drives selection and why.

## Pipeline contract

All imputation, encoding, scaling, feature selection, resampling, and learned feature engineering must be inside a single pipeline or equivalent fold-safe composition. Fit it only on training folds. Never preprocess the full dataset, use target-derived features, tune thresholds on the hold-out, or select features after seeing hold-out results.

Keep the candidate search bounded and reproducible. Record seed, folds, parameters, preprocessing, warnings, convergence failures, and metric variation. Do not report only the best fold or best metric. Label development-only summaries and scores as exploratory pre-lock evidence.

## Honest finalization

Lock the model and decision rule using training/validation evidence. Unlock and score the hold-out once, report verified aggregate results with sample count and class/target distribution, and do not inspect rows or revise the model afterward. If the hold-out was used for any decision, mark it contaminated and obtain a fresh hold-out.

Return the canonical handoff fields `inputs`, `actions`, `artifacts`, `evidence`, `risks`, `checks`, `verdict`, and `next_action`:

- `go`: baseline, pipeline, split, multi-metric comparison, and untouched hold-out are all evidenced;
- `fix-first`: evidence or reproducibility is incomplete;
- `stop`: leakage, invalid splitting, hold-out contamination, or an unusable target is confirmed.
