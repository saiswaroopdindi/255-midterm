# Completed Frozen-Plan Titanic Replay

## Status

This artifact records two execution attempts: the first reached `predict_proba` but was interrupted before metrics persistence; the second completed aggregate holdout evaluation under the frozen logistic-regression plan. The serialized lock, estimator/settings, features, training membership, and holdout row order match; the preserved completed artifact used train IDs followed by validation IDs for fit order, so it is not claimed as an identical fit-order replay. It makes no lifetime one-shot claim.

Selected model: **logistic_regression**; threshold: **0.5**.
Holdout ROC AUC: **0.861**; balanced accuracy: **0.787**; F1: **0.738**.
Baseline was validation-only; it was not scored on the holdout.

## Frozen-plan and robustness evidence

- `plan_lock_replayed.json` is byte-identical to the interrupted `plan_lock.json`; selected estimator, threshold, features, training membership, and holdout row order match.
- Training row order in the preserved completed artifact differs from source/iloc order (train IDs followed by validation IDs); no rerun was made.
- Original validation metrics remain the selection evidence; the four-fold CV is a post-selection development-only robustness check.
- No row-level holdout labels or predictions are published.
- The source has no reliable family/ticket key; raw-profile overlap is independently checked from the manifest.
- Bootstrap intervals are conditional on this fixed split and do not represent model-selection or external-validity uncertainty.

## Validation

| Model | Original validation ROC AUC |
|---|---:|
| baseline_dummy | 0.500 |
| logistic_regression | 0.844 |
| random_forest | 0.818 |

See `metrics.json`, `split_manifest.json`, `replay_audit.json`, and `independent_critic.json` for machine-readable evidence.

Plots: `eda_missingness.png`, `validation_model_comparison.png`, and `holdout_confusion_matrix.png` are aggregate/development-only visualizations; no row-level holdout predictions are published.
