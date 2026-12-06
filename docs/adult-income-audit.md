# Adult Income independent audit

**verdict: go**

The official UCI test evaluation passed the audit for the locked model on the prespecified subset with no exact approved-predictor overlap with development. The scorer reports 12,463 evaluated rows and 3,818 exclusions out of 16,281 official test rows. The reported ROC AUC is 0.932455 and average precision is 0.848465. Independently reconciled balanced accuracy is 0.814880 and F1 is 0.733744 at the locked 0.5 threshold.

## inputs

- [Adult workflow](../scripts/adult_income.py), [validator skill](../skills/data-science-validator/SKILL.md), and [UCI Adult dataset metadata](https://archive.ics.uci.edu/dataset/2/adult).
- Local development partition `data/raw/adult.data`, serialized fitted model `data/raw/adult-model.joblib` (bytes hashed), and pre-score Git commit `954bf12890258046db098417b92e0727ad9e7616`.

## actions

- Reviewed both stages before scoring and raised three issues. The scoring revision replaced hash-only matching with normalized tuple equality, added a prepare-time plan digest, and restricted CLI scoring to the canonical paths. The regenerated lock passed the pre-score gate.
- Parsed the development file independently, reconstructed exact-profile group IDs, and reproduced the published validation indices with the recorded seed and splitter. Checked all development aggregate means and sample standard deviations against their fold values.
- Ran the synthetic score test with a stubbed fetch. Checked the lock and result hashes independently and recomputed the holdout metrics that the published confusion matrix determines.

## artifacts

- [Plan](../artifacts/adult-income/plan.json) and [plan commitment](../artifacts/adult-income/plan.commit.json)
- [Development evidence](../artifacts/adult-income/development.json)
- [Completed attempt](../artifacts/adult-income/attempt.json) and [official test aggregates](../artifacts/adult-income/test.json)
- [Synthetic test](../tests/test_adult_income.py)

## evidence

### Development

The 32,561 development rows formed 27,182 exact approved-predictor profiles. The replay matched all three validation index lists. The validation folds had 10,854, 10,853, and 10,854 rows with positive rates of 24.0833%, 24.0763%, and 24.0833%. Every development row was assigned to validation once and each fold had zero exact-profile intersection with its training complement.

| Candidate | Mean ROC AUC | Sample SD | Mean average precision |
| --- | ---: | ---: | ---: |
| Prior dummy | 0.500000 | 0.000000 | 0.240810 |
| Logistic regression | 0.904301 | 0.005109 | 0.763678 |
| Histogram gradient boosting | 0.927623 | 0.004026 | 0.828004 |

The recorded winner follows the locked largest-mean-ROC-AUC rule. The dummy's fold-average precision tracks the validation class prevalence and its balanced accuracy is 0.5 in each fold. The development artifact records zero fit warnings.

### Commitment and one-shot claim

| Event | UTC on 2026-12-06 |
| --- | --- |
| Plan lock | 09:27:33.764384 |
| Plan commitment | 09:27:33.765330 |
| Pre-score Git commit | 09:27:40 |
| Attempt claimed | 09:27:48.732617 |
| Attempt completed | 09:27:49.368554 |

The plan, commitment, development artifact, and workflow match the bytes in the pre-score Git commit. The commit tree lacks a test result and an attempt, and both were absent when I checked the fresh plan digest before scoring.

- Plan SHA-256 `5033d3824ae267ef4b76522a950871d2e63408848efb7eb17bcdce98240ccda7` matches the pre-score commitment, attempt, and test result.
- Fitted model SHA-256 `fe8284e06d9217fb7ed527bae6aa3f27a4823f8deef69e8cc22f8422bcfcdbc0` matches the plan and attempt.
- Test aggregate SHA-256 `07603fe82f49e50805113b389e510dfac87eeffc58ede0787eeba9fd137522ac` matches the completion record. The workflow, development artifact, development source, and four skill digests also match the plan.

### Holdout reconciliation

The eligible subset contains 3,012 positive rows (24.1675%). The published confusion matrix has 8,870 true negatives, 581 false positives, 930 false negatives, and 2,082 true positives. Those counts reproduce accuracy 0.878761, balanced accuracy 0.814880, precision 0.781825, recall 0.691235, and F1 0.733744. The artifact reports zero remaining development-profile overlap.

## risks

No blocking findings remain. The audit verified holdout execution order through source, the pre-score snapshot, the synthetic check, and the public aggregates. Independent holdout row membership, payload SHA-256, ROC AUC, and average precision were outside the evidence available to this audit. I did not access the official test file, score Adult, or refit an Adult model. The profile split addresses equality on approved inputs. It does not establish person-level disjointness, since the data has no person identifier.

## checks

| Name | Status | Evidence | Consequence |
| --- | --- | --- | --- |
| Provenance, target, and model inputs | pass | UCI identifies the income cutoff and original partitions. The development source digest matches. The workflow maps `>50K` to positive, isolates the target, and selects the ten approved inputs. | Feature and label scope is explicit for this census benchmark. |
| Dev-only stratified grouped split | pass | Replayed three seeded stratified group folds. Each development row appears once in validation, with zero train-validation overlap on normalized exact predictor tuples. | Exact duplicate profiles cannot cross a development fold boundary. |
| Pipeline containment | pass | Each candidate is cloned per fold and fitted on training indices. Learned imputation, scaling, and encoding are inside the fitted pipelines. The selected model's only full-partition fit uses development. | Learned transformations and selection stay inside development. |
| Naive baseline, metrics, and model selection | pass | A class-prior dummy and both candidates share the same folds. Seven metrics, their fold values, means, and sample SDs reconcile. The selected model follows the committed development ROC AUC rule. | The baseline and variability remain visible and holdout performance is outside selection. |
| Prespecified exact holdout eligibility | pass | The committed rule uses tuples of the same approved inputs, normalizes missing values, and calculates eligibility without labels. The source fetches and decodes official test labels after plan validation and exclusive claim. The synthetic test exercised the exclusion. | The test result applies to the declared nonoverlap subset. |
| Plan and model hash, one-shot claim | pass | Pre-score commit and witnessed digest precede the completed claim. SHA-256 links reconcile. Exclusive claim creation precedes the request. The synthetic check blocks replay even when only the result is deleted. The CLI enforces canonical paths. | The evidence supports one completed scoring attempt through the committed release workflow. |
| Official test aggregate validation | pass | Row totals, positive-class totals, threshold, selected model, confusion matrix, and five derived metrics reconcile. | The published aggregate is internally consistent for the locked model and subset. |

## next_action

Publish the locked subset result with its evaluated and excluded counts. Preserve the plan commitment and completed attempt with the aggregate.
