# Independent Titanic experiment audit

**Verdict — stop for release as an identical locked evaluation.** The run history contains two real holdout prediction attempts and one completed, reported evaluation. The completed attempt used the original source, holdout, winner and threshold, and its lock file is byte-identical. It changed the order of the rows used to fit the final model. A development-only check reproduced a corresponding difference in fitted coefficients.

## Blocking finding

The authorized recovery required the original fit. The first attempt passed development rows from the outer splitter directly to the final pipeline in source order. The [replay script](../scripts/replay_locked_holdout.py) concatenates the locked training and validation lists. The [completed manifest](../data/artifacts/completed/split_manifest.json) confirms that this changes 710 of 713 positions, with the same 713 rows in both fits. Refitting the original seed-255 pipeline on development data in the two orders produced coefficients and intercepts that differ by up to approximately `1.27e-13`. This establishes a fit difference. Its effect on the published holdout metrics was not measured.

## Checks

| Check | Status | Evidence and consequence |
| --- | --- | --- |
| Source and target | pass | Independently hashed the pinned CSV and matched its recorded SHA-256. It has 891 passenger records and 15 columns. All 549 negatives have `alive=no` and all 342 positives have `alive=yes`. |
| Feature leakage | pass | The model uses seven pre-sinking fields and two row-local family-size features. It excludes `survived`, `alive`, `deck` and redundant source fields. Profile hashes use only the seven raw predictors, with a stable missing-value marker. |
| Original and completed split membership | pass | Independently parsed the CSV and reconstructed the grouped splits. All 891 row IDs and raw-profile hashes match the original manifest, which assigns 535 training, 178 validation and 178 holdout rows. The completed manifest contains the same development membership and the same ordered holdout, with independently verified hashes. The three original partitions share zero row IDs and zero profiles. The holdout contains 110 negatives and 68 positives. |
| Fold assignment and containment | pass | Independently reconstructed all four completed CV assignments. Each fold is profile-disjoint and stays within the 713 development rows. Each development row appears exactly once in validation. Every fitted imputer, scaler and encoder is inside a fresh pipeline fitted on the corresponding training fold. |
| Baseline and metrics | pass | The prior dummy competes with logistic regression and random forest on development only. ROC AUC uses positive-class probabilities. Classification metrics use the fixed 0.5 threshold. Original validation ROC AUC was 0.5000 for the dummy, 0.8438 for logistic regression and 0.8180 for random forest. The saved winner agrees with the stated ROC AUC selection rule. |
| CV robustness and separation from selection | pass | Reproduced the reported development-only fold scores, means and sample standard deviations. Mean ROC AUC ± sample SD was 0.5000 ± 0.0000 for the dummy, 0.8466 ± 0.0134 for logistic regression and 0.8481 ± 0.0440 for random forest. The replay builds the original logistic-regression configuration before CV and scores only that model on the holdout. |
| Lock file and holdout order | pass | Both saved lock copies match the original SHA-256 `b182548c7bef9e34c167bc6ced8796abb9be5e5d92220281dd7b5f31b59e5b0a`. The script reads and checks it before holdout feature transformation and prediction. The holdout IDs, logistic-regression choice, original selection metrics and threshold of 0.5 agree across artifacts. |
| Identical final fit | fail | The completed manifest's development order differs from the original order, and the development-only replay confirmed a fitted-parameter difference. The byte-identical lock check did not cover this input order. |
| Holdout attempt accounting | pass | The first attempt reached prediction and was interrupted during bootstrap before saving metrics. The coordinator confirmed no aggregate metrics were observed from that attempt. The recovery saved one aggregate report and records two attempts. No row-level holdout prediction artifact was produced. |
| Smoke-test isolation | historical limitation | The initial real-data test run by the auditor failed before fitting. The experiment runner later reported an eight-test run with an intermediate modeling smoke test that used the full CSV. Its training and validation subsets included 144 and 34 of the eventual release-holdout rows respectively. The effect on decisions was not independently established. The corrected smoke test uses synthetic data, and eight tests passed with the corrected suite. |

## Artifacts

- [Validator contract](../skills/data-science-validator/SKILL.md), [model and split code](../src/ds_experiment/agents.py), [orchestrator](../src/ds_experiment/orchestrator.py), and [replay script](../scripts/replay_locked_holdout.py).
- [Original split manifest](../data/artifacts/split_manifest.json), [original plan lock](../data/artifacts/plan_lock.json), and [interrupted attempt](../data/artifacts/failed_holdout_run_2026-12-06.txt).
- [Completed metrics](../data/artifacts/completed/metrics.json), [completed split manifest](../data/artifacts/completed/split_manifest.json), [replay record](../data/artifacts/completed/replay_audit.json), and [generated report](../data/artifacts/completed/experiment_report.md). The generated validator reports `go`. Its checks do not establish ordered final-fit identity.

## Initial stop

The initial passenger-level split proposed 23 overlapping model-input profiles across development and holdout and 22 across training and validation. Its fingerprint retained `alive`, which masked some overlap. The default path aborted before fitting. The revised grouped split resolves the observed overlap.

## Limitations and next action

Exact profiles cannot establish passenger identity. The source has no ticket or family identifiers, so related passengers may cross partitions. I used the holdout only for source, row-assignment and artifact checks. All independent model fits and metric reproductions used development data or synthetic data.

Preserve both attempt records and correct any claim of an identical fitted replay. The completed metrics can document what the second attempt reported, with the deviation disclosed. Do not use a third prediction on this cohort to repair the release claim.
