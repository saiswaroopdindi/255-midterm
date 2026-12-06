# Adult Income evaluation report

The locked histogram gradient boosting pipeline achieved **0.9325 ROC AUC**, **0.8485 average precision**, **0.8149 balanced accuracy**, and **0.7337 F1** on 12,463 eligible rows from the official UCI test file. The test file was first opened after the model, test eligibility rule, and threshold were locked. The runner completed one scoring attempt. [Test results](../artifacts/adult-income/test.json) · [Independent audit](adult-income-audit.md) · [Video walkthrough](../media/adult_income_walkthrough.mp4)

## Data and development

The target is whether a census record represents income above $50,000. The UCI Adult data were extracted from the 1994 Census database. The official development file contains 32,561 rows, of which 24.08% are positive. There were 27,182 unique complete predictor profiles, where a profile includes missing values as a matchable state. Occupation, workclass, and native country had 1,843, 1,836, and 583 missing values respectively. [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult) · [Development evidence](../artifacts/adult-income/development.json)

The intake role checked source integrity and schema. The model role used a fixed predictor allowlist. It excluded the outcome label, the survey weight, the redundant text education field, and the explicit race and sex fields. For each of three stratified group folds, identical predictor profiles stayed together. Every candidate fit its own imputation, scaling, and encoding within a scikit-learn pipeline on that fold's training rows. Comparison used mean ROC AUC across all folds, with a fixed 0.5 threshold for threshold-based metrics. The selected pipeline was fit once on the full development file and serialized before the test file was requested. The four reusable skills and workflow are identified by content hashes in the [plan](../artifacts/adult-income/plan.json).

| Development model | ROC AUC mean ± fold SD | Average precision | Balanced accuracy | F1 |
| --- | ---: | ---: | ---: | ---: |
| Class-prior dummy | 0.5000 ± 0.0000 | 0.2408 | 0.5000 | 0.0000 |
| Logistic regression | 0.9043 ± 0.0051 | 0.7637 | 0.7663 | 0.6615 |
| Histogram gradient boosting | 0.9276 ± 0.0040 | 0.8280 | 0.7984 | 0.7126 |

Fold SD describes variation across the three development folds. The development artifact includes all seven metrics for every fold and records that fitting emitted no warnings.

## Official hold-out

The pre-score Git commit `954bf12` contains the development results, the plan, and its SHA-256 commitment. The score command verified hashes and wrote an exclusive attempt record before requesting the official test file. The committed rule excluded any test row whose normalized approved predictors exactly matched a development row. It removed 3,818 of 16,281 rows (23.45%), leaving 12,463 rows, 3,012 positives, and zero exact profile overlap with development. The published score estimates performance on that non-overlapping subset of the official test. [Plan commitment](../artifacts/adult-income/plan.commit.json) · [Attempt record](../artifacts/adult-income/attempt.json)

| Metric | Hold-out |
| --- | ---: |
| ROC AUC | 0.9325 |
| Average precision | 0.8485 |
| Balanced accuracy | 0.8149 |
| Accuracy | 0.8788 |
| Precision | 0.7818 |
| Recall | 0.6912 |
| F1 | 0.7337 |

At threshold 0.5, the confusion matrix was 8,870 true negatives, 581 false positives, 930 false negatives, and 2,082 true positives. The test evidence contains aggregate results, with individual labels and predictions omitted.

## Interpretation

The official file boundary and exact-profile rule address leakage observed in the earlier Titanic exercise. Eligibility changes the population being evaluated, and exact matching cannot identify people with slightly different records. Results are unweighted and describe this historical dataset. The exclusion of race and sex does not establish fairness, since other predictors can act as proxies. This benchmark uses contemporaneous census attributes, including capital gains and losses, and does not establish prospective income prediction performance.

For a development-only reproduction, follow the instructions in the [repository README](../README.md). The synthetic regression test checks that the test stage cannot run before locking and that a second attempt cannot reopen the test file.
