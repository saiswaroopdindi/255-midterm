# Adult Income walkthrough transcript

## 00:00 · Where development ends

The U C I Adult task is to predict whether reported annual income exceeds fifty thousand dollars. The official development partition has 32,561 rows. Modeling uses 10 approved predictors. Income is the label; race, sex, the census weight, and the redundant text education field are excluded from the inputs. Candidate comparison and the winning model's full development fit happen before the plan is locked. Only the scoring step fetches the separate official test, after it records an exclusive claim.

## 00:32 · Development folds keep profiles together

Stratified Group K Fold creates 3 development validation folds. Rows with identical approved predictor values share a group, and the splitter aims for similar income class proportions across folds. Each model trains on the other folds and predicts the held-out fold. Every development row is validated once. Across the folds shown here, the over-fifty-thousand-dollar class ranges from 24.1% to 24.1%, with zero shared profiles between training and validation in every fold.

## 01:02 · Preprocessing learns inside each Pipeline

Inside each candidate's scikit-learn Pipeline, numeric features use median imputation and standard scaling. Categorical features use most frequent imputation and one-hot encoding, with unknown categories ignored. A fresh Pipeline learns these transforms on the training side of each fold. Validation rows only pass through the fitted transforms. The prior dummy baseline learns the training fold's positive-class frequency and returns that probability for every row.

## 01:30 · Development results choose the model

All three models use the same grouped development folds. The prior dummy mean R O C A U C was 0.500. Logistic regression scored 0.904, and histogram gradient boosting scored 0.928. The plan selects the largest mean R O C A U C. The shown standard deviations describe variation across folds. Histogram gradient boosting won at 0.928. It was refit on all development rows, then locked with a classification threshold of 0.5.

## 02:02 · Locked test results on eligible rows

The completed attempt scored Histogram gradient boosting on 12,463 eligible official test rows. R O C A U C was 0.932, and average precision was 0.848. At the locked threshold of 0.5, accuracy was 0.879, balanced accuracy was 0.815, precision was 0.782, recall was 0.691, and F one was 0.734. The confusion matrix shows 581 false positives and 930 false negatives.

## 02:37 · Which official test rows were eligible?

The official test contained 16,281 rows. The locked rule excludes any official test row whose approved predictor profile also occurs in development. It excluded 3,818 rows, or 23.5%, and kept 12,463. Eligibility depends on the predictor values, before imputation, and is independent of the outcome label. The artifact records zero shared profiles after filtering. All eligible rows remain, including any profile repeated only within the test partition.

## 03:11 · What these results can tell us

The test scores estimate performance on official Adult test rows with predictor profiles absent from development. Removing overlapping profiles changes the evaluated population. Different profiles can still describe related or near-identical records, and validation folds capture only some sources of uncertainty. The aggregate scores do not establish subgroup fairness, causal effects, or performance on today's population. The published plan, development summary, attempt record, and test aggregates preserve the scoring sequence and the scope of the result.
