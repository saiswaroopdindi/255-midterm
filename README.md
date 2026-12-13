# 255 Midterm · Data science agents

## Adult Income submission

**[Watch my Adult Income walkthrough on Google Drive](https://drive.google.com/file/d/15xLmHtw2dgSrVFIfQJXoS1cDVbx-m_iG/view?usp=sharing)**

Midterm report: [Word (.docx)](docs/adult-income-midterm.docx) and [PDF](docs/adult-income-midterm.pdf).

Google copies: [Google Docs report](https://docs.google.com/document/d/1na_3RMZJJwRUnFQ_EfO139WlfTbZAbB_/edit?usp=sharing), [PDF on Google Drive](https://drive.google.com/file/d/1uNkDiicDeK2B2Bft1IFmaidxA4EEIS3h/view?usp=sharing), and [255 Midterm Drive folder](https://drive.google.com/drive/folders/1eCz0LpweZ0gWIRIrWiIyzO2M3zMwYNoS?usp=sharing).

Adult Income is the primary evaluation. The workflow used the official UCI development file to select and fit the model, then opened the separate test file after committing the model plan. The predeclared rule removed 3,818 test rows whose approved predictor profiles matched development. The remaining 12,463 rows were scored once. The locked model reached **0.932 ROC AUC**, **0.848 average precision**, and **0.734 F1**.

- [Original narration script](media/adult_income_transcript.md)
- [Adult Income report](docs/adult-income-report.md) and [independent audit](docs/adult-income-audit.md)
- [Locked plan, development folds, and final test artifacts](artifacts/adult-income/)

To reproduce the development stage, use Python 3.12 and install [the dependencies](requirements.txt). The following commands run tests and write separate development evidence without opening the official test file.

```bash
mkdir -p data/raw
curl -fL https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data -o data/raw/adult.data
OMP_NUM_THREADS=2 python -m pytest -q tests/test_adult_income.py
OMP_NUM_THREADS=2 python scripts/adult_income.py prepare \
  --out data/reproduced/adult --model data/raw/adult-reproduced.joblib
```

## Archived Titanic experiment

A reproducible binary classification project that predicts Titanic passenger survival from information available before the sinking. The project uses reusable `SKILL.md` contracts for experiment planning, model development, and independent validation.

## Reproduce the run

Use Python 3.12 from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/fetch_titanic.py
python -m pytest -q
python scripts/run_experiment.py --artifacts data/reproduced
```

The fetcher checks the SHA-256 of the upstream Titanic snapshot before it writes the CSV. The experiment runs locally after that download and requires no model API key. See [experiment and data provenance](data/README_EXPERIMENT.md).

The command above runs the reusable workflow with development cross-validation for selection and writes to a separate directory. The historical submission used a single grouped validation split to select its model. Its plan, replay script, and saved evidence are included below.

## Archived Titanic results

| Metric | Dummy baseline, validation | Logistic regression, validation | Logistic regression, hold-out |
| --- | ---: | ---: | ---: |
| ROC AUC | 0.500 | 0.844 | 0.861 |
| Balanced accuracy | 0.500 | 0.780 | 0.787 |
| F1 | 0.000 | 0.729 | 0.738 |

The logged run used 891 passenger rows, with 713 in development and 178 in the hold-out. The split kept exact approved-predictor profiles together. The dataset lacks family and ticket identifiers, so related passengers may still span partitions. The baseline was evaluated during development. The winning model alone was evaluated on the hold-out.

The first scoring attempt stopped before saving metrics. The completed replay kept the original selection, split memberships, and threshold. Training row order differed between attempts. Four development-only robustness folds were reported separately, after model selection. The audit documents the recovery and its limits.

An earlier modeling smoke test used a separate split of the full Titanic CSV and exposed rows later reserved for the hold-out. The current smoke test uses synthetic data. The reported result documents the completed run, with the earlier test exposure and replay differences limiting the strength of the hold-out claim.

- [Narrated walkthrough (MP4)](media/titanic_walkthrough.mp4)
- [Experiment report](data/artifacts/completed/experiment_report.md) and [metrics, confidence intervals, and fold scores](data/artifacts/completed/metrics.json)
- [Split manifest](data/artifacts/completed/split_manifest.json), [original plan lock](data/artifacts/plan_lock.json), and [replay audit](data/artifacts/completed/replay_audit.json)

## How the agents work

Codex agents authored the reusable skills and experiment, and an independent agent reviewed the evaluation evidence. The executable workflow uses deterministic Python agents for loading, development-only EDA, feature engineering, modeling, validation, and reporting. Their handoffs make it possible to audit the run without relying on a model's description of its own work.

The [independent audit](docs/independent-audit.md) records why the original split was rejected and what evidence supports the final evaluation. It was conducted without fitting a model or scoring the real hold-out.

## Skills

- [Experiment orchestrator](skills/data-science-orchestrator/SKILL.md)
- [Data intake and EDA](skills/data-science-intake-eda/SKILL.md)
- [Model development](skills/data-science-modeling/SKILL.md)
- [Independent validation](skills/data-science-validator/SKILL.md)

## Design references

The project uses original skill files. The separation of data-science roles draws on [AI Data Science Team](https://github.com/business-science/ai-data-science-team). The review gates draw on the decision-oriented role design in [Data Science Agent Skills](https://github.com/Emily2040/data-science-agent-skills).
