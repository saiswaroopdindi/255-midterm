# Reproducible Titanic multi-agent experiment

Run from the repository root:

```bash
python scripts/run_experiment.py
python -m pytest -q
```

The input is the real Seaborn Titanic CSV, pinned to immutable Git commit
`a29a0141d20e156043ec257a64c8de3b3a03fd6e` and SHA-256 in
`src/ds_experiment/agents.py`. `scripts/fetch_titanic.py` reconstructs the
checksum-verified cache in `data/raw/titanic.csv` when network access is
available. The raw cache is ignored by Git; publish the provenance URL and
checksum rather than committing the downloaded source.

The code orchestrates loader, audit/EDA, feature-engineering, modeling,
validation/critic, and report roles. It uses a stratified development/holdout
partition, a stratified train/validation partition, preprocessing inside each
sklearn Pipeline, a prior baseline plus logistic-regression and random-forest
candidates, and a one-shot untouched holdout guard.

The source has no ticket/family/group identifier. Therefore the estimand is a
random passenger. The run checks exact modeled-feature-profile separation and
states the residual within-family/ticket dependence limitation rather than
claiming group isolation that the data cannot support.

Runtime loads the role-specific `skills/*/SKILL.md` contracts, logs their
content hashes, and emits canonical handoffs. A separate
`IndependentCriticAgent` re-reads persisted artifacts before the report is
considered publishable.

The submitted metrics, manifests, plots, and interrupted attempt are archived
under [artifacts](artifacts/). A fresh CLI run writes to `data/reproduced/` by
default. Both workflows report aggregate hold-out metrics.
