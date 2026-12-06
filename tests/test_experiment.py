from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ds_experiment.agents import (  # noqa: E402
    FeatureEngineeringAgent,
    HoldoutGuard,
    LoaderAgent,
    SOURCE_SHA256,
    ModelingAgent,
    stratified_partition,
)
from ds_experiment.independent_critic import IndependentCriticAgent  # noqa: E402
from ds_experiment.skill_contracts import SkillContractRegistry  # noqa: E402


DATA = ROOT / "data/raw/titanic.csv"


def test_real_source_is_pinned_and_loaded():
    bundle = LoaderAgent().load(DATA)
    assert bundle.source_sha256 == SOURCE_SHA256
    assert bundle.frame.shape == (891, 15)
    assert bundle.group_column is None
    assert bundle.estimand == "random passenger"


def test_direct_outcome_proxy_is_not_a_feature():
    frame = pd.read_csv(DATA)
    X, y = FeatureEngineeringAgent().transform(frame)
    assert "alive" not in X.columns
    assert "survived" not in X.columns
    assert len(X) == len(y) == 891


def test_stratified_partition_has_no_exact_duplicate_overlap():
    frame = pd.read_csv(DATA)
    train, holdout = stratified_partition(frame, "survived", 0.2, 255)
    assert set(train.index).isdisjoint(holdout.index)
    assert abs(train.survived.mean() - holdout.survived.mean()) < 0.06


def test_group_partition_rejects_overlap_and_uses_group_key():
    frame = pd.DataFrame({"survived": [0, 1] * 5, "group_id": sum(([i, i] for i in range(5)), []), "x": range(10)})
    train, holdout = stratified_partition(frame, "survived", 0.33, 255, "group_id")
    assert set(train.group_id).isdisjoint(holdout.group_id)


def test_holdout_guard_is_one_shot_and_requires_locked_plan():
    guard = HoldoutGuard()
    with pytest.raises(RuntimeError):
        guard.claim()
    guard.lock_plan()
    guard.claim()
    with pytest.raises(RuntimeError):
        guard.claim()


def test_modeling_uses_pipeline_and_compares_baseline():
    # Synthetic smoke test: never fit/score on the real source or a future holdout.
    import numpy as np

    rng = np.random.default_rng(255)
    X = pd.DataFrame({"x1": rng.normal(size=120), "x2": rng.normal(size=120), "segment": np.tile(["a", "b", "c"], 40)})
    y = pd.Series((X["x1"] + 0.4 * X["x2"] > 0).astype(int))
    groups = pd.Series(np.arange(len(X)))
    results = ModelingAgent().cross_validate(X, y, groups, X.index, 255, n_splits=4)
    assert {r.name for r in results} == {"baseline_dummy", "logistic_regression", "random_forest"}
    assert all("preprocess" in r.pipeline.named_steps for r in results)
    assert all(len(r.fold_metrics) == 4 for r in results)
    assert ModelingAgent.select(results).name != "baseline_dummy"


def test_runtime_loads_all_skill_contracts_without_editing_them():
    registry = SkillContractRegistry(ROOT)
    assert {item["role"] for item in registry.metadata()} == {"orchestrator", "intake_eda", "modeling", "validator"}
    assert all(len(item["content_sha256"]) == 64 for item in registry.metadata())


def test_completed_artifact_review_omits_row_level_holdout_predictions(tmp_path):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "family_size", "is_alone"]
    summary = {
        "source": {"sha256": SOURCE_SHA256},
        "validation": {"baseline_dummy": {"mean": {"accuracy": 0.6, "balanced_accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5, "roc_auc": 0.5}, "std": {"roc_auc": 0.01}, "fold_metrics": [{"roc_auc": 0.49}, {"roc_auc": 0.5}, {"roc_auc": 0.51}, {"roc_auc": 0.5}]}},
        "development_cv_robustness": {"models": {"baseline_dummy": {"fold_metrics": [{}, {}, {}, {}]}}},
        "guards": {"preprocessing_inside_pipeline": True, "holdout_scored_once": True, "plan_locked_before_holdout": True},
        "data": {"group_column": None},
        "holdout": {"n": 2, "baseline_holdout_scored": False, "evaluated_models": ["logistic_regression"]},
        "features": features,
    }
    (artifact_dir / "metrics.json").write_text(__import__("json").dumps(summary))
    (artifact_dir / "split_manifest.json").write_text(__import__("json").dumps({
        "cv_folds": [{"fold": 0, "train_row_indices": [0], "validation_row_indices": [1]}],
        "holdout_row_indices": [2, 3],
    }))
    result = IndependentCriticAgent().review(artifact_dir, DATA, SkillContractRegistry(ROOT))
    assert result["verdict"] == "go"
    assert not (artifact_dir / "predictions.csv").exists()
