"""Specialized agents and contracts for the Titanic experiment.

The agents are deliberately ordinary Python objects rather than autonomous
LLM calls.  This keeps the run deterministic and makes each decision
inspectable, testable, and reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SOURCE_COMMIT = "a29a0141d20e156043ec257a64c8de3b3a03fd6e"
SOURCE_URL = f"https://raw.githubusercontent.com/mwaskom/seaborn-data/{SOURCE_COMMIT}/titanic.csv"
SOURCE_SHA256 = "81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2"
TARGET = "survived"
KNOWN_DIRECT_LEAKS = {"alive"}
GROUP_KEY_CANDIDATES = ("ticket", "family_id", "family_name", "surname", "group_id")
RAW_PREDICTOR_COLUMNS = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
FEATURE_COLUMNS = RAW_PREDICTOR_COLUMNS + ["family_size", "is_alone"]


@dataclass
class DatasetBundle:
    frame: pd.DataFrame
    target: str
    source_url: str
    source_sha256: str
    group_column: str | None
    estimand: str
    dependence_note: str


@dataclass
class AuditResult:
    rows: int
    columns: list[str]
    missingness: dict[str, int]
    class_balance: dict[str, float]
    duplicate_rows: int
    duplicate_feature_rows: int
    group_column: str | None
    leakage_columns_removed: list[str]
    estimand: str
    dependence_note: str


@dataclass
class ModelResult:
    name: str
    metrics: dict[str, float]
    pipeline: Pipeline = field(repr=False)
    fold_metrics: list[dict[str, float]] = field(default_factory=list)
    fold_metric_std: dict[str, float] = field(default_factory=dict)
    fold_indices: list[dict[str, list[int]]] = field(default_factory=list)


def _metric_dict(y_true: pd.Series, proba: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def _feature_fingerprint(frame: pd.DataFrame, target: str) -> pd.Series:
    """Hash only explicit pre-outcome raw predictors, never labels or derived fields."""
    feature_frame = frame.reindex(columns=RAW_PREDICTOR_COLUMNS).copy()
    return feature_frame.astype("string").fillna("<NA>").agg("|".join, axis=1)


def raw_profile_hashes(frame: pd.DataFrame, target: str) -> list[str]:
    """Return publishable row hashes for explicit raw predictors, excluding labels."""
    import hashlib

    return [hashlib.sha256(value.encode("utf-8")).hexdigest() for value in _feature_fingerprint(frame, target)]


class LoaderAgent:
    """Load and validate the pinned source without fitting or inspecting holdout metrics."""

    def load(self, path: Path, expected_sha256: str | None = SOURCE_SHA256) -> DatasetBundle:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        import hashlib

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected_sha256 and digest != expected_sha256:
            raise ValueError(f"Dataset SHA-256 mismatch: expected {expected_sha256}, got {digest}")
        frame = pd.read_csv(path)
        required = {TARGET, "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"Dataset missing required columns: {missing}")
        group_column = next((c for c in GROUP_KEY_CANDIDATES if c in frame.columns), None)
        if group_column:
            estimand = "passenger groups defined by the source group key"
            dependence_note = f"Group-aware partitioning is required and enforced with {group_column!r}."
        else:
            estimand = "random passenger"
            dependence_note = (
                "No reliable ticket/family/group key is present in the source. "
                "Splits are stratified by passenger and exact modeled-feature profiles are kept within one partition, "
                "and residual within-family/ticket dependence cannot be ruled out."
            )
        return DatasetBundle(frame, TARGET, SOURCE_URL, digest, group_column, estimand, dependence_note)


class AuditEDAAgent:
    """Audit only the development partition and record pre-model EDA facts."""

    def audit(self, development: pd.DataFrame, bundle: DatasetBundle) -> AuditResult:
        leakage = sorted(KNOWN_DIRECT_LEAKS.intersection(development.columns))
        fingerprints = _feature_fingerprint(development, bundle.target)
        return AuditResult(
            rows=len(development),
            columns=list(development.columns),
            missingness={k: int(v) for k, v in development.isna().sum().items() if v},
            class_balance={str(k): float(v) for k, v in development[bundle.target].value_counts(normalize=True).sort_index().items()},
            duplicate_rows=int(development.duplicated().sum()),
            duplicate_feature_rows=int(fingerprints.duplicated().sum()),
            group_column=bundle.group_column,
            leakage_columns_removed=leakage,
            estimand=bundle.estimand,
            dependence_note=bundle.dependence_note,
        )


class FeatureEngineeringAgent:
    """Create row-local features and explicitly remove direct target proxies."""

    def transform(self, frame: pd.DataFrame, target: str = TARGET) -> tuple[pd.DataFrame, pd.Series]:
        data = frame.copy()
        y = data.pop(target).astype(int)
        # alive is a post-outcome label equivalent and is never allowed into X.
        data = data.drop(columns=["alive", "embark_town", "class", "who", "adult_male", "alone", "deck"], errors="ignore")
        data["family_size"] = data["sibsp"].fillna(0) + data["parch"].fillna(0) + 1
        data["is_alone"] = (data["family_size"] == 1).astype(int)
        data = data.drop(columns=["passenger_id"], errors="ignore")
        unexpected = set(data.columns) - set(FEATURE_COLUMNS)
        if unexpected:
            raise ValueError(f"Unexpected feature columns require an explicit review: {sorted(unexpected)}")
        return data[FEATURE_COLUMNS], y


def stratified_partition(
    frame: pd.DataFrame,
    target: str,
    test_size: float,
    random_state: int,
    group_column: str | None = None,
    group_n_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition data, using stratification and group separation when a key exists."""
    if group_column is None:
        # The source lacks entity keys, but exact modeled-feature profiles are
        # observable groups. Keep identical profiles in one partition.
        from sklearn.model_selection import StratifiedGroupKFold

        profile_groups = _feature_fingerprint(frame, target)
        splitter = StratifiedGroupKFold(n_splits=group_n_splits, shuffle=True, random_state=random_state)
        splits = list(splitter.split(frame, frame[target], groups=profile_groups))
        train_idx, test_idx = min(splits, key=lambda pair: abs(len(pair[1]) / len(frame) - test_size))
        left = frame.iloc[train_idx].copy()
        right = frame.iloc[test_idx].copy()
        if set(_feature_fingerprint(left, target)).intersection(_feature_fingerprint(right, target)):
            raise AssertionError("Exact modeled-feature profiles cross split")
        return left, right

    # StratifiedGroupKFold gives disjoint groups and a stratified approximation.
    from sklearn.model_selection import StratifiedGroupKFold

    from sklearn.model_selection import StratifiedGroupKFold

    if group_n_splits < 2:
        raise ValueError("group_n_splits must be at least 2")
    splitter = StratifiedGroupKFold(n_splits=group_n_splits, shuffle=True, random_state=random_state)
    splits = list(splitter.split(frame, frame[target], groups=frame[group_column]))
    train_idx, test_idx = min(splits, key=lambda pair: abs(len(pair[1]) / len(frame) - test_size))
    left = frame.iloc[train_idx].copy()
    right = frame.iloc[test_idx].copy()
    if set(left[group_column]).intersection(right[group_column]):
        raise AssertionError("Group key overlap across split")
    return left, right


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
            ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ],
        remainder="drop",
    )


class ModelingAgent:
    """Compare baseline and candidates with fold variation inside development only."""

    def build_pipelines(self, X: pd.DataFrame, seed: int) -> dict[str, Pipeline]:
        preprocess = make_preprocessor(X)
        return {
            "baseline_dummy": Pipeline([("preprocess", clone(preprocess)), ("model", DummyClassifier(strategy="prior"))]),
            "logistic_regression": Pipeline(
                [("preprocess", clone(preprocess)), ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed))]
            ),
            "random_forest": Pipeline(
                [
                    ("preprocess", clone(preprocess)),
                    ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=1)),
                ]
            ),
        }

    def compare(self, X_train: pd.DataFrame, y_train: pd.Series, X_valid: pd.DataFrame, y_valid: pd.Series, seed: int) -> list[ModelResult]:
        results = []
        for name, pipeline in self.build_pipelines(X_train, seed).items():
            pipeline.fit(X_train, y_train)
            proba = pipeline.predict_proba(X_valid)[:, 1]
            results.append(ModelResult(name, _metric_dict(y_valid, proba), pipeline, fold_metrics=[_metric_dict(y_valid, proba)]))
        return results

    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        groups: pd.Series,
        row_indices: pd.Index,
        seed: int,
        n_splits: int = 4,
    ) -> list[ModelResult]:
        from sklearn.model_selection import StratifiedGroupKFold

        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        fold_metrics: dict[str, list[dict[str, float]]] = {}
        fold_indices: list[dict[str, list[int]]] = []
        last_pipelines: dict[str, Pipeline] = {}
        for fold_id, (train_pos, valid_pos) in enumerate(splitter.split(X, y, groups=groups)):
            train_positions = list(train_pos)
            valid_positions = list(valid_pos)
            fold_indices.append({
                "fold": fold_id,
                "train_row_indices": [int(row_indices[pos]) for pos in train_positions],
                "validation_row_indices": [int(row_indices[pos]) for pos in valid_positions],
            })
            pipelines = self.build_pipelines(X.iloc[train_positions], seed + fold_id)
            for name, pipeline in pipelines.items():
                pipeline.fit(X.iloc[train_positions], y.iloc[train_positions])
                proba = pipeline.predict_proba(X.iloc[valid_positions])[:, 1]
                fold_metrics.setdefault(name, []).append(_metric_dict(y.iloc[valid_positions], proba))
                last_pipelines[name] = pipeline
        results = []
        for name, metrics_by_fold in fold_metrics.items():
            metric_names = metrics_by_fold[0].keys()
            means = {metric: float(np.mean([row[metric] for row in metrics_by_fold])) for metric in metric_names}
            stds = {metric: float(np.std([row[metric] for row in metrics_by_fold], ddof=1)) for metric in metric_names}
            results.append(ModelResult(name, means, last_pipelines[name], metrics_by_fold, stds, fold_indices))
        return results

    @staticmethod
    def select(results: list[ModelResult]) -> ModelResult:
        baseline = next(r for r in results if r.name == "baseline_dummy")
        candidates = [r for r in results if r.name != "baseline_dummy"]
        best = max(candidates, key=lambda r: (r.metrics["roc_auc"], r.metrics["balanced_accuracy"], r.metrics["f1"]))
        if best.metrics["roc_auc"] <= baseline.metrics["roc_auc"]:
            raise RuntimeError("No candidate beats the baseline ROC AUC on validation")
        return best


class ValidationCriticAgent:
    """Fail closed on leakage, split, baseline, and validation-selection violations."""

    def critique(
        self,
        audit: AuditResult,
        results: list[ModelResult],
        bundle: DatasetBundle,
        development: pd.DataFrame,
        group_column: str | None,
    ) -> dict[str, Any]:
        if audit.leakage_columns_removed != ["alive"]:
            raise AssertionError("The direct outcome proxy 'alive' was not removed exactly as expected")
        if any(len(result.fold_metrics) != 4 for result in results):
            raise AssertionError("Development selection requires exactly four CV folds per model")
        for result in results:
            for fold in result.fold_indices:
                train_rows = development.loc[fold["train_row_indices"]]
                valid_rows = development.loc[fold["validation_row_indices"]]
                if group_column:
                    if set(train_rows[group_column]).intersection(valid_rows[group_column]):
                        raise AssertionError("Group overlap within a CV fold")
                elif set(_feature_fingerprint(train_rows, bundle.target)).intersection(_feature_fingerprint(valid_rows, bundle.target)):
                    raise AssertionError("Exact modeled-feature profile overlap within a CV fold")
        baseline = next(r for r in results if r.name == "baseline_dummy")
        selected = ModelingAgent.select(results)
        return {
            "verdict": "go",
            "selection_metric": "roc_auc",
            "baseline": baseline.name,
            "selected_model": selected.name,
            "baseline_validation_mean": baseline.metrics,
            "selected_validation_mean": selected.metrics,
            "fold_count": 4,
            "fold_variation_recorded": True,
            "plan_locked_before_holdout": True,
            "group_overlap_checked": True,
            "exact_profile_overlap_checked": group_column is None,
            "estimand": bundle.estimand,
        }


class HoldoutGuard:
    """One-shot guard: no holdout score can happen before plan lock or twice."""

    def __init__(self) -> None:
        self.plan_locked = False
        self.scored = False
        self.events: list[dict[str, Any]] = []

    def lock_plan(self) -> None:
        if self.scored:
            raise RuntimeError("Cannot lock model plan after holdout scoring")
        self.plan_locked = True
        self.events.append({"event": "plan_locked"})

    def claim(self) -> None:
        if not self.plan_locked:
            raise RuntimeError("Holdout is still untouched: lock model and plan before scoring")
        if self.scored:
            raise RuntimeError("Final holdout may be scored only once")
        self.scored = True
        self.events.append({"event": "holdout_scored"})

    def snapshot(self) -> dict[str, Any]:
        names = [event["event"] for event in self.events]
        return {
            "holdout_scored_once": names.count("holdout_scored") == 1,
            "plan_locked_before_holdout": "plan_locked" in names and names.index("plan_locked") < names.index("holdout_scored") if "holdout_scored" in names else False,
            "plan_locked": self.plan_locked,
            "scored": self.scored,
            "events": list(self.events),
        }


class ReportAgent:
    """Score the final holdout once and write auditable artifacts."""

    def score_holdout_once(
        self,
        guard: HoldoutGuard,
        pipeline: Pipeline,
        X_dev: pd.DataFrame,
        y_dev: pd.Series,
        X_holdout: pd.DataFrame,
        y_holdout: pd.Series,
    ) -> tuple[dict[str, Any], None]:
        guard.claim()
        final_pipeline = clone(pipeline)
        final_pipeline.fit(X_dev, y_dev)
        proba = final_pipeline.predict_proba(X_holdout)[:, 1]
        metrics = _metric_dict(y_holdout, proba)
        uncertainty = self._bootstrap_uncertainty(y_holdout.to_numpy(), proba)
        cm = confusion_matrix(y_holdout, (proba >= 0.5).astype(int)).tolist()
        return {"metrics": metrics, "uncertainty_95pct": uncertainty, "confusion_matrix": cm, "n": int(len(y_holdout)), "threshold": 0.5, "baseline_holdout_scored": False}, None

    @staticmethod
    def _bootstrap_uncertainty(y_true: np.ndarray, proba: np.ndarray, n_bootstrap: int = 1000) -> dict[str, list[float]]:
        rng = np.random.default_rng(255)
        values = {"roc_auc": [], "balanced_accuracy": [], "f1": []}
        for _ in range(n_bootstrap):
            idx = rng.integers(0, len(y_true), len(y_true))
            if len(np.unique(y_true[idx])) < 2:
                continue
            sampled = _metric_dict(pd.Series(y_true[idx]), proba[idx])
            for metric in values:
                values[metric].append(sampled[metric])
        return {metric: [float(np.percentile(observations, 2.5)), float(np.percentile(observations, 97.5))] for metric, observations in values.items()}
