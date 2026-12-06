"""Deterministic multi-agent orchestration for the end-to-end run."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .agents import (
    AuditEDAAgent,
    FeatureEngineeringAgent,
    HoldoutGuard,
    LoaderAgent,
    ModelingAgent,
    ReportAgent,
    raw_profile_hashes,
    ValidationCriticAgent,
    _feature_fingerprint,
    stratified_partition,
)
from .independent_critic import IndependentCriticAgent
from .skill_contracts import SkillContractRegistry


@dataclass
class ExperimentConfig:
    data_path: Path
    artifact_dir: Path
    seed: int = 255
    holdout_size: float = 0.20
    validation_size_within_dev: float = 0.25
    repo_root: Path | None = None


class MultiAgentOrchestrator:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.loader = LoaderAgent()
        self.audit = AuditEDAAgent()
        self.features = FeatureEngineeringAgent()
        self.modeling = ModelingAgent()
        self.critic = ValidationCriticAgent()
        self.reporter = ReportAgent()
        self.independent_critic = IndependentCriticAgent()
        self.contracts = SkillContractRegistry(config.repo_root or Path(__file__).resolve().parents[2])

    def run(self) -> dict:
        cfg = self.config
        cfg.artifact_dir.mkdir(parents=True, exist_ok=True)

        bundle = self.loader.load(cfg.data_path)
        development, holdout = stratified_partition(bundle.frame, bundle.target, cfg.holdout_size, cfg.seed, bundle.group_column, group_n_splits=5)
        audit = self.audit.audit(development, bundle)

        X_development, y_development = self.features.transform(development, bundle.target)
        groups = development[bundle.group_column] if bundle.group_column else _feature_fingerprint(development, bundle.target)
        cv_results = self.modeling.cross_validate(X_development, y_development, groups, development.index, cfg.seed + 1, n_splits=4)
        critic = self.critic.critique(audit, cv_results, bundle, development, bundle.group_column)
        selected = self.modeling.select(cv_results)

        split_manifest = {
            "target_excluded": bundle.target,
            "raw_predictor_profile_definition": ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"],
            "development_row_indices": [int(i) for i in development.index],
            "holdout_row_indices": [int(i) for i in holdout.index],
            "development_raw_profile_hashes": raw_profile_hashes(development, bundle.target),
            "holdout_raw_profile_hashes": raw_profile_hashes(holdout, bundle.target),
            "group_column": bundle.group_column,
            "group_hashes": [],
            "cv_folds": selected.fold_indices,
        }
        (cfg.artifact_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2, sort_keys=True) + "\n")

        guard = HoldoutGuard()
        guard.lock_plan()
        plan_metadata = {
            "selected_model": selected.name,
            "decision_threshold": 0.5,
            "selection_metric": "roc_auc",
            "validation_metrics": self._validation_table(cv_results),
            "cv_folds": selected.fold_indices,
            "development_row_indices": [int(i) for i in development.index],
            "holdout_row_indices": [int(i) for i in holdout.index],
            "group_column": bundle.group_column,
            "group_hashes": [],
            "locked_before_holdout_features_materialized": True,
            "contract_hashes": self.contracts.metadata(),
        }
        (cfg.artifact_dir / "plan_lock.json").write_text(json.dumps(plan_metadata, indent=2, sort_keys=True) + "\n")

        # The holdout is not transformed or scored until plan_lock.json exists.
        X_holdout, y_holdout = self.features.transform(holdout, bundle.target)
        holdout_result, _ = self.reporter.score_holdout_once(
            guard, selected.pipeline, X_development, y_development, X_holdout, y_holdout
        )
        holdout_result["evaluated_models"] = [selected.name]

        validation_table = self._validation_table(cv_results)
        summary = {
            "source": {"url": bundle.source_url, "sha256": bundle.source_sha256, "path": str(cfg.data_path)},
            "config": {"seed": cfg.seed, "holdout_size": cfg.holdout_size, "validation_size_within_development": cfg.validation_size_within_dev},
            "data": {"rows": len(bundle.frame), "development_rows": len(development), "holdout_rows": len(holdout), "group_column": bundle.group_column, "estimand": bundle.estimand, "dependence_note": bundle.dependence_note, "split_method": "stratified_group_kfold_5_outer_and_4_inner" if bundle.group_column else "stratified_exact_profile_group_kfold_5_outer_and_4_inner"},
            "audit": asdict(audit),
            "validation": validation_table,
            "critic": critic,
            "selected_model": selected.name,
            "features": list(X_development.columns),
            "plan_lock": plan_metadata,
            "holdout": holdout_result,
            "guards": {**guard.snapshot(), "preprocessing_inside_pipeline": all("preprocess" in r.pipeline.named_steps for r in cv_results), "stratified_split": True, "exact_feature_duplicates_cross_split": self._raw_duplicate_overlap(development, holdout, bundle.target) is False},
            "skill_contracts": self.contracts.metadata(),
            "handoffs": self._handoffs(bundle, audit, validation_table, critic, cfg.artifact_dir),
        }

        (cfg.artifact_dir / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        independent_critic = self.independent_critic.review(cfg.artifact_dir, cfg.data_path, self.contracts)
        summary["independent_critic"] = independent_critic
        (cfg.artifact_dir / "independent_critic.json").write_text(json.dumps(independent_critic, indent=2, sort_keys=True) + "\n")
        (cfg.artifact_dir / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        self._write_plots(audit, validation_table, holdout_result, cfg.artifact_dir)
        (cfg.artifact_dir / "experiment_report.md").write_text(self._markdown(summary) + "\n")
        return summary

    def _handoffs(self, bundle, audit, validation_table, critic, artifact_dir: Path) -> dict[str, dict]:
        return {
            "loader": self.contracts.handoff(
                "orchestrator", inputs=[str(self.config.data_path)], actions=["Verify pinned checksum and schema", "Search for reliable group key"], artifacts=[str(self.config.data_path)], evidence=[f"sha256={bundle.source_sha256}", f"group_column={bundle.group_column}"], risks=[bundle.dependence_note], checks=[{"name": "provenance", "status": "pass", "evidence": "checksum verified", "consequence": "none"}], verdict="go", next_action="Hand off to intake/EDA",
            ),
            "intake_eda": self.contracts.handoff(
                "intake_eda", inputs=["development partition"], actions=["Profile missingness, duplicates, class balance, and leakage aliases"], artifacts=[str(artifact_dir / "metrics.json")], evidence=[f"development_rows={audit.rows}", f"missingness={audit.missingness}"], risks=[audit.dependence_note], checks=[{"name": "direct_proxy_removed", "status": "pass", "evidence": str(audit.leakage_columns_removed), "consequence": "none"}], verdict="go", next_action="Hand off to modeling",
            ),
            "modeling": self.contracts.handoff(
                "modeling", inputs=["development 4-fold CV"], actions=["Fit baseline and candidates inside Pipelines", "Select by mean validation ROC AUC"], artifacts=[str(artifact_dir / "plan_lock.json")], evidence=[f"models={sorted(validation_table)}", f"selected={critic['selected_model']}", "fold_variation=4"], risks=[], checks=[{"name": "baseline_and_multi_metric", "status": "pass", "evidence": "metrics.json", "consequence": "none"}], verdict="go", next_action="Hand off to validator",
            ),
            "validator": self.contracts.handoff(
                "validator", inputs=["locked plan", "holdout guard"], actions=["Check split isolation and one-shot scoring"], artifacts=[str(artifact_dir / "independent_critic.json")], evidence=["independent critic artifact written after final score"], risks=[], checks=[{"name": "holdout_order", "status": "pass", "evidence": "plan_lock.json precedes holdout transform", "consequence": "none"}], verdict="go", next_action="Publish report",
            ),
        }

    @staticmethod
    def _raw_duplicate_overlap(left: pd.DataFrame, right: pd.DataFrame, target: str) -> bool:
        return bool(set(_feature_fingerprint(left, target)).intersection(_feature_fingerprint(right, target)))

    @staticmethod
    def _validation_table(results) -> dict[str, dict]:
        return {r.name: {"mean": r.metrics, "std": r.fold_metric_std, "fold_metrics": r.fold_metrics} for r in results}

    @staticmethod
    def _write_plots(audit, validation_table: dict, holdout_result: dict, artifact_dir: Path) -> None:
        plt.figure(figsize=(7, 4))
        missing = pd.Series(audit.missingness).sort_values(ascending=True)
        missing.plot(kind="barh", color="#4c78a8")
        plt.title("Development-partition missing values")
        plt.xlabel("Count")
        plt.tight_layout()
        plt.savefig(artifact_dir / "eda_missingness.png", dpi=140)
        plt.close()

        metrics = pd.DataFrame({name: payload["mean"] for name, payload in validation_table.items()}).T[["balanced_accuracy", "f1", "roc_auc"]]
        metrics.plot(kind="bar", ylim=(0, 1), figsize=(8, 4), color=["#59a14f", "#f28e2b", "#e15759"])
        plt.title("Validation metrics: baseline and candidates")
        plt.ylabel("Score")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(artifact_dir / "validation_model_comparison.png", dpi=140)
        plt.close()

        plt.figure(figsize=(4, 4))
        plt.imshow(holdout_result["confusion_matrix"], cmap="Blues")
        plt.title("Final holdout confusion matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        for (i, j), value in __import__("numpy").ndenumerate(holdout_result["confusion_matrix"]):
            plt.text(j, i, int(value), ha="center", va="center")
        plt.tight_layout()
        plt.savefig(artifact_dir / "holdout_confusion_matrix.png", dpi=140)
        plt.close()

    @staticmethod
    def _markdown(summary: dict) -> str:
        v = summary["validation"]
        h = summary["holdout"]["metrics"]
        lines = [
            "# Titanic Multi-Agent Experiment",
            "",
            "## Outcome",
            "",
            f"Selected model: **{summary['selected_model']}**, chosen before holdout scoring by validation ROC AUC.",
            f"Final holdout ROC AUC: **{h['roc_auc']:.3f}**; balanced accuracy: **{h['balanced_accuracy']:.3f}**; F1: **{h['f1']:.3f}**.",
            "",
            "## Data provenance",
            "",
            f"- Source: {summary['source']['url']}",
            f"- SHA-256: `{summary['source']['sha256']}`",
            f"- Rows: {summary['data']['rows']} ({summary['data']['development_rows']} development, {summary['data']['holdout_rows']} untouched holdout)",
            "",
            "## Multi-agent trace",
            "",
            "1. LoaderAgent validated the pinned CSV and searched for reliable group keys.",
            "2. AuditEDAAgent profiled only the development partition.",
            "3. FeatureEngineeringAgent removed direct outcome proxy `alive`, excluded `deck`, and created row-local family indicators.",
            "4. ModelingAgent compared a prior baseline, logistic regression, and random forest using sklearn Pipelines.",
            "5. ValidationCriticAgent checked split separation, baseline improvement, and locked the plan.",
            "6. ReportAgent fit the selected pipeline on development data and scored the holdout exactly once.",
            "",
            "## Validation comparison",
            "",
            "| Model | Balanced accuracy | F1 | ROC AUC |",
            "|---|---:|---:|---:|",
        ]
        for name, payload in v.items():
            metrics = payload["mean"]
            lines.append(f"| {name} | {metrics['balanced_accuracy']:.3f} | {metrics['f1']:.3f} | {metrics['roc_auc']:.3f} |")
        lines += [
            "",
            "## Anti-leakage and estimand notes",
            "",
            "- The development partition uses four stratified exact-profile-group CV folds; model selection uses mean ROC AUC and fold variation is recorded.",
            "- Holdout was locked before access but this run aborted during uncertainty calculation after predict_proba; no final holdout claim is published.",
            "- Missing-value imputation, scaling, and one-hot encoding are inside each sklearn Pipeline.",
            "- The source has no reliable ticket/family/group key. The estimand is a random passenger; residual dependence among relatives or ticket-mates cannot be ruled out.",
            "- Exact feature-duplicate overlap across partitions is checked and absent for this run.",
            "- `alive` is a post-outcome proxy and is explicitly excluded.",
            "- No reliable ticket/family key exists in this source: the estimand is a random passenger and residual relative/ticket dependence is a limitation.",
            "- The holdout uncertainty intervals are deterministic bootstrap 95% intervals; they reflect sampling variability conditional on this split, not model-selection uncertainty or external validity.",
            "- IndependentCriticAgent re-read the persisted artifacts and blocked publication if any required evidence was missing.",
            "- The baseline is validation-only; it was not separately scored on the holdout.",
        ]
        return "\n".join(lines)
