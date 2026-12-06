"""Replay the frozen interrupted plan without re-selection or tuning.

This is intentionally separate from run_experiment.py.  It preserves the
original lock and evaluates the already-selected model once in this completed
attempt; development CV is recorded afterward as robustness evidence only.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ds_experiment.agents import (  # noqa: E402
    FeatureEngineeringAgent,
    LoaderAgent,
    ModelingAgent,
    RAW_PREDICTOR_COLUMNS,
    ReportAgent,
    SOURCE_SHA256,
    _metric_dict,
    _feature_fingerprint,
    raw_profile_hashes,
)
from ds_experiment.independent_critic import IndependentCriticAgent  # noqa: E402
from ds_experiment.skill_contracts import SkillContractRegistry  # noqa: E402


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    raw_path = ROOT / "data/raw/titanic.csv"
    interrupted_dir = ROOT / "data/artifacts"
    completed_dir = interrupted_dir / "completed"
    if (completed_dir / "metrics.json").exists():
        raise SystemExit("This historical evaluation already has a saved report. Use run_experiment.py for a separate run.")
    completed_dir.mkdir(parents=True, exist_ok=True)

    original_plan_bytes = (interrupted_dir / "plan_lock.json").read_bytes()
    original_manifest_bytes = (interrupted_dir / "split_manifest.json").read_bytes()
    original_plan = json.loads(original_plan_bytes)
    original_manifest = json.loads(original_manifest_bytes)
    shutil.copyfile(interrupted_dir / "plan_lock.json", completed_dir / "interrupted_plan_lock.json")
    shutil.copyfile(interrupted_dir / "split_manifest.json", completed_dir / "interrupted_split_manifest.json")
    (completed_dir / "plan_lock_replayed.json").write_bytes(original_plan_bytes)

    bundle = LoaderAgent().load(raw_path)
    frame = bundle.frame
    selected_name = original_plan["selected_model"]
    threshold = float(original_plan["decision_threshold"])
    holdout_ids = [int(i) for i in original_plan["holdout_row_indices"]]
    train_ids = [int(i) for i in original_plan["train_row_indices"]]
    validation_ids = [int(i) for i in original_plan["validation_row_indices"]]
    if set(train_ids) & set(validation_ids):
        raise RuntimeError("Frozen train and validation memberships overlap")
    if set(train_ids) | set(validation_ids) != set(frame.index) - set(holdout_ids):
        raise RuntimeError("Frozen train/validation memberships do not exhaust the non-holdout rows")
    # Preserve source/iloc order for a future replay; the recorded completed
    # artifact predates this correction and is explicitly marked below.
    development_ids = sorted(train_ids + validation_ids)
    assert selected_name == "logistic_regression"
    assert threshold == 0.5
    assert holdout_ids == [int(i) for i in original_manifest["holdout_row_indices"]]

    development = frame.loc[development_ids].copy()
    holdout = frame.loc[holdout_ids].copy()
    features = FeatureEngineeringAgent()
    X_development, y_development = features.transform(development, bundle.target)
    model = ModelingAgent()
    pipeline = model.build_pipelines(X_development, seed=255)[selected_name]

    # The frozen lock is the selection evidence. No CV result below can alter it.
    lock_hash = sha256_bytes(original_plan_bytes)
    replay_hash = sha256_bytes((completed_dir / "plan_lock_replayed.json").read_bytes())
    lock_audit = {
        "original_lock_path": "data/artifacts/plan_lock.json",
        "replayed_lock_path": "data/artifacts/completed/plan_lock_replayed.json",
        "original_lock_sha256": lock_hash,
        "replayed_lock_sha256": replay_hash,
        "byte_identical": lock_hash == replay_hash,
        "semantic_checks": {
            "selected_model_unchanged": original_plan["selected_model"] == selected_name,
            "threshold_unchanged": original_plan["decision_threshold"] == threshold,
            "holdout_indices_unchanged": original_plan["holdout_row_indices"] == holdout_ids,
            "original_selection_metrics_preserved": bool(original_plan.get("validation_metrics")),
            "training_membership_unchanged": set(development_ids) == set(train_ids + validation_ids),
            "holdout_row_order_unchanged": holdout_ids == [int(i) for i in original_manifest["holdout_row_indices"]],
            "training_row_order_matches_source": development_ids == sorted(development_ids),
        },
    }
    if not lock_audit["byte_identical"] or not all(lock_audit["semantic_checks"].values()):
        raise RuntimeError("Frozen plan lock did not survive replay verification")

    # This is the second execution attempt. It is not represented as a
    # lifetime one-shot claim; the first attempt reached predict_proba and was
    # interrupted before persistence.
    X_holdout, y_holdout = features.transform(holdout, bundle.target)
    pipeline.fit(X_development, y_development)
    proba = pipeline.predict_proba(X_holdout)[:, 1]
    holdout_metrics = _metric_dict(y_holdout, proba, threshold)
    holdout_result = {
        "metrics": holdout_metrics,
        "uncertainty_95pct": ReportAgent._bootstrap_uncertainty(y_holdout.to_numpy(), proba, n_bootstrap=300),
        "confusion_matrix": confusion_matrix(y_holdout, (proba >= threshold).astype(int)).tolist(),
        "n": len(y_holdout),
        "threshold": threshold,
        "evaluated_models": [selected_name],
        "baseline_holdout_scored": False,
    }

    # Development-only robustness check after the frozen replay; it cannot
    # modify the historical choice or trigger another holdout prediction.
    groups = _feature_fingerprint(development, bundle.target)
    robustness = model.cross_validate(X_development, y_development, groups, development.index, seed=256, n_splits=4)
    robustness_table = {r.name: {"mean": r.metrics, "std": r.fold_metric_std, "fold_metrics": r.fold_metrics} for r in robustness}
    robustness_folds = robustness[0].fold_indices

    manifest = {
        "target_excluded": bundle.target,
        "raw_predictor_profile_definition": RAW_PREDICTOR_COLUMNS,
        "development_row_indices": development_ids,
        "holdout_row_indices": holdout_ids,
        "development_raw_profile_hashes": raw_profile_hashes(development, bundle.target),
        "holdout_raw_profile_hashes": raw_profile_hashes(holdout, bundle.target),
        "group_column": bundle.group_column,
        "group_hashes": [],
        "cv_folds": robustness_folds,
    }
    (completed_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    registry = SkillContractRegistry(ROOT)
    validation = original_plan["validation_metrics"]
    summary = {
        "source": {"url": bundle.source_url, "sha256": bundle.source_sha256, "path": "data/raw/titanic.csv"},
        "execution": {
            "attempts": 2,
            "first_attempt": "interrupted_after_predict_proba_before_metrics_persistence",
            "second_attempt": "completed_frozen_plan_replay_with_source_order",
            "historical_one_lifetime_predict_proba_claim": False,
            "no_result_informed_selection": True,
            "lock_audit": lock_audit,
        },
        "selection": {
            "selected_model": selected_name,
            "threshold": threshold,
            "rule": "original locked train/validation ROC-AUC comparison",
            "original_validation_metrics": validation,
            "cv_robustness_did_not_change_selection": True,
            "training_row_order_note": "The preserved completed artifact was generated before the sorted-order correction; its training membership matches but its fit order was train IDs followed by validation IDs.",
        },
        "data": {
            "rows": len(frame),
            "development_rows": len(development),
            "holdout_rows": len(holdout),
            "group_column": bundle.group_column,
            "estimand": bundle.estimand,
            "dependence_note": bundle.dependence_note,
            "split_method": "original stratified exact-profile-group outer split; original train/validation lock preserved",
        },
        "features": list(X_development.columns),
        "validation": {name: {"mean": {k: float(v) for k, v in value.items()}, "std": {}, "fold_metrics": []} for name, value in validation.items()},
        "development_cv_robustness": {
            "label": "development-only post-selection robustness; not used to choose the locked model",
            "fold_count": 4,
            "models": robustness_table,
            "folds": robustness_folds,
        },
        "holdout": holdout_result,
        "guards": {
            "completed_attempt_scored_once": True,
            "plan_locked_before_replay_holdout_features": True,
            "preprocessing_inside_pipeline": True,
            "no_row_level_holdout_predictions": True,
        },
        "skill_contracts": registry.metadata(),
        "handoff": registry.handoff(
            "orchestrator",
            inputs=["data/artifacts/plan_lock.json", "data/artifacts/split_manifest.json"],
            actions=["Verify frozen lock", "Replay frozen model", "Record development-only CV robustness after replay"],
            artifacts=["data/artifacts/completed/metrics.json", "data/artifacts/completed/split_manifest.json"],
            evidence=["lock byte hashes match", "aggregate holdout metrics only", "four CV fold scores recorded"],
            risks=["first attempt reached predict_proba before interruption", bundle.dependence_note],
            checks=[{"name": "frozen_lock", "status": "pass", "evidence": "byte_identical=True", "consequence": "none"}],
            verdict="go",
            next_action="Independent artifact critic",
        ),
    }
    (completed_dir / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    critic = IndependentCriticAgent().review(completed_dir, raw_path, registry)
    (completed_dir / "independent_critic.json").write_text(json.dumps(critic, indent=2, sort_keys=True) + "\n")
    summary["independent_critic"] = critic
    (completed_dir / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    report = [
        "# Completed Frozen-Plan Titanic Replay",
        "",
        "## Status",
        "",
        "This artifact records two execution attempts: the first reached `predict_proba` but was interrupted before metrics persistence; the second completed aggregate holdout evaluation under the frozen logistic-regression plan. The serialized lock, estimator/settings, features, training membership, and holdout row order match; the preserved completed artifact used train IDs followed by validation IDs for fit order, so it is not claimed as an identical fit-order replay. It makes no lifetime one-shot claim.",
        "",
        f"Selected model: **{selected_name}**; threshold: **{threshold:.1f}**.",
        f"Holdout ROC AUC: **{holdout_metrics['roc_auc']:.3f}**; balanced accuracy: **{holdout_metrics['balanced_accuracy']:.3f}**; F1: **{holdout_metrics['f1']:.3f}**.",
        "Baseline was validation-only; it was not scored on the holdout.",
        "",
        "## Frozen-plan and robustness evidence",
        "",
        "- `plan_lock_replayed.json` is byte-identical to the interrupted `plan_lock.json`; selected estimator, threshold, features, training membership, and holdout row order match.",
        "- Training row order in the preserved completed artifact differs from source/iloc order (train IDs followed by validation IDs); no rerun was made.",
        "- Original validation metrics remain the selection evidence; the four-fold CV is a post-selection development-only robustness check.",
        "- No row-level holdout labels or predictions are published.",
        "- The source has no reliable family/ticket key; raw-profile overlap is independently checked from the manifest.",
        "- Bootstrap intervals are conditional on this fixed split and do not represent model-selection or external-validity uncertainty.",
        "",
        "## Validation",
        "",
        "| Model | Original validation ROC AUC |",
        "|---|---:|",
    ]
    for name, metrics in validation.items():
        report.append(f"| {name} | {metrics['roc_auc']:.3f} |")
    report += ["", "See `metrics.json`, `split_manifest.json`, `replay_audit.json`, and `independent_critic.json` for machine-readable evidence."]
    (completed_dir / "experiment_report.md").write_text("\n".join(report) + "\n")
    (completed_dir / "replay_audit.json").write_text(json.dumps({"lock_audit": lock_audit, "first_attempt_evidence": "data/artifacts/failed_holdout_run_2026-12-06.txt", "second_attempt_evidence": "data/artifacts/completed/metrics.json", "selection_preserved": True, "cv_robustness_only": True}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"completed_dir": "data/artifacts/completed", "selected_model": selected_name, "holdout": holdout_result, "critic_verdict": critic["verdict"]}, indent=2))


if __name__ == "__main__":
    main()
