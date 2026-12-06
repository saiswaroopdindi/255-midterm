"""Independent artifact-level critic, separate from model selection logic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .agents import RAW_PREDICTOR_COLUMNS, SOURCE_SHA256, raw_profile_hashes
from .skill_contracts import SkillContractRegistry


class IndependentCriticAgent:
    """Re-read persisted artifacts and fail closed on missing evidence."""

    def review(self, artifact_dir: Path, data_path: Path, registry: SkillContractRegistry) -> dict[str, Any]:
        metrics_path = artifact_dir / "metrics.json"
        manifest_path = artifact_dir / "split_manifest.json"
        checks: list[dict[str, Any]] = []
        summary = json.loads(metrics_path.read_text())
        manifest = json.loads(manifest_path.read_text())

        checks.append(self._check("source_checksum", summary["source"]["sha256"] == SOURCE_SHA256, "metrics.json source hash matches pinned source"))
        checks.append(self._check("baseline_present", "baseline_dummy" in summary["validation"], "validation includes baseline_dummy"))
        checks.append(self._check("multi_metric", len(summary["validation"]["baseline_dummy"]["mean"]) >= 5, "validation records multiple metrics"))
        fold_results = summary.get("development_cv_robustness", {}).get("models", summary["validation"])
        checks.append(self._check("fold_variation", len(fold_results.get("baseline_dummy", {}).get("fold_metrics", [])) == 4, "development records four fold scores"))
        checks.append(self._check("pipeline_guard", summary["guards"]["preprocessing_inside_pipeline"] is True, "pipeline containment recorded"))
        checks.append(self._check("one_attempt_score", summary["guards"].get("completed_attempt_scored_once", summary["guards"].get("holdout_scored_once")) is True, "completed attempt has one aggregate score"))
        checks.append(self._check("plan_lock_order", summary["guards"].get("plan_locked_before_replay_holdout_features", summary["guards"].get("plan_locked_before_holdout")) is True, "plan lock precedes holdout feature materialization"))
        checks.append(self._check("baseline_validation_only", summary["holdout"]["baseline_holdout_scored"] is False and len(summary["holdout"]["evaluated_models"]) == 1, "baseline is validation-only and holdout has one evaluated model"))
        checks.append(self._check("no_row_level_holdout_predictions", not (artifact_dir / "predictions.csv").exists(), "no row-level holdout prediction artifact exists"))
        frame = pd.read_csv(data_path)
        holdout_rows = set(manifest["holdout_row_indices"])
        holdout_hashes = set(raw_profile_hashes(frame.loc[sorted(holdout_rows)], "survived"))
        fold_checks = []
        for fold in manifest["cv_folds"]:
            train_rows = set(fold["train_row_indices"])
            validation_rows = set(fold["validation_row_indices"])
            train_hashes = set(raw_profile_hashes(frame.loc[sorted(train_rows)], "survived"))
            validation_hashes = set(raw_profile_hashes(frame.loc[sorted(validation_rows)], "survived"))
            fold_checks.append(not (train_rows & validation_rows) and not (train_hashes & validation_hashes) and not (holdout_rows & train_rows) and not (holdout_rows & validation_rows) and not (holdout_hashes & train_hashes) and not (holdout_hashes & validation_hashes))
        checks.append(self._check("manifest_profile_disjointness", all(fold_checks), "independently recomputed raw-profile hashes are disjoint within every CV fold and from holdout"))
        checks.append(self._check("manifest_row_disjointness", all(fold_checks), "independently recomputed row-index sets are disjoint within every CV fold and from holdout"))
        checks.append(self._check("manifest_holdout_count", len(holdout_rows) == summary["holdout"]["n"], "manifest holdout row count matches aggregate score"))
        checks.append(self._check("no_group_claim", summary["data"]["group_column"] is None, "no unsupported group-isolation claim"))
        checks.append(self._check("raw_allowlist", summary["features"] == RAW_PREDICTOR_COLUMNS + ["family_size", "is_alone"], "feature allowlist excludes deck and label aliases"))

        failed = [check for check in checks if check["status"] != "pass"]
        verdict = "go" if not failed else "fix-first"
        result = registry.handoff(
            "validator",
            inputs=[self._public_path(metrics_path, registry), self._public_path(manifest_path, registry), self._public_path(data_path, registry)],
            actions=["Re-read persisted aggregate metrics and split manifest", "Recompute row/profile-hash disjointness", "Re-check provenance, baseline, metrics, holdout guard, and feature allowlist"],
            artifacts=[self._public_path(metrics_path, registry), self._public_path(manifest_path, registry)],
            evidence=[check["evidence"] for check in checks if check["status"] == "pass"],
            risks=[check["evidence"] for check in failed],
            checks=checks,
            verdict=verdict,
            next_action="Publish artifacts" if verdict == "go" else "Fix failed validation checks before publication",
        )
        return result

    @staticmethod
    def _public_path(path: Path, registry: SkillContractRegistry) -> str:
        try:
            return str(path.relative_to(registry.repo_root))
        except ValueError:
            return path.name

    @staticmethod
    def _check(name: str, passed: bool, evidence: str) -> dict[str, Any]:
        return {"name": name, "status": "pass" if passed else "fail", "evidence": evidence, "consequence": "none" if passed else "release blocked"}
