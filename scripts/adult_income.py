"""Development and one-time final evaluation for the official UCI Adult split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RELEASE_OUTPUT = ROOT / "artifacts/adult-income"
RELEASE_MODEL = ROOT / "data/raw/adult-model.joblib"
SOURCE = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"
DEV_SHA = "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d"
SCHEMA = (
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
)
NUM = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CAT = ["workclass", "marital-status", "occupation", "relationship", "native-country"]
FEATURES = NUM + CAT
SEED = 255
THRESHOLD = 0.5
SKILLS = ("orchestrator", "intake-eda", "modeling", "validator")


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, payload, *, exclusive=False):
    if exclusive:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            import os

            os.fsync(stream.fileno())
    else:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        temporary.replace(path)


def read_adult(payload, expected_rows, *, period_suffix=False):
    records = []
    for fields in csv.reader(io.StringIO(payload.decode("ascii")), skipinitialspace=True):
        if not fields or fields[0].lstrip().startswith("|"):
            continue
        fields = [value.strip() for value in fields]
        if len(fields) != len(SCHEMA):
            raise ValueError("Unexpected Adult schema")
        records.append(fields)
    if len(records) != expected_rows:
        raise ValueError("Unexpected UCI Adult partition size")
    frame = pd.DataFrame(records, columns=SCHEMA).replace("?", np.nan)
    target = frame["income"]
    if period_suffix:
        target = target.str.removesuffix(".")
    if set(target) != {"<=50K", ">50K"}:
        raise ValueError("Unexpected Adult labels")
    raw = frame.loc[:, FEATURES].copy()
    for name in NUM:
        raw[name] = pd.to_numeric(raw[name], errors="raise")
    return raw, target.eq(">50K").astype(int)


def profile_keys(raw):
    normalized = raw.astype(object).where(raw.notna(), None)
    return list(normalized.itertuples(index=False, name=None))


def candidates():
    # Every learned transform is fitted inside the same pipeline as the model.
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), NUM),
        ("category", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                               ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT),
    ])
    return {
        "prior_dummy": Pipeline([("model", DummyClassifier(strategy="prior"))]),
        "logistic_regression": Pipeline([
            ("features", preprocessor), ("model", LogisticRegression(max_iter=700, random_state=SEED)),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("features", preprocessor), ("model", HistGradientBoostingClassifier(
                max_iter=100, max_leaf_nodes=31, early_stopping=False, random_state=SEED)),
        ]),
    }


def measures(y, probability):
    predicted = probability >= THRESHOLD
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "accuracy": float(accuracy_score(y, predicted)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
    }


def development_data(path):
    payload = path.read_bytes()
    if sha(payload) != DEV_SHA:
        raise ValueError("Development file SHA-256 mismatch")
    return read_adult(payload, 32561)


def prepare(dev_path, output, model_path):
    from sklearn.base import clone

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) or model_path.exists():
        raise RuntimeError("Prepare requires an empty evidence directory and a new model path")
    raw, y = development_data(dev_path)
    groups = pd.factorize(pd.Series(profile_keys(raw), dtype=object))[0]
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    pipeline_set = candidates()
    results = {name: [] for name in pipeline_set}
    folds, fitting_warnings = [], []
    for fold_id, (train, validation) in enumerate(cv.split(raw, y, groups), 1):
        if np.intersect1d(groups[train], groups[validation]).size:
            raise RuntimeError("Predictor profiles overlap within a development fold")
        folds.append({
            "fold": fold_id, "train_rows": len(train), "validation_rows": len(validation),
            "validation_positive_rate": float(y.iloc[validation].mean()),
            "validation_row_indices": validation.tolist(), "overlapping_profiles": 0,
        })
        for name, pipeline in pipeline_set.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit = clone(pipeline).fit(raw.iloc[train], y.iloc[train])
            fitting_warnings.extend(f"{name} fold {fold_id}: {item.message}" for item in caught)
            results[name].append(measures(y.iloc[validation], fit.predict_proba(raw.iloc[validation])[:, 1]))
    assigned = sorted(index for fold in folds for index in fold["validation_row_indices"])
    if assigned != list(range(len(raw))):
        raise RuntimeError("Development fold assignments do not cover each row once")
    summary = {}
    for name, rows in results.items():
        summary[name] = {
            "mean": {key: float(np.mean([row[key] for row in rows])) for key in rows[0]},
            "sample_sd": {key: float(np.std([row[key] for row in rows], ddof=1)) for key in rows[0]},
            "fold_metrics": rows,
        }
    winner = max(summary, key=lambda name: (summary[name]["mean"]["roc_auc"], name))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = clone(pipeline_set[winner]).fit(raw, y)
    fitting_warnings.extend(f"{winner} full development: {item.message}" for item in caught)
    joblib.dump(fit, model_path, compress=3)
    skill_hashes = {}
    for role in SKILLS:
        skill = ROOT / "skills" / f"data-science-{role}" / "SKILL.md"
        skill_hashes[str(skill.relative_to(ROOT))] = sha(skill.read_bytes())
    development = {
        "rows": len(raw), "positive_rate": float(y.mean()),
        "missing_by_predictor": {key: int(value) for key, value in raw.isna().sum().items()},
        "unique_predictor_profiles": len(np.unique(groups)), "folds": folds,
        "models": summary, "fit_warnings": fitting_warnings,
    }
    save(output / "development.json", development)
    plan = {
        "locked_utc": now(), "source": "https://archive.ics.uci.edu/dataset/2/adult",
        "development_url": SOURCE + "adult.data", "development_sha256": DEV_SHA,
        "test_url": SOURCE + "adult.test", "expected_test_rows": 16281,
        "predictors": FEATURES, "target": "income > $50K", "seed": SEED,
        "selection_rule": "largest mean ROC AUC across three stratified profile-group development folds; lexicographic tie break",
        "selected_model": winner, "threshold": THRESHOLD,
        "test_rule": "Exclude official test rows matching any development approved-predictor profile. Retain all remaining official test rows and score the locked winner only.",
        "development_artifact_sha256": sha((output / "development.json").read_bytes()),
        "fitted_model_sha256": sha(model_path.read_bytes()),
        "workflow_sha256": sha(Path(__file__).read_bytes()), "skill_sha256": skill_hashes,
    }
    save(output / "plan.json", plan, exclusive=True)
    save(output / "plan.commit.json", {
        "created_utc": now(), "plan_sha256": sha((output / "plan.json").read_bytes()),
    }, exclusive=True)
    print(json.dumps({"selected_model": winner, "development_roc_auc": {
        name: result["mean"]["roc_auc"] for name, result in summary.items()}}, indent=2))


def score(dev_path, output, model_path):
    plan_payload = (output / "plan.json").read_bytes()
    plan = json.loads(plan_payload)
    commitment = json.loads((output / "plan.commit.json").read_bytes())
    fitted_bytes = model_path.read_bytes()
    expected = (
        commitment["plan_sha256"] == sha(plan_payload)
        and plan["fitted_model_sha256"] == sha(fitted_bytes)
        and plan["workflow_sha256"] == sha(Path(__file__).read_bytes())
        and plan["development_artifact_sha256"] == sha((output / "development.json").read_bytes())
    )
    if not expected or (output / "test.json").exists():
        raise RuntimeError("Existing test result or mismatched plan, model, workflow, or development evidence")
    x_dev, _ = development_data(dev_path)
    dev_keys = set(profile_keys(x_dev))
    predictor = joblib.load(io.BytesIO(fitted_bytes))
    attempt = {
        "state": "claimed", "claimed_utc": now(), "plan_sha256": sha(plan_payload),
        "fitted_model_sha256": sha(fitted_bytes),
    }
    # Exclusive persistent claim survives a crash and prevents any second score.
    save(output / "attempt.json", attempt, exclusive=True)
    with urlopen(plan["test_url"], timeout=45) as response:
        payload = response.read()
    raw, y = read_adult(payload, plan["expected_test_rows"], period_suffix=True)
    test_keys = profile_keys(raw)
    keep = np.fromiter((key not in dev_keys for key in test_keys), dtype=bool, count=len(test_keys))
    if not keep.any() or len(set(y.loc[keep])) != 2:
        raise RuntimeError("Unusable test subset under the fixed eligibility policy")
    test_raw, test_y = raw.loc[keep], y.loc[keep]
    probability = predictor.predict_proba(test_raw)[:, 1]
    metrics = measures(test_y, probability)
    result = {
        "completed_utc": now(), "selected_model": plan["selected_model"],
        "threshold": THRESHOLD, "plan_sha256": sha(plan_payload),
        "test_sha256": sha(payload), "official_test_rows": len(raw),
        "excluded_profile_overlap_rows": int((~keep).sum()), "evaluated_rows": len(test_raw),
        "positive_rows": int(test_y.sum()), "positive_rate": float(test_y.mean()),
        "remaining_development_profile_overlap": len(
            dev_keys.intersection(key for key, retained in zip(test_keys, keep) if retained)
        ),
        "metrics": metrics, "confusion_matrix": confusion_matrix(
            test_y, probability >= THRESHOLD, labels=[0, 1]).tolist(),
    }
    save(output / "test.json", result)
    attempt.update(state="completed", completed_utc=result["completed_utc"],
                   test_artifact_sha256=sha((output / "test.json").read_bytes()))
    save(output / "attempt.json", attempt)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("--dev", type=Path, default=ROOT / "data/raw/adult.data")
    parser.add_argument("--out", type=Path, default=RELEASE_OUTPUT)
    parser.add_argument("--model", type=Path, default=RELEASE_MODEL)
    args = parser.parse_args()
    if args.stage == "score" and (
        args.out.resolve() != RELEASE_OUTPUT or args.model.resolve() != RELEASE_MODEL
    ):
        parser.error("score uses the canonical release evidence directory and fitted model")
    stage = prepare if args.stage == "prepare" else score
    stage(args.dev, args.out, args.model)


if __name__ == "__main__":
    main()
