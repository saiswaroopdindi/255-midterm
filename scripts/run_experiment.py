"""Run the Titanic multi-agent experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ds_experiment.orchestrator import ExperimentConfig, MultiAgentOrchestrator  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/titanic.csv")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "data/reproduced")
    parser.add_argument("--seed", type=int, default=255)
    args = parser.parse_args()
    archive = ROOT / "data/artifacts"
    if args.artifacts.resolve().is_relative_to(archive):
        parser.error("choose a new output directory outside the submitted evidence in data/artifacts")
    summary = MultiAgentOrchestrator(ExperimentConfig(args.data, args.artifacts, seed=args.seed)).run()
    print(json.dumps({"selected_model": summary["selected_model"], "holdout": summary["holdout"], "artifacts": str(args.artifacts)}, indent=2))


if __name__ == "__main__":
    main()
