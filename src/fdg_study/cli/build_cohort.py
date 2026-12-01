from __future__ import annotations

import argparse
import json

from ..cohorts import build_common_cohort
from ..config import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a deterministic common successful generation cohort.")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--scope", choices=["local", "cloud"], required=True)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--generation-inputs", nargs="+", required=True)
    parser.add_argument("--target-calibration-per-language", type=int, required=True)
    parser.add_argument("--target-test-per-language", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment = load_yaml(args.experiment)["experiment"]
    artifacts = build_common_cohort(
        sources_path=args.sources,
        generation_paths=args.generation_inputs,
        targets_per_language={
            "calibration": args.target_calibration_per_language,
            "test": args.target_test_per_language,
        },
        experiment=experiment,
        scope=args.scope,
        output_dir=args.output_dir,
    )
    print(json.dumps({
        "manifest": str(artifacts.manifest),
        "selected_sources": str(artifacts.selected_sources),
        "failure_report": str(artifacts.failure_report),
        "summary": str(artifacts.summary),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
