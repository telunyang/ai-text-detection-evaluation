"""Prepare the corpus and run the study's paired generation and scoring grid."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from fdg_study.config import enabled_models, load_yaml


def jobs(cfg):
    run = Path(cfg["run_dir"])
    experiment = load_yaml(cfg["experiment"])["experiment"]
    data = load_yaml(cfg["datasets"])["settings"]
    models = enabled_models(load_yaml(cfg["models"]))
    conds = experiment["generation"]["conditions_by_tuning"]
    norm = Path(data["normalized_dir"])
    splits = [norm / f"{lang}_{split}.parquet" for lang in experiment["languages"] for split in experiment["splits"]]
    sources = run / "candidates.parquet"
    cohort = run / "cohorts/local"
    cells = [(m["id"], c) for m in models for c in conds[m["tuning"]]]
    files = [run / "generations" / f"{g}__{c}.parquet" for g, c in cells]
    options = ["--models", cfg["models"], "--hardware", cfg["hardware"], "--experiment", cfg["experiment"], "--resume-config", cfg["resume"]]
    yield "data", None, "prepare_multilingual", ["--config", cfg["datasets"], "--download-config", cfg["download"], "--languages", ",".join(experiment["languages"])]
    yield "data", None, "combine_sources", ["--inputs", *splits, "--output", sources, "--limit-calibration-per-language", cfg["candidate_per_split"], "--limit-test-per-language", cfg["candidate_per_split"]]
    for (g,c), path in zip(cells,files):
        yield "generate", None, "generate_local", [*options, "--prompts", cfg["prompts"], "--model-id", g, "--conditions", c, "--input", sources, "--output", path]
    yield "cohort", "local.cohort", "build_cohort", ["--experiment", cfg["experiment"], "--scope", "local", "--sources", sources, "--generation-inputs", *files, "--target-calibration-per-language", cfg["selected_per_split"], "--target-test-per-language", cfg["selected_per_split"], "--output-dir", cohort]
    for scorer in models:
        for path in files:
            name = f"{path.stem}__by__{scorer['id']}"
            yield "score", f"local.score.{name}", "score_local", [*options, "--scorer-id", scorer["id"], "--input", path, "--cohort-manifest", cohort/"cohort_manifest.parquet", "--output", run/"scores"/(name+".parquet")]
    evaluation = run/"evaluation"
    yield "evaluate", "local.evaluate", "evaluate_scores", ["--experiment",cfg["experiment"],"--resume-config",cfg["resume"],"--scope","local","--inputs",run/"scores/*.parquet","--output-dir",evaluation]
    yield "evaluate", "local.scaling_analysis", "summarize_scaling", ["--metrics",evaluation/"metrics.parquet","--models",cfg["models"],"--scope","local","--output-dir",run/"analysis"]
    error_options = experiment["error_analysis"]
    yield "evaluate", "errors.analyze", "analyze_errors", ["--ledger",evaluation/"error_ledger.parquet","--output-dir",run/"errors", "--persistent-fraction", error_options["persistent_fraction"], "--near-boundary-normalized", error_options["near_boundary_normalized"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=["all","data","generate","cohort","score","evaluate"], default="all")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    for stage, marker, module, options in jobs(cfg):
        if args.stage not in ("all",stage):
            continue
        cmd = [sys.executable, "-m", "fdg_study.cli."+module, *map(str,options)]
        print(json.dumps(cmd), flush=True)
        if args.execute:
            state = Path(cfg["run_dir"])/"state"/f"{marker}.json"
            if marker:
                state.parent.mkdir(parents=True, exist_ok=True)
                state.unlink(missing_ok=True)
            subprocess.run(cmd, check=True)
            if marker:
                tmp = state.with_suffix(".tmp")
                tmp.write_text(json.dumps({"status":"complete","command":cmd}), encoding="utf-8")
                tmp.replace(state)


if __name__ == "__main__":
    main()
