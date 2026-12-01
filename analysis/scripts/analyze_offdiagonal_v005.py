"""Configuration-driven, source-paired diagnostics of existing score files.

No model inference occurs here. Freeze the accompanying memo before executing.
Every cell in a context shares bootstrap source weights. Intervals are marginal
and conditional on the saved Fast-DetectGPT calibration orientation.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from analyze_revision import auc, ranks, weighted_auc

ROOT = Path(__file__).resolve().parents[2]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bootstrap_weights(n: int, replicates: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([np.bincount(rng.integers(n, size=n), minlength=n)
                     for _ in range(replicates)], dtype=np.int16)


def auc_draws(scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Vectorized weighted rank AUROC, equivalent to the v0.0.4 helper.

    A source multiplicity is applied to both its human and generated member.
    Search boundaries handle ties with half credit. Chunking bounds memory.
    """
    human, generated = scores.T
    order = np.argsort(human, kind="stable")
    left = np.searchsorted(human[order], generated, side="left")
    right = np.searchsorted(human[order], generated, side="right")
    result = np.empty(len(weights))
    for start in range(0, len(weights), 250):
        w = weights[start:start + 250].astype(np.float64)
        cumulative = np.column_stack([np.zeros(len(w)), np.cumsum(w[:, order], axis=1)])
        result[start:start + len(w)] = (
            (w * (cumulative[:, left] + cumulative[:, right])).sum(axis=1)
            / (2 * w.sum(axis=1) ** 2)
        )
    ranked = ranks(scores)
    for index in [0, len(weights) // 2, len(weights) - 1]:
        assert abs(result[index] - weighted_auc(weights[index], ranked)) < 1e-12
    return result


def identity_fields(generator_type: str, scorer_type: str,
                    generator_sizes: list[str], scorer_sizes: list[str]) -> dict:
    equal_size = sum(g == s for g in generator_sizes for s in scorer_sizes)
    return {
        "equal_size_cells": equal_size,
        "exact_model_match_cells": equal_size if generator_type == scorer_type else 0,
        "cross_tuning_equal_size_cells": equal_size if generator_type != scorer_type else 0,
        "size_disjoint": equal_size == 0,
    }


def contrast_summary(points: np.ndarray, draws: np.ndarray, gi: list[int],
                     si: list[int], quantiles: list[float]) -> dict:
    # Axes are generator size, scorer size. Both pairs are ascending.
    small = points[gi[1], si[0]] - points[gi[0], si[0]]
    large = points[gi[1], si[1]] - points[gi[0], si[1]]
    d_small = draws[:, gi[1], si[0]] - draws[:, gi[0], si[0]]
    d_large = draws[:, gi[1], si[1]] - draws[:, gi[0], si[1]]
    output = {"sign_reversal": bool(small * large < 0)}
    for name, value, values in [
        ("delta_small", small, d_small),
        ("delta_large", large, d_large),
        ("interaction", large - small, d_large - d_small),
    ]:
        low, high = np.quantile(values, quantiles)
        output.update({name: float(value), name + "_low": float(low), name + "_high": float(high)})
    output["interval_direction"] = (
        "positive" if output["interaction_low"] > 0 else
        "negative" if output["interaction_high"] < 0 else "crosses_zero"
    )
    return output


def write_csv(rows: list[dict] | pd.DataFrame, output: Path, name: str) -> pd.DataFrame:
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(output / f"offdiagonal_{name}.csv", index=False)
    return frame


def load_groups(run: Path, config: dict) -> tuple[dict, pd.DataFrame, dict]:
    columns = ["global_id", "language", "condition", "generator_id", "scorer_id", "label",
               "calibrated_score", "fdg_discrepancy", "orientation", "token_count_used", "ll_mean",
               "fdg_raw_gap", "fdg_denom", "threshold"]
    path = run / "evaluation/error_ledger.parquet"
    ledger = pd.read_parquet(path, columns=columns, filters=[("scoring_mode", "=", "full_plain")])
    assert len(ledger) == 1_500_000 and ledger[columns[6:]].notna().all().all()
    metrics = pd.read_csv(run / "evaluation/metrics.csv")
    metrics = metrics[metrics.scoring_mode == "full_plain"]
    assert len(metrics) == 750
    indexed = metrics.set_index(["language", "condition", "generator_id", "scorer_id"])
    groups = {}
    max_error = 0.0
    for key, frame in ledger.groupby(["language", "condition", "generator_id", "scorer_id"], sort=True):
        human = frame[frame.label == 0].sort_values("global_id")
        generated = frame[frame.label == 1].sort_values("global_id")
        assert len(human) == len(generated) == 1000
        assert human.global_id.to_list() == generated.global_id.to_list()
        assert human.global_id.is_unique and generated.global_id.is_unique
        scores = np.column_stack([human.calibrated_score, generated.calibrated_score])
        assert np.allclose(frame.calibrated_score, frame.fdg_discrepancy * frame.orientation,
                           rtol=1e-12, atol=1e-12)
        difference = abs(auc(scores[:, 0], scores[:, 1]) - indexed.loc[key].test_calibrated_auroc)
        assert difference < 1e-12
        max_error = max(max_error, difference)
        groups[key] = {"ids": human.global_id.to_numpy(), "scores": scores,
                       "lengths": generated.token_count_used.to_numpy(),
                       "ll": np.column_stack([human.ll_mean, generated.ll_mean]),
                       "numerator": np.column_stack([human.fdg_raw_gap, generated.fdg_raw_gap]),
                       "denominator": np.column_stack([human.fdg_denom, generated.fdg_denom]),
                       "tokens": np.column_stack([human.token_count_used, generated.token_count_used]),
                       "threshold": float(frame.threshold.iloc[0]),
                       "orientation": int(frame.orientation.iloc[0])}
    assert len(groups) == 750
    return groups, indexed, {"groups": len(groups), "ledger_rows": len(ledger),
                             "maximum_saved_auroc_error": max_error,
                             "ledger_sha256": digest(path)}


def load_ll_orientations(run: Path, groups: dict) -> dict:
    orientations = {}
    columns = ["global_id", "language", "label", "ll_mean"]
    files = sorted((run / "scores").glob("*.parquet"))
    assert len(files) == 150
    for path in files:
        generator_condition, scorer = path.stem.split("__by__")
        generator, condition = generator_condition.split("__", 1)
        frame = pd.read_parquet(path, columns=columns,
                               filters=[("scoring_mode", "=", "full_plain"),
                                        ("split", "=", "calibration")])
        for language, part in frame.groupby("language", sort=True):
            human = part[part.label == 0].sort_values("global_id")
            ai = part[part.label == 1].sort_values("global_id")
            assert len(human) == len(ai) == 1000
            assert human.global_id.to_list() == ai.global_id.to_list()
            assert not set(human.global_id) & set(groups[(language, condition, generator, scorer)]["ids"])
            value = auc(human.ll_mean.to_numpy(), ai.ll_mean.to_numpy())
            orientations[(language, condition, generator, scorer)] = (
                -1 if value < .5 else 1, value
            )
    assert len(orientations) == 750
    return orientations


def make_heatmap(cells: pd.DataFrame, config: dict, output: Path) -> None:
    plt.rcParams.update({"font.family": config["font"], "font.size": 8, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 5, figsize=(7.15, 2.2), sharey=True)
    selected = cells[(cells.condition == config["conditions"][0]) &
                     (cells.scorer_tuning == "base") & (cells.statistic == "Fast-DetectGPT")]
    for ax, language, title in zip(axes, config["languages"], config["language_labels"]):
        frame = selected[selected.language == language]
        matrix = frame.pivot(index="generator_size", columns="scorer_size", values="auroc").reindex(
            index=config["sizes"], columns=config["sizes"]
        ).to_numpy()
        mesh = ax.imshow(matrix, vmin=.5, vmax=1, cmap="viridis", aspect="equal")
        for i in range(5):
            ax.add_patch(Rectangle((i-.5, i-.5), 1, 1, fill=False,
                                   edgecolor="#D55E00", linewidth=1.1))
            for j in range(5):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                        fontsize=6, color="white" if matrix[i, j] < .78 else "black")
        ax.set_xticks(range(5), config["size_labels"], rotation=60, ha="right", fontsize=6)
        ax.set_yticks(range(5), config["size_labels"], fontsize=7)
        ax.set_title(title.replace("Simplified ", "Simplified\n").replace("Traditional ", "Traditional\n"),
                     fontsize=8)
        ax.set_xlabel("Scorer size", fontsize=7)
    axes[0].set_ylabel("Generator size", fontsize=8)
    fig.subplots_adjust(left=.055, right=.92, bottom=.27, top=.83, wspace=.2)
    color_ax = fig.add_axes([.935, .29, .014, .51])
    fig.colorbar(mesh, cax=color_ax, label="AUROC")
    for extension in ["png", "svg"]:
        fig.savefig(output / f"offdiagonal_base_heatmap.{extension}", dpi=config["figure_dpi"])
    plt.close(fig)
    settings = config["main_heatmap"]
    fig, axes = plt.subplots(2, 3, figsize=(settings["width_in"], settings["height_in"]))
    for ax, language, title in zip(axes.flat, config["languages"], config["language_labels"]):
        frame = selected[selected.language == language]
        matrix = frame.pivot(index="generator_size", columns="scorer_size", values="auroc").reindex(
            index=config["sizes"], columns=config["sizes"]
        ).to_numpy()
        mesh = ax.imshow(matrix, vmin=.5, vmax=1, cmap="viridis", aspect="equal")
        for i in range(5):
            ax.add_patch(Rectangle((i-.5, i-.5), 1, 1, fill=False,
                                   edgecolor="#D55E00", linewidth=1.25))
            for j in range(5):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                        fontsize=settings["cell_font_pt"], color="white" if matrix[i, j] < .78 else "black")
        ax.set_xticks(range(5), config["size_labels"], rotation=45, ha="right",
                      fontsize=settings["label_font_pt"])
        ax.set_yticks(range(5), config["size_labels"], fontsize=settings["label_font_pt"])
        ax.set_xlabel("Scorer size", fontsize=settings["label_font_pt"])
        ax.set_ylabel("Generator size", fontsize=settings["label_font_pt"])
        ax.set_title(title, fontsize=9)
    axes[1, 2].axis("off")
    fig.subplots_adjust(left=.075, right=.975, bottom=.11, top=.94, wspace=.35, hspace=.64)
    color_ax = fig.add_axes([.745, .23, .20, .028])
    colorbar = fig.colorbar(mesh, cax=color_ax, orientation="horizontal")
    colorbar.set_label("Test AUROC", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    fig.text(.75, .40, "Base continuation\nBase scorers", ha="left", va="center", fontsize=10,
             linespacing=1.4)
    fig.text(.75, .315, "Orange outlines:\nexact model identity", ha="left", va="center", fontsize=9,
             linespacing=1.3)
    for extension in ["png", "svg"]:
        fig.savefig(output / f"offdiagonal_base_heatmap_main.{extension}", dpi=config["figure_dpi"])
    plt.close(fig)


def component_sensitivity(groups: dict, config: dict, output: Path) -> None:
    settings = config["component_sensitivity"]
    substitutions, distributions, inversions = [], [], []
    for language, generator_size in itertools.product(config["languages"], settings["generators"]):
        generator = f"qwen25_{generator_size}_base"
        endpoint = {size: groups[(language, config["conditions"][0], generator, f"qwen25_{size}_base")]
                    for size in settings["scorers"]}
        assert np.array_equal(*[value["ids"] for value in endpoint.values()])
        for scorer_size, cell in endpoint.items():
            for label, column in [("human", 0), ("generated", 1)]:
                row = dict(language=language, generator_id=generator, scorer_size=scorer_size,
                           label=label, sources=1000, orientation=cell["orientation"], threshold=cell["threshold"])
                variables = {"oriented_score": cell["scores"][:, column],
                             "raw_numerator": cell["numerator"][:, column],
                             "denominator": cell["denominator"][:, column],
                             "token_count": cell["tokens"][:, column],
                             "threshold_margin": cell["scores"][:, column] - cell["threshold"]}
                for variable, values in variables.items():
                    for suffix, value in zip(["p10", "p50", "p90"], np.quantile(values, settings["quantiles"])):
                        row[f"{variable}_{suffix}"] = float(value)
                row["fraction_at_or_above_threshold"] = float(np.mean(variables["threshold_margin"] >= 0))
                distributions.append(row)
        for numerator_size, denominator_size, target_size in itertools.product(settings["scorers"], repeat=3):
            raw = endpoint[numerator_size]["numerator"] / endpoint[denominator_size]["denominator"]
            orientation = endpoint[target_size]["orientation"]
            substitutions.append(dict(language=language, generator_id=generator,
                numerator_scorer=numerator_size, denominator_scorer=denominator_size,
                orientation_scorer=target_size, orientation=orientation, sources=1000,
                raw_auroc=auc(*raw.T), oriented_auroc=auc(*(orientation * raw).T),
                original_target_auroc=auc(*endpoint[target_size]["scores"].T),
                original_components=numerator_size == denominator_size == target_size))
        smaller, larger = [endpoint[size]["scores"] for size in settings["scorers"]]
        gap_small, gap_large = smaller[:, 1] - smaller[:, 0], larger[:, 1] - larger[:, 0]
        inversions.append(dict(language=language, generator_id=generator, sources=1000,
            smaller_correct_larger_inverted=int(((gap_small > 0) & (gap_large <= 0)).sum()),
            smaller_inverted_larger_correct=int(((gap_small <= 0) & (gap_large > 0)).sum()),
            correct_under_both=int(((gap_small > 0) & (gap_large > 0)).sum()),
            inverted_under_both=int(((gap_small <= 0) & (gap_large <= 0)).sum()),
            note="within-source human/AI gap signs, not all cross-source AUROC pairs"))
    write_csv(substitutions, output, "component_substitutions")
    write_csv(distributions, output, "distribution_quantiles")
    write_csv(inversions, output, "paired_gap_inversions")


def main(config: dict, config_path: Path) -> None:
    run, output = ROOT / config["run_dir"], ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    groups, metrics, audit = load_groups(run, config)
    print("Verified 750 full-plain groups and all saved AUROCs.", flush=True)
    if config["component_sensitivity"]["enabled"]:
        component_sensitivity(groups, config, output)
    ll_orientations = load_ll_orientations(run, groups) if config["mean_ll_sensitivity"]["enabled"] else {}
    sizes = config["sizes"]
    rects = [(list(g), list(s)) for g in itertools.combinations(sizes, 2)
             for s in itertools.combinations(sizes, 2) if not set(g) & set(s)]
    assert len(rects) == 30
    named = [("main", config["main_rectangle"]), ("OD1", config["OD1"]), ("OD2", config["OD2"])]
    cells, complete, named_rows, length_rows, ll_named_rows = [], [], [], [], []
    cell_length_invariant = True
    for li, language in enumerate(config["languages"]):
        weights = bootstrap_weights(1000, config["bootstrap_replicates"], config["seed"] + li)
        for condition, tuning in itertools.product(config["conditions"], config["scorer_tunings"]):
            generator_type = "base" if condition == config["conditions"][0] else "it"
            context = {"language": language, "condition": condition, "scorer_tuning": tuning}
            grid = [[groups[(language, condition, f"qwen25_{g}_{generator_type}", f"qwen25_{s}_{tuning}")]
                     for s in sizes] for g in sizes]
            ids = grid[0][0]["ids"]
            assert all(np.array_equal(cell["ids"], ids) for row in grid for cell in row)
            assert all(np.array_equal(row[0]["lengths"], cell["lengths"]) for row in grid for cell in row)
            points, draws = np.empty((5, 5)), np.empty((len(weights), 5, 5))
            ll_points = np.empty((5, 5))
            for gi, si in itertools.product(range(5), repeat=2):
                cell = grid[gi][si]
                points[gi, si] = auc(*cell["scores"].T)
                draws[:, gi, si] = auc_draws(cell["scores"], weights)
                base = {**context, "generator_type": generator_type,
                        "generator_size": sizes[gi], "scorer_size": sizes[si],
                        "sources": 1000,
                        **identity_fields(generator_type, tuning, [sizes[gi]], [sizes[si]])}
                low, high = np.quantile(draws[:, gi, si], config["confidence_quantiles"])
                cells.append({**base, "statistic": "Fast-DetectGPT", "orientation": cell["orientation"],
                              "auroc": points[gi, si], "auroc_low": low, "auroc_high": high})
                if ll_orientations:
                    key = (language, condition, f"qwen25_{sizes[gi]}_{generator_type}", f"qwen25_{sizes[si]}_{tuning}")
                    direction, calibration_auc = ll_orientations[key]
                    ll_points[gi, si] = auc(*(direction * cell["ll"]).T)
                    cells.append({**base, "statistic": "Mean log likelihood", "orientation": direction,
                                  "calibration_raw_auroc": calibration_auc, "auroc": ll_points[gi, si]})
            for generator_pair, scorer_pair in rects:
                gi, si = [sizes.index(x) for x in generator_pair], [sizes.index(x) for x in scorer_pair]
                row = {**context, "generator_type": generator_type,
                       "generator_low": generator_pair[0], "generator_high": generator_pair[1],
                       "scorer_low": scorer_pair[0], "scorer_high": scorer_pair[1], "sources": 1000,
                       **identity_fields(generator_type, tuning, generator_pair, scorer_pair),
                       **contrast_summary(points, draws, gi, si, config["confidence_quantiles"])}
                complete.append(row)
            for ni, (name, rectangle) in enumerate(named):
                gp, sp = rectangle["generators"], rectangle["scorers"]
                gi, si = [sizes.index(x) for x in gp], [sizes.index(x) for x in sp]
                base = {**context, "contrast": name, "generator_type": generator_type,
                        "generator_low": gp[0], "generator_high": gp[1],
                        "scorer_low": sp[0], "scorer_high": sp[1],
                        **identity_fields(generator_type, tuning, gp, sp)}
                named_rows.append({**base, "sources": 1000,
                                   **contrast_summary(points, draws, gi, si, config["confidence_quantiles"])})
                lengths = grid[gi[1]][0]["lengths"] / grid[gi[0]][0]["lengths"]
                settings = config["length_sensitivity"]
                select = ((lengths >= settings["minimum_pair_token_ratio"]) &
                          (lengths <= settings["maximum_pair_token_ratio"]))
                n = int(select.sum())
                if n < settings["minimum_sources"]:
                    length_rows.append({**base, "sources": n, "status": "below_frozen_minimum"})
                else:
                    # OD1 and main have the same generator pair. The same seed
                    # consequently produces identical source weights for them.
                    pair_code = gi[0] * 5 + gi[1]
                    selected_weights = bootstrap_weights(n, config["bootstrap_replicates"],
                        config["seed"] + settings["seed_offset"] + li * 100 + pair_code)
                    subpoints, subdraws = np.empty((2, 2)), np.empty((len(weights), 2, 2))
                    for gg, ss in itertools.product(range(2), repeat=2):
                        data = grid[gi[gg]][si[ss]]["scores"][select]
                        subpoints[gg, ss] = auc(*data.T)
                        subdraws[:, gg, ss] = auc_draws(data, selected_weights)
                    length_rows.append({**base, "sources": n, "status": "estimated",
                        **contrast_summary(subpoints, subdraws, [0, 1], [0, 1], config["confidence_quantiles"])})
                if ll_orientations:
                    subpoints, subdraws = np.empty((2, 2)), np.empty((len(weights), 2, 2))
                    for gg, ss in itertools.product(range(2), repeat=2):
                        key = (language, condition, f"qwen25_{gp[gg]}_{generator_type}", f"qwen25_{sp[ss]}_{tuning}")
                        direction, _ = ll_orientations[key]
                        data = direction * grid[gi[gg]][si[ss]]["ll"]
                        subpoints[gg, ss] = ll_points[gi[gg], si[ss]]
                        subdraws[:, gg, ss] = auc_draws(data, weights)
                    ll_named_rows.append({**base, "sources": 1000, "statistic": "Mean log likelihood",
                        **contrast_summary(subpoints, subdraws, [0, 1], [0, 1], config["confidence_quantiles"])})
            print(f"Completed 25-cell shared bootstrap, all 30 disjoint rectangles and named sensitivities: {language}/{condition}/{tuning}", flush=True)
    cells = write_csv(cells, output, "cells")
    complete = write_csv(complete, output, "all_rectangles")
    named_frame = write_csv(named_rows, output, "named_contrasts")
    length_frame = write_csv(length_rows, output, "length_sensitivity")
    ll_named = write_csv(ll_named_rows, output, "mean_ll_named_contrasts")
    assert len(complete) == 900 and len(named_frame) == len(length_frame) == 90
    assert complete.size_disjoint.all() and (complete.exact_model_match_cells == 0).all()
    assert complete.groupby(["language", "condition", "scorer_tuning"]).size().eq(30).all()
    old = pd.read_csv(ROOT / "deliverables/jlis/revision_v004/interaction_estimates.csv")
    check = named_frame[named_frame.contrast == "main"].merge(old,
        on=["language", "condition", "scorer_tuning"], suffixes=("_v005", "_v004"))
    assert len(check) == 30
    errors = {field: float(np.max(np.abs(check[field + "_v005"] - check[field + "_v004"])))
              for field in ["delta_small", "delta_large", "interaction", "interaction_low", "interaction_high"]}
    assert max(errors.values()) < 1e-12
    summaries = []
    for keys, frame in complete.groupby(["language", "condition", "scorer_tuning"], sort=False):
        summaries.append(dict(language=keys[0], condition=keys[1], scorer_tuning=keys[2],
            rectangles=len(frame), point_positive=int((frame.interaction > 0).sum()),
            point_negative=int((frame.interaction < 0).sum()),
            interval_positive=int((frame.interval_direction == "positive").sum()),
            interval_negative=int((frame.interval_direction == "negative").sum()),
            interval_crosses_zero=int((frame.interval_direction == "crosses_zero").sum()),
            sign_reversals=int(frame.sign_reversal.sum()),
            minimum_interaction=float(frame.interaction.min()), maximum_interaction=float(frame.interaction.max()),
            median_interaction=float(frame.interaction.median())))
    write_csv(summaries, output, "context_summary")
    # Full exceptions are a complement of the positive-interval subset, never
    # the primary reporting universe; the all-rectangles table is authoritative.
    write_csv(complete[complete.interval_direction != "positive"], output, "exceptions")
    # Exact/equal-size summaries are unweighted cell descriptions, not causal
    # effects of matching or independent observations.
    match = cells[cells.statistic == "Fast-DetectGPT"].copy()
    match["cell_relation"] = np.where(match.exact_model_match_cells == 1, "exact_model_match",
        np.where(match.equal_size_cells == 1, "equal_size_cross_tuning", "different_size"))
    match_summary = match.groupby(["language", "condition", "scorer_tuning", "cell_relation"]).agg(
        cells=("auroc", "size"), mean_auroc=("auroc", "mean"), median_auroc=("auroc", "median"),
        minimum_auroc=("auroc", "min"), maximum_auroc=("auroc", "max")).reset_index()
    write_csv(match_summary, output, "matching_summary")
    make_heatmap(cells, config, output)
    manifest = {
        "analysis_version": config["analysis_version"], "analysis_status": config["analysis_design"],
        "config_sha256": digest(config_path), "script_sha256": digest(Path(__file__)),
        "frozen_memo_sha256": digest(output / "offdiagonal_freeze_memo.md"),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                    "matplotlib": matplotlib.__version__},
        "audit": audit, "source_pairing_verified": True, "lengths_identical_across_scorers": cell_length_invariant,
        "bootstrap_replicates": config["bootstrap_replicates"],
        "seed_rule": "20261024 + language_index; identical source weights across all 25 cells",
        "interval_scope": "marginal 95%, conditional on saved orientation; not simultaneous",
        "matrix_contexts": 30, "fdg_cells": 750, "size_disjoint_rectangles": 900,
        "named_contrasts": 90, "mean_ll_named_contrasts": len(ll_named),
        "v004_main_reconciliation_max_errors": errors,
        "overall_offdiagonal": {
            "point_positive": int((complete.interaction > 0).sum()),
            "point_negative": int((complete.interaction < 0).sum()),
            "interval_directions": complete.interval_direction.value_counts().to_dict(),
            "sign_reversals": int(complete.sign_reversal.sum())},
        "model_inference_performed": False,
        "external_validation_performed": False,
        "outputs": {path.name: digest(path) for path in sorted(output.glob("offdiagonal_*.csv"))}
    }
    (output / "offdiagonal_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["overall_offdiagonal"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--figures-only", action="store_true",
                        help="Rebuild editable figures from the saved cell table without recomputing statistics.")
    arguments = parser.parse_args()
    configuration = json.loads(arguments.config.read_text(encoding="utf-8"))
    if arguments.figures_only:
        destination = ROOT / configuration["output_dir"]
        table = pd.read_csv(destination / "offdiagonal_cells.csv")
        make_heatmap(table, configuration, destination)
        manifest_path = destination / "offdiagonal_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("analysis_execution_script_sha256", manifest["script_sha256"])
        manifest.setdefault("analysis_execution_config_sha256", manifest["config_sha256"])
        manifest["script_sha256"] = digest(Path(__file__))
        manifest["config_sha256"] = digest(arguments.config)
        manifest["plot_finalization_note"] = (
            "After statistical execution, only figure-layout configuration and the figures-only entry point changed. "
            "Statistical execution hashes are retained separately; numerical settings and CSVs are unchanged."
        )
        manifest["figure_outputs"] = {
            path.name: digest(path) for path in sorted(destination.glob("offdiagonal_*.png"))
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print("Rebuilt both heatmap layouts from the saved 750-cell Fast-DetectGPT matrix.")
    else:
        main(configuration, arguments.config.resolve())
