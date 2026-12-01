"""Build single-column figures and editable table specifications from saved data.

Read the JSON configuration before importing plotting libraries. No model
inference or statistical refitting is performed. Paths are relative to the
configured project root, so the same script also runs in the release bundle.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    root = (path.parent / config["project_root"]).resolve()
    return config, root


def build_tables(config, data):
    """Separate estimates and intervals without changing their precision."""
    languages, labels = config["languages"], config["language_labels"]
    main = data["interactions"]
    main = main[main.condition.eq("base_raw_continuation") & main.scorer_tuning.eq("base")]
    panels = []
    for code, name in [("main", "Endpoint comparison"), ("OD1", "OD1 comparison"), ("OD2", "OD2 comparison")]:
        rows = []
        for language in languages:
            row = main[main.language.eq(language) & main.contrast.eq(code)].iloc[0]
            rows.append([labels[language], f"{row.interaction:+.4f}", f"[{row.interaction_low:.4f}, {row.interaction_high:.4f}]"])
        panels.append({"title": name, "headers": ["Collection", "Interaction", "95% interval"], "rows": rows})
    tables = [{"number": "I", "title": "Generator-Scorer Interaction Estimates", "panels": panels}]
    panels = []
    for example in config["operating_examples"]:
        part = data["operating"]
        for key in ["language", "condition", "generator_id", "scorer_id"]:
            part = part[part[key].eq(example[key])]
        row = part[part.target_fpr.eq(.01)].iloc[0]
        interval = lambda key: f"[{100*row[key+'_low']:.1f}, {100*row[key+'_high']:.1f}]"
        panels.append({"title": example["title"], "headers": ["Measure", "Estimate / 95% interval"], "rows": [
            ["Test TPR (%)", f"{100*row.point_tpr:.1f}"],
            ["TPR: fixed-rule interval", interval("conditional_tpr")],
            ["TPR: recalibration interval", interval("joint_tpr")],
            ["Test FPR (%)", f"{100*row.point_fpr:.1f} "+interval("joint_fpr")]
        ]})
    tables.append({"number": "II", "title": "Test Performance and Calibration Uncertainty", "panels": panels})
    panels = []
    for keys, title, precision, multiplier in [
        (["mean_excess_joint", "excess_low", "excess_high"], "Excess joint error (percentage points)", 2, 100),
        (["mean_phi", "phi_low", "phi_high"], "Pairwise phi correlation", 3, 1)
    ]:
        rows = []
        for language in languages:
            row = data["dependence"].set_index("language").loc[language]
            values = [multiplier * row[key] for key in keys]
            rows.append([labels[language], f"{values[0]:.{precision}f}", f"[{values[1]:.{precision}f}, {values[2]:.{precision}f}]"])
        panels.append({"title": title, "headers": ["Collection", "Estimate", "95% interval"], "rows": rows})
    tables.append({"number": "III", "title": "Fixed-Rule Pairwise Error Dependence", "panels": panels})
    return tables


def save_figure(fig, number, config, output, plt):
    # Deliberately keep the configured canvas: bbox_inches='tight' would change
    # the physical size and therefore the font size after insertion into Word.
    for extension in ["png", "svg", "pdf"]:
        fig.savefig(output / f"figure_{number}.{extension}", dpi=config["dpi"])
    plt.close(fig)


def heatmaps(config, data, output, plt, np):
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(5, 1, figsize=(config["width_in"], config["heights_in"]["1"]))
    selected = data["metrics"]
    selected = selected[selected.condition.eq("base_raw_continuation") & selected.scorer_tuning.eq("base") & selected.scoring_mode.eq("full_plain")]
    plotted = []
    for index, (ax, language) in enumerate(zip(axes, config["languages"])):
        frame = selected[selected.language.eq(language)]
        matrix = frame.pivot(index="generator_total_parameters_b", columns="scorer_total_parameters_b", values="test_calibrated_auroc").reindex(index=config["sizes"], columns=config["sizes"])
        assert matrix.shape == (5, 5) and not matrix.isna().any().any()
        image = ax.imshow(matrix, vmin=config["heatmap_color_limits"][0], vmax=config["heatmap_color_limits"][1], cmap="viridis", aspect="auto")
        for i in range(5):
            ax.add_patch(Rectangle((i-.5, i-.5), 1, 1, fill=False, edgecolor="#D55E00", linewidth=.95))
            for j in range(5):
                value = float(matrix.iloc[i, j])
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.4, color="white" if value < .78 else "black")
                plotted.append({"language": language, "generator_size": config["sizes"][i], "scorer_size": config["sizes"][j], "auroc": value})
        ax.set_title(f"({chr(97+index)}) {config['language_labels'][language]}", loc="left", fontsize=8, pad=3)
        ax.set_yticks(range(5), config["size_labels"])
        ax.set_xticks(range(5), config["size_labels"])
        ax.tick_params(length=0, pad=2)
        ax.tick_params(labelbottom=(index == 4))
        ax.set_ylabel("Generator (B)", fontsize=7.6, labelpad=2)
    axes[-1].set_xlabel("Scorer parameters (B)", labelpad=2)
    fig.subplots_adjust(left=.19, right=.98, top=.965, bottom=.15, hspace=.34)
    color_ax = fig.add_axes([.27, .055, .65, .013])
    colorbar = fig.colorbar(image, cax=color_ax, orientation="horizontal", ticks=[.5, .75, 1])
    colorbar.ax.tick_params(labelsize=7, length=2, pad=1)
    colorbar.set_label("Test AUROC", fontsize=8, labelpad=0)
    save_figure(fig, 1, config, output, plt)
    return plotted


def flagged_passages(config, data, output, plt):
    """Apply each scorer's fixed 1% calibration rule to the archived test scores."""
    metrics = data["metrics"]
    reference = metrics[
        metrics.language.eq("en") & metrics.condition.eq("base_raw_continuation")
        & metrics.scoring_mode.eq("full_plain") & metrics.generator_id.eq("qwen25_05b_base")
    ]
    groups = ["0.5B generator", "14B generator", "Source passages"]
    fig, ax = plt.subplots(figsize=(config["width_in"], config["heights_in"]["2"]))
    scorers = [
        ("qwen25_05b_base", "0.5B scorer", -0.18, "#185783", ""),
        ("qwen25_14b_base", "14B scorer", 0.18, "#D7975A", "///"),
    ]
    for scorer, label, offset, color, hatch in scorers:
        threshold = reference.loc[reference.scorer_id.eq(scorer), "threshold_at_1pct_fpr"].item()
        samples = data["ecdf"].loc[data["ecdf"].scorer_id.eq(scorer)]
        counts = []
        for group in groups:
            scores = samples.loc[samples.text_group.eq(group), "oriented_score"]
            if scores.size != 1000 or scores.isna().any():
                raise ValueError(f"Expected 1,000 valid scores for {scorer}, {group}")
            counts.append(int(scores.ge(threshold).sum()))
        positions = [i + offset for i in range(len(groups))]
        bars = ax.barh(positions, counts, height=0.30, label=label, color=color,
                       edgecolor="#363636", linewidth=0.45, hatch=hatch)
        ax.bar_label(bars, labels=[str(count) for count in counts], padding=3)
    ax.set_yticks(range(len(groups)), ["0.5B model\ncontinuations", "14B model\ncontinuations", "HPLT source\npassages"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1120)
    ax.set_xticks([0, 250, 500, 750, 1000], ["0", "250", "500", "750", "1,000"])
    ax.set_xlabel("Passages flagged as AI-generated (out of 1,000)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 1000)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", linewidth=0.5, color="#DDDDDD")
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=False)
    fig.subplots_adjust(left=.28, right=.97, top=.84, bottom=.22)
    save_figure(fig, 2, config, output, plt)


def lexical(config, data, output, plt):
    estimates = data["regression"]
    estimates = estimates[estimates.model.eq("adjusted_domain") & estimates.outcome.eq("all_ten_miss") & estimates.lexical_feature.eq("source_generated_sequence_ratio") & estimates.term.eq("source_generated_sequence_ratio_per_0.1")].set_index("language").loc[config["languages"]]
    contrasts = data["lexical_contrasts"]
    contrasts = contrasts[contrasts.lexical_feature.eq("source_generated_sequence_ratio")].set_index("language").loc[config["languages"]]
    fig, axes = plt.subplots(2, 1, figsize=(config["width_in"], config["heights_in"]["3"]))
    for index, (language, row) in enumerate(estimates.iterrows()):
        axes[0].errorbar(row.odds_ratio, index, xerr=[[row.odds_ratio-row.odds_ratio_low], [row.odds_ratio_high-row.odds_ratio]], fmt="o", color="#0072B2", capsize=2, markersize=3.5)
        c = contrasts.loc[language]
        axes[1].errorbar(100*c.high_minus_low, index, xerr=[[100*(c.high_minus_low-c.ci_low)], [100*(c.ci_high-c.high_minus_low)]], fmt="s", color="#D55E00", capsize=2, markersize=3.5)
    short_labels = [config["language_labels"][x] for x in config["languages"]]
    for ax in axes:
        ax.set_yticks(range(5), short_labels, fontsize=7.5)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axvline(1, color="#888888", linestyle=":")
    axes[0].set(xlabel="Odds ratio per +0.1 similarity", xlim=(.9, 2.8))
    axes[0].set_title("(a) Adjusted association", loc="left", fontsize=8)
    axes[1].axvline(0, color="#888888", linestyle=":")
    axes[1].set(xlabel="High minus low miss rate\n(percentage points)", xlim=(-2, 52))
    axes[1].set_title("(b) Within-length contrast", loc="left", fontsize=8)
    fig.subplots_adjust(left=.34, right=.98, top=.93, bottom=.17, hspace=.76)
    save_figure(fig, 3, config, output, plt)


def build(config_path):
    config, root = load_config(config_path)
    output = root / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output/".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    plt.rcParams.update({"font.family": config["font_family"], "font.size": config["font_pt"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.unicode_minus": False})
    paths = {key: root/value for key, value in config["inputs"].items()}
    data = {key: pd.read_csv(path) for key, path in paths.items()}
    plotted = heatmaps(config, data, output, plt, np)
    flagged_passages(config, data, output, plt)
    lexical(config, data, output, plt)
    tables = build_tables(config, data)
    (output/"tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=2), encoding="utf-8")
    for table in tables:
        with (output/f"table_{table['number']}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            for panel in table["panels"]:
                writer.writerow([panel['title']])
                writer.writerow(panel["headers"])
                writer.writerows(panel["rows"])
                writer.writerow([])
    manifest = {"config": config, "input_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest() for key,path in paths.items()}, "heatmap_cells": plotted, "figures": 3, "logical_tables": 3, "table_panels": sum(len(t["panels"]) for t in tables), "dpi": config["dpi"]}
    (output/"asset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "figures": 3, "table_panels": manifest["table_panels"], "dpi": config["dpi"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    build(parser.parse_args().config)
