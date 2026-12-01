"""Revision-stage lexical and source robustness analyses of saved records.

No models are loaded and no text is generated. All run parameters are read from
the required JSON configuration. The analysis freeze describes estimands and
the handling of unsupported strata before new controlled outcomes are viewed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def save(frame, out, name):
    pd.DataFrame(frame).to_csv(out / f"{name}.csv", index=False)


def host(url):
    try:
        value = urlsplit(str(url)).hostname
        return value.lower().removeprefix("www.") if value else "missing"
    except ValueError:
        return "missing"


def sigmoid(eta):
    # Algebraically stable across the entire floating-point range.
    return np.exp(-np.logaddexp(0.0, -eta))


def cluster_covariance(x, residual, bread, clusters):
    groups, inverse = np.unique(clusters, return_inverse=True)
    score = np.zeros((len(groups), x.shape[1]))
    np.add.at(score, inverse, x * residual[:, None])
    n, p = x.shape
    correction = len(groups) / (len(groups)-1) * (n-1) / (n-p)
    covariance = correction * bread @ (score.T @ score) @ bread
    assert np.linalg.eigvalsh(covariance).min() > -1e-7
    return covariance


def regression(x, y, clusters, binary, cfg):
    n, p = x.shape
    rank = np.linalg.matrix_rank(x)
    if rank != p:
        return None, {"converged": False, "reason": "rank_deficient", "rank": rank, "parameters": p}
    if binary:
        beta = np.zeros(p)
        beta[0] = np.log(y.mean() / (1-y.mean()))
        converged = False
        for iteration in range(cfg["max_irls_iterations"]):
            prob = sigmoid(x @ beta)
            information = x.T @ (np.maximum(prob*(1-prob), 1e-12)[:, None] * x)
            gradient = x.T @ (y-prob)
            step = np.linalg.solve(information, gradient)
            likelihood = float(np.sum(y*(x @ beta)-np.logaddexp(0, x @ beta)))
            factor = 1.0
            while factor > 1e-8:
                candidate = beta + factor*step
                new_likelihood = float(np.sum(y*(x @ candidate)-np.logaddexp(0, x @ candidate)))
                if new_likelihood >= likelihood-1e-10:
                    break
                factor /= 2
            beta = candidate
            if np.max(np.abs(factor*step)) < cfg["irls_tolerance"]:
                converged = True
                break
        prob = sigmoid(x @ beta)
        residual = y-prob
        information = x.T @ ((prob*(1-prob))[:, None] * x)
        gradient = x.T @ residual
        eps = 1e-5
        numerical_information = np.column_stack([
            -(x.T @ (y-sigmoid(x @ (beta+eps*np.eye(p)[j])))-
              x.T @ (y-sigmoid(x @ (beta-eps*np.eye(p)[j]))))/(2*eps)
            for j in range(p)])
        hessian_relative_error = float(np.max(np.abs(numerical_information-information)) /
                                       max(1, np.max(np.abs(information))))
        assert hessian_relative_error < 1e-7
        bread = np.linalg.inv(information)
        details = dict(converged=converged, iterations=iteration+1,
                       gradient_max=float(np.max(np.abs(gradient))),
                       hessian_relative_error=hessian_relative_error,
                       predicted_min=float(prob.min()), predicted_max=float(prob.max()),
                       information_condition_number=float(np.linalg.cond(information)))
    else:
        beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        residual = y-x @ beta
        bread = np.linalg.inv(x.T @ x)
        # Independent normal-equation solution checks the least-squares solver.
        assert np.allclose(beta, np.linalg.solve(x.T @ x, x.T @ y), rtol=1e-7, atol=1e-8)
        details = dict(converged=True, gradient_max=float(np.max(np.abs(x.T @ residual))),
                       information_condition_number=float(np.linalg.cond(x.T @ x)))
    covariance = cluster_covariance(x, residual, bread, clusters)
    details.update(records=n, sources=len(np.unique(clusters)), parameters=p, rank=rank)
    return (beta, np.sqrt(np.maximum(np.diag(covariance), 0))), details


def design(frame, feature, adjusted, domain):
    values = [np.ones(len(frame)), frame[feature].to_numpy()/0.1]
    names = ["intercept", feature+"_per_0.1"]
    if adjusted:
        for name in ["generated_source_length_ratio", "log_generated_tokens", "log_source_tokens"]:
            if name == "log_source_tokens" and np.array_equal(frame[name].to_numpy(), frame.log_generated_tokens.to_numpy()):
                continue
            values.append(frame[name].to_numpy())
            names.append(name)
        for level in sorted(frame.generator_id.unique())[1:]:
            values.append((frame.generator_id == level).to_numpy().astype(float))
            names.append("generator_"+level)
    if domain:
        levels = sorted(frame.domain_group.unique())
        for level in levels[1:]:
            values.append((frame.domain_group == level).to_numpy().astype(float))
            names.append("domain_"+level)
    return np.column_stack(values), names


def stratified_analysis(texts, cfg, out):
    rows, results = [], []
    for li, language in enumerate(cfg["languages"]):
        frame = texts[texts.language == language].copy()
        sources = sorted(frame.global_id.unique())
        index = {source: j for j, source in enumerate(sources)}
        rng = np.random.default_rng(cfg["seed"]+li)
        boot = np.array([np.bincount(rng.integers(len(sources), size=len(sources)), minlength=len(sources))
                         for _ in range(cfg["bootstrap_replicates"])], dtype=np.int16)
        for feature in cfg["lexical_features"]:
            retained, eligible = [], []
            for generator, group in frame.groupby("generator_id", sort=True):
                group = group.copy()
                group["length_bin"] = pd.qcut(group.generated_token_count, cfg["length_bins"], duplicates="drop")
                for length_bin, part in group.groupby("length_bin", observed=True, sort=True):
                    median = float(part[feature].median())
                    high, low = part[feature] > median, part[feature] <= median
                    nh, nl = int(high.sum()), int(low.sum())
                    supported = min(nh, nl) >= cfg["minimum_arm_records"]
                    diff = float(part.loc[high, "all_ten_miss"].mean()-part.loc[low, "all_ten_miss"].mean())
                    rows.append(dict(language=language, generator_id=generator, lexical_feature=feature,
                        length_bin=str(length_bin), records=len(part), high_records=nh, low_records=nl,
                        median_cutpoint=median, generated_tokens_min=int(part.generated_token_count.min()),
                        generated_tokens_max=int(part.generated_token_count.max()),
                        high_similarity_mean=float(part.loc[high, feature].mean()),
                        low_similarity_mean=float(part.loc[low, feature].mean()),
                        high_all_ten_rate=float(part.loc[high, "all_ten_miss"].mean()),
                        low_all_ten_rate=float(part.loc[low, "all_ten_miss"].mean()),
                        high_minus_low=diff, supported=supported))
                    if supported:
                        retained.append((part, high, low))
                        eligible.append(len(part))
            weights = np.array(eligible, dtype=float)/sum(eligible)
            draws = np.zeros((cfg["bootstrap_replicates"], len(retained)))
            point = []
            for j, (part, high, low) in enumerate(retained):
                source_index = part.global_id.map(index).to_numpy()
                numerators, denominators = [], []
                for arm in [high, low]:
                    ix = source_index[arm.to_numpy()]
                    count = np.bincount(ix, minlength=len(sources))
                    total = np.bincount(ix, weights=part.loc[arm, "all_ten_miss"], minlength=len(sources))
                    denominators.append(boot @ count)
                    numerators.append(boot @ total)
                draws[:, j] = numerators[0]/denominators[0]-numerators[1]/denominators[1]
                point.append(float(part.loc[high, "all_ten_miss"].mean()-part.loc[low, "all_ten_miss"].mean()))
            pooled = draws @ weights
            valid = pooled[np.isfinite(pooled)]
            lo, hi = np.quantile(valid, [.025, .975])
            results.append(dict(language=language, lexical_feature=feature, records=len(frame), sources=len(sources),
                supported_records=sum(eligible), supported_fraction=sum(eligible)/len(frame),
                supported_strata=len(retained), high_minus_low=float(np.array(point) @ weights),
                ci_low=lo, ci_high=hi, bootstrap_replicates=len(pooled),
                undefined_draws=len(pooled)-len(valid), weighting="observed_stratum_size_fixed"))
    save(rows, out, "lexical_length_strata")
    save(results, out, "lexical_stratified_contrasts")


def regressions(texts, cfg, out):
    estimates, diagnostics = [], []
    for language in cfg["languages"]:
        frame = texts[texts.language == language].copy()
        for feature in cfg["lexical_features"]:
            for adjusted, domain, model in [(False, False, "unadjusted"), (True, False, "adjusted"),
                                             (True, True, "adjusted_domain")]:
                x, names = design(frame, feature, adjusted, domain)
                for outcome, binary in [("all_ten_miss", True), ("misses", False)]:
                    fit, status = regression(x, frame[outcome].to_numpy(dtype=float), frame.global_id.to_numpy(), binary, cfg)
                    status["omitted_exact_duplicate_log_source_tokens"] = adjusted and "log_source_tokens" not in names
                    diagnostics.append(dict(language=language, lexical_feature=feature, model=model, outcome=outcome, **status))
                    if fit is None or not status["converged"]:
                        continue
                    coefficients, errors = fit
                    for name, coef, se in zip(names, coefficients, errors):
                        estimates.append(dict(language=language, lexical_feature=feature, model=model, outcome=outcome,
                            term=name, coefficient=coef, cluster_se=se, ci_low=coef-1.959964*se, ci_high=coef+1.959964*se,
                            odds_ratio=float(np.exp(coef)) if binary else np.nan,
                            odds_ratio_low=float(np.exp(coef-1.959964*se)) if binary else np.nan,
                            odds_ratio_high=float(np.exp(coef+1.959964*se)) if binary else np.nan,
                            records=len(frame), sources=frame.global_id.nunique()))
        print("Controlled lexical models:", language, flush=True)
    save(estimates, out, "lexical_regression_estimates")
    save(diagnostics, out, "lexical_regression_diagnostics")


def numerical_verification(cfg):
    """Optional independent optimizer check; requires SciPy, not model inference."""
    from scipy.optimize import root

    out = ROOT/cfg["output_dir"]
    texts = pd.read_csv(out/"lexical_records.csv")
    checks = []
    for language in cfg["languages"]:
        frame = texts[texts.language == language]
        x, _ = design(frame, cfg["primary_feature"], True, True)
        y = frame.all_ten_miss.to_numpy(dtype=float)
        fit, diagnostics = regression(x, y, frame.global_id.to_numpy(), True, cfg)
        beta, se = fit
        center, scale = x[:, 1:].mean(axis=0), x[:, 1:].std(axis=0)
        z = np.column_stack([np.ones(len(x)), (x[:, 1:]-center)/scale])
        def gradient(b):
            return z.T @ (sigmoid(z @ b)-y)
        def hessian(b):
            p = sigmoid(z @ b)
            return z.T @ ((p*(1-p))[:, None]*z)
        # Starts from zero and solves the scaled score equations independently.
        alternative = root(gradient, np.zeros(x.shape[1]), jac=hessian, method="hybr", tol=1e-9)
        assert alternative.success, alternative.message
        alternative_beta = np.r_[alternative.x[0]-center @ (alternative.x[1:]/scale), alternative.x[1:]/scale]
        coefficient_difference = float(np.max(np.abs(beta-alternative_beta)))
        assert coefficient_difference < 1e-5
        # Explicit group-by-group outer products verify the vectorized sandwich.
        residual = y-sigmoid(x @ alternative_beta)
        meat = np.zeros((x.shape[1], x.shape[1]))
        clusters = frame.global_id.to_numpy()
        for cluster in np.unique(clusters):
            selected = clusters == cluster
            score = x[selected].T @ residual[selected]
            meat += np.outer(score, score)
        probability = sigmoid(x @ alternative_beta)
        bread = np.linalg.inv(x.T @ ((probability*(1-probability))[:, None]*x))
        n, p, g = len(frame), x.shape[1], len(np.unique(clusters))
        alternative_se = np.sqrt(np.diag((g/(g-1)*(n-1)/(n-p))*bread @ meat @ bread))
        se_difference = float(np.max(np.abs(se-alternative_se)))
        assert se_difference < 1e-5
        checks.append(dict(language=language, optimizer_success=bool(alternative.success),
            coefficient_max_abs_difference=coefficient_difference, cluster_se_max_abs_difference=se_difference,
            independent_optimizer_gradient_max=float(np.max(np.abs(gradient(alternative.x)))),
            internal_hessian_relative_error=diagnostics["hessian_relative_error"]))
    save(checks, out, "lexical_numerical_verification")
    print(pd.DataFrame(checks).to_string(index=False))


def weighted_auc(weights, h, a):
    values, inverse = np.unique(np.r_[h, a], return_inverse=True)
    bins = len(values)
    neg = np.bincount(inverse[:len(h)], weights=weights, minlength=bins)
    pos = np.bincount(inverse[len(h):], weights=weights, minlength=bins)
    return float(pos @ (np.cumsum(neg)-neg/2)/weights.sum()**2)


def source_robustness(run, cohort, cfg, out):
    columns = ["global_id", "language", "generator_id", "scorer_id", "label", "calibrated_score"]
    ledger = pd.read_parquet(run/"evaluation/error_ledger.parquet", columns=columns,
        filters=[("scoring_mode", "=", "full_plain"), ("condition", "=", cfg["sensitivity_condition"]),
                 ("generator_id", "in", cfg["endpoint_generators"]), ("scorer_id", "in", cfg["endpoint_scorers"])])
    rows = []
    for li, language in enumerate(cfg["languages"]):
        selected = cohort[(cohort.language == language) & cohort.selected & (cohort.split == "test")]
        assert len(selected) == 1000
        largest_host = selected.host.value_counts().index[0]
        subsets = [("all", selected), ("exclude_largest_host", selected[selected.host != largest_host])]
        subsets += [(time, selected[selected.time_group == time]) for time in cfg["time_labels"]]
        for si, (name, part) in enumerate(subsets):
            ids = sorted(part.global_id)
            row = dict(language=language, subset=name, sources=len(ids), largest_host=largest_host,
                       largest_host_sources=int((selected.host == largest_host).sum()),
                       interval_type="conditional_fixed_calibration_source_paired")
            if len(ids) < cfg["time_minimum_sources"]:
                row["estimable"] = False
                rows.append(row)
                continue
            arrays = []
            for scorer in cfg["endpoint_scorers"]:
                for generator in cfg["endpoint_generators"]:
                    group = ledger[(ledger.language == language) & (ledger.scorer_id == scorer) &
                                   (ledger.generator_id == generator) & ledger.global_id.isin(ids)]
                    matrix = group.pivot(index="global_id", columns="label", values="calibrated_score").loc[ids]
                    assert matrix.shape == (len(ids), 2) and not matrix.isna().any().any()
                    arrays.append(matrix.to_numpy())
            point = [weighted_auc(np.ones(len(ids)), a[:, 0], a[:, 1]) for a in arrays]
            rng = np.random.default_rng(cfg["seed"]+100+10*li+si)
            draws = []
            for _ in range(cfg["bootstrap_replicates"]):
                weights = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
                values = [weighted_auc(weights, a[:, 0], a[:, 1]) for a in arrays]
                draws.append(values[3]-values[2]-values[1]+values[0])
            low, high = np.quantile(draws, [.025, .975])
            row.update(estimable=True, delta_small=point[1]-point[0], delta_large=point[3]-point[2],
                       interaction=point[3]-point[2]-point[1]+point[0], ci_low=low, ci_high=high)
            rows.append(row)
        print("Source/time robustness:", language, flush=True)
    save(rows, out, "cohort_v005_interaction_robustness")


def audit_cohort(cohort, cfg, out):
    cohort = cohort.copy()
    cohort["selection_group"] = np.where(cohort.selected, "selected",
        np.where(cohort.complete_required_matrix, "eligible_reserve", "incomplete_generation"))
    rows, domains, times = [], [], []
    for keys, frame in cohort.groupby(["language", "split", "selection_group"], sort=True):
        row = dict(zip(["language", "split", "selection_group"], keys), records=len(frame),
                   distinct_hosts=frame.host.nunique(), truncated_fraction=frame.was_truncated.mean(),
                   complete_required_matrix_fraction=frame.complete_required_matrix.mean())
        for column in ["original_token_count", "token_count", "source_quality_score", "successful_required_cells"]:
            for suffix, q in [("q10", .1), ("median", .5), ("q90", .9)]:
                row[column+"_"+suffix] = frame[column].quantile(q)
        rows.append(row)
        for site, count in frame.host.value_counts().items():
            domains.append(dict(zip(["language", "split", "selection_group"], keys), host=site, records=count,
                                fraction=count/len(frame)))
        for time in cfg["time_labels"]:
            count = int((frame.time_group == time).sum())
            times.append(dict(zip(["language", "split", "selection_group"], keys), time_group=time,
                              records=count, fraction=count/len(frame)))
    save(rows, out, "cohort_v005_selection_audit")
    save(domains, out, "cohort_v005_domain_audit")
    save(times, out, "cohort_v005_time_audit")


def main(cfg):
    run, out = ROOT/cfg["run_dir"], ROOT/cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    cohort_path = run/"cohorts/local/cohort_manifest.parquet"
    cohort = pd.read_parquet(cohort_path)
    cohort["host"] = cohort.source_url.map(host)
    timestamps = pd.to_datetime(cohort.source_timestamp, errors="coerce", utc=True)
    cutoff = pd.Timestamp(cfg["time_cutoff"], tz="UTC")
    cohort["time_group"] = np.where(timestamps.isna(), "missing_or_invalid",
                                   np.where(timestamps < cutoff, "pre_2022", "2022_onward"))
    selected = cohort[cohort.selected]
    assert len(selected) == 10000 and not selected.global_id.duplicated().any()
    audit_cohort(cohort, cfg, out)

    # Generation-level audit is independent of the detector outcomes.
    generation_rows, generation_meta = [], []
    gen_cols = ["global_id", "language", "split", "generator_id", "condition", "source_token_count",
                "generated_token_count", "generation_attempts", "successful_attempt", "status",
                "pre_truncation_generated_token_count", "output_sanitization_applied", "exact_target_token_match",
                "length_tokenizer", "length_unit"]
    for path in sorted((run/"generations").glob("*.parquet")):
        frame = pd.read_parquet(path, columns=gen_cols)
        frame = frame.merge(selected[["global_id"]], on="global_id", validate="many_to_one")
        for keys, part in frame.groupby(["language", "split", "generator_id", "condition"]):
            generation_rows.append(dict(zip(["language", "split", "generator_id", "condition"], keys),
                records=len(part), successful_records=int((part.status == "ok").sum()),
                retry_fraction=float((part.generation_attempts > 1).mean()),
                attempts_mean=float(part.generation_attempts.mean()), attempts_max=int(part.generation_attempts.max()),
                length_tokenizer="|".join(sorted(part.length_tokenizer.dropna().unique())),
                length_unit="|".join(sorted(part.length_unit.dropna().unique())),
                sanitization_fraction=float(part.output_sanitization_applied.mean()),
                output_truncated_fraction=float((part.pre_truncation_generated_token_count > part.generated_token_count).mean()),
                exact_target_match_fraction=float(part.exact_target_token_match.mean()),
                source_tokens_median=float(part.source_token_count.median()),
                generated_tokens_min=int(part.generated_token_count.min()),
                generated_tokens_median=float(part.generated_token_count.median()),
                generated_tokens_max=int(part.generated_token_count.max())))
        generation_meta.append(frame[(frame.condition == cfg["condition"]) & (frame.split == "test")])
    save(generation_rows, out, "cohort_v005_generation_audit")
    generation_meta = pd.concat(generation_meta, ignore_index=True)
    assert len(generation_meta) == 25000

    cols = ["global_id", "language", "generator_id", "prediction", "scorer_id", "generated_source_length_ratio",
            "split", "target_fpr"] + cfg["lexical_features"]
    ledger_path = run/"evaluation/error_ledger.parquet"
    ledger = pd.read_parquet(ledger_path, columns=cols, filters=[("scoring_mode", "=", "full_plain"),
            ("condition", "=", cfg["condition"]), ("label", "=", 1)])
    keys = ["language", "generator_id", "global_id"]
    assert set(ledger.split.unique()) == {"test"}
    assert set(ledger.target_fpr.unique()) == {0.01}
    assert len(ledger) == 250000 and (ledger.groupby(keys).scorer_id.nunique() == 10).all()
    features = cfg["lexical_features"] + ["generated_source_length_ratio"]
    assert ledger.groupby(keys)[features].nunique().max().max() == 1
    texts = ledger.groupby(keys).agg(misses=("prediction", lambda values: int((values == 0).sum())),
                                    **{feature: (feature, "first") for feature in features}).reset_index()
    texts["all_ten_miss"] = (texts.misses == 10).astype(int)
    texts = texts.merge(generation_meta[keys+["generated_token_count", "source_token_count"]],
                        on=keys, validate="one_to_one")
    texts = texts.merge(selected[["global_id", "host", "time_group"]], on="global_id", validate="many_to_one")
    domain_rows = []
    for language in cfg["languages"]:
        counts = selected[selected.language == language].host.value_counts()
        levels = counts.head(cfg["max_domain_levels"]).index.to_list()
        mask = texts.language == language
        texts.loc[mask, "domain_group"] = texts.loc[mask, "host"].where(texts.loc[mask, "host"].isin(levels), "Other")
        domain_rows.extend(dict(language=language, host=site, selected_source_count=int(counts[site])) for site in levels)
    save(domain_rows, out, "lexical_domain_levels")
    assert texts[features+["generated_token_count", "source_token_count"]].notna().all().all()
    assert (texts.generated_token_count > 0).all() and (texts.source_token_count > 0).all()
    texts["log_generated_tokens"] = np.log(texts.generated_token_count)
    texts["log_source_tokens"] = np.log(texts.source_token_count)
    save(texts, out, "lexical_records")
    stratified_analysis(texts, cfg, out)
    regressions(texts, cfg, out)
    source_robustness(run, cohort, cfg, out)
    manifest = dict(config=cfg, paraphrase_records=len(texts), independent_test_sources=texts.global_id.nunique(),
        all_ten_miss_records=int(texts.all_ten_miss.sum()), cohort_candidates=len(cohort), selected_sources=len(selected),
        cohort_sha256=hashlib.sha256(cohort_path.read_bytes()).hexdigest(),
        ledger_sha256=hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
        numpy_version=np.__version__, pandas_version=pd.__version__,
        analysis="revision_stage_exploratory_fixed_calibration_existing_data_only")
    (out/"lexical_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verify-numerics", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.verify_numerics:
        numerical_verification(config)
    else:
        main(config)
