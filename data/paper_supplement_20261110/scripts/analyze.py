"""Portable supplementary analyses from frozen scores and texts; CPU only."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, re, sys, time, unicodedata
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from analysis_utils import (auc, threshold, rule, quantiles, stable_seed, cluster_bootstrap_mean,
                            pair_moments, fit_logistic, fit_source_fe, standardized)

ROOT=Path(__file__).resolve().parents[1]
INPUTS=ROOT/'inputs'
TARGETS=[.01,.05]
TABLES={}


def save(frame,name):
    frame=pd.DataFrame(frame);p=ROOT/'tables'/name;p.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(p,index=False,encoding='utf-8-sig')
    TABLES[name]={'rows':len(frame),'columns':list(frame.columns)}
    return frame


def load_inputs():
    design=json.loads((INPUTS/'design.json').read_text())
    arrays={}
    for lang in design['languages']:
        with np.load(INPUTS/f'scores_{lang}.npz',allow_pickle=False) as d:
            arrays[lang]={key:d[key] for key in ['raw_scores','token_counts','source_ll','calibration_ids','test_ids']}
    return design,arrays,pd.read_csv(INPUTS/'original_metrics.csv'),pd.read_parquet(INPUTS/'sources.parquet'),pd.read_parquet(INPUTS/'paraphrases.parquet')


def audit_calibration(design,arrays,original):
    records=[];rules={};max_error=0.
    original=original.set_index(['language','generator_id','condition','scorer_id','scoring_mode'])
    for lang,d in arrays.items():
        scores=d['raw_scores'];ori=np.zeros((10,15,3),np.int8);ths=np.full((10,15,3,2),np.nan)
        for si,scorer in enumerate(design['scorers']):
            for ci,config in enumerate(design['configurations']):
                for mi,mode in enumerate(design['modes']):
                    h,a=scores[si,ci,mi,0]
                    if not np.isfinite(h).any(): continue
                    assert np.isfinite(scores[si,ci,mi]).all()
                    direction,t,cal_auc=rule(h,a);ori[si,ci,mi]=direction;ths[si,ci,mi]=t
                    ht,at=direction*scores[si,ci,mi,1]
                    key=(lang,config['generator_id'],config['condition'],scorer,mode)
                    stored=original.loc[key]
                    observed=dict(orientation=direction,calibration_raw_auroc=cal_auc,test_calibrated_auroc=auc(ht,at),
                                  ai_tpr_at_1pct_fpr=float((at>=t[0]).mean()),ai_tpr_at_5pct_fpr=float((at>=t[1]).mean()),
                                  realized_human_fpr_at_1pct=float((ht>=t[0]).mean()),realized_human_fpr_at_5pct=float((ht>=t[1]).mean()))
                    errors=[abs(float(stored[k])-v) for k,v in observed.items()];err=max(errors);max_error=max(max_error,err)
                    assert err<1e-10,(key,err)
                    assert np.allclose(stored[['threshold_at_1pct_fpr','threshold_at_5pct_fpr']].to_numpy(float),t,rtol=1e-12,atol=1e-12)
                    records.append(dict(language=lang,**config,scorer_id=scorer,scoring_mode=mode,n_calibration_sources=1000,n_test_sources=1000,max_absolute_metric_error=err))
        rules[lang]=(ori,ths)
    save(records,'00_audit/metric_recalculation.csv')
    return rules,{'metric_groups_recomputed':len(records),'maximum_absolute_metric_error':max_error}


def continuation(design,arrays,metrics,rules):
    cont=metrics[metrics.condition!='instruct_paraphrase'].copy()
    save(cont,'01_continuation/all_modes_metrics.csv')
    summaries=[]
    endpoints=['test_calibrated_auroc','ai_tpr_at_1pct_fpr','ai_tpr_at_5pct_fpr','realized_human_fpr_at_1pct','realized_human_fpr_at_5pct']
    for key,g in cont.groupby(['language','condition','scoring_mode']):
        for metric in endpoints:
            summaries.append(dict(zip(['language','condition','scoring_mode'],key))|dict(metric=metric,**quantiles(g[metric])))
    save(summaries,'01_continuation/mode_performance_distribution.csv')
    pairs=[]
    for mode in ['suffix_plain','context_aligned']:
        d=pd.read_csv(INPUTS/f'{mode}_minus_full_plain.csv')
        assert len(d)==500
        for row in d.itertuples():
            a=cont[(cont.language==row.language)&(cont.generator_id==row.a_generator_id)&(cont.condition==row.a_condition)&(cont.scorer_id==row.a_scorer_id)]
            a=a.set_index('scoring_mode')
            assert abs(a.loc[mode,'test_calibrated_auroc']-a.loc['full_plain','test_calibrated_auroc']-row.delta_auroc)<1e-12
            for suffix in ['1pct','5pct']:
                assert abs(a.loc[mode,f'ai_tpr_at_{suffix}_fpr']-a.loc['full_plain',f'ai_tpr_at_{suffix}_fpr']-getattr(row,f'delta_ai_tpr_{suffix}'))<1e-12
        d['ci_provenance']='reused original 5000 source-paired draws; point estimates independently recomputed'
        pairs.append(d)
    pairs=pd.concat(pairs,ignore_index=True);save(pairs,'01_continuation/paired_mode_comparisons.csv')
    rows=[]
    for keys,g in pairs.groupby(['language','a_condition','b_scoring_mode']):
        for metric in ['auroc','ai_tpr_1pct','ai_tpr_5pct','human_fpr_1pct','human_fpr_5pct']:
            col=f'delta_{metric}';values=g[col].to_numpy();scale=1 if metric=='auroc' else 100
            rows.append(dict(language=keys[0],condition=keys[1],alternative_mode=keys[2],reference_mode='full_plain',metric=metric,
                             units='AUROC' if metric=='auroc' else 'percentage points',**quantiles(values*scale),
                             positive=int((values>1e-12).sum()),negative=int((values< -1e-12).sum()),unchanged=int((abs(values)<=1e-12).sum()),
                             marginal_ci_positive=int((g[col+'_ci_low']>0).sum()),marginal_ci_negative=int((g[col+'_ci_high']<0).sum())))
    save(rows,'01_continuation/paired_change_distribution.csv')
    pivot=cont.pivot(index=['language','generator_id','condition','scorer_id'],columns='scoring_mode',values='test_calibrated_auroc')
    pivot['context_minus_suffix']=pivot.context_aligned-pivot.suffix_plain
    save(pivot.reset_index(),'01_continuation/context_vs_suffix_auroc.csv')
    interactions=[]
    for lang in design['languages']:
        for condition in design['configurations'][:2]:
            cond=condition['condition']
            for tuning in ['base','it']:
                for name,gl,gh,sl,sh in [('endpoint','05b','14b','05b','14b'),('OD1','05b','14b','15b','7b'),('OD2','15b','7b','05b','14b')]:
                    for mode in design['modes']:
                        sub=cont[(cont.language==lang)&(cont.condition==cond)&(cont.scoring_mode==mode)]
                        def value(g,s):
                            gt='base' if cond=='base_raw_continuation' else 'it'
                            row=sub[(sub.generator_id==f'qwen25_{g}_{gt}')&(sub.scorer_id==f'qwen25_{s}_{tuning}')]
                            assert len(row)==1
                            return float(row.iloc[0].test_calibrated_auroc)
                        interactions.append(dict(language=lang,condition=cond,scorer_tuning=tuning,contrast=name,scoring_mode=mode,
                                                 interaction=value(gh,sh)-value(gl,sh)-value(gh,sl)+value(gl,sl)))
    inter=pd.DataFrame(interactions)
    reference=inter[inter.scoring_mode=='full_plain'].drop(columns='scoring_mode').rename(columns={'interaction':'full_plain_interaction'})
    inter=inter.merge(reference,on=['language','condition','scorer_tuning','contrast'],validate='many_to_one')
    inter['sign_changed_vs_full_plain']=inter.interaction*inter.full_plain_interaction<0
    save(inter,'01_continuation/interaction_mode_sensitivity.csv')
    lengths=[]
    for lang,d in arrays.items():
        for ci,c in enumerate(design['configurations']):
            if c['condition']=='instruct_paraphrase':continue
            for si,scorer in enumerate(design['scorers']):
                for mi,mode in enumerate(design['modes']):
                    for label in [0,1]:
                        x=d['token_counts'][si,ci,mi,1,label]
                        lengths.append(dict(language=lang,**c,scorer_id=scorer,scoring_mode=mode,label=label,**quantiles(x),at_849_contributions=int((x==849).sum())))
    save(lengths,'01_continuation/scored_token_count_distribution.csv')


def calibration_transfer(design,arrays,rules,replicates,seed):
    rows=[];rule_rows=[];macro=[]
    regimes=['configuration_specific','mixed_all','fixed_base_05b','leave_generator_out','leave_task_out']
    for lang,d in arrays.items():
        macro_values={}
        for si,scorer in enumerate(design['scorers']):
            raw=d['raw_scores'][si,:,0];human=raw[0,0,0]
            assert np.max(abs(raw[:,0,0]-human))<1e-10
            cal_auc=np.array([auc(human,x[0,1]) for x in raw])
            baseline_o,baseline_t=rules[lang]
            for ci,c in enumerate(design['configurations']):
                baseline=baseline_o[si,ci,0]*raw[ci,1]
                for regime in regimes:
                    if regime=='configuration_specific':used=[ci];held=False
                    elif regime=='mixed_all':used=list(range(15));held=False
                    elif regime=='fixed_base_05b':used=[0];held=ci!=0
                    elif regime=='leave_generator_out':used=[i for i,x in enumerate(design['configurations']) if x['generator_id']!=c['generator_id']];held=True
                    else:used=[i for i,x in enumerate(design['configurations']) if x['condition']!=c['condition']];held=True
                    mean_auc=float(cal_auc[used].mean());direction=-1 if mean_auc<.5 else 1
                    rid=f'{lang}:{scorer}:{regime}:'+','.join(map(str,used))
                    rule_rows.append(dict(rule_id=rid,language=lang,scorer_id=scorer,regime=regime,calibration_configuration_indices=','.join(map(str,used)),
                                          unique_calibration_sources=1000,calibration_human_rows=1000,calibration_ai_rows=1000*len(used),
                                          raw_calibration_auroc=mean_auc,orientation=direction))
                    for fi,target in enumerate(TARGETS):
                        t=threshold(direction*human,target);pred=direction*raw[ci,1]>=t
                        base_pred=baseline>=baseline_t[si,ci,0,fi]
                        delta=pred.astype(float)-base_pred
                        rows.append(dict(language=lang,**c,scorer_id=scorer,regime=regime,target_fpr=target,rule_id=rid,
                                         held_out_configuration=held,orientation=direction,baseline_orientation=int(baseline_o[si,ci,0]),
                                         orientation_changed=direction!=baseline_o[si,ci,0],threshold=t,raw_calibration_auroc=mean_auc,
                                         calibration_ai_rows=1000*len(used),unique_calibration_sources=1000,n_test_sources=1000,
                                         test_auroc=auc(direction*raw[ci,1,0],direction*raw[ci,1,1]),
                                         test_tpr=float(pred[1].mean()),test_fpr=float(pred[0].mean()),
                                         baseline_test_tpr=float(base_pred[1].mean()),baseline_test_fpr=float(base_pred[0].mean()),
                                         delta_tpr_pp=float(delta[1].mean()*100),delta_fpr_pp=float(delta[0].mean()*100),
                                         ai_newly_flagged=int(((pred[1]==1)&(base_pred[1]==0)).sum()),ai_newly_missed=int(((pred[1]==0)&(base_pred[1]==1)).sum())))
                        if regime!='configuration_specific':
                            macro_values.setdefault((regime,target),[]).append(np.stack([delta[1],delta[0]],axis=1))
        for (regime,target),vals in macro_values.items():
            # Average the 150 configuration effects for each source before resampling.
            v=np.mean(vals,axis=0)*100
            draws=cluster_bootstrap_mean(v,replicates,stable_seed(seed,f'transfer:{lang}:{regime}:{target}'))
            for j,metric in enumerate(['delta_tpr_pp','delta_fpr_pp']):
                lo,hi=np.quantile(draws[:,j],[.025,.975])
                macro.append(dict(language=lang,regime=regime,target_fpr=target,metric=metric,mean=v[:,j].mean(),ci_low=lo,ci_high=hi,
                                  sources=1000,configurations=150,interval='source-cluster percentile; calibration rules fixed; not joint recalibration'))
    table=save(rows,'04_transfer/all_transfer_cells.csv')
    rules_table=save(pd.DataFrame(rule_rows).drop_duplicates('rule_id'),'04_transfer/learned_rules.csv')
    save(macro,'04_transfer/macro_changes_fixed_rule_intervals.csv')
    summaries=[]
    for scope,keys in [('overall',['regime','target_fpr']),('language',['language','regime','target_fpr']),('task',['condition','regime','target_fpr'])]:
        for group,g in table[table.regime!='configuration_specific'].groupby(keys):
            group=group if isinstance(group,tuple) else (group,)
            x=g.delta_tpr_pp.to_numpy()
            summaries.append(dict(scope=scope,**dict(zip(keys,group)),**quantiles(x),negative=int((x< -1e-9).sum()),zero=int((abs(x)<=1e-9).sum()),
                                  positive=int((x>1e-9).sum()),loss_at_least_5pp=int((x<=-5).sum()),loss_at_least_10pp=int((x<=-10).sum()),
                                  loss_at_least_20pp=int((x<=-20).sum()),orientation_changed_cells=int(g.orientation_changed.sum()),
                                  mean_test_fpr=float(g.test_fpr.mean()),max_test_fpr=float(g.test_fpr.max()),held_out_cells=int(g.held_out_configuration.sum())))
    save(summaries,'04_transfer/transfer_effect_distribution.csv')
    held=table[table.held_out_configuration & (table.regime!='configuration_specific')]
    save([dict(regime=k[0],target_fpr=k[1],**quantiles(g.delta_tpr_pp),negative=int((g.delta_tpr_pp< -1e-9).sum()),zero=int((abs(g.delta_tpr_pp)<=1e-9).sum()),positive=int((g.delta_tpr_pp>1e-9).sum())) for k,g in held.groupby(['regime','target_fpr'])],
         '04_transfer/held_out_only_distribution.csv')
    save(table[table.orientation_changed],'04_transfer/orientation_changed_cells.csv')
    return table


def source_features(design,arrays,sources):
    result=sources[['global_id','language','split','source_url','source_timestamp','source_quality_score','original_token_count','token_count','was_truncated','content_sha256']].copy()
    result['source_host']=result.source_url.map(lambda x:(urlparse(str(x)).hostname or 'unknown').lower().removeprefix('www.'))
    result['source_chars']=sources.content.str.len().to_numpy()
    result['crawl_year']=pd.to_datetime(result.source_timestamp,errors='coerce',utc=True).dt.year
    result['crawl_since_2022']=result.crawl_year.ge(2022).astype(int)
    nll_rows=[]
    for lang,d in arrays.items():
        nll=-d['source_ll'];mean=nll[:,0].mean(axis=1,keepdims=True);sd=nll[:,0].std(axis=1,keepdims=True)
        z=(nll-mean[:,None,:])/sd[:,None,:]
        avg=z.mean(axis=0);cuts=np.quantile(avg[0],[.25,.5,.75])
        for sp,split in enumerate(design['splits']):
            for i,gid in enumerate(d[f'{split}_ids']):
                nll_rows.append(dict(global_id=gid,source_nll_proxy=float(avg[sp,i]),source_difficulty_quartile=int(np.searchsorted(cuts,avg[sp,i],side='right')+1)))
    result=result.merge(pd.DataFrame(nll_rows),on='global_id',validate='one_to_one')
    save(result.drop(columns='source_url'),'02_shared_misses/source_covariates.csv')
    summaries=[]
    for (lang,split),g in result.groupby(['language','split']):
        for col in ['source_nll_proxy','source_quality_score','source_chars','token_count','original_token_count','crawl_year']:
            summaries.append(dict(language=lang,split=split,feature=col,**quantiles(g[col]),missing=int(g[col].isna().sum()),distinct=int(g[col].nunique())))
    save(summaries,'02_shared_misses/source_covariate_distributions.csv')
    return result


def shared_misses(design,arrays,rules,features,replicates,seed):
    main=[];pair_rows=[];item_rows=[];strata=[];conditional=[];pair_strata=[];boot_audit=[]
    pc=[i for i,c in enumerate(design['configurations']) if c['condition']=='instruct_paraphrase']
    scorers=design['scorers'];a,b=np.triu_indices(10,1)
    measures=['all_ten_miss_rate','at_least_five_miss_rate','mean_pairwise_excess','mean_pairwise_phi','all_ten_independence_baseline']
    for lang,d in arrays.items():
        ori,ths=rules[lang]
        f=features.set_index('global_id').loc[d['test_ids']]
        quart=f.source_difficulty_quartile.to_numpy()
        for fi,target in enumerate(TARGETS):
            errors=np.stack([(ori[:,ci,0,None]*d['raw_scores'][:,ci,0,1,1]<ths[:,ci,0,fi,None]).T for ci in pc],axis=1)
            point,marg,joint,expected,excess,phi=pair_moments(errors)
            rng=np.random.default_rng(stable_seed(seed,f'shared:{lang}:{target}'));draws=[];undefined=0
            for start in range(0,replicates,100):
                w=rng.multinomial(1000,np.full(1000,.001),size=min(100,replicates-start))
                summary,*rest=pair_moments(errors,w);draws.append(summary);undefined+=int(np.isnan(rest[-1]).sum())
            draws=np.concatenate(draws)
            for j,metric in enumerate(measures):
                lo,hi=np.nanquantile(draws[:,j],[.025,.975])
                main.append(dict(language=lang,target_fpr=target,metric=metric,estimate=point[0,j],ci_low=lo,ci_high=hi,
                                 source_clusters=1000,paraphrases=5000,scorers=10,replicates=replicates,calibration='fixed original configuration-specific rules'))
            boot_audit.append(dict(language=lang,target_fpr=target,replicates=replicates,undefined_pair_draws=undefined,total_pair_draws=replicates*225,defined_point_pairs=int(np.isfinite(phi).sum())))
            for gi,ci in enumerate(pc):
                gen=design['configurations'][ci]['generator_id']
                for pi,(sa,sb) in enumerate(zip(a,b)):
                    pair_rows.append(dict(language=lang,generator_id=gen,target_fpr=target,scorer_a=scorers[sa],scorer_b=scorers[sb],n_sources=1000,
                                          miss_rate_a=marg[0,gi,sa],miss_rate_b=marg[0,gi,sb],joint_miss_rate=joint[0,gi,pi],
                                          independence_joint_rate=expected[0,gi,pi],excess_joint_error=excess[0,gi,pi],phi=phi[0,gi,pi]))
                for i,gid in enumerate(d['test_ids']):
                    item_rows.append(dict(global_id=gid,language=lang,generator_id=gen,target_fpr=target,n_scorer_misses=int(errors[i,gi].sum()),all_ten_miss=bool(errors[i,gi].all()),
                                          **{f'miss_{s}':bool(errors[i,gi,j]) for j,s in enumerate(scorers)}))
            weighted_excess=0.;conditional_independent=0.;weighted_phi=0.;phi_weights=0.
            for q in sorted(np.unique(quart)):
                mask=quart==q;n=int(mask.sum());v,ma,jo,ex,ee,ph=pair_moments(errors[mask]);w=n/1000
                weighted_excess+=w*ee.mean();conditional_independent+=w*v[0,4]
                weighted_phi+=w*np.nansum(ph);phi_weights+=w*np.isfinite(ph).sum()
                strata.append(dict(language=lang,target_fpr=target,source_difficulty_quartile=int(q),n_sources=n,paraphrases=n*5,
                                   all_ten_miss_rate=v[0,0],at_least_five_miss_rate=v[0,1],mean_pairwise_excess=v[0,2],mean_pairwise_phi=v[0,3],all_ten_independence_baseline=v[0,4]))
                for gi,ci in enumerate(pc):
                    for pi,(sa,sb) in enumerate(zip(a,b)):
                        pair_strata.append(dict(language=lang,generator_id=design['configurations'][ci]['generator_id'],target_fpr=target,source_difficulty_quartile=int(q),
                                                scorer_a=scorers[sa],scorer_b=scorers[sb],n_sources=n,excess_joint_error=ee[0,gi,pi],phi=ph[0,gi,pi]))
            conditional.append(dict(language=lang,target_fpr=target,unconditional_mean_pairwise_excess=point[0,2],difficulty_stratified_mean_pairwise_excess=weighted_excess,
                                    excess_reduction_fraction=1-weighted_excess/point[0,2] if point[0,2]!=0 else np.nan,
                                    unconditional_mean_phi=point[0,3],difficulty_stratified_mean_phi=weighted_phi/phi_weights,
                                    observed_all_ten_miss_rate=point[0,0],unconditional_all_ten_independence_baseline=point[0,4],
                                    difficulty_stratified_all_ten_independence_baseline=conditional_independent))
            print(f'[SHARED] {lang} target={target}, all-ten={point[0,0]:.4f}, excess={point[0,2]:.4f}',flush=True)
    main=save(main,'02_shared_misses/shared_error_summary.csv')
    save(pair_rows,'02_shared_misses/all_scorer_pairs.csv')
    items=save(item_rows,'02_shared_misses/paraphrase_miss_indicators.csv')
    save(strata,'02_shared_misses/source_difficulty_strata.csv')
    save(pair_strata,'02_shared_misses/scorer_pairs_by_source_difficulty.csv')
    save(conditional,'02_shared_misses/conditional_dependence_diagnostics.csv')
    save(boot_audit,'02_shared_misses/bootstrap_audit.csv')
    primary=items[items.target_fpr==.01]
    assert len(primary)==25000 and int(primary.all_ten_miss.sum())==13384
    save([dict(target_fpr=k,n_paraphrases=len(g),source_clusters=g.global_id.nunique(),all_ten_misses=int(g.all_ten_miss.sum()),all_ten_miss_rate=g.all_ten_miss.mean()) for k,g in items.groupby('target_fpr')],
         '02_shared_misses/pooled_shared_error_counts.csv')
    return items


def source_adjustment(para,items,features):
    # Use the fitted source-host categories when frequencies tie at fifth place.
    host_groups = json.loads((INPUTS / "adjustment_hosts.json").read_text())
    data=para[para.split=='test'].merge(items[items.target_fpr==.01][['global_id','generator_id','all_ten_miss','n_scorer_misses']],on=['global_id','generator_id'],validate='one_to_one')
    data=data.merge(features[['global_id','source_host','source_nll_proxy','source_quality_score','source_chars','crawl_since_2022','was_truncated']],on='global_id',validate='many_to_one')
    estimates=[];diagnostics=[];fe_rows=[]
    for lang,g in data.groupby('language'):
        g=g.reset_index(drop=True);y=g.all_ten_miss.to_numpy(float);clusters=g.global_id.to_numpy()
        top = host_groups[lang]
        counts = g.drop_duplicates('global_id').source_host.value_counts()
        if len(set(top)) != 5 or counts.loc[top].min() < counts.nlargest(5).iloc[-1]:
            raise ValueError(f'Invalid recorded top-five host set for {lang}')
        controls=pd.DataFrame({'intercept':np.ones(len(g)),'sequence_similarity_per_0_1':g.source_generated_sequence_ratio.to_numpy()*10,
                               'char_length_ratio':g.generated_source_length_ratio.to_numpy(), 'log_native_output_length':np.log(g.generated_token_count.to_numpy()),
                               'source_nll_proxy_sd':standardized(g.source_nll_proxy), 'log_source_chars':np.log(g.source_chars),
                               'source_quality_score_sd':standardized(g.source_quality_score.fillna(g.source_quality_score.median())),
                               'crawl_since_2022':g.crawl_since_2022.to_numpy(), 'source_was_truncated':g.was_truncated.astype(float).to_numpy()})
        gen=pd.get_dummies(g.generator_id,prefix='generator',drop_first=True,dtype=float)
        host=pd.get_dummies(g.source_host.where(g.source_host.isin(top),'OTHER'),prefix='host',drop_first=True,dtype=float)
        controls=pd.concat([controls,gen,host],axis=1)
        # Center continuous covariates without changing their requested units.
        for col in ['sequence_similarity_per_0_1','char_length_ratio','log_native_output_length','log_source_chars']:
            controls[col]-=controls[col].mean()
        models={
            'generator_only':['intercept','sequence_similarity_per_0_1',*gen.columns],
            'manuscript_style_controls':['intercept','sequence_similarity_per_0_1','char_length_ratio','log_native_output_length',*gen.columns,*host.columns],
            'plus_observed_source_difficulty':list(controls.columns),
        }
        for name,columns in models.items():
            dropped=[c for c in columns if c!='intercept' and np.ptp(controls[c])<1e-12]
            columns=[c for c in columns if c not in dropped]
            X=controls[columns].to_numpy(float)
            beta,se,diag=fit_logistic(X,y,clusters)
            j=columns.index('sequence_similarity_per_0_1')
            estimates.append(dict(language=lang,model=name,term='sequence_similarity_per_0_1',coefficient=beta[j],cluster_standard_error=se[j],
                                  odds_ratio=np.exp(beta[j]),ci_low=np.exp(beta[j]-norm.ppf(.975)*se[j]),ci_high=np.exp(beta[j]+norm.ppf(.975)*se[j]),
                                  sources=1000,paraphrases=5000,n_covariates=len(columns),dropped_constant_terms=';'.join(dropped)))
            for c,b,s in zip(columns,beta,se):
                diagnostics.append(dict(language=lang,model=name,term=c,coefficient=b,cluster_standard_error=s,**diag))
        fe_columns=['sequence_similarity_per_0_1','char_length_ratio','log_native_output_length',*gen.columns]
        beta,se,keep=fit_source_fe(controls[fe_columns].to_numpy(float),y,clusters)
        terms=np.asarray(fe_columns)[keep];j=list(terms).index('sequence_similarity_per_0_1')
        fe_rows.append(dict(language=lang,model='source_fixed_effects_linear_probability',change_per_0_1_similarity_pp=100*beta[j],
                            cluster_standard_error_pp=100*se[j],ci_low_pp=100*(beta[j]-norm.ppf(.975)*se[j]),ci_high_pp=100*(beta[j]+norm.ppf(.975)*se[j]),
                            sources=1000,paraphrases=5000,absorbed_source_effects=1000,dropped_source_constant_terms=';'.join(np.asarray(fe_columns)[~keep])))
    save(estimates,'02_shared_misses/lexical_association_adjustment.csv')
    save(diagnostics,'02_shared_misses/logistic_model_coefficients.csv')
    save(fe_rows,'02_shared_misses/within_source_lexical_association.csv')
    return data


END_RE=re.compile(r'[.!?。！？…][\s\"\'”’」』）》】〕\)]*$')
NUM_RE=re.compile(r'\d+(?:[.,:/-]\d+)*')
SPACE=re.compile(r'\s+')


def compact(text): return SPACE.sub('',unicodedata.normalize('NFKC',str(text)))


def text_proxies(text):
    text=str(text);normal=compact(text)
    latin=len(re.findall(r'[A-Za-z]',normal));han=len(re.findall(r'[\u3400-\u4dbf\u4e00-\u9fff]',normal))
    kana=len(re.findall(r'[\u3040-\u30ff\uff66-\uff9d]',normal));hangul=len(re.findall(r'[\uac00-\ud7af\u1100-\u11ff]',normal))
    letters=max(1,latin+han+kana+hangul)
    grams={normal[i:i+4] for i in range(max(0,len(normal)-3))}
    return dict(normal=normal,latin_fraction=latin/letters,han_fraction=han/letters,kana_fraction=kana/letters,hangul_fraction=hangul/letters,
                has_terminal_boundary=bool(END_RE.search(text.rstrip())),unique_char4_fraction=len(grams)/max(1,len(normal)-3),
                numbers=set(NUM_RE.findall(unicodedata.normalize('NFKC',text))),chars=len(text))


def quality_audit(para,sources,items,replicates,seed):
    source_text=sources.set_index('global_id').content.to_dict()
    source_proxy={gid:text_proxies(text) for gid,text in source_text.items()}
    records=[]
    for i,row in enumerate(para.itertuples(index=False)):
        src=source_proxy[row.global_id];out=text_proxies(row.generated_text)
        lang=row.language
        if lang=='en': script_shift=src['latin_fraction']>=.5 and out['latin_fraction']<.5
        elif lang in ['zh_cn','zh_tw']: script_shift=(src['han_fraction']>=.5 and out['han_fraction']<.5) or out['kana_fraction']+out['hangul_fraction']>.15
        elif lang=='ko': script_shift=src['hangul_fraction']>=.4 and out['hangul_fraction']<.3 and src['hangul_fraction']-out['hangul_fraction']>=.3
        else: script_shift=(src['han_fraction']+src['kana_fraction']>=.5 and out['han_fraction']+out['kana_fraction']<.5) or (src['kana_fraction']>=.05 and out['kana_fraction']<.01 and out['han_fraction']>.5)
        sn,gn=src['numbers'],out['numbers']
        records.append(dict(global_id=row.global_id,language=lang,split=row.split,generator_id=row.generator_id,
                            sequence_similarity=row.source_generated_sequence_ratio,char4_jaccard=row.source_generated_char4_jaccard,
                            char_length_ratio=row.generated_source_length_ratio,source_chars=src['chars'],generated_chars=out['chars'],
                            source_native_tokens=row.source_token_count,generated_native_tokens=row.generated_token_count,
                            pre_truncation_generated_tokens=row.pre_truncation_generated_token_count,
                            truncated_to_target=row.pre_truncation_generated_token_count>row.generated_token_count,
                            exact_copy=row.generated_text==source_text[row.global_id],normalized_copy=src['normal']==out['normal'],
                            similarity_ge_090=row.source_generated_sequence_ratio>=.9,similarity_ge_095=row.source_generated_sequence_ratio>=.95,
                            similarity_ge_098=row.source_generated_sequence_ratio>=.98,
                            source_terminal_boundary=src['has_terminal_boundary'],generated_terminal_boundary=out['has_terminal_boundary'],
                            source_has_boundary_generated_lacks=src['has_terminal_boundary'] and not out['has_terminal_boundary'],
                            script_shift_candidate=script_shift,source_number_types=len(sn),generated_number_types=len(gn),
                            number_type_retention=len(sn&gn)/len(sn) if sn else np.nan,added_number_types=len(gn-sn),
                            repetitive_text_candidate=out['unique_char4_fraction']<.2 and out['unique_char4_fraction']<.5*src['unique_char4_fraction'],
                            source_unique_char4_fraction=src['unique_char4_fraction'],generated_unique_char4_fraction=out['unique_char4_fraction'],
                            **{f'source_{key}':src[key] for key in ['latin_fraction','han_fraction','kana_fraction','hangul_fraction']},
                            **{f'generated_{key}':out[key] for key in ['latin_fraction','han_fraction','kana_fraction','hangul_fraction']}))
        if (i+1)%10000==0:print(f'[QUALITY] {i+1}/50000 pairs',flush=True)
    q=save(records,'03_quality/paraphrase_quality_proxies.csv')
    flags=['exact_copy','normalized_copy','similarity_ge_090','similarity_ge_095','similarity_ge_098','truncated_to_target',
           'source_terminal_boundary','generated_terminal_boundary','source_has_boundary_generated_lacks','script_shift_candidate','repetitive_text_candidate']
    summary=[]
    for keys,g in q.groupby(['language','split','generator_id']):
        for flag in flags: summary.append(dict(language=keys[0],split=keys[1],generator_id=keys[2],indicator=flag,count=int(g[flag].sum()),n=len(g),rate=float(g[flag].mean())))
        for col in ['sequence_similarity','char4_jaccard','char_length_ratio','number_type_retention']:
            summary.append(dict(language=keys[0],split=keys[1],generator_id=keys[2],indicator=col,**quantiles(g[col])))
    save(summary,'03_quality/quality_by_language_generator_split.csv')
    cluster_rows=[]
    for (lang,split),g in q.groupby(['language','split']):
        clustered=g.groupby('global_id')[flags].mean()
        draws=cluster_bootstrap_mean(clustered.to_numpy(),replicates,stable_seed(seed,f'quality:{lang}:{split}'))
        for j,flag in enumerate(flags):
            lo,hi=np.quantile(draws[:,j],[.025,.975])
            cluster_rows.append(dict(language=lang,split=split,indicator=flag,count=int(g[flag].sum()),n_paraphrases=len(g),source_clusters=len(clustered),
                                     rate=float(g[flag].mean()),ci_low=lo,ci_high=hi))
    save(cluster_rows,'03_quality/quality_rates_cluster_intervals.csv')
    # Separate representative samples from deliberately selected risk examples.
    test=q[q.split=='test'];samples=[]
    for (lang,gen),g in test.groupby(['language','generator_id']):
        take=g.sample(n=10,random_state=stable_seed(seed,f'review:{lang}:{gen}')%(2**32))
        samples.append(take.assign(selection='stratified_random',selection_probability=10/1000))
    selected=pd.concat(samples)
    flagged=test[test.script_shift_candidate|test.repetitive_text_candidate|test.normalized_copy|test.source_has_boundary_generated_lacks].copy()
    already=set(zip(selected.global_id,selected.generator_id))
    flagged=flagged[[tuple(k) not in already for k in flagged[['global_id','generator_id']].itertuples(index=False,name=None)]]
    flagged=flagged.sort_values(['script_shift_candidate','repetitive_text_candidate','normalized_copy','sequence_similarity'],ascending=False).groupby(['language','generator_id'],sort=False).head(5)
    flagged=flagged.assign(selection='targeted_risk_example',selection_probability=np.nan)
    review=pd.concat([selected,flagged],ignore_index=True)
    texts=para[['global_id','generator_id','generated_text']]
    review=review.merge(texts,on=['global_id','generator_id'],validate='many_to_one')
    review['source_text']=review.global_id.map(source_text)
    for col in ['meaning_preserved_0_1_2','semantic_completeness_0_1_2','factual_consistency_0_1_2','target_language_ok_0_1_2','naturalness_0_1_2','rater_id','rater_notes']:
        review[col]=''
    review['case_id']=[hashlib.sha256(f'{a}:{b}'.encode()).hexdigest()[:16] for a,b in zip(review.global_id,review.generator_id)]
    assert not review.case_id.duplicated().any()
    save(review,'03_quality/manual_review_sample.csv')
    blinded=['case_id','language','source_text','generated_text','meaning_preserved_0_1_2','semantic_completeness_0_1_2','factual_consistency_0_1_2','target_language_ok_0_1_2','naturalness_0_1_2','rater_id','rater_notes']
    save(review[blinded].sample(frac=1,random_state=seed%(2**32)),'03_quality/manual_review_blinded.csv')
    review[['selection','global_id','generator_id','language','source_text','generated_text']].to_json(ROOT/'tables/03_quality/manual_review_sample.jsonl',orient='records',lines=True,force_ascii=False)
    joined=test.merge(items[items.target_fpr==.01][['global_id','generator_id','all_ten_miss']],on=['global_id','generator_id'],validate='one_to_one')
    sensitivity=[]
    for lang,g in joined.groupby('language'):
        keep_sets={'all_test':np.ones(len(g),bool),'exclude_similarity_ge_090':~g.similarity_ge_090,
                   'exclude_similarity_ge_095':~g.similarity_ge_095,'exclude_normalized_copies':~g.normalized_copy,
                   'exclude_script_shift_candidates':~g.script_shift_candidate,
                   'exclude_terminal_boundary_loss':~g.source_has_boundary_generated_lacks}
        for name,mask in keep_sets.items():
            subset=g.loc[mask]
            sensitivity.append(dict(language=lang,filter=name,retained_paraphrases=len(subset),retained_sources=subset.global_id.nunique(),
                                    all_ten_misses=int(subset.all_ten_miss.sum()),all_ten_miss_rate=float(subset.all_ten_miss.mean()) if len(subset) else np.nan,
                                    interpretation='post-hoc descriptive subset; thresholds fixed; not quality-certified'))
    save(sensitivity,'03_quality/shared_misses_after_quality_proxy_filters.csv')
    return q


def make_figures(metrics,transfer,shared,quality):
    import tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'fdg-supplement-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    figdir=ROOT/'figures';figdir.mkdir(exist_ok=True)
    def output(fig,name):
        fig.tight_layout();fig.savefig(figdir/(name+'.png'),dpi=180);fig.savefig(figdir/(name+'.pdf'));plt.close(fig)
    langs=['en','ja','ko','zh_cn','zh_tw'];modes=['full_plain','suffix_plain','context_aligned']
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,cond in zip(axes,['base_raw_continuation','instruct_prompted_continuation']):
        g=metrics[metrics.condition==cond]
        for mi,mode in enumerate(modes):
            means=g[g.scoring_mode==mode].groupby('language').test_calibrated_auroc.mean().reindex(langs)
            ax.plot(range(5),means,marker='o',label=mode)
        ax.set_xticks(range(5),langs);ax.set_ylim(.45,1.01);ax.set_title(cond);ax.set_ylabel('Mean cell AUROC (50 cells/language)');ax.legend(fontsize=8)
    output(fig,'01_continuation_mode_means')
    summary=pd.read_csv(ROOT/'tables/02_shared_misses/shared_error_summary.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for ax,key,title,scale in zip(axes,['all_ten_miss_rate','mean_pairwise_excess','mean_pairwise_phi'],['All-ten miss rate (%)','Pairwise excess (percentage points)','Mean pairwise phi'],[100,100,1]):
        g=summary[(summary.target_fpr==.01)&(summary.metric==key)].set_index('language').loc[langs]
        y=g.estimate.to_numpy()*scale;lo=g.ci_low.to_numpy()*scale;hi=g.ci_high.to_numpy()*scale
        ax.errorbar(range(5),y,yerr=[y-lo,hi-y],fmt='o',capsize=3);ax.set_xticks(range(5),langs);ax.set_title(title);ax.set_xlabel('Collection');ax.axhline(0,color='gray',lw=.6)
    output(fig,'02_shared_miss_frequency_vs_dependence')
    fig,ax=plt.subplots(figsize=(8,4))
    strata=pd.read_csv(ROOT/'tables/02_shared_misses/source_difficulty_strata.csv')
    for lang in langs:
        g=strata[(strata.language==lang)&(strata.target_fpr==.01)]
        ax.plot(g.source_difficulty_quartile,g.all_ten_miss_rate*100,marker='o',label=lang)
    ax.set_xticks([1,2,3,4]);ax.set_xlabel('Source NLL proxy quartile (calibration-defined)');ax.set_ylabel('All-ten miss rate (%)');ax.legend();output(fig,'03_shared_misses_source_difficulty')
    fig,ax=plt.subplots(figsize=(8,4))
    for regime in ['mixed_all','fixed_base_05b','leave_generator_out','leave_task_out']:
        x=np.sort(transfer[(transfer.regime==regime)&(transfer.target_fpr==.01)].delta_tpr_pp)
        ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',label=regime)
    ax.axvline(0,color='black',lw=.6);ax.set_xlabel('TPR change vs configuration-specific calibration (pp)');ax.set_ylabel('Fraction of 750 evaluated cells');ax.legend();output(fig,'04_transfer_complete_ecdf')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for lang in langs:
        g=quality[(quality.language==lang)&(quality.split=='test')]
        x=np.sort(g.sequence_similarity);axes[0].plot(x,np.arange(1,len(x)+1)/len(x),label=lang)
    axes[0].set_xlabel('Character alignment similarity');axes[0].set_ylabel('Fraction of test paraphrases');axes[0].legend()
    for lang in langs:
        g=quality[(quality.language==lang)&(quality.split=='test')].groupby('generator_id').similarity_ge_095.mean()
        axes[1].plot(range(5),g.reindex([f'qwen25_{s}_it' for s in ['05b','15b','3b','7b','14b']]).values*100,marker='o',label=lang)
    axes[1].set_xticks(range(5),['0.5B','1.5B','3B','7B','14B']);axes[1].set_xlabel('Generator');axes[1].set_ylabel('Similarity >= 0.95 (%)')
    output(fig,'05_paraphrase_lexical_retention')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replicates',type=int,default=5000)
    parser.add_argument('--seed',type=int,default=20261110)
    args=parser.parse_args();assert args.replicates>=100
    started=time.monotonic()
    manifest={'status':'running','seed':args.seed,'bootstrap_replicates':args.replicates,'analysis':'post-hoc supplementary analyses',
              'network_calls':0,'generation_or_scoring_inference':False,'python':platform.python_version()}
    state=ROOT/'reproducibility/analysis_manifest.json';state.write_text(json.dumps(manifest,indent=2)+'\n')
    try:
        print('[LOAD] Portable frozen numerical inputs',flush=True)
        design,arrays,metrics,sources,para=load_inputs()
        print('[AUDIT] Independently refitting all 1750 calibration rules and test metrics',flush=True)
        rules,audit=audit_calibration(design,arrays,metrics)
        print('[CONTINUATION] Full matrix, paired effects, interactions, and scored lengths',flush=True)
        continuation(design,arrays,metrics,rules)
        print('[TRANSFER] All five regimes, both operating points',flush=True)
        transfer=calibration_transfer(design,arrays,rules,args.replicates,args.seed)
        print('[SOURCE] Observed source covariates',flush=True)
        features=source_features(design,arrays,sources)
        print('[SHARED] Source-cluster intervals and pairwise dependence',flush=True)
        items=shared_misses(design,arrays,rules,features,args.replicates,args.seed)
        print('[ADJUSTMENT] Logistic controls and source fixed effects',flush=True)
        source_adjustment(para,items,features)
        print('[QUALITY] Lexical, truncation, script, and review sampling audit',flush=True)
        quality=quality_audit(para,sources,items,args.replicates,args.seed)
        print('[FIGURES]',flush=True)
        make_figures(metrics,transfer,items,quality)
        manifest.update(status='complete',wall_seconds=time.monotonic()-started,audit=audit,tables=TABLES)
    except BaseException as exc:
        manifest.update(status='failed',error=repr(exc),wall_seconds=time.monotonic()-started,tables=TABLES)
        raise
    finally:
        state.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(f'[DONE] {len(TABLES)} CSV tables; {manifest["wall_seconds"]:.1f}s',flush=True)

if __name__=='__main__': main()
