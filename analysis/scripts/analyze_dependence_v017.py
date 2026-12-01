"""Estimate fixed-rule error dependence uncertainty from saved predictions."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def main(config_path):
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    out = ROOT/cfg['output_dir']
    out.mkdir(parents=True,exist_ok=True)
    ledger = pd.read_parquet(ROOT/cfg['ledger'],columns=['language','generator_id','scorer_id','global_id','prediction'],
        filters=[('condition','=',cfg['condition']),('scoring_mode','=',cfg['scoring_mode']),('label','=',1)])
    baseline = pd.read_csv(ROOT/cfg['baseline_estimates'])
    baseline = baseline[baseline.condition==cfg['condition']]
    pairs = np.array(list(combinations(range(cfg['scorers']),2)))
    g,s,n=cfg['generators'],cfg['scorers'],cfg['sources_per_collection']
    rows=[]; retained_draws={}
    for li,language in enumerate(cfg['languages']):
        frame=ledger[ledger.language==language]
        matrix=frame.pivot(index='global_id',columns=['generator_id','scorer_id'],values='prediction').sort_index(axis=1)
        assert matrix.shape==(n,g*s) and not matrix.isna().any().any()
        names=list(matrix.columns)
        assert len({a for a,b in names})==g and len({b for a,b in names})==s
        assert all([b for a,b in names[i*s:(i+1)*s]]==[b for a,b in names[:s]] for i in range(g))
        errors=matrix.eq(0).to_numpy(dtype=float).reshape(n,g,s)
        features=np.concatenate([errors.reshape(n,-1),(errors[:,:,pairs[:,0]]*errors[:,:,pairs[:,1]]).reshape(n,-1)],axis=1)

        def summaries(moments):
            means=np.clip(moments[...,:g*s].reshape(-1,g,s),0,1)
            joint=moments[...,g*s:].reshape(-1,g,len(pairs))
            pa,pb=means[:,:,pairs[:,0]],means[:,:,pairs[:,1]]
            excess=joint-pa*pb
            denom=np.sqrt(pa*(1-pa)*pb*(1-pb))
            phi=np.divide(excess,denom,out=np.full_like(excess,np.nan),where=denom>0)
            return np.column_stack([excess.mean(axis=(1,2)),np.nanmean(phi,axis=(1,2))]),int(np.isnan(phi).sum())

        point,_=summaries(features.mean(axis=0))
        reference=baseline[baseline.language==language]
        np.testing.assert_allclose(point[0],[reference.excess_joint.mean(),reference.phi.mean()],rtol=1e-12,atol=1e-14)
        rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],li]))
        draws=[];undefined=0
        for start in range(0,cfg['replicates'],cfg['batch_size']):
            batch=min(cfg['batch_size'],cfg['replicates']-start)
            weights=rng.multinomial(n,np.full(n,1/n),size=batch)/n
            estimates,missing=summaries(weights@features)
            draws.append(estimates);undefined+=missing
        draws=np.concatenate(draws);assert np.isfinite(draws).all()
        retained_draws[language]=draws
        intervals=np.quantile(draws,[.025,.975],axis=0)
        rows.append(dict(language=language,sources=n,generated_records=n*g,scorers=s,pairs_per_generator=len(pairs),
            mean_excess_joint=point[0,0],excess_low=intervals[0,0],excess_high=intervals[1,0],
            mean_phi=point[0,1],phi_low=intervals[0,1],phi_high=intervals[1,1],
            undefined_phi_pair_draws=undefined,bootstrap_draws=cfg['replicates']))
        print(language,rows[-1],flush=True)
    table=out/'fixed_rule_dependence_intervals.csv';pd.DataFrame(rows).to_csv(table,index=False)
    draws_path=out/'fixed_rule_dependence_draws.npz'
    np.savez_compressed(draws_path,**retained_draws)
    manifest=dict(status='complete',config=cfg,config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        baseline_point_estimates_reproduced=True,
        estimand='Equal mean over five generator-specific sets of 45 scorer pairs; phi omits zero-variance pairs.',
        resampling='Independently within each collection, resample 1000 source clusters with replacement; retain all five outputs and all ten scorer predictions for a selected source.',
        conditioning='Original configuration-specific orientation and threshold fixed; retained outputs fixed; exploratory marginal percentile intervals, not simultaneous coverage.',
        output_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
        draws_sha256=hashlib.sha256(draws_path.read_bytes()).hexdigest(),model_inference_rerun=False)
    (out/'dependence_interval_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True)
    main(parser.parse_args().config)
