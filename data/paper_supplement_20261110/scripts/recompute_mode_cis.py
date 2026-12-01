"""Recompute original paired mode CIs from portable inputs and archived code."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'reproducibility/original_20261023/src'))
from fdg_study.paper_analysis import paired_bootstrap
from fdg_study.artifacts import canonical_hash


def worker(job):
    row,a,b,reps,seed=job
    hashed=int(canonical_hash({'seed':seed,'comparison_id':row['comparison_id']})[:16],16)
    result,_=paired_bootstrap(a,b,reps,hashed)
    errors={key:abs(float(row[key])-value) for key,value in result.items() if key in row and isinstance(value,(float,int))}
    return dict(comparison_id=row['comparison_id'],maximum_absolute_error=max(errors.values()),**result)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--limit',type=int)
    args=ap.parse_args();design=json.loads((ROOT/'inputs/design.json').read_text())
    config={(r['generator_id'],r['condition']):i for i,r in enumerate(design['configurations'])}
    metric=pd.read_csv(ROOT/'inputs/original_metrics.csv').set_index(['language','generator_id','condition','scorer_id','scoring_mode'])
    pairs=pd.concat([pd.read_csv(ROOT/'inputs'/f'{mode}_minus_full_plain.csv') for mode in ['suffix_plain','context_aligned']],ignore_index=True)
    if args.limit:pairs=pairs.head(args.limit)
    settings=json.loads((ROOT/'inputs/analysis_manifest.json').read_text())['settings']
    jobs=[]
    for lang,group in pairs.groupby('language'):
        with np.load(ROOT/'inputs'/f'scores_{lang}.npz') as z: raw=z['raw_scores']
        for row in group.to_dict('records'):
            matrices=[]
            for prefix in ['a','b']:
                g=row[prefix+'_generator_id'];c=row[prefix+'_condition'];s=row[prefix+'_scorer_id'];m=row[prefix+'_scoring_mode']
                fitted=metric.loc[(lang,g,c,s,m)];h,a=fitted.orientation*raw[design['scorers'].index(s),config[g,c],design['modes'].index(m),1]
                matrices.append(np.column_stack([h,a,h>=fitted.threshold_at_1pct_fpr,a>=fitted.threshold_at_1pct_fpr,h>=fitted.threshold_at_5pct_fpr,a>=fitted.threshold_at_5pct_fpr]))
            jobs.append((row,*matrices,settings['bootstrap_replicates'],settings['seed']))
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        results=list(pool.map(worker,jobs))
    out=ROOT/'verification';out.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(out/'mode_ci_recalculation.csv',index=False)
    maximum=max(x['maximum_absolute_error'] for x in results)
    assert maximum<1e-10,maximum
    print(json.dumps({'comparisons_verified':len(results),'replicates':settings['bootstrap_replicates'],'maximum_absolute_error':maximum},indent=2))

if __name__=='__main__':main()
