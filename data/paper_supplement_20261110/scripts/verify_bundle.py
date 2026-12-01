"""Verify portable bundle hashes and numerical contracts; --seal makes a new manifest."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
SKIP={'SHA256SUMS','verification/bundle_inventory.csv'}
def files():
    return sorted(p for p in ROOT.rglob('*') if p.is_file() and not any(x in p.parts for x in ['__pycache__','.pytest_cache']) and p.suffix!='.pyc' and p.relative_to(ROOT).as_posix() not in SKIP)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--seal',action='store_true');args=ap.parse_args()
    if args.seal:
        inv=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in files()]
        pd.DataFrame(inv).to_csv(ROOT/'verification/bundle_inventory.csv',index=False)
        inventory=ROOT/'verification/bundle_inventory.csv'
        lines=[f"{r['sha256']}  {r['path']}" for r in inv]+[f'{digest(inventory)}  verification/bundle_inventory.csv']
        (ROOT/'SHA256SUMS').write_text('\n'.join(lines)+'\n')
    lines=(ROOT/'SHA256SUMS').read_text().splitlines()
    for line in lines:
        sha,rel=line.split('  ',1);p=ROOT/rel
        assert p.is_file(),f'missing: {rel}'
        assert digest(p)==sha,f'checksum mismatch: {rel}'
    manifest=json.loads((ROOT/'reproducibility/analysis_manifest.json').read_text());assert manifest['status']=='complete'
    text_audit=json.loads((ROOT/'verification/text_diagnostic_audit.json').read_text());assert text_audit['paraphrase_text_hashes_checked']==50000 and text_audit['maximum_absolute_feature_error']<1e-12
    for name,info in manifest['tables'].items():
        df=pd.read_csv(ROOT/'tables'/name);assert len(df)==info['rows'] and list(df.columns)==info['columns'],name
    audit=pd.read_csv(ROOT/'tables/00_audit/metric_recalculation.csv');assert len(audit)==1750 and audit.max_absolute_metric_error.max()<1e-10
    ci=pd.read_csv(ROOT/'verification/mode_ci_recalculation.csv');assert len(ci)==1000 and ci.maximum_absolute_error.max()<1e-10
    tr=pd.read_csv(ROOT/'tables/04_transfer/all_transfer_cells.csv');assert len(tr)==7500
    x=tr[(tr.target_fpr==.01)&(tr.regime=='leave_task_out')];assert len(x)==750 and np.isclose(x.delta_tpr_pp.min(),-80.6)
    assert (x.delta_tpr_pp.abs()<1e-9).sum()==715
    miss=pd.read_csv(ROOT/'tables/02_shared_misses/paraphrase_miss_indicators.csv');assert miss.loc[miss.target_fpr==.01,'all_ten_miss'].sum()==13384
    q=pd.read_csv(ROOT/'tables/03_quality/paraphrase_quality_proxies.csv');assert len(q)==50000 and q[q.split=='test'].similarity_ge_095.sum()==876
    review=pd.read_csv(ROOT/'tables/03_quality/manual_review_sample.csv');assert len(review)==375 and review.case_id.nunique()==375
    assert review.meaning_preserved_0_1_2.isna().all()
    print(json.dumps({'status':'passed','files_hash_verified':len(lines),'tables_verified':len(manifest['tables']),'metrics_verified':len(audit),'original_mode_CIs_verified':len(ci),'manual_review_cases_unrated':len(review)},indent=2))
if __name__=='__main__':main()
