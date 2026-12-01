"""Read original artifacts once; create portable numerical inputs (no inference)."""
from __future__ import annotations
import argparse, hashlib, json, shutil, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

LANGUAGES = ['en','ja','ko','zh_cn','zh_tw']
SIZES = ['05b','15b','3b','7b','14b']
SCORERS = [f'qwen25_{s}_{t}' for s in SIZES for t in ['base','it']]
CONDITIONS = ['base_raw_continuation','instruct_prompted_continuation','instruct_paraphrase']
CONFIGS = [(f'qwen25_{s}_{"base" if c == CONDITIONS[0] else "it"}',c) for s in SIZES for c in CONDITIONS]
MODES = ['full_plain','suffix_plain','context_aligned']
SPLITS = ['calibration','test']


def sha256(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[2])
    args=ap.parse_args(); project=args.project.resolve(); out=Path(__file__).resolve().parents[1]
    root=project/'outputs/study_qwen25_completed'; inputs=out/'inputs'; inputs.mkdir(exist_ok=True)
    provenance=[]
    def track(p):
        provenance.append({'path':str(p.relative_to(project)), 'bytes':p.stat().st_size,'sha256':sha256(p)})
    paper=project/'IEEE_Access.docx';track(paper)
    source_path=root/'cohorts/local/selected_sources.parquet';track(source_path)
    sources=pd.read_parquet(source_path)
    assert len(sources)==10000 and not sources.global_id.duplicated().any()
    assert sources.groupby(['language','split']).size().eq(1000).all()
    assert not set(sources.loc[sources.split=='calibration','content_sha256']) & set(sources.loc[sources.split=='test','content_sha256'])
    sources=sources.sort_values(['language','split','global_id']).reset_index(drop=True)
    sources.to_parquet(inputs/'sources.parquet',index=False,compression='zstd')
    source_ids={(l,s):sources.loc[(sources.language==l)&(sources.split==s),'global_id'].astype(str).tolist() for l in LANGUAGES for s in SPLITS}
    metrics_path=root/'evaluation/metrics.parquet'; track(metrics_path)
    metrics=pd.read_parquet(metrics_path);assert len(metrics)==1750
    metrics.to_csv(inputs/'original_metrics.csv',index=False)
    for name in ['suffix_plain_minus_full_plain.csv','context_aligned_minus_full_plain.csv']:
        p=root/'paper/fdg/tables'/name;track(p);shutil.copy2(p,inputs/name)
    for relative in ['paper/fdg/analysis_manifest.json','evaluation/evaluation_summary.json','cohorts/local/cohort_summary.json','completed_subset_request.json']:
        p=root/relative;track(p);shutil.copy2(p,inputs/p.name)
    selected=set(sources.global_id.astype(str)); para=[]; audit=[]; features=[]
    for ci,(gen,condition) in enumerate(CONFIGS):
        p=root/'generations'/f'{gen}__{condition}.parquet';track(p)
        columns=['global_id','language','split','generator_id','condition','source_text','generated_text','source_token_count','target_token_count',
                 'generated_token_count','pre_truncation_generated_token_count','length_match_status','exact_target_token_match',
                 'generation_attempts','status','generation_parameters_json','seed','length_tokenizer']
        df=pd.read_parquet(p,columns=columns);df=df[df.global_id.isin(selected)]
        assert len(df)==10000 and not df.global_id.duplicated().any()
        assert df.status.eq('ok').all()
        assert df.generated_token_count.eq(df.target_token_count).all()
        assert (df.set_index('global_id').source_text==sources.set_index('global_id').content.reindex(df.global_id).set_axis(df.global_id)).all()
        for (lang,split),d in df.groupby(['language','split']):
            audit.append(dict(language=lang,split=split,generator_id=gen,condition=condition,n=len(d),exact_length_count=int(d.generated_token_count.eq(d.target_token_count).sum()),
                              truncated_to_target_count=int((d.pre_truncation_generated_token_count>d.generated_token_count).sum())))
        if condition=='instruct_paraphrase': para.append(df.drop(columns='source_text'))
    pd.DataFrame(audit).to_csv(inputs/'generation_integrity.csv',index=False)
    arrays={l:dict(raw_scores=np.full((10,15,3,2,2,1000),np.nan),token_counts=np.full((10,15,3,2,2,1000),-1,dtype=np.int16),
                   source_ll=np.full((10,2,1000),np.nan),ll_scores=np.full((10,15,3,2,2,1000),np.nan),
                   raw_gap=np.full((10,15,3,2,2,1000),np.nan),denom=np.full((10,15,3,2,2,1000),np.nan)) for l in LANGUAGES}
    max_human_difference=0.;rows=0
    for si,scorer in enumerate(SCORERS):
        for ci,(gen,condition) in enumerate(CONFIGS):
            p=root/'scores'/f'{gen}__{condition}__by__{scorer}.parquet';track(p)
            cols=['global_id','language','split','label','scoring_mode','fdg_discrepancy','ll_mean','fdg_raw_gap','fdg_denom','token_count_used']
            if condition=='instruct_paraphrase' and si==0: cols+=['source_generated_sequence_ratio','source_generated_char4_jaccard','generated_source_length_ratio','source_char_count','generated_char_count']
            df=pd.read_parquet(p,columns=cols);rows+=len(df)
            assert not df.duplicated(['global_id','label','scoring_mode']).any()
            assert set(df.global_id)==selected
            modes=[0] if condition=='instruct_paraphrase' else [0,1,2]
            assert len(df)==len(modes)*20000
            for (lang,split,label,mode),d in df.groupby(['language','split','label','scoring_mode'],sort=False):
                sp=SPLITS.index(split);mi=MODES.index(mode)
                assert mi in modes and len(d)==1000
                d=d.set_index('global_id').loc[source_ids[lang,split]]
                vals=d.fdg_discrepancy.to_numpy(float);assert np.isfinite(vals).all()
                arrays[lang]['raw_scores'][si,ci,mi,sp,int(label)]=vals
                for key,col in [('ll_scores','ll_mean'),('raw_gap','fdg_raw_gap'),('denom','fdg_denom')]:
                    arrays[lang][key][si,ci,mi,sp,int(label)]=d[col].to_numpy(float)
                arrays[lang]['token_counts'][si,ci,mi,sp,int(label)]=d.token_count_used.to_numpy(np.int16)
                if mode=='full_plain' and label==0:
                    if ci==0: arrays[lang]['source_ll'][si,sp]=d.ll_mean.to_numpy(float)
                    else:
                        diff=float(np.max(np.abs(vals-arrays[lang]['raw_scores'][si,0,0,sp,0])))
                        max_human_difference=max(max_human_difference,diff)
                        assert diff<1e-10, (lang,scorer,gen,diff)
                if condition=='instruct_paraphrase' and si==0 and label==1:
                    f=d[['source_generated_sequence_ratio','source_generated_char4_jaccard','generated_source_length_ratio','source_char_count','generated_char_count']].reset_index()
                    f['generator_id']=gen;features.append(f)
        print(f'[SCORES] {si+1}/10 scorers, {rows:,} rows',flush=True)
    assert rows==7000000
    for lang,values in arrays.items():
        values['calibration_ids']=np.asarray(source_ids[lang,'calibration']);values['test_ids']=np.asarray(source_ids[lang,'test'])
        np.savez_compressed(inputs/f'scores_{lang}.npz',**values)
    paraphrases=pd.concat(para,ignore_index=True).merge(pd.concat(features,ignore_index=True),on=['global_id','generator_id'],validate='one_to_one')
    assert len(paraphrases)==50000
    paraphrases.to_parquet(inputs/'paraphrases.parquet',index=False,compression='zstd')
    meta=dict(languages=LANGUAGES,scorers=SCORERS,configurations=[dict(generator_id=g,condition=c) for g,c in CONFIGS],modes=MODES,splits=SPLITS,
              array_axes=['scorer','generation_configuration','scoring_mode','split','label','source'],label_order=['source','generated'],
              missing_modes='Paraphrase has full_plain only; other modes are NaN / -1.',source_order='lexicographically sorted global_id within language/split',
              score_rows=rows,max_full_plain_source_score_difference=max_human_difference,cohort_sources=len(sources),paraphrases=len(paraphrases))
    (inputs/'design.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    (out/'reproducibility/input_manifest.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    # Save effective experiment snapshots and download revisions, never credentials.
    dest=out/'reproducibility/effective_run';dest.mkdir(exist_ok=True)
    for p in (root/'experiment_configs').rglob('*'):
        if p.is_file() and p.suffix in ('.json','.yaml'):
            q=dest/p.relative_to(root/'experiment_configs');q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    (out/'reproducibility/preparation_audit.json').write_text(json.dumps({'status':'complete',**meta},ensure_ascii=False,indent=2)+'\n')
    print('[DONE] portable inputs prepared',flush=True)

if __name__=='__main__': main()
