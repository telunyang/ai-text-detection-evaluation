"""Match all paraphrase texts to scorer-recorded hashes and spot-check cached lexical features."""
from pathlib import Path
import hashlib,json
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def main():
    sources=pd.read_parquet(ROOT/'inputs/sources.parquet').set_index('global_id').content
    para=pd.read_parquet(ROOT/'inputs/paraphrases.parquet')
    hashes=pd.read_csv(ROOT/'verification/scored_paraphrase_text_hashes.csv')
    para=para.merge(hashes,on=['global_id','generator_id'],validate='one_to_one');assert len(para)==50000
    src_hash={gid:hashlib.sha256(t.encode()).hexdigest() for gid,t in sources.items()}
    assert (para.global_id.map(src_hash)==para.source_text_sha256).all()
    assert (para.generated_text.map(lambda t:hashlib.sha256(t.encode()).hexdigest())==para.generated_text_sha256).all()
    assert np.array_equal(para.generated_text.str.len(),para.generated_char_count)
    assert np.array_equal(para.global_id.map(sources.str.len()),para.source_char_count)
    rows=[]
    for _,g in para.groupby(['language','split','generator_id']):
        for row in g.sample(n=2,random_state=20261110).itertuples():
            src=sources.loc[row.global_id];out=row.generated_text
            ratio=SequenceMatcher(None,src,out,autojunk=False).ratio()
            def grams(t):
                s=''.join(t.split());return {s[i:i+4] for i in range(max(0,len(s)-3))}
            a,b=grams(src),grams(out);jaccard=len(a&b)/len(a|b) if a|b else 1.
            error=max(abs(ratio-row.source_generated_sequence_ratio),abs(jaccard-row.source_generated_char4_jaccard),abs(len(out)/max(1,len(src))-row.generated_source_length_ratio))
            assert error<1e-12
            rows.append(dict(global_id=row.global_id,generator_id=row.generator_id,split=row.split,maximum_absolute_error=error))
    pd.DataFrame(rows).to_csv(ROOT/'verification/lexical_diagnostic_spotcheck.csv',index=False)
    result=dict(status='passed',paraphrase_text_hashes_checked=len(para),source_and_generated_lengths_checked=len(para),lexical_pairs_recomputed=len(rows),maximum_absolute_feature_error=max(r['maximum_absolute_error'] for r in rows))
    (ROOT/'verification/text_diagnostic_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
