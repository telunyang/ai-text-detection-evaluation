"""Format saved analytical results as reproducible appendix tables. No inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def load(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    return cfg, (path.parent / cfg["project_root"]).resolve()


def build(config_path):
    cfg, root = load(config_path)
    data, origins = {}, {}
    for key, name in cfg["inputs"].items():
        path = root / name
        with path.open(encoding="utf-8-sig", newline="") as stream:
            data[key] = list(csv.DictReader(stream))
        origins[key] = {"source": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(data[key])}
    def select(key, **criteria):
        result = [r for r in data[key] if all(r[k] == str(v) for k, v in criteria.items())]
        assert len(result) == 1, (key, criteria, len(result))
        return result[0]
    def num(value, precision=4, scale=1):
        return f"{float(value)*scale:.{precision}f}"
    def interval(r, low, high, precision=4, scale=1):
        return f"[{num(r[low],precision,scale)}, {num(r[high],precision,scale)}]"
    def estimate(r, point, low, high, precision=4, scale=1):
        return num(r[point],precision,scale)+" "+interval(r,low,high,precision,scale)
    def panel(title, headers, rows, widths=None):
        return {"title": title, "headers": headers, "rows": rows, "widths_twips": widths or [1500,1660,1660]}
    tables = []
    for tuning, number, tuning_label in [("base","IV","Base"),("it","V","Instruct")]:
        sections = []
        for condition, label in cfg["conditions"].items():
            rows = []
            for language, name in cfg["languages"].items():
                values = [select("interactions", language=language, condition=condition, scorer_tuning=tuning, contrast=contrast) for contrast in ["OD1","OD2"]]
                rows.append([name]+[num(r['interaction'])+'\n'+interval(r,'interaction_low','interaction_high') for r in values])
            sections.append(panel(label,["Collection","OD1 [95% interval]","OD2 [95% interval]"],rows))
        tables.append({"number":number,"title":f"Size-Disjoint Interactions with {tuning_label} Scorers","panels":sections,
                       "note":"Entries are interaction estimates in AUROC units with marginal 95% percentile intervals. Each comparison uses 1,000 paired test sources and 5,000 synchronized source resamples. Calibration remains fixed. OD1 and OD2 use different size ranges and are not successive corrections."})
    sections=[]
    for language,name in cfg["languages"].items():
        rows=[]
        for generator,glabel in [("05b","0.5B"),("14b","14B")]:
            for scorer,slabel in [("05b","0.5B"),("14b","14B")]:
                r=select("calibration",language=language,condition="base_raw_continuation",generator_id=f"qwen25_{generator}_base",scorer_id=f"qwen25_{scorer}_base",target_fpr="0.01")
                rows.append([glabel+" / "+slabel, estimate(r,"point_tpr","joint_tpr_low","joint_tpr_high",1,100),estimate(r,"point_fpr","joint_fpr_low","joint_fpr_high",1,100)])
        sections.append(panel(name,["Generator / scorer","TPR (%) [95% interval]","FPR (%) [95% interval]"],rows))
    tables.append({"number":"VI","title":"Base Endpoint Performance with Joint Recalibration Intervals","panels":sections,
                   "note":"Base continuation and Base scorers at the 1% calibration-FPR target. Entries show observed test rates and joint 95% percentile intervals. Each draw independently resamples calibration and test sources, then refits orientation and threshold. Each partition contains 1,000 sources per collection. Intervals use 5,000 draws and are marginal."})
    rows=[]
    for condition,label in [("instruct_paraphrase","Paraphrase"),("instruct_prompted_continuation","Prompted continuation")]:
        for target in ["0.01","0.05"]:
            r=select("transfer",language="ko",condition=condition,generator_id="qwen25_05b_it",scorer_id="qwen25_7b_it",target_fpr=target)
            rows.append([f"{label}, {float(target)*100:.0f}%",num(r['joint_delta_tpr_median'],1,100),interval(r,"joint_delta_tpr_low","joint_delta_tpr_high",1,100)])
    tables.append({"number":"VII","title":"Paired Calibration-Transfer Differences in Korean","panels":[panel("Fixed-Base minus configuration-specific calibration",["Task / FPR target","Median change (pp)","95% joint interval"],rows,[2050,1000,1770])],
                   "note":"The generator is 0.5B Instruct and the scorer is 7B Instruct. Changes are percentage points in test TPR. Values are joint-bootstrap medians rather than original point differences. Intervals use 5,000 paired draws with independent calibration and test resampling. Negative values indicate lower TPR under fixed-Base transfer."})
    sections=[]
    for key,label in [("all_ten","All ten scorers miss"),("at_least_five","At least five scorers miss")]:
        rows=[]
        for language,name in cfg['languages'].items():
            fixed=select('fixed_misses',language=language); joint=select('joint_misses',language=language)
            rows.append([name,num(fixed[key+'_miss_rate'],2,100),interval(joint,key+'_low',key+'_high',2,100)])
        sections.append(panel(label,['Collection','Fixed-rule miss (%)','Recalibrated interval (%)'],rows))
    assert sum(int(r['all_ten_misses']) for r in data['fixed_misses'])==13384
    tables.append({'number':'VIII','title':'Shared Paraphrase Misses under Fixed Rules and Recalibration','panels':sections,
                   'note':'The calibration-FPR target is 1%. Each collection contains 5,000 paraphrases from 1,000 sources. Recalibration intervals are marginal 95% percentiles from 5,000 source-cluster draws. Each source retains five outputs and predictions from ten scorers. These intervals describe shared-miss rates rather than excess error dependence after recalibration.'})
    sections=[]
    for feature,outcome,label,metric in [('source_generated_sequence_ratio','all_ten_miss','Sequence similarity: odds ratio','odds_ratio'),('source_generated_char4_jaccard','all_ten_miss','Character 4-gram similarity: odds ratio','odds_ratio'),('source_generated_sequence_ratio','misses','Sequence similarity: miss-count coefficient','coefficient')]:
        rows=[]
        for language,name in cfg['languages'].items():
            r=select('lexical',language=language,lexical_feature=feature,model='adjusted_domain',outcome=outcome,term=feature+'_per_0.1')
            low,high=('odds_ratio_low','odds_ratio_high') if metric=='odds_ratio' else ('ci_low','ci_high')
            rows.append([name,num(r[metric],3),interval(r,low,high,3)])
        sections.append(panel(label,['Collection','Estimate','95% interval'],rows,[1750,1000,2070]))
    tables.append({'number':'IX','title':'Lexical Associations across Features and Error Outcomes','panels':sections,
                   'note':'Effects describe a +0.1 increase in similarity. Models adjust for generator, character-length ratio, the logarithm of native output length, and website. Odds ratios concern all-ten misses. Coefficients concern the number of missed classifications among ten scorers. Intervals use source-cluster robust Wald covariance. Each model includes 5,000 records from 1,000 sources.'})
    sections=[]
    for contrast,label in [('main','Endpoint contrast'),('OD1','OD1 contrast'),('OD2','OD2 contrast')]:
        rows=[]
        for language,name in cfg['languages'].items():
            r=select('likelihood',language=language,condition='base_raw_continuation',scorer_tuning='base',contrast=contrast)
            rows.append([name,num(r['interaction']),interval(r,'interaction_low','interaction_high')])
        sections.append(panel(label,['Collection','Interaction','95% interval'],rows,[1750,1000,2070]))
    tables.append({'number':'X','title':'Interaction Estimates under Mean Log Likelihood','panels':sections,
                   'note':'Base continuation and Base scorers use the saved likelihood statistic. Orientation is refitted on calibration data. Each contrast retains 1,000 paired test sources and uses 5,000 source resamples. Intervals are marginal 95% percentiles conditional on the fitted rule. The statistic and orientation change together.'})
    sections=[]
    for subset,label in [('pre_2022','Crawl period before 2022'),('2022_onward','Crawl period from 2022'),('exclude_largest_host','Largest source website excluded')]:
        rows=[]
        for language,name in cfg['languages'].items():
            r=select('composition',language=language,subset=subset)
            rows.append([name+' (n='+r['sources']+')',num(r['interaction']),interval(r,'ci_low','ci_high')])
        sections.append(panel(label,['Collection / sources','Interaction','95% interval'],rows,[1900,950,1970]))
    tables.append({'number':'XI','title':'Endpoint Interactions under Source-Composition Restrictions','panels':sections,
                   'note':'Base continuation and Base scorers retain original calibration rules within each subset. Intervals are marginal 95% percentiles from source-paired resampling. Source counts vary across subsets. Crawl periods describe corpus collection history rather than verified writing dates. These restrictions assess internal composition rather than external replication.'})
    output=root/cfg['output_dir']; output.mkdir(parents=True,exist_ok=True)
    (output/'appendix_tables.json').write_text(json.dumps(tables,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for table in tables:
        with (output/f"table_{table['number']}.csv").open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.writer(stream)
            for section in table['panels']:
                writer.writerow([section['title']]); writer.writerow(section['headers']); writer.writerows(section['rows']); writer.writerow([])
    (output/'input_manifest.json').write_text(json.dumps(origins,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'tables':len(tables),'table_sections':sum(len(t['panels']) for t in tables),'output':str(output)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    build(parser.parse_args().config)
