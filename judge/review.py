"""Prepare blinded requests, replay published scores, or compare two new rating files."""
import argparse
import csv
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score


def read_judge(path, dimensions):
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        record = json.loads(line)
        scores = {}
        for d in dimensions:
            rating = record["ratings"][d]
            score = rating["score"]
            if score != "NA" and (type(score) is not int or score not in (0, 1, 2)):
                raise ValueError(f"Invalid score for {record['case_id']} / {d}")
            if not isinstance(rating["evidence"],str) or not rating["evidence"].strip():
                raise ValueError(f"Missing evidence for {record['case_id']} / {d}")
            scores[d] = score
        rows.append({"case_id":record["case_id"], **scores})
    return pd.DataFrame(rows).set_index("case_id",verify_integrity=True)


def summarize(cases, dims, judges):
    for stratum, group in cases.groupby("selection"):
        print(stratum)
        for criteria in ([], ["meaning","completeness","language"], ["meaning","completeness","language","facts"]):
            fields = [j+"_"+d for j in judges for d in criteria]
            eligible = group[group[fields].eq(2).all(axis=1)]
            print(f"  {len(criteria)} criteria: {int(eligible.all_ten_miss.sum())}/{len(eligible)} missed")
    ratings = cases[cases.selection.eq("stratified_random")]
    for d in dims:
        paired = ratings[[j+"_"+d for j in judges]].dropna()
        kappa = cohen_kappa_score(paired.iloc[:,0],paired.iloc[:,1],labels=[0,1,2],weights="linear")
        print(f"  {d}: n={len(paired)}, weighted kappa={kappa:.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("action",choices=["prepare","replay","compare"])
    p.add_argument("--output",type=Path)
    p.add_argument("--responses",type=Path,nargs=2)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    dims, judges = cfg["dimensions"], cfg["judges"]
    cases = pd.read_csv(cfg["ratings"],dtype={"case_id":str}).set_index("case_id",verify_integrity=True)
    if len(cases)!=cfg["expected_cases"]:
        raise ValueError("Unexpected number of study cases")
    if args.action=="prepare":
        if args.output is None:
            p.error("prepare requires --output")
        with Path(cfg["blind_cases"]).open(encoding="utf-8-sig",newline="") as src:
            blind = list(csv.DictReader(src))
        if len(blind)!=len(cases) or {r["case_id"] for r in blind}!=set(cases.index):
            raise ValueError("Blind sample differs from the study cases")
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open("x",encoding="utf-8") as out:
            for row in blind:
                item = {k:row[k] for k in ("case_id","language","source_text","generated_text")}
                out.write(json.dumps({"instruction":cfg["role"],"rubric":cfg["criteria"],"item":item},ensure_ascii=False)+"\n")
        return
    if args.action=="compare":
        if not args.responses:
            p.error("compare requires two --responses files")
        cases = cases[["selection","all_ten_miss"]].copy()
        for judge,path in zip(judges,args.responses):
            scores = read_judge(path,dims)
            if set(scores.index)!=set(cases.index):
                raise ValueError(f"Missing or unexpected case IDs in {path}")
            cases = cases.join(scores.replace("NA",float("nan")).apply(pd.to_numeric).add_prefix(judge+"_"))
    summarize(cases,dims,judges)


if __name__=="__main__":
    main()
