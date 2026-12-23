"""Paired statistics between two B1.6 or B1.7A quality arms, also from different campaigns.

python3 engram/compare_b17a.py ~/muse-b16-real:1 ~/muse-b16-null:1
Each argument is FOLDER:ALPHA. The second arm is the reference.
"""
import argparse
import json
from math import comb, exp, log
from pathlib import Path
import random

MEMORY={"API","QA","HA"}  # factual recall. Everything else is reasoning or code


def arm(spec):
    folder,_,alpha=spec.rpartition(":")
    folder=Path(folder)
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    if manifest.get("version") not in ("1.6","1.7A-quality"):raise SystemExit("Use bench_b17a.py --report for identity")
    rows=[json.loads(p.read_text(encoding="utf8")) for p in sorted((folder/"results").glob("*.json"))]
    rows={r["case"]:r for r in rows if r["alpha"]==float(alpha)}
    if not rows:
        raise SystemExit(f"No results for {spec}")
    return manifest,rows


def mcnemar(wins,losses):
    n=wins+losses
    return min(1.,2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.


def interval(x,seed=41,rounds=10000):
    rng=random.Random(seed)
    means=sorted(sum(rng.choices(x,k=len(x)))/len(x) for _ in range(rounds))
    return means[int(.025*rounds)],means[int(.975*rounds)-1]


def tokens(row):
    if "ids" not in row or "eog_id" not in row:
        return None
    return row["ids"]+([row["eog_id"]] if row["eog_id"]>=0 else [])


def gates(rows,phase):
    observed=[r for r in rows if r.get(phase+"_active") is not None]
    valid=sum(r[phase+"_valid"] for r in observed)
    active=sum(r[phase+"_active"] for r in observed)
    return dict(observed=len(observed),valid=valid,active=active if observed else None,
                pct=round(100*active/valid,4) if valid else None)


def estimate(values,percent=False):
    if not values:return None
    mid=sum(values)/len(values)
    f=lambda x:round(100*(exp(x)-1) if percent else x,4)
    return [f(mid),*(map(f,interval(values)) if len(values)>1 else [None,None])]


def compare(a,b,cases):
    skipped=[i for i in cases if "ERROR" in (a[i]["status"],b[i]["status"])]
    keys=[i for i in cases if i not in skipped]
    wins=[i for i in keys if a[i]["status"]=="PASS" and b[i]["status"]!="PASS"]
    losses=[i for i in keys if b[i]["status"]=="PASS" and a[i]["status"]!="PASS"]
    good=[i for i in keys if a[i]["status"]==b[i]["status"]=="PASS"]
    traced=[i for i in keys if tokens(a[i]) is not None and tokens(b[i]) is not None]
    logs=[log(a[i]["generated"]/b[i]["generated"]) for i in good if a[i]["generated"] and b[i]["generated"]]
    return dict(n=len(keys),excluded_errors=skipped,passed=[sum(r[i]["status"]=="PASS" for i in keys) for r in (a,b)],
                wins=wins,losses=losses,mcnemar_p=mcnemar(len(wins),len(losses)),
                same_text=sum(a[i]["text"]==b[i]["text"] for i in keys),
                ids_compared=len(traced),same_ids=sum(tokens(a[i])==tokens(b[i]) for i in traced) if traced else None,
                tokens_pct=estimate(logs,True),tokens_n=len(logs),
                mean_delta_s=estimate([a[i]["wall_s"]-b[i]["wall_s"] for i in keys]),
                correct_delta_s=estimate([a[i]["wall_s"]-b[i]["wall_s"] for i in good]),
                gates=[{k:gates([r[i] for i in keys],k) for k in ("prefill","decode")} for r in (a,b)])


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("test")
    p.add_argument("reference")
    p.add_argument("--partial",action="store_true",help="Allow comparison on common cases only")
    args=p.parse_args()
    (ma,a),(mb,b)=arm(args.test),arm(args.reference)
    skip={"alphas","shuffled","null","save_raw"}
    if ma["version"]!=mb["version"] or ma["revision"]!=mb["revision"]:
        raise SystemExit("Different benchmark revisions")
    diff=[k for k in ma["options"].keys()|mb["options"].keys()
          if k not in skip and ma["options"].get(k)!=mb["options"].get(k)]
    if diff or ma["files"]!=mb["files"]:
        raise SystemExit(f"Incompatible campaigns: {diff or 'model, engine, adapter or donor files'}")
    common=sorted(a.keys()&b.keys())
    if not common:raise SystemExit("No common cases")
    if any(ma["cases"][c]!=mb["cases"][c] for c in common):
        raise SystemExit("Different case definitions")
    missing={k:sorted((ma["cases"].keys()|mb["cases"].keys())-r.keys()) for k,r in (("test",a),("reference",b))}
    print("missing",json.dumps(missing))
    if any(missing.values()) and not args.partial:raise SystemExit("Incomplete pairs. Use --partial explicitly.")
    for name,pick in (("all",lambda g:True),("memory",lambda g:g in MEMORY),("reasoning",lambda g:g not in MEMORY)):
        cases=[c for c in common if pick(a[c]["category"])]
        if cases:print(name,json.dumps(compare(a,b,cases)))


if __name__=="__main__":
    main()
