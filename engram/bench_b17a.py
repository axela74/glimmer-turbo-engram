"""B1.7A numerical audit and independent B1.6-compatible control campaigns."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time

from bench_b16 import (CASES, selection, require, dump, load, stamp, rows_at,
                       orders, shuffled_hash, public, preflight, grade_record, report)

ROOT=Path(__file__).resolve().parent
RAW=[
    "What is the capital of Italy?",
    "Which Python contextlib function closes an async generator?",
    "Who was the first President of the Italian Republic?",
    "Quale è la capitale della Nuova Zelanda?",
    "Which SQL window function ranks without gaps?",
    "What is the chemical symbol for tungsten?",
    "Which C++20 class represents a non-owning view of contiguous objects?",
    "Come si chiama il satellite naturale della Terra?",
]
CHAT="PY01 DB03 API03 SQL02 OP07 MA01 LG01 QA01".split()


def closed_gate(weights):
    # Claude's null control. Only the ephemeral FP32 export is modified.
    with weights.open("r+b") as f:
        gamma,bias,tau,eps=struct.unpack("<4f",f.read(16))
        require(0<=tau<1 and eps>0,"Unknown weights header")
        f.seek(8)
        f.write(struct.pack("<f",1.0))


def revision():
    paths=[Path(__file__), ROOT/"bench_b16.py", ROOT/"generate.py", ROOT/"bench15/grade.py",
           *sorted((ROOT/"bench16").glob("*.py")), *sorted((ROOT/"phase_17a").glob("*.hpp"))]
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


def inputs(a,shard):
    files=[a.model,a.exe,a.adapter,a.dir/shard,a.dir/"tokenizer.json",a.dir/"config.json"]
    files+=sorted(a.exe.parent.glob("lib*.so*"))
    return [stamp(p) for p in files]


def setup(out,manifest,resume):
    if resume:
        require(load(out/"manifest.json")==manifest,"Campagna incompatibile o file cambiati")
    else:
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        (out/"results").mkdir()
        dump(out/"manifest.json",manifest)


def mode_env(mode):
    return dict(os.environ,SMALLOPS=str(mode),SMALLOPS_U4="1")


def launch(a,tmp,cfg,mode,accept):
    dump(tmp/"config.json",cfg)
    with (a.out/"engine.log").open("ab") as log, subprocess.Popen(
            [a.exe.resolve(),tmp],stdout=subprocess.PIPE,stderr=log,env=mode_env(mode)) as proc:
        try:
            for line in proc.stdout:
                if line.startswith(b"B15 "):
                    accept(json.loads(line[4:]))
                else:
                    log.write(line)
            require(proc.wait()==0,f"Errore motore. Vedi {a.out/'engine.log'}")
        except BaseException:
            if proc.poll() is None:proc.kill()
            raise


def ids(row):
    return row["ids"]+([row["eog_id"]] if row["eog_id"]>=0 else [])


def check_pair(base,test,mode,control):
    require(base["prompt_tokens"]==test["prompt_tokens"] and base["case"]==test["case"],"Prompt mismatch")
    for r,alpha in [(base,0),(test,1)]:
        require(r["alpha"]==alpha and r["audit"]["smallops"]==mode,"Wrong arm or SMALLOPS")
        require(r["audit"]["steps"]==len(ids(r))>0 and len(r["ids"])==r["generated"],"Invalid token count")
    for phase in ("prefill","decode"):
        s=test[phase]
        require(0<=s["active"]<=s["valid"]<=s["processed"],"Invalid trace")
        if control=="null":require(s["active"]==0,"Null gate opened")
    require(test["prefill"]["valid"]>0,"Empty V3 trace")
    x,y=ids(base),ids(test)
    first=next((i for i,(l,r) in enumerate(zip(x,y)) if l!=r),-1)
    z=test["audit"]
    require(abs(z["tau"]-(1 if control=="null" else .4))<1e-6,"Unexpected tau")
    require(first==z["first_token"] and (first>=0 or x==y) and
            z["compared"]==(first+1 if first>=0 else len(x)),"Inconsistent logit alignment")
    require(-1<=z["first_logit"]<z["compared"] and z["max_abs"]>=z["prefill_max_abs"]>=0,
            "Invalid logit metrics")
    return dict(case=test["case"],mode=mode,baseline=base,test=test)


def audit_report(out):
    m=load(out/"manifest.json")
    rows=rows_at(out)
    result=dict(control=m["control"],modes={})
    for mode in m["modes"]:
        subset={r["case"]:r for r in rows if r["mode"]==mode}
        missing=sorted(set(m["cases"])-set(subset))
        cases={}
        for i,pair in subset.items():
            b,t=pair["baseline"],pair["test"]
            check_pair(b,t,mode,m["control"])
            z=t["audit"]
            k=z["first_token"]
            cases[i]=dict(z,token_pair=[ids(b)[k],ids(t)[k]] if k>=0 else None,
                          same_text=b["raw"]==t["raw"],finish=[b["finish"],t["finish"]],
                          wall_s=[b["wall_s"],t["wall_s"]])
        same=sum(v["first_token"]<0 for v in cases.values())
        exact=sum(v["first_logit"]<0 for v in cases.values())
        peak=max((v["max_abs"] for v in cases.values()),default=None)
        stats=dict(n=len(cases),missing=missing,identical_ids=same,bit_exact_logits=exact,max_abs=peak)
        for phase in ("prefill","decode"):
            v=sum(r["test"][phase]["valid"] for r in subset.values())
            active=sum(r["test"][phase]["active"] for r in subset.values())
            stats[phase]=dict(active=active,valid=v,pct=100*active/v if v else None)
        print(f"SMALLOPS={mode}  {json.dumps(stats)}")
        result["modes"][str(mode)]=dict(stats,cases=cases)
    dump(out/"summary.json",result)


def audit(a):
    from generate import chat,weights,SHARD
    require(1<=a.max_tokens<=128 and a.temperature==0 and not a.cpu,"Audit GPU greedy, 1..128 tokens")
    require(a.alphas=="0,1" and not a.cases,"Audit uses fixed pairs 0,1 and fixed prompts")
    control="real" if a.real else "shuffled" if a.shuffled else "null"
    modes=[a.smallops] if a.smallops is not None else [15,11]
    prompts={f"R{i:02}":f"Question: {q}\nAnswer:" for i,q in enumerate(RAW,1)}
    prompts.update({i:chat(CASES[i]["prompt"],a.effort) for i in CHAT})
    if a.smoke:prompts={i:prompts[i] for i in ("R01","PY01")}
    options=dict(model=str(a.model),shard=str(a.dir/SHARD),cpu=False,trace=True,
                 temperature=0,seed=a.seed,top_p=a.top_p,top_k=a.top_k,effort=a.effort,
                 workers=a.workers,chunk=a.chunk,max_tokens=a.max_tokens,SMALLOPS_U4=1)
    manifest=dict(version="1.7A",control=control,modes=modes,revision=revision(),options=options,
                  files=inputs(a,SHARD),cases=prompts)
    setup(a.out,manifest,a.resume)
    completed={(r["mode"],r["case"]) for r in rows_at(a.out)}
    with tempfile.TemporaryDirectory() as name:
        tmp=Path(name)
        ready=False
        for mode in modes:
            jobs=[dict(case=i,prompt=p,chat=i in CHAT,alphas=[0,1]) for i,p in prompts.items()
                  if (mode,i) not in completed]
            if not jobs:continue
            if not ready:
                weights(a,tmp)
                if control=="null":closed_gate(tmp/"weights")
                if control=="shuffled":shuffled_hash(tmp/"bundle")
                ready=True
            pair=[]
            def accept(r):
                require("audit" in r,"Expected build-v17a/bin/muse-audit")
                require(jobs and r["case"]==jobs[0]["case"],"Unexpected case")
                pair.append(r)
                if len(pair)==2:
                    result=check_pair(*pair,mode,control)
                    dump(a.out/"results"/f"{mode}-{r['case']}.json",result)
                    z=r["audit"]
                    print(f"{mode} {r['case']} first_id={z['first_token']} first_logit={z['first_logit']} max_abs={z['max_abs']:.6g}",flush=True)
                    pair.clear()
                    jobs.pop(0)
            launch(a,tmp,dict(options,jobs=jobs),mode,accept)
            require(not jobs and not pair,"Incomplete pairs, use --resume")
    audit_report(a.out)


def quality(a):
    from generate import chat,weights,SHARD
    ids=selection(a)
    require(not (a.shuffled and a.null),"Usa --shuffled oppure --null, non entrambi")
    a.trace=True
    require(len(ids)==len(set(ids)) and set(ids)<=set(CASES),"ID duplicati o sconosciuti")
    alphas=[float(x) for x in a.alphas.split(",")]
    require(0 in alphas and len(set(alphas))==len(alphas) and all(0<=x<=1 for x in alphas),
            "Servono alpha distinti in [0,1] con baseline 0")
    require(1<=a.max_tokens<=32768 and 1<=a.chunk<=512 and 1<=a.workers<=32 and
            0<=a.temperature<=100 and 0<a.top_p<=1 and 0<=a.top_k<=202048 and
            0<=a.seed<4294967295,"Parametri non validi")
    require(a.exe.is_file(),"Ricompila con bash engram/phase_b/build.sh")
    options=dict(SMALLOPS=a.smallops,SMALLOPS_U4=1,shuffled=a.shuffled,null=a.null,model=str(a.model),shard=str(a.dir/SHARD),chat=True,cpu=a.cpu,
                 alphas=alphas,effort=a.effort,seed=a.seed,temperature=a.temperature,
                 top_p=a.top_p,top_k=a.top_k,max_tokens=a.max_tokens,chunk=a.chunk,
                 workers=a.workers,trace=a.trace,save_raw=a.save_raw)

    manifest=dict(version="1.7A-quality",revision=revision(),options=options,files=inputs(a,SHARD),
                  cases={i:public(CASES[i]) for i in ids},order=list(map(list,orders(ids,alphas))))
    out=a.out
    setup(out,json.loads(json.dumps(manifest)),a.resume)
    done={(r["case"],r["alpha"]) for r in rows_at(out)}
    jobs=[]
    pending=[]
    for i,order in manifest["order"]:
        remaining=[x for x in order if (i,x) not in done]
        if remaining:
            jobs.append(dict(case=i,prompt=chat(CASES[i]["prompt"],a.effort),alphas=remaining))
            pending.extend((i,x) for x in remaining)
    if not jobs:
        return quality_report(out)
    if any(CASES[i]["kind"] in ("py","sql") for i,_ in pending):
        preflight()
    print(f"{len(pending)} generazioni da eseguire in {out.resolve()}",flush=True)
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as name:
        tmp=Path(name)
        if any(x for _,x in pending):
            weights(a,tmp)
            if a.shuffled:
                shuffled_hash(tmp/"bundle")
            if a.null:
                closed_gate(tmp/"weights")

        count=0
        def accept(item):
            nonlocal count
            i,x=pending[count]
            require(item["case"]==i and abs(item["alpha"]-x)<1e-7,"Sequenza risultati inattesa")
            item["traced"]=True
            if a.null and x:
                require(not any(item[k]["active"] for k in ("prefill","decode")),"Null gate opened")
            row=grade_record(CASES[i],i,x,item,a.save_raw)
            row.update(ids=item["ids"],eog_id=item["eog_id"])
            dump(out/"results"/f"{i}-{alphas.index(x):03}.json",row)
            count+=1
            print(f"{count+len(done)}/{len(ids)*len(alphas)} {i} alpha={x:g} {row['status']} "
                  f"{row['wall_s']:.2f}s out={row['generated']} {row['note'][:90]}",flush=True)
        launch(a,tmp,dict(options,jobs=jobs),a.smallops,accept)
        require(count==len(pending),"Incomplete results. Use --resume")
    print(f"Duration {time.monotonic()-start:.1f} s")
    quality_report(out)


def quality_report(out):
    report(out)
    data=load(out/"summary.json")
    data.update(null=load(out/"manifest.json")["options"]["null"])
    dump(out/"summary.json",data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite",choices=["identity","short","holdout","full"],default="identity")
    p.add_argument("--cases",help="Subset comma separated, overrides suite")
    p.add_argument("--list",action="store_true")
    p.add_argument("--report",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--alphas",default="0,1")
    p.add_argument("--effort",choices=["low","medium","high","xhigh"],default="medium")
    p.add_argument("--max-tokens",type=int,default=None)
    p.add_argument("--temperature",type=float,default=0)
    p.add_argument("--top-p",type=float,default=.95)
    p.add_argument("--top-k",type=int,default=64)
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--chunk",type=int,default=128)
    p.add_argument("--shuffled",action="store_true",help="Permute L1 hash multipliers and enable trace")
    p.add_argument("--null",action="store_true",help="Force tau=1: V3 graph present, gate always closed. Enables trace")
    p.add_argument("--trace",action="store_true")
    p.add_argument("--save-raw",action="store_true")
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--exe",type=Path,default=None)
    p.add_argument("--model",type=Path,default=Path("models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"))
    p.add_argument("--dir",type=Path,default=Path("models/engram/deepseek"))
    p.add_argument("--adapter",type=Path,default=Path("models/engram/muse_engram_l1_graft_v3.safetensors"))
    p.add_argument("--smallops",type=int,choices=[11,15])
    p.add_argument("--real",action="store_true",help="Unmodified adapter instead of default identity null")
    p.add_argument("--smoke",action="store_true",help="One raw and one chat prompt per mode")
    a=p.parse_args()

    if a.report:
        version=load(a.report/"manifest.json")["version"]
        require(version in ("1.7A","1.7A-quality"),"Not a B1.7A campaign")
        return (audit_report if version=="1.7A" else quality_report)(a.report)
    identity=a.suite=="identity"
    if a.list:
        if identity:
            for i,q in enumerate(RAW,1):print(f"R{i:02}",q)
        for i in (CHAT if identity else selection(a)):print(i,CASES[i]["prompt"])
        return
    if not a.out:p.error("--out required")
    require(sum((a.real,a.shuffled,a.null))<=1,"Conflicting controls")
    require(1<=a.chunk<=512 and 1<=a.workers<=32,"Invalid chunk or workers")
    if a.max_tokens is None:a.max_tokens=128 if identity else 8192
    if not a.exe:a.exe=Path("build-v17a/bin/muse-audit" if identity else "build-v3/bin/muse-generate")
    require(a.exe.is_file(),"Build the executable first: "+str(a.exe))
    if identity:return audit(a)
    require(not a.smoke,"--smoke is for identity only")
    if a.smallops is None:a.smallops=15
    quality(a)


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError,RuntimeError) as exc:
        raise SystemExit(f"B1.7A: {exc}")
