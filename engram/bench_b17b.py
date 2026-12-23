"""Engram B1.7B. Paired factual recall with greedy and forced continuations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

from bench_b17a import inputs,launch,setup,closed_gate,shuffled_hash,orders,load,dump,require,rows_at
from phase_17b.questions import CASES,SHORT,CHAT
from phase_17b.metrics import aggregate,grade,paired,validate

ROOT=Path(__file__).resolve().parent
ARMS={"base":0.0,"a025":0.25,"a050":0.5,"a100":1.0,"shuffled":1.0,"null":1.0}


def revision():
    paths=[Path(__file__),ROOT/"generate.py",ROOT/"bench_b16.py",ROOT/"bench_b17a.py"]
    paths+=sorted(p for p in (ROOT/"phase_17b").iterdir() if p.suffix in (".py",".hpp",".txt"))
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


def select(suite):
    if suite=="smoke":return [next(i for i in SHORT if i in CHAT and CASES[i]["group"]==g)
                               for g in ("EN","IT","CAD","ICT")]
    if suite=="short":return SHORT
    if suite=="holdout":return [i for i in CASES if i not in SHORT]
    return list(CASES)


def prompts(ids,chat,effort,raw_only,chat_all=False):
    result={}
    for i in ids:
        q=CASES[i]["question"]
        answer=CASES[i]["answers"][0]
        result[i+"-raw"]=dict(prompt=f"Question: {q}\nAnswer:",target=" "+answer,chat=False)
        if (chat_all or i in CHAT) and not raw_only:
            result[i+"-chat"]=dict(prompt=chat(q,effort)+" to=user<|message|>",target=answer,chat=True)
    return result


def report(out):
    m=load(out/"manifest.json")
    require(m["version"]=="1.7B","Wrong campaign")
    rows=rows_at(out)
    groups={}
    expected={(i,k) for i in m["prompts"] for k in m["arms"]}
    missing=set(expected)
    gold={}
    for r in rows:
        key=(r["case"],r["arm"])
        require(key in missing,"Duplicate or unexpected result")
        missing.remove(key)
        require(gold.setdefault(r["case"],r["teacher"]["ids"])==r["teacher"]["ids"],"Target changed between arms")
        groups.setdefault((r["format"],r["arm"]),{})[r["id"]]=r
    data=dict(planned=len(expected),completed=len(rows),missing=sorted(missing),arms={},paired={})
    print(f"{len(rows)}/{len(expected)} completions + teacher forcing")
    print("format arm        n    prefix%  entity%  NLL/tok  top1%   stop")
    for mode in ("raw","chat"):
        for arm in m["arms"]:
            subset=groups.get((mode,arm),{})
            if not subset:continue
            key=f"{mode}/{arm}"
            stats=aggregate(list(subset.values()))
            stats["by_group"]={g:aggregate([r for r in subset.values() if r["group"]==g])
                               for g in ("EN","IT","CAD","ICT")}
            data["arms"][key]=stats
            print(f"{mode:6} {arm:9} {stats['n']:3}  {stats['prefix_pct']:7.2f}  "
                  f"{stats['entity_pct']:7.2f}  {stats['nll_nats']:7.4f}  {stats['top1_pct']:5.1f}  {stats['stopped']:3}")
            for ref in ("base","shuffled","null"):
                if ref==arm or (ref!="base" and arm!="a100") or (mode,ref) not in groups:continue
                data["paired"][key+"-"+ref]=paired(subset,groups[mode,ref])
            if mode=="chat" and ("raw",arm) in groups:
                matched={i:v for i,v in groups["raw",arm].items() if i+"-chat" in m["prompts"]}
                data["paired"]["chat-raw/"+arm]=paired(subset,matched)
                stats["matched_raw"]=aggregate([matched[i] for i in matched if i in subset])
    # Difference in the adapter effect across formats on the same questions.
    data["interaction"]={}
    for arm in m["arms"][1:]:
        cg,cb,rg,rb=[groups.get(k,{}) for k in (("chat",arm),("chat","base"),("raw",arm),("raw","base"))]
        ids=sorted(set(cg)&set(cb)&set(rg)&set(rb))
        if not ids:continue
        def effect(f):
            return sum(f(cg[i])-f(cb[i])-f(rg[i])+f(rb[i]) for i in ids)/len(ids)
        data["interaction"][arm]=dict(n=len(ids),prefix_pp=100*effect(lambda r:r["scores"]["prefix"]),
                                     answer_nats=effect(lambda r:sum(r["teacher"]["nll"])))
    dump(out/"summary.json",data)
    if rows:
        with (out/"scores.csv").open("w",newline="",encoding="utf8") as f:
            writer=None
            for r in rows:
                t=r["teacher"]
                flat={k:r[k] for k in ("id","format","group","arm","finish","generated","line_tokens","wall_s")}
                flat.update(r["scores"],answer_tokens=len(t["ids"]),answer_nll=sum(t["nll"]),
                            first_rank=t["ranks"][0],prefill_active=r["prefill"]["active"],
                            decode_active=r["decode"]["active"])
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=flat)
                    writer.writeheader()
                writer.writerow(flat)
    return data


def run(a):
    from generate import weights,chat,SHARD
    ids=select(a.suite)
    jobs=prompts(ids,chat,a.effort,a.raw_only,a.chat_all)
    arms=list(ARMS) if a.null else list(ARMS)[:-1]
    cfg=dict(temperature=0,top_k=0,top_p=1.,seed=41,chunk=a.chunk,workers=a.workers,
             trace=True,cpu=False,model=str(a.model),shard=str(a.dir/SHARD),max_tokens=a.max_tokens)
    manifest=dict(version="1.7B",suite=a.suite,revision=revision(),files=inputs(a,SHARD),prompts=jobs,
                  options=dict(cfg,SMALLOPS=11,SMALLOPS_U4=1,effort=a.effort),arms=arms,
                  cases={i:CASES[i] for i in ids})
    setup(a.out,manifest,a.resume)
    completed={(r["case"],r["arm"]) for r in rows_at(a.out)}
    total=len(jobs)*len(arms)
    print(f"{len(ids)} cases, {len(jobs)} prompts, {total} arms, {len(completed)} already done",flush=True)
    for batch in (arms[:4],["shuffled"],["null"] if a.null else []):
        queue=[]
        todo=[]
        for key,order in orders(list(jobs),batch) if batch else []:
            left=[k for k in order if (key,k) not in completed]
            if left:
                queue.append(dict(jobs[key],case=key,alphas=[ARMS[k] for k in left]))
                todo.extend((key,k) for k in left)
        if not todo:continue
        with tempfile.TemporaryDirectory() as folder:
            tmp=Path(folder)
            weights(a,tmp)
            if batch==["shuffled"]:shuffled_hash(tmp/"bundle")
            if batch==["null"]:closed_gate(tmp/"weights")
            def accept(row):
                require(bool(todo),"Extra result")
                key,arm=todo.pop(0)
                require(row["case"]==key and row["alpha"]==ARMS[arm],"Arm mismatch")
                validate(row,row["alpha"])
                if arm=="null":
                    require(all(s[p]["active"]==0 for s in (row,row["teacher"]) for p in ("prefill","decode")),
                            "Null gate opened")
                i,fmt=key.split("-")
                row.update(id=i,format=fmt,arm=arm,group=CASES[i]["group"],scores=grade(row["raw"],CASES[i]["answers"]))
                dump(a.out/"results"/f"{key}-{arm}.json",row)
                completed.add((key,arm))
                print(f"{len(completed)}/{total} {key} {arm} prefix={int(row['scores']['prefix'])} "
                      f"entity={int(row['scores']['entity'])} NLL={sum(row['teacher']['nll']):.4f}",flush=True)
            launch(a,tmp,dict(cfg,jobs=queue),11,accept)
            require(not todo,"Incomplete batch. Repeat with --resume")
    return report(a.out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite",choices=["smoke","short","holdout","full"],default="short")
    p.add_argument("--list",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--report",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--null",action="store_true",help="Also run the closed-gate arm")
    fmt=p.add_mutually_exclusive_group()
    fmt.add_argument("--raw-only",action="store_true")
    fmt.add_argument("--chat-all",action="store_true")
    p.add_argument("--max-tokens",type=int,default=32)
    p.add_argument("--effort",choices=["low","medium","high","xhigh"],default="medium")
    p.add_argument("--chunk",type=int,default=128)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--exe",type=Path,default=Path("build-v17b/bin/muse-recall"))
    p.add_argument("--model",type=Path,default=Path("models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"))
    p.add_argument("--dir",type=Path,default=Path("models/engram/deepseek"))
    p.add_argument("--adapter",type=Path,default=Path("models/engram/muse_engram_l1_graft_v3.safetensors"))
    a=p.parse_args()
    if a.report:return report(a.report)
    if a.list:
        for i in select(a.suite):print(i,"paired" if (a.chat_all or i in CHAT) and not a.raw_only else "raw",CASES[i]["question"])
        return
    if not a.out:p.error("--out required")
    require(1<=a.max_tokens<=128 and 1<=a.workers<=32 and 1<=a.chunk<=512,"Invalid limits")
    require(a.exe.is_file(),"Run bash engram/phase_17b/build.sh first")
    return run(a)


if __name__=="__main__":
    try:main()
    except (ValueError,OSError,RuntimeError) as exc:raise SystemExit(f"B1.7B: {exc}")
