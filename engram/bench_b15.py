"""B1.5 paired quality suite. Run from the fork root."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
from bench15.cases import CASES, SHORT
from bench15.grade import score


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def dump(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows_at(folder):
    return [load(p) for p in sorted((folder/"results").glob("*.json"))]


def ratio(n,d):
    return round(n/d,4) if d else None


def report(folder):
    manifest=load(folder/"manifest.json")
    rows=rows_at(folder)
    alphas=manifest["options"]["alphas"]
    index={(r["case"],r["alpha"]):r for r in rows}
    summary={"completed":len(rows),"planned":len(manifest["cases"])*len(alphas),"arms":[]}
    print(f"{summary['completed']}/{summary['planned']} generazioni")
    print("alpha   PASS/n   LENGTH   FORMAT   EMPTY   ERR   W/L   decode_t/s   lookup_ms/token")
    for a in alphas:
        arm=[r for r in rows if r["alpha"]==a]
        counts=Counter(r["status"] for r in arm)
        wins,losses=[],[]
        paired=0
        for r in arm:
            base=index.get((r["case"],0))
            if not base or "ERROR" in (r["status"],base["status"]):
                continue
            paired+=1
            if (r["status"]=="PASS")!=(base["status"]=="PASS"):
                (wins if r["status"]=="PASS" else losses).append(r["case"])
        categories={}
        for g in sorted({r["category"] for r in arm}):
            subset=[r for r in arm if r["category"]==g]
            categories[g]=dict(passed=sum(r["status"]=="PASS" for r in subset),n=len(subset))
        def total(k):
            return sum(r[k] for r in arm)
        tg=ratio(total("decode_n"),total("decode_s"))
        ms=ratio(total("decode_lookup_s")*1000,total("decode_n"))
        stats=dict(alpha=a,n=len(arm),status=dict(counts),paired=paired,wins=wins,losses=losses,
                   categories=categories,passed_pct=ratio(100*counts["PASS"],len(arm)),
                   partial_pct=ratio(100*total("score"),len(arm)),decode_tps=tg,
                   lookup_ms_token=ms,prefill_tps=ratio(total("prompt"),total("prefill_s")),
                   inference_s=round(total("wall_s"),3),
                   pass_min=ratio(60*counts["PASS"],total("wall_s")))
        summary["arms"].append(stats)
        print(f"{a:5g} {counts['PASS']:3}/{len(arm):<3} {counts['LENGTH']:6} {counts['FORMAT']:8} "
              f"{counts['EMPTY']:6} {counts['ERROR']:5}  {len(wins)}/{len(losses)}   {str(tg):>10}   {ms}")
        if wins or losses:
            print("  recuperati",wins,"persi",losses)
    dump(folder/"summary.json",summary)
    if rows:
        with (folder/"scores.csv").open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=[k for k in rows[0] if k not in ("text","ids","raw","note")],
                                  extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def orders(ids,alphas):
    # Balanced position in each complete block. Alternate direction across blocks.
    n=len(alphas)
    for i,ident in enumerate(ids):
        a=alphas if i//n%2==0 else alphas[::-1]
        k=i%n
        yield ident,a[k:]+a[:k]


def grade_record(job,ident,a,item,save_raw):
    from generate import answer
    text=answer(item["raw"],False)
    status,points,note=score(job,text,item["finish"])
    pp,tg=item["prefill"],item["decode"]
    row=dict(case=ident,category=job["group"],alpha=a,status=status,score=points,note=note,
             finish=item["finish"],text=text,prompt=item["prompt_tokens"],generated=item["generated"],
             wall_s=item["wall_s"],ttft_s=item["ttft_s"],prefill_s=pp["seconds"],decode_s=tg["seconds"],
             decode_n=tg["processed"],decode_tps=tg["tok_s"],prefill_lookup_s=pp["lookup_s"],
             decode_lookup_s=tg["lookup_s"],decode_bridge_s=tg["bridge_s"],
             prefill_active=pp["active"] if a and item["traced"] else None,
             decode_active=tg["active"] if a and item["traced"] else None)
    if save_raw:
        row.update(raw=item["raw"],ids=item["ids"])
    return row


def stamp(path):
    stat=path.stat()
    return [str(path.resolve()),stat.st_size,stat.st_mtime_ns]


def run(a):
    from generate import chat,weights,SHARD
    ids=SHORT if a.suite=="short" else list(CASES)
    if a.cases:
        ids=a.cases.upper().split(",")
    require(len(ids)==len(set(ids)) and set(ids)<=set(CASES),"ID duplicati o sconosciuti")
    alphas=[float(x) for x in a.alphas.split(",")]
    require(0 in alphas and len(set(alphas))==len(alphas) and all(0<=x<=1 for x in alphas),
            "Servono alpha distinti in [0,1] con baseline 0")
    require(1<=a.max_tokens<=32768 and 1<=a.chunk<=512 and 1<=a.workers<=32 and
            0<=a.temperature<=100 and 0<a.top_p<=1 and 0<=a.top_k<=202048 and
            0<=a.seed<4294967295,"Parametri non validi")
    require(a.exe.is_file(),"Ricompila con bash engram/phase_b/build.sh")
    options=dict(model=str(a.model),shard=str(a.dir/SHARD),chat=True,cpu=a.cpu,
                 alphas=alphas,effort=a.effort,seed=a.seed,temperature=a.temperature,
                 top_p=a.top_p,top_k=a.top_k,max_tokens=a.max_tokens,chunk=a.chunk,
                 workers=a.workers,trace=a.trace,save_raw=a.save_raw)
    files=[a.model,a.exe]+([a.adapter,a.dir/SHARD] if any(alphas) else [])
    root=Path(__file__).resolve().parent
    revision=hashlib.sha256(b"".join((root/p).read_bytes() for p in
          ["bench_b15.py","bench15/cases.py","bench15/grade.py","bench15/sqlcheck.py","generate.py"])).hexdigest()
    manifest=dict(version="1.5",revision=revision,options=options,files=[stamp(p) for p in files],
                  cases={i:CASES[i] for i in ids},order=list(map(list,orders(ids,alphas))))
    out=a.out
    if a.resume:
        require(load(out/"manifest.json")==manifest,"Configurazione, file o versione diversi dalla campagna")
    else:
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        (out/"results").mkdir()
        dump(out/"manifest.json",manifest)
    done={(r["case"],r["alpha"]) for r in rows_at(out)}
    jobs=[]
    pending=[]
    for i,order in manifest["order"]:
        remaining=[x for x in order if (i,x) not in done]
        if remaining:
            jobs.append(dict(case=i,prompt=chat(CASES[i]["prompt"],a.effort),alphas=remaining))
            pending.extend((i,x) for x in remaining)
    if not jobs:
        return report(out)
    print(f"{len(pending)} generazioni da eseguire in {out.resolve()}",flush=True)
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as name:
        tmp=Path(name)
        if any(x for _,x in pending):
            weights(a,tmp)
        dump(tmp/"config.json",dict(options,jobs=jobs))
        with (out/"engine.log").open("ab") as log, subprocess.Popen(
                [a.exe.resolve(),tmp],stdout=subprocess.PIPE,stderr=log) as proc:
            count=0
            try:
                for line in proc.stdout:
                    if not line.startswith(b"B15 "):
                        log.write(line)
                        continue
                    item=json.loads(line[4:])
                    i,x=pending[count]
                    require(item["case"]==i and abs(item["alpha"]-x)<1e-7,"Sequenza risultati inattesa")
                    item["traced"]=a.trace
                    row=grade_record(CASES[i],i,x,item,a.save_raw)
                    dump(out/"results"/f"{i}-{alphas.index(x):03}.json",row)
                    count+=1
                    print(f"{count+len(done)}/{len(ids)*len(alphas)} {i} alpha={x:g} {row['status']} "
                          f"{row['wall_s']:.2f}s out={row['generated']} {row['note'][:90]}",flush=True)
                require(proc.wait()==0 and count==len(pending),f"Esecuzione incompleta. Vedi {out/'engine.log'}")
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                raise
    print(f"Durata di questa esecuzione {time.monotonic()-start:.1f} s")
    report(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite",choices=["short","full"],default="short")
    p.add_argument("--cases",help="Subset comma separated, overrides suite")
    p.add_argument("--list",action="store_true")
    p.add_argument("--report",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--alphas",default="0,0.25,0.5,1")
    p.add_argument("--effort",choices=["low","medium","high","xhigh"],default="medium")
    p.add_argument("--max-tokens",type=int,default=4096)
    p.add_argument("--temperature",type=float,default=0)
    p.add_argument("--top-p",type=float,default=.95)
    p.add_argument("--top-k",type=int,default=64)
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--chunk",type=int,default=128)
    p.add_argument("--trace",action="store_true")
    p.add_argument("--save-raw",action="store_true")
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--exe",type=Path,default=Path("build-v3/bin/muse-generate"))
    p.add_argument("--model",type=Path,default=Path("models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"))
    p.add_argument("--dir",type=Path,default=Path("models/engram/deepseek"))
    p.add_argument("--adapter",type=Path,default=Path("models/engram/muse_engram_l1_graft_v3.safetensors"))
    a=p.parse_args()
    if a.report:
        return report(a.report)
    if a.list:
        for i in (SHORT if a.suite=="short" else CASES):
            print(i,CASES[i]["prompt"])
        return
    if not a.out:
        p.error("--out required")
    run(a)


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        raise SystemExit(f"B1.5: {exc}")
