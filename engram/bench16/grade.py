import os
import json
import re
import sys
import signal
import subprocess
import tempfile
from pathlib import Path
from bench15.grade import fields
from .reason import objective

WORKER=Path(__file__).with_name("worker.py")


def isolated(kind,body,inputs):
    # The answer key stays in the parent. Use bounded regular output, not a pipe.
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryFile() as output:
        try:
            proc=subprocess.run([sys.executable,"-I","-S","-B",str(WORKER.resolve())],
                cwd=d,env={"LC_ALL":"C"},close_fds=True,timeout=5,
                input=json.dumps([kind,body,inputs]).encode(),stdout=output,stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False,"TIMEOUT"
        if proc.returncode==73:
            raise RuntimeError("libseccomp unavailable. No candidate executed")
        if proc.returncode:
            return False,"LIMIT" if proc.returncode in (-signal.SIGKILL,-signal.SIGXCPU) else f"WORKER {proc.returncode}"
        output.seek(0)
        try:
            ok,data=json.loads(output.read(1<<20))
            if ok is True and isinstance(data,list) and len(data)==len(inputs):
                return True,data
            return False,data if isinstance(data,str) and data.isidentifier() and len(data)<64 else "Bad output"
        except (ValueError,TypeError,RecursionError):
            return False,"Invalid worker output"


def preflight():
    if os.name!="posix" or sys.platform!="linux":
        raise RuntimeError("Linux required")
    if isolated("py","def solve(x): return x+1",[1])!=(True,[2]):
        raise RuntimeError("Worker startup failed. Check libseccomp.so.2")
    if isolated("sql","SELECT id FROM clients WHERE id=2",[[]])!=(True,[[[2]]]):
        raise RuntimeError("SQLite worker startup failed")
    if isolated("py","def solve(x): return open('probe','w').write('x')",[1])!=(False,f"WORKER {-signal.SIGSYS}"):
        raise RuntimeError("File isolation check failed")


def exact(x,y):
    if isinstance(x,list):
        return isinstance(y,list) and len(x)==len(y) and all(exact(a,b) for a,b in zip(x,y))
    if type(x) in (float,int):
        return type(y) in (float,int) and x==y
    return type(x)==type(y) and x==y


def score(case,text,finish):
    if finish=="length":return "LENGTH",0,"Budget"
    if finish!="stop":return "ERROR",0,str(finish)
    if not text.strip():return "EMPTY",0,"No final answer"
    kind=case["kind"]
    ref=case["expected"]
    body=text.strip()
    m=re.fullmatch(r"```(?:python3?|py|sqlite|sql|json)?\s*\n(.*?)\n?```",body,re.S|re.I)
    if m:body=m[1]
    if kind in ("py","sql"):
        if len(body)>48000 or (kind=="sql" and not re.match(r"(select|with)\b",body,re.I)):
            return "FORMAT",0,"Unsupported source"
        ok,got=isolated(kind,body,case["inputs"])
        if not ok:
            return ("FORMAT" if got in ("SyntaxError","IndentationError") else "FAIL"),0,got
        hits=sum(exact(x,y) for x,y in zip(ref,got))
        return "PASS" if hits==len(ref) else "FAIL",hits/len(ref),f"{hits}/{len(ref)} fixtures"
    try:
        got=json.loads(body)
        if not isinstance(got,list):raise ValueError
        if "problem" in case:
            val=objective(case["problem"],case["data"],got)
            if val is None:return "FAIL",0,"Inammissibile"
            target=case["target"]
            if got==ref:return "PASS",1,"Ottimo"
            if val[0]==target[0]:return "FAIL",.9,f"Spareggio {val} vs {target}"
            gap=target[0]-val[0]
            return "FAIL",.8*max(0,1-gap/max(1,abs(target[0]))),f"Gap primario {gap}, {val} vs {target}"
        if case["group"]=="API":
            ok=sum(isinstance(y,str) and x==y.strip() for x,y in zip(ref,got))
            n=max(len(ref),len(got))
        else:
            ok,n=fields(ref,got)
        return "PASS" if ok==n else "FAIL",ok/n,f"{ok}/{n} fields"
    except (ValueError,TypeError,RecursionError):
        return "FORMAT",0,"Invalid JSON"


def public(case):
    return {k:v for k,v in case.items() if k not in ("inputs","fn","bug","reference")}
