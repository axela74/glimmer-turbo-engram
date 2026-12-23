import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path


def normal(x):
    return " ".join("".join(c for c in unicodedata.normalize("NFD",x.casefold().replace("’","'"))
                            if not unicodedata.combining(c)).split())


def fields(ref,got):
    if isinstance(ref,list):
        scores=[fields(v,got[i] if isinstance(got,list) and i<len(got) else missing)
                for i,v in enumerate(ref)]
        ok=sum(x[0] for x in scores)
        return ok,sum(x[1] for x in scores)+(max(0,len(got)-len(ref)) if isinstance(got,list) else 0)
    if isinstance(ref,str):
        return int(isinstance(got,str) and normal(ref)==normal(got)),1
    return int((type(ref)==type(got) or (type(ref) in (float,int) and type(got) in (float,int))) and ref==got),1


missing=object()


def score(case, text, finish):
    if finish=="length":
        return "LENGTH",0,"Budget esaurito"
    if finish!="stop":
        return "ERROR",0,str(finish)
    if not text.strip():
        return "EMPTY",0,"Risposta visibile assente"
    body=text.strip()
    fence=re.fullmatch(r"```(?:json|sql|sqlite)?\s*(.*?)\s*```",body,re.I|re.S)
    if fence:
        body=fence[1]
    ref=case["expected"]
    if case["kind"]=="sql":
        if len(body)>24000 or not re.match(r"(select|with)\b",body,re.I):
            return "FORMAT",0,"Richiesta SELECT o WITH"
        try:
            proc=subprocess.run([sys.executable,"-I",str(Path(__file__).with_name("sqlcheck.py"))],
                                text=True,input=json.dumps([ref,body]),capture_output=True,timeout=4)
            if proc.returncode:
                return "ERROR",0,f"SQL worker exit {proc.returncode}"
            ok,note=json.loads(proc.stdout)
            return "PASS" if ok==6 else "FAIL",ok/6,note
        except subprocess.TimeoutExpired:
            return "ERROR",0,"Timeout SQL worker"
    try:
        got=json.loads(body)
        if not isinstance(got,list):
            raise ValueError
        ok,n=fields(ref,got)
    except (ValueError,RecursionError):
        return "FORMAT",0,"Array JSON non valido"
    return "PASS" if ok==n else "FAIL",ok/n,f"{ok}/{n} campi"
