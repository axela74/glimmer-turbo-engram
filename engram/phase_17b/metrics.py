"""Metrics on generated text and answer-only conditional log likelihood."""
import math
import re
import random
import statistics as st
import unicodedata
from collections import Counter


def norm(s):
    return " ".join("".join(c for c in unicodedata.normalize("NFD",s.casefold().replace("’","'"))
                             if not unicodedata.combining(c)).split())


def f1(a,b):
    tok=lambda s:Counter(re.findall(r"\w+|[^\s\w]",norm(s)))
    x,y=tok(a),tok(b)
    return 2*sum((x&y).values())/(sum(x.values())+sum(y.values()))


def grade(raw,answers):
    # Score the whole continuation for entity recall, and first line separately.
    text=raw.split("<|",1)[0].strip()
    first=text.splitlines()[0] if text else ""
    target=[re.escape(norm(a)) for a in answers]
    def match(s):
        return any(re.search(r"(?<!\w)"+a+r"(?!\w)",norm(s)) for a in target)
    lines=[norm(v) for v in text.splitlines() if v.strip()]
    return dict(prefix=any(re.match(a+r"(?!\w)",norm(text)) for a in target),
                literal_line=first in answers,
                exact_line=any(norm(first)==norm(a) for a in answers),
                entity=match(text),first_entity=match(first),
                f1=max(f1(text,a) for a in answers),first_f1=max(f1(first,a) for a in answers),
                explanation=bool(re.search(r"(?im)^\s*(explanation|spiegazione)\s*:",text)),
                question=bool(re.search(r"(?im)^\s*(question|domanda)\s*:|\?\s*$",text)),
                repeated=bool(len(lines)>len(set(lines))),marker="<|" in raw)


def validate(item,alpha):
    t=item["teacher"]
    n=len(t["ids"])
    if not (0<n<=64 and n==len(t["nll"])==len(t["ranks"])==len(t["best"]) and
            all(math.isfinite(x) and x>=0 for x in t["nll"]) and
            all(1<=x<=202048 for x in t["ranks"]) and t["decode"]["processed"]==n-1 and
            len(item["ids"])==item["generated"] and item["finish"] in ("stop","length")):
        raise ValueError("Invalid teacher or decode record")
    if any((rank==1)!=(gold==best) for rank,gold,best in zip(t["ranks"],t["ids"],t["best"])):
        raise ValueError("Inconsistent target ranks")
    if (item["ids"] or [item["eog_id"]])[0]!=t["best"][0]:
        raise ValueError("First-step greedy mismatch between fresh contexts")
    for p in (item,t):
        if p["prefill"]["processed"]!=item["prompt_tokens"]:
            raise ValueError("Prompt length mismatch")
        for stage in ("prefill","decode"):
            v=p[stage]
            if not 0<=v["active"]<=v["valid"]<=v["processed"]:
                raise ValueError("Invalid gate counts")
    if alpha and not item["prefill"]["valid"]:raise ValueError("Missing V3 data")
    if t["prefill"]["active"]!=item["prefill"]["active"]:
        raise ValueError("Inconsistent gate counts in repeated prefill")


def rate(rows,key):
    return round(100*st.mean(float(r["scores"][key]) for r in rows),4)


def aggregate(rows):
    if not rows:return {"n":0}
    out=dict(n=len(rows),**{k+"_pct":rate(rows,k) for k in rows[0]["scores"]})
    ts=[r["teacher"] for r in rows]
    ranks=[v for t in ts for v in t["ranks"]]
    nll=[v for t in ts for v in t["nll"]]
    out.update(answer_tokens=len(nll),nll_nats=st.mean(nll),answer_ppl=math.exp(min(700,st.mean(nll))),
               top1_pct=100*st.mean(v==1 for v in ranks),top5_pct=100*st.mean(v<=5 for v in ranks),
               mean_out=st.mean(r["generated"] for r in rows),
               stopped=sum(r["finish"]=="stop" for r in rows),
               mean_first_line_tokens=st.mean(r["line_tokens"] for r in rows),
               generation_s=sum(r["wall_s"] for r in rows))
    for k,data in (("prefill",rows),("decode",rows),("forced_decode",ts)):
        p="decode" if k=="forced_decode" else k
        valid=sum(r[p]["valid"] for r in data)
        active=sum(r[p]["active"] for r in data)
        out[k]=dict(active=active,valid=valid,pct=100*active/valid if valid else None)
    return out


def paired(a,b,rounds=3000):
    keys=sorted(set(a)&set(b))
    result=dict(n=len(keys),only_test=sorted(set(a)-set(b)),only_reference=sorted(set(b)-set(a)))
    if not keys:return result
    for field in ("prefix","entity","first_entity","exact_line","literal_line"):
        w=[i for i in keys if a[i]["scores"][field] and not b[i]["scores"][field]]
        l=[i for i in keys if b[i]["scores"][field] and not a[i]["scores"][field]]
        n=len(w)+len(l)
        p=min(1.,2*sum(math.comb(n,j) for j in range(min(len(w),len(l))+1))/2**n)
        result[field]=dict(wins=w,losses=l,delta_pp=100*(len(w)-len(l))/len(keys),mcnemar_p=p)
    def delta(i):
        x,y=a[i],b[i]
        tx,ty=x["teacher"],y["teacher"]
        return (sum(tx["nll"])-sum(ty["nll"]), x["generated"]-y["generated"],x["wall_s"]-y["wall_s"],
                st.mean(tx["nll"])-st.mean(ty["nll"]))
    # Resample entire questions, preserving the paired arms.
    rng=random.Random(41)
    values=[delta(i) for i in keys]
    est=[sum(col)/len(keys) for col in zip(*values)]
    samples=[[] for _ in est]
    if len(keys)>1:
        for _ in range(rounds):
            for buf,col in zip(samples,zip(*rng.choices(values,k=len(keys)))):
                buf.append(sum(col)/len(keys))
    for name,e,x in zip(("delta_answer_nats","delta_out","delta_s","delta_mean_question_nll_per_token"),est,samples):
        x.sort()
        result[name]=[e,x[int(rounds*.025)] if x else None,x[int(rounds*.975)-1] if x else None]
    result["same_gold_ids"]=sum(a[i]["teacher"]["ids"]==b[i]["teacher"]["ids"] for i in keys)
    result["same_ids"]=sum((a[i]["ids"],a[i]["eog_id"])==(b[i]["ids"],b[i]["eog_id"]) for i in keys)
    return result
