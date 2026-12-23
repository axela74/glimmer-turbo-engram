"""Model-free tests including a process-level mock of the B1.7B protocol."""
import io
import json
import struct
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import bench_b17b as b
from phase_17b.metrics import validate,grade,paired


MOCK='''#!/usr/bin/env python3
from pathlib import Path
import json,sys,struct,os
root=Path(sys.argv[1])
cfg=json.loads((root/"config.json").read_text())
tau=struct.unpack_from("<4f",(root/"weights").read_bytes())[2]
mode=int(os.environ["SMALLOPS"])
assert mode==11 and os.environ["SMALLOPS_U4"]=="1"
for job in cfg["jobs"]:
    assert "expected" not in job
    for a in job["alphas"]:
        metric=dict(seconds=1,lookup_s=0,bridge_s=0,active=int(a>0 and tau<1),
                    processed=1,tok_s=1,valid=int(a>0))
        assert job["chat"]==job["prompt"].endswith(" to=user<|message|>")
        assert job["chat"]!=job["target"].startswith(" ")
        assert cfg["temperature"]==0 and cfg["trace"]
        pp=dict(metric,processed=2)
        data=dict(case=job["case"],alpha=a,finish="stop",prompt_tokens=2,generated=1,
            wall_s=2,ttft_s=1,prefill=pp,decode=metric,raw=job["target"],ids=[9],eog_id=10,line_tokens=1,
            teacher=dict(ids=[9,2],nll=[.2,.3],ranks=[1,2],best=[9,3],prefill=pp,decode=metric))
        print("B15 "+json.dumps(data))
'''


class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.exe=self.root/"mock"
        self.exe.write_text(MOCK)
        self.exe.chmod(0o700)
        for f in ("tokenizer.json","config.json","model","adapter","shard"):
            (self.root/f).touch()

    def run_cli(self,name,*args):
        def weights(a,tmp):
            (tmp/"weights").write_bytes(struct.pack("<4f",.4061,.0364,.4,1e-5)+b"tail")
            (tmp/"bundle").write_bytes(b"MGL1B001"+struct.pack("<4Q",76632096046245,4839876093313,
                                                                 35959672319349,73987337458391))
        g=types.SimpleNamespace(weights=weights,chat=lambda q,e:"CHAT"+q,SHARD="shard",
                                answer=lambda s,raw:s.split("|>")[-1])
        out=self.root/name
        cmd=["bench","--exe",str(self.exe),"--dir",str(self.root),"--model",str(self.root/"model"),
             "--adapter",str(self.root/"adapter"),"--out",str(out),*args]
        with patch.dict(sys.modules,generate=g),patch.object(sys,"argv",cmd),redirect_stdout(io.StringIO()):
            b.main()
        return b.load(out/"summary.json")

    def test_questions(self):
        self.assertEqual(len(set(x["question"] for x in b.CASES.values())),300)
        self.assertEqual(set(b.SHORT)^set(b.select("holdout")),set(b.CASES))
        for name,n,m in [("smoke",4,8),("short",40,48),("holdout",260,312),("full",300,360)]:
            keys=b.select(name)
            self.assertEqual(len(keys),n)
            self.assertEqual(len(b.prompts(keys,lambda q,e:"CHAT"+q,"medium",False,True)),2*n)
            for raw in (False,True):
                jobs=b.prompts(keys,lambda q,e:"CHAT"+q,"medium",raw)
                self.assertEqual(len(jobs),n if raw else m)
                for k,v in jobs.items():
                    self.assertTrue(v["target"].strip())
                    if not v["chat"]:
                        self.assertEqual(v["prompt"],"Question: "+b.CASES[k.split("-")[0]]["question"]+"\nAnswer:")

    def test_grade(self):
        self.assertFalse(grade("qmtree",["qm"])["entity"])
        self.assertTrue(grade("Città\nCittà",["citta"])["repeated"])
        self.assertFalse(grade("VKTEST",["vkTest"])["literal_line"])
        self.assertTrue(grade("Roma.\nQuestion: ...",["Rome","Roma"])["prefix"])
        self.assertFalse(grade("No<|eot|>Roma",["Roma"])["entity"])

    def test_resume(self):
        opts=["--suite","smoke","--null"]
        s=self.run_cli("mockrun",*opts)
        self.assertEqual(s["completed"],48)
        self.assertEqual(s["arms"]["chat/null"]["prefill"]["active"],0)
        self.assertEqual(s["paired"]["chat-raw/a100"]["n"],4)
        self.assertAlmostEqual(s["arms"]["raw/base"]["nll_nats"],.25)
        p=next((self.root/"mockrun/results").glob("*-shuffled.json"))
        row=b.load(p)
        p.unlink()
        self.assertEqual(s,self.run_cli("mockrun",*opts,"--resume"))
        with self.assertRaises(ValueError):self.run_cli("mockrun",*opts,"--resume","--raw-only")
        row["teacher"]["decode"]["processed"]=2
        with self.assertRaises(ValueError):validate(row,1)

    def test_short(self):
        s=self.run_cli("short","--suite","short")
        self.assertEqual(s["completed"],240)
        self.assertEqual(s["interaction"]["a100"],dict(n=8,prefix_pp=0,answer_nats=0))
        self.assertEqual(s["missing"],[])
        self.assertEqual(s["paired"]["raw/a100-shuffled"]["same_gold_ids"],40)
        self.assertEqual(s["paired"]["chat-raw/base"]["n"],8)

    def test_delta(self):
        def sample(t):
            return {i:dict(ids=[t],eog_id=1,scores=grade(str(t),["1"]),generated=t,
                           wall_s=t,teacher=dict(ids=[1,2],nll=[0,t])) for i in range(6)}
        d=paired(sample(1),sample(2),100)
        self.assertEqual(d["prefix"]["mcnemar_p"],.03125)
        self.assertEqual(d["delta_answer_nats"],[-1]*3)

if __name__=="__main__":unittest.main()
