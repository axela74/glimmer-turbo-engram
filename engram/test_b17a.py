"""Model-free tests including a process-level mock of the B1.7A protocol."""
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

import bench_b17a as b
from compare_b17a import compare, mcnemar, main as stats


MOCK='''#!/usr/bin/env python3
from pathlib import Path
import json,sys,struct,os
root=Path(sys.argv[1])
cfg=json.loads((root/"config.json").read_text())
tau=struct.unpack_from("<4f",(root/"weights").read_bytes())[2]
mode=int(os.environ["SMALLOPS"])
assert mode in (15,11) and os.environ["SMALLOPS_U4"]=="1"
for job in cfg["jobs"]:
    assert "expected" not in job
    for a in job["alphas"]:
        metric=dict(seconds=1,lookup_s=0,bridge_s=0,active=int(a>0 and tau<1),
                    processed=1,tok_s=1,valid=int(a>0))
        data=dict(case=job["case"],alpha=a,finish="stop",prompt_tokens=2,generated=1,
            wall_s=2,ttft_s=1,prefill=metric,decode=metric,raw=' to=user<|message|>[null]',ids=[9],eog_id=10)
        if "chat" in job:
            assert job["chat"]==job["prompt"].startswith("CHAT")
            data["audit"]=dict(smallops=mode,tau=tau,first_logit=-1,first_token=-1,
                               compared=2,steps=2,max_abs=0,prefill_max_abs=0)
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

    def test_control(self):
        f=self.root/"weights"
        data=struct.pack("<4f",.4061,.0364,.4,1e-5)+bytes(range(64))
        f.write_bytes(data)
        b.closed_gate(f)
        self.assertEqual(f.read_bytes(),data[:8]+struct.pack("<f",1.)+data[12:])
        with self.assertRaises(ValueError):b.closed_gate(f)

    def test_matrix(self):
        summary=self.run_cli("audit")
        for mode in ("15","11"):
            self.assertEqual(summary["modes"][mode]["bit_exact_logits"],16)
        p=self.root/"audit/results/11-R01.json"
        p.unlink()
        self.assertEqual(self.run_cli("audit","--resume"),summary)
        with self.assertRaises(ValueError):self.run_cli("audit","--resume","--real")
        row=b.load(p)
        row["test"]["prefill"]["active"]=1
        with self.assertRaises(ValueError):b.check_pair(row["baseline"],row["test"],11,"null")

    def test_variants(self):
        for opt in ("--shuffled","--real","--null"):
            s=self.run_cli(opt,"--smoke",opt,"--smallops","11")
            self.assertEqual(s["modes"]["11"]["n"],2)
        with self.assertRaises(ValueError):self.run_cli("bad","--null","--shuffled")

    def test_quality(self):
        for name in ("real","null"):
            s=self.run_cli(name,"--suite","short","--cases","HA01","--"+name)
            self.assertEqual(s["arms"][1]["status"],{"PASS":1})
        cmd=["compare",str(self.root/"real")+":1",str(self.root/"null")+":1"]
        with patch.object(sys,"argv",cmd),redirect_stdout(io.StringIO()) as out:
            stats()
            self.assertIn('"same_ids": 1',out.getvalue())
            self.assertIn('"active": 0',out.getvalue())
            p=self.root/"real/manifest.json"
            m=b.load(p)
            m["files"][2][1]+=1
            b.dump(p,m)
            with self.assertRaises(SystemExit):stats()

    def test_compare(self):
        self.assertEqual(mcnemar(0,0),1)
        self.assertAlmostEqual(mcnemar(8,1),.0390625)
        def row(n):
            return dict(status="PASS",text="x",generated=n,ids=[1]*n,eog_id=8,wall_s=n,
                        prefill_active=None,decode_active=0,decode_valid=10)
        a,b1={1:row(1),2:row(1)},{1:row(2),2:row(2)}
        r=compare(a,b1,[1,2])
        self.assertEqual(r["tokens_pct"],[-50,-50,-50])
        self.assertEqual(r["same_ids"],0)
        self.assertEqual(r["correct_delta_s"],[-1,-1,-1])
        self.assertIsNone(r["gates"][0]["prefill"]["pct"])
        self.assertEqual(r["gates"][0]["decode"]["pct"],0)


if __name__=="__main__":
    unittest.main()
