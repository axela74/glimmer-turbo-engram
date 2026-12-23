import struct, tempfile
from pathlib import Path
from bench_b16 import shuffled_hash, orders
import inspect
import json
import unittest
from collections import Counter
from bench16.cases import CASES,SHORT
from bench16.grade import preflight,score


class Tests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(set(SHORT)),24)
        self.assertEqual(Counter(c["group"] for c in CASES.values()),
                         dict(PY=20,DB=15,SQL=10,OP=15,LG=10,MA=10,API=15,QA=15,HA=10))
        self.assertEqual(set(c["group"] for c in CASES.values()),{CASES[i]["group"] for i in SHORT})

    def test_control(self):
        m=(76632096046245,4839876093313,35959672319349,73987337458391)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"bundle"
            head=b"MGL1B001"+bytes(500)
            f.write_bytes(head+struct.pack("<4Q",*m))
            shuffled_hash(f)
            self.assertEqual(f.read_bytes()[:-32],head)
            alt=struct.unpack("<4Q",f.read_bytes()[-32:])
            self.assertEqual(sorted(m),sorted(alt))
            self.assertTrue(all(x!=y for x,y in zip(m,alt)))
            with self.assertRaises(ValueError):
                shuffled_hash(f)

    def test_balanced(self):
        for ids in [SHORT,[k for k in CASES if k not in SHORT]]:
            for pos in range(4):
                counts=Counter(a[pos] for _,a in orders(ids,[0,.25,.5,1]))
                self.assertEqual(set(counts.values()),{len(ids)//4})

    def test_confined(self):
        preflight()

    def test_solutions(self):
        for i,c in CASES.items():
            with self.subTest(case=i):
                if c["kind"]=="py":
                    src=inspect.getsource(c["fn"])
                    src="import itertools as it\nfrom collections import Counter\n"+src[src.index("def "+i.lower()):].replace("def "+i.lower(),"def solve")
                elif c["kind"]=="sql":src=c["reference"]
                else:src=json.dumps(c["expected"])
                result=score(c,src,"stop")
                self.assertEqual(result[:2],("PASS",1),result)
                self.assertEqual(score(c,src,"length")[0],"LENGTH")
                wrong=c.get("bug") or {"sql":"SELECT 1","py":"def solve(x):return None","json":"[]"}[c["kind"]]
                self.assertNotEqual(score(c,wrong,"stop")[0],"PASS")

    def test_constraints(self):
        self.assertEqual(score(CASES["OP01"],"[0,0]","stop")[1],0)
        self.assertEqual(score(CASES["OP01"],"[true]","stop")[1],0)
        self.assertEqual(score(CASES["HA01"],"[null]","stop")[0],"PASS")
        self.assertNotEqual(score(CASES["SQL01"],"SELECT * FROM sqlite_schema","stop")[0],"PASS")


if __name__=="__main__":
    unittest.main()
