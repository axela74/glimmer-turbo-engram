import json
import unittest
from collections import Counter
from cases import CASES, SHORT
from grade import score

VALID="annullato=0 and giorno<='2026-03-31'"
queries=[
    f"SELECT c.id,count(m.id),coalesce(sum(cent),0) FROM clienti c LEFT JOIN mov m ON m.cliente=c.id and {VALID} GROUP BY c.id ORDER BY c.id",
    f"WITH s AS (SELECT *,row_number() over(partition by cliente order by giorno desc,id desc) n FROM mov WHERE {VALID}) SELECT cliente,cent FROM s WHERE n=1 ORDER BY cliente",
    f"SELECT cliente,-sum(cent) FROM mov WHERE {VALID} GROUP BY cliente HAVING sum(cent)<0 ORDER BY cliente",
    f"WITH s AS (SELECT cliente,giorno FROM mov WHERE {VALID} GROUP BY cliente,giorno HAVING sum(cent)>0) SELECT c.id,count(s.giorno) FROM clienti c LEFT JOIN s ON c.id=s.cliente GROUP BY c.id ORDER BY c.id",
    f"WITH s AS (SELECT *,row_number() over(partition by cliente order by giorno,id) n FROM mov WHERE {VALID}) SELECT cliente,id FROM s WHERE n=2 ORDER BY cliente"
]


class TestSuite(unittest.TestCase):
    def test_inventory(self):
        groups=Counter(c["group"] for c in CASES.values())
        self.assertEqual(groups,dict(IT=10,EN=10,SC=10,ICT=10,LG=10,MA=10,SQL=5,PY=5,HA=10))
        self.assertEqual(len(set(SHORT)),12)
        self.assertEqual({CASES[i]["group"] for i in SHORT},set(groups))

    def test_keys(self):
        for i,c in CASES.items():
            body=queries[c["expected"]-1] if c["kind"]=="sql" else json.dumps(c["expected"])
            result=score(c,body,"stop")
            self.assertEqual(result[:2],("PASS",1),(i,result))
            self.assertEqual(score(c,body,"length")[0],"LENGTH")
            self.assertNotEqual(score(c,"SELECT 1" if c["kind"]=="sql" else "[]","stop")[0],"PASS")

    def test_format(self):
        self.assertEqual(score(CASES["HA01"],"[null]","stop")[0],"PASS")
        self.assertEqual(score(CASES["HA01"],"[]","stop")[0],"FAIL")
        self.assertEqual(score(CASES["HA01"],"null","stop")[0],"FORMAT")
        self.assertEqual(score(CASES["HA01"],"","stop")[0],"EMPTY")
        self.assertEqual(score(CASES["PY02"],"[[1,3],[2],[1,3],1]","stop")[0],"FAIL")
        for sql in ["DROP TABLE mov","SELECT 1; SELECT 2","SELECT * FROM sqlite_schema"]:
            self.assertNotEqual(score(CASES["SQL01"],sql,"stop")[0],"PASS")


if __name__=="__main__":
    unittest.main()
