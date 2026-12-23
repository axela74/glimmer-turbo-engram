"""One disposable, resource-limited SQLite worker, no extensions or disk DB."""
import json
import random
import resource
import sqlite3
import sys
from contextlib import closing


def fixture(seed):
    rng = random.Random(seed)
    clients = list(range(1,12))
    rows = [(1,2,"2026-03-31",200,0),(2,2,"2026-03-31",-200,0),
            (3,2,"2026-04-01",50,0),(4,2,"2026-03-31",999,1),
            (5,3,"2026-03-31",-123,0),(6,4,"2026-04-01",140,0)]
    for i in range(7,50):
        rows.append((i,rng.randrange(5,12),rng.choice(["2025-12-30","2026-03-28","2026-03-31","2026-04-01"]),
                     rng.choice([-500,-20,0,20,123,500]),rng.choice([0,0,0,1])))
    return clients,rows


def expected(case,clients,rows):
    out=[]
    for c in clients:
        items=sorted((d,i,v) for i,k,d,v,cancel in rows if k==c and d<="2026-03-31" and not cancel)
        total=sum(v for _,_,v in items)
        if case==1:
            out.append((c,len(items),total))
        if case==2 and items:
            out.append((c,items[-1][2]))
        if case==3 and total<0:
            out.append((c,-total))
        if case==4:
            days={}
            for d,_,v in items:
                days[d]=days.get(d,0)+v
            out.append((c,sum(x>0 for x in days.values())))
        if case==5 and len(items)>=2:
            out.append((c,items[1][1]))
    return out


def allow(op, first, second, db, src):
    if op==sqlite3.SQLITE_SELECT or (op==sqlite3.SQLITE_READ and first in ('clienti','mov')):
        return sqlite3.SQLITE_OK
    if op==sqlite3.SQLITE_FUNCTION and (second or "").lower() in {
        "sum","count","max","min","coalesce","ifnull","abs","total","round","iif","nullif",
        "date","row_number","rank","dense_rank","first_value","last_value","nth_value","lag","lead"}:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def grade(case,sql):
    for index in range(6):
        clients,rows=fixture(711+index)
        correct=expected(case,clients,rows)
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""PRAGMA temp_store=MEMORY;
              CREATE TABLE clienti(id INTEGER PRIMARY KEY);
              CREATE TABLE mov(id INTEGER PRIMARY KEY,cliente INTEGER NOT NULL,
              giorno TEXT NOT NULL,cent INTEGER NOT NULL,annullato INTEGER NOT NULL);""")
            db.executemany("INSERT INTO clienti VALUES (?)",[(i,) for i in clients])
            db.executemany("INSERT INTO mov VALUES (?,?,?,?,?)",rows)
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            db.set_authorizer(allow)
            ticks=iter(range(2000))
            db.set_progress_handler(lambda: next(ticks,None) is None,1000)
            got=db.execute(sql).fetchmany(12)
            if got!=correct:
                return [index, f"DB {index+1}: atteso {correct!r}, ricevuto {repr(got)[:350]}"]
    return [6,"6/6 DB"]


if __name__=="__main__":
    resource.setrlimit(resource.RLIMIT_CPU,(2,2))
    resource.setrlimit(resource.RLIMIT_AS,(192<<20,192<<20))
    try:
        print(json.dumps(grade(*json.load(sys.stdin))))
    except (sqlite3.Error,OverflowError,MemoryError) as exc:
        print(json.dumps([0,str(exc)[:300]]))
