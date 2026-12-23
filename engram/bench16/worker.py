"""One disposable Linux process. Never receive expected answers or model paths."""
import ctypes as C
import sys
import os
import resource
import json
import sqlite3
import math, bisect, itertools, collections, functools, operator, heapq, re, statistics, decimal, fractions
from collections import Counter, defaultdict, deque
from functools import lru_cache, cache


def confine():
    lib=C.CDLL("libseccomp.so.2")
    for limit, value in [(resource.RLIMIT_AS, 192<<20), (resource.RLIMIT_CPU, 2),
                         (resource.RLIMIT_FSIZE, 1<<20), (resource.RLIMIT_CORE,0),
                         (resource.RLIMIT_NOFILE,3)]:
        resource.setrlimit(limit,(value,value))
    lib.seccomp_init.argtypes=[C.c_uint32]
    lib.seccomp_init.restype=C.c_void_p
    lib.seccomp_rule_add.argtypes=[C.c_void_p,C.c_uint32,C.c_int,C.c_uint]
    lib.seccomp_load.argtypes=[C.c_void_p]
    lib.seccomp_syscall_resolve_name.argtypes=[C.c_char_p]
    ctx=lib.seccomp_init(0x80000000) # KILL_PROCESS, default deny
    if not ctx:
        raise RuntimeError
    for name in "exit exit_group write brk mmap munmap mremap madvise futex clock_gettime rt_sigreturn".split():
        nr=lib.seccomp_syscall_resolve_name(name.encode())
        if nr<0 or lib.seccomp_rule_add(ctx,0x7fff0000,nr,0):
            raise RuntimeError
    if lib.seccomp_load(ctx):
        raise RuntimeError


def allow(op, first, second, db, src):
    if op==sqlite3.SQLITE_SELECT or (op==sqlite3.SQLITE_READ and first in ('clients','events')):
        return sqlite3.SQLITE_OK
    if op==sqlite3.SQLITE_FUNCTION and (second or "").lower() in {
        "sum","count","max","min","coalesce","ifnull","abs","total","round","iif","nullif",
        "row_number","rank","dense_rank","first_value","last_value","nth_value","lag","lead","avg","cast"}:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def database(rows):
    db=sqlite3.connect(":memory:")
    db.executescript("""PRAGMA temp_store=MEMORY;
        CREATE TABLE clients(id INTEGER PRIMARY KEY);
        INSERT INTO clients VALUES(1),(2),(3),(4),(5),(6),(7),(8);
        CREATE TABLE events(id INTEGER PRIMARY KEY,c INTEGER NOT NULL,d INTEGER NOT NULL,
                            v INTEGER NOT NULL,rev INTEGER NOT NULL,void INTEGER NOT NULL);""")
    db.executemany("INSERT INTO events VALUES(?,?,?,?,?,?)",rows)
    db.executescript("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF;")
    db.set_authorizer(allow)
    ticks=iter(range(3000))
    db.set_progress_handler(lambda: next(ticks,None) is None,1000)
    return db


def main():
    kind,source,inputs=json.load(sys.stdin)
    dbs=[database(r) for r in inputs] if kind=="sql" else []
    try:
        confine()
    except Exception:
        os._exit(73)
    try:
        if kind=="sql":
            result=[db.execute(source).fetchmany(100) for db in dbs]
        else:
            scope={"__name__":"candidate"}
            exec(compile(source,"<candidate>","exec",dont_inherit=True),scope)
            result=[scope["solve"](x) for x in inputs]
        data=json.dumps([True,result],allow_nan=False).encode()
    except BaseException as e:
        data=json.dumps([False,type(e).__name__]).encode()
    if len(data)<=1000000:
        os.write(1,data)
    os._exit(0)


if __name__=="__main__":
    main()
