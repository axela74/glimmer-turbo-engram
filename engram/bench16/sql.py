import random
import sqlite3

SCHEMA="""Solo una SELECT SQLite (WITH e funzioni finestra ammesse), senza Markdown. clients(id INTEGER PRIMARY KEY), events(id INTEGER PRIMARY KEY,c INTEGER,d INTEGER,v INTEGER,rev INTEGER,void INTEGER). Nessun NULL. c riferisce clients.id, d giorno intero, v importo con segno già in centesimi. Scarta prima le righe con d>30 o void=1. Tra le altre conserva UNA riga per (c,d), quella con rev maggiore e poi id maggiore. In tutto il seguito usa solo queste righe canoniche. Ordina per c crescente. """
BASE="""WITH ranked AS (SELECT *, row_number() over(partition by c,d order by rev desc,id desc) rn
FROM events WHERE d<=30 AND void=0), t AS (SELECT c,d,v FROM ranked WHERE rn=1)"""
TASKS=[
("Per ciascun cliente, anche senza dati, restituisci id, numero giorni con v>0 (solo quel giorno), numero giorni osservati con saldo cumulativo fino a quel giorno >0, e saldo finale. Usa zero se assenti.",
""", z AS (select *,sum(v) over(partition by c order by d) b from t)
select id,count(case when v>0 then 1 end),count(case when b>0 then 1 end),coalesce(sum(v),0) from clients left join z on id=c group by id order by id"""),
("Per cliente con giorni positivi trova la sequenza più lunga di giorni di calendario consecutivi con v>0, a parità la prima. Restituisci c, primo giorno, ultimo giorno e lunghezza.",
""", p AS (select c,d,d-row_number() over(partition by c order by d) g from t where v>0),
a AS (select c,min(d) l,max(d) r,count(*) n from p group by c,g),
b AS (select *,row_number() over(partition by c order by n desc,l) k from a)
select c,l,r,n from b where k=1 order by c"""),
("Per ciascun cliente, anche senza dati, restituisci id e primo giorno di saldo cumulativo strettamente negativo (NULL se mai). Saldo iniziale zero.",
""", z AS (select *,sum(v) over(partition by c order by d) b from t)
select id,min(case when b<0 then d end) from clients left join z on c=id group by id order by id"""),
("Per ogni cliente con dati restituisci c, giorno finale e valore della massima somma mobile di tre giorni di calendario (d-2..d). Considera come finali solo i giorni osservati. Giorni mancanti valgono zero, a parità vince d minore.",
""", z AS (select c,d,sum(v) over(partition by c order by d range between 2 preceding and current row) s from t),
a AS (select *,row_number() over(partition by c order by s desc,d) k from z)
select c,d,s from a where k=1 order by c"""),
("Per cliente con almeno due valori distinti di v, restituisci c, secondo importo distinto più alto e ultimo giorno in cui compare.",
""", a AS (select *,dense_rank() over(partition by c order by v desc) k from t)
select c,v,max(d) from a where k=2 group by c,v order by c"""),
("Per cliente con almeno due giorni osservati restituisci c, giorno iniziale e finale della coppia di osservazioni adiacenti con massimo distacco temporale e il numero di giorni mancanti in mezzo, anche zero. A parità scegli la coppia più recente.",
""", a AS (select c,d,lag(d) over(partition by c order by d) l from t),
b AS (select *,row_number() over(partition by c order by d-l desc,d desc) k from a where l is not null)
select c,l,d,d-l-1 from b where k=1 order by c"""),
("Per cliente con dati restituisci c e mediana di v. Con numerosità pari usa la media aritmetica esatta dei due centrali, senza arrotondare.",
""", z AS (select *,row_number() over(partition by c order by v) k,count(*) over(partition by c) n from t)
select c,avg(v) from z where k between (n+1)/2 and (n+2)/2 group by c order by c"""),
("Per ogni cliente anche senza dati restituisci id e numero di cambi di segno fra valori v successivi in ordine temporale, dopo avere rimosso completamente i valori zero.",
""", z AS (select *,lag(v) over(partition by c order by d) prev from t where v<>0)
select id,count(case when prev*v<0 then 1 end) from clients left join z on c=id group by id order by id"""),
("Per ogni cliente anche senza dati restituisci id e massima perdita dal picco del saldo cumulativo a un successivo saldo. Includi il saldo iniziale zero come picco possibile, ritorna zero se nessuna perdita.",
""", z AS (select *,sum(v) over(partition by c order by d) b from t),
a AS (select *,max(b) over(partition by c order by d) peak from z)
select id,coalesce(max(max(0,peak)-b),0) from clients left join a on id=c group by id order by id"""),
("Per cliente con almeno tre osservazioni restituisci c e numero di massimi locali stretti di v. Considera solo osservazioni interne e confronta con le due osservazioni immediatamente vicine anche se mancano giorni.",
""", a AS (select *,lag(v) over(partition by c order by d) l,lead(v) over(partition by c order by d) r from t)
select c,count(case when v>l and v>r then 1 end) from a group by c having count(*)>=3 order by c""")
]


def fixture(seed):
    r=random.Random(seed)
    rows=[[2,29,100,2,0],[2,29,-5,2,0],[2,29,700,3,1],[2,30,1,1,0],[3,31,-1,1,0],
          [4,1,5,0,0],[4,2,8,1,0],[4,4,0,1,0],[4,7,-4,1,0],[4,8,-4,1,0],
          [4,9,10,1,0],[4,10,3,1,0],[3,7,-5,0,1]]
    rows += [[r.randint(5,8),r.randrange(1,33),r.choice([-9,-8,-6,0,3,5,7,10]),r.randrange(4),
              r.randrange(5)==0] for _ in range(90)]
    return [[i+1,*map(int,row)] for i,row in enumerate(rows)]


def sql_cases():
    fixtures=[fixture(930+i) for i in range(8)]
    keys=[[] for _ in TASKS]
    for rows in fixtures:
        db=sqlite3.connect(":memory:")
        db.executescript("create table clients(id integer primary key);create table events(id integer primary key,c,d,v,rev,void)")
        db.executemany("insert into clients values (?)",[(i,) for i in range(1,9)])
        db.executemany("insert into events values (?,?,?,?,?,?)",rows)
        for k,(_,query) in enumerate(TASKS):
            keys[k].append([list(row) for row in db.execute(BASE+query)])
        db.close()
    return {f"SQL{i+1:02}":dict(group="SQL",prompt=SCHEMA+q,expected=keys[i],kind="sql",inputs=fixtures,
                             reference=BASE+s) for i,(q,s) in enumerate(TASKS)}
