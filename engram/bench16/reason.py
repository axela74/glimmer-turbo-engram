from itertools import combinations, product, permutations
from collections import Counter
from fractions import Fraction
from math import comb
import random

REASON={}


def add(group,q,key,**extra):
    n=sum(v["group"]==group for v in REASON.values())+1
    REASON[f"{group}{n:02}"]=dict(group=group,kind="json",expected=key,
        prompt=q+" Indici da zero. Rispondi solo con un array JSON, senza Markdown.",**extra)


def subsets(n):
    for k in range(n+1):
        for p in combinations(range(n),k):
            yield list(p)


def objective(kind,x,p):
    if not isinstance(p,list) or not all(type(i)==int and 0<=i<len(x) for i in p) or len(p)!=len(set(p)):
        return None
    if kind!="route" and p!=sorted(p):return None
    v=[x[i] for i in p]
    if kind=="pick":
        if any(sum(row[j] for row in v)>cap for j,cap in enumerate((8,9,7))):return None
        return [sum(row[3] for row in v),-sum(any(row[j] for row in v) for j in range(3)),-len(v)]
    if kind=="route":
        time=score=dist=prev=0
        for place,opening,deadline,prize in v:
            travel=abs(place-prev)
            time=max(opening,time+travel)+1
            if time>deadline:return None
            score+=prize
            dist+=travel
            prev=place
        if time+abs(prev)>22:return None
        return [score,-(dist+abs(prev)),-time]
    if kind=="cover":
        if set().union(*(set(row[1:]) for row in v))!=set(range(7)):return None
        return [-sum(row[0] for row in v),-len(v)]
    if kind=="shifts":
        if any(a[1]+1>b[0] and b[1]+1>a[0] for a,b in combinations(v,2)):return None
        return [sum(r[2] for r in v),-len(v)]
    if kind=="graph":
        if any(j in p for r in v for j in r[1:]):return None
        return [sum(r[0] for r in v),-len(v)]


def optimum(kind,x):
    it=subsets(len(x)) if kind!="route" else (list(p) for k in range(len(x)+1) for p in permutations(range(len(x)),k))
    return min((p for p in it if objective(kind,x,p) is not None),
               key=lambda p:([-v for v in objective(kind,x,p)],p))


spec={
 "pick":"Ordini [A,B,C,priorità], stock [8,9,7]. Scegli ordini interi senza superare stock per prodotto. Massimizza priorità totale, poi minimizza prodotti distinti prelevati, poi numero ordini.",
 "route":"Visite [coordinata,apertura,scadenza,premio]. Parti da 0 al tempo 0. Spostamento pari alla distanza assoluta. Ogni visita inizia appena possibile ma non prima dell'apertura e dura 1. Deve finire entro scadenza. Rientro a 0 entro 22. Massimizza premio totale, poi minimizza distanza totale incluso ritorno, poi istante di fine ultima visita.",
 "cover":"Ogni lista [costo,elemento,...] descrive un pacchetto. Copri tutti gli elementi da 0 a 6. Minimizza costo poi numero pacchetti.",
 "shifts":"Turni [inizio,fine,valore], unico operatore. Servono almeno 1 unità di pausa tra fine e inizio successivo. Massimizza valore totale poi minimizza numero turni.",
 "graph":"Progetti [valore,indice incompatibile,...]. Un divieto vale in entrambe le direzioni anche se indicato solo da una parte. Massimizza valore totale poi minimizza numero progetti."
}
for seed in range(3):
    r=random.Random(137+seed)
    datasets=dict(
        pick=[[r.randrange(5),r.randrange(5),r.randrange(5),r.randint(3,14)] for _ in range(9+seed)],
        route=[[r.randint(-6,6),r.randint(0,7),r.randint(9,19),r.randint(3,12)] for _ in range(6+seed//2)],
        cover=[[r.randint(2,9),*sorted({i%7,r.randrange(7),r.randrange(7)})] for i in range(9+seed)],
        shifts=[[a,a+r.randint(1,5),r.randint(3,13)] for a in r.choices(range(15),k=10+seed)],
        graph=[[r.randint(1,12),*[j for j in range(i) if r.random()<.36]] for i in range(10+seed)])
    for kind,x in datasets.items():
        p=optimum(kind,x)
        order="nell'ordine di visita" if kind=="route" else "in ordine crescente"
        q=f"{spec[kind]} Dati {x}. Ogni elemento è selezionabile una sola volta. Restituisci solo gli indici scelti {order}. In caso di ulteriore parità scegli l'array lessicograficamente minore."
        add("OP",q,p,problem=kind,data=x,target=objective(kind,x,p))

for seed in (0,1):
    r=random.Random(113+seed)
    n=6+seed
    # Constraints independent of the order of presentation.
    edges=[(0,3),(1,3),(1,4),(2,5),(3,5)]+([(4,6)] if seed else [])
    orders=[list(p) for p in permutations(range(n)) if all(p.index(i)<p.index(j) for i,j in edges)
            and abs(p.index(2)-p.index(4))!=1]
    add("LG",f"Attività da 0 a {n-1}, ciascuna una volta. Precedenze (prima,dopo) {edges}. 2 e 4 non adiacenti. Restituisci [numero ordini validi,primo ordine lessicografico,ultimo ordine lessicografico].",[len(orders),orders[0],orders[-1]])
    clues=[(0,1,1),(1,2,0),(2,3,1),(3,4,0),(4,5,1),(5,0,0)]
    if seed:clues.extend([(1,4,1),(0,5,0)])
    scores={''.join(map(str,p)):sum((p[i]^p[j])==v for i,j,v in clues)
            for p in product(range(2),repeat=6) if sum(p)==3}
    best=max(scores.values())
    add("LG",f"Stringa binaria di 6 bit con tre 1. Ogni tripla (i,j,v) afferma bit[i] XOR bit[j] = v. Indizi {clues}. Restituisci [massimo numero di indizi veri,lista ordinata di tutte le stringhe ottime].",[best,[k for k,v in scores.items() if v==best]])
    a=r.sample(range(1,10),8)
    solutions=[list(p) for p in permutations(sorted(a),4) if (10*p[0]+p[1])-(10*p[2]+p[3])==27+seed]
    add("LG",f"Scegli A,B,C,D distinti da {a} tali che 10A+B-10C-D={27+seed}. Ritorna [numero soluzioni,prima quadrupla,ultima quadrupla] in ordine lessicografico.",[len(solutions),solutions[0],solutions[-1]])
    x=[r.randint(-4,6) for _ in range(11)]
    ii=[(i,j) for i in range(11) for j in range(i+2,12) if sum(x[i:j])%4==0 and len(set(x[i:j]))==j-i]
    add("LG",f"Nell'array {x} trova segmenti contigui di almeno 2 elementi tutti distinti con somma multipla di 4. Restituisci [numero segmenti,lunghezza massima,lista ordinata degli inizi con tale lunghezza].",
        [len(ii),max(j-i for i,j in ii),[i for i,j in ii if j-i==max(b-a for a,b in ii)]])
    L=9+seed
    seq=[''.join(p) for p in product("ABC",repeat=L) if p.count('A')==3 and p.count('B')==3 and
         all(p[i]!=p[i-1] for i in range(L)) and 'AB' not in ''.join(p)]
    add("LG",f"Stringhe su ABC lunghe {L}, esattamente tre A e tre B. Nessun vicino uguale nemmeno fra ultimo e primo. Vietata la sottostringa AB solo in lettura lineare. Indica [numero,prima,ultima] in ordine alfabetico.",[len(seq),seq[0],seq[-1]])

for k in (0,1):
    total=7+k
    f=Fraction(sum(comb(6,i)*comb(5,j)*comb(4,total-i-j)
                   for i in range(2,7) for j in range(1,6) if 1<=total-i-j<=4 and i>j),
               comb(15,total))
    add("MA",f"Estrai {total} palline senza reinserimento da 6 rosse,5 blu,4 verdi. Probabilità di avere tutti i colori e più rosse che blu. Frazione ridotta [numeratore,denominatore].",[f.numerator,f.denominator])
    n=7+k
    paths=[s for s in combinations(range(2*n),n) if all(2*sum(j<t for j in s)>=t for t in range(2*n))
           and sum(j<6 for j in s)!=3]
    add("MA",f"Da (0,0) a ({n},{n}) con passi unitari destra o alto, mai sopra y=x, evita (3,3). Numero di percorsi in array di un elemento.",[len(paths)])
    limit=2000+k*133
    vals=[i for i in range(1,limit+1) if sum(i%d==0 for d in (4,6,9,10))==2]
    add("MA",f"Interi fra 1 e {limit} inclusi divisibili per esattamente due dei numeri 4,6,9,10. Restituisci [numero,somma].",[len(vals),sum(vals)])
    rolls=Counter(sum(p) for p in product(range(1,7),repeat=4) if len(set(p))==3)
    v=Fraction(sum(y for x,y in rolls.items() if x>=16+k),sum(rolls.values()))
    add("MA",f"Lancia 4 dadi equi a sei facce. Sapendo che appaiono esattamente tre valori distinti, probabilità che la somma sia almeno {16+k}. Frazione ridotta [numeratore,denominatore].",[v.numerator,v.denominator])
    coins=[2,3,5,7+k]
    sol=[p for p in product(range(9),repeat=4) if sum(i*j for i,j in zip(p,coins))==43+k]
    add("MA",f"Monete da {coins}, massimo 8 di ciascun tipo. Forma {43+k}. Indica [numero combinazioni senza ordine,numero minimo monete,lista lessicograficamente minima delle quattro quantità tra le soluzioni minime].",
        [len(sol),min(map(sum,sol)),list(min(sol,key=lambda p:(sum(p),p)))])
